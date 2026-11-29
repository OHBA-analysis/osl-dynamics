"""Initialization of model parameters before the full training.

Every initialization method trains a few candidates for a short time and
keeps the one with the lowest loss (:meth:`InitializationMixin._run_multistart`).
A candidate is a name, the dataset to train on and a function that sets its
initial parameters (:code:`None` to start from the parameters given by
:code:`reset()`). The methods are:

- :code:`random_subset`: starts from :code:`reset()`, trained on a random
  subset of the data.
- :code:`random_state_time_course`: each state's parameters are set from the
  data assigned to it by a sampled state time course.
- :code:`nfindr`: the mode covariances are set with :func:`nfindr_covariances`.
- :code:`single_subject`: starts from :code:`reset()`, trained on one
  subject.

:code:`initialization` runs the method named by :code:`config.init_method`.
The random state time course initialization uses the hooks
:meth:`~InitializationMixin._sample_labels`,
:meth:`~InitializationMixin._window_features` and
:meth:`~InitializationMixin._set_parameters_from_features`, which models
with a supported observation model implement.
"""

import logging
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

import osl_dynamics.data.tf as dtf
from osl_dynamics.inference.callbacks import ProgressBarCallback
from osl_dynamics.simulation import HMM
from osl_dynamics.utils.misc import listify

_logger = logging.getLogger("osl-dynamics")

# A candidate initialization: a name, the dataset to train on and a
# function that sets the initial parameters (or None)
Candidate = Tuple[str, tf.data.Dataset, Optional[Callable]]

# Default number of batches the random state time course initialization
# sets each candidate's parameters from
N_FEATURE_BATCHES = 20


class InitializationMixin:
    """Initialization methods of :code:`ModelBase`.

    Expects the class to provide :code:`config`, :code:`fit`,
    :code:`get_weights`, :code:`set_weights`, :code:`reset` and
    :code:`make_dataset`.
    """

    # Can the parameters be set from window features?
    _supports_feature_initialization = False

    # Are the covariances at each time point a mixture of the mode
    # covariances, which can be set with set_covariances?
    _supports_nfindr_initialization = False

    # ------------------------------------------------------------------
    # Hooks

    def _restore_initialization(self, weights: list, setup) -> None:
        """Load the weights of the best candidate.

        The candidate's setup is run again so a later :code:`reset()`
        returns to its parameters.
        """
        self.reset()
        if setup is not None:
            setup()
        self.set_weights(weights)

    @property
    def _n_states(self) -> int:
        return getattr(self.config, "n_states", None) or self.config.n_modes

    @property
    def _min_window_samples(self) -> int:
        """Fewest samples a state needs to estimate its parameters."""
        return 2

    def _sample_labels(self, n_samples: int, stay_prob: float) -> np.ndarray:
        """Sample a state label for each sample.

        The labels come from a Markov chain with :code:`stay_prob` on the
        diagonal of the transition probability matrix and uniform
        probabilities elsewhere.

        Parameters
        ----------
        n_samples : int
            Number of samples.
        stay_prob : float
            Stay probability.

        Returns
        -------
        labels : np.ndarray
            State labels. Shape is (n_samples,).
        """
        sim = HMM(trans_prob="uniform", stay_prob=stay_prob, n_states=self._n_states)
        return np.argmax(sim.generate_states(n_samples), axis=1)

    def _window_features(self, windows: List[np.ndarray]) -> np.ndarray:
        """Summarize windows of data as feature vectors.

        Parameters
        ----------
        windows : list of np.ndarray
            Each with shape (n_samples, n_channels).

        Returns
        -------
        features : np.ndarray
            Shape is (n_windows, n_features).
        """
        raise NotImplementedError

    def _set_parameters_from_features(self, features: np.ndarray) -> None:
        """Set the observation model from one feature vector per state.

        Parameters
        ----------
        features : np.ndarray
            Shape is (n_states, n_features), see :meth:`_window_features`.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Multi-start loop

    def _check_supported(self, supported: bool, method: str) -> None:
        if not supported:
            raise NotImplementedError(
                f"{self.config.model_name} does not support {method} initialization."
            )

    def _initialization_settings(
        self,
        n_epochs: Optional[int],
        n_init: Optional[int],
        take: Optional[float],
    ) -> Tuple[int, int, float]:
        """Fill in settings from the config. n_init=0 skips the
        initialization, so only None takes the config value."""
        return (
            n_epochs or self.config.n_init_epochs,
            self.config.n_init if n_init is None else n_init,
            take or self.config.init_take,
        )

    def _initialization_dataset(
        self, training_data, take: Optional[float]
    ) -> tf.data.Dataset:
        """Shuffled training dataset, with a random fraction of the batches
        if :code:`take < 1`."""
        dataset = self.make_dataset(training_data, shuffle=True, concatenate=True)
        if take is None or take >= 1:
            return dataset
        n_total_batches = dtf.get_n_batches(dataset)
        n_take = max(round(n_total_batches * take), 1)
        _logger.info(f"Using {n_take} out of {n_total_batches} batches")
        return dataset.take(n_take)

    def _run_multistart(
        self, candidates: List[Candidate], n_epochs: int, **kwargs
    ) -> dict:
        """Train each candidate and keep the best (lowest training loss in
        the last epoch).

        Parameters
        ----------
        candidates : list of (str, tf.data.Dataset, callable or None)
            Name, dataset to train on and a function that sets the initial
            parameters. The model is reset before each candidate.
        n_epochs : int
            Number of epochs to train each candidate.
        kwargs : keyword arguments, optional
            Keyword arguments for :code:`fit`.

        Returns
        -------
        history : dict
            The training history of the best candidate.
        """
        # One progress bar for each candidate
        verbose = kwargs.pop("verbose", 1)
        user_callbacks = kwargs.pop("callbacks", None)

        best_score = np.inf
        for name, dataset, setup in candidates:
            self.reset()
            if setup is not None:
                setup()

            fit_callbacks = listify(user_callbacks)
            if verbose:
                mode = "steps" if n_epochs == 1 else "epochs"
                bar = ProgressBarCallback(desc=f"Initialization {name}", mode=mode)
                fit_callbacks = [bar] + fit_callbacks

            try:
                history = self.fit(
                    dataset,
                    epochs=n_epochs,
                    verbose=0,
                    callbacks=fit_callbacks,
                    **kwargs,
                )
            except tf.errors.InvalidArgumentError as e:
                _logger.warning(e)
                _logger.warning("Training failed! Skipping initialization.")
                continue

            score = history["loss"][-1]
            if score < best_score:
                best_name = name
                best_score = score
                best_history = history
                best_weights = self.get_weights()
                best_setup = setup

        if best_score == np.inf:
            raise ValueError("No valid initializations were found.")

        _logger.info(f"Using initialization {best_name} (loss={best_score:.4g})")

        self._restore_initialization(best_weights, best_setup)

        return best_history

    # ------------------------------------------------------------------
    # Public methods

    def initialization(
        self, *args, method: Optional[str] = None, **kwargs
    ) -> Optional[dict]:
        """Run an initialization method.

        Parameters
        ----------
        *args : arguments
            Arguments for the initialization method.
        method : str, optional
            Initialization method name. Defaults to :code:`config.init_method`.
        **kwargs : keyword arguments
            Keyword arguments for the initialization method.

        Returns
        -------
        history : dict
            Training history of the initialization.
        """
        method = method or self.config.init_method
        if method is None:
            _logger.warning(
                "No initialization method specified. Skipping initialization."
            )
            return
        if "_initialization" not in method:
            method += "_initialization"
        if not hasattr(self, method):
            raise AttributeError(
                f"{method} not implemented for model {self.config.model_name}."
            )
        return getattr(self, method)(*args, **kwargs)

    def random_subset_initialization(
        self,
        training_data,
        n_epochs: Optional[int] = None,
        n_init: Optional[int] = None,
        take: Optional[float] = None,
        **kwargs,
    ) -> Optional[dict]:
        """Random subset initialization.

        The model is trained for a few epochs with different random subsets
        of the training dataset, starting from the parameters given by
        :code:`reset()`. The best model is kept.

        Parameters
        ----------
        training_data : tf.data.Dataset or osl_dynamics.data.Data
            Dataset to use for training.
        n_epochs : int, optional
            Number of epochs to train the model.
            By default we use the value passed in the config.
        n_init : int, optional
            Number of initializations.
            By default we use the value passed in the config.
        take : float, optional
            Fraction of total batches to take.
            By default we use the value passed in the config.
        kwargs : keyword arguments, optional
            Keyword arguments for :code:`fit`, e.g. :code:`n_kl_annealing_epochs`
            for models with KL annealing.

        Returns
        -------
        history : dict
            The training history of the best initialization.
        """
        n_epochs, n_init, take = self._initialization_settings(n_epochs, n_init, take)
        if not n_init:
            return _skip_initialization()

        _logger.info("Random subset initialization")
        dataset = self._initialization_dataset(training_data, take)
        candidates = [(str(n), dataset, None) for n in range(n_init)]
        return self._run_multistart(candidates, n_epochs, **kwargs)

    def random_state_time_course_initialization(
        self,
        training_data,
        n_epochs: Optional[int] = None,
        n_init: Optional[int] = None,
        take: Optional[float] = None,
        stay_prob: float = 0.9,
        n_batches: Optional[int] = N_FEATURE_BATCHES,
        **kwargs,
    ) -> Optional[dict]:
        """Random state time course initialization.

        A state time course is sampled and each state's parameters are set
        from the data assigned to it in :code:`n_batches` batches. The
        model is then trained for a few epochs and the best candidate is
        kept.

        Parameters
        ----------
        training_data : tf.data.Dataset or osl_dynamics.data.Data
            Dataset to use for training.
        n_epochs : int, optional
            Number of epochs to train the model.
            By default we use the value passed in the config.
        n_init : int, optional
            Number of initializations.
            By default we use the value passed in the config.
        take : float, optional
            Fraction of total batches to take.
            By default we use the value passed in the config.
        stay_prob : float, optional
            Stay probability (diagonal for the transition probability
            matrix). Other states have uniform probability. Ignored by
            HMM-family models, which sample the state time course from
            their current transition probability matrix.
        n_batches : int, optional
            Number of batches used to set each candidate's initial
            parameters, :code:`None` for the whole dataset. A batch gives
            every state thousands of samples, so a few batches are enough.
            Using more makes every state closer to the average of the
            dataset, so the candidates differ less, and the samples are
            held in memory, so :code:`None` loads the whole dataset. This
            is separate from :code:`take`, which sets how much data each
            candidate is trained on.
        kwargs : keyword arguments, optional
            Keyword arguments for :code:`fit`, e.g. :code:`n_kl_annealing_epochs`
            for models with KL annealing.

        Returns
        -------
        history : dict
            The training history of the best initialization.
        """
        self._check_supported(
            self._supports_feature_initialization, "random state time course"
        )
        n_epochs, n_init, take = self._initialization_settings(n_epochs, n_init, take)
        if not n_init:
            return _skip_initialization()

        _logger.info("Random state time course initialization")
        dataset = self._initialization_dataset(training_data, take)
        candidates = []
        for n in range(n_init):
            features = self._state_time_course_features(dataset, stay_prob, n_batches)
            setup = lambda f=features: self._set_parameters_from_features(f)
            candidates.append((str(n), dataset, setup))
        return self._run_multistart(candidates, n_epochs, **kwargs)

    def set_random_state_time_course_initialization(
        self,
        training_dataset: tf.data.Dataset,
        stay_prob: float = 0.9,
        n_batches: Optional[int] = N_FEATURE_BATCHES,
    ) -> None:
        """Sets the observation model based on a random state time course.

        Parameters
        ----------
        training_dataset : tf.data.Dataset
            Training data, shuffled.
        stay_prob : float, optional
            Stay probability (diagonal for the transition probability
            matrix). Other states have uniform probability. Ignored by
            HMM-family models, which sample the state time course from
            their current transition probability matrix.
        n_batches : int, optional
            Number of batches to use, :code:`None` for the whole dataset.
        """
        self._check_supported(
            self._supports_feature_initialization, "random state time course"
        )
        _logger.info("Setting parameters from a random state time course")
        features = self._state_time_course_features(
            training_dataset, stay_prob, n_batches
        )
        self._set_parameters_from_features(features)

    def _state_time_course_features(
        self, dataset, stay_prob: float, n_batches: Optional[int]
    ) -> np.ndarray:
        """Features of the data a sampled state time course assigns to
        each state.

        A state time course is sampled for each batch and the samples
        assigned to each state are pooled over batches before the features
        are calculated.

        Parameters
        ----------
        dataset : tf.data.Dataset
            Shuffled dataset to take batches from.
        stay_prob : float
            Stay probability of the sampled state time course.
        n_batches : int
            Number of batches to use, :code:`None` for the whole dataset.

        Returns
        -------
        features : np.ndarray
            Shape is (n_states, n_features).
        """
        n_states = self._n_states
        if n_batches is not None:
            dataset = dataset.take(n_batches)
        samples = [[] for _ in range(n_states)]
        for batch in dataset:
            data = np.concatenate(batch["data"])
            labels = self._sample_labels(data.shape[0], stay_prob)
            for k in range(n_states):
                samples[k].append(data[labels == k])
        windows = [np.concatenate(s) if s else np.empty((0, 1)) for s in samples]
        n_samples = min(w.shape[0] for w in windows)
        if n_samples < self._min_window_samples:
            raise ValueError(
                f"A state was assigned {n_samples} samples, fewer than the "
                f"{self._min_window_samples} needed to estimate its parameters "
                f"with {self.config.n_channels} channels. Increase n_batches, "
                "batch_size or sequence_length."
            )
        return self._window_features(windows)

    def nfindr_initialization(
        self,
        training_data,
        n_epochs: Optional[int] = None,
        n_init: Optional[int] = None,
        take: Optional[float] = None,
        window_length: int = 20,
        n_restarts: int = 10,
        n_batches: Optional[int] = N_FEATURE_BATCHES,
        **kwargs,
    ) -> Optional[dict]:
        """N-FINDR initialization.

        For models whose covariance at each time point is a sum-to-one
        mixture of the mode covariances (e.g. DyNeMo and DIVE's group
        covariances), the second moment of a short window of data is also a
        mixture, so the windows lie in a simplex whose vertices are the mode
        covariances. The mode covariances are set to the vertices found with
        N-FINDR (see :func:`nfindr_covariances`) and the model is then
        trained for a few epochs with different random subsets of the
        training dataset, each starting from these covariances. The best
        model is kept and a later :code:`reset()` returns to its
        covariances.

        Assumes zero-mean data (the means are not initialized). If the
        covariances are not learnt or :code:`initial_covariances` were
        passed, the covariances are left as they are and this is the same
        as :code:`random_subset_initialization`.

        Parameters
        ----------
        training_data : tf.data.Dataset or osl_dynamics.data.Data
            Dataset to use for training. The windows are cut from the
            sequences the model is trained on, so for a Data object only
            the sessions in :code:`training_data.keep` are used.
        n_epochs : int, optional
            Number of epochs to train the model.
            By default we use the value passed in the config.
        n_init : int, optional
            Number of initializations.
            By default we use the value passed in the config.
        take : float, optional
            Fraction of total batches to take.
            By default we use the value passed in the config.
        window_length : int, optional
            Number of samples in each window. Shorter windows are closer to
            a single mode but noisier. Should be at most the sequence
            length.
        n_restarts : int, optional
            Number of random starts for N-FINDR.
        n_batches : int, optional
            Number of batches the windows are cut from, :code:`None` for
            the whole dataset (after :code:`take`). The windows are held in
            memory and each one stores the upper triangle of a covariance,
            so using the whole dataset can need more memory than the data.
            More windows make it more likely the purest windows are found.
        kwargs : keyword arguments, optional
            Keyword arguments for :code:`fit`, e.g. :code:`n_kl_annealing_epochs`
            for models with KL annealing.

        Returns
        -------
        history : dict
            The training history of the best initialization.
        """
        self._check_supported(self._supports_nfindr_initialization, "N-FINDR")
        if (
            not self.config.learn_covariances
            or self.config.initial_covariances is not None
        ):
            _logger.warning(
                "The covariances are fixed or were passed, so they are not "
                "initialized with N-FINDR. Using random subset initialization."
            )
            return self.random_subset_initialization(
                training_data, n_epochs, n_init, take, **kwargs
            )
        if self.config.learn_means:
            _logger.warning(
                "N-FINDR initialization assumes zero-mean data. The means are "
                "not initialized."
            )

        n_epochs, n_init, take = self._initialization_settings(n_epochs, n_init, take)
        if not n_init:
            return _skip_initialization()

        _logger.info("N-FINDR initialization")
        dataset = self._initialization_dataset(training_data, take)
        _logger.info("Setting covariances with N-FINDR")
        windows_dataset = dataset if n_batches is None else dataset.take(n_batches)
        sequences = [x for batch in windows_dataset for x in batch["data"].numpy()]
        covariances = nfindr_covariances(
            sequences,
            self._n_states,
            window_length=window_length,
            n_restarts=n_restarts,
            random_seed=np.random.randint(2**31 - 1),
        )

        # Every candidate starts from the N-FINDR covariances, so they only
        # differ in the other weights and the order of the batches
        setup = lambda: self.set_covariances(covariances)
        candidates = [(str(n), dataset, setup) for n in range(n_init)]
        return self._run_multistart(candidates, n_epochs, **kwargs)

    def single_subject_initialization(
        self,
        training_data,
        n_epochs: Optional[int] = None,
        n_init: Optional[int] = None,
        **kwargs,
    ) -> Optional[dict]:
        """Single subject initialization.

        Pick a subject at random, train a model, repeat a few times. Use
        the weights from the best model.

        Parameters
        ----------
        training_data : list of tf.data.Dataset or osl_dynamics.data.Data
            Datasets for each subject.
        n_epochs : int, optional
            Number of epochs to train.
            By default we use the value passed in the config.
        n_init : int, optional
            How many subjects should we train on?
            By default we use the value passed in the config.
        kwargs : keyword arguments, optional
            Keyword arguments for :code:`fit`, e.g. :code:`n_kl_annealing_epochs`
            for models with KL annealing.

        Returns
        -------
        history : dict
            The training history of the best initialization.
        """
        n_epochs, n_init, _ = self._initialization_settings(n_epochs, n_init, None)
        if not n_init:
            return _skip_initialization()

        _logger.info("Single subject initialization")
        datasets = self.make_dataset(training_data, shuffle=True)
        if not isinstance(datasets, list):
            raise ValueError(
                "training_data must be a list of Datasets or a Data object."
            )
        # Pick n_init subjects at random
        subjects = np.random.choice(len(datasets), n_init, replace=False)
        candidates = [(f"subject {s}", datasets[s], None) for s in subjects]
        return self._run_multistart(candidates, n_epochs, **kwargs)


def _skip_initialization() -> None:
    _logger.info("Number of initializations was set to zero. Skipping initialization.")


def nfindr_covariances(
    time_series: Union[np.ndarray, List[np.ndarray]],
    n_modes: int,
    window_length: int = 20,
    n_restarts: int = 10,
    eigenvalue_floor: float = 1e-2,
    random_seed: Optional[int] = None,
) -> np.ndarray:
    """Estimate mode covariances for a soft mixture with N-FINDR.

    Under :code:`C_t = sum_k alpha_tk C_k` (zero mean), the second moment of
    a window is linear in the window-mean alpha, which lies on the simplex:
    :code:`E[S_w] = sum_k a_wk C_k`. So the window second moments lie in a
    simplex whose vertices are the mode covariances (the linear mixing model
    of hyperspectral unmixing). This function:

    1. Computes second moments of non-overlapping windows.
    2. Projects them onto their top :code:`n_modes - 1` principal
       components.
    3. Finds the :code:`n_modes` windows spanning the largest simplex
       (N-FINDR, Winter 1999).
    4. Computes each window's non-negative, sum-to-one coordinates relative
       to those vertices and fits the covariances to all windows by least
       squares.
    5. Floors the eigenvalues so each covariance is positive definite.

    Note, if no window is close to pure for a mode, the vertex found for it
    is a mixture; the covariances are then a denoised estimate of the purest
    windows rather than the pure modes.

    Parameters
    ----------
    time_series : list of np.ndarray or np.ndarray
        Time series for each session (or sequence). Each array has shape
        (n_samples, n_channels). Assumed to have zero mean.
    n_modes : int
        Number of modes.
    window_length : int, optional
        Number of samples in each window.
    n_restarts : int, optional
        Number of random starts for N-FINDR.
    eigenvalue_floor : float, optional
        Eigenvalues are floored at this fraction of their mean.
    random_seed : int, optional
        Seed for the N-FINDR starts.

    Returns
    -------
    covariances : np.ndarray
        Mode covariances. Shape is (n_modes, n_channels, n_channels).

    References
    ----------
    M. E. Winter, "N-FINDR: an algorithm for fast autonomous spectral
    end-member determination in hyperspectral data", Proc. SPIE 3753 (1999).
    """
    from scipy.optimize import nnls
    from scipy.sparse.linalg import LinearOperator, svds

    if isinstance(time_series, np.ndarray) and time_series.ndim == 2:
        time_series = [time_series]
    n_channels = time_series[0].shape[-1]
    iu = np.triu_indices(n_channels)

    # Window second moments (upper triangles). There are many more values
    # than in the data, so they are stored in single precision and S is
    # never copied below.
    n_windows = sum(len(x) // window_length for x in time_series)
    if n_windows < n_modes:
        raise ValueError("Fewer windows than modes, use a shorter window_length.")
    S = np.empty([n_windows, len(iu[0])], dtype=np.float32)
    n = 0
    for x in time_series:
        x = np.asarray(x, dtype=np.float64)
        n_windows = x.shape[0] // window_length
        w = x[: n_windows * window_length].reshape(n_windows, window_length, n_channels)
        # In chunks of windows to limit the memory for the full matrices
        for i in range(0, n_windows, 1000):
            c = w[i : i + 1000]
            s = np.einsum("wti,wtj->wij", c, c)[:, iu[0], iu[1]]
            S[n : n + len(c)] = s / window_length
            n += len(c)

    # Top principal components (signal subspace of the simplex). Only the
    # subspace matters, not the order of the components.
    rng = np.random.default_rng(random_seed)
    mu = S.mean(axis=0)
    S -= mu
    k = n_modes - 1
    if 0 < k < min(S.shape):
        # A linear operator stops svds copying S
        operator = LinearOperator(
            S.shape,
            matvec=lambda v: S @ v,
            rmatvec=lambda v: S.T @ v,
            matmat=lambda V: S @ V,
            rmatmat=lambda V: S.T @ V,
            dtype=S.dtype,
        )
        v0 = rng.standard_normal(min(S.shape)).astype(S.dtype)
        components = svds(operator, k=k, v0=v0)[2]
    else:
        components = np.linalg.svd(S, full_matrices=False)[2][:k]
    Y = np.c_[np.ones(len(S)), S @ components.T].astype(np.float64)

    # N-FINDR. The simplex volume is proportional to |det(Y[idx])|, which is
    # linear in each row, so all replacements of row j are scored at once
    # with the j-th column of the adjugate.
    best_idx, best_volume = None, -np.inf
    for _ in range(n_restarts):
        idx = rng.choice(len(Y), n_modes, replace=False)
        for _ in range(100):
            improved = False
            for j in range(n_modes):
                M = Y[idx]
                det = np.linalg.det(M)
                if det == 0:
                    break
                volumes = np.abs(Y @ (det * np.linalg.inv(M)[:, j]))
                w = np.argmax(volumes)
                if volumes[w] > abs(det) * (1 + 1e-9):
                    idx[j] = w
                    improved = True
            if not improved:
                break
        volume = abs(np.linalg.det(Y[idx]))
        if volume > best_volume:
            best_idx, best_volume = idx.copy(), volume

    # Sum-to-one, non-negative coordinates of every window (the sum-to-one
    # constraint is the heavily weighted first column of Y)
    weight = 100
    vertices = Y[best_idx].T.copy()
    vertices[0] *= weight
    A = np.empty((len(Y), n_modes))
    for i, y in enumerate(Y):
        target = y.copy()
        target[0] *= weight
        A[i] = nnls(vertices, target)[0]
    A /= A.sum(axis=1, keepdims=True)

    # Least-squares covariances from all windows, using the normal equations
    # (lstsq on S needs several copies of it). The rows of A sum to one, so
    # the mean removed from S is added back to every covariance.
    AtS = (A.T.astype(S.dtype) @ S).astype(np.float64)
    D = np.linalg.lstsq(A.T @ A, AtS, rcond=None)[0] + mu
    covariances = np.zeros([n_modes, n_channels, n_channels])
    covariances[:, iu[0], iu[1]] = D
    covariances += np.triu(covariances, 1).transpose(0, 2, 1)

    # Positive definite with an eigenvalue floor
    eigvals, eigvecs = np.linalg.eigh(covariances)
    eigvals = np.maximum(
        eigvals, eigenvalue_floor * eigvals.mean(axis=-1, keepdims=True)
    )
    covariances = np.einsum("kij,kj,klj->kil", eigvecs, eigvals, eigvecs)

    return covariances.astype(np.float32)
