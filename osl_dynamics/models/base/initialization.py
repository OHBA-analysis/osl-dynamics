"""Initialization of model parameters before the full training.

Every initialization method trains a few candidates for a short time and
keeps the one with the lowest loss (:code:`InitializationMixin._run_multistart`).
A candidate is a name, the dataset to train on and a function that sets its
initial parameters (:code:`None` to start from the parameters given by
:code:`reset()`). The methods are:

- :code:`random_subset`: starts from :code:`reset()`, trained on a random
  subset of the data.
- :code:`random_state_time_course`: each state's parameters are set from the
  data assigned to it by a sampled state time course.
- :code:`nfindr`: the mode covariances are set with
  :func:`~osl_dynamics.models.base.nfindr.nfindr_covariances`.
- :code:`single_subject`: starts from :code:`reset()`, trained on one
  subject.

:code:`initialization` runs the method named by :code:`config.init_method`.
The random state time course initialization uses the hooks
:code:`_estimate_parameters` and :code:`_set_estimated_parameters`, which
models with a supported observation model implement.
"""

import logging
from typing import Any, Callable, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from osl_dynamics.data import TrainingData
import osl_dynamics.data.tf as dtf
from osl_dynamics.inference.callbacks import ProgressBarCallback
from osl_dynamics.models.base.nfindr import nfindr_covariances
from osl_dynamics.simulation import HMM
from osl_dynamics.utils.misc import listify

_logger = logging.getLogger("osl-dynamics")

# A candidate initialization: a name, the dataset to train on and a
# function that sets the initial parameters (or None)
Candidate = Tuple[str, tf.data.Dataset, Optional[Callable]]

# Default number of batches the random state time course initialization
# sets each candidate's parameters from
N_ESTIMATION_BATCHES = 20


class InitializationMixin:
    """Initialization methods of :code:`ModelBase`.

    Expects the class to provide :code:`config`, :code:`keras_model`,
    :code:`fit`, :code:`get_weights`, :code:`set_weights`, :code:`reset`,
    :code:`reset_optimizer` and :code:`make_dataset`.
    """

    # Can the parameters be set from the samples assigned to each state?
    _supports_random_state_time_course_initialization = False

    # Are the covariances at each time point a mixture of the mode
    # covariances, which can be set with set_covariances?
    _supports_nfindr_initialization = False

    # Hooks

    def _restore_initialization(self, weights: list, setup: Optional[Callable]) -> None:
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
    def _min_state_samples(self) -> int:
        """Fewest samples a state needs to estimate its parameters."""
        return 2

    def _estimate_parameters(self, samples: List[np.ndarray]) -> Any:
        """Estimate the observation model parameters of each state.

        Parameters
        ----------
        samples : list of np.ndarray
            Samples of each state. Each with shape (n_samples, n_channels).

        Returns
        -------
        parameters
            Parameters passed to :meth:`_set_estimated_parameters`.
        """
        raise NotImplementedError

    def _set_estimated_parameters(self, parameters: Any) -> None:
        """Set the learnable observation model parameters to those returned
        by :meth:`_estimate_parameters`."""
        raise NotImplementedError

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
        self, training_data: TrainingData, take: Optional[float]
    ) -> tf.data.Dataset:
        """Shuffled training dataset, with a random fraction of the batches
        if :code:`take < 1`."""
        dataset = self.make_dataset(
            training_data,
            shuffle=True,
            concatenate=True,
            drop_last_batch=self.is_multi_gpu,
        )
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

    # Initialization methods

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
        training_data: TrainingData,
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
        training_data: TrainingData,
        n_epochs: Optional[int] = None,
        n_init: Optional[int] = None,
        take: Optional[float] = None,
        stay_prob: float = 0.9,
        n_batches: Optional[int] = N_ESTIMATION_BATCHES,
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
            matrix) of the sampled state time course. Other states have
            uniform probability.
        n_batches : int, optional
            Number of batches used to set each candidate's initial
            parameters, :code:`None` for the whole dataset (which is held
            in memory). With more batches the candidates differ less.
        kwargs : keyword arguments, optional
            Keyword arguments for :code:`fit`, e.g. :code:`n_kl_annealing_epochs`
            for models with KL annealing.

        Returns
        -------
        history : dict
            The training history of the best initialization.
        """
        self._check_supported(
            self._supports_random_state_time_course_initialization,
            "random state time course",
        )
        n_epochs, n_init, take = self._initialization_settings(n_epochs, n_init, take)
        if not n_init:
            return _skip_initialization()

        _logger.info("Random state time course initialization")
        dataset = self._initialization_dataset(training_data, take)
        candidates = []
        for n in range(n_init):
            parameters = self._estimate_state_parameters(dataset, stay_prob, n_batches)
            setup = lambda p=parameters: self._set_estimated_parameters(p)
            candidates.append((str(n), dataset, setup))
        return self._run_multistart(candidates, n_epochs, **kwargs)

    def _estimate_state_parameters(
        self, dataset: tf.data.Dataset, stay_prob: float, n_batches: Optional[int]
    ) -> Any:
        """Observation model parameters estimated from the data a sampled
        state time course assigns to each state.

        A state time course is sampled for each batch and the samples
        assigned to each state are pooled over batches before the parameters
        are estimated. Each state in the state time course covers
        :code:`input_sequence_length // sequence_length` samples (the window
        size for HMM-Dirichlet, otherwise one).

        Parameters
        ----------
        dataset : tf.data.Dataset
            Shuffled dataset to take batches from.
        stay_prob : float
            Stay probability of the sampled state time course.
        n_batches : int or None
            Number of batches to use, :code:`None` for the whole dataset.

        Returns
        -------
        parameters
            Output of :meth:`_estimate_parameters`.
        """
        n_states = self._n_states
        samples_per_state = (
            self.keras_model.input_sequence_length // self.config.sequence_length
        )
        chain = HMM(trans_prob="uniform", stay_prob=stay_prob, n_states=n_states)
        if n_batches is not None:
            dataset = dataset.take(n_batches)
        batches = [[] for _ in range(n_states)]
        for batch in dataset:
            data = np.concatenate(batch["data"])
            states = chain.generate_states(data.shape[0] // samples_per_state)
            labels = np.repeat(np.argmax(states, axis=1), samples_per_state)
            for k in range(n_states):
                batches[k].append(data[labels == k])
        samples = [np.concatenate(b) if b else np.empty((0, 1)) for b in batches]
        n_samples = min(s.shape[0] for s in samples)
        if n_samples < self._min_state_samples:
            raise ValueError(
                f"A state was assigned {n_samples} samples, fewer than the "
                f"{self._min_state_samples} needed to estimate its parameters "
                f"with {self.config.n_channels} channels. Increase n_batches, "
                "batch_size or sequence_length."
            )
        return self._estimate_parameters(samples)

    def nfindr_initialization(
        self,
        training_data: TrainingData,
        n_epochs: Optional[int] = None,
        n_init: Optional[int] = None,
        take: Optional[float] = None,
        window_length: int = 20,
        n_restarts: int = 10,
        n_batches: Optional[int] = N_ESTIMATION_BATCHES,
        **kwargs,
    ) -> Optional[dict]:
        """N-FINDR initialization.

        For models whose covariance at each time point is a sum-to-one
        mixture of the mode covariances (e.g. DyNeMo and DIVE's group
        covariances), the second moment of a short window of data is also a
        mixture, so the windows lie in a simplex whose vertices are the mode
        covariances. The mode covariances are set to the vertices found with
        N-FINDR
        (:func:`~osl_dynamics.models.base.nfindr.nfindr_covariances`) and
        the model is then trained for a few epochs with different random
        subsets of the training dataset, each starting from these
        covariances. The best model is kept and a later :code:`reset()`
        returns to the N-FINDR covariances.

        Assumes zero-mean data (the means are not initialized). If the
        covariances are not learned or :code:`initial_covariances` were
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
            the whole dataset (after :code:`take`). The upper triangle of
            the covariance of each window is held in memory.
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
        training_data: TrainingData,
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
        datasets = self.make_dataset(
            training_data, shuffle=True, drop_last_batch=self.is_multi_gpu
        )

        if n_init > len(datasets):
            raise ValueError(
                f"n_init ({n_init}) can't be greater than the number of "
                f"sessions in the training data ({len(datasets)})."
            )

        # Pick n_init subjects at random
        subjects = np.random.choice(len(datasets), n_init, replace=False)
        candidates = [(f"subject {s}", datasets[s], None) for s in subjects]
        return self._run_multistart(candidates, n_epochs, **kwargs)


def _skip_initialization() -> None:
    _logger.info("Number of initializations was set to zero. Skipping initialization.")
