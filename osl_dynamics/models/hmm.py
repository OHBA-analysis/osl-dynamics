r"""Hidden Markov Model (HMM) with a Multivariate Normal observation model.

The HMM describes a time series as a sequence of visits to a small number of
hidden states. One state is active at each time point and each state has a
mean and covariance, which describe the data while the state is active:

.. math::
    p(x_t | s_t = k) = \mathcal{N}(m_k, C_k).

A transition probability matrix governs the order of the states: the
probability of the next state depends only on the current state.

Training infers the probability of each state at each time point
(:meth:`~osl_dynamics.models.hmm.Model.get_gamma`) and learns the state means
and covariances and the transition probability matrix. For each batch of
sequences, the Baum-Welch algorithm calculates the posterior of the states,
the means and covariances take a gradient step and the transition
probability matrix is updated with an exponential moving average.

See the :doc:`documentation </user_guide/models/hmm>` for a full description
of this model.

References
----------
- D Vidaurre, et al., Spectrally resolved fast transient brain states in
  electrophysiological data. `NeuroImage, 2016
  <https://www.sciencedirect.com/science/article/pii/S1053811915010691>`_.
- D Vidaurre, et al., Discovering dynamic brain networks from big data in
  rest and task. `NeuroImage, 2018
  <https://www.sciencedirect.com/science/article/pii/S1053811917305487>`_.
- C Gohil, et al., osl-dynamics, a toolbox for modeling fast dynamic brain
  activity. `eLife, 2024 <https://elifesciences.org/articles/91949>`_.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

from osl_dynamics.analysis.post_hoc import hmm_dual_estimation
from osl_dynamics.data import TrainingData
from osl_dynamics.inference.layers import MVNLayer
from osl_dynamics.models.base.configs import (
    ConfigBase,
    MVNConfig,
    MarkovConfig,
    document_parameters,
)
from osl_dynamics.models.base.markov import (
    MarkovKerasModelBase,
    MarkovModelBase,
)
from osl_dynamics.models.base.observation import MVNMixin


@document_parameters
@dataclass
class Config(ConfigBase, MarkovConfig, MVNConfig):
    """Settings for the HMM.

    The default initialization is :code:`init_method='random_state_time_course'`
    with :code:`n_init=3` and :code:`n_init_epochs=1`.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_states : int
        Number of states.
    n_channels : int
        Number of channels.
    sequence_length : int
        Length of the sequences passed to the model.
    """

    model_name: str = "HMM"

    init_method: str = "random_state_time_course"
    n_init: int = 3
    n_init_epochs: int = 1

    def __post_init__(self) -> None:
        self.load_arrays()
        self.validate_mvn_parameters()
        self.validate_markov_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()


class KerasModel(MarkovKerasModelBase):
    """Keras model for the HMM.

    The observation model, :code:`obs_model`, gives the log-likelihood of
    each state. The rest of the model is in
    :class:`~osl_dynamics.models.base.markov.MarkovKerasModelBase`:
    :code:`markov_chain` calculates the posterior of the states with the
    Baum-Welch algorithm, the loss is the negative expected log-likelihood,
    and the transition probabilities are updated with an exponential moving
    average after each training step.

    Parameters
    ----------
    config : osl_dynamics.models.hmm.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = MVNLayer(
            config.n_states, **config.mvn_kwargs(), name="obs_model"
        )


class Model(MVNMixin, MarkovModelBase):
    """Hidden Markov Model with a multivariate normal observation model.

    See :mod:`osl_dynamics.models.hmm` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.hmm.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.train(data)
        gamma = model.get_gamma(data)
        means, covariances = model.get_observation_model_parameters()
    """

    config_type = Config
    keras_model_type = KerasModel

    def dual_estimation(
        self,
        training_data: TrainingData,
        gamma: Optional[Union[List[np.ndarray], np.ndarray]] = None,
        concatenate: bool = False,
        n_jobs: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dual estimation to get session-specific observation model parameters.

        This function is the wrapper for the :code:`hmm_dual_estimation` function.

        Here, we estimate the state means and covariances for sessions
        with the posterior distribution of the states held fixed.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or list of tf.data.Dataset
            Prepared training data object.
        gamma : list of np.ndarray, optional
            Marginal posterior of the states. Shape is
            (n_sessions, n_samples, n_states). Calculated with
            :code:`get_gamma` if not passed.
        concatenate : bool, optional
            Should we concatenate the data across sessions?
        n_jobs : int, optional
            Number of jobs to run in parallel.

        Returns
        -------
        means : np.ndarray
            Session-specific means. Shape is (n_sessions, n_states, n_channels),
            or (n_states, n_channels) for one session.
        covariances : np.ndarray
            Session-specific covariances.
            Shape is (n_sessions, n_states, n_channels, n_channels), or
            (n_states, n_channels, n_channels) for one session.
            When ``config.diagonal_covariances=True``, the matrices are
            diagonal (zeros off-diagonal) and encode per-channel variances only.
        """
        if gamma is None:
            gamma = self.get_gamma(training_data, concatenate=concatenate)

        if isinstance(gamma, np.ndarray):
            gamma = [gamma]

        # Get the session-specific data
        if isinstance(training_data, list):
            data = []
            for d in training_data:
                batches = [np.concatenate(batch["data"]) for batch in d]
                data.append(np.concatenate(batches))
        else:
            data = training_data.time_series(prepared=True, concatenate=concatenate)

        if isinstance(data, np.ndarray):
            data = [data]

        # Make sure the data and gamma have the same number of samples
        data = [d[: g.shape[0]] for d, g in zip(data, gamma)]

        # Estimate session-specific observation model parameters
        means, covariances = hmm_dual_estimation(
            data,
            gamma,
            zero_mean=(not self.config.learn_means),
            diagonal_covariances=self.config.diagonal_covariances,
            eps=self.config.covariances_epsilon,
            n_jobs=n_jobs,
        )

        return means, covariances

    def fine_tuning(
        self,
        training_data: TrainingData,
        n_epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """Fine tune the model for each session.

        The state probabilities and observation model are trained on the data
        from each session with the transition probability matrix held fixed.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data
            Training data.
        n_epochs : int, optional
            Number of epochs. Defaults to :code:`config.n_epochs`.
        learning_rate : float, optional
            Learning rate. Defaults to :code:`config.learning_rate`.

        Returns
        -------
        gamma : list of np.ndarray
            Session-specific marginal posterior of the states.
            Each element has shape (n_samples, n_states).
        means : np.ndarray
            Session-specific means. Shape is (n_sessions, n_states, n_channels).
        covariances : np.ndarray
            Session-specific covariances.
            Shape is (n_sessions, n_states, n_channels, n_channels).
        """

        def session_result(data):
            gamma = self.get_gamma(data, concatenate=True, verbose=0)
            return gamma, self.get_means(), self.get_covariances()

        results = self._refit_sessions(
            training_data,
            freeze=["markov_chain"],
            session_result=session_result,
            desc="Fine tuning",
            epochs=n_epochs,
            learning_rate=learning_rate,
        )
        gamma, means, covariances = zip(*results)
        return list(gamma), np.array(means), np.array(covariances)
