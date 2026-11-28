"""Hidden Markov Model (HMM) with a Multivariate Normal observation model.

See the :doc:`documentation </user_guide/models/hmm>` for a description of this model.

References
----------
- D. Vidaurre, et al., "Spectrally resolved fast transient brain states in
  electrophysiological data". `Neuroimage 126, 81-95 (2016)
  <https://www.sciencedirect.com/science/article/pii/S1053811915010691>`_.
- D. Vidaurre, et al., "Discovering dynamic brain networks from big data in
  rest and task". `Neuroimage 180, 646-656 (2018)
  <https://www.sciencedirect.com/science/article/pii/S1053811917305487>`_.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

from osl_dynamics.analysis.post_hoc import hmm_dual_estimation
from osl_dynamics.inference.layers import MVNLayer
from osl_dynamics.models.base import (
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
    ConfigBase,
)
from osl_dynamics.models.configs import MVN_PARAMETERS, MVNConfig, add_parameters
from osl_dynamics.models.markov_base import (
    MARKOV_PARAMETERS,
    MarkovConfig,
    MarkovModelBase,
    MarkovNetworkBase,
)
from osl_dynamics.models.observation import MVNMixin


@add_parameters(
    MVN_PARAMETERS, MARKOV_PARAMETERS, INITIALIZATION_PARAMETERS, TRAINING_PARAMETERS
)
@dataclass
class Config(ConfigBase, MarkovConfig, MVNConfig):
    """Settings for the HMM.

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

    # Initialization
    init_method: str = "random_state_time_course"
    n_init: int = 3
    n_init_epochs: int = 1
    init_take: float = 1.0

    def __post_init__(self) -> None:
        self.validate_mvn_parameters()
        self.validate_markov_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()


class Network(MarkovNetworkBase):
    """Keras network for the HMM.

    Parameters
    ----------
    config : osl_dynamics.models.hmm.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = MVNLayer(
            config.n_states,
            config.n_channels,
            config.learn_means,
            config.learn_covariances,
            config.initial_means,
            config.initial_covariances,
            config.covariances_epsilon,
            config.diagonal_covariances,
            config.means_regularizer,
            config.covariances_regularizer,
            name="obs_model",
        )


class Model(MVNMixin, MarkovModelBase):
    """HMM.

    Parameters
    ----------
    config : osl_dynamics.models.hmm.Config
    """

    config_type = Config
    network_type = Network

    def dual_estimation(
        self,
        training_data,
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
            Session-specific means. Shape is (n_sessions, n_states, n_channels).
        covariances : np.ndarray
            Session-specific covariances.
            Shape is (n_sessions, n_states, n_channels, n_channels).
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
                subject_data = []
                for batch in d:
                    subject_data.append(np.concatenate(batch["data"]))
                data.append(np.concatenate(subject_data))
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
        training_data,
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

        def outputs(data):
            gamma = self.get_gamma(data, concatenate=True, verbose=0)
            return gamma, self.get_means(), self.get_covariances()

        results = self._refit_sessions(
            training_data,
            freeze=["markov_chain"],
            outputs=outputs,
            desc="Fine tuning",
            epochs=n_epochs,
            learning_rate=learning_rate,
        )
        gamma, means, covariances = zip(*results)
        return list(gamma), np.array(means), np.array(covariances)
