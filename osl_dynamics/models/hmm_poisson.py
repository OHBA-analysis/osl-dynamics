r"""Hidden Markov Model (HMM) with a Poisson observation model.

An :mod:`HMM <osl_dynamics.models.hmm>` for count data, e.g. the number of
spikes in each time bin. Each state has a rate, :math:`\lambda_{kc}`, for
each channel and the channels are independent given the state:

.. math::
    p(x_t | s_t = k) = \prod_c \mathrm{Poisson}(x_{tc} | \lambda_{kc}).

The temporal model (a transition probability matrix) and the training are the
same as the HMM's. The rates are returned by
:meth:`~osl_dynamics.models.hmm_poisson.Model.get_rates`.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from osl_dynamics.inference.layers import PoissonLayer
from osl_dynamics.models.base.configs import (
    ConfigBase,
    MarkovConfig,
    document_parameters,
)
from osl_dynamics.models.base.markov import (
    MarkovKerasModelBase,
    MarkovModelBase,
)


@document_parameters
@dataclass
class Config(ConfigBase, MarkovConfig):
    """Settings for HMM-Poisson.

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
    learn_log_rates : bool
        Should we make the log-rates trainable?
    initial_log_rates : np.ndarray or str, optional
        Initialization for the log-rates. Shape must be (n_states, n_channels).
        A str is a path to a :code:`.npy` file.
    """

    model_name: str = "HMM-Poisson"

    learn_log_rates: bool = None
    initial_log_rates: np.ndarray = None

    init_method: str = "random_state_time_course"
    n_init: int = 3
    n_init_epochs: int = 1

    def __post_init__(self) -> None:
        self.load_arrays()
        if self.learn_log_rates is None:
            raise ValueError("learn_log_rates must be passed.")
        self.validate_markov_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()


class KerasModel(MarkovKerasModelBase):
    """Keras model for HMM-Poisson.

    The observation model, :code:`obs_model`, gives the Poisson
    log-likelihood of each state. The rest of the model is in
    :class:`~osl_dynamics.models.base.markov.MarkovKerasModelBase`.

    Parameters
    ----------
    config : osl_dynamics.models.hmm_poisson.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = PoissonLayer(
            config.n_states,
            config.n_channels,
            learn_log_rates=config.learn_log_rates,
            initial_log_rates=config.initial_log_rates,
            name="obs_model",
        )


class Model(MarkovModelBase):
    """Hidden Markov Model with a Poisson observation model.

    See :mod:`osl_dynamics.models.hmm_poisson` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.hmm_poisson.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.train(data)
        gamma = model.get_gamma(data)
        rates = model.get_rates()
    """

    config_type = Config
    keras_model_type = KerasModel
    _supports_random_state_time_course_initialization = True

    def get_log_rates(self) -> np.ndarray:
        """Get the log-rates.

        Returns
        -------
        log_rates : np.ndarray
            Logarithm of the rate of each state and channel.
            Shape is (n_states, n_channels).
        """
        return self.keras_model.obs_model.log_rates.value().numpy()

    def get_rates(self) -> np.ndarray:
        """Get the rates.

        Returns
        -------
        rates : np.ndarray
            Rate of each state and channel. Shape is (n_states, n_channels).
        """
        return np.exp(self.get_log_rates())

    def get_observation_model_parameters(self) -> np.ndarray:
        """Get the log-rates.

        Returns
        -------
        log_rates : np.ndarray
            Logarithm of the rate of each state and channel.
            Shape is (n_states, n_channels).
        """
        return self.get_log_rates()

    def set_log_rates(
        self, log_rates: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the log-rates.

        Parameters
        ----------
        log_rates : np.ndarray
            Log-rates. Shape is (n_states, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.keras_model.obs_model.log_rates.assign(log_rates, update_initializer)

    def set_rates(
        self, rates: np.ndarray, epsilon: float = 1e-6, update_initializer: bool = True
    ) -> None:
        """Set the rates.

        Parameters
        ----------
        rates : np.ndarray
            Rates. Shape is (n_states, n_channels).
        epsilon : float, optional
            Value added to the rates before taking the log.
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.set_log_rates(np.log(rates + epsilon), update_initializer)

    def set_observation_model_parameters(
        self, log_rates: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the log-rates.

        Parameters
        ----------
        log_rates : np.ndarray
            Log-rates. Shape is (n_states, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.set_log_rates(log_rates, update_initializer)

    def _estimate_parameters(self, samples: List[np.ndarray]) -> np.ndarray:
        """Mean counts of each state's samples."""
        return np.stack([np.mean(x, axis=0) for x in samples])

    def _set_estimated_parameters(self, parameters: np.ndarray) -> None:
        if self.config.learn_log_rates:
            self.set_rates(np.maximum(parameters, 1e-6).astype(np.float32))
