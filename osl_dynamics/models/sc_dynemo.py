"""Single-channel Dynamic Network Modes (SC-DyNeMo).

DyNeMo for time-delay embedded data from a single channel, where the
covariance of each mode is that of an oscillator.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import tensorflow as tf

from osl_dynamics.inference.layers import (
    MixtureMVNLayer,
    OscillatorCovarianceMatricesLayer,
)
from osl_dynamics.models import dynemo
from osl_dynamics.models.base import INITIALIZATION_PARAMETERS, TRAINING_PARAMETERS
from osl_dynamics.models.configs import MVN_PARAMETERS, RNN_PARAMETERS, add_parameters
from osl_dynamics.models.variational_base import (
    ALPHA_TEMPERATURE_PARAMETERS,
    VARIATIONAL_PARAMETERS,
)


@add_parameters(
    RNN_PARAMETERS,
    ALPHA_TEMPERATURE_PARAMETERS,
    MVN_PARAMETERS,
    VARIATIONAL_PARAMETERS,
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
)
@dataclass
class Config(dynemo.Config):
    """Settings for SC-DyNeMo.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_modes : int
        Number of modes.
    n_channels : int
        Number of channels (time-delay embeddings).
    sequence_length : int
        Length of the sequences passed to the model.
    sampling_frequency : float
        Sampling frequency of the data in Hz.
    frequency_range : list
        Range of the initial oscillator frequencies in Hz.
    """

    model_name: str = "SC-DyNeMo"

    sampling_frequency: float = None
    frequency_range: list = None


class Network(dynemo.Network):
    """Keras network for SC-DyNeMo.

    Parameters
    ----------
    config : osl_dynamics.models.sc_dynemo.Config
    """

    def make_obs_model(self, config: Config) -> MixtureMVNLayer:
        covariances = OscillatorCovarianceMatricesLayer(
            config.n_modes,
            config.n_channels,
            config.sampling_frequency,
            config.frequency_range,
            config.learn_covariances,
            config.covariances_epsilon,
            name="covariances",
        )
        return MixtureMVNLayer(
            config.n_modes,
            config.n_channels,
            config.learn_means,
            config.learn_covariances,
            config.initial_means,
            means_regularizer=config.means_regularizer,
            covariances_layer=covariances,
            name="obs_model",
        )


class Model(dynemo.Model):
    """SC-DyNeMo.

    :code:`set_regularizers` only sets a regularizer for the means.

    Parameters
    ----------
    config : osl_dynamics.models.sc_dynemo.Config
    """

    config_type = Config
    network_type = Network
    _covariances_prior = False

    @property
    def _supports_feature_initialization(self) -> bool:
        return False

    @property
    def _supports_nfindr_initialization(self) -> bool:
        return False

    def get_amplitudes(self) -> np.ndarray:
        """Oscillator amplitudes. Shape is (n_modes, 1)."""
        return self.network.obs_model.covariances.amplitudes.value().numpy()

    def get_frequencies(self) -> np.ndarray:
        """Oscillator frequencies in Hz. Shape is (n_modes, 1)."""
        return self.network.obs_model.covariances.frequencies.value().numpy()

    def get_variances(self) -> np.ndarray:
        """Variances added to the diagonal. Shape is (n_modes, 1, 1)."""
        variances = self.network.obs_model.covariances.variances.value()
        return tf.nn.softplus(variances).numpy()

    def get_oscillator_parameters(self) -> Dict[str, np.ndarray]:
        """Oscillator amplitudes, frequencies and variances."""
        return {
            "amplitudes": self.get_amplitudes(),
            "frequencies": self.get_frequencies(),
            "variances": self.get_variances(),
        }
