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
from osl_dynamics.models.base.configs import (
    document_parameters,
)


@document_parameters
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


class KerasModel(dynemo.KerasModel):
    """Keras model for SC-DyNeMo.

    Parameters
    ----------
    config : osl_dynamics.models.scdynemo.Config
    """

    def make_obs_model(self, config: Config) -> MixtureMVNLayer:
        covariances = OscillatorCovarianceMatricesLayer(
            config.n_modes,
            config.n_channels,
            sampling_frequency=config.sampling_frequency,
            frequency_range=config.frequency_range,
            learn=config.learn_covariances,
            epsilon=config.covariances_epsilon,
            name="covariances",
        )
        return MixtureMVNLayer(
            config.n_modes,
            config.n_channels,
            learn_means=config.learn_means,
            learn_covariances=config.learn_covariances,
            initial_means=config.initial_means,
            means_regularizer=config.means_regularizer,
            covariances_layer=covariances,
            name="obs_model",
        )


class Model(dynemo.Model):
    """SC-DyNeMo.

    :code:`set_regularizers` only sets a regularizer for the means.

    Parameters
    ----------
    config : osl_dynamics.models.scdynemo.Config
    """

    config_type = Config
    keras_model_type = KerasModel
    _covariances_prior = False
    _supports_feature_initialization = False
    _supports_nfindr_initialization = False

    def get_amplitudes(self) -> np.ndarray:
        """Oscillator amplitudes. Shape is (n_modes, 1)."""
        return self.keras_model.obs_model.covariances.amplitudes.value().numpy()

    def get_frequencies(self) -> np.ndarray:
        """Oscillator frequencies in Hz. Shape is (n_modes, 1)."""
        return self.keras_model.obs_model.covariances.frequencies.value().numpy()

    def get_variances(self) -> np.ndarray:
        """Variances added to the diagonal. Shape is (n_modes, 1, 1)."""
        variances = self.keras_model.obs_model.covariances.variances.value()
        return tf.nn.softplus(variances).numpy()

    def get_oscillator_parameters(self) -> Dict[str, np.ndarray]:
        """Oscillator amplitudes, frequencies and variances."""
        return {
            "amplitudes": self.get_amplitudes(),
            "frequencies": self.get_frequencies(),
            "variances": self.get_variances(),
        }
