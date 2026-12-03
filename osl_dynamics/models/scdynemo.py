r"""Single-channel Dynamic Network Modes (SC-DyNeMo).

:mod:`DyNeMo <osl_dynamics.models.dynemo>` for time-delay embedded data from
a single channel. Each mode is an oscillator with an amplitude, :math:`a_j`,
and a frequency, :math:`f_j`. Its covariance is that of a time-delay embedded
sinusoid, plus a variance, :math:`\sigma^2_j`, on the diagonal:

.. math::
    (D_j)_{lm} = \frac{a_j^2}{2} \cos(2 \pi f_j \tau_{lm})
    + \sigma^2_j \delta_{lm},

where :math:`\tau_{lm}` is the time between lags :math:`l` and :math:`m`. The
mixing coefficients (:meth:`~osl_dynamics.models.scdynemo.Model.get_alpha`)
describe when each oscillation is present, and the amplitudes, frequencies
and variances are returned by
:meth:`~osl_dynamics.models.scdynemo.Model.get_oscillator_parameters`.

The temporal model and the training are the same as DyNeMo's.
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

    The default initialization is :code:`init_method='random_subset'`
    with :code:`n_init=5` and :code:`n_init_epochs=2`.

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

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sampling_frequency is None or self.frequency_range is None:
            raise ValueError("sampling_frequency and frequency_range must be passed.")
        if (
            self.initial_covariances is not None
            or self.covariances_regularizer is not None
            or self.diagonal_covariances
        ):
            raise ValueError(
                "initial_covariances, covariances_regularizer and "
                "diagonal_covariances can't be used with SC-DyNeMo. The "
                "covariances are calculated from the oscillator parameters."
            )


class KerasModel(dynemo.KerasModel):
    """Keras model for SC-DyNeMo.

    Parameters
    ----------
    config : osl_dynamics.models.scdynemo.Config
    """

    def make_obs_model(self) -> MixtureMVNLayer:
        config = self.config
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
    """Single-channel Dynamic Network Modes.

    See :mod:`osl_dynamics.models.scdynemo` for a description of the model.

    :code:`set_regularizers` only sets a regularizer for the means.

    Parameters
    ----------
    config : osl_dynamics.models.scdynemo.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.train(data)
        alpha = model.get_alpha(data)
        parameters = model.get_oscillator_parameters()
    """

    config_type = Config
    keras_model_type = KerasModel
    _covariances_prior = False
    _supports_random_state_time_course_initialization = False
    _supports_nfindr_initialization = False

    def set_covariances(
        self, covariances: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Not available: the covariances are calculated from the oscillator
        parameters.

        Parameters
        ----------
        covariances : np.ndarray
            Not used.
        update_initializer : bool, optional
            Not used.
        """
        raise NotImplementedError(
            "The covariances of SC-DyNeMo are calculated from the oscillator "
            "parameters and can't be set."
        )

    def get_amplitudes(self) -> np.ndarray:
        """Get the oscillator amplitudes.

        Returns
        -------
        amplitudes : np.ndarray
            Amplitude of each mode. Shape is (n_modes, 1).
        """
        return self.keras_model.obs_model.covariances.amplitudes.value().numpy()

    def get_frequencies(self) -> np.ndarray:
        """Get the oscillator frequencies.

        Returns
        -------
        frequencies : np.ndarray
            Frequency of each mode in Hz. Shape is (n_modes, 1).
        """
        return self.keras_model.obs_model.covariances.oscillator_frequencies().numpy()

    def get_variances(self) -> np.ndarray:
        """Get the variances added to the diagonal of the covariances.

        Returns
        -------
        variances : np.ndarray
            Variance of each mode. Shape is (n_modes, 1, 1).
        """
        variances = self.keras_model.obs_model.covariances.variances.value()
        return tf.nn.softplus(variances).numpy()

    def get_oscillator_parameters(self) -> Dict[str, np.ndarray]:
        """Get the oscillator amplitudes, frequencies and variances.

        Returns
        -------
        parameters : dict
            The arrays returned by :code:`get_amplitudes`,
            :code:`get_frequencies` and :code:`get_variances`, with keys
            :code:`'amplitudes'`, :code:`'frequencies'` and :code:`'variances'`.
        """
        return {
            "amplitudes": self.get_amplitudes(),
            "frequencies": self.get_frequencies(),
            "variances": self.get_variances(),
        }
