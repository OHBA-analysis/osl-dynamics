"""DyNeMo with Integrated Variability Estimation (DIVE).

DyNeMo with session-specific means and covariances.
"""

from dataclasses import dataclass
from typing import Tuple

import tensorflow as tf

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import SessionMVNLayer
from osl_dynamics.models import dynemo
from osl_dynamics.models.base.configs import (
    SessionConfig,
    document_parameters,
)
from osl_dynamics.models.base.observation import SessionMVNMixin
from osl_dynamics.models.base.variational import VariationalModelBase


@document_parameters
@dataclass
class Config(dynemo.Config, SessionConfig):
    """Settings for DIVE.

    The default initialization is :code:`init_method='random_subset'`
    with :code:`n_init=5` and :code:`n_init_epochs=2`.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_modes : int
        Number of modes.
    n_channels : int
        Number of channels.
    sequence_length : int
        Length of the sequences passed to the model.
    """

    model_name: str = "DIVE"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_session_parameters()


class KerasModel(dynemo.KerasModel):
    """Keras model for DIVE.

    The observation model has session-specific means and covariances. The KL
    divergence of the magnitudes of the session deviations is added to the
    KL loss.

    Parameters
    ----------
    config : osl_dynamics.models.dive.Config
    """

    session_inputs = True

    def make_obs_model(self) -> SessionMVNLayer:
        config = self.config
        return SessionMVNLayer(
            config.n_modes, **config.session_mvn_kwargs(), name="obs_model"
        )

    def _log_likelihood_and_kl(
        self, inputs: dict, alpha: tf.Tensor, training: bool
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        means, covariances, kl = self.obs_model.batch_parameters(inputs, training)
        m = tf.einsum("btj,bjc->btc", alpha, means)
        C = tf.einsum("btj,bjkl->btkl", alpha, covariances)
        return ops.mvn_log_prob(inputs["data"], m, C), kl


class Model(SessionMVNMixin, VariationalModelBase):
    """DIVE.

    Parameters
    ----------
    config : osl_dynamics.models.dive.Config
    """

    config_type = Config
    keras_model_type = KerasModel

    _supports_nfindr_initialization = True
