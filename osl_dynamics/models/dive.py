"""DyNeMo with Integrated Variability Estimation (DIVE).

DyNeMo with session-specific means and covariances.
"""

from dataclasses import dataclass
from typing import Tuple

import tensorflow as tf

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import SessionMVNLayer
from osl_dynamics.models import dynemo
from osl_dynamics.models.base import INITIALIZATION_PARAMETERS, TRAINING_PARAMETERS
from osl_dynamics.models.configs import (
    MVN_PARAMETERS,
    RNN_PARAMETERS,
    SESSION_PARAMETERS,
    SessionConfig,
    add_parameters,
)
from osl_dynamics.models.observation import SessionMVNMixin
from osl_dynamics.models.variational_base import (
    ALPHA_TEMPERATURE_PARAMETERS,
    VARIATIONAL_PARAMETERS,
    VariationalModelBase,
)


@add_parameters(
    RNN_PARAMETERS,
    ALPHA_TEMPERATURE_PARAMETERS,
    SESSION_PARAMETERS,
    MVN_PARAMETERS,
    VARIATIONAL_PARAMETERS,
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
)
@dataclass
class Config(dynemo.Config, SessionConfig):
    """Settings for DIVE.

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


class Network(dynemo.Network):
    """Keras network for DIVE.

    The observation model has session-specific means and covariances. The KL
    divergence of the magnitudes of the session deviations is added to the
    KL loss.

    Parameters
    ----------
    config : osl_dynamics.models.dive.Config
    """

    def make_obs_model(self, config: Config) -> SessionMVNLayer:
        return SessionMVNLayer(
            config.n_modes,
            config.n_channels,
            config.session_labels,
            config.embeddings_dim,
            config.spatial_embeddings_dim,
            config.unit_norm_embeddings,
            config.learn_means,
            config.learn_covariances,
            config.initial_means,
            config.initial_covariances,
            config.covariances_epsilon,
            config.means_regularizer,
            config.covariances_regularizer,
            config.deviation_kwargs(),
            name="obs_model",
        )

    def example_inputs(self) -> dict:
        inputs = super().example_inputs()
        inputs["session_id"] = tf.zeros((1, self.input_sequence_length), dtype=tf.int32)
        return inputs

    def mixture_log_likelihood(
        self, inputs: dict, alpha: tf.Tensor, training: bool
    ) -> Tuple[tf.Tensor, list]:
        means, covariances, kl = self.obs_model.session_parameters(training=training)
        session_id = tf.cast(inputs["session_id"][:, 0], tf.int32)
        m = tf.einsum("btj,bjc->btc", alpha, tf.gather(means, session_id))
        C = tf.einsum("btj,bjkl->btkl", alpha, tf.gather(covariances, session_id))
        return ops.mvn_log_prob(inputs["data"], m, C), kl


class Model(SessionMVNMixin, VariationalModelBase):
    """DIVE.

    Parameters
    ----------
    config : osl_dynamics.models.dive.Config
    """

    config_type = Config
    network_type = Network

    @property
    def _supports_nfindr_initialization(self) -> bool:
        return True
