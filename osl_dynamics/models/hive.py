"""HMM with Integrated Variability Estimation (HIVE).

See the :doc:`documentation </user_guide/models/hive>` for a description of this model.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import tensorflow as tf

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import SessionMVNLayer
from osl_dynamics.models.base import (
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
    ConfigBase,
    kl_annealing_schedule,
)
from osl_dynamics.models.configs import (
    KL_ANNEALING_PARAMETERS,
    MVN_PARAMETERS,
    SESSION_PARAMETERS,
    KLAnnealingConfig,
    MVNConfig,
    SessionConfig,
    add_parameters,
)
from osl_dynamics.models.markov_base import (
    MARKOV_PARAMETERS,
    MarkovConfig,
    MarkovModelBase,
    MarkovNetworkBase,
)
from osl_dynamics.models.observation import SessionMVNMixin


@add_parameters(
    SESSION_PARAMETERS,
    MVN_PARAMETERS,
    MARKOV_PARAMETERS,
    KL_ANNEALING_PARAMETERS,
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
)
@dataclass
class Config(ConfigBase, MarkovConfig, KLAnnealingConfig, SessionConfig, MVNConfig):
    """Settings for HIVE.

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

    model_name: str = "HIVE"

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
        self.validate_session_parameters()
        self.validate_kl_annealing_parameters()


class Network(MarkovNetworkBase):
    """Keras network for HIVE.

    The observation model has session-specific means and covariances. The
    KL loss is the KL divergence of the magnitudes of the session deviations.

    Parameters
    ----------
    config : osl_dynamics.models.hive.Config
    """

    loss_names = ("ll_loss", "kl_loss")
    jit_compile_setting = False

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = SessionMVNLayer(
            config.n_states,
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

    def log_likelihood(self, inputs: dict, training: bool = False) -> tf.Tensor:
        """Log-likelihood of each state.

        Session-specific parameters are used if the inputs have a
        :code:`session_id`, otherwise the group parameters are used.

        Parameters
        ----------
        inputs : dict
            Batch with :code:`data` and optionally :code:`session_id`.
        training : bool, optional
            Training mode.

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length, n_states).
        """
        if "session_id" not in inputs:
            return ops.mvn_log_prob_per_state(
                inputs["data"],
                self.obs_model.means.value(),
                self.obs_model.covariances.value(),
            )
        ll, _ = self._log_likelihood_and_kl(inputs, training)
        return ll

    def _log_likelihood_and_kl(self, inputs: dict, training: bool) -> Tuple[tf.Tensor, list]:
        means, covariances, kl = self.obs_model.session_parameters(training=training)
        session_id = tf.cast(inputs["session_id"][:, 0], tf.int32)
        ll = ops.mvn_log_prob_per_state(
            inputs["data"],
            tf.gather(means, session_id),
            tf.gather(covariances, session_id),
        )
        return ll, kl

    def call(self, inputs: dict, training: bool = False) -> dict:
        ll, kl = self._log_likelihood_and_kl(inputs, training)
        outputs = self.markov_outputs(ll)
        kl_loss = tf.add_n(kl) if kl else tf.constant(0.0)
        outputs["kl_loss"] = self.anneal(kl_loss, training)
        return outputs


class Model(SessionMVNMixin, MarkovModelBase):
    """HIVE.

    Parameters
    ----------
    config : osl_dynamics.models.hive.Config
    """

    config_type = Config
    network_type = Network

    def _schedules(
        self,
        epochs: int,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
        kl_annealing: Optional[bool] = None,
        n_kl_annealing_epochs: Optional[int] = None,
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        """Values to set at the start of each epoch in :code:`fit`.

        :code:`kl_annealing` and :code:`n_kl_annealing_epochs` override the
        config.
        """
        values = super()._schedules(epochs, learning_rate, learning_rate_decay)
        values["kl_factor"], _ = kl_annealing_schedule(
            self.network, self.config, kl_annealing, n_kl_annealing_epochs
        )
        return values
