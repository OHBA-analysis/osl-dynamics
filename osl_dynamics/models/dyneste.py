"""Dynamic Network States (DyNeStE).

See the :doc:`documentation </user_guide/models/dyneste>` for a description of this model.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Literal, Optional, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from osl_dynamics.inference import ops, schedules
from osl_dynamics.inference.layers import MVNLayer, RNNLayer
from osl_dynamics.models.base import (
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
    ConfigBase,
)
from osl_dynamics.models.configs import (
    MVN_PARAMETERS,
    RNN_PARAMETERS,
    MVNConfig,
    RNNConfig,
    add_parameters,
)
from osl_dynamics.models.observation import MVNMixin
from osl_dynamics.models.variational_base import (
    VARIATIONAL_PARAMETERS,
    VariationalConfig,
    VariationalModelBase,
    VariationalNetworkBase,
)
from osl_dynamics.utils.progress import progress

GUMBEL_PARAMETERS = """
    gumbel_annealing : bool, optional
        Should we anneal the temperature of the Gumbel-Softmax distribution?
    gumbel_annealing_curve : str, optional
        Shape of the annealing curve. Either :code:`'linear'` or :code:`'exp'`.
    initial_gumbel_temperature : float, optional
        Initial temperature.
    final_gumbel_temperature : float, optional
        Final temperature.
    gumbel_annealing_slope : float, optional
        Slope of the annealing curve if :code:`gumbel_annealing_curve='exp'`.
    n_gumbel_annealing_epochs : int, optional
        Number of epochs over which the temperature decreases if
        :code:`gumbel_annealing_curve='linear'`.
"""


@add_parameters(
    RNN_PARAMETERS,
    GUMBEL_PARAMETERS,
    MVN_PARAMETERS,
    VARIATIONAL_PARAMETERS,
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
)
@dataclass
class Config(ConfigBase, VariationalConfig, RNNConfig, MVNConfig):
    """Settings for DyNeStE.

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

    model_name: str = "DyNeStE"

    # Gumbel-Softmax temperature
    gumbel_annealing: bool = False
    gumbel_annealing_curve: Literal["linear", "exp"] = None
    initial_gumbel_temperature: float = 1.0
    final_gumbel_temperature: float = 0.01
    gumbel_annealing_slope: float = None
    n_gumbel_annealing_epochs: int = None

    # Initialization
    init_method: str = "random_state_time_course"
    n_init: int = 3
    n_init_epochs: int = 1
    init_take: float = 1.0

    def __post_init__(self) -> None:
        self.validate_rnn_parameters()
        self.validate_mvn_parameters()
        self.validate_gumbel_annealing_parameters()
        self.validate_kl_annealing_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()

    def validate_gumbel_annealing_parameters(self) -> None:
        if not self.gumbel_annealing:
            return

        if self.gumbel_annealing_curve is None:
            raise ValueError(
                "If we are performing Gumbel-Softmax annealing, "
                "gumbel_annealing_curve must be passed."
            )

        if self.gumbel_annealing_curve not in ["linear", "exp"]:
            raise ValueError("gumbel_annealing_curve must be 'linear' or 'exp'.")

        if self.gumbel_annealing_curve == "exp":
            if self.gumbel_annealing_slope is None:
                raise ValueError(
                    "gumbel_annealing_slope must be passed if "
                    "gumbel_annealing_curve='exp'."
                )

            if self.gumbel_annealing_slope <= 0:
                raise ValueError("gumbel_annealing_slope must be positive.")

        if self.n_gumbel_annealing_epochs is None:
            raise ValueError(
                "If we are performing Gumbel-Softmax annealing, "
                "n_gumbel_annealing_epochs must be passed."
            )

        if self.n_gumbel_annealing_epochs < 1:
            raise ValueError("n_gumbel_annealing_epochs must be greater than zero.")


class Network(VariationalNetworkBase):
    """Keras network for DyNeStE.

    The inference network infers the logits, :code:`theta`, of the posterior
    distribution of the states. During training, the model network predicts
    the logits of the states at the next time point from samples of a
    Gumbel-Softmax distribution.

    Parameters
    ----------
    config : osl_dynamics.models.dyneste.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        logits = {"theta": (config.n_states, None)}
        self.inference_rnn = RNNLayer(
            **config.rnn_kwargs("inference"),
            outputs=logits,
            bidirectional=True,
            name="inference_rnn",
        )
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
        self.model_rnn = RNNLayer(
            **config.rnn_kwargs("model"), outputs=logits, name="model_rnn"
        )
        self.gumbel_temperature = self.add_weight(
            name="gumbel_temperature",
            shape=(),
            dtype="float32",
            initializer=tf.keras.initializers.Constant(
                config.initial_gumbel_temperature
            ),
            trainable=False,
        )

    def call(self, inputs: dict, training: bool = False) -> dict:
        config = self.config
        x = inputs["data"]

        # Posterior of the states
        theta = self.inference_rnn(x, training=training)["theta"]
        alpha = tf.nn.softmax(theta, axis=-1)
        if training:
            states = ops.sample_gumbel_softmax(theta, self.gumbel_temperature)
        else:
            states = tf.nn.softmax(theta / self.gumbel_temperature, axis=-1)

        # Expected log-likelihood
        ll = tf.reduce_sum(alpha * self.obs_model.log_likelihood(x), axis=-1)
        ll_loss = -ops.reduce_over_time(ll, config.loss_reduction)

        # Prior of the states
        model_theta = self.model_rnn(states, training=training)["theta"]
        kl_loss = ops.categorical_kl_divergence(
            theta, model_theta, config.loss_reduction
        )

        return {
            "ll_loss": ll_loss,
            "kl_loss": self.anneal(kl_loss, training),
            "theta": theta,
            "alpha": alpha,
        }


class Model(MVNMixin, VariationalModelBase):
    """DyNeStE.

    Parameters
    ----------
    config : osl_dynamics.models.dyneste.Config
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
        gumbel_annealing: Optional[bool] = None,
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        """Values to set at the start of each epoch in :code:`fit`.

        :code:`gumbel_annealing` overrides the config. Without annealing,
        the temperature is :code:`config.initial_gumbel_temperature`.
        """
        config = self.config
        values = super()._schedules(
            epochs,
            learning_rate,
            learning_rate_decay,
            kl_annealing,
            n_kl_annealing_epochs,
        )
        if gumbel_annealing is None:
            gumbel_annealing = config.gumbel_annealing
        if gumbel_annealing:
            temperature = lambda epoch: schedules.gumbel_temperature(
                epoch,
                config.gumbel_annealing_curve,
                config.initial_gumbel_temperature,
                config.final_gumbel_temperature,
                config.gumbel_annealing_slope,
                config.n_gumbel_annealing_epochs,
            )
        else:
            temperature = lambda epoch: config.initial_gumbel_temperature
        values["temperature"] = (self.network.gumbel_temperature, temperature)
        return values

    def sample_alpha(
        self, n_samples: int, states: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Sample state probabilities, :code:`alpha`, with the model network.

        Parameters
        ----------
        n_samples : int
            Number of samples to take.
        states : np.ndarray, optional
            One-hot state vectors to start the sampling with.
            Shape must be (sequence_length, n_states).

        Returns
        -------
        alpha : np.ndarray
            Sampled alpha. Shape is (n_samples, n_states).
        """
        n_states = self.config.n_states
        temperature = tf.cast(self.network.gumbel_temperature, tf.float32)

        # Gumbel noise used to sample the states
        gumbel_noise = tfp.distributions.Gumbel(loc=0, scale=1).sample(
            [n_samples, n_states]
        )

        if states is None:
            states = np.zeros([self.config.sequence_length, n_states], dtype=np.float32)
            first = tfp.distributions.RelaxedOneHotCategorical(
                temperature=temperature, logits=tf.zeros([n_states], dtype=tf.float32)
            )
            states[-1] = first.sample()

        alpha = np.empty([n_samples, n_states], dtype=np.float32)
        for i in progress(
            range(n_samples), desc="Sampling state probability time course"
        ):
            # Leading zeros are not passed to the model network
            trimmed_states = states[~np.all(states == 0, axis=1)][np.newaxis, :, :]

            # p(state_t | state_<t) = Cat(softmax(theta))
            theta = self.network.model_rnn(trimmed_states)["theta"][0, -1]

            states = np.roll(states, -1, axis=0)
            states[-1] = tf.nn.softmax((theta + gumbel_noise[i]) / temperature, axis=-1)
            alpha[i] = tf.nn.softmax(theta, axis=-1)

        return alpha
