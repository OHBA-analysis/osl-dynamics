r"""Dynamic Network States (DyNeStE).

DyNeStE combines the mutually exclusive states of the
:mod:`HMM <osl_dynamics.models.hmm>` with the recurrent neural network
temporal model of :mod:`DyNeMo <osl_dynamics.models.dynemo>`. One state is
active at each time point and each state has a mean and covariance:

.. math::
    p(x_t | s_t = k) = \mathcal{N}(m_k, C_k).

A recurrent neural network (the model RNN) predicts the probability of the
next state from all of the previous states, not just the current state, so
the model can describe long-range temporal dependencies.

DyNeStE is trained with amortized variational inference, as DyNeMo is. A
second recurrent neural network (the inference RNN) predicts the posterior of
the state at each time point from the data, and samples of the states from
the Gumbel-Softmax distribution (a continuous relaxation of the categorical
distribution) are passed to the model RNN. The inferred state probabilities
are returned by :meth:`~osl_dynamics.models.dyneste.Model.get_alpha`.

See the :doc:`documentation </user_guide/models/dyneste>` for a full
description of this model.

References
----------
- S Cho, R Huang, C Gohil, O Parker Jones, M W Woolrich, Modelling discrete
  states and long-term dynamics in functional brain networks. `Imaging
  Neuroscience, 2026 <https://doi.org/10.1162/IMAG.a.1237>`_.
- E Jang, S Gu, B Poole, Categorical reparameterization with Gumbel-Softmax.
  `arXiv:1611.01144, 2016 <https://arxiv.org/abs/1611.01144>`_.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from osl_dynamics.inference import ops, schedules
from osl_dynamics.inference.layers import MVNLayer, RNNLayer
from osl_dynamics.models.base.configs import (
    ConfigBase,
    MVNConfig,
    RNNConfig,
    VariationalConfig,
    document_parameters,
)
from osl_dynamics.models.base.variational import (
    VariationalKerasModelBase,
    VariationalModelBase,
)
from osl_dynamics.models.base.observation import MVNMixin
from osl_dynamics.utils.progress import progress


@document_parameters
@dataclass
class Config(ConfigBase, VariationalConfig, RNNConfig, MVNConfig):
    """Settings for DyNeStE.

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

    model_name: str = "DyNeStE"

    gumbel_annealing: bool = False
    gumbel_annealing_curve: Literal["linear", "exp"] = None
    initial_gumbel_temperature: float = 1.0
    final_gumbel_temperature: float = 0.01
    gumbel_annealing_slope: float = None
    n_gumbel_annealing_epochs: int = None

    init_method: str = "random_state_time_course"
    n_init: int = 3
    n_init_epochs: int = 1

    def __post_init__(self) -> None:
        self.load_arrays()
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

        if self.gumbel_annealing_curve == "linear":
            if self.n_gumbel_annealing_epochs is None:
                raise ValueError(
                    "n_gumbel_annealing_epochs must be passed if "
                    "gumbel_annealing_curve='linear'."
                )
            if self.n_gumbel_annealing_epochs < 1:
                raise ValueError("n_gumbel_annealing_epochs must be greater than zero.")


class KerasModel(VariationalKerasModelBase):
    """Keras model for DyNeStE.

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
        self.model_rnn = RNNLayer(
            **config.rnn_kwargs("model"), outputs=logits, name="model_rnn"
        )
        self.obs_model = MVNLayer(
            config.n_states, **config.mvn_kwargs(), name="obs_model"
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

    def reset_weights(self, keep: Optional[List[str]] = None) -> None:
        super().reset_weights(keep)
        self.gumbel_temperature.assign(self.config.initial_gumbel_temperature)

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
        expected_ll = tf.reduce_sum(alpha * self.obs_model.log_likelihood(x), axis=-1)
        nll_loss = -ops.reduce_over_time(expected_ll, config.loss_reduction)

        # Prior of the states
        model_theta = self.model_rnn(states, training=training)["theta"]
        kl_loss = ops.categorical_kl_divergence(
            theta, model_theta, config.loss_reduction
        )

        return {
            "nll_loss": nll_loss,
            "kl_loss": self.anneal(kl_loss, training),
            "theta": theta,
            "alpha": alpha,
        }


class Model(MVNMixin, VariationalModelBase):
    """Dynamic Network States.

    See :mod:`osl_dynamics.models.dyneste` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.dyneste.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.train(data)
        alpha = model.get_alpha(data)
        means, covariances = model.get_observation_model_parameters()
    """

    config_type = Config
    keras_model_type = KerasModel

    def _schedules(
        self,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
        kl_annealing: Optional[bool] = None,
        n_kl_annealing_epochs: Optional[int] = None,
        gumbel_annealing: Optional[bool] = None,
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        """Values to set at the start of each epoch in :code:`fit`.

        :code:`gumbel_annealing` overrides the config. Without annealing,
        the temperature is not changed.
        """
        config = self.config
        values = super()._schedules(
            learning_rate,
            learning_rate_decay,
            kl_annealing,
            n_kl_annealing_epochs,
        )
        if gumbel_annealing is None:
            gumbel_annealing = config.gumbel_annealing
        if gumbel_annealing:
            values["gumbel_temperature"] = (
                self.keras_model.gumbel_temperature,
                lambda epoch: schedules.gumbel_temperature(
                    epoch,
                    curve=config.gumbel_annealing_curve,
                    initial_temperature=config.initial_gumbel_temperature,
                    final_temperature=config.final_gumbel_temperature,
                    slope=config.gumbel_annealing_slope,
                    n_epochs=config.n_gumbel_annealing_epochs,
                ),
            )
        return values

    def _restore_initialization(self, weights: list, setup: Optional[Callable]) -> None:
        super()._restore_initialization(weights, setup)
        self.keras_model.gumbel_temperature.assign(
            self.config.initial_gumbel_temperature
        )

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
        temperature = tf.cast(self.keras_model.gumbel_temperature, tf.float32)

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
            theta = self.keras_model.model_rnn(trimmed_states)["theta"][0, -1]

            states = np.roll(states, -1, axis=0)
            states[-1] = tf.nn.softmax((theta + gumbel_noise[i]) / temperature, axis=-1)
            alpha[i] = tf.nn.softmax(theta, axis=-1)

        return alpha
