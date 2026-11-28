"""Dynamic Network Modes (DyNeMo).

See the :doc:`documentation </user_guide/models/dynemo>` for a description of this model.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import MixtureMVNLayer, ParameterLayer, RNNLayer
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
    ALPHA_TEMPERATURE_PARAMETERS,
    VARIATIONAL_PARAMETERS,
    AlphaTemperatureConfig,
    VariationalConfig,
    VariationalModelBase,
    VariationalNetworkBase,
)
from osl_dynamics.utils.progress import progress


@add_parameters(
    RNN_PARAMETERS,
    ALPHA_TEMPERATURE_PARAMETERS,
    MVN_PARAMETERS,
    VARIATIONAL_PARAMETERS,
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
)
@dataclass
class Config(
    ConfigBase, VariationalConfig, AlphaTemperatureConfig, RNNConfig, MVNConfig
):
    """Settings for DyNeMo.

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

    model_name: str = "DyNeMo"

    # Initialization
    init_method: str = "random_subset"
    n_init: int = 5
    n_init_epochs: int = 2
    init_take: float = 1.0

    def __post_init__(self) -> None:
        self.validate_rnn_parameters()
        self.validate_mvn_parameters()
        self.validate_alpha_parameters()
        self.validate_kl_annealing_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()


class Network(VariationalNetworkBase):
    """Keras network for DyNeMo.

    The inference network infers the posterior distribution of the logits,
    :code:`theta`, from the data. The mixing coefficients are
    :code:`alpha = softmax(theta / alpha_temperature)`. The model network
    predicts the prior distribution of :code:`theta` at the next time point
    from the previous values.

    Parameters
    ----------
    config : osl_dynamics.models.dynemo.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        n_modes = config.n_modes
        normal = {"mu": (n_modes, None), "sigma": (n_modes, "softplus")}
        self.inference_rnn = RNNLayer(
            **config.rnn_kwargs("inference"),
            outputs=normal,
            bidirectional=True,
            input_dropout=config.inference_dropout,
            name="inference_rnn",
        )
        self.alpha_temperature = ParameterLayer(
            (),
            initial_value=config.initial_alpha_temperature,
            learn=config.learn_alpha_temperature,
            name="alpha_temperature",
        )
        self.obs_model = self.make_obs_model(config)
        self.model_rnn = RNNLayer(
            **config.rnn_kwargs("model"),
            outputs=normal,
            input_dropout=config.model_dropout,
            name="model_rnn",
        )

    def make_obs_model(self, config: Config) -> MixtureMVNLayer:
        """Observation model."""
        return MixtureMVNLayer(
            config.n_modes,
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

    def call(self, inputs: dict, training: bool = False) -> dict:
        config = self.config
        x = inputs["data"]

        # Posterior of theta
        posterior = self.inference_rnn(x, training=training)
        if training:
            theta = ops.sample_normal(
                posterior["mu"],
                ops.add_epsilon(posterior["sigma"], config.theta_std_epsilon),
            )
        else:
            theta = posterior["mu"]
        alpha = tf.nn.softmax(theta / self.alpha_temperature.value(), axis=-1)

        # Log-likelihood
        ll, obs_kl = self.mixture_log_likelihood(inputs, alpha, training)
        ll_loss = -ops.reduce_over_time(ll, config.loss_reduction)

        # Prior of theta
        prior = self.model_rnn(theta, training=training)
        kl_loss = ops.normal_kl_divergence(
            posterior["mu"],
            posterior["sigma"],
            prior["mu"],
            prior["sigma"],
            config.theta_std_epsilon,
            config.loss_reduction,
        )

        return {
            "ll_loss": ll_loss,
            "kl_loss": self.anneal(tf.add_n([kl_loss] + obs_kl), training),
            "theta": theta,
            "alpha": alpha,
        }

    def mixture_log_likelihood(
        self, inputs: dict, alpha: tf.Tensor, training: bool
    ) -> Tuple[tf.Tensor, list]:
        """Log-likelihood of each time point.

        Parameters
        ----------
        inputs : dict
            Batch.
        alpha : tf.Tensor
            Mixing coefficients. Shape is (batch_size, sequence_length, n_modes).
        training : bool
            Training mode.

        Returns
        -------
        ll : tf.Tensor
            Shape is (batch_size, sequence_length).
        kl : list of tf.Tensor
            KL losses from the observation model (none for DyNeMo).
        """
        return self.obs_model.log_likelihood(inputs["data"], alpha), []


class Model(MVNMixin, VariationalModelBase):
    """DyNeMo.

    Parameters
    ----------
    config : osl_dynamics.models.dynemo.Config
    """

    config_type = Config
    network_type = Network

    @property
    def _supports_nfindr_initialization(self) -> bool:
        return True

    def sample_alpha(
        self, n_samples: int, theta: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Sample mixing coefficients, :code:`alpha`, with the model network.

        Parameters
        ----------
        n_samples : int
            Number of samples to take.
        theta : np.ndarray, optional
            Logits to start the sampling with.
            Shape must be (sequence_length, n_modes).

        Returns
        -------
        alpha : np.ndarray
            Sampled alpha. Shape is (n_samples, n_modes).
        """
        n_modes = self.config.n_modes
        temperature = self.network.alpha_temperature.value()

        # Standard normal noise used to sample theta
        epsilon = np.random.normal(0, 1, [n_samples + 1, n_modes]).astype(np.float32)

        if theta is None:
            theta = np.zeros([self.config.sequence_length, n_modes], dtype=np.float32)
            theta[-1] = np.random.normal(size=n_modes)

        alpha = np.empty([n_samples, n_modes], dtype=np.float32)
        for i in progress(range(n_samples), desc="Sampling mode time course"):
            # Leading zeros are not passed to the model network
            trimmed_theta = theta[~np.all(theta == 0, axis=1)][np.newaxis, :, :]

            # p(theta_t | theta_<t) = N(mu, sigma)
            prior = self.network.model_rnn(trimmed_theta)
            mu = prior["mu"][0, -1]
            sigma = prior["sigma"][0, -1]

            theta = np.roll(theta, -1, axis=0)
            theta[-1] = mu + sigma * epsilon[i]
            alpha[i] = tf.nn.softmax(mu / temperature, axis=-1)

        return alpha

    def fine_tuning(
        self,
        training_data,
        n_epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
        """Fine tune the model for each session.

        The inference network and observation model are trained on the data
        from each session with the model network held fixed.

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
        alpha : list of np.ndarray
            Session-specific mixing coefficients.
            Each element has shape (n_samples, n_modes).
        means : np.ndarray
            Session-specific means. Shape is (n_sessions, n_modes, n_channels).
        covariances : np.ndarray
            Session-specific covariances.
            Shape is (n_sessions, n_modes, n_channels, n_channels).
        """

        def outputs(data):
            alpha = self.get_alpha(data, concatenate=True, verbose=0)
            return alpha, self.get_means(), self.get_covariances()

        results = self._refit_sessions(
            training_data,
            freeze=["model_rnn"],
            outputs=outputs,
            desc="Fine tuning",
            epochs=n_epochs,
            learning_rate=learning_rate,
            kl_annealing=False,
        )
        alpha, means, covariances = zip(*results)
        return list(alpha), np.array(means), np.array(covariances)

    def dual_estimation(
        self,
        training_data,
        n_epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dual estimation of session-specific observation model parameters.

        The means and covariances are trained on the data from each session
        with the inference and model networks held fixed.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or list of tf.data.Dataset
            Training data.
        n_epochs : int, optional
            Number of epochs. Defaults to :code:`config.n_epochs`.
        learning_rate : float, optional
            Learning rate. Defaults to :code:`config.learning_rate`.

        Returns
        -------
        means : np.ndarray
            Session-specific means. Shape is (n_sessions, n_modes, n_channels).
        covariances : np.ndarray
            Session-specific covariances.
            Shape is (n_sessions, n_modes, n_channels, n_channels).
        """

        def outputs(data):
            return self.get_means(), self.get_covariances()

        results = self._refit_sessions(
            training_data,
            freeze=["inference_rnn", "model_rnn", "alpha_temperature"],
            outputs=outputs,
            desc="Dual estimation",
            epochs=n_epochs,
            learning_rate=learning_rate,
        )
        means, covariances = zip(*results)
        return np.array(means), np.array(covariances)
