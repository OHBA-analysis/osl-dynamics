r"""Dynamic Network Modes (DyNeMo).

DyNeMo describes a time series with a small number of modes that mix: the
mean and covariance at each time point are weighted sums of the mode means,
:math:`\mu_j`, and covariances, :math:`D_j`:

.. math::
    p(x_t | \theta_t) = \mathcal{N}(m_t, C_t), \quad
    m_t = \sum_j \alpha_{jt} \mu_j, \quad
    C_t = \sum_j \alpha_{jt} D_j.

The mixing coefficients, :math:`\alpha_{jt}`, are positive and sum to one at
each time point (they are a softmax transform of the logits,
:math:`\theta_t`), so several modes can be active at the same time. A
recurrent neural network (the model RNN) predicts the distribution of each
logit from all of the previous logits, so the model can describe long-range
temporal dependencies.

DyNeMo is trained with amortized variational inference. A second recurrent
neural network (the inference RNN) predicts the posterior of the logits from
the data, and the cost function is the variational free energy: the negative
log-likelihood plus the KL divergence between the posterior and the prior
from the model RNN. The inferred mixing coefficients are returned by
:meth:`~osl_dynamics.models.dynemo.Model.get_alpha`.

See the :doc:`documentation </user_guide/models/dynemo>` for a full
description of this model.

References
----------
- C Gohil, et al., Mixtures of large-scale dynamic functional brain network
  modes. `NeuroImage, 2022
  <https://doi.org/10.1016/j.neuroimage.2022.119595>`_.
- C Gohil, et al., osl-dynamics, a toolbox for modeling fast dynamic brain
  activity. `eLife, 2024 <https://elifesciences.org/articles/91949>`_.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf

from osl_dynamics.data import TrainingData
from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import MixtureMVNLayer, ParameterLayer, RNNLayer
from osl_dynamics.models.base.configs import (
    AlphaTemperatureConfig,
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
class Config(
    ConfigBase, VariationalConfig, AlphaTemperatureConfig, RNNConfig, MVNConfig
):
    """Settings for DyNeMo.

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

    model_name: str = "DyNeMo"

    init_method: str = "random_subset"
    n_init: int = 5
    n_init_epochs: int = 2

    def __post_init__(self) -> None:
        self.load_arrays()
        self.validate_rnn_parameters()
        self.validate_mvn_parameters()
        self.validate_alpha_parameters()
        self.validate_kl_annealing_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()


class KerasModel(VariationalKerasModelBase):
    """Keras model for DyNeMo.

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
        self.model_rnn = RNNLayer(
            **config.rnn_kwargs("model"),
            outputs=normal,
            input_dropout=config.model_dropout,
            name="model_rnn",
        )
        self.obs_model = self.make_obs_model()

    def make_obs_model(self) -> MixtureMVNLayer:
        """Create the observation model.

        Returns
        -------
        obs_model : osl_dynamics.inference.layers.MixtureMVNLayer
            Observation model.
        """
        config = self.config
        return MixtureMVNLayer(config.n_modes, **config.mvn_kwargs(), name="obs_model")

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
        ll, obs_kl = self._log_likelihood_and_kl(inputs, alpha, training)
        nll_loss = -ops.reduce_over_time(ll, config.loss_reduction)

        # Prior of theta
        prior = self.model_rnn(theta, training=training)
        kl_loss = ops.normal_kl_divergence(
            posterior["mu"],
            posterior["sigma"],
            prior["mu"],
            prior["sigma"],
            epsilon=config.theta_std_epsilon,
            reduction=config.loss_reduction,
        )

        return {
            "nll_loss": nll_loss,
            "kl_loss": self.anneal(kl_loss + obs_kl, training),
            "theta": theta,
            "alpha": alpha,
        }

    def _log_likelihood_and_kl(
        self, inputs: dict, alpha: tf.Tensor, training: bool
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Log-likelihood of each time point and the KL loss of the
        observation model.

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
        kl : tf.Tensor
            KL loss of the observation model (zero for DyNeMo).
        """
        return self.obs_model.log_likelihood(inputs["data"], alpha), tf.constant(0.0)


class Model(MVNMixin, VariationalModelBase):
    """Dynamic Network Modes.

    See :mod:`osl_dynamics.models.dynemo` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.dynemo.Config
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

    _supports_nfindr_initialization = True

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
        temperature = self.keras_model.alpha_temperature.value()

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
            prior = self.keras_model.model_rnn(trimmed_theta)
            mu = prior["mu"][0, -1]
            sigma = prior["sigma"][0, -1]

            theta = np.roll(theta, -1, axis=0)
            theta[-1] = mu + sigma * epsilon[i]
            alpha[i] = tf.nn.softmax(mu / temperature, axis=-1)

        return alpha

    def fine_tuning(
        self,
        training_data: TrainingData,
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

        def session_result(data):
            alpha = self.get_alpha(data, concatenate=True, verbose=0)
            return alpha, self.get_means(), self.get_covariances()

        results = self._refit_sessions(
            training_data,
            freeze=["model_rnn"],
            session_result=session_result,
            desc="Fine tuning",
            epochs=n_epochs,
            learning_rate=learning_rate,
            kl_annealing=False,
        )
        alpha, means, covariances = zip(*results)
        return list(alpha), np.array(means), np.array(covariances)

    def dual_estimation(
        self,
        training_data: TrainingData,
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

        def session_result(data):
            return self.get_means(), self.get_covariances()

        results = self._refit_sessions(
            training_data,
            freeze=["inference_rnn", "model_rnn", "alpha_temperature"],
            session_result=session_result,
            desc="Dual estimation",
            epochs=n_epochs,
            learning_rate=learning_rate,
            kl_annealing=False,
        )
        means, covariances = zip(*results)
        return np.array(means), np.array(covariances)
