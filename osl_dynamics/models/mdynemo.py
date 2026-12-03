r"""Multi-dynamic Network Modes (M-DyNeMo).

M-DyNeMo extends :mod:`DyNeMo <osl_dynamics.models.dynemo>` with separate
dynamics for power and functional connectivity (FC). The covariance at each
time point is built from standard deviations (power) and correlations (FC),
each a mixture of its own set of modes:

.. math::
    C_t = E_t R_t E_t, \quad
    E_t = \sum_j \alpha_{jt} E_j, \quad
    R_t = \sum_j \beta_{jt} R_j,

where :math:`E_j` are diagonal matrices of standard deviations (the power
modes) and :math:`R_j` are correlation matrices (the FC modes). The power
mixing coefficients, :math:`\alpha_{jt}`, and the FC mixing coefficients,
:math:`\beta_{jt}`, have their own logits, so power and FC can change
independently. The number of power modes (:code:`n_modes`) and FC modes
(:code:`n_correlation_modes`) can be different.

The temporal model and the training are the same as DyNeMo's: a model RNN
predicts each logit from the previous logits of both sets and the model is
trained with amortized variational inference. Both sets of mixing
coefficients are returned by
:meth:`~osl_dynamics.models.mdynemo.Model.get_alpha`.

See the :doc:`documentation </user_guide/models/mdynemo>` for a full
description of this model.

References
----------
- R Huang, C Gohil, M W Woolrich, Evidence for transient, uncoupled power and
  functional connectivity dynamics. `Human Brain Mapping, 2025
  <https://doi.org/10.1002/hbm.70179>`_.
- C Gohil, et al., Mixtures of large-scale dynamic functional brain network
  modes. `NeuroImage, 2022
  <https://doi.org/10.1016/j.neuroimage.2022.119595>`_.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Tuple, Union

import numpy as np
import tensorflow as tf

from osl_dynamics.data import TrainingData
import osl_dynamics.data.tf as dtf
from osl_dynamics.inference import ops, regularizers
from osl_dynamics.inference.layers import MultiDynamicMVNLayer, RNNLayer
from osl_dynamics.models.base.configs import (
    ConfigBase,
    RNNConfig,
    VariationalConfig,
    document_parameters,
)
from osl_dynamics.models.base.variational import (
    VariationalKerasModelBase,
    VariationalModelBase,
)
from osl_dynamics.utils.progress import progress

_logger = logging.getLogger("osl-dynamics")


@document_parameters
@dataclass
class Config(ConfigBase, VariationalConfig, RNNConfig):
    """Settings for M-DyNeMo.

    The default initialization is :code:`init_method='random_subset'`
    with :code:`n_init=5` and :code:`n_init_epochs=2`.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_modes : int
        Number of modes for the means and standard deviations.
    n_correlation_modes : int, optional
        Number of modes for the correlations. Defaults to :code:`n_modes`.
    n_channels : int
        Number of channels.
    sequence_length : int
        Length of the sequences passed to the model.
    learn_means : bool
        Should we make the mean vectors trainable?
    learn_standard_deviations : bool
        Should we make the standard deviations trainable?
    learn_correlations : bool
        Should we make the correlation matrices trainable?
    initial_means : np.ndarray or str, optional
        Initialization for the mean vectors.
        A str is a path to a :code:`.npy` file.
    initial_standard_deviations : np.ndarray or str, optional
        Initialization for the standard deviations.
        A str is a path to a :code:`.npy` file.
    initial_correlations : np.ndarray or str, optional
        Initialization for the correlation matrices.
        A str is a path to a :code:`.npy` file.
    standard_deviations_epsilon : float, optional
        Value added to the standard deviations for numerical stability.
        Defaults to 1e-6 if :code:`learn_standard_deviations=True`,
        otherwise 0.
    correlations_epsilon : float, optional
        Value added to the diagonal of the correlations for numerical
        stability. Defaults to 1e-6 if :code:`learn_correlations=True`,
        otherwise 0.
    means_regularizer : callable, optional
        Regularizer for the mean vectors.
    standard_deviations_regularizer : callable, optional
        Regularizer for the standard deviations.
    correlations_regularizer : callable, optional
        Regularizer for the correlation matrices.
    pca_components : np.ndarray or str, optional
        PCA components used to prepare the data. Shape must be
        (n_channels, n_channels), i.e. PCA must keep every component.
        Defaults to the identity. A str is a path to a :code:`.npy` file.
    """

    model_name: str = "M-DyNeMo"

    n_correlation_modes: int = None
    learn_means: bool = None
    learn_standard_deviations: bool = None
    learn_correlations: bool = None
    initial_means: np.ndarray = None
    initial_standard_deviations: np.ndarray = None
    initial_correlations: np.ndarray = None
    standard_deviations_epsilon: float = None
    correlations_epsilon: float = None
    means_regularizer: Callable = None
    standard_deviations_regularizer: Callable = None
    correlations_regularizer: Callable = None
    pca_components: np.ndarray = None

    init_method: str = "random_subset"
    n_init: int = 5
    n_init_epochs: int = 2

    def __post_init__(self) -> None:
        self.load_arrays()
        self.validate_rnn_parameters()
        self.validate_dimension_parameters()
        self.validate_observation_model_parameters()
        self.validate_kl_annealing_parameters()
        self.validate_training_parameters()

    def validate_observation_model_parameters(self) -> None:
        if (
            self.learn_means is None
            or self.learn_standard_deviations is None
            or self.learn_correlations is None
        ):
            raise ValueError(
                "learn_means, learn_standard_deviations and learn_correlations "
                "must be passed."
            )

        if self.standard_deviations_epsilon is None:
            self.standard_deviations_epsilon = (
                1e-6 if self.learn_standard_deviations else 0.0
            )

        if self.correlations_epsilon is None:
            self.correlations_epsilon = 1e-6 if self.learn_correlations else 0.0

        if self.pca_components is None:
            self.pca_components = np.eye(self.n_channels)
        self.pca_components = self.pca_components.astype(np.float32)

    def validate_dimension_parameters(self) -> None:
        super().validate_dimension_parameters()
        if self.n_correlation_modes is None:
            self.n_correlation_modes = self.n_modes
            _logger.warning("n_correlation_modes is None, set to n_modes.")


class KerasModel(VariationalKerasModelBase):
    """Keras model for M-DyNeMo.

    The inference network infers two sets of logits: :code:`power_theta` for
    the mixing coefficients of the means and standard deviations
    (:code:`alpha`) and :code:`fc_theta` for the mixing coefficients of the
    correlations (:code:`beta`). The model network predicts the prior of both
    at the next time point.

    Parameters
    ----------
    config : osl_dynamics.models.mdynemo.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        n_modes = config.n_modes
        n_correlation_modes = config.n_correlation_modes
        power = {
            "power_mu": (n_modes, None),
            "power_sigma": (n_modes, "softplus"),
        }
        fc = {
            "fc_mu": (n_correlation_modes, None),
            "fc_sigma": (n_correlation_modes, "softplus"),
        }
        self.inference_rnn = RNNLayer(
            **config.rnn_kwargs("inference"),
            outputs={**fc, **power},
            bidirectional=True,
            input_dropout=config.inference_dropout,
            name="inference_rnn",
        )
        self.obs_model = MultiDynamicMVNLayer(
            n_modes,
            n_correlation_modes,
            config.n_channels,
            learn_means=config.learn_means,
            learn_standard_deviations=config.learn_standard_deviations,
            learn_correlations=config.learn_correlations,
            initial_means=config.initial_means,
            initial_standard_deviations=config.initial_standard_deviations,
            initial_correlations=config.initial_correlations,
            standard_deviations_epsilon=config.standard_deviations_epsilon,
            correlations_epsilon=config.correlations_epsilon,
            means_regularizer=config.means_regularizer,
            standard_deviations_regularizer=config.standard_deviations_regularizer,
            correlations_regularizer=config.correlations_regularizer,
            pca_components=config.pca_components,
            name="obs_model",
        )
        self.model_rnn = RNNLayer(
            **config.rnn_kwargs("model"),
            outputs={**power, **fc},
            input_dropout=config.model_dropout,
            name="model_rnn",
        )

    def call(self, inputs: dict, training: bool = False) -> dict:
        config = self.config
        epsilon = config.theta_std_epsilon
        x = inputs["data"]

        # Posterior of theta
        posterior = self.inference_rnn(x, training=training)
        if training:
            fc_theta = ops.sample_normal(
                posterior["fc_mu"], ops.add_epsilon(posterior["fc_sigma"], epsilon)
            )
            power_theta = ops.sample_normal(
                posterior["power_mu"],
                ops.add_epsilon(posterior["power_sigma"], epsilon),
            )
        else:
            power_theta = posterior["power_mu"]
            fc_theta = posterior["fc_mu"]
        alpha = tf.nn.softmax(power_theta, axis=-1)
        beta = tf.nn.softmax(fc_theta, axis=-1)

        # Log-likelihood
        ll = self.obs_model.log_likelihood(x, alpha, beta)
        nll_loss = -ops.reduce_over_time(ll, config.loss_reduction)

        # Prior of theta
        theta = tf.concat([power_theta, fc_theta], axis=2)
        prior = self.model_rnn(theta, training=training)
        kl_loss = 0.0
        for name in ["power", "fc"]:
            kl_loss += ops.normal_kl_divergence(
                posterior[f"{name}_mu"],
                posterior[f"{name}_sigma"],
                prior[f"{name}_mu"],
                prior[f"{name}_sigma"],
                epsilon=epsilon,
                reduction=config.loss_reduction,
            )

        return {
            "nll_loss": nll_loss,
            "kl_loss": self.anneal(kl_loss, training),
            "power_theta": power_theta,
            "fc_theta": fc_theta,
            "alpha": alpha,
            "beta": beta,
        }


class Model(VariationalModelBase):
    """Multi-dynamic Network Modes.

    See :mod:`osl_dynamics.models.mdynemo` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.mdynemo.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.train(data)
        alpha, beta = model.get_alpha(data)
        means, stds, corrs = model.get_observation_model_parameters()
    """

    config_type = Config
    keras_model_type = KerasModel

    def get_theta(
        self,
        dataset: TrainingData,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Tuple[Union[list, np.ndarray], Union[list, np.ndarray]]:
        """Logits inferred by the inference network.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        concatenate : bool, optional
            Should we concatenate the sessions?
        remove_edge_effects : bool, optional
            Edge effects can arise from separating the data into sequences.
            Passing :code:`True` predicts with sequences that overlap by 50%
            and keeps only the central half of each sequence.
        verbose : int, optional
            Pass :code:`0` for no progress bar.

        Returns
        -------
        power_theta : list or np.ndarray
            Logits for the means and standard deviations.
        fc_theta : list or np.ndarray
            Logits for the correlations.
        """
        outputs = self._infer(
            dataset,
            ("power_theta", "fc_theta"),
            "Inferring theta",
            concatenate=concatenate,
            remove_edge_effects=remove_edge_effects,
            verbose=verbose,
        )
        return outputs["power_theta"], outputs["fc_theta"]

    def get_alpha(
        self,
        dataset: TrainingData,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Tuple[Union[list, np.ndarray], Union[list, np.ndarray]]:
        """Mixing coefficients.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        concatenate : bool, optional
            Should we concatenate the sessions?
        remove_edge_effects : bool, optional
            Edge effects can arise from separating the data into sequences.
            Passing :code:`True` predicts with sequences that overlap by 50%
            and keeps only the central half of each sequence.
        verbose : int, optional
            Pass :code:`0` for no progress bar.

        Returns
        -------
        alpha : list or np.ndarray
            Mixing coefficients for the means and standard deviations.
        beta : list or np.ndarray
            Mixing coefficients for the correlations.
        """
        outputs = self._infer(
            dataset,
            ("alpha", "beta"),
            "Inferring alpha",
            concatenate=concatenate,
            remove_edge_effects=remove_edge_effects,
            verbose=verbose,
        )
        return outputs["alpha"], outputs["beta"]

    def get_means(self) -> np.ndarray:
        """Get the means.

        Returns
        -------
        means : np.ndarray
            Mean of each power mode. Shape is (n_modes, n_channels).
        """
        return self.keras_model.obs_model.means.value().numpy()

    def get_standard_deviations(self) -> np.ndarray:
        """Get the standard deviations.

        Returns
        -------
        standard_deviations : np.ndarray
            Standard deviations of each power mode (diagonal matrices).
            Shape is (n_modes, n_channels, n_channels).
        """
        return self.keras_model.obs_model.standard_deviations.value().numpy()

    def get_correlations(self) -> np.ndarray:
        """Get the correlations.

        Returns
        -------
        correlations : np.ndarray
            Correlation matrix of each FC mode.
            Shape is (n_correlation_modes, n_channels, n_channels).
        """
        return self.keras_model.obs_model.correlations.value().numpy()

    def get_observation_model_parameters(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the means, standard deviations and correlations.

        Returns
        -------
        means : np.ndarray
            Mean of each power mode. Shape is (n_modes, n_channels).
        standard_deviations : np.ndarray
            Standard deviations of each power mode (diagonal matrices).
            Shape is (n_modes, n_channels, n_channels).
        correlations : np.ndarray
            Correlation matrix of each FC mode.
            Shape is (n_correlation_modes, n_channels, n_channels).
        """
        return self.get_means(), self.get_standard_deviations(), self.get_correlations()

    def set_means(self, means: np.ndarray, update_initializer: bool = True) -> None:
        """Set the means.

        Parameters
        ----------
        means : np.ndarray
            Means. Shape is (n_modes, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.keras_model.obs_model.means.assign(means, update_initializer)

    def set_standard_deviations(
        self, standard_deviations: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the standard deviations.

        Parameters
        ----------
        standard_deviations : np.ndarray
            Standard deviations. Shape is (n_modes, n_channels) or
            (n_modes, n_channels, n_channels) for diagonal matrices.
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.keras_model.obs_model.standard_deviations.assign(
            standard_deviations, update_initializer
        )

    def set_correlations(
        self, correlations: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the correlations.

        Parameters
        ----------
        correlations : np.ndarray
            Correlations. Shape is (n_correlation_modes, n_channels, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.keras_model.obs_model.correlations.assign(correlations, update_initializer)

    def set_observation_model_parameters(
        self,
        parameters: Tuple[np.ndarray, np.ndarray, np.ndarray],
        update_initializer: bool = True,
    ) -> None:
        """Set the means, standard deviations and correlations.

        Parameters
        ----------
        parameters : tuple
            Means, standard deviations and correlations.
        update_initializer : bool, optional
            Should we use these values when the model is reset?
        """
        self.set_means(parameters[0], update_initializer)
        self.set_standard_deviations(parameters[1], update_initializer)
        self.set_correlations(parameters[2], update_initializer)

    def set_regularizers(self, training_data: TrainingData) -> None:
        """Set regularizers for the observation model from the data.

        A multivariate normal prior is applied to the means with :code:`mu=0`,
        :code:`sigma=diag((range/2)**2)`, a log-normal prior to the standard
        deviations with :code:`mu=0`, :code:`sigma=sqrt(log(2*range))` and a
        marginal inverse Wishart prior to the correlations with
        :code:`nu=n_channels-1+0.1`. :code:`range` is the range of each channel
        in the data.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or tf.data.Dataset
            Training data.
        """
        _logger.info("Setting regularizers")
        dataset = self.make_dataset(training_data, shuffle=False, concatenate=True)
        n_sequences, range_ = dtf.get_n_sequences_and_range(dataset)
        scale = self._static_loss_scale(n_sequences)
        n_channels = range_.shape[0]
        obs_model = self.keras_model.obs_model

        if self.config.learn_means:
            obs_model.means.regularizer = regularizers.MultivariateNormal(
                np.zeros(n_channels, dtype=np.float32),
                np.diag((range_ / 2) ** 2),
                scale,
            )

        if self.config.learn_standard_deviations:
            obs_model.standard_deviations.regularizer = regularizers.LogNormal(
                np.zeros(n_channels, dtype=np.float32),
                np.sqrt(np.log(2 * range_)),
                scale,
            )

        if self.config.learn_correlations:
            obs_model.correlations.regularizer = regularizers.MarginalInverseWishart(
                n_channels - 1 + 0.1, n_channels, scale
            )

        self._retrace()

    def sample_alpha(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """Sample mixing coefficients with the model network.

        Parameters
        ----------
        n_samples : int
            Number of samples to take.

        Returns
        -------
        alpha : np.ndarray
            Mixing coefficients for the means and standard deviations.
            Shape is (n_samples, n_modes).
        beta : np.ndarray
            Mixing coefficients for the correlations.
            Shape is (n_samples, n_correlation_modes).
        """
        n_modes = self.config.n_modes
        n_correlation_modes = self.config.n_correlation_modes
        sequence_length = self.config.sequence_length

        # Standard normal noise used to sample theta
        power_epsilon = np.random.normal(0, 1, [n_samples + 1, n_modes]).astype(
            np.float32
        )
        fc_epsilon = np.random.normal(
            0, 1, [n_samples + 1, n_correlation_modes]
        ).astype(np.float32)

        power_theta = np.zeros([sequence_length, n_modes], dtype=np.float32)
        power_theta[-1] = np.random.normal(size=n_modes)
        fc_theta = np.zeros([sequence_length, n_correlation_modes], dtype=np.float32)
        fc_theta[-1] = np.random.normal(size=n_correlation_modes)

        alpha = np.empty([n_samples, n_modes])
        beta = np.empty([n_samples, n_correlation_modes])
        for i in progress(range(n_samples), desc="Sampling mode time courses"):
            # Leading zeros are not passed to the model network
            trimmed_power_theta = power_theta[~np.all(power_theta == 0, axis=1)]
            trimmed_fc_theta = fc_theta[~np.all(fc_theta == 0, axis=1)]
            theta = np.concatenate([trimmed_power_theta, trimmed_fc_theta], axis=1)

            # p(theta_t | theta_<t) = N(mu, sigma)
            prior = self.keras_model.model_rnn(theta[np.newaxis])
            power_theta = np.roll(power_theta, -1, axis=0)
            fc_theta = np.roll(fc_theta, -1, axis=0)
            power_theta[-1] = (
                prior["power_mu"][0, -1]
                + prior["power_sigma"][0, -1] * power_epsilon[i]
            )
            fc_theta[-1] = (
                prior["fc_mu"][0, -1] + prior["fc_sigma"][0, -1] * fc_epsilon[i]
            )
            alpha[i] = tf.nn.softmax(power_theta[-1], axis=-1)
            beta[i] = tf.nn.softmax(fc_theta[-1], axis=-1)

        return alpha, beta
