"""Settings of the models: :code:`ConfigBase` (shared by all models) and
groups of settings shared by several models."""

import os
from dataclasses import dataclass, fields
from typing import Callable, Literal

import numpy as np

from osl_dynamics.data import SessionLabels

# Order of the groups of settings in the docstring of a model config
PARAMETER_GROUPS = [
    "RNNConfig",
    "AlphaTemperatureConfig",
    "MVNConfig",
    "SessionConfig",
    "MarkovConfig",
    "KLAnnealingConfig",
    "VariationalConfig",
    "ConfigBase",
]


def document_parameters(cls: type) -> type:
    """Class decorator that adds the parameters of the base classes to the
    docstring.

    The Parameters sections of the docstrings of the groups of settings the
    class inherits are appended to the class docstring (in the order of
    :code:`PARAMETER_GROUPS`), which must end with its Parameters section.

    Parameters
    ----------
    cls : type
        Config class.

    Returns
    -------
    cls : type
        The class, with the parameters added to its docstring.
    """
    groups = {base.__name__: base for base in cls.__mro__[1:]}
    sections = [
        groups[name].__doc__.split("----------\n", 1)[1].rstrip() + "\n"
        for name in PARAMETER_GROUPS
        if name in groups
    ]
    cls.__doc__ = cls.__doc__.rstrip() + "\n" + "".join(sections)
    return cls


@dataclass
class ConfigBase:
    """Settings shared by all models.

    Parameters
    ----------
    init_method : str, optional
        Initialization method used by :code:`initialization` and
        :code:`train`: :code:`'random_state_time_course'`,
        :code:`'random_subset'`, :code:`'nfindr'` or
        :code:`'single_subject'`.
    n_init : int, optional
        Number of initializations.
    n_init_epochs : int, optional
        Number of epochs for each initialization.
    init_take : float, optional
        Fraction of the dataset to use in the initialization.
    batch_size : int
        Mini-batch size.
    learning_rate : float
        Learning rate.
    learning_rate_decay : float, optional
        Decay of the learning rate. In epoch :code:`e`, the learning rate is
        :code:`learning_rate * exp(-learning_rate_decay * e)`, where :code:`e`
        is counted from the end of KL annealing in models that use it.
    gradient_clip : float, optional
        Value to clip gradients by. This is the :code:`clipnorm` argument
        passed to the Keras optimizer.
    n_epochs : int
        Number of training epochs.
    optimizer : str, optional
        Name of a Keras optimizer.
    optimizer_kwargs : dict, optional
        Keyword arguments for the optimizer.
    loss_reduction : str, optional
        How should we reduce the time dimension in the loss? Either
        :code:`'mean'` or :code:`'sum'`.
    multi_gpu : bool, optional
        Should we use multiple GPUs for training? If so, the last batch of
        an epoch is dropped if it is smaller than :code:`batch_size` (for a
        Data object or a dataset from
        :func:`osl_dynamics.data.load_tfrecord_dataset`).
    best_of : int, optional
        Number of full training runs in :code:`train`. Each run includes its
        own initialization. The run with the lowest free energy is kept.
    """

    model_name: str = None

    # Initialization
    init_method: str = None
    n_init: int = None
    n_init_epochs: int = None
    init_take: float = 1.0

    # Training
    batch_size: int = None
    learning_rate: float = None
    learning_rate_decay: float = 0.1
    gradient_clip: float = None
    n_epochs: int = None
    optimizer: str = "adam"
    optimizer_kwargs: dict = None
    loss_reduction: str = "mean"
    multi_gpu: bool = False
    best_of: int = 1

    # Dimensions
    n_modes: int = None
    n_states: int = None
    n_channels: int = None
    sequence_length: int = None

    def load_arrays(self) -> None:
        """Load array settings passed as a path to a :code:`.npy` file."""
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is np.ndarray and isinstance(value, (str, os.PathLike)):
                setattr(self, field.name, np.load(value))

    def validate_training_parameters(self) -> None:
        if self.batch_size is None:
            raise ValueError("batch_size must be passed.")
        elif self.batch_size < 1:
            raise ValueError("batch_size must be one or greater.")

        if self.n_epochs is None:
            raise ValueError("n_epochs must be passed.")
        elif self.n_epochs < 1:
            raise ValueError("n_epochs must be one or greater.")

        if self.learning_rate is None:
            raise ValueError("learning_rate must be passed.")
        elif self.learning_rate < 0:
            raise ValueError("learning_rate must be greater than zero.")

        if self.learning_rate_decay < 0:
            raise ValueError("learning_rate_decay must be non-negative.")

        if self.loss_reduction not in ["mean", "sum"]:
            raise ValueError("loss_reduction must be 'mean' or 'sum'.")

        if not isinstance(self.optimizer, str):
            raise ValueError(
                "optimizer must be the name of a Keras optimizer, e.g. 'adam'. "
                "Use optimizer_kwargs for its settings."
            )

        if self.optimizer_kwargs is not None and not isinstance(
            self.optimizer_kwargs, dict
        ):
            raise ValueError("optimizer_kwargs must be a dictionary.")

        if "learning_rate" in (self.optimizer_kwargs or {}):
            raise ValueError(
                "Pass the learning rate with learning_rate, not optimizer_kwargs."
            )

    def validate_dimension_parameters(self) -> None:
        if self.n_modes is None and self.n_states is None:
            raise ValueError("Either n_modes or n_states must be passed.")

        if self.n_modes is not None:
            if self.n_modes == 1:
                raise ValueError(
                    "n_modes must be two or greater. Consider static analysis."
                )
            if self.n_modes < 1:
                raise ValueError("n_modes must be two or greater.")

        if self.n_states is not None and self.n_states < 1:
            raise ValueError("n_states must be one or greater.")

        if self.n_channels is None:
            raise ValueError("n_channels must be passed.")
        elif self.n_channels < 1:
            raise ValueError("n_channels must be one or greater.")

        if self.sequence_length is None:
            raise ValueError("sequence_length must be passed.")
        elif self.sequence_length < 1:
            raise ValueError("sequence_length must be one or greater.")

        if isinstance(self, VariationalConfig) and self.sequence_length < 2:
            raise ValueError("sequence_length must be two or greater.")


@dataclass
class MarkovConfig:
    """Settings for a hidden Markov chain.

    Parameters
    ----------
    initial_trans_prob : np.ndarray or str, optional
        Initialization for the transition probability matrix.
        A str is a path to a :code:`.npy` file.
    learn_trans_prob : bool, optional
        Should we update the transition probability matrix?
    trans_prob_prior : np.ndarray or str, optional
        Dirichlet prior for the transition probability matrix. Each row is
        the alpha parameters of the Dirichlet distribution.
        A str is a path to a :code:`.npy` file.
    trans_prob_update_delay : float, optional
        The transition probability matrix is updated with
        :code:`trans_prob = (1 - rho) * trans_prob + rho * estimate`, where
        :code:`rho = (100 * epoch / n_epochs + 1 + trans_prob_update_delay)
        ** -trans_prob_update_forget`. This is the delay parameter.
    trans_prob_update_forget : float, optional
        Forget parameter for the update of the transition probability matrix.
    initial_state_probs : np.ndarray or str, optional
        State probabilities at :code:`time=0`.
        A str is a path to a :code:`.npy` file.
    learn_initial_state_probs : bool, optional
        Should we update the initial state probabilities?
    baum_welch_implementation : str, optional
        Implementation of the Baum-Welch algorithm. Either :code:`'log'` or
        :code:`'rescale'`.
    """

    initial_trans_prob: np.ndarray = None
    learn_trans_prob: bool = True
    trans_prob_prior: np.ndarray = None
    trans_prob_update_delay: float = 5
    trans_prob_update_forget: float = 0.7

    initial_state_probs: np.ndarray = None
    learn_initial_state_probs: bool = True

    baum_welch_implementation: str = "log"

    def validate_markov_parameters(self) -> None:
        if self.initial_trans_prob is not None:
            if (
                not isinstance(self.initial_trans_prob, np.ndarray)
                or self.initial_trans_prob.ndim != 2
            ):
                raise ValueError("initial_trans_prob must be a 2D numpy array.")

            if np.any(self.initial_trans_prob < 0):
                raise ValueError("initial_trans_prob can't be negative.")

            if not all(np.isclose(np.sum(self.initial_trans_prob, axis=1), 1)):
                raise ValueError("rows of initial_trans_prob must sum to one.")

        if self.trans_prob_prior is not None:
            if (
                not isinstance(self.trans_prob_prior, np.ndarray)
                or self.trans_prob_prior.ndim != 2
            ):
                raise ValueError("trans_prob_prior must be a 2D numpy array.")

        if self.initial_state_probs is not None:
            if (
                not isinstance(self.initial_state_probs, np.ndarray)
                or self.initial_state_probs.ndim != 1
            ):
                raise ValueError("initial_state_probs must be a 1D numpy array.")

            if np.any(self.initial_state_probs < 0):
                raise ValueError("initial_state_probs can't be negative.")

            if not np.isclose(np.sum(self.initial_state_probs), 1):
                raise ValueError("initial_state_probs must sum to one.")

        if self.baum_welch_implementation not in ["log", "rescale"]:
            raise ValueError("baum_welch_implementation must be 'log' or 'rescale'.")


@dataclass
class KLAnnealingConfig:
    """Settings for KL annealing.

    Parameters
    ----------
    kl_annealing : bool, optional
        Should we anneal the KL loss? The KL loss is multiplied by a factor
        that increases from 0 to 1 over the annealing epochs.
    kl_annealing_curve : str, optional
        Shape of the annealing curve. Either :code:`'linear'` or :code:`'tanh'`.
    kl_annealing_sharpness : float, optional
        Sharpness of the annealing curve if :code:`kl_annealing_curve='tanh'`.
    n_kl_annealing_epochs : int, optional
        Number of epochs for KL annealing.
    """

    kl_annealing: bool = False
    kl_annealing_curve: Literal["linear", "tanh"] = None
    kl_annealing_sharpness: float = None
    n_kl_annealing_epochs: int = None

    def validate_kl_annealing_parameters(self) -> None:
        if not self.kl_annealing:
            return

        if self.kl_annealing_curve is None:
            raise ValueError(
                "If we are performing KL annealing, kl_annealing_curve must be passed."
            )

        if self.kl_annealing_curve not in ["linear", "tanh"]:
            raise ValueError("KL annealing curve must be 'linear' or 'tanh'.")

        if self.kl_annealing_curve == "tanh":
            if self.kl_annealing_sharpness is None:
                raise ValueError(
                    "kl_annealing_sharpness must be passed if "
                    "kl_annealing_curve='tanh'."
                )

            if self.kl_annealing_sharpness < 0:
                raise ValueError("KL annealing sharpness must be positive.")

        if self.n_kl_annealing_epochs is None:
            raise ValueError(
                "If we are performing KL annealing, "
                "n_kl_annealing_epochs must be passed."
            )

        if self.n_kl_annealing_epochs < 1:
            raise ValueError("Number of KL annealing epochs must be greater than zero.")


@dataclass
class VariationalConfig(KLAnnealingConfig):
    """Settings for amortized variational inference.

    Parameters
    ----------
    theta_std_epsilon : float, optional
        Value added to the standard deviation of the distributions of
        :code:`theta`.
    """

    theta_std_epsilon: float = 1e-6


@dataclass
class AlphaTemperatureConfig:
    """Settings for the softmax temperature of :code:`alpha`.

    Parameters
    ----------
    learn_alpha_temperature : bool, optional
        Should we learn the temperature of the softmax that calculates
        :code:`alpha` from :code:`theta`?
    initial_alpha_temperature : float, optional
        Initial value of the temperature.
    """

    learn_alpha_temperature: bool = False
    initial_alpha_temperature: float = 1.0

    def validate_alpha_parameters(self) -> None:
        if self.learn_alpha_temperature is None:
            self.learn_alpha_temperature = False

        if self.initial_alpha_temperature is None:
            self.initial_alpha_temperature = 1.0

        if self.initial_alpha_temperature <= 0:
            raise ValueError("initial_alpha_temperature must be greater than zero.")


@dataclass
class MVNConfig:
    """Settings for a multivariate normal observation model.

    Parameters
    ----------
    learn_means : bool
        Should we make the mean vectors trainable?
    learn_covariances : bool
        Should we make the covariance matrices trainable?
    initial_means : np.ndarray or str, optional
        Initialization for the mean vectors.
        A str is a path to a :code:`.npy` file.
    initial_covariances : np.ndarray or str, optional
        Initialization for the covariance matrices. If
        :code:`diagonal_covariances=True` and full matrices are passed, the
        diagonal is extracted.
        A str is a path to a :code:`.npy` file.
    covariances_epsilon : float, optional
        Value added to the diagonal of the covariances for numerical
        stability. Defaults to 1e-6 if :code:`learn_covariances=True`,
        otherwise 0.
    diagonal_covariances : bool, optional
        Should we learn diagonal covariances?
    means_regularizer : callable, optional
        Regularizer for the mean vectors. See
        :mod:`osl_dynamics.inference.regularizers`.
    covariances_regularizer : callable, optional
        Regularizer for the covariance matrices.
    """

    learn_means: bool = None
    learn_covariances: bool = None
    initial_means: np.ndarray = None
    initial_covariances: np.ndarray = None
    diagonal_covariances: bool = False
    covariances_epsilon: float = None
    means_regularizer: Callable = None
    covariances_regularizer: Callable = None

    def validate_mvn_parameters(self) -> None:
        if self.learn_means is None or self.learn_covariances is None:
            raise ValueError("learn_means and learn_covariances must be passed.")

        if self.covariances_epsilon is None:
            self.covariances_epsilon = 1e-6 if self.learn_covariances else 0.0

    def mvn_kwargs(self) -> dict:
        """Keyword arguments for an :code:`MVNLayer` (other than the number
        of states).

        Returns
        -------
        kwargs : dict
            Keyword arguments.
        """
        return {
            "n_channels": self.n_channels,
            "learn_means": self.learn_means,
            "learn_covariances": self.learn_covariances,
            "initial_means": self.initial_means,
            "initial_covariances": self.initial_covariances,
            "covariances_epsilon": self.covariances_epsilon,
            "diagonal_covariances": self.diagonal_covariances,
            "means_regularizer": self.means_regularizer,
            "covariances_regularizer": self.covariances_regularizer,
        }


@dataclass
class RNNConfig:
    """Settings for the inference and model networks.

    Parameters
    ----------
    inference_rnn_type : str, optional
        RNN for the inference network. Either :code:`'gru'` or :code:`'lstm'`.
    inference_n_layers : int, optional
        Number of layers in the inference network.
    inference_n_units : int
        Number of units in each layer of the inference network.
    inference_normalization : str, optional
        Normalization in the inference network. Either :code:`None`,
        :code:`'batch'` or :code:`'layer'`.
    inference_activation : str, optional
        Activation in the inference network, after normalization and before
        dropout, e.g. :code:`'relu'` or :code:`'elu'`.
    inference_dropout : float, optional
        Dropout rate in the inference network.
    inference_regularizer : str, optional
        Keras regularizer for the inference network.
    model_rnn_type : str, optional
        RNN for the model network. Either :code:`'gru'` or :code:`'lstm'`.
    model_n_layers : int, optional
        Number of layers in the model network.
    model_n_units : int
        Number of units in each layer of the model network.
    model_normalization : str, optional
        Normalization in the model network. Either :code:`None`,
        :code:`'batch'` or :code:`'layer'`.
    model_activation : str, optional
        Activation in the model network, after normalization and before
        dropout.
    model_dropout : float, optional
        Dropout rate in the model network.
    model_regularizer : str, optional
        Keras regularizer for the model network.
    """

    inference_rnn_type: str = "lstm"
    inference_n_layers: int = 1
    inference_n_units: int = None
    inference_normalization: str = None
    inference_activation: str = None
    inference_dropout: float = 0.0
    inference_regularizer: str = None

    model_rnn_type: str = "lstm"
    model_n_layers: int = 1
    model_n_units: int = None
    model_normalization: str = None
    model_activation: str = None
    model_dropout: float = 0.0
    model_regularizer: str = None

    def validate_rnn_parameters(self) -> None:
        if self.inference_n_units is None:
            raise ValueError("Please pass inference_n_units.")

        if self.model_n_units is None:
            raise ValueError("Please pass model_n_units.")

    def rnn_kwargs(self, prefix: str) -> dict:
        """Keyword arguments for an :code:`RNNLayer`.

        Parameters
        ----------
        prefix : str
            Either :code:`'inference'` or :code:`'model'`.

        Returns
        -------
        kwargs : dict
            Keyword arguments.
        """
        return {
            "rnn_type": getattr(self, f"{prefix}_rnn_type"),
            "normalization": getattr(self, f"{prefix}_normalization"),
            "activation": getattr(self, f"{prefix}_activation"),
            "n_layers": getattr(self, f"{prefix}_n_layers"),
            "n_units": getattr(self, f"{prefix}_n_units"),
            "dropout": getattr(self, f"{prefix}_dropout"),
            "regularizer": getattr(self, f"{prefix}_regularizer"),
        }


@dataclass
class SessionConfig:
    """Settings for session-specific observation model parameters.

    Parameters
    ----------
    n_sessions : int
        Number of sessions.
    embeddings_dim : int
        Dimension of the session embeddings.
    spatial_embeddings_dim : int
        Dimension of the spatial embeddings (embeddings of the group
        parameters).
    unit_norm_embeddings : bool, optional
        Should the embeddings of categorical session labels have unit norm?
    deviation_n_layers : int, optional
        Number of layers in the decoders of the session deviations.
    deviation_n_units : int, optional
        Number of units in each layer of the decoders.
    deviation_normalization : str, optional
        Normalization in the decoders. Either :code:`None`, :code:`'batch'`
        or :code:`'layer'`.
    deviation_activation : str, optional
        Activation in the decoders.
    deviation_dropout : float, optional
        Dropout rate in the decoders.
    deviation_regularizer : str, optional
        Keras regularizer for the decoders, e.g. :code:`'l1'`.
    deviation_regularizer_factor : float, optional
        Factor the regularization of the decoders is multiplied by.
    session_labels : list of osl_dynamics.data.SessionLabels, optional
        Labels for each session. Defaults to a categorical label with a
        different value for each session.
    """

    n_sessions: int = None
    embeddings_dim: int = None
    spatial_embeddings_dim: int = None
    unit_norm_embeddings: bool = False

    deviation_n_layers: int = 0
    deviation_n_units: int = None
    deviation_normalization: str = None
    deviation_activation: str = None
    deviation_dropout: float = 0.0
    deviation_regularizer: str = None
    deviation_regularizer_factor: float = 0.0

    session_labels: list = None

    def validate_session_parameters(self) -> None:
        if (
            self.n_sessions is None
            or self.embeddings_dim is None
            or self.spatial_embeddings_dim is None
        ):
            raise ValueError(
                "n_sessions, embeddings_dim and spatial_embeddings_dim must be passed."
            )

        if self.deviation_n_layers != 0 and self.deviation_n_units is None:
            raise ValueError("Please pass deviation_n_units.")

        if getattr(self, "diagonal_covariances", False):
            raise ValueError(
                "Diagonal covariances are not supported with session-specific "
                "parameters."
            )

        if not self.session_labels:
            self.session_labels = [
                SessionLabels("session_id", np.arange(self.n_sessions), "categorical")
            ]

        label_names = []
        for session_label in self.session_labels:
            if session_label.name in label_names:
                raise ValueError(f"Session label {session_label.name} is repeated.")
            label_names.append(session_label.name)

            if len(session_label.values) != self.n_sessions:
                raise ValueError(
                    f"Session label {session_label.name} must have "
                    f"{self.n_sessions} values."
                )

    def session_mvn_kwargs(self) -> dict:
        """Keyword arguments for a :code:`SessionMVNLayer` (other than the
        number of states). The config must also be an :code:`MVNConfig`.

        Returns
        -------
        kwargs : dict
            Keyword arguments.
        """
        kwargs = self.mvn_kwargs()
        del kwargs["diagonal_covariances"]
        deviation_kwargs = {
            "n_layers": self.deviation_n_layers,
            "n_units": self.deviation_n_units,
            "normalization": self.deviation_normalization,
            "activation": self.deviation_activation,
            "dropout": self.deviation_dropout,
            "regularizer": self.deviation_regularizer,
            "regularizer_factor": self.deviation_regularizer_factor,
        }
        return dict(
            kwargs,
            session_labels=self.session_labels,
            embeddings_dim=self.embeddings_dim,
            spatial_embeddings_dim=self.spatial_embeddings_dim,
            unit_norm_embeddings=self.unit_norm_embeddings,
            deviation_kwargs=deviation_kwargs,
        )
