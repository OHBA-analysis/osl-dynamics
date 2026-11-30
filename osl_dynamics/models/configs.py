"""Settings shared by several models."""

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from osl_dynamics.data import SessionLabels


def document_parameters(cls: type) -> type:
    """Class decorator that adds the parameters of the base classes to the
    docstring.

    The Parameters sections of the docstrings of the base classes (other than
    model configs) are appended to the class docstring, which must end with
    its Parameters section.
    """
    sections = []
    bases = [base for base in cls.__mro__[1:] if base.__name__ != "Config"]
    bases.sort(key=lambda base: base.__name__ == "ConfigBase")
    for base in bases:
        doc = base.__dict__.get("__doc__")
        if doc and "----------\n" in doc:
            sections.append(doc.split("----------\n", 1)[1].rstrip() + "\n")
    cls.__doc__ = cls.__doc__.rstrip() + "\n" + "".join(sections)
    return cls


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
        of states)."""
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
        number of states). The config must also be an :code:`MVNConfig`."""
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
