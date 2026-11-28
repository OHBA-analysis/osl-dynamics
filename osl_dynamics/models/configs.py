"""Settings shared by several models."""

from dataclasses import dataclass
from typing import Callable

import numpy as np


def add_parameters(*sections: str) -> Callable:
    """Class decorator that appends parameter descriptions to a docstring.

    Each section is a string of numpydoc parameter entries indented by four
    spaces. They are added to the end of the class docstring, which must end
    with its Parameters section.
    """

    def decorator(cls):
        cls.__doc__ = cls.__doc__.rstrip() + "\n" + "".join(sections)
        return cls

    return decorator


MVN_PARAMETERS = """
    learn_means : bool
        Should we make the mean vectors trainable?
    learn_covariances : bool
        Should we make the covariance matrices trainable?
    initial_means : np.ndarray, optional
        Initialization for the mean vectors.
    initial_covariances : np.ndarray, optional
        Initialization for the covariance matrices. If
        :code:`diagonal_covariances=True` and full matrices are passed, the
        diagonal is extracted.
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


@dataclass
class MVNConfig:
    """Settings for a multivariate normal observation model."""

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


RNN_PARAMETERS = """
    inference_rnn : str, optional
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
    model_rnn : str, optional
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


@dataclass
class RNNConfig:
    """Settings for the inference and model networks."""

    inference_rnn: str = "lstm"
    inference_n_layers: int = 1
    inference_n_units: int = None
    inference_normalization: str = None
    inference_activation: str = None
    inference_dropout: float = 0.0
    inference_regularizer: str = None

    model_rnn: str = "lstm"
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

    def rnn_kwargs(self, network: str) -> dict:
        """Keyword arguments for an :code:`RNNLayer`.

        Parameters
        ----------
        network : str
            Either :code:`'inference'` or :code:`'model'`.
        """
        return {
            "rnn_type": getattr(self, f"{network}_rnn"),
            "normalization": getattr(self, f"{network}_normalization"),
            "activation": getattr(self, f"{network}_activation"),
            "n_layers": getattr(self, f"{network}_n_layers"),
            "n_units": getattr(self, f"{network}_n_units"),
            "dropout": getattr(self, f"{network}_dropout"),
            "regularizer": getattr(self, f"{network}_regularizer"),
        }
