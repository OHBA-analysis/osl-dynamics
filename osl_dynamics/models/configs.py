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
