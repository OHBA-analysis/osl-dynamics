"""Keras layers used to build the models.

Modules
-------
- :py:mod:`~osl_dynamics.inference.layers.parameters` — learnable parameters
  (vectors, covariance, correlation and diagonal matrices, concentrations).
- :py:mod:`~osl_dynamics.inference.layers.observation` — observation models
  (multivariate normal, mixture, multi-dynamic, Poisson, Dirichlet).
- :py:mod:`~osl_dynamics.inference.layers.markov` — hidden Markov chain.
- :py:mod:`~osl_dynamics.inference.layers.neural_networks` — recurrent and
  multi-layer perceptron layers.
- :py:mod:`~osl_dynamics.inference.layers.sessions` — session embeddings and
  session-specific observation model parameters.

All layers can be imported from :code:`osl_dynamics.inference.layers`.
"""

from osl_dynamics.inference.layers.parameters import (
    ParameterLayer,
    VectorsLayer,
    CovarianceMatricesLayer,
    CorrelationMatricesLayer,
    DiagonalMatricesLayer,
    OscillatorCovarianceMatricesLayer,
    ConcentrationLayer,
)
from osl_dynamics.inference.layers.observation import (
    MVNLayer,
    MixtureMVNLayer,
    MultiDynamicMVNLayer,
    PoissonLayer,
    DirichletLayer,
)
from osl_dynamics.inference.layers.neural_networks import (
    RNNLayer,
    MultiLayerPerceptronLayer,
)
from osl_dynamics.inference.layers.sessions import (
    EmbeddingLayer,
    SessionDeviationLayer,
    SessionMVNLayer,
)
from osl_dynamics.inference.layers.markov import (
    MarkovChainLayer,
)

__all__ = [
    "ParameterLayer",
    "VectorsLayer",
    "CovarianceMatricesLayer",
    "CorrelationMatricesLayer",
    "DiagonalMatricesLayer",
    "OscillatorCovarianceMatricesLayer",
    "ConcentrationLayer",
    "MVNLayer",
    "MixtureMVNLayer",
    "MultiDynamicMVNLayer",
    "PoissonLayer",
    "DirichletLayer",
    "RNNLayer",
    "MultiLayerPerceptronLayer",
    "EmbeddingLayer",
    "SessionDeviationLayer",
    "SessionMVNLayer",
    "MarkovChainLayer",
]
