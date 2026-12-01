"""Base classes and settings shared by the models.

Modules
-------
- :py:mod:`~osl_dynamics.models.base.configs`: settings shared by all models
  (``ConfigBase``) and groups of settings shared by several models.
- :py:mod:`~osl_dynamics.models.base.model`: ``KerasModelBase`` (training
  step) and ``ModelBase`` (``fit``, ``train``, ``freeze``, ``save``/``load``,
  etc.).
- :py:mod:`~osl_dynamics.models.base.markov`: models with a hidden Markov
  chain (HMM, HMM-Poisson, HMM-Dirichlet, HIVE). The posterior of the states
  is calculated with the Baum-Welch algorithm and the transition probability
  matrix is updated with an exponential moving average.
- :py:mod:`~osl_dynamics.models.base.variational`: models trained with
  amortized variational inference (DyNeMo, SC-DyNeMo, DyNeStE, M-DyNeMo,
  DIVE).
- :py:mod:`~osl_dynamics.models.base.initialization`: initialization methods
  of every model (multi-start: candidate initializations are trained briefly
  and the best is kept).
- :py:mod:`~osl_dynamics.models.base.nfindr`: N-FINDR estimate of mode
  covariances, used by the :code:`nfindr` initialization.
- :py:mod:`~osl_dynamics.models.base.observation`: getters, setters and
  regularizers shared by models with the same observation model.
- :py:mod:`~osl_dynamics.models.base.legacy`: loading models saved with
  osl-dynamics 3.0 to 3.9.

All classes can be imported from :code:`osl_dynamics.models.base`.
"""

from osl_dynamics.models.base.configs import (
    document_parameters,
    ConfigBase,
    MarkovConfig,
    KLAnnealingConfig,
    VariationalConfig,
    AlphaTemperatureConfig,
    MVNConfig,
    RNNConfig,
    SessionConfig,
)
from osl_dynamics.models.base.initialization import InitializationMixin
from osl_dynamics.models.base.nfindr import nfindr_covariances
from osl_dynamics.models.base.model import (
    KerasModelBase,
    ModelBase,
)
from osl_dynamics.models.base.markov import (
    MarkovKerasModelBase,
    MarkovModelBase,
)
from osl_dynamics.models.base.variational import (
    VariationalKerasModelBase,
    VariationalModelBase,
)
from osl_dynamics.models.base.observation import (
    MVNMixin,
    SessionMVNMixin,
)

__all__ = [
    "document_parameters",
    "ConfigBase",
    "MarkovConfig",
    "KLAnnealingConfig",
    "VariationalConfig",
    "AlphaTemperatureConfig",
    "MVNConfig",
    "RNNConfig",
    "SessionConfig",
    "InitializationMixin",
    "nfindr_covariances",
    "KerasModelBase",
    "ModelBase",
    "MarkovKerasModelBase",
    "MarkovModelBase",
    "VariationalKerasModelBase",
    "VariationalModelBase",
    "MVNMixin",
    "SessionMVNMixin",
]
