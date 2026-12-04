"""Models and analysis tools for dynamics in neuroimaging data.

Subpackages
-----------
- :py:mod:`~osl_dynamics.meeg` — M/EEG preprocessing, source reconstruction
  and parcellation.
- :py:mod:`~osl_dynamics.data` — Loading and preparing data.
- :py:mod:`~osl_dynamics.models` — Generative models (HMM, DyNeMo, etc.).
- :py:mod:`~osl_dynamics.inference` — Layers, callbacks and utilities used
  by the models.
- :py:mod:`~osl_dynamics.analysis` — Post-hoc analysis of inferred
  state/mode dynamics (spectra, power maps, connectivity, summary
  statistics).
- :py:mod:`~osl_dynamics.stats` — Statistical significance testing.
- :py:mod:`~osl_dynamics.simulation` — Simulated time series data.
- :py:mod:`~osl_dynamics.config_api` — Running pipelines from a config.
- :py:mod:`~osl_dynamics.files` — Data files (parcellations, masks,
  surfaces).
- :py:mod:`~osl_dynamics.utils` — Plotting and helper functions.
"""

import logging
import os
from importlib.metadata import PackageNotFoundError, version

# Hide the INFO messages of TensorFlow's C++ code (it must be set before
# TensorFlow is imported)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

from osl_dynamics.utils.logger import (
    _setup_logger,
    _setup_tensorflow_import_message,
    set_verbosity,
)

_setup_logger()
_setup_tensorflow_import_message()

from osl_dynamics.config_api.pipeline import run_pipeline
from osl_dynamics import meeg

# Setup the version
try:
    __version__ = version("osl-dynamics")
except PackageNotFoundError:
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError

logging.getLogger("osl-dynamics").debug("Version %s", __version__)
del logging, os, _setup_logger, _setup_tensorflow_import_message
