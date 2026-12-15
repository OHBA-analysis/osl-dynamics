"""Utility and helper functions.

Modules
-------
- :py:mod:`~osl_dynamics.utils.array_ops` — Array operations (covariance ↔
  correlation conversions, matrix decompositions, etc.).
- :py:mod:`~osl_dynamics.utils.devices` — TensorFlow device settings (GPU
  memory growth, GPU selection, XLA support, log messages).
- :py:mod:`~osl_dynamics.utils.logger` — Logging utilities for pipeline
  scripts.
- :py:mod:`~osl_dynamics.utils.misc` — Miscellaneous helpers (random seeds,
  FSL setup, YAML loading).
- :py:mod:`~osl_dynamics.utils.plotting` — Plotting functions (brain
  surfaces, power maps, PSDs, state time courses, networks).
- :py:mod:`~osl_dynamics.utils.progress` — Progress bars, including for
  functions applied in parallel.
- :py:mod:`~osl_dynamics.utils.records` — Records of what produced a fif
  file (e.g. its parcellation), in its description, as osl-ephys writes them.
- :py:mod:`~osl_dynamics.utils.tables` — Text, HTML and LaTeX tables (used
  for model summaries).
- :py:mod:`~osl_dynamics.utils.sklearn_wrappers` — Scikit-learn compatible
  wrappers for osl-dynamics models.
- :py:mod:`~osl_dynamics.utils.topoplots` — Sensor-space topographic plots.
- :py:mod:`~osl_dynamics.utils.workbench` — HCP Workbench integration for
  cortical surface visualization.
"""

import importlib

from osl_dynamics.utils.misc import set_random_seed, setup_fsl

# Submodules are imported on first use because some (e.g. plotting) are slow
# to import
_submodules = [
    "array_ops",
    "devices",
    "logger",
    "misc",
    "plotting",
    "progress",
    "records",
    "sklearn_wrappers",
    "tables",
    "topoplots",
    "workbench",
]


def __getattr__(name):
    if name in _submodules:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + _submodules)
