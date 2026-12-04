"""Data loading and preparation.

The main entry point is the :py:class:`Data` class, which handles loading
time series data from various formats (NumPy, MATLAB, FIF) and preparing
it for model training.

Modules
-------
- :py:mod:`~osl_dynamics.data.base` — :py:class:`Data` class for loading
  and preparing data, and :py:class:`SessionLabels` for associating
  metadata with sessions.
- :py:mod:`~osl_dynamics.data.processing` — Data preparation methods
  (standardization, time-delay embedding, PCA, amplitude envelope) called
  via :py:meth:`Data.prepare`.
- :py:mod:`~osl_dynamics.data.rw` — Low-level read/write functions for
  different file formats.
- :py:mod:`~osl_dynamics.data.task` — Utilities for epoching and working
  with task data.
- :py:mod:`~osl_dynamics.data.sign_flipping` — Aligning the sign of each
  channel across sessions.
- :py:mod:`~osl_dynamics.data.tf` — TensorFlow dataset utilities (sequence
  indexing, batching, TFRecord I/O).

Tutorials
---------
- :doc:`Loading Data </tutorials_build/1-1_data_loading>`
- :doc:`Preparing M/EEG Data </tutorials_build/1-2_data_prepare_meg>`
- :doc:`Preparing fMRI Data </tutorials_build/1-3_data_prepare_fmri>`
- :doc:`Time-Delay Embedding </tutorials_build/1-4_data_time_delay_embedding>`
"""

from typing import List, Union

from osl_dynamics.data.base import Data, SessionLabels
from osl_dynamics.data.tf import load_tfrecord_config, load_tfrecord_dataset

# Data that models accept: a Data object, a TensorFlow dataset or a list of
# datasets (one for each session)
TrainingData = Union[Data, "tf.data.Dataset", List["tf.data.Dataset"]]

__all__ = [
    "Data",
    "SessionLabels",
    "TrainingData",
    "load_tfrecord_config",
    "load_tfrecord_dataset",
]
