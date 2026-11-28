"""TensorFlow layers, callbacks, and utilities used by the models.

This subpackage contains the building blocks that the model classes in
:py:mod:`osl_dynamics.models` use internally. Most users will not need to
interact with this subpackage directly.

Modules
-------
- :py:mod:`~osl_dynamics.inference.layers` — Keras layers used by the
  networks (parameters, observation models, Markov chain, RNNs, session
  deviations).
- :py:mod:`~osl_dynamics.inference.ops` — TensorFlow functions used by the
  layers (forward-backward algorithm, log-likelihoods, KL divergences,
  sampling).
- :py:mod:`~osl_dynamics.inference.regularizers` — Regularizers (priors) for
  observation model parameters.
- :py:mod:`~osl_dynamics.inference.schedules` — Values that change with the
  epoch during training (learning rate, KL annealing, EMA decay,
  Gumbel-Softmax temperature).
- :py:mod:`~osl_dynamics.inference.callbacks` — Training callbacks
  (progress bars, schedules, checkpoints, diagnostics).
- :py:mod:`~osl_dynamics.inference.metrics` — Evaluation metrics.
- :py:mod:`~osl_dynamics.inference.modes` — Utilities for manipulating
  inferred mode/state time courses (reordering, matching, correlation).
- :py:mod:`~osl_dynamics.inference.tf_ops` — TensorFlow utility operations.
"""

from osl_dynamics.inference import metrics
from osl_dynamics.inference import modes
from osl_dynamics.inference import tf_ops
