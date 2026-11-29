"""Base classes for models."""

import logging
import os
import pickle
import re
import uuid
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO
from typing import Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
import yaml
from tensorflow.data import Dataset

import osl_dynamics
from osl_dynamics import data
import osl_dynamics.data.tf as dtf
from osl_dynamics.inference import schedules
from osl_dynamics.inference.callbacks import (
    CheckpointCallback,
    ProgressBarCallback,
    SaveBestCallback,
    ScheduleCallback,
    SkippedStepsCallback,
    latest_checkpoint,
)
from osl_dynamics.inference.layers import MarkovChainLayer, ParameterLayer
from osl_dynamics.utils.misc import NumpyLoader
from osl_dynamics.utils.model import HTMLTable, LatexTable
from osl_dynamics.utils.progress import progress

_logger = logging.getLogger("osl-dynamics")

# Arguments of fit that train does not pass to the initialization
_FIT_ONLY_KWARGS = (
    "epochs",
    "save_best_after",
    "best_filepath",
    "checkpoint_freq",
    "checkpoint_dir",
)


@dataclass
class ConfigBase:
    """Settings shared by all models.

    Parameters
    ----------
    init_method : str, optional
        Initialization method used by :code:`initialization` and
        :code:`train`.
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
        Should we use multiple GPUs for training?
    best_of : int, optional
        Number of full training runs in :code:`train`. Each run includes its
        own initialization. The run with the lowest free energy is kept.
    """

    model_name: str = None

    # Initialization
    init_method: str = None
    n_init: int = None
    n_init_epochs: int = None
    init_take: float = 1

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

        if self.optimizer_kwargs is not None and not isinstance(
            self.optimizer_kwargs, dict
        ):
            raise ValueError("optimizer_kwargs must be a dictionary.")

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

        if self.n_channels is None:
            raise ValueError("n_channels must be passed.")
        elif self.n_channels < 1:
            raise ValueError("n_channels must be one or greater.")

        if self.sequence_length is None:
            raise ValueError("sequence_length must be passed.")
        elif self.sequence_length < 1:
            raise ValueError("sequence_length must be one or greater.")


def _draw(initializer: Callable, shape: tuple) -> tf.Tensor:
    """Draw values from a new copy of a Keras initializer.

    A Keras initializer without a seed returns the same values each time it
    is called, so a new copy gives new values.
    """
    return type(initializer).from_config(initializer.get_config())(shape)


def _reset_layer(layer: tf.keras.layers.Layer) -> None:
    """Re-initialize the weights of a layer and its sublayers.

    Keras layers are re-initialized with their initializers (the cell of a
    recurrent layer holds its initializers).
    """
    if isinstance(layer, (ParameterLayer, MarkovChainLayer)):
        layer.reset()
        return
    container = getattr(layer, "cell", layer)
    for key, initializer in list(vars(container).items()):
        if not key.endswith("_initializer") or not isinstance(
            initializer, tf.keras.initializers.Initializer
        ):
            continue
        if key == "recurrent_initializer":
            name = "recurrent_kernel"
        else:
            name = key[: -len("_initializer")]
        variable = getattr(container, name, None)
        if variable is not None:
            variable.assign(_draw(initializer, variable.shape))
    if container is not layer:
        return
    for sublayer in layer._flatten_layers(include_self=False, recursive=False):
        _reset_layer(sublayer)


class NetworkBase(tf.keras.Model):
    """Keras model with the training step shared by all models.

    Subclasses create their layers in :code:`__init__` and define
    :code:`call`, which returns a dict containing the loss terms named in
    :code:`loss_names` and any other outputs.

    Parameters
    ----------
    config : ConfigBase
        Settings for the model.
    """

    loss_names = ("ll_loss",)
    jit_compile_setting = "auto"

    # Do the inputs contain a session_id?
    session_inputs = False

    def __init__(self, config: ConfigBase) -> None:
        super().__init__(name=config.model_name)
        self.config = config
        self.loss_trackers = {
            name: tf.keras.metrics.Mean(name=name)
            for name in ("loss",) + self.loss_names
        }
        if "kl_loss" in self.loss_names:
            self.kl_factor = self.add_weight(
                name="kl_factor",
                shape=(),
                dtype="float32",
                initializer="zeros" if config.kl_annealing else "ones",
                trainable=False,
            )
        self.n_skipped_steps = tf.Variable(
            0,
            trainable=False,
            dtype=tf.int64,
            aggregation=tf.VariableAggregation.ONLY_FIRST_REPLICA,
        )
        self._infer_functions = {}

    @property
    def metrics(self) -> list:
        return list(self.loss_trackers.values())

    @property
    def input_sequence_length(self) -> int:
        """Number of time points in each sequence passed to the network."""
        return self.config.sequence_length

    def example_inputs(self) -> dict:
        """Inputs for a batch with one sequence of zeros."""
        shape = (1, self.input_sequence_length)
        inputs = {"data": tf.zeros(shape + (self.config.n_channels,))}
        if self.session_inputs:
            inputs["session_id"] = tf.zeros(shape, dtype=tf.int32)
        return inputs

    def build_network(self) -> None:
        """Create all weights by calling the network on example inputs."""
        self(self.example_inputs(), training=False)

    def regularization(self) -> tf.Tensor:
        """Regularization added to the loss during training."""
        return tf.constant(0.0)

    def anneal(self, kl_loss: tf.Tensor, training: bool) -> tf.Tensor:
        """KL loss multiplied by the KL annealing factor during training."""
        if training:
            return kl_loss * self.kl_factor
        return kl_loss

    def update_non_trainable_weights(self, outputs: dict, finite: tf.Tensor) -> None:
        """Update weights that are not trained with gradients.

        Called after the gradient update in each training step.

        Parameters
        ----------
        outputs : dict
            Outputs of :code:`call`.
        finite : tf.Tensor
            Boolean. Were the loss and gradients finite?
        """

    def train_step(self, data: dict) -> dict:
        """Training step.

        A step whose loss or gradients contain a NaN or inf is skipped: the
        weights and optimizer are left as they were and the batch is left out
        of the losses reported for the epoch.
        """
        context = tf.distribute.get_replica_context()

        with tf.GradientTape() as tape:
            outputs = self(data, training=True)
            loss_terms = {name: outputs[name] for name in self.loss_names}
            loss = tf.add_n(
                list(loss_terms.values()) + [self.regularization()] + self.losses
            )
            scaled_loss = loss / context.num_replicas_in_sync

        variables = self.trainable_variables
        gradients = tape.gradient(scaled_loss, variables)

        # Is everything finite on all replicas?
        tensors = [loss] + [
            g.values if isinstance(g, tf.IndexedSlices) else g
            for g in gradients
            if g is not None
        ]
        finite = tf.reduce_all([tf.reduce_all(tf.math.is_finite(t)) for t in tensors])
        n_not_finite = context.all_reduce(
            tf.distribute.ReduceOp.SUM, tf.cast(~finite, tf.float32)
        )
        finite = n_not_finite == 0

        # Update the weights, or skip the step
        def update(gradients):
            self.optimizer.apply_gradients(zip(gradients, variables))

        def apply(strategy, finite, gradients):
            tf.cond(
                strategy.experimental_local_results(finite)[0],
                lambda: strategy.extended.call_for_each_replica(
                    update, args=(gradients,)
                ),
                lambda: None,
            )

        context.merge_call(apply, args=(finite, gradients))
        self.n_skipped_steps.assign_add(tf.cast(~finite, tf.int64))
        self.update_non_trainable_weights(outputs, finite)

        # Losses for the epoch, leaving out a skipped step
        weight = tf.cast(finite, tf.float32)
        for name, value in dict(loss=loss, **loss_terms).items():
            value = tf.where(finite, value, tf.zeros_like(value))
            self.loss_trackers[name].update_state(value, sample_weight=weight)
        return {name: tracker.result() for name, tracker in self.loss_trackers.items()}

    def infer(self, inputs: dict, keys: Tuple[str, ...]) -> Dict[str, np.ndarray]:
        """Outputs of :code:`call` (not training) for a batch.

        Parameters
        ----------
        inputs : dict
            Batch.
        keys : tuple of str
            Outputs to return.

        Returns
        -------
        outputs : dict
            Requested outputs as numpy arrays.
        """
        keys = tuple(keys)
        if keys not in self._infer_functions:

            @tf.function(reduce_retracing=True)
            def function(inputs):
                outputs = self(inputs, training=False)
                return {key: outputs[key] for key in keys}

            self._infer_functions[keys] = function
        outputs = self._infer_functions[keys](inputs)
        return {key: value.numpy() for key, value in outputs.items()}

    def reset_weights(self, keep: Optional[List[str]] = None) -> None:
        """Re-initialize the weights of the layers.

        Parameters
        ----------
        keep : list of str, optional
            Names of the layers (attributes of the network) to not
            re-initialize.
        """
        keep = keep or []
        for name, layer in self.named_layers().items():
            if name not in keep:
                _reset_layer(layer)

    def named_layers(self) -> Dict[str, tf.keras.layers.Layer]:
        """Layers that are attributes of the network, keyed by attribute name."""
        return {
            name: value
            for name, value in vars(self).items()
            if isinstance(value, tf.keras.layers.Layer) and not name.startswith("_")
        }


def _edge_effects_step_size(sequence_length: int) -> int:
    """Step size for sequences with 50% overlap.

    Parameters
    ----------
    sequence_length : int
        Length of the sequences. Must be even.

    Returns
    -------
    step_size : int
        :code:`sequence_length // 2`.
    """
    if sequence_length % 2:
        raise ValueError(
            "remove_edge_effects requires an even sequence_length, "
            f"got {sequence_length}."
        )
    return sequence_length // 2


def _remove_edge_effects(x: np.ndarray, step_size: int) -> List[np.ndarray]:
    """Trim predictions made on sequences with 50% overlap.

    Each sequence is cut down to its central :code:`step_size` samples, so
    the pieces tile the time axis with no gaps or duplicates. The first and
    last sequence keep their outer edge. The output is truncated to the
    number of samples covered by non-overlapping sequences, so it lines up
    with :code:`Data.trim_time_series(sequence_length=...)`.

    Parameters
    ----------
    x : np.ndarray
        Predictions with shape (n_sequences, sequence_length, ...).
    step_size : int
        Number of samples between the start of consecutive sequences,
        :code:`sequence_length // 2`.

    Returns
    -------
    pieces : list of np.ndarray
        Trimmed predictions for each sequence, to be concatenated.
    """
    n_sequences, sequence_length = x.shape[:2]
    if 2 * step_size != sequence_length:
        raise ValueError("Sequences must have 50% overlap.")
    trim_start = (sequence_length - step_size) // 2
    trim_end = sequence_length - step_size - trim_start
    if n_sequences == 1:
        pieces = [x[0]]
    else:
        pieces = (
            [x[0, :-trim_end]]
            + list(x[1:-1, trim_start:-trim_end])
            + [x[-1, trim_start:]]
        )

    # Number of samples covered by non-overlapping sequences
    n_keep = ((n_sequences + 1) // 2) * sequence_length
    n_covered = sum(len(piece) for piece in pieces)
    if n_covered > n_keep:
        pieces[-1] = pieces[-1][: len(pieces[-1]) - (n_covered - n_keep)]
    return pieces


class ModelBase:
    """Base class for all models.

    A model holds its settings (:code:`config`) and a Keras network
    (:code:`network`) built from them.

    Parameters
    ----------
    config : ConfigBase
        Settings for the model.
    """

    config_type = None
    network_type = None
    osld_version = None

    def __init__(self, config: ConfigBase) -> None:
        self._identifier = uuid.uuid4().hex
        self.config = config
        if config.multi_gpu:
            self.strategy = tf.distribute.MirroredStrategy()
        else:
            self.strategy = tf.distribute.get_strategy()
        with self.strategy.scope():
            self.network = self.network_type(config)
            self.network.build_network()
            self.network.compile(
                optimizer=self._make_optimizer(),
                jit_compile=self.network.jit_compile_setting,
            )
            self.network.optimizer.build(self.network.trainable_variables)
            self._initial_optimizer_values = [
                (v, v.numpy()) for v in self.network.optimizer.variables
            ]

    def _make_optimizer(self) -> tf.keras.optimizers.Optimizer:
        options = dict(self.config.optimizer_kwargs or {})
        options.setdefault("learning_rate", self.config.learning_rate)
        if self.config.gradient_clip is not None:
            options.setdefault("clipnorm", self.config.gradient_clip)
        return tf.keras.optimizers.get(
            {"class_name": self.config.optimizer.lower(), "config": options}
        )

    @property
    def is_multi_gpu(self) -> bool:
        """Is the model trained with multiple GPUs?"""
        return isinstance(self.strategy, tf.distribute.MirroredStrategy)

    def _check_single_gpu(self) -> None:
        if self.is_multi_gpu:
            raise ValueError(
                "This method is not supported with multiple GPUs. "
                "Please load the model with "
                "osl_dynamics.models.load(..., single_gpu=True)."
            )

    def _retrace(self) -> None:
        """Rebuild the training step at the start of the next fit."""
        self.network.train_function = None

    # -------- Training -------- #

    def _schedules(
        self,
        epochs: int,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        """Values to set at the start of each epoch in :code:`fit`."""
        return {
            "learning_rate": self._learning_rate_schedule(
                learning_rate, learning_rate_decay
            )
        }

    def _learning_rate_schedule(
        self,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
        start: int = 0,
    ) -> Tuple[tf.Variable, Callable]:
        """Schedule for the learning rate, which decays from epoch
        :code:`start`. The arguments default to the config."""
        initial = learning_rate or self.config.learning_rate
        decay = (
            self.config.learning_rate_decay
            if learning_rate_decay is None
            else learning_rate_decay
        )
        return (
            self.network.optimizer.learning_rate,
            lambda epoch: schedules.learning_rate(epoch, initial, decay, start),
        )

    def _kl_factor_schedule(
        self, kl_annealing: Optional[bool], n_kl_annealing_epochs: Optional[int]
    ) -> Tuple[Tuple[tf.Variable, Callable], int]:
        """Schedule for the KL annealing factor and the number of annealing
        epochs (0 without annealing). The arguments default to the config."""
        config = self.config
        if kl_annealing is None:
            kl_annealing = config.kl_annealing
        if not kl_annealing:
            return (self.network.kl_factor, lambda epoch: 1.0), 0
        n_epochs = n_kl_annealing_epochs or config.n_kl_annealing_epochs

        def factor(epoch):
            return schedules.kl_annealing_factor(
                epoch,
                config.kl_annealing_curve,
                config.kl_annealing_sharpness,
                n_epochs,
            )

        return (self.network.kl_factor, factor), n_epochs

    def fit(
        self,
        training_data,
        epochs: Optional[int] = None,
        learning_rate: Optional[float] = None,
        learning_rate_decay: Optional[float] = None,
        callbacks: Optional[list] = None,
        verbose: int = 1,
        save_best_after: Optional[int] = None,
        best_filepath: Optional[str] = None,
        checkpoint_freq: Optional[int] = None,
        checkpoint_dir: Optional[str] = None,
        **schedule_kwargs,
    ) -> dict:
        """Train the model.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or tf.data.Dataset
            Training data.
        epochs : int, optional
            Number of epochs. Defaults to :code:`config.n_epochs`.
        learning_rate : float, optional
            Initial learning rate. Defaults to :code:`config.learning_rate`.
        learning_rate_decay : float, optional
            Decay of the learning rate. Defaults to
            :code:`config.learning_rate_decay`.
        callbacks : list, optional
            Keras callbacks.
        verbose : int, optional
            :code:`0` for no progress bars, :code:`1` for a progress bar for
            each epoch and :code:`2` for a single progress bar over the epochs.
        save_best_after : int, optional
            Epoch after which we save the model with the lowest loss. The best
            model is loaded at the end of training.
        best_filepath : str, optional
            Path to save the best model's weights to (a :code:`.weights.h5`
            file). Defaults to a file in :code:`/tmp/model_weights`.
        checkpoint_freq : int, optional
            Frequency (in epochs) of checkpoints.
        checkpoint_dir : str, optional
            Directory to save the config and the checkpoints (in
            :code:`<checkpoint_dir>/checkpoints`) to. Defaults to
            :code:`tmp`. Load with
            :code:`osl_dynamics.models.load(checkpoint_dir, from_checkpoint=True)`.
        **schedule_kwargs : keyword arguments, optional
            Model-specific settings for values that change during training,
            e.g. :code:`kl_annealing`.

        Returns
        -------
        history : dict
            Training history.
        """
        epochs = epochs or self.config.n_epochs
        dataset = self.make_dataset(training_data, shuffle=True, concatenate=True)
        steps_per_epoch = dtf.get_n_batches(dataset)

        if save_best_after is not None and epochs <= save_best_after:
            raise ValueError("save_best_after must be less than epochs.")

        fit_callbacks = list(callbacks or [])
        fit_callbacks.append(
            ScheduleCallback(
                self._schedules(
                    epochs, learning_rate, learning_rate_decay, **schedule_kwargs
                )
            )
        )
        if save_best_after is not None:
            fit_callbacks.append(
                SaveBestCallback(
                    save_best_after=save_best_after,
                    filepath=best_filepath
                    or f"/tmp/model_weights/best_{self._identifier}.weights.h5",
                )
            )
        if checkpoint_freq is not None:
            checkpoint_dir = checkpoint_dir or "tmp"
            self.save_config(checkpoint_dir)
            fit_callbacks.append(
                CheckpointCallback(
                    checkpoint_freq=checkpoint_freq,
                    checkpoint_dir=f"{checkpoint_dir}/checkpoints",
                )
            )
        fit_callbacks.append(
            SkippedStepsCallback(
                n_skipped_steps=self.network.n_skipped_steps,
                steps_per_epoch=steps_per_epoch,
            )
        )
        if verbose:
            mode = "steps" if verbose == 1 else "epochs"
            fit_callbacks.insert(0, ProgressBarCallback(mode=mode))

        try:
            history = self.network.fit(
                dataset.repeat(),
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                callbacks=fit_callbacks,
                verbose=0,
                shuffle=False,
            )
        finally:
            for callback in fit_callbacks:
                if isinstance(callback, ProgressBarCallback):
                    callback.close()

        return {
            key: list(map(float, values)) for key, values in history.history.items()
        }

    def initialization(
        self, *args, method: Optional[str] = None, **kwargs
    ) -> Optional[dict]:
        """Run an initialization method.

        Parameters
        ----------
        *args : arguments
            Arguments for the initialization method.
        method : str, optional
            Initialization method name. Defaults to :code:`config.init_method`.
        **kwargs : keyword arguments
            Keyword arguments for the initialization method.

        Returns
        -------
        history : dict
            Training history of the initialization.
        """
        method = method or self.config.init_method
        if method is None:
            _logger.warning(
                "No initialization method specified. Skipping initialization."
            )
            return
        if "_initialization" not in method:
            method += "_initialization"
        if not hasattr(self, method):
            raise AttributeError(
                f"{method} not implemented for model {self.config.model_name}."
            )
        return getattr(self, method)(*args, **kwargs)

    def train(
        self,
        training_data,
        best_of: Optional[int] = None,
        save_dir: Optional[str] = None,
        init_kwargs: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """Initialize and fit the model, keeping the best of several runs.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or tf.data.Dataset
            Training data.
        best_of : int, optional
            Number of runs. The run with the lowest free energy is kept.
            Defaults to :code:`config.best_of`.
        save_dir : str, optional
            Directory to save each run to. If None, the runs are not saved.
        init_kwargs : dict, optional
            Keyword arguments for :code:`initialization`, e.g.
            :code:`method`, :code:`n_init`, :code:`n_epochs` or
            :code:`stay_prob`.
        **kwargs : keyword arguments
            Keyword arguments for :code:`fit`. All except :code:`epochs` and
            the saving options (:code:`save_best_after`, :code:`best_filepath`,
            :code:`checkpoint_freq` and :code:`checkpoint_dir`) are also
            passed to :code:`initialization`.
        """
        best_of = best_of or self.config.best_of
        init_kwargs = {
            **{k: v for k, v in kwargs.items() if k not in _FIT_ONLY_KWARGS},
            **(init_kwargs or {}),
        }

        best_fe = np.inf
        best_weights = None
        best_run = None

        for run in range(best_of):
            if best_of > 1:
                _logger.info(f"Training run {run}")

            self.reset()
            init_history = self.initialization(training_data, **init_kwargs)
            history = self.fit(training_data, **kwargs)

            fe = self.free_energy(training_data)
            history["free_energy"] = fe
            if best_of > 1:
                _logger.info(f"Free energy (run {run}): {fe:.4f}")
            else:
                _logger.info(f"Free energy: {fe:.4f}")

            if fe < best_fe:
                best_weights = self.get_weights()
                best_fe = fe
                best_run = run

            if save_dir is not None:
                n_digits = len(str(best_of))
                model_dir = f"{save_dir}/run{run:0{n_digits}d}"
                self.save(model_dir)
                with open(f"{model_dir}/init_history.pkl", "wb") as file:
                    pickle.dump(init_history, file)
                with open(f"{model_dir}/history.pkl", "wb") as file:
                    pickle.dump(history, file)

        if best_run is None:
            raise ValueError(
                "No valid training runs were found. "
                "The free energy was NaN for every run."
            )

        if best_of > 1:
            _logger.info(f"Best run: {best_run}")
        self.reset()
        self.set_weights(best_weights)

    def _refit_sessions(
        self,
        training_data,
        freeze: List[str],
        session_result: Callable,
        desc: str,
        **fit_kwargs,
    ) -> list:
        """Train a copy of the model on each session.

        The weights are set back to their current values after each session.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or list of tf.data.Dataset
            Training data.
        freeze : list of str
            Names of the layers to hold fixed.
        session_result : callable
            Called with the data for a session after training on it. Returns
            the result for the session.
        desc : str
            Description for the progress bar.
        **fit_kwargs : keyword arguments
            Keyword arguments for :code:`fit`.

        Returns
        -------
        results : list
            Result for each session.
        """
        from osl_dynamics.utils.logger import set_logging_level

        @contextmanager
        def session(i):
            if isinstance(training_data, list):
                yield training_data[i]
            else:
                with training_data.set_keep(i):
                    yield training_data

        if isinstance(training_data, list):
            n_sessions = len(training_data)
        else:
            n_sessions = training_data.n_sessions

        weights = self.get_weights()
        results = []
        sessions = progress(range(n_sessions), desc=desc)
        with self.freeze(*freeze), set_logging_level(_logger, logging.WARNING):
            for i in sessions:
                self.reset_optimizer()
                with session(i) as data:
                    self.fit(data, verbose=0, **fit_kwargs)
                    results.append(session_result(data))
                self.set_weights(weights)
        self.reset_optimizer()
        return results

    # -------- Weights -------- #

    def get_weights(self) -> list:
        """Values of all weights in the network."""
        return self.network.get_weights()

    def set_weights(self, weights: list) -> None:
        """Set the values of all weights in the network.

        Parameters
        ----------
        weights : list of np.ndarray
            Values from :code:`get_weights`.
        """
        self.network.set_weights(weights)

    def save_weights(self, filepath: str) -> None:
        """Save the weights of the network.

        Parameters
        ----------
        filepath : str
            Path to a :code:`.weights.h5` file.
        """
        self.network.save_weights(filepath)

    def load_weights(self, filepath: str) -> None:
        """Load the weights of the network.

        Parameters
        ----------
        filepath : str
            Path to a :code:`.weights.h5` file.
        """
        with self.strategy.scope():
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="Skipping variable loading for optimizer"
                )
                self.network.load_weights(filepath)

    def reset_weights(self, keep: Optional[List[str]] = None) -> None:
        """Re-initialize the weights.

        Weights are given new random values. If a parameter has been set with
        :code:`update_initializer=True` (e.g. :code:`set_covariances` or an
        initialization method), it is reset to that value instead.

        Parameters
        ----------
        keep : list of str, optional
            Names of the layers of the network to not re-initialize.
        """
        self.network.reset_weights(keep=keep)

    def reset_optimizer(self) -> None:
        """Set the optimizer variables (e.g. moments and learning rate) back
        to their initial values."""
        for variable, value in self._initial_optimizer_values:
            variable.assign(value)

    def reset(self) -> None:
        """Re-initialize the weights and reset the optimizer."""
        self.reset_weights()
        self.reset_optimizer()

    @contextmanager
    def freeze(self, *names: str) -> Generator:
        """Context manager to hold layers of the network fixed during training.

        Parameters
        ----------
        *names : str
            Names of the layers (attributes of :code:`network`).
        """
        available = self.network.named_layers()
        for name in names:
            if name not in available:
                raise ValueError(
                    f"No layer called {name}. Available layers: {list(available)}"
                )
        layers = [available[name] for name in names]
        original = [layer.trainable for layer in layers]
        try:
            for layer in layers:
                layer.trainable = False
            self._retrace()
            yield
        finally:
            for layer, trainable in zip(layers, original):
                layer.trainable = trainable
            self._retrace()

    # -------- Data -------- #

    def make_dataset(
        self,
        inputs: Union["data.Data", str, np.ndarray, Dataset],
        shuffle: bool = False,
        concatenate: bool = False,
        step_size: Optional[int] = None,
        drop_last_batch: bool = False,
    ) -> Union[Dataset, List[Dataset]]:
        """Convert a Data object into a TensorFlow Dataset.

        Parameters
        ----------
        inputs : osl_dynamics.data.Data or str or np.ndarray or tf.data.Dataset
            Data object. A :code:`str` or :code:`np.ndarray` is first
            converted into a Data object. A dataset (e.g. from
            :func:`osl_dynamics.data.load_tfrecord_dataset`) or list of
            datasets is passed through.
        shuffle : bool, optional
            Should we shuffle the data? A prebuilt dataset is used as is,
            but a shuffled one is rejected if ordered per-session output
            is needed (:code:`shuffle=False, concatenate=False`).
        concatenate : bool, optional
            Should we return a single dataset or a list of datasets (one for
            each session)?
        step_size : int, optional
            Number of samples to slide the sequence across the data. Default
            is no overlap. A prebuilt dataset must have been made with the
            requested step size.
        drop_last_batch : bool, optional
            Should we drop the last batch if it is smaller than the batch size?
            Ignored for a prebuilt dataset.

        Returns
        -------
        dataset : tf.data.Dataset or list
            Dataset or list of datasets.
        """
        if isinstance(inputs, (str, np.ndarray)):
            inputs = data.Data(inputs)

        if isinstance(inputs, data.Data):
            if self.is_multi_gpu:
                _logger.warning(
                    "Using multiple GPUs with a Data object. Consider a "
                    "TFRecord dataset (Data.save_tfrecord_dataset and "
                    "load_tfrecord_dataset) for better performance."
                )
            return inputs.dataset(
                self.network.input_sequence_length,
                self.config.batch_size,
                shuffle=shuffle,
                concatenate=concatenate,
                step_size=step_size,
                drop_last_batch=drop_last_batch,
            )

        # Prebuilt datasets: check they were made with the settings needed
        for dataset in inputs if isinstance(inputs, list) else [inputs]:
            metadata = getattr(dataset, "osld_metadata", {})
            if not shuffle and not concatenate and metadata.get("shuffle", False):
                raise ValueError(
                    "An unshuffled dataset is needed here to keep the time "
                    "points in order. Load the dataset with shuffle=False "
                    "and concatenate=False."
                )
            if step_size is not None:
                if metadata.get("step_size") != step_size:
                    raise ValueError(
                        f"A dataset made with step_size={step_size} is needed "
                        "(e.g. to remove edge effects). Pass the Data object "
                        "instead, or save a TFRecord dataset with "
                        f"step_size={step_size}."
                    )
                if metadata.get("n_sessions", 1) > 1:
                    raise ValueError(
                        "A dataset with one session per dataset is needed "
                        "(e.g. to remove edge effects). Load the dataset "
                        "with concatenate=False."
                    )

        if isinstance(inputs, Dataset) and not concatenate:
            return [inputs]

        return inputs

    def get_training_time_series(
        self,
        training_data: "data.Data",
        prepared: bool = True,
        concatenate: bool = False,
    ) -> Union[np.ndarray, list]:
        """Time series used for training, trimmed to whole sequences.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data
            Data object.
        prepared : bool, optional
            Should we return the prepared data? If not, we return the raw data.
        concatenate : bool, optional
            Should we concatenate the data for each session?

        Returns
        -------
        training_data : np.ndarray or list
            Training data time series.
        """
        return training_data.trim_time_series(
            self.network.input_sequence_length,
            prepared=prepared,
            concatenate=concatenate,
        )

    def _static_loss_scale(self, n_sequences: int) -> float:
        """Scale for losses that do not depend on time (e.g. regularizers).

        The losses are divided by the number of sequences in the training
        data, and by the sequence length if :code:`loss_reduction='mean'`.
        """
        scale = 1.0 / n_sequences
        if self.config.loss_reduction == "mean":
            scale /= self.config.sequence_length
        return scale

    def _infer(
        self,
        dataset,
        keys: Tuple[str, ...],
        desc: str,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Union[Dict[str, np.ndarray], Dict[str, list]]:
        """Outputs of the network for each session, concatenated over time.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        keys : tuple of str
            Outputs to return. Each must have shape (batch_size, n_times, ...),
            where n_times is the number of time points in each output
            sequence.
        desc : str
            Description for the progress bar.
        concatenate : bool, optional
            Should we concatenate the sessions?
        remove_edge_effects : bool, optional
            Should we predict with sequences that overlap by 50% and keep only
            the central half of each sequence?
        verbose : int, optional
            Pass :code:`0` for no progress bar.

        Returns
        -------
        outputs : dict
            Each output, as an array (one session or :code:`concatenate=True`)
            or a list of arrays (one for each session).
        """
        self._check_single_gpu()
        step_size = None
        if remove_edge_effects:
            step_size = _edge_effects_step_size(self.network.input_sequence_length)
        datasets = self.make_dataset(dataset, step_size=step_size)

        if len(datasets) == 1:
            sessions = [progress(datasets[0], desc=desc, disable=not verbose)]
        else:
            sessions = progress(datasets, desc=desc, disable=not verbose)

        outputs = {key: [] for key in keys}
        for batches in sessions:
            session = {key: [] for key in keys}
            for batch in batches:
                for key, value in self.network.infer(batch, keys).items():
                    session[key].append(value)
            for key in keys:
                value = np.concatenate(session[key])
                if remove_edge_effects:
                    value = _remove_edge_effects(
                        value, _edge_effects_step_size(value.shape[1])
                    )
                outputs[key].append(np.concatenate(value))

        for key in keys:
            if concatenate or len(outputs[key]) == 1:
                outputs[key] = np.concatenate(outputs[key])
        return outputs

    # -------- Summary -------- #

    def summary(self) -> None:
        """Print a summary of the network."""
        self.network.summary()

    def summary_table(self, renderer: str = "html") -> str:
        """Summary of the network as a table.

        Parameters
        ----------
        renderer : str, optional
            Either :code:`'html'` or :code:`'latex'`.

        Returns
        -------
        table : str
            Summary of the network as a table.
        """
        stringio = StringIO()
        self.network.summary(print_fn=lambda s, **kwargs: stringio.write(s + "\n"))
        summary = stringio.getvalue()

        header_line = summary.splitlines()[2]
        headers = [h.strip() for h in re.split(r"┃", header_line) if h.strip() != ""]
        renderers = {"html": HTMLTable, "latex": LatexTable}
        table = renderers.get(renderer, HTMLTable)(headers)
        for line in summary.splitlines():
            elements = [e.strip() for e in line.split("│")]
            if len(elements) == 1:
                if "params" in elements[0]:
                    elements = re.search(r"(.*? params): (.*?)$", elements[0]).groups()
                    elements = [*elements] + [""] * (len(headers) - len(elements))
                else:
                    continue
            else:
                elements = elements[1:-1]
            table += elements
        return table.output()

    def _repr_html_(self) -> str:
        """Display the model as an HTML table in Jupyter notebooks."""
        return self.summary_table("html")

    # -------- Saving and loading -------- #

    def save_config(self, dirname: str) -> None:
        """Save the config as :code:`<dirname>/config.yml`.

        Parameters
        ----------
        dirname : str
            Directory to save :code:`config.yml` in.
        """
        os.makedirs(dirname, exist_ok=True)
        with open(f"{dirname}/config.yml", "w") as file:
            file.write(f"# osl-dynamics version: {osl_dynamics.__version__}\n")
            yaml.dump(self.config.__dict__.copy(), file)

    def save(self, dirname: str) -> None:
        """Save the config and weights.

        Parameters
        ----------
        dirname : str
            Directory to save the config and weights in.
        """
        self.save_config(dirname)
        self.save_weights(f"{dirname}/model.weights.h5")

    @staticmethod
    def load_config(dirname: str) -> Tuple[dict, Optional[str]]:
        """Load a config from :code:`<dirname>/config.yml`.

        Parameters
        ----------
        dirname : str
            Directory containing :code:`config.yml`.

        Returns
        -------
        config : dict
            Values used to create the config.
        version : str
            Version of osl-dynamics used to save the config.
        """
        with open(f"{dirname}/config.yml", "r") as file:
            text = file.read()
        config_dict = yaml.load(text, NumpyLoader)
        match = re.search(r"# osl-dynamics version: (.*)", text)
        version = match.group(1).strip() if match else None
        return config_dict, version

    @classmethod
    def load(
        cls, dirname: str, from_checkpoint: bool = False, single_gpu: bool = True
    ) -> "ModelBase":
        """Load a model saved with :code:`save`.

        Parameters
        ----------
        dirname : str
            Directory containing :code:`config.yml` and the weights.
        from_checkpoint : bool, optional
            Should we load the weights from the latest checkpoint in
            :code:`<dirname>/checkpoints`? The optimizer state is not restored.
        single_gpu : bool, optional
            Should we load the model on a single GPU?

        Returns
        -------
        model : Model
            Model object.
        """
        _logger.info(f"Loading model: {dirname}")
        config_dict, version = cls.load_config(dirname)
        if single_gpu:
            config_dict["multi_gpu"] = False
        model = cls(cls.config_type(**config_dict))
        model.osld_version = version
        if from_checkpoint:
            filepath = latest_checkpoint(f"{dirname}/checkpoints")
            _logger.info(f"Loading checkpoint: {filepath}")
            model.load_weights(filepath)
        else:
            model.load_weights(f"{dirname}/model.weights.h5")
        return model
