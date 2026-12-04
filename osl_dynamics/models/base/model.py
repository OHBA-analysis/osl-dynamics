"""Base classes for models."""

import dataclasses
import inspect
import logging
import os
import pickle
import re
import uuid
import warnings
from contextlib import contextmanager
from typing import Callable, Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
import yaml
from tensorflow.data import Dataset

import osl_dynamics
from osl_dynamics import data
import osl_dynamics.data.tf as dtf
from osl_dynamics.data import TrainingData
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
from osl_dynamics.models.base import legacy
from osl_dynamics.models.base.configs import ConfigBase
from osl_dynamics.models.base.initialization import InitializationMixin
from osl_dynamics.utils.logger import set_logging_level
from osl_dynamics.utils.misc import NumpyLoader
from osl_dynamics.utils.tables import HTMLTable, LatexTable, TextTable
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


class KerasModelBase(tf.keras.Model):
    """Keras model with the training step shared by all models.

    Subclasses create their layers in :code:`__init__`, including an
    observation model, :code:`obs_model`, with a :code:`regularization()`
    method. They define :code:`call`, which returns a dict containing the
    loss terms named in :code:`loss_names` and any other outputs.

    Parameters
    ----------
    config : ConfigBase
        Settings for the model.
    """

    # Outputs of call that are added to give the loss
    loss_names = ("nll_loss",)

    # Value of jit_compile the Keras model is compiled with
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
        """Number of time points in each sequence passed to the Keras model."""
        return self.config.sequence_length

    def example_inputs(self) -> dict:
        """Inputs for a batch with one sequence of zeros.

        Returns
        -------
        inputs : dict
            Batch.
        """
        shape = (1, self.input_sequence_length)
        inputs = {"data": tf.zeros(shape + (self.config.n_channels,))}
        if self.session_inputs:
            inputs["session_id"] = tf.zeros(shape, dtype=tf.int32)
        return inputs

    def create_weights(self) -> None:
        """Create all weights by calling the Keras model on example inputs."""
        self(self.example_inputs(), training=False)

    def regularization(self) -> tf.Tensor:
        """Regularization added to the loss during training.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return self.obs_model.regularization()

    def anneal(self, kl_loss: tf.Tensor, training: bool) -> tf.Tensor:
        """KL loss multiplied by the KL annealing factor during training.

        Parameters
        ----------
        kl_loss : tf.Tensor
            KL loss.
        training : bool
            Is the model training? The KL loss is returned unchanged if not.

        Returns
        -------
        kl_loss : tf.Tensor
            KL loss used in the loss.
        """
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

        Parameters
        ----------
        data : dict
            Batch.

        Returns
        -------
        losses : dict
            Average of each loss over the steps of the epoch so far.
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

        # Update the weights on every replica, or on none if any replica
        # had a NaN or inf (merge_call switches to the cross-replica context)
        def update(gradients):
            if any(g is not None for g in gradients):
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
            Names of the layers (attributes of the Keras model) to not
            re-initialize.
        """
        keep = keep or []
        for name, layer in self.named_layers().items():
            if name not in keep:
                _reset_layer(layer)

    def named_layers(self) -> Dict[str, tf.keras.layers.Layer]:
        """Layers that are attributes of the Keras model.

        Returns
        -------
        layers : dict
            Layers, keyed by attribute name.
        """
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


def _remove_edge_effects(x: np.ndarray) -> List[np.ndarray]:
    """Trim predictions made on sequences with 50% overlap.

    Each sequence is cut down to its central half, so the pieces tile the
    time axis with no gaps or duplicates. The first and last sequence keep
    their outer edge. The output is truncated to the number of samples
    covered by non-overlapping sequences, so it lines up with
    :code:`Data.trim_time_series(sequence_length=...)`.

    Parameters
    ----------
    x : np.ndarray
        Predictions with shape (n_sequences, sequence_length, ...).

    Returns
    -------
    pieces : list of np.ndarray
        Trimmed predictions for each sequence, to be concatenated.
    """
    n_sequences, sequence_length = x.shape[:2]
    step_size = _edge_effects_step_size(sequence_length)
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


class ModelBase(InitializationMixin):
    """Base class for all models.

    A model holds its settings (:code:`config`) and a Keras model
    (:code:`keras_model`) built from them.

    Parameters
    ----------
    config : ConfigBase
        Settings for the model.
    """

    config_type = None
    keras_model_type = None
    osld_version = None

    # Setup

    def __init__(self, config: ConfigBase) -> None:
        self._identifier = uuid.uuid4().hex
        self.config = config
        if config.multi_gpu:
            self.strategy = tf.distribute.MirroredStrategy()
            n_replicas = self.strategy.num_replicas_in_sync
            if config.batch_size % n_replicas != 0:
                raise ValueError(
                    f"batch_size ({config.batch_size}) must be a multiple of "
                    f"the number of GPUs ({n_replicas}) when multi_gpu=True."
                )
        else:
            self.strategy = tf.distribute.get_strategy()
        with self.strategy.scope():
            self.keras_model = self.keras_model_type(config)
            self.keras_model.create_weights()
            self.keras_model.compile(
                optimizer=self._make_optimizer(),
                jit_compile=self.keras_model.jit_compile_setting,
            )
            self.keras_model.optimizer.build(self.keras_model.trainable_variables)
            self._initial_optimizer_values = [
                (v, v.numpy()) for v in self.keras_model.optimizer.variables
            ]

    def _make_optimizer(self) -> tf.keras.optimizers.Optimizer:
        options = dict(self.config.optimizer_kwargs or {})
        options["learning_rate"] = self.config.learning_rate
        if self.config.gradient_clip is not None:
            options.setdefault("clipnorm", self.config.gradient_clip)
        return tf.keras.optimizers.get(
            {"class_name": self.config.optimizer.lower(), "config": options}
        )

    @property
    def is_multi_gpu(self) -> bool:
        """Is the model trained with multiple GPUs?"""
        return isinstance(self.strategy, tf.distribute.MirroredStrategy)

    def _retrace(self) -> None:
        """Rebuild the training step and the inference functions when they
        are next used."""
        self.keras_model.train_function = None
        self.keras_model._infer_functions.clear()

    # Training

    def _schedules(
        self,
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
        initial = self.config.learning_rate if learning_rate is None else learning_rate
        decay = (
            self.config.learning_rate_decay
            if learning_rate_decay is None
            else learning_rate_decay
        )
        return (
            self.keras_model.optimizer.learning_rate,
            lambda epoch: schedules.learning_rate(epoch, initial, decay, start),
        )

    def _n_kl_annealing_epochs(
        self, kl_annealing: Optional[bool], n_kl_annealing_epochs: Optional[int]
    ) -> int:
        """Number of KL annealing epochs (0 without annealing). The arguments
        default to the config."""
        config = self.config
        if kl_annealing is None:
            kl_annealing = config.kl_annealing
        if not kl_annealing:
            return 0
        n_epochs = n_kl_annealing_epochs
        if n_epochs is None:
            n_epochs = config.n_kl_annealing_epochs
        if n_epochs is None or config.kl_annealing_curve is None:
            raise ValueError(
                "KL annealing needs kl_annealing_curve in the config and "
                "n_kl_annealing_epochs (in the config or passed to fit)."
            )
        return n_epochs

    def _kl_factor_schedule(self, n_epochs: int) -> Tuple[tf.Variable, Callable]:
        """Schedule for the KL annealing factor, which increases to 1 over
        :code:`n_epochs` (it is 1 if :code:`n_epochs=0`)."""
        config = self.config

        def factor(epoch):
            if n_epochs == 0:
                return 1.0
            return schedules.kl_annealing_factor(
                epoch,
                config.kl_annealing_curve,
                config.kl_annealing_sharpness,
                n_epochs,
            )

        return self.keras_model.kl_factor, factor

    def _check_fit_kwargs(self, kwargs: dict, method: str = "fit") -> None:
        """Raise an error for keyword arguments that :code:`fit` does not take."""
        options = set(inspect.signature(self.fit).parameters)
        options |= set(inspect.signature(self._schedules).parameters)
        options -= {"training_data", "schedule_kwargs"}
        unexpected = sorted(set(kwargs) - options)
        if unexpected:
            message = (
                f"{method} got unexpected keyword arguments: {unexpected}. "
                f"Keyword arguments for fit are: {sorted(options)}."
            )
            if method == "train":
                message += " Pass options for the initialization in init_kwargs."
            raise TypeError(message)

    def fit(
        self,
        training_data: TrainingData,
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
            Settings that override the config for this call:
            :code:`kl_annealing` (bool) and :code:`n_kl_annealing_epochs`
            (int) for models with KL annealing, and :code:`gumbel_annealing`
            (bool) for DyNeStE.

        Returns
        -------
        history : dict
            Training history: a list with the value in each epoch of
            :code:`loss`, the terms of the loss (:code:`nll_loss`, and
            :code:`kl_loss` for models with a KL loss),
            :code:`learning_rate`, the other scheduled values
            (:code:`ema_decay`, :code:`kl_factor` or
            :code:`gumbel_temperature`, depending on the model) and
            :code:`skipped_steps` (the number of training steps skipped
            because of a NaN or inf).
        """
        self._check_fit_kwargs(schedule_kwargs)
        if epochs is None:
            epochs = self.config.n_epochs
        # With multiple GPUs an incomplete batch can leave a GPU without data
        dataset = self.make_dataset(
            training_data,
            shuffle=True,
            concatenate=True,
            drop_last_batch=self.is_multi_gpu,
        )
        steps_per_epoch = dtf.get_n_batches(dataset)

        if save_best_after is not None and epochs <= save_best_after:
            raise ValueError("save_best_after must be less than epochs.")

        fit_callbacks = list(callbacks or [])
        fit_callbacks.append(
            ScheduleCallback(
                self._schedules(learning_rate, learning_rate_decay, **schedule_kwargs)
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
                n_skipped_steps=self.keras_model.n_skipped_steps,
                steps_per_epoch=steps_per_epoch,
            )
        )
        if verbose:
            mode = "steps" if verbose == 1 else "epochs"
            fit_callbacks.insert(0, ProgressBarCallback(mode=mode))

        # Without tf.data's read-ahead the number of times the dataset is
        # shuffled doesn't depend on timing
        repeated_dataset = dataset.repeat()
        if not self.is_multi_gpu:
            options = tf.data.Options()
            options.experimental_optimization.inject_prefetch = False
            repeated_dataset = repeated_dataset.with_options(options)

        try:
            history = self.keras_model.fit(
                repeated_dataset,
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

        if not self.is_multi_gpu:
            # Start one more epoch, as the read-ahead did
            next(iter(dataset), None)

        return {
            key: list(map(float, values)) for key, values in history.history.items()
        }

    def train(
        self,
        training_data: TrainingData,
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
        self._check_fit_kwargs(kwargs, method="train")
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
        training_data: TrainingData,
        freeze: List[str],
        session_result: Callable,
        desc: str,
        **fit_kwargs,
    ) -> list:
        """Train the model on each session.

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

        @contextmanager
        def session(i):
            if isinstance(training_data, list):
                yield training_data[i]
            else:
                with training_data.set_keep(i):
                    yield training_data

        if isinstance(training_data, list):
            n_sessions = len(training_data)
        elif isinstance(training_data, tf.data.Dataset):
            raise ValueError(
                "training_data must be a Data object or a list with one "
                "dataset for each session."
            )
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

    def _static_loss_scale(self, n_sequences: int) -> float:
        """Scale for losses that do not depend on time (e.g. regularizers).

        The losses are divided by the number of sequences in the training
        data, and by the sequence length if :code:`loss_reduction='mean'`.
        """
        scale = 1.0 / n_sequences
        if self.config.loss_reduction == "mean":
            scale /= self.config.sequence_length
        return scale

    # Weights and optimizer

    def get_weights(self) -> list:
        """Get the values of all weights in the Keras model.

        Returns
        -------
        weights : list of np.ndarray
            Value of each weight, in the order of :code:`keras_model.weights`.
        """
        return self.keras_model.get_weights()

    def set_weights(self, weights: list) -> None:
        """Set the values of all weights in the Keras model.

        Parameters
        ----------
        weights : list of np.ndarray
            Values from :code:`get_weights`.
        """
        self.keras_model.set_weights(weights)

    def save_weights(self, filepath: str) -> None:
        """Save the weights of the Keras model.

        Parameters
        ----------
        filepath : str
            Path to a :code:`.weights.h5` file.
        """
        self.keras_model.save_weights(filepath)

    def load_weights(self, filepath: str) -> None:
        """Load the weights of the Keras model.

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
                self.keras_model.load_weights(filepath)

    def reset_weights(self, keep: Optional[List[str]] = None) -> None:
        """Re-initialize the weights.

        Weights are given new random values. If a parameter has been set with
        :code:`update_initializer=True` (e.g. :code:`set_covariances` or an
        initialization method), it is reset to that value instead.

        Parameters
        ----------
        keep : list of str, optional
            Names of the layers of the Keras model to not re-initialize.
        """
        self.keras_model.reset_weights(keep=keep)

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
        """Context manager to hold layers of the Keras model fixed during training.

        Parameters
        ----------
        *names : str
            Names of the layers (attributes of :code:`keras_model`).
        """
        available = self.keras_model.named_layers()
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

    # Data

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
            For a prebuilt dataset this is only done if it is from
            :func:`osl_dynamics.data.load_tfrecord_dataset`.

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
                self.keras_model.input_sequence_length,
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

        if isinstance(inputs, list) and concatenate:
            raise ValueError(
                "A single dataset is needed here. Pass the Data object "
                "instead, or load the dataset with concatenate=True."
            )

        if drop_last_batch:
            if isinstance(inputs, list):
                inputs = [dtf.drop_incomplete_batch(dataset) for dataset in inputs]
            else:
                inputs = dtf.drop_incomplete_batch(inputs)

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
            self.keras_model.input_sequence_length,
            prepared=prepared,
            concatenate=concatenate,
        )

    # Inference

    def _infer(
        self,
        dataset: TrainingData,
        keys: Tuple[str, ...],
        desc: str,
        *,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Union[Dict[str, np.ndarray], Dict[str, list]]:
        """Outputs of the Keras model for each session, concatenated over time.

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
        step_size = None
        if remove_edge_effects:
            step_size = _edge_effects_step_size(self.keras_model.input_sequence_length)
        datasets = self.make_dataset(dataset, step_size=step_size)

        if len(datasets) == 1:
            sessions = [progress(datasets[0], desc=desc, disable=not verbose)]
        else:
            sessions = progress(datasets, desc=desc, disable=not verbose)

        outputs = {key: [] for key in keys}
        for batches in sessions:
            session = {key: [] for key in keys}
            for batch in batches:
                for key, value in self.keras_model.infer(batch, keys).items():
                    session[key].append(value)
            if not any(session.values()):
                raise ValueError("A session contains no complete sequence.")
            for key in keys:
                value = np.concatenate(session[key])
                if remove_edge_effects:
                    value = _remove_edge_effects(value)
                outputs[key].append(np.concatenate(value))

        for key in keys:
            if concatenate or len(outputs[key]) == 1:
                outputs[key] = np.concatenate(outputs[key])
        return outputs

    # Summary

    def _summary(self) -> Tuple[str, List[list], str]:
        """Title, rows and training settings shown in the summary."""
        config = self.config
        sizes = [
            "n_states",
            "n_modes",
            "n_correlation_modes",
            "n_channels",
            "n_sessions",
            "sequence_length",
        ]
        sizes = [
            f"{name}={getattr(config, name)}"
            for name in sizes
            if getattr(config, name, None) is not None
        ]
        title = f"{config.model_name}: {', '.join(sizes)}"

        rows = []
        for layer in self.keras_model.named_layers().values():
            rows += layer.summary_rows()
        n_learned = sum(row[-1] for row in rows)
        rows = [[*row[:-1], f"{row[-1]:,}" if row[-1] else "-"] for row in rows]
        rows.append(["Learned parameters", "", "", f"{n_learned:,}"])

        settings = ["batch_size", "learning_rate", "n_epochs", "optimizer"]
        settings = [f"{name}={getattr(config, name)}" for name in settings]
        training = f"Training: {', '.join(settings)}"
        return title, rows, training

    def summary(self) -> None:
        """Print a summary of the model.

        Lists the parameters of the model, their shape (or a description of
        a network), how each is learned and the number of learned values,
        followed by the training settings.
        """
        title, _, training = self._summary()
        print(f"{title}\n\n{self.summary_table('text')}\n\n{training}")

    def summary_table(self, renderer: str = "html") -> str:
        """Table of the parameters shown by :code:`summary`.

        Parameters
        ----------
        renderer : str, optional
            Either :code:`'html'`, :code:`'latex'` or :code:`'text'`.

        Returns
        -------
        table : str
            The table.
        """
        headers = ["Parameter", "Details", "Learned by", "Count"]
        if renderer == "text":
            table = TextTable(headers, right_align=[3])
        elif renderer == "html":
            table = HTMLTable(headers)
        elif renderer == "latex":
            table = LatexTable(headers)
        else:
            raise ValueError("renderer must be 'html', 'latex' or 'text'.")
        for row in self._summary()[1]:
            table += row
        return table.output()

    def _repr_html_(self) -> str:
        """Display the summary of the model in Jupyter notebooks."""
        title, _, training = self._summary()
        return f"<p>{title}</p>\n{self.summary_table('html')}\n<p>{training}</p>"

    # Saving and loading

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
            Version of osl-dynamics used to save the config. None if the
            file does not contain the version.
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

        Models saved with osl-dynamics 3.0 to 3.9 are converted (see
        :py:mod:`~osl_dynamics.models.base.legacy`).

        Parameters
        ----------
        dirname : str
            Directory containing :code:`config.yml` and the weights.
        from_checkpoint : bool, optional
            Should we load the weights from the latest checkpoint in
            :code:`<dirname>/checkpoints`?
        single_gpu : bool, optional
            Should we load the model on a single GPU?

        Returns
        -------
        model : Model
            Model object.
        """
        _logger.info(f"Loading model: {dirname}")
        config_dict, version = cls.load_config(dirname)
        is_legacy = legacy.is_legacy(config_dict)
        if is_legacy:
            fields = [field.name for field in dataclasses.fields(cls.config_type)]
            config_dict = legacy.convert_config(config_dict, fields)
        if single_gpu:
            config_dict["multi_gpu"] = False
        model = cls(cls.config_type(**config_dict))
        model.osld_version = version
        filepath = f"{dirname}/model.weights.h5"
        if from_checkpoint:
            filepath = latest_checkpoint(f"{dirname}/checkpoints")
            _logger.info(f"Loading checkpoint: {filepath}")
        if is_legacy:
            legacy.load_weights(model.keras_model, filepath)
        else:
            model.load_weights(filepath)
        return model
