"""Custom Tensorflow callbacks."""

import logging
import os
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

from osl_dynamics.inference import metrics, modes
from osl_dynamics.utils.progress import progress

_logger = logging.getLogger("osl-dynamics")


class DiceCoefficientCallback(callbacks.Callback):
    """Calculate the Dice coefficient with a ground truth time course at the
    end of each epoch.

    The Dice coefficient is added to the logs as :code:`dice` (or
    :code:`dice_<name>` for more than one time course).

    Parameters
    ----------
    prediction_dataset : tf.data.Dataset
        Dataset to infer the time courses with.
    ground_truth_time_course : np.ndarray
        Ground truth time course. Shape is (n_samples, n_states) or
        (n_time_courses, n_samples, n_states), e.g. for M-DyNeMo's
        :code:`alpha` and :code:`beta`.
    names : list of str, optional
        Name of each time course.
    """

    def __init__(
        self,
        prediction_dataset: tf.data.Dataset,
        ground_truth_time_course: np.ndarray,
        names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self.prediction_dataset = prediction_dataset
        if ground_truth_time_course.ndim == 2:
            self.gttc = ground_truth_time_course[np.newaxis, ...]
        elif ground_truth_time_course.ndim == 3:
            self.gttc = ground_truth_time_course
        else:
            raise ValueError(
                "A 2D or 3D numpy array must be pass for ground_truth_time_course."
            )
        self.n_time_courses = self.gttc.shape[0]
        if names is not None and len(names) != self.n_time_courses:
            raise ValueError("Mismatch between the number of names and time courses.")
        self.names = names
        self.n_modes = ground_truth_time_course.shape[-1]

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        time_courses = {}
        for batch in self.prediction_dataset:
            outputs = self.model(batch, training=False)
            for key in ["gamma", "alpha", "beta"]:
                if key in outputs:
                    value = np.concatenate(np.asarray(outputs[key]))
                    time_courses.setdefault(key, []).append(value)
        tc = [np.concatenate(values) for values in time_courses.values()]

        if len(tc) != self.n_time_courses:
            raise ValueError(
                "Mismatch between number of ground truth and predicted time courses."
            )

        dices = []
        for i in range(self.n_time_courses):
            pmtc = modes.argmax_time_courses(
                tc[i], concatenate=True, n_modes=self.n_modes
            )
            pmtc, gttc = modes.match_modes(pmtc, self.gttc[i][: len(pmtc)])
            dices.append(metrics.dice_coefficient(pmtc, gttc))

        if self.n_time_courses == 1:
            logs["dice"] = dices[0]
        else:
            for i, dice in enumerate(dices):
                key = f"dice_{self.names[i]}" if self.names is not None else f"dice{i}"
                logs[key] = dice


class ScheduleCallback(callbacks.Callback):
    """Set values that change with the epoch at the start of each epoch.

    The values are added to the logs at the end of each epoch.

    Parameters
    ----------
    schedules : dict
        Maps a name to a :code:`(variable, function)` pair. At the start of
        each epoch, the variable is set to :code:`function(epoch)`.
    """

    def __init__(self, schedules: Dict[str, Tuple[tf.Variable, callable]]) -> None:
        super().__init__()
        self.schedules = schedules

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        for variable, function in self.schedules.values():
            variable.assign(function(epoch))

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if logs is not None:
            for name, (variable, _) in self.schedules.items():
                logs[name] = float(variable.numpy())


class SaveBestCallback(callbacks.ModelCheckpoint):
    """Callback to save the best model.

    The best model is determined as the model with the lowest loss.

    Parameters
    ----------
    save_best_after : int
        Epoch number after which to save the best model.
    """

    def __init__(self, save_best_after: int, *args, **kwargs) -> None:
        # Set up necessary properties
        kwargs.update(
            dict(
                save_weights_only=True,
                monitor="loss",
                mode="min",
                save_best_only=True,
            )
        )
        super().__init__(*args, **kwargs)

        # Custom attribute to store the epoch threshold
        self.save_best_after = save_best_after
        self._activated = False

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Action to perform at the end of an epoch.

        Parameters
        ----------
        epochs : int
            Integer, index of epoch.
        logs : dict, optional
            Results for this training epoch, and for the validation epoch if
            validation is performed.
        """
        if epoch < self.save_best_after:
            return

        if not self._activated:
            # Reset the best value when activating the callback
            #
            # Note, we always monitor the loss in "min" mode
            self.best = np.inf
            self._activated = True
            _logger.info(f"Epoch {epoch + 1}: SaveBestCallback activated")

        super().on_epoch_end(epoch, logs)

    def on_train_end(self, logs: Optional[Dict] = None) -> None:
        """Action to perform at the end of training.

        Parameters
        ----------
        logs : dict, optional
            Results for this training epoch, and for the validation epoch if
            validation is performed.
        """
        # Only load the weights if we saved a model during this training.
        # Otherwise, the file might not exist or could be from another run
        if self._activated and np.isfinite(self.best):
            self.model.load_weights(self.filepath)
        else:
            _logger.warning(
                "SaveBestCallback did not save a model (was the loss NaN?). "
                "Keeping the weights from the final epoch."
            )


class CheckpointCallback(callbacks.Callback):
    """Callback to create checkpoints during training.

    The model weights are saved to
    :code:`<checkpoint_dir>/ckpt-<epoch>.weights.h5`.

    Note, we use Keras to save the weights rather than
    :code:`tf.train.Checkpoint` because :code:`tf.train.Checkpoint` does not
    find the weights of layers held in a :code:`self.layers` list, which
    is how osl-dynamics layers store their learnable parameters.

    Parameters
    ----------
    checkpoint_freq : int
        Frequency (in epochs) at which to save the model.
    checkpoint_dir : str
        Directory to save the checkpoints to.
    """

    def __init__(self, checkpoint_freq: int, checkpoint_dir: str) -> None:
        super().__init__()
        self.checkpoint_freq = checkpoint_freq
        self.checkpoint_dir = checkpoint_dir

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if (epoch + 1) % self.checkpoint_freq == 0:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            self.model.save_weights(
                f"{self.checkpoint_dir}/ckpt-{epoch + 1}.weights.h5"
            )


def latest_checkpoint(checkpoint_dir: str) -> str:
    """Get the path to the latest checkpoint saved by :code:`CheckpointCallback`.

    Parameters
    ----------
    checkpoint_dir : str
        Directory containing the checkpoints.

    Returns
    -------
    filepath : str
        Path to the checkpoint from the latest epoch.
    """
    epochs = {}
    if os.path.isdir(checkpoint_dir):
        for filename in os.listdir(checkpoint_dir):
            match = re.fullmatch(r"ckpt-(\d+)\.weights\.h5", filename)
            if match:
                epochs[int(match.group(1))] = f"{checkpoint_dir}/{filename}"

    if len(epochs) == 0:
        raise FileNotFoundError(
            f"No checkpoints found in {checkpoint_dir}. Note, checkpoints "
            "created with earlier versions of osl-dynamics did not contain "
            "the model weights and can't be loaded."
        )

    return epochs[max(epochs)]


class SkippedStepsCallback(callbacks.Callback):
    """Callback to report training steps skipped because they were not finite.

    The number of steps skipped in each epoch (see
    :code:`ModelBase.skip_non_finite_steps`) is added to the training
    history as :code:`skipped_steps`, and a warning is logged at the end of
    each epoch in which a step was skipped. The warning suggests cleaning
    the data and, if more than :code:`warn_fraction` of the steps were
    skipped, other changes to try. If every step in an epoch was skipped the
    model can't learn, so an error is raised as it would have been before
    steps were skipped.

    Parameters
    ----------
    n_skipped_steps : tf.Variable
        Count of the skipped steps.
    steps_per_epoch : int
        Number of steps in an epoch.
    """

    # Fraction of the steps in an epoch above which the skipped steps are
    # more than occasional
    warn_fraction = 0.01

    def __init__(self, n_skipped_steps: tf.Variable, steps_per_epoch: int) -> None:
        super().__init__()
        self.n_skipped_steps = n_skipped_steps
        self.steps_per_epoch = steps_per_epoch

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        self.n_skipped_before = int(self.n_skipped_steps.numpy())

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        n_skipped = int(self.n_skipped_steps.numpy()) - self.n_skipped_before

        # Add to the training history
        if logs is not None:
            logs["skipped_steps"] = n_skipped

        if n_skipped >= self.steps_per_epoch:
            raise tf.errors.InvalidArgumentError(
                None,
                None,
                f"Every training step in epoch {epoch + 1} had a NaN or inf "
                "in the loss or gradients. Consider cleaning the data (e.g. "
                "look for segments with outlier variance), lowering the "
                "learning rate or increasing the batch size (see the FAQ).",
            )
        if n_skipped > 0:
            message = (
                f"Skipped {n_skipped} of {self.steps_per_epoch} training steps "
                f"in epoch {epoch + 1}: the loss or gradients had a NaN or inf. "
                "Consider cleaning the data (e.g. look for segments with "
                "outlier variance)."
            )
            if n_skipped > self.warn_fraction * self.steps_per_epoch:
                message += (
                    f" This is more than {100 * self.warn_fraction:g}% of the "
                    "steps: if the data are clean, also consider lowering the "
                    "learning rate or increasing the batch size (see the FAQ)."
                )
            _logger.warning(message)


class ProgressBarCallback(callbacks.Callback):
    """Callback to show progress bars when training or predicting.

    The progress bars are made with :func:`osl_dynamics.utils.progress.progress`
    and show the loss terms (e.g. :code:`ll_loss` and :code:`kl_loss`) when
    training.

    This callback should be first in the list of callbacks, so the progress
    bar of an epoch is closed before other callbacks print messages at the
    end of the epoch.

    Parameters
    ----------
    desc : str, optional
        Description shown before the progress bar. When training, defaults
        to the epoch number.
    mode : str, optional
        When training, show a progress bar over the steps of each epoch
        (:code:`'steps'`) or a single progress bar over the epochs
        (:code:`'epochs'`).
    """

    def __init__(self, desc: Optional[str] = None, mode: str = "steps") -> None:
        super().__init__()
        if mode not in ["steps", "epochs"]:
            raise ValueError("mode must be 'steps' or 'epochs'.")
        self.desc = desc
        self.mode = mode
        self._bar = None

    @staticmethod
    def _losses(logs: Optional[Dict]) -> Dict[str, str]:
        """Loss terms to show after the progress bar.

        The total loss is shown first and the terms without their
        :code:`_loss` suffix (e.g. :code:`loss`, :code:`ll`, :code:`kl`),
        followed by the validation losses, so the most important values are
        kept when the line is trimmed to fit a narrow terminal.
        """
        losses = {}
        for validation in [False, True]:
            prefix = "val_" if validation else ""
            keys = [
                key
                for key in (logs or {})
                if key.endswith("loss") and key.startswith("val_") == validation
            ]
            for key in sorted(keys, key=lambda key: key != f"{prefix}loss"):
                name = key
                if key != f"{prefix}loss" and key.endswith("_loss"):
                    name = key[: -len("_loss")]
                losses[name] = f"{float(logs[key]):.4g}"
        return losses

    def close(self) -> None:
        """Close the progress bar (e.g. if training stopped early)."""
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def on_train_begin(self, logs: Optional[Dict] = None) -> None:
        if self.mode == "epochs":
            self._bar = progress(
                total=self.params["epochs"], desc=self.desc or "Training"
            )

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if self.mode == "steps":
            n_epochs = self.params["epochs"]
            if self.desc is None:
                desc = f"Epoch {epoch + 1}/{n_epochs}"
            elif n_epochs > 1:
                desc = f"{self.desc}, epoch {epoch + 1}/{n_epochs}"
            else:
                desc = self.desc
            self._bar = progress(total=self.params["steps"], desc=desc)

    def on_train_batch_end(self, batch: int, logs: Optional[Dict] = None) -> None:
        if self.mode == "steps" and self._bar is not None:
            self._bar.set_postfix(self._losses(logs), refresh=False)
            self._bar.update()

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        # The logs of the epoch include the validation losses
        if self._bar is not None:
            self._bar.set_postfix(self._losses(logs), refresh=False)
            if self.mode == "steps":
                self.close()
            else:
                self._bar.update()

    def on_train_end(self, logs: Optional[Dict] = None) -> None:
        self.close()

    def on_predict_begin(self, logs: Optional[Dict] = None) -> None:
        self._bar = progress(total=self.params.get("steps"), desc=self.desc)

    def on_predict_batch_end(self, batch: int, logs: Optional[Dict] = None) -> None:
        if self._bar is not None:
            self._bar.update()

    def on_predict_end(self, logs: Optional[Dict] = None) -> None:
        self.close()


class TensorBoardCallback(callbacks.TensorBoard):
    """Callback to log training information to TensorBoard.

    This callback extends `tf.keras.callbacks.TensorBoard` by also logging the initial weights.

    Parameters
    ----------
    log_dir : str, optional
        Path to a directory where the log files will be written.
        Defaults to None, in which case the logs will be written to a current directory.
    log_initial : bool, optional
        Whether to log the initial weights or not. Defaults to True.
    step_offset : int, optional
        Offset to add to the epoch number when logging gradients. Defaults to 0.
    kwargs : dict
        Additional arguments to pass to the :code:`tf.keras.callbacks.TensorBoard` callback.
    """

    def __init__(
        self,
        log_dir: Optional[str] = None,
        log_initial: bool = True,
        step_offset: int = 0,
        **kwargs,
    ) -> None:
        # Create log directory if it does not exist
        self._log_dir = log_dir
        self._make_log_dir()

        # Get arguments
        self.log_initial = log_initial  # enable or disable initial weight logging
        self.initial_weights_logged = False  # log status
        self.step_offset = step_offset  # offset to add to the epoch number

        super().__init__(log_dir=self._log_dir, **kwargs)

    def _make_log_dir(self) -> None:
        if self._log_dir is None:
            self._log_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(self._log_dir, exist_ok=True)

    def on_train_begin(self, logs: Optional[Dict] = None) -> None:
        # Call the parent method first
        super().on_train_begin(logs)

        # Log the initial weights once
        if self.log_initial and not self.initial_weights_logged:
            # Create a subdirectory for the initial weights
            init_log_dir = os.path.join(self._log_dir, "initial_weights")
            os.makedirs(init_log_dir, exist_ok=True)
            writer = tf.summary.create_file_writer(init_log_dir)

            # Log the initial weights
            with writer.as_default():
                for weight in self.model.weights:
                    tf.summary.histogram(weight.name, weight, step=0)
                writer.flush()  # ensure all buffered data are written to disk

            self.initial_weights_logged = True
            _logger.info(
                "Initial weights logged. You can launch TensorBoard to view "
                "the histograms."
            )

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        # Compute a continuous global step by adding an offset
        global_epoch = epoch + self.step_offset

        self._log_epoch_metrics(global_epoch, logs)

        if self.histogram_freq and global_epoch % self.histogram_freq == 0:
            self._log_weights(global_epoch)

        if self.embeddings_freq and global_epoch % self.embeddings_freq == 0:
            self._log_embeddings(global_epoch)


class GradientMonitoringCallback(tf.keras.callbacks.Callback):
    """Callback for logging gradients during the model training.

    Parameters
    ----------
    sample_dataset : tf.data.Dataset
        A dataset containing a representative batch of data used to compute gradients.
    loss_names : list of str, optional
        Names of the losses to differentiate (summed). Defaults to all the
        losses of the network (:code:`network.loss_names`).
    log_dir : str, optional
        Path to a directory where gradient logs will be saved.
        Defaults to None, in which case the logs will be written to the current directory.
    log_as_dense : bool, optional
        Whether to log gradients as dense tensors or not. Defaults to True.
        If False, only non-zero gradients will be logged (if the gradient is sparse).
    step_offset : int, optional
        Offset to add to the epoch number when logging gradients. Defaults to 0.
    print_stats : bool, optional
        Whether to print the summary statistics (mean, std, min, max, L2 norm) for each variable.
        Defaults to False.
    """

    def __init__(
        self,
        sample_dataset: tf.data.Dataset,
        loss_names: Optional[List[str]] = None,
        log_dir: Optional[str] = None,
        log_as_dense: bool = True,
        step_offset: int = 0,
        print_stats: bool = False,
    ) -> None:
        super().__init__()
        self.sample_dataset = sample_dataset
        self.loss_names = loss_names
        self.log_as_dense = log_as_dense
        self.step_offset = step_offset
        self.print_stats = print_stats

        # Prepare a log directory
        if log_dir is None:
            log_dir = os.path.join(os.getcwd(), "logs/gradients")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = tf.summary.create_file_writer(log_dir)

    def compute_gradients(self, inputs: dict) -> list:
        """Gradients of the summed losses for a batch.

        Parameters
        ----------
        inputs : dict
            Batch.

        Returns
        -------
        gradients : list
            Gradient for each trainable variable.
        """
        loss_names = self.loss_names or self.model.loss_names
        with tf.GradientTape() as tape:
            outputs = self.model(inputs, training=True)
            loss = tf.add_n([outputs[name] for name in loss_names])
        return tape.gradient(loss, self.model.trainable_variables)

    def _convert_grad_to_dense(
        self, gradient: Union[tf.Tensor, tf.IndexedSlices, tf.SparseTensor]
    ) -> Tuple[tf.Tensor, bool]:
        """Convert a gradient to a dense tensor if necessary.

        Parameters
        ----------
        gradient : tf.Tensor, tf.IndexedSlices, tf.SparseTensor
            Gradient to convert to a dense tensor.

        Returns
        -------
        converted_gradient : tf.Tensor
            Dense tensor representation of the gradient.
        sparse_flag : bool
            Flag indicating whether the gradient was originally sparse.
        """
        if isinstance(gradient, tf.IndexedSlices):
            return tf.convert_to_tensor(gradient), True
        elif isinstance(gradient, tf.SparseTensor):
            return tf.sparse.to_dense(gradient), True
        return gradient, False

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Action to perform at the end of an epoch.

        Parameters
        ----------
        epochs : int
            Index of epoch.
        logs : dict, optional
            Results for this training epoch, and for the validation epoch if
            validation is performed.
        """
        # Define logging step
        step = epoch + self.step_offset

        # Initialize accumulators for each trainable variable
        accumulated_gradients = [None] * len(self.model.trainable_variables)
        sparse_flags = [True] * len(self.model.trainable_variables)
        batch_count = 0

        # Compute the loss and gradients on the sample dataset
        for batch in self.sample_dataset:
            gradients = self.compute_gradients(batch)

            # Accumulate gradients
            for i, grad in enumerate(gradients):
                # Always convert to dense for correct accumulation
                grad, sparse_flag = self._convert_grad_to_dense(grad)
                if grad is not None:
                    if accumulated_gradients[i] is None:
                        accumulated_gradients[i] = grad
                    else:
                        accumulated_gradients[i] += grad
                # If any batch gives a dense gradient, mark the overall flag as False
                if sparse_flags[i] is True:
                    sparse_flags[i] = sparse_flag
                    # ensure that non-zero values are removed only if all gradients are sparse
            batch_count += 1

        # Average gradients over the batches
        if batch_count > 0:
            averaged_gradients = [
                grad / batch_count if grad is not None else None
                for grad in accumulated_gradients
            ]
        else:
            averaged_gradients = accumulated_gradients

        # Group gradients by layer
        layer_gradients = {}
        for i, (grad, var) in enumerate(
            zip(averaged_gradients, self.model.trainable_variables)
        ):
            layer_name = var.path.split("/")[0]
            if grad is not None:
                layer_gradients.setdefault(layer_name, []).append(
                    (grad, var, sparse_flags[i])
                )

        # Log and print gradient summary statistics for each layer
        with self.writer.as_default():
            for layer, grad_var_pairs in layer_gradients.items():
                if self.print_stats:
                    print(f"\nLayer: {layer}")
                for grad, var, flag in grad_var_pairs:
                    if grad is not None:
                        grad = tf.reshape(grad, [-1])
                        if not self.log_as_dense and flag:
                            # Log only non-zero entries, given that the gradient is sparse
                            logged_grad = tf.boolean_mask(grad, tf.not_equal(grad, 0))
                        else:
                            # Log the full dense gradient
                            logged_grad = grad

                        # Compute summary statistics
                        grad_mean = tf.reduce_mean(logged_grad)
                        grad_std = tf.math.reduce_std(logged_grad)
                        grad_min = tf.reduce_min(logged_grad)
                        grad_max = tf.reduce_max(logged_grad)
                        grad_norm = tf.norm(logged_grad)

                        # Compute statistics for non-zero entries
                        nonzero_mask = tf.not_equal(grad, 0)
                        nonzero_vals = tf.boolean_mask(grad, nonzero_mask)
                        nonzero_ratio = tf.cast(
                            tf.size(nonzero_vals), tf.float32
                        ) / tf.cast(tf.size(grad), tf.float32)

                        # Print summary statistics
                        if self.print_stats:
                            print(f"  {var.path}:")
                            print(
                                f"    Mean: {grad_mean.numpy():.5f}, Std: {grad_std.numpy():.5f}"
                            )
                            print(
                                f"    Min: {grad_min.numpy():.5f}, Max: {grad_max.numpy():.5f}"
                            )
                            print(f"    L2 Norm: {grad_norm.numpy():.5f}")
                            if flag:
                                print(
                                    f"    Non-zero ratio: {nonzero_ratio.numpy():.5f}"
                                )

                        # Log gradient histogram and scalar summaries
                        if not self.log_as_dense and flag:
                            tf.summary.histogram(
                                f"gradients/{var.path}_nonzero", logged_grad, step=step
                            )
                        else:
                            tf.summary.histogram(
                                f"gradients/{var.path}", grad, step=step
                            )
                        tf.summary.scalar(
                            f"gradients/{var.path}_mean", grad_mean, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.path}_std", grad_std, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.path}_min", grad_min, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.path}_max", grad_max, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.path}_norm", grad_norm, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.path}_nonzero_ratio",
                            nonzero_ratio,
                            step=step,
                        )
                    else:
                        if self.print_stats:
                            print(f"  {var.path}: Gradient is None.")
            self.writer.flush()


class SummaryStatsCallback(callbacks.Callback):
    """Callback to calculate summary statistics at the end of each epoch during training.

    The summary statistics (fractional occupancy, mean lifetime, mean
    interval and switching rate) are calculated from the argmax of the
    inferred time course (:code:`gamma` for models with a hidden Markov chain,
    :code:`alpha` otherwise; for M-DyNeMo, the first time course).

    Parameters
    ----------
    prediction_dataset : osl_dynamics.data.Data or tf.data.Dataset
        Data to infer the time course with.
    model : osl-dynamics model
        The model being trained.
    sampling_frequency : int, optional
        Sampling frequency of the data in Hz. Defaults to 1.
    """

    def __init__(
        self,
        prediction_dataset,
        model,
        sampling_frequency: int = 1,
    ) -> None:
        super().__init__()
        self.prediction_dataset = prediction_dataset
        self.outer_model = model  # to access the outer model
        self.sampling_frequency = sampling_frequency
        self.alphas = []
        self.summary_stats = []

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Action to perform at the end of an epoch.

        Parameters
        ----------
        epochs : int
            Integer, index of epoch.
        logs : dict, optional
            Results for this training epoch, and for the validation epoch if
            validation is performed.
        """

        # Get inferred alphas
        if hasattr(self.outer_model, "get_gamma"):
            alphas = self.outer_model.get_gamma(self.prediction_dataset, verbose=0)
        else:
            alphas = self.outer_model.get_alpha(self.prediction_dataset, verbose=0)
        if isinstance(alphas, tuple):
            alphas = alphas[0]
        self.alphas.append(alphas)

        # Get state time courses
        stc = modes.argmax_time_courses(alphas)

        # Get summary statistics
        fo = modes.fractional_occupancies(stc)
        lt = modes.mean_lifetimes(stc, sampling_frequency=self.sampling_frequency)
        intv = modes.mean_intervals(stc, sampling_frequency=self.sampling_frequency)
        sr = modes.switching_rates(stc, sampling_frequency=self.sampling_frequency)

        summary_stat = [fo, lt, intv, sr]
        self.summary_stats.append(summary_stat)
