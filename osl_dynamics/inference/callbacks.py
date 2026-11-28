"""Custom Tensorflow callbacks."""

import logging
import os
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow import tanh
from tensorflow.keras import callbacks

from osl_dynamics.inference import metrics, modes
from osl_dynamics.utils.progress import progress

_logger = logging.getLogger("osl-dynamics")


class DiceCoefficientCallback(callbacks.Callback):
    """Callback to calculate a Dice coefficient during training.

    Parameters
    ----------
    prediction_dataset : tf.data.Dataset
        Dataset to use to calculate outputs of the model.
    ground_truth_time_course : np.ndarray
        2D or 3D numpy array containing the ground truth state/mode time
        course of the training data. Shape must be (n_time_courses, n_samples,
        n_modes) or (n_samples, n_modes).
    names : list of str, optional
        Names for the time courses. Shape must be (n_time_courses,).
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
            # We're training a single time scale model
            self.n_time_courses = 1
            self.gttc = ground_truth_time_course[np.newaxis, ...]
        elif ground_truth_time_course.ndim == 3:
            # We're training a multi-time-scale model
            self.n_time_courses = ground_truth_time_course.shape[0]
            self.gttc = ground_truth_time_course
        else:
            raise ValueError(
                "A 2D or 3D numpy array must be pass for ground_truth_time_course."
            )
        if names is not None:
            if len(names) != self.n_time_courses:
                raise ValueError(
                    "Mismatch between the number of names and time courses."
                )
        self.names = names
        self.n_modes = ground_truth_time_course.shape[-1]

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

        # Predict time courses
        predictions = self.model.predict(self.prediction_dataset, verbose=0)

        if "theta" in predictions:
            tc = np.concatenate(
                predictions["theta"]
            )  # concatenate batch and sequence dimensions
        if "gamma" in predictions:
            tc = np.concatenate(
                predictions["gamma"]
            )  # concatenate batch and sequence dimensions
        if {"power_theta", "fc_theta"}.issubset(predictions):
            tc = np.concatenate([predictions[k] for k in ("power_theta", "fc_theta")])
            tc = tc.reshape(
                tc.shape[0], -1, tc.shape[-1]
            )  # concatenate batch and sequence dimensions

        if tc.ndim == 2:
            tc = tc[np.newaxis, ...]

        if len(tc) != self.n_time_courses:
            raise ValueError(
                "Mismatch between number of ground truth and predicted time courses."
            )

        # For each time course calculate the dice with respect to the
        # ground truth
        dices = []
        for i in range(self.n_time_courses):
            pmtc = modes.argmax_time_courses(
                tc[i], concatenate=True, n_modes=self.n_modes
            )
            pmtc, gttc = modes.match_modes(pmtc, self.gttc[i])
            dice = metrics.dice_coefficient(pmtc, gttc)
            dices.append(dice)

        # Add dice to the training history and print to screen
        if self.n_time_courses == 1:
            logs["dice"] = dices[0]
        else:
            for i in range(self.n_time_courses):
                if self.names is not None:
                    key = "dice_" + self.names[i]
                else:
                    key = "dice" + str(i)
                logs[key] = dices[i]


class GumbelSoftmaxAnnealingCallback(tf.keras.callbacks.Callback):
    """Callback to anneal the temperature of a Gumbel-Softmax distribution.

    Parameters
    ----------
    curve : str
        Shape of the annealing curve.
        Can be either :code:`'linear'` or :code:`'exp'`.
    layer_name : str
        Name of the Gumbel-Softmax layer.
    n_epochs : int
        Total number of epochs.
    start_temperature : float, optional
        Starting temperature for the annealing.
    end_temperature : float, optional
        Ending temperature for the annealing.
    slope : float
        Slope of the curve. Only used when :code:`curve='exp'`.
    """

    def __init__(
        self,
        curve: str,
        layer_name: str,
        n_epochs: int,
        start_temperature: float = 1.0,
        end_temperature: float = 0.01,
        slope: float = 0.014,
    ) -> None:
        self.curve = curve
        self.layer_name = layer_name
        self.n_epochs = n_epochs
        self.start_temperature = start_temperature
        self.end_temperature = end_temperature
        self.slope = slope

        # Precompute temperatures for linear decay
        if self.curve == "linear":
            self.temperatures = np.linspace(
                start_temperature, end_temperature, n_epochs
            )

    def set_model(self, model: tf.keras.Model) -> None:
        # Cache the Gumbel-Softmax layer when the model is set
        super().set_model(model)
        self.gumbel_softmax_layer = model.get_layer(self.layer_name)

    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if self.curve == "linear":
            # Hold the final temperature after the annealing period
            temperature = self.temperatures[min(epoch, self.n_epochs - 1)]
        if self.curve == "exp":
            temperature = max(
                self.end_temperature,
                self.start_temperature * np.exp(-self.slope * epoch),
            )

        self.gumbel_softmax_layer.temperature.assign(temperature)

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        logs = logs or {}
        logs["temperature"] = float(self.gumbel_softmax_layer.temperature.numpy())


class KLAnnealingCallback(callbacks.Callback):
    """Callback to update the KL annealing factor during training.

    This callback assumes there is a keras layer named :code:`'kl_loss'`
    in the model.

    Parameters
    ----------
    curve : str
        Shape of the annealing curve. Either :code:`'linear'` or :code:`'tanh'`.
    annealing_sharpness : float
        Parameter to control the shape of the annealing curve.
    n_annealing_epochs : int
        Number of epochs to apply annealing.
    n_cycles : int, optional
        Number of times to perform KL annealing with :code:`n_annealing_epochs`.
    """

    def __init__(
        self,
        curve: str,
        annealing_sharpness: float,
        n_annealing_epochs: int,
        n_cycles: int = 1,
    ) -> None:
        if curve not in ["linear", "tanh"]:
            raise NotImplementedError(curve)

        super().__init__()
        self.curve = curve
        self.annealing_sharpness = annealing_sharpness
        self.n_annealing_epochs = n_annealing_epochs
        self.n_cycles = n_cycles
        self.n_epochs_one_cycle = n_annealing_epochs // n_cycles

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

        # Calculate new value
        epoch += 1  # epoch goes from 0 to n_epochs - 1, so we add 1
        if epoch < self.n_annealing_epochs:
            epoch = epoch % self.n_epochs_one_cycle
            if self.curve == "tanh":
                new_value = (
                    0.5
                    * tanh(
                        self.annealing_sharpness
                        * (epoch - 0.5 * self.n_epochs_one_cycle)
                        / self.n_epochs_one_cycle
                    )
                    + 0.5
                )
            elif self.curve == "linear":
                new_value = epoch / self.n_epochs_one_cycle
        else:
            new_value = 1.0

        # Update the annealing factor in the layer that calculates the KL loss
        kl_loss_layer = self.model.get_layer("kl_loss")
        kl_loss_layer.annealing_factor.assign(new_value)

        # Annealing factor for gamma sampling
        layer_names = [layer.name for layer in self.model.layers]
        if "means_dev_mag" in layer_names:
            means_dev_mag_layer = self.model.get_layer("means_dev_mag")
            means_dev_mag_layer.annealing_factor.assign(new_value)

        if "covs_dev_mag" in layer_names:
            covs_dev_mag_layer = self.model.get_layer("covs_dev_mag")
            covs_dev_mag_layer.annealing_factor.assign(new_value)

        logs["kl_factor"] = new_value


class EMADecayCallback(callbacks.Callback):
    """Callback to update the decay rate in an Exponential Moving Average optimizer.

    :code:`decay = (100 * epoch / n_epochs + 1 + delay) ** -forget`

    Parameters
    ----------
    delay : float
    forget : float
    """

    def __init__(self, delay: float, forget: float, n_epochs: int) -> None:
        super().__init__()
        self.delay = delay
        self.forget = forget
        self.n_epochs = n_epochs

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

        # Calculate new value
        new_value = (100 * epoch / self.n_epochs + 1 + self.delay) ** -self.forget

        # Print new value during training
        logs["rho"] = new_value

        # Update the decay parameter in the optimizer
        # Here we are assuming a MarkovStateModelOptimizer is being used
        ema_optimizer = self.model.optimizer.ema_optimizer
        ema_optimizer.decay.assign(new_value)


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
    save_freq : int
        Frequency (in epochs) at which to save the model.
    checkpoint_dir : str
        Directory to save the checkpoints to.
    """

    def __init__(self, save_freq: int, checkpoint_dir: str) -> None:
        super().__init__()
        self.save_freq = save_freq
        self.checkpoint_dir = checkpoint_dir

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        if (epoch + 1) % self.save_freq == 0:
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
    loss_indices : int or list of int
        Indices of the losses in the model output.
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
        loss_indices: Union[int, List[int]],
        log_dir: Optional[str] = None,
        log_as_dense: bool = True,
        step_offset: int = 0,
        print_stats: bool = False,
    ) -> None:
        super().__init__()
        self.sample_dataset = sample_dataset
        self.loss_indices = loss_indices
        self.log_as_dense = log_as_dense
        self.step_offset = step_offset
        self.print_stats = print_stats

        # Validate inputs
        if isinstance(loss_indices, int):
            self.loss_indices = [loss_indices]

        # Prepare a log directory
        if log_dir is None:
            log_dir = os.path.join(os.getcwd(), "logs/gradients")
        os.makedirs(log_dir, exist_ok=True)
        self.writer = tf.summary.create_file_writer(log_dir)

    @tf.function
    def compute_gradients(self, inputs: tf.Tensor):
        """Compute gradients for a given input batch.

        If there is more than one loss, losses are summed before computing gradients.

        Parameters
        ----------
        inputs : tf.Tensor
            Input batch.
        """
        with tf.GradientTape() as tape:
            outputs = self.model(inputs, training=True)
            if len(self.loss_indices) > 1:
                loss = tf.add_n([outputs[idx] for idx in self.loss_indices])
            else:
                loss = outputs[self.loss_indices[0]]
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
            inputs = batch["data"]
            gradients = self.compute_gradients(inputs)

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
            var_name = var.name
            layer_name = var_name.split("/")[0]  # get the first part as the layer name.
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
                            print(f"  {var.name}:")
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
                                f"gradients/{var.name}_nonzero", logged_grad, step=step
                            )
                        else:
                            tf.summary.histogram(
                                f"gradients/{var.name}", grad, step=step
                            )
                        tf.summary.scalar(
                            f"gradients/{var.name}_mean", grad_mean, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.name}_std", grad_std, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.name}_min", grad_min, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.name}_max", grad_max, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.name}_norm", grad_norm, step=step
                        )
                        tf.summary.scalar(
                            f"gradients/{var.name}_nonzero_ratio",
                            nonzero_ratio,
                            step=step,
                        )
                    else:
                        if self.print_stats:
                            print(f"  {var.name}: Gradient is None.")
            self.writer.flush()


class SummaryStatsCallback(callbacks.Callback):
    """Callback to calculate summary statistics at the end of each epoch during training.

    Parameters
    ----------
    prediction_dataset : tf.data.Dataset
        Dataset to use to calculate outputs of the model.
    sampling_frequency : int
        Sampling frequency of the data in Hz. Defaults to 1.
    """

    def __init__(
        self,
        prediction_dataset: tf.data.Dataset,
        model: tf.keras.Model,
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
            alphas = self.outer_model.get_gamma(self.prediction_dataset)
        else:
            alphas = self.outer_model.get_alpha(self.prediction_dataset)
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
