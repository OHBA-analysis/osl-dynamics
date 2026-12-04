"""Methods shared by models with the same observation model."""

import logging
from typing import List, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from osl_dynamics.data import TrainingData
import osl_dynamics.data.tf as dtf
from osl_dynamics.inference import regularizers

_logger = logging.getLogger("osl-dynamics")


class MVNMixin:
    """Methods for models whose Keras model has an :code:`MVNLayer` called
    :code:`obs_model`.

    Must be listed before the model base class, e.g.
    :code:`class Model(MVNMixin, MarkovModelBase)`.
    """

    # Does set_regularizers set a prior on the covariances?
    _covariances_prior = True

    # Can the initialization set the means and covariances from the samples
    # assigned to each state?
    _supports_random_state_time_course_initialization = True

    def get_means(self) -> np.ndarray:
        """Get the means.

        Returns
        -------
        means : np.ndarray
            Mean of each state or mode. Shape is (n_states, n_channels) or (n_modes, n_channels).
        """
        return self.keras_model.obs_model.means.value().numpy()

    def get_covariances(self) -> np.ndarray:
        """Get the covariances.

        Returns
        -------
        covariances : np.ndarray
            Covariance of each state or mode. Shape is (n_states, n_channels, n_channels) or
            (n_modes, n_channels, n_channels).
        """
        return self.keras_model.obs_model.covariances.value().numpy()

    def get_observation_model_parameters(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get the means and covariances.

        Returns
        -------
        means : np.ndarray
            Mean of each state or mode. Shape is (n_states, n_channels) or
            (n_modes, n_channels).
        covariances : np.ndarray
            Covariance of each state or mode. Shape is
            (n_states, n_channels, n_channels) or (n_modes, n_channels, n_channels).
        """
        return self.get_means(), self.get_covariances()

    def set_means(self, means: np.ndarray, update_initializer: bool = True) -> None:
        """Set the means.

        Parameters
        ----------
        means : np.ndarray
            Mean of each state or mode. Shape is (n_states, n_channels) or
            (n_modes, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.keras_model.obs_model.means.assign(means, update_initializer)

    def set_covariances(
        self, covariances: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the covariances.

        Parameters
        ----------
        covariances : np.ndarray
            Covariance of each state or mode. Shape is
            (n_states, n_channels, n_channels) or (n_modes, n_channels, n_channels).
            If the model has diagonal covariances, the diagonal is used.
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.keras_model.obs_model.covariances.assign(covariances, update_initializer)

    def set_observation_model_parameters(
        self, parameters: Tuple[np.ndarray, np.ndarray], update_initializer: bool = True
    ) -> None:
        """Set the means and covariances.

        Parameters
        ----------
        parameters : tuple
            Means and covariances, as returned by
            :code:`get_observation_model_parameters`.
        update_initializer : bool, optional
            Should we use these values when the model is reset?
        """
        self.set_means(parameters[0], update_initializer)
        self.set_covariances(parameters[1], update_initializer)

    @property
    def _min_state_samples(self) -> int:
        """A covariance needs more samples than channels."""
        return 2 * self.config.n_channels

    def _estimate_parameters(
        self, samples: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of each state's samples."""
        n_channels = self.config.n_channels
        means = np.stack([np.mean(x, axis=0) for x in samples])
        covariances = np.stack(
            [
                np.atleast_2d(np.cov(x, rowvar=False)).reshape(n_channels, n_channels)
                for x in samples
            ]
        )
        return means, covariances

    def _set_estimated_parameters(
        self, parameters: Tuple[np.ndarray, np.ndarray]
    ) -> None:
        means, covariances = parameters
        if self.config.learn_means:
            self.set_means(means)
        if self.config.learn_covariances:
            self.set_covariances(covariances)

    def set_regularizers(self, training_data: TrainingData) -> None:
        """Set regularizers for the means and covariances from the data.

        A multivariate normal prior is applied to the means with :code:`mu=0`,
        :code:`sigma=diag((range/2)**2)`. If
        :code:`config.diagonal_covariances=True`, a log-normal prior is applied
        to the diagonal of the covariances with :code:`mu=0`,
        :code:`sigma=sqrt(log(2*range))`, otherwise an inverse Wishart prior is
        applied to the covariances with :code:`nu=n_channels-1+0.1` and
        :code:`psi=diag(range)`. :code:`range` is the range of each channel in
        the data. For models with session-specific parameters, these priors
        are on the group parameters, and the KL divergence of the deviation
        magnitudes and the regularization of the deviation decoders are
        divided by the number of sequences in the data (and the sequence
        length if :code:`config.loss_reduction='mean'`).

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or tf.data.Dataset
            Training data.
        """
        _logger.info("Setting regularizers")
        dataset = self.make_dataset(training_data, shuffle=False, concatenate=True)
        n_sequences, range_ = dtf.get_n_sequences_and_range(dataset)
        scale = self._static_loss_scale(n_sequences)
        n_channels = range_.shape[0]
        obs_model = self.keras_model.obs_model

        if self.config.learn_means:
            obs_model.means.regularizer = regularizers.MultivariateNormal(
                np.zeros(n_channels, dtype=np.float32),
                np.diag((range_ / 2) ** 2),
                scale,
            )

        if self.config.learn_covariances and self._covariances_prior:
            if self.config.diagonal_covariances:
                obs_model.covariances.regularizer = regularizers.LogNormal(
                    np.zeros(n_channels, dtype=np.float32),
                    np.sqrt(np.log(2 * range_)),
                    scale,
                )
            else:
                obs_model.covariances.regularizer = regularizers.InverseWishart(
                    n_channels - 1 + 0.1, np.diag(range_), scale
                )

        self._set_static_loss_scale(scale)
        self._retrace()

    def _set_static_loss_scale(self, scale: float) -> None:
        """Set the scale of other losses that do not depend on time."""


class SessionMVNMixin(MVNMixin):
    """Methods for models whose Keras model has a :code:`SessionMVNLayer` called
    :code:`obs_model`.

    :code:`get_means`, :code:`get_covariances` and the corresponding setters
    are for the group parameters.
    """

    def get_session_means(self) -> np.ndarray:
        """Get the session-specific means.

        Returns
        -------
        means : np.ndarray
            Mean of each state or mode for each session. Shape is
            (n_sessions, n_states, n_channels) or (n_sessions, n_modes, n_channels).
        """
        return self.keras_model.obs_model.session_parameters()[0].numpy()

    def get_session_covariances(self) -> np.ndarray:
        """Get the session-specific covariances.

        Returns
        -------
        covariances : np.ndarray
            Covariance of each state or mode for each session. Shape is
            (n_sessions, n_states, n_channels, n_channels) or
            (n_sessions, n_modes, n_channels, n_channels).
        """
        return self.keras_model.obs_model.session_parameters()[1].numpy()

    def get_label_embeddings(self) -> dict:
        """Embedding weights of each session label.

        Returns
        -------
        embeddings : dict
            For a categorical label, the embedding of each category
            (n_classes, embeddings_dim). For a continuous label, the kernel
            and bias of the dense layer.
        """
        embeddings = {}
        for label in self.config.session_labels:
            layer = self.keras_model.obs_model.label_embeddings[label.name]
            if label.label_type == "categorical":
                embeddings[label.name] = layer.embeddings.numpy()
            else:
                embeddings[label.name] = [layer.kernel.numpy(), layer.bias.numpy()]
        return embeddings

    def get_session_embeddings(self) -> np.ndarray:
        """Get the embedding of each session.

        Returns
        -------
        embeddings : np.ndarray
            Embedding of each session (the sum of the embeddings of its labels).
            Shape is (n_sessions, embeddings_dim).
        """
        return self.keras_model.obs_model.session_embeddings().numpy()

    def set_embeddings(self, embeddings: dict) -> None:
        """Set the embeddings of session labels and reset the model.

        Parameters
        ----------
        embeddings : dict
            Embedding weights for each label name, as returned by
            :code:`get_label_embeddings`: the embedding of each category
            (n_classes, embeddings_dim) for a categorical label and the
            kernel and bias of the dense layer for a continuous label.
        """
        label_embeddings = self.keras_model.obs_model.label_embeddings
        for name, value in embeddings.items():
            if name not in label_embeddings:
                raise ValueError(
                    f"No session label called {name}. "
                    f"Session labels: {list(label_embeddings)}"
                )
            layer = label_embeddings[name]
            if isinstance(layer, tf.keras.layers.Dense):
                kernel, bias = (np.asarray(v, dtype=np.float32) for v in value)
                if kernel.shape != tuple(layer.kernel.shape):
                    raise ValueError(
                        f"The kernel of {name} must have shape "
                        f"{tuple(layer.kernel.shape)}, got {kernel.shape}."
                    )
                if bias.shape != tuple(layer.bias.shape):
                    raise ValueError(
                        f"The bias of {name} must have shape "
                        f"{tuple(layer.bias.shape)}, got {bias.shape}."
                    )
                layer.kernel_initializer = tf.keras.initializers.Constant(kernel)
                layer.bias_initializer = tf.keras.initializers.Constant(bias)
                continue
            value = np.asarray(value, dtype=np.float32)
            if value.shape != tuple(layer.embeddings.shape):
                raise ValueError(
                    f"The embeddings of {name} must have shape "
                    f"{tuple(layer.embeddings.shape)}, got {value.shape}."
                )
            layer.embedding_layer.embeddings_initializer = (
                tf.keras.initializers.Constant(layer.inverse_project(value))
            )
        self.reset()

    def set_deviation_parameters(self, training_data: TrainingData) -> None:
        """Set the initial deviation magnitudes from the data and reset the model.

        The gamma distribution of the magnitude of each session is matched to
        the deviation of the session's static mean (or Cholesky factor of the
        covariance) from the average over sessions.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or list of tf.data.Dataset
            Training data. Must have one dataset for each session.
        """
        datasets = self.make_dataset(training_data, shuffle=False, concatenate=False)
        if len(datasets) != self.config.n_sessions:
            raise ValueError(
                "The number of sessions in the training data must match "
                "the number of sessions in the model."
            )
        time_series = [
            np.concatenate([np.concatenate(batch["data"]) for batch in dataset])
            for dataset in datasets
        ]
        n_channels = time_series[0].shape[1]
        obs_model = self.keras_model.obs_model

        def set_magnitude(deviation_layer, static_deviation):
            mean = np.mean(static_deviation, axis=1)
            if np.any(mean == 0):
                raise ValueError(
                    "The deviation parameters can't be set from the data: "
                    "a session does not deviate from the average over "
                    "sessions (there must be more than one session)."
                )
            var = mean / 5
            concentration = tfp.math.softplus_inverse(np.square(mean) / var)
            rate = tfp.math.softplus_inverse(mean / var)
            for layer, value in [
                (
                    deviation_layer.magnitude_concentration,
                    concentration[..., None, None],
                ),
                (deviation_layer.magnitude_rate, rate[..., None, None]),
            ]:
                shape = layer.kernel.shape
                layer.initializer = lambda value=value, shape=shape: tf.cast(
                    value, tf.float32
                ) + tf.keras.initializers.TruncatedNormal(mean=0.0, stddev=0.1)(shape)

        if obs_model.means_deviation is not None:
            static_means = np.array([np.mean(t, axis=0) for t in time_series])
            set_magnitude(
                obs_model.means_deviation,
                np.abs(static_means - np.mean(static_means, axis=0)),
            )

        if obs_model.covariances_deviation is not None:
            i, j = np.tril_indices(n_channels)
            static_cholesky = np.linalg.cholesky(
                np.array([np.cov(t, rowvar=False) for t in time_series])
            )[:, i, j]
            set_magnitude(
                obs_model.covariances_deviation,
                np.abs(static_cholesky - np.mean(static_cholesky, axis=0)),
            )

        self.reset()

    def _set_static_loss_scale(self, scale: float) -> None:
        self.keras_model.obs_model.set_static_loss_scale(scale)

    def free_energy(self, *args, **kwargs):
        """Variational free energy.

        A warning is logged if :code:`set_regularizers` has not been called,
        because the KL divergence of the session deviations is then left out.

        Parameters
        ----------
        *args, **kwargs
            Arguments of the :code:`free_energy` method of the model:
            :code:`dataset` and :code:`concatenate` (and :code:`verbose` for DIVE).

        Returns
        -------
        free_energy : float or np.ndarray
            Free energy, or free energy of each session if
            :code:`concatenate=False` (shape (n_sessions,)).
        """
        obs_model = self.keras_model.obs_model
        deviations = [obs_model.means_deviation, obs_model.covariances_deviation]
        if any(d is not None for d in deviations) and not (
            obs_model.static_loss_scale_set
        ):
            _logger.warning(
                "The scale of the KL loss of the session deviations is not "
                "set, so it is not included in the free energy. Please run "
                "model.set_regularizers()."
            )
        return super().free_energy(*args, **kwargs)
