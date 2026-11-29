"""Methods shared by models with the same observation model."""

import logging
from typing import List, Tuple

import numpy as np

import osl_dynamics.data.tf as dtf
from osl_dynamics.inference import regularizers

_logger = logging.getLogger("osl-dynamics")


class MVNMixin:
    """Methods for models whose network has an :code:`MVNLayer` called
    :code:`obs_model`."""

    # Does set_regularizers set a prior on the covariances?
    _covariances_prior = True

    # Can the initialization set the means and covariances from windows?
    _supports_feature_initialization = True

    def get_means(self) -> np.ndarray:
        """Means. Shape is (n_states, n_channels)."""
        return self.network.obs_model.means.value().numpy()

    def get_covariances(self) -> np.ndarray:
        """Covariances. Shape is (n_states, n_channels, n_channels)."""
        return self.network.obs_model.covariances.value().numpy()

    def get_observation_model_parameters(self) -> Tuple[np.ndarray, np.ndarray]:
        """Means and covariances."""
        return self.get_means(), self.get_covariances()

    def set_means(self, means: np.ndarray, update_initializer: bool = True) -> None:
        """Set the means.

        Parameters
        ----------
        means : np.ndarray
            Means. Shape is (n_states, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.network.obs_model.means.assign(means, update_initializer)

    def set_covariances(
        self, covariances: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the covariances.

        Parameters
        ----------
        covariances : np.ndarray
            Covariances. Shape is (n_states, n_channels, n_channels). If the
            model has diagonal covariances, the diagonal is used.
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.network.obs_model.covariances.assign(covariances, update_initializer)

    def set_observation_model_parameters(
        self, parameters: Tuple[np.ndarray, np.ndarray], update_initializer: bool = True
    ) -> None:
        """Set the means and covariances.

        Parameters
        ----------
        parameters : tuple
            Means and covariances.
        update_initializer : bool, optional
            Should we use these values when the model is reset?
        """
        self.set_means(parameters[0], update_initializer)
        self.set_covariances(parameters[1], update_initializer)

    @property
    def _min_window_samples(self) -> int:
        """A covariance needs more samples than channels."""
        return 2 * self.config.n_channels

    def _window_features(self, windows: List[np.ndarray]) -> np.ndarray:
        """The mean (if means are learnt) and the upper triangle of the
        covariance of each window."""
        n_channels = self.config.n_channels
        covariances = np.stack(
            [
                np.atleast_2d(np.cov(w, rowvar=False)).reshape(n_channels, n_channels)
                for w in windows
            ]
        )
        i, j = np.triu_indices(n_channels)
        features = covariances[:, i, j]
        if self.config.learn_means:
            means = np.stack([np.mean(w, axis=0) for w in windows])
            features = np.concatenate([means, features], axis=1)
        return features

    def _set_parameters_from_features(self, features: np.ndarray) -> None:
        n_channels = self.config.n_channels
        if self.config.learn_means:
            means = features[:, :n_channels].astype(np.float32)
            features = features[:, n_channels:]
            self.set_means(means, update_initializer=True)
        if self.config.learn_covariances:
            i, j = np.triu_indices(n_channels)
            covariances = np.zeros(
                (features.shape[0], n_channels, n_channels), dtype=np.float32
            )
            covariances[:, i, j] = features
            covariances[:, j, i] = features
            self.set_covariances(covariances, update_initializer=True)

    def set_regularizers(self, training_data) -> None:
        """Set regularizers for the means and covariances from the data.

        A multivariate normal prior is applied to the means with :code:`mu=0`,
        :code:`sigma=diag((range/2)**2)`. If
        :code:`config.diagonal_covariances=True`, a log-normal prior is applied
        to the diagonal of the covariances with :code:`mu=0`,
        :code:`sigma=sqrt(log(2*range))`, otherwise an inverse Wishart prior is
        applied to the covariances with :code:`nu=n_channels-1+0.1` and
        :code:`psi=diag(range)`. :code:`range` is the range of each channel in
        the data.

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
        obs_model = self.network.obs_model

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
    """Methods for models whose network has a :code:`SessionMVNLayer` called
    :code:`obs_model`.

    :code:`get_means`, :code:`get_covariances` and the corresponding setters
    are for the group parameters.
    """

    def get_session_means(self) -> np.ndarray:
        """Session-specific means. Shape is (n_sessions, n_states, n_channels)."""
        return self.network.obs_model.session_parameters()[0].numpy()

    def get_session_covariances(self) -> np.ndarray:
        """Session-specific covariances.
        Shape is (n_sessions, n_states, n_channels, n_channels)."""
        return self.network.obs_model.session_parameters()[1].numpy()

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
            layer = self.network.obs_model.embeddings[label.name]
            if label.label_type == "categorical":
                embeddings[label.name] = layer.embeddings.numpy()
            else:
                embeddings[label.name] = [layer.kernel.numpy(), layer.bias.numpy()]
        return embeddings

    def get_session_embeddings(self) -> np.ndarray:
        """Embedding of each session (the sum of the embeddings of its labels).
        Shape is (n_sessions, embeddings_dim)."""
        return self.network.obs_model.session_embeddings().numpy()

    def set_embeddings(self, embeddings: dict) -> None:
        """Set the embeddings of categorical session labels and reset the model.

        Parameters
        ----------
        embeddings : dict
            Embedding of each category (n_classes, embeddings_dim) for each
            label name.
        """
        import tensorflow as tf

        for name, value in embeddings.items():
            layer = self.network.obs_model.embeddings[name].embedding_layer
            layer.embeddings_initializer = tf.keras.initializers.Constant(
                np.asarray(value, dtype=np.float32)
            )
        self.reset()

    def set_deviation_parameters(self, training_data) -> None:
        """Set the initial deviation magnitudes from the data and reset the model.

        The gamma distribution of the magnitude of each session is matched to
        the deviation of the session's static mean (or Cholesky factor of the
        covariance) from the average over sessions.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or list of tf.data.Dataset
            Training data. Must have one dataset for each session.
        """
        import tensorflow as tf
        import tensorflow_probability as tfp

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
        obs_model = self.network.obs_model

        def set_magnitude(deviation_layer, static_deviation):
            mean = np.mean(static_deviation, axis=1)
            var = mean / 5
            alpha = tfp.math.softplus_inverse(np.square(mean) / var)[..., None, None]
            beta = tfp.math.softplus_inverse(mean / var)[..., None, None]
            for layer, value in [
                (deviation_layer.magnitude_alpha, alpha),
                (deviation_layer.magnitude_beta, beta),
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

    def set_regularizers(self, training_data) -> None:
        """Set regularizers from the data.

        The group means and covariances are regularized as in
        :code:`MVNMixin.set_regularizers`. The KL divergence of the deviation
        magnitudes and the regularization of the deviation decoders are
        divided by the number of sequences in the data (and the sequence
        length if :code:`config.loss_reduction='mean'`).

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or tf.data.Dataset
            Training data.
        """
        super().set_regularizers(training_data)

    def _set_static_loss_scale(self, scale: float) -> None:
        obs_model = self.network.obs_model
        obs_model.kl_scale = scale
        for deviation in [obs_model.means_deviation, obs_model.covariances_deviation]:
            if deviation is not None:
                deviation.decoder.regularizer_scale = scale
