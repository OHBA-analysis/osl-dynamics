"""Layers for session-specific observation model parameters (embeddings,
session deviations and the session-specific multivariate normal
observation model)."""

from typing import Callable, List, Optional, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import initializers, layers

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers.neural_networks import (
    MultiLayerPerceptronLayer,
    n_trainable_weights,
)
from osl_dynamics.inference.layers.parameters import (
    CovarianceMatricesLayer,
    ParameterLayer,
    VectorsLayer,
)

tfb = tfp.bijectors


class EmbeddingLayer(layers.Layer):
    """Embeddings of categories.

    Parameters
    ----------
    input_dim : int
        Number of categories.
    output_dim : int
        Dimension of the embeddings.
    unit_norm : bool
        Should the embeddings have unit norm? If so, they are calculated
        from :code:`output_dim - 1` learnable values with an inverse
        stereographic projection.
    """

    def __init__(
        self, input_dim: int, output_dim: int, *, unit_norm: bool, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        if unit_norm:
            output_dim = output_dim - 1
        self.embedding_layer = layers.Embedding(
            input_dim=input_dim, output_dim=output_dim
        )
        self.unit_norm = unit_norm

    def _project(self, x: tf.Tensor) -> tf.Tensor:
        if not self.unit_norm:
            return x
        norm_sq = tf.reduce_sum(tf.square(x), axis=-1, keepdims=True)
        return tf.concat([2 * x, norm_sq - 1], axis=-1) / (norm_sq + 1)

    def inverse_project(self, embeddings: np.ndarray) -> np.ndarray:
        """Values of the embedding layer that give the embeddings.

        Parameters
        ----------
        embeddings : np.ndarray
            Embeddings. Shape is (..., embeddings_dim).

        Returns
        -------
        values : np.ndarray
            Values of the embedding layer.
        """
        if not self.unit_norm:
            return embeddings
        if not np.allclose(np.linalg.norm(embeddings, axis=-1), 1, atol=1e-4):
            raise ValueError("The embeddings must have unit norm.")
        if np.any(np.isclose(embeddings[..., -1], 1)):
            raise ValueError("The last element of an embedding can't be one.")
        return embeddings[..., :-1] / (1 - embeddings[..., -1:])

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return self._project(self.embedding_layer(inputs))

    @property
    def embeddings(self) -> tf.Tensor:
        """Embedding of each category."""
        return self._project(self.embedding_layer.embeddings)

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        return [
            (
                self.name.replace("_", " ").capitalize(),
                str(tuple(self.embeddings.shape)),
                "gradient descent",
                n_trainable_weights(self),
            )
        ]


class SessionDeviationLayer(layers.Layer):
    """Session-specific deviations of a parameter from its group value.

    The deviation of each session and state is a magnitude times a map. The
    map is decoded from the session embedding and an embedding of the group
    parameter (the spatial embedding), and normalized. The magnitude is the
    mean of a gamma posterior, :code:`concentration / rate`, with an
    exponential prior whose rate is decoded from the embeddings.

    Parameters
    ----------
    n_states : int
        Number of states/modes.
    n_sessions : int
        Number of sessions.
    n_features : int
        Number of elements in the (flattened) parameter of each state.
    spatial_embeddings_dim : int
        Dimension of the spatial embeddings.
    epsilon : float
        Value added to the gamma and exponential parameters.
    n_layers, n_units, normalization, activation, dropout, regularizer, \
    regularizer_factor
        Settings for the decoder (:code:`MultiLayerPerceptronLayer`).
    """

    def __init__(
        self,
        n_states: int,
        n_sessions: int,
        n_features: int,
        *,
        spatial_embeddings_dim: int,
        epsilon: float,
        n_layers: int,
        n_units: int,
        normalization: Optional[str],
        activation: Optional[str],
        dropout: float,
        regularizer: Optional[str],
        regularizer_factor: float,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.epsilon = epsilon
        self.spatial_embeddings = layers.Dense(
            spatial_embeddings_dim, name="spatial_embeddings"
        )
        self.decoder = MultiLayerPerceptronLayer(
            n_layers=n_layers,
            n_units=n_units,
            normalization=normalization,
            activation=activation,
            dropout=dropout,
            regularizer=regularizer,
            regularizer_factor=regularizer_factor,
            name="decoder",
        )
        shape = (n_sessions, n_states, 1)

        def initializer(value):
            return lambda: tfp.math.softplus_inverse(
                value
            ) + initializers.TruncatedNormal(mean=0.0, stddev=0.1)(shape)

        self.magnitude_concentration = ParameterLayer(
            shape, initializer(1e-2), name=f"{self.name}_magnitude_concentration"
        )
        self.magnitude_rate = ParameterLayer(
            shape, initializer(5.0), name=f"{self.name}_magnitude_rate"
        )
        self.map = layers.Dense(n_features, name="map")
        self.map_normalization = layers.LayerNormalization(
            axis=-1, scale=False, name="map_normalization"
        )
        self.prior_rate = layers.Dense(1, activation="softplus", name="prior_rate")

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        name = self.name.replace("_", " ").capitalize()
        magnitudes = [self.magnitude_concentration, self.magnitude_rate]
        networks = [
            self.spatial_embeddings,
            self.decoder,
            self.map,
            self.map_normalization,
            self.prior_rate,
        ]
        shape = tuple(self.magnitude_rate.kernel.shape)
        return [
            (
                f"{name} magnitudes",
                f"concentration and rate, {shape}",
                "gradient descent",
                n_trainable_weights(*magnitudes),
            ),
            (
                f"{name} decoder",
                self.decoder.description,
                "gradient descent",
                n_trainable_weights(*networks),
            ),
        ]

    def call(
        self,
        group_parameter: tf.Tensor,
        embeddings: tf.Tensor,
        training: Optional[bool] = None,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Deviations and the KL divergence of the magnitudes.

        Parameters
        ----------
        group_parameter : tf.Tensor
            Flattened group parameter. Shape is (n_states, n_features).
        embeddings : tf.Tensor
            Session embeddings. Shape is (n_sessions, embeddings_dim).
        training : bool, optional
            Training mode (for dropout).

        Returns
        -------
        deviations : tf.Tensor
            Shape is (n_sessions, n_states, n_features).
        kl : tf.Tensor
            KL divergence between the posterior and prior of the magnitudes.
        """
        spatial_embeddings = self.spatial_embeddings(group_parameter)
        n_sessions = tf.shape(embeddings)[0]
        n_states = tf.shape(spatial_embeddings)[0]
        concat_embeddings = tf.concat(
            [
                tf.broadcast_to(
                    embeddings[:, tf.newaxis],
                    [n_sessions, n_states, tf.shape(embeddings)[-1]],
                ),
                tf.broadcast_to(
                    spatial_embeddings[tf.newaxis],
                    [n_sessions, n_states, tf.shape(spatial_embeddings)[-1]],
                ),
            ],
            axis=-1,
        )
        decoded = self.decoder(concat_embeddings, training=training)
        deviation_map = self.map_normalization(self.map(decoded))

        concentration = ops.add_epsilon(
            tf.nn.softplus(self.magnitude_concentration.value()), self.epsilon
        )
        rate = ops.add_epsilon(
            tf.nn.softplus(self.magnitude_rate.value()), self.epsilon
        )
        prior_rate = ops.add_epsilon(self.prior_rate(decoded), self.epsilon)
        posterior = tfp.distributions.Gamma(concentration=concentration, rate=rate)
        prior = tfp.distributions.Exponential(rate=prior_rate)
        kl = tf.reduce_sum(tfp.distributions.kl_divergence(posterior, prior))

        return (concentration / rate) * deviation_map, kl

    def regularization(self) -> tf.Tensor:
        """Regularization of the decoder.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return self.decoder.regularization()


class SessionMVNLayer(layers.Layer):
    """Multivariate normal observation model with session-specific means and
    covariances.

    The session-specific parameters are the group parameters plus a
    deviation for each session (:code:`SessionDeviationLayer`). The
    covariance deviations are added to the flattened Cholesky factors.

    Parameters
    ----------
    n_states : int
        Number of states/modes.
    n_channels : int
        Number of channels.
    session_labels : list of osl_dynamics.data.SessionLabels
        Labels for each session. The session embedding is the sum of the
        embeddings of its labels.
    embeddings_dim : int
        Dimension of the session embeddings.
    spatial_embeddings_dim : int
        Dimension of the spatial embeddings.
    unit_norm_embeddings : bool
        Should the embeddings of categorical labels have unit norm?
    learn_means : bool
        Should the means be trainable? If not, the means have no deviations.
    learn_covariances : bool
        Should the covariances be trainable? If not, the covariances have no
        deviations.
    initial_means : np.ndarray, optional
        Initial group means.
    initial_covariances : np.ndarray, optional
        Initial group covariances.
    covariances_epsilon : float, optional
        Value added to the diagonal of the covariances.
    means_regularizer : callable, optional
        Regularizer for the group means.
    covariances_regularizer : callable, optional
        Regularizer for the group covariances.
    deviation_kwargs : dict, optional
        Settings for the decoders of the deviations (see
        :code:`MultiLayerPerceptronLayer`).
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        *,
        session_labels: list,
        embeddings_dim: int,
        spatial_embeddings_dim: int,
        unit_norm_embeddings: bool,
        learn_means: bool,
        learn_covariances: bool,
        initial_means: Optional[np.ndarray] = None,
        initial_covariances: Optional[np.ndarray] = None,
        covariances_epsilon: float = 0.0,
        means_regularizer: Optional[Callable] = None,
        covariances_regularizer: Optional[Callable] = None,
        deviation_kwargs: Optional[dict] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.session_labels = session_labels
        self.epsilon = covariances_epsilon
        self.bijector = tfb.Chain([tfb.CholeskyOuterProduct(), tfb.FillScaleTriL()])
        self.static_loss_scale = self.add_weight(
            name="static_loss_scale", shape=(), initializer="zeros", trainable=False
        )
        self.static_loss_scale_set = False

        self.means = VectorsLayer(
            n_states,
            n_channels,
            learn=learn_means,
            initial_value=initial_means,
            regularizer=means_regularizer,
            name="means",
        )
        self.covariances = CovarianceMatricesLayer(
            n_states,
            n_channels,
            learn=learn_covariances,
            initial_value=initial_covariances,
            epsilon=covariances_epsilon,
            regularizer=covariances_regularizer,
            name="covariances",
        )
        self.label_embeddings = {
            label.name: (
                EmbeddingLayer(
                    label.n_classes,
                    embeddings_dim,
                    unit_norm=unit_norm_embeddings,
                    name=f"{label.name}_embeddings",
                )
                if label.label_type == "categorical"
                else layers.Dense(embeddings_dim, name=f"{label.name}_embeddings")
            )
            for label in session_labels
        }

        n_sessions = len(session_labels[0].values)
        deviation_kwargs = dict(
            n_states=n_states,
            n_sessions=n_sessions,
            spatial_embeddings_dim=spatial_embeddings_dim,
            epsilon=covariances_epsilon,
            **(deviation_kwargs or {}),
        )
        self.means_deviation = None
        self.covariances_deviation = None
        if learn_means:
            self.means_deviation = SessionDeviationLayer(
                n_features=n_channels, name="means_deviation", **deviation_kwargs
            )
        if learn_covariances:
            self.covariances_deviation = SessionDeviationLayer(
                n_features=n_channels * (n_channels + 1) // 2,
                name="covariances_deviation",
                **deviation_kwargs,
            )
        self.built = True

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        rows = self.means.summary_rows() + self.covariances.summary_rows()
        for layer in self.label_embeddings.values():
            if isinstance(layer, EmbeddingLayer):
                rows += layer.summary_rows()
            else:
                rows.append(
                    (
                        layer.name.replace("_", " ").capitalize(),
                        f"dense, {layer.units} units",
                        "gradient descent",
                        n_trainable_weights(layer),
                    )
                )
        for layer in [self.means_deviation, self.covariances_deviation]:
            if layer is not None:
                rows += layer.summary_rows()
        return rows

    def session_embeddings(self) -> tf.Tensor:
        """Embedding of each session.

        Returns
        -------
        embeddings : tf.Tensor
            Shape is (n_sessions, embeddings_dim).
        """
        embeddings = 0.0
        for label in self.session_labels:
            values = tf.constant(label.values)
            if label.label_type == "continuous":
                values = values[:, tf.newaxis]
            embeddings += self.label_embeddings[label.name](values)
        return embeddings

    def set_static_loss_scale(self, scale: float) -> None:
        """Set the scale of the losses that occur once for a dataset: the KL
        divergence of the deviation magnitudes and the regularization of the
        deviation decoders. The scale is saved with the weights.

        Parameters
        ----------
        scale : float
            Scale.
        """
        self.static_loss_scale.assign(scale)
        self.static_loss_scale_set = True

    def session_parameters(
        self,
        training: Optional[bool] = None,
        session_id: Optional[tf.Tensor] = None,
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Session-specific means and covariances.

        Parameters
        ----------
        training : bool, optional
            Training mode (for dropout).
        session_id : tf.Tensor, optional
            Sessions to return the parameters of. Shape is (n,). Defaults
            to all sessions.

        Returns
        -------
        means : tf.Tensor
            Shape is (n, n_states, n_channels).
        covariances : tf.Tensor
            Shape is (n, n_states, n_channels, n_channels).
        kl : tf.Tensor
            KL divergence of the deviation magnitudes of the means and
            covariances (if they are learned), multiplied by
            :code:`static_loss_scale`.
        """
        embeddings = self.session_embeddings()
        n_sessions = tf.shape(embeddings)[0]
        group_means = self.means.value()
        group_covariances = self.covariances.value()
        group_kernel = self.bijector.inverse(group_covariances)
        kl = []

        means_deviations = tf.zeros(
            tf.concat([[n_sessions], tf.shape(group_means)], axis=0)
        )
        if self.means_deviation is not None:
            means_deviations, means_kl = self.means_deviation(
                group_means, embeddings, training=training
            )
            kl.append(means_kl)

        covariances_deviations = tf.zeros(
            tf.concat([[n_sessions], tf.shape(group_kernel)], axis=0)
        )
        if self.covariances_deviation is not None:
            flattened = self.bijector.inverse(
                ops.add_epsilon(group_covariances, self.epsilon, diag=True)
            )
            covariances_deviations, covariances_kl = self.covariances_deviation(
                flattened, embeddings, training=training
            )
            kl.append(covariances_kl)

        if session_id is not None:
            means_deviations = tf.gather(means_deviations, session_id)
            covariances_deviations = tf.gather(covariances_deviations, session_id)

        means = group_means[tf.newaxis] + means_deviations
        covariances = ops.add_epsilon(
            self.bijector(group_kernel[tf.newaxis] + covariances_deviations),
            self.epsilon,
            diag=True,
        )
        if training and kl and not self.static_loss_scale_set:
            raise ValueError(
                "The scale of the KL loss is not set. Please run "
                "model.set_regularizers()."
            )
        if kl:
            kl = tf.add_n([self.static_loss_scale * k for k in kl])
        else:
            kl = tf.constant(0.0)
        return means, covariances, kl

    def batch_parameters(
        self, inputs: dict, training: Optional[bool] = None
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Means and covariances of the session of each sequence in a batch.

        Parameters
        ----------
        inputs : dict
            Batch with :code:`session_id`, the session of each time point.
            Shape is (batch_size, sequence_length).
        training : bool, optional
            Training mode (for dropout).

        Returns
        -------
        means : tf.Tensor
            Shape is (batch_size, n_states, n_channels).
        covariances : tf.Tensor
            Shape is (batch_size, n_states, n_channels, n_channels).
        kl : tf.Tensor
            KL divergence returned by :code:`session_parameters`.
        """
        if "session_id" not in inputs:
            raise ValueError(
                "The data must have a session_id label, see Data.add_session_labels."
            )
        session_id = tf.cast(inputs["session_id"][:, 0], tf.int32)
        return self.session_parameters(training=training, session_id=session_id)

    def regularization(self) -> tf.Tensor:
        """Regularization of the group parameters and the deviation decoders.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        reg = self.means.regularization() + self.covariances.regularization()
        for deviation in [self.means_deviation, self.covariances_deviation]:
            if deviation is not None:
                reg += self.static_loss_scale * deviation.regularization()
        return reg
