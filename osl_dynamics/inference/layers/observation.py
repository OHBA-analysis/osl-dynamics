"""Observation models: the likelihood of the data given the states or modes."""

from typing import Callable, List, Optional

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import layers

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers.parameters import (
    ConcentrationLayer,
    CorrelationMatricesLayer,
    CovarianceMatricesLayer,
    DiagonalMatricesLayer,
    VectorsLayer,
)


class MVNLayer(layers.Layer):
    """Multivariate normal observation model with a mean and covariance for
    each state.

    Parameters
    ----------
    n_states : int
        Number of states.
    n_channels : int
        Number of channels.
    learn_means : bool
        Should the means be trainable?
    learn_covariances : bool
        Should the covariances be trainable?
    initial_means : np.ndarray, optional
        Initial means. Shape must be (n_states, n_channels).
    initial_covariances : np.ndarray, optional
        Initial covariances. Shape must be (n_states, n_channels, n_channels).
    covariances_epsilon : float, optional
        Value added to the diagonal of the covariances.
    diagonal_covariances : bool, optional
        Should the covariances be diagonal?
    means_regularizer : callable, optional
        Regularizer for the means.
    covariances_regularizer : callable, optional
        Regularizer for the covariances.
    covariances_layer : tf.keras.layers.Layer, optional
        Layer for the covariances, used instead of a
        :code:`CovarianceMatricesLayer` or :code:`DiagonalMatricesLayer`. It
        must have :code:`value()` and :code:`regularization()` methods.
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        *,
        learn_means: bool,
        learn_covariances: bool,
        initial_means: Optional[np.ndarray] = None,
        initial_covariances: Optional[np.ndarray] = None,
        covariances_epsilon: float = 0.0,
        diagonal_covariances: bool = False,
        means_regularizer: Optional[Callable] = None,
        covariances_regularizer: Optional[Callable] = None,
        covariances_layer: Optional[layers.Layer] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.means = VectorsLayer(
            n_states,
            n_channels,
            learn=learn_means,
            initial_value=initial_means,
            regularizer=means_regularizer,
            name="means",
        )
        if covariances_layer is None:
            covariances_type = (
                DiagonalMatricesLayer
                if diagonal_covariances
                else CovarianceMatricesLayer
            )
            covariances_layer = covariances_type(
                n_states,
                n_channels,
                learn=learn_covariances,
                initial_value=initial_covariances,
                epsilon=covariances_epsilon,
                regularizer=covariances_regularizer,
                name="covariances",
            )
        self.covariances = covariances_layer
        self.built = True

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        return self.means.summary_rows() + self.covariances.summary_rows()

    def log_likelihood(self, x: tf.Tensor) -> tf.Tensor:
        """Log-likelihood of each state.

        Parameters
        ----------
        x : tf.Tensor
            Data. Shape is (batch_size, sequence_length, n_channels).

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length, n_states).
        """
        return ops.mvn_log_prob_per_state(
            x, self.means.value(), self.covariances.value()
        )

    def regularization(self) -> tf.Tensor:
        """Regularization of the means and covariances.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return self.means.regularization() + self.covariances.regularization()


class MixtureMVNLayer(MVNLayer):
    """Multivariate normal observation model whose mean and covariance at each
    time point are mixtures of a mean and covariance for each mode.

    Takes the same parameters as :code:`MVNLayer`.
    """

    def log_likelihood(self, x: tf.Tensor, alpha: tf.Tensor) -> tf.Tensor:
        """Log-likelihood of each time point.

        Parameters
        ----------
        x : tf.Tensor
            Data. Shape is (batch_size, sequence_length, n_channels).
        alpha : tf.Tensor
            Mixing coefficients. Shape is (batch_size, sequence_length, n_modes).

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length).
        """
        m = tf.einsum("btj,jc->btc", alpha, self.means.value())
        C = tf.einsum("btj,jkl->btkl", alpha, self.covariances.value())
        return ops.mvn_log_prob(x, m, C)


class MultiDynamicMVNLayer(layers.Layer):
    """Multivariate normal observation model with separate mixing of the
    means/standard deviations and correlations.

    The mean and standard deviations at each time point are mixed with
    :code:`alpha` and the correlation with :code:`beta`. The covariance is
    :code:`G F G`, where :code:`G` is the mixed (diagonal) standard deviation
    and :code:`F` the mixed correlation. The parameters are projected with
    PCA components before mixing.

    Parameters
    ----------
    n_modes : int
        Number of modes for the means and standard deviations.
    n_correlation_modes : int
        Number of modes for the correlations.
    n_channels : int
        Number of channels.
    learn_means : bool
        Should the means be trainable?
    learn_standard_deviations : bool
        Should the standard deviations be trainable?
    learn_correlations : bool
        Should the correlations be trainable?
    initial_means : np.ndarray, optional
        Initial means.
    initial_standard_deviations : np.ndarray, optional
        Initial standard deviations (diagonal matrices or diagonals).
    initial_correlations : np.ndarray, optional
        Initial correlations.
    standard_deviations_epsilon : float, optional
        Value added to the standard deviations.
    correlations_epsilon : float, optional
        Value added to the diagonal of the correlations.
    means_regularizer : callable, optional
        Regularizer for the means.
    standard_deviations_regularizer : callable, optional
        Regularizer for the standard deviations.
    correlations_regularizer : callable, optional
        Regularizer for the correlations.
    pca_components : np.ndarray, optional
        PCA components. Shape must be (n_channels, n_channels). Defaults to
        the identity.
    """

    def __init__(
        self,
        n_modes: int,
        n_correlation_modes: int,
        n_channels: int,
        *,
        learn_means: bool,
        learn_standard_deviations: bool,
        learn_correlations: bool,
        initial_means: Optional[np.ndarray] = None,
        initial_standard_deviations: Optional[np.ndarray] = None,
        initial_correlations: Optional[np.ndarray] = None,
        standard_deviations_epsilon: float = 0.0,
        correlations_epsilon: float = 0.0,
        means_regularizer: Optional[Callable] = None,
        standard_deviations_regularizer: Optional[Callable] = None,
        correlations_regularizer: Optional[Callable] = None,
        pca_components: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if pca_components is None:
            pca_components = np.eye(n_channels)
        if np.shape(pca_components) != (n_channels, n_channels):
            raise ValueError(
                f"pca_components must have shape ({n_channels}, {n_channels}), "
                f"got {np.shape(pca_components)}. PCA must keep every component "
                "(n_pca_components=n_channels)."
            )
        self.pca_components = tf.constant(pca_components, dtype=tf.float32)
        self.means = VectorsLayer(
            n_modes,
            n_channels,
            learn=learn_means,
            initial_value=initial_means,
            regularizer=means_regularizer,
            name="means",
        )
        self.standard_deviations = DiagonalMatricesLayer(
            n_modes,
            n_channels,
            learn=learn_standard_deviations,
            initial_value=initial_standard_deviations,
            epsilon=standard_deviations_epsilon,
            regularizer=standard_deviations_regularizer,
            name="standard_deviations",
        )
        self.correlations = CorrelationMatricesLayer(
            n_correlation_modes,
            n_channels,
            learn=learn_correlations,
            initial_value=initial_correlations,
            epsilon=correlations_epsilon,
            regularizer=correlations_regularizer,
            name="correlations",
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
        return (
            self.means.summary_rows()
            + self.standard_deviations.summary_rows()
            + self.correlations.summary_rows()
        )

    def log_likelihood(
        self, x: tf.Tensor, alpha: tf.Tensor, beta: tf.Tensor
    ) -> tf.Tensor:
        """Log-likelihood of each time point.

        Parameters
        ----------
        x : tf.Tensor
            Data. Shape is (batch_size, sequence_length, n_channels).
        alpha : tf.Tensor
            Mixing coefficients for the means and standard deviations.
            Shape is (batch_size, sequence_length, n_modes).
        beta : tf.Tensor
            Mixing coefficients for the correlations.
            Shape is (batch_size, sequence_length, n_correlation_modes).

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length).
        """
        P = tf.expand_dims(self.pca_components, 0)
        P_T = tf.expand_dims(tf.transpose(self.pca_components), 0)
        mu = tf.squeeze(tf.matmul(P_T, tf.expand_dims(self.means.value(), -1)), -1)
        E = tf.matmul(tf.matmul(P_T, self.standard_deviations.value()), P)
        R = tf.matmul(tf.matmul(P_T, self.correlations.value()), P)
        m = tf.einsum("btj,jc->btc", alpha, mu)
        G = tf.einsum("btj,jkl->btkl", alpha, E)
        F = tf.einsum("btj,jkl->btkl", beta, R)
        C = tf.matmul(G, tf.matmul(F, G))
        return ops.mvn_log_prob(x, m, C)

    def regularization(self) -> tf.Tensor:
        """Regularization of the means, standard deviations and correlations.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return (
            self.means.regularization()
            + self.standard_deviations.regularization()
            + self.correlations.regularization()
        )


class PoissonLayer(layers.Layer):
    """Poisson observation model with a rate for each channel and state.

    Parameters
    ----------
    n_states : int
        Number of states.
    n_channels : int
        Number of channels.
    learn_log_rates : bool
        Should the log-rates be trainable?
    initial_log_rates : np.ndarray, optional
        Initial log-rates. Shape must be (n_states, n_channels).
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        *,
        learn_log_rates: bool,
        initial_log_rates: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.log_rates = VectorsLayer(
            n_states,
            n_channels,
            learn=learn_log_rates,
            initial_value=initial_log_rates,
            name="log_rates",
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
        return self.log_rates.summary_rows()

    def log_likelihood(self, x: tf.Tensor) -> tf.Tensor:
        """Log-likelihood of each state.

        Parameters
        ----------
        x : tf.Tensor
            Counts. Shape is (batch_size, sequence_length, n_channels).

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length, n_states).
        """
        log_rates = self.log_rates.value()[tf.newaxis, tf.newaxis]
        poisson = tfp.distributions.Poisson(log_rate=log_rates, allow_nan_stats=False)
        return tf.reduce_sum(poisson.log_prob(tf.expand_dims(x, axis=2)), axis=-1)

    def regularization(self) -> tf.Tensor:
        """No regularization.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return tf.constant(0.0)


class DirichletLayer(layers.Layer):
    """Dirichlet observation model for compositional data in windows.

    The data is split into windows of :code:`window_size` samples. The
    log-likelihood of a state for a window is the mean log-density of the
    samples in the window.

    Parameters
    ----------
    n_states : int
        Number of states.
    n_channels : int
        Number of channels (categories).
    window_size : int
        Number of samples in each window.
    learn_concentration : bool
        Should the concentrations be trainable?
    initial_concentration : np.ndarray, optional
        Initial concentrations. Shape must be (n_states, n_channels).
    concentration_epsilon : float, optional
        Minimum value of the concentrations.
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        *,
        window_size: int,
        learn_concentration: bool,
        initial_concentration: Optional[np.ndarray] = None,
        concentration_epsilon: float = 1e-9,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.window_size = window_size
        self.concentration = ConcentrationLayer(
            n_states,
            n_channels,
            learn=learn_concentration,
            initial_value=initial_concentration,
            epsilon=concentration_epsilon,
            name="concentration",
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
        return self.concentration.summary_rows()

    def log_likelihood(self, x: tf.Tensor) -> tf.Tensor:
        """Log-likelihood of each state for each window: the mean of the
        log-densities of the samples in the window.

        Parameters
        ----------
        x : tf.Tensor
            Compositional data.
            Shape is (batch_size, n_windows * window_size, n_channels).

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, n_windows, n_states).
        """
        x = tf.convert_to_tensor(x)
        concentration = tf.cast(self.concentration.value(), x.dtype)
        x = tf.clip_by_value(x, tf.cast(1e-9, x.dtype), tf.cast(1, x.dtype))
        x = x / tf.reduce_sum(x, axis=-1, keepdims=True)
        # mean(log(x)) over each window is a sufficient statistic
        log_x = tf.reshape(
            tf.math.log(x), [tf.shape(x)[0], -1, self.window_size, tf.shape(x)[2]]
        )
        mean_log_x = tf.reduce_mean(log_x, axis=2)
        normalizer = tf.math.lgamma(
            tf.reduce_sum(concentration, axis=-1)
        ) - tf.reduce_sum(tf.math.lgamma(concentration), axis=-1)
        return tf.einsum("btc,kc->btk", mean_log_x, concentration - 1) + normalizer

    def regularization(self) -> tf.Tensor:
        """No regularization.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return tf.constant(0.0)
