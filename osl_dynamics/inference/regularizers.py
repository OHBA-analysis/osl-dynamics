"""Regularizers on observation model parameters.

Each regularizer is called with the parameter value (e.g. the covariance
matrices) and returns the negative log-prior multiplied by a strength.
"""

import numpy as np
import tensorflow as tf


def _check_positive_definite(matrix: np.ndarray, name: str) -> None:
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2D array.")
    if not np.allclose(matrix, matrix.T):
        raise ValueError(f"{name} must be symmetric.")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        raise ValueError(
            f"Cholesky decomposition of {name} failed. "
            f"{name} must be positive definite."
        )


class InverseWishart:
    """Inverse Wishart prior on covariance matrices.

    Parameters
    ----------
    nu : float
        Degrees of freedom. Must be greater than (n_channels - 1).
    psi : np.ndarray
        Scale matrix. Must be symmetric positive definite.
        Shape must be (n_channels, n_channels).
    strength : float
        The regularization is multiplied by the strength.
    """

    def __init__(self, nu: float, psi: np.ndarray, strength: float) -> None:
        psi = np.asarray(psi, dtype=np.float32)
        _check_positive_definite(psi, "psi")
        self.n_channels = psi.shape[-1]
        if not nu > self.n_channels - 1:
            raise ValueError("nu must be greater than (n_channels - 1).")
        self.nu = nu
        self.psi = psi
        self.strength = strength

    def __call__(self, covariances: tf.Tensor) -> tf.Tensor:
        log_det_cov = tf.linalg.logdet(covariances)
        inv_cov = tf.linalg.inv(covariances)
        reg = tf.reduce_sum(
            ((self.nu + self.n_channels + 1) / 2) * log_det_cov
            + (1 / 2) * tf.linalg.trace(tf.matmul(tf.expand_dims(self.psi, 0), inv_cov))
        )
        return self.strength * reg


class MultivariateNormal:
    """Multivariate normal prior on vectors.

    Parameters
    ----------
    mu : np.ndarray
        Mean of the prior. Shape must be (n_channels,).
    sigma : np.ndarray
        Covariance of the prior. Shape must be (n_channels, n_channels).
    strength : float
        The regularization is multiplied by the strength.
    """

    def __init__(self, mu: np.ndarray, sigma: np.ndarray, strength: float) -> None:
        mu = np.asarray(mu, dtype=np.float32)
        sigma = np.asarray(sigma, dtype=np.float32)
        if mu.ndim != 1:
            raise ValueError("mu must be a 1D array.")
        _check_positive_definite(sigma, "sigma")
        self.mu = mu
        self.inv_sigma = tf.linalg.inv(sigma)
        self.strength = strength

    def __call__(self, vectors: tf.Tensor) -> tf.Tensor:
        vectors = vectors - tf.expand_dims(self.mu, 0)
        reg = (1 / 2) * tf.reduce_sum(
            tf.matmul(
                tf.expand_dims(vectors, -2),
                tf.matmul(
                    tf.expand_dims(self.inv_sigma, 0),
                    tf.expand_dims(vectors, -1),
                ),
            )
        )
        return self.strength * reg


class MarginalInverseWishart:
    """Prior on correlation matrices from an inverse Wishart distribution.

    The scale matrix of the inverse Wishart distribution is assumed to be
    diagonal, so the marginal distribution of the correlation matrix does not
    depend on it.

    Parameters
    ----------
    nu : float
        Degrees of freedom. Must be greater than (n_channels - 1).
    n_channels : int
        Number of channels.
    strength : float
        The regularization is multiplied by the strength.
    """

    def __init__(self, nu: float, n_channels: int, strength: float) -> None:
        if not nu > n_channels - 1:
            raise ValueError("nu must be greater than (n_channels - 1).")
        self.nu = nu
        self.n_channels = n_channels
        self.strength = strength

    def __call__(self, correlations: tf.Tensor) -> tf.Tensor:
        log_det_corr = tf.linalg.logdet(correlations)
        inv_corr = tf.linalg.inv(correlations)
        reg = tf.reduce_sum(
            ((self.nu + self.n_channels + 1) / 2) * log_det_corr
        ) + tf.reduce_sum((self.nu / 2) * tf.math.log(tf.linalg.diag_part(inv_corr)))
        return self.strength * reg


class LogNormal:
    """Log-normal prior on positive values.

    Parameters
    ----------
    mu : np.ndarray
        Mu parameters of the log-normal distribution. Shape is (n_channels,).
    sigma : np.ndarray
        Sigma parameters of the log-normal distribution. Shape is
        (n_channels,). All entries must be positive.
    strength : float
        The regularization is multiplied by the strength.
    """

    def __init__(self, mu: np.ndarray, sigma: np.ndarray, strength: float) -> None:
        mu = np.asarray(mu, dtype=np.float32)
        sigma = np.asarray(sigma, dtype=np.float32)
        if mu.ndim != 1:
            raise ValueError("mu must be a 1D array.")
        if sigma.ndim != 1:
            raise ValueError("sigma must be a 1D array.")
        if mu.shape[0] != sigma.shape[0]:
            raise ValueError("mu and sigma must have the same length.")
        if not np.all(sigma > 0):
            raise ValueError("Entries of sigma must be positive.")
        self.mu = mu
        self.sigma = sigma
        self.strength = strength

    def __call__(self, values: tf.Tensor) -> tf.Tensor:
        log_values = tf.math.log(values)
        reg = tf.reduce_sum(
            log_values
            + tf.multiply(
                tf.math.square(log_values - tf.expand_dims(self.mu, 0)),
                1 / (2 * tf.math.square(tf.expand_dims(self.sigma, 0))),
            )
        )
        return self.strength * reg
