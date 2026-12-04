"""TensorFlow functions used by the layers in :mod:`osl_dynamics.inference.layers`."""

import functools
from typing import Callable, Tuple

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from osl_dynamics.utils import devices


def add_epsilon(A: tf.Tensor, epsilon: float, diag: bool = False) -> tf.Tensor:
    """Add epsilon to the diagonal of square matrices or to every element.

    Parameters
    ----------
    A : tf.Tensor
        Batches of square matrices or vectors. Shape is (..., N, N) or (..., N).
    epsilon : float
        Small error added to the diagonal of the matrices or every element of
        the vectors.
    diag : bool, optional
        Do we want to add epsilon to the diagonal only?

    Returns
    -------
    A : tf.Tensor
        :code:`A` with epsilon added. Same shape as the input.
    """
    epsilon = tf.cast(epsilon, dtype=tf.float32)
    if diag:
        return A + epsilon * tf.eye(tf.shape(A)[-1])
    return A + epsilon


@tf.custom_gradient
def mvn_log_prob(
    x: tf.Tensor, mu: tf.Tensor, sigma: tf.Tensor
) -> Tuple[tf.Tensor, Callable]:
    r"""Multivariate normal log-likelihood with an analytic gradient.

    The log-likelihood is calculated with
    :code:`tfp.distributions.MultivariateNormalTriL`. The gradient is
    calculated from

    - :math:`\partial \log p / \partial \mu = \Sigma^{-1} (x - \mu)`
    - :math:`\partial \log p / \partial \Sigma = -\frac{1}{2} (\Sigma^{-1}
      - \Sigma^{-1} (x - \mu) (x - \mu)^T \Sigma^{-1})`

    using the Cholesky factor from the forward pass.

    Parameters
    ----------
    x : tf.Tensor
        Data. Shape is (..., n_channels).
    mu : tf.Tensor
        Means. Shape is (..., n_channels).
    sigma : tf.Tensor
        Covariances. Shape is (..., n_channels, n_channels).
        All inputs must have the same batch shape (...).

    Returns
    -------
    log_prob : tf.Tensor
        Log-likelihood. Shape is (...).
    """
    cholesky = tf.linalg.cholesky(sigma)
    mvn = tfp.distributions.MultivariateNormalTriL(
        loc=mu, scale_tril=cholesky, allow_nan_stats=False
    )
    log_prob = mvn.log_prob(x)

    def grad(dy):
        # dy.shape = (...)
        identity = tf.eye(
            tf.shape(sigma)[-1],
            batch_shape=tf.shape(sigma)[:-2],
            dtype=sigma.dtype,
        )
        sigma_inv = tf.linalg.cholesky_solve(cholesky, identity)
        s = tf.linalg.matvec(sigma_inv, x - mu)  # Sigma^-1 (x - mu)
        d_mu = dy[..., tf.newaxis] * s
        d_sigma = (
            -0.5
            * dy[..., tf.newaxis, tf.newaxis]
            * (sigma_inv - s[..., :, tf.newaxis] * s[..., tf.newaxis, :])
        )
        return -d_mu, d_mu, d_sigma

    return log_prob, grad


def mvn_log_prob_per_state(x: tf.Tensor, mu: tf.Tensor, sigma: tf.Tensor) -> tf.Tensor:
    """Multivariate normal log-likelihood for each state.

    Parameters
    ----------
    x : tf.Tensor
        Data. Shape is (None, sequence_length, n_channels).
    mu : tf.Tensor
        Means. Shape is (n_states, n_channels) or
        (None, n_states, n_channels).
    sigma : tf.Tensor
        Covariances. Shape is (n_states, n_channels, n_channels) or
        (None, n_states, n_channels, n_channels).

    Returns
    -------
    log_prob : tf.Tensor
        Log-likelihood. Shape is (None, sequence_length, n_states).
    """
    x = tf.cast(x, tf.float32)
    mu = tf.cast(mu, tf.float32)
    sigma = tf.cast(sigma, tf.float32)
    batch_size = tf.shape(x)[0]
    sequence_length = tf.shape(x)[1]
    n_channels = tf.shape(x)[2]
    n_states = tf.shape(mu)[-2]
    const = -0.5 * tf.cast(n_channels, tf.float32) * np.log(2 * np.pi)

    # log N(x | mu, sigma) with sigma = L L^T
    L = tf.linalg.cholesky(sigma)
    log_det = tf.reduce_sum(tf.math.log(tf.linalg.diag_part(L)), axis=-1)

    if mu.shape.rank == 2 and sigma.shape.rank == 3:
        # Parameters shared by all sequences
        X = tf.transpose(tf.reshape(x, [-1, n_channels]))  # (D, N*T)
        d = tf.expand_dims(X, axis=0) - tf.expand_dims(mu, axis=-1)  # (K, D, N*T)
        z = tf.linalg.triangular_solve(L, d, lower=True)
        quad = tf.reduce_sum(tf.square(z), axis=-2)  # (K, N*T)
        log_prob = const - tf.expand_dims(log_det, axis=-1) - 0.5 * quad
        log_prob = tf.reshape(
            tf.transpose(log_prob),
            [batch_size, sequence_length, n_states],
        )
    else:
        # Parameters for each sequence
        X = tf.expand_dims(tf.transpose(x, [0, 2, 1]), axis=1)  # (N, 1, D, T)
        d = X - tf.expand_dims(mu, axis=-1)  # (N, K, D, T)
        z = tf.linalg.triangular_solve(L, d, lower=True)
        quad = tf.reduce_sum(tf.square(z), axis=-2)  # (N, K, T)
        log_prob = const - tf.expand_dims(log_det, axis=-1) - 0.5 * quad
        log_prob = tf.transpose(log_prob, [0, 2, 1])

    return log_prob


def forward_backward_rescale(log_B, P, Pi_0):
    """Forward-backward recursions for a batch of sequences.

    Parameters
    ----------
    log_B : tf.Tensor
        Log-likelihood of each state, shape (batch, time, state).
    P : tf.Tensor
        Transition probability matrix.
    Pi_0 : tf.Tensor
        Initial state probabilities.

    Returns
    -------
    gamma : tf.Tensor
        Marginal posterior, shape (batch, time, state).
    xi : tf.Tensor
        Joint posterior, shape (batch, time - 1, state, state).
    """
    # Small error for improving the numerical stability
    eps = tf.experimental.numpy.finfo(log_B.dtype).eps

    # Time first: [time, batch, state]
    log_B = tf.transpose(log_B, [1, 0, 2])

    # Subtract the maximum over states for numerical stability
    log_B -= tf.reduce_max(log_B, axis=-1, keepdims=True)
    B = tf.exp(log_B)

    # Forward pass: alpha_t = (alpha_{t-1} @ P) * B_t / scale_t
    alpha_0 = Pi_0 * B[0]
    scale_0 = tf.reduce_sum(alpha_0, axis=-1, keepdims=True)
    alpha_0 /= scale_0 + eps

    def forward(carry, b):
        alpha, _ = carry
        alpha = tf.matmul(alpha, P) * b
        scale = tf.reduce_sum(alpha, axis=-1, keepdims=True)
        return alpha / (scale + eps), scale

    alpha, scale = tf.scan(forward, B[1:], initializer=(alpha_0, scale_0))
    alpha = tf.concat([alpha_0[tf.newaxis], alpha], axis=0)
    scale = tf.concat([scale_0[tf.newaxis], scale], axis=0)

    # Backward pass: beta_t = ((beta_{t+1} * B_{t+1}) @ P.T) / scale_{t+1}
    beta_T = tf.ones_like(alpha_0)

    def backward(beta, inputs):
        b, c = inputs
        return tf.matmul(beta * b, P, transpose_b=True) / (c + eps)

    beta = tf.scan(backward, (B[1:], scale[1:]), initializer=beta_T, reverse=True)
    beta = tf.concat([beta, beta_T[tf.newaxis]], axis=0)

    # Marginal probabilities
    gamma = alpha * beta
    gamma /= tf.reduce_sum(gamma, axis=-1, keepdims=True)

    # Joint probabilities
    b = beta[1:] * B[1:]
    xi = P * tf.expand_dims(alpha[:-1], axis=3) * tf.expand_dims(b, axis=2)
    xi /= tf.reduce_sum(xi, axis=(2, 3), keepdims=True)

    # Batch first: [batch, time, state], [batch, time - 1, state, state]
    gamma = tf.transpose(gamma, [1, 0, 2])
    xi = tf.transpose(xi, [1, 0, 2, 3])
    return gamma, xi


def forward_backward_log(log_B, P, Pi_0):
    """Forward-backward recursions for a batch of sequences.

    Parameters
    ----------
    log_B : tf.Tensor
        Log-likelihood of each state, shape (batch, time, state).
    P : tf.Tensor
        Transition probability matrix.
    Pi_0 : tf.Tensor
        Initial state probabilities.

    Returns
    -------
    gamma : tf.Tensor
        Marginal posterior, shape (batch, time, state).
    xi : tf.Tensor
        Joint posterior, shape (batch, time - 1, state, state).
    """
    # Small error for improving the numerical stability
    eps = tf.experimental.numpy.finfo(log_B.dtype).eps

    # Time first: [time, batch, state]
    log_B = tf.transpose(log_B, [1, 0, 2])

    # Calculate log probabilities
    log_P = tf.math.log(P + eps)
    log_Pi_0 = tf.math.log(Pi_0 + eps)

    # Forward pass
    log_alpha_0 = log_Pi_0 + log_B[0]

    def forward(log_alpha, log_b):
        return (
            tf.reduce_logsumexp(
                tf.expand_dims(log_alpha, axis=1) + tf.transpose(log_P),
                axis=-1,
            )
            + log_b
        )

    log_alpha = tf.scan(forward, log_B[1:], initializer=log_alpha_0)
    log_alpha = tf.concat([log_alpha_0[tf.newaxis], log_alpha], axis=0)

    # Backward pass
    log_beta_T = tf.zeros_like(log_alpha_0)

    def backward(log_beta, log_b):
        return tf.reduce_logsumexp(
            tf.expand_dims(log_beta + log_b, axis=1) + log_P, axis=-1
        )

    log_beta = tf.scan(backward, log_B[1:], initializer=log_beta_T, reverse=True)
    log_beta = tf.concat([log_beta, log_beta_T[tf.newaxis]], axis=0)

    # Marginal probabilities
    log_gamma = log_alpha + log_beta
    log_gamma -= tf.reduce_logsumexp(log_gamma, axis=-1, keepdims=True)

    # Joint probabilities
    log_b = log_beta[1:] + log_B[1:]
    log_xi = (
        log_P + tf.expand_dims(log_alpha[:-1], axis=3) + tf.expand_dims(log_b, axis=2)
    )
    log_xi -= tf.reduce_logsumexp(log_xi, axis=(2, 3), keepdims=True)

    # Convert from log probabilities to probabilities
    gamma = tf.exp(log_gamma)
    xi = tf.exp(log_xi)

    # Batch first: [batch, time, state], [batch, time - 1, state, state]
    gamma = tf.transpose(gamma, [1, 0, 2])
    xi = tf.transpose(xi, [1, 0, 2, 3])
    return gamma, xi


@functools.cache
def compiled(func):
    """func as a tf.function, compiled with XLA where it is supported.

    This is done on first use rather than at import because checking the
    devices initializes them, after which :code:`devices.gpu_growth` and
    :code:`devices.select_gpu` no longer work.

    Parameters
    ----------
    func : callable
        Function to compile.

    Returns
    -------
    compiled_func : callable
        The :code:`tf.function`.
    """
    return tf.function(func, jit_compile=devices.xla_supported())


def reduce_over_time(x: tf.Tensor, reduction: str) -> tf.Tensor:
    """Sum or average over time and average over sequences.

    Parameters
    ----------
    x : tf.Tensor
        Values for each time point. Shape is (batch_size, sequence_length).
    reduction : str
        :code:`'sum'` sums over time, :code:`'mean'` averages over time.

    Returns
    -------
    value : tf.Tensor
        Scalar.
    """
    if reduction == "sum":
        return tf.reduce_mean(tf.reduce_sum(x, axis=1), axis=0)
    return tf.reduce_mean(x, axis=(0, 1))


def sample_normal(mu: tf.Tensor, sigma: tf.Tensor) -> tf.Tensor:
    """Sample from normal distributions.

    Parameters
    ----------
    mu : tf.Tensor
        Means.
    sigma : tf.Tensor
        Standard deviations. Same shape as :code:`mu`.

    Returns
    -------
    sample : tf.Tensor
        Same shape as :code:`mu`.
    """
    return tfp.distributions.Normal(loc=mu, scale=sigma).sample()


def sample_gumbel_softmax(logits: tf.Tensor, temperature: tf.Tensor) -> tf.Tensor:
    """Sample from Gumbel-Softmax (relaxed one-hot categorical) distributions.

    Parameters
    ----------
    logits : tf.Tensor
        Logits. The last axis is the categories.
    temperature : tf.Tensor
        Temperature.

    Returns
    -------
    sample : tf.Tensor
        Same shape as :code:`logits`.
    """
    distribution = tfp.distributions.RelaxedOneHotCategorical(
        temperature=temperature, logits=logits
    )
    return distribution.sample()


def normal_kl_divergence(
    inference_mu: tf.Tensor,
    inference_sigma: tf.Tensor,
    model_mu: tf.Tensor,
    model_sigma: tf.Tensor,
    *,
    epsilon: float,
    reduction: str,
) -> tf.Tensor:
    """KL divergence between the posterior and prior of a sequence of normal
    distributions.

    The model network predicts one time step into the future, so the prior at
    time :code:`t` is compared with the posterior at time :code:`t + 1`.

    Parameters
    ----------
    inference_mu : tf.Tensor
        Posterior means. Shape is (batch_size, sequence_length, n_modes).
    inference_sigma : tf.Tensor
        Posterior standard deviations.
    model_mu : tf.Tensor
        Prior means. Shape is (batch_size, sequence_length, n_modes).
    model_sigma : tf.Tensor
        Prior standard deviations.
    epsilon : float
        Value added to the standard deviations.
    reduction : str
        :code:`'sum'` sums over time, :code:`'mean'` averages over time.

    Returns
    -------
    kl : tf.Tensor
        KL divergence summed over modes, reduced over time and averaged over
        sequences.
    """
    inference_sigma = add_epsilon(inference_sigma, epsilon)
    model_sigma = add_epsilon(model_sigma, epsilon)
    prior = tfp.distributions.Normal(loc=model_mu[:, :-1], scale=model_sigma[:, :-1])
    posterior = tfp.distributions.Normal(
        loc=inference_mu[:, 1:], scale=inference_sigma[:, 1:]
    )
    kl = tf.reduce_sum(tfp.distributions.kl_divergence(posterior, prior), axis=2)
    return reduce_over_time(kl, reduction)


def categorical_kl_divergence(
    inference_logits: tf.Tensor, model_logits: tf.Tensor, reduction: str
) -> tf.Tensor:
    """KL divergence between the posterior and prior of a sequence of
    categorical distributions.

    The model network predicts one time step into the future, so the prior at
    time :code:`t` is compared with the posterior at time :code:`t + 1`.

    Parameters
    ----------
    inference_logits : tf.Tensor
        Posterior logits. Shape is (batch_size, sequence_length, n_states).
    model_logits : tf.Tensor
        Prior logits. Shape is (batch_size, sequence_length, n_states).
    reduction : str
        :code:`'sum'` sums over time, :code:`'mean'` averages over time.

    Returns
    -------
    kl : tf.Tensor
        KL divergence reduced over time and averaged over sequences.
    """
    prior = tfp.distributions.Categorical(logits=model_logits[:, :-1])
    posterior = tfp.distributions.Categorical(logits=inference_logits[:, 1:])
    kl = tfp.distributions.kl_divergence(posterior, prior)
    return reduce_over_time(kl, reduction)
