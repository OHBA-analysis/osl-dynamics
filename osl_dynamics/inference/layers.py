"""Keras layers used to build the models."""

import sys
from typing import Callable, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from scipy.special import logsumexp, xlogy
from tensorflow.keras import initializers, layers

from osl_dynamics.inference import ops

tfb = tfp.bijectors


def _load(value: Union[np.ndarray, str]) -> np.ndarray:
    """Load a .npy file if a path is passed."""
    if isinstance(value, (str, bytes)):
        value = np.load(value)
    return np.asarray(value, dtype=np.float32)


class ParameterLayer(layers.Layer):
    """Learnable parameter.

    The parameter is stored as an unconstrained weight, the kernel. The value
    of the parameter is calculated from the kernel with :code:`transform`,
    which subclasses override to constrain the value (e.g. to positive
    definite matrices).

    Parameters
    ----------
    shape : tuple
        Shape of the kernel.
    initializer : callable
        Called with no arguments to draw a random kernel. Used when
        :code:`initial_value` is not passed.
    initial_value : np.ndarray or str, optional
        Initial value of the parameter. A str is a path to a :code:`.npy`
        file.
    learn : bool, optional
        Should the parameter be trainable?
    regularizer : callable, optional
        Called with the value of the parameter to calculate the
        regularization.
    """

    value_shape = None

    def __init__(
        self,
        shape: tuple,
        initializer: Callable,
        initial_value: Optional[Union[np.ndarray, str]] = None,
        learn: bool = True,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.learn = learn
        self.regularizer = regularizer
        self.initializer = initializer
        self.initial_kernel = None
        if initial_value is not None:
            self.initial_kernel = self._to_kernel(_load(initial_value))
        self.kernel = self.add_weight(
            name="kernel",
            shape=shape,
            dtype="float32",
            initializer=lambda shape, dtype=None: self._initial_kernel(),
            trainable=learn,
        )
        self.built = True

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        """Calculate the value of the parameter from the kernel."""
        return kernel

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        """Calculate the kernel from the value of the parameter."""
        return value

    def _prepare(self, value: np.ndarray) -> np.ndarray:
        """Check the shape of a value passed to set the parameter."""
        if self.value_shape is not None and value.shape != self.value_shape:
            raise ValueError(
                f"{self.name} must have shape {self.value_shape}, "
                f"got {value.shape}."
            )
        return value

    def _to_kernel(self, value: np.ndarray) -> np.ndarray:
        kernel = np.asarray(
            self.inverse_transform(self._prepare(value.astype(np.float32))),
            dtype=np.float32,
        )
        if not np.all(np.isfinite(kernel)):
            raise ValueError(
                f"Could not set {self.name}, the value contains NaNs or infs "
                "after transforming it. Covariance and correlation matrices "
                "must be positive definite and standard deviations must be "
                "positive."
            )
        return kernel

    def _initial_kernel(self) -> tf.Tensor:
        if self.initial_kernel is not None:
            return self.initial_kernel
        return self.initializer()

    def value(self) -> tf.Tensor:
        """Value of the parameter."""
        return self.transform(self.kernel)

    def assign(self, value: np.ndarray, update_initializer: bool = True) -> None:
        """Set the value of the parameter.

        Parameters
        ----------
        value : np.ndarray
            Value of the parameter.
        update_initializer : bool, optional
            Should :code:`reset` set the parameter to this value?
        """
        kernel = self._to_kernel(np.asarray(value))
        self.kernel.assign(kernel)
        if update_initializer:
            self.initial_kernel = kernel

    def reset(self) -> None:
        """Set the kernel to its initial value or a new random value."""
        self.kernel.assign(self._initial_kernel())

    def regularization(self) -> tf.Tensor:
        """Regularization of the parameter."""
        if self.regularizer is None:
            return tf.constant(0.0)
        return self.regularizer(self.value())


class VectorsLayer(ParameterLayer):
    """Vectors (e.g. state means).

    Parameters
    ----------
    n : int
        Number of vectors.
    m : int
        Number of elements in each vector.
    learn : bool
        Should the vectors be trainable?
    initial_value : np.ndarray or str, optional
        Initial value. Shape must be (n, m). Defaults to random values
        if :code:`learn=True` and zeros otherwise.
    regularizer : callable, optional
        Regularizer.
    """

    def __init__(
        self,
        n: int,
        m: int,
        learn: bool,
        initial_value: Optional[Union[np.ndarray, str]] = None,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n, m)

        def initializer():
            if learn:
                return initializers.TruncatedNormal(mean=0, stddev=0.02)((n, m))
            return tf.zeros((n, m))

        super().__init__(
            (n, m), initializer, initial_value, learn, regularizer, **kwargs
        )


class CovarianceMatricesLayer(ParameterLayer):
    """Covariance matrices.

    The kernel is the flattened Cholesky factors of the matrices.

    Parameters
    ----------
    n : int
        Number of matrices.
    m : int
        Number of rows/columns.
    learn : bool
        Should the matrices be trainable?
    initial_value : np.ndarray or str, optional
        Initial value. Shape must be (n, m, m). Defaults to random matrices
        close to the identity if :code:`learn=True` and the identity
        otherwise.
    epsilon : float, optional
        Value added to the diagonal of the matrices.
    regularizer : callable, optional
        Regularizer.
    """

    def __init__(
        self,
        n: int,
        m: int,
        learn: bool,
        initial_value: Optional[Union[np.ndarray, str]] = None,
        epsilon: float = 0.0,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n, m, m)
        self.epsilon = epsilon
        self.bijector = tfb.Chain([tfb.CholeskyOuterProduct(), tfb.FillScaleTriL()])

        def initializer():
            if learn:
                diagonals = initializers.TruncatedNormal(mean=1, stddev=0.1)((n, m))
            else:
                diagonals = tf.ones((n, m))
            return self.bijector.inverse(tf.linalg.diag(diagonals))

        super().__init__(
            (n, m * (m + 1) // 2),
            initializer,
            initial_value,
            learn,
            regularizer,
            **kwargs,
        )

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        return ops.add_epsilon(self.bijector(kernel), self.epsilon, diag=True)

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        return self.bijector.inverse(value)


class CorrelationMatricesLayer(ParameterLayer):
    """Correlation matrices.

    The kernel is the flattened Cholesky factors of the matrices.

    Parameters
    ----------
    n : int
        Number of matrices.
    m : int
        Number of rows/columns.
    learn : bool
        Should the matrices be trainable?
    initial_value : np.ndarray or str, optional
        Initial value. Shape must be (n, m, m). Defaults to random matrices
        close to the identity if :code:`learn=True` and the identity
        otherwise.
    epsilon : float, optional
        Value added to the diagonal of the matrices.
    regularizer : callable, optional
        Regularizer.
    """

    def __init__(
        self,
        n: int,
        m: int,
        learn: bool,
        initial_value: Optional[Union[np.ndarray, str]] = None,
        epsilon: float = 0.0,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n, m, m)
        self.epsilon = epsilon
        self.bijector = tfb.Chain(
            [tfb.CholeskyOuterProduct(), tfb.CorrelationCholesky()]
        )

        def initializer():
            identity = np.broadcast_to(np.eye(m, dtype=np.float32), (n, m, m))
            kernel = self.bijector.inverse(identity)
            if learn:
                kernel += initializers.TruncatedNormal(mean=0, stddev=0.1)(
                    kernel.shape
                )
            return kernel

        super().__init__(
            (n, m * (m - 1) // 2),
            initializer,
            initial_value,
            learn,
            regularizer,
            **kwargs,
        )

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        return ops.add_epsilon(self.bijector(kernel), self.epsilon, diag=True)

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        return self.bijector.inverse(value)


class DiagonalMatricesLayer(ParameterLayer):
    """Diagonal matrices with a positive diagonal.

    The kernel is the softplus inverse of the diagonal.

    Parameters
    ----------
    n : int
        Number of matrices.
    m : int
        Number of rows/columns.
    learn : bool
        Should the matrices be trainable?
    initial_value : np.ndarray or str, optional
        Initial value. Shape must be (n, m, m) or (n, m) for the diagonals.
        Defaults to random values close to one if :code:`learn=True` and ones
        otherwise.
    epsilon : float, optional
        Value added to the diagonal.
    regularizer : callable, optional
        Regularizer. Called with the diagonals.
    """

    def __init__(
        self,
        n: int,
        m: int,
        learn: bool,
        initial_value: Optional[Union[np.ndarray, str]] = None,
        epsilon: float = 0.0,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n, m)
        self.epsilon = epsilon
        self.bijector = tfb.Softplus()

        def initializer():
            if learn:
                diagonals = initializers.TruncatedNormal(mean=1, stddev=0.05)((n, m))
            else:
                diagonals = tf.ones((n, m))
            return self.bijector.inverse(diagonals)

        super().__init__(
            (n, m), initializer, initial_value, learn, regularizer, **kwargs
        )

    def _prepare(self, value: np.ndarray) -> np.ndarray:
        if value.ndim == 3:
            value = np.diagonal(value, axis1=1, axis2=2)
        return super()._prepare(value)

    def diagonals(self) -> tf.Tensor:
        """Diagonals of the matrices. Shape is (n, m)."""
        return ops.add_epsilon(self.bijector(self.kernel), self.epsilon)

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        return tf.linalg.diag(ops.add_epsilon(self.bijector(kernel), self.epsilon))

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        return self.bijector.inverse(value)

    def regularization(self) -> tf.Tensor:
        if self.regularizer is None:
            return tf.constant(0.0)
        return self.regularizer(self.diagonals())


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
    initial_means : np.ndarray or str, optional
        Initial means. Shape must be (n_states, n_channels).
    initial_covariances : np.ndarray or str, optional
        Initial covariances. Shape must be (n_states, n_channels, n_channels).
    covariances_epsilon : float, optional
        Value added to the diagonal of the covariances.
    diagonal_covariances : bool, optional
        Should the covariances be diagonal?
    means_regularizer : callable, optional
        Regularizer for the means.
    covariances_regularizer : callable, optional
        Regularizer for the covariances.
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        learn_means: bool,
        learn_covariances: bool,
        initial_means: Optional[Union[np.ndarray, str]] = None,
        initial_covariances: Optional[Union[np.ndarray, str]] = None,
        covariances_epsilon: float = 0.0,
        diagonal_covariances: bool = False,
        means_regularizer: Optional[Callable] = None,
        covariances_regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.means = VectorsLayer(
            n_states,
            n_channels,
            learn_means,
            initial_means,
            means_regularizer,
            name="means",
        )
        covariances_type = (
            DiagonalMatricesLayer if diagonal_covariances else CovarianceMatricesLayer
        )
        self.covariances = covariances_type(
            n_states,
            n_channels,
            learn_covariances,
            initial_covariances,
            covariances_epsilon,
            covariances_regularizer,
            name="covariances",
        )
        self.built = True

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
        """Regularization of the means and covariances."""
        return self.means.regularization() + self.covariances.regularization()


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
    initial_log_rates : np.ndarray or str, optional
        Initial log-rates. Shape must be (n_states, n_channels).
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        learn_log_rates: bool,
        initial_log_rates: Optional[Union[np.ndarray, str]] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.log_rates = VectorsLayer(
            n_states, n_channels, learn_log_rates, initial_log_rates, name="log_rates"
        )
        self.built = True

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
        """No regularization."""
        return tf.constant(0.0)


class ConcentrationLayer(ParameterLayer):
    """Positive concentrations of Dirichlet distributions.

    The value is :code:`softplus(kernel) + epsilon`.

    Parameters
    ----------
    n : int
        Number of distributions.
    m : int
        Number of categories.
    learn : bool
        Should the concentrations be trainable?
    initial_value : np.ndarray or str, optional
        Initial value. Shape must be (n, m) and all values must be greater
        than epsilon.
    epsilon : float, optional
        Value added after the softplus.
    """

    def __init__(
        self,
        n: int,
        m: int,
        learn: bool,
        initial_value: Optional[Union[np.ndarray, str]] = None,
        epsilon: float = 1e-9,
        **kwargs,
    ) -> None:
        self.value_shape = (n, m)
        self.epsilon = epsilon
        self.bijector = tfb.Softplus()

        def initializer():
            if learn:
                return initializers.TruncatedNormal(mean=0, stddev=1)((n, m))
            return tf.zeros((n, m))

        super().__init__((n, m), initializer, initial_value, learn, **kwargs)

    def _prepare(self, value: np.ndarray) -> np.ndarray:
        value = super()._prepare(value)
        if not np.isfinite(value).all() or np.any(value <= self.epsilon):
            raise ValueError("Concentrations must be finite and exceed epsilon.")
        return value

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        return self.bijector(kernel) + self.epsilon

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        return self.bijector.inverse(value - self.epsilon)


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
    initial_concentration : np.ndarray or str, optional
        Initial concentrations. Shape must be (n_states, n_channels).
    concentration_epsilon : float, optional
        Minimum value of the concentrations.
    """

    def __init__(
        self,
        n_states: int,
        n_channels: int,
        window_size: int,
        learn_concentration: bool,
        initial_concentration: Optional[Union[np.ndarray, str]] = None,
        concentration_epsilon: float = 1e-9,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.window_size = window_size
        self.concentration = ConcentrationLayer(
            n_states,
            n_channels,
            learn_concentration,
            initial_concentration,
            concentration_epsilon,
            name="concentration",
        )
        self.built = True

    def log_likelihood(self, x: tf.Tensor) -> tf.Tensor:
        """Log-likelihood of each state for each window.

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
        """No regularization."""
        return tf.constant(0.0)


class MarkovChainLayer(layers.Layer):
    """Hidden Markov chain.

    Holds the transition probability matrix and initial state probabilities,
    and infers the posterior distribution of the states with the Baum-Welch
    algorithm. The probabilities are updated with an exponential moving
    average of their posterior estimates (:code:`update`) rather than with
    gradients.

    Parameters
    ----------
    n_states : int
        Number of states.
    initial_trans_prob : np.ndarray or str, optional
        Initial transition probability matrix. Defaults to the normalized
        prior if :code:`trans_prob_prior` is passed, otherwise to 0.9 on the
        diagonal with the rest spread evenly.
    trans_prob_prior : np.ndarray or str, optional
        Dirichlet prior for each row of the transition probability matrix.
    initial_state_probs : np.ndarray or str, optional
        Initial state probabilities. Defaults to uniform.
    learn_trans_prob : bool, optional
        Should the transition probability matrix be updated?
    learn_initial_state_probs : bool, optional
        Should the initial state probabilities be updated?
    implementation : str, optional
        Implementation of the forward-backward algorithm. Either
        :code:`'log'` or :code:`'rescale'`.
    """

    def __init__(
        self,
        n_states: int,
        initial_trans_prob: Optional[Union[np.ndarray, str]] = None,
        trans_prob_prior: Optional[Union[np.ndarray, str]] = None,
        initial_state_probs: Optional[Union[np.ndarray, str]] = None,
        learn_trans_prob: bool = True,
        learn_initial_state_probs: bool = True,
        implementation: str = "log",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if implementation not in ["rescale", "log"]:
            raise ValueError("implementation should be 'rescale' or 'log'.")
        self.n_states = n_states
        self.implementation = implementation
        self.learn_trans_prob = learn_trans_prob
        self.learn_initial_state_probs = learn_initial_state_probs

        if initial_state_probs is None:
            initial_state_probs = np.ones(n_states) / n_states
        initial_state_probs = _load(initial_state_probs)
        if initial_state_probs.shape != (n_states,):
            raise ValueError(f"initial_state_probs shape must be ({n_states},).")

        if trans_prob_prior is None:
            prior = np.zeros((n_states, n_states))
        else:
            prior = np.asarray(_load(trans_prob_prior), dtype=np.float64)
            if prior.shape != (n_states, n_states):
                raise ValueError(f"trans_prob_prior must be ({n_states}, {n_states}).")
            if np.any(prior < 0):
                raise ValueError(
                    "All Dirichlet prior parameters must be greater than or "
                    "equal to zero."
                )
        self.trans_prob_prior = tf.constant(prior, dtype=tf.float64)

        if initial_trans_prob is None:
            if trans_prob_prior is not None:
                initial_trans_prob = prior / prior.sum(axis=1, keepdims=True)
            elif n_states == 1:
                initial_trans_prob = np.ones((1, 1))
            else:
                initial_trans_prob = np.ones((n_states, n_states)) * 0.1 / (n_states - 1)
                np.fill_diagonal(initial_trans_prob, 0.9)
        initial_trans_prob = _load(initial_trans_prob)
        if initial_trans_prob.shape != (n_states, n_states):
            raise ValueError(
                f"initial_trans_prob shape must be ({n_states}, {n_states})."
            )

        self.initial_values = {
            "trans_prob": initial_trans_prob,
            "initial_state_probs": initial_state_probs,
        }
        self.trans_prob = self.add_weight(
            name="trans_prob",
            shape=(n_states, n_states),
            dtype="float32",
            initializer=lambda shape, dtype=None: initial_trans_prob,
            trainable=False,
            aggregation="only_first_replica",
        )
        self.initial_state_probs = self.add_weight(
            name="initial_state_probs",
            shape=(n_states,),
            dtype="float32",
            initializer=lambda shape, dtype=None: initial_state_probs,
            trainable=False,
            aggregation="only_first_replica",
        )
        self.built = True

    def reset(self) -> None:
        """Set the probabilities to their initial values."""
        self.trans_prob.assign(self.initial_values["trans_prob"])
        self.initial_state_probs.assign(self.initial_values["initial_state_probs"])

    def set_trans_prob(
        self, trans_prob: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the transition probability matrix.

        Parameters
        ----------
        trans_prob : np.ndarray
            Transition probability matrix. Shape must be (n_states, n_states).
            Rows must sum to one.
        update_initializer : bool, optional
            Should :code:`reset` set the matrix to this value?
        """
        if not isinstance(trans_prob, np.ndarray) or trans_prob.ndim != 2:
            raise ValueError("trans_prob must be a 2D numpy array.")
        if not all(np.isclose(np.sum(trans_prob, axis=1), 1)):
            raise ValueError("rows of trans_prob must sum to one.")
        trans_prob = trans_prob.astype(np.float32)
        self.trans_prob.assign(trans_prob)
        if update_initializer:
            self.initial_values["trans_prob"] = trans_prob

    def posterior(self, log_likelihood: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Posterior distribution of the states given the data.

        No gradient is passed back through the posterior.

        Parameters
        ----------
        log_likelihood : tf.Tensor
            Log-likelihood of each state.
            Shape is (batch_size, sequence_length, n_states).

        Returns
        -------
        gamma : tf.Tensor
            Marginal posterior, :math:`q(s_t)`, in float64.
            Shape is (batch_size, sequence_length, n_states).
        xi : tf.Tensor
            Joint posterior, :math:`q(s_t, s_{t+1})`, in float64.
            Shape is (batch_size, sequence_length - 1, n_states, n_states).
        """
        log_B = tf.cast(tf.stop_gradient(log_likelihood), tf.float64)
        batch_size = tf.shape(log_B)[0]
        sequence_length = tf.shape(log_B)[1]
        K = self.n_states

        if K == 1:
            gamma = tf.ones((batch_size, sequence_length, 1), dtype=tf.float64)
            xi = tf.ones((batch_size, sequence_length - 1, 1, 1), dtype=tf.float64)
            return gamma, xi

        P = tf.cast(self.trans_prob, tf.float64)
        Pi_0 = tf.cast(self.initial_state_probs, tf.float64)

        if log_B.shape[1] == 1:
            log_gamma = tf.math.log(Pi_0) + log_B
            gamma = tf.exp(
                log_gamma - tf.reduce_logsumexp(log_gamma, axis=-1, keepdims=True)
            )
            xi = tf.zeros([batch_size, 0, K, K], dtype=tf.float64)
            return gamma, xi

        if self.implementation == "rescale":
            return ops.compiled(ops.forward_backward_rescale)(log_B, P, Pi_0)
        return ops.compiled(ops.forward_backward_log)(log_B, P, Pi_0)

    def update(
        self, gamma: tf.Tensor, xi: tf.Tensor, decay: tf.Tensor, apply: tf.Tensor
    ) -> None:
        """Update the probabilities with an exponential moving average.

        :code:`new = (1 - decay) * old + decay * estimate`, where the estimate
        is the posterior mean of the probabilities given :code:`gamma` and
        :code:`xi`, pooled over all replicas.

        Parameters
        ----------
        gamma : tf.Tensor
            Marginal posterior. Shape is (batch_size, sequence_length, n_states).
        xi : tf.Tensor
            Joint posterior.
            Shape is (batch_size, sequence_length - 1, n_states, n_states).
        decay : tf.Tensor
            Decay of the exponential moving average.
        apply : tf.Tensor
            Boolean. The probabilities are only changed if this is True.
        """
        if self.n_states == 1:
            return
        replica_context = tf.distribute.get_replica_context()
        sum_ = tf.distribute.ReduceOp.SUM

        def ema(variable, estimate):
            new = (1.0 - decay) * variable + decay * tf.cast(estimate, tf.float32)
            variable.assign(tf.where(apply, new, variable))

        if self.learn_trans_prob:
            n = tf.cast(tf.shape(xi)[0] * tf.shape(xi)[1], tf.float64)
            sum_xi = tf.reduce_sum(xi, axis=(0, 1))
            sum_gamma = tf.reduce_sum(gamma[:, :-1], axis=(0, 1))
            sum_xi, sum_gamma, n = replica_context.all_reduce(
                sum_, [sum_xi, sum_gamma, n]
            )
            numerator = sum_xi / n + self.trans_prob_prior
            denominator = tf.expand_dims(sum_gamma / n, axis=-1) + tf.reduce_sum(
                self.trans_prob_prior, axis=-1, keepdims=True
            )
            ema(self.trans_prob, numerator / denominator)

        if self.learn_initial_state_probs:
            n = tf.cast(tf.shape(gamma)[0], tf.float64)
            sum_gamma_0 = tf.reduce_sum(gamma[:, 0], axis=0)
            sum_gamma_0, n = replica_context.all_reduce(sum_, [sum_gamma_0, n])
            ema(self.initial_state_probs, sum_gamma_0 / n)

    def entropy(self, gamma: np.ndarray, xi: np.ndarray) -> float:
        r"""Entropy of the posterior, averaged over sequences.

        .. math::
            \sum_{t=1}^{T-1} \int q(s_t, s_{t+1}) \log q(s_t, s_{t+1})
            ds_t ds_{t+1} - \sum_{t=2}^{T-1} \int q(s_t) \log q(s_t) ds_t

        Parameters
        ----------
        gamma : np.ndarray
            Marginal posterior. Shape is (batch_size, sequence_length, n_states).
        xi : np.ndarray
            Joint posterior.
            Shape is (batch_size, sequence_length - 1, n_states, n_states).

        Returns
        -------
        entropy : float
        """
        first_term = np.sum(xlogy(xi, xi), axis=(1, 2, 3))
        second_term = np.sum(xlogy(gamma, gamma)[:, 1:-1, :], axis=(1, 2))
        return np.mean(first_term - second_term)

    def expected_log_prior(self, gamma: np.ndarray, xi: np.ndarray) -> float:
        r"""Expected log-prior of the states under the posterior, averaged over
        sequences.

        .. math::
            \int q(s_1) \log p(s_1) ds_1 + \sum_{t=1}^{T-1} \int q(s_t, s_{t+1})
            \log p(s_{t+1} | s_t) ds_t ds_{t+1}

        Parameters
        ----------
        gamma : np.ndarray
            Marginal posterior. Shape is (batch_size, sequence_length, n_states).
        xi : np.ndarray
            Joint posterior.
            Shape is (batch_size, sequence_length - 1, n_states, n_states).

        Returns
        -------
        expected_log_prior : float
        """
        initial_state_probs = self.initial_state_probs.numpy()
        trans_prob = self.trans_prob.numpy()
        first_term = np.sum(xlogy(gamma[:, 0, :], initial_state_probs[None, ...]), axis=1)
        remaining_terms = np.sum(
            xlogy(xi, trans_prob[None, None, ...]), axis=(1, 2, 3)
        )
        return np.mean(first_term + remaining_terms)

    def log_evidence(self, log_likelihood: np.ndarray) -> np.ndarray:
        """Log-evidence, :math:`\\log p(x_{1:T})`, of each sequence.

        Calculated with the forward algorithm.

        Parameters
        ----------
        log_likelihood : np.ndarray
            Log-likelihood of each state.
            Shape is (batch_size, sequence_length, n_states).

        Returns
        -------
        log_evidence : np.ndarray
            Shape is (batch_size,).
        """
        log_likelihood = np.asarray(log_likelihood, dtype=np.float64)
        eps = sys.float_info.epsilon
        log_initial = np.log(self.initial_state_probs.numpy().astype(np.float64) + eps)
        with np.errstate(divide="ignore"):
            log_trans = np.log(self.trans_prob.numpy().astype(np.float64))
        log_alpha = log_initial[None, :] + log_likelihood[:, 0]
        for t in range(1, log_likelihood.shape[1]):
            log_alpha = log_likelihood[:, t] + logsumexp(
                log_alpha[:, :, None] + log_trans[None], axis=1
            )
        return logsumexp(log_alpha, axis=-1)

    def viterbi(self, log_likelihood: np.ndarray) -> np.ndarray:
        """Most likely state sequence with the Viterbi algorithm.

        Parameters
        ----------
        log_likelihood : np.ndarray
            Log-likelihood of each state.
            Shape is (batch_size, sequence_length, n_states).

        Returns
        -------
        path : np.ndarray
            State at each time point. Shape is (batch_size, sequence_length).
        """
        eps = sys.float_info.epsilon
        log_Pi_0 = np.log(self.initial_state_probs.numpy() + eps)
        log_P = np.log(self.trans_prob.numpy() + eps)
        batch_size, sequence_length, n_states = log_likelihood.shape

        log_prob = np.empty([batch_size, sequence_length, n_states], dtype=float)
        prev = np.empty([batch_size, sequence_length, n_states], dtype=int)
        log_prob[:, 0] = log_Pi_0[np.newaxis, :] + log_likelihood[:, 0]
        for t in range(1, sequence_length):
            p = (
                log_prob[:, t - 1][..., np.newaxis]
                + log_P[np.newaxis, ...]
                + log_likelihood[:, t][:, np.newaxis, :]
            )
            log_prob[:, t] = np.max(p, axis=-2)
            prev[:, t] = np.argmax(p, axis=-2)

        path = np.empty([batch_size, sequence_length], dtype=int)
        path[:, -1] = np.argmax(log_prob[:, -1], axis=-1)
        for t in range(sequence_length - 2, -1, -1):
            path[:, t] = prev[np.arange(batch_size), t + 1, path[:, t + 1]]
        return path
