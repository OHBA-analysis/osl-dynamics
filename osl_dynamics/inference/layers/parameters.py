"""Layers that hold the learnable parameters of the models (vectors,
covariance, correlation and diagonal matrices, concentrations)."""

from typing import Callable, List, Optional

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow.keras import initializers, layers

from osl_dynamics.inference import ops

tfb = tfp.bijectors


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
    initializer : callable, optional
        Called with no arguments to draw a random kernel. Used when
        :code:`initial_value` is not passed.
    initial_value : np.ndarray, optional
        Initial value of the parameter.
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
        initializer: Optional[Callable] = None,
        *,
        initial_value: Optional[np.ndarray] = None,
        learn: bool = True,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.regularizer = regularizer
        self.initializer = initializer
        self.initial_kernel = None
        if initial_value is not None:
            self.initial_kernel = self._to_kernel(
                np.asarray(initial_value, dtype=np.float32)
            )
        elif initializer is None:
            raise ValueError("initializer or initial_value must be passed.")
        self.kernel = self.add_weight(
            name="kernel",
            shape=shape,
            dtype="float32",
            initializer=lambda shape, dtype=None: self._starting_kernel(),
            trainable=learn,
        )
        self.built = True

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        """Calculate the value of the parameter from the kernel.

        Parameters
        ----------
        kernel : tf.Tensor
            Trainable tensor of the layer.

        Returns
        -------
        value : tf.Tensor
            Value of the parameter.
        """
        return kernel

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        """Calculate the kernel from the value of the parameter.

        Parameters
        ----------
        value : np.ndarray
            Value of the parameter.

        Returns
        -------
        kernel : np.ndarray
            Kernel that gives the value.
        """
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

    def _starting_kernel(self) -> tf.Tensor:
        if self.initial_kernel is not None:
            return self.initial_kernel
        return self.initializer()

    def value(self) -> tf.Tensor:
        """Value of the parameter.

        Returns
        -------
        value : tf.Tensor
            Transform of the kernel.
        """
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
        self.kernel.assign(self._starting_kernel())

    def regularization(self) -> tf.Tensor:
        """Regularization of the parameter.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        if self.regularizer is None:
            return tf.constant(0.0)
        return self.regularizer(self.value())

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        learn = self.kernel.trainable
        shape = tuple(self.value().shape)
        return [
            (
                self.name.replace("_", " ").capitalize(),
                str(shape) if shape else "scalar",
                "gradient descent" if learn else "fixed",
                int(np.prod(self.kernel.shape)) if learn else 0,
            )
        ]


class VectorsLayer(ParameterLayer):
    """Vectors (e.g. state means).

    Parameters
    ----------
    n_vectors : int
        Number of vectors.
    n_elements : int
        Number of elements in each vector.
    learn : bool
        Should the vectors be trainable?
    initial_value : np.ndarray, optional
        Initial value. Shape must be (n_vectors, n_elements). Defaults to random values
        if :code:`learn=True` and zeros otherwise.
    regularizer : callable, optional
        Regularizer.
    """

    def __init__(
        self,
        n_vectors: int,
        n_elements: int,
        *,
        learn: bool,
        initial_value: Optional[np.ndarray] = None,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n_vectors, n_elements)

        def initializer():
            if learn:
                return initializers.TruncatedNormal(mean=0, stddev=0.02)(
                    (n_vectors, n_elements)
                )
            return tf.zeros((n_vectors, n_elements))

        super().__init__(
            (n_vectors, n_elements),
            initializer,
            initial_value=initial_value,
            learn=learn,
            regularizer=regularizer,
            **kwargs,
        )


class CovarianceMatricesLayer(ParameterLayer):
    """Covariance matrices.

    The kernel is the flattened Cholesky factors of the matrices.

    Parameters
    ----------
    n_matrices : int
        Number of matrices.
    n_rows : int
        Number of rows/columns.
    learn : bool
        Should the matrices be trainable?
    initial_value : np.ndarray, optional
        Initial value. Shape must be (n_matrices, n_rows, n_rows). Defaults to
        random matrices close to the identity if :code:`learn=True` and the
        identity otherwise.
    epsilon : float, optional
        Value added to the diagonal of the matrices.
    regularizer : callable, optional
        Regularizer.
    """

    def __init__(
        self,
        n_matrices: int,
        n_rows: int,
        *,
        learn: bool,
        initial_value: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n_matrices, n_rows, n_rows)
        self.epsilon = epsilon
        self.bijector = tfb.Chain([tfb.CholeskyOuterProduct(), tfb.FillScaleTriL()])

        def initializer():
            if learn:
                diagonals = initializers.TruncatedNormal(mean=1, stddev=0.1)(
                    (n_matrices, n_rows)
                )
            else:
                diagonals = tf.ones((n_matrices, n_rows))
            return self.bijector.inverse(tf.linalg.diag(diagonals))

        super().__init__(
            (n_matrices, n_rows * (n_rows + 1) // 2),
            initializer,
            initial_value=initial_value,
            learn=learn,
            regularizer=regularizer,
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
    n_matrices : int
        Number of matrices.
    n_rows : int
        Number of rows/columns.
    learn : bool
        Should the matrices be trainable?
    initial_value : np.ndarray, optional
        Initial value. Shape must be (n_matrices, n_rows, n_rows). Defaults to
        random matrices close to the identity if :code:`learn=True` and the
        identity otherwise.
    epsilon : float, optional
        Value added to the diagonal of the matrices.
    regularizer : callable, optional
        Regularizer.
    """

    def __init__(
        self,
        n_matrices: int,
        n_rows: int,
        *,
        learn: bool,
        initial_value: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n_matrices, n_rows, n_rows)
        self.epsilon = epsilon
        self.bijector = tfb.Chain(
            [tfb.CholeskyOuterProduct(), tfb.CorrelationCholesky()]
        )

        def initializer():
            identity = np.broadcast_to(
                np.eye(n_rows, dtype=np.float32), (n_matrices, n_rows, n_rows)
            )
            kernel = self.bijector.inverse(identity)
            if learn:
                kernel += initializers.TruncatedNormal(mean=0, stddev=0.1)(kernel.shape)
            return kernel

        super().__init__(
            (n_matrices, n_rows * (n_rows - 1) // 2),
            initializer,
            initial_value=initial_value,
            learn=learn,
            regularizer=regularizer,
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
    n_matrices : int
        Number of matrices.
    n_rows : int
        Number of rows/columns.
    learn : bool
        Should the matrices be trainable?
    initial_value : np.ndarray, optional
        Initial value. Shape must be (n_matrices, n_rows, n_rows) or
        (n_matrices, n_rows) for the diagonals. Defaults to random values
        close to one if :code:`learn=True` and ones otherwise.
    epsilon : float, optional
        Value added to the diagonal.
    regularizer : callable, optional
        Regularizer. Called with the diagonals.
    """

    def __init__(
        self,
        n_matrices: int,
        n_rows: int,
        *,
        learn: bool,
        initial_value: Optional[np.ndarray] = None,
        epsilon: float = 0.0,
        regularizer: Optional[Callable] = None,
        **kwargs,
    ) -> None:
        self.value_shape = (n_matrices, n_rows)
        self.epsilon = epsilon
        self.bijector = tfb.Softplus()

        def initializer():
            if learn:
                diagonals = initializers.TruncatedNormal(mean=1, stddev=0.05)(
                    (n_matrices, n_rows)
                )
            else:
                diagonals = tf.ones((n_matrices, n_rows))
            return self.bijector.inverse(diagonals)

        super().__init__(
            (n_matrices, n_rows),
            initializer,
            initial_value=initial_value,
            learn=learn,
            regularizer=regularizer,
            **kwargs,
        )

    def _prepare(self, value: np.ndarray) -> np.ndarray:
        if value.ndim == 3:
            value = np.diagonal(value, axis1=1, axis2=2)
        return super()._prepare(value)

    def diagonals(self) -> tf.Tensor:
        """Diagonals of the matrices.

        Returns
        -------
        diagonals : tf.Tensor
            Shape is (n_matrices, n_rows).
        """
        return ops.add_epsilon(self.bijector(self.kernel), self.epsilon)

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        return tf.linalg.diag(ops.add_epsilon(self.bijector(kernel), self.epsilon))

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        return self.bijector.inverse(value)

    def regularization(self) -> tf.Tensor:
        if self.regularizer is None:
            return tf.constant(0.0)
        return self.regularizer(self.diagonals())


class OscillatorCovarianceMatricesLayer(layers.Layer):
    """Covariance matrices of time-delay embedded oscillators.

    Each matrix is a Toeplitz matrix with
    :code:`0.5 * amplitude**2 * cos(2 * pi * frequency * lag_time)` in each
    diagonal, plus a variance on the diagonal.

    Parameters
    ----------
    n_matrices : int
        Number of matrices.
    n_lags : int
        Number of rows/columns (lags).
    sampling_frequency : float
        Sampling frequency in Hz.
    frequency_range : list
        Range of the initial frequencies in Hz.
    learn : bool
        Should the parameters be trainable?
    epsilon : float
        Value added to the diagonal of the matrices.
    """

    def __init__(
        self,
        n_matrices: int,
        n_lags: int,
        *,
        sampling_frequency: float,
        frequency_range: list,
        learn: bool,
        epsilon: float,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.n_matrices = n_matrices
        self.n_lags = n_lags
        self.sampling_frequency = sampling_frequency
        self.epsilon = epsilon
        self.lag_times = (
            tf.expand_dims(tf.range(0, n_lags, dtype=tf.float32), axis=0)
            / sampling_frequency
        )
        shape = (n_matrices, 1)
        self.frequencies = ParameterLayer(
            shape,
            lambda: initializers.RandomUniform(
                minval=frequency_range[0], maxval=frequency_range[1]
            )(shape),
            learn=learn,
            name="frequencies",
        )
        self.amplitudes = ParameterLayer(
            shape, lambda: tf.ones(shape), learn=learn, name="amplitudes"
        )
        self.variances = ParameterLayer(
            shape + (1,),
            lambda: tf.fill(shape + (1,), tfp.math.softplus_inverse(0.05)),
            learn=learn,
            name="variances",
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
        rows = []
        for layer in [self.frequencies, self.amplitudes, self.variances]:
            name, *row = layer.summary_rows()[0]
            rows.append((f"Oscillator {name.lower()}", *row))
        return rows

    def oscillator_frequencies(self) -> tf.Tensor:
        """Frequencies of the oscillators.

        Returns
        -------
        frequencies : tf.Tensor
            Frequencies in Hz, clipped to between 1 Hz and the Nyquist frequency.
            Shape is (n_matrices, 1).
        """
        return tf.clip_by_value(
            self.frequencies.value(), 1, self.sampling_frequency / 2
        )

    def value(self) -> tf.Tensor:
        """Covariance matrices.

        Returns
        -------
        covariances : tf.Tensor
            Shape is (n_matrices, n_lags, n_lags).
        """
        frequency = self.oscillator_frequencies()
        amplitude = self.amplitudes.value()
        variance = tf.nn.softplus(self.variances.value())
        oscillator = (
            0.5 * (amplitude**2) * tf.cos(2 * np.pi * frequency * self.lag_times)
        )
        covs = tf.linalg.LinearOperatorToeplitz(
            row=oscillator, col=oscillator
        ).to_dense()
        covs = covs + tf.eye(self.n_lags, batch_shape=[self.n_matrices]) * variance
        return ops.add_epsilon(covs, self.epsilon, diag=True)

    def regularization(self) -> tf.Tensor:
        """No regularization.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        return tf.constant(0.0)


class ConcentrationLayer(ParameterLayer):
    """Positive concentrations of Dirichlet distributions.

    The value is :code:`softplus(kernel) + epsilon`.

    Parameters
    ----------
    n_distributions : int
        Number of distributions.
    n_categories : int
        Number of categories.
    learn : bool
        Should the concentrations be trainable?
    initial_value : np.ndarray, optional
        Initial value. Shape must be (n_distributions, n_categories) and all
        values must be greater than epsilon.
    epsilon : float, optional
        Value added after the softplus.
    """

    def __init__(
        self,
        n_distributions: int,
        n_categories: int,
        *,
        learn: bool,
        initial_value: Optional[np.ndarray] = None,
        epsilon: float = 1e-9,
        **kwargs,
    ) -> None:
        self.value_shape = (n_distributions, n_categories)
        self.epsilon = epsilon
        self.bijector = tfb.Softplus()

        def initializer():
            if learn:
                return initializers.TruncatedNormal(mean=0, stddev=1)(
                    (n_distributions, n_categories)
                )
            return tf.zeros((n_distributions, n_categories))

        super().__init__(
            (n_distributions, n_categories),
            initializer,
            initial_value=initial_value,
            learn=learn,
            **kwargs,
        )

    def _prepare(self, value: np.ndarray) -> np.ndarray:
        value = super()._prepare(value)
        if not np.isfinite(value).all() or np.any(value <= self.epsilon):
            raise ValueError("Concentrations must be finite and exceed epsilon.")
        return value

    def transform(self, kernel: tf.Tensor) -> tf.Tensor:
        return self.bijector(kernel) + self.epsilon

    def inverse_transform(self, value: np.ndarray) -> np.ndarray:
        return self.bijector.inverse(value - self.epsilon)
