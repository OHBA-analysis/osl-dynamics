"""Hidden Markov chain: posterior of the states (Baum-Welch), update of the
transition probabilities, entropy, evidence and Viterbi path."""

import sys
from typing import List, Optional, Tuple

import numpy as np
import tensorflow as tf
from scipy.special import logsumexp, xlogy
from tensorflow.keras import layers

from osl_dynamics.inference import ops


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
    initial_trans_prob : np.ndarray, optional
        Initial transition probability matrix. Defaults to the normalized
        prior if :code:`trans_prob_prior` is passed, otherwise to 0.9 on the
        diagonal with the rest spread evenly.
    trans_prob_prior : np.ndarray, optional
        Dirichlet prior for each row of the transition probability matrix.
    initial_state_probs : np.ndarray, optional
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
        *,
        initial_trans_prob: Optional[np.ndarray] = None,
        trans_prob_prior: Optional[np.ndarray] = None,
        initial_state_probs: Optional[np.ndarray] = None,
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
        initial_state_probs = np.asarray(initial_state_probs, dtype=np.float32)
        if initial_state_probs.shape != (n_states,):
            raise ValueError(f"initial_state_probs shape must be ({n_states},).")

        if trans_prob_prior is None:
            prior = np.zeros((n_states, n_states))
        else:
            prior = np.asarray(trans_prob_prior, dtype=np.float64)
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
                if np.any(prior.sum(axis=1) == 0):
                    raise ValueError(
                        "initial_trans_prob must be passed if a row of "
                        "trans_prob_prior is zero."
                    )
                initial_trans_prob = prior / prior.sum(axis=1, keepdims=True)
            elif n_states == 1:
                initial_trans_prob = np.ones((1, 1))
            else:
                initial_trans_prob = (
                    np.ones((n_states, n_states)) * 0.1 / (n_states - 1)
                )
                np.fill_diagonal(initial_trans_prob, 0.9)
        initial_trans_prob = np.asarray(initial_trans_prob, dtype=np.float32)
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

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        n = self.n_states
        rows = []
        for name, shape, learn in [
            ("Initial state probabilities", (n,), self.learn_initial_state_probs),
            ("Transition probabilities", (n, n), self.learn_trans_prob),
        ]:
            rows.append(
                (
                    name,
                    str(shape),
                    "EM update" if learn else "fixed",
                    int(np.prod(shape)) if learn else 0,
                )
            )
        return rows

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
        trans_prob = np.asarray(trans_prob)
        if trans_prob.shape != (self.n_states, self.n_states):
            raise ValueError(
                f"trans_prob shape must be ({self.n_states}, {self.n_states})."
            )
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
            # A state without posterior probability keeps its transition
            # probabilities
            estimate = tf.where(
                denominator > 0,
                numerator / denominator,
                tf.cast(self.trans_prob, tf.float64),
            )
            ema(self.trans_prob, estimate)

        if self.learn_initial_state_probs:
            n = tf.cast(tf.shape(gamma)[0], tf.float64)
            sum_gamma_0 = tf.reduce_sum(gamma[:, 0], axis=0)
            sum_gamma_0, n = replica_context.all_reduce(sum_, [sum_gamma_0, n])
            ema(self.initial_state_probs, sum_gamma_0 / n)

    def entropy(self, gamma: np.ndarray, xi: np.ndarray) -> float:
        r"""Entropy of the posterior, averaged over sequences.

        .. math::
            -\sum_{t=1}^{T-1} \int q(s_t, s_{t+1}) \log q(s_t, s_{t+1})
            ds_t ds_{t+1} + \sum_{t=2}^{T-1} \int q(s_t) \log q(s_t) ds_t

        For sequences with one time point, this is
        :math:`-\int q(s_1) \log q(s_1) ds_1`.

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
        if xi.shape[1] == 0:
            return -np.mean(np.sum(xlogy(gamma, gamma), axis=(1, 2)))
        first_term = np.sum(xlogy(xi, xi), axis=(1, 2, 3))
        second_term = np.sum(xlogy(gamma, gamma)[:, 1:-1, :], axis=(1, 2))
        return -np.mean(first_term - second_term)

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
        # The log implementation of the Baum-Welch algorithm gives a state or
        # transition with zero probability a posterior of about eps
        eps = np.finfo(np.float32).eps
        initial_state_probs = np.maximum(self.initial_state_probs.numpy(), eps)
        trans_prob = np.maximum(self.trans_prob.numpy(), eps)
        first_term = np.sum(
            xlogy(gamma[:, 0, :], initial_state_probs[None, ...]), axis=1
        )
        remaining_terms = np.sum(xlogy(xi, trans_prob[None, None, ...]), axis=(1, 2, 3))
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
