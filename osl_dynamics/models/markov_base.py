"""Base classes for models with a hidden Markov chain."""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from osl_dynamics.data import TrainingData
from osl_dynamics.inference import ops, schedules
from osl_dynamics.inference.layers import MarkovChainLayer
from osl_dynamics.models.base import ModelBase, KerasModelBase
from osl_dynamics.simulation import HMM
from osl_dynamics.utils import array_ops
from osl_dynamics.utils.progress import progress


@dataclass
class MarkovConfig:
    """Settings for a hidden Markov chain.

    Parameters
    ----------
    initial_trans_prob : np.ndarray, optional
        Initialization for the transition probability matrix.
    learn_trans_prob : bool, optional
        Should we update the transition probability matrix?
    trans_prob_prior : np.ndarray, optional
        Dirichlet prior for the transition probability matrix. Each row is
        the alpha parameters of the Dirichlet distribution.
    trans_prob_update_delay : float, optional
        The transition probability matrix is updated with
        :code:`trans_prob = (1 - rho) * trans_prob + rho * estimate`, where
        :code:`rho = (100 * epoch / n_epochs + 1 + trans_prob_update_delay)
        ** -trans_prob_update_forget`. This is the delay parameter.
    trans_prob_update_forget : float, optional
        Forget parameter for the update of the transition probability matrix.
    initial_state_probs : np.ndarray, optional
        State probabilities at :code:`time=0`.
    learn_initial_state_probs : bool, optional
        Should we update the initial state probabilities?
    baum_welch_implementation : str, optional
        Implementation of the Baum-Welch algorithm. Either :code:`'log'` or
        :code:`'rescale'`.
    """

    initial_trans_prob: np.ndarray = None
    learn_trans_prob: bool = True
    trans_prob_prior: np.ndarray = None
    trans_prob_update_delay: float = 5
    trans_prob_update_forget: float = 0.7

    initial_state_probs: np.ndarray = None
    learn_initial_state_probs: bool = True

    baum_welch_implementation: str = "log"

    def validate_markov_parameters(self) -> None:
        if self.initial_trans_prob is not None:
            if (
                not isinstance(self.initial_trans_prob, np.ndarray)
                or self.initial_trans_prob.ndim != 2
            ):
                raise ValueError("initial_trans_prob must be a 2D numpy array.")

            if not all(np.isclose(np.sum(self.initial_trans_prob, axis=1), 1)):
                raise ValueError("rows of initial_trans_prob must sum to one.")

        if self.trans_prob_prior is not None:
            if (
                not isinstance(self.trans_prob_prior, np.ndarray)
                or self.trans_prob_prior.ndim != 2
            ):
                raise ValueError("trans_prob_prior must be a 2D numpy array.")

        if self.initial_state_probs is not None:
            if (
                not isinstance(self.initial_state_probs, np.ndarray)
                or self.initial_state_probs.ndim != 1
            ):
                raise ValueError("initial_state_probs must be a 1D numpy array.")

            if not np.isclose(np.sum(self.initial_state_probs), 1):
                raise ValueError("initial_state_probs must sum to one.")

        if self.baum_welch_implementation not in ["log", "rescale"]:
            raise ValueError("baum_welch_implementation must be 'log' or 'rescale'.")


class MarkovKerasModelBase(KerasModelBase):
    """Keras model with a hidden Markov chain.

    Subclasses create an observation model, :code:`obs_model`, with
    :code:`log_likelihood(x)` and :code:`regularization()` methods.

    Parameters
    ----------
    config : MarkovConfig
        Settings for the model.
    """

    def __init__(self, config: MarkovConfig) -> None:
        super().__init__(config)
        self.markov_chain = MarkovChainLayer(
            config.n_states,
            initial_trans_prob=config.initial_trans_prob,
            trans_prob_prior=config.trans_prob_prior,
            initial_state_probs=config.initial_state_probs,
            learn_trans_prob=config.learn_trans_prob,
            learn_initial_state_probs=config.learn_initial_state_probs,
            implementation=config.baum_welch_implementation,
            name="markov_chain",
        )
        self.ema_decay = self.add_weight(
            name="ema_decay",
            shape=(),
            dtype="float32",
            initializer="ones",
            trainable=False,
        )

    def log_likelihood(self, inputs: dict) -> tf.Tensor:
        """Log-likelihood of each state.

        Parameters
        ----------
        inputs : dict
            Batch.

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length, n_states).
        """
        return self.obs_model.log_likelihood(inputs["data"])

    def markov_outputs(self, ll: tf.Tensor) -> dict:
        """Posterior of the states and the expected log-likelihood loss.

        Parameters
        ----------
        ll : tf.Tensor
            Log-likelihood of each state.
            Shape is (batch_size, sequence_length, n_states).

        Returns
        -------
        outputs : dict
            :code:`ll_loss`, :code:`gamma` and :code:`xi`.
        """
        gamma, xi = self.markov_chain.posterior(ll)
        expected_ll = tf.reduce_sum(tf.cast(gamma, tf.float32) * ll, axis=-1)
        ll_loss = -ops.reduce_over_time(expected_ll, self.config.loss_reduction)
        return {"ll_loss": ll_loss, "gamma": gamma, "xi": xi}

    def call(self, inputs: dict, training: bool = False) -> dict:
        return self.markov_outputs(self.log_likelihood(inputs))

    def regularization(self) -> tf.Tensor:
        return self.obs_model.regularization()

    def update_non_trainable_weights(self, outputs: dict, finite: tf.Tensor) -> None:
        if self.markov_chain.trainable:
            self.markov_chain.update(
                outputs["gamma"], outputs["xi"], self.ema_decay, finite
            )


class MarkovModelBase(ModelBase):
    """Base class for models with a hidden Markov chain."""

    def _schedules(
        self,
        epochs: int,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        config = self.config
        values = super()._schedules(epochs, learning_rate, learning_rate_decay)
        values["ema_decay"] = (
            self.keras_model.ema_decay,
            lambda epoch: schedules.ema_decay(
                epoch,
                config.trans_prob_update_delay,
                config.trans_prob_update_forget,
                config.n_epochs,
            ),
        )
        return values

    def get_gamma(
        self,
        dataset: TrainingData,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Union[list, np.ndarray]:
        """Marginal posterior of the states, :math:`\\gamma_t = q(s_t)`.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        concatenate : bool, optional
            Should we concatenate the sessions?
        remove_edge_effects : bool, optional
            Edge effects can arise from separating the data into sequences.
            Passing :code:`True` predicts with sequences that overlap by 50%
            and keeps only the central half of each sequence.
        verbose : int, optional
            Pass :code:`0` for no progress bar.

        Returns
        -------
        gamma : list or np.ndarray
            State probabilities with shape (n_sessions, n_samples, n_states)
            or (n_samples, n_states).
        """
        outputs = self._infer(
            dataset,
            ("gamma",),
            "Inferring gamma",
            concatenate=concatenate,
            remove_edge_effects=remove_edge_effects,
            verbose=verbose,
        )
        return outputs["gamma"]

    def get_log_likelihood(self, x: Union[np.ndarray, tf.Tensor]) -> np.ndarray:
        """Log-likelihood of each state.

        Parameters
        ----------
        x : np.ndarray
            Data. Shape is (batch_size, sequence_length, n_channels).

        Returns
        -------
        log_likelihood : np.ndarray
            Shape is (batch_size, sequence_length, n_states).
        """
        self._check_single_gpu()
        inputs = {"data": tf.convert_to_tensor(x, dtype=tf.float32)}
        return self.keras_model.log_likelihood(inputs).numpy()

    def get_viterbi_path(
        self, dataset: TrainingData, concatenate: bool = False
    ) -> Union[list, np.ndarray]:
        """Most likely state sequence with the Viterbi algorithm.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        concatenate : bool, optional
            Should we concatenate the sessions?

        Returns
        -------
        viterbi_path : list or np.ndarray
            One-hot state time course with shape (n_sessions, n_samples,
            n_states) or (n_samples, n_states).
        """
        self._check_single_gpu()
        n_states = self.config.n_states
        viterbi_path = []
        for dataset_ in progress(
            self.make_dataset(dataset), desc="Calculating Viterbi path"
        ):
            path = []
            for batch in dataset_:
                ll = self.keras_model.log_likelihood(batch).numpy()
                path.append(np.concatenate(self.keras_model.markov_chain.viterbi(ll)))
            viterbi_path.append(array_ops.get_one_hot(np.concatenate(path), n_states))

        if concatenate or len(viterbi_path) == 1:
            viterbi_path = np.concatenate(viterbi_path)
        return viterbi_path

    def get_trans_prob(self) -> np.ndarray:
        """Transition probability matrix. Shape is (n_states, n_states)."""
        return self.keras_model.markov_chain.trans_prob.numpy()

    def get_initial_state_probs(self) -> np.ndarray:
        """Initial state probabilities. Shape is (n_states,)."""
        return self.keras_model.markov_chain.initial_state_probs.numpy()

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
            Should we use this value when the model is reset?
        """
        self.keras_model.markov_chain.set_trans_prob(trans_prob, update_initializer)

    def sample_state_time_course(self, n_samples: int) -> np.ndarray:
        """Sample a state time course from the transition probability matrix.

        Parameters
        ----------
        n_samples : int
            Number of samples.

        Returns
        -------
        state_time_course : np.ndarray
            One-hot state time course with shape (n_samples, n_states).
        """
        trans_prob = self.get_trans_prob()
        if np.allclose(trans_prob, np.eye(self.config.n_states)):
            raise ValueError(
                "trans_prob must have some non-zero off diagonal elements "
                "to sample a state time course with transitions."
            )
        return HMM(trans_prob).generate_states(n_samples)

    def _sample_labels(self, n_samples: int, stay_prob: float) -> np.ndarray:
        """State labels sampled from the transition probability matrix
        (:code:`stay_prob` is ignored)."""
        return np.argmax(self.sample_state_time_course(n_samples), axis=1)

    def free_energy(
        self, dataset: TrainingData, concatenate: bool = True
    ) -> Union[float, np.ndarray]:
        r"""Variational free energy.

        .. math::
            \mathcal{F} = \int q(s_{1:T}) \log \left[ \
                          \frac{q(s_{1:T})}{p(x_{1:T}, s_{1:T})} \right] \
                          ds_{1:T}

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        concatenate : bool, optional
            Should we calculate a single free energy for all sessions? If
            :code:`False`, a free energy is calculated for each session.

        Returns
        -------
        free_energy : float or np.ndarray
            Free energy, or free energy of each session if
            :code:`concatenate=False` (shape (n_sessions,)).
        """
        self._check_single_gpu()
        chain = self.keras_model.markov_chain
        keys = self.keras_model.loss_names + ("gamma", "xi")
        scale = (
            1 / self.config.sequence_length
            if self.config.loss_reduction == "mean"
            else 1
        )

        def _free_energy(dataset, desc):
            free_energy = []
            weights = []
            for batch in progress(dataset, desc=desc):
                outputs = self.keras_model.infer(batch, keys)
                gamma, xi = outputs["gamma"], outputs["xi"]
                entropy = chain.entropy(gamma, xi) * scale
                prior = chain.expected_log_prior(gamma, xi) * scale
                losses = sum(outputs[name] for name in self.keras_model.loss_names)
                free_energy.append(losses + entropy - prior)
                weights.append(batch["data"].shape[0])
            return np.average(free_energy, weights=weights)

        if concatenate:
            dataset = self.make_dataset(dataset, concatenate=True)
            return _free_energy(dataset, "Calculating free energy")
        datasets = self.make_dataset(dataset, concatenate=False)
        return np.array(
            [
                _free_energy(ds, f"Calculating free energy (session {i})")
                for i, ds in enumerate(datasets)
            ]
        )

    def evidence(self, dataset: TrainingData) -> float:
        """Model evidence, :math:`\\log p(x)`, averaged over sequences.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.

        Returns
        -------
        evidence : float
            Log-evidence. Divided by the sequence length if
            :code:`config.loss_reduction='mean'`.
        """
        self._check_single_gpu()
        dataset = self.make_dataset(dataset, concatenate=True)
        scores = []
        for batch in progress(dataset, desc="Calculating evidence"):
            ll = self.keras_model.log_likelihood(batch).numpy()
            scores.append(self.keras_model.markov_chain.log_evidence(ll))
        evidence = np.mean(np.concatenate(scores))
        if self.config.loss_reduction == "mean":
            evidence /= self.config.sequence_length
        return evidence
