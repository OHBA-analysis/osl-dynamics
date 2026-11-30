"""Base classes for models trained with amortized variational inference."""

from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from osl_dynamics.data import TrainingData
from osl_dynamics.models.base.model import (
    KerasModelBase,
    ModelBase,
)
from osl_dynamics.utils.progress import progress


class VariationalKerasModelBase(KerasModelBase):
    """Keras model trained with amortized variational inference.

    Subclasses create an observation model, :code:`obs_model`, with a
    :code:`regularization()` method, and return :code:`ll_loss` and
    :code:`kl_loss` from :code:`call`.

    Parameters
    ----------
    config : VariationalConfig
        Settings for the model.
    """

    loss_names = ("ll_loss", "kl_loss")

    def regularization(self) -> tf.Tensor:
        return self.obs_model.regularization()


class VariationalModelBase(ModelBase):
    """Base class for models trained with amortized variational inference."""

    def _schedules(
        self,
        epochs: int,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
        kl_annealing: Optional[bool] = None,
        n_kl_annealing_epochs: Optional[int] = None,
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        """Values to set at the start of each epoch in :code:`fit`.

        :code:`kl_annealing` and :code:`n_kl_annealing_epochs` override the
        config. The learning rate decays after the KL annealing.
        """
        kl_schedule, start = self._kl_factor_schedule(
            kl_annealing, n_kl_annealing_epochs
        )
        return {
            "learning_rate": self._learning_rate_schedule(
                learning_rate, learning_rate_decay, start
            ),
            "kl_factor": kl_schedule,
        }

    def _restore_initialization(self, weights: list, setup: Optional[Callable]) -> None:
        self.reset_optimizer()
        if setup is not None:
            setup()
        self.set_weights(weights)

    def get_theta(
        self,
        dataset: TrainingData,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Union[list, np.ndarray]:
        """Logits, :code:`theta`, inferred by the inference network.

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
        theta : list or np.ndarray
            Shape is (n_sessions, n_samples, n_modes) or (n_samples, n_modes).
        """
        outputs = self._infer(
            dataset,
            ("theta",),
            "Inferring theta",
            concatenate=concatenate,
            remove_edge_effects=remove_edge_effects,
            verbose=verbose,
        )
        return outputs["theta"]

    def get_alpha(
        self,
        dataset: TrainingData,
        concatenate: bool = False,
        remove_edge_effects: bool = False,
        verbose: int = 1,
    ) -> Union[list, np.ndarray]:
        """Mixing coefficients, :code:`alpha`.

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
        alpha : list or np.ndarray
            Shape is (n_sessions, n_samples, n_modes) or (n_samples, n_modes).
        """
        outputs = self._infer(
            dataset,
            ("alpha",),
            "Inferring alpha",
            concatenate=concatenate,
            remove_edge_effects=remove_edge_effects,
            verbose=verbose,
        )
        return outputs["alpha"]

    def losses(self, dataset: TrainingData, verbose: int = 1) -> Tuple[float, float]:
        """Log-likelihood and KL losses, averaged over sequences.

        :code:`theta` is the posterior mean (no sampling).

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        verbose : int, optional
            Pass :code:`0` for no progress bar.

        Returns
        -------
        ll_loss : float
            Negative log-likelihood loss.
        kl_loss : float
            KL divergence loss.
        """
        self._check_single_gpu()
        dataset = self.make_dataset(dataset, concatenate=True)
        ll_loss = []
        kl_loss = []
        weights = []
        for batch in progress(dataset, desc="Calculating losses", disable=not verbose):
            outputs = self.keras_model.infer(batch, ("ll_loss", "kl_loss"))
            ll_loss.append(outputs["ll_loss"])
            kl_loss.append(outputs["kl_loss"])
            weights.append(batch["data"].shape[0])
        return np.average(ll_loss, weights=weights), np.average(
            kl_loss, weights=weights
        )

    def free_energy(
        self, dataset: TrainingData, concatenate: bool = True, verbose: int = 1
    ) -> Union[float, np.ndarray]:
        """Variational free energy.

        :code:`theta` is the posterior mean rather than a sample, which gives
        a lower KL loss than in training.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data or tf.data.Dataset
            Data.
        concatenate : bool, optional
            Should we calculate a single free energy for all sessions? If
            :code:`False`, a free energy is calculated for each session.
        verbose : int, optional
            Pass :code:`0` for no progress bar.

        Returns
        -------
        free_energy : float or np.ndarray
            Free energy, or free energy of each session if
            :code:`concatenate=False` (shape (n_sessions,)).
        """
        if concatenate:
            return sum(self.losses(dataset, verbose))
        datasets = self.make_dataset(dataset, concatenate=False)
        return np.array([sum(self.losses(ds, verbose)) for ds in datasets])
