"""Base classes for models trained with amortized variational inference."""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from osl_dynamics.inference import schedules
from osl_dynamics.models.base import ModelBase, NetworkBase, kl_annealing_schedule
from osl_dynamics.models.configs import KL_ANNEALING_PARAMETERS, KLAnnealingConfig
from osl_dynamics.models.initialization import InitializationMixin
from osl_dynamics.utils.progress import progress

VARIATIONAL_PARAMETERS = (
    """
    theta_std_epsilon : float, optional
        Value added to the standard deviation of the distributions of
        :code:`theta`."""
    + KL_ANNEALING_PARAMETERS
)

ALPHA_TEMPERATURE_PARAMETERS = """
    learn_alpha_temperature : bool, optional
        Should we learn the temperature of the softmax that calculates
        :code:`alpha` from :code:`theta`?
    initial_alpha_temperature : float, optional
        Initial value of the temperature.
"""


@dataclass
class VariationalConfig(KLAnnealingConfig):
    """Settings for amortized variational inference."""

    theta_std_epsilon: float = 1e-6


@dataclass
class AlphaTemperatureConfig:
    """Settings for the softmax temperature of :code:`alpha`."""

    learn_alpha_temperature: bool = False
    initial_alpha_temperature: float = 1.0

    def validate_alpha_parameters(self) -> None:
        if self.learn_alpha_temperature is None:
            self.learn_alpha_temperature = False

        if self.initial_alpha_temperature is None:
            self.initial_alpha_temperature = 1.0

        if self.initial_alpha_temperature <= 0:
            raise ValueError("initial_alpha_temperature must be greater than zero.")


class VariationalNetworkBase(NetworkBase):
    """Network trained with amortized variational inference.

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


class VariationalModelBase(InitializationMixin, ModelBase):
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
        config = self.config
        kl_schedule, start = kl_annealing_schedule(
            self.network, config, kl_annealing, n_kl_annealing_epochs
        )
        initial = learning_rate or config.learning_rate
        decay = (
            config.learning_rate_decay
            if learning_rate_decay is None
            else learning_rate_decay
        )
        return {
            "learning_rate": (
                self.network.optimizer.learning_rate,
                lambda epoch: schedules.learning_rate(
                    epoch, initial, decay, start
                ),
            ),
            "kl_factor": kl_schedule,
        }

    def _restore_initialization(self, weights: list, setup) -> None:
        self.reset_optimizer()
        if setup is not None:
            setup()
        self.set_weights(weights)

    def get_theta(
        self,
        dataset,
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
            concatenate,
            remove_edge_effects,
            verbose,
        )
        return outputs["theta"]

    def get_alpha(
        self,
        dataset,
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
            concatenate,
            remove_edge_effects,
            verbose,
        )
        return outputs["alpha"]

    def losses(self, dataset, verbose: int = 1) -> Tuple[float, float]:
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
            outputs = self.network.infer(batch, ("ll_loss", "kl_loss"))
            ll_loss.append(outputs["ll_loss"])
            kl_loss.append(outputs["kl_loss"])
            weights.append(batch["data"].shape[0])
        return np.average(ll_loss, weights=weights), np.average(kl_loss, weights=weights)

    def free_energy(
        self, dataset, concatenate: bool = True, verbose: int = 1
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
