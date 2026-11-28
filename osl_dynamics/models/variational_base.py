"""Base classes for models trained with amortized variational inference."""

from dataclasses import dataclass
from typing import Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from osl_dynamics.inference import schedules
from osl_dynamics.models.base import ModelBase, NetworkBase
from osl_dynamics.models.initialization import InitializationMixin
from osl_dynamics.utils.progress import progress

VARIATIONAL_PARAMETERS = """
    theta_std_epsilon : float, optional
        Value added to the standard deviation of the distributions of
        :code:`theta`.
    kl_annealing : bool, optional
        Should we anneal the KL loss? The KL loss is multiplied by a factor
        that increases from 0 to 1 over the annealing epochs.
    kl_annealing_curve : str, optional
        Shape of the annealing curve. Either :code:`'linear'` or :code:`'tanh'`.
    kl_annealing_sharpness : float, optional
        Sharpness of the annealing curve if :code:`kl_annealing_curve='tanh'`.
    n_kl_annealing_epochs : int, optional
        Number of epochs for KL annealing.
"""

ALPHA_TEMPERATURE_PARAMETERS = """
    learn_alpha_temperature : bool, optional
        Should we learn the temperature of the softmax that calculates
        :code:`alpha` from :code:`theta`?
    initial_alpha_temperature : float, optional
        Initial value of the temperature.
"""


@dataclass
class VariationalConfig:
    """Settings for amortized variational inference."""

    theta_std_epsilon: float = 1e-6

    kl_annealing: bool = False
    kl_annealing_curve: Literal["linear", "tanh"] = None
    kl_annealing_sharpness: float = None
    n_kl_annealing_epochs: int = None

    def validate_kl_annealing_parameters(self) -> None:
        if not self.kl_annealing:
            return

        if self.kl_annealing_curve is None:
            raise ValueError(
                "If we are performing KL annealing, kl_annealing_curve must be passed."
            )

        if self.kl_annealing_curve not in ["linear", "tanh"]:
            raise ValueError("KL annealing curve must be 'linear' or 'tanh'.")

        if self.kl_annealing_curve == "tanh":
            if self.kl_annealing_sharpness is None:
                raise ValueError(
                    "kl_annealing_sharpness must be passed if "
                    "kl_annealing_curve='tanh'."
                )

            if self.kl_annealing_sharpness < 0:
                raise ValueError("KL annealing sharpness must be positive.")

        if self.n_kl_annealing_epochs is None:
            raise ValueError(
                "If we are performing KL annealing, "
                "n_kl_annealing_epochs must be passed."
            )

        if self.n_kl_annealing_epochs < 1:
            raise ValueError("Number of KL annealing epochs must be greater than zero.")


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

    def __init__(self, config) -> None:
        super().__init__(config)
        self.kl_factor = self.add_weight(
            name="kl_factor",
            shape=(),
            dtype="float32",
            initializer="zeros" if config.kl_annealing else "ones",
            trainable=False,
        )

    def anneal(self, kl_loss: tf.Tensor, training: bool) -> tf.Tensor:
        """KL loss multiplied by the annealing factor during training."""
        if training:
            return kl_loss * self.kl_factor
        return kl_loss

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
        if kl_annealing is None:
            kl_annealing = config.kl_annealing
        n_kl_annealing_epochs = n_kl_annealing_epochs or config.n_kl_annealing_epochs
        start = n_kl_annealing_epochs if kl_annealing else 0
        initial = learning_rate or config.learning_rate
        decay = (
            config.learning_rate_decay
            if learning_rate_decay is None
            else learning_rate_decay
        )

        values = {
            "learning_rate": (
                self.network.optimizer.learning_rate,
                lambda epoch: schedules.learning_rate(
                    epoch, initial, decay, start - 1
                ),
            )
        }
        if kl_annealing:
            values["kl_factor"] = (
                self.network.kl_factor,
                lambda epoch: 0.0
                if epoch == 0
                else schedules.kl_annealing_factor(
                    epoch,
                    config.kl_annealing_curve,
                    config.kl_annealing_sharpness,
                    n_kl_annealing_epochs,
                ),
            )
        else:
            values["kl_factor"] = (self.network.kl_factor, lambda epoch: 1.0)
        return values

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
        """Log-likelihood and KL losses.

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
        for batch in progress(dataset, desc="Calculating losses", disable=not verbose):
            outputs = self.network.infer(batch, ("ll_loss", "kl_loss"))
            ll_loss.append(outputs["ll_loss"])
            kl_loss.append(outputs["kl_loss"])
        return np.mean(ll_loss), np.mean(kl_loss)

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
