"""HMM with a Dirichlet observation model for compositional data.

The data is split into windows of :code:`window_size` samples and the hidden
state is constant within a window. :code:`sequence_length` is the number of
windows in each sequence. The log-likelihood of a state for a window is the
mean log-density of the samples in the window.
"""

import os
from dataclasses import dataclass

import numpy as np

from osl_dynamics.inference.layers import DirichletLayer
from osl_dynamics.models.base import (
    INITIALIZATION_PARAMETERS,
    TRAINING_PARAMETERS,
    ConfigBase,
)
from osl_dynamics.models.configs import add_parameters
from osl_dynamics.models.markov_base import (
    MARKOV_PARAMETERS,
    MarkovConfig,
    MarkovModelBase,
    MarkovNetworkBase,
)


@add_parameters(MARKOV_PARAMETERS, INITIALIZATION_PARAMETERS, TRAINING_PARAMETERS)
@dataclass
class Config(ConfigBase, MarkovConfig):
    """Settings for HMM-Dirichlet.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_states : int
        Number of states.
    n_channels : int
        Number of channels (categories).
    sequence_length : int
        Number of windows in each sequence passed to the model. Each
        sequence has :code:`sequence_length * window_size` samples.
    window_size : int, optional
        Number of samples in each window. The state probabilities have a
        sampling frequency of the data's divided by :code:`window_size`.
    learn_concentration : bool, optional
        Should we make the concentrations trainable?
    initial_concentration : np.ndarray or str, optional
        Initialization for the concentrations. Shape must be
        (n_states, n_channels). A str is a path to a :code:`.npy` file.
    concentration_epsilon : float, optional
        Minimum value of the concentrations.
    """

    model_name: str = "HMM-Dirichlet"
    window_size: int = 100
    learn_concentration: bool = True
    initial_concentration: np.ndarray = None
    concentration_epsilon: float = 1e-9
    init_method: str = "random_subset"
    n_init: int = 3
    n_init_epochs: int = 1
    init_take: float = 1.0

    def __post_init__(self) -> None:
        if self.model_name != "HMM-Dirichlet":
            raise ValueError("model_name must be HMM-Dirichlet.")
        for key in ["window_size", "sequence_length", "n_channels", "n_states"]:
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(f"{key} must be a positive integer.")
        if self.n_states < 2 or self.n_channels < 2 or self.sequence_length < 2:
            raise ValueError(
                "At least two states, channels and windows per sequence are required."
            )
        if not isinstance(self.learn_concentration, (bool, np.bool_)):
            raise ValueError("learn_concentration must be boolean.")
        if (
            not np.isfinite(self.concentration_epsilon)
            or self.concentration_epsilon <= 0
        ):
            raise ValueError("concentration_epsilon must be finite and positive.")
        if isinstance(self.initial_concentration, (str, os.PathLike)):
            self.initial_concentration = np.load(self.initial_concentration)
        if self.initial_concentration is not None:
            self.initial_concentration = np.asarray(
                self.initial_concentration, dtype=np.float32
            )
            if self.initial_concentration.shape != (self.n_states, self.n_channels):
                raise ValueError(
                    "initial_concentration must have shape (n_states, n_channels)."
                )
            if not np.isfinite(self.initial_concentration).all() or np.any(
                self.initial_concentration <= self.concentration_epsilon
            ):
                raise ValueError(
                    "initial_concentration must be finite and exceed epsilon."
                )
        self.validate_markov_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()
        for name, shape in [
            ("initial_trans_prob", (self.n_states, self.n_states)),
            ("initial_state_probs", (self.n_states,)),
        ]:
            value = getattr(self, name)
            if value is not None and (
                value.shape != shape
                or not np.isfinite(value).all()
                or np.any(value < 0)
            ):
                raise ValueError(f"Invalid {name}.")


class Network(MarkovNetworkBase):
    """Keras network for HMM-Dirichlet.

    Parameters
    ----------
    config : osl_dynamics.models.hmm_dirichlet.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = DirichletLayer(
            config.n_states,
            config.n_channels,
            config.window_size,
            config.learn_concentration,
            config.initial_concentration,
            config.concentration_epsilon,
            name="obs_model",
        )

    @property
    def input_sequence_length(self) -> int:
        return self.config.sequence_length * self.config.window_size


class Model(MarkovModelBase):
    """HMM-Dirichlet.

    Parameters
    ----------
    config : osl_dynamics.models.hmm_dirichlet.Config
    """

    config_type = Config
    network_type = Network

    @property
    def raw_sequence_length(self) -> int:
        """Number of samples in each sequence."""
        return self.network.input_sequence_length

    def get_concentration(self) -> np.ndarray:
        """Concentrations. Shape is (n_states, n_channels)."""
        return self.network.obs_model.concentration.value().numpy()

    def get_observation_model_parameters(self) -> np.ndarray:
        """Concentrations."""
        return self.get_concentration()

    def set_concentration(
        self, concentration: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the concentrations.

        Parameters
        ----------
        concentration : np.ndarray
            Concentrations. Shape must be (n_states, n_channels) and all values
            must be greater than :code:`config.concentration_epsilon`.
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.network.obs_model.concentration.assign(concentration, update_initializer)

    def set_observation_model_parameters(
        self, concentration: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the concentrations.

        Parameters
        ----------
        concentration : np.ndarray
            Concentrations. Shape must be (n_states, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.set_concentration(concentration, update_initializer)

    def get_n_params_generative_model(self) -> int:
        """Number of trainable parameters in the generative model."""
        c = self.config
        return (
            int(c.learn_concentration) * c.n_states * c.n_channels
            + int(c.learn_trans_prob) * c.n_states * (c.n_states - 1)
            + int(c.learn_initial_state_probs) * (c.n_states - 1)
        )

    @property
    def _supports_feature_initialization(self) -> bool:
        return True

    def _sample_labels(self, n_samples, stay_prob):
        """Sample a state for each window and repeat it for its samples."""
        n_windows = n_samples // self.config.window_size
        states = np.argmax(self._sample_state_time_course(n_windows, stay_prob), axis=1)
        return np.repeat(states, self.config.window_size)

    def _window_features(self, windows):
        """Per-channel mean, mean square and mean log of the composition."""
        c = self.config
        features = []
        for x in windows:
            x = np.asarray(x, dtype=float).reshape(-1, c.n_channels)
            if not np.isfinite(x).all() or np.any(x < 0) or np.any(x.sum(-1) <= 0):
                raise ValueError("Invalid compositional data.")
            x = np.clip(x, 1e-9, 1)
            x /= x.sum(-1, keepdims=True)
            features.append(
                np.concatenate([x.mean(0), (x**2).mean(0), np.log(x).mean(0)])
            )
        return np.stack(features)

    def _set_parameters_from_features(self, features):
        """Maximum likelihood concentrations from the mean, variance and
        mean log of each state."""
        from scipy.optimize import minimize
        from scipy.special import digamma, gammaln

        c = self.config
        mean, square, log_mean = np.split(features, 3, axis=1)
        var = np.maximum(square - mean**2, 1e-10)
        concentration = np.empty_like(mean)
        for k in range(c.n_states):
            precision = max(np.mean(mean[k] * (1 - mean[k]) / var[k] - 1), 1e-2)
            start = np.maximum(mean[k] * precision, 1e-3)

            def objective(log_c):
                value = np.exp(log_c)
                ll = (
                    gammaln(value.sum())
                    - gammaln(value).sum()
                    + ((value - 1) * log_mean[k]).sum()
                )
                gradient = (digamma(value.sum()) - digamma(value) + log_mean[k]) * value
                return -ll, -gradient

            fit = minimize(
                objective,
                np.log(start),
                jac=True,
                method="L-BFGS-B",
                bounds=[(np.log(max(c.concentration_epsilon * 2, 1e-8)), np.log(1e8))]
                * c.n_channels,
            )
            if not fit.success:
                raise ValueError(
                    f"Dirichlet initialization failed for state {k}: {fit.message}"
                )
            concentration[k] = np.exp(fit.x)
        if c.learn_concentration:
            self.set_concentration(concentration)
