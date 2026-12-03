r"""Hidden Markov Model (HMM) with a Dirichlet observation model.

An :mod:`HMM <osl_dynamics.models.hmm>` for compositional data: each sample
is a vector of positive values that sum to one over the channels
(categories). Each state has a concentration, :math:`a_{kc}`, for each
channel:

.. math::
    p(x_t | s_t = k) = \mathrm{Dirichlet}(x_t | a_k).

The data is split into windows of :code:`window_size` samples and the hidden
state is constant within a window. :code:`sequence_length` is the number of
windows in each sequence. The log-likelihood of a state for a window is the
mean log-density of the samples in the window. This is a tempered likelihood
(the mean rather than the sum over the samples), so the free energy and
evidence are those of the tempered model, not of the joint density of the
samples in each window.

The temporal model (a transition probability matrix) and the training are the
same as the HMM's. The concentrations are returned by
:meth:`~osl_dynamics.models.hmm_dirichlet.Model.get_concentration`.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from osl_dynamics.inference.layers import DirichletLayer
from osl_dynamics.models.base.configs import (
    ConfigBase,
    MarkovConfig,
    document_parameters,
)
from osl_dynamics.models.base.markov import (
    MarkovKerasModelBase,
    MarkovModelBase,
)


@document_parameters
@dataclass
class Config(ConfigBase, MarkovConfig):
    """Settings for HMM-Dirichlet.

    The default initialization is :code:`init_method='random_subset'`
    with :code:`n_init=3` and :code:`n_init_epochs=1`.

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
        (n_states, n_channels).
        A str is a path to a :code:`.npy` file.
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

    def __post_init__(self) -> None:
        self.load_arrays()
        self.validate_dimension_parameters()
        self.validate_dirichlet_parameters()
        self.validate_markov_parameters()
        self.validate_training_parameters()

    def validate_dirichlet_parameters(self) -> None:
        if not isinstance(self.window_size, (int, np.integer)) or self.window_size < 1:
            raise ValueError("window_size must be a positive integer.")

        if (
            self.n_states is None
            or min(self.n_states, self.n_channels, self.sequence_length) < 2
        ):
            raise ValueError(
                "n_states, n_channels and sequence_length must be two or greater."
            )

        if (
            not np.isfinite(self.concentration_epsilon)
            or self.concentration_epsilon <= 0
        ):
            raise ValueError("concentration_epsilon must be finite and positive.")


class KerasModel(MarkovKerasModelBase):
    """Keras model for HMM-Dirichlet.

    The observation model, :code:`obs_model`, gives the Dirichlet
    log-likelihood of each state for each window. The rest of the model is
    in :class:`~osl_dynamics.models.base.markov.MarkovKerasModelBase`.

    Parameters
    ----------
    config : osl_dynamics.models.hmm_dirichlet.Config
    """

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = DirichletLayer(
            config.n_states,
            config.n_channels,
            window_size=config.window_size,
            learn_concentration=config.learn_concentration,
            initial_concentration=config.initial_concentration,
            concentration_epsilon=config.concentration_epsilon,
            name="obs_model",
        )

    @property
    def input_sequence_length(self) -> int:
        return self.config.sequence_length * self.config.window_size


class Model(MarkovModelBase):
    """Hidden Markov Model with a Dirichlet observation model.

    See :mod:`osl_dynamics.models.hmm_dirichlet` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.hmm_dirichlet.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.train(data)
        gamma = model.get_gamma(data)
        concentration = model.get_concentration()
    """

    config_type = Config
    keras_model_type = KerasModel
    _supports_random_state_time_course_initialization = True

    def get_concentration(self) -> np.ndarray:
        """Get the concentrations.

        Returns
        -------
        concentration : np.ndarray
            Concentration of each state and channel.
            Shape is (n_states, n_channels).
        """
        return self.keras_model.obs_model.concentration.value().numpy()

    def get_observation_model_parameters(self) -> np.ndarray:
        """Get the concentrations.

        Returns
        -------
        concentration : np.ndarray
            Concentration of each state and channel.
            Shape is (n_states, n_channels).
        """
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
        self.keras_model.obs_model.concentration.assign(
            concentration, update_initializer
        )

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
        """Get the number of trainable parameters in the generative model.

        Returns
        -------
        n_params : int
            Number of trainable concentrations, transition probabilities and
            initial state probabilities.
        """
        c = self.config
        return (
            int(c.learn_concentration) * c.n_states * c.n_channels
            + int(c.learn_trans_prob) * c.n_states * (c.n_states - 1)
            + int(c.learn_initial_state_probs) * (c.n_states - 1)
        )

    def _estimate_parameters(self, samples: List[np.ndarray]) -> np.ndarray:
        """Maximum likelihood concentrations of each state's samples."""
        c = self.config
        concentration = np.empty((c.n_states, c.n_channels))
        for k, x in enumerate(samples):
            x = np.asarray(x, dtype=float).reshape(-1, c.n_channels)
            if not np.isfinite(x).all() or np.any(x < 0) or np.any(x.sum(-1) <= 0):
                raise ValueError("Invalid compositional data.")
            x = np.clip(x, 1e-9, 1)
            x /= x.sum(-1, keepdims=True)
            mean = x.mean(0)
            var = np.maximum((x**2).mean(0) - mean**2, 1e-10)
            log_mean = np.log(x).mean(0)

            # Start from the method of moments estimate
            precision = max(np.mean(mean * (1 - mean) / var - 1), 1e-2)
            start = np.maximum(mean * precision, 1e-3)

            def objective(log_c):
                value = np.exp(log_c)
                ll = (
                    gammaln(value.sum())
                    - gammaln(value).sum()
                    + ((value - 1) * log_mean).sum()
                )
                gradient = (digamma(value.sum()) - digamma(value) + log_mean) * value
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
        return concentration

    def _set_estimated_parameters(self, parameters: np.ndarray) -> None:
        if self.config.learn_concentration:
            self.set_concentration(parameters)
