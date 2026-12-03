r"""HMM with Integrated Variability Estimation (HIVE).

HIVE extends the :mod:`HMM <osl_dynamics.models.hmm>` to model the
variability between sessions (e.g. subjects, scanners or sites). The states
and the transition probability matrix are shared by all sessions, but each
session, :math:`n`, has its own state means and covariances:

.. math::
    p(x_t | s_t = k, n) = \mathcal{N}(m^{(n)}_k, C^{(n)}_k).

The session-specific means and covariances are the group-level ones plus a
deviation, which is calculated from an embedding vector learned for each
session. Sessions with similar networks have similar embeddings
(:meth:`~osl_dynamics.models.hive.Model.get_session_embeddings`).

HIVE is trained as the HMM is. The data needs a session ID label and
:meth:`~osl_dynamics.models.hive.Model.set_regularizers` must be called
before training.

See the :doc:`documentation </user_guide/models/hive>` for a full description
of this model.

References
----------
- R Huang, C Gohil, M W Woolrich, Modelling variability in functional brain
  networks using embeddings. `Imaging Neuroscience, 2026
  <https://doi.org/10.1162/IMAG.a.1188>`_.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import SessionMVNLayer
from osl_dynamics.models.base.configs import (
    ConfigBase,
    KLAnnealingConfig,
    MVNConfig,
    MarkovConfig,
    SessionConfig,
    document_parameters,
)
from osl_dynamics.models.base.markov import (
    MarkovKerasModelBase,
    MarkovModelBase,
)
from osl_dynamics.models.base.observation import SessionMVNMixin


@document_parameters
@dataclass
class Config(ConfigBase, MarkovConfig, KLAnnealingConfig, SessionConfig, MVNConfig):
    """Settings for HIVE.

    The default initialization is :code:`init_method='random_state_time_course'`
    with :code:`n_init=3` and :code:`n_init_epochs=1`.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_states : int
        Number of states.
    n_channels : int
        Number of channels.
    sequence_length : int
        Length of the sequences passed to the model.
    """

    model_name: str = "HIVE"

    init_method: str = "random_state_time_course"
    n_init: int = 3
    n_init_epochs: int = 1

    def __post_init__(self) -> None:
        self.load_arrays()
        self.validate_mvn_parameters()
        self.validate_markov_parameters()
        self.validate_dimension_parameters()
        self.validate_training_parameters()
        self.validate_session_parameters()
        self.validate_kl_annealing_parameters()


class KerasModel(MarkovKerasModelBase):
    """Keras model for HIVE.

    The observation model has session-specific means and covariances. The
    KL loss is the KL divergence of the magnitudes of the session deviations.

    Parameters
    ----------
    config : osl_dynamics.models.hive.Config
    """

    loss_names = ("nll_loss", "kl_loss")
    jit_compile_setting = False
    session_inputs = True

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.obs_model = SessionMVNLayer(
            config.n_states, **config.session_mvn_kwargs(), name="obs_model"
        )

    def log_likelihood(self, inputs: dict) -> tf.Tensor:
        """Log-likelihood of each state with the session-specific parameters.

        Parameters
        ----------
        inputs : dict
            Batch with :code:`data` and :code:`session_id`.

        Returns
        -------
        log_likelihood : tf.Tensor
            Shape is (batch_size, sequence_length, n_states).
        """
        return self._log_likelihood_and_kl(inputs, training=False)[0]

    def _log_likelihood_and_kl(
        self, inputs: dict, training: bool
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Log-likelihood of each state and the KL loss of the deviations."""
        means, covariances, kl = self.obs_model.batch_parameters(inputs, training)
        return ops.mvn_log_prob_per_state(inputs["data"], means, covariances), kl

    def call(self, inputs: dict, training: bool = False) -> dict:
        ll, kl = self._log_likelihood_and_kl(inputs, training)
        outputs = self.markov_outputs(ll)
        outputs["kl_loss"] = self.anneal(kl, training)
        return outputs


class Model(SessionMVNMixin, MarkovModelBase):
    """HMM with Integrated Variability Estimation.

    See :mod:`osl_dynamics.models.hive` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.hive.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.set_regularizers(data)
        model.train(data)
        gamma = model.get_gamma(data)
        embeddings = model.get_session_embeddings()
    """

    config_type = Config
    keras_model_type = KerasModel

    def get_log_likelihood(self, x: Union[np.ndarray, tf.Tensor]) -> np.ndarray:
        """Log-likelihood of each state with the group parameters.

        Parameters
        ----------
        x : np.ndarray
            Data. Shape is (batch_size, sequence_length, n_channels).

        Returns
        -------
        log_likelihood : np.ndarray
            Shape is (batch_size, sequence_length, n_states).
        """
        obs_model = self.keras_model.obs_model
        return ops.mvn_log_prob_per_state(
            tf.convert_to_tensor(x, dtype=tf.float32),
            obs_model.means.value(),
            obs_model.covariances.value(),
        ).numpy()

    def _schedules(
        self,
        learning_rate: Optional[float],
        learning_rate_decay: Optional[float],
        kl_annealing: Optional[bool] = None,
        n_kl_annealing_epochs: Optional[int] = None,
    ) -> Dict[str, Tuple[tf.Variable, Callable]]:
        """Values to set at the start of each epoch in :code:`fit`.

        :code:`kl_annealing` and :code:`n_kl_annealing_epochs` override the
        config.
        """
        values = super()._schedules(learning_rate, learning_rate_decay)
        values["kl_factor"] = self._kl_factor_schedule(
            self._n_kl_annealing_epochs(kl_annealing, n_kl_annealing_epochs)
        )
        return values
