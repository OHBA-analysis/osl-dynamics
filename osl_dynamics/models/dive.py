r"""DyNeMo with Integrated Variability Estimation (DIVE).

DIVE extends :mod:`DyNeMo <osl_dynamics.models.dynemo>` to model the
variability between sessions, as :mod:`HIVE <osl_dynamics.models.hive>` does
for the HMM. The mixing coefficients are inferred as in DyNeMo, but each
session has its own mode means and covariances: the group-level ones plus a
deviation, which is calculated from an embedding vector learned for each
session (:meth:`~osl_dynamics.models.dive.Model.get_session_embeddings`).

The data needs a session ID label and
:meth:`~osl_dynamics.models.dive.Model.set_regularizers` must be called
before training. See the :doc:`HIVE documentation </user_guide/models/hive>`
for a description of the embeddings.
"""

from dataclasses import dataclass
from typing import Tuple

import tensorflow as tf

from osl_dynamics.inference import ops
from osl_dynamics.inference.layers import SessionMVNLayer
from osl_dynamics.models import dynemo
from osl_dynamics.models.base.configs import (
    SessionConfig,
    document_parameters,
)
from osl_dynamics.models.base.observation import SessionMVNMixin
from osl_dynamics.models.base.variational import VariationalModelBase


@document_parameters
@dataclass
class Config(dynemo.Config, SessionConfig):
    """Settings for DIVE.

    The default initialization is :code:`init_method='random_subset'`
    with :code:`n_init=5` and :code:`n_init_epochs=2`.

    Parameters
    ----------
    model_name : str, optional
        Model name.
    n_modes : int
        Number of modes.
    n_channels : int
        Number of channels.
    sequence_length : int
        Length of the sequences passed to the model.
    """

    model_name: str = "DIVE"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.validate_session_parameters()


class KerasModel(dynemo.KerasModel):
    """Keras model for DIVE.

    The observation model has session-specific means and covariances. The KL
    divergence of the magnitudes of the session deviations is added to the
    KL loss.

    Parameters
    ----------
    config : osl_dynamics.models.dive.Config
    """

    session_inputs = True

    def make_obs_model(self) -> SessionMVNLayer:
        config = self.config
        return SessionMVNLayer(
            config.n_modes, **config.session_mvn_kwargs(), name="obs_model"
        )

    def _log_likelihood_and_kl(
        self, inputs: dict, alpha: tf.Tensor, training: bool
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        means, covariances, kl = self.obs_model.batch_parameters(inputs, training)
        m = tf.einsum("btj,bjc->btc", alpha, means)
        C = tf.einsum("btj,bjkl->btkl", alpha, covariances)
        return ops.mvn_log_prob(inputs["data"], m, C), kl


class Model(SessionMVNMixin, VariationalModelBase):
    """DyNeMo with Integrated Variability Estimation.

    See :mod:`osl_dynamics.models.dive` for a description of the model.

    Parameters
    ----------
    config : osl_dynamics.models.dive.Config
        Settings of the model.

    Examples
    --------
    Train the model and get the inferred parameters::

        model = Model(config)
        model.set_regularizers(data)
        model.train(data)
        alpha = model.get_alpha(data)
        embeddings = model.get_session_embeddings()
    """

    config_type = Config
    keras_model_type = KerasModel

    _supports_nfindr_initialization = True
