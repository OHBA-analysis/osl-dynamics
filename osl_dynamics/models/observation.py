"""Methods shared by models with the same observation model."""

import logging
from typing import Tuple

import numpy as np

import osl_dynamics.data.tf as dtf
from osl_dynamics.inference import regularizers

_logger = logging.getLogger("osl-dynamics")


class MVNMixin:
    """Methods for models whose network has an :code:`MVNLayer` called
    :code:`obs_model`."""

    # Does set_regularizers set a prior on the covariances?
    _covariances_prior = True

    def get_means(self) -> np.ndarray:
        """Means. Shape is (n_states, n_channels)."""
        return self.network.obs_model.means.value().numpy()

    def get_covariances(self) -> np.ndarray:
        """Covariances. Shape is (n_states, n_channels, n_channels)."""
        return self.network.obs_model.covariances.value().numpy()

    def get_observation_model_parameters(self) -> Tuple[np.ndarray, np.ndarray]:
        """Means and covariances."""
        return self.get_means(), self.get_covariances()

    def set_means(self, means: np.ndarray, update_initializer: bool = True) -> None:
        """Set the means.

        Parameters
        ----------
        means : np.ndarray
            Means. Shape is (n_states, n_channels).
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.network.obs_model.means.assign(means, update_initializer)

    def set_covariances(
        self, covariances: np.ndarray, update_initializer: bool = True
    ) -> None:
        """Set the covariances.

        Parameters
        ----------
        covariances : np.ndarray
            Covariances. Shape is (n_states, n_channels, n_channels). If the
            model has diagonal covariances, the diagonal is used.
        update_initializer : bool, optional
            Should we use this value when the model is reset?
        """
        self.network.obs_model.covariances.assign(covariances, update_initializer)

    def set_observation_model_parameters(
        self, parameters: Tuple[np.ndarray, np.ndarray], update_initializer: bool = True
    ) -> None:
        """Set the means and covariances.

        Parameters
        ----------
        parameters : tuple
            Means and covariances.
        update_initializer : bool, optional
            Should we use these values when the model is reset?
        """
        self.set_means(parameters[0], update_initializer)
        self.set_covariances(parameters[1], update_initializer)

    def set_regularizers(self, training_data) -> None:
        """Set regularizers for the means and covariances from the data.

        A multivariate normal prior is applied to the means with :code:`mu=0`,
        :code:`sigma=diag((range/2)**2)`. If
        :code:`config.diagonal_covariances=True`, a log-normal prior is applied
        to the diagonal of the covariances with :code:`mu=0`,
        :code:`sigma=sqrt(log(2*range))`, otherwise an inverse Wishart prior is
        applied to the covariances with :code:`nu=n_channels-1+0.1` and
        :code:`psi=diag(range)`. :code:`range` is the range of each channel in
        the data.

        Parameters
        ----------
        training_data : osl_dynamics.data.Data or tf.data.Dataset
            Training data.
        """
        _logger.info("Setting regularizers")
        dataset = self.make_dataset(training_data, shuffle=False, concatenate=True)
        n_sequences, range_ = dtf.get_n_sequences_and_range(dataset)
        scale = self._static_loss_scale(n_sequences)
        n_channels = range_.shape[0]
        obs_model = self.network.obs_model

        if self.config.learn_means:
            obs_model.means.regularizer = regularizers.MultivariateNormal(
                np.zeros(n_channels, dtype=np.float32), np.diag((range_ / 2) ** 2), scale
            )

        if self.config.learn_covariances and self._covariances_prior:
            if self.config.diagonal_covariances:
                obs_model.covariances.regularizer = regularizers.LogNormal(
                    np.zeros(n_channels, dtype=np.float32),
                    np.sqrt(np.log(2 * range_)),
                    scale,
                )
            else:
                obs_model.covariances.regularizer = regularizers.InverseWishart(
                    n_channels - 1 + 0.1, np.diag(range_), scale
                )

        self._retrace()
