"""Implementation of the Fisher kernel for prediction studies.

See the :doc:`HMM description </user_guide/models/hmm>` for further details.

Examples
--------
`Example script <https://github.com/OHBA-analysis/osl-dynamics/blob/main\
/examples/simulation/hmm_hmm-mvn_fisher-kernel.py>`_ applying the Fisher kernel
to simulated HMM data.
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np

from osl_dynamics.utils.progress import progress

_logger = logging.getLogger("osl-dynamics")


class FisherKernel:
    """Class for computing the Fisher kernel matrix given a generative model.

    Parameters
    ----------
    model : osl-dynamics model
        Model. Currently only the :code:`HMM`, :code:`DyNeMo` and
        :code:`M-DyNeMo` are implemented.
    """

    def __init__(self, model):
        compatible_models = ["HMM", "DyNeMo", "M-DyNeMo"]
        if model.config.model_name not in compatible_models:
            raise NotImplementedError(
                f"{model.config.model_name} was not found."
                f"Options are {compatible_models}."
            )
        self.model = model

    def get_features(self, dataset, batch_size: Optional[int] = None) -> np.ndarray:
        """Get the Fisher features.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data
            Data.
        batch_size : int, optional
            Batch size. If :code:`None`, we use :code:`model.config.batch_size`.

        Returns
        -------
        features : np.ndarray
            Fisher kernel matrix. Shape is (n_sessions, n_features).
        """

        n_sessions = dataset.n_sessions
        if batch_size is not None:
            self.model.config.batch_size = batch_size

        dataset = self.model.make_dataset(
            dataset,
            concatenate=False,
            shuffle=False,
        )

        # Initialize list to hold features for each session
        features = []
        for i in progress(range(n_sessions), desc="Calculating Fisher features"):
            # Initialize dictionary for holding gradients
            d_model = dict()

            if self.model.config.model_name == "HMM":
                d_model["d_initial_distribution"] = []
                d_model["d_trans_prob"] = []

            # Gradients with respect to the generative model parameters
            for name in self._generative_variables():
                d_model[name] = []

            # Loop over data for each session
            for inputs in dataset[i]:
                if self.model.config.model_name == "HMM":
                    outputs = self.model.network.infer(inputs, ("gamma", "xi"))
                    gamma = outputs["gamma"]
                    xi = outputs["xi"]
                    d_initial_distribution, d_trans_prob = self._d_HMM(gamma, xi)
                    d_model["d_initial_distribution"].append(d_initial_distribution)
                    d_model["d_trans_prob"].append(d_trans_prob)

                gradients = self._get_tf_gradients(inputs)

                for name in d_model.keys():
                    if name == "d_initial_distribution" or name == "d_trans_prob":
                        continue
                    d_model[name].append(gradients[name])

            # Concatenate the flattened gradients
            session_features = np.concatenate(
                [np.sum(grad, axis=0).flatten() for grad in d_model.values()]
            )
            features.append(session_features)

        features = np.array(features)  # shape=(n_sessions, n_features)

        # Normalize the features to l2-norm of 1
        features_l2_norm = np.sqrt(np.sum(np.square(features), axis=-1, keepdims=True))
        features /= features_l2_norm
        return features

    def get_kernel_matrix(
        self, dataset, batch_size: Optional[int] = None
    ) -> np.ndarray:
        """Get the Fisher kernel matrix.

        Parameters
        ----------
        dataset : osl_dynamics.data.Data
            Data.
        batch_size : int, optional
            Batch size. If :code:`None`, we use :code:`model.config.batch_size`.

        Returns
        -------
        kernel_matrix : np.ndarray
            Fisher kernel matrix. Shape is (n_sessions, n_sessions).
        """
        _logger.info("Calculating Fisher kernel matrix")

        features = self.get_features(dataset, batch_size=batch_size)

        # Compute the kernel matrix with inner product
        kernel_matrix = features @ features.T

        return kernel_matrix

    def _d_HMM(
        self, gamma: np.ndarray, xi: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get the derivative of free energy with respect to
        transition probability, initial distribution of HMM.

        Parameters
        ----------
        gamma : np.ndarray
            Marginal posterior distribution of hidden states given the data.
            Shape is (batch_size, sequence_length, n_states).
        xi : np.ndarray
            Joint posterior distribution of hidden states given the data.
            Shape is (batch_size, sequence_length-1, n_states, n_states).

        Returns
        -------
        d_initial_distribution : np.ndarray
            Derivative of free energy with respect to the initial distribution.
            Shape is (n_states,).
        d_trans_prob : np.ndarray
            Derivative of free energy with respect to the transition
            probability. Shape is (n_states, n_states).
        """
        initial_distribution = self.model.get_initial_state_probs()
        initial_distribution = np.maximum(initial_distribution, 1e-6)
        initial_distribution /= np.sum(initial_distribution)

        trans_prob = self.model.get_trans_prob()

        trans_prob = np.maximum(trans_prob, 1e-6)
        trans_prob /= np.sum(trans_prob, axis=1, keepdims=True)

        d_initial_distribution = np.mean(gamma[:, 0] / initial_distribution, axis=0)
        d_trans_prob = np.mean(np.sum(xi / trans_prob, axis=1), axis=0)

        return d_initial_distribution, d_trans_prob

    def _generative_variables(self) -> Dict:
        """Trainable variables of the generative model, keyed by path."""
        if hasattr(self.model, "network"):
            variables = self.model.network.obs_model.trainable_variables
            return {v.path: v for v in variables}

        # Legacy models
        variables = {}
        for var in self.model.trainable_weights:
            name = var.name
            if "inference" in name:
                continue
            if any(key in name for key in ["mod", "alpha", "gamma", "means", "covs", "stds", "fcs"]):
                variables[name] = var
        return variables

    def _get_tf_gradients(self, inputs) -> Dict:
        """Gradient of the loss with respect to the generative model parameters.

        Parameters
        ----------
        inputs : dict
            Batch.

        Returns
        -------
        gradients : dict
            Gradient for each variable in :code:`_generative_variables`.
        """
        import tensorflow as tf  # avoid slow imports

        variables = self._generative_variables()
        if hasattr(self.model, "network"):
            network = self.model.network
            with tf.GradientTape() as tape:
                outputs = network(inputs, training=False)
                loss = tf.add_n([outputs[name] for name in network.loss_names])
        else:
            with tf.GradientTape() as tape:
                loss = self.model.model(inputs)
        return tape.gradient(loss, variables)
