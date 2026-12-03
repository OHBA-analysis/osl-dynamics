"""Wrapper functions for use in the config API.

All of the functions in this module can be listed in the config passed to
:code:`osl_dynamics.run_pipeline`.

All wrapper functions have the structure::

    func(data, output_dir, **kwargs)

where:

- :code:`data` is an :code:`osl_dynamics.data.Data` object.
- :code:`output_dir` is the path to save output to.
- :code:`kwargs` are keyword arguments for function specific options.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

from osl_dynamics.utils import array_ops
from osl_dynamics.utils.misc import (
    load,
    override_dict_defaults,
    save,
)

_logger = logging.getLogger("osl-dynamics")


def load_data(
    inputs: str, kwargs: Optional[dict] = None, prepare: Optional[dict] = None
):
    """Load and prepare data.

    Parameters
    ----------
    inputs : str
        Path to directory containing :code:`npy` files.
    kwargs : dict, optional
        Keyword arguments to pass to the :class:`osl_dynamics.data.Data` class.
        Useful keyword arguments to pass are :code:`sampling_frequency`,
        :code:`parcellation_file`.
    prepare : dict, optional
        Methods dict to pass to the prepare method. See docstring for
        :class:`osl_dynamics.data.Data`.

    Returns
    -------
    data : osl_dynamics.data.Data
        Data object.
    """
    from osl_dynamics.data import Data

    kwargs = {} if kwargs is None else kwargs
    prepare = {} if prepare is None else prepare

    data = Data(inputs, **kwargs)
    data.prepare(prepare)
    return data


def train_hmm(
    data,
    output_dir: str,
    config_kwargs: dict,
    init_kwargs: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    save_inf_params: bool = True,
) -> None:
    """Train a :mod:`Hidden Markov Model <osl_dynamics.models.hmm>`.

    This function will:

    1. Build an :code:`hmm.Model` object.
    2. Initialize the parameters of the model using
       the method set by :code:`init_method` in the config
       (:code:`Model.initialization`).
    3. Perform full training.
    4. Save the inferred parameters (state probabilities, means and covariances)
       if :code:`save_inf_params=True`.

    This function will create two directories:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.
      This directory is only created if :code:`save_inf_params=True`.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object for training the model.
    output_dir : str
        Path to output directory.
    config_kwargs : dict
        Keyword arguments to pass to :class:`osl_dynamics.models.hmm.Config`.
        Defaults to::

            {'sequence_length': 200,
             'batch_size': 256,
             'learning_rate': 0.01,
             'n_epochs': 20}.
    init_kwargs : dict, optional
        Keyword arguments to pass to
        the initialization method (:code:`Model.initialization`).
        Defaults to::

            {'n_init': 5, 'n_epochs': 2}.
    fit_kwargs : dict, optional
        Keyword arguments to pass to the :code:`Model.fit`. No defaults.
    save_inf_params : bool, optional
        Should we save the inferred parameters?
    """
    if data is None:
        raise ValueError("data must be passed.")

    from osl_dynamics.models import hmm

    init_kwargs = {} if init_kwargs is None else init_kwargs
    fit_kwargs = {} if fit_kwargs is None else fit_kwargs

    # Directories
    model_dir = output_dir + "/model"

    # Create the model object
    _logger.info("Building model")
    default_config_kwargs = {
        "n_channels": data.n_channels,
        "sequence_length": 200,
        "batch_size": 256,
        "learning_rate": 0.01,
        "n_epochs": 20,
    }
    config_kwargs = override_dict_defaults(default_config_kwargs, config_kwargs)
    _logger.info(f"Using config_kwargs: {config_kwargs}")
    config = hmm.Config(**config_kwargs)
    model = hmm.Model(config)
    model.summary()

    # Initialization
    default_init_kwargs = {"n_init": 5, "n_epochs": 2}
    init_kwargs = override_dict_defaults(default_init_kwargs, init_kwargs)
    _logger.info(f"Using init_kwargs: {init_kwargs}")
    init_history = model.initialization(data, **init_kwargs)

    # Training
    history = model.fit(data, **fit_kwargs)

    # Get the variational free energy
    history["free_energy"] = model.free_energy(data)

    # Save trained model
    _logger.info(f"Saving model to: {model_dir}")
    model.save(model_dir)
    save(f"{model_dir}/init_history.pkl", init_history)
    save(f"{model_dir}/history.pkl", history)

    if save_inf_params:
        # Make output directory
        inf_params_dir = output_dir + "/inf_params"
        os.makedirs(inf_params_dir, exist_ok=True)

        # Get the inferred parameters
        gamma = model.get_gamma(data)
        means = model.get_means()
        covs = model.get_covariances()
        initial_state_probs = model.get_initial_state_probs()
        trans_prob = model.get_trans_prob()

        # Save inferred parameters
        save(f"{inf_params_dir}/alp.pkl", gamma)
        save(f"{inf_params_dir}/means.npy", means)
        save(f"{inf_params_dir}/covs.npy", covs)
        save(f"{inf_params_dir}/initial_state_probs.npy", initial_state_probs)
        save(f"{inf_params_dir}/trans_prob.npy", trans_prob)


def train_dynemo(
    data,
    output_dir: str,
    config_kwargs: dict,
    init_kwargs: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    save_inf_params: bool = True,
) -> None:
    """Train :mod:`DyNeMo <osl_dynamics.models.dynemo>`.

    This function will:

    1. Build a :code:`dynemo.Model` object.
    2. Initialize the parameters of the model using
       the method set by :code:`init_method` in the config
       (:code:`Model.initialization`).
    3. Perform full training.
    4. Save the inferred parameters (mode mixing coefficients, means and
       covariances) if :code:`save_inf_params=True`.

    This function will create two directories:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object for training the model.
    output_dir : str
        Path to output directory.
    config_kwargs : dict
        Keyword arguments to pass to :class:`osl_dynamics.models.dynemo.Config`.
        Defaults to::

            {'n_channels': data.n_channels.
             'sequence_length': 200,
             'inference_n_units': 64,
             'inference_normalization': 'layer',
             'model_n_units': 64,
             'model_normalization': 'layer',
             'learn_alpha_temperature': True,
             'initial_alpha_temperature': 1.0,
             'kl_annealing': True,
             'kl_annealing_curve': 'tanh',
             'kl_annealing_sharpness': 10,
             'n_kl_annealing_epochs': 20,
             'batch_size': 128,
             'learning_rate': 0.01,
             'learning_rate_decay': 0.1,
             'n_epochs': 40}
    init_kwargs : dict, optional
        Keyword arguments to pass to the initialization method
        (:code:`config_kwargs['init_method']`, see :code:`Model.initialization`).
        Defaults to::

            {'n_init': 5, 'n_epochs': 2, 'take': 1}.
    fit_kwargs : dict, optional
        Keyword arguments to pass to the :code:`Model.fit`.
    save_inf_params : bool, optional
        Should we save the inferred parameters?
    """

    init_kwargs = {} if init_kwargs is None else init_kwargs
    fit_kwargs = {} if fit_kwargs is None else fit_kwargs

    if data is None:
        raise ValueError("data must be passed.")

    from osl_dynamics.models import dynemo

    # Directories
    model_dir = output_dir + "/model"
    inf_params_dir = output_dir + "/inf_params"

    # Create the model object
    _logger.info("Building model")
    default_config_kwargs = {
        "n_channels": data.n_channels,
        "sequence_length": 200,
        "inference_n_units": 64,
        "inference_normalization": "layer",
        "model_n_units": 64,
        "model_normalization": "layer",
        "learn_alpha_temperature": True,
        "initial_alpha_temperature": 1.0,
        "kl_annealing": True,
        "kl_annealing_curve": "tanh",
        "kl_annealing_sharpness": 10,
        "n_kl_annealing_epochs": 20,
        "batch_size": 128,
        "learning_rate": 0.01,
        "learning_rate_decay": 0.1,
        "n_epochs": 40,
    }
    config_kwargs = override_dict_defaults(default_config_kwargs, config_kwargs)
    _logger.info(f"Using config_kwargs: {config_kwargs}")
    config = dynemo.Config(**config_kwargs)
    model = dynemo.Model(config)
    model.summary()

    # Set regularizers
    model.set_regularizers(data)

    # Initialization
    default_init_kwargs = {"n_init": 5, "n_epochs": 2, "take": 1}
    init_kwargs = override_dict_defaults(default_init_kwargs, init_kwargs)
    _logger.info(f"Using init_kwargs: {init_kwargs}")
    init_history = model.initialization(data, **init_kwargs)

    # Keyword arguments for the fit method
    default_fit_kwargs = {}
    fit_kwargs = override_dict_defaults(default_fit_kwargs, fit_kwargs)
    _logger.info(f"Using fit_kwargs: {fit_kwargs}")

    # Training
    history = model.fit(data, **fit_kwargs)

    # Add free energy to the history object
    history["free_energy"] = history["loss"][-1]

    # Save trained model
    _logger.info(f"Saving model to: {model_dir}")
    model.save(model_dir)
    save(f"{model_dir}/init_history.pkl", init_history)
    save(f"{model_dir}/history.pkl", history)

    if save_inf_params:
        os.makedirs(inf_params_dir, exist_ok=True)

        # Get the inferred parameters
        alpha = model.get_alpha(data)
        means = model.get_means()
        covs = model.get_covariances()

        # Save inferred parameters
        save(f"{inf_params_dir}/alp.pkl", alpha)
        save(f"{inf_params_dir}/means.npy", means)
        save(f"{inf_params_dir}/covs.npy", covs)


def train_mdynemo(
    data,
    output_dir: str,
    config_kwargs: dict,
    init_kwargs: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    corrs_init_kwargs: Optional[dict] = None,
    save_inf_params: bool = True,
) -> None:
    """Train :mod:`M-DyNeMo <osl_dynamics.models.mdynemo>`. This function will:

    1. Build an :code:`mdynemo.Model` object.
    2. Initialize the mode correlations using sliding window and KMeans.
    3. Initialize the parameters of the model using
       the method set by :code:`init_method` in the config
       (:code:`Model.initialization`).
    4. Perform full training.
    5. Save the inferred parameters (mode time courses, means, stds and corrs)
       if :code:`save_inf_params=True`.

    This function will create two directories:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object for training the model.
    output_dir : str
        Path to output directory.
    config_kwargs : dict
        Keyword arguments to pass to :class:`osl_dynamics.models.mdynemo.Config`.
        Defaults to::

            {
                'n_channels': data.n_channels,
                'sequence_length': 200,
                'inference_n_units': 64,
                'inference_normalization': 'layer',
                'model_n_units': 64,
                'model_normalization': 'layer',
                'kl_annealing': True,
                'kl_annealing_curve': 'tanh',
                'kl_annealing_sharpness': 10,
                'n_kl_annealing_epochs': 20,
                'batch_size': 128,
                'learning_rate': 0.01,
                'learning_rate_decay': 0.1,
                'n_epochs': 40,
            }.
    init_kwargs : dict, optional
        Keyword arguments to pass to the initialization method
        (:code:`Model.initialization`).
        Defaults to::

            {'n_init': 5, 'n_epochs': 5, 'take': 1}.
    fit_kwargs : dict, optional
        Keyword arguments to pass to the :code:`Model.fit`.
    corrs_init_kwargs : dict, optional
        Keyword arguments to pass to the mode correlations
        initialization. Defaults to::

            {
                'window_length': data.sampling_frequency * 2,
                'step_size': data.sampling_frequency // 25,
                'random_state': None,
                'n_init': 'auto',
                'init': 'k-means++',
            }.
    save_inf_params : bool, optional
        Should we save the inferred parameters?
    """
    if data is None:
        raise ValueError("data must be passed.")

    from osl_dynamics.models import mdynemo
    from osl_dynamics.analysis import connectivity
    from sklearn.cluster import KMeans

    init_kwargs = {} if init_kwargs is None else init_kwargs
    fit_kwargs = {} if fit_kwargs is None else fit_kwargs
    corrs_init_kwargs = {} if corrs_init_kwargs is None else corrs_init_kwargs

    # Directories
    model_dir = output_dir + "/model"
    inf_params_dir = output_dir + "/inf_params"

    _logger.info("Building model")
    default_config_kwargs = {
        "n_channels": data.n_channels,
        "sequence_length": 200,
        "inference_n_units": 64,
        "inference_normalization": "layer",
        "model_n_units": 64,
        "model_normalization": "layer",
        "kl_annealing": True,
        "kl_annealing_curve": "tanh",
        "kl_annealing_sharpness": 10,
        "n_kl_annealing_epochs": 20,
        "batch_size": 128,
        "learning_rate": 0.01,
        "learning_rate_decay": 0.1,
        "n_epochs": 40,
    }
    config_kwargs = override_dict_defaults(default_config_kwargs, config_kwargs)
    _logger.info(f"Using config_kwargs: {config_kwargs}")
    config = mdynemo.Config(**config_kwargs)
    if getattr(data, "pca_components", None) is not None:
        config.pca_components = data.pca_components
    if config.pca_components.shape != (config.n_channels, config.n_channels):
        raise ValueError(
            "M-DyNeMo needs data prepared with PCA that keeps every component "
            "(n_pca_components equal to the number of channels) or without PCA."
        )

    # KMeans to initialize corrs
    _logger.info("Initializing corrs")
    default_corrs_init_kwargs = {
        "window_length": data.sampling_frequency * 2,
        "step_size": data.sampling_frequency // 25,
        "random_state": None,
        "n_init": "auto",
        "init": "k-means++",
    }
    corrs_init_kwargs = override_dict_defaults(
        default_corrs_init_kwargs, corrs_init_kwargs
    )
    _logger.info(f"Using corrs_init_kwargs: {corrs_init_kwargs}")
    tv_corr = connectivity.sliding_window_connectivity(
        data.time_series(),
        window_length=corrs_init_kwargs["window_length"],
        step_size=corrs_init_kwargs["step_size"],
        conn_type="corr",
        concatenate=True,
        n_jobs=data.n_jobs,
    )
    tv_corr = np.reshape(tv_corr, (tv_corr.shape[0], -1))
    kmeans = KMeans(
        n_clusters=config.n_correlation_modes,
        n_init=corrs_init_kwargs["n_init"],
        init=corrs_init_kwargs["init"],
        random_state=corrs_init_kwargs["random_state"],
    ).fit(tv_corr)
    initial_corrs = kmeans.cluster_centers_.reshape(
        config.n_correlation_modes, data.n_channels, data.n_channels
    )
    initial_corrs = array_ops.cov2corr(initial_corrs)
    config.initial_correlations = (
        config.pca_components @ initial_corrs @ config.pca_components.T
    )

    model = mdynemo.Model(config)
    model.summary()

    # Initialization
    default_init_kwargs = {"n_init": 5, "n_epochs": 5, "take": 1}
    init_kwargs = override_dict_defaults(default_init_kwargs, init_kwargs)
    _logger.info(f"Using init_kwargs: {init_kwargs}")
    init_history = model.initialization(data, **init_kwargs)

    # Keyword arguments for the fit method
    default_fit_kwargs = {}
    fit_kwargs = override_dict_defaults(default_fit_kwargs, fit_kwargs)
    _logger.info(f"Using fit_kwargs: {fit_kwargs}")

    # Training
    history = model.fit(data, **fit_kwargs)

    # Add free energy to the history object
    history["free_energy"] = model.free_energy(data)

    # Save trained model
    model.save(model_dir)
    save(f"{model_dir}/init_history.pkl", init_history)
    save(f"{model_dir}/history.pkl", history)

    if save_inf_params:
        del model
        model = mdynemo.Model.load(model_dir)
        os.makedirs(inf_params_dir, exist_ok=True)

        # Get the inferred parameters
        alpha, beta = model.get_alpha(data)
        means = model.get_means()
        stds = model.get_standard_deviations()
        corrs = model.get_correlations()

        save(f"{inf_params_dir}/alp.pkl", alpha)
        save(f"{inf_params_dir}/bet.pkl", beta)
        save(f"{inf_params_dir}/means.npy", means)
        save(f"{inf_params_dir}/stds.npy", stds)
        save(f"{inf_params_dir}/corrs.npy", corrs)


def train_hive(
    data,
    output_dir: str,
    config_kwargs: dict,
    init_kwargs: Optional[dict] = None,
    fit_kwargs: Optional[dict] = None,
    save_inf_params: bool = True,
) -> None:
    """Train a :mod:`HIVE Model <osl_dynamics.models.hive>`.

    This function will:

    1. Build an :code:`hive.Model` object.
    2. Initialize the parameters of the HIVE model using
       the method set by :code:`init_method` in the config
       (:code:`Model.initialization`).
    3. Perform full training.
    4. Save the inferred parameters (state probabilities, means,
       covariances and embeddings) if :code:`save_inf_params=True`.

    This function will create two directories:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.
      This directory is only created if :code:`save_inf_params=True`.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object for training the model.
    output_dir : str
        Path to output directory.
    config_kwargs : dict
        Keyword arguments to pass to :class:`osl_dynamics.models.hive.Config`.
        Defaults to::

            {
                'sequence_length': 200,
                'spatial_embeddings_dim': 2,
                'deviation_n_layers': 5,
                'deviation_n_units': 32,
                'deviation_activation': 'tanh',
                'deviation_normalization': 'layer',
                'deviation_regularizer': 'l1',
                'deviation_regularizer_factor': 10,
                'batch_size': 128,
                'learning_rate': 0.005,
                'learning_rate_decay': 0.1,
                'n_epochs': 30,
                'kl_annealing': True,
                'kl_annealing_curve': 'tanh',
                'kl_annealing_sharpness': 10,
                'n_kl_annealing_epochs': 15,
            }.
    init_kwargs : dict, optional
        Keyword arguments to pass to
        the initialization method (:code:`Model.initialization`).
        Defaults to::

            {'n_init': 10, 'n_epochs': 2}.
    fit_kwargs : dict, optional
        Keyword arguments to pass to the :code:`Model.fit`. No defaults.
    save_inf_params : bool, optional
        Should we save the inferred parameters?
    """
    if data is None:
        raise ValueError("data must be passed.")

    if not data.get_session_labels():
        data.add_session_labels("session_id", np.arange(data.n_sessions), "categorical")

    from osl_dynamics.models import hive

    init_kwargs = {} if init_kwargs is None else init_kwargs
    fit_kwargs = {} if fit_kwargs is None else fit_kwargs

    # Directories
    model_dir = output_dir + "/model"

    _logger.info("Building model")

    # HIVE config
    default_config_kwargs = {
        "n_channels": data.n_channels,
        "n_sessions": data.n_sessions,
        "sequence_length": 200,
        "spatial_embeddings_dim": 2,
        "deviation_n_layers": 5,
        "deviation_n_units": 32,
        "deviation_activation": "tanh",
        "deviation_normalization": "layer",
        "deviation_regularizer": "l1",
        "deviation_regularizer_factor": 10,
        "batch_size": 128,
        "learning_rate": 0.005,
        "learning_rate_decay": 0.1,
        "n_epochs": 30,
        "kl_annealing": True,
        "kl_annealing_curve": "tanh",
        "kl_annealing_sharpness": 10,
        "n_kl_annealing_epochs": 15,
        "session_labels": data.get_session_labels(),
    }
    config_kwargs = override_dict_defaults(default_config_kwargs, config_kwargs)

    default_init_kwargs = {"n_init": 10, "n_epochs": 2}
    init_kwargs = override_dict_defaults(default_init_kwargs, init_kwargs)

    # Initialize and train HIVE
    _logger.info(f"Using config_kwargs: {config_kwargs}")
    config = hive.Config(**config_kwargs)
    model = hive.Model(config)
    model.summary()

    # Set regularizers
    model.set_regularizers(data)

    # Set the initial deviation magnitudes
    model.set_deviation_parameters(data)

    # Initialize HIVE
    _logger.info(f"Using init_kwargs: {init_kwargs}")
    init_history = model.initialization(data, **init_kwargs)

    # Training
    history = model.fit(data, **fit_kwargs)

    # Get the variational free energy
    history["free_energy"] = model.free_energy(data)

    # Save trained model
    _logger.info(f"Saving model to: {model_dir}")
    model.save(model_dir)
    save(f"{model_dir}/init_history.pkl", init_history)
    save(f"{model_dir}/history.pkl", history)

    if save_inf_params:
        # Make output directory
        inf_params_dir = output_dir + "/inf_params"
        os.makedirs(inf_params_dir, exist_ok=True)

        # Get the inferred parameters
        gamma = model.get_gamma(data)
        means = model.get_means()
        covs = model.get_covariances()
        initial_state_probs = model.get_initial_state_probs()
        trans_prob = model.get_trans_prob()
        session_means = model.get_session_means()
        session_covs = model.get_session_covariances()
        summed_embeddings = model.get_session_embeddings()
        embedding_weights = model.get_label_embeddings()

        # Save inferred parameters
        save(f"{inf_params_dir}/alp.pkl", gamma)
        save(f"{inf_params_dir}/means.npy", means)
        save(f"{inf_params_dir}/covs.npy", covs)
        save(f"{inf_params_dir}/initial_state_probs.npy", initial_state_probs)
        save(f"{inf_params_dir}/trans_prob.npy", trans_prob)
        save(f"{inf_params_dir}/session_means.npy", session_means)
        save(f"{inf_params_dir}/session_covs.npy", session_covs)
        save(f"{inf_params_dir}/summed_embeddings.npy", summed_embeddings)
        save(f"{inf_params_dir}/embedding_weights.pkl", embedding_weights)


def get_inf_params(data, output_dir: str, observation_model_only: bool = False) -> None:
    """Get inferred alphas.

    This function expects a model has already been trained and the following
    directory to exist:

    - :code:`<output_dir>/model`, which contains the trained model.

    This function will create the following directory:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.
      For M-DyNeMo these are :code:`alp.pkl`, :code:`bet.pkl`,
      :code:`means.npy`, :code:`stds.npy` and :code:`corrs.npy`, as saved by
      :code:`train_mdynemo`.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    observation_model_only : bool, optional
        We we only want to get the observation model parameters?
    """
    # Make output directory
    inf_params_dir = output_dir + "/inf_params"
    os.makedirs(inf_params_dir, exist_ok=True)

    #  Load model
    from osl_dynamics.models import load

    model_dir = output_dir + "/model"
    model = load(model_dir)

    if model.config.model_name == "M-DyNeMo":
        if not observation_model_only:
            alpha, beta = model.get_alpha(data)
            save(f"{inf_params_dir}/alp.pkl", alpha)
            save(f"{inf_params_dir}/bet.pkl", beta)
        save(f"{inf_params_dir}/means.npy", model.get_means())
        save(f"{inf_params_dir}/stds.npy", model.get_standard_deviations())
        save(f"{inf_params_dir}/corrs.npy", model.get_correlations())
        return

    if observation_model_only:
        means = model.get_means()
        covs = model.get_covariances()
        save(f"{inf_params_dir}/means.npy", means)
        save(f"{inf_params_dir}/covs.npy", covs)

        if model.config.model_name == "HIVE":
            session_means = model.get_session_means()
            session_covs = model.get_session_covariances()
            summed_embeddings = model.get_session_embeddings()
            embedding_weights = model.get_label_embeddings()
            save(f"{inf_params_dir}/session_means.npy", session_means)
            save(f"{inf_params_dir}/session_covs.npy", session_covs)
            save(f"{inf_params_dir}/summed_embeddings.npy", summed_embeddings)
            save(f"{inf_params_dir}/embedding_weights.pkl", embedding_weights)
    else:
        if model.config.model_name == "HIVE" and not data.get_session_labels():
            data.add_session_labels(
                "session_id", np.arange(data.n_sessions), "categorical"
            )

        if hasattr(model, "get_gamma"):
            alpha = model.get_gamma(data)
        else:
            alpha = model.get_alpha(data)
        means = model.get_means()
        covs = model.get_covariances()
        save(f"{inf_params_dir}/alp.pkl", alpha)
        save(f"{inf_params_dir}/means.npy", means)
        save(f"{inf_params_dir}/covs.npy", covs)

        if model.config.model_name in ["HMM", "HIVE"]:
            initial_state_probs = model.get_initial_state_probs()
            trans_prob = model.get_trans_prob()
            save(f"{inf_params_dir}/initial_state_probs.npy", initial_state_probs)
            save(f"{inf_params_dir}/trans_prob.npy", trans_prob)

        if model.config.model_name == "HIVE":
            session_means = model.get_session_means()
            session_covs = model.get_session_covariances()
            summed_embeddings = model.get_session_embeddings()
            embedding_weights = model.get_label_embeddings()
            save(f"{inf_params_dir}/session_means.npy", session_means)
            save(f"{inf_params_dir}/session_covs.npy", session_covs)
            save(f"{inf_params_dir}/summed_embeddings.npy", summed_embeddings)
            save(f"{inf_params_dir}/embedding_weights.pkl", embedding_weights)


def plot_power_maps_from_covariances(
    data,
    output_dir: str,
    parcellation_file: Optional[str] = None,
    power_save_kwargs: Optional[dict] = None,
) -> None:
    """Plot power maps calculated directly from the inferred covariances.

    This function expects a model has already been trained and the following
    directory to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will output files called :code:`covs_.png` which contain
    plots of the power map of each state/mode taken directly from the inferred
    covariance matrices. The files will be saved to
    :code:`<output_dir>/inf_params`.

    This function also expects the data to be prepared in the same script
    that this wrapper is called from.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    parcellation_file : str, optional
        Parcellation file used to parcellate the training data. If
        :code:`None`, we use :code:`data.parcellation_file`.
    power_save_kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.analysis.power.save`.
        Defaults to::

            {'filename': '<inf_params_dir>/covs_.png',
             'parcellation_file': data.parcellation_file,
             'plot_kwargs': {'symmetric_cbar': True}}
    """
    # Validation
    power_save_kwargs = {} if power_save_kwargs is None else power_save_kwargs

    if parcellation_file is None:
        if data is None or data.parcellation_file is None:
            raise ValueError(
                "parcellation_file must be passed or specified in the Data object."
            )
        else:
            parcellation_file = data.parcellation_file

    if hasattr(data, "n_embeddings"):
        n_embeddings = data.n_embeddings
    else:
        n_embeddings = 1

    if hasattr(data, "pca_components"):
        pca_components = data.pca_components
    else:
        pca_components = None

    # Directories
    inf_params_dir = f"{output_dir}/inf_params"

    # Load inferred covariances
    covs = load(f"{inf_params_dir}/covs.npy")

    # Reverse the effects of preparing the data
    from osl_dynamics.analysis import post_hoc

    covs = post_hoc.raw_covariances(covs, n_embeddings, pca_components)

    # Save
    from osl_dynamics.analysis import power

    default_power_save_kwargs = {
        "filename": f"{inf_params_dir}/covs_.png",
        "parcellation_file": parcellation_file,
        "plot_kwargs": {"symmetric_cbar": True},
    }
    if "plot_kwargs" in power_save_kwargs:
        power_save_kwargs["plot_kwargs"] = override_dict_defaults(
            default_power_save_kwargs.get("plot_kwargs", {}),
            power_save_kwargs["plot_kwargs"],
        )
    power_save_kwargs = override_dict_defaults(
        default_power_save_kwargs, power_save_kwargs
    )
    _logger.info(f"Using power_save_kwargs: {power_save_kwargs}")
    power.save(covs, **power_save_kwargs)


def plot_tde_covariances(data, output_dir: str) -> None:
    """Plot inferred covariance of the time-delay embedded data.

    This function expects a model has already been trained and the following
    directory to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will output a :code:`tde_covs.png` file containing a plot of
    the covariances in the :code:`<output_dir>/inf_params` directory.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    """
    inf_params_dir = f"{output_dir}/inf_params"

    covs = load(f"{inf_params_dir}/covs.npy")

    if hasattr(data, "pca_components"):
        if data.pca_components is not None:
            from osl_dynamics.analysis import post_hoc

            covs = post_hoc.reverse_pca(covs, data.pca_components)

    from osl_dynamics.utils import plotting

    plotting.plot_matrices(covs, filename=f"{inf_params_dir}/tde_covs.png")


def plot_state_psds(
    data, output_dir: str, spectra_file: str = "spectra/multitaper.npz"
) -> None:
    """Plot state PSDs.

    This function expects multitaper spectra to have already been calculated
    and are in:

    - :code:`<output_dir>/spectra/multitaper.npz`.

    This function will output a file called :code:`psds.png` which contains
    a plot of the group-average PSD of each state.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    spectra_file : str, optional
        Path relative to :code:`output_dir` of the spectra saved by
        :func:`multitaper_spectra`.
    """
    spectra = _load_spectra(output_dir, spectra_file)
    spectra.plot_psd(values="psd", filename=f"{output_dir}/spectra/psds.png")


def _load_spectra(output_dir: str, spectra_file: str):
    """Load the spectra saved by :func:`multitaper_spectra` or
    :func:`regression_spectra`.

    Parameters
    ----------
    output_dir : str
        Path to output directory.
    spectra_file : str
        Path relative to :code:`output_dir` of the spectra.

    Returns
    -------
    spectra : osl_dynamics.analysis.spectral.Spectra
        Spectra.
    """
    from osl_dynamics.analysis import spectral

    filename = f"{output_dir}/{spectra_file}"
    if not Path(filename).exists():
        raise FileNotFoundError(
            f"{filename} not found. Calculate the spectra with "
            "multitaper_spectra or regression_spectra."
        )
    return spectral.Spectra.load(filename)


def _get_parcellation_file(data, parcellation_file: Optional[str]) -> str:
    if parcellation_file is not None:
        return parcellation_file
    if data is None or data.parcellation_file is None:
        raise ValueError(
            "parcellation_file must be passed or specified in the Data object."
        )
    return data.parcellation_file


def _save_networks(
    power_maps: np.ndarray,
    networks: np.ndarray,
    parcellation_file: str,
    networks_dir: str,
    power_save_kwargs: Optional[dict],
    conn_save_kwargs: Optional[dict],
    component: Optional[int] = None,
    conn_plot_kwargs: Optional[dict] = None,
) -> None:
    """Save power maps and coherence networks with the default plot settings.

    Parameters
    ----------
    power_maps : np.ndarray
        Power maps. Shape is ([n_components,] n_states, n_channels).
    networks : np.ndarray
        Coherence networks. Shape is ([n_components,] n_states, n_channels,
        n_channels).
    parcellation_file : str
        Parcellation file.
    networks_dir : str
        Output directory.
    power_save_kwargs : dict
        Keyword arguments for :func:`osl_dynamics.analysis.power.save`.
    conn_save_kwargs : dict
        Keyword arguments for
        :func:`osl_dynamics.analysis.connectivity.save`.
    component : int, optional
        Spectral component to save.
    conn_plot_kwargs : dict, optional
        Default :code:`plot_kwargs` for the coherence networks.
    """
    from osl_dynamics.analysis import connectivity, power

    default_power_save_kwargs = {
        "parcellation_file": parcellation_file,
        "filename": f"{networks_dir}/pow_.png",
        "plot_kwargs": {"symmetric_cbar": True},
    }
    default_conn_save_kwargs = {
        "parcellation_file": parcellation_file,
        "filename": f"{networks_dir}/coh_.png",
    }
    if conn_plot_kwargs is not None:
        default_conn_save_kwargs["plot_kwargs"] = conn_plot_kwargs
    if component is not None:
        default_power_save_kwargs["component"] = component
        default_conn_save_kwargs["component"] = component

    def _merge(defaults, kwargs):
        # kwargs override the defaults, including individual plot_kwargs
        kwargs = dict(kwargs or {})
        if "plot_kwargs" in kwargs:
            kwargs["plot_kwargs"] = override_dict_defaults(
                defaults.get("plot_kwargs", {}), kwargs["plot_kwargs"]
            )
        return override_dict_defaults(defaults, kwargs)

    power_save_kwargs = _merge(default_power_save_kwargs, power_save_kwargs)
    conn_save_kwargs = _merge(default_conn_save_kwargs, conn_save_kwargs)

    _logger.info(f"Using power_save_kwargs: {power_save_kwargs}")
    power.save(power_maps, **power_save_kwargs)

    _logger.info(f"Using conn_save_kwargs: {conn_save_kwargs}")
    connectivity.save(networks, **conn_save_kwargs)


def dual_estimation(data, output_dir: str, n_jobs: int = 1) -> None:
    """Dual estimation for session-specific observation model parameters.

    This function expects a model has already been trained and the following
    directories to exist:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create the following directory:

    - :code:`<output_dir>/dual_estimates`, which contains the session-specific
      means and covariances.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    n_jobs : int, optional
        Number of jobs to run in parallel.
    """
    if data is None:
        raise ValueError("data must be passed.")

    # Directories
    model_dir = f"{output_dir}/model"
    inf_params_dir = f"{output_dir}/inf_params"
    dual_estimates_dir = f"{output_dir}/dual_estimates"
    os.makedirs(dual_estimates_dir, exist_ok=True)

    #  Load model
    from osl_dynamics import models

    model = models.load(model_dir)

    # Load the inferred state probabilities
    alpha = load(f"{inf_params_dir}/alp.pkl")

    # Dual estimation
    means, covs = model.dual_estimation(data, gamma=alpha, n_jobs=n_jobs)

    # Save
    save(f"{dual_estimates_dir}/means.npy", means)
    save(f"{dual_estimates_dir}/covs.npy", covs)


def multitaper_spectra(
    data, output_dir: str, kwargs: dict, nnmf_components: Optional[int] = None
) -> None:
    """Calculate multitaper spectra.

    This function expects the inferred parameters to be in
    :code:`<output_dir>/inf_params`.

    This function will create the following directory:

    - :code:`<output_dir>/spectra`, which contains the post-hoc spectra
      (:code:`multitaper.npz`, see
      :class:`osl_dynamics.analysis.spectral.StateSpectra`).

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    kwargs : dict
        Keyword arguments to pass to
        :func:`osl_dynamics.analysis.spectral.multitaper_spectra`. Defaults to::

            {'sampling_frequency': data.sampling_frequency}
    nnmf_components : int, optional
        Number of non-negative matrix factorization (NNMF) components to fit to
        the stacked session-specific coherence spectra.
    """
    spectra = _calc_spectra(data, output_dir, "multitaper_spectra", kwargs)

    if nnmf_components is not None:
        # Calculate NNMF and save
        nnmf = spectra.decompose(nnmf_components)
        save(f"{output_dir}/spectra/nnmf_{nnmf_components}.npy", nnmf)


def _calc_spectra(data, output_dir: str, function: str, kwargs: dict):
    """Calculate post-hoc spectra and save them.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    function : str
        :code:`'multitaper_spectra'` or :code:`'regression_spectra'`.
    kwargs : dict
        Keyword arguments for the function.

    Returns
    -------
    spectra : osl_dynamics.analysis.spectral.StateSpectra
        Spectra.
    """
    if data is None:
        raise ValueError("data must be passed.")

    _logger.info(f"Using kwargs: {kwargs}")

    # Directories
    inf_params_dir = output_dir + "/inf_params"
    spectra_dir = output_dir + "/spectra"
    os.makedirs(spectra_dir, exist_ok=True)

    # Load the inferred state probabilities / mixing coefficients
    alpha = load(f"{inf_params_dir}/alp.pkl")

    # Calculate and save the spectra (the data before Data.prepare is
    # aligned to alpha)
    from osl_dynamics.analysis import spectral

    spectra = getattr(spectral, function)(data=data, alpha=alpha, **kwargs)
    spectra.save(f"{spectra_dir}/{function.removesuffix('_spectra')}.npz")
    return spectra


def nnmf(
    data,
    output_dir: str,
    n_components: int,
    spectra_file: str = "spectra/multitaper.npz",
) -> None:
    """Calculate non-negative matrix factorization (NNMF).

    This function expects spectra have already been calculated and are in:

    - :code:`<output_dir>/spectra/multitaper.npz`, which contains multitaper
      spectra.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    n_components : int
        Number of components to fit.
    spectra_file : str, optional
        Path relative to :code:`output_dir` of the spectra saved by
        :func:`multitaper_spectra`.
    """
    spectra = _load_spectra(output_dir, spectra_file)
    nnmf = spectra.decompose(n_components)
    save(f"{output_dir}/spectra/nnmf_{n_components}.npy", nnmf)


def regression_spectra(data, output_dir: str, kwargs: dict) -> None:
    """Calculate regression spectra.

    This function expects the inferred parameters to be in
    :code:`<output_dir>/inf_params`.

    This function will create the following directory:

    - :code:`<output_dir>/spectra`, which contains the post-hoc spectra
      (:code:`regression.npz`, see
      :class:`osl_dynamics.analysis.spectral.RegressionSpectra`).

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    kwargs : dict
        Keyword arguments to pass to
        :func:`osl_dynamics.analysis.spectral.regression_spectra`. Defaults to::

            {'sampling_frequency': data.sampling_frequency}
    """
    _calc_spectra(data, output_dir, "regression_spectra", kwargs)


def plot_group_ae_networks(
    data,
    output_dir: str,
    parcellation_file: Optional[str] = None,
    aec_abs: bool = True,
    power_save_kwargs: Optional[dict] = None,
    conn_save_kwargs: Optional[dict] = None,
) -> None:
    """Plot group-level amplitude envelope networks.

    This function expects a model has been trained and the following directory
    to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create:

    - :code:`<output_dir>/networks`, which contains plots of the networks.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    parcellation_file : str, optional
        Parcellation file used to parcellate the training data. If
        :code:`None`, we use :code:`data.parcellation_file`.
    aec_abs : bool, optional
        Should we take the absolute value of the amplitude envelope
        correlations?
    power_save_kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.analysis.power.save`.
        Defaults to::

            {'filename': '<output_dir>/networks/mean_.png',
             'parcellation_file': data.parcellation_file}
    conn_save_kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.analysis.connectivity.save`. Defaults to::

            {'parcellation_file': parcellation_file,
             'filename': '<output_dir>/networks/aec_.png',
             'threshold': 0.97,
             'plot_kwargs': {'display_mode': 'xz', 'annotate': False}}
    """
    power_save_kwargs = {} if power_save_kwargs is None else power_save_kwargs
    conn_save_kwargs = {} if conn_save_kwargs is None else conn_save_kwargs

    # Validation
    if parcellation_file is None:
        if data is None or data.parcellation_file is None:
            raise ValueError(
                "parcellation_file must be passed or specified in the Data object."
            )
        else:
            parcellation_file = data.parcellation_file

    # Directories
    inf_params_dir = output_dir + "/inf_params"
    networks_dir = output_dir + "/networks"
    os.makedirs(networks_dir, exist_ok=True)

    # Load inferred means and covariances
    means = load(f"{inf_params_dir}/means.npy")
    covs = load(f"{inf_params_dir}/covs.npy")
    aecs = array_ops.cov2corr(covs)
    if aec_abs:
        aecs = abs(aecs)

    # Save mean activity maps
    from osl_dynamics.analysis import power

    default_power_save_kwargs = {
        "filename": f"{networks_dir}/mean_.png",
        "parcellation_file": parcellation_file,
    }
    if "plot_kwargs" in power_save_kwargs:
        power_save_kwargs["plot_kwargs"] = override_dict_defaults(
            default_power_save_kwargs.get("plot_kwargs", {}),
            power_save_kwargs["plot_kwargs"],
        )
    power_save_kwargs = override_dict_defaults(
        default_power_save_kwargs, power_save_kwargs
    )
    _logger.info(f"Using power_save_kwargs: {power_save_kwargs}")
    power.save(means, **power_save_kwargs)

    # Save AEC networks
    from osl_dynamics.analysis import connectivity

    default_conn_save_kwargs = {
        "parcellation_file": parcellation_file,
        "filename": f"{networks_dir}/aec_.png",
        "threshold": 0.97,
        "plot_kwargs": {"display_mode": "xz", "annotate": False},
    }
    conn_save_kwargs = override_dict_defaults(
        default_conn_save_kwargs, conn_save_kwargs
    )
    _logger.info(f"Using conn_save_kwargs: {conn_save_kwargs}")
    connectivity.save(aecs, **conn_save_kwargs)


def plot_group_tde_hmm_networks(
    data,
    output_dir: str,
    parcellation_file: Optional[str] = None,
    frequency_range: Optional[list] = None,
    percentile: float = 97,
    power_save_kwargs: Optional[dict] = None,
    conn_save_kwargs: Optional[dict] = None,
    spectra_file: str = "spectra/multitaper.npz",
) -> None:
    """Plot group-level TDE-HMM networks for a specified frequency band.

    This function will:

    1. Plot state PSDs.
    2. Plot the power maps (change from the static power).
    3. Plot coherence networks (change from the static coherence).

    This function expects spectra have already been calculated and are in:

    - :code:`<output_dir>/spectra/multitaper.npz`, which contains multitaper
      spectra.

    This function will create:

    - :code:`<output_dir>/networks`, which contains plots of the networks.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    parcellation_file : str, optional
        Parcellation file used to parcellate the training data. If
        :code:`None`, we use :code:`data.parcellation_file`.
    frequency_range : list, optional
        List of length 2 containing the minimum and maximum frequency to
        integrate spectra over. Defaults to the full frequency range.
    percentile : float, optional
        Percentile for thresholding the coherence networks. Default is 97,
        which corresponds to the 3% of edges with the largest changes in
        coherence (increases or decreases).
    power_save_kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.analysis.power.save`.
        Defaults to::

            {'parcellation_file': parcellation_file,
             'filename': '<output_dir>/networks/pow_.png',
             'plot_kwargs': {'symmetric_cbar': True}}
    conn_save_kwargs : dict, optional
        Keyword arguments to pass to
        :func:`osl_dynamics.analysis.connectivity.save`. Defaults to::

            {'parcellation_file': parcellation_file,
             'filename': '<output_dir>/networks/coh_.png',
             'plot_kwargs': {'display_mode': "xz", 'annotate': False}}
    spectra_file : str, optional
        Path relative to :code:`output_dir` of the spectra saved by
        :func:`multitaper_spectra`.
    """
    parcellation_file = _get_parcellation_file(data, parcellation_file)

    # Directories
    networks_dir = output_dir + "/networks"
    os.makedirs(networks_dir, exist_ok=True)

    # Group-average spectra
    spectra = _load_spectra(output_dir, spectra_file).group_average()

    # Plot PSDs
    for i in range(spectra.n_states):
        spectra.plot_psd(
            values="psd",
            states=[i],
            static=True,
            frequency_range=frequency_range,
            filename=f"{networks_dir}/psd_{i}.png",
        )

    # Power maps and coherence networks
    _save_networks(
        spectra.power_maps(frequency_range=frequency_range),
        spectra.coherence_networks(
            frequency_range=frequency_range, percentile=percentile
        ),
        parcellation_file,
        networks_dir,
        power_save_kwargs,
        conn_save_kwargs,
        conn_plot_kwargs={"display_mode": "xz", "annotate": False},
    )


def plot_group_nnmf_tde_hmm_networks(
    data,
    output_dir: str,
    nnmf_file: str,
    parcellation_file: Optional[str] = None,
    component: int = 0,
    percentile: float = 97,
    power_save_kwargs: Optional[dict] = None,
    conn_save_kwargs: Optional[dict] = None,
    spectra_file: str = "spectra/multitaper.npz",
) -> None:
    """Plot group-level TDE-HMM networks using a NNMF component to integrate the spectra.

    This function will:

    1. Plot the NNMF components.
    2. Plot state PSDs.
    3. Plot the power maps (change from the static power).
    4. Plot coherence networks (change from the static coherence).

    This function expects spectra have already been calculated and are in:

    - :code:`<output_dir>/spectra/multitaper.npz`, which contains multitaper
      spectra.

    This function will create:

    - :code:`<output_dir>/networks`, which contains plots of the networks.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    nnmf_file : str
        Path relative to :code:`output_dir` for a npy file (with the output of
        :func:`osl_dynamics.analysis.spectral.decompose_spectra`) containing
        the NNMF components.
    parcellation_file : str, optional
        Parcellation file used to parcellate the training data. If
        :code:`None`, we use :code:`data.parcellation_file`.
    component : int, optional
        NNMF component to plot. Defaults to the first component.
    percentile : float, optional
        Percentile for thresholding the coherence networks. Default is 97,
        which corresponds to the 3% of edges with the largest changes in
        coherence (increases or decreases).
    power_save_kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.analysis.power.save`.
        Defaults to::

            {'parcellation_file': parcellation_file,
             'component': component,
             'filename': '<output_dir>/networks/pow_.png',
             'plot_kwargs': {'symmetric_cbar': True}}
    conn_save_kwargs : dict, optional
        Keyword arguments to pass to
        :func:`osl_dynamics.analysis.connectivity.save`. Defaults to::

            {'parcellation_file': parcellation_file,
             'component': component,
             'filename': '<output_dir>/networks/coh_.png',
             'plot_kwargs': {'display_mode': "xz", 'annotate': False}}
    spectra_file : str, optional
        Path relative to :code:`output_dir` of the spectra saved by
        :func:`multitaper_spectra`.
    """
    parcellation_file = _get_parcellation_file(data, parcellation_file)

    # Directories
    networks_dir = output_dir + "/networks"
    os.makedirs(networks_dir, exist_ok=True)

    # Load the NNMF components
    nnmf_file = output_dir + "/" + nnmf_file
    if Path(nnmf_file).exists():
        nnmf = load(nnmf_file)
    else:
        raise ValueError(f"{nnmf_file} not found.")

    # Group-average spectra
    spectra = _load_spectra(output_dir, spectra_file).group_average()
    f = spectra.frequencies

    # Plot the NNMF components
    from osl_dynamics.utils import plotting

    n_components = nnmf.shape[0]
    plotting.plot_line(
        [f] * n_components,
        nnmf,
        labels=[f"Component {i}" for i in range(n_components)],
        x_label="Frequency (Hz)",
        y_label="Weighting",
        filename=f"{networks_dir}/nnmf.png",
    )

    # Plot PSDs
    for i in range(spectra.n_states):
        spectra.plot_psd(
            values="psd",
            states=[i],
            static=True,
            filename=f"{networks_dir}/psd_{i}.png",
        )

    # Power maps and coherence networks
    _save_networks(
        spectra.power_maps(bands=nnmf),
        spectra.coherence_networks(bands=nnmf, percentile=percentile),
        parcellation_file,
        networks_dir,
        power_save_kwargs,
        conn_save_kwargs,
        component=component,
        conn_plot_kwargs={"display_mode": "xz", "annotate": False},
    )


def plot_group_tde_dynemo_networks(
    data,
    output_dir: str,
    parcellation_file: Optional[str] = None,
    frequency_range: Optional[list] = None,
    percentile: float = 97,
    power_save_kwargs: Optional[dict] = None,
    conn_save_kwargs: Optional[dict] = None,
    spectra_file: str = "spectra/regression.npz",
) -> None:
    """Plot group-level TDE-DyNeMo networks for a specified frequency band.

    This function will:

    1. Plot mode PSDs (regression coefficients).
    2. Plot the power maps (regression coefficients).
    3. Plot coherence networks (change in coherence).

    This function expects spectra have already been calculated and are in:

    - :code:`<output_dir>/spectra/regression.npz`, which contains regression
      spectra.

    This function will create:

    - :code:`<output_dir>/networks`, which contains plots of the networks.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    parcellation_file : str, optional
        Parcellation file used to parcellate the training data. If
        :code:`None`, we use :code:`data.parcellation_file`.
    frequency_range : list, optional
        List of length 2 containing the minimum and maximum frequency to
        integrate spectra over. Defaults to the full frequency range.
    percentile : float, optional
        Percentile for thresholding the coherence networks. Default is 97,
        which corresponds to the 3% of edges with the largest changes in
        coherence (increases or decreases).
    power_save_kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.analysis.power.save`.
        Defaults to::

            {'parcellation_file': parcellation_file,
             'filename': '<output_dir>/networks/pow_.png',
             'plot_kwargs': {'symmetric_cbar': True}}
    conn_save_kwargs : dict, optional
        Keyword arguments to pass to
        :func:`osl_dynamics.analysis.connectivity.save`. Defaults to::

            {'parcellation_file': parcellation_file,
             'filename': '<output_dir>/networks/coh_.png'}
    spectra_file : str, optional
        Path relative to :code:`output_dir` of the spectra saved by
        :func:`regression_spectra`.
    """
    parcellation_file = _get_parcellation_file(data, parcellation_file)

    # Directories
    networks_dir = output_dir + "/networks"
    os.makedirs(networks_dir, exist_ok=True)

    # Group-average spectra
    spectra = _load_spectra(output_dir, spectra_file).group_average()

    # Plot PSDs
    for i in range(spectra.n_states):
        spectra.plot_psd(
            states=[i],
            frequency_range=frequency_range,
            filename=f"{networks_dir}/psd_{i}.png",
        )

    # Power maps and coherence networks
    _save_networks(
        spectra.power_maps(frequency_range=frequency_range),
        spectra.coherence_networks(
            frequency_range=frequency_range, percentile=percentile
        ),
        parcellation_file,
        networks_dir,
        power_save_kwargs,
        conn_save_kwargs,
    )


def plot_alpha(
    data,
    output_dir: str,
    session: Union[int, str] = 0,
    normalize: bool = False,
    sampling_frequency: Optional[float] = None,
    kwargs: Optional[dict] = None,
) -> None:
    """Plot inferred alphas.

    This is a wrapper for :func:`osl_dynamics.utils.plotting.plot_alpha`.

    This function expects a model has been trained and the following directory
    to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create:

    - :code:`<output_dir>/alphas`, which contains plots of the inferred alphas.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    session : int, optional
        Index for session to plot. If 'all' is passed we create a separate plot
        for each session.
    normalize : bool, optional
        Should we also plot the alphas normalized using the trace of the
        inferred covariance matrices? Useful if we are plotting the inferred
        alphas from DyNeMo.
    sampling_frequency : float, optional
        Sampling frequency in Hz. If :code:`None`, we see if it is
        present in :code:`data.sampling_frequency`.
    kwargs : dict, optional
        Keyword arguments to pass to :func:`osl_dynamics.utils.plotting.plot_alpha`.
        Defaults to::

            {'sampling_frequency': data.sampling_frequency,
             'filename': '<output_dir>/alphas/alpha_*.png'}
    """
    if sampling_frequency is None and data is not None:
        sampling_frequency = data.sampling_frequency

    # Directories
    inf_params_dir = output_dir + "/inf_params"
    alphas_dir = output_dir + "/alphas"
    os.makedirs(alphas_dir, exist_ok=True)

    # Load inferred alphas
    alp = load(f"{inf_params_dir}/alp.pkl")
    if isinstance(alp, np.ndarray):
        alp = [alp]

    # Plot
    from osl_dynamics.utils import plotting

    default_kwargs = {
        "sampling_frequency": sampling_frequency,
        "filename": f"{alphas_dir}/alpha_*.png",
    }
    kwargs = override_dict_defaults(default_kwargs, kwargs)
    _logger.info(f"Using kwargs: {kwargs}")

    if session == "all":
        for i in range(len(alp)):
            kwargs["filename"] = f"{alphas_dir}/alpha_{i}.png"
            plotting.plot_alpha(alp[i], **kwargs)
    else:
        kwargs["filename"] = f"{alphas_dir}/alpha_{session}.png"
        plotting.plot_alpha(alp[session], **kwargs)

    if normalize:
        from osl_dynamics.inference import modes

        # Calculate normalized alphas
        covs = load(f"{inf_params_dir}/covs.npy")
        norm_alp = modes.reweight_alphas(alp, covs)

        # Plot
        if session == "all":
            for i in range(len(alp)):
                kwargs["filename"] = f"{alphas_dir}/norm_alpha_{i}.png"
                plotting.plot_alpha(norm_alp[i], **kwargs)
        else:
            kwargs["filename"] = f"{alphas_dir}/norm_alpha_{session}.png"
            plotting.plot_alpha(norm_alp[session], **kwargs)


def calc_gmm_alpha(data, output_dir: str, kwargs: Optional[dict] = None) -> None:
    """Binarize inferred alphas using a two-component GMM.

    This function expects a model has been trained and the following directory
    to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create the following file:

    - :code:`<output_dir>/inf_params/gmm_alp.pkl`, which contains the binarized
      alphas.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    kwargs : dict, optional
        Keyword arguments to pass to
        :func:`osl_dynamics.inference.modes.gmm_time_courses`.
    """
    kwargs = {} if kwargs is None else kwargs
    inf_params_dir = output_dir + "/inf_params"

    # Load inferred alphas
    alp_file = f"{inf_params_dir}/alp.pkl"
    if not Path(alp_file).exists():
        raise ValueError(f"{alp_file} missing.")
    alp = load(alp_file)

    # Binarize using a two-component GMM
    from osl_dynamics.inference import modes

    _logger.info(f"Using kwargs: {kwargs}")
    gmm_alp = modes.gmm_time_courses(alp, **kwargs)
    save(f"{inf_params_dir}/gmm_alp.pkl", gmm_alp)


def plot_hmm_network_summary_stats(
    data,
    output_dir: str,
    use_gmm_alpha: bool = False,
    sampling_frequency: Optional[float] = None,
    sns_kwargs: Optional[dict] = None,
) -> None:
    """Plot HMM summary statistics for networks as violin plots.

    This function will plot the distribution over sessions for the following
    summary statistics:

    - Fractional occupancy.
    - Mean lifetime (s).
    - Mean interval (s).
    - Switching rate (Hz).

    This function expects a model has been trained and the following directory
    to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create:

    - :code:`<output_dir>/summary_stats`, which contains plots of the summary
      statistics.

    The :code:`<output_dir>/summary_stats` directory will also contain numpy
    files with the summary statistics.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    use_gmm_alpha : bool, optional
        Should we use alphas binarized using a Gaussian mixture model?
        This function assumes :code:`calc_gmm_alpha` has been called and the
        file :code:`<output_dir>/inf_params/gmm_alp.pkl` exists.
    sampling_frequency : float, optional
        Sampling frequency in Hz. If :code:`None`, we use
        :code:`data.sampling_frequency`.
    sns_kwargs : dict, optional
        Arguments to pass to :code:`sns.violinplot()`.
    """
    if sampling_frequency is None:
        if data is None or data.sampling_frequency is None:
            raise ValueError(
                "sampling_frequency must be passed or specified in the Data object."
            )
        else:
            sampling_frequency = data.sampling_frequency

    # Directories
    inf_params_dir = output_dir + "/inf_params"
    summary_stats_dir = output_dir + "/summary_stats"
    os.makedirs(summary_stats_dir, exist_ok=True)

    from osl_dynamics.inference import modes

    if use_gmm_alpha:
        # Use alphas that were binarized using a GMM
        gmm_alp_file = f"{inf_params_dir}/gmm_alp.pkl"
        if Path(gmm_alp_file).exists():
            stc = load(gmm_alp_file)
        else:
            raise ValueError(f"{gmm_alp_file} missing.")

    else:
        # Load inferred alphas and hard classify
        alp = load(f"{inf_params_dir}/alp.pkl")
        if isinstance(alp, np.ndarray):
            raise ValueError(
                "We must train on multiple sessions to plot the distribution "
                "of summary statistics."
            )
        stc = modes.argmax_time_courses(alp)

    # Calculate summary stats
    fo = modes.fractional_occupancies(stc)
    lt = modes.mean_lifetimes(stc, sampling_frequency)
    intv = modes.mean_intervals(stc, sampling_frequency)
    sr = modes.switching_rates(stc, sampling_frequency)

    # Save summary stats
    save(f"{summary_stats_dir}/fo.npy", fo)
    save(f"{summary_stats_dir}/lt.npy", lt)
    save(f"{summary_stats_dir}/intv.npy", intv)
    save(f"{summary_stats_dir}/sr.npy", sr)

    # Plot
    from osl_dynamics.utils import plotting

    n_states = fo.shape[1]
    x = range(1, n_states + 1)
    plotting.plot_violin(
        fo.T,
        x=x,
        x_label="State",
        y_label="Fractional Occupancy",
        filename=f"{summary_stats_dir}/fo.png",
        sns_kwargs=sns_kwargs,
    )
    plotting.plot_violin(
        lt.T,
        x=x,
        x_label="State",
        y_label="Mean Lifetime (s)",
        filename=f"{summary_stats_dir}/lt.png",
        sns_kwargs=sns_kwargs,
    )
    plotting.plot_violin(
        intv.T,
        x=x,
        x_label="State",
        y_label="Mean Interval (s)",
        filename=f"{summary_stats_dir}/intv.png",
        sns_kwargs=sns_kwargs,
    )
    plotting.plot_violin(
        sr.T,
        x=x,
        x_label="State",
        y_label="Switching rate (Hz)",
        filename=f"{summary_stats_dir}/sr.png",
        sns_kwargs=sns_kwargs,
    )


def plot_dynemo_network_summary_stats(data, output_dir: str) -> None:
    """Plot DyNeMo summary statistics for networks as violin plots.

    This function will plot the distribution over sessions for the following
    summary statistics:

    - Mean (renormalized) mixing coefficients.
    - Standard deviation of (renormalized) mixing coefficients.

    This function expects a model has been trained and the following directories
    to exist:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create:

    - :code:`<output_dir>/summary_stats`, which contains plots of the summary
      statistics.

    The :code:`<output_dir>/summary_stats` directory will also contain numpy
    files with the summary statistics.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    """
    # Directories
    model_dir = output_dir + "/model"
    inf_params_dir = output_dir + "/inf_params"
    summary_stats_dir = output_dir + "/summary_stats"
    os.makedirs(summary_stats_dir, exist_ok=True)

    # Load inferred parameters
    alp = load(f"{inf_params_dir}/alp.pkl")
    if isinstance(alp, np.ndarray):
        raise ValueError(
            "We must train on multiple sessions to plot the distribution "
            "of summary statistics."
        )

    # Get the config used to create the model
    from osl_dynamics.models.base.model import ModelBase

    config, _ = ModelBase.load_config(model_dir)

    # Renormalize (only if we are learning covariances)
    from osl_dynamics.inference import modes

    if config["learn_covariances"]:
        covs = load(f"{inf_params_dir}/covs.npy")
        alp = modes.reweight_alphas(alp, covs)

    # Calculate summary stats
    alp_mean = np.array([np.mean(a, axis=0) for a in alp])
    alp_std = np.array([np.std(a, axis=0) for a in alp])
    alp_corr = np.array([np.corrcoef(a, rowvar=False) for a in alp])
    for c in alp_corr:
        np.fill_diagonal(c, 0)  # remove diagonal to see the off-diagonals better

    # Save summary stats
    save(f"{summary_stats_dir}/alp_mean.npy", alp_mean)
    save(f"{summary_stats_dir}/alp_std.npy", alp_std)
    save(f"{summary_stats_dir}/alp_corr.npy", alp_corr)

    # Plot
    from osl_dynamics.utils import plotting

    n_modes = alp_mean.shape[1]
    x = range(1, n_modes + 1)
    plotting.plot_violin(
        alp_mean.T,
        x=x,
        x_label="Mode",
        y_label="Mean",
        filename=f"{summary_stats_dir}/alp_mean.png",
    )
    plotting.plot_violin(
        alp_std.T,
        x=x,
        x_label="Mode",
        y_label="Standard Deviation",
        filename=f"{summary_stats_dir}/alp_std.png",
    )
    plotting.plot_matrices(
        np.mean(alp_corr, axis=0), filename=f"{summary_stats_dir}/alp_corr.png"
    )


def compare_groups_hmm_summary_stats(
    data,
    output_dir: str,
    group2_indices: Union[np.ndarray, list],
    separate_tests: bool = False,
    covariates: Optional[str] = None,
    n_perm: int = 1000,
    sampling_frequency: Optional[float] = None,
) -> None:
    """Compare HMM summary statistics between two groups.

    This function expects a model has been trained and the following directory
    to exist:

    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create:

    - :code:`<output_dir>/group_diff`, which contains the summary statistics
      and plots.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    group2_indices : np.ndarray or list
        Indices indicating which sessions belong to the second group.
    separate_tests : bool, optional
        Should we perform a maximum statistic permutation test for each summary
        statistic separately?
    covariates : str, optional
        Path to a pickle file containing a :code:`dict` with covariances. Each
        item in the :code:`dict` must be the covariate name and value for each
        session. The covariates will be loaded with::

            from osl_dynamics.utils.misc import load
            covariates = load("/path/to/file.pkl")

        Example covariates::

            covariates = {"age": [...], "sex": [...]}
    n_perm : int, optional
        Number of permutations.
    sampling_frequency : float, optional
        Sampling frequency in Hz. If :code:`None`, we use
        :code:`data.sampling_frequency`.
    """
    if sampling_frequency is None:
        if data is None or data.sampling_frequency is None:
            raise ValueError(
                "sampling_frequency must be passed or specified in the Data object."
            )
        else:
            sampling_frequency = data.sampling_frequency

    # Directories
    inf_params_dir = output_dir + "/inf_params"
    group_diff_dir = output_dir + "/group_diff"
    os.makedirs(group_diff_dir, exist_ok=True)

    # Get inferred state time courses
    from osl_dynamics.inference import modes

    alp = load(f"{inf_params_dir}/alp.pkl")
    stc = modes.argmax_time_courses(alp)

    # Calculate summary stats
    names = ["fo", "lt", "intv", "sr"]
    fo = modes.fractional_occupancies(stc)
    lt = modes.mean_lifetimes(stc, sampling_frequency)
    intv = modes.mean_intervals(stc, sampling_frequency)
    sr = modes.switching_rates(stc, sampling_frequency)
    sum_stats = np.swapaxes([fo, lt, intv, sr], 0, 1)

    # Save
    for i in range(4):
        save(f"{group_diff_dir}/{names[i]}.npy", sum_stats[:, i])

    # Create a vector for group assignments
    n_sessions = fo.shape[0]
    assignments = np.ones(n_sessions)
    assignments[group2_indices] += 1

    # Load covariates
    if covariates is not None:
        covariates = load(covariates)
    else:
        covariates = {}

    # Perform statistical significance testing
    from osl_dynamics import stats

    if separate_tests:
        pvalues = []
        for i in range(4):
            # Calculate a statistical significance test for each
            # summary stat separately
            p = stats.group_diff(
                sum_stats[:, i],
                assignments,
                n_perm=n_perm,
                covariates=covariates,
            ).pvalues
            pvalues.append(p)
            _logger.info(f"{names[i]}: {np.sum(p <  0.05)} states have p-value<0.05")
            save(f"{group_diff_dir}/{names[i]}_pvalues.npy", p)
        pvalues = np.array(pvalues)
    else:
        # Calculate a statistical significance test for all
        # summary stats concatenated
        pvalues = stats.group_diff(
            sum_stats,
            assignments,
            n_perm=n_perm,
            covariates=covariates,
        ).pvalues
        for i in range(4):
            _logger.info(
                f"{names[i]}: {np.sum(pvalues[i] < 0.05)} states have p-value<0.05"
            )
            save(f"{group_diff_dir}/{names[i]}_pvalues.npy", pvalues[i])

    # Plot
    from osl_dynamics.utils import plotting

    labels = [
        "Fractional Occupancy",
        "Mean Lifetime (s)",
        "Mean Interval (s)",
        "Switching Rate (Hz)",
    ]
    for i in range(4):
        plotting.plot_summary_stats_group_diff(
            name=labels[i],
            summary_stats=sum_stats[:, i],
            pvalues=pvalues[i],
            assignments=assignments,
            filename=f"{group_diff_dir}/{names[i]}.png",
        )


def plot_burst_summary_stats(
    data, output_dir: str, sampling_frequency: Optional[float] = None
) -> None:
    """Plot burst summary statistics as violin plots.

    This function will plot the distribution over sessions for the following
    summary statistics:

    - Mean lifetime (s).
    - Mean interval (s).
    - Burst count (Hz).
    - Mean amplitude (a.u.).

    This function expects a model has been trained and the following
    directories to exist:

    - :code:`<output_dir>/model`, which contains the trained model.
    - :code:`<output_dir>/inf_params`, which contains the inferred parameters.

    This function will create:

    - :code:`<output_dir>/summary_stats`, which contains plots of the summary
      statistics.

    The :code:`<output_dir>/summary_stats` directory will also contain numpy
    files with the summary statistics.

    Parameters
    ----------
    data : osl_dynamics.data.Data
        Data object.
    output_dir : str
        Path to output directory.
    sampling_frequency : float, optional
        Sampling frequency in Hz. If :code:`None`, we use
        :code:`data.sampling_frequency`.
    """
    if sampling_frequency is None:
        if data is None or data.sampling_frequency is None:
            raise ValueError(
                "sampling_frequency must be passed or specified in the Data object."
            )
        else:
            sampling_frequency = data.sampling_frequency

    # Directories
    model_dir = output_dir + "/model"
    inf_params_dir = output_dir + "/inf_params"
    summary_stats_dir = output_dir + "/summary_stats"
    os.makedirs(summary_stats_dir, exist_ok=True)

    from osl_dynamics.inference import modes

    # Load state time course
    alp = load(f"{inf_params_dir}/alp.pkl")
    stc = modes.argmax_time_courses(alp)

    # Get the config used to create the model
    from osl_dynamics.models.base.model import ModelBase

    model_config, _ = ModelBase.load_config(model_dir)

    # Get unprepared data (i.e. the data before calling Data.prepare)
    # We also trim the data to account for the data points lost to
    # time embedding or applying a sliding window
    data = data.trim_time_series(
        sequence_length=model_config["sequence_length"], prepared=False
    )

    # Calculate summary stats
    lt = modes.mean_lifetimes(stc, sampling_frequency)
    intv = modes.mean_intervals(stc, sampling_frequency)
    bc = modes.switching_rates(stc, sampling_frequency)
    amp = modes.mean_amplitudes(stc, data)

    # Save summary stats
    save(f"{summary_stats_dir}/lt.npy", lt)
    save(f"{summary_stats_dir}/intv.npy", intv)
    save(f"{summary_stats_dir}/bc.npy", bc)
    save(f"{summary_stats_dir}/amp.npy", amp)

    from osl_dynamics.utils import plotting

    # Plot
    n_states = lt.shape[1]
    plotting.plot_violin(
        lt.T,
        x=range(1, n_states + 1),
        x_label="State",
        y_label="Mean Lifetime (s)",
        filename=f"{summary_stats_dir}/lt.png",
    )
    plotting.plot_violin(
        intv.T,
        x=range(1, n_states + 1),
        x_label="State",
        y_label="Mean Interval (s)",
        filename=f"{summary_stats_dir}/intv.png",
    )
    plotting.plot_violin(
        bc.T,
        x=range(1, n_states + 1),
        x_label="State",
        y_label="Burst Count (Hz)",
        filename=f"{summary_stats_dir}/bc.png",
    )
    plotting.plot_violin(
        amp.T,
        x=range(1, n_states + 1),
        x_label="State",
        y_label="Mean Amplitude (a.u.)",
        filename=f"{summary_stats_dir}/amp.png",
    )
