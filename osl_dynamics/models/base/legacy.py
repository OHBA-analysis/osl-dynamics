"""Loading models saved with osl-dynamics 3.0 to 3.9.

These versions saved a config with different field names and a weights file
laid out for a different Keras model. :func:`convert_config` renames the
fields and :func:`load_weights` copies each saved weight into the layer that
now holds it.
"""

import logging
import re

import h5py
import tensorflow as tf

from osl_dynamics.inference.layers import EmbeddingLayer, ParameterLayer

_logger = logging.getLogger("osl-dynamics")

# Old config field -> new config field
RENAMED_FIELDS = {
    "lr_decay": "learning_rate_decay",
    "loss_calc": "loss_reduction",
    "do_kl_annealing": "kl_annealing",
    "do_gs_annealing": "gumbel_annealing",
    "inference_rnn": "inference_rnn_type",
    "model_rnn": "model_rnn_type",
    "n_corr_modes": "n_correlation_modes",
}

# Old part of a config field name -> new part
RENAMED_FIELD_PARTS = {
    r"(^|_)gs_": r"\1gumbel_",
    r"^dev_": "deviation_",
    r"stds": "standard_deviations",
    r"corrs": "correlations",
}

# Settings that SC-DyNeMo accepted and ignored
IGNORED_SCDYNEMO_FIELDS = [
    "initial_covariances",
    "covariances_regularizer",
    "diagonal_covariances",
]

# Name of a saved layer -> attribute of the Keras model that holds its
# weights. {} is 'means' or 'covs' (old) and 'means' or 'covariances' (new).
SAVED_LAYERS = {
    "hid_state_inf_initial_state_probs_kernel": "markov_chain.initial_state_probs",
    "hid_state_inf_trans_prob_kernel": "markov_chain.trans_prob",
    "means": "obs_model.means",
    "group_means": "obs_model.means",
    "covs": "obs_model.covariances",
    "group_covs": "obs_model.covariances",
    "covs_amplitude": "obs_model.covariances.amplitudes",
    "covs_frequency": "obs_model.covariances.frequencies",
    "covs_variance": "obs_model.covariances.variances",
    "stds": "obs_model.standard_deviations",
    "corrs": "obs_model.correlations",
    "log_rates": "obs_model.log_rates",
    "concentration": "obs_model.concentration",
    "alpha": "alpha_temperature",
    "states": "gumbel_temperature",
    "inf_rnn": "inference_rnn.hidden_layers",
    "mod_rnn": "model_rnn.hidden_layers",
    "inf_mu": "inference_rnn.output_layers.mu",
    "inf_sigma": "inference_rnn.output_layers.sigma",
    "inf_theta": "inference_rnn.output_layers.theta",
    "mod_mu": "model_rnn.output_layers.mu",
    "mod_sigma": "model_rnn.output_layers.sigma",
    "mod_theta": "model_rnn.output_layers.theta",
    "power_inf_mu": "inference_rnn.output_layers.power_mu",
    "power_inf_sigma": "inference_rnn.output_layers.power_sigma",
    "fc_inf_mu": "inference_rnn.output_layers.fc_mu",
    "fc_inf_sigma": "inference_rnn.output_layers.fc_sigma",
    "power_mod_mu": "model_rnn.output_layers.power_mu",
    "power_mod_sigma": "model_rnn.output_layers.power_sigma",
    "fc_mod_mu": "model_rnn.output_layers.fc_mu",
    "fc_mod_sigma": "model_rnn.output_layers.fc_sigma",
    "{}_spatial_embeddings": "obs_model.{}_deviation.spatial_embeddings",
    "{}_dev_decoder": "obs_model.{}_deviation.decoder.mlp_layers",
    "{}_dev_map": "obs_model.{}_deviation.map",
    "norm_{}_dev_map": "obs_model.{}_deviation.map_normalization",
    "{}_dev_mag_inf_alpha_input": "obs_model.{}_deviation.magnitude_concentration",
    "{}_dev_mag_inf_beta_input": "obs_model.{}_deviation.magnitude_rate",
    "{}_dev_mag_mod_beta": "obs_model.{}_deviation.prior_rate",
}


def is_legacy(config_dict: dict) -> bool:
    """Was the config saved with osl-dynamics 3.9 or earlier?

    Parameters
    ----------
    config_dict : dict
        Config loaded from :code:`config.yml`.

    Returns
    -------
    legacy : bool
        True if the config was saved with osl-dynamics 3.9 or earlier.
    """
    return "loss_calc" in config_dict


def convert_config(config_dict: dict, fields: list) -> dict:
    """Convert a config saved with osl-dynamics 3.0 to 3.9.

    Parameters
    ----------
    config_dict : dict
        Saved config.
    fields : list of str
        Names of the fields of the config class. Other settings are dropped.

    Returns
    -------
    config_dict : dict
        Values to create the config with.
    """
    converted = {}
    for name, value in config_dict.items():
        name = RENAMED_FIELDS.get(name, name)
        for old, new in RENAMED_FIELD_PARTS.items():
            name = re.sub(old, new, name)
        if name in fields:
            converted[name] = value
    if converted.get("model_name") == "SC-DyNeMo":
        for name in IGNORED_SCDYNEMO_FIELDS:
            converted.pop(name, None)
    if converted.get("init_method") == "multistart":
        converted["init_method"] = "random_subset"
        converted["init_take"] = 1
    return converted


def load_weights(keras_model: tf.keras.Model, filepath: str) -> None:
    """Load weights saved with osl-dynamics 3.0 to 3.9.

    The optimizer state and the annealing factors are not loaded.

    Parameters
    ----------
    keras_model : tf.keras.Model
        Keras model to load the weights into.
    filepath : str
        Path to the :code:`model.weights.h5` file.
    """
    targets = {}
    for name, target in SAVED_LAYERS.items():
        if "{}" in name:
            targets[name.format("means")] = target.format("means")
            targets[name.format("covs")] = target.format("covariances")
        else:
            targets[name] = target
    for name, layer in getattr(keras_model.obs_model, "label_embeddings", {}).items():
        targets[f"{name}_embeddings"] = layer

    with h5py.File(filepath, "r") as file:
        # Saved layers that have weights, by the name of the layer
        saved = {}
        for path, group in _groups(file["layers"]).items():
            if path.endswith("/vars") and _arrays(group.parent):
                saved.setdefault(_name(group), group.parent)

        not_loaded = set(_arrays(file["layers"]))
        loaded = set()
        for name, target in targets.items():
            if isinstance(target, str):
                target = _get(keras_model, target)
            if name in saved and target is not None:
                _load(target, saved[name])
                not_loaded -= set(_arrays(saved[name]))
                loaded |= {id(variable) for variable in _variables(target)}

        # Every weight of the layers above must have been in the file
        missing = [
            variable.path
            for name, target in targets.items()
            for variable in _variables(
                _get(keras_model, target) if isinstance(target, str) else target
            )
            if id(variable) not in loaded
        ]
        if missing:
            raise ValueError(f"{filepath} does not contain the weights {missing}.")

        # The only other weights are the annealing factors and softmax
        # temperatures of one
        for path in sorted(not_loaded):
            name = _name(file["layers"][path.split("/")[2]]["vars"])
            if name in ("kl_loss", "means_dev_mag", "covs_dev_mag"):
                continue
            if name in ("alpha", "beta") and file[path][()] == 1:
                continue
            raise ValueError(
                f"Could not load the weight of the layer '{name}' saved at "
                f"{path} in {filepath}."
            )

    if hasattr(keras_model.obs_model, "static_loss_scale"):
        _logger.warning(
            "This model was saved without the scale of the KL loss of the "
            "session deviations. Run model.set_regularizers() to include "
            "the KL loss in the free energy."
        )


def _get(keras_model: tf.keras.Model, path: str):
    """Attribute of the Keras model at a dotted path (None if it is missing)."""
    obj = keras_model
    for name in path.split("."):
        obj = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if obj is None:
            return None
    return obj


def _variables(target) -> list:
    """Variables of a variable, a layer or a list of layers (or None)."""
    if target is None:
        return []
    if isinstance(target, list):
        return [variable for layer in target for variable in layer.weights]
    if isinstance(target, tf.keras.layers.Layer):
        return list(target.weights)
    return [target]


def _name(group: h5py.Group) -> str:
    """Name of the layer whose weights are saved in a group."""
    if "name" not in group.attrs:
        raise ValueError(
            f"{group.file.filename} does not contain the names of the layers "
            "and can't be loaded."
        )
    return group.attrs["name"]


def _groups(group: h5py.Group) -> dict:
    """Subgroups of a group, by path."""
    groups = {}
    group.visititems(
        lambda _, item: (
            groups.update({item.name: item}) if isinstance(item, h5py.Group) else None
        )
    )
    return groups


def _arrays(group: h5py.Group) -> dict:
    """Arrays saved in a group and its subgroups, by path."""
    arrays = {}
    group.visititems(
        lambda _, item: (
            arrays.update({item.name: item}) if isinstance(item, h5py.Dataset) else None
        )
    )
    return arrays


def _only_array(group: h5py.Group):
    """The one array saved in a group and its subgroups."""
    arrays = list(_arrays(group).values())
    if len(arrays) != 1:
        raise ValueError(f"Expected one array in {group.name}, found {len(arrays)}.")
    return arrays[0][()]


def _load(target, group: h5py.Group) -> None:
    """Load a variable, a layer or a list of layers from a saved layer."""
    layers = tf.keras.layers
    if isinstance(target, list):
        # Layers in a saved list are named by their class and a counter
        counts = {}
        for layer in target:
            name = re.sub(r"(?<!^)(?=[A-Z][a-z])", "_", type(layer).__name__).lower()
            n = counts.get(name, 0)
            counts[name] = n + 1
            if layer.weights:
                _load(layer, group["layers"][name if n == 0 else f"{name}_{n}"])
    elif isinstance(target, ParameterLayer):
        target.kernel.assign(_only_array(group))
    elif isinstance(target, EmbeddingLayer):
        target.embedding_layer.embeddings.assign(_only_array(group))
    elif isinstance(target, layers.Bidirectional):
        _load(target.forward_layer, group["forward_layer"])
        _load(target.backward_layer, group["backward_layer"])
    elif isinstance(target, layers.RNN):
        _load(target.cell, group["cell"])
    elif isinstance(target, layers.Layer):
        target.load_own_variables({k: v[()] for k, v in group["vars"].items()})
    else:
        target.assign(_only_array(group))
