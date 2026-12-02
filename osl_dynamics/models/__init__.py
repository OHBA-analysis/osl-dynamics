"""Generative models.

This subpackage contains all the models implemented in osl-dynamics.

Code structure
--------------

Each model module (e.g. :py:mod:`~osl_dynamics.models.hmm`) defines three
classes:

- ``Config``: a dataclass with the settings. It combines groups of settings
  shared by several models.
- ``KerasModel``: a Keras model whose layers (attributes such as ``obs_model``,
  ``markov_chain``, ``inference_rnn`` and ``model_rnn``) are built from the
  config. Its ``call`` method returns the loss terms (``nll_loss`` and, for
  some models, ``kl_loss``) and inferred quantities.
- ``Model``: the class used to train and analyze the model. It holds the
  config and the Keras model (``model.keras_model``).

The base classes and shared settings are in
:py:mod:`~osl_dynamics.models.base`.

.. list-table::
   :header-rows: 1
   :widths: 20 15 50

   * - Model
     - Inference
     - Description
   * - :py:mod:`~osl_dynamics.models.hmm`
     - Markov
     - Hidden Markov Model with MVN observations.
       See :doc:`model description </user_guide/models/hmm>`.
   * - :py:mod:`~osl_dynamics.models.hmm_poisson`
     - Markov
     - HMM with Poisson observations.
   * - :py:mod:`~osl_dynamics.models.hmm_dirichlet`
     - Markov
     - HMM with Dirichlet observations for compositional data.
   * - :py:mod:`~osl_dynamics.models.hive`
     - Markov
     - HMM with Integrated Variability Estimation
       (session-specific parameters via embeddings).
       See :doc:`model description </user_guide/models/hive>`.
   * - :py:mod:`~osl_dynamics.models.dynemo`
     - Variational
     - Dynamic Network Modes (continuous mode mixing via RNN).
       See :doc:`model description </user_guide/models/dynemo>`.
   * - :py:mod:`~osl_dynamics.models.mdynemo`
     - Variational
     - Multi-Dynamic Network Modes (separate dynamics for
       power and connectivity).
       See :doc:`model description </user_guide/models/mdynemo>`.
   * - :py:mod:`~osl_dynamics.models.scdynemo`
     - Variational
     - Single-Channel DyNeMo (extends DyNeMo).
   * - :py:mod:`~osl_dynamics.models.dive`
     - Variational
     - DyNeMo with Integrated Variability Estimation.
   * - :py:mod:`~osl_dynamics.models.dyneste`
     - Variational
     - Dynamic Network States (discrete states with
       non-Markovian temporal model).
       See :doc:`model description </user_guide/models/dyneste>`.

Tutorials
---------
- :doc:`HMM Training </tutorials_build/3-2_hmm_training>`
- :doc:`DyNeMo Training </tutorials_build/3-3_dynemo_training>`
- :doc:`DyNeMo: Selecting a Run </tutorials_build/3-4_dynemo_selecting_a_run>`
- :doc:`Getting Inferred Parameters </tutorials_build/3-5_hmm_dynemo_get_inf_params>`

Python example scripts
----------------------
- `Simulation <https://github.com/OHBA-analysis/osl-dynamics/tree/main/examples/simulation>`_
- `MEG analysis <https://github.com/OHBA-analysis/osl-dynamics/tree/main/examples/meg_analysis>`_
- `fMRI analysis <https://github.com/OHBA-analysis/osl-dynamics/tree/main/examples/fmri>`_
"""

import re

_TENSORFLOW_PACKAGES = ("tensorflow", "tensorflow_probability", "tf_keras", "keras")

_TENSORFLOW_INSTALL_MESSAGE = """\
Could not import '{package}', which osl-dynamics needs to build and train \
models. The rest of osl-dynamics (data loading, preprocessing, analysis and \
simulation) can be used without it.

To install the packages needed for model training:

    conda install -c conda-forge tensorflow tensorflow-probability tf-keras

or, if you installed osl-dynamics with pip:

    pip install "osl-dynamics[tf]"

See https://osl-dynamics.readthedocs.io/en/latest/install/index.html\
"""


def _missing_tensorflow_package(error):
    name = getattr(error, "name", None) or ""
    if not name:
        match = re.search(r"No module named '([^']+)'", str(error))
        name = match.group(1) if match else ""
    name = name.split(".")[0]
    return name if name in _TENSORFLOW_PACKAGES else None


try:
    from osl_dynamics.models import (
        dynemo,
        mdynemo,
        scdynemo,
        hmm,
        hmm_poisson,
        hive,
        dive,
        dyneste,
        hmm_dirichlet,
    )
    from osl_dynamics.models.base.model import ModelBase
except ImportError as error:
    _package = _missing_tensorflow_package(error)
    if _package is None:
        raise
    raise ImportError(_TENSORFLOW_INSTALL_MESSAGE.format(package=_package)) from error


models = {
    "DyNeMo": dynemo.Model,
    "M-DyNeMo": mdynemo.Model,
    "SC-DyNeMo": scdynemo.Model,
    "HMM": hmm.Model,
    "HMM-Poisson": hmm_poisson.Model,
    "HMM-Dirichlet": hmm_dirichlet.Model,
    "HIVE": hive.Model,
    "DIVE": dive.Model,
    "DyNeStE": dyneste.Model,
}


def load(
    dirname: str, from_checkpoint: bool = False, single_gpu: bool = True
) -> ModelBase:
    """Load model.

    Parameters
    ----------
    dirname : str
        Path to directory where the config.yml and weights are stored.
    from_checkpoint : bool, optional
        Should we load the weights from the latest checkpoint in
        :code:`<dirname>/checkpoints`?
    single_gpu : bool, optional
        Should we compile the model on a single GPU?

    Returns
    -------
    model : osl_dynamics.models.base.ModelBase
        Model object.
    """
    config_dict, _ = ModelBase.load_config(dirname)

    if "model_name" not in config_dict:
        raise ValueError(
            "Either use a specific `Model.load` method or "
            "provide a `model_name` field in config"
        )

    try:
        model_type = models[config_dict["model_name"]]
    except KeyError:
        raise NotImplementedError(
            f"{config_dict['model_name']} was not found. "
            f"Options are {', '.join(models.keys())}"
        )

    return model_type.load(
        dirname, from_checkpoint=from_checkpoint, single_gpu=single_gpu
    )
