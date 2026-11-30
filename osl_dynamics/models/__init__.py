"""Generative models.

This subpackage contains all the models implemented in osl-dynamics. Each
model module (e.g. ``hmm.py``, ``dynemo.py``) defines a ``Config`` dataclass
and a ``Model`` class.

Code structure
--------------

Each model is built from three parts:

- ``Config``: a dataclass with the settings. It combines groups of settings
  shared by several models, which are all in
  :py:mod:`~osl_dynamics.models.configs`.
- ``KerasModel``: a Keras model whose layers (attributes such as ``obs_model``,
  ``markov_chain``, ``inference_rnn`` and ``model_rnn``) are built from the
  config. Its ``call`` method returns the loss terms (``ll_loss`` and, for
  some models, ``kl_loss``) and inferred quantities.
- ``Model``: the class used to train and analyze the model. It holds the
  config and the Keras model (``model.keras_model``).

The base classes are:

- :py:mod:`~osl_dynamics.models.base`: ``KerasModelBase`` (training step)
  and ``ModelBase`` (``fit``, ``train``, ``freeze``,
  ``save``/``load``, etc.).
- :py:mod:`~osl_dynamics.models.markov_base`: models with a hidden Markov
  chain (HMM, HMM-Poisson, HMM-Dirichlet, HIVE). The posterior of the states
  is calculated with the Baum-Welch algorithm and the transition probability
  matrix is updated with an exponential moving average.
- :py:mod:`~osl_dynamics.models.variational_base`: models trained with
  amortized variational inference (DyNeMo, SC-DyNeMo, DyNeStE, M-DyNeMo,
  DIVE).
- :py:class:`~osl_dynamics.models.initialization.InitializationMixin`:
  initialization methods of every model (multi-start: candidate
  initializations are trained briefly and the best is kept).
- :py:mod:`~osl_dynamics.models.observation`: getters, setters and
  regularizers shared by models with the same observation model.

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
   * - :py:mod:`~osl_dynamics.models.sc_dynemo`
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

import yaml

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
        sc_dynemo,
        hmm,
        hmm_poisson,
        hive,
        dive,
        dyneste,
        hmm_dirichlet,
    )
    from osl_dynamics.models.base import ModelBase
except ImportError as error:
    _package = _missing_tensorflow_package(error)
    if _package is None:
        raise
    raise ImportError(_TENSORFLOW_INSTALL_MESSAGE.format(package=_package)) from error


models = {
    "DyNeMo": dynemo.Model,
    "M-DyNeMo": mdynemo.Model,
    "SC-DyNeMo": sc_dynemo.Model,
    "HMM": hmm.Model,
    "HMM-Poisson": hmm_poisson.Model,
    "HMM-Dirichlet": hmm_dirichlet.Model,
    "HIVE": hive.Model,
    "DIVE": dive.Model,
    "DyNeStE": dyneste.Model,
}


from osl_dynamics.utils import misc


def load(dirname: str, single_gpu: bool = True) -> ModelBase:
    """Load model.

    Parameters
    ----------
    dirname : str
        Path to directory where the config.yml and weights are stored.
    single_gpu : bool, optional
        Should we compile the model on a single GPU?

    Returns
    -------
    model : osl_dynamics.models.base.ModelBase
        Model object.
    """
    with open(f"{dirname}/config.yml", "r") as file:
        config_dict = yaml.load(file, misc.NumpyLoader)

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

    return model_type.load(dirname, single_gpu=single_gpu)
