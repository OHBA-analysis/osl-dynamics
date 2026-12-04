"""
HMM/DyNeMo: Get Inferred Parameters
===================================

In this tutorial we will get the inferred parameters from a dynamic network model (HMM/DyNeMo).
"""

#%%
# Download data and trained model
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
# In this tutorial, we'll download example data and a trained model from `OSF <https://osf.io/by2tc/>`_. Let's first download the (prepared) data we trained the model on.
#
# .. code-block:: python
#
#     import os
#
#     def get_data(name, rename):
#         os.system(f"osf -p by2tc fetch data/{name}.zip")
#         os.makedirs(rename, exist_ok=True)
#         os.system(f"unzip -o {name}.zip -d {rename}")
#         os.remove(f"{name}.zip")
#         return f"Data downloaded to: {rename}"
#
#     # Download the dataset (approximately 162 MB)
#     get_data("notts_meguk_giles_prepared_5_subjects", rename="prepared_data")

#%%
# Let's also download a model. In this tutorial, we will download a trained HMM, however, this can be substituted with a DyNeMo model without any other changes being needed.
#
# .. code-block:: python
#
#     def get_model(name, rename=None):
#         os.system(f"osf -p by2tc fetch trained_models/{name}.zip")
#         os.makedirs(rename, exist_ok=True)
#         os.system(f"unzip -o {name}.zip -d {rename}")
#         os.remove(f"{name}.zip")
#         return f"Model downloaded to: {rename}"
#
#     get_model("tde_hmm_notts_meguk_giles", rename="results/model")

#%%
# Load Trained Model
# ^^^^^^^^^^^^^^^^^^
# First we need to load the trained model.
#
# .. code-block:: python
#
#     from osl_dynamics.models import load
#
#     model = load("results/model")

#%%
# Get the Inferred Parameters
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Latent variables
# ****************
# In the HMM, the latent variable is the state probability time course (the marginal posterior), `gamma`, which we get with the `get_gamma` method. In DyNeMo, it is the mixing coefficient time course, `alpha`, which we get with the `get_alpha` method. Both methods take the (prepared) training data.
#
# Let's first load the training data.
#
# .. code-block:: python
#
#     from osl_dynamics.data import Data
#
#     data = Data("prepared_data", n_jobs=4)

#%%
# Now we can get the time courses for each subject.
#
# .. code-block:: python
#
#     alpha = model.get_gamma(data)  # HMM
#     alpha = model.get_alpha(data)  # DyNeMo

#%%
# The time courses are a list of numpy arrays, one for each subject.
#
# .. code-block:: python
#
#     import pickle
#
#     os.makedirs("results/inf_params", exist_ok=True)
#     pickle.dump(alpha, open("results/inf_params/alp.pkl", "wb"))

#%%
# Observation model
# *****************
# We can get the inferred state/mode means and covariances with the `get_means` and `get_covariances` methods. Note, if we passed `learn_means=False` in the config, the means will be zero.
#
# .. code-block:: python
#
#     import numpy as np
#
#     means = model.get_means()
#     covs = model.get_covariances()
#
#     np.save("results/inf_params/means.npy", means)
#     np.save("results/inf_params/covs.npy", covs)

# sphinx_gallery_thumbnail_path = "_static/tutorial_thumbs/3-5_hmm_dynemo_get_inf_params.png"
