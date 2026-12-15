"""
MEG: Preprocessing, Source Reconstruction, Parcellation
=======================================================

This tutorial walks through the full MEG processing pipeline step by step:

1. Preprocessing — Filter, downsample, detect bad segments/channels, ICA artefact rejection.
2. Surface Extraction — Extract skull/scalp surfaces from a structural MRI.
3. Coregistration — Align MEG sensor space to MRI space.
4. Forward Model — Compute the lead field matrix.
5. Source Reconstruction — LCMV beamformer to project sensor data to source space.
6. Parcellation — Reduce voxel data to parcel time courses.

The processing code in osl-dynamics is built on top of `MNE-Python <https://mne.tools>`_:

    Gramfort, A., Luessi, M., Larson, E., Engemann, D. A., Strohmeier, D., Brodbeck, C., Goj, R., Jas, M., Brooks, T., Parkkonen, L., & Hämäläinen, M. S. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7(267), 1–13. https://doi.org/10.3389/fnins.2013.00267.

Prerequisites
^^^^^^^^^^^^^

- `FSL <https://fsl.fmrib.ox.ac.uk/fsl/fslwiki>`_ (needed for surface extraction).
- `osl-dynamics <https://github.com/OHBA-analysis/osl-dynamics>`_ (this installs `MNE-Python <https://mne.tools/stable/index.html>`_ as a dependency).

Input Data
^^^^^^^^^^

In this tutorial, we will use data from the `Wakeman-Henson dataset <https://www.nature.com/articles/sdata20151>`_. This is a visual perception task recorded on an Elekta MEG system with a co-registered structural MRI. The data in BIDS format::

    BIDS/
    ├── sub-01/
    │   ├── meg/
    │   │   └── sub-01_run-01_task-visual_raw_sss.fif
    │   └── anat/
    │       └── sub-01_T1w.nii.gz
    ├── ...

Output is written to ``derivatives/``.
"""

#%%
# Download the dataset
# ^^^^^^^^^^^^^^^^^^^^
# We will download example data hosted on `OSF <https://osf.io/by2tc/>`_.
#
# .. code-block:: python
#
#     import os
#
#     def get_data(name):
#         os.system(f"osf -p by2tc fetch data/{name}.zip")
#         os.system(f"unzip -o {name}.zip")
#         os.remove(f"{name}.zip")
#         return f"Data downloaded to: {name}"
#
#     # Download the dataset
#     get_data("wakeman_henson_raw_1_subject")

#%%
# Setup and Configuration
# ^^^^^^^^^^^^^^^^^^^^^^^
#
# .. code-block:: python
#
#     from pathlib import Path
#
#     import mne
#     import numpy as np
#     %matplotlib inline
#
#     from osl_dynamics import files
#     from osl_dynamics.meeg import preproc, rhino, source_recon, parcellation, Session

#%%
# Edit the cell below to match your data.
#
# .. code-block:: python
#
#     # Session info
#     subject = "01"
#     run = "01"
#     task = "visual"
#     id = f"sub-{subject}_run-{run}_task-{task}"
#
#     # Paths
#     bids_dir = Path("BIDS")
#     raw_file = bids_dir / f"sub-{subject}/meg/sub-{subject}_run-{run}_task-{task}_raw_sss.fif"
#     mri_file = bids_dir / f"sub-{subject}/anat/sub-{subject}_T1w.nii.gz"
#     output_dir = Path("derivatives")
#     qc_dir = Path("qc")
#
#     # Preprocessing parameters
#     resample_freq = 250  # Hz
#     bandpass = (1, 45)  # Hz
#     notch_freqs = [50, 100]  # Hz (mains frequency and harmonics)
#
#     # Source reconstruction parameters
#     gridstep = 8  # dipole grid resolution in mm
#     chantypes = ["mag", "grad"]  # Elekta has both magnetometers and gradiometers
#     rank = {"meg": 60}  # effective rank after MaxFilter
#
#     # Parcellation
#     parcellation_file = "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz"
#
#     print(f"Session ID: {id}")
#     print(f"Raw file: {raw_file}")
#     print(f"MRI file: {mri_file}")

#%%
# Step 1: Preprocessing
# ^^^^^^^^^^^^^^^^^^^^^
#
# We clean the sensor-level MEG data by:
#
# - Notch filtering to remove mains frequency contamination.
# - Bandpass filtering to remove slow drifts and high-frequency noise.
# - Resampling to reduce data size.
# - Detecting and annotating bad segments (outlier temporal windows).
# - Detecting bad channels (outlier sensors).
#
# Load raw data
# *************
#
# .. code-block:: python
#
#     raw = mne.io.read_raw_fif(raw_file, preload=True)

#%%
# Filter and resample
# *******************
#
# .. code-block:: python
#
#     raw = raw.notch_filter(notch_freqs)
#     raw = raw.filter(
#         l_freq=bandpass[0],
#         h_freq=bandpass[1],
#         method="iir",
#         iir_params={"order": 5, "ftype": "butter"},
#     )
#     raw = raw.resample(sfreq=resample_freq)

#%%
# Bad segment detection
# *********************
#
# We use the Generalized Extreme Studentized Deviate (G-ESD) algorithm to identify windows with outlier standard deviation. We run this separately for magnetometers and gradiometers, in both standard and ``diff`` modes (the latter catches segments where the signal changes abruptly within a window).
#
# .. code-block:: python
#
#     raw = preproc.detect_bad_segments(raw, picks="mag")
#     raw = preproc.detect_bad_segments(raw, picks="mag", mode="diff")
#     raw = preproc.detect_bad_segments(raw, picks="grad")
#     raw = preproc.detect_bad_segments(raw, picks="grad", mode="diff")

#%%
# Bad channel detection
# *********************
#
# Channels with outlier standard deviations are marked as bad.
#
# .. code-block:: python
#
#     raw = preproc.detect_bad_channels(raw, picks="mag")
#     raw = preproc.detect_bad_channels(raw, picks="grad")

#%%
# ICA artefact rejection
# **********************
#
# Automatic ICA artefact rejection to remove ECG and EOG artefacts.
# Two approaches are available:
#
# **Option A: ECG/EOG correlation** — Uses MNE-Python's built-in
# correlation-based detection.
#
# .. code-block:: python
#
#     raw, ica, ic_labels = preproc.ica_ecg_eog_correlation(raw, picks="meg")
#
# **Option B: MEGNet automatic labeling** — Uses ``mne-icalabel`` (included
# in the osl-dynamics conda environments) to classify components with a
# pre-trained deep learning model. Note, MEGNet was trained on ``'mag'``
# sensor topographies but we'll pass ``'meg'`` to include both magnetometers
# and gradiometers.
#
# .. code-block:: python
#
#     raw, ica, ic_labels = preproc.ica_label(raw, picks="meg", method="megnet")

#%%
# Save preprocessing QC plots (PSD, sum-of-squares time series, channel
# standard deviations, ICA component topographies). Check that bad segments,
# channels, and ICA components are being correctly identified.
#
# .. code-block:: python
#
#     preproc.save_qc_plots(qc_dir, id, raw, show=True, ica=ica, ic_labels=ic_labels)

#%%
# Save preprocessed data
# **********************
#
# .. code-block:: python
#
#     preproc_file = output_dir / "preprocessed" / f"{id}_preproc-raw.fif"
#     preproc_file.parent.mkdir(parents=True, exist_ok=True)
#     raw.save(preproc_file, overwrite=True)
#     print(f"Saved: {preproc_file}")

#%%
# Step 2: Surface Extraction
# ^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# We extract three surfaces from the structural MRI using FSL BET:
#
# - **Brain surface (inskull)** — used for the forward model.
# - **Inner skull (outskull)** — boundary between the brain cavity and the skull.
# - **Scalp (outskin)** — used for coregistration.
# - **Scalp including the nose (outskin_plus_nose)** — only generated if ``include_nose=True``.
#
# The names in brackets are the ones BET gives the files, which are misleading: ``inskull`` is the brain surface and ``outskull`` is the inner skull.
#
# These surfaces define the geometry needed for coregistration and source reconstruction.
#
# .. note::
#
#     **No structural MRI?** If you don't have a subject-specific MRI, you can skip this step and use the standard MNI152 brain bundled with osl-dynamics. Set ``surfaces_dir = files.mni152_surfaces.directory`` in Step 3 and pass ``allow_mri_scaling=True`` during coregistration.
#
# The output plot (``surfaces.png``) overlays the extracted surfaces on the structural MRI: the brain surface in yellow, the inner skull in cyan and the scalp in magenta. Check that each surface matches the corresponding anatomical boundary and lies inside the next. If they don't, consider using the standard MNI152 brain as a fallback.
#
# The MRI is also registered to MNI space, which is how the dipoles and parcels (defined in MNI space) are placed in the subject's head. By default this is a nonlinear registration with FSL's FNIRT, which follows the subject's anatomy more closely than an affine registration and so places the parcels more accurately, at the cost of a few minutes per subject. The ``mni_registration.png`` plot shows the edges of the MNI152 template (red) on the registered MRI, check they match the anatomy. Its title gives the overlap of the skull-stripped brain with the MNI152 brain mask and the mutual information with the template, for the registration that is used and (in brackets) the other one; these are also saved to ``mni_registration.json``. FNIRT increases the mutual information when it works, so if it does not the affine registration is used instead. A warning is printed if the registration looks poor, in which case check the plot.
#
# .. code-block:: python
#
#     surfaces_dir = str(output_dir / "anat_surfaces" / f"sub-{subject}")
#
#     rhino.extract_surfaces(
#         mri_file=str(mri_file),
#         outdir=surfaces_dir,
#         include_nose=False,
#         do_mri2mniaxes_xform=False,
#         show=True,
#     )

#%%
# Step 3: Coregistration
# ^^^^^^^^^^^^^^^^^^^^^^
#
# Coregistration aligns the MEG sensor coordinate system ("head" space) to the MRI coordinate system. We use the Polhemus fiducials (nasion, LPA, RPA) and headshape points recorded during the MEG session, and fit them to the MRI surfaces using the Iterative Closest Point (ICP) algorithm.
#
# First, let's create a ``Session``, which holds the paths of all the pipeline output files.
#
# .. code-block:: python
#
#     session = Session(
#         outdir=str(output_dir / "osl"),
#         id=id,
#         preproc_file=str(preproc_file),
#         surfaces_dir=surfaces_dir,
#         # If using standard brain: surfaces_dir=files.mni152_surfaces.directory
#     )
#     print(session)

#%%
# Extract fiducials and headshape
# *******************************
#
# The Polhemus digitization points are stored inside the FIF file. We extract them to text files that RHINO uses for coregistration.
#
# .. code-block:: python
#
#     rhino.extract_fiducials_and_headshape_from_fif(session)

#%%
# Fix stray Polhemus headshape points
# ***********************************
#
# Sometimes we want to remove some Polhemus headshape points, we have to do this manually. Note, this step has to be adapted to your specific dataset of interest.
#
# .. code-block:: python
#
#     hs = np.loadtxt(session.coreg.head_headshape_file)
#     nas = np.loadtxt(session.coreg.head_nasion_file)
#     lpa = np.loadtxt(session.coreg.head_lpa_file)
#     rpa = np.loadtxt(session.coreg.head_rpa_file)
#
#     remove = np.logical_and(hs[1] > max(lpa[1], rpa[1]), hs[2] < nas[2])
#     hs = hs[:, ~remove]
#
#     print(f"Overwriting: {session.coreg.head_headshape_file}")
#     np.savetxt(session.coreg.head_headshape_file, hs)

#%%
# Run coregistration
# ******************
#
# Key parameters:
#
# - ``use_nose=False`` — Should we use the nose in the coregistration? (the nose is often removed when an MRI is defaced, in this scenario you shouldn't use the nose).
# - ``allow_mri_scaling=False`` — Don't scale the MRI to fit the headshape. Set ``True`` if using the MNI152 standard brain, which needs to be scaled to match the subject's head size.
#
# .. code-block:: python
#
#     rhino.coregister_head_and_mri(
#         session,
#         use_nose=False,
#         allow_mri_scaling=False,  # set True if using MNI152 standard brain
#         show=True,
#     )

#%%
# The coregistration plot is saved automatically to ``session.coreg_dir/coreg.png``. The 3D plot shows the MEG sensors (blue), headshape points (red dots), fiducials, and MRI surfaces. Check that the headshape points sit on the scalp surface and the sensors surround the head correctly. The QC report copies this plot automatically when generated.
#
# If the coregistration looks off, you can try:
#
# - Removing stray headshape points with ``rhino.remove_stray_headshape_points``.
# - Manually editing the headshape/fiducial text files in ``session.coreg_dir``.
# - Setting ``use_nose=False``.

#%%
# Step 4: Forward Model
# ^^^^^^^^^^^^^^^^^^^^^
#
# The forward model (lead field matrix) describes how a dipole at each source location projects onto the MEG sensors. We use a Single Layer (Single Shell) head model based on the inner skull surface. A dipole is placed at each voxel of the MNI152 brain mask (transformed into the subject's MRI space), so the dipoles are at the same MNI coordinates for every subject and match the voxels of the parcellation files.
#
# - ``model="Single Layer"`` — Single shell head model (standard for MEG).
# - ``gridstep=8`` — 8 mm MNI grid, which matches the 8 mm parcellation files. Smaller values give finer resolution but are slower.
#
# .. code-block:: python
#
#     rhino.forward_model(session, model="Single Layer", gridstep=gridstep)

#%%
# Step 5: Source Reconstruction
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# We use an LCMV (Linearly Constrained Minimum Variance) beamformer to project the sensor data into source space. The beamformer computes a spatial filter for each voxel that passes activity from that location while suppressing interference from elsewhere.
#
# Key parameters:
#
# - ``chantypes=["mag", "grad"]`` — Use both magnetometers and gradiometers (Elekta systems). For CTF, use ``["mag"]``.
# - ``rank={"meg": 60}`` — Effective rank of the data after MaxFilter. Elekta data is typically rank 60-64.
#
# The sensor data is read from ``session.preproc_file``. The source reconstruction and parcellation functions also accept ``data``, a Raw/Epochs object or the path to a fif file, if you want to use different data.
#
# Compute beamformer weights
# **************************
#
# .. code-block:: python
#
#     source_recon.lcmv_beamformer(session, chantypes=chantypes, rank=rank)

#%%
# Step 6: Parcellation
# ^^^^^^^^^^^^^^^^^^^^
#
# We reduce the source space to a smaller number of parcel time courses using a brain atlas. This makes the data more manageable for downstream analysis. See the :ref:`parcellations page <parcellations>` for the full list of available parcellations.
#
# ``parcellate_lcmv`` assigns each dipole of the forward model to parcels using its MNI coordinate and calculates each parcel time course from the sensor data with the beamformer weights. Bad segments are automatically excluded.
#
# - The time course of each parcel is the first principal component of the dipoles in the parcel (weighted by the parcellation).
# - ``orthogonalization="symmetric"`` — Apply symmetric orthogonalization to reduce spatial leakage between parcels.
#
# .. code-block:: python
#
#     parcel_data = parcellation.parcellate_lcmv(
#         session,
#         parcellation_file,
#         orthogonalization="symmetric",
#     )
#     print(f"Parcel data shape: {parcel_data.shape} (parcels x time)")

#%%
# If you need the voxel time courses (on a regular MNI grid), you can apply the beamformer with ``apply_lcmv_beamformer``. These can also be parcellated with ``parcellation.parcellate``. To get the time course at a specific MNI coordinate, use ``virtual_electrodes``, which computes the beamformer weights for a dipole at the exact location:
#
# .. code-block:: python
#
#     voxel_data, voxel_coords = source_recon.apply_lcmv_beamformer(session)
#     print(f"Voxel data shape: {voxel_data.shape} (voxels x time)")
#
#     # Time courses at MNI coordinates (in mm)
#     ve_data = source_recon.virtual_electrodes(session, [[-42, -22, 10], [42, -22, 10]])

#%%
# Save parcellated data
# *********************
#
# We save the parcel time courses as a FIF file. The ``extra_chans="stim"`` option preserves any stimulus channels from the original recording. The parcellation (the atlas, orthogonalization and the names of the parcel channels, ``parcel_0``, ``parcel_1``, ...) is recorded in the description of the file, in the same way as osl-ephys records it.
#
# .. code-block:: python
#
#     parc_fif = str(output_dir / "osl" / id / "lcmv-parc-raw.fif")
#     parcellation.save_as_fif(
#         parcel_data,
#         session.preproc_file,
#         extra_chans="stim",
#         filename=parc_fif,
#         record={
#             "parcellation_file": parcellation_file,
#             "orthogonalization": "symmetric",
#         },
#     )
#     print(f"Saved: {parc_fif}")

#%%
# A good sanity check is to plot the PSD of each parcel. We expect to see an alpha peak (~10 Hz) that is strongest in posterior parcels. If this is absent or the spectra look unusual, something may have gone wrong in the pipeline. You can also pass ``power_maps=True`` to generate band-limited power maps on the cortical surface.
#
# .. code-block:: python
#
#     parcellation.save_qc_plots(qc_dir, id, parc_fif, parcellation_file, show=True)

#%%
# Summary and Next Steps
# ^^^^^^^^^^^^^^^^^^^^^^
#
# We have completed the full MEG preprocessing pipeline:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 5 25 40
#
#    * - Step
#      - Name
#      - Output
#    * - 1
#      - Preprocessing
#      - ``derivatives/preprocessed/{id}_preproc-raw.fif``
#    * - 2
#      - Surface extraction
#      - ``derivatives/anat_surfaces/sub-{subject}/``
#    * - 3
#      - Coregistration
#      - ``derivatives/osl/{id}/coreg/``
#    * - 4
#      - Forward model
#      - ``derivatives/osl/{id}/coreg/model-fwd.fif``
#    * - 5
#      - Source reconstruction
#      - ``derivatives/osl/{id}/src/filters-lcmv.h5``
#    * - 6
#      - Parcellation
#      - ``derivatives/osl/{id}/lcmv-parc-raw.fif``
#
# Loading the parcellated data
# ****************************
#
# The final output can be loaded for downstream analysis::
#
#     from osl_dynamics.data import Data
#
#     data = Data(parc_fif, picks="misc", reject_by_annotation="omit")
#
# Where to go from here
# *********************
#
# - **Canonical HMM analysis** — See `here <https://github.com/OHBA-analysis/Canonical-HMM-Networks>`_ for notebooks applying a canonical HMM to the parcellated data.
# - **Batch processing** — See the `batch scripts <https://github.com/OHBA-analysis/osl-dynamics/tree/main/examples/meg_preproc>`_ for processing many sessions in parallel.
# - **Analysis** — See the :doc:`tutorials <../tutorials>` page for further tutorials for static and dynamic network analysis.
#
# Notes on CTF and OPM data
# *************************
#
# This tutorial uses Elekta MEG data. If you are working with different MEG systems (or EEG) see `Canonical-HMM-Networks <https://github.com/OHBA-analysis/Canonical-HMM-Networks>`_. Note:
#
# - **CTF:** Use ``mne.io.read_raw_ctf()`` to load data. Set ``chantypes=["mag"]`` and adjust ``rank`` (CTF data is not MaxFiltered, so the rank is typically higher). Fiducials/headshape points may need to be extracted from a ``.pos`` file rather than the data file — pass ``pos_file`` to ``Session``.
# - **OPM:** Loading depends on the OPM system. Adjust ``chantypes`` and ``rank`` accordingly.

# sphinx_gallery_thumbnail_path = "_static/tutorial_thumbs/0-1_meg_preprocessing.png"
