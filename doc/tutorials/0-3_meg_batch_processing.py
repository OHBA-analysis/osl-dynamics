"""
Cam-CAN: MEG Batch Processing
=============================

This tutorial shows how to process a large MEG dataset in batch using
osl-dynamics' parallel processing utilities. We use the
`Cam-CAN dataset <https://opendata.mrc-cbu.cam.ac.uk/projects/camcan/>`_
as an example.

The pipeline mirrors the single-session tutorial
(:doc:`MEG Processing <0-1_meg_preprocessing>`) but wraps each
step in a function that is dispatched across sessions using
``osl_dynamics.meeg.parallel.run``.

Prerequisites
^^^^^^^^^^^^^

- `FSL <https://fsl.fmrib.ox.ac.uk/fsl/fslwiki>`_ (needed for surface extraction).
- `osl-dynamics <https://github.com/OHBA-analysis/osl-dynamics>`_.

Input Data
^^^^^^^^^^

The Cam-CAN dataset contains resting-state (``rest``), sensorimotor
(``smt``) and passive stimulation (``passive``) MEG recordings from
~650 subjects. The raw data has already been MaxFiltered. Each subject
also has a structural MRI. The data is organized as::

    cc700/
    ├── meg/
    │   └── pipeline/release005/BIDSsep/
    │       ├── derivatives_rest/...
    │       ├── derivatives_smt/...
    │       └── derivatives_passive/...
    └── mri/
        └── pipeline/release004/BIDS_20190411/anat/
            └── sub-*/anat/sub-*_T1w.nii.gz

The output of this script is written to ``derivatives/``.
"""

#%%
# Step 0: Find File Paths
# ^^^^^^^^^^^^^^^^^^^^^^^
#
# First, we locate all raw MEG files and their corresponding T1w
# structural MRIs and save them to a CSV file. This CSV acts as
# the session manifest for all subsequent steps.
#
# .. code-block:: python
#
#     from glob import glob
#     from pathlib import Path
#     import re
#     import pandas as pd
#
#     # Raw data directory
#     raw_dir = "/path/to/cc700"
#     anat_dir = f"{raw_dir}/mri/pipeline/release004/BIDS_20190411/anat"
#
#     # Find MaxFiltered MEG files for all three tasks
#     inputs = []
#     for task in ["rest", "smt", "passive"]:
#         inputs += sorted(
#             glob(
#                 f"{raw_dir}/meg/pipeline/release005/BIDSsep"
#                 f"/derivatives_{task}/aa/AA_movecomp"
#                 f"/aamod_meg_maxfilt_00002/sub-*"
#                 f"/mf2pt2_sub-*_ses-{task}_task-{task}_meg.fif"
#             )
#         )
#
#     # Build a table of sessions, keeping only those with a structural MRI
#     rows = []
#     for fpath in inputs:
#         match = re.search(r"(sub-[A-Za-z0-9]+)_ses-(\w+)_task-(\w+)_meg\.fif", fpath)
#         if match:
#             subject = match.group(1)
#             task = match.group(2)
#             mri_file = f"{anat_dir}/{subject}/anat/{subject}_T1w.nii.gz"
#             if not Path(mri_file).exists():
#                 continue
#             rows.append({
#                 "id": f"{subject}_task-{task}",
#                 "subject": subject,
#                 "task": task,
#                 "raw_file": fpath,
#                 "mri_file": mri_file,
#             })
#
#     df = pd.DataFrame(rows)
#     print(f"Found {len(df)} sessions from {df['subject'].nunique()} subjects")
#     print(f"Tasks: {df['task'].value_counts().to_dict()}")
#
#     df.to_csv("sessions.csv", index=False)
#     print("Saved sessions.csv")

#%%
# Step 1: Preprocessing
# ^^^^^^^^^^^^^^^^^^^^^
#
# We define a function that preprocesses a single session and use
# ``parallel.run`` to dispatch it across sessions.
#
# Each session is independently:
#
# - Notch filtered at 50 and 100 Hz.
# - Bandpass filtered (0.5–80 Hz, 5th-order Butterworth).
# - Downsampled to 250 Hz.
# - Checked for bad segments and channels.
# - QC plots saved.
#
# .. code-block:: python
#
#     from pathlib import Path
#     import pandas as pd
#     import mne
#     import matplotlib
#     matplotlib.use("Agg")
#     from osl_dynamics.meeg import parallel, preproc, Session
#
#     output_dir = Path("derivatives")
#     qc_dir = Path("qc")
#     log_dir = Path("logs/1_preproc")
#
#     sessions = pd.read_csv("sessions.csv").to_dict("records")
#
#
#     def process_session(session):
#         """Preprocess a single session."""
#
#         raw = mne.io.read_raw_fif(session["raw_file"], preload=True)
#
#         raw = raw.notch_filter([50, 100])
#         raw = raw.filter(
#             l_freq=0.5,
#             h_freq=80,
#             method="iir",
#             iir_params={"order": 5, "ftype": "butter"},
#         )
#         raw = raw.resample(sfreq=250)
#
#         raw = preproc.detect_bad_segments(raw, picks="mag")
#         raw = preproc.detect_bad_segments(raw, picks="mag", mode="diff")
#         raw = preproc.detect_bad_segments(raw, picks="grad")
#         raw = preproc.detect_bad_segments(raw, picks="grad", mode="diff")
#
#         raw = preproc.detect_bad_channels(raw, picks="mag")
#         raw = preproc.detect_bad_channels(raw, picks="grad")
#
#         preproc.save_qc_plots(qc_dir, session["id"], raw)
#
#         preproc_out_dir = output_dir / "preprocessed"
#         preproc_out_dir.mkdir(parents=True, exist_ok=True)
#         outfile = preproc_out_dir / f"{session['id']}_preproc-raw.fif"
#         raw.save(outfile, overwrite=True)
#
#
#     if __name__ == "__main__":
#         parallel.run(
#             process_session,
#             items=sessions,
#             output_dir=output_dir,
#             log_dir=log_dir,
#             qc_dir=qc_dir,
#             n_workers=8,
#         )

#%%
# Step 2: Surface Extraction
# ^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Surface extraction only needs to be done once per subject (not per
# session), so we deduplicate by subject before dispatching.
#
# .. code-block:: python
#
#     from pathlib import Path
#     import pandas as pd
#     from osl_dynamics.meeg import parallel, rhino, Session
#
#     output_dir = Path("derivatives")
#     log_dir = Path("logs/2_surfaces")
#
#     df = pd.read_csv("sessions.csv")
#     subjects = []
#     for _, row in df.drop_duplicates("subject").iterrows():
#         subjects.append({
#             "id": row["subject"],
#             "subject": row["subject"],
#             "mri_file": row["mri_file"],
#         })
#
#
#     def process_subject(subject):
#         """Extract surfaces for a single subject."""
#
#         outdir = output_dir / "anat_surfaces" / subject["subject"]
#
#         rhino.extract_surfaces(
#             mri_file=subject["mri_file"],
#             outdir=str(outdir),
#             include_nose=False,
#         )
#
#
#     if __name__ == "__main__":
#         parallel.run(
#             process_subject,
#             items=subjects,
#             log_dir=log_dir,
#             n_workers=8,
#         )

#%%
# Step 3: Coregistration
# ^^^^^^^^^^^^^^^^^^^^^^
#
# The coregistration step also includes a dataset-specific function to
# remove stray Polhemus headshape points. You will likely need to adapt
# ``fix_headshape_points`` for your own dataset.
#
# .. code-block:: python
#
#     from pathlib import Path
#     import numpy as np
#     import pandas as pd
#     from osl_dynamics.meeg import parallel, rhino, Session
#
#     output_dir = Path("derivatives")
#     qc_dir = Path("qc")
#     log_dir = Path("logs/3_coreg")
#
#     sessions = pd.read_csv("sessions.csv").to_dict("records")
#
#
#     def fix_headshape_points(session_files):
#         coreg = session_files.coreg
#
#         hs = np.loadtxt(coreg.head_headshape_file)
#         nas = np.loadtxt(coreg.head_nasion_file)
#         lpa = np.loadtxt(coreg.head_lpa_file)
#         rpa = np.loadtxt(coreg.head_rpa_file)
#
#         # Drop nasion by 4cm and remove headshape points more than 7cm away
#         nas[2] -= 40
#         distances = np.sqrt(
#             (nas[0] - hs[0]) ** 2 + (nas[1] - hs[1]) ** 2 + (nas[2] - hs[2]) ** 2
#         )
#         keep = distances > 70
#         hs = hs[:, keep]
#
#         # Remove anything outside of rpa
#         keep = hs[0] < rpa[0]
#         hs = hs[:, keep]
#
#         # Remove anything outside of lpa
#         keep = hs[0] > lpa[0]
#         hs = hs[:, keep]
#
#         # Remove headshape points on the neck
#         remove = hs[2] < min(lpa[2], rpa[2]) - 4
#         hs = hs[:, ~remove]
#
#         np.savetxt(coreg.head_headshape_file, hs)
#
#
#     def process_session(session):
#         """Coregister a single session."""
#
#         preproc_file = str(output_dir / "preprocessed" / f"{session['id']}_preproc-raw.fif")
#         surfaces_dir = str(output_dir / "anat_surfaces" / session["subject"])
#
#         session_files = Session(
#             outdir=str(output_dir / "osl"),
#             id=session["id"],
#             preproc_file=preproc_file,
#             surfaces_dir=surfaces_dir,
#         )
#
#         rhino.extract_fiducials_and_headshape_from_fif(session_files)
#
#         parallel.log("Fixing headshape points...")
#         fix_headshape_points(session_files)
#
#         rhino.coregister_head_and_mri(session_files, use_nose=False)
#
#
#     if __name__ == "__main__":
#         parallel.run(
#             process_session,
#             items=sessions,
#             output_dir=output_dir,
#             log_dir=log_dir,
#             qc_dir=qc_dir,
#             n_workers=8,
#         )

#%%
# Step 4: Forward Model and Source Reconstruction
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# This step computes the forward model and LCMV beamformer weights for
# each session.
#
# .. code-block:: python
#
#     from pathlib import Path
#     import pandas as pd
#     import matplotlib
#     matplotlib.use("Agg")
#     from osl_dynamics.meeg import parallel, rhino, source_recon, Session
#
#     output_dir = Path("derivatives")
#     qc_dir = Path("qc")
#     log_dir = Path("logs/4_source_recon")
#
#     sessions = pd.read_csv("sessions.csv").to_dict("records")
#
#
#     def process_session(session):
#         """Source reconstruct a single session."""
#
#         preproc_file = str(output_dir / "preprocessed" / f"{session['id']}_preproc-raw.fif")
#         surfaces_dir = str(output_dir / "anat_surfaces" / session["subject"])
#
#         session_files = Session(
#             outdir=str(output_dir / "osl"),
#             id=session["id"],
#             preproc_file=preproc_file,
#             surfaces_dir=surfaces_dir,
#         )
#
#         rhino.forward_model(session_files, model="Single Layer", gridstep=8)
#
#         source_recon.lcmv_beamformer(session_files, chantypes=["mag", "grad"], rank={"meg": 60})
#
#
#     if __name__ == "__main__":
#         parallel.run(
#             process_session,
#             items=sessions,
#             output_dir=output_dir,
#             log_dir=log_dir,
#             qc_dir=qc_dir,
#             n_workers=8,
#         )

#%%
# Step 5: Parcellation
# ^^^^^^^^^^^^^^^^^^^^
#
# The final step applies the beamformer, parcellates the voxel data, and
# saves the output. See the :ref:`parcellations page <parcellations>` for
# the full list of available parcellations.
#
# .. code-block:: python
#
#     from pathlib import Path
#     import pandas as pd
#     import matplotlib
#     matplotlib.use("Agg")
#     from osl_dynamics.meeg import parallel, parcellation, Session
#
#     output_dir = Path("derivatives")
#     qc_dir = Path("qc")
#     log_dir = Path("logs/5_parc")
#
#     sessions = pd.read_csv("sessions.csv").to_dict("records")
#
#
#     def process_session(session):
#         """Parcellate a single session."""
#
#         preproc_file = str(output_dir / "preprocessed" / f"{session['id']}_preproc-raw.fif")
#         surfaces_dir = str(output_dir / "anat_surfaces" / session["subject"])
#
#         session_files = Session(
#             outdir=str(output_dir / "osl"),
#             id=session["id"],
#             preproc_file=preproc_file,
#             surfaces_dir=surfaces_dir,
#         )
#
#         parcellation_file = "atlas-DK_nparc-54_space-MNI_res-8x8x8.nii.gz"
#
#         parcel_data = parcellation.parcellate_lcmv(
#             session_files,
#             parcellation_file=parcellation_file,
#             orthogonalization="symmetric",
#         )
#
#         parc_fif = str(output_dir / "osl" / session["id"] / "lcmv-parc-raw.fif")
#         parcellation.save_as_fif(
#             parcel_data,
#             preproc_file,
#             extra_chans="stim",
#             filename=parc_fif,
#             record={
#                 "parcellation_file": parcellation_file,
#                 "orthogonalization": "symmetric",
#             },
#         )
#
#         parcellation.save_qc_plots(
#             qc_dir, session["id"], parc_fif, parcellation_file
#         )
#
#
#     if __name__ == "__main__":
#         parallel.run(
#             process_session,
#             items=sessions,
#             output_dir=output_dir,
#             log_dir=log_dir,
#             qc_dir=qc_dir,
#             n_workers=8,
#         )

#%%
# Sign Flipping (optional)
# ^^^^^^^^^^^^^^^^^^^^^^^^
#
# Source reconstruction leaves the sign of each parcel time course
# arbitrary, so the same parcel can have opposite polarity in different
# sessions. Before pooling sessions to train a model we align these signs
# against a common **template covariance**. Here each session is flipped on
# its own, so we need the template before processing the sessions: build it
# once and save it to disk — then every session is flipped to match it. The
# template usually comes from the same dataset (e.g. a reference session, or
# :func:`sign_flipping.build_template_mne_raw
# <osl_dynamics.data.sign_flipping.build_template_mne_raw>` on the
# parcellated fifs of a pilot batch); it only needs to come from another
# dataset if you want to match that dataset's signs. See the
# :doc:`Sign Flipping tutorial <0-2_sign_flipping>` for how to build and save
# ``template_cov.npy``.
#
# With a saved template, :func:`sign_flipping.sign_flip
# <osl_dynamics.data.sign_flipping.sign_flip>` flips the ``parcel_data``
# array directly, so we can align the signs just before saving and the fif
# we write out is already sign aligned. It takes the parcel data (shape
# ``(parcels, time)``) and a template covariance (a path or an array), and
# returns the flipped data:
#
# .. code-block:: python
#
#     from osl_dynamics.data import sign_flipping
#
#     parcel_data = parcellation.parcellate_lcmv(...)  # (parcels, time)
#
#     parcel_data, flips, corr = sign_flipping.sign_flip(
#         parcel_data,
#         template_cov="template_cov.npy",
#     )
#
#     parcellation.save_as_fif(
#         parcel_data,
#         preproc_file,
#         extra_chans="stim",
#         filename=parc_fif,
#         record={
#             "parcellation_file": parcellation_file,
#             "orthogonalization": "symmetric",
#         },
#     )
#
# If you have already saved the parcellated fifs, you can instead flip them
# as a separate step with :func:`sign_flipping.sign_flip_mne_raw
# <osl_dynamics.data.sign_flipping.sign_flip_mne_raw>`, which reads a fif
# (or ``mne.io.Raw``) and writes the sign-aligned fif.

#%%
# QC Report
# ^^^^^^^^^
#
# Each step that is passed ``qc_dir`` writes ``qc/report.html`` when it
# finishes, with what has been saved so far. Open it in a browser. It is a
# table with one row per session next to the QC plots of the selected
# session:
#
# - The table holds the numbers the steps save: the percentage of bad
#   segments and the number of bad channels (step 1), the overlap and mutual
#   information of the MRI with the MNI152 template after registration
#   (step 2) and the distance of the headshape points from the scalp after
#   coregistration (step 3). Click a column to sort by it, which puts the
#   worst sessions first. Values far from the rest of their column are
#   highlighted.
# - The tabs show the plots of the selected session: the preprocessing plots
#   (sensor-level PSD first), the extracted surfaces, the registration to MNI
#   space (the red lines are the edges of the MNI152 template, they should
#   follow the anatomy), the coregistration and the PSD of the parcel time
#   courses.
# - The up/down arrow keys move between sessions and left/right between
#   tabs.
#
# With many sessions it is quicker to sort by each metric and look at the
# plots of the worst sessions than to page through all of them. The report
# and its plots are all in ``qc/``, so that directory can be copied or
# served on its own.

#%%
# Summary
# ^^^^^^^
#
# Each step can be run as a standalone script. The ``parallel.run``
# utility handles multiprocessing, logging, and error recovery.
#
# The end of each session is printed to the screen, with the time it took.
# Everything else (the output of MNE, osl-dynamics, etc.) is written to a
# log file for the session in the ``logs/`` directory — check these if a
# session fails. Use ``parallel.log`` in the processing function to print a
# message to the screen as well, and ``parallel.warning`` for a session that
# finishes without everything it was meant to produce.
#
# When a step finishes, the number of sessions that were ok, partial (had
# warnings) and failed (raised an exception) is printed, with the warnings and
# errors they stopped on.
#
# The final parcellated data can be loaded for downstream analysis::
#
#     from osl_dynamics.data import Data
#
#     training_data = Data(
#         "derivatives/osl/sub-*/lcmv-parc-raw.fif",
#         picks="misc",
#         reject_by_annotation="omit",
#     )
#
# See the :doc:`tutorials <../tutorials>` page for static and dynamic
# network analysis tutorials.

# sphinx_gallery_thumbnail_path = "_static/tutorial_thumbs/0-3_meg_batch_processing.png"
