M/EEG Processing
================

The models in osl-dynamics are trained on **parcel time courses**: one time course per brain region, reconstructed from the sensors. :mod:`osl_dynamics.meeg <osl_dynamics.meeg>` takes raw recordings all the way there. This page describes the steps and the software behind them; the :doc:`MEG Preprocessing tutorial </tutorials_build/0-1_meg_preprocessing>` runs them on one session, the :doc:`batch processing tutorials </tutorial_sections/meeg_processing>` on many sessions in parallel.

.. toctree::
   :maxdepth: 1
   :hidden:

   Parcellations <parcellations/index>

Software
--------

osl-dynamics combines the standard tools into one pipeline with consistent file handling and quality-control outputs:

- `MNE-Python <https://mne.tools>`_ reads the raw data and provides filtering, ICA, the BEM surfaces, the forward model and the core of the LCMV beamformer. Every stage works on MNE :class:`~mne.io.Raw` or :class:`~mne.Epochs` objects, so MNE functions can be mixed in anywhere.
- `FSL <https://fsl.fmrib.ox.ac.uk>`_ processes the structural MRI (BET for the surfaces, FLIRT and FNIRT for the MNI registration). Only the surface extraction step needs it, found through :code:`FSLDIR`.
- `mne-icalabel <https://mne.tools/mne-icalabel>`_ labels ICA components (MEGNet for MEG, ICLabel for EEG).
- Elekta/MEGIN MaxFilter (licensed, optional) for Elekta data, and the adaptive multipole model (AMM) for OPM data.
- `osl-files <https://github.com/OHBA-analysis/osl-files>`_ holds the parcellations, masks and templates, downloaded on first use.

Pipeline
--------

Each step reads the files written by the steps before it and writes its own at paths held by a :class:`~osl_dynamics.meeg.session.Session`, so any step can be rerun on its own and every intermediate file inspected.

.. list-table::
   :header-rows: 1
   :widths: 18 52 15 15

   * - Step
     - What it does
     - Software
     - Functions
   * - Interference rejection (optional)
     - Signal space separation of Elekta data, or AMM for OPM data.
     - MaxFilter, osl-dynamics
     - :func:`~osl_dynamics.meeg.maxfilter.run_maxfilter`, :func:`~osl_dynamics.meeg.amm.apply_amm`
   * - Preprocessing
     - Filtering, resampling, bad segment and bad channel detection, and ICA rejection of cardiac and ocular artefacts.
     - MNE-Python, mne-icalabel
     - :mod:`~osl_dynamics.meeg.preproc`
   * - Surface extraction
     - Scalp, inner skull and brain surfaces from the T1 MRI, and the MRI registered to MNI space (affine, then nonlinear if it improves the fit).
     - FSL
     - :func:`~osl_dynamics.meeg.rhino.extract_surfaces`
   * - Coregistration
     - RHINO aligns the MEG head coordinates to the MRI: the fiducials first, then the digitized headshape points to the scalp surface.
     - osl-dynamics
     - :func:`~osl_dynamics.meeg.rhino.coregister_head_and_mri`
   * - Forward model
     - A single-layer (MEG) or triple-layer (EEG) BEM, with sources on an MNI grid so that every subject has sources at the same coordinates as the parcellation voxels.
     - MNE-Python
     - :func:`~osl_dynamics.meeg.rhino.forward_model`
   * - Source reconstruction
     - An LCMV beamformer: a spatial filter per source estimated from the data covariance, with the orientation of maximum power. Filters can be applied to any data from the session or to a single coordinate (virtual electrode).
     - MNE-Python, osl-dynamics
     - :func:`~osl_dynamics.meeg.source_recon.lcmv_beamformer`, :func:`~osl_dynamics.meeg.source_recon.apply_lcmv_beamformer`, :func:`~osl_dynamics.meeg.source_recon.virtual_electrodes`
   * - Parcellation
     - One time course per parcel of an atlas: the first principal component of the parcel's voxels, computed straight from the sensor data. See the :doc:`parcellations page <parcellations/index>`.
     - osl-dynamics
     - :func:`~osl_dynamics.meeg.parcellation.parcellate_lcmv`, :func:`~osl_dynamics.meeg.parcellation.parcellate`
   * - Orthogonalization (optional)
     - Symmetric orthogonalization [1]_ removes the zero-lag correlations between parcels caused by spatial leakage, needed for connectivity measures such as amplitude envelope correlation.
     - osl-dynamics
     - :func:`~osl_dynamics.meeg.parcellation.symmetric_orthogonalization`, or :code:`orthogonalization="symmetric"` in :func:`~osl_dynamics.meeg.parcellation.parcellate_lcmv` and :func:`~osl_dynamics.meeg.parcellation.parcellate`
   * - Sign flipping
     - The sign of a beamformed parcel time course is arbitrary and differs between sessions. Each session's parcels are flipped to match a template covariance, so that sessions can be pooled for group-level models.
     - osl-dynamics
     - :meth:`Data.align_channel_signs <osl_dynamics.data.Data.align_channel_signs>` (:doc:`tutorial </tutorials_build/0-2_sign_flipping>`)
   * - Quality control
     - PSDs and power maps of the parcel time courses, and an HTML report with one row per session next to its QC plots.
     - osl-dynamics
     - :func:`~osl_dynamics.meeg.parcellation.save_qc_plots`, :func:`~osl_dynamics.meeg.report.generate_report`

The output is a FIF file with one channel per parcel, which :class:`~osl_dynamics.data.Data` loads directly. :func:`~osl_dynamics.meeg.parallel.run` runs any step over many sessions in parallel.

.. _no-structural-mri:

No structural MRI
-----------------

Use a template head, scaled to the subject's digitized headshape during the coregistration. We recommend the MNI152 template, for all ages:

.. code-block:: python

    from osl_dynamics import files
    from osl_dynamics.meeg import Session, rhino

    session = Session(
        outdir=outdir,
        id=id,
        preproc_file=preproc_file,
        surfaces_dir=files.mni152_surfaces.directory,
    )
    rhino.extract_fiducials_and_headshape_from_fif(session)
    rhino.remove_stray_headshape_points(session)
    rhino.coregister_head_and_mri(session, use_nose=False, allow_mri_scaling="headshape")

The options for :code:`allow_mri_scaling` in :func:`~osl_dynamics.meeg.rhino.coregister_head_and_mri` are:

- :code:`"headshape"`: fits the width, length and height of the head to the headshape points, which should cover the whole scalp.
- :code:`"fiducials"`: fits one overall size to the fiducials. Use this if there are few headshape points.
- :code:`True`: :code:`"headshape"`, or :code:`"fiducials"` (with a warning) if there are fewer than 10 headshape points.
- :code:`False` (default): no scaling. Use this for a subject's own MRI.

If some subjects have their own MRI, use the same kind of head model in every group you compare.

Age-matched templates
^^^^^^^^^^^^^^^^^^^^^

The `Neurodevelopmental MRI Database <https://jerlab.sc.edu/projects/neurodevelopmental-mri-database/>`_ has average MRIs of healthy people from infancy to 89 years. It is free for non-commercial use, and is not included in osl-dynamics.

1. Join the `project on NITRC <https://www.nitrc.org/projects/neurodevdata/>`_, accept the terms of use, and download the archive for the ages you need.
2. Pick the whole-head, bias-corrected T1 average for the subject's age, e.g. :code:`ANTS70-74Years3T_head_bias_corrected.nii.gz`. The brain-only averages cannot be used.
3. Extract its surfaces with FSL, once per age:

   .. code-block:: python

       rhino.extract_surfaces(
           mri_file="ANTS70-74Years3T_head_bias_corrected.nii.gz",
           outdir="templates/70-74",
           include_nose=False,
       )

   If the MRI is rejected because its sform code is 0, copy the qform to the sform first: :code:`fslorient -copyqform2sform <file>`.
4. Check :code:`surfaces.png` and :code:`mni_registration.png` in the output folder.
5. Follow the steps for the MNI152 template above, with :code:`surfaces_dir="templates/70-74"`.

Always coregister with :code:`use_nose=False`: the nose is not reliable in these templates. A template of healthy people does not capture atrophy due to disease, and choosing it by age can itself add differences between ages, so check that results across ages also hold with one template for everyone. Cite the papers listed on the database's page.

References
----------

.. [1] Colclough, G. L. et al. (2015). A symmetric multivariate leakage correction for MEG connectomes. NeuroImage, 117, 439-448.
