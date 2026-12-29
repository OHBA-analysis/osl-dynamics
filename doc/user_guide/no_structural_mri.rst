.. _no-structural-mri:

No Structural MRI
=================

Use a template head, scaled to the subject's digitized headshape during the coregistration. For the MNI152 template:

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
---------------------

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
