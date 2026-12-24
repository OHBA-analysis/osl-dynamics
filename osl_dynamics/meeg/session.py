"""The files of a session in the source reconstruction pipeline.

Each step of the pipeline (coregistration, forward model, LCMV beamformer,
parcellation) reads the files written by the steps before it and writes its
own at the paths held by a :class:`Session`, so a step can be rerun on its own,
sessions can be processed in parallel and every intermediate file can be
inspected (e.g. with fsleyes).
"""

from __future__ import annotations

import json
import os

import mne


class SurfaceFilenames:
    """Container for surface extraction file paths.

    Parameters
    ----------
    root : str
        Root directory for surface files.
    """

    def __init__(self, root: str):
        self.root = root

        # Nifti files
        self.mri_file = f"{root}/smri.nii.gz"

        # Empty image with the grid and sform of the MRI before it was scaled,
        # only written by rhino.scale_surfaces_to_headshape. The nonlinear
        # registration to MNI space is defined in this space, and the file marks
        # the surfaces as already scaled
        self.mri_unscaled_file = f"{root}/smri_unscaled.nii.gz"

        # Transformations
        self.mni2mri_flirt_xform_file = f"{root}/mni2mri_flirt_xform.txt"
        self.mni_mri_t_file = f"{root}/mni_mri-trans.fif"

        # Registration to MNI space (affine, and nonlinear if requested)
        self.mri_mni_affine_file = f"{root}/smri_mni_affine.nii.gz"
        self.mri2mni_warp_file = f"{root}/mri2mni_warpcoef.nii.gz"
        self.mri_mni_nonlinear_file = f"{root}/smri_mni_nonlinear.nii.gz"
        self.mni_registration_plot_file = f"{root}/mni_registration.png"
        self.surfaces_plot_file = f"{root}/surfaces.png"
        self.mni_registration_quality_file = f"{root}/mni_registration.json"

        # BET mesh / surfaces
        self.bet_outskin_mesh_vtk_file = f"{root}/outskin_mesh.vtk"
        self.bet_inskull_mesh_vtk_file = f"{root}/inskull_mesh.vtk"
        self.bet_outskull_mesh_vtk_file = f"{root}/outskull_mesh.vtk"
        self.bet_outskin_mesh_file = f"{root}/outskin_mesh.nii.gz"
        self.bet_outskin_plus_nose_mesh_file = f"{root}/outskin_plus_nose_mesh.nii.gz"
        self.bet_inskull_mesh_file = f"{root}/inskull_mesh.nii.gz"
        self.bet_outskull_mesh_file = f"{root}/outskull_mesh.nii.gz"

    def check_files(self) -> None:
        """Raise an error if a file needed to coregister is missing.

        These are the files read by :func:`rhino.coregister_head_and_mri
        <osl_dynamics.meeg.rhino.coregister_head_and_mri>`,
        :func:`rhino.save_coregistration_files
        <osl_dynamics.meeg.rhino.save_coregistration_files>` and
        :func:`rhino.scale_surfaces_to_headshape
        <osl_dynamics.meeg.rhino.scale_surfaces_to_headshape>`. The surfaces
        written by :func:`rhino.extract_surfaces
        <osl_dynamics.meeg.rhino.extract_surfaces>` and
        :func:`rhino.scale_surfaces_to_headshape
        <osl_dynamics.meeg.rhino.scale_surfaces_to_headshape>`, and the MNI152
        surfaces (:code:`files.mni152_surfaces.directory`), all have them.
        """
        required = [
            self.mri_file,
            self.mni_mri_t_file,
            self.bet_outskin_mesh_file,
            self.bet_inskull_mesh_file,
            self.bet_outskull_mesh_file,
            self.bet_outskin_mesh_vtk_file,
            self.bet_inskull_mesh_vtk_file,
            self.bet_outskull_mesh_vtk_file,
        ]
        missing = [f for f in required if not os.path.exists(f)]
        if not missing:
            return
        if os.path.exists(self.mri_file):
            # The MRI is written first, so the step writing the surfaces
            # did not finish
            hint = (
                "Writing the surfaces did not finish. Rerun "
                "rhino.extract_surfaces (or rhino.scale_surfaces_to_headshape)."
            )
        else:
            hint = (
                "Is this the directory passed to rhino.extract_surfaces? Pass "
                "files.mni152_surfaces.directory to use the MNI152 standard "
                "brain."
            )
        raise FileNotFoundError(
            f"The surfaces in {self.root} are missing: "
            f"{', '.join(os.path.basename(f) for f in missing)}. {hint}"
        )

    # FSL's standard templates, looked up when needed so that the steps that
    # do not use FSL work without it
    @property
    def fsl_dir(self) -> str:
        if "FSLDIR" not in os.environ:
            raise RuntimeError("This step needs FSL, but FSLDIR is not set.")
        return os.environ["FSLDIR"]

    @property
    def std_brain_file(self) -> str:
        return f"{self.fsl_dir}/data/standard/MNI152_T1_1mm_brain.nii.gz"

    @property
    def std_brain_bigfov_file(self) -> str:
        return f"{self.fsl_dir}/data/standard/MNI152_T1_1mm_BigFoV_facemask.nii.gz"

    @property
    def std_head_2mm_file(self) -> str:
        return f"{self.fsl_dir}/data/standard/MNI152_T1_2mm.nii.gz"

    @property
    def std_brain_mask_2mm_file(self) -> str:
        return f"{self.fsl_dir}/data/standard/MNI152_T1_2mm_brain_mask.nii.gz"


class CoregFilenames:
    """Container for coregistration file paths.

    Parameters
    ----------
    root : str
        Root directory for coregistration files.
    """

    def __init__(self, root: str):
        self.root = root

        # Nifti files
        self.mri_file = f"{root}/scaled_mri.nii.gz"

        # Fif files
        self.info_fif_file = f"{root}/info-raw.fif"
        self.head_scaledmri_t_file = f"{root}/head_scaledmri-trans.fif"
        self.head_mri_t_file = f"{root}/head_mri-trans.fif"
        self.ctf_head_mri_t_file = f"{root}/ctf_head_mri-trans.fif"
        self.mrivoxel_scaledmri_t_file = f"{root}/mrivoxel_scaledmri_t_file-trans.fif"

        # Fiducials / headshape points
        self.mri_nasion_file = f"{root}/mri_nasion.txt"
        self.mri_rpa_file = f"{root}/mri_rpa.txt"
        self.mri_lpa_file = f"{root}/mri_lpa.txt"
        self.head_nasion_file = f"{root}/head_nasion.txt"
        self.head_rpa_file = f"{root}/head_rpa.txt"
        self.head_lpa_file = f"{root}/head_lpa.txt"
        self.head_headshape_file = f"{root}/head_headshape.txt"

        # Distance of the headshape points from the scalp
        self.coreg_quality_file = f"{root}/coreg.json"

        # Freesurfer mesh in native space
        self.bet_outskin_surf_file = f"{root}/scaled_outskin.surf"
        self.bet_outskin_plus_nose_surf_file = f"{root}/scaled_outskin_plus_nose.surf"
        self.bet_inskull_surf_file = f"{root}/scaled_inskull.surf"
        self.bet_outskull_surf_file = f"{root}/scaled_outskull.surf"

        # BET mesh / surfaces in native space
        self.bet_outskin_mesh_vtk_file = f"{root}/scaled_outskin_mesh.vtk"
        self.bet_inskull_mesh_vtk_file = f"{root}/scaled_inskull_mesh.vtk"
        self.bet_outskull_mesh_vtk_file = f"{root}/scaled_outskull_mesh.vtk"
        self.bet_outskin_mesh_file = f"{root}/scaled_outskin_mesh.nii.gz"
        self.bet_outskin_plus_nose_mesh_file = (
            f"{root}/scaled_outskin_plus_nose_mesh.nii.gz"
        )
        self.bet_inskull_mesh_file = f"{root}/scaled_inskull_mesh.nii.gz"
        self.bet_outskull_mesh_file = f"{root}/scaled_outskull_mesh.nii.gz"


class Session:
    """The files of one M/EEG session in the source reconstruction pipeline.

    The pipeline functions (in :mod:`~osl_dynamics.meeg.rhino`,
    :mod:`~osl_dynamics.meeg.source_recon` and
    :mod:`~osl_dynamics.meeg.parcellation`) take a Session and read and write
    the files held here. Nothing is created on disk until a step writes its
    output. The output layout is::

        {outdir}/{head_model_id}/bem/      surfaces in the format MNE expects
        {outdir}/{head_model_id}/coreg/    coregistration, forward model, MNI grid
        {outdir}/{id}/src/                 LCMV filters

    Parameters
    ----------
    outdir : str
        Base output directory.
    id : str
        Session identifier.
    surfaces_dir : str
        Directory with the surfaces extracted from the structural MRI by
        :func:`rhino.extract_surfaces
        <osl_dynamics.meeg.rhino.extract_surfaces>`. Pass
        :code:`files.mni152_surfaces.directory` to use the MNI152 standard
        brain instead of a subject's MRI. The directory must exist, the files
        in it are checked by the steps that read them
        (:meth:`SurfaceFilenames.check_files
        <osl_dynamics.meeg.session.SurfaceFilenames.check_files>`).
    preproc_file : str, optional
        Path to the preprocessed data file (a fif file, which must exist).
        Needed by the steps that use the sensor data or its info (extracting
        fiducials, coregistration, the beamformer and parcellation) unless
        the data is passed to them.
    pos_file : str, optional
        Path to a .pos file (only needed for CTF data).
    elc_file : str, optional
        Path to an .elc file (ANT Neuro) with the fiducials and head shape
        points.
    head_model_id : str, optional
        Identifier owning the head model: the coregistration, BEM and forward
        model. Defaults to :code:`id`. Pass a subject when the head model is
        shared by several sessions, e.g. a template montage that gives every
        session of a subject the same head shape points, so that the
        coregistration and forward model are computed once and every session
        reads them.
    """

    def __init__(
        self,
        *,
        outdir: str,
        id: str,
        surfaces_dir: str,
        preproc_file: str | None = None,
        pos_file: str | None = None,
        elc_file: str | None = None,
        head_model_id: str | None = None,
    ):
        self.outdir = str(outdir)
        self.id = id
        self.head_model_id = head_model_id if head_model_id is not None else id
        self.preproc_file = preproc_file
        self.pos_file = _check_file(pos_file, "pos_file")
        self.elc_file = _check_file(elc_file, "elc_file")

        self.surfaces_dir = str(surfaces_dir)
        if not os.path.isdir(self.surfaces_dir):
            raise FileNotFoundError(
                f"surfaces_dir {self.surfaces_dir} is not a directory. Run "
                "rhino.extract_surfaces to create it, or pass "
                "files.mni152_surfaces.directory to use the MNI152 standard "
                "brain."
            )
        self.surfaces = SurfaceFilenames(self.surfaces_dir)

        self.bem_dir = f"{self.outdir}/{self.head_model_id}/bem"
        self.coreg_dir = f"{self.outdir}/{self.head_model_id}/coreg"
        self.coreg = CoregFilenames(self.coreg_dir)
        self.fwd_model_file = f"{self.coreg_dir}/model-fwd.fif"
        self.fwd_model_params_file = f"{self.coreg_dir}/model-fwd.json"
        self.bem_solution_file = f"{self.coreg_dir}/model-bem-sol.fif"
        self.mni_grid_file = f"{self.coreg_dir}/model-mni-grid.nii.gz"

        self.src_dir = f"{self.outdir}/{id}/src"
        # Assign a different path to keep several sets of filters for the
        # same session
        self.filters_file = f"{self.src_dir}/filters-lcmv.h5"

    @property
    def preproc_file(self) -> str:
        """Path to the preprocessed data file."""
        if self._preproc_file is None:
            raise ValueError(
                f"Session '{self.id}' was created without preproc_file, which "
                "this step needs. Pass preproc_file to Session, or pass the "
                "data to this function."
            )
        return self._preproc_file

    @preproc_file.setter
    def preproc_file(self, preproc_file: str | None) -> None:
        preproc_file = _check_file(preproc_file, "preproc_file")
        # read_data and MNE read the file by its name
        if preproc_file is not None and not preproc_file.endswith((".fif", ".fif.gz")):
            raise ValueError(
                f"preproc_file must be a fif file, got {preproc_file}. Save "
                "the preprocessed data with raw.save (or epochs.save)."
            )
        self._preproc_file = preproc_file

    def __str__(self) -> str:
        lines = [
            f"Session {self.id}:",
            f"  Output directory:   {self.outdir}",
            f"  Preprocessed file:  {self._preproc_file}",
            f"  Surfaces directory: {self.surfaces_dir}",
            f"  BEM directory:      {self.bem_dir}",
            f"  Coreg directory:    {self.coreg_dir}",
            f"    ├─ Forward model: {self.fwd_model_file}",
            f"    ├─ BEM solution:  {self.bem_solution_file}",
            f"    └─ MNI grid:      {self.mni_grid_file}",
            f"  Source directory:   {self.src_dir}",
            f"    └─ LCMV filters:  {self.filters_file}",
        ]
        if self.pos_file is not None:
            lines.append(f"  pos file: {self.pos_file}")
        if self.elc_file is not None:
            lines.append(f"  elc file: {self.elc_file}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<Session id='{self.id}' outdir='{self.outdir}'>"


def _check_file(filename: str | None, name: str) -> str | None:
    """Raise an error if a file passed to Session does not exist."""
    if filename is None:
        return None
    filename = os.fspath(filename)
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"{name} {filename} does not exist.")
    return filename


# The steps of the pipeline that read earlier output, in order: the files a
# step reads from earlier steps (and the preprocessed data), a file it writes
# and the function that runs it. The surfaces are represented by the
# registration check, written last by rhino.extract_surfaces (the MNI152
# surfaces from osl-files do not have one, so they are not checked).
_STEPS = {
    "coregistration": (
        lambda s: [
            s.surfaces.mni_registration_quality_file,
            s.coreg.head_headshape_file,
        ],
        lambda s: s.coreg.head_scaledmri_t_file,
        "rhino.coregister_head_and_mri",
    ),
    "forward model": (
        lambda s: [
            s.surfaces.mni_registration_quality_file,
            s.coreg.head_scaledmri_t_file,
        ],
        lambda s: s.fwd_model_file,
        "rhino.forward_model",
    ),
    "LCMV filters": (
        lambda s: [s.fwd_model_file] + ([s._preproc_file] if s._preproc_file else []),
        lambda s: s.filters_file,
        "source_recon.lcmv_beamformer",
    ),
}


def read_data(
    data: str | mne.io.Raw | mne.Epochs | None,
    session: Session | None = None,
    preload: bool = True,
) -> mne.io.Raw | mne.Epochs:
    """Get the sensor data passed to a step of the pipeline.

    Parameters
    ----------
    data : str | mne.io.Raw | mne.Epochs | None
        The data, or the path to a fif file containing it (Epochs if the file
        name contains 'epo.fif', otherwise Raw). If None,
        session.preproc_file is read.
    session : Session, optional
        Files of the session. Only needed if data is None.
    preload : bool, optional
        Should we load the data into memory when reading a file?

    Returns
    -------
    data : mne.io.Raw | mne.Epochs
        The data. Objects that are passed are returned as they are (not
        copied).
    """
    if data is None:
        if session is None:
            raise ValueError("data must be passed if there is no session.")
        data = session.preproc_file
    if not isinstance(data, (str, os.PathLike)):
        return data
    data = os.fspath(data)
    if "epo.fif" in os.path.basename(data):
        return mne.read_epochs(data, preload=preload)
    return mne.io.read_raw_fif(data, preload=preload)


def check_up_to_date(session: Session, step: str) -> None:
    """Warn if a step's output is older than the files it was computed from.

    Rerunning one step without the steps after it is an easy mistake (e.g.
    editing the head shape points but keeping the old coregistration), so the
    steps that read a file compare its date with the files it was computed
    from. Copying a derivatives directory without keeping the file dates can
    trigger these warnings spuriously.

    Parameters
    ----------
    session : Session
        Files of the session.
    step : str
        The last step whose output is needed: 'coregistration', 'forward
        model' or 'LCMV filters'. Every step up to it is checked.
    """
    steps = list(_STEPS)
    if step not in steps:
        raise ValueError(f"step must be one of {steps}, got '{step}'.")
    for name in steps[: steps.index(step) + 1]:
        inputs, output, function = _STEPS[name]
        output = output(session)
        if not os.path.exists(output):
            continue
        newer = [
            f
            for f in inputs(session)
            if os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(output)
        ]
        if newer:
            print(
                f"WARNING: the {name} ({output}) is older than "
                f"{', '.join(newer)}. Rerun {function} (and the steps after it)."
            )


def save_params(filename: str, params: dict) -> None:
    """Save the parameters a step was run with next to its output.

    Parameters
    ----------
    filename : str
        JSON file to write.
    params : dict
        Parameters. Values must be JSON serialisable.
    """
    with open(filename, "w") as file:
        json.dump(params, file, indent=4)
