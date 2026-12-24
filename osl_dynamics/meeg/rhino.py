"""RHINO functions."""

from __future__ import annotations

import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from sklearn.mixture import GaussianMixture
from skimage import measure
from numba import cfunc, carray
from numba.types import intc, intp, float64, voidptr, CPointer
from scipy import ndimage, LowLevelCallable
from scipy.optimize import least_squares
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from fsl import wrappers as fsl_wrappers

import mne
from mne.transforms import (
    Transform,
    read_trans,
    write_trans,
    invert_transform,
    combine_transforms,
    apply_trans,
    rotation,
    get_ras_to_neuromag_trans,
)
from mne.surface import _points_outside_surface
from mne.io.constants import FIFF
from mne.viz.backends.renderer import _get_renderer

from osl_dynamics import files
from osl_dynamics.meeg.session import (
    Session,
    SurfaceFilenames,
    check_up_to_date,
    save_params,
)
from osl_dynamics.utils.misc import system_call

# Fewest headshape points that an MRI can be scaled to
MIN_HEADSHAPE_POINTS = 10


def scale_surfaces_to_headshape(
    preproc_file: str,
    surfaces_dir: str,
    outdir: str,
    n_init: int = 1,
) -> str:
    """Scale surfaces to match headshape points.

    Scales the width, length and height of an existing set of surfaces
    (from ``extract_surfaces`` or the bundled MNI152 surfaces) to match
    the headshape digitization points in a FIF file. The scaled MRI and
    surfaces are written to ``outdir``.

    This is useful when no individual structural MRI is available (e.g.,
    OPM recordings with EinScan headshape). The headshape points should
    cover the whole scalp.

    The method:

    1. Removes headshape points on the nose and neck, and far from the head
       (see ``remove_stray_headshape_points``).
    2. Aligns the surfaces to the headshape using the fiducials (with one
       overall scaling) and ICP.
    3. Fits a rotation, a translation and a scaling of each axis of the MRI
       to the headshape points and fiducials. Each headshape point is paired
       with the closest point on the scalp, and the pairing and the fit are
       repeated until the fit stops improving.
    4. Applies the scaling to the MRI and surfaces. If the surfaces have a
       nonlinear registration to MNI space, it is kept (with the scaling
       applied after it).

    Parameters
    ----------
    preproc_file : str
        Path to preprocessed FIF file containing headshape points in
        ``info['dig']``.
    surfaces_dir : str
        Path to a directory containing extracted surfaces (from
        ``extract_surfaces``). For the default MNI152 brain, use
        ``osl_dynamics.files.mni152_surfaces.directory``.
    outdir : str
        Output directory for the scaled MRI and surfaces. Pass this
        as ``surfaces_dir`` when creating ``Session``.
    n_init : int, optional
        Number of initializations for the ICP alignment. The first starts from
        the fiducials and the others from random perturbations of it.

    Returns
    -------
    outdir : str
        Path to the output directory containing the scaled MRI and
        surfaces.
    """
    outdir = str(Path(outdir).resolve())
    os.makedirs(outdir, exist_ok=True)

    print()
    print("Scaling surfaces to headshape")
    print("-----------------------------")

    # -------------
    # Load surfaces
    # -------------
    sfns = SurfaceFilenames(surfaces_dir)
    sfns.check_files()

    scalp_sform = _get_sform(sfns.bet_outskin_mesh_file)["trans"]
    scalp_voxels = _niimask2indexpointcloud(sfns.bet_outskin_mesh_file)
    scalp_mm = _xform_points(scalp_sform, scalp_voxels)
    mni2mri_mm = read_trans(sfns.mni_mri_t_file)["trans"]

    # -------------------------------
    # Extract headshape from FIF file
    # -------------------------------
    print(f"Loading headshape from {preproc_file}")
    headshape_mm, nasion_mm, rpa_mm, lpa_mm = (
        points * 1000 for points in _read_fiducials_and_headshape(preproc_file)
    )
    if len(headshape_mm) == 0:
        raise ValueError(f"No headshape points found in {preproc_file}")

    headshape_mm = _drop_stray_headshape_points(
        headshape_mm.T, nasion_mm, lpa_mm, rpa_mm
    )
    print(f"Found {headshape_mm.shape[1]} headshape points on the scalp")

    # -------------------------
    # Fit the size of each axis
    # -------------------------
    print("Fitting the scaling to the headshape")

    # Nasion, RPA, LPA
    mni_fid = np.array([[1, 85, -41], [83, -20, -65], [-83, -20, -65]], dtype=float)
    mri_fid = _xform_points(mni2mri_mm, mni_fid.T)
    head_fid = np.column_stack([nasion_mm, rpa_mm, lpa_mm])
    sizes = _fit_scaling_to_headshape(
        scalp_mm, mri_fid, headshape_mm, head_fid, n_init=n_init
    )
    print(f"  Scaling: x={sizes[0]:.3f} y={sizes[1]:.3f} z={sizes[2]:.3f}")
    warp_xform = np.diag([*sizes, 1.0])

    # ---------------
    # Save scaled MRI
    # ---------------
    print("Saving scaled MRI and surfaces")

    _copy_nonlinear_registration(sfns, SurfaceFilenames(outdir))

    mri_img = nib.load(sfns.mri_file)
    mri_sform = mri_img.header.get_sform()
    sform_code = int(mri_img.header["sform_code"])
    scaled_sform = warp_xform @ mri_sform

    smri_out = os.path.join(outdir, "smri.nii.gz")
    smri_img = nib.Nifti1Image(mri_img.get_fdata(), scaled_sform)
    smri_img.header.set_sform(scaled_sform, code=sform_code)
    nib.save(smri_img, smri_out)

    # --------------------
    # Save scaled surfaces
    # --------------------
    for mesh_name in ["outskin_mesh", "inskull_mesh", "outskull_mesh"]:
        # Scale NIfTI mesh sform
        src_nii = os.path.join(surfaces_dir, f"{mesh_name}.nii.gz")
        dst_nii = os.path.join(outdir, f"{mesh_name}.nii.gz")
        mesh_img = nib.load(src_nii)
        mesh_sform = warp_xform @ mesh_img.header.get_sform()
        new_img = nib.Nifti1Image(mesh_img.get_fdata(), mesh_sform)
        new_img.header.set_sform(mesh_sform, code=sform_code)
        nib.save(new_img, dst_nii)

        # Scale VTK mesh vertex coordinates
        src_vtk = os.path.join(surfaces_dir, f"{mesh_name}.vtk")
        dst_vtk = os.path.join(outdir, f"{mesh_name}.vtk")
        if os.path.exists(src_vtk):
            _transform_vtk_mesh(src_vtk, src_nii, dst_vtk, dst_nii, warp_xform)

    # Save scaled MNI -> MRI transform
    mni_mri_t = warp_xform @ mni2mri_mm
    mni_mri_t_out = Transform("mni_tal", "mri", mni_mri_t)
    write_trans(
        os.path.join(outdir, "mni_mri-trans.fif"),
        mni_mri_t_out,
        overwrite=True,
    )

    print(f"Surfaces saved: {outdir}")
    return outdir


def _fit_scaling_to_headshape(
    scalp: np.ndarray,
    mri_fiducials: np.ndarray,
    headshape: np.ndarray,
    head_fiducials: np.ndarray,
    n_init: int = 1,
    max_iterations: int = 200,
) -> np.ndarray:
    """Fit the size of each axis of the MRI to the headshape.

    Fits a rotation, a translation and three sizes, starting from the fiducials
    (with one overall size) and ICP. Each iteration pairs the headshape points
    with the closest points on the scalp and refits.

    Parameters
    ----------
    scalp : np.ndarray
        (3, n_scalp) points on the scalp in MRI space in mm.
    mri_fiducials : np.ndarray
        (3, 3) fiducials in MRI space in mm, one per column.
    headshape : np.ndarray
        (3, n_points) headshape points in HEAD space in mm.
    head_fiducials : np.ndarray
        (3, 3) fiducials in HEAD space in mm, in the order of mri_fiducials.
    n_init : int, optional
        Number of initializations for the ICP.
    max_iterations : int, optional
        Maximum number of iterations.

    Returns
    -------
    sizes : np.ndarray
        (3,) scaling of the x, y and z axes of the MRI.
    """
    n_points = headshape.shape[1]
    if n_points < MIN_HEADSHAPE_POINTS:
        raise ValueError(
            f"Only {n_points} headshape points on the scalp, which is too few to "
            "scale the MRI to the headshape. Pass allow_mri_scaling='fiducials' "
            "to rhino.coregister_head_and_mri to scale it to the fiducials."
        )

    # Starting point
    target = np.hstack([headshape, head_fiducials])
    rigid_xform, scaling_xform = _rigid_transform_3D(
        head_fiducials, mri_fiducials, compute_scaling=True
    )
    mri2head = rigid_xform @ scaling_xform
    xform_icp, _, _ = _rhino_icp(_xform_points(mri2head, scalp), target, n_init=n_init)
    mri2head = np.linalg.inv(xform_icp) @ mri2head

    center = scalp.mean(axis=1, keepdims=True)
    size = np.cbrt(np.linalg.det(mri2head[:3, :3]))

    # Rotation vector, translation and sizes
    params = np.concatenate(
        [
            Rotation.from_matrix(mri2head[:3, :3] / size).as_rotvec(),
            _xform_points(mri2head, center).ravel(),
            np.full(3, size),
        ]
    )

    def _transform(p: np.ndarray, points: np.ndarray) -> np.ndarray:
        rotation_matrix = Rotation.from_rotvec(p[:3]).as_matrix()
        return rotation_matrix @ ((points - center) * p[6:, None]) + p[3:6, None]

    previous = np.inf
    for _ in range(max_iterations):
        _, nearest = KDTree(_transform(params, scalp).T).query(headshape.T)
        source = np.hstack([scalp[:, nearest], mri_fiducials])
        fit = least_squares(
            lambda p: (_transform(p, source) - target).ravel(), params, x_scale="jac"
        )
        params = fit.x
        error = np.sqrt(2 * fit.cost / target.shape[1])
        if previous - error < 1e-4:
            break
        previous = error

    print(f"  RMS distance to the headshape points and fiducials: {error:.1f} mm")
    return params[6:]


def align_smri_to_mni(
    mri_file: str,
    output_file: str,
    xform_file: str | None = None,
) -> None:
    """Rigidly align a structural MRI to the MNI template.

    For structural MRIs that RHINO cannot use as they are, most commonly a
    image with an "aligned anat" sform code (2), which :py:func:`extract_surfaces
    <osl_dynamics.meeg.rhino.extract_surfaces>` rejects. Registering to the MNI
    template gives a well defined header (sform code 4) to use in its place.

    The registration is rigid, so the head keeps its true size and shape.

    Parameters
    ----------
    mri_file : str
        Full path to the structural MRI to align, in NIfTI format.
    output_file : str
        Full path to write the aligned structural MRI to.
    xform_file : str, optional
        Full path to write the MRI to MNI transform to. Default is None,
        which means the transform is not saved.
    """
    std_brain = f"{os.environ['FSLDIR']}/data/standard/MNI152_T1_1mm.nii.gz"
    kwargs = {} if xform_file is None else {"omat": xform_file}
    fsl_wrappers.flirt(
        mri_file,
        std_brain,
        out=output_file,
        cost="corratio",
        dof=6,
        interp="trilinear",
        **kwargs,
    )


def extract_surfaces(
    mri_file: str,
    outdir: str,
    include_nose: bool = True,
    do_mri2mniaxes_xform: bool = True,
    bet_fval: float | None = None,
    nonlinear_registration: bool = True,
    crop_fov: bool = False,
    show: bool = False,
) -> None:
    """Extract surfaces.

    Extracts inner skull, outer skin (scalp) and brain surfaces from passed
    in mri_file, which is assumed to be a T1, using FSL. Assumes that the
    MRI file has a valid sform.

    In more detail:

    1. Transform MRI to be aligned with the MNI axes so that BET works well
    2. Use bet to skull strip MRI so that flirt works well
    3. Use flirt to register skull stripped MRI to MNI space
    4. Use BET/BETSURF to get:

       a. The scalp surface (excluding nose), this gives the MRI-derived
          headshape points in native MRI space, which can be used in the
          headshape points registration later.
       b. The scalp surface (outer skin), inner skull and brain surface, these
          can be used for forward modeling later. Note that  due to the unusual
          naming conventions used by BET:

          - bet_inskull_mesh_file is actually the brain surface
          - bet_outskull_mesh_file is actually the inner skull surface
          - bet_outskin_mesh_file is the outer skin/scalp surface

    5. Add nose to scalp surface (optional)
    6. Output the transform from MRI space to MNI
    7. Output surfaces in MRI space
    8. Use FNIRT to nonlinearly register the MRI to MNI space (optional)

    Parameters
    ----------
    mri_file : str
        Full path to structural MRI in NIfTI format (with .nii.gz, .nii,
        .hdr or .mgz extension).
        The sform code must be 1 (Scanner Anat) or 4 (MNI), and the sform
        matrix should transform from voxel indices to coordinates in mm. The
        sform defines the native/MRI coordinate system used throughout RHINO.
        The qform is ignored. You can check the sform code with
        ``fslorient -getsformcode <mri_file>`` and set it with
        ``fslorient -setsformcode 1 <mri_file>``.
    outdir : str
        Output directory.
    include_nose : bool, optional
        Specifies whether to add the nose to the outer skin (scalp) surface.
        This can help RHINO's coregistration to work better, assuming that there
        are headshape points that also include the nose.
        Requires the structural MRI to have a FOV that includes the nose!
    do_mri2mniaxes_xform : bool, optional
        Specifies whether to do step (1) above, i.e. transform MRI to be
        aligned with the MNI axes. Sometimes needed when the MRI goes out
        of the MNI FOV after step (1).
    bet_fval : float, optional
        Fractional intensity threshold for FSL's BET. Default is None, which
        uses BET's default (0.5). Higher values (e.g. 0.6-0.7) give more
        aggressive skull stripping, which can help when the inner skull
        surface includes non-brain tissue.
    nonlinear_registration : bool, optional
        Should we nonlinearly register the MRI to MNI space with FSL's FNIRT
        (initialized with the FLIRT affine registration)? The registration
        is used to transform MNI coordinates into the subject's MRI space,
        e.g. to place the dipoles of the MNI grid in rhino.forward_model and
        in source_recon.virtual_electrodes. A nonlinear registration follows
        the subject's anatomy more closely, so the parcels are placed more
        accurately, but takes a few more minutes. Pass False to use the
        affine registration only (e.g. if the nonlinear registration looks
        wrong for a subject).

        Either way, the registration is checked: the overlap (Dice) of the
        skull-stripped brain with the MNI152 brain mask and the mutual
        information of the MRI with the MNI152 template are saved to
        mni_registration.json and shown on mni_registration.png, which
        plots the edges of the MNI152 template (red) on the registered MRI.
        A warning is printed if the registration looks poor. FNIRT increases
        the mutual information when it works, so if it does not the affine
        registration is used instead.
    crop_fov : bool, optional
        Should we crop the MRI to the head with FSL's robustfov before
        extracting the surfaces? This removes the neck and lower head,
        keeping 170 mm along the third voxel axis (assumed to run
        inferior-superior). The sform is kept, so the cropped MRI is in the
        same native/MRI space. Useful for MRIs with a large field of view,
        e.g. head-and-neck scans, whose registration to MNI space can fail.
    show : bool, optional
        Whether to display the surface plots interactively. Default is
        False (suitable for batch processing).
    """

    # Note the jargon used varies for xforms and coord spaces:
    # - MEG (device): dev_head_t --> HEAD (polhemus)
    # - HEAD (polhemus): head_mri_t (polhemus2native) --> MRI (native)
    # - MRI (native): mri_mrivoxel_t (native2nativeindex) --> MRI (native) voxel indices
    # - MRI (native): sform (mri2mniaxes) --> MNI axes

    # RHINO does everything in mm

    print()
    print("Extracting surfaces")
    print("-------------------")

    os.makedirs(outdir, exist_ok=True)
    surfaces = SurfaceFilenames(outdir)

    # Make sure the space of a previous scaled MRI is not used
    if os.path.exists(surfaces.mri_unscaled_file):
        os.remove(surfaces.mri_unscaled_file)

    # Check mri_file
    mri_ext = "".join(Path(mri_file).suffixes)
    if mri_ext not in [".nii", ".nii.gz", ".hdr", ".mgz"]:
        raise ValueError(
            "mri_file needs to have a .nii, .nii.gz, .hdr or .mgz extension"
        )

    # Copy MRI to new file for modification. NaNs (e.g. in a defaced region)
    # make FSL's bet segfault, so set them to zero
    img = nib.load(mri_file)
    data = img.get_fdata()
    if np.isnan(data).any():
        print("Setting nans in the MRI to zero")
        img = img.__class__(np.nan_to_num(data), img.affine, img.header)
    nib.save(img, surfaces.mri_file)

    if crop_fov:
        # Remove the neck and lower head, which can make the registration to
        # MNI space fail. robustfov keeps the sform
        #
        # Command: robustfov -i <mri_file> -r <cropped_mri_file>
        print("Cropping the field of view to the head")
        cropped_mri_file = f"{surfaces.root}/smri_cropped.nii.gz"
        fsl_wrappers.robustfov(surfaces.mri_file, output=cropped_mri_file)
        os.replace(cropped_mri_file, surfaces.mri_file)

    # We will always use the sform, and so we will set the qform to be same
    # to stop the original qform from being used by mistake (e.g. by flirt)
    #
    # Command: fslorient -copysform2qform <mri_file>
    fsl_wrappers.misc.fslorient(surfaces.mri_file, copysform2qform=True)

    # Check orientation of the MRI
    mri_orient = _get_orient(surfaces.mri_file)

    if mri_orient != "RADIOLOGICAL" and mri_orient != "NEUROLOGICAL":
        raise ValueError(
            "Cannot determine orientation of brain, please check output of:\n "
            f"fslorient -getorient {surfaces.mri_file}"
        )

    # If orientation is not RADIOLOGICAL then flip the data and sform in x
    if mri_orient != "RADIOLOGICAL":
        print("Reorienting brain to be RADIOLOGICAL")

        # Commands: fslswapdim <mri_file> -x y z <mri_file>
        #           fslorient -swaporient <mri_file>
        fsl_wrappers.fslswapdim(surfaces.mri_file, "-x", "y", "z", surfaces.mri_file)
        fsl_wrappers.misc.fslorient(surfaces.mri_file, swaporient=True)

    print(
        "You can use the following command line call to check the MRI is "
        "appropriate, including checking that the L-R, S-I, A-P labels are "
        "sensible:"
    )
    print(f"fsleyes {surfaces.mri_file} {surfaces.std_brain_file}")

    # ------------------------------------------------------------------------
    # 1) Transform MRI to be aligned with the MNI axes so that BET works well
    # ------------------------------------------------------------------------

    img = nib.load(surfaces.mri_file)
    img_density = np.sum(img.get_fdata()) / np.prod(img.get_fdata().shape)

    # We will start by transforming MRI so that its voxel indices axes are
    # aligned to MNI's. This helps BET work.

    # Calculate mri2mniaxes
    if do_mri2mniaxes_xform:
        flirt_mri2mniaxes_xform = _get_flirt_xform_between_axes(
            surfaces.mri_file, surfaces.std_brain_file
        )
    else:
        flirt_mri2mniaxes_xform = np.eye(4)

    flirt_mri2mniaxes_xform_file = f"{surfaces.root}/flirt_mri2mniaxes_xform.txt"
    flirt_mri_mniaxes_file = f"{surfaces.root}/flirt_mri_mniaxes.nii.gz"

    def _apply_mri2mniaxes_xform():
        # Write xform to disk so flirt can use it
        np.savetxt(flirt_mri2mniaxes_xform_file, flirt_mri2mniaxes_xform)

        # Apply mri2mniaxes xform to mri to get mri_mniaxes, which means MRIs
        # voxel indices axes are aligned to be the same as MNI's
        # Command: flirt -in <mri_file> -ref <std_brain> -applyxfm \
        #          -init <mri2mniaxes_xform_file> -out <mri_mni_axes_file>
        fsl_wrappers.flirt(
            surfaces.mri_file,
            surfaces.std_brain_file,
            applyxfm=True,
            init=flirt_mri2mniaxes_xform_file,
            out=flirt_mri_mniaxes_file,
        )
        img = nib.load(flirt_mri_mniaxes_file)
        return np.sum(img.get_fdata()) / np.prod(img.get_fdata().shape)

    img_latest_density = _apply_mri2mniaxes_xform()

    if 5 * img_latest_density < img_density:
        # Most of the head is outside the MNI FOV. The sform is valid but its
        # origin is a long way from the head, e.g. the subject was lying low
        # in the scanner. Move the head into the FOV and try again.
        print("Head is outside the MNI FOV, centring it...")
        flirt_mri2mniaxes_xform = _center_head_in_fov(
            surfaces.mri_file, surfaces.std_brain_file, flirt_mri2mniaxes_xform
        )
        img_latest_density = _apply_mri2mniaxes_xform()

    if 5 * img_latest_density < img_density:
        raise Exception(
            "Something is wrong with the passed in structural MRI: "
            f"{surfaces.mri_file}\n"
            "Either it is empty or the sformcode is incorrectly set.\n\n"
            "Try running the following from a command line:\n"
            f"fsleyes {surfaces.std_brain_file} {surfaces.mri_file}\n\n"
            "And see if the standard space brain is shown in the same postcode "
            "as the structural.\n"
            "If it is not, then the sformcode in the structural image needs "
            "setting correctly.\n"
            "Or try passing do_mri2mniaxes_xform=False."
        )

    # ------------------------------------------------------
    # 2) Use BET to skull strip MRI so that FLIRT works well
    # ------------------------------------------------------

    print("Running BET pre-FLIRT...")

    # Command: bet <flirt_mri_mniaxes_file> <flirt_mri_mniaxes_bet_file>
    flirt_mri_mniaxes_bet_file = f"{surfaces.root}/flirt_mri_mniaxes_bet"
    bet_kwargs = {}
    if bet_fval is not None:
        bet_kwargs["fracintensity"] = bet_fval
    fsl_wrappers.bet(flirt_mri_mniaxes_file, flirt_mri_mniaxes_bet_file, **bet_kwargs)

    # ---------------------------------------------------------
    # 3) Use FLIRT to register skull stripped MRI to MNI space
    # ---------------------------------------------------------

    print("Running FLIRT...")

    # Flirt is run on the skull stripped brains to register the mri_mniaxes
    # to the MNI standard brain
    #
    # Command: flirt -in <flirt_mri_mniaxes_bet_file> -ref <std_brain> \
    #          -omat <flirt_mniaxes2mni_file> -o <flirt_mri_mni_bet_file>
    flirt_mniaxes2mni_file = f"{surfaces.root}/flirt_mniaxes2mni.txt"
    flirt_mri_mni_bet_file = f"{surfaces.root}/flirt_mri_mni_bet.nii.gz"
    fsl_wrappers.flirt(
        flirt_mri_mniaxes_bet_file,
        surfaces.std_brain_file,
        omat=flirt_mniaxes2mni_file,
        o=flirt_mri_mni_bet_file,
    )

    # Calculate overall flirt transform, from MRI to MNI
    #
    # Command: convert_xfm -omat <flirt_mri2mni_xform_file> \
    #          -concat <flirt_mniaxes2mni_file> <flirt_mri2mniaxes_xform_file>
    flirt_mri2mni_xform_file = f"{surfaces.root}/flirt_mri2mni_xform.txt"
    fsl_wrappers.concatxfm(
        flirt_mri2mniaxes_xform_file,
        flirt_mniaxes2mni_file,
        flirt_mri2mni_xform_file,
    )  # Note, the wrapper reverses the order of arguments

    # and also calculate its inverse, from MNI to MRI
    #
    # Command: convert_xfm -omat <mni2mri_flirt_xform_file> \
    #          -inverse <flirt_mri2mni_xform_file>
    mni2mri_flirt_xform_file = surfaces.mni2mri_flirt_xform_file
    fsl_wrappers.invxfm(
        flirt_mri2mni_xform_file, mni2mri_flirt_xform_file
    )  # Note, the wrapper reverses the order of arguments

    # Move full MRI into MNI space to do full bet and betsurf
    #
    # Command: flirt -in <mri_file> -ref <std_brain> -applyxfm \
    #          -init <flirt_mri2mni_xform_file> -out <flirt_mri_mni_file>
    flirt_mri_mni_file = f"{surfaces.root}/flirt_mri_mni.nii.gz"
    fsl_wrappers.flirt(
        surfaces.mri_file,
        surfaces.std_brain_file,
        applyxfm=True,
        init=flirt_mri2mni_xform_file,
        out=flirt_mri_mni_file,
    )

    # ------------------------------------------------------------------------
    # 4) Use BET/BETSURF to get:
    # a) The scalp surface (excluding nose), this gives the MRI-derived
    #    headshape points in native MRI space, which can be used in the
    #    headshape points registration later.
    # b) The scalp surface (outer skin), inner skull and brain surface, these
    #    can be used for forward modeling later. Note that due to the unusual
    #    naming conventions used by BET:
    #    - bet_inskull_mesh_file is actually the brain surface
    #    - bet_outskull_mesh_file is actually the inner skull surface
    #    - bet_outskin_mesh_file is the outer skin/scalp surface
    # ------------------------------------------------------------------------

    print("Running BET and BETSURF...")

    # Run BET and BETSURF on mri to get the surface mesh (in MNI space)
    #
    # Command: bet <flirt_mri_mni_file> <flirt_mri_mni_bet_file> -A
    flirt_mri_mni_bet_file = f"{surfaces.root}/flirt"
    fsl_wrappers.bet(flirt_mri_mni_file, flirt_mri_mni_bet_file, A=True, **bet_kwargs)

    # ---------------------------------------
    # 5) Add nose to scalp surface (optional)
    # ---------------------------------------

    if include_nose:
        print("Refining scalp surface...")

        # We do this in MNI big FOV space, to allow the full nose to be included

        # Calculate flirt_mni2mnibigfov_xform
        mni2mnibigfov_xform = _get_flirt_xform_between_axes(
            from_nii=flirt_mri_mni_file, target_nii=surfaces.std_brain_bigfov_file
        )
        flirt_mni2mnibigfov_xform_file = (
            f"{surfaces.root}/flirt_mni2mnibigfov_xform.txt"
        )
        np.savetxt(flirt_mni2mnibigfov_xform_file, mni2mnibigfov_xform)

        # Calculate overall transform, from mri to MNI big fov
        #
        # Command: convert_xfm -omat <flirt_mri2mnibigfov_xform_file> \
        #          -concat <flirt_mni2mnibigfov_xform_file> <flirt_mri2mni_xform_file>"
        flirt_mri2mnibigfov_xform_file = (
            f"{surfaces.root}/flirt_mri2mnibigfov_xform.txt"
        )
        fsl_wrappers.concatxfm(
            flirt_mri2mni_xform_file,
            flirt_mni2mnibigfov_xform_file,
            flirt_mri2mnibigfov_xform_file,
        )  # Note, the wrapper reverses the order of arguments

        # Move MRI to MNI big FOV space and load in
        #
        # Command: flirt -in <mri_file> -ref <std_brain_bigfov> -applyxfm \
        #          -init <flirt_mri2mnibigfov_xform_file> \
        #          -out <flirt_mri_mni_bigfov_file>
        flirt_mri_mni_bigfov_file = f"{surfaces.root}/flirt_mri_mni_bigfov"
        fsl_wrappers.flirt(
            surfaces.mri_file,
            surfaces.std_brain_bigfov_file,
            applyxfm=True,
            init=flirt_mri2mnibigfov_xform_file,
            out=flirt_mri_mni_bigfov_file,
        )

        # Move scalp to MNI big FOV space and load in
        #
        # Command: flirt -in <flirt_outskin_file> -ref <std_brain_bigfov> \
        #          -applyxfm -init <flirt_mni2mnibigfov_xform_file> \
        #          -out <flirt_outskin_bigfov_file>
        flirt_outskin_file = f"{surfaces.root}/flirt_outskin_mesh"
        flirt_outskin_bigfov_file = f"{surfaces.root}/flirt_outskin_mesh_bigfov"
        fsl_wrappers.flirt(
            flirt_outskin_file,
            surfaces.std_brain_bigfov_file,
            applyxfm=True,
            init=flirt_mni2mnibigfov_xform_file,
            out=flirt_outskin_bigfov_file,
        )
        scalp = nib.load(f"{flirt_outskin_bigfov_file}.nii.gz")

        # Create mask by filling outline

        # Add a border of ones to the mask, in case the complete head is
        # not in the FOV, without this binary_fill_holes will not work
        mask = np.ones(np.add(scalp.shape, 2))

        # Note that z=100 is where the standard MNI FOV starts in the big FOV
        mask[1:-1, 1:-1, 102:-1] = scalp.get_fdata()[:, :, 101:]
        mask[:, :, :101] = 0

        # We assume that the top of the head is not cutoff by the FOV,
        # we need to assume this so that binary_fill_holes works:
        mask[:, :, -1] = 0
        mask = ndimage.morphology.binary_fill_holes(mask)

        # Remove added border
        mask[:, :, :102] = 0
        mask = mask[1:-1, 1:-1, 1:-1]

        print("Adding nose to scalp surface...")

        # Reclassify bright voxels outside of mask (to put nose inside
        # the mask since bet will have excluded it)
        vol = nib.load(f"{flirt_mri_mni_bigfov_file}.nii.gz")
        vol_data = vol.get_fdata()

        # Normalize vol data
        vol_data = vol_data / np.max(vol_data.flatten())

        # Estimate observation model params of 2 class GMM with diagonal
        # cov matrix where the two classes correspond to inside and outside
        # the bet mask
        means = np.zeros([2, 1])
        means[0] = np.mean(vol_data[np.where(mask == 0)])
        means[1] = np.mean(vol_data[np.where(mask == 1)])
        precisions = np.zeros([2, 1])
        precisions[0] = 1 / np.var(vol_data[np.where(mask == 0)])
        precisions[1] = 1 / np.var(vol_data[np.where(mask == 1)])
        weights = np.zeros([2])
        weights[0] = np.sum((mask == 0))
        weights[1] = np.sum((mask == 1))

        # Create GMM with those observation models
        gm = GaussianMixture(n_components=2, random_state=0, covariance_type="diag")
        gm.means_ = means
        gm.precisions_ = precisions
        gm.precisions_cholesky_ = np.sqrt(precisions)
        gm.weights_ = weights

        # Classify voxels outside BET mask with GMM
        labels = gm.predict(vol_data[np.where(mask == 0)].reshape(-1, 1))

        # Insert new labels for voxels outside BET mask into mask
        mask[np.where(mask == 0)] = labels

        # Ignore anything that is well below the nose and above top of head
        mask[:, :, 0:50] = 0
        mask[:, :, 300:] = 0

        # Clean up mask
        mask[:, :, 50:300] = ndimage.morphology.binary_fill_holes(mask[:, :, 50:300])
        mask[:, :, 50:300] = _binary_majority3d(mask[:, :, 50:300])
        mask[:, :, 50:300] = ndimage.morphology.binary_fill_holes(mask[:, :, 50:300])

        for i in range(mask.shape[0]):
            mask[i, :, 50:300] = ndimage.morphology.binary_fill_holes(
                mask[i, :, 50:300]
            )
        for i in range(mask.shape[1]):
            mask[:, i, 50:300] = ndimage.morphology.binary_fill_holes(
                mask[:, i, 50:300]
            )
        for i in range(50, 300, 1):
            mask[:, :, i] = ndimage.morphology.binary_fill_holes(mask[:, :, i])

        # Extract outline
        outline = np.zeros(mask.shape)
        mask = mask.astype(np.uint8)

        # Use morph gradient to find the outline of the solid mask
        structure = np.ones((3, 3), dtype=bool)

        for i in range(outline.shape[0]):
            slice_bool = mask[i, :, :].astype(bool)
            grad = ndimage.binary_dilation(
                slice_bool, structure=structure
            ) ^ ndimage.binary_erosion(slice_bool, structure=structure)
            outline[i, :, :] += grad.astype(np.uint8)

        for i in range(outline.shape[1]):
            slice_bool = mask[:, i, :].astype(bool)
            grad = ndimage.binary_dilation(
                slice_bool, structure=structure
            ) ^ ndimage.binary_erosion(slice_bool, structure=structure)
            outline[:, i, :] += grad.astype(np.uint8)

        for i in range(50, 300, 1):
            slice_bool = mask[:, :, i].astype(bool)
            grad = ndimage.binary_dilation(
                slice_bool, structure=structure
            ) ^ ndimage.binary_erosion(slice_bool, structure=structure)
            outline[:, :, i] += grad.astype(np.uint8)

        outline /= 3

        outline[np.where(outline > 0.6)] = 1
        outline[np.where(outline <= 0.6)] = 0
        outline = outline.astype(np.uint8)

        # Save as NIFTI
        outline_nii = nib.Nifti1Image(outline, scalp.affine)
        nib.save(outline_nii, f"{flirt_outskin_bigfov_file}_plus_nose.nii.gz")

        # Command: fslcpgeom <src> <dest>
        fsl_wrappers.fslcpgeom(
            f"{flirt_outskin_bigfov_file}.nii.gz",
            f"{flirt_outskin_bigfov_file}_plus_nose.nii.gz",
        )

        # Transform outskin plus nose nii mesh from MNI big FOV to MRI space

        # First we need to invert the flirt_mri2mnibigfov_xform_file xform:
        #
        # Command: convert_xfm -omat <flirt_mnibigfov2mri_xform_file> \
        #          -inverse <flirt_mri2mnibigfov_xform_file>
        flirt_mnibigfov2mri_xform_file = (
            f"{surfaces.root}/flirt_mnibigfov2mri_xform.txt"
        )
        fsl_wrappers.invxfm(
            flirt_mri2mnibigfov_xform_file,
            flirt_mnibigfov2mri_xform_file,
        )  # Note, the wrapper reverses the order of arguments

        # Command: flirt -in <dest> -ref <smri_file> -applyxfm \
        #          -init <flirt_mnibigfov2mri_xform_file> \
        #          -out <bet_outskin_plus_nose_mesh_file>
        fsl_wrappers.flirt(
            f"{flirt_outskin_bigfov_file}_plus_nose.nii.gz",
            surfaces.mri_file,
            applyxfm=True,
            init=flirt_mnibigfov2mri_xform_file,
            out=surfaces.bet_outskin_plus_nose_mesh_file,
        )

    # ----------------------------------------------
    # 6) Output the transform from MRI space to MNI
    # ----------------------------------------------

    flirt_mni2mri = np.loadtxt(mni2mri_flirt_xform_file)
    xform_mni2mri = _get_mne_xform_from_flirt_xform(
        flirt_mni2mri, surfaces.std_brain_file, surfaces.mri_file
    )
    mni_mri_t = Transform("mni_tal", "mri", xform_mni2mri)
    write_trans(surfaces.mni_mri_t_file, mni_mri_t, overwrite=True)

    # ----------------------------------------
    # 7) Output surfaces in MRI (native) space
    # ----------------------------------------

    # Transform betsurf output mask/mesh output from MNI to MRI space
    for mesh_name in ["outskin_mesh", "inskull_mesh", "outskull_mesh"]:
        # xform mask
        #
        # Command: flirt -in <flirt_mesh_file> -ref <mri_file> \
        #          -interp nearestneighbour -applyxfm \
        #          -init <mni2mri_flirt_xform_file> -out <out_file>
        fsl_wrappers.flirt(
            f"{surfaces.root}/flirt_{mesh_name}.nii.gz",
            surfaces.mri_file,
            interp="nearestneighbour",
            applyxfm=True,
            init=mni2mri_flirt_xform_file,
            out=f"{surfaces.root}/{mesh_name}",
        )

        # xform vtk mesh
        _transform_vtk_mesh(
            f"{surfaces.root}/flirt_{mesh_name}.vtk",
            f"{surfaces.root}/flirt_{mesh_name}.nii.gz",
            f"{surfaces.root}/{mesh_name}.vtk",
            f"{surfaces.root}/{mesh_name}.nii.gz",
            surfaces.mni_mri_t_file,
        )

    # ---------------------------------------------------------------------
    # 8) Nonlinearly register the MRI to MNI space with FNIRT (optional) and
    #    check the registration
    # ---------------------------------------------------------------------

    # The registration is checked on the 2 mm MNI grid (the grid FNIRT uses)
    #
    # Command: flirt -in <mri_file> -ref <std_head_2mm> -applyxfm \
    #          -init <flirt_mri2mni_xform_file> -out <mri_mni_affine_file>
    fsl_wrappers.flirt(
        surfaces.mri_file,
        surfaces.std_head_2mm_file,
        applyxfm=True,
        init=flirt_mri2mni_xform_file,
        out=surfaces.mri_mni_affine_file,
    )
    quality = {
        "affine": _mni_registration_quality(
            surfaces, surfaces.mri_mni_affine_file, bet_kwargs
        )
    }

    used = "affine"
    if nonlinear_registration:
        _nonlinear_registration(surfaces)
        quality["nonlinear"] = _mni_registration_quality(
            surfaces, surfaces.mri_mni_nonlinear_file, bet_kwargs
        )
        # FNIRT increases the mutual information when it works, if it does
        # not it has failed and the affine registration is used
        affine_mi = quality["affine"]["mutual_information"]
        if quality["nonlinear"]["mutual_information"] > affine_mi:
            used = "nonlinear"

    if used == "affine":
        # Make sure a warp from FNIRT or a previous call is not used
        for f in [surfaces.mri2mni_warp_file, surfaces.mri_mni_nonlinear_file]:
            if os.path.exists(f):
                os.remove(f)

    _report_mni_registration(surfaces, quality, used)

    print("Cleaning up FLIRT files")
    system_call(f"rm -f {surfaces.root}/flirt*", verbose=False)

    # Plot the surfaces
    plot_surfaces(outdir, include_nose=include_nose)
    if not show:
        plt.close("all")

    print("Surface extraction complete.")


def plot_surfaces(outdir: str, include_nose: bool = True) -> None:
    """Plot the extracted surfaces on the structural MRI.

    The surfaces are drawn on one plot, saved to surfaces.png: the brain
    surface in yellow, the inner skull in cyan and the scalp in magenta. Each
    should follow its anatomical boundary and lie inside the next.

    Parameters
    ----------
    outdir : str
        Directory with the surfaces, see :func:`extract_surfaces`.
    include_nose : bool, optional
        Should we plot the scalp surface including the nose?
    """
    surfaces = SurfaceFilenames(outdir)

    # Surfaces to plot. Note the names BET gives the files: inskull is the
    # brain surface and outskull is the inner skull
    scalp = "outskin_plus_nose" if include_nose else "outskin"
    colors = {
        "Brain": ("inskull", "#FFD400"),
        "Inner skull": ("outskull", "#00C8FF"),
        "Scalp": (scalp, "#FF4FD8"),
    }

    # Check surfaces exist
    for name, _ in colors.values():
        file = Path(getattr(surfaces, f"bet_{name}_mesh_file"))
        if not file.exists():
            raise ValueError(f"{file} does not exist")

    # Plot the structural MRI and each surface, on slices through the middle
    # of the brain (the middle of the MRI can be well below it)
    from nilearn import plotting

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        display = plotting.plot_anat(
            surfaces.mri_file,
            cut_coords=plotting.find_xyz_cut_coords(surfaces.bet_inskull_mesh_file),
            draw_cross=False,
            colorbar=False,
        )
        for name, color in colors.values():
            display.add_overlay(
                getattr(surfaces, f"bet_{name}_mesh_file"),
                cmap=ListedColormap([color]),
                threshold=0.5,
            )
    display.frame_axes.legend(
        handles=[
            Line2D([], [], color=color, label=label)
            for label, (_, color) in colors.items()
        ],
        loc="lower center",
        ncol=len(colors),
        frameon=False,
        labelcolor="white",
    )

    print(f"Saving {surfaces.surfaces_plot_file}")
    display.savefig(surfaces.surfaces_plot_file, dpi=150)


def extract_fiducials_and_headshape_from_fif(
    session: Session,
    include_eeg_as_headshape: bool = False,
    include_hpi_as_headshape: bool = True,
    include_extra_as_headshape: bool = True,
) -> None:
    """Extract the fiducials and headshape points from a FIF file.

    The digitized points in session.preproc_file are saved (in mm) to the
    files RHINO uses for coregistration. For CTF data, the points are
    converted to the CTF head frame, which RHINO uses for CTF data.

    Parameters
    ----------
    session : Session
        Files of the session.
    include_eeg_as_headshape : bool, optional
        Should we include EEG locations as headshape points? Only use this if
        the EEG locations were digitized (not a template montage).
    include_hpi_as_headshape : bool, optional
        Should we include HPI locations as headshape points?
    include_extra_as_headshape : bool, optional
        Should we include the extra locations as headshape points?
        These are the unnamed points digitized over the scalp.
    """
    print()
    print("Extracting fiducials/headshape points from fif info")
    print("---------------------------------------------------")

    headshape, nasion, rpa, lpa = _read_fiducials_and_headshape(
        session.preproc_file,
        extra=include_extra_as_headshape,
        eeg=include_eeg_as_headshape,
        hpi=include_hpi_as_headshape,
    )

    # For CTF data, convert the points from MNE's (Neuromag) head frame to the
    # CTF head frame, which RHINO uses for CTF data
    info = mne.io.read_info(session.preproc_file)
    ctf = info["dev_ctf_t"] is not None
    if ctf:
        print("Detected CTF data, converting points to the CTF head frame")
        head_ctf_t = info["dev_ctf_t"]["trans"] @ np.linalg.inv(
            info["dev_head_t"]["trans"]
        )
        nasion, rpa, lpa = apply_trans(head_ctf_t, [nasion, rpa, lpa])
        headshape = apply_trans(head_ctf_t, headshape)

    # Dummy point for CTF data without headshape points
    dummy_headshape = ctf and len(headshape) == 0
    if dummy_headshape:
        headshape = np.zeros((1, 3))

    os.makedirs(session.coreg_dir, exist_ok=True)
    for name, points in [
        ("nasion", nasion),
        ("rpa", rpa),
        ("lpa", lpa),
        ("headshape", headshape.T),
    ]:
        filename = getattr(session.coreg, f"head_{name}_file")
        np.savetxt(filename, points * 1000)
        print(f"Saved: {filename}")

    if dummy_headshape:
        print(
            "Dummy headshape points saved, overwrite "
            f"{session.coreg.head_headshape_file} "
            "or set use_headshape=False in coregister_head_and_mri."
        )

    # Warning if 'trans' in filename we assume -trans was applied using MaxFiltering
    # This may make the coregistration appear incorrect, but this is not an issue.
    if "_trans" in session.preproc_file:
        print(
            "fif filename contains '_trans' which suggests -trans was passed "
            "during MaxFiltering. This means the location of the head in the "
            "coregistration plot may not be correct. Either use the _tsss.fif "
            "file or ignore the centroid of the head in coregistration plot."
        )


def extract_fiducials_and_headshape_from_pos(session: Session) -> None:
    """Saves fiducials/headshape from a pos file.

    Two layouts are supported. Either the headshape points are the first rows
    (the header gives how many) and the fiducials are labeled ``nasion``,
    ``left`` and ``right``, or the headshape points are labeled ``EXTRA`` and
    the fiducials ``nasion``, ``lpa`` and ``rpa``. Labels are case-insensitive.

    Parameters
    ----------
    session : Session
        Files of the session.
    """
    if session.pos_file is None:
        raise ValueError("pos_file must have been passed to Session")

    print(f"Saving fiducials/headshape points from {session.pos_file}")

    # These values are in cm in HEAD space
    num_headshape_pnts = int(
        pd.read_csv(session.pos_file, header=None).to_numpy()[0, 0]
    )
    data = pd.read_csv(session.pos_file, header=None, skiprows=[0], sep=r"\s+")

    # RHINO is going to work with distances in mm
    data.iloc[:, 1:4] = data.iloc[:, 1:4] * 10
    labels = data.iloc[:, 0].str.lower()

    # Polhemus fiducial points in HEAD space
    nasion = (
        data[labels.str.match("nasion")].iloc[0, 1:4].to_numpy().astype("float64").T
    )
    rpa = (
        data[labels.str.match("right|rpa")].iloc[0, 1:4].to_numpy().astype("float64").T
    )
    lpa = data[labels.str.match("left|lpa")].iloc[0, 1:4].to_numpy().astype("float64").T

    # Polhemus headshape points in HEAD space in mm
    extra = labels == "extra"
    headshape = data[extra] if extra.any() else data[0:num_headshape_pnts]
    headshape = headshape.iloc[:, 1:4].to_numpy().astype("float64").T

    # Save
    os.makedirs(session.coreg_dir, exist_ok=True)
    print(f"Saved: {session.coreg.head_nasion_file}")
    np.savetxt(session.coreg.head_nasion_file, nasion)
    print(f"Saved: {session.coreg.head_rpa_file}")
    np.savetxt(session.coreg.head_rpa_file, rpa)
    print(f"Saved: {session.coreg.head_lpa_file}")
    np.savetxt(session.coreg.head_lpa_file, lpa)
    print(f"Saved: {session.coreg.head_headshape_file}")
    np.savetxt(session.coreg.head_headshape_file, headshape)


def extract_fiducials_and_headshape_from_elc(
    session: Session,
    remove_nose: bool = True,
) -> None:
    """Extract fiducials and headshape points from an ELC file.

    Reads fiducial locations (nasion, LPA, RPA) and headshape points from
    an ELC file (ANT Neuro) and saves them in the RHINO file format.

    The ELC file is expected to contain a ``Positions`` section with three
    fiducial rows (nasion, LPA, RPA) and a ``HeadShapePoints`` section
    with 3D coordinates. All values are assumed to be in mm.

    The points are converted to the head frame defined by the fiducials:
    the CTF head frame for CTF data, otherwise MNE's (Neuromag) head frame.
    ``session.preproc_file`` is read to find the system.

    Parameters
    ----------
    session : Session
        Files of the session. ``session.elc_file`` must be set.
    remove_nose : bool, optional
        Remove headshape points on the nose? A point is considered to be
        on the nose if it is anterior to both LPA and RPA and inferior to
        the nasion.
    """
    if session.elc_file is None:
        raise ValueError("elc_file must have been passed to Session")

    print(f"Saving fiducials/headshape points from {session.elc_file}")

    with open(session.elc_file) as f:
        lines = [line.strip() for line in f]
    for section in ["Positions", "HeadShapePoints"]:
        if section not in lines:
            raise ValueError(f"{session.elc_file} has no {section} section.")

    # Fiducials: the first three rows of the Positions section
    i = lines.index("Positions")
    rows = [line.split()[-3:] for line in lines[i + 1 : i + 4]]
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise ValueError(
            f"{session.elc_file} must have three fiducials (nasion, LPA, RPA) "
            "in its Positions section."
        )
    nasion, lpa, rpa = np.array(rows, dtype=np.float64)

    # Headshape points: the rows after HeadShapePoints
    i = lines.index("HeadShapePoints")
    rows = [line.split() for line in lines[i + 1 :] if line]
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError(
            f"The HeadShapePoints section of {session.elc_file} must have rows "
            "of x, y, z coordinates."
        )
    headshape = np.array(rows, dtype=np.float64)

    # Convert the points to the CTF head frame defined by the fiducials
    elc_ctf_t = _ctf_head_trans(nasion, lpa, rpa)
    nasion, lpa, rpa = apply_trans(elc_ctf_t, [nasion, lpa, rpa])
    headshape = apply_trans(elc_ctf_t, headshape)

    # Optionally remove headshape points on the nose
    if remove_nose:
        anterior = headshape[:, 0] > max(lpa[0], rpa[0])
        inferior = headshape[:, 2] < nasion[2]
        headshape = headshape[~(anterior & inferior)]

    # For non-CTF data, convert the points to MNE's (Neuromag) head frame
    info = mne.io.read_info(session.preproc_file)
    if info["dev_ctf_t"] is None:
        ctf_head_t = get_ras_to_neuromag_trans(nasion, lpa, rpa)
        nasion, lpa, rpa = apply_trans(ctf_head_t, [nasion, lpa, rpa])
        headshape = apply_trans(ctf_head_t, headshape)

    os.makedirs(session.coreg_dir, exist_ok=True)
    for name, points in [
        ("nasion", nasion),
        ("rpa", rpa),
        ("lpa", lpa),
        ("headshape", headshape.T),
    ]:
        filename = getattr(session.coreg, f"head_{name}_file")
        np.savetxt(filename, points)
        print(f"Saved: {filename}")


def remove_stray_headshape_points(
    session: Session,
    nose: bool = True,
    neck: bool = True,
    far: bool = True,
) -> None:
    """Remove stray headshape points.

    Removes headshape points near the nose, on the neck or far away from the
    head. The filtering is done in a coordinate system derived from the
    fiducial points (nasion, LPA, RPA), so it works regardless of the
    original coordinate convention (e.g. Elekta/FIF or CTF/.pos).

    The fiducial-derived axes are:

    - **left-right**: LPA to RPA direction.
    - **anterior**: perpendicular to the left-right axis, pointing towards
      the nasion.
    - **superior**: cross product of the above two axes.

    Parameters
    ----------
    session : Session
        Files of the session.
    nose : bool, optional
        Should we remove headshape points near the nose? Useful to remove
        these if we have defaced structurals or aren't extracting the nose
        from the structural.
    neck : bool, optional
        Should we remove headshape points on the neck?
    far : bool, optional
        Should we remove headshape points far from the head, i.e. outside
        the left-right extent of the fiducials or in front of the nasion?
        Worth turning off for sparse headshapes, where it can remove
        scalp points that are useful for the coregistration.
    """
    print()
    print("Removing stray headshape points")
    print("-------------------------------")

    coreg = session.coreg

    # Load saved headshape and fiducial files
    hs = np.loadtxt(coreg.head_headshape_file)
    nas = np.loadtxt(coreg.head_nasion_file)
    lpa = np.loadtxt(coreg.head_lpa_file)
    rpa = np.loadtxt(coreg.head_rpa_file)

    # Check the headshape array is 2D (3, n_points)
    if hs.ndim != 2 or hs.shape[0] != 3:
        warnings.warn(
            f"Headshape file {coreg.head_headshape_file} has unexpected shape "
            f"{hs.shape}, skipping stray point removal."
        )
        return

    hs = _drop_stray_headshape_points(hs, nas, lpa, rpa, nose, neck, far)

    # Overwrite headshape file
    print(f"Overwriting: {coreg.head_headshape_file}")
    np.savetxt(coreg.head_headshape_file, hs)


def _drop_stray_headshape_points(
    headshape: np.ndarray,
    nasion: np.ndarray,
    lpa: np.ndarray,
    rpa: np.ndarray,
    nose: bool = True,
    neck: bool = True,
    far: bool = True,
) -> np.ndarray:
    """Drop headshape points on the nose and neck, and far from the head.

    See :code:`remove_stray_headshape_points` for the options. The points,
    (3, n_points), and the fiducials must be in the same space in mm.
    """
    # Build a fiducial-derived coordinate system so the filtering logic
    # is independent of the original axis convention.
    #
    # Origin: midpoint of LPA and RPA
    # Axis 0 (left-right): LPA -> RPA
    # Axis 1 (anterior):   perpendicular, towards nasion
    # Axis 2 (superior):   cross product of the above
    origin = (lpa + rpa) / 2.0
    ax_lr = rpa - lpa
    ax_lr = ax_lr / np.linalg.norm(ax_lr)

    nas_vec = nasion - origin
    ax_ant = nas_vec - np.dot(nas_vec, ax_lr) * ax_lr
    ax_ant = ax_ant / np.linalg.norm(ax_ant)

    ax_sup = np.cross(ax_lr, ax_ant)

    # Project everything into the fiducial coordinate system
    def _project(pts: np.ndarray) -> np.ndarray:
        centered = pts - origin[:, np.newaxis]
        return np.array(
            [
                ax_lr @ centered,
                ax_ant @ centered,
                ax_sup @ centered,
            ]
        )

    hs_proj = _project(headshape)
    nas_proj = _project(nasion[:, np.newaxis]).ravel()
    lpa_proj = _project(lpa[:, np.newaxis]).ravel()
    rpa_proj = _project(rpa[:, np.newaxis]).ravel()

    # Apply the same filtering logic as before, now in the canonical axes
    if nose:
        # Remove headshape points on the nose
        remove = np.logical_and(
            hs_proj[1] > max(lpa_proj[1], rpa_proj[1]),
            hs_proj[2] < nas_proj[2],
        )
        headshape = headshape[:, ~remove]
        hs_proj = hs_proj[:, ~remove]

    if neck:
        # Remove headshape points on the neck
        remove = hs_proj[2] < min(lpa_proj[2], rpa_proj[2]) - 4
        headshape = headshape[:, ~remove]
        hs_proj = hs_proj[:, ~remove]

    if far:
        # Remove headshape points far from the head in any direction
        remove = np.logical_or(
            hs_proj[0] < lpa_proj[0] - 5,
            np.logical_or(
                hs_proj[0] > rpa_proj[0] + 5,
                hs_proj[1] > nas_proj[1] + 5,
            ),
        )
        headshape = headshape[:, ~remove]
    return headshape


def save_coregistration_files(session: Session) -> None:
    """Data is already coregistered, just save the files needed for RHINO.

    Assumes that the sensor locations and fiducials/headshape points (if
    there are any) are already in MRI space. This means that dev_head_t
    is identity and that dev_mri_t is identity.

    Parameters
    ----------
    session : Session
        Files of the session.
    """

    print()
    print("Running dummy coregistration")
    print("----------------------------")
    os.makedirs(session.coreg_dir, exist_ok=True)

    # Paths to files
    cfns = session.coreg
    sfns = session.surfaces
    sfns.check_files()

    # ------------------------------------------
    # Copy fif_file to new file for modification
    # ------------------------------------------

    # Get info from fif file
    info = mne.io.read_info(session.preproc_file)

    raw = mne.io.RawArray(np.zeros([len(info["ch_names"]), 1]), info)
    raw.save(cfns.info_fif_file, overwrite=True)

    # Write native (mri) voxel index to native (mri) transform
    xform_nativeindex2scalednative = _get_sform(sfns.bet_outskin_mesh_file)["trans"]
    mrivoxel_scaledmri_t = Transform(
        "mri_voxel", "mri", np.copy(xform_nativeindex2scalednative)
    )
    write_trans(cfns.mrivoxel_scaledmri_t_file, mrivoxel_scaledmri_t, overwrite=True)

    # head_mri-trans.fif for scaled MRI
    head_mri_t = Transform("head", "mri", np.identity(4))
    write_trans(cfns.head_mri_t_file, head_mri_t, overwrite=True)
    write_trans(cfns.head_scaledmri_t_file, head_mri_t, overwrite=True)

    # Copy meshes to coreg dir from surfaces dir
    for filename in [
        "mri_file",
        "bet_outskin_mesh_file",
        "bet_outskin_plus_nose_mesh_file",
        "bet_inskull_mesh_file",
        "bet_outskull_mesh_file",
        "bet_outskin_mesh_vtk_file",
        "bet_inskull_mesh_vtk_file",
        "bet_outskull_mesh_vtk_file",
    ]:
        src = getattr(sfns, filename)
        dst = getattr(cfns, filename)
        if os.path.exists(src):
            shutil.copyfile(src, dst)

    # ------------------------------------------------------------------------
    # Create sMRI-derived freesurfer meshes in native/mri space in mm, for use
    # by forward modeling
    # ------------------------------------------------------------------------

    nativeindex_scalednative_t = np.copy(xform_nativeindex2scalednative)
    mrivoxel_scaledmri_t = Transform("mri_voxel", "mri", nativeindex_scalednative_t)
    _create_freesurfer_meshes_from_bet_surfaces(cfns, mrivoxel_scaledmri_t["trans"])

    # -----------------------
    # Plot the coregistration
    # -----------------------

    plot_coregistration(
        session,
        display_sensors=False,
        display_fiducials=False,
        display_headshape_pnts=False,
        include_nose=False,
    )

    print("Coregistration complete.")


def coregister_head_and_mri(
    session: Session,
    use_headshape: bool = True,
    use_nose: bool = True,
    allow_mri_scaling: bool | str = False,
    mni_fiducials: dict[str, np.ndarray] | None = None,
    n_init: int = 1,
    plot: bool = True,
    show: bool = False,
) -> None:
    """Coregister HEAD (polhemus) and MRI space.

    Calculates a linear, affine transform from HEAD space to MRI space
    using headshape points (if use_headshape=True).

    Requires ``rhino.extract_surfaces`` to have been run.

    RHINO firsts registers the polhemus-derived fiducials (nasion, rpa, lpa) in
    HEAD space to the MRI-derived fiducials in native MRI space.

    RHINO then refines this by making use of polhemus-derived headshape points
    that trace out the surface of the head (scalp).

    Finally, these polhemus-derived headshape points in HEAD space are
    registered to the MRI-derived scalp surface in native MRI space.

    In more detail:

    1. Map location of fiducials in MNI standard space brain to native MRI
       space. These are then used as the location of the MRI-derived fiducials
       in native MRI space.
    2. We have polhemus-derived fiducials in HEAD space and MRI-derived
       fiducials in native MRI space. Use these to estimate the affine xform
       from native MRI space to HEAD space.

       We can also optionally learn a scaling of the MRI, for a template MRI
       that has not come from this subject, see ``allow_mri_scaling``.
    3. If a scaling is learnt in step 2, we apply it to MRI, and to anything
       derived from MRI.
    4. Transform MRI-derived headshape points into HEAD space.
    5. We have the polhemus-derived headshape points in HEAD space and the
       MRI-derived headshape (scalp surface) in native MRI space.  Use these
       to estimate the affine xform from native MRI space using the ICP
       algorithm initialized using the xform estimate in step 2.

    Parameters
    ----------
    session : Session
        Files of the session.
    use_headshape : bool, optional
        Determines whether polhemus derived headshape points are used.
    use_nose : bool, optional
        Determines whether nose is used to aid coregistration,
        only relevant if use_headshape=True.
    allow_mri_scaling : bool or str, optional
        Should we scale the MRI to the subject's head? Only for a template MRI
        that has not come from this subject. Options are:

        - ``False`` (default): no scaling.
        - ``"headshape"``: scale the width, length and height to fit the
          headshape points and fiducials. The points should cover the whole
          scalp.
        - ``"fiducials"``: one overall scaling that fits the fiducials. Use
          this if there are few headshape points.
        - ``True``: ``"headshape"``, or ``"fiducials"`` (with a warning) if
          there are fewer than 10 headshape points or ``use_headshape=False``.
    mni_fiducials : list, optional
        Fiducials for the MRI in MNI space. Must be [nasion, rpa, lpa],
        where nasion, rpa, lpa are 3D coordinates.
        Defaults to [[1, 85, -41], [83, -20, -65], [-83, -20, -65]].
    n_init : int, optional
        Number of initializations for the ICP algorithm that performs coregistration.
    plot : bool, optional
        Whether to save a plot of the coregistration (``coreg.png`` in the
        session's coreg directory).
    show : bool, optional
        Whether to display the coregistration plot interactively. Default is
        False (suitable for batch processing).
    """

    # Note the jargon used varies for xforms and coord spaces:
    # - MEG (device): dev_head_t --> HEAD (polhemus)
    # - HEAD (polhemus): head_mri_t (polhemus2native) --> MRI (native)
    # - MRI (native): mri_mrivoxel_t (native2nativeindex) --> MRI (native) voxel indices

    # RHINO does everything in mm

    print()
    print("Running coregistration (HEAD (polhemus) -> MRI)")
    print("-----------------------------------------------")
    os.makedirs(session.coreg_dir, exist_ok=True)

    # Paths to files
    cfns = session.coreg
    sfns = session.surfaces
    sfns.check_files()

    if not use_headshape:
        use_nose = False

    if allow_mri_scaling not in (False, True, "headshape", "fiducials"):
        raise ValueError(
            "allow_mri_scaling must be False, True, 'headshape' or 'fiducials', "
            f"not {allow_mri_scaling!r}."
        )
    if allow_mri_scaling == "headshape" and not use_headshape:
        raise ValueError(
            "allow_mri_scaling='headshape' needs use_headshape=True. "
            "Pass allow_mri_scaling='fiducials' to scale without the headshape."
        )
    if allow_mri_scaling and os.path.exists(sfns.mri_unscaled_file):
        raise ValueError(
            f"The surfaces in {sfns.root} have already been scaled with "
            "rhino.scale_surfaces_to_headshape. Pass allow_mri_scaling=False."
        )

    if use_nose and not os.path.exists(sfns.bet_outskin_plus_nose_mesh_file):
        raise FileNotFoundError(
            f"{sfns.bet_outskin_plus_nose_mesh_file} not found. The surfaces "
            "do not include the nose (rhino.extract_surfaces was run with "
            "include_nose=False, or the MNI152 standard brain is being used). "
            "Pass use_nose=False."
        )

    if use_nose:
        print("The MRI-derived nose is going to be used to aid coregistration.")
        print(
            "Please ensure that rhino.extract_surfaces was run with include_nose=True."
        )
        print("Please ensure that the headshape points include the nose.")
    else:
        print("The MRI-derived nose is not going to be used to aid coregistration.")
        print("Please ensure that the headshape points do not include the nose")

    # Copy fif_file to new file for modification
    # and change dev_head_t to equal dev_ctf_t in fif file info
    info = mne.io.read_info(session.preproc_file)

    if info["dev_ctf_t"] is not None:
        print("Detected CTF data")
        print("Setting dev_head_t equal to dev_ctf_t in fif file info.")
        info["dev_head_t"]["trans"] = info["dev_ctf_t"]["trans"]

    raw = mne.io.RawArray(np.zeros([len(info["ch_names"]), 1]), info)
    raw.save(cfns.info_fif_file, overwrite=True)

    # Load in the "polhemus-derived fiducials" in HEAD space
    print(f"Loading: {cfns.head_headshape_file}")
    polhemus_headshape_head = np.loadtxt(cfns.head_headshape_file)

    print(f"Loading: {cfns.head_nasion_file}")
    polhemus_nasion_head = np.loadtxt(cfns.head_nasion_file)

    print(f"Loading: {cfns.head_rpa_file}")
    polhemus_rpa_head = np.loadtxt(cfns.head_rpa_file)

    print(f"Loading: {cfns.head_lpa_file}")
    polhemus_lpa_head = np.loadtxt(cfns.head_lpa_file)

    # ----------------------------------------------------------------------
    # 1) Map location of fiducials in MNI standard space brain to native
    #    MRI space. These are then used as the location of the MRI-derived
    #    fiducials in native MRI space.
    # ----------------------------------------------------------------------

    if mni_fiducials is None:
        # Known locations of MNI derived fiducials in MNI coords
        print("Using known MNI-derived fiducials")
        mni_fiducials = [[1, 85, -41], [83, -20, -65], [-83, -20, -65]]

    mni_nasion_mni = np.asarray(mni_fiducials[0])
    mni_rpa_mni = np.asarray(mni_fiducials[1])
    mni_lpa_mni = np.asarray(mni_fiducials[2])

    mni_mri_t = read_trans(sfns.mni_mri_t_file)

    # Apply this xform to the MNI fiducials to get what we call the
    # "MRI-derived fiducials" in native space
    mri_nasion_native = _xform_points(mni_mri_t["trans"], mni_nasion_mni)
    mri_lpa_native = _xform_points(mni_mri_t["trans"], mni_lpa_mni)
    mri_rpa_native = _xform_points(mni_mri_t["trans"], mni_rpa_mni)

    # ----------------------------------------------------------------------
    # 2a) We have polhemus-derived fiducials in polhemus space and MRI-derived
    #     fiducials in native MRI space. Use these to estimate the affine xform
    #     from native MRI space to polhemus (head) space.
    #
    # 2b) We can also optionally learn the best scaling to add to this
    #     affine xform, such that the MRI-derived fiducials are scaled in size
    #     to better match the polhemus-derived fiducials. This assumes that we
    #     trust the size (e.g. in mm) of the polhemus-derived fiducials, but not
    #     the size of the MRI-derived fiducials. E.g. this might be the case if
    #     we do not trust the size (e.g. in mm) of the MRI, or if we are
    #     using a template MRI that has not come from this subject.
    # ----------------------------------------------------------------------

    # Note that mri_fid_native are the MRI-derived fiducials in native space
    polhemus_fid_head = np.concatenate(
        (
            np.reshape(polhemus_nasion_head, [-1, 1]),
            np.reshape(polhemus_rpa_head, [-1, 1]),
            np.reshape(polhemus_lpa_head, [-1, 1]),
        ),
        axis=1,
    )
    mri_fid_native = np.concatenate(
        (
            np.reshape(mri_nasion_native, [-1, 1]),
            np.reshape(mri_rpa_native, [-1, 1]),
            np.reshape(mri_lpa_native, [-1, 1]),
        ),
        axis=1,
    )

    if allow_mri_scaling is True:
        n_points = polhemus_headshape_head.shape[1] if use_headshape else 0
        if n_points >= MIN_HEADSHAPE_POINTS:
            allow_mri_scaling = "headshape"
        else:
            allow_mri_scaling = "fiducials"
            warnings.warn(
                f"{n_points} headshape points used, scaling the MRI to the "
                "fiducials instead of the headshape."
            )

    # Estimate the affine xform from native MRI space to polhemus (head)
    # space. Optionally includes a scaling of the MRI, captured by
    # xform_native2scalednative
    if allow_mri_scaling == "headshape":
        print("Scaling the MRI to the headshape")
        scalp_file = (
            sfns.bet_outskin_plus_nose_mesh_file
            if use_nose
            else sfns.bet_outskin_mesh_file
        )
        scalp_native = _xform_points(
            _get_sform(scalp_file)["trans"], _niimask2indexpointcloud(scalp_file)
        )
        sizes = _fit_scaling_to_headshape(
            scalp_native,
            mri_fid_native,
            polhemus_headshape_head,
            polhemus_fid_head,
            n_init=n_init,
        )
        xform_native2scalednative = np.diag([*sizes, 1.0])
        xform_scalednative2head, _ = _rigid_transform_3D(
            polhemus_fid_head,
            _xform_points(xform_native2scalednative, mri_fid_native),
        )
    else:
        xform_scalednative2head, xform_native2scalednative = _rigid_transform_3D(
            polhemus_fid_head,
            mri_fid_native,
            compute_scaling=allow_mri_scaling == "fiducials",
        )
    if allow_mri_scaling:
        sizes = np.diag(xform_native2scalednative)
        print(f"  Scaling: x={sizes[0]:.3f} y={sizes[1]:.3f} z={sizes[2]:.3f}")

    # ----------------------------------------------------------------------
    # 3) Apply scaling from xform_native2scalednative to MRI, and to stuff
    #    derived from MRI, including:
    #    - MRI
    #    - MRI-derived surfaces
    #    - MRI-derived fiducials
    # ----------------------------------------------------------------------

    # Scale MRI and MRI-derived mesh files by changing their sform
    xform_nativeindex2native = _get_sform(sfns.mri_file)["trans"]
    xform_nativeindex2scalednative = (
        xform_native2scalednative @ xform_nativeindex2native
    )
    filenames = [
        "mri_file",
        "bet_outskin_mesh_file",
        "bet_inskull_mesh_file",
        "bet_outskull_mesh_file",
    ]
    if use_nose:
        filenames.append("bet_outskin_plus_nose_mesh_file")
    for filename in filenames:
        _copy_with_sform(
            getattr(sfns, filename),
            getattr(cfns, filename),
            xform_nativeindex2scalednative,
        )

    # Scale vtk meshes
    for mesh_fname, vtk_fname in zip(
        [
            "bet_outskin_mesh_file",
            "bet_inskull_mesh_file",
            "bet_outskull_mesh_file",
        ],
        [
            "bet_outskin_mesh_vtk_file",
            "bet_inskull_mesh_vtk_file",
            "bet_outskull_mesh_vtk_file",
        ],
    ):
        _transform_vtk_mesh(
            getattr(sfns, vtk_fname),
            getattr(sfns, mesh_fname),
            getattr(cfns, vtk_fname),
            getattr(cfns, mesh_fname),
            xform_native2scalednative,
        )

    # Put MRI-derived fiducials into scaled MRI space
    xform = xform_native2scalednative @ mni_mri_t["trans"]
    mri_nasion_scalednative = _xform_points(xform, mni_nasion_mni)
    mri_lpa_scalednative = _xform_points(xform, mni_lpa_mni)
    mri_rpa_scalednative = _xform_points(xform, mni_rpa_mni)

    # --------------------------------------------------------------------
    # 4) Now we can transform MRI-derived headshape points into HEAD space
    # --------------------------------------------------------------------

    # File containing the "MRI-derived headshape points"
    if use_nose:
        outskin_mesh_file = cfns.bet_outskin_plus_nose_mesh_file
    else:
        outskin_mesh_file = cfns.bet_outskin_mesh_file

    # Get native (mri) voxel index to scaled native (mri) transform
    xform_nativeindex2scalednative = _get_sform(outskin_mesh_file)["trans"]

    # Put MRI-derived headshape points into native space (in mm)
    mri_headshape_nativeindex = _niimask2indexpointcloud(outskin_mesh_file)
    mri_headshape_scalednative = _xform_points(
        xform_nativeindex2scalednative, mri_headshape_nativeindex
    )

    # Put MRI-derived headshape points into HEAD space
    mri_headshape_head = _xform_points(
        xform_scalednative2head, mri_headshape_scalednative
    )

    # ----------------------------------------------------------------------
    # 5) We have the polhemus-derived headshape points in HEAD space and
    #    the MRI-derived headshape (scalp surface) in native MRI space. We
    #    use these to estimate the affine xform from native MRI space using
    #    the ICP algorithm initialized using the xform estimate in step 2.
    # ----------------------------------------------------------------------

    if use_headshape:
        print("Running ICP...")

        # Run ICP with multiple initializations to refine registration of
        # MRI-derived headshape points to polhemus derived headshape points,
        # with both in HEAD space

        # Combined polhemus-derived headshape points and polhemus-derived
        # fiducials, with them both in HEAD space. These are the "source"
        # points that will be moved around
        polhemus_headshape_head_4icp = np.concatenate(
            (polhemus_headshape_head, polhemus_fid_head),
            axis=1,
        )

        xform_icp, _, e = _rhino_icp(
            mri_headshape_head,
            polhemus_headshape_head_4icp,
            n_init=n_init,
        )

    else:
        # No refinement by ICP:
        xform_icp = np.eye(4)

    # Create refined xforms using result from ICP
    xform_scalednative2head_refined = np.linalg.inv(xform_icp) @ xform_scalednative2head

    # Put MRI-derived fiducials into refined HEAD space
    mri_nasion_head = _xform_points(
        xform_scalednative2head_refined, mri_nasion_scalednative
    )
    mri_rpa_head = _xform_points(xform_scalednative2head_refined, mri_rpa_scalednative)
    mri_lpa_head = _xform_points(xform_scalednative2head_refined, mri_lpa_scalednative)

    # ---------------
    # Save coreg info
    # ---------------

    # Save xforms in MNE format in mm

    # Save xform from head to mri for the scaled mri
    head_scaledmri_t = Transform(
        "head", "mri", np.linalg.inv(xform_scalednative2head_refined)
    )
    write_trans(cfns.head_scaledmri_t_file, head_scaledmri_t, overwrite=True)

    # Save xform from head to mri for the unscaled mri, this is needed if
    # we later want to map back into MNI space from head space following
    # source recon, i.e. by combining this xform with sfns.mni_mri_t_file
    xform_native2head_refined = (
        np.linalg.inv(xform_icp) @ xform_scalednative2head @ xform_native2scalednative
    )
    xform_native2head_refined_copy = np.copy(xform_native2head_refined)
    head_mri_t = Transform("head", "mri", np.linalg.inv(xform_native2head_refined_copy))
    write_trans(cfns.head_mri_t_file, head_mri_t, overwrite=True)

    # Save xform from mrivoxel to mri
    nativeindex_scalednative_t = np.copy(xform_nativeindex2scalednative)
    mrivoxel_scaledmri_t = Transform("mri_voxel", "mri", nativeindex_scalednative_t)
    write_trans(cfns.mrivoxel_scaledmri_t_file, mrivoxel_scaledmri_t, overwrite=True)

    # Save MRI derived fiducials in mm in HEAD space
    np.savetxt(cfns.mri_nasion_file, mri_nasion_head)
    np.savetxt(cfns.mri_rpa_file, mri_rpa_head)
    np.savetxt(cfns.mri_lpa_file, mri_lpa_head)

    # ------------------------------------------------------------------------
    # Create MRI-derived freesurfer meshes in native/mri space in mm, for use
    # by forward modeling
    # ------------------------------------------------------------------------

    nativeindex_scalednative_t = np.copy(xform_nativeindex2scalednative)
    mrivoxel_scaledmri_t = Transform("mri_voxel", "mri", nativeindex_scalednative_t)
    _create_freesurfer_meshes_from_bet_surfaces(cfns, mrivoxel_scaledmri_t["trans"])

    if use_nose:
        # Not needed by the forward model, but used to report and plot the
        # coregistration
        _create_freesurfer_mesh_from_bet_surface(
            infile=cfns.bet_outskin_plus_nose_mesh_file,
            surf_outfile=cfns.bet_outskin_plus_nose_surf_file,
            nii_mesh_file=cfns.bet_outskin_plus_nose_mesh_file,
            xform_mri_voxel2mri=mrivoxel_scaledmri_t["trans"],
        )

    # ----------------------------------
    # Report and plot the coregistration
    # ----------------------------------

    dist = coreg_error(session, include_nose=use_nose)
    quality = {
        "rms": float(np.sqrt(np.mean(dist**2))),
        "max": float(np.max(np.abs(dist))),
    }
    save_params(session.coreg.coreg_quality_file, quality)
    print(
        f"Headshape points to scalp: rms {quality['rms']:.1f} mm, "
        f"max {quality['max']:.1f} mm"
    )

    if plot:
        plot_coregistration(session, include_nose=use_nose, show=show)

    print("Coregistration complete.")


def coreg_error(session: Session, include_nose: bool = False) -> np.ndarray:
    """Distance from each headshape point to the scalp after coregistration.

    The quantitative companion to :func:`plot_coregistration`: how far the
    digitized head points land from the MRI-derived scalp once the head has
    been coregistered to the MRI. Use this when you want the individual points,
    e.g. to find which electrodes are displaced; :func:`coreg_rms` is the usual
    single number summary.

    What the distances mean depends on how the coregistration was run. With
    ``use_headshape=True`` the ICP fits the headshape points to this surface,
    so they are a goodness-of-fit residual. With ``use_headshape=False`` the
    fit is driven by the fiducials alone, so they are an independent check on
    the digitized positions.

    Parameters
    ----------
    session : Session
        Files of the session.
    include_nose : bool, optional
        Should we measure against the outskin surface with the nose? Pass the
        same value used for ``use_nose`` in :func:`coregister_head_and_mri`.

    Returns
    -------
    dist : np.ndarray
        Signed distance in mm from each headshape point to the nearest point
        on the scalp surface. Positive is outside the scalp, negative inside.
    """

    # RHINO does everything in mm

    cfns = session.coreg

    if include_nose:
        outskin_surf_file = cfns.bet_outskin_plus_nose_surf_file
    else:
        outskin_surf_file = cfns.bet_outskin_surf_file

    # Headshape points are in mm in HEAD space
    headshape_head = np.loadtxt(cfns.head_headshape_file)
    head_scaledmri_t = read_trans(cfns.head_scaledmri_t_file)
    headshape_mri = _xform_points(head_scaledmri_t["trans"], headshape_head).T

    vertices, _ = nib.freesurfer.read_geometry(outskin_surf_file)
    dist, index = KDTree(vertices).query(headshape_mri)

    # Sign each distance by whether the point sits further from the center of
    # the scalp than the scalp surface does
    center = vertices.mean(axis=0)
    outside = np.linalg.norm(headshape_mri - center, axis=1) > np.linalg.norm(
        vertices[index] - center, axis=1
    )
    return np.where(outside, dist, -dist)


def coreg_rms(session: Session, include_nose: bool = False) -> float:
    """How far the headshape points are from the scalp after coregistration.

    The root mean square of :func:`coreg_error`, as a single number per
    session so batches can be ranked and the bad fits dropped. See
    :func:`coreg_error` for what the number means.

    Parameters
    ----------
    session : Session
        Files of the session.
    include_nose : bool, optional
        Should we measure against the outskin surface with the nose? Pass the
        same value used for ``use_nose`` in :func:`coregister_head_and_mri`.

    Returns
    -------
    rms : float
        Root mean square distance in mm.
    """
    dist = coreg_error(session, include_nose=include_nose)
    return float(np.sqrt(np.mean(dist**2)))


def plot_coregistration(
    session: Session,
    display_outskin: bool = True,
    display_sensors: bool = True,
    display_sensor_oris: bool = True,
    display_fiducials: bool = True,
    display_headshape_pnts: bool = True,
    include_nose: bool = True,
    filename: str | None = None,
    show: bool = False,
) -> None:
    """Plot coregistration.

    Parameters
    ----------
    session : Session
        Files of the session.
    display_outskin : bool, optional
        Whether to show scalp surface in the display.
    display_sensors : bool, optional
        Whether to include sensors in the display.
    display_sensor_oris : bool, optional
        Whether to include sensor orientations in the display.
    display_fiducials : bool, optional
        Whether to include fiducials in the display.
    display_headshape_pnts : bool, optional
        Whether to include headshape points in the display.
    include_nose : bool, option
        Should we use the outskin surface with the nose?
    filename : str, optional
        PNG file to save the plot (three views) to. Defaults to
        ``coreg.png`` in the session's coreg directory.
    show : bool, optional
        Should we show the plots?
    """

    # Note the jargon used varies for xforms and coord spaces:
    # MEG (device): dev_head_t --> HEAD (polhemus)
    # HEAD (polhemus): head_mri_t (polhemus2native) --> MRI (native)
    # MRI (native): mri_mrivoxel_t (native2nativeindex) --> MRI (native) voxel indices

    # RHINO does everything in mm

    print("Plotting coregistration")

    if filename is None:
        filename = f"{session.coreg_dir}/coreg.png"
    if Path(filename).suffix.lower() != ".png":
        raise ValueError("filename must have extension .png.")

    coreg = session.coreg

    bet_outskin_mesh_file = coreg.bet_outskin_mesh_file
    bet_outskin_mesh_vtk_file = coreg.bet_outskin_mesh_vtk_file
    bet_outskin_surf_file = coreg.bet_outskin_surf_file

    bet_outskin_plus_nose_mesh_file = coreg.bet_outskin_plus_nose_mesh_file
    bet_outskin_plus_nose_surf_file = coreg.bet_outskin_plus_nose_surf_file

    head_scaledmri_t_file = coreg.head_scaledmri_t_file
    mrivoxel_scaledmri_t_file = coreg.mrivoxel_scaledmri_t_file
    mri_nasion_file = coreg.mri_nasion_file
    mri_rpa_file = coreg.mri_rpa_file
    mri_lpa_file = coreg.mri_lpa_file
    head_nasion_file = coreg.head_nasion_file
    head_rpa_file = coreg.head_rpa_file
    head_lpa_file = coreg.head_lpa_file
    head_headshape_file = coreg.head_headshape_file
    info_fif_file = coreg.info_fif_file

    if include_nose:
        outskin_mesh_file = bet_outskin_plus_nose_mesh_file
        outskin_mesh_4surf_file = bet_outskin_plus_nose_mesh_file
        outskin_surf_file = bet_outskin_plus_nose_surf_file
    else:
        outskin_mesh_file = bet_outskin_mesh_file
        outskin_mesh_4surf_file = bet_outskin_mesh_vtk_file
        outskin_surf_file = bet_outskin_surf_file

    # ------------
    # Setup xforms
    # ------------
    info = mne.io.read_info(info_fif_file)

    mrivoxel_scaledmri_t = read_trans(mrivoxel_scaledmri_t_file)
    head_scaledmri_t = read_trans(head_scaledmri_t_file)
    # Identity for data without MEG sensors (e.g. EEG)
    dev_head_t = info["dev_head_t"]
    dev_head_t = Transform("meg", "head") if dev_head_t is None else dev_head_t.copy()

    # Change xform from meters to mm.
    # Note that MNE xform in fif.info assume meters, whereas we want it in mm.
    # To change units for an xform, just need to change the translation part
    # and leave the rotation alone.
    dev_head_t["trans"][0:3, -1] = dev_head_t["trans"][0:3, -1] * 1000

    # We are going to display everything in MEG (device) coord frame in mm
    head_trans = invert_transform(dev_head_t)
    meg_trans = Transform("meg", "meg")
    mri_trans = invert_transform(
        combine_transforms(dev_head_t, head_scaledmri_t, "meg", "mri")
    )

    # ------------------------------------
    # Setup fiducials and headshape points
    # ------------------------------------
    if display_fiducials:
        # Load polhemus-derived fiducials, these are in mm in HEAD space
        polhemus_nasion_meg = None
        if os.path.isfile(head_nasion_file):
            polhemus_nasion_head = np.loadtxt(head_nasion_file)
            polhemus_nasion_meg = _xform_points(
                head_trans["trans"], polhemus_nasion_head
            )
        polhemus_rpa_meg = None
        if os.path.isfile(head_rpa_file):
            polhemus_rpa_head = np.loadtxt(head_rpa_file)
            polhemus_rpa_meg = _xform_points(head_trans["trans"], polhemus_rpa_head)
        polhemus_lpa_meg = None
        if os.path.isfile(head_lpa_file):
            polhemus_lpa_head = np.loadtxt(head_lpa_file)
            polhemus_lpa_meg = _xform_points(head_trans["trans"], polhemus_lpa_head)

        # Load MRI derived fiducials, these are in mm in HEAD space
        mri_nasion_meg = None
        if os.path.isfile(mri_nasion_file):
            mri_nasion_head = np.loadtxt(mri_nasion_file)
            mri_nasion_meg = _xform_points(head_trans["trans"], mri_nasion_head)
        mri_rpa_meg = None
        if os.path.isfile(mri_rpa_file):
            mri_rpa_head = np.loadtxt(mri_rpa_file)
            mri_rpa_meg = _xform_points(head_trans["trans"], mri_rpa_head)
        mri_lpa_meg = None
        if os.path.isfile(mri_lpa_file):
            mri_lpa_head = np.loadtxt(mri_lpa_file)
            mri_lpa_meg = _xform_points(head_trans["trans"], mri_lpa_head)
    else:
        polhemus_nasion_meg = polhemus_rpa_meg = polhemus_lpa_meg = None
        mri_nasion_meg = mri_rpa_meg = mri_lpa_meg = None

    if display_headshape_pnts:
        polhemus_headshape_meg = None
        if os.path.isfile(head_headshape_file):
            polhemus_headshape_head = np.loadtxt(head_headshape_file)
            polhemus_headshape_meg = _xform_points(
                head_trans["trans"], polhemus_headshape_head
            )
    else:
        polhemus_headshape_meg = None

    # -----------------
    # Setup MEG sensors
    # -----------------
    meg_rrs, meg_tris, meg_sensor_locs, meg_sensor_oris = [], [], [], []
    try:
        if display_sensors or display_sensor_oris:
            meg_picks = mne.pick_types(info, meg=True, ref_meg=False, exclude=())
            coil_transs = [
                mne._fiff.tag._loc_to_coil_trans(info["chs"][pick]["loc"])
                for pick in meg_picks
            ]
            coils = mne.forward._create_meg_coils(
                [info["chs"][pick] for pick in meg_picks], acc="normal"
            )

            degenerate_sensor_indices = []
            offset = 0
            sensor_idx = 0

            for coil, coil_trans in zip(coils, coil_transs):
                try:
                    rrs, tris, *extra_z = mne.viz._3d._sensor_shape(coil)
                    if extra_z:
                        rrs = rrs + [0.0, 0.0, extra_z[0]]
                except Exception as exc:
                    is_qhull = (
                        isinstance(exc, RuntimeError)
                        or "Qhull" in repr(exc)
                        or "Initial simplex is flat" in str(exc)
                    )
                    if is_qhull:
                        # Create a tiny 3-point triangle in meters (so later transforms work)
                        tiny = 0.001  # 1 mm
                        rrs = np.array(
                            [[0.0, 0.0, 0.0], [tiny, 0.0, 0.0], [-tiny, 0.0, 0.0]]
                        )
                        tris = np.array([[0, 1, 2]])
                        degenerate_sensor_indices.append(sensor_idx)
                    else:
                        # Unexpected exception - re-raise
                        raise

                # apply coil transform to get coil shape in device coords (meters)
                rrs = apply_trans(coil_trans, rrs)
                meg_rrs.append(rrs)
                meg_tris.append(tris + offset)

                # sensor location: origin transformed by coil_trans
                sens_locs = np.array([[0.0, 0.0, 0.0]])
                sens_locs = apply_trans(coil_trans, sens_locs)

                # orientation: unit z vector (small scale)
                sens_oris = np.array([[0.0, 0.0, 1.0]]) * 0.01
                sens_oris = apply_trans(coil_trans, sens_oris)
                sens_oris = sens_oris - sens_locs

                meg_sensor_locs.append(sens_locs)
                meg_sensor_oris.append(sens_oris)

                offset += len(rrs)
                sensor_idx += 1

            if len(meg_rrs) == 0:
                print("MEG sensors not found. Cannot plot MEG locations.")
            else:
                meg_rrs = apply_trans(meg_trans, np.concatenate(meg_rrs, axis=0))
                meg_sensor_locs = apply_trans(
                    meg_trans, np.concatenate(meg_sensor_locs, axis=0)
                )
                meg_sensor_oris = apply_trans(
                    meg_trans, np.concatenate(meg_sensor_oris, axis=0)
                )
                meg_tris = np.concatenate(meg_tris, axis=0)

            # convert to mm
            meg_rrs = meg_rrs * 1000
            meg_sensor_locs = meg_sensor_locs * 1000
            meg_sensor_oris = meg_sensor_oris * 1000

    except Exception as e:
        # If anything goes catastrophically wrong in sensor setup, report and continue
        print(f"Warning: problem setting up MEG sensors: {e}")
        meg_rrs = np.array([]).reshape((0, 3))
        meg_tris = np.array([]).reshape((0, 3))
        meg_sensor_locs = np.array([]).reshape((0, 3))
        meg_sensor_oris = np.array([]).reshape((0, 3))

    # --------
    # Do plots
    # --------
    import pyvista

    pyvista.OFF_SCREEN = True
    mne.viz.set_3d_backend("notebook")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # Initialize figure
        renderer = _get_renderer(None, bgcolor=(0.5, 0.5, 0.5), size=(500, 500))

        # Headshape points
        if display_headshape_pnts:
            if polhemus_headshape_meg is not None and len(polhemus_headshape_meg.T) > 0:
                polhemus_headshape_megt = polhemus_headshape_meg.T
                if len(polhemus_headshape_megt) < 200:
                    scale = 0.007
                elif (
                    len(polhemus_headshape_megt) >= 200
                    and len(polhemus_headshape_megt) < 400
                ):
                    scale = 0.005
                elif len(polhemus_headshape_megt) >= 400:
                    scale = 0.003
                color, alpha = "red", 1
                renderer.sphere(
                    center=polhemus_headshape_megt,
                    color=color,
                    scale=scale * 1000,
                    opacity=alpha,
                    backface_culling=True,
                )
            else:
                print("There are no headshape points to display")

        # Fiducials
        if display_fiducials:
            # MRI-derived nasion, rpa, lpa
            if mri_nasion_meg is not None and len(mri_nasion_meg.T) > 0:
                color, scale, alpha = "yellow", 0.09, 1
                for data in [mri_nasion_meg.T, mri_rpa_meg.T, mri_lpa_meg.T]:
                    transform = np.eye(4)
                    transform[:3, :3] = mri_trans["trans"][:3, :3] * scale * 1000
                    transform = transform @ rotation(0, 0, np.pi / 4)
                    renderer.quiver3d(
                        x=data[:, 0],
                        y=data[:, 1],
                        z=data[:, 2],
                        u=1.0,
                        v=0.0,
                        w=0.0,
                        color=color,
                        mode="oct",
                        scale=scale,
                        opacity=alpha,
                        backface_culling=True,
                        solid_transform=transform,
                    )
            else:
                print("There are no MRI derived fiducials to display")

            # Polhemus-derived nasion, rpa, lpa
            if polhemus_nasion_meg is not None and len(polhemus_nasion_meg.T) > 0:
                color, scale, alpha = "pink", 0.012, 1
                for data in [
                    polhemus_nasion_meg.T,
                    polhemus_rpa_meg.T,
                    polhemus_lpa_meg.T,
                ]:
                    renderer.sphere(
                        center=data,
                        color=color,
                        scale=scale * 1000,
                        opacity=alpha,
                        backface_culling=True,
                    )
            else:
                print("There are no polhemus derived fiducials to display")

        # Sensors
        if display_sensors:
            if len(meg_rrs) > 0:
                color, alpha = (0.0, 0.25, 0.5), 0.2
                surf = dict(rr=meg_rrs, tris=meg_tris)
                renderer.surface(
                    surface=surf,
                    color=color,
                    opacity=alpha,
                    backface_culling=True,
                )
            else:
                print("No sensor surfaces available to display")

        # Sensor orientations (arrows)
        if display_sensor_oris:
            if len(meg_sensor_locs) > 0:
                color, scale = (0.0, 0.25, 0.5), 15
                renderer.quiver3d(
                    x=meg_sensor_locs[:, 0],
                    y=meg_sensor_locs[:, 1],
                    z=meg_sensor_locs[:, 2],
                    u=meg_sensor_oris[:, 0],
                    v=meg_sensor_oris[:, 1],
                    w=meg_sensor_oris[:, 2],
                    color=color,
                    mode="arrow",
                    scale=scale,
                    backface_culling=False,
                )

        # Outskin surface
        if display_outskin:
            _create_freesurfer_mesh_from_bet_surface(
                infile=outskin_mesh_4surf_file,
                surf_outfile=outskin_surf_file,
                nii_mesh_file=outskin_mesh_file,
                xform_mri_voxel2mri=mrivoxel_scaledmri_t["trans"],
            )
            coords_native, faces = nib.freesurfer.read_geometry(outskin_surf_file)

            coords_meg = _xform_points(mri_trans["trans"], coords_native.T).T
            surf_mri = dict(rr=coords_meg, tris=faces)

            renderer.surface(
                surface=surf_mri,
                color=(0, 0.7, 0.7),
                opacity=0.4,
                backface_culling=False,
            )

        # Center the camera on everything plotted (the origin of the
        # coordinate frame is not the center of the head)
        bounds = np.reshape(renderer.figure.plotter.bounds, (3, 2))
        focalpoint = tuple(bounds.mean(axis=1))

        renderer.set_camera(
            azimuth=90,
            elevation=90,
            distance=600,
            focalpoint=focalpoint,
        )

        # Capture three views and composite into a single PNG
        views = [
            (
                "Frontal",
                dict(
                    azimuth=90,
                    elevation=90,
                    distance=600,
                    focalpoint=focalpoint,
                ),
            ),
            (
                "Right",
                dict(
                    azimuth=0,
                    elevation=90,
                    distance=600,
                    focalpoint=focalpoint,
                ),
            ),
            (
                "Top",
                dict(
                    azimuth=90,
                    elevation=0,
                    distance=600,
                    focalpoint=focalpoint,
                ),
            ),
        ]

        plotter = renderer.figure.plotter
        screenshots = []

        for name, cam in views:
            renderer.set_camera(
                azimuth=cam["azimuth"],
                elevation=cam["elevation"],
                distance=cam["distance"],
                focalpoint=cam["focalpoint"],
            )
            screenshots.append(plotter.screenshot())

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        for ax, img, (name, _) in zip(axes, screenshots, views):
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(name, fontsize=22)
        if display_headshape_pnts:
            rms = coreg_rms(session, include_nose=include_nose)
            fig.suptitle(
                f"headshape to scalp: rms {rms:.1f} mm",
                fontsize=18,
                y=1.02,
            )
        fig.tight_layout()
        print(f"Saving {filename}")
        fig.savefig(filename, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)


def repair_bem_surfaces(session: Session, max_iter: int = 50) -> None:
    """Pull stray vertices of the BEM surfaces back inside the surface outside them.

    A boundary element model needs each surface to lie strictly inside the one
    outside it: brain inside inner skull, inner skull inside scalp. BET
    occasionally leaves a handful of vertices spiking through the surface
    outside them, and :func:`mne.make_bem_model` then refuses to build the
    model at all. This only matters for the multi-layer models, i.e. EEG - a
    single layer model uses one surface, so nothing can intersect.

    Each offending vertex is replaced by the mean of its neighbors in the
    mesh, repeated until the surfaces nest. The vertices that are already
    inside are left untouched, so the repair is local to the spikes: it is
    fixing a defect in the segmentation, not reshaping the head.

    The surface files are overwritten, so call this after
    :func:`coregister_head_and_mri` (which writes the copies in the coreg
    directory) and before :func:`forward_model`.

    Parameters
    ----------
    session : Session
        Files of the session.
    max_iter : int, optional
        Maximum number of smoothing passes per surface pair. A spike normally
        clears in a few passes; needing many suggests the segmentation is
        wrong rather than spiky.

    Raises
    ------
    RuntimeError
        If a surface still intersects after ``max_iter`` passes.
    """
    print()
    print("Repairing BEM surfaces")
    print("----------------------")

    coreg = session.coreg

    # Outside to inside. Note RHINO's names are offset from what they hold:
    # bet_outskin is the scalp, bet_outskull the inner skull and bet_inskull
    # the brain surface.
    pairs = [
        (coreg.bet_outskin_surf_file, coreg.bet_outskull_surf_file),
        (coreg.bet_outskull_surf_file, coreg.bet_inskull_surf_file),
    ]

    for outer_file, inner_file in pairs:
        outer_verts, outer_tris = mne.surface.read_surface(outer_file)
        verts, tris = mne.surface.read_surface(inner_file)

        # The test mne.make_bem_model applies: a point is inside a closed
        # surface if the solid angle it subtends is 4*pi. Scale invariant, so
        # it doesn't matter that these surfaces are in mm rather than meters.
        outer_surf = {"rr": outer_verts, "tris": outer_tris}

        def _outside(points):
            return _points_outside_surface(points, outer_surf)

        stray = _outside(verts)
        if not stray.any():
            continue

        # Neighbors of each vertex in the mesh
        neighbors = [[] for _ in range(len(verts))]
        for a, b, c in tris:
            neighbors[a] += [b, c]
            neighbors[b] += [a, c]
            neighbors[c] += [a, b]
        neighbors = [np.unique(n) for n in neighbors]

        original = verts.copy()
        n_stray = int(stray.sum())
        for _ in range(max_iter):
            (indices,) = np.nonzero(stray)
            if not len(indices):
                break
            for index in indices:
                verts[index] = verts[neighbors[index]].mean(axis=0)
            stray = _outside(verts)

        if stray.any():
            raise RuntimeError(
                f"{stray.sum()} vertices of {inner_file} are still outside "
                f"{outer_file} after {max_iter} passes. The segmentation is "
                f"likely to be wrong, check the surfaces."
            )

        moved = np.linalg.norm(verts - original, axis=1).max()
        print(
            f"Overwriting: {inner_file} "
            f"(repaired {n_stray} of {len(verts)} vertices, "
            f"moved by up to {moved:.2f} mm)"
        )
        mne.write_surface(inner_file, verts, tris, overwrite=True)


def forward_model(
    session: Session,
    model: str = "Single Layer",
    gridstep: int = 8,
    mindist: float = 4.0,
    exclude: float = 0.0,
    eeg: bool | None = None,
    meg: bool | None = None,
    verbose: bool = False,
) -> None:
    """Compute forward model.

    Parameters
    ----------
    session : Session
        Files of the session.
    model : string, optional
        Options are:

        - 'Single Layer' to use single layer (brain/cortex).
          Recommended for MEG.
        - 'Triple Layer' to three layers (scalp, inner skull, brain/cortex).
          Recommended for EEG.
    gridstep : int, optional
        Resolution of the dipole grid in mm. A dipole is placed at each voxel
        of the MNI152 brain mask with this resolution (transformed into the
        subject's MRI space), so the dipoles are at the same MNI coordinates
        for every subject and match the voxels of the parcellation files.
        The MNI grid is saved to :code:`session.mni_grid_file`.
    mindist : float
        Exclude points closer than this distance (mm) to the bounding surface.
    exclude : float, optional
        Exclude points closer than this distance (mm) from the center of mass of
        the bounding surface.
    eeg : bool, optional
        Whether to compute forward model for EEG sensors. By default, when
        the data has EEG channels and the model is 'Triple Layer' (EEG
        needs the scalp and skull surfaces), or when it has no MEG channels.
    meg : bool, optional
        Whether to compute forward model for MEG sensors. By default, when
        the data has MEG channels.
    """
    print()
    print("Calculating forward model")
    print("-------------------------")

    if model not in ["Single Layer", "Triple Layer"]:
        raise ValueError(f"{model} is an invalid model choice")

    check_up_to_date(session, "coregistration")
    os.makedirs(session.bem_dir, exist_ok=True)
    os.makedirs(session.coreg_dir, exist_ok=True)

    _write_bem_surfaces(session)
    grid_file = f"{session.coreg_dir}/tmp-mni-grid.nii.gz"
    _make_mni_grid(gridstep, grid_file)
    src = _setup_mni_grid_source_space(session, grid_file, exclude=exclude)

    # Save the BEM solution so we can compute the forward model for other
    # dipole locations later, see source_recon.virtual_electrodes
    bem = _make_bem_solution(session, model, verbose=verbose)
    mne.write_bem_solution(
        session.bem_solution_file, bem, overwrite=True, verbose=verbose
    )

    info, head_mri_t = _read_head_model(session)
    meg, eeg = _sensor_types(info, model, meg, eeg)
    fwd = _make_fwd_solution(
        info,
        head_mri_t,
        src=src,
        bem=bem,
        eeg=eeg,
        meg=meg,
        mindist=mindist,
        ignore_ref=True,
        verbose=verbose,
    )
    print(f"{fwd['nsource']} dipoles inside the inner skull")
    mne.write_forward_solution(session.fwd_model_file, fwd, overwrite=True)
    os.replace(grid_file, session.mni_grid_file)

    # Keep what the forward model was computed with next to it
    save_params(
        session.fwd_model_params_file,
        dict(
            model=model,
            gridstep=gridstep,
            mindist=mindist,
            exclude=exclude,
            eeg=eeg,
            meg=meg,
            n_sources=int(fwd["nsource"]),
            nonlinear_registration=os.path.exists(session.surfaces.mri2mni_warp_file),
            surfaces_dir=session.surfaces_dir,
        ),
    )

    print("Forward model complete.")


def _make_bem_solution(
    session: Session, model: str, verbose: bool = False
) -> mne.bem.ConductorModel:
    """Compute the BEM solution.

    Parameters
    ----------
    session : Session
        Files of the session.
    model : str
        'Single Layer' or 'Triple Layer'.
    verbose : bool, optional
        Should we print info to the screen?

    Returns
    -------
    bem : mne.bem.ConductorModel
        BEM solution.
    """
    if model == "Single Layer":
        conductivity = (0.3,)  # for single layer
    elif model == "Triple Layer":
        conductivity = (0.3, 0.006, 0.3)  # for three layers
    else:
        raise ValueError(f"{model} is an invalid model choice")

    # The BEM solution requires a BEM model which describes the geometry of the
    # head the conductivities of the different tissues.
    # See: https://mne.tools/stable/auto_tutorials/forward/30_forward.html#sphx-glr-auto-tutorials-forward-30-forward-py
    #
    # Note that the BEM does not involve any use of transforms between spaces.
    # The BEM only depends on the head geometry and conductivities.
    # It is therefore independent from the MEG data and the head position.
    #
    # This will get the surfaces from: subjects_dir/subject/bem/inner_skull.surf,
    # which is where _write_bem_surfaces will have put it.
    bem_model = mne.make_bem_model(
        subjects_dir=session.outdir,
        subject=session.head_model_id,
        ico=None,
        conductivity=conductivity,
        verbose=verbose,
    )
    return mne.make_bem_solution(bem_model, verbose=verbose)


def _write_bem_surfaces(session: Session) -> None:
    """Copy the BET surfaces to where MNE expects them.

    This copies the CoregFilenames.bet_*_surf_file files to
    `subjects_dir/subject/bem/*.surf` since this is where mne expects to find
    them when mne.make_bem_model is called.

    Parameters
    ----------
    session : Session
        Files of the session.
    """
    # Note that due to the unusual naming conventions used by BET and MNE:
    # - bet_inskull_*_file is actually the brain surface
    # - bet_outskull_*_file is actually the inner skull surface
    # - bet_outskin_*_file is the outer skin/scalp surface
    #
    # These correspond in mne to (in order):
    # - inner_skull
    # - outer_skull
    # - outer_skin
    #
    # This means that for single shell model, i.e. with conductivities set to
    # length one, the surface used by MNE will always be the inner_skull,
    # i.e. it actually corresponds to the brain/cortex surface!! Not sure that
    # is correct/optimal.
    #
    # Note that this is done in Fieldtrip too!, see the "Realistic single-shell
    # model, using brain surface from segmented mri" section at:
    # https://www.fieldtriptoolbox.org/example/make_leadfields_using_different_headmodels/#realistic-single-shell-model-using-brain-surface-from-segmented-mri
    #
    # However, others are clear that it should really be the actual inner
    # surface of the skull, see the "single-shell Boundary Element Model (BEM)"
    # bit at: https://imaging.mrc-cbu.cam.ac.uk/meg/SpmForwardModels

    # -------------------------------------------------------------------
    # Move the surfaces to where MNE expects to find them for the forward
    # modeling, see make_bem_model in mne/bem.py
    # -------------------------------------------------------------------

    # Note that the coreg surf files are in scaled MRI space
    verts, tris = mne.surface.read_surface(session.coreg.bet_inskull_surf_file)
    tris = tris.astype(int)
    mne.surface.write_surface(
        f"{session.bem_dir}/inner_skull.surf",
        verts,
        tris,
        file_format="freesurfer",
        overwrite=True,
    )
    print("Using bet_inskull_surf_file for single shell surface")

    verts, tris = mne.surface.read_surface(session.coreg.bet_outskull_surf_file)
    tris = tris.astype(int)
    mne.surface.write_surface(
        f"{session.bem_dir}/outer_skull.surf",
        verts,
        tris,
        file_format="freesurfer",
        overwrite=True,
    )

    verts, tris = mne.surface.read_surface(session.coreg.bet_outskin_surf_file)
    tris = tris.astype(int)
    mne.surface.write_surface(
        f"{session.bem_dir}/outer_skin.surf",
        verts,
        tris,
        file_format="freesurfer",
        overwrite=True,
    )


def _setup_mni_grid_source_space(
    session: Session, grid_file: str, exclude: float = 0.0
) -> mne.SourceSpaces:
    """Set up a source space with a dipole at each voxel of an MNI grid.

    The voxels of the grid are transformed into the subject's (scaled) MRI
    space, so every subject has a dipole at the same MNI coordinates. Dipoles
    outside the inner skull surface (or closer than mindist to it) are
    excluded when the forward model is computed.

    Parameters
    ----------
    session : Session
        Files of the session.
    grid_file : str
        MNI grid (mask) file, see :func:`_make_mni_grid`.
    exclude : float, optional
        Exclude points closer than this distance (mm) from the center of mass
        of the inner skull surface.

    Returns
    -------
    src : mne.SourceSpaces
        A single discrete source space in MRI space. The order of the dipoles
        is the order of the voxels returned by :code:`_mni_grid_coords`.
    """
    coords_mni = _mni_grid_coords(grid_file)
    print(f"MNI grid: {len(coords_mni)} voxels")
    src = _mni_source_space(session, coords_mni)
    if exclude > 0:
        # Exclude points close to the center of mass of the inner skull
        surf = mne.surface.read_surface(
            f"{session.bem_dir}/inner_skull.surf", return_dict=True
        )[-1]
        dist = np.linalg.norm(src[0]["rr"] * 1000 - surf["rr"].mean(axis=0), axis=1)
        src[0]["inuse"][dist < exclude] = 0
        src[0]["vertno"] = np.flatnonzero(src[0]["inuse"])
        src[0]["nuse"] = len(src[0]["vertno"])
    return src


def _mni_source_space(session: Session, coords_mni: np.ndarray) -> mne.SourceSpaces:
    """Discrete source space with a dipole at each MNI coordinate.

    Parameters
    ----------
    session : Session
        Files of the session.
    coords_mni : np.ndarray
        (n, 3) coordinates in MNI space in mm.

    Returns
    -------
    src : mne.SourceSpaces
        Source space in scaled MRI space (in meters), which is what
        _make_fwd_solution expects.
    """
    coords_mri = _mni_to_scaledmri(session, coords_mni)
    nn = np.tile([0.0, 0.0, 1.0], (len(coords_mri), 1))
    return mne.setup_volume_source_space(
        pos=dict(rr=coords_mri / 1000, nn=nn), verbose=False
    )


def _make_mni_grid(gridstep: int, grid_file: str) -> None:
    """Save the MNI152 brain mask at a resolution of gridstep.

    The masks in osl-files share the origin of the MNI152 template, so the
    voxels of the grid line up with those of the parcellation files. A
    resolution that osl-files does not have is made by resampling the 1 mm
    mask onto a grid with the same origin.

    Parameters
    ----------
    gridstep : int
        Resolution in mm.
    grid_file : str
        Output file.
    """
    try:
        shutil.copyfile(
            files.mask.file(f"MNI152_T1_{int(gridstep)}mm_brain.nii.gz"), grid_file
        )
    except FileNotFoundError:
        from nilearn import image

        img = nib.load(files.mask.file("MNI152_T1_1mm_brain.nii.gz"))
        affine = np.diag([-gridstep, gridstep, gridstep, 1.0])
        affine[:3, 3] = img.affine[:3, 3]
        shape = np.ceil(np.array(img.shape) / gridstep).astype(int)
        grid = image.resample_img(
            img, affine, shape, interpolation="nearest", force_resample=True
        )
        nib.save(image.binarize_img(grid, 0, copy_header=True), grid_file)


def _mni_grid_coords(grid_file: str) -> np.ndarray:
    """MNI coordinates of the voxels of an MNI grid (mask) file.

    Parameters
    ----------
    grid_file : str
        Path to the mask file.

    Returns
    -------
    coords : np.ndarray
        (n_voxels, 3) coordinates in mm of the non-zero voxels.
    """
    img = nib.load(grid_file)
    ijk = np.array(np.where(np.asanyarray(img.dataobj) != 0)).T
    return nib.affines.apply_affine(img.header.get_sform(), ijk)


def _nonlinear_registration(surfaces: SurfaceFilenames) -> None:
    """Nonlinearly register the MRI to MNI space with FNIRT.

    The warp (coefficient file) is saved to surfaces.mri2mni_warp_file and the MRI
    in MNI space to surfaces.mri_mni_nonlinear_file (for checking the
    registration).

    Parameters
    ----------
    surfaces : SurfaceFilenames
        Surface extraction file paths.
    """
    print("Running FNIRT...")

    # FLIRT affine from MRI to MNI to initialize FNIRT with
    mri2mni_flirt_xform = np.linalg.inv(np.loadtxt(surfaces.mni2mri_flirt_xform_file))

    # Command: fnirt --in=<mri_file> --aff=<mri2mni_flirt_xform> \
    #          --ref=<MNI152_T1_2mm> --config=T1_2_MNI152_2mm \
    #          --cout=<mri2mni_warp_file> --iout=<mri_mni_nonlinear_file>
    fsl_wrappers.fnirt(
        surfaces.mri_file,
        aff=mri2mni_flirt_xform,
        ref=surfaces.std_head_2mm_file,
        config="T1_2_MNI152_2mm",
        cout=surfaces.mri2mni_warp_file,
        iout=surfaces.mri_mni_nonlinear_file,
    )


def _copy_nonlinear_registration(
    surfaces: SurfaceFilenames, scaled_surfaces: SurfaceFilenames
) -> None:
    """Copy the nonlinear registration to the directory of a scaled MRI.

    The warp is defined in the space of the unscaled MRI, so an empty image
    with its grid and sform is always saved, which also marks the surfaces as
    scaled. If there is no nonlinear registration, a previous one is removed.

    Parameters
    ----------
    surfaces : SurfaceFilenames
        Surface extraction file paths. These can be of a scaled MRI.
    scaled_surfaces : SurfaceFilenames
        File paths for the scaled MRI and surfaces.
    """
    unscaled_file = surfaces.mri_unscaled_file
    if not os.path.exists(unscaled_file):
        unscaled_file = surfaces.mri_file
    img = nib.load(unscaled_file)
    header = img.header.copy()
    header.set_data_dtype(np.uint8)
    empty_img = nib.Nifti1Image(np.zeros(img.shape, np.uint8), img.affine, header)
    nib.save(empty_img, scaled_surfaces.mri_unscaled_file)

    warp_file = surfaces.mri2mni_warp_file
    scaled_warp_file = scaled_surfaces.mri2mni_warp_file
    if not os.path.exists(warp_file):
        if os.path.exists(scaled_warp_file):
            os.remove(scaled_warp_file)
    elif Path(warp_file).resolve() != Path(scaled_warp_file).resolve():
        shutil.copyfile(warp_file, scaled_warp_file)


# Below this overlap of the registered brain with the MNI brain mask, the
# registration is reported as poor
MNI_REGISTRATION_MIN_DICE = 0.85


def _mni_registration_quality(
    surfaces: SurfaceFilenames, registered_file: str, bet_kwargs: dict
) -> dict[str, float]:
    """How well an MRI registered to MNI space matches the MNI152 template.

    Parameters
    ----------
    surfaces : SurfaceFilenames
        Surface extraction file paths.
    registered_file : str
        MRI registered to MNI space, on the 2 mm MNI grid.
    bet_kwargs : dict
        Keyword arguments for BET, as used to extract the surfaces.

    Returns
    -------
    quality : dict
        'dice': overlap of the skull-stripped registered MRI with the MNI152
        brain mask. 'mutual_information': mutual information (in nats) of
        the registered MRI with the MNI152 template within the template
        brain, which increases as the anatomy lines up (unlike a
        correlation, it is not thrown by a bias field).
    """
    # Command: bet <registered_file> <flirt_registered_bet_file> -m
    flirt_registered_bet_file = f"{surfaces.root}/flirt_registered_bet"
    fsl_wrappers.bet(registered_file, flirt_registered_bet_file, m=True, **bet_kwargs)

    def load(file, dtype=float):
        return np.asanyarray(nib.load(file).dataobj, dtype=dtype)

    mask = load(surfaces.std_brain_mask_2mm_file, bool)
    brain = load(f"{flirt_registered_bet_file}_mask.nii.gz", bool)
    dice = 2 * np.sum(brain & mask) / (np.sum(brain) + np.sum(mask))

    # Intensities are scaled to [0, 1] so the histogram bins are the same
    # for every image compared
    def scaled(file):
        x = load(file)[mask]
        return np.clip(x / np.percentile(x, 99.9), 0, 1)

    counts, _, _ = np.histogram2d(
        scaled(registered_file),
        scaled(surfaces.std_head_2mm_file),
        bins=64,
        range=[[0, 1], [0, 1]],
    )
    p = counts / counts.sum()
    independent = p.sum(axis=1, keepdims=True) @ p.sum(axis=0, keepdims=True)
    nonzero = p > 0
    mutual_information = np.sum(p[nonzero] * np.log(p[nonzero] / independent[nonzero]))

    return {"dice": float(dice), "mutual_information": float(mutual_information)}


def _report_mni_registration(
    surfaces: SurfaceFilenames,
    quality: dict[str, dict[str, float]],
    used: str,
) -> None:
    """Save, print and plot the quality of the registration to MNI space.

    Parameters
    ----------
    surfaces : SurfaceFilenames
        Surface extraction file paths.
    quality : dict
        Quality of the 'affine' and (if done) 'nonlinear' registration, from
        _mni_registration_quality.
    used : str
        The registration that will be used, 'affine' or 'nonlinear'.
    """
    save_params(surfaces.mni_registration_quality_file, {"used": used, **quality})

    affine = quality["affine"]
    nonlinear = quality.get("nonlinear")

    print("MNI registration:")
    for name, q in quality.items():
        print(
            f"  {name}: brain overlap (Dice) = {q['dice']:.3f}, mutual "
            f"information with template = {q['mutual_information']:.3f}"
        )
    if quality[used]["dice"] < MNI_REGISTRATION_MIN_DICE:
        print(
            "WARNING: the registration to MNI space looks poor (brain overlap "
            f"{quality[used]['dice']:.2f}). Check "
            f"{surfaces.mni_registration_plot_file}. A cropped field of view, a "
            "large field of view including the neck (crop_fov), a strong bias "
            "field, a wrong sform or poor skull stripping (bet_fval) can all "
            "cause this."
        )
    if nonlinear and used == "affine":
        print(
            "WARNING: the nonlinear (FNIRT) registration to MNI space is not "
            "better than the affine (FLIRT) one, so the affine registration "
            "is used."
        )

    def summary(q):
        return f"overlap {q['dice']:.2f}, MI {q['mutual_information']:.2f}"

    # The registration that is used comes first
    title = f"FLIRT: {summary(affine)}"
    if used == "nonlinear":
        title = f"FNIRT: {summary(nonlinear)} ({title})"
    elif nonlinear:
        title = f"{title} (FNIRT: {summary(nonlinear)})"
    registered_file = (
        surfaces.mri_mni_nonlinear_file
        if used == "nonlinear"
        else surfaces.mri_mni_affine_file
    )
    _plot_mni_registration(
        registered_file,
        surfaces.std_head_2mm_file,
        surfaces.mni_registration_plot_file,
        title,
    )
    print("You can check the registration with:")
    print(f"fsleyes {surfaces.std_head_2mm_file} {registered_file}")


def _plot_mni_registration(
    registered_file: str, mni_file: str, output_file: str, title: str
) -> None:
    """Plot the edges of the MNI template on the MRI registered to MNI space.

    Parameters
    ----------
    registered_file : str
        MRI registered to MNI space.
    mni_file : str
        MNI template the MRI was registered to.
    output_file : str
        Output filename.
    title : str
        Title for the plot.
    """
    from nilearn import plotting

    data = np.asanyarray(nib.load(registered_file).dataobj)
    vmax = np.percentile(data[data > 0], 99)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        display = plotting.plot_anat(
            registered_file,
            display_mode="ortho",
            cut_coords=(0, -18, 18),
            title=title,
            draw_cross=False,
            dim=0,
            vmin=0,
            vmax=vmax,
            colorbar=False,
        )
        display.add_edges(mni_file, color="r")
    print(f"Saving {output_file}")
    display.savefig(output_file)
    display.close()


def _mni_to_mri(surfaces: SurfaceFilenames, coords_mni: np.ndarray) -> np.ndarray:
    """Transform points from MNI space to the space of surfaces.mri_file.

    Uses the nonlinear registration (FNIRT warp) if extract_surfaces was
    called with nonlinear_registration=True, otherwise the FLIRT affine
    registration. If the MRI was scaled with scale_surfaces_to_headshape, the
    scaling is applied after the warp.

    Parameters
    ----------
    surfaces : SurfaceFilenames
        Surface extraction file paths.
    coords_mni : np.ndarray
        (n, 3) coordinates in MNI space in mm.

    Returns
    -------
    coords_mri : np.ndarray
        (n, 3) coordinates in MRI space in mm.
    """
    if not os.path.exists(surfaces.mri2mni_warp_file):
        mni_mri_t = read_trans(surfaces.mni_mri_t_file)["trans"]
        return _xform_points(mni_mri_t, coords_mni.T).T

    # The warp is defined in the space of the MRI before any scaling
    is_scaled = os.path.exists(surfaces.mri_unscaled_file)
    img_file = surfaces.mri_unscaled_file if is_scaled else surfaces.mri_file

    # std2imgcoord stops reading at a coordinate that repeats the one before
    # it, so each coordinate is passed once
    lines = [" ".join(f"{c:.6f}" for c in xyz) for xyz in coords_mni]
    unique_lines, inverse = np.unique(lines, return_inverse=True)

    # Command: std2imgcoord -img <mri_file> -std <MNI152_T1_2mm> \
    #          -warp <mri2mni_warp_file> -mm -
    result = subprocess.run(
        [
            f"{surfaces.fsl_dir}/bin/std2imgcoord",
            *["-img", img_file, "-std", surfaces.std_head_2mm_file],
            *["-warp", surfaces.mri2mni_warp_file, "-mm", "-"],
        ],
        input="\n".join(unique_lines),
        capture_output=True,
        text=True,
    )
    coords_mri = np.array(
        [line.split() for line in result.stdout.strip().splitlines()], dtype=float
    )
    if result.returncode != 0 or coords_mri.shape != (len(unique_lines), 3):
        raise RuntimeError(f"std2imgcoord failed:\n{result.stderr}")
    coords_mri = coords_mri[inverse]

    if is_scaled:
        # The scaled and unscaled MRI have the same voxel grid
        unscaled_sform = _get_sform(surfaces.mri_unscaled_file)["trans"]
        scaled_sform = _get_sform(surfaces.mri_file)["trans"]
        scaling_xform = scaled_sform @ np.linalg.inv(unscaled_sform)
        coords_mri = _xform_points(scaling_xform, coords_mri.T).T
    return coords_mri


def _mni_to_scaledmri(session: Session, coords_mni: np.ndarray) -> np.ndarray:
    """Transform points from MNI space to scaled MRI space.

    Parameters
    ----------
    session : Session
        Files of the session.
    coords_mni : np.ndarray
        (n, 3) coordinates in MNI space in mm.

    Returns
    -------
    coords_mri : np.ndarray
        (n, 3) coordinates in scaled MRI space in mm.
    """
    # MNI -> (unscaled) MRI -> head -> scaled MRI
    coords_mri = _mni_to_mri(session.surfaces, coords_mni)
    head_mri_t = read_trans(session.coreg.head_mri_t_file)["trans"]
    head_scaledmri_t = read_trans(session.coreg.head_scaledmri_t_file)["trans"]
    xform = head_scaledmri_t @ np.linalg.inv(head_mri_t)
    return _xform_points(xform, coords_mri.T).T


def _sensor_types(
    info: mne.Info, model: str, meg: bool | None = None, eeg: bool | None = None
) -> tuple[bool, bool]:
    """The sensor types the forward model is for: those given, else those the
    data has. EEG needs the three-layer model, so with MEG channels and a
    single layer the EEG channels are left out."""
    types = set(info.get_channel_types())
    if meg is None:
        meg = bool(types & {"mag", "grad"})
    if eeg is None:
        eeg = "eeg" in types and (model == "Triple Layer" or not meg)
    if not (meg or eeg):
        raise ValueError(
            f"The data has no MEG or EEG channels to compute a forward model for "
            f"(channel types: {sorted(types)})."
        )
    return meg, eeg


def _read_head_model(session: Session) -> tuple[mne.Info, Transform]:
    """Read the sensor info and head-to-MRI transform of the coregistration.

    Parameters
    ----------
    session : Session
        Files of the session.

    Returns
    -------
    info : mne.Info
        Sensor info saved by the coregistration.
    head_mri_t : mne.transforms.Transform
        Transform from head to (scaled) MRI coordinates, in meters.
    """
    info = mne.io.read_info(session.coreg.info_fif_file)
    head_mri_t = read_trans(session.coreg.head_scaledmri_t_file)
    # RHINO does everything in mm, so need to convert it to meters which is
    # what MNE expects. To change units on an xform, just need to change the
    # translation part and leave the rotation alone
    head_mri_t["trans"][0:3, -1] = head_mri_t["trans"][0:3, -1] / 1000
    return info, head_mri_t


def _make_fwd_solution(
    info: mne.Info,
    head_mri_t: Transform,
    src: mne.SourceSpaces,
    bem: mne.bem.ConductorModel | str,
    meg: bool = True,
    eeg: bool = True,
    mindist: float = 0.0,
    ignore_ref: bool = False,
    verbose: bool | None = None,
) -> mne.Forward:
    """Calculate a forward solution.

    This is a wrapper for mne.make_forward_solution.

    Parameters
    ----------
    info : mne.Info
        Sensor info.
    head_mri_t : mne.transforms.Transform
        Transform from head to MRI coordinates, in meters (see
        :func:`_read_head_model`).
    src : instance of SourceSpaces
        Volumetric source space in MRI coordinates.
    bem : instance of ConductorModel | str
        BEM solution, or the path to one.
    meg : bool, optional
        Include MEG computations?
    eeg : bool, optional
        Include EEG computations?
    mindist : float, optional
        Minimum distance of sources from inner skull surface (in mm).
    ignore_ref : bool, optional
        If True, do not include reference channels in compensation.
        This option should be True for KIT files, since forward computation
        with reference channels is not currently supported.
    verbose : bool, optional
        Should we print info to the screen?

    Returns
    -------
    fwd : instance of Forward
        The forward solution.

    Notes
    -----
    Forward modeling is done in head space.

    The coords of points to reconstruct to can be found in the output here:

    >>> fwd['src'][0]['rr'][fwd['src'][0]['vertno']]

    where they are in head space in meters.

    The same coords of points to reconstruct to can be found in the input here:

    >>> src[0]['rr'][src[0]['vertno']]

    where they are in native MRI space in meters.
    """
    # src should be in MRI space. Let's just check that is the case
    if src[0]["coord_frame"] != FIFF.FIFFV_COORD_MRI:
        raise RuntimeError("src is not in MRI coordinates")

    # Get bem solution
    if isinstance(bem, str):
        bem = mne.read_bem_solution(bem)
    else:
        if not isinstance(bem, mne.bem.ConductorModel):
            raise TypeError("bem must be a string or ConductorModel")
        bem = bem.copy()

    for i in range(len(bem["surfs"])):
        bem["surfs"][i]["tris"] = bem["surfs"][i]["tris"].astype(int)

    # The forward model is done in head space
    fwd = mne.make_forward_solution(
        info,
        trans=head_mri_t,
        src=src,
        bem=bem,
        eeg=eeg,
        meg=meg,
        mindist=mindist,
        ignore_ref=ignore_ref,
        verbose=verbose,
    )

    # fwd should be in Head space. Let's just check that is the case:
    if fwd["src"][0]["coord_frame"] != FIFF.FIFFV_COORD_HEAD:
        raise RuntimeError("fwd['src'][0] is not in HEAD coordinates")

    return fwd


def _get_orient(nii_file: str) -> str:
    """Get orientation of nii file (same as ``fslorient -getorient``)."""
    header = nib.load(nii_file).header
    sform_set = header["sform_code"] != 0
    qform_set = header["qform_code"] != 0
    det_s = np.linalg.det(header.get_sform()[:3, :3])
    det_q = np.linalg.det(header.get_qform()[:3, :3])
    if sform_set and qform_set and det_s * det_q < 0:
        return "NEUROLOGICAL"
    det = det_s if sform_set else det_q if qform_set else -1
    return "RADIOLOGICAL" if det < 0 else "NEUROLOGICAL"


def _copy_with_sform(in_file: str, out_file: str, sform: np.ndarray) -> None:
    """Save a copy of a nii file with a new sform (same as ``fslorient -setsform``)."""
    img = nib.load(in_file)
    if img.dataobj.slope != 1 or img.dataobj.inter != 0:
        # Save scaled data as float32 with the scaling applied
        img = nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine, img.header)
        img.set_data_dtype(np.float32)
    img.set_sform(sform, code=int(img.header["sform_code"]))
    nib.save(img, out_file)


def _get_sform(nii_file: str) -> Transform:
    """Get sform of nii file."""
    sformcode = int(nib.load(nii_file).header["sform_code"])
    if sformcode == 1 or sformcode == 4:
        sform = nib.load(nii_file).header.get_sform()
    else:
        raise ValueError(
            f"sformcode for {nii_file} is {sformcode}, needs to be 1 or 4.\n\n"
            "The sform code indicates how the sform matrix should be "
            "interpreted:\n"
            "  1 = Scanner Anat (native scanner coordinates)\n"
            "  4 = MNI (MNI-152 standard space)\n\n"
            "How to fix this:\n\n"
            "1. Align the structural to the MNI template, which replaces the "
            "header\n"
            "   with a well defined one (sform code 4). This is the usual fix "
            "for a\n"
            "   defaced structural:\n"
            "     rhino.align_smri_to_mni(mri_file, output_file)\n\n"
            "2. If the qform is valid (check with "
            f"'fslorient -getqformcode {nii_file}'),\n"
            "   copy it to the sform:\n"
            f"     fslorient -copyqform2sform {nii_file}\n\n"
            "3. If the sform matrix is correct but only the code is wrong "
            "(check with\n"
            f"   'fslorient -getsform {nii_file}'), set the code directly:\n"
            f"     fslorient -setsformcode 1 {nii_file}\n\n"
            "4. If the orientation is non-standard, reorient to standard "
            "axes:\n"
            f"     fslreorient2std {nii_file} {nii_file}\n\n"
            "5. If both sform and qform are invalid, re-convert the "
            "original DICOMs\n"
            "   with dcm2niix, which correctly populates both.\n\n"
        )
    sform = mne.Transform("mri_voxel", "mri", sform)
    return sform


def _get_flirt_xform_between_axes(from_nii: str, target_nii: str) -> np.ndarray:
    """
    Computes flirt xform that moves from_nii to have voxel indices on the same
    axis as the voxel indices for target_nii.

    Note that this is NOT the same as registration, i.e. the images are not aligned.
    In fact the actual coordinates (in mm) are unchanged.

    It is instead about putting from_nii onto the same axes so that the voxel INDICES
    are comparable. This is achieved by using a transform that sets the sform of
    from_nii to be the same as target_nii without changing the actual coordinates
    (in mm).

    A flirt xform acts on flirtcoords (in mm) rather than on voxel indices or
    on the actual coordinates (see _get_flirtcoords2native_xform), so the
    transform needed to do this is:

      from2targetaxes = inv(targetflirtcoords2target) * fromflirtcoords2from

    where
    - fromflirtcoords2from converts from the flirtcoords of from_nii to its
      actual coordinates
    - targetflirtcoords2target is the same for target_nii

    Both images must be RADIOLOGICAL.
    """
    target2targetflirtcoords = np.linalg.inv(_get_flirtcoords2native_xform(target_nii))
    fromflirtcoords2from = _get_flirtcoords2native_xform(from_nii)
    return target2targetflirtcoords @ fromflirtcoords2from


def _center_head_in_fov(
    from_nii: str, target_nii: str, flirt_xform: np.ndarray
) -> np.ndarray:
    """
    Translates a flirt xform so that the head in from_nii lands inside the FOV
    of target_nii.

    The head is centered left-right and front-back and its top is put just below
    the top of the FOV, which is where the head is in the MNI template.

    flirt_xform must put from_nii on the same axes as target_nii, with the last
    axis running from the bottom to the top of the head (see
    _get_flirt_xform_between_axes), and both images must be RADIOLOGICAL.
    """
    step = 4  # mm resolution is plenty for finding the head
    img = nib.load(from_nii)
    data = np.asarray(img.dataobj)[::step, ::step, ::step]

    # Voxels in the head, with the intensity threshold BET uses
    lower, upper = np.percentile(data, [2, 98])
    voxels = np.argwhere(data > lower + 0.1 * (upper - lower)) * step

    # Where they land in target_nii, in flirt coords (mm)
    coords = voxels * np.array(img.header.get_zooms()[:3])
    coords = coords @ flirt_xform[:3, :3].T + flirt_xform[:3, 3]

    target = nib.load(target_nii)
    fov = (np.array(target.shape[:3]) - 1) * target.header.get_zooms()[:3]

    # The top of the head, robust to noise above it, and the head without the
    # neck and shoulders
    top = np.percentile(coords[:, 2], 99)
    head = coords[coords[:, 2] > top - 120]

    centered_xform = flirt_xform.copy()
    centered_xform[:2, 3] += fov[:2] / 2 - head[:, :2].mean(axis=0)
    centered_xform[2, 3] += fov[2] - 15 - top
    return centered_xform


def _get_mne_xform_from_flirt_xform(
    flirt_xform: np.ndarray, nii_mesh_file_in: str, nii_mesh_file_out: str
) -> np.ndarray:
    """
    Returns a mm coordinates to mm coordinates MNE xform that corresponds to
    the passed in flirt xform.

    Note that we need to do this as flirt xforms include an extra xform based
    on the voxel dimensions (see get_flirtcoords2native_xform).
    """
    flirtcoords2native_xform_in = _get_flirtcoords2native_xform(nii_mesh_file_in)
    flirtcoords2native_xform_out = _get_flirtcoords2native_xform(nii_mesh_file_out)
    return (
        flirtcoords2native_xform_out
        @ flirt_xform
        @ np.linalg.inv(flirtcoords2native_xform_in)
    )


def _get_flirtcoords2native_xform(nii_mesh_file: str) -> np.ndarray:
    """
    Returns xform_flirtcoords2native transform that transforms from flirtcoords
    space in mm into native space in mm, where the passed in nii_mesh_file specifies
    the native space

    Note that for some reason flirt outputs transforms of the form:
    flirt_mni2mri = mri2flirtcoords x mni2mri x flirtcoords2mni

    and bet_surf outputs the .vtk file vertex values in the same flirtcoords mm
    coordinate system.

    See the bet_surf manual:
    https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/BET/UserGuide#betsurf

    If the image has radiological ordering (see fslorient) then the mm coordinates
    are the voxel coordinates scaled by the mm voxel sizes.

    i.e. (x_mm = x_dim * x) where x_mm are the flirtcoords coords in mm, x is the
    voxel coordinate and x_dim is the voxel size in mm.
    """
    mri_orient = _get_orient(nii_mesh_file)
    if mri_orient != "RADIOLOGICAL":
        raise ValueError(
            "Orientation of file must be RADIOLOGICAL, please check output of: "
            f"fslorient -getorient {nii_mesh_file}"
        )
    xform_nativevox2native = _get_sform(nii_mesh_file)["trans"]
    dims = np.append(nib.load(nii_mesh_file).header.get_zooms(), 1)
    xform_flirtcoords2nativevox = np.diag(1.0 / dims)
    return xform_nativevox2native @ xform_flirtcoords2nativevox


def _transform_vtk_mesh(
    vtk_mesh_file_in: str,
    nii_mesh_file_in: str,
    out_vtk_file: str,
    nii_mesh_file_out: str,
    xform_file: str | np.ndarray,
) -> None:
    """
    Outputs mesh to out_vtk_file, which is the result of applying the
    transform xform to vtk_mesh_file_in

    nii_mesh_file_in needs to be the corresponding niftii file from bet
    that corresponds to the same mesh as in vtk_mesh_file_in

    nii_mesh_file_out needs to be the corresponding niftii file from bet
    that corresponds to the same mesh as in out_vtk_file
    """
    rrs_in, tris_in = _get_vtk_mesh_native(vtk_mesh_file_in, nii_mesh_file_in)
    xform_flirtcoords2native_out = _get_flirtcoords2native_xform(nii_mesh_file_out)
    if isinstance(xform_file, str):
        xform = read_trans(xform_file)["trans"]
    else:
        xform = xform_file
    overall_xform = np.linalg.inv(xform_flirtcoords2native_out) @ xform
    rrs_out = _xform_points(overall_xform, rrs_in.T).T
    data = pd.read_csv(vtk_mesh_file_in, sep=r"\s+")
    num_rrs = int(data.iloc[3, 1])
    for col_idx in range(3):
        col = data.columns[col_idx]
        data[col] = data[col].astype(object)
        data.iloc[4 : num_rrs + 4, col_idx] = rrs_out[:, col_idx]
    data.to_csv(out_vtk_file, sep=" ", index=False)


def _get_vtk_mesh_native(
    vtk_mesh_file: str, nii_mesh_file: str
) -> tuple[np.ndarray, np.ndarray]:
    data = pd.read_csv(vtk_mesh_file, sep=r"\s+")
    num_rrs = int(data.iloc[3, 1])
    rrs_flirtcoords = data.iloc[4 : num_rrs + 4, 0:3].to_numpy().astype(np.float64)
    xform_flirtcoords2nii = _get_flirtcoords2native_xform(nii_mesh_file)
    rrs_nii = _xform_points(xform_flirtcoords2nii, rrs_flirtcoords.T).T
    num_tris = int(data.iloc[num_rrs + 4, 1])
    tris_nii = (
        data.iloc[num_rrs + 5 : num_rrs + 5 + num_tris, 1:4].to_numpy().astype(int)
    )
    return rrs_nii, tris_nii


def _xform_points(xform: np.ndarray, pnts: np.ndarray) -> np.ndarray:
    """Applies homogeneous linear transformation to an array of 3D coordinates.

    Parameters
    ----------
    xform : numpy.ndarray
        4x4 matrix containing the affine transform.
    pnts : numpy.ndarray
        points to transform, should be 3 x num_points.

    Returns
    -------
    newpnts : numpy.ndarray
        pnts following the xform, will be 3 x num_points.
    """
    if len(pnts.shape) == 1:
        pnts = np.reshape(pnts, [-1, 1])
    num_rows, num_cols = pnts.shape
    if num_rows != 3:
        raise Exception(f"pnts is not 3xN, it is {num_rows}x{num_cols}")
    pnts = np.concatenate((pnts, np.ones([1, pnts.shape[1]])), axis=0)
    newpnts = xform @ pnts
    return newpnts[:3]


def _ctf_head_trans(nasion: np.ndarray, lpa: np.ndarray, rpa: np.ndarray) -> np.ndarray:
    """Transform to the CTF head frame defined by the fiducials.

    The origin is midway between the LPA and RPA, x points to the nasion, y
    points to the LPA (orthogonal to x) and z points up.

    Parameters
    ----------
    nasion : np.ndarray
        Nasion.
    lpa : np.ndarray
        LPA.
    rpa : np.ndarray
        RPA.

    Returns
    -------
    trans : np.ndarray
        (4, 4) affine transform.
    """
    origin = (lpa + rpa) / 2
    x = nasion - origin
    x /= np.linalg.norm(x)
    y = lpa - origin
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    trans = np.eye(4)
    trans[:3, :3] = [x, y, z]
    trans[:3, 3] = -trans[:3, :3] @ origin
    return trans


def _rigid_transform_3D(
    B: np.ndarray, A: np.ndarray, compute_scaling: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate affine transform from points in A to point in B.

    Parameters
    ----------
    A : numpy.ndarray
        3 x num_points. Set of points to register from.
    B : numpy.ndarray
        3 x num_points. Set of points to register to.

    compute_scaling : bool
        Do we compute a scaling on top of rotation and translation?

    Returns
    -------
    xform : numpy.ndarray
        Calculated affine transform (rotation and translation), to be applied
        after scaling_xform: B is approximated by xform @ scaling_xform @ A.
    scaling_xform : numpy.ndarray
        Calculated scaling transform (a diagonal 4x4 matrix),
        does not include rotation or translation.

    see http://nghiaho.com/?page_id=671
    """
    assert A.shape == B.shape
    num_rows, num_cols = A.shape
    if num_rows != 3:
        raise Exception(f"matrix A is not 3xN, it is {num_rows}x{num_cols}")
    num_rows, num_cols = B.shape
    if num_rows != 3:
        raise Exception(f"matrix B is not 3xN, it is {num_rows}x{num_cols}")
    centroid_A = np.mean(A, axis=1)
    centroid_B = np.mean(B, axis=1)
    centroid_A = centroid_A.reshape(-1, 1)
    centroid_B = centroid_B.reshape(-1, 1)
    Am = A - centroid_A
    Bm = B - centroid_B
    H = Am @ np.transpose(Bm)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T
    scaling_xform = np.eye(4)
    if compute_scaling:
        RAm = R @ Am
        U2, S2, V2t = np.linalg.svd(Bm @ np.linalg.pinv(RAm))
        S2 = np.identity(3) * np.mean(S2[S2 > 1e-9])
        scaling_xform[0:3, 0:3] = S2
    # The scaling is applied first (about the origin), then the rotation and
    # translation, so the translation must map the scaled centroid of A onto
    # the centroid of B
    t = centroid_B - R @ scaling_xform[0:3, 0:3] @ centroid_A
    xform = np.eye(4)
    xform[0:3, 0:3] = R
    xform[0:3, -1] = np.reshape(t, (1, -1))
    return xform, scaling_xform


def _niimask2indexpointcloud(nii_fname: str, volindex: int | None = None) -> np.ndarray:
    """Takes in a nii.gz mask file name (which equals zero for background
    and != zero for the mask) and returns the mask as a 3 x npoints point cloud.

    Parameters
    ----------
    nii_fname : string
        A nii.gz mask file name (with zero for background, and !=0 for the mask).
    volindex : int
        Volume index, used if nii_mask is a 4D file.

    Returns
    -------
    pc : numpy.ndarray
        3 x npoints point cloud as voxel indices.
    """
    vol = nib.load(nii_fname).get_fdata()
    if len(vol.shape) == 4 and volindex is not None:
        vol = vol[:, :, :, volindex]
    if not len(vol.shape) == 3:
        raise ValueError(
            "nii_mask must be a 3D volume, or nii_mask must be a 4D volume "
            "with volindex specifying a volume index"
        )
    return np.asarray(np.where(vol != 0))


def _rhino_icp(
    mri_headshape_head: np.ndarray,
    polhemus_headshape_head: np.ndarray,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Runs Iterative Closest Point (ICP) with multiple initializations.

    Parameters
    ----------
    smri_headshape_polhemus : numpy.ndarray
        [3 x N] locations of the headshape points from MRI in HEAD space
    polhemus_headshape_polhemus : numpy.ndarray
        [3 x N] locations of the headshape points from polhemus in HEAD space.
    n_init : int
        Number of random initializations to perform.

    Returns
    -------
    xform : numpy.ndarray
        [4 x 4] rigid transformation matrix mapping data2 to data.

    Notes
    -----
    Based on Matlab version from Adam Baker 2014.
    """
    data1 = mri_headshape_head
    data2 = polhemus_headshape_head
    err_old = np.inf
    err = np.zeros(n_init)
    Mr = np.eye(4)
    incremental = False
    if incremental:
        Mr_total = np.eye(4)
    data2r = data2
    for init in range(n_init):
        Mi, distances, i = _icp(data2r.T, data1.T)
        e = np.sqrt(np.mean(np.square(distances)))
        err[init] = e
        if err[init] < err_old:
            print(f"ICP found better xform, error={e}")
            err_old = e
            if incremental:
                Mr_total = Mr @ Mr_total
                xform = Mi @ Mr_total
            else:
                xform = Mi @ Mr
        a = (np.random.uniform() - 0.5) * np.pi / 6
        b = (np.random.uniform() - 0.5) * np.pi / 6
        c = (np.random.uniform() - 0.5) * np.pi / 6
        Rx = np.array(
            [(1, 0, 0), (0, np.cos(a), -np.sin(a)), (0, np.sin(a), np.cos(a))]
        )
        Ry = np.array(
            [(np.cos(b), 0, np.sin(b)), (0, 1, 0), (-np.sin(b), 0, np.cos(b))]
        )
        Rz = np.array(
            [(np.cos(c), -np.sin(c), 0), (np.sin(c), np.cos(c), 0), (0, 0, 1)]
        )
        T = 10 * np.array(
            [
                np.random.uniform() - 0.5,
                np.random.uniform() - 0.5,
                np.random.uniform() - 0.5,
            ]
        )
        Mr = np.eye(4)
        Mr[0:3, 0:3] = Rx @ Ry @ Rz
        Mr[0:3, -1] = np.reshape(T, (1, -1))
        if incremental:
            data2r = Mr @ Mr_total @ np.vstack((data2, np.ones((1, data2.shape[1]))))
        else:
            data2r = Mr @ np.vstack((data2, np.ones((1, data2.shape[1]))))
        data2r = data2r[0:3, :]
    return xform, err, err_old


def _icp(
    A: np.ndarray,
    B: np.ndarray,
    init_pose: np.ndarray | None = None,
    max_iterations: int = 50,
    tolerance: float = 0.0001,
) -> tuple[np.ndarray, np.ndarray, int]:
    """The Iterative Closest Point method:
    finds best-fit transform that maps points A on to points B.

    Parameters
    ----------
    A : numpy.ndarray
        Nxm numpy array of source mD points.
    B : numpy.ndarray
        Nxm numpy array of destination mD point.
    init_pose : numpy.ndarray
        (m+1)x(m+1) homogeneous transformation.
    max_iterations : int
        Exit algorithm after max_iterations.
    tolerance : float
        Convergence criteria.

    Returns
    -------
    T : numpy.ndarray
        (4 x 4) Final homogeneous transformation that maps A on to B.
    distances : numpy.ndarray
        Euclidean distances (errors) of the nearest neighbor.
    i : float
        Number of iterations to converge.

    Notes
    -----
    From: https://github.com/ClayFlannigan/icp/blob/master/icp.py
    """
    m = A.shape[1]
    src = np.ones((m + 1, A.shape[0]))
    dst = np.ones((m + 1, B.shape[0]))
    src[:m, :] = np.copy(A.T)
    dst[:m, :] = np.copy(B.T)
    if init_pose is not None:
        src = np.dot(init_pose, src)
    prev_error = 0
    kdtree = KDTree(dst[:m, :].T)
    for i in range(max_iterations):
        distances, indices = kdtree.query(src[:m, :].T)
        T = _best_fit_transform(src[:m, :].T, dst[:m, indices].T)
        src = np.dot(T, src)
        mean_error = np.sqrt(np.mean(np.square(distances)))
        if np.abs(prev_error - mean_error) < tolerance:
            break
        prev_error = mean_error
    T = _best_fit_transform(A, src[:m, :].T)
    return T, distances, i


def _best_fit_transform(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Calculates the least-squares best-fit transform that maps corresponding
    points A to B in m spatial dimensions.

    Parameters
    ----------
    A : numpy.ndarray
        Nxm numpy array of corresponding points.
    B : numpy.ndarray
        Nxm numpy array of corresponding points.

    Returns
    -------
    T : numpy.ndarray
        (m+1)x(m+1) homogeneous transformation matrix that maps A on to B.
    """
    assert A.shape == B.shape
    m = A.shape[1]
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)
    AA = A - centroid_A
    BB = B - centroid_B
    H = np.dot(AA.T, BB)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    if np.linalg.det(R) < 0:
        Vt[m - 1, :] *= -1
        R = np.dot(Vt.T, U.T)
    t = centroid_B.T - np.dot(R, centroid_A.T)
    T = np.identity(m + 1)
    T[:m, :m] = R
    T[:m, m] = t
    return T


def _create_freesurfer_meshes_from_bet_surfaces(
    session: Session, xform_mri_voxel2mri: np.ndarray
) -> None:
    """
    Create sMRI-derived freesurfer surfaces in native/mri space in mm,
    for use by forward modeling
    """
    _create_freesurfer_mesh_from_bet_surface(
        infile=session.bet_inskull_mesh_vtk_file,
        surf_outfile=session.bet_inskull_surf_file,
        nii_mesh_file=session.bet_inskull_mesh_file,
        xform_mri_voxel2mri=xform_mri_voxel2mri,
    )
    _create_freesurfer_mesh_from_bet_surface(
        infile=session.bet_outskull_mesh_vtk_file,
        surf_outfile=session.bet_outskull_surf_file,
        nii_mesh_file=session.bet_outskull_mesh_file,
        xform_mri_voxel2mri=xform_mri_voxel2mri,
    )
    _create_freesurfer_mesh_from_bet_surface(
        infile=session.bet_outskin_mesh_vtk_file,
        surf_outfile=session.bet_outskin_surf_file,
        nii_mesh_file=session.bet_outskin_mesh_file,
        xform_mri_voxel2mri=xform_mri_voxel2mri,
    )


def _create_freesurfer_mesh_from_bet_surface(
    infile: str,
    surf_outfile: str,
    xform_mri_voxel2mri: np.ndarray,
    nii_mesh_file: str | None = None,
) -> None:
    """Creates surface mesh in .surf format and in native mri space in mm from infile.

    Parameters
    ----------
    infile : str
        Either:
        1) .nii.gz file containing zero's for background and one's for surface
        2) .vtk file generated by bet_surf (in which case the path to the
        structural MRI, smri_file, must be included as an input)
    surf_outfile : str
        Path to the .surf file generated, containing the surface mesh in mm
    xform_mri_voxel2mri : np.ndarray
        4x4 array. Transform from voxel indices to native/mri mm.
    nii_mesh_file : str, optional
        Path to the niftii mesh file that is the niftii equivalent of vtk file
        passed in as infile (only needed if infile is a vtk file).
    """
    pth, name = os.path.split(infile)
    name, ext = os.path.splitext(name)

    if ext == ".gz":
        print("Creating surface mesh for {} .....".format(infile))

        name, ext = os.path.splitext(name)
        if ext != ".nii":
            raise ValueError("Invalid infile. Needs to be a .nii.gz or .vtk file")

        # Load NIfTI and binarize
        nii = nib.load(infile)
        vol = nii.get_fdata()
        # Ensure binary mask (0 background, >0 surface)
        vol = (vol > 0).astype(np.uint8)

        # Run marching cubes
        # level=0.5 extracts the surface between 0 and 1
        # spacing left as (1,1,1) because we will apply a full 4x4 transform below.
        try:
            verts_vox, faces, normals, values = measure.marching_cubes(
                vol, level=0.5, spacing=(1.0, 1.0, 1.0)
            )
        except Exception as e:
            raise RuntimeError(
                "marching_cubes failed. Check that the NIfTI file is a "
                "proper binary mask."
            ) from e

        if verts_vox.size == 0 or faces.size == 0:
            raise RuntimeError(
                "marching_cubes produced no vertices/faces. Check input volume/mask."
            )

        # verts_vox is (M,3) in voxel coordinates (voxel index space)
        # Convert to homogeneous coordinates and apply the provided 4x4 transform
        ones = np.ones((verts_vox.shape[0], 1), dtype=verts_vox.dtype)
        verts_vox_h = np.hstack([verts_vox, ones])  # shape (M,4)

        # Ensure xform is numpy array and has shape (4,4)
        xform = np.asarray(xform_mri_voxel2mri)
        if xform.shape != (4, 4):
            raise ValueError("xform_mri_voxel2mri must be a 4x4 array")

        verts_mm_h = (xform @ verts_vox_h.T).T  # (M,4)
        verts_mm = verts_mm_h[:, :3]

        # faces already has shape (F,3) and is integer
        faces = faces.astype(int)

        # Write FreeSurfer surface
        mne.surface.write_surface(
            surf_outfile, verts_mm, faces, file_format="freesurfer", overwrite=True
        )

    elif ext == ".vtk":
        if nii_mesh_file is None:
            raise ValueError(
                "You must specify a nii_mesh_file (niftii format) "
                "if infile format is vtk"
            )

        rrs_native, tris_native = _get_vtk_mesh_native(infile, nii_mesh_file)

        mne.surface.write_surface(
            surf_outfile,
            rrs_native,
            tris_native,
            file_format="freesurfer",
            overwrite=True,
        )

    else:
        raise ValueError("Invalid infile. Needs to be a .nii.gz or .vtk file")


def _get_vol_info_from_nii(mri: str) -> dict:
    """Read volume info from an MRI file.

    Parameters
    ----------
    mri : str
        Path to MRI file.

    Returns
    -------
    out : dict
        Dictionary with keys 'mri_width', 'mri_height', 'mri_depth'
        and 'mri_volume_name'.
    """
    dims = nib.load(mri).get_fdata().shape
    return dict(
        mri_width=dims[0],
        mri_height=dims[1],
        mri_depth=dims[2],
        mri_volume_name=mri,
    )


@cfunc(intc(CPointer(float64), intp, CPointer(float64), voidptr))
def _majority(values_ptr, len_values, result, data):
    """
    def _majority(buffer, required_majority):
       return buffer.sum() >= required_majority

    See: https://ilovesymposia.com/2017/03/12/scipys-new-lowlevelcallable-is-a-game-changer/

    Numba cfunc that takes in:
    a double pointer pointing to the values within the footprint,
    a pointer-sized integer that specifies the number of values in the footprint,
    a double pointer for the result, and
    a void pointer, which could point to additional parameters
    """
    values = carray(values_ptr, (len_values,), dtype=float64)
    required_majority = 14  # in 3D we have 27 voxels in total
    result[0] = values.sum() >= required_majority
    return 1


def _binary_majority3d(img: np.ndarray) -> np.ndarray:
    """
    Set a pixel to 1 if a required majority (default=14) or more pixels
    in its 3x3x3 neighborhood are 1, otherwise, set the pixel to 0. img
    is a 3D binary image
    """
    if img.dtype != "bool":
        raise ValueError("binary_majority3d(img) requires img to be binary")
    if len(img.shape) != 3:
        raise ValueError("binary_majority3d(img) requires img to be 3D")
    return ndimage.generic_filter(
        img, LowLevelCallable(_majority.ctypes), size=3
    ).astype(int)


def _read_fiducials_and_headshape(
    fif_file: str, extra: bool = True, eeg: bool = False, hpi: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the fiducials and headshape points from a FIF file.

    Parameters
    ----------
    fif_file : str
        Path to FIF file.
    extra : bool, optional
        Include the extra points (digitized over the scalp) as headshape points?
    eeg : bool, optional
        Include the EEG electrode positions as headshape points?
    hpi : bool, optional
        Include the HPI coil positions as headshape points?

    Returns
    -------
    headshape : np.ndarray
        (n_points, 3) headshape points in HEAD space in m. The HPI, EEG and
        extra points, in that order.
    nasion : np.ndarray
        Nasion in HEAD space in m.
    rpa : np.ndarray
        RPA in HEAD space in m.
    lpa : np.ndarray
        LPA in HEAD space in m.
    """
    pos = mne.channels.read_dig_fif(fif_file, verbose="error").get_positions()
    if pos["coord_frame"] != "head":
        raise ValueError(f"The digitized points in {fif_file} are not in HEAD space.")
    if any(pos[f] is None for f in ("nasion", "rpa", "lpa")):
        raise ValueError(f"Fiducials (nasion, LPA, RPA) not found in {fif_file}.")
    points = []
    if hpi and pos["hpi"] is not None:
        points.append(pos["hpi"])
    if eeg and pos["ch_pos"]:
        points.append(np.array(list(pos["ch_pos"].values())))
    if extra and pos["hsp"] is not None:
        points.append(pos["hsp"])
    headshape = np.concatenate(points) if points else np.zeros((0, 3))
    return headshape, pos["nasion"], pos["rpa"], pos["lpa"]
