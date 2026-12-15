"""Step 5: Parcellation."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from osl_dynamics.meeg import parallel, parcellation, Session

# ----------------------------------------------------------------------------
input_dir = Path("BIDS")
output_dir = Path("derivatives")
qc_dir = Path("qc")
log_dir = Path("logs/5_parc")

sessions = [
    {"id": "sub-01_task-rest", "subject": "sub-01", "raw_file": "sub-01_task-rest.fif"},
    {"id": "sub-02_task-rest", "subject": "sub-02", "raw_file": "sub-02_task-rest.fif"},
    {"id": "sub-03_task-rest", "subject": "sub-03", "raw_file": "sub-03_task-rest.fif"},
    {"id": "sub-04_task-rest", "subject": "sub-04", "raw_file": "sub-04_task-rest.fif"},
]

parcellation_file = "atlas-Glasser_nparc-52_space-MNI_res-8x8x8.nii.gz"
orthogonalization = "symmetric"
use_mni152 = False
# ----------------------------------------------------------------------------


def process_session(session):
    """Parcellate a single session."""

    preproc_file = output_dir / "preprocessed" / f"{session['id']}_preproc-raw.fif"

    if use_mni152:
        from osl_dynamics import files
        surfaces_dir = files.mni152_surfaces.directory
    else:
        surfaces_dir = str(output_dir / "anat_surfaces" / session["subject"])

    session_files = Session(
        outdir=str(output_dir / "osl"),
        id=session["id"],
        preproc_file=str(preproc_file),
        surfaces_dir=surfaces_dir,
    )

    parcel_data = parcellation.parcellate_lcmv(
        session_files,
        parcellation_file=parcellation_file,
        orthogonalization=orthogonalization,
    )

    parc_fif = str(output_dir / "osl" / session["id"] / "lcmv-parc-raw.fif")
    parcellation.save_as_fif(
        parcel_data,
        session_files.preproc_file,
        extra_chans="stim",
        filename=parc_fif,
        record={
            "parcellation_file": parcellation_file,
            "orthogonalization": orthogonalization,
        },
    )

    parcellation.save_qc_plots(qc_dir, session["id"], parc_fif, parcellation_file)


if __name__ == "__main__":
    parallel.run(
        process_session,
        items=sessions,
        output_dir=output_dir,
        log_dir=log_dir,
        qc_dir=qc_dir,
        n_workers=4,
    )
