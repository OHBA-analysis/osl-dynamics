# Parallelized Pipeline for Elekta MEG

This directory contains Python scripts that run the M/EEG processing pipeline on multiple sessions in parallel using `multiprocessing`.

For a step-by-step interactive walkthrough, see the [MEG Preprocessing tutorial](https://osl-dynamics.readthedocs.io/en/latest/tutorials_build/0-1_meg_preprocessing.html) in the docs.

## Input Data

The scripts expect data in BIDS format:
```
BIDS/
├── sub-01/
│   ├── anat/
│   │   └── sub-01_T1w.nii.gz
│   └── meg/
│       └── sub-01_task-rest.fif
├── sub-02/
│   ├── ...
```

Output is written to `derivatives/`.

## Scripts

Run the scripts **in order**. Each script processes all sessions in parallel.

| Script | Step | Description |
|--------|------|-------------|
| `1_preproc.py` | Preprocessing | Notch filter (50/100 Hz), bandpass filter (1-45 Hz), downsample (250 Hz), bad segment/channel detection, ICA artefact rejection (based on MEGNet) |
| `2_surfaces.py` | Surface Extraction | Extract inner skull, outer skull and scalp surfaces from structural MRI using FSL BET, and register the MRI to MNI space (FLIRT, then FNIRT) |
| `3_coreg.py` | Coregistration | Coregister MEG to MRI using Polhemus headshape points |
| `4_source_recon.py` | Forward Model and Source Reconstruction | Compute forward model (8 mm dipole grid) and LCMV beamformer weights |
| `5_parc.py` | Parcellation | Parcellate with the beamformer filters, apply symmetric orthogonalization |

## Usage

These scripts can be copied and run from anywhere on your system. The pipeline modules are imported from the `osl_dynamics.meeg` subpackage.

```bash
conda activate osld

python 1_preproc.py
python 2_surfaces.py
python 3_coreg.py
python 4_source_recon.py
python 5_parc.py
```

## Configuration

Each script has a config block at the top. Edit these variables before running:

```python
input_dir = Path("BIDS")
output_dir = Path("derivatives")
qc_dir = Path("qc")
log_dir = Path("logs/1_preproc")
sessions = {
    "sub-01_task-rest": {"subject": "sub-01", "file": "sub-01_task-rest.fif"},
    "sub-02_task-rest": {"subject": "sub-02", "file": "sub-02_task-rest.fif"},
}
n_workers = 4
```

- `input_dir` — Path to your BIDS directory containing the raw data.
- `output_dir` — Path to the output directory for derivatives.
- `qc_dir` — Directory for QC plots and the HTML report.
- `log_dir` — Directory for per-session log files.
- `sessions` — Dictionary of sessions to process. Each key is a session ID used for naming output files and logs. Each value contains the `subject` (BIDS subject directory) and `file` (MEG filename).
- `n_workers` — Number of sessions to process in parallel.

Step 2 (`2_surfaces.py`) uses a `subjects` list instead of `sessions` since surface extraction only needs to run once per subject:

```python
subjects = ["sub-01", "sub-02", "sub-03", "sub-04"]
```

Some scripts have additional settings (e.g. `parcellation_file`, `gridstep`). See the config block in each script for details.

## Output Structure

```
derivatives/
├── preprocessed/
│   ├── sub-01_task-rest_preproc-raw.fif
│   └── ...
├── anat_surfaces/
│   ├── sub-01/
│   │   ├── surfaces.png
│   │   ├── mni_registration.png
│   │   └── ...
│   └── ...
└── osl/
    ├── sub-01_task-rest/
    │   ├── bem/
    │   ├── coreg/
    │   │   ├── coreg.png
    │   │   ├── model-fwd.fif
    │   │   ├── model-fwd.json
    │   │   └── model-mni-grid.nii.gz
    │   ├── src/
    │   │   └── filters-lcmv.h5
    │   └── lcmv-parc-raw.fif
    └── ...

qc/
├── preproc/
│   ├── sub-01_task-rest/
│   │   ├── summary.json
│   │   ├── psd.webp
│   │   ├── sum_square.webp
│   │   ├── sum_square_exclude_bads.webp
│   │   ├── channel_stds.webp
│   │   └── ica_components.webp
│   └── ...
├── surfaces/
│   ├── sub-01/
│   │   ├── surfaces.webp
│   │   └── mni_registration.webp
│   └── ...
├── coreg/
│   ├── sub-01_task-rest/
│   │   └── coreg.webp
│   └── ...
├── parc/
│   ├── sub-01_task-rest/
│   │   └── psd_topo.webp
│   └── ...
└── report.html
```

## QC Report

An HTML report (`qc/report.html`) is automatically generated after steps 1, 3, 4 and 5 complete. It is a table with one row per session, holding the numbers each step saves (bad segments, MNI registration, coregistration error), next to the QC plots of the selected session. Sort the table by a column to see the worst sessions first; values far from the rest of their column are highlighted. Open it in a browser to review results.

The report updates incrementally — after step 1 you'll see preprocessing plots, after step 3 coregistration and surfaces appear, etc. The preprocessing (step 1) and parcellation (step 5) plots are saved in the `qc` directory. The surface extraction (step 2) and coregistration (step 3) plots are saved with their output and copied from the derivatives directory when the report is generated (the surfaces once per subject), so the `qc` directory can be moved or served on its own. The plots in it are WebP files, which are several times smaller than PNG.

## Logging

Full verbose output (from MNE, osl-dynamics, etc.) is saved to per-session log files in the `log_dir` directory, e.g. `logs/1_preproc/sub-01_task-rest.log`. The log of a session that failed is renamed to end in `.log.err`.

Only the end of each session is printed to the screen, with the time it took and how many sessions have finished:

```
[09:21:15 sub-01_task-rest] Done in 13m25s (1/20).
```

To print anything else to the screen (and the log file) from a processing function, use:

- `parallel.log(msg)` for a progress message.
- `parallel.warning(msg)` when a session finishes without everything it was meant to produce. The session is reported as partial.

A session whose function raises an exception is reported as failed and the other sessions carry on.

When a step finishes, the number of sessions that were ok, partial and failed is printed, with the warnings and errors they stopped on.

## Notes

- Steps must be run sequentially (each depends on the output of the previous step), but within each step all sessions are processed in parallel.
- If you do not have a structural MRI for a subject, set `use_mni152 = True` and `allow_mri_scaling = "headshape"` in `3_coreg.py` (and `4_source_recon.py` / `5_parc.py`) to use the standard MNI152 brain (bundled in osl-dynamics at `osl_dynamics.files.mni152_surfaces`). You can skip `2_surfaces.py` in this case. If there are few headshape points, or to use an age-matched template, see [No structural MRI](https://osl-dynamics.readthedocs.io/en/latest/user_guide/meeg.html#no-structural-mri).
- Set `n_workers` based on the number of CPU cores available. For memory-intensive steps (source reconstruction, parcellation), you may need to reduce this.
- For task data with correlated bilateral responses (e.g. an auditory task), pass `use_bilateral_pairs=True` to `source_recon.lcmv_beamformer` in `4_source_recon.py` to compute joint beamformer weights for pairs of bilaterally symmetric dipoles (a standard LCMV beamformer partially suppresses correlated sources). Call `source_recon.plot_bilateral_pairs` to save a QC plot of the dipole pairs to the session's `src` directory (`bilateral_dipoles.png`). See the [MNE Sample Data: Bilateral Beamformer tutorial](https://osl-dynamics.readthedocs.io/en/latest/tutorials_build/0-5_mne_sample_data.html) for more details.
