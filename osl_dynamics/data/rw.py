"""Functions for reading and writing data."""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import h5py
import mat73
import mne
import numpy as np
import scipy.io

from osl_dynamics.utils import records

_logger = logging.getLogger("osl-dynamics")
_allowed_ext = [".npy", ".mat", ".txt", ".fif"]


def validate_inputs(
    inputs: Union[List[Union[str, Path]], str, Path, np.ndarray],
) -> Union[List[str], List[np.ndarray]]:
    """Validates inputs.

    Parameters
    ----------
    inputs : list of str or pathlib.Path or str or pathlib.Path or np.ndarray
        Inputs files or data.

    Returns
    -------
    validated_inputs : list of str or str
        Validated inputs.
    """
    if isinstance(inputs, Path):
        inputs = str(inputs)

    if isinstance(inputs, str):
        if os.path.isdir(inputs):
            validated_inputs = list_dir(inputs, keep_ext=_allowed_ext)
        else:
            validated_inputs = [inputs]

    elif isinstance(inputs, np.ndarray):
        if inputs.ndim == 1:
            validated_inputs = [inputs[:, np.newaxis]]
        elif inputs.ndim == 2:
            validated_inputs = [inputs]
        else:
            validated_inputs = inputs

    elif isinstance(inputs, list):
        if len(inputs) == 0:
            raise ValueError("Empty list passed.")
        elif isinstance(inputs[0], (str, Path)):
            validated_inputs = []
            for inp in inputs:
                inp = str(inp) if isinstance(inp, Path) else inp
                if os.path.isdir(inp):
                    validated_inputs += list_dir(inp, keep_ext=_allowed_ext)
                elif os.path.exists(inp):
                    validated_inputs.append(inp)
                else:
                    _logger.warning(f"{inp} not found")
        else:
            validated_inputs = inputs

    else:
        raise TypeError("inputs must be str, pathlib.Path, np.ndarray or list.")

    return validated_inputs


def file_ext(filename: str) -> Optional[str]:
    """Returns the extension of a file.

    Parameters
    ----------
    filename : str
        Path to file.
    """
    if not isinstance(filename, str):
        return None
    _, ext = os.path.splitext(filename)
    return ext


def list_dir(path: str, keep_ext: Optional[Union[str, List[str]]] = None) -> List[str]:
    """Lists a directory.

    Parameters
    ----------
    path : str
        Directory to list.
    keep_ext : str or list, optional
        Extensions of files to include in the returned list.
        Default is to include all files.

    Returns
    -------
    files : list
        Full path to files with the correct extension.
    """
    files = []
    if keep_ext is None:
        for file in sorted(os.listdir(path)):
            files.append(path + "/" + file)
    else:
        if isinstance(keep_ext, str):
            keep_ext = [keep_ext]
        for file in sorted(os.listdir(path)):
            if file_ext(file) in keep_ext:
                files.append(path + "/" + file)
    return files


def load_data(
    data: Union[np.ndarray, str],
    data_field: str = "X",
    picks: Optional[Union[str, List[str]]] = None,
    reject_by_annotation: Optional[str] = None,
    mmap_location: Optional[str] = None,
    mmap_mode: str = "c",
) -> Union[np.ndarray, np.memmap]:
    """Loads time series data.

    Checks the data shape is time by channels and that the data is
    :code:`float32`.

    Parameters
    ----------
    data : numpy.ndarray or str or list
        An array or path to a :code:`.npy`, :code:`.mat`, :code:`.txt` or
        :code:`.fif` file containing the data.
    data_field : str, optional
        If a MATLAB filename is passed, this is the field that corresponds to
        the data.
    picks : str or list of str, optional
        Argument passed to `mne.io.Raw.get_data
        <https://mne.tools/stable/generated/mne.io.Raw.html#mne.io.Raw\
        .get_data>`_ or `mne.Epochs.get_data <https://mne.tools/stable\
        /generated/mne.Epochs.html#mne.Epochs.get_data>`_.
        Only used if a fif file is passed.
    reject_by_annotation : str, optional
        Argument passed to `mne.io.Raw.get_data <https://mne.tools/stable\
        /generated/mne.io.Raw.html#mne.io.Raw.get_data>`_.
        Only used if a fif file is passed.
    mmap_location : str, optional
        Filename to save the data as a numpy memory map.
    mmap_mode : str, optional
        Mode to load memory maps in. Default is :code:`'c'`.

    Returns
    -------
    data : np.memmap or np.ndarray
        Data.
    """
    # Create Data.store_dir if we're going to save memory maps to disk
    if mmap_location is not None:
        store_dir = os.path.dirname(mmap_location)
        if store_dir:
            os.makedirs(store_dir, exist_ok=True, mode=0o700)

    if isinstance(data, np.ndarray):
        data = data.astype(np.float32)
        if mmap_location is None:
            return data
        else:
            # Save to a file so we can load data as a memory map
            np.save(mmap_location, data)
            data = mmap_location

    if isinstance(data, str):
        # Check if file/folder exists
        if not os.path.exists(data):
            raise FileNotFoundError(data)

        # Check extension
        ext = file_ext(data)
        if ext not in _allowed_ext:
            raise ValueError(f"Data file must have extension: {_allowed_ext}.")

        # Load a MATLAB file
        if ext == ".mat":
            data = load_matlab(data, data_field)
            data = data.astype(np.float32)
            if mmap_location is None:
                return data
            else:
                # Save to a file so we can load data as a memory map
                np.save(mmap_location, data)
                data = mmap_location

        # Load a numpy file
        elif ext == ".npy":
            if mmap_location is None:
                data = np.load(data)
                data = data.astype(np.float32)
                return data
            else:
                mmap_location = data

        # Load a text file
        elif ext == ".txt":
            data = np.loadtxt(data)
            data = data.astype(np.float32)
            if mmap_location is None:
                return data
            else:
                np.save(mmap_location, data)
                data = mmap_location

        # Load a fif file
        elif ext == ".fif":
            data = load_fif(data, picks, reject_by_annotation)
            data = data.astype(np.float32)
            if mmap_location is None:
                return data
            else:
                np.save(mmap_location, data)
                data = mmap_location

    # Load data as memmap.
    # Note, we use copy=False in astype, otherwise the data would be
    # loaded into memory (defeating the purpose of a memmap). The data
    # was saved as float32 above so no copy is made
    data = np.load(mmap_location, mmap_mode=mmap_mode)
    data = data.astype(np.float32, copy=False)

    return data


def load_fif(
    filename: str,
    picks: Optional[Union[str, List[str]]] = None,
    reject_by_annotation: Optional[str] = None,
) -> np.ndarray:
    """Load a fif file.

    Parameters
    ----------
    filename : str
        Path to fif file.
    picks : str or list of str, optional
        Argument passed to `mne.io.Raw.get_data
        <https://mne.tools/stable/generated/mne.io.Raw.html#mne.io.Raw\
        .get_data>`_ or `mne.Epochs.get_data <https://mne.tools/stable\
        /generated/mne.Epochs.html#mne.Epochs.get_data>`_. For parcel or
        state time courses, :code:`'misc'` picks only the parcel or state
        channels, not other misc channels (see
        :func:`osl_dynamics.utils.records.data_picks`).
    reject_by_annotation : str, optional
        Argument passed to `mne.io.Raw.get_data <https://mne.tools/stable\
        /generated/mne.io.Raw.html#mne.io.Raw.get_data>`_.

    Returns
    -------
    data : np.ndarray
        Time series data in format (n_samples, n_channels).
        If an :code:`mne.Epochs` fif file is pass (:code:`'epo.fif'`) the we
        concatenate the epochs in the first axis.
    """
    if "epo.fif" in filename:
        epochs = mne.read_epochs(filename, verbose=False)
        data = epochs.get_data(picks=records.resolve_picks(epochs.info, picks))
        data = np.swapaxes(data, 1, 2).reshape(-1, data.shape[1])
    else:
        # Assume it's a Raw fif
        raw = mne.io.read_raw_fif(filename, verbose=False)
        data = raw.get_data(
            picks=records.resolve_picks(raw.info, picks),
            reject_by_annotation=reject_by_annotation,
            verbose=False,
        ).T
    return data


def load_matlab(filename: str, field: str) -> np.ndarray:
    """Loads a MATLAB file.

    Parameters
    ----------
    filename : str
        Filename of MATLAB file to read.
    field : str
        Field that corresponds to the data.

    Returns
    -------
    data : np.ndarray
        Data in the MATLAB file.
    """
    mat = loadmat(filename, return_dict=True)
    if field not in mat:
        raise KeyError(f"field '{field}' missing from MATLAB file.")
    return mat[field]


def loadmat(filename: str, return_dict: bool = False) -> Union[Dict, np.ndarray]:
    """Wrapper for scipy.io.loadmat or mat73.loadmat (for v7.3 files).

    Parameters
    ----------
    filename : str
        Filename of MATLAB file to read.
    return_dict : bool, optional
        If there's only one field should we still return a :code:`dict`?
        Default is to return a numpy array if there is only one field.
        If there are multiple fields, a :code:`dict` is always returned.

    Returns
    -------
    mat : dict or np.ndarray
        Data in the MATLAB file.
    """
    if h5py.is_hdf5(filename):
        mat = mat73.loadmat(filename)
    else:
        mat = scipy.io.loadmat(filename, simplify_cells=True)

    if not return_dict:
        # Check if there's only one key in the MATLAB file
        fields = [field for field in mat if "__" not in field]
        if len(fields) == 1:
            mat = mat[fields[0]]

    return mat
