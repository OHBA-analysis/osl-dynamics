"""Miscellaneous utility classes and functions."""

import os
import inspect
import logging
import pickle
from copy import copy
from pathlib import Path
from shutil import rmtree
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
import yaml
from yaml.constructor import ConstructorError

_logger = logging.getLogger("osl-dynamics")


def nextpow2(x: int) -> int:
    """Next power of 2.

    Parameters
    ----------
    x : int
        Any integer.

    Returns
    -------
    res : int
        The smallest power of two that is greater than or equal to the absolute
        value of x.
    """
    if x == 0:
        return 0
    res = np.ceil(np.log2(np.abs(x)))
    return res.astype("int")


def leading_zeros(number: int, largest_number: int) -> str:
    """Pad a number with leading zeros.

    This is useful for creating a consistent naming scheme for files.

    Parameters
    ----------
    number : int
        Number to be padded.
    largest_number : int
        Largest number in the set.

    Returns
    -------
    padded_number : str
        Number padded with leading zeros.
    """
    min_length = len(str(largest_number))
    padded_number = str(number).zfill(min_length)
    return padded_number


def top_eig(M: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the top-k eigenvalues and eigenvectors of a symmetric matrix.

    This function uses either :code:`scipy.sparse.linalg.eigsh`
    (for large matrices and a smaller number of eigenvectors)
    or :code:`numpy.linalg.eigh` (for smaller matrices or full
    eigendecomposition).

    Parameters
    ----------
    M : np.ndarray
        Symmetric matrix of shape (n, n).
    k : int
        Number of top eigenvalues/eigenvectors to compute.

    Returns
    -------
    vals : np.ndarray
        Top-k eigenvalues. Shape is (k,).
    vecs : np.ndarray
        Corresponding eigenvectors as columns. Shape is (n, k).
    """
    n = M.shape[0]
    vals = None
    if n > 300 and k < n // 2:
        from scipy.sparse.linalg import eigsh, ArpackNoConvergence

        try:
            vals, vecs = eigsh(M, k=k, which="LM")
            idx = np.argsort(-vals)
            vals, vecs = vals[idx], vecs[:, idx]
        except (RuntimeError, ArpackNoConvergence):
            vals = None
    if vals is None:
        vals, vecs = np.linalg.eigh(M)
        if k < n:
            vals, vecs = vals[-k:], vecs[:, -k:]

    # Make the largest element of each eigenvector positive.
    # This is to make the result reproducible.
    largest = np.argmax(np.abs(vecs), axis=0)
    vecs = vecs * np.sign(vecs[largest, np.arange(vecs.shape[1])])
    return vals, vecs


def override_dict_defaults(
    default_dict: dict, override_dict: Optional[dict] = None
) -> dict:
    """Helper function to update default dictionary values with user values.

    Parameters
    ----------
    default_dict : dict
        Dictionary of default values.
    override_dict : dict, optional
        Dictionary of user values.

    Returns
    -------
    new_dict : dict
        default_dict with values replaced by user values.
    """
    if override_dict is None:
        override_dict = {}
    return {**default_dict, **override_dict}


def listify(obj: Any) -> list:
    """Create a list from any input.

    If :code:`None` is passed, return an empty list.
    If a list is passed, return the list.
    If a tuple is passed, return it as a list.
    If any other object is passed, return it as a single item list.

    Parameters
    ----------
    obj : typing.Any
        Object to be transformed to a list.

    Returns
    -------
    Object as a list.
    """
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    if isinstance(obj, tuple):
        return list(obj)
    else:
        return [obj]


def replace_argument(
    func: Callable, name: str, item: Any, args: dict, kwargs: dict, append: bool = False
) -> Tuple[list, dict]:
    """Replace arguments in function calls.

    Parameters
    ----------
    func : callable
        The function being called.
    name : str
        Name of the variable to be modified.
    item
        The value to be added.
    args : dict
        Original arguments.
    kwargs : dict
        Original keyword arguments.
    append : bool, optional
        Whether the value should be appended or replace the existing argument.

    Returns
    -------
    args : list
        Arguments.
    kwargs : dict
        Keyword arguments.
    """
    args = copy(listify(args))
    kwargs = copy(kwargs)
    param_order = list(inspect.signature(func).parameters)
    param_position = param_order.index(name)
    if len(args) > param_position:
        if append:
            args[param_position] = listify(args[param_position]) + listify(item)
        else:
            args[param_position] = item
    elif name in kwargs:
        if append:
            kwargs[name] = listify(kwargs[name]) + listify(item)
        else:
            kwargs[name] = item
    else:
        kwargs[name] = item
    return args, kwargs


def get_argument(func: Callable, name: str, args: dict, kwargs: dict) -> Any:
    """Get argument.

    Get an argument passed to a function call whether it is a normal
    argument or keyword argument.

    Parameters
    ----------
    func : callable
        The function being called.
    name : str
        Name of the variable to be modified.
    args : dict
        Arguments.
    kwargs : dict
        Keyword arguments.

    Returns
    -------
    args : argument
        Argument.
    """
    args = copy(listify(args))
    kwargs = copy(kwargs)
    param_order = list(inspect.signature(func).parameters)
    param_position = param_order.index(name)
    if len(args) > param_position:
        arg = args[param_position]
    else:
        if name not in kwargs:
            return None
        arg = kwargs[name]
    return arg


def check_arguments(
    args: list, kwargs: dict, index: int, name: str, value: Any, comparison_op: Callable
) -> bool:
    """Checks the arguments passed to a function.

    Parameters
    ----------
    args : list
        Arguments.
    kwargs : dict
        Keyword arguments.
    index : int
        Index of argument.
    name : str
        Name of keyword argument.
    value
        Value to compare to given argument.
    comparison_op : func
        Comparison operation for checking the original.

    Returns
    -------
    valid : bool
        If the given value is valid as determined by the comparison operation.
    """

    # Check if the argument we want to check is a normal argument
    args = listify(args)
    if len(args) >= index:
        return comparison_op(args[index], value)

    # Check if it is a keyword argument
    elif name in kwargs:
        return comparison_op(kwargs[name], value)

    # Otherwise the argument we want to check isn't in args or kwargs
    else:
        return False


def array_to_memmap(filename: str, array: np.ndarray) -> np.memmap:
    """Save an array and reopen it as a np.memmap.

    Parameters
    ----------
    filename : str
        The name of the file to save to.
    array : np.ndarray
        The array to save.

    Returns
    -------
    memmap : np.memmap
        Memory map.
    """
    path = Path(filename)
    if path.exists():
        # Delete npy file
        path.unlink()

    # Save array
    np.save(filename, array)

    # Load as a memmap
    return np.load(filename, mmap_mode="r+")


class MockFlags:
    """Flags for memmap header construction.

    Parameters
    ----------
    shape : list of int
        The shape of the array being mapped.
    c_contiguous : bool, optional
        Is the array C contiguous or F contiguous?
    """

    def __init__(self, shape: List[int], c_contiguous: bool = True) -> None:
        self.c_contiguous = c_contiguous
        self.f_contiguous = (not c_contiguous) or (c_contiguous and len(shape) == 1)


class MockArray:
    """Create an empty array on disk without creating it in memory.

    Parameters
    ----------
    shape : list of int
        Dimensions or the array being created.
    dtype : type
        The data type of the array.
    c_contiguous : bool, optional
        Is the array C contiguous or F contiguous?
    """

    def __init__(
        self, shape: List[int], dtype: type = np.float64, c_contiguous: bool = True
    ) -> None:
        self.shape = shape
        self.dtype = np.dtype(dtype)
        self.flags = MockFlags(shape, c_contiguous)

        self.filename = None

    def save(self, filename: str) -> None:
        if filename[-4:] != ".npy":
            filename = f"{filename}.npy"
        self.filename = filename
        if self.dtype.itemsize == 0:
            buffer_size = 0
        else:
            # Set buffer size to 16 MiB to hide the Python loop overhead.
            buffer_size = max(16 * 1024**2 // self.dtype.itemsize, 1)

        n_chunks, remainder = np.divmod(
            np.prod(self.shape) * self.dtype.itemsize, buffer_size
        )

        with open(filename, "wb") as f:
            np.lib.format.write_array_header_2_0(
                f, np.lib.format.header_data_from_array_1_0(self)
            )

            for chunk in range(n_chunks):
                f.write(b"\x00" * buffer_size)
            f.write(b"\x00" * remainder)

    def memmap(self) -> np.memmap:
        if self.filename is None:
            raise ValueError("filename has not been provided.")
        return np.load(self.filename, mmap_mode="r+")

    @classmethod
    def to_disk(
        cls,
        filename: str,
        shape: List[int],
        dtype: type = np.float64,
        c_contiguous: bool = True,
    ) -> None:
        mock_array = cls(shape, dtype, c_contiguous)
        mock_array.save(filename)

    @classmethod
    def get_memmap(
        cls,
        filename: str,
        shape: List[int],
        dtype: type = np.float64,
        c_contiguous: bool = True,
    ) -> np.memmap:
        cls.to_disk(filename, shape, dtype, c_contiguous)
        return np.load(filename, mmap_mode="r+")


class NumpyLoader(yaml.SafeLoader):
    """YAML loader for the values saved in the config of a model.

    Loads standard YAML and the Python objects a config can contain: tuples,
    numpy arrays, scalars and data types, TensorFlow tensors,
    :class:`~osl_dynamics.data.SessionLabels` and the regularizers in
    :mod:`osl_dynamics.inference.regularizers`. Any other Python object raises
    a :code:`ConstructorError`. Names in the file are never imported or called.
    """

    def _arguments(self, node: yaml.Node) -> Tuple[list, Any]:
        """Arguments and state of a :code:`python/object/apply` node."""
        if isinstance(node, yaml.SequenceNode):
            return self.construct_sequence(node, deep=True), None
        value = self.construct_mapping(node, deep=True)
        return value.get("args", []), value.get("state")

    def _dtype(self, node: yaml.Node) -> np.dtype:
        args, state = self._arguments(node)
        dtype = np.dtype(str(args[0]))
        if dtype.kind not in "biufcSU":
            raise ValueError(f"data type {args[0]!r} is not supported")
        if state is not None and state[1] in ("<", ">"):
            dtype = dtype.newbyteorder(state[1])
        return dtype

    def _array(self, node: yaml.Node) -> np.ndarray:
        _, (_, shape, dtype, fortran_order, data) = self._arguments(node)
        order = "F" if fortran_order else "C"
        return np.ndarray(shape, _check_dtype(dtype), data, order=order).copy("K")

    def _scalar(self, node: yaml.Node) -> np.generic:
        (dtype, data), _ = self._arguments(node)
        return np.frombuffer(data, _check_dtype(dtype), count=1)[0]

    def _tensor(self, node: yaml.Node) -> Any:
        import tensorflow as tf

        args, _ = self._arguments(node)
        return tf.constant(args[0])

    def _session_labels(self, node: yaml.Node) -> Any:
        from osl_dynamics.data import SessionLabels

        value = self.construct_mapping(node, deep=True)
        return SessionLabels(value["name"], value["values"], value["label_type"])

    def _regularizer(self, node: yaml.Node) -> Any:
        from osl_dynamics.inference import regularizers

        # Only the tags registered below reach this method
        cls = getattr(regularizers, node.tag.rsplit(".", 1)[1])
        regularizer = cls.__new__(cls)
        regularizer.__dict__.update(self.construct_mapping(node, deep=True))
        return regularizer


def _check_dtype(dtype: Any) -> np.dtype:
    if not isinstance(dtype, np.dtype):
        raise ValueError("expected a numpy data type")
    return dtype


def _add_numpy_loader_constructors() -> None:
    """Register the Python objects that :class:`NumpyLoader` can load."""

    def add(name: str, construct: Callable) -> None:
        def constructor(loader, node):
            try:
                return construct(loader, node)
            except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
                raise ConstructorError(
                    f"while constructing {name}", node.start_mark, str(exc)
                ) from exc

        NumpyLoader.add_constructor(f"tag:yaml.org,2002:python/{name}", constructor)

    add("tuple", lambda loader, node: tuple(loader.construct_sequence(node, deep=True)))
    for name in ["ndarray", "memmap"]:
        add(f"name:numpy.{name}", lambda loader, node: np.ndarray)
    add("object/apply:numpy.dtype", NumpyLoader._dtype)
    for module in ["numpy.core.multiarray", "numpy._core.multiarray"]:
        add(f"object/apply:{module}._reconstruct", NumpyLoader._array)
        add(f"object/apply:{module}.scalar", NumpyLoader._scalar)
    add(
        "object/apply:tensorflow.python.framework.ops.convert_to_tensor",
        NumpyLoader._tensor,
    )
    add("object:osl_dynamics.data.base.SessionLabels", NumpyLoader._session_labels)
    for name in [
        "InverseWishart",
        "LogNormal",
        "MarginalInverseWishart",
        "MultivariateNormal",
    ]:
        add(
            f"object:osl_dynamics.inference.regularizers.{name}",
            NumpyLoader._regularizer,
        )


_add_numpy_loader_constructors()


class NumpyUnpickler(pickle.Unpickler):
    """Unpickler for built-in Python types and numpy arrays, scalars and dtypes.

    Any other object raises a :code:`pickle.UnpicklingError`, without importing
    or calling anything named in the file.
    """

    def find_class(self, module: str, name: str) -> Any:
        # numpy._core was called numpy.core before numpy 2
        key = f"{module.replace('numpy.core', 'numpy._core')}.{name}"
        allowed = {
            "builtins.complex": complex,
            "builtins.frozenset": frozenset,
            "builtins.set": set,
            "builtins.slice": slice,
            "numpy.ndarray": np.ndarray,
            "numpy.dtype": np.dtype,
            "numpy._core.multiarray._reconstruct": _unpickle_array,
            "numpy._core.multiarray.scalar": _unpickle_scalar,
            "numpy._core.numeric._frombuffer": _unpickle_buffer,
        }
        if key not in allowed:
            raise pickle.UnpicklingError(f"loading {module}.{name} is not allowed")
        return allowed[key]


def _unpickle_array(subtype: type, shape: tuple, dtype: Any) -> np.ndarray:
    return np.ndarray(shape, dtype)


def _unpickle_scalar(dtype: np.dtype, data: bytes) -> np.generic:
    if dtype.hasobject:
        raise pickle.UnpicklingError("loading object scalars is not allowed")
    return np.ndarray((), dtype, data)[()]


def _unpickle_buffer(
    data: bytes,
    dtype: np.dtype,
    shape: tuple,
    order: str,
    axis_order: Optional[tuple] = None,
) -> np.ndarray:
    array = np.frombuffer(data, dtype)
    if order == "K" and axis_order is not None:
        return array.reshape(shape).transpose(axis_order)
    return array.reshape(shape, order=order)


def save(filename: str, array: Union[np.ndarray, list]) -> None:
    """Save a file.

    Parameters
    ----------
    filename : str
        Path to file to save to. Must be '.npy' or '.pkl'.
    array : np.ndarray or list
        Array to save.
    """
    # Validation
    ext = Path(filename).suffix
    if ext not in [".npy", ".pkl"]:
        raise ValueError("filename extension must be .npy or .pkl.")

    # Save
    _logger.info(f"Saving {filename}")
    if ext == ".pkl":
        pickle.dump(array, open(filename, "wb"))
    else:
        np.save(filename, array)


def load(filename: str, **kwargs) -> Union[np.ndarray, list]:
    """Load a file.

    Parameters
    ----------
    filename : str
        Path to file to load. Must be '.npy' or '.pkl'.

    Returns
    -------
    array : np.ndarray or list
        Array loaded from the file.
    """
    # Validation
    ext = Path(filename).suffix
    if ext not in [".npy", ".pkl"]:
        raise ValueError("filename extension must be .npy or .pkl.")

    # Load
    _logger.info(f"Loading {filename}")
    if ext == ".pkl":
        array = pickle.load(open(filename, "rb"))
    else:
        array = np.load(filename, **kwargs)

    return array


def set_random_seed(seed: int, op_determinism: bool = False) -> None:
    """Set all random seeds.

    This includes Python's random module, NumPy and TensorFlow (if it is
    installed). Permutation tests in :mod:`osl_dynamics.stats` use NumPy's
    global random state, so this makes them reproducible.

    Parameters
    ----------
    seed : int
        Random seed.
    op_determinism : bool, optional
        Whether to enable operation determinism in TensorFlow.
        If True, TensorFlow operations will be deterministic, generally at the cost of
        lower performance. Note that the model may run slower if enabled.
    """
    import random

    _logger.info(f"Setting random seed to {seed}")

    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf  # avoids slow imports
    except ImportError:
        return

    tf.keras.utils.set_random_seed(seed)
    if op_determinism:
        tf.config.experimental.enable_op_determinism()


def system_call(cmd: str, verbose: bool = True) -> None:
    """Run a shell command.

    Parameters
    ----------
    cmd : str
        Command to execute.
    verbose : bool, optional
        Print the command before executing.
    """
    if verbose:
        print(cmd)
    os.system(cmd)


def delete_dir(directory: Union[str, Path], remove_empty_parent: bool = False) -> None:
    """Delete a directory (and its contents) if it exists.

    Parameters
    ----------
    directory : str or pathlib.Path
        Directory to delete. Does nothing if it does not exist.
    remove_empty_parent : bool, optional
        Should we also delete the parent directory if it is empty?
    """
    directory = Path(directory)
    if directory.exists():
        _logger.info(f"Deleting {directory}")
        rmtree(directory)
    if remove_empty_parent:
        try:
            directory.parent.rmdir()
        except OSError:
            # Parent does not exist or is not empty
            pass


def setup_fsl(directory):
    """Setup FSL.

    Parameters
    ----------
    directory : str
        Path to FSL installation.
    """
    if "FSLDIR" not in os.environ:
        os.environ["FSLDIR"] = directory
    path = os.environ.get("PATH", "")
    if f"{directory}/bin" not in path.split(os.pathsep):
        os.environ["PATH"] = f"{directory}/bin{os.pathsep}{path}"
    if "FSLOUTPUTTYPE" not in os.environ:
        os.environ["FSLOUTPUTTYPE"] = "NIFTI_GZ"
