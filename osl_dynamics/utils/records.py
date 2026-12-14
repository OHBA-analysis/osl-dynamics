"""Records of what produced a fif file, kept in its ``info["description"]``.

osl-dynamics and osl-ephys append a block to the description of the fif
files they write, after any text that is already there (separated by a blank
line)::

    OSL-DYNAMICS PARCELLATION APPLIED ON 14/12/2026 10:31:07
    VERSION: 3.11.0
    %% parcellation start %% {"section": "parcellation", ...} %% parcellation end %%

The block is one line of JSON, tagged with its section. A ``parcellation``
block records the atlas and the channels that hold the parcel time courses;
a ``dynamics`` block records the state or mode time courses inferred from
them (see :func:`osl_dynamics.inference.modes.convert_to_mne_raw`).
The records are those of osl-ephys (``osl_ephys.pipeline.provenance``), so
the files written by either package are understood by the other.

:func:`data_picks` uses the records to find the parcel or state channels
among the misc channels of a file.
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import mne
import numpy as np

_BLOCK = re.compile(r"%% (\w+) start %%(.*?)%% \1 end %%", flags=re.DOTALL)

# Data with any of these channel types is sensor data
_SENSOR_TYPES = dict(
    meg=True,
    ref_meg=True,
    eeg=True,
    seeg=True,
    ecog=True,
    dbs=True,
    fnirs=True,
    csd=True,
)
_PARCEL_NAME = re.compile(r"parcel_\d+")
# osl-dynamics names its time courses alpha_<i>; older files state/mode
_STATE_NAME = re.compile(r"(alpha|state|mode)_?\d+|.*(state|mode).*")


def _plain(value):
    """A value JSON can hold: NumPy values as numbers or lists, anything else
    as its text."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def new_record(section: str, **details) -> dict:
    """A record of what osl-dynamics has just done.

    Parameters
    ----------
    section : str
        What was done, e.g. ``'parcellation'``.
    **details
        Anything else to record, e.g. ``atlas`` and ``channels``.

    Returns
    -------
    entry : dict
        The record: ``section``, ``date``, ``version``, ``software`` and the
        details.
    """
    from osl_dynamics import __version__

    return {
        "section": section,
        "date": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "version": __version__,
        "software": "osl-dynamics",
        **details,
    }


def add_block(info, entry: dict) -> None:
    """Append a record to ``info["description"]``, after a readable header.

    Parameters
    ----------
    info : mne.Info
        Info of the data, changed in place.
    entry : dict
        The record (see :func:`new_record`).
    """
    section = entry["section"]
    text = json.dumps(entry, default=_plain, ensure_ascii=True)
    block = (
        f"OSL-DYNAMICS {section.upper()} APPLIED ON {entry.get('date')}\n"
        f"VERSION: {entry.get('version')}\n"
        f"%% {section} start %% {text} %% {section} end %%"
    )
    description = info["description"]
    info["description"] = f"{description}\n\n{block}" if description else block


def read_blocks(info, section: str | None = None) -> list[dict]:
    """The records in ``info["description"]``, oldest first.

    Blocks written by osl-dynamics and by osl-ephys are read. Blocks that are
    not JSON (e.g. the source code of custom functions in osl-ephys) are left
    out.

    Parameters
    ----------
    info : mne.Info
        Info of the data.
    section : str, optional
        Only the records of this section.

    Returns
    -------
    entries : list of dict
        The records.
    """
    entries = []
    for match in _BLOCK.finditer(info["description"] or ""):
        tag, text = match.groups()
        try:
            entry = json.loads(text)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        entry.setdefault("section", tag)
        if section is None or entry["section"] == section:
            entries.append(entry)
    return entries


def data_picks(info) -> list[str] | None:
    """The channels that hold parcel or state time courses.

    Parcel time courses and the state or mode time courses are stored as
    misc channels, but a file can also hold other misc channels of the
    recording, e.g. a response pad. The channels are those that the last
    parcellation or dynamics record of the data names (and that the data
    has), else those named like parcels (``parcel_0``) or states
    (``alpha_0``, ``state_0``, ``mode_0``), else all misc channels. These are
    the channels osl-ephys picks (``osl_ephys.utils.picks.data_picks``).

    Parameters
    ----------
    info : mne.Info
        Info of the data.

    Returns
    -------
    picks : list of str or None
        The parcel or state channels, in the order of the data. None for
        sensor data or data without misc channels.
    """
    if len(mne.pick_types(info, **_SENSOR_TYPES, exclude=[])):
        return None
    misc = [info["ch_names"][i] for i in mne.pick_types(info, misc=True, exclude=[])]
    if not misc:
        return None

    # The last record that names channels of the data (state time courses
    # also carry the parcellation record of the parcel data they came from).
    # As in osl-ephys, a parcellation record counts only if it has an atlas
    for entry in reversed(read_blocks(info)):
        if entry["section"] == "dynamics" or (
            entry["section"] == "parcellation"
            and ("atlas" in entry or "parcellation_file" in entry)
        ):
            names = [ch for ch in entry.get("channels") or [] if ch in misc]
            if names:
                return names

    # Without a record that fits, by their names
    for pattern in (_STATE_NAME, _PARCEL_NAME):
        names = [ch for ch in misc if pattern.fullmatch(ch)]
        if names:
            return names
    return misc


def resolve_picks(info, picks):
    """``picks`` for MNE, with ``'misc'`` replaced by :func:`data_picks`.

    Parameters
    ----------
    info : mne.Info
        Info of the data.
    picks : str or list or None
        Channels to pick. Only ``'misc'`` is changed: to the parcel or state
        channels, if the data is parcel or state time courses.

    Returns
    -------
    picks : str or list or None
        The channels to pick.
    """
    if isinstance(picks, str) and picks == "misc":
        return data_picks(info) or "misc"
    return picks
