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
"""

from __future__ import annotations

import json
import re
from datetime import datetime

import numpy as np

_BLOCK = re.compile(r"%% (\w+) start %%(.*?)%% \1 end %%", flags=re.DOTALL)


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
