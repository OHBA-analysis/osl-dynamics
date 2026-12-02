"""The osf command used when building the documentation.

Supports ``osf -p <project> fetch <remote>``. conf.py downloads the files for
the tutorials into ``$OSF_CACHE_DIR`` and this copies them to the current
directory.
"""

import os
import shutil
import sys
from pathlib import Path


def main(args):
    if len(args) != 4 or args[0] != "-p" or args[2] != "fetch":
        sys.exit(f"Unsupported command: osf {' '.join(args)}")
    remote = args[3]

    cached = Path(os.environ["OSF_CACHE_DIR"]) / remote
    if not cached.exists():
        sys.exit(f"{remote} was not downloaded from OSF by conf.py")

    shutil.copyfile(cached, Path(remote).name)


if __name__ == "__main__":
    main(sys.argv[1:])
