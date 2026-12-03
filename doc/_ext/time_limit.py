"""Stops a documentation build that runs for too long.

Usage: ``python time_limit.py <pid> <seconds>``

Waits until process ``<pid>`` (the build) exits. If it is still running after
``<seconds>``, the list of running processes is written to the output of the
build and the build is killed. On Read the Docs, every other process that has
the output of the build open is killed too: the output of a command is only
shown once every process has closed it.
"""

import os
import signal
import subprocess
import sys
import time


def can_write(pid, fd):
    """Is a file descriptor of a process open for writing?"""
    with open(f"/proc/{pid}/fdinfo/{fd}") as file:
        flags = [line for line in file if line.startswith("flags:")][0]
    return int(flags.split()[1], 8) & os.O_ACCMODE != os.O_RDONLY


def output_holders(pid):
    """Processes that can write to the standard output or error of a process."""
    outputs = set()
    for fd in (1, 2):
        try:
            outputs.add(os.readlink(f"/proc/{pid}/fd/{fd}"))
        except OSError:
            pass
    # Only pipes and sockets: a terminal is shared with unrelated processes
    outputs = {output for output in outputs if output.startswith(("pipe:", "socket:"))}

    holders = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) in (pid, os.getpid()):
            continue
        try:
            for fd in os.listdir(f"/proc/{entry}/fd"):
                link = os.readlink(f"/proc/{entry}/fd/{fd}")
                if link in outputs and can_write(entry, fd):
                    holders.append(int(entry))
                    break
        except (OSError, IndexError, ValueError):
            continue
    return holders


def report(pid, seconds):
    """Write the running processes to the standard error of a process."""
    processes = subprocess.run(
        ["ps", "-eo", "pid,ppid,stat,etime,args"], capture_output=True, text=True
    ).stdout
    message = f"\nBuild stopped after {seconds} seconds. Processes:\n{processes}\n"
    try:
        fd = os.open(f"/proc/{pid}/fd/2", os.O_WRONLY | os.O_NONBLOCK)
        os.write(fd, message.encode())
        os.close(fd)
    except OSError:
        pass


def main(pid, seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        time.sleep(2)
        try:
            os.kill(pid, 0)
        except OSError:
            return

    report(pid, seconds)
    holders = []
    if os.environ.get("READTHEDOCS") == "True":
        holders = output_holders(pid)
    for process in [pid] + holders:
        try:
            os.kill(process, signal.SIGKILL)
        except OSError:
            pass


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
