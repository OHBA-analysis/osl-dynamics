#!/bin/bash
# Start Sphinx in the background, with its output in doc/sphinx.log and its
# exit status in doc/sphinx.status.
cd "$(dirname "$0")/.."
rm -f sphinx.log sphinx.status
setsid nohup bash -c 'timeout --signal=KILL 650 python -m sphinx -T -b html -d _build/doctrees -D language=en . "$READTHEDOCS_OUTPUT/html" > sphinx.log 2>&1; echo $? > sphinx.status' > /dev/null 2>&1 < /dev/null &
echo "Started Sphinx at $(date -u +%H:%M:%S)"
