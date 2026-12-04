#!/bin/bash
# Wait for Sphinx to finish, print the end of its log and return its status.
cd "$(dirname "$0")/.."
for i in $(seq 30); do
    [ -f sphinx.status ] && break
    sleep 5
done
tail -n 300 sphinx.log
if [ ! -f sphinx.status ]; then
    echo "Sphinx did not finish"
    ps -eo pid,ppid,stat,etime,time,pcpu,rss,nlwp,args --sort=-rss | cut -c1-180 | head -20
    exit 1
fi
exit $(cat sphinx.status)
