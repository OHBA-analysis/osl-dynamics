#!/bin/bash
# Wait 30 seconds (unless Sphinx has finished), then print the state of the
# build: the end of the Sphinx log, the processes, memory and CPU limits.
cd "$(dirname "$0")/.."
if [ -f sphinx.status ]; then
    echo "Sphinx finished with status $(cat sphinx.status)"
    exit 0
fi
sleep 30
echo "=== $(date -u +%H:%M:%S)"
lines=$(wc -l < sphinx.log)
previous=$(cat sphinx.lines 2>/dev/null)
echo $lines > sphinx.lines
if [ "$lines" = "$previous" ] && [ ! -f sphinx.status ]; then
    # No new output since the last snapshot: print the traceback of every thread
    pkill -USR1 -f "^python -m sphinx -T"
    sleep 2
    echo "--- log ($lines lines, no new output), with tracebacks"
    tail -n 70 sphinx.log | cut -c1-220
    echo "--- threads of the Sphinx processes"
    for pid in $(pgrep -f "^python -m sphinx -T"); do
        ps -Lo pid,tid,stat,time,wchan:24,comm -p $pid | head -45
    done
else
    echo "--- log ($lines lines)"
    tail -n 3 sphinx.log | cut -c1-220
fi
echo "--- load $(cat /proc/loadavg), $(nproc) cpus"
for f in cpu.max cpu.stat cpu.pressure memory.max memory.current memory.swap.current memory.events memory.pressure io.pressure pids.current; do
    [ -r /sys/fs/cgroup/$f ] && echo "$f: $(tr '\n' ' ' < /sys/fs/cgroup/$f)"
done
free -m | head -3
echo "--- processes"
ps -eo pid,ppid,stat,etime,time,pcpu,rss,nlwp,args --sort=-rss | cut -c1-180 | head -12
