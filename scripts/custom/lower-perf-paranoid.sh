#!/bin/bash

# 
echo "Temporarily lowering perf security restrictions"

sudo sh -c 'echo 1 > /proc/sys/kernel/perf_event_paranoid'
sudo sh -c 'echo 0 > /proc/sys/kernel/kptr_restrict'

echo "Perf is now lowered for profiling (until next reboot)."
