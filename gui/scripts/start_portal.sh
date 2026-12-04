#!/bin/bash
# Run on ada-gw1 (campus or VPN):  EVITIME_DEMO_PW=... bash scripts/start_portal.sh
set -euo pipefail
ROOT=${EVITIME_HOME:-$HOME/evitime}   # repository clone on the cluster
cd "$ROOT/gui" && mkdir -p logs && rm -f logs/portal_node.txt
JOB=$(sbatch --parsable --export=ALL scripts/portal.sbatch)
echo "Submitted job $JOB. Waiting for the model to load (first run also processes the sample files)..."
until [ -f logs/portal_node.txt ]; do
  state=$(squeue -j "$JOB" -h -o %T || true)
  [ -z "$state" ] && { echo "Job ended early; see logs/evitime-portal-$JOB.out"; exit 1; }
  sleep 10
done
NODE=$(cat logs/portal_node.txt)
echo "Portal is up on $NODE. On your laptop run:"
echo "  ssh -N -J ada-gw1 -L 8000:127.0.0.1:8000 $NODE"
echo "then open http://localhost:8000   (stop with: scancel $JOB)"
