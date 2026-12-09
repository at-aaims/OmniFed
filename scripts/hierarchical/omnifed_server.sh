#!/bin/bash
# 1-GPU hierarchical server inside an existing 7-node allocation.
# Calls ./main.sh. engine.py starts the one srun. Does not sbatch.
set -euo pipefail

: "${SLURM_JOB_ID:?run this inside the salloc}"
: "${SLURM_JOB_NODELIST:?run this inside the salloc}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

mapfile -t ALL < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export SERVER_HOST="${ALL[0]}"
export SLURM_NODELIST="${ALL[0]}"

echo "1-GPU server node ${SERVER_HOST}"
exec ./main.sh --config-name experiment/hierarchical_server
