#!/bin/bash
# Llama-400M facility 1 inside an existing 7-node allocation.
# Three ranks, TorchDist. Leader gRPC rank 1. Calls ./main.sh.
set -euo pipefail

: "${SLURM_JOB_ID:?run this inside the salloc, or export SLURM_JOB_ID}"
: "${SLURM_JOB_NODELIST:?export SLURM_JOB_NODELIST from the salloc shell}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

mapfile -t ALL < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export SERVER_HOST="${ALL[0]}"
export SLURM_NODELIST="$(IFS=,; echo "${ALL[*]:1:3}")"

echo "Llama-400M facility 1 nodes ${SLURM_NODELIST} server ${SERVER_HOST}"
exec ./main.sh --config-name experiment/hierarchical_llama400_facility1
