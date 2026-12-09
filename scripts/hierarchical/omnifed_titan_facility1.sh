#!/bin/bash
# Titan facility 1 inside an existing salloc. Does not sbatch.
# Run omnifed_titan_server.sh first and wait until it publishes the initial model.
set -euo pipefail

: "${PYEXE:?set PYEXE}"
: "${PYTHONPATH:?set PYTHONPATH}"
: "${OMNIFED_TORCHTITAN_SCRATCH:?set OMNIFED_TORCHTITAN_SCRATCH}"
: "${SLURM_JOB_ID:?run this inside the salloc, or export SLURM_JOB_ID}"
: "${SLURM_JOB_NODELIST:?export SLURM_JOB_NODELIST from the salloc shell}"

mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
SERVER_HOST="${HOSTS[0]}"
FACILITY_NODES="$(IFS=,; echo "${HOSTS[*]:1:4}")"
FACILITY_MASTER="${HOSTS[1]}"
HAND="${OMNIFED_TORCHTITAN_SCRATCH}/salloc_${SLURM_JOB_ID}"
SRC="${OMNIFED_TORCHTITAN_SCRATCH}/frozen/facility_1.json"

if [ ! -d "$HAND" ]; then
  echo "Missing $HAND. Run omnifed_titan_server.sh first."
  exit 1
fi

"$PYEXE" - "$SERVER_HOST" "$SRC" "$HAND/facility_1.json" <<'PY'
import json, sys
from pathlib import Path
host, src, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
frozen = json.loads(src.read_text())
comm = frozen["cfg"]["topology"].get("global_comm")
if isinstance(comm, dict) and "master_addr" in comm:
    comm["master_addr"] = host
dest.write_text(json.dumps(frozen, indent=2) + "\n")
print("facility 1 server", host)
print("wrote", dest)
PY

srun --jobid="$SLURM_JOB_ID" --exclusive --nodes=4 --ntasks=32 --ntasks-per-node=8 --gpus-per-node=8 \
  --nodelist="$FACILITY_NODES" \
  env OMNIFED_ROLE=client CLIENT_ID=0 FEDERATED_RANK=1 CLIENT_LEADER_RANK=0 \
  CLIENT_MASTER_ADDR="$FACILITY_MASTER" CLIENT_MASTER_PORT=29600 \
  SERVER_ADDR="$SERVER_HOST" \
  CLIENT_CHECKPOINT_ROOT="${OMNIFED_TORCHTITAN_SCRATCH}/job_${SLURM_JOB_ID}/client_0" \
  CFG_JSON="$HAND/facility_1.json" \
  bash -lc 'export HF_HOME="/tmp/${USER}/hf_cache/${SLURM_JOB_ID}/rank_${SLURM_PROCID}"; export HF_DATASETS_CACHE="${HF_HOME}/datasets"; export TRANSFORMERS_CACHE="${HF_HOME}/transformers"; mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"; exec "$PYEXE" -u -m src.omnifed.execution.slurm.torchtitan_worker --cfg-json "$CFG_JSON"'
