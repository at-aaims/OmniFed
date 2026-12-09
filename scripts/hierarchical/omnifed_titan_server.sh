#!/bin/bash
# Titan server inside an existing salloc. Does not sbatch.
# Run this first. Facility scripts need the directory this creates.
set -euo pipefail

: "${PYEXE:?set PYEXE}"
: "${OMNIFED_TORCHTITAN_SCRATCH:?set OMNIFED_TORCHTITAN_SCRATCH}"
: "${SLURM_JOB_ID:?run this inside the salloc}"
: "${SLURM_JOB_NODELIST:?run this inside the salloc}"

mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
SERVER_HOST="${HOSTS[0]}"
HAND="${OMNIFED_TORCHTITAN_SCRATCH}/salloc_${SLURM_JOB_ID}"
SRC="${OMNIFED_TORCHTITAN_SCRATCH}/frozen/server.json"

mkdir -p "$HAND"

"$PYEXE" - "$SERVER_HOST" "$SRC" "$HAND/server.json" <<'PY'
import json, sys
from pathlib import Path
host, src, dest = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
frozen = json.loads(src.read_text())
comm = frozen["cfg"]["topology"].get("local_comm")
if isinstance(comm, dict) and "master_addr" in comm:
    comm["master_addr"] = host
dest.write_text(json.dumps(frozen, indent=2) + "\n")
print("server", host)
print("wrote", dest)
PY

srun --jobid="$SLURM_JOB_ID" --exclusive --nodes=1 --ntasks=1 --gpus-per-node=8 \
  --nodelist="$SERVER_HOST" \
  env OMNIFED_ROLE=server FEDERATED_RANK=0 \
  CFG_JSON="$HAND/server.json" \
  "$PYEXE" -u -m src.omnifed.execution.slurm.torchtitan_worker --cfg-json "$HAND/server.json"
