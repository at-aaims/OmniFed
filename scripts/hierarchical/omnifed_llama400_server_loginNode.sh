#!/bin/bash
# Llama-400M hierarchical server in this shell, on the login node.
# Does not srun and does not sbatch. The 7-node script is omnifed_llama400_server.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

: "${PYEXE:?set PYEXE to the python for this machine}"
: "${OMNIFED_C4_DISK:?set OMNIFED_C4_DISK}"
: "${OMNIFED_TOKENIZER_DIR:?set OMNIFED_TOKENIZER_DIR}"
: "${OMNIFED_LLAMA400_WEIGHTS:?set OMNIFED_LLAMA400_WEIGHTS}"

if [ -z "${SERVER_HOST:-}" ]; then
    SERVER_HOST="$(hostname -f 2>/dev/null || hostname)"
fi
export SERVER_HOST

# One process on this host. Do not keep a compute-node list from salloc.
unset SLURM_STEP_NODELIST || true
export SLURM_PROCID=0
export SLURM_NTASKS=1
export SLURM_LOCALID=0
export SLURM_NODEID=0
export SLURM_NODELIST="$SERVER_HOST"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if ! scontrol show hostnames "$SERVER_HOST" >/dev/null; then
    echo "scontrol cannot expand SERVER_HOST=${SERVER_HOST}" >&2
    exit 1
fi

echo "Llama-400M login-node server ${SERVER_HOST} port 50051"
echo "Facilities set SERVER_HOST=${SERVER_HOST}"

"$PYEXE" -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. ./src/omnifed/communicator/grpc.proto
"$PYEXE" -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. ./src/omnifed/hierarchical/communicator/global_grpc.proto

CFG_JSON=$("$PYEXE" - "$ROOT" <<'PY'
import sys
from datetime import datetime
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from src.omnifed.execution.slurm.frozen_config import write_frozen_run_config

root = Path(sys.argv[1]).resolve()
GlobalHydra.instance().clear()
with initialize_config_dir(version_base=None, config_dir=str(root / "conf")):
    cfg = compose(config_name="experiment/hierarchical_llama400_server")
stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
out = root / "outputs" / stamp / "experiment" / "hierarchical_llama400_server"
ckpt = out / "engine" / "ckpt"
path = write_frozen_run_config(
    out / "engine_frozen.json", cfg, str(out), str(ckpt)
)
print(path)
PY
)

exec "$PYEXE" -u -m src.omnifed.execution.slurm.slurm_worker --cfg-json "$CFG_JSON"
