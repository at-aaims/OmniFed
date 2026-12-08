#!/bin/bash
# Llama-400M facility 2. TorchDist inside the facility. Leader gRPC rank 2.
# Combined 7-node job: server is host 0, this facility is the last 3.
# This facility alone: export SERVER_HOST and FACILITY_NODELIST. Calls ./main.sh.
set -euo pipefail

: "${SLURM_JOB_ID:?run this inside the salloc, or export SLURM_JOB_ID}"
: "${SLURM_JOB_NODELIST:?export SLURM_JOB_NODELIST from the salloc shell}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

source "$(dirname "$0")/select_site_nodes.sh"
select_site_nodes 4

echo "Llama-400M facility 2 nodes ${SLURM_NODELIST} server ${SERVER_HOST}"
exec ./main.sh --config-name experiment/hierarchical_llama400_facility2 \
    topology.num_clients="${SITE_NODE_COUNT}" \
    datamodule.num_federated_clients="${SITE_NODE_COUNT}"
