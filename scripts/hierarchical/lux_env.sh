# lux_env.sh - job environment for Lux training runs.
#
# SOURCE this inside a Slurm allocation (a batch script or an salloc shell):
#     source /path/to/lux_env.sh
# Don't execute it (./lux_env.sh): the exports would vanish when it exits.
# Once sourced, srun passes every exported variable to every task on every node.

if [ -z "$SLURM_JOB_ID" ]; then
  echo "lux_env.sh: SLURM_JOB_ID is empty, so this is not inside an allocation." >&2
  echo "            Source it from a batch script or from an salloc shell." >&2
  return 1 2>/dev/null || exit 1
fi

# ---------------- Outbound internet through the OLCF proxy ----------------
export all_proxy=socks://proxy.ccs.ornl.gov:3128/
export ftp_proxy=ftp://proxy.ccs.ornl.gov:3128/
export http_proxy=http://proxy.ccs.ornl.gov:3128/
export https_proxy=http://proxy.ccs.ornl.gov:3128/
export no_proxy='localhost,127.0.0.0/8,*.ccs.ornl.gov'
export NO_PROXY="$no_proxy"

# ---------------- Bootstrap interface ----------------
# Compute nodes reach each other as luxNNN-frontend, so bootstrap over "frontend".
# The training code copies IF_NAME into NCCL_SOCKET_IFNAME.
export IF_NAME="frontend"
export NCCL_SOCKET_IFNAME="$IF_NAME"

# ---------------- MASTER_ADDR = first node of the allocation ----------------
_first_node=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)

if [ "$(hostname -s)" = "$_first_node" ]; then
  # Already on the first node (batch scripts always are; some salloc shells are too).
  MASTER_ADDR=$(ip -4 -o addr show dev "$IF_NAME" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1)
else
  # Somewhere else (e.g. salloc left you on a login node): ask the first node directly.
  MASTER_ADDR=$(srun --overlap -N1 -n1 -w "$_first_node" \
                  ip -4 -o addr show dev "$IF_NAME" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1)
fi

# Last resort: whatever the first node's name resolves to.
if [ -z "$MASTER_ADDR" ]; then
  MASTER_ADDR=$(getent hosts "$_first_node" | awk '{print $1}' | head -n1)
fi

export MASTER_ADDR
echo "MASTER_ADDR=$MASTER_ADDR (first node: $_first_node)"
unset _first_node

# ---------------- OLCF NIC pinning ----------------
unset UCX_NET_DEVICES
export SLURM_UCX_PINNING_ENABLE=1
export SLURM_UCX_PINNING_ALLOW_TCP=1

# ---------------- RCCL logging (remove once runs are clean) ----------------
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET

# ---------------- MIOpen cache: node-local, one per job ----------------
# /tmp is separate on every node, so each task creates it with mkdir -p at launch.
export MIOPEN_USER_DB_PATH="/tmp/miopen-cache-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"

# ---------------- Python ----------------
export PYTHON_BIN=/lustre/orion/world-shared/stf218/sahil/envs/omnifed-lux-py3/bin/python3
export PYTHONNOUSERSITE=1   # ignore ~/.local packages so they can't shadow the env