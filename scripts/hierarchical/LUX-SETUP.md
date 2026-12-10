# Cross-facility run: server on a Frontier login node, facility 1 on Frontier, facility 2 on Lux

Llama-400M hierarchical FL across two OLCF systems:

```
Frontier facility 1 leader ──gRPC, direct────────────────────────────────▶ Frontier login node :50051  (server)
Lux facility 2 leader ──gRPC──▶ first Lux node :50051 ══SSH tunnel══▶ Frontier login node localhost:50051
```

Only each facility's leader (rank 0) talks to the server. The other ranks use TorchDist inside their own cluster.

**Why the tunnel.** The Frontier login node accepts port 50051 from inside Frontier, but rejects it from Lux compute nodes (`Connection refused`, even with a listener running). Port 22 is open from Lux, so facility 2 reaches the server through an SSH tunnel that runs on the first Lux node. If OLCF later opens port 50051 to Lux, see [Without the tunnel](#without-the-tunnel).

## Shells

You need five terminals. Each is a separate shell: variables never carry from one to another.

| Name | Machine | Used for |
|---|---|---|
| **F-SRV** | Frontier login node that runs the server (this doc uses login05) | gRPC server, test listener |
| **F-FAC** | Frontier, inside an `salloc` | facility 1 |
| **F-TEST** | any other Frontier login node | connection tests only |
| **L-A** | Lux, inside the `salloc` | environment, tests, facility 2 |
| **L-B** | Lux login node, attached to L-A's job | SSH tunnel |

Set this in every shell:

```bash
export FRONTIER_LOGIN=login05.frontier.olcf.ornl.gov
```

Logging in to `frontier.olcf.ornl.gov` puts you on a random login node. To reach a specific one, run `ssh login05` from any Frontier login node, then check with `hostname`.

## 1. Allocate Lux and set up the environment (L-A)

```bash
# Lux login node
salloc -A stf218 -p batch -N3 -t 23:00:00 --gpus-per-node=8
```

Everything below runs **inside the salloc shell, after `salloc`**:

```bash
module load rocm/7.2.4 miniforge3/26.3.2-3
conda activate /lustre/orion/world-shared/stf218/sahil/envs/omnifed-lux-py3
export OMNIFED_REPO="/lustre/orion/stf218/scratch/tyagis/OmniFed"
cd "$OMNIFED_REPO"
export ENV_TARBALL="/lustre/orion/stf218/world-shared/sahil/shruti-test-dir/omnifed_env.tar.gz"
export ENV_ROOT="/lustre/orion/world-shared/stf218/sahil/envs/omnifed-lux-py3"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/stf218/world-shared/sahil/shruti-test-dir/omnifed_llama400"
export OMNIFED_C4_DISK="$OMNIFED_DATA_DIR/allenai_c4"
export OMNIFED_TOKENIZER_DIR="$OMNIFED_DATA_DIR/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="$OMNIFED_DATA_DIR/Llama-3.2-400M-Amharic"
export PYTHONPATH="$OMNIFED_REPO"
source scripts/hierarchical/lux_env.sh
export FRONTIER_LOGIN=login05.frontier.olcf.ornl.gov
unset FACILITY_NODELIST
echo "SLURM_EXPORT_ENV=${SLURM_EXPORT_ENV:-<unset>}"
echo "job $SLURM_JOB_ID nodes $SLURM_JOB_NODELIST"
```

- `lux_env.sh` is for Lux only: source it in L-A and nowhere else. It stops if it isn't inside an allocation, and its path is `scripts/hierarchical/lux_env.sh`, not the repo root.
- It sets the OLCF proxy, the `frontend` network interface for RCCL, `MASTER_ADDR` (first Lux node), a per-job MIOpen cache in `/tmp`, and `PYTHONNOUSERSITE=1`.
- `srun` copies L-A's environment to every task on every Lux node (`--export=ALL` is the default). The `SLURM_EXPORT_ENV` line only prints a value. It must show `<unset>` or `ALL`; `NONE` would mean `srun` drops your exports.
- Write down the job ID and node list. L-B needs them.

## 2. Check the environment on every Lux node (L-A)

```bash
srun --overlap -N3 --ntasks-per-node=1 -l bash -lc \
  'echo "$(hostname -s) PYEXE=$PYEXE python=$(command -v python) IF=$NCCL_SOCKET_IFNAME PYTHONPATH=$PYTHONPATH"; "$PYEXE" -c "import torch; print(torch.__version__, torch.__file__)"'
```

All three nodes should print the same values. `bash -lc` is deliberate: the launcher starts workers in a login shell, which re-reads `~/.bashrc` and `~/.bash_profile` after `srun` hands over the environment. If values differ, look for lines that override them:

```bash
grep -nE 'conda (activate|init)|module (load|purge|reset|restore)|PYTHONPATH|LD_LIBRARY_PATH' ~/.bashrc ~/.bash_profile ~/.profile
```

Check the data paths are readable:

```bash
ls -d "$OMNIFED_C4_DISK" "$OMNIFED_TOKENIZER_DIR" "$OMNIFED_LLAMA400_WEIGHTS"
```

**MASTER_ADDR inside Lux.** `slurm_worker.py` ignores the exported `MASTER_ADDR` and uses the first node's hostname instead. Check that the hostname resolves to the address `lux_env.sh` found:

```bash
first=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
getent hosts "$first"; echo "lux_env.sh: $MASTER_ADDR"
```

If the two addresses differ, TorchDist rendezvous inside facility 2 goes over a different network from RCCL and may hang. That needs a change in `_first_host_from_nodelist()`.

## 3. Test the connections (no FL server needed)

### 3.1 Start a test listener (F-SRV)

```bash
hostname                      # must match $FRONTIER_LOGIN
ss -ltn | grep ':50051'       # should print nothing; a line means the port is taken
python3 - <<'PY'
import socket
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", 50051)); s.listen()
print("test listener on 50051 (Ctrl-C to stop)", flush=True)
while True:
    c, addr = s.accept()
    print("connection from", addr, flush=True)
    c.sendall(b"hello from login05\n"); c.close()
PY
```

It accepts a connection, prints who connected and replies with one line. It reads and serves nothing else. Leave it running through 3.6. If `python3` isn't on the path, use the OmniFed env's python.

### 3.2 Frontier login node to server (F-TEST)

```bash
timeout 5 bash -c "exec 3<>/dev/tcp/$FRONTIER_LOGIN/50051 && head -n1 <&3" || echo "NOT reachable"
```

Expected: `hello from login05`.

### 3.3 Frontier compute nodes to server (F-FAC)

After the `salloc` in 4.2 and `export FRONTIER_LOGIN=...`:

```bash
srun --overlap -N1 -n1 bash -c \
  'timeout 5 bash -c "exec 3<>/dev/tcp/$FRONTIER_LOGIN/50051 && head -n1 <&3" || echo "NOT reachable"'
```

Expected: `hello from login05`. This is the path facility 1 uses. If it fails, facility 1 needs a tunnel too.

### 3.4 Lux compute nodes to server, direct (L-A)

```bash
srun --overlap -N3 --ntasks-per-node=1 -l bash -c \
  'timeout 5 bash -c "exec 3<>/dev/tcp/$FRONTIER_LOGIN/50051 && head -n1 <&3" || echo "NOT reachable"'
```

Expected today: `Connection refused` on every node, and the listener prints nothing. That is the login node's firewall. If you get `hello from login05`, the port has been opened: see [Without the tunnel](#without-the-tunnel).

Reading a failure:

- **`Connection refused`, immediately:** the host answered "no". Either nothing is listening, or a firewall rejects the port.
- **`NOT reachable` after 5 seconds, with no other message:** something on the way silently drops the connection.
- `ping` only shows that the route works. It does not test a port.

These tests use bash's `/dev/tcp`, which ignores proxy variables, so they test the direct path.

### 3.5 Lux compute nodes to the SSH port (L-A)

```bash
srun --overlap -N1 -n1 bash -c \
  'timeout 5 bash -c "exec 3<>/dev/tcp/$FRONTIER_LOGIN/22 && head -n1 <&3" || echo "NOT reachable"'
```

Expected: a line starting with `SSH-2.0-`. Without it, the tunnel cannot work.

### 3.6 Through the tunnel (L-B, then L-A)

Start the tunnel in L-B as in 4.3. Then in L-A:

```bash
first=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
srun --overlap -N3 --ntasks-per-node=1 -l bash -c \
  "timeout 5 bash -c 'exec 3<>/dev/tcp/$first/50051 && head -n1 <&3' || echo NOT reachable"
```

Expected: three `hello from login05` lines. F-SRV shows three `connection from ('127.0.0.1', ...)` lines, because tunnelled traffic arrives as local connections. A direct test from Frontier shows a `172.30.x.x` address instead.

Leave the tunnel running: the real run uses it as it is.

### 3.7 Stop the listener (F-SRV)

Press Ctrl-C. The server cannot use port 50051 while the listener runs.

## 4. Real run

Order: server, then tunnel, then facilities. A facility leader retries the server 36 times, 5 seconds apart (about 3 minutes), then stops.

### 4.1 Server (F-SRV)

No `salloc` and no `lux_env.sh`.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
export FRONTIER_LOGIN=login05.frontier.olcf.ornl.gov
export SERVER_HOST="$FRONTIER_LOGIN"
./scripts/hierarchical/omnifed_llama400_server_loginNode.sh
```

Wait for `Server listening on port 50051`. The earlier line `Llama-400M login-node server ... port 50051` prints before the port is open.

### 4.2 Facility 1 (F-FAC)

```bash
salloc -A gen150 -p extended -N 3 -t 03:00:00
```

Inside the salloc shell:

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
export MIOPEN_USER_DB_PATH="/tmp/$USER/miopen-cache"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=1
export FRONTIER_LOGIN=login05.frontier.olcf.ornl.gov
export SERVER_HOST="$FRONTIER_LOGIN"
unset FACILITY_NODELIST
./scripts/hierarchical/omnifed_llama400_facility1.sh
```

Facility 1 connects to the server directly. No tunnel, no `lux_env.sh`.

### 4.3 Tunnel (L-B)

Open a new terminal, `ssh lux.olcf.ornl.gov`, then:

```bash
export SLURM_JOB_ID=<job id from L-A>
export SLURM_JOB_NODELIST='<node list from L-A>'
export FRONTIER_LOGIN=login05.frontier.olcf.ornl.gov
first=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
srun --jobid="$SLURM_JOB_ID" --overlap -N1 -n1 -w "$first" --pty \
  ssh -N -o HostbasedAuthentication=no -o ExitOnForwardFailure=yes -o ServerAliveInterval=60 \
      -L 0.0.0.0:50051:localhost:50051 "$USER@$FRONTIER_LOGIN"
```

Type your PIN and token code at `Enter PASSCODE:`. When it goes silent, the tunnel is up (`-N` means no remote shell). Leave it running for the whole run.

### 4.4 Facility 2 (L-A)

```bash
export SERVER_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)   # the tunnel's node
export no_proxy="$no_proxy,$SERVER_HOST"; export NO_PROXY="$no_proxy"
./scripts/hierarchical/omnifed_llama400_facility2.sh
```

- The `no_proxy` line is required. `lux_env.sh` sets `http_proxy`/`https_proxy`, gRPC follows those variables, and OmniFed's gRPC client does not turn that off. Without the line, the leader sends its connection to the OLCF proxy instead of the tunnel.
- Run the script directly in L-A, not inside `srun`. It starts its own `srun`.

### 4.5 What to look for

- F-SRV: `Server listening on port 50051`.
- Each facility leader: `rank=... | addr=<SERVER_HOST>:50051`, then `Register | success=True`.
- `Retry N/36 | 5.0s delay`: the leader cannot reach the server yet. After 36 tries it stops with `Failed to connect to server <host>:50051 after 36 retries`.
- Facility 2 workers: `[main] rank=... MASTER_ADDR=<first Lux node>`.

When the run is done, stop the tunnel in L-B with Ctrl-C and exit the allocations.

## 5. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `lux_env.sh: SLURM_JOB_ID is empty` | Sourced outside an allocation | `salloc` first. In an extra window, export `SLURM_JOB_ID` and `SLURM_JOB_NODELIST` before sourcing. |
| `lux_env.sh: No such file or directory` | Wrong path | From the repo root: `source scripts/hierarchical/lux_env.sh` |
| Section 2 values differ between nodes | `~/.bashrc` or `~/.bash_profile` overrides them | Remove or guard the lines the `grep` finds. |
| Lux direct test (3.4): `Connection refused` while the listener runs | Login node firewall rejects 50051 from Lux | Use the tunnel. |
| Tunnel test (3.6): `Connection refused` | Tunnel not up yet (L-B still at `Enter PASSCODE:`), or it exited | Finish the login in L-B, or restart the tunnel. |
| L-B: `could not open any host key`, `ssh_keysign: no reply` | SSH tried host-based login from a compute node | Harmless. `-o HostbasedAuthentication=no` hides them. |
| L-B: `administratively prohibited` | Port forwarding is disabled on the login node | The tunnel cannot work. Ask OLCF. |
| L-B: `open failed: connect failed` when a client connects | Nothing listening on port 50051 on the login node (server not started or exited) | Start the server. If it is up, use `127.0.0.1` in place of `localhost` in `-L`. |
| L-B: `Address already in use` or `Could not request local forwarding` | An earlier tunnel is still running on that node | Stop the old tunnel (Ctrl-C in its window), then start again. |
| Server fails to bind port 50051 | Test listener still running, or someone else uses 50051 on that login node | Ctrl-C the listener. Check with `ss -ltnp \| grep :50051`. |
| Lux leader: `Retry N/36` | Tunnel down, wrong `SERVER_HOST`, or `no_proxy` line missing | Check L-B. In L-A: `echo $SERVER_HOST; echo $no_proxy`. |
| Frontier leader: `Retry N/36` | Server not listening, or wrong `FRONTIER_LOGIN` | Check the F-SRV log. Rerun 3.3 with the listener. |

## 6. Notes

- **Speed.** Facility 2's model traffic goes through one encrypted SSH connection: about 1.6 GB each way per round if Llama-400M's weights travel as fp32. Facility 2's communication will be slower than facility 1's. Keep that in mind when comparing communication times.
- **Tunnel lifetime.** The tunnel lasts as long as the SSH session and the Lux job. Restarting it needs a new passcode. A new allocation has a new first node; `$first` picks it up.
- **Exposure.** While the tunnel runs, anyone on the Lux network can connect to port 50051 on the first Lux node and reach the server. The gRPC link has no encryption or authentication either way.
- **Same code on both systems.** The Frontier checkout (`OmniFed_VT`) and the Lux checkout (`OmniFed`) must be at the same commit, so configs and `.proto` files match. Check with `git -C <repo> rev-parse --short HEAD` on each.
- **GPUs used.** The facility launcher starts one task with one GPU per node, so facility 2 uses 3 of the 24 GPUs it allocates.

### Without the tunnel

If OLCF allows inbound TCP 50051 to the login node from Lux (test 3.4 prints `hello from login05`), skip L-B. In L-A, set `export SERVER_HOST=$FRONTIER_LOGIN` and keep the `no_proxy` line.
