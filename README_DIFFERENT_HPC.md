# Run a facility from a different HPC

This guide is for the cross-HPC hierarchical setup:

- Server runs on one machine (for example, a Frontier login node).
- Facility 1 runs on one HPC allocation.
- Facility 2 runs on another HPC allocation.

Use this file when you are the user running one facility from a different HPC system.

## 1) Clone code and prepare environment

On your HPC:

```bash
cd /path/where/you/work
git clone https://github.com/at-aaims/OmniFed.git
```

Create or load a Python environment that matches your system GPU/driver stack, then set:

```bash
export PYEXE=/path/to/your/env/bin/python
export PYTHONPATH=/path/to/OmniFed_VT
```

## 2) Copy required Llama 400 files

We need all three directories on your HPC:

- `allenai_c4`
- `tokenizer_Mistral-7B-v0.1`
- `Llama-3.2-400M-Amharic`

Set paths:

```bash
export OMNIFED_DATA_DIR=/path/to/omnifed_data
export OMNIFED_C4_DISK="$OMNIFED_DATA_DIR/allenai_c4"
export OMNIFED_TOKENIZER_DIR="$OMNIFED_DATA_DIR/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="$OMNIFED_DATA_DIR/Llama-3.2-400M-Amharic"
```

## 3) Start allocation for your facility

Request the nodes for your facility on your scheduler. Stay inside that allocation shell.

If your script needs a specific host list, set:

```bash
export FACILITY_NODELIST=<host1,host2,host3>
```

If your allocation already represents exactly the facility nodes, you can keep `FACILITY_NODELIST` unset.

## 4) Point to the server

Set the server endpoint that both facilities can reach:

```bash
export SERVER_HOST=<server hostname or IP>
```

The server uses gRPC port `50051`, so networking/firewall must allow your HPC to reach `SERVER_HOST:50051`.

## 5) Start your facility

Run one script based on your role:

```bash
cd /path/to/OmniFed_VT
./scripts/hierarchical/omnifed_llama400_facility1.sh
```

or

```bash
cd /path/to/OmniFed_VT
./scripts/hierarchical/omnifed_llama400_facility2.sh
```

Use only one role per allocation.

## 6) What to check in logs

You should see:

- facility starts ranks and initializes TorchDist locally,
- leader rank connects to the server over gRPC,
- training runs local steps, then global aggregation rounds.

If connection fails, verify `SERVER_HOST`, route/firewall, and that the server is already running.
