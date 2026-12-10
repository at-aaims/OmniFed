# Frontier

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_TARBALL="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env.tar.gz"
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export OMNIFED_C4_DISK="$OMNIFED_DATA_DIR/allenai_c4"
export OMNIFED_TOKENIZER_DIR="$OMNIFED_DATA_DIR/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="$OMNIFED_DATA_DIR/Llama-3.2-400M-Amharic"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
```

# Lux

```bash
module load rocm/7.2.4 miniforge3/26.3.2-3
conda activate /lustre/orion/world-shared/stf218/sahil/envs/omnifed-lux-py3
export OMNIFED_REPO="/lustre/orion/stf218/scratch/tyagis/OmniFed"
cd $OMNIFED_REPO
export ENV_TARBALL="/lustre/orion/stf218/world-shared/sahil/shruti-test-dir/omnifed_env.tar.gz"
export ENV_ROOT="/lustre/orion/world-shared/stf218/sahil/envs/omnifed-lux-py3"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/stf218/world-shared/sahil/shruti-test-dir/omnifed_llama400"
export OMNIFED_C4_DISK="$OMNIFED_DATA_DIR/allenai_c4"
export OMNIFED_TOKENIZER_DIR="$OMNIFED_DATA_DIR/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="$OMNIFED_DATA_DIR/Llama-3.2-400M-Amharic"
export PYTHONPATH=$OMNIFED_REPO
source scripts/hierarchical/lux_env.sh

export SERVER_HOST=<exact name the server printed in step 1>
export no_proxy="$no_proxy,$SERVER_HOST"; export NO_PROXY="$no_proxy"   # see below
unset FACILITY_NODELIST                     # use all 3 Lux nodes
```
For test run, follow instructions in [<u>LUX-SETUP.md</u>](LUX-SETUP.md).


# 1 yaml, 7 ranks, one sbatch

Login node. This submits the job. Do not run it inside an `salloc`.

```bash
export COMMON='overwrite=true slurm.account=gen150 slurm.partition=batch slurm.time=01:59:00 slurm.exclusive=true slurm.gres=null slurm.ntasks_per_node=1'
./main.sh --config-name experiment/hierarchical_cifar10_resnet18_fedavg \
  $COMMON \
  datamodule.train.dataset.download=false \
  datamodule.eval.dataset.download=false
```

# 1 GPU, interactive, 3 scripts

One server node and two facilities of 3 nodes. Each new window is a fresh shell, so paste the exports again. Copy `SLURM_JOB_ID` and `SLURM_JOB_NODELIST` from the `salloc` shell.

```bash
salloc -A gen150 -p extended -N 7 -t 03:00:00
echo "$SLURM_JOB_ID"
echo "$SLURM_JOB_NODELIST"
```

Server window. Wait until it is listening before starting a facility.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_server.sh
```

Facility 1 window.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export MIOPEN_USER_DB_PATH="/tmp/$USER/miopen-cache"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=1
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_facility1.sh
```

Facility 2 window.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export MIOPEN_USER_DB_PATH="/tmp/$USER/miopen-cache"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=1
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_facility2.sh
```

# Llama 400M, interactive, 3 scripts

Same 7-node allocation as the ResNet run: 1 server node, then two facilities of 3 GPUs. Each facility trains 8 batches, then the leaders sync. Two rounds. Evaluation is off.

```bash
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
salloc -A gen150 -p extended -N 7 -t 03:00:00
echo "$SLURM_JOB_ID"
echo "$SLURM_JOB_NODELIST"
```

Server window. Wait until it is listening before starting a facility.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_llama400_server.sh
```

Facility 1 window.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export MIOPEN_USER_DB_PATH="/tmp/$USER/miopen-cache"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=1
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_llama400_facility1.sh
```

Facility 2 window.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
export MIOPEN_USER_DB_PATH="/tmp/$USER/miopen-cache"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=1
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_llama400_facility2.sh
```

# Llama 400M, server on Frontier login node, facilities split across HPC systems

Use this when the server runs on a Frontier login node, facility 1 runs on Frontier compute nodes, and facility 2 runs on a different HPC.

## 0) Stage Llama 400 files in a shared location (Frontier)

From Frontier, copy the three required assets: Not sure about the location yet.

## 1) Start server on Frontier login node

Do not use `salloc` for this server script.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_C4_DISK="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/allenai_c4"
export OMNIFED_TOKENIZER_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="/lustre/orion/gen150/scratch/shruti2395/omnifed_data/Llama-3.2-400M-Amharic"
export SERVER_HOST="<login node hostname or IP facilities can reach>"
./scripts/hierarchical/omnifed_llama400_server_loginNode.sh
```

## 2) Start facility 1 on Frontier compute nodes

In a separate terminal, request compute nodes for facility 1:

```bash
salloc -A gen150 -p extended -N 3 -t 03:00:00
```

Then run:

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
export SERVER_HOST="<same SERVER_HOST used by login-node server>"
unset FACILITY_NODELIST
./scripts/hierarchical/omnifed_llama400_facility1.sh
```

## 3) Start facility 2 on a different HPC

On the second HPC, the user must set paths for that machine/environment and point to the same `SERVER_HOST`.

```bash
# Example placeholders: update to local paths on that HPC
export PYEXE="/path/to/env/bin/python"
export PYTHONPATH="/path/to/OmniFed_VT"
export OMNIFED_DATA_DIR="/path/to/omnifed_data"
export OMNIFED_C4_DISK="$OMNIFED_DATA_DIR/allenai_c4"
export OMNIFED_TOKENIZER_DIR="$OMNIFED_DATA_DIR/tokenizer_Mistral-7B-v0.1"
export OMNIFED_LLAMA400_WEIGHTS="$OMNIFED_DATA_DIR/Llama-3.2-400M-Amharic"
export SERVER_HOST="<same SERVER_HOST used by login-node server>"
export FACILITY_NODELIST="<comma-separated nodes for this facility if needed>"
cd /path/to/OmniFed_VT
./scripts/hierarchical/omnifed_llama400_facility2.sh
```

Facility 2 can run with any number of nodes that are available to that site.

# TorchTitan, interactive, 3 scripts

Freeze on the login node first. `--sbatch` is a different run. These scripts read the three JSON files and do not submit a job.

```bash
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT:/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_HF_ASSETS="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/assets/hf/Llama-3.1-8B"
export TORCHTITAN_DATASET="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/tests/assets/c4_test"
export OMNIFED_TORCHTITAN_SCRATCH="/lustre/orion/gen150/scratch/shruti2395/omnifed_titan"
"$PYEXE" -m src.omnifed.execution.slurm.freeze_hierarchical_titan \
  --output-dir "$OMNIFED_TORCHTITAN_SCRATCH/frozen"
```

One server node and two facilities of 4 nodes.

```bash
salloc -A gen150 -p extended -N 9 -t 03:00:00
echo "$SLURM_JOB_ID"
echo "$SLURM_JOB_NODELIST"
```

Server window. Wait until it publishes the initial model before starting a facility.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT:/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_HF_ASSETS="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/assets/hf/Llama-3.1-8B"
export TORCHTITAN_DATASET="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/tests/assets/c4_test"
export OMNIFED_TORCHTITAN_SCRATCH="/lustre/orion/gen150/scratch/shruti2395/omnifed_titan"
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_titan_server.sh
```

Facility 1 window.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT:/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_HF_ASSETS="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/assets/hf/Llama-3.1-8B"
export TORCHTITAN_DATASET="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/tests/assets/c4_test"
export OMNIFED_TORCHTITAN_SCRATCH="/lustre/orion/gen150/scratch/shruti2395/omnifed_titan"
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_titan_facility1.sh
```

Facility 2 window.

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT:/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed"
export TORCHTITAN_HF_ASSETS="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/assets/hf/Llama-3.1-8B"
export TORCHTITAN_DATASET="/lustre/orion/gen150/proj-shared/shared_titan/torchtitan-omnifed/tests/assets/c4_test"
export OMNIFED_TORCHTITAN_SCRATCH="/lustre/orion/gen150/scratch/shruti2395/omnifed_titan"
export SLURM_JOB_ID=<job id>
export SLURM_JOB_NODELIST='<nodelist>'
./scripts/hierarchical/omnifed_titan_facility2.sh
```
