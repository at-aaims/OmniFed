# Common

```bash
module load miniforge3/23.11.0-0
conda activate /lustre/orion/gen150/proj-shared/shared_titan/omnifed_env
cd /lustre/orion/gen150/scratch/shruti2395/OmniFed_VT
export ENV_TARBALL="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env.tar.gz"
export ENV_ROOT="/lustre/orion/gen150/proj-shared/shared_titan/omnifed_env"
export PYEXE="$ENV_ROOT/bin/python"
export OMNIFED_DATA_DIR="/lustre/orion/gen150/scratch/shruti2395/omnifed_data"
export PYTHONPATH="/lustre/orion/gen150/scratch/shruti2395/OmniFed_VT"
```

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
