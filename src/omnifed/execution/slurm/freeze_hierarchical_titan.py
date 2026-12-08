"""Freeze three simulated hierarchical Titan yamls and optionally sbatch.

``./main.sh`` still refuses hierarchical + Titan. Centralized and
decentralized Titan jobs still go through ``TorchTitanSlurmLauncher`` and
one shared JSON.

This command writes three JSON files. ``--sbatch`` then writes one script
with the Frontier env block, ``scontrol`` for the server hostname, and three
``srun``s. That script is not ``omnifed_torchtitan_slurm.sh``.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from src.omnifed.checkpoint.hybrid_round_checkpoint import (
    resolve_experiment_checkpoint_dir,
)
from src.omnifed.execution.slurm.config import SlurmConfig
from src.omnifed.execution.slurm.environment import build_frontier_setup_lines
from src.omnifed.execution.slurm.frozen_config import (
    load_frozen_run_config,
    write_frozen_run_config,
)

# Hydra names under conf/experiment/. Not passed to ./main.sh.
HIERARCHICAL_TITAN_CONFIGS = (
    ("server", "experiment/torchtitan_hierarchical_server"),
    ("facility_1", "experiment/torchtitan_hierarchical_facility_1"),
    ("facility_2", "experiment/torchtitan_hierarchical_facility_2"),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def repo_conf_dir() -> Path:
    return repo_root() / "conf"


def freeze_hierarchical_titan_configs(
    output_dir: str,
    overrides: list[str] | None = None,
) -> dict[str, str]:
    """Compose each yaml and write ``server.json``, ``facility_1.json``, ``facility_2.json``."""
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(repo_conf_dir())):
        for stem, config_name in HIERARCHICAL_TITAN_CONFIGS:
            cfg = compose(config_name=config_name, overrides=list(overrides or []))
            hydra_output_dir = str(destination)
            ckpt_dir = resolve_experiment_checkpoint_dir(cfg) or os.path.join(
                hydra_output_dir, "engine", "ckpt"
            )
            written[stem] = write_frozen_run_config(
                destination / f"{stem}.json",
                cfg,
                hydra_output_dir,
                ckpt_dir,
            )
    return written


def _slurm_config(cfg: Any) -> SlurmConfig:
    raw = cfg.slurm
    payload = {
        key: value
        for key, value in raw.items()
        if key in {item.name for item in dataclasses.fields(SlurmConfig)}
    }
    return SlurmConfig(**payload)


def _require_same(left: int, right: int, label: str) -> int:
    if left != right:
        raise ValueError(f"facility 1 and facility 2 {label} differ: {left} vs {right}")
    return left


def write_hierarchical_titan_sbatch(output_dir: str, tarball: str) -> str:
    """Write one sbatch script. Does not call ``sbatch`` and does not touch the centralized script."""
    if not str(tarball).strip():
        raise RuntimeError("ENV_TARBALL is not set. No script was written.")

    destination = Path(output_dir).resolve()
    server = load_frozen_run_config(destination / "server.json").cfg
    facility_1 = load_frozen_run_config(destination / "facility_1.json").cfg
    facility_2 = load_frozen_run_config(destination / "facility_2.json").cfg

    nodes_per_client = _require_same(
        int(facility_1.torchtitan.subclusters.nodes_per_client),
        int(facility_2.torchtitan.subclusters.nodes_per_client),
        "nodes_per_client",
    )
    gpus_per_node = _require_same(
        int(facility_1.torchtitan.subclusters.gpus_per_node),
        int(facility_2.torchtitan.subclusters.gpus_per_node),
        "gpus_per_node",
    )
    leader_rank = int(facility_1.torchtitan.subclusters.leader_rank)
    master_port_base = int(facility_1.torchtitan.subclusters.master_port_base)
    server_port = int(server.torchtitan.federated.server_port)
    checkpoint_root = str(facility_1.torchtitan.subclusters.checkpoint_root)
    server_nodes = int(server.slurm.nodes)

    sconf = _slurm_config(server)
    if not sconf.account:
        raise RuntimeError(
            "slurm.account is not set. Pass slurm.account=... No script was written."
        )
    sconf.nodes = server_nodes + 2 * nodes_per_client
    sconf.ntasks = None
    sconf.ntasks_per_node = gpus_per_node
    sconf.gpus_per_node = gpus_per_node
    sconf.gpus_per_task = None
    sconf.gres = None
    sconf.work_dir = str(repo_root())
    sconf.setup_lines = build_frontier_setup_lines(tarball)
    sconf.stdout = str(destination / "slurm-%j.out")
    sconf.stderr = str(destination / "slurm-%j.err")

    worker = "bash -lc " + shlex.quote(
        'if [ -n "${ROCR_VISIBLE_DEVICES:-}" ] && [ -z "${HIP_VISIBLE_DEVICES:-}" ]; then '
        'export HIP_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"; '
        "fi; "
        "unset ROCR_VISIBLE_DEVICES; "
        'export HF_HOME="/mnt/bb/${USER}/hf_cache/${SLURM_JOB_ID}/rank_${SLURM_PROCID}"; '
        'export HF_DATASETS_CACHE="${HF_HOME}/datasets"; '
        'export TRANSFORMERS_CACHE="${HF_HOME}/transformers"; '
        'mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"; '
        'echo "[worker] hostname=$(hostname) HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-<unset>}"; '
        'exec "$PYEXE" -u -m src.omnifed.execution.slurm.torchtitan_worker --cfg-json "$CFG_JSON"'
    )

    lines = ["#!/bin/bash"]
    lines += sconf.sbatch_lines()
    lines += ["set -euo pipefail"]
    lines += sconf.setup_lines + [""]
    lines += [
        f'export PYTHONPATH="{sconf.work_dir}:${{PYTHONPATH:-}}"',
        'export PYEXE="${PYEXE:-python}"',
        'mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")',
        'SERVER_HOST="${HOSTS[0]}"',
        f'CHECKPOINT_ROOT="{checkpoint_root}/job_${{SLURM_JOB_ID}}"',
        'mkdir -p "$CHECKPOINT_ROOT"',
        f'SERVER_JSON_SRC="{destination / "server.json"}"',
        f'FACILITY_1_JSON_SRC="{destination / "facility_1.json"}"',
        f'FACILITY_2_JSON_SRC="{destination / "facility_2.json"}"',
        "fill_master_addr() {",
        '    "$PYEXE" - "$1" "$2" "$SERVER_HOST" <<\'PY\'',
        "import json, sys",
        "src, dest, host = sys.argv[1], sys.argv[2], sys.argv[3]",
        "with open(src) as handle:",
        "    frozen = json.load(handle)",
        'topology = frozen["cfg"]["topology"]',
        'for name in ("local_comm", "global_comm"):',
        "    comm = topology.get(name)",
        '    if isinstance(comm, dict) and "master_addr" in comm:',
        '        comm["master_addr"] = host',
        "with open(dest, 'w') as handle:",
        "    json.dump(frozen, handle, indent=2)",
        "    handle.write('\\n')",
        "PY",
        "}",
        'fill_master_addr "$SERVER_JSON_SRC" "$CHECKPOINT_ROOT/server.json"',
        'fill_master_addr "$FACILITY_1_JSON_SRC" "$CHECKPOINT_ROOT/facility_1.json"',
        'fill_master_addr "$FACILITY_2_JSON_SRC" "$CHECKPOINT_ROOT/facility_2.json"',
        "",
        "srun --exclusive --nodes=1 --ntasks=1 \\",
        '    --nodelist="$SERVER_HOST" \\',
        "    env OMNIFED_ROLE=server \\",
        "    FEDERATED_RANK=0 \\",
        '    CFG_JSON="$CHECKPOINT_ROOT/server.json" \\',
        '    CHECKPOINT_ROOT="$CHECKPOINT_ROOT" \\',
        f"    {worker} &",
        "",
        f"SERVER_PORT={server_port}",
        "SERVER_READY=0",
        'echo "[setup] waiting for gRPC server at ${SERVER_HOST}:${SERVER_PORT}"',
        "for attempt in $(seq 1 120); do",
        '    if timeout 2 bash -c "</dev/tcp/${SERVER_HOST}/${SERVER_PORT}" 2>/dev/null; then',
        "        SERVER_READY=1",
        '        echo "[setup] gRPC server is reachable"',
        "        break",
        "    fi",
        '    echo "[setup] server not ready: attempt ${attempt}/120"',
        "    sleep 5",
        "done",
        'if [ "$SERVER_READY" -ne 1 ]; then',
        '    echo "[setup] ERROR: gRPC server did not become ready"',
        "    exit 1",
        "fi",
        "",
    ]

    for client_id, stem in ((0, "facility_1"), (1, "facility_2")):
        first_node = server_nodes + client_id * nodes_per_client
        world_size = nodes_per_client * gpus_per_node
        lines += [
            f'CLIENT_{client_id}_NODES=$(IFS=,; echo "${{HOSTS[*]:{first_node}:{nodes_per_client}}}")',
            f'CLIENT_{client_id}_MASTER="${{HOSTS[{first_node}]}}"',
            f"srun --exclusive --nodes={nodes_per_client} --ntasks={world_size} --ntasks-per-node={gpus_per_node} \\",
            f'    --nodelist="$CLIENT_{client_id}_NODES" \\',
            "    env OMNIFED_ROLE=client \\",
            f"    CLIENT_ID={client_id} \\",
            f"    FEDERATED_RANK={client_id + 1} \\",
            f"    CLIENT_LEADER_RANK={leader_rank} \\",
            f'    CLIENT_MASTER_ADDR="$CLIENT_{client_id}_MASTER" \\',
            f"    CLIENT_MASTER_PORT={master_port_base + client_id} \\",
            '    SERVER_ADDR="$SERVER_HOST" \\',
            f'    CFG_JSON="$CHECKPOINT_ROOT/{stem}.json" \\',
            f'    CLIENT_CHECKPOINT_ROOT="$CHECKPOINT_ROOT/client_{client_id}" \\',
            f"    {worker} &",
            "",
        ]

    lines += ["wait", 'echo "All Torchtitan subclusters completed"']
    script_path = destination / "torchtitan_hierarchical_sbatch.sh"
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(script_path, 0o755)
    return str(script_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Write three frozen JSON files for simulated hierarchical Titan. "
            "--sbatch also submits one script with three sruns."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--sbatch",
        action="store_true",
        help="Write the sbatch script and submit it. Omit to only write the JSON files.",
    )
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    paths = freeze_hierarchical_titan_configs(args.output_dir, args.overrides)
    print(f"SERVER_CFG={paths['server']}")
    print(f"FACILITY_1_CFG={paths['facility_1']}")
    print(f"FACILITY_2_CFG={paths['facility_2']}")
    if not args.sbatch:
        return

    tarball = os.environ.get("ENV_TARBALL", "").strip()
    if not os.environ.get("OMNIFED_DATA_DIR", "").strip():
        raise RuntimeError("OMNIFED_DATA_DIR is not set. No job was submitted.")
    script_path = write_hierarchical_titan_sbatch(args.output_dir, tarball)
    response = subprocess.check_output(["sbatch", script_path], text=True).strip()
    print(response)


if __name__ == "__main__":
    main()
