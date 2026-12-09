from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


@dataclass(frozen=True)
class FrozenRunConfig:
    cfg: DictConfig
    hydra_output_dir: str
    slurm_checkpoint_dir: str
    source_path: Path


def write_frozen_run_config(
    path: str | Path,
    cfg: Any,
    hydra_output_dir: str,
    slurm_checkpoint_dir: str,
) -> str:
    """Same JSON ``SlurmRuntime.setup`` writes before ``sbatch``. Does not submit."""
    destination = os.path.abspath(path)
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "hydra_output_dir": hydra_output_dir,
        "slurm_checkpoint_dir": slurm_checkpoint_dir,
    }
    with open(destination, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    return destination


def load_frozen_run_config(
    path: str | Path,
) -> FrozenRunConfig:
    source_path = Path(path)

    with source_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        raw: dict[str, Any] = json.load(file)

    cfg = OmegaConf.create(raw["cfg"])
    hydra_output_dir = str(
        raw["hydra_output_dir"]
    )

    slurm_checkpoint_dir = str(
        raw.get("slurm_checkpoint_dir")
        or Path(hydra_output_dir)
        / "engine"
        / "ckpt"
    )

    return FrozenRunConfig(
        cfg=cfg,
        hydra_output_dir=hydra_output_dir,
        slurm_checkpoint_dir=slurm_checkpoint_dir,
        source_path=source_path,
    )


def parse_frozen_config_argument() -> Path:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cfg-json",
        required=True,
        help="Path to Engine's frozen configuration",
    )

    arguments = parser.parse_args()

    return Path(arguments.cfg_json)