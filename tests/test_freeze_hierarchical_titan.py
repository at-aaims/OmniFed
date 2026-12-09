"""Three frozen JSON files for simulated hierarchical Titan. No sbatch."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.omnifed.execution.slurm.freeze_hierarchical_titan import (
    freeze_hierarchical_titan_configs,
    repo_conf_dir,
    write_hierarchical_titan_sbatch,
)
from src.omnifed.execution.slurm.frozen_config import load_frozen_run_config
from src.omnifed.torchtitan.roles import (
    client_leader_grpc,
    leader_publishes_initial_model,
    topology_global_comm,
)

_ENV = {
    "TORCHTITAN_ROOT": "/tmp/torchtitan",
    "TORCHTITAN_HF_ASSETS": "/tmp/hf",
    "TORCHTITAN_DATASET": "/tmp/c4",
    "OMNIFED_TORCHTITAN_SCRATCH": "/tmp/scratch",
}


class TestFreezeHierarchicalTitan(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {key: os.environ.get(key) for key in _ENV}
        os.environ.update(_ENV)

    def tearDown(self) -> None:
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_writes_three_jsons_and_does_not_change_centralized_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = freeze_hierarchical_titan_configs(tmp)
            self.assertEqual(set(paths), {"server", "facility_1", "facility_2"})
            for path in paths.values():
                self.assertTrue(Path(path).is_file(), path)

            server = load_frozen_run_config(paths["server"]).cfg
            facility_1 = load_frozen_run_config(paths["facility_1"]).cfg
            facility_2 = load_frozen_run_config(paths["facility_2"]).cfg

        self.assertTrue(server.topology.has_server)
        self.assertEqual(int(server.topology.num_clients), 2)
        self.assertEqual(int(server.topology.local_comm.rank), 0)
        self.assertEqual(int(server.topology.local_comm.world_size), 3)
        self.assertIsNone(topology_global_comm(server))

        self.assertFalse(facility_1.topology.has_server)
        self.assertIsNone(facility_1.topology.local_comm)
        grpc_1 = client_leader_grpc(
            facility_1,
            is_client_leader=True,
            federated_rank=99,
            server_addr="not-this-host",
        )
        self.assertIsNotNone(grpc_1)
        assert grpc_1 is not None
        self.assertEqual(grpc_1["rank"], 1)
        self.assertEqual(grpc_1["world_size"], 3)
        self.assertEqual(grpc_1["master_addr"], "127.0.0.1")
        self.assertFalse(
            leader_publishes_initial_model(facility_1, is_client_leader=True)
        )

        grpc_2 = client_leader_grpc(
            facility_2,
            is_client_leader=True,
            federated_rank=1,
            server_addr="not-this-host",
        )
        self.assertIsNotNone(grpc_2)
        assert grpc_2 is not None
        self.assertEqual(grpc_2["rank"], 2)
        self.assertEqual(grpc_2["world_size"], 3)

        with initialize_config_dir(version_base=None, config_dir=str(repo_conf_dir())):
            centralized = compose(config_name="experiment/single_level_torchtitan_fedavg")
        self.assertTrue(centralized.topology.has_server)
        self.assertEqual(int(centralized.topology.num_clients), 2)
        self.assertIsNone(OmegaConf.select(centralized, "topology.global_comm", default=None))

    def test_sbatch_script_has_three_sruns_and_leaves_centralized_launcher(self) -> None:
        overrides = [
            "slurm.account=gen150",
            "slurm.partition=batch",
            "slurm.time=01:59:00",
            "slurm.exclusive=true",
            "slurm.cpus_per_task=6",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            freeze_hierarchical_titan_configs(tmp, overrides)
            script = write_hierarchical_titan_sbatch(tmp, "/tmp/omnifed_env.tar.gz")
            text = Path(script).read_text(encoding="utf-8")

        self.assertIn("#SBATCH --nodes=9", text)
        self.assertIn("#SBATCH --gpus-per-node=8", text)
        self.assertIn("#SBATCH --exclusive", text)
        self.assertIn("#SBATCH --account=gen150", text)
        self.assertIn("module load PrgEnv-gnu/8.6.0", text)
        self.assertIn('scontrol show hostnames "$SLURM_JOB_NODELIST"', text)
        self.assertIn('SERVER_HOST="${HOSTS[0]}"', text)
        self.assertEqual(text.count("srun --exclusive"), 3)
        self.assertIn('CFG_JSON="$CHECKPOINT_ROOT/server.json"', text)
        self.assertIn('CFG_JSON="$CHECKPOINT_ROOT/facility_1.json"', text)
        self.assertIn('CFG_JSON="$CHECKPOINT_ROOT/facility_2.json"', text)
        self.assertIn("OMNIFED_ROLE=server", text)
        self.assertIn("OMNIFED_ROLE=client", text)
        self.assertNotIn("omnifed_torchtitan_slurm.sh", text)

        launcher = Path(
            "src/omnifed/execution/slurm/torchtitan_launcher.py"
        ).read_text(encoding="utf-8")
        self.assertIn('omnifed_torchtitan_slurm.sh', launcher)
        self.assertIn('export CFG_JSON="{sconf.cfg_json_path}"', launcher)
        runtime = Path("src/omnifed/execution/slurm/runtime.py").read_text(encoding="utf-8")
        self.assertIn("TorchTitanSlurmLauncher.submit_or_exit", runtime)
        engine = Path("src/omnifed/engine.py").read_text(encoding="utf-8")
        self.assertIn("TorchTitan is not wired to hierarchical yet.", engine)


if __name__ == "__main__":
    unittest.main()
