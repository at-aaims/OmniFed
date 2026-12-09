"""1-GPU hierarchical site yamls. The 7-rank graph stays the old path."""

import unittest

from omegaconf import OmegaConf

from src.omnifed.communicator._configs import GrpcCommunicatorConfig
from src.omnifed.engine_communication import (
    is_single_site_hierarchical,
    resolve_slurm_ntasks,
)
from src.omnifed.execution.slurm.slurm_worker import (
    _SingleSiteFacilityTopo,
    _single_site_server_uses_outer_grpc,
)
from src.omnifed.summary.hybrid_per_round import build_hybrid_per_round_tables
from src.omnifed.topology.hierarchical import HierarchicalTopology


def _comm(rank: int, world: int) -> GrpcCommunicatorConfig:
    return GrpcCommunicatorConfig(rank=rank, world_size=world, master_port=50051)


def _defaults():
    return OmegaConf.create({})


class TestHierarchicalSingleSite(unittest.TestCase):
    def test_old_graph_is_still_seven_nodes(self) -> None:
        topo = HierarchicalTopology(
            num_facilities=2,
            mpi_ranks_per_facility=3,
            local_comm=_comm(0, 1),
            num_clients=6,
        )
        nodes = topo.setup(_defaults(), _defaults(), _defaults())
        self.assertFalse(topo.single_site)
        self.assertEqual(len(nodes), 7)
        self.assertTrue(all(node.global_comm is None for node in nodes))
        self.assertEqual(topo.process_world_size(), 7)

    def test_old_cfg_is_not_single_site(self) -> None:
        cfg = OmegaConf.create(
            {
                "topology": {
                    "_target_": "src.omnifed.topology.HierarchicalTopology",
                    "num_facilities": 2,
                    "mpi_ranks_per_facility": 3,
                    "num_clients": 6,
                }
            }
        )
        self.assertFalse(is_single_site_hierarchical(cfg))
        self.assertEqual(resolve_slurm_ntasks(cfg, 7), 7)

    def test_server_site_is_one_node_and_grpc_world_three(self) -> None:
        topo = HierarchicalTopology(
            num_facilities=None,
            mpi_ranks_per_facility=None,
            local_comm=_comm(0, 1),
            has_server=True,
            num_clients=2,
        )
        nodes = topo.setup(_defaults(), _defaults(), _defaults())
        self.assertTrue(topo.single_site)
        self.assertEqual(len(nodes), 1)
        self.assertEqual(int(nodes[0].local_comm.rank), 0)
        self.assertEqual(int(nodes[0].local_comm.world_size), 3)
        self.assertIsNone(nodes[0].global_comm)

    def test_facility_site_is_three_torchdist_clients_and_one_leader(self) -> None:
        topo = HierarchicalTopology(
            num_facilities=None,
            mpi_ranks_per_facility=None,
            local_comm=_comm(0, 1),
            has_server=False,
            num_clients=3,
            global_comm=_comm(1, 3),
        )
        nodes = topo.setup(_defaults(), _defaults(), _defaults())
        self.assertEqual(len(nodes), 3)
        self.assertEqual(
            [int(node.local_comm.world_size) for node in nodes],
            [3, 3, 3],
        )
        self.assertEqual(
            [int(node.local_comm.rank) for node in nodes],
            [0, 1, 2],
        )
        self.assertIsNotNone(nodes[0].global_comm)
        self.assertEqual(int(nodes[0].global_comm.rank), 1)
        self.assertEqual(int(nodes[0].global_comm.world_size), 3)
        self.assertIsNone(nodes[1].global_comm)
        self.assertIsNone(nodes[2].global_comm)

    def test_single_site_cfg_is_recognized(self) -> None:
        cfg = OmegaConf.create(
            {
                "topology": {
                    "_target_": "src.omnifed.topology.HierarchicalTopology",
                    "num_facilities": None,
                    "num_clients": 3,
                }
            }
        )
        self.assertTrue(is_single_site_hierarchical(cfg))

    def test_server_grpc_moves_to_the_outer_hop(self) -> None:
        cfg = OmegaConf.create(
            {
                "topology": {
                    "_target_": "src.omnifed.topology.HierarchicalTopology",
                    "num_facilities": None,
                }
            }
        )

        class GrpcCommunicator:
            pass

        class TorchDistCommunicator:
            pass

        self.assertTrue(
            _single_site_server_uses_outer_grpc(cfg, GrpcCommunicator(), None)
        )
        self.assertFalse(
            _single_site_server_uses_outer_grpc(
                cfg, TorchDistCommunicator(), GrpcCommunicator()
            )
        )

    def test_single_site_facility_summary_topo_has_one_facility(self) -> None:
        topo = _SingleSiteFacilityTopo(3)
        md_txt, csv_txt = build_hybrid_per_round_tables(
            topo=topo,
            payloads={
                0: {"sync": [{"round_idx": 0, "global_agg_time": 1.0}]},
                1: {"sync": [{"round_idx": 0, "local_agg_time": 2.0}]},
                2: {"sync": [{"round_idx": 0, "local_bcast_time": 3.0}]},
            },
            trainer_ranks=(0, 1, 2),
        )
        self.assertIn("gRPC_F1_ms", md_txt)
        self.assertNotIn("gRPC_F2_ms", md_txt)
        self.assertIn("round_idx", csv_txt)

    def test_llama400_salloc_sites_compose(self) -> None:
        import os
        from pathlib import Path

        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra

        os.environ.setdefault("OMNIFED_C4_DISK", "/tmp/c4")
        os.environ.setdefault("OMNIFED_TOKENIZER_DIR", "/tmp/tokenizer")
        os.environ.setdefault("OMNIFED_LLAMA400_WEIGHTS", "/tmp/llama400")
        conf_dir = str(Path(__file__).resolve().parents[1] / "conf")
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=conf_dir):
            server = compose(config_name="experiment/hierarchical_llama400_server")
            facility1 = compose(config_name="experiment/hierarchical_llama400_facility1")
            facility2 = compose(config_name="experiment/hierarchical_llama400_facility2")
        self.assertTrue(is_single_site_hierarchical(server))
        self.assertTrue(server.topology.has_server)
        self.assertIsNone(server.topology.num_facilities)
        self.assertEqual(int(server.topology.num_clients), 2)
        self.assertEqual(int(server.slurm.nodes), 1)
        self.assertIn("llama400", str(server.model._target_) + str(server.model.pretrained_model_name_or_path))
        self.assertFalse(server.datamodule.include_eval)
        self.assertEqual(int(server.datamodule.max_train_batches), 8)
        for cfg, grpc_rank in ((facility1, 1), (facility2, 2)):
            self.assertTrue(is_single_site_hierarchical(cfg))
            self.assertFalse(cfg.topology.has_server)
            self.assertEqual(int(cfg.topology.num_clients), 3)
            self.assertEqual(int(cfg.slurm.nodes), 3)
            self.assertEqual(int(cfg.topology.global_comm.rank), grpc_rank)
            self.assertEqual(int(cfg.topology.global_comm.world_size), 3)
            self.assertEqual(int(cfg.datamodule.num_federated_clients), 3)
            self.assertEqual(str(cfg.algorithm.optimizer), "adamw")
            self.assertFalse(cfg.algorithm.schedules.evaluation.experiment_start.enabled)

    def test_titan_hierarchical_raise_stays(self) -> None:
        with open("src/omnifed/engine.py", encoding="utf-8") as handle:
            text = handle.read()
        self.assertIn("TorchTitan is not wired to hierarchical yet.", text)


if __name__ == "__main__":
    unittest.main()
