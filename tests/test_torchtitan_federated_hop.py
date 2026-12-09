"""Who opens gRPC on a Titan client, and who writes the initial model.

Centralized and decentralized stay on the paths that already run.
A hierarchical facility leader uses topology.global_comm.
"""

import unittest

from omegaconf import OmegaConf

from src.omnifed.torchtitan.roles import (
    client_leader_grpc,
    leader_publishes_initial_model,
)


def _centralized():
    return OmegaConf.create(
        {
            "topology": {
                "_target_": "src.omnifed.topology.CentralizedTopology",
                "has_server": True,
                "num_clients": 2,
                "local_comm": {"master_port": 50051},
            },
            "torchtitan": {"federated": {"server_port": 50051}},
        }
    )


def _decentralized():
    return OmegaConf.create(
        {
            "topology": {
                "_target_": "src.omnifed.topology.DecentralizedTopology",
                "has_server": False,
                "num_clients": 1,
                "local_comm": None,
            },
            "torchtitan": {"federated": {"server_port": 50051}},
        }
    )


def _facility(rank: int):
    return OmegaConf.create(
        {
            "topology": {
                "_target_": "src.omnifed.topology.HierarchicalTopology",
                "has_server": False,
                "num_clients": 1,
                "local_comm": None,
                "global_comm": {
                    "rank": rank,
                    "world_size": 3,
                    "master_addr": "server-host",
                    "master_port": 50051,
                },
            },
            "torchtitan": {"federated": {"server_port": 50051}},
        }
    )


class TestTorchtitanFederatedHop(unittest.TestCase):
    def test_centralized_leader_uses_num_clients_and_server_addr(self) -> None:
        grpc = client_leader_grpc(
            _centralized(),
            is_client_leader=True,
            federated_rank=1,
            server_addr="nid00001",
        )
        self.assertEqual(
            grpc,
            {
                "rank": 1,
                "world_size": 3,
                "master_addr": "nid00001",
                "master_port": 50051,
            },
        )
        self.assertFalse(
            leader_publishes_initial_model(
                _centralized(),
                is_client_leader=True,
            )
        )

    def test_centralized_second_leader_rank_comes_from_federated_rank(self) -> None:
        grpc = client_leader_grpc(
            _centralized(),
            is_client_leader=True,
            federated_rank=2,
            server_addr="nid00001",
        )
        assert grpc is not None
        self.assertEqual(grpc["rank"], 2)
        self.assertEqual(grpc["world_size"], 3)

    def test_centralized_non_leader_does_not_open_grpc(self) -> None:
        self.assertIsNone(
            client_leader_grpc(
                _centralized(),
                is_client_leader=False,
                federated_rank=1,
                server_addr="nid00001",
            )
        )
        self.assertFalse(
            leader_publishes_initial_model(
                _centralized(),
                is_client_leader=False,
            )
        )

    def test_explicit_null_global_comm_stays_centralized(self) -> None:
        cfg = _centralized()
        cfg.topology.global_comm = None
        grpc = client_leader_grpc(
            cfg,
            is_client_leader=True,
            federated_rank=1,
            server_addr="nid00001",
        )
        assert grpc is not None
        self.assertEqual(grpc["master_addr"], "nid00001")
        self.assertEqual(grpc["world_size"], 3)

    def test_decentralized_leader_publishes_and_does_not_call(self) -> None:
        cfg = _decentralized()
        self.assertIsNone(
            client_leader_grpc(
                cfg,
                is_client_leader=True,
                federated_rank=1,
                server_addr="unused",
            )
        )
        self.assertTrue(
            leader_publishes_initial_model(cfg, is_client_leader=True)
        )

    def test_decentralized_non_leader_does_not_publish(self) -> None:
        self.assertFalse(
            leader_publishes_initial_model(
                _decentralized(),
                is_client_leader=False,
            )
        )

    def test_facility_leader_uses_global_comm_not_num_clients(self) -> None:
        grpc = client_leader_grpc(
            _facility(1),
            is_client_leader=True,
            federated_rank=99,
            server_addr="not-this-host",
        )
        self.assertEqual(
            grpc,
            {
                "rank": 1,
                "world_size": 3,
                "master_addr": "server-host",
                "master_port": 50051,
            },
        )
        self.assertFalse(
            leader_publishes_initial_model(
                _facility(1),
                is_client_leader=True,
            )
        )

    def test_facility_2_leader_is_grpc_rank_2(self) -> None:
        grpc = client_leader_grpc(
            _facility(2),
            is_client_leader=True,
            federated_rank=1,
            server_addr="not-this-host",
        )
        assert grpc is not None
        self.assertEqual(grpc["rank"], 2)
        self.assertEqual(grpc["world_size"], 3)

    def test_facility_non_leader_does_not_open_grpc(self) -> None:
        self.assertIsNone(
            client_leader_grpc(
                _facility(1),
                is_client_leader=False,
                federated_rank=1,
                server_addr="server-host",
            )
        )
        self.assertFalse(
            leader_publishes_initial_model(
                _facility(1),
                is_client_leader=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
