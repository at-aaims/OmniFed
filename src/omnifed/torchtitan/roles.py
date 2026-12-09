from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from omegaconf import OmegaConf

from src.omnifed.data.federated_shards import topology_has_server


@dataclass(frozen=True)
class TorchTitanRole:
    role: str
    federated_rank: int
    client_id: int | None
    torchtitan_rank: int | None
    torchtitan_world_size: int | None
    is_client_leader: bool

    @property
    def is_server(self) -> bool:
        return self.role == "server"

    @property
    def is_client(self) -> bool:
        return self.role == "client"


def resolve_torchtitan_role(
    cfg: Any,
) -> TorchTitanRole:
    role_name = os.environ["OMNIFED_ROLE"]

    if role_name == "server":
        return TorchTitanRole(
            role="server",
            federated_rank=0,
            client_id=None,
            torchtitan_rank=None,
            torchtitan_world_size=None,
            is_client_leader=False,
        )

    if role_name != "client":
        raise ValueError(
            "OMNIFED_ROLE must be 'server' or "
            f"'client'; got {role_name!r}"
        )

    client_id = int(os.environ["CLIENT_ID"])
    rank = int(os.environ["SLURM_PROCID"])
    world_size = int(os.environ["SLURM_NTASKS"])

    leader_rank = int(
        cfg.torchtitan.subclusters.leader_rank
    )

    return TorchTitanRole(
        role="client",
        federated_rank=client_id + 1,
        client_id=client_id,
        torchtitan_rank=rank,
        torchtitan_world_size=world_size,
        is_client_leader=rank == leader_rank,
    )


def topology_global_comm(cfg: Any) -> Any:
    """Facility yaml sets this. Centralized and decentralized leave it unset."""
    return OmegaConf.select(cfg, "topology.global_comm", default=None)


def client_leader_grpc(
    cfg: Any,
    *,
    is_client_leader: bool,
    federated_rank: int,
    server_addr: str,
) -> dict[str, Any] | None:
    """gRPC the client leader opens. None means this rank does not call a server.

    Centralized: ``has_server`` and no ``global_comm``. Rank and world come from
    ``federated_rank`` and ``num_clients``. Address is ``server_addr``.

    Hierarchical facility: ``global_comm`` is set. Rank, world, and address come
    from that communicator. ``has_server`` stays false on that yaml.
    """
    if not is_client_leader:
        return None
    comm = topology_global_comm(cfg)
    if comm is not None:
        return {
            "rank": int(comm.rank),
            "world_size": int(comm.world_size),
            "master_addr": str(comm.master_addr),
            "master_port": int(comm.master_port),
        }
    if not topology_has_server(cfg.topology):
        return None
    return {
        "rank": int(federated_rank),
        "world_size": int(cfg.topology.num_clients) + 1,
        "master_addr": server_addr,
        "master_port": int(cfg.torchtitan.federated.server_port),
    }


def leader_publishes_initial_model(
    cfg: Any,
    *,
    is_client_leader: bool,
) -> bool:
    """Decentralized Titan: the leader writes the initial model. No server does."""
    if not is_client_leader:
        return False
    if topology_global_comm(cfg) is not None:
        return False
    return not topology_has_server(cfg.topology)