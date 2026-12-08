from __future__ import annotations

import os
import subprocess
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate

from src.omnifed.algorithm_torchtitan import (
    BaseTorchTitanAlgorithm,
)
from src.omnifed.communicator import (
    AggregationOp,
)
# from src.omnifed.communicator.grpc import (
#     GrpcCommunicator,
# )

from src.omnifed.data.federated_shards import topology_has_server
from src.omnifed.execution.slurm.frozen_config import (
    load_frozen_run_config,
    parse_frozen_config_argument,
)
from src.omnifed.torchtitan.profiling import TimingRecorder
from src.omnifed.torchtitan import (
    ModelStateChunkAssembler,
    TorchTitanRole,
    create_torchtitan_backend,
    iter_model_state_chunks,
    resolve_torchtitan_role,
)
from src.omnifed.torchtitan.roles import (
    client_leader_grpc,
    leader_publishes_initial_model,
    topology_global_comm,
)
from src.omnifed.torchtitan.file_sync import (
    get_initial_model_paths,
    wait_for_file,
)
from src.omnifed.utils import print

from omegaconf import OmegaConf
from src.omnifed.communicator.grpc_factory import (
    create_grpc_communicator,
    create_model_exchange,
)

import json
import socket
import sys
import traceback
from datetime import datetime, timezone

def create_torchtitan_algorithm(
    cfg,
) -> BaseTorchTitanAlgorithm:
    algorithm_cfg = getattr(
        cfg,
        "algorithm_torchtitan",
        None,
    )

    if algorithm_cfg is None:
        raise ValueError(
            "TorchTitan execution requires an "
            "algorithm_torchtitan configuration. "
            "For example: "
            "`algorithm_torchtitan=fedavg`."
        )

    algorithm = instantiate(
        algorithm_cfg,
        _recursive_=True,
    )

    if not isinstance(
        algorithm,
        BaseTorchTitanAlgorithm,
    ):
        raise TypeError(
            "algorithm_torchtitan._target_ must create a "
            "BaseTorchTitanAlgorithm instance; got "
            f"{type(algorithm)!r}"
        )

    algorithm.validate()

    return algorithm


def create_federated_communicator(
    cfg,
    federated_rank: int,
    server_addr: str,
    world_size: int | None = None,
    master_port: int | None = None,
):
    if world_size is None:
        world_size = int(cfg.topology.num_clients) + 1
    if master_port is None:
        master_port = int(cfg.torchtitan.federated.server_port)
    # transport_mode legacy is the existing gRPC path. optimized is not implemented.
    communicator = create_grpc_communicator(
        transport_mode=OmegaConf.select(
            cfg,
            "topology.local_comm.transport_mode",
            default="legacy",
        ),
        rank=federated_rank,
        world_size=int(world_size),
        master_addr=server_addr,
        master_port=int(master_port),
        max_send_message_length=128 * 1024 * 1024,
        max_receive_message_length=128 * 1024 * 1024,
        aggregation_timeout=float(
            cfg.torchtitan.federated.aggregation_timeout
        ),
        client_timeout=float(
            cfg.torchtitan.federated.aggregation_timeout
        ),
        max_retries=120,
        retry_delay=5.0,
    )

    communicator.setup()
    return communicator


# _TENSOR_SLICE_SEPARATOR = ".__omnifed_slice__."



# def maybe_dist_barrier() -> None:
#     if dist.is_available() and dist.is_initialized():
#         dist.barrier()


# def exchange_model_with_federated_server(
#     cfg,
#     communicator,
#     result,
#     federated_algorithm: BaseTorchTitanAlgorithm,
#     timer=None,
#     round_id=None,
#     global_step=None,
# ):

#     with timer.measure("client_load_consolidated_tensor_checkpoint", round_id) if timer else nullcontext():
#         payload = torch.load(
#             result["checkpoint_path"],
#             map_location="cpu",
#         )

#     local_state = payload["model"]
#     local_tokens = float(payload["num_tokens"])

#     with timer.measure(
#         phase="grpc_client_token_count_aggregation", 
#         round_id=round_id,
#         iteration="",
#         global_step=global_step,
#     ) if timer else nullcontext():
#         total_tokens = communicator.aggregate(
#             torch.tensor([local_tokens], dtype=torch.float64),
#             AggregationOp.SUM,
#         ).item()

#     weight = federated_algorithm.client_weight(
#         local_units=local_tokens,
#         total_units=total_tokens,
#         round_id=round_id,
#     )
#     # aggregated_state = {}
#     assembler = ModelStateChunkAssembler(local_state)

#     chunk_size = int(cfg.torchtitan.federated.grpc_chunk_size_mb)

#     for chunk_id, chunk in enumerate(iter_model_state_chunks(local_state, chunk_size)):
#         prepared_chunk = (
#             federated_algorithm.prepare_client_chunk(
#                 chunk=chunk,
#                 weight=weight,
#                 round_id=round_id,
#             )
#         )

#         with timer.measure(
#             phase="grpc_client_send_wait_receive_model_chunk",
#             round_id=round_id,
#             iteration="",
#             global_step=global_step,
#             extra=(
#                 f"chunk_id={chunk_id},"
#                 f"num_tensors={len(prepared_chunk)}"
#             ),
#         ) if timer else nullcontext():
#             result_chunk = communicator.aggregate(
#                 prepared_chunk,
#                 AggregationOp.SUM,
#             )
#         # aggregated_state.update(result_chunk)
#         assembler.add_chunk(result_chunk)

#     # return aggregated_state
#     return assembler.finish()

"""
Checkpoint reading stays in the worker; communication scheduling moves into the exchange implementation.
"""

def exchange_model_with_federated_server(
    cfg,
    communicator,
    result,
    federated_algorithm: BaseTorchTitanAlgorithm,
    timer=None,
    round_id=None,
    global_step=None,
):
    context = (
        timer.measure(
            "client_load_consolidated_tensor_checkpoint",
            round_id,
        )
        if timer is not None
        else nullcontext()
    )

    with context:
        payload = torch.load(
            result["checkpoint_path"],
            map_location="cpu",
        )

    exchange = create_model_exchange(
        communicator,
        chunk_size_mb=int(
            cfg.torchtitan.federated.grpc_chunk_size_mb
        ),
    )

    return exchange.exchange_client_model(
        local_state=payload["model"],
        local_units=float(payload["num_tokens"]),
        algorithm=federated_algorithm,
        round_id=round_id,
        global_step=global_step,
        timer=timer,
    )


def log_client_event(role, event, **details):
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ),
        "event": event,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_step": os.environ.get("SLURM_STEP_ID"),
        "slurm_rank": os.environ.get("SLURM_PROCID"),
        "client": role.client_id,
        "rank": role.torchtitan_rank,
        "local_rank": os.environ.get("LOCAL_RANK"),
        **details,
    }

    # Use built-in print to avoid rich formatting/wrapping.
    import builtins

    builtins.print(
        "[CLIENT EVENT] " + json.dumps(record, default=str),
        file=sys.stderr,
        flush=True,
    )


def run_torchtitan_client(
    cfg: Any,
    role: TorchTitanRole,
) -> None:
    os.environ["RANK"] = str(role.torchtitan_rank)
    os.environ["WORLD_SIZE"] = str(role.torchtitan_world_size)
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
    # os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = os.environ["CLIENT_MASTER_ADDR"]
    os.environ["MASTER_PORT"] = os.environ["CLIENT_MASTER_PORT"]
    os.environ["CLIENT_ID"] = str(role.client_id)
    os.environ["CLIENT_LEADER_RANK"] = str(
        cfg.torchtitan.subclusters.leader_rank
    )

    federated_algorithm = create_torchtitan_algorithm(
        cfg
    )

    print(
        f"[client {role.client_id}] "
        f"algorithm_torchtitan="
        f"{federated_algorithm.name}",
        flush=True,
    )

    checkpoint_root = Path(os.environ["CLIENT_CHECKPOINT_ROOT"])
    
    timer = TimingRecorder(
        root=Path(cfg.torchtitan.subclusters.checkpoint_root) / f"job_{os.environ['SLURM_JOB_ID']}",
        role="client",
        rank=role.torchtitan_rank,
    )

    backend = create_torchtitan_backend(
        cfg=cfg,
    )
    backend.timer = timer

    communicator = None

    # Centralized leader: has_server, no global_comm. Same call as before.
    # Facility leader: has_server is false, global_comm is the gRPC to the server.
    if topology_global_comm(cfg) is not None and role.is_client_leader:
        grpc = client_leader_grpc(
            cfg,
            is_client_leader=True,
            federated_rank=role.federated_rank,
            server_addr="",
        )
        assert grpc is not None
        communicator = create_federated_communicator(
            cfg=cfg,
            federated_rank=int(grpc["rank"]),
            server_addr=str(grpc["master_addr"]),
            world_size=int(grpc["world_size"]),
            master_port=int(grpc["master_port"]),
        )
    elif topology_has_server(cfg.topology) and role.is_client_leader:
        communicator = create_federated_communicator(
            cfg=cfg,
            federated_rank=role.federated_rank,
            server_addr=os.environ["SERVER_ADDR"],
        )

    initial_path, initial_ready_path = get_initial_model_paths(cfg)

    phase = "initialization"
    round_id = -1

    try:

        # The federated server owns initialization.  Every client, including
        # client 0, waits for the same atomically published global model.
        # wait_for_file(initial_ready_path)

        # Every rank within this subcluster reaches this point.
        # dist.barrier()

        if leader_publishes_initial_model(
            cfg,
            is_client_leader=role.is_client_leader,
        ):
            print(
                f"[client {role.client_id}] topology has no server: no OmniFed gRPC; "
                "leader publishes the initial model for this Titan",
                flush=True,
            )
            global_state = backend.initialize_global_model_on_cpu()
            initial_path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = initial_path.with_suffix(".tmp")
            torch.save({"model": global_state}, temporary_path)
            os.replace(temporary_path, initial_path)
            initial_ready_path.touch()

        phase = "wait_initial_model"
        log_client_event(role, "phase_start", phase=phase)
        wait_for_file(initial_ready_path)

        print(
            f"[client {role.client_id} rank {role.torchtitan_rank}] "
            f"starting initial load: {initial_path}",
            flush=True,
        )

        # Load initial ordinary tensors into this client's PP/TP model.

        phase = "load_initial_model"
        log_client_event(role, "phase_start", phase=phase)
        backend.load_global_model(
            model_path=str(initial_path),
            round_id=-1,
        )

        print(
            f"[client {role.client_id} rank {role.torchtitan_rank}] "
            "finished initial load",
            flush=True,
        )

        log_client_event(role, "phase_end", phase=phase)

        # dist.barrier()
        # maybe_dist_barrier()

        # Round 0 starts from the initial globally shared model.

        current_global_model_path = str(initial_path)

        # Federated rounds.
        for round_id in range(int(cfg.global_rounds)):
            backend.current_round_id = round_id
            with timer.measure("torchtitan_local_training_total", round_id):
                local_steps = int(
                    cfg.torchtitan.federated.local_steps
                )

                phase = "local_training"
                log_client_event(
                    role, "phase_start", phase=phase, round_id=round_id
                )

                federated_algorithm.before_local_training(
                    backend=backend,
                    global_model_path=current_global_model_path,
                    round_id=round_id,
                )

                train_result = federated_algorithm.train_local(
                    backend=backend,
                    local_steps=local_steps,
                    round_id=round_id,
                )

                federated_algorithm.after_local_training(
                    backend=backend,
                    train_result=train_result,
                    round_id=round_id,
                )

                log_client_event(
                    role,
                    "phase_end",
                    phase=phase,
                    round_id=round_id,
                    step=train_result["step"],
                )
                
            phase = "save_and_consolidate"
            with timer.measure("save_sharded_checkpoint_and_consolidate", round_id):
                local_result = backend.save_and_consolidate(
                    round_id=round_id,
                    num_tokens=int(train_result["num_tokens"]),
                )

            global_path = (
                checkpoint_root
                / f"round_{round_id}"
                / "global_model.pt"
            )

            global_ready_path = global_path.with_suffix(".ready")

            if role.is_client_leader:
                if communicator is not None:
                    phase = "grpc_exchange"
                    with timer.measure(
                        phase="grpc_round_communication_total",
                        round_id=round_id,
                        iteration="",
                        global_step=int(train_result["step"]),
                        extra=f"client_id={role.client_id}",
                    ):
                        aggregated_state = exchange_model_with_federated_server(
                            cfg=cfg,
                            communicator=communicator,
                            result=local_result,
                            federated_algorithm=federated_algorithm,
                            timer=timer,
                            round_id=round_id,
                            global_step=int(train_result["step"]),
                        )
                else:
                    payload = torch.load(
                        local_result["checkpoint_path"],
                        map_location="cpu",
                    )
                    aggregated_state = payload["model"]

                phase = "write_global_model"
                with timer.measure("client_write_global_tensor_model", round_id):
                    global_path.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    temporary_path = global_path.with_suffix(".tmp")

                    torch.save(
                        {"model": aggregated_state},
                        temporary_path,
                    )

                    # Atomic publish: model.pt appears only after the full file is written.
                    os.replace(temporary_path, global_path)

                    # Signal non-leader ranks that this round's global model is ready.
                    global_ready_path.touch()

            # Non-leader ranks wait through Lustre, not raw dist.barrier().
            phase = "wait_global_model"
            with timer.measure("client_wait_for_global_model_file", round_id):
                wait_for_file(global_ready_path)

            # Wait for this client's leader to finish writing.
            # dist.barrier()
            # maybe_dist_barrier()

            # Convert global tensors back into PP/TP DTensors.
            phase = "load_global_model"
            with timer.measure("convert_global_tensor_to_dtensor", round_id):
                print(
                    f"[client {role.client_id} rank {role.torchtitan_rank}] "
                    f"starting global load for round {round_id}: {global_path}",
                    flush=True,
                )

                backend.load_global_model(
                    model_path=str(global_path),
                    round_id=round_id,
                )

                print(
                    f"[client {role.client_id} rank {role.torchtitan_rank}] "
                    f"finished global load for round {round_id}",
                    flush=True,
                )

                # This global model becomes the reference for the next round.
                current_global_model_path = str(global_path)

            # dist.barrier()
            # maybe_dist_barrier()

    except Exception as exc:
        log_client_event(
            role,
            "failure",
            phase=phase,
            round_id=round_id,
            exception_type=type(exc).__name__,
            exception_message=str(exc),
            training_iteration=getattr(
                backend, "debug_iteration", None
            ),
            training_step=getattr(
                backend, "debug_global_step", None
            ),
        )
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise

    finally:

        # try:
        #     maybe_dist_barrier()
        # except Exception:
        #     pass

        if communicator is not None:
            communicator.close()

        log_client_event(
            role,
            "cleanup_enter",
            phase=phase,
            round_id=round_id,
        )

        backend.close()

        log_client_event(role, "cleanup_exit")

        import faulthandler

        faulthandler.dump_traceback_later(
            120,
            repeat=True,
            file=sys.stderr,
            exit=False,
        )


def run_torchtitan_federated_server(
    cfg: Any,
    role: TorchTitanRole,
) -> None:
    server_addr = subprocess.check_output(
        ["hostname"], text=True
    ).strip()

    federated_algorithm = create_torchtitan_algorithm(
        cfg
    )

    print(
        f"[server] algorithm_torchtitan="
        f"{federated_algorithm.name}",
        flush=True,
    )

    communicator = create_federated_communicator(
        cfg=cfg,
        federated_rank=0,
        server_addr=server_addr,
    )

    timer = TimingRecorder(
        root=Path(cfg.torchtitan.subclusters.checkpoint_root) / f"job_{os.environ['SLURM_JOB_ID']}",
        role="server",
        rank=0,
    )

    initial_path, initial_ready_path = get_initial_model_paths(cfg)

    with timer.measure("server_initialize_global_model", "initial"):
        backend = create_torchtitan_backend(cfg=cfg)
        global_state = backend.initialize_global_model_on_cpu()

        initial_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        temporary_path = initial_path.with_suffix(".tmp")
        torch.save(
            {
                "model": global_state,
                "initialized_by": "server",
            },
            temporary_path,
        )
        os.replace(temporary_path, initial_path)

        # Clients may only load after the complete checkpoint is visible.
        initial_ready_path.touch()

    print(
        f"[server] published initial global model: {initial_path}",
        flush=True,
    )

    chunk_size = int(cfg.torchtitan.federated.grpc_chunk_size_mb)

    exchange = create_model_exchange(
        communicator,
        chunk_size_mb=chunk_size,
    )

    for round_id in range(int(cfg.global_rounds)):
        # Existing collective: clients contribute their training token counts.
        # No algorithm result processor is installed for this collective.
        # Make the current global state available to client leaders.
        # communicator.broadcast(global_state)

        # Server participates with zero samples and zero-valued tensors.
        # with timer.measure("server_collect_token_counts", round_id):
        #     communicator.aggregate(
        #         torch.tensor([0.0], dtype=torch.float64),
        #         AggregationOp.SUM,
        #     )

        # assembler = ModelStateChunkAssembler(global_state)

        # for chunk_id, chunk in enumerate(
        #     iter_model_state_chunks(global_state, chunk_size)
        # ):
        #     previous_chunk = {
        #         name: tensor.detach().clone()
        #         for name, tensor in chunk.items()
        #     }

        #     # Bind the current chunk and round explicitly.
        #     def process_averaged_chunk(
        #         averaged_parameters,
        #         previous_parameters=previous_chunk,
        #         current_round=round_id,
        #     ):
        #         return federated_algorithm.server_step(
        #             averaged_parameters=averaged_parameters,
        #             previous_global_parameters=previous_parameters,
        #             round_id=current_round,
        #         )

        #     # Register before rank 0 contributes, so the aggregation
        #     # cannot publish an unprocessed result.
        #     communicator.servicer.set_next_result_processor(
        #         process_averaged_chunk
        #     )

        #     server_chunk = federated_algorithm.prepare_server_chunk(
        #         chunk=chunk,
        #         round_id=round_id,

        #     )

        #     with timer.measure(
        #         "server_collect_algorithm_and_return_chunk",
        #         round_id,
        #         extra=(
        #             f"chunk_id={chunk_id},"
        #             f"num_tensors={len(server_chunk)}"
        #         ),
        #     ):

        #         updated_chunk = communicator.aggregate(
        #             server_chunk,
        #             AggregationOp.SUM,
        #         )

        #     # The gRPC clients received this same updated chunk.
        #     assembler.add_chunk(updated_chunk)

        # global_state = assembler.finish()

        global_state = exchange.aggregate_server_round(
            global_state=global_state,
            algorithm=federated_algorithm,
            round_id=round_id,
            timer=timer,
        )

        # Do not call finalize_global_state() here.
        # Every server update has already happened before its response.

        with timer.measure("server_save_global_model", round_id):
            output = (
                Path(cfg.torchtitan.subclusters.checkpoint_root)
                / f"job_{os.environ['SLURM_JOB_ID']}"
                / "server"
                / f"round_{round_id}"
                / "model.pt"
            )
            output.parent.mkdir(parents=True, exist_ok=True)

            temporary_output = output.with_suffix(".tmp")

            torch.save(
                {
                    "model": global_state,
                    "algorithm_name": federated_algorithm.name,
                    "algorithm_state": federated_algorithm.state_dict(),
                    "round_id": round_id,
                    "grpc_chunk_size_mb": chunk_size,
                },
                temporary_output,
            )

            os.replace(temporary_output, output)

    communicator.close()


def main() -> None:
    config_path = (
        parse_frozen_config_argument()
    )
    frozen = load_frozen_run_config(
        config_path
    )

    cfg = frozen.cfg
    role = resolve_torchtitan_role(cfg)

    if role.is_server:
        run_torchtitan_federated_server(
            cfg=cfg,
            role=role,
        )
    else:
        run_torchtitan_client(
            cfg=cfg,
            role=role,
        )

        import threading

        log_client_event(
            role,
            "remaining_threads",
            threads=[
                {"name": thread.name, "daemon": thread.daemon}
                for thread in threading.enumerate()
            ],
        )

        log_client_event(role, "client_function_returned")



if __name__ == "__main__":
    main()
