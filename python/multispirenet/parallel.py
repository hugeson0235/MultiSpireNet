"""Optional single-node torchrun. Each process owns games and trains one replica."""

import os

import torch
import torch.distributed as dist


def initialize(device: torch.device) -> torch.device:
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return device
    if "LOCAL_RANK" not in os.environ:
        raise ValueError("start multiple workers with torchrun")
    if device.type == "cuda":
        if device.index is not None:
            raise ValueError("use --device cuda with torchrun, one GPU is assigned per worker")
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
    return device


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def total(x: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def gather_state(state: dict) -> list[dict] | None:
    if not dist.is_initialized():
        return [state]
    states = [None] * size() if rank() == 0 else None
    dist.gather_object(state, states, dst=0)
    return states


def close() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
