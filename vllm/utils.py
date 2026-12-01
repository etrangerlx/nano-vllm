import enum
import os
import uuid

import psutil
import torch


class Device(enum.Enum):
    GPU = enum.auto()
    CPU = enum.auto()


def get_device() -> str:
    """Returns the target device ("cuda" or "cpu") of the engine.

    VLLM_DEVICE takes precedence, then VLLM_TARGET_DEVICE or its
    LLM_TARGET_DEVICE alias. Without an explicit target, use CPU for a
    CPU-only PyTorch build and CUDA otherwise.
    """
    target_device = os.environ.get("VLLM_DEVICE")
    if target_device is None:
        target_device = os.environ.get(
            "VLLM_TARGET_DEVICE", os.environ.get("LLM_TARGET_DEVICE")
        )
    if target_device is None:
        target_device = "cuda" if torch.version.cuda is not None else "cpu"
    return target_device.lower()


class Counter:

    def __init__(self, start: int = 0) -> None:
        self.counter = start

    def __next__(self) -> int:
        id = self.counter
        self.counter += 1
        return id

    def reset(self) -> None:
        self.counter = 0


def get_gpu_memory(gpu: int = 0) -> int:
    """Returns the total memory of the GPU in bytes."""
    return torch.cuda.get_device_properties(gpu).total_memory


def get_cpu_memory() -> int:
    """Returns the total CPU memory of the node in bytes."""
    return psutil.virtual_memory().total


def random_uuid() -> str:
    return str(uuid.uuid4().hex)
