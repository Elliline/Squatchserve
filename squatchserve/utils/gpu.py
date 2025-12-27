"""GPU memory utilities for SquatchServe"""
import gc
import torch
from typing import Optional


def get_gpu_info() -> dict:
    """Get GPU memory information"""
    if not torch.cuda.is_available():
        return {
            "available": False,
            "device_count": 0,
            "devices": []
        }

    devices = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        memory_total = props.total_memory
        memory_allocated = torch.cuda.memory_allocated(i)
        memory_reserved = torch.cuda.memory_reserved(i)
        memory_free = memory_total - memory_reserved

        devices.append({
            "index": i,
            "name": props.name,
            "memory_total": memory_total,
            "memory_total_gb": round(memory_total / (1024**3), 2),
            "memory_allocated": memory_allocated,
            "memory_allocated_gb": round(memory_allocated / (1024**3), 2),
            "memory_reserved": memory_reserved,
            "memory_reserved_gb": round(memory_reserved / (1024**3), 2),
            "memory_free": memory_free,
            "memory_free_gb": round(memory_free / (1024**3), 2),
        })

    return {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "devices": devices
    }


def format_memory(bytes_val: int) -> str:
    """Format bytes as human readable string"""
    gb = bytes_val / (1024**3)
    return f"{gb:.1f}GB"


def get_device(device: Optional[str] = None) -> str:
    """Get the device to use for model loading"""
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def clear_gpu_memory() -> dict:
    """Clear GPU memory cache and return memory stats"""
    if not torch.cuda.is_available():
        return {"cleared": False, "reason": "CUDA not available"}

    # Get memory before clearing
    memory_before = {}
    for i in range(torch.cuda.device_count()):
        memory_before[i] = torch.cuda.memory_allocated(i)

    # Synchronize all CUDA streams
    torch.cuda.synchronize()

    # Force garbage collection
    gc.collect()

    # Clear CUDA cache
    torch.cuda.empty_cache()

    # Get memory after clearing
    memory_after = {}
    memory_freed = {}
    for i in range(torch.cuda.device_count()):
        memory_after[i] = torch.cuda.memory_allocated(i)
        memory_freed[i] = memory_before[i] - memory_after[i]

    return {
        "cleared": True,
        "memory_freed": memory_freed,
        "memory_freed_total_gb": sum(memory_freed.values()) / (1024**3)
    }
