"""Health check endpoint"""
from fastapi import APIRouter
from ..utils.gpu import get_gpu_info, format_memory

router = APIRouter()


@router.get("/health")
async def health_check():
    """Health check endpoint with GPU memory info"""
    gpu_info = get_gpu_info()

    if gpu_info["available"] and gpu_info["devices"]:
        device = gpu_info["devices"][0]
        return {
            "status": "ok",
            "gpu_available": True,
            "gpu_name": device["name"],
            "gpu_memory_used": format_memory(device["memory_allocated"]),
            "gpu_memory_total": format_memory(device["memory_total"]),
            "gpu_memory_free": format_memory(device["memory_free"]),
        }
    else:
        return {
            "status": "ok",
            "gpu_available": False,
            "message": "No GPU available, running on CPU"
        }
