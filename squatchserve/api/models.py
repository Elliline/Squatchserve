"""Model management endpoints"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from ..core.model_loader import get_model_manager

router = APIRouter()


class LoadModelRequest(BaseModel):
    model: str
    device: Optional[str] = None
    quantization: Optional[str] = None  # "4bit", "8bit", or None


class UnloadModelRequest(BaseModel):
    model: str


@router.get("/v1/models")
async def list_models():
    """List all available models"""
    manager = get_model_manager()
    models = manager.get_available_models()
    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "owned_by": "squatchserve",
                "loaded": m["loaded"]
            }
            for m in models
        ]
    }


@router.post("/v1/models/load")
async def load_model(request: LoadModelRequest):
    """Load a model into memory"""
    manager = get_model_manager()

    try:
        loaded = manager.load_model(
            request.model,
            device=request.device,
            quantization=request.quantization
        )
        return {
            "status": "loaded",
            "model": loaded.id,
            "message": f"Model {loaded.id} loaded successfully"
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")


@router.post("/v1/models/unload")
async def unload_model(request: UnloadModelRequest):
    """Unload a model from memory"""
    manager = get_model_manager()

    result = manager.unload_model(request.model)

    if result.get("success"):
        return {
            "status": "unloaded",
            "model": request.model,
            "message": f"Model {request.model} unloaded successfully",
            "memory_freed_gb": result.get("memory_freed_gb", 0)
        }
    else:
        raise HTTPException(
            status_code=404,
            detail=f"Model {request.model} is not loaded"
        )
