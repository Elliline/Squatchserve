"""Chat completions endpoint - OpenAI compatible"""
import time
import uuid
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional
import json

from ..core.model_loader import get_model_manager
from ..core.inference import generate_response

router = APIRouter()


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    stream: Optional[bool] = False


def create_completion_response(
    model: str,
    content: str,
    finish_reason: str = "stop"
) -> dict:
    """Create an OpenAI-compatible completion response"""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content
                },
                "finish_reason": finish_reason
            }
        ],
        "usage": {
            "prompt_tokens": -1,  # TODO: actual count
            "completion_tokens": -1,
            "total_tokens": -1
        }
    }


def create_stream_chunk(
    model: str,
    content: str,
    finish_reason: Optional[str] = None
) -> str:
    """Create an OpenAI-compatible streaming chunk"""
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content else {},
                "finish_reason": finish_reason
            }
        ]
    }
    return f"data: {json.dumps(chunk)}\n\n"


@router.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint"""
    manager = get_model_manager()

    # Check if model is loaded
    if not manager.is_loaded(request.model):
        # Try to auto-load if it exists in config
        if request.model in manager.config.models:
            try:
                manager.load_model(request.model)
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to auto-load model: {e}"
                )
        else:
            raise HTTPException(
                status_code=404,
                detail=f"Model {request.model} not found"
            )

    # Convert messages to dict format
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    if request.stream:
        return StreamingResponse(
            _stream_response(request.model, messages, request),
            media_type="text/event-stream"
        )
    else:
        try:
            response = generate_response(
                model_id=request.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                top_p=request.top_p,
                stream=False
            )
            return create_completion_response(request.model, response)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


async def _stream_response(model: str, messages: list, request: ChatCompletionRequest):
    """Stream the response"""
    try:
        generator = generate_response(
            model_id=model,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            stream=True
        )

        for token in generator:
            yield create_stream_chunk(model, token)

        # Send final chunk
        yield create_stream_chunk(model, "", finish_reason="stop")
        yield "data: [DONE]\n\n"

    except Exception as e:
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "server_error"
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"
