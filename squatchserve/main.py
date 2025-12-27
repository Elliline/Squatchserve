"""SquatchServe - Freedom-First Local AI Model Server

Main entry point for the FastAPI application.
"""
import asyncio
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .api import chat, models, health
from .core.config import get_config
from .core.model_loader import get_model_manager


async def idle_model_checker():
    """Background task that checks for and unloads idle models every 60 seconds"""
    while True:
        await asyncio.sleep(60)
        try:
            manager = get_model_manager()
            unloaded = manager.check_idle_models()
            if unloaded:
                for info in unloaded:
                    print(f"  -> Freed {info['memory_freed_gb']}GB from {info['model_id']}")
        except Exception as e:
            print(f"Error in idle model checker: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle - start background tasks on startup"""
    # Start the idle model checker background task
    idle_task = asyncio.create_task(idle_model_checker())
    print("Started idle model checker (runs every 60s)")
    yield
    # Cancel background task on shutdown
    idle_task.cancel()
    try:
        await idle_task
    except asyncio.CancelledError:
        pass

# Create FastAPI app
app = FastAPI(
    title="SquatchServe",
    description="Freedom-First Local AI Model Server by CSAI",
    version="0.1.0",
    lifespan=lifespan
)

# Enable CORS for web interface
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router)
app.include_router(models.router)
app.include_router(chat.router)

# Serve static web files if they exist
web_dir = Path(__file__).parent.parent / "web"
if web_dir.exists():
    app.mount("/web", StaticFiles(directory=str(web_dir), html=True), name="web")


@app.get("/")
async def root():
    """Root endpoint with server info"""
    return {
        "name": "SquatchServe",
        "version": "0.1.0",
        "description": "Freedom-First Local AI Model Server",
        "endpoints": {
            "health": "/health",
            "models": "/v1/models",
            "chat": "/v1/chat/completions",
            "web": "/web"
        }
    }


def main():
    """Run the server"""
    config = get_config()
    print(f"""
    ╔═══════════════════════════════════════════╗
    ║         SquatchServe v0.1.0               ║
    ║   Freedom-First Local AI Model Server     ║
    ║      Built by CSAI - Lincoln City, OR     ║
    ╚═══════════════════════════════════════════╝

    Starting server on http://{config.host}:{config.port}
    """)

    uvicorn.run(
        "squatchserve.main:app",
        host=config.host,
        port=config.port,
        reload=False
    )


if __name__ == "__main__":
    main()
