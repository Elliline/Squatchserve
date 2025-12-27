"""SquatchServe - Freedom-First Local AI Model Server

Main entry point for the FastAPI application.
"""
import asyncio
import time
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .api import chat, models, health
from .core.config import get_config
from .core.model_loader import get_model_manager
from .utils.logging import setup_logging, get_logger

logger = get_logger("squatchserve.main")


async def idle_model_checker():
    """Background task that checks for and unloads idle models periodically"""
    config = get_config()
    check_interval = 60  # Check every 60 seconds
    idle_timeout = config.idle_timeout

    logger.info(
        f"Idle model checker started: checking every {check_interval}s, "
        f"timeout={idle_timeout}s"
    )

    while True:
        await asyncio.sleep(check_interval)
        try:
            manager = get_model_manager()
            now = time.time()

            # Log status of all loaded models
            loaded_count = len(manager.loaded_models)
            if loaded_count > 0:
                logger.debug(f"Checking {loaded_count} loaded model(s) for idle timeout")
                for model_id, model in manager.loaded_models.items():
                    idle_seconds = int(now - model.last_used_at)
                    remaining = idle_timeout - idle_seconds
                    if remaining > 0:
                        logger.debug(
                            f"  {model_id}: idle {idle_seconds}s, "
                            f"unload in {remaining}s"
                        )
                    else:
                        logger.debug(
                            f"  {model_id}: idle {idle_seconds}s, "
                            f"WILL UNLOAD (exceeded {idle_timeout}s)"
                        )

            # Perform the actual idle check and unload
            unloaded = manager.check_idle_models()
            if unloaded:
                for info in unloaded:
                    logger.info(
                        f"Unloaded idle model '{info['model_id']}' "
                        f"(idle {info['idle_time']:.0f}s, freed {info['memory_freed_gb']}GB)"
                    )

        except Exception as e:
            logger.error(f"Error in idle model checker: {e}", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifecycle - start background tasks on startup"""
    # Start the idle model checker background task
    idle_task = asyncio.create_task(idle_model_checker())
    logger.info("Background idle model checker task created")
    yield
    # Cancel background task on shutdown
    logger.info("Shutting down idle model checker")
    idle_task.cancel()
    try:
        await idle_task
    except asyncio.CancelledError:
        logger.debug("Idle model checker cancelled")

# Create FastAPI app
app = FastAPI(
    title="SquatchServe",
    description="Freedom-First Local AI Model Server by CSAI",
    version="0.1.0",
    lifespan=lifespan
)

# Enable CORS for web interface - restricted to local network only
# Matches: localhost, 127.0.0.1, and 192.168.1.* (local network)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|192\.168\.1\.\d{1,3})(:\d+)?$",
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
    # Initialize logging before anything else
    setup_logging("INFO")

    config = get_config()
    print(f"""
    ╔═══════════════════════════════════════════╗
    ║         SquatchServe v0.1.0               ║
    ║   Freedom-First Local AI Model Server     ║
    ║      Built by CSAI - Lincoln City, OR     ║
    ╚═══════════════════════════════════════════╝

    Starting server on http://{config.host}:{config.port}
    Idle timeout: {config.idle_timeout}s
    """)

    uvicorn.run(
        "squatchserve.main:app",
        host=config.host,
        port=config.port,
        reload=False
    )


if __name__ == "__main__":
    main()
