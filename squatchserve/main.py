"""SquatchServe - Freedom-First Local AI Model Server

Main entry point for the FastAPI application.
"""
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .api import chat, models, health
from .core.config import get_config

# Create FastAPI app
app = FastAPI(
    title="SquatchServe",
    description="Freedom-First Local AI Model Server by CSAI",
    version="0.1.0"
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
