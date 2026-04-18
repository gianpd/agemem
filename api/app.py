"""
api/app.py
──────────
FastAPI application factory for the Agemem API.

Usage:
    uvicorn api.app:app --reload
    python -m api.app
    AGEMEM_CONFIG=config.yaml python -m api.app
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv(override=True)

from fastapi.staticfiles import StaticFiles
from api.v1.router import v1_router
from core.yaml_config import load_config, find_config_path, AgememYAMLConfig
from core.tracing import init_tracing

VERSION = "0.1.0"

# ── Load YAML config at import time ────────────────────────────────────────────
# This makes the config available to all API modules without passing it around.
_yaml_config: AgememYAMLConfig | None = None


def get_yaml_config() -> AgememYAMLConfig:
    """Get the loaded YAML config (loads lazily if not yet loaded)."""
    global _yaml_config
    if _yaml_config is None:
        _yaml_config = load_config()
    return _yaml_config


def create_app() -> FastAPI:
    """Build and configure the Agemem FastAPI application."""
    global _yaml_config
    _yaml_config = get_yaml_config()

    # Initialize tracing (seed logging, debug logs) with resolved path
    init_tracing(log_dir="logs", debug=True)

    app = FastAPI(
        title="Agemem API",
        version=VERSION,
        description="Agemem — Memory-augmented agent framework",
    )

    # CORS — from YAML config (falls back to env var, then "*")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_yaml_config.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Health check
    @app.get("/health", tags=["system"])
    def health():
        return {"status": "ok", "version": VERSION}

    # Mount API versions
    app.include_router(v1_router, prefix="/api/v1")

    # Serve Agemem UI as static files
    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    if ui_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app


app = create_app()


def run():
    """Entry point for the `agemem-api` console script."""
    import uvicorn

    cfg = get_yaml_config()
    host = cfg.server.host
    port = cfg.server.port
    uvicorn.run("api.app:app", host=host, port=port, reload=cfg.server.reload)


if __name__ == "__main__":
    run()
