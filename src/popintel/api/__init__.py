"""Thin FastAPI REST transport layer over popintel.services (Slice 2 / T3.2)."""

from __future__ import annotations

from popintel.api.app import app, create_app

__all__ = ["app", "create_app"]
