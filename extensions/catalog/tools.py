"""FastMCP tool registration for catalog extension."""

from __future__ import annotations

from typing import Any, Dict, Optional

from mcp.server.fastmcp import FastMCP


def register_catalog_tools(mcp: FastMCP, catalog_service) -> None:
    """Register live Comfy catalog tools."""

    @mcp.tool()
    def list_catalog(
        source_types: Optional[list[str]] = None,
        kind: Optional[str] = None,
        query: Optional[str] = None,
        runnable_only: bool = False,
    ) -> dict:
        """List live Comfy templates and blueprints with light normalization."""
        return catalog_service.list_catalog(
            source_types=source_types,
            kind=kind,
            query=query,
            runnable_only=runnable_only,
        )

    @mcp.tool()
    def get_catalog_item(id: str) -> dict:
        """Fetch one live catalog item by id and return raw plus normalized views."""
        return catalog_service.get_catalog_item(id)

    @mcp.tool()
    def prepare_catalog_item(
        id: str,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Compile a live template or blueprint into an API workflow and report blockers."""
        return catalog_service.prepare_catalog_item(id, overrides=overrides)

    @mcp.tool()
    def run_catalog_item(
        id: str,
        overrides: Optional[Dict[str, Any]] = None,
        return_inline_preview: bool = False,
    ) -> dict:
        """Prepare and execute a live catalog item through the existing asset response path."""
        return catalog_service.run_catalog_item(
            id,
            overrides=overrides,
            return_inline_preview=return_inline_preview,
        )
