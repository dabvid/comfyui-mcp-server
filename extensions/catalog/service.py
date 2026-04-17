"""Catalog service orchestration."""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional

from tools.helpers import register_and_build_response

from .catalog_client import CatalogClient, RawCatalogItem
from .compile import apply_overrides, derive_editable_inputs, fetch_object_info_map, flatten_workflow, preflight
from .normalize import normalize_item

logger = logging.getLogger("MCP_Server")


class CatalogService:
    """Live Comfy catalog orchestration on top of the existing execution path."""

    def __init__(self, base_url: str, comfyui_client, asset_registry):
        self.client = CatalogClient(base_url)
        self.comfyui_client = comfyui_client
        self.asset_registry = asset_registry

    def list_catalog(
        self,
        source_types: Optional[List[str]] = None,
        kind: Optional[str] = None,
        query: Optional[str] = None,
        runnable_only: bool = False,
    ) -> Dict[str, Any]:
        result = self.client.list_raw_catalog(source_types=source_types)
        items = [normalize_item(item, result["warnings"])["item"] for item in result["items"]]

        if kind:
            items = [item for item in items if item["kind"] == kind]
        if runnable_only:
            items = [item for item in items if item["runnableHint"] == "yes"]
        if query:
            lowered = query.lower()
            items = [
                item
                for item in items
                if any(lowered in str(item.get(field, "")).lower() for field in ("id", "name", "title", "summary"))
            ]

        return {
            "items": items,
            "warnings": [f"{warning.source_type}: {warning.message}" for warning in result["warnings"]],
        }

    def get_catalog_item(self, item_id: str) -> Dict[str, Any]:
        result = self.client.get_raw_catalog_item(item_id)
        item = result["item"]
        if item is None:
            return {
                "error": f"Catalog item not found: {item_id}",
                "warnings": [f"{warning.source_type}: {warning.message}" for warning in result["warnings"]],
            }

        normalized = normalize_item(item, result["warnings"])
        return {
            "item": normalized["item"],
            "raw": item.raw,
            "normalized": normalized["normalized"],
            "warnings": [f"{warning.source_type}: {warning.message}" for warning in result["warnings"]],
        }

    def prepare_catalog_item(self, item_id: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        try:
            workflow_doc = self.client.fetch_workflow_doc(item_id)
        except Exception as exc:
            message = str(exc)
            return self._blocked_response(item_id, [{"type": "fetch_failed", "url": item_id, "message": message}], "get_catalog_item")

        try:
            object_info = fetch_object_info_map(self.client.fetch_object_info())
        except Exception as exc:
            message = str(exc)
            return self._blocked_response(item_id, [{"type": "fetch_failed", "url": f"{self.client.base_url}/object_info", "message": message}], "list_workflows")

        flat = flatten_workflow(workflow_doc, object_info)
        if flat["blockers"]:
            return self._blocked_response(item_id, flat["blockers"], "get_catalog_item")

        patched = apply_overrides(flat["workflow"], overrides)
        if patched["blockers"]:
            return self._blocked_response(item_id, patched["blockers"], "prepare_catalog_item", overrides)

        missing = preflight(patched["workflow"], object_info)
        if missing:
            next_tool = "list_models" if any(blocker.get("type") == "missing_model" for blocker in missing) else "get_catalog_item"
            return self._blocked_response(item_id, missing, next_tool)

        return {
            "ready": True,
            "workflow": patched["workflow"],
            "appliedOverrides": patched["applied"],
            "editableInputs": derive_editable_inputs(patched["workflow"], object_info),
            "executionHints": {
                "longRunning": "Use run_catalog_item for one-shot execution or call get_job if the workflow runs longer than expected.",
                "outputCheck": "After execution, inspect get_asset_metadata or list_assets for the generated file.",
                "expectedOutputs": [],
            },
            "nextAction": {
                "tool": "run_catalog_item",
                "args": {"id": item_id, "overrides": overrides or {}},
            },
            "notes": flat["notes"],
        }

    def run_catalog_item(
        self,
        item_id: str,
        overrides: Optional[Dict[str, Any]] = None,
        return_inline_preview: bool = False,
    ) -> Dict[str, Any]:
        prepared = self.prepare_catalog_item(item_id, overrides)
        if not prepared.get("ready"):
            return prepared

        workflow = copy.deepcopy(prepared["workflow"])
        result = self.comfyui_client.run_custom_workflow(workflow)
        response = register_and_build_response(
            result,
            workflow_id=item_id,
            asset_registry=self.asset_registry,
            tool_name="run_catalog_item",
            return_inline_preview=return_inline_preview,
            session_id=None,
        )
        response["catalog_item_id"] = item_id
        return response

    def _blocked_response(
        self,
        item_id: str,
        blockers: List[Dict[str, Any]],
        next_tool: str,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        args: Dict[str, Any] = {}
        if next_tool in {"get_catalog_item", "prepare_catalog_item"}:
            args["id"] = item_id
        if next_tool == "prepare_catalog_item" and overrides:
            args["overrides"] = overrides
        return {
            "ready": False,
            "blockers": blockers,
            "nextAction": {"tool": next_tool, "args": args},
        }
