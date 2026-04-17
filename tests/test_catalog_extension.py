"""Tests for the live catalog extension."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from extensions.catalog import CatalogService


FIXTURES = Path(__file__).parent / "fixtures"


def _load_fixture(name: str):
    return json.loads((FIXTURES / name).read_text())


def _mock_response(payload, status_code=200):
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def _requests_side_effect():
    template_index = _load_fixture("catalog_template_index.json")
    blueprint = _load_fixture("catalog_blueprint.json")
    template_workflow = _load_fixture("catalog_template_workflow.json")
    object_info = _load_fixture("catalog_object_info.json")

    def side_effect(url, timeout=15):  # noqa: ARG001 - signature matches requests.get
        if url.endswith("/templates/index.json"):
            return _mock_response(template_index)
        if url.endswith("/global_subgraphs"):
            return _mock_response({"abc123": blueprint})
        if url.endswith("/global_subgraphs/abc123"):
            return _mock_response(blueprint)
        if url.endswith("/templates/simple_image.json"):
            return _mock_response(template_workflow)
        if url.endswith("/object_info"):
            return _mock_response(object_info)
        raise AssertionError(f"Unexpected URL: {url}")

    return side_effect


def test_list_catalog_normalizes_templates_and_blueprints(asset_registry):
    service = CatalogService("http://localhost:8188", MagicMock(), asset_registry)

    with patch("extensions.catalog.catalog_client.requests.get", side_effect=_requests_side_effect()):
        result = service.list_catalog()

    assert len(result["items"]) == 2
    assert {item["sourceType"] for item in result["items"]} == {"template", "blueprint"}
    assert all("execution" in item for item in result["items"])
    assert result["warnings"] == []


def test_get_catalog_item_returns_raw_and_normalized(asset_registry):
    service = CatalogService("http://localhost:8188", MagicMock(), asset_registry)

    with patch("extensions.catalog.catalog_client.requests.get", side_effect=_requests_side_effect()):
        result = service.get_catalog_item("template:default:simple_image")

    assert result["item"]["id"] == "template:default:simple_image"
    assert result["normalized"]["outputs"] == ["IMAGE"]
    assert result["raw"]["moduleName"] == "default"


def test_prepare_catalog_item_compiles_workflow_and_applies_overrides(asset_registry):
    service = CatalogService("http://localhost:8188", MagicMock(), asset_registry)

    with patch("extensions.catalog.catalog_client.requests.get", side_effect=_requests_side_effect()):
        result = service.prepare_catalog_item(
            "template:default:simple_image",
            overrides={"1.inputs.text": "a dog"},
        )

    assert result["ready"] is True
    assert result["workflow"]["1"]["inputs"]["text"] == "a dog"
    assert result["appliedOverrides"] == {"1.inputs.text": "a dog"}
    assert result["nextAction"]["tool"] == "run_catalog_item"


def test_prepare_catalog_item_reports_invalid_override_path(asset_registry):
    service = CatalogService("http://localhost:8188", MagicMock(), asset_registry)

    with patch("extensions.catalog.catalog_client.requests.get", side_effect=_requests_side_effect()):
        result = service.prepare_catalog_item(
            "template:default:simple_image",
            overrides={"1.bad.text": "a dog"},
        )

    assert result["ready"] is False
    assert result["blockers"][0]["type"] == "invalid_override_path"


def test_run_catalog_item_uses_existing_execution_path(asset_registry):
    comfyui_client = MagicMock()
    comfyui_client.run_custom_workflow.return_value = {
        "asset_url": "http://localhost:8188/view?filename=ComfyUI_1.png&type=output",
        "filename": "ComfyUI_1.png",
        "subfolder": "",
        "folder_type": "output",
        "prompt_id": "prompt-123",
        "asset_metadata": {
            "mime_type": "image/png",
            "width": 512,
            "height": 512,
            "bytes_size": 1024,
        },
        "comfy_history": {},
        "submitted_workflow": {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat"}}},
    }
    service = CatalogService("http://localhost:8188", comfyui_client, asset_registry)

    with patch("extensions.catalog.catalog_client.requests.get", side_effect=_requests_side_effect()):
        result = service.run_catalog_item("template:default:simple_image")

    assert result["tool"] == "run_catalog_item"
    assert result["catalog_item_id"] == "template:default:simple_image"
    assert result["mime_type"] == "image/png"
    comfyui_client.run_custom_workflow.assert_called_once()
