"""HTTP client for live ComfyUI catalog endpoints."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

import requests

SourceType = Literal["blueprint", "template"]
logger = logging.getLogger("MCP_Server")


@dataclass(frozen=True)
class SourceWarning:
    source_type: str
    message: str


@dataclass(frozen=True)
class RawCatalogItem:
    id: str
    source_type: SourceType
    name: str
    title: str
    location: str
    raw: Any


def _strip_trailing_slash(url: str) -> str:
    return url.rstrip("/")


def _make_id(source_type: SourceType, value: str) -> str:
    return f"{source_type}:{value}"


class CatalogClient:
    """Fetch live templates and blueprints from a ComfyUI HTTP server."""

    def __init__(self, base_url: str, timeout: int = 15):
        self.base_url = _strip_trailing_slash(base_url)
        self.timeout = timeout

    @property
    def blueprints_url(self) -> str:
        return f"{self.base_url}/global_subgraphs"

    @property
    def templates_url(self) -> str:
        return f"{self.base_url}/templates/index.json"

    def list_raw_catalog(self, source_types: Optional[List[SourceType]] = None) -> Dict[str, Any]:
        selected = set(source_types or ["blueprint", "template"])
        items: List[RawCatalogItem] = []
        warnings: List[SourceWarning] = []

        if "blueprint" in selected:
            result = self._read_blueprints()
            if "warning" in result:
                warnings.append(result["warning"])
            else:
                items.extend(result["items"])

        if "template" in selected:
            result = self._read_templates()
            if "warning" in result:
                warnings.append(result["warning"])
            else:
                items.extend(result["items"])

        items.sort(key=lambda item: item.title.lower())
        return {"items": items, "warnings": warnings}

    def get_raw_catalog_item(self, item_id: str) -> Dict[str, Any]:
        if item_id.startswith("blueprint:"):
            blueprint_id = item_id[len("blueprint:") :]
            url = f"{self.blueprints_url}/{blueprint_id}"
            result = self._fetch_json(url, "blueprint")
            if "warning" in result:
                return {"item": None, "warnings": [result["warning"]]}

            raw = result["value"]
            if not isinstance(raw, dict):
                return {
                    "item": None,
                    "warnings": [SourceWarning("blueprint", f"{url} returned a non-object payload")],
                }

            name = raw.get("name") if isinstance(raw.get("name"), str) and raw.get("name", "").strip() else blueprint_id
            return {
                "item": RawCatalogItem(
                    id=item_id,
                    source_type="blueprint",
                    name=name,
                    title=name,
                    location=url,
                    raw=raw,
                ),
                "warnings": [],
            }

        if item_id.startswith("template:"):
            result = self.list_raw_catalog(["template"])
            item = next((entry for entry in result["items"] if entry.id == item_id), None)
            return {"item": item, "warnings": result["warnings"]}

        return {
            "item": None,
            "warnings": [SourceWarning("catalog", f"Unknown catalog id prefix: {item_id}")],
        }

    def fetch_workflow_doc(self, item_id: str) -> Dict[str, Any]:
        if item_id.startswith("template:"):
            rest = item_id[len("template:") :]
            name = rest.split(":", 1)[1] if ":" in rest else rest
            return self._fetch_json_object(f"{self.base_url}/templates/{name}.json")

        if item_id.startswith("blueprint:"):
            blueprint_id = item_id[len("blueprint:") :]
            raw = self._fetch_json_object(f"{self.blueprints_url}/{blueprint_id}")
            data = raw.get("data")
            if isinstance(data, str):
                try:
                    parsed = json.loads(data)
                except json.JSONDecodeError as exc:
                    logger.warning("Failed to decode blueprint payload for %s: %s", item_id, exc)
                    return raw
                if isinstance(parsed, dict):
                    return parsed
            return raw

        raise ValueError(f"Unknown catalog id prefix: {item_id}")

    def fetch_object_info(self) -> Dict[str, Any]:
        return self._fetch_json_object(f"{self.base_url}/object_info")

    def _read_blueprints(self) -> Dict[str, Any]:
        result = self._fetch_json(self.blueprints_url, "blueprint")
        if "warning" in result:
            return result

        payload = result["value"]
        if not isinstance(payload, dict):
            return {"warning": SourceWarning("blueprint", f"{self.blueprints_url} returned a non-object payload")}

        items: List[RawCatalogItem] = []
        for blueprint_id, raw in payload.items():
            name = raw.get("name") if isinstance(raw, dict) and isinstance(raw.get("name"), str) and raw.get("name", "").strip() else blueprint_id
            items.append(
                RawCatalogItem(
                    id=_make_id("blueprint", blueprint_id),
                    source_type="blueprint",
                    name=name,
                    title=name,
                    location=f"{self.blueprints_url}/{blueprint_id}",
                    raw=raw,
                )
            )

        items.sort(key=lambda item: item.title.lower())
        return {"items": items}

    def _read_templates(self) -> Dict[str, Any]:
        result = self._fetch_json(self.templates_url, "template")
        if "warning" in result:
            return result

        payload = result["value"]
        if not isinstance(payload, list):
            return {"warning": SourceWarning("template", f"{self.templates_url} returned a non-array payload")}

        items: List[RawCatalogItem] = []
        for module_index, module_entry in enumerate(payload):
            if not isinstance(module_entry, dict):
                continue

            module_name = module_entry.get("moduleName")
            if not isinstance(module_name, str) or not module_name.strip():
                module_name = f"module-{module_index}"

            templates = module_entry.get("templates")
            if not isinstance(templates, list):
                continue

            for template_index, template in enumerate(templates):
                if not isinstance(template, dict):
                    continue

                name = template.get("name")
                if not isinstance(name, str) or not name.strip():
                    name = f"template-{module_index}-{template_index}"
                title = template.get("title") if isinstance(template.get("title"), str) else name
                raw = {"moduleName": module_name, **template}
                items.append(
                    RawCatalogItem(
                        id=_make_id("template", f"{module_name}:{name}"),
                        source_type="template",
                        name=name,
                        title=title,
                        location=self.templates_url,
                        raw=raw,
                    )
                )

        items.sort(key=lambda item: item.title.lower())
        return {"items": items}

    def _fetch_json_object(self, url: str) -> Dict[str, Any]:
        response = requests.get(url, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError(f"GET {url} returned non-object payload")
        return body

    def _fetch_json(self, url: str, source_type: SourceType) -> Dict[str, Any]:
        try:
            response = requests.get(url, timeout=self.timeout)
            if response.status_code != 200:
                return {"warning": SourceWarning(source_type, f"{url} returned {response.status_code}")}
            return {"value": response.json()}
        except (json.JSONDecodeError, getattr(requests.exceptions, "JSONDecodeError", json.JSONDecodeError), ValueError) as exc:
            return {"warning": SourceWarning(source_type, f"Failed to decode JSON from {url}: {exc}")}
        except requests.RequestException as exc:
            return {"warning": SourceWarning(source_type, f"Failed to fetch {url}: {exc}")}
