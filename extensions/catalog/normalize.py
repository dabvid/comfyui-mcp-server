"""Catalog item normalization."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from .catalog_client import RawCatalogItem, SourceWarning


def _as_object(value: Any) -> Dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _title_from_name(name: str) -> str:
    return " ".join(name.replace("_", " ").replace("-", " ").split()).strip()


def _infer_kind_from_strings(values: List[str]) -> str:
    normalized = [value.lower() for value in values]
    has_image = any("image" in value for value in normalized)
    has_video = any("video" in value for value in normalized)
    has_audio = any("audio" in value for value in normalized)
    has_model = any("model" in value for value in normalized)
    kinds = sum([has_image, has_video, has_audio, has_model])

    if kinds > 1:
        return "mixed"
    if has_image:
        return "image"
    if has_video:
        return "video"
    if has_audio:
        return "audio"
    if has_model:
        return "model"
    return "unknown"


def _infer_field_type(name: str, type_hint: Any) -> str:
    normalized_name = name.lower()
    normalized_type = type_hint.lower() if isinstance(type_hint, str) else ""

    if any(token in normalized_name for token in ("image", "file", "path")):
        return "file"
    if "string" in normalized_type:
        return "string"
    if any(token in normalized_type for token in ("int", "float", "number")):
        return "number"
    if any(token in normalized_type for token in ("boolean", "bool")):
        return "boolean"
    return "unknown"


def _parse_blueprint_document(raw: Dict[str, Any]) -> Dict[str, Any] | None:
    data = raw.get("data")
    if not isinstance(data, str):
        return None
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _collect_blueprint_fields(raw: Dict[str, Any]) -> Dict[str, Any]:
    document = _parse_blueprint_document(raw)
    definitions = _as_object(document.get("definitions")) if document else None
    subgraphs = definitions.get("subgraphs") if definitions and isinstance(definitions.get("subgraphs"), list) else []
    subgraph = _as_object(subgraphs[0]) if subgraphs else None

    inputs = []
    outputs = []
    editable_fields = []

    for input_entry in subgraph.get("inputs", []) if subgraph and isinstance(subgraph.get("inputs"), list) else []:
        input_obj = _as_object(input_entry)
        if not input_obj:
            continue
        label = input_obj.get("label") if isinstance(input_obj.get("label"), str) else input_obj.get("name")
        inputs.append(label if isinstance(label, str) else "unknown")

        name = input_obj.get("name")
        if not isinstance(name, str):
            continue
        lowered = name.lower()
        if any(token in lowered for token in ("prompt", "text", "negative_prompt", "tags", "lyrics", "width", "height", "length", "duration", "seed", "noise_seed")) or any(token in lowered for token in ("image", "file")):
            editable_fields.append(
                {
                    "name": name,
                    "label": input_obj.get("label") if isinstance(input_obj.get("label"), str) else _title_from_name(name),
                    "type": _infer_field_type(name, input_obj.get("type")),
                }
            )

    for output_entry in subgraph.get("outputs", []) if subgraph and isinstance(subgraph.get("outputs"), list) else []:
        output_obj = _as_object(output_entry)
        if not output_obj:
            continue
        outputs.append(output_obj.get("name") if isinstance(output_obj.get("name"), str) else "unknown")

    return {"inputs": inputs, "outputs": outputs, "editableFields": editable_fields}


def _collect_template_fields(raw: Dict[str, Any]) -> Dict[str, Any]:
    io = _as_object(raw.get("io")) or {}
    inputs = []
    outputs = []

    for entry in io.get("inputs", []) if isinstance(io.get("inputs"), list) else []:
        item = _as_object(entry)
        if not item:
            continue
        node_type = item.get("nodeType") if isinstance(item.get("nodeType"), str) else "input"
        file_name = item.get("file") if isinstance(item.get("file"), str) else ""
        inputs.append(f"{node_type}:{file_name}" if file_name else node_type)

    for entry in io.get("outputs", []) if isinstance(io.get("outputs"), list) else []:
        item = _as_object(entry)
        if not item:
            continue
        outputs.append(item.get("mediaType").upper() if isinstance(item.get("mediaType"), str) else "unknown")

    return {"inputs": inputs, "outputs": outputs, "editableFields": []}


def _summarize(item: RawCatalogItem, kind: str, inputs: List[str], outputs: List[str]) -> str:
    raw = _as_object(item.raw) or {}
    description = raw.get("description")
    if item.source_type == "template" and isinstance(description, str) and description.strip():
        return description

    parts = [item.source_type.replace("_", " ")]
    if kind != "unknown":
        parts.append(kind)
    if inputs:
        parts.append(f"inputs: {', '.join(inputs[:4])}")
    if outputs:
        parts.append(f"outputs: {', '.join(outputs[:3])}")
    return " | ".join(parts)


def derive_execution(item: RawCatalogItem) -> Dict[str, Any]:
    if item.source_type == "template":
        reason = "Template manifest exposes IO metadata but not a runnable workflow. Use prepare_catalog_item to compile it."
        mode = "metadata_only"
    else:
        reason = "Blueprint subgraph is UI-canvas shape. Use prepare_catalog_item to flatten into an API workflow."
        mode = "ui_subgraph"
    return {
        "mode": mode,
        "directlyExecutable": False,
        "nextAction": {"tool": "prepare_catalog_item", "args": {"id": item.id}},
        "reason": reason,
    }


def normalize_item(item: RawCatalogItem, source_warnings: List[SourceWarning] | None = None) -> Dict[str, Any]:
    raw = _as_object(item.raw) or {}

    if item.source_type == "blueprint":
        fields = _collect_blueprint_fields(raw)
    else:
        fields = _collect_template_fields(raw)

    kind_candidates = [
        raw.get("mediaType") if isinstance(raw.get("mediaType"), str) else "",
        *fields["outputs"],
        item.title,
        item.name,
        os.path.basename(item.location),
    ]
    kind = _infer_kind_from_strings([value for value in kind_candidates if value])
    warnings = [
        f"{warning.source_type}: {warning.message}"
        for warning in (source_warnings or [])
        if warning.source_type == item.source_type
    ]
    if not fields["inputs"] and not fields["outputs"]:
        warnings.append("Limited normalization: source does not expose direct runnable IO fields.")

    normalized_item = {
        "id": item.id,
        "sourceType": item.source_type,
        "name": item.name,
        "title": item.title,
        "kind": kind,
        "runnableHint": "yes" if item.source_type == "template" else "unknown",
        "location": item.location,
        "summary": _summarize(item, kind, fields["inputs"], fields["outputs"]),
        "warnings": warnings,
        "execution": derive_execution(item),
    }
    return {
        "item": normalized_item,
        "normalized": {
            "inputs": fields["inputs"],
            "outputs": fields["outputs"],
            "editableFields": fields["editableFields"],
            "warnings": warnings,
        },
    }
