"""Compilation helpers for catalog items."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


WIDGET_SCALAR_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
UI_ONLY_TYPES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
MODEL_INPUT_NAMES = {
    "ckpt_name",
    "vae_name",
    "clip_name",
    "clip_name1",
    "clip_name2",
    "clip_name3",
    "unet_name",
    "lora_name",
    "model_name",
    "style_model_name",
    "gligen_name",
    "control_net_name",
}
PROMPT_TOKENS = ["prompt", "text", "tags", "lyrics", "description", "caption", "negative_prompt"]
SEED_TOKENS = ["seed", "noise_seed"]
DIMENSION_TOKENS = ["width", "height", "batch_size", "steps", "cfg", "denoise"]
DURATION_TOKENS = ["length", "duration", "seconds", "frames", "fps"]


@dataclass(frozen=True)
class NodeInput:
    name: str
    kind: str
    socket_type: Optional[str]
    allowed_values: Optional[List[str]]
    control_after_generate: bool


ObjectInfo = Dict[str, Dict[str, Any]]
ApiWorkflow = Dict[str, Dict[str, Any]]


def fetch_object_info_map(raw_object_info: Dict[str, Any]) -> ObjectInfo:
    info: ObjectInfo = {}
    for class_type, value in raw_object_info.items():
        schema = _parse_node_schema(class_type, value)
        if schema is not None:
            info[class_type] = schema
    return info


def _parse_node_schema(class_type: str, value: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(value, dict):
        return None

    input_obj = value.get("input")
    input_order = value.get("input_order")
    if not isinstance(input_obj, dict) or not isinstance(input_order, dict):
        return {"classType": class_type, "inputs": []}

    inputs: List[NodeInput] = []
    for group in ("required", "optional"):
        order = input_order.get(group)
        defs = input_obj.get(group)
        if not isinstance(order, list) or not isinstance(defs, dict):
            continue
        for name in order:
            if not isinstance(name, str):
                continue
            parsed = _parse_input_def(name, defs.get(name))
            if parsed is not None:
                inputs.append(parsed)
    return {"classType": class_type, "inputs": inputs}


def _parse_input_def(name: str, definition: Any) -> Optional[NodeInput]:
    if not isinstance(definition, list) or not definition:
        return None

    descriptor = definition[0]
    options = definition[1] if len(definition) > 1 and isinstance(definition[1], dict) else {}
    control_after_generate = options.get("control_after_generate") is True

    if isinstance(descriptor, list):
        return NodeInput(
            name=name,
            kind="widget",
            socket_type=None,
            allowed_values=[value for value in descriptor if isinstance(value, str)],
            control_after_generate=control_after_generate,
        )

    if not isinstance(descriptor, str):
        return None

    if descriptor in WIDGET_SCALAR_TYPES:
        allowed_values = options.get("options") if isinstance(options.get("options"), list) else None
        if descriptor == "COMBO":
            allowed_values = [value for value in (allowed_values or []) if isinstance(value, str)]
        else:
            allowed_values = None
        return NodeInput(
            name=name,
            kind="widget",
            socket_type=None,
            allowed_values=allowed_values,
            control_after_generate=control_after_generate,
        )

    return NodeInput(
        name=name,
        kind="socket",
        socket_type=descriptor,
        allowed_values=None,
        control_after_generate=False,
    )


def flatten_workflow(document: Dict[str, Any], object_info: ObjectInfo) -> Dict[str, Any]:
    raw_nodes = document.get("nodes") if isinstance(document.get("nodes"), list) else []
    raw_links = document.get("links") if isinstance(document.get("links"), list) else []

    nodes_by_id = {}
    for node in raw_nodes:
        if isinstance(node, dict) and "id" in node:
            nodes_by_id[node["id"]] = node

    link_index = {}
    for link in raw_links:
        if isinstance(link, list) and len(link) >= 3:
            link_index[link[0]] = {"src_node_id": link[1], "src_output_idx": link[2]}

    workflow: ApiWorkflow = {}
    blockers: List[Dict[str, Any]] = []
    notes: List[str] = []

    for node in raw_nodes:
        if not isinstance(node, dict):
            continue
        node_type = node.get("type")
        node_id = node.get("id")
        if node_type in UI_ONLY_TYPES:
            continue
        if not isinstance(node_type, str) or node_id is None:
            continue
        if _is_subgraph_reference(node_type):
            blockers.append({"type": "subgraph_reference_unsupported", "nodeId": str(node_id), "reference": node_type})
            continue

        schema = object_info.get(node_type)
        if not schema:
            blockers.append({"type": "missing_node_class", "class_type": node_type, "nodeId": str(node_id)})
            continue

        linked_inputs = {}
        for entry in node.get("inputs", []) or []:
            if isinstance(entry, dict) and isinstance(entry.get("link"), int):
                linked_inputs[entry.get("name")] = entry["link"]

        widget_values = node.get("widgets_values") if isinstance(node.get("widgets_values"), list) else []
        inputs: Dict[str, Any] = {}
        widget_cursor = 0

        for input_def in schema["inputs"]:
            if input_def.name in linked_inputs:
                link_id = linked_inputs[input_def.name]
                try:
                    resolved = _resolve_link(link_id, link_index, nodes_by_id, blockers, node, input_def)
                except ValueError as exc:
                    blockers.append(
                        {
                            "type": "primitive_node_missing_value",
                            "nodeId": str(node_id),
                            "inputName": input_def.name,
                            "message": str(exc),
                        }
                    )
                    resolved = None
                if resolved is not None:
                    inputs[input_def.name] = resolved
                if input_def.kind == "widget":
                    widget_cursor += 2 if input_def.control_after_generate else 1
                continue

            if input_def.kind == "socket":
                continue

            if widget_cursor >= len(widget_values):
                blockers.append(
                    {
                        "type": "widgets_values_underflow",
                        "nodeId": str(node_id),
                        "classType": node_type,
                        "inputName": input_def.name,
                    }
                )
                continue

            inputs[input_def.name] = widget_values[widget_cursor]
            widget_cursor += 2 if input_def.control_after_generate else 1

        workflow[str(node_id)] = {"class_type": node_type, "inputs": inputs}

    return {"workflow": workflow, "blockers": blockers, "notes": notes}


def _resolve_link(
    link_id: int,
    link_index: Dict[int, Dict[str, Any]],
    nodes_by_id: Dict[Any, Dict[str, Any]],
    blockers: List[Dict[str, Any]],
    dst_node: Dict[str, Any],
    input_def: NodeInput,
) -> Optional[Any]:
    source = link_index.get(link_id)
    if not source:
        blockers.append({"type": "dangling_link", "nodeId": str(dst_node.get("id")), "inputName": input_def.name, "linkId": link_id})
        return None

    src_node = nodes_by_id.get(source["src_node_id"])
    if not src_node:
        blockers.append({"type": "dangling_link", "nodeId": str(dst_node.get("id")), "inputName": input_def.name, "linkId": link_id})
        return None

    src_type = src_node.get("type")
    if src_type == "PrimitiveNode":
        values = src_node.get("widgets_values") if isinstance(src_node.get("widgets_values"), list) else []
        if not values:
            raise ValueError(
                f"PrimitiveNode {src_node.get('id', 'unknown')} linked to {input_def.name} is missing widgets_values[0]"
            )
        return values[0]

    if src_type in UI_ONLY_TYPES:
        blockers.append({"type": "dangling_link", "nodeId": str(dst_node.get("id")), "inputName": input_def.name, "linkId": link_id})
        return None

    return [str(source["src_node_id"]), source["src_output_idx"]]


def _is_subgraph_reference(node_type: str) -> bool:
    parts = node_type.split("-")
    return len(parts) == 5 and all(parts)


def apply_overrides(workflow: ApiWorkflow, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    applied: Dict[str, Any] = {}
    blockers: List[Dict[str, Any]] = []
    if not overrides:
        return {"workflow": workflow, "applied": applied, "blockers": blockers}

    for override_path, value in overrides.items():
        parts = override_path.split(".")
        if len(parts) != 3 or parts[1] != "inputs":
            blockers.append({"type": "invalid_override_path", "path": override_path, "reason": 'expected "<nodeId>.inputs.<name>"'})
            continue
        node_id, _, input_name = parts
        node = workflow.get(node_id)
        if not node:
            blockers.append({"type": "invalid_override_path", "path": override_path, "reason": f"node {node_id} not in workflow"})
            continue
        if input_name not in node["inputs"]:
            blockers.append(
                {
                    "type": "invalid_override_path",
                    "path": override_path,
                    "reason": f"input {input_name} not present on node {node_id} (class {node['class_type']})",
                }
            )
            continue
        node["inputs"][input_name] = value
        applied[override_path] = value

    return {"workflow": workflow, "applied": applied, "blockers": blockers}


def preflight(workflow: ApiWorkflow, object_info: ObjectInfo) -> List[Dict[str, Any]]:
    blockers: List[Dict[str, Any]] = []
    for node_id, node in workflow.items():
        schema = object_info.get(node["class_type"])
        if not schema:
            blockers.append({"type": "missing_node_class", "class_type": node["class_type"], "nodeId": node_id})
            continue

        for input_def in schema["inputs"]:
            if not input_def.allowed_values or input_def.name not in MODEL_INPUT_NAMES:
                continue
            value = node["inputs"].get(input_def.name)
            if not isinstance(value, str):
                continue
            if value not in input_def.allowed_values:
                blockers.append(
                    {
                        "type": "missing_model",
                        "kind": _model_kind_from_input_name(input_def.name),
                        "name": value,
                        "nodeClass": node["class_type"],
                        "nodeId": node_id,
                        "allowed": input_def.allowed_values,
                    }
                )
    return blockers


def _model_kind_from_input_name(name: str) -> str:
    if name == "ckpt_name":
        return "checkpoint"
    if name == "vae_name":
        return "vae"
    if name.startswith("clip_name"):
        return "clip"
    if name == "unet_name":
        return "diffusion_model"
    if name == "lora_name":
        return "lora"
    if name == "control_net_name":
        return "controlnet"
    if name == "style_model_name":
        return "style_model"
    if name == "gligen_name":
        return "gligen"
    return "model"


def derive_editable_inputs(workflow: ApiWorkflow, object_info: ObjectInfo) -> List[Dict[str, Any]]:
    editable = []
    for node_id, node in workflow.items():
        schema = object_info.get(node["class_type"])
        if not schema:
            continue
        for input_def in schema["inputs"]:
            if input_def.kind != "widget":
                continue
            value = node["inputs"].get(input_def.name)
            if isinstance(value, list):
                continue
            kind = _classify_editable_kind(input_def.name)
            if not kind:
                continue
            entry = {
                "path": f"{node_id}.inputs.{input_def.name}",
                "nodeClass": node["class_type"],
                "kind": kind,
                "currentValue": value,
            }
            if input_def.allowed_values:
                entry["allowed"] = input_def.allowed_values
            editable.append(entry)
    order = {"prompt": 0, "seed": 1, "dimension": 2, "duration": 3, "model": 4, "other": 5}
    return sorted(editable, key=lambda item: (order[item["kind"]], item["path"]))


def _classify_editable_kind(name: str) -> Optional[str]:
    normalized = name.lower()
    if normalized in MODEL_INPUT_NAMES:
        return "model"
    if any(token == normalized for token in SEED_TOKENS):
        return "seed"
    if any(normalized == token or normalized.endswith(f"_{token}") or normalized.startswith(f"{token}_") for token in PROMPT_TOKENS):
        return "prompt"
    if any(token == normalized for token in DIMENSION_TOKENS):
        return "dimension"
    if any(token == normalized for token in DURATION_TOKENS):
        return "duration"
    return None
