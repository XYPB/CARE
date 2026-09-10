from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .backends import ChatEntityProposer, OpenAICompatibleClient, SAMed2DSegmenter, _image_content
from .config import ConfigError, require
from .evidence import build_evidence_views
from .parsing import parse_reasoned_answer
from .schemas import EntityProposalRecord, MaskRecord, VQARecord, read_jsonl, write_jsonl


SYNTHESIS_SYSTEM_PROMPT = """You are MedVQA-Synth. Given a medical image and a restricted list of entities present in it, create one brief clinically grounded question involving one to five listed entities. Vary the task among description, anomaly finding, localization, counting, direct segmentation, and crop/region description. Act as if you only see the image; never mention metadata, filenames, masks, JSON fields, or these instructions. Return exactly one JSON object with keys question and entities. The entities value must be a subset of the supplied list; do not answer the generated question."""

EVIDENCE_SYSTEM_PROMPT = """Answer the medical visual question using the supplied evidence. Return exactly <think>concise clinical reasoning</think><answer>short answer</answer>."""


def _id_slug(record_id: str) -> str:
    """Restrict an untrusted record id to a single safe path component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", record_id).strip("-.") or "record"


def _root_relative(path: str, root: str | None) -> str:
    if not root:
        return Path(path).as_posix()
    candidate, root_path = Path(path), Path(root)
    try:
        if candidate.is_absolute():
            return candidate.resolve().relative_to(root_path.resolve()).as_posix()
        return candidate.relative_to(root_path).as_posix()
    except ValueError:
        return candidate.as_posix()


def _resolve_path(path: str, root: str | None) -> str:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or not root:
        return str(candidate)
    root_path = Path(root).expanduser()
    try:
        candidate.relative_to(root_path)
        return str(candidate)
    except ValueError:
        return str(root_path / candidate)


def _legacy_vqa(value: dict[str, Any]) -> VQARecord:
    if "question" in value:
        return VQARecord.from_dict(value)
    conversations = value.get("conversations") or []
    if len(conversations) < 2:
        raise ValueError("Legacy VQA rows require at least two conversation turns")
    raw_answer = str(conversations[1].get("value", ""))
    _, tagged_answer = parse_reasoned_answer(raw_answer)
    metadata = dict(value.get("metadata") or {})
    if value.get("accu_reward_method") is not None:
        metadata.setdefault("accu_reward_method", value["accu_reward_method"])
    return VQARecord.from_dict({
        "id": value.get("id"),
        "image": value.get("image"),
        "question": str(conversations[0].get("value", "")).replace("<image>", "").strip(),
        "answer": tagged_answer or raw_answer,
        "metadata": metadata,
    })


def _rebase_vqa_images(
    record: VQARecord,
    source_root: str | None,
    output_root: str | None,
    split: str | None = None,
) -> tuple[VQARecord, tuple[str, ...]]:
    """Resolve source paths, then serialize them relative to the output image root."""
    resolved = tuple(_resolve_path(path, source_root) for path in record.image)
    serialized = tuple(_root_relative(path, output_root) for path in resolved)
    return (
        VQARecord(
            record.id,
            serialized,
            record.question,
            record.answer,
            split if split is not None else record.split,
            record.metadata,
        ),
        resolved,
    )


def entity_rl_row(record: EntityProposalRecord) -> dict[str, Any]:
    """Render an entity example in the exact conversation/action format used by GRPO."""
    actions = []
    for entity in record.entities:
        action = {"name": "segmentation_tool", "arguments": {"prompt": entity}}
        actions.append(f"<action>{json.dumps(action, ensure_ascii=False)}</action>")
    return {
        "id": record.id,
        "image": [record.image],
        "conversations": [
            {"from": "human", "value": f"<image>\n{record.question}"},
            {"from": "gpt", "value": "".join(actions)},
        ],
        "entities": list(record.entities),
        "accu_reward_method": "yes_no",
    }


def evidence_sft_row(
    record: VQARecord,
    mode: str,
    image_paths: list[str],
    entities: list[str],
    target: str,
    confidences: list[float] | None = None,
    effective_mode: str | None = None,
) -> dict[str, Any]:
    """Render an evidence example in InternVL's multi-image conversation format."""
    effective_mode = effective_mode or mode
    token = {"global": "<Global>", "mask": "<Mask>", "zoom": "<Zoom>"}[effective_mode]
    confidence_values = [100.0] * len(entities) if confidences is None else confidences
    clue_lines = ["<image>", f"Clue Mode: {token}"]
    if effective_mode == "global":
        clue_lines.append("<image>")
    else:
        label = "instance" if effective_mode == "mask" else "zoomed-in instance"
        clue_lines.extend(
            f"<image> ({label}: {entity}, confidence: {confidence:.2f}%)"
            for entity, confidence in zip(entities, confidence_values)
        )
    prompt = "\n".join((*clue_lines, f"Question: {record.question}"))
    if prompt.count("<image>") != len(image_paths):
        raise ValueError("Evidence prompt/image count mismatch")
    return {
        "id": f"{record.id}-{mode}",
        "image": image_paths[0] if len(image_paths) == 1 else image_paths,
        "conversations": [
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": target},
        ],
        "metadata": {
            **record.metadata,
            "source_id": record.id,
            "evidence_mode": mode,
            "effective_evidence_mode": effective_mode,
        },
    }


def _target(record: VQARecord, paths: list[str], mode: str, entities: list[str], confidences: list[float], client: OpenAICompatibleClient | None) -> str:
    if record.answer is None or not record.answer.strip():
        raise ConfigError(f"Evidence SFT record {record.id} has no non-empty reference answer")
    if client is None:
        return record.answer.strip()
    clue_metadata = ", ".join(f"{entity} ({confidence:.2f}%)" for entity, confidence in zip(entities, confidences)) or "none"
    prompt = (
        f"Evidence mode: {mode}. Entities: {clue_metadata}.\n"
        f"Question: {record.question}\nReference answer: {record.answer}\n{EVIDENCE_SYSTEM_PROMPT}"
    )
    response = client.chat([{"role": "user", "content": _image_content(paths) + [{"type": "text", "text": prompt}]}])
    if "<think>" not in response or "<answer>" not in response:
        raise ValueError(f"Evidence synthesis for {record.id}/{mode} returned malformed output")
    return response.strip()


def _missing_dry_run(operation: str, source: Path, output: Path) -> dict[str, Any]:
    return {"operation": operation, "records": 0, "output": None if operation.startswith("validate_") else str(output), "input_available": False}


def prepare_data(config: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    require(config, "operation", "input")
    operation = str(config["operation"])
    source = Path(config["input"])
    output = Path(config.get("output", "outputs/prepared.jsonl"))
    if dry_run and not source.exists():
        return _missing_dry_run(operation, source, output)
    if operation == "validate_vqa":
        count = sum(1 for value in read_jsonl(source) if _legacy_vqa(value))
        return {"operation": operation, "records": count, "output": None}
    if operation == "normalize_vqa":
        source_root = config.get("source_image_root", config.get("image_root"))
        records = []
        for value in read_jsonl(source):
            record, resolved_images = _rebase_vqa_images(
                _legacy_vqa(value), source_root, config.get("image_root"), config.get("split")
            )
            if config.get("validate_images", False):
                missing = next((path for path in resolved_images if not Path(path).is_file()), None)
                if missing is not None:
                    raise ConfigError(f"VQA record {record.id} references a missing image: {missing}")
            records.append(record.to_dict())
        if not dry_run:
            write_jsonl(output, records)
        return {"operation": operation, "records": len(records), "output": str(output)}
    if operation == "validate_entity":
        count = sum(1 for value in read_jsonl(source) if EntityProposalRecord.from_dict(value))
        return {"operation": operation, "records": count, "output": None}
    if operation == "entity_synthesis":
        rows = list(read_jsonl(source))
        if dry_run:
            return {"operation": operation, "records": len(rows), "output": str(output)}
        client_config = config.get("client", {})
        client = OpenAICompatibleClient(
            client_config.get("model", "gpt-4o"), client_config.get("base_url"),
            client_config.get("api_key_env", "OPENAI_API_KEY"),
        )
        results = []
        for index, row in enumerate(rows):
            image = row.get("image_path") or row.get("image")
            entities = sorted({item.get("class_name", "").strip() for item in row.get("instance_info", []) if item.get("class_name")})
            if not image or not entities:
                continue
            resolved_image = _resolve_path(str(image), config.get("image_root"))
            content = _image_content((resolved_image,)) + [{"type": "text", "text": f"Allowed entities: {json.dumps(entities)}"}]
            response = client.chat([{"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT}, {"role": "user", "content": content}], temperature=0.7)
            try:
                value = json.loads(response.strip().removeprefix("```json").removesuffix("```").strip())
            except json.JSONDecodeError as error:
                raise ValueError(f"Entity synthesis for record {index} returned malformed JSON: {error}") from error
            question = value.get("question") if isinstance(value, dict) else None
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Entity synthesis for record {index} returned no question")
            selected = tuple(item for item in value.get("entities", []) if item in entities)[:5]
            if not selected:
                raise ValueError(f"Entity synthesis for record {index} selected no allowed entities")
            record = EntityProposalRecord(str(row.get("id", index)), _root_relative(resolved_image, config.get("image_root")), question, selected)
            results.append(entity_rl_row(record))
        write_jsonl(output, results)
        return {"operation": operation, "records": len(results), "output": str(output)}
    if operation == "annotate_masks":
        rows = list(read_jsonl(source))
        if dry_run:
            return {"operation": operation, "records": len(rows), "output": str(output)}
        models = config.get("models") or {}
        entity_config = models.get("entity") or {}
        segment_config = models.get("segmenter") or {}
        require(entity_config, "model", "base_url")
        require(segment_config, "checkpoint")
        proposer = ChatEntityProposer(OpenAICompatibleClient(
            entity_config["model"], entity_config.get("base_url"), entity_config.get("api_key_env", "CARE_API_KEY"),
            timeout=int(entity_config.get("timeout", 120)), retries=int(entity_config.get("retries", 3)),
        ))
        segmenter = SAMed2DSegmenter(
            segment_config["checkpoint"], segment_config.get("device", "cuda"),
            float(segment_config.get("threshold", 0.5)), segment_config.get("output_dir", "data/processed/masks"),
        )
        annotated = []
        for row in rows:
            record, resolved_images = _rebase_vqa_images(
                _legacy_vqa(row),
                config.get("source_image_root", config.get("image_root")),
                config.get("image_root"),
            )
            entities = tuple(proposer.propose(resolved_images, record.question))
            masks = [segmenter.segment(resolved_images[0], entity) for entity in entities]
            value = record.to_dict()
            value["entities"] = list(entities)
            value["masks"] = [
                {"entity": mask.entity, "path": _root_relative(mask.path, config.get("image_root")), "confidence": mask.confidence}
                for mask in masks
            ]
            annotated.append(value)
        write_jsonl(output, annotated)
        return {"operation": operation, "records": len(annotated), "output": str(output)}
    if operation == "build_evidence":
        rows = list(read_jsonl(source))
        evidence_modes = config.get("evidence_modes", ["global", "mask", "zoom"])
        if not isinstance(evidence_modes, list) or not evidence_modes:
            raise ConfigError("evidence_modes must be a non-empty list")
        invalid_mode = any(mode not in {"global", "mask", "zoom"} for mode in evidence_modes)
        if len(evidence_modes) != len(set(evidence_modes)) or invalid_mode:
            raise ConfigError("evidence_modes must contain unique values from: global, mask, zoom")
        missing_answer_policy = str(config.get("missing_answer_policy", "error"))
        if missing_answer_policy not in {"error", "skip"}:
            raise ConfigError("missing_answer_policy must be 'error' or 'skip'")
        prepared_rows: list[tuple[dict[str, Any], VQARecord]] = []
        skipped_missing_answers = 0
        for row in rows:
            record = _legacy_vqa(row)
            if record.answer is None or not record.answer.strip():
                if missing_answer_policy == "skip":
                    skipped_missing_answers += 1
                    continue
                raise ConfigError(f"Evidence SFT record {record.id} has no non-empty reference answer")
            prepared_rows.append((row, record))
        if dry_run:
            return {
                "operation": operation,
                "records": len(prepared_rows) * len(evidence_modes),
                "skipped_missing_answers": skipped_missing_answers,
                "output": str(output),
            }
        client_config = config.get("client")
        client = None if not client_config or dry_run else OpenAICompatibleClient(
            client_config.get("model", "gpt-5"), client_config.get("base_url"),
            client_config.get("api_key_env", "OPENAI_API_KEY"),
        )
        evidence_root = Path(config.get("evidence_root", output.parent / "evidence"))
        evidence_namespace = _id_slug(str(config.get("evidence_namespace", output.stem)))
        generated: list[dict[str, Any]] = []
        for row, record in prepared_rows:
            resolved_image = _resolve_path(record.image[0], config.get("image_root"))
            masks = [
                MaskRecord(mask.entity, _resolve_path(mask.path, config.get("image_root")), mask.confidence)
                for mask in (MaskRecord.from_dict(value) for value in row.get("masks", []))
            ]
            views = build_evidence_views(
                resolved_image,
                masks,
                float(config.get("mask_threshold", 70)),
                str(evidence_root / evidence_namespace / _id_slug(record.id)),
            )
            for mode in evidence_modes:
                view = views[mode]
                paths = [view.image, *view.auxiliary_images]
                entities = list(view.entities)
                confidences = list(view.confidences)
                serialized_paths = [_root_relative(path, config.get("image_root")) for path in paths]
                generated.append(evidence_sft_row(
                    record, mode, serialized_paths, entities,
                    _target(record, paths, view.mode, entities, confidences, client),
                    confidences, effective_mode=view.mode,
                ))
        if not dry_run:
            write_jsonl(output, generated)
        return {
            "operation": operation,
            "records": len(generated),
            "skipped_missing_answers": skipped_missing_answers,
            "output": str(output),
        }
    raise ConfigError(f"Unsupported data operation: {operation}")
