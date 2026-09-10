from __future__ import annotations

from pathlib import Path
from typing import Any

from .backends import ChatCoordinator, ChatEntityProposer, ChatEvidenceVQA, LocalSelectionCoordinator, OpenAICompatibleClient, SAMed2DSegmenter
from .config import ConfigError, require
from .pipeline import CAREPipeline
from .schemas import VQARecord, read_jsonl, write_jsonl


VALID_MODES = {"flow", "coord", "coord-local"}


def _with_image_root(record: VQARecord, root: str | None) -> VQARecord:
    if not root:
        return record
    root_path = Path(root)
    images = []
    for value in record.image:
        path = Path(value)
        if path.is_absolute():
            images.append(str(path))
        else:
            try:
                path.relative_to(root_path)
                images.append(str(path))
            except ValueError:
                images.append(str(root_path / path))
    return VQARecord(record.id, tuple(images), record.question, record.answer, record.split, record.metadata)


def _client(value: dict[str, Any], default_model: str) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        model=value.get("model", default_model), base_url=value.get("base_url"),
        api_key_env=value.get("api_key_env", "OPENAI_API_KEY"), timeout=int(value.get("timeout", 120)), retries=int(value.get("retries", 3)),
    )


def build_pipeline(config: dict[str, Any]) -> tuple[CAREPipeline, Any | None]:
    require(config, "models")
    mode = str(config.get("mode", "flow"))
    if mode not in VALID_MODES:
        raise ConfigError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
    models = config["models"]
    proposer = ChatEntityProposer(_client(models.get("entity", {}), "care-entity-proposal"))
    vqa = ChatEvidenceVQA(_client(models.get("egvqa", {}), "care-egvqa"))
    segment = models.get("segmenter", {})
    require(segment, "checkpoint")
    segmenter = SAMed2DSegmenter(segment["checkpoint"], segment.get("device", "cuda"), float(segment.get("threshold", 0.5)), segment.get("output_dir", "outputs/masks"))
    pipeline = CAREPipeline(proposer, segmenter, vqa, float(config.get("mask_filter_threshold", 70)), config.get("work_dir", "outputs/evidence"))
    if mode == "flow":
        return pipeline, None
    coordinator_config = models.get("coordinator", {})
    client = _client(coordinator_config, "gpt-5" if mode == "coord" else "care-local-coordinator")
    return pipeline, ChatCoordinator(client, int(coordinator_config.get("max_steps", 4))) if mode == "coord" else LocalSelectionCoordinator(client)


def run_inference(config: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    require(config, "input", "output")
    mode = str(config.get("mode", "flow"))
    if mode not in VALID_MODES:
        raise ConfigError(f"mode must be one of {sorted(VALID_MODES)}, got {mode!r}")
    source = Path(config["input"])
    if dry_run and not source.exists():
        return {"mode": mode, "records": 0, "output": config["output"], "input_available": False}
    rows = [VQARecord.from_dict(value) for value in read_jsonl(source)]
    if dry_run:
        return {"mode": mode, "records": len(rows), "output": config["output"], "input_available": True}
    pipeline, coordinator = build_pipeline(config)
    traces = []
    for record in rows:
        runtime_record = _with_image_root(record, config.get("image_root"))
        trace = pipeline.run_flow(runtime_record) if coordinator is None else pipeline.run_coordinated(runtime_record, coordinator, local=mode == "coord-local")
        payload = record.to_dict()
        payload.update(trace.to_dict())
        traces.append(payload)
    write_jsonl(config["output"], traces)
    return {"mode": mode, "records": len(traces), "output": config["output"]}
