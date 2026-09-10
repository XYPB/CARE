from __future__ import annotations

from pathlib import Path
from typing import Any

from .backends import OpenAICompatibleClient, _image_data_url
from .config import ConfigError, require
from .schemas import VQARecord, read_jsonl, write_jsonl


_TRANSFORMERS_PIPELINES: dict[str, Any] = {}


def _openai_answer(client: OpenAICompatibleClient, record: VQARecord) -> str:
    content = [{"type": "image_url", "image_url": {"url": _image_data_url(record.image[0])}}, {"type": "text", "text": f"Answer this medical visual question with a short phrase only: {record.question}"}]
    return client.chat([{"role": "user", "content": content}], max_tokens=128).strip()


def _transformers_answer(model_name: str, record: VQARecord) -> str:
    if model_name not in _TRANSFORMERS_PIPELINES:
        try:
            from transformers import pipeline
        except ImportError as error:
            raise RuntimeError("The transformers baseline backend requires the inference environment") from error
        _TRANSFORMERS_PIPELINES[model_name] = pipeline("image-text-to-text", model=model_name, device_map="auto")
    result = _TRANSFORMERS_PIPELINES[model_name](images=record.image[0], text=f"Answer with a short phrase only: {record.question}", max_new_tokens=64)
    if isinstance(result, list) and result:
        return str(result[0].get("generated_text", result[0]))
    return str(result)


def run_paper_baselines(config: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    require(config, "baselines", "input", "output_dir")
    source = Path(config["input"])
    names = [item["name"] for item in config["baselines"]]
    if dry_run and not source.exists():
        return {"baselines": names, "records": 0, "output_dir": config["output_dir"], "input_available": False}
    records = [VQARecord.from_dict(value) for value in read_jsonl(source)]
    if config.get("image_root"):
        root = Path(config["image_root"])
        rooted = []
        for record in records:
            images = []
            for item in record.image:
                path = Path(item)
                if path.is_absolute():
                    images.append(str(path))
                else:
                    try:
                        path.relative_to(root)
                        images.append(str(path))
                    except ValueError:
                        images.append(str(root / path))
            rooted.append(VQARecord(record.id, tuple(images), record.question, record.answer, record.split, record.metadata))
        records = rooted
    if dry_run:
        return {"baselines": names, "records": len(records), "output_dir": config["output_dir"], "input_available": True}
    output_dir = Path(config["output_dir"])
    summaries = []
    for baseline in config["baselines"]:
        name = baseline["name"]
        backend = baseline["backend"]
        if backend in {"openai", "openai_compatible"}:
            client = OpenAICompatibleClient(baseline["model"], baseline.get("base_url"), baseline.get("api_key_env", "OPENAI_API_KEY"))
            predictions = [_openai_answer(client, record) for record in records]
        elif backend == "transformers":
            predictions = [_transformers_answer(baseline["model"], record) for record in records]
        else:
            raise ConfigError(f"Unsupported baseline backend: {backend}")
        destination = output_dir / f"{name.casefold().replace(' ', '-').replace('/', '-')}.jsonl"
        write_jsonl(destination, ({**record.to_dict(), "prediction": prediction, "baseline": name} for record, prediction in zip(records, predictions)))
        summaries.append({"name": name, "output": str(destination), "records": len(records)})
    return {"baselines": summaries}
