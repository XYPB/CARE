from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .backends import OpenAICompatibleClient
from .config import ConfigError, require
from .evaluation import evaluate_closed, evaluate_open
from .schemas import read_jsonl


def evaluate_from_config(config: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    require(config, "predictions", "task")
    task = str(config["task"])
    if task not in {"closed", "open"}:
        raise ConfigError("task must be closed or open")
    source = Path(config["predictions"])
    if dry_run and not source.exists():
        return {"task": task, "records": 0, "input_available": False}
    rows = list(read_jsonl(source))
    if dry_run:
        return {"task": task, "records": len(rows), "input_available": True}
    prediction_field = config.get("prediction_field", "final_answer")
    answer_field = config.get("answer_field", "answer")
    if task == "closed":
        result = evaluate_closed((str(row.get(prediction_field, "")), str(row.get(answer_field, ""))) for row in rows)
    else:
        judge_config = config.get("judge") or {}
        client = OpenAICompatibleClient(judge_config.get("model", "gpt-5"), judge_config.get("base_url"), judge_config.get("api_key_env", "OPENAI_API_KEY"))

        def judge(question: str, prediction: str, expected: str) -> bool:
            prompt = f"Question: {question}\nReference: {expected}\nPrediction: {prediction}\nIs the prediction medically equivalent to the reference? Return only yes or no."
            return client.chat([{"role": "user", "content": prompt}]).strip().casefold().startswith("yes")

        result = evaluate_open(((str(row.get("question", "")), str(row.get(prediction_field, "")), str(row.get(answer_field, ""))) for row in rows), judge)
    payload = {"total": result.total, "correct": result.correct, "accuracy": result.accuracy}
    if config.get("output"):
        destination = Path(config["output"])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
