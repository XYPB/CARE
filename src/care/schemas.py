from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


class SchemaError(ValueError):
    """Raised when a public CARE record violates its data contract."""


def _nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class VQARecord:
    id: str
    image: tuple[str, ...]
    question: str
    answer: str | None = None
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.id, "id")
        _nonempty(self.question, "question")
        if not isinstance(self.image, tuple) or not self.image or any(not isinstance(item, str) or not item.strip() for item in self.image):
            raise SchemaError("image must be a non-empty tuple of paths")
        if self.answer is not None and not isinstance(self.answer, str):
            raise SchemaError("answer must be a string or null")
        if not isinstance(self.metadata, dict):
            raise SchemaError("metadata must be an object")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VQARecord":
        image = value.get("image")
        images = (image,) if isinstance(image, str) else tuple(image or ())
        answer = value.get("answer")
        if answer is not None:
            answer = str(answer)
        return cls(
            id=_nonempty("" if value.get("id") is None else str(value["id"]), "id"),
            image=images,
            question=_nonempty(value.get("question"), "question"),
            answer=answer,
            split=value.get("split"),
            metadata=dict(value.get("metadata") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["image"] = self.image[0] if len(self.image) == 1 else list(self.image)
        return value


@dataclass(frozen=True)
class EntityProposalRecord:
    id: str
    image: str
    question: str
    entities: tuple[str, ...]

    def __post_init__(self) -> None:
        _nonempty(self.id, "id")
        _nonempty(self.image, "image")
        _nonempty(self.question, "question")
        if not 1 <= len(self.entities) <= 5 or any(not isinstance(item, str) or not item.strip() for item in self.entities):
            raise SchemaError("entities must contain between one and five non-empty names")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EntityProposalRecord":
        image = value.get("image")
        if isinstance(image, list):
            if len(image) != 1:
                raise SchemaError("entity image must be a string or one-element list")
            image = image[0]
        entities = tuple(str(item).strip() for item in value.get("entities", ()) if str(item).strip())
        return cls(
            id=_nonempty("" if value.get("id") is None else str(value["id"]), "id"),
            image=_nonempty(image, "image"),
            question=_nonempty(value.get("question"), "question"),
            entities=entities,
        )


@dataclass(frozen=True)
class MaskRecord:
    entity: str
    path: str
    confidence: float

    def __post_init__(self) -> None:
        _nonempty(self.entity, "entity")
        _nonempty(self.path, "path")
        if not isinstance(self.confidence, (int, float)) or not math.isfinite(self.confidence) or not 0 <= self.confidence <= 100:
            raise SchemaError("mask confidence must be finite and in [0, 100]")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MaskRecord":
        return cls(_nonempty(value.get("entity"), "entity"), _nonempty(value.get("path"), "path"), float(value.get("confidence", -1)))


@dataclass(frozen=True)
class EvidenceRecord:
    mode: str
    image: str
    auxiliary_images: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    confidences: tuple[float, ...] = ()
    fallback: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"global", "mask", "zoom"}:
            raise SchemaError(f"Unsupported evidence mode: {self.mode}")
        _nonempty(self.image, "image")
        if any(not isinstance(item, str) or not item.strip() for item in self.auxiliary_images):
            raise SchemaError("auxiliary_images must contain non-empty paths")
        if any(not isinstance(item, str) or not item.strip() for item in self.entities):
            raise SchemaError("entities must contain non-empty names")
        if len(self.entities) != len(self.confidences):
            raise SchemaError("entities and confidences must have equal length")
        if any(not isinstance(item, (int, float)) or not math.isfinite(item) or not 0 <= item <= 100 for item in self.confidences):
            raise SchemaError("confidences must be finite percentages in [0, 100]")


@dataclass(frozen=True)
class AnswerRecord:
    reasoning: str
    answer: str

    def __post_init__(self) -> None:
        if not isinstance(self.reasoning, str):
            raise SchemaError("reasoning must be a string")
        _nonempty(self.answer, "answer")


@dataclass(frozen=True)
class InferenceTrace:
    id: str
    entities: tuple[str, ...]
    masks: tuple[MaskRecord, ...]
    evidence_answers: dict[str, AnswerRecord]
    final_answer: str
    mode: str
    review: str | None = None
    fallbacks: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.id, "id")
        _nonempty(self.final_answer, "final_answer")
        if self.mode not in {"flow", "coord", "coord-local"}:
            raise SchemaError(f"Unsupported inference mode: {self.mode}")
        if not self.evidence_answers:
            raise SchemaError("evidence_answers must not be empty")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise SchemaError(f"Invalid JSON on line {line_number}: {error}") from error
            if not isinstance(value, dict):
                raise SchemaError(f"Line {line_number} must contain an object")
            yield value


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
