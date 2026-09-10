from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .rewards import normalize_answer


@dataclass(frozen=True)
class EvaluationResult:
    total: int
    correct: int
    accuracy: float


def evaluate_closed(predictions: Iterable[tuple[str, str]]) -> EvaluationResult:
    pairs = list(predictions)
    correct = sum(normalize_answer(prediction) == normalize_answer(expected) for prediction, expected in pairs)
    return EvaluationResult(len(pairs), correct, correct / len(pairs) if pairs else 0.0)


def evaluate_open(predictions: Iterable[tuple[str, str, str]], judge: Callable[[str, str, str], bool]) -> EvaluationResult:
    rows = list(predictions)
    correct = sum(bool(judge(question, prediction, expected)) for question, prediction, expected in rows)
    return EvaluationResult(len(rows), correct, correct / len(rows) if rows else 0.0)

