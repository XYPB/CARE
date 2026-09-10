from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Sequence

from .parsing import has_required_format, parse_entities, parse_reasoned_answer


Embedding = Sequence[float]


def cosine_similarity(left: Embedding, right: Embedding) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Embeddings must be non-empty and have equal dimensions")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return 0.0 if left_norm == 0 or right_norm == 0 else dot / (left_norm * right_norm)


def optimal_similarity_reward(predicted: Sequence[str], expected: Sequence[str], embed: Callable[[str], Embedding]) -> float:
    if not predicted or not expected:
        return 0.0
    matrix = [[cosine_similarity(embed(p), embed(e)) for e in expected] for p in predicted]
    rows, columns = len(predicted), len(expected)
    if rows <= columns:
        scores = (sum(matrix[row][column] for row, column in enumerate(choice)) for choice in itertools.permutations(range(columns), rows))
    else:
        scores = (sum(matrix[row][column] for column, row in enumerate(choice)) for choice in itertools.permutations(range(rows), columns))
    return max(scores) / min(rows, columns)


def count_reward(entities: Sequence[str]) -> float:
    return 1.0 if 0 < len(entities) <= 5 else 0.0


def repetition_reward(entities: Sequence[str]) -> float:
    repeated = len(entities) - len({item.casefold() for item in entities})
    return 1.0 / (repeated + 1)


def format_reward(completion: str) -> float:
    return 1.0 if has_required_format(completion) else 0.0


def entity_reward(completion: str, expected: Sequence[str], embed: Callable[[str], Embedding]) -> float:
    entities = parse_entities(completion)
    return optimal_similarity_reward(entities, expected, embed) + count_reward(entities) + repetition_reward(entities) + format_reward(completion)


def normalize_answer(value: str) -> str:
    value = value.casefold().strip()
    value = re.sub(r"[^\w\s]", " ", value)
    return " ".join(value.split())


def answer_reward(completion: str, expected: str) -> float:
    _, answer = parse_reasoned_answer(completion)
    return 1.0 if normalize_answer(answer) == normalize_answer(expected) else 0.0


def cot_length_reward(completion: str, cap: int = 200) -> float:
    reasoning, _ = parse_reasoned_answer(completion)
    return 0.25 * min(len(reasoning) / cap, 1.0) if reasoning else 0.0

