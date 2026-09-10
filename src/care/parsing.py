from __future__ import annotations

import re


TAG_PATTERN = re.compile(r"<think>(?P<think>.*?)</think>\s*<answer>(?P<answer>.*?)</answer>", re.DOTALL | re.IGNORECASE)


def parse_reasoned_answer(text: str) -> tuple[str, str]:
    match = TAG_PATTERN.search(text or "")
    if not match:
        return "", ""
    return match.group("think").strip(), match.group("answer").strip()


def parse_entities(text: str, maximum: int = 5) -> list[str]:
    _, answer = parse_reasoned_answer(text)
    if not answer:
        return []
    bracketed = re.findall(r"\[([^\]]+)\]", answer)
    raw = bracketed or re.split(r"[,;\n]", answer)
    entities: list[str] = []
    for item in raw:
        fields = [field.strip() for field in item.split(",")]
        # CARE entity checkpoints emit [SIZE, POSITION, NAME]. A single
        # bracketed value is already an entity name and must not lose words
        # such as "left" or "upper".
        candidate = ", ".join(fields[2:]) if len(fields) >= 3 else item.strip()
        cleaned = candidate.strip(" ,\"'")
        if cleaned and cleaned.casefold() not in {entry.casefold() for entry in entities}:
            entities.append(cleaned)
        if len(entities) >= maximum:
            break
    return entities


def has_required_format(text: str) -> bool:
    return TAG_PATTERN.fullmatch((text or "").strip()) is not None
