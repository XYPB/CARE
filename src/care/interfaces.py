from __future__ import annotations

from typing import Protocol, Sequence

from .schemas import AnswerRecord, EvidenceRecord, MaskRecord


class EntityProposer(Protocol):
    def propose(self, images: Sequence[str], question: str) -> Sequence[str]: ...


class Segmenter(Protocol):
    def segment(self, image: str, entity: str) -> MaskRecord: ...


class EvidenceVQA(Protocol):
    def answer(self, evidence: EvidenceRecord, question: str) -> AnswerRecord: ...


class Coordinator(Protocol):
    supports_review: bool

    def select(self, images: Sequence[str], question: str, available_modes: Sequence[str]) -> str: ...

    def review(self, question: str, candidates: dict[str, AnswerRecord]) -> AnswerRecord: ...

