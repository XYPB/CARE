from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .evidence import build_evidence_views
from .interfaces import Coordinator, EntityProposer, EvidenceVQA, Segmenter
from .rewards import normalize_answer
from .schemas import AnswerRecord, EvidenceRecord, InferenceTrace, MaskRecord, VQARecord


def _id_slug(record_id: str) -> str:
    """Restrict an untrusted record id to a single safe path component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", record_id).strip("-.") or "record"


def majority_vote(candidates: dict[str, AnswerRecord]) -> str:
    if not candidates:
        return ""
    normalized = [normalize_answer(item.answer) for item in candidates.values()]
    winner, count = Counter(normalized).most_common(1)[0]
    if count > 1:
        return next(item.answer for item in candidates.values() if normalize_answer(item.answer) == winner)
    # The paper and development workflow use zoom-in for fully divergent/open
    # answers because it was the strongest single clue in the ablation.
    for preferred in ("zoom", "mask", "global"):
        if preferred in candidates:
            return candidates[preferred].answer
    return next(iter(candidates.values())).answer


class CAREPipeline:
    def __init__(self, proposer: EntityProposer, segmenter: Segmenter, vqa: EvidenceVQA, threshold: float = 70.0, work_dir: str | None = None):
        self.proposer = proposer
        self.segmenter = segmenter
        self.vqa = vqa
        self.threshold = threshold
        self.work_dir = work_dir

    def _ground(self, record: VQARecord) -> tuple[tuple[str, ...], tuple[MaskRecord, ...], dict[str, EvidenceRecord]]:
        entities = tuple(self.proposer.propose(record.image, record.question))
        masks = tuple(self.segmenter.segment(record.image[0], entity) for entity in entities)
        output_dir = str(Path(self.work_dir) / _id_slug(record.id)) if self.work_dir else None
        views = build_evidence_views(record.image[0], masks, self.threshold, output_dir)
        return entities, masks, views

    def run_flow(self, record: VQARecord) -> InferenceTrace:
        entities, masks, views = self._ground(record)
        answers = {mode: self.vqa.answer(evidence, record.question) for mode, evidence in views.items()}
        fallbacks = {mode: evidence.fallback for mode, evidence in views.items() if evidence.fallback}
        return InferenceTrace(record.id, entities, masks, answers, majority_vote(answers), "flow", fallbacks=fallbacks)

    def run_coordinated(self, record: VQARecord, coordinator: Coordinator, local: bool = False) -> InferenceTrace:
        mode = coordinator.select(record.image, record.question, ("global", "mask", "zoom"))
        entities: tuple[str, ...] = ()
        masks: tuple[MaskRecord, ...] = ()
        views: dict[str, EvidenceRecord] | None = None
        answers: dict[str, AnswerRecord] = {}
        fallbacks: dict[str, str] = {}
        reviewed: AnswerRecord | None = None
        max_steps = 1 if local else max(1, int(getattr(coordinator, "max_steps", 1)))

        for _ in range(max_steps):
            if mode not in {"global", "mask", "zoom"}:
                raise ValueError(f"Coordinator selected unsupported evidence mode: {mode}")
            if mode not in answers:
                if mode == "global":
                    output_dir = str(Path(self.work_dir) / _id_slug(record.id)) if self.work_dir else None
                    evidence = build_evidence_views(record.image[0], (), self.threshold, output_dir)["global"]
                else:
                    if views is None:
                        entities, masks, views = self._ground(record)
                    evidence = views[mode]
                if evidence.fallback:
                    fallbacks[mode] = evidence.fallback
                answers[mode] = self.vqa.answer(evidence, record.question)
            if local or not hasattr(coordinator, "next_step"):
                break
            unused = tuple(candidate for candidate in ("global", "mask", "zoom") if candidate not in answers)
            if not unused:
                break
            decision = coordinator.next_step(record.image, record.question, answers, unused)
            if isinstance(decision, AnswerRecord):
                reviewed = decision
                break
            mode = decision

        if coordinator.supports_review:
            reviewed = reviewed or coordinator.review(record.question, answers)
            final, review = reviewed.answer, reviewed.reasoning
        else:
            final, review = answers[mode].answer, None
        return InferenceTrace(record.id, entities, masks, answers, final, "coord-local" if local else "coord", review, fallbacks=fallbacks)
