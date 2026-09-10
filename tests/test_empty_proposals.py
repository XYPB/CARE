from PIL import Image

from care.pipeline import CAREPipeline
from care.schemas import AnswerRecord, VQARecord


class EmptyProposer:
    def propose(self, images, question):
        return []


class UnusedSegmenter:
    def segment(self, image, entity):
        raise AssertionError("No segmentation should run for an empty proposal")


class VQA:
    def answer(self, evidence, question):
        if evidence.mode != "global":
            assert evidence.fallback
        return AnswerRecord("fallback-aware", "normal")


def test_empty_proposal_has_explicit_fallbacks(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8), "white").save(image)
    trace = CAREPipeline(EmptyProposer(), UnusedSegmenter(), VQA()).run_flow(VQARecord("1", (str(image),), "Finding?"))
    assert trace.entities == ()
    assert trace.masks == ()
    assert set(trace.evidence_answers) == {"global", "mask", "zoom"}
    assert set(trace.fallbacks) == {"mask", "zoom"}
    assert "global" not in trace.fallbacks
    assert trace.to_dict()["fallbacks"]["mask"]
