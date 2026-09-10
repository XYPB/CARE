from PIL import Image

from care.pipeline import CAREPipeline
from care.schemas import AnswerRecord, MaskRecord, VQARecord


class Proposer:
    def __init__(self):
        self.calls = 0

    def propose(self, images, question):
        self.calls += 1
        return ["lung"]


class Segmenter:
    def __init__(self, mask):
        self.mask = mask
        self.calls = 0

    def segment(self, image, entity):
        self.calls += 1
        return MaskRecord(entity, self.mask, 95)


class VQA:
    def answer(self, evidence, question):
        return AnswerRecord(f"reason-{evidence.mode}", evidence.mode)


class IterativeCoordinator:
    supports_review = True
    max_steps = 3

    def select(self, images, question, available_modes):
        return "mask"

    def next_step(self, images, question, candidates, available_modes):
        if "zoom" not in candidates:
            return "zoom"
        return AnswerRecord("reviewed both", "zoom")

    def review(self, question, candidates):
        raise AssertionError("A final iterative decision should not call fallback review")


def test_iterative_coordinator_reuses_grounding(tmp_path):
    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (12, 12), "white").save(image)
    Image.new("L", (12, 12), 255).save(mask)
    proposer, segmenter = Proposer(), Segmenter(str(mask))
    pipeline = CAREPipeline(proposer, segmenter, VQA(), work_dir=str(tmp_path / "work"))
    trace = pipeline.run_coordinated(VQARecord("1", (str(image),), "Finding?"), IterativeCoordinator())
    assert list(trace.evidence_answers) == ["mask", "zoom"]
    assert trace.final_answer == "zoom"
    assert trace.review == "reviewed both"
    assert proposer.calls == segmenter.calls == 1
