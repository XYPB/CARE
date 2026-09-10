from PIL import Image

from care.pipeline import CAREPipeline, majority_vote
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
        answer = "pneumonia" if evidence.mode != "global" else "normal"
        return AnswerRecord(f"used {evidence.mode}", answer)


class Coordinator:
    supports_review = True

    def __init__(self, mode="zoom"):
        self.mode = mode

    def select(self, images, question, available_modes):
        return self.mode

    def review(self, question, candidates):
        return AnswerRecord("consistent", next(iter(candidates.values())).answer)


class LocalCoordinator(Coordinator):
    supports_review = False


def fixture(tmp_path):
    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (16, 16), "white").save(image)
    Image.new("L", (16, 16), 255).save(mask)
    record = VQARecord("1", (str(image),), "What is present?")
    proposer = Proposer()
    segmenter = Segmenter(str(mask))
    return CAREPipeline(proposer, segmenter, VQA(), work_dir=str(tmp_path / "work")), record, proposer, segmenter


def test_flow_votes_all_evidence_modes(tmp_path):
    pipeline, record, _, _ = fixture(tmp_path)
    trace = pipeline.run_flow(record)
    assert set(trace.evidence_answers) == {"global", "mask", "zoom"}
    assert trace.final_answer == "pneumonia"


def test_coordinator_routes_before_specialists(tmp_path):
    pipeline, record, proposer, segmenter = fixture(tmp_path)
    trace = pipeline.run_coordinated(record, Coordinator("global"))
    assert trace.final_answer == "normal"
    assert proposer.calls == segmenter.calls == 0
    assert (tmp_path / "work" / "1" / "global.png").is_file()


def test_coordinator_reviews_grounded_route(tmp_path):
    pipeline, record, proposer, segmenter = fixture(tmp_path)
    trace = pipeline.run_coordinated(record, Coordinator("zoom"))
    assert trace.final_answer == "pneumonia"
    assert trace.review == "consistent"
    assert proposer.calls == segmenter.calls == 1


def test_local_coordinator_does_not_review(tmp_path):
    pipeline, record, _, _ = fixture(tmp_path)
    trace = pipeline.run_coordinated(record, LocalCoordinator(), local=True)
    assert trace.mode == "coord-local"
    assert trace.review is None


def test_divergent_vote_prefers_zoom():
    candidates = {
        "global": AnswerRecord("", "global answer"),
        "mask": AnswerRecord("", "mask answer"),
        "zoom": AnswerRecord("", "zoom answer"),
    }
    assert majority_vote(candidates) == "zoom answer"
