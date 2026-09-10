import json
import urllib.error

import pytest

from care.backends import ChatEvidenceVQA, LocalSelectionCoordinator, OpenAICompatibleClient
from care.schemas import EvidenceRecord


class Response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()


def test_client_retries_and_uses_gpt5_token_field(monkeypatch):
    attempts, payloads = [], []

    def urlopen(request, timeout):
        attempts.append(timeout)
        payloads.append(json.loads(request.data))
        if len(attempts) == 1:
            raise urllib.error.URLError("temporary")
        return Response()

    monkeypatch.setenv("TEST_OPENAI_KEY", "placeholder")
    monkeypatch.setattr("care.backends.urllib.request.urlopen", urlopen)
    monkeypatch.setattr("care.backends.time.sleep", lambda _: None)
    client = OpenAICompatibleClient("gpt-5", api_key_env="TEST_OPENAI_KEY", retries=2)
    assert client.chat([{"role": "user", "content": "hi"}], max_tokens=17) == "ok"
    assert len(attempts) == 2
    assert payloads[-1]["max_completion_tokens"] == 17
    assert "temperature" not in payloads[-1]


def test_client_reports_exhausted_service(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "placeholder")
    monkeypatch.setattr("care.backends.urllib.request.urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(urllib.error.URLError("down")))
    monkeypatch.setattr("care.backends.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        OpenAICompatibleClient("local", api_key_env="TEST_OPENAI_KEY", retries=2).chat([{"role": "user", "content": "hi"}])


def test_evidence_backend_interleaves_clue_metadata(tmp_path):
    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    image.write_bytes(b"image")
    mask.write_bytes(b"mask")

    class Client:
        def chat(self, messages, **kwargs):
            self.messages = messages
            return "<think>reason</think><answer>yes</answer>"

    client = Client()
    record = EvidenceRecord("mask", str(image), (str(mask),), ("lung",), (91.3,))
    answer = ChatEvidenceVQA(client).answer(record, "Finding?")
    assert answer.answer == "yes"
    content = client.messages[1]["content"]
    assert [item["type"] for item in content] == ["image_url", "text", "image_url", "text", "text"]
    assert "instance: lung, confidence: 91.30%" in content[3]["text"]


def test_evidence_backend_accepts_answer_only_checkpoint_output(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")

    class Client:
        def chat(self, messages, **kwargs):
            return "  no focal opacity  "

    answer = ChatEvidenceVQA(Client()).answer(EvidenceRecord("global", str(image)), "Finding?")
    assert answer.reasoning == ""
    assert answer.answer == "no focal opacity"


def test_evidence_backend_rejects_malformed_partial_tags(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")

    class Client:
        def chat(self, messages, **kwargs):
            return "<think>reason only</think>"

    with pytest.raises(ValueError, match="required tags"):
        ChatEvidenceVQA(Client()).answer(EvidenceRecord("global", str(image)), "Finding?")


def test_local_coordinator_uses_trained_clue_prompt(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")

    class Client:
        def chat(self, messages, **kwargs):
            self.messages = messages
            return "<think>local detail helps</think><answer>[zoom_in]</answer>"

    client = Client()
    mode = LocalSelectionCoordinator(client).select((str(image),), "Finding?", ("global", "mask", "zoom"))
    assert mode == "zoom"
    system, user = client.messages
    assert "decide which type of visual clue" in system["content"]
    assert "<answer>[CLUE]</answer>" in user["content"][-1]["text"]
