import json

import pytest

from care.schemas import EntityProposalRecord, MaskRecord, SchemaError, VQARecord, read_jsonl


def test_vqa_record_accepts_one_or_many_images():
    one = VQARecord.from_dict({"id": "1", "image": "a.png", "question": "Q?", "answer": "A"})
    many = VQARecord.from_dict({"id": "2", "image": ["a.png", "b.png"], "question": "Q?"})
    assert one.image == ("a.png",)
    assert many.image == ("a.png", "b.png")


def test_entity_and_mask_validation():
    entity = EntityProposalRecord.from_dict({"id": "1", "image": "a.png", "question": "Q?", "entities": ["lung"]})
    mask = MaskRecord.from_dict({"entity": "lung", "path": "m.png", "confidence": 70})
    assert entity.entities == ("lung",)
    historical = EntityProposalRecord.from_dict(
        {"id": 2, "image": ["scan.png"], "question": "Finding?", "entities": ["lung"]}
    )
    assert historical.image == "scan.png"

    assert mask.confidence == 70
    with pytest.raises(SchemaError):
        MaskRecord.from_dict({"entity": "lung", "path": "m.png", "confidence": 101})


def test_jsonl_reports_line_number(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": 1}\nnot-json\n', encoding="utf-8")
    with pytest.raises(SchemaError, match="line 2"):
        list(read_jsonl(path))

