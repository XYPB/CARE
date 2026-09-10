import json

import pytest

from PIL import Image

from care.data import entity_rl_row, evidence_sft_row, prepare_data
from care.config import ConfigError
from care.schemas import EntityProposalRecord, VQARecord, read_jsonl


def test_entity_rows_match_grpo_action_contract():
    row = entity_rl_row(EntityProposalRecord("1", "scan.png", "What is abnormal?", ("lung", "heart")))
    assert row["image"] == ["scan.png"]
    assert row["conversations"][0]["value"].startswith("<image>")
    solution = row["conversations"][1]["value"]
    assert solution.count('<action>{"name": "segmentation_tool"') == 2
    assert '"prompt": "lung"' in solution
    assert "image_id" not in solution


def test_evidence_rows_match_internvl_image_tokens():
    record = VQARecord("1", ("scan.png",), "Finding?", "normal")
    row = evidence_sft_row(record, "mask", ["scan.png", "mask.png"], ["lung"], "<think>x</think><answer>normal</answer>")
    assert row["image"] == ["scan.png", "mask.png"]
    assert row["conversations"][0]["value"].count("<image>") == len(row["image"])
    prompt = row["conversations"][0]["value"]
    assert "Clue Mode: <Mask>" in prompt
    assert "instance: lung, confidence: 100.00%" in prompt


def test_build_evidence_resolves_root_and_keeps_answer_only_targets(tmp_path):
    root = tmp_path / "data"
    image = root / "images" / "scan.png"
    mask = root / "masks" / "lung.png"
    image.parent.mkdir(parents=True)
    mask.parent.mkdir(parents=True)
    Image.new("RGB", (12, 12), "white").save(image)
    Image.new("L", (12, 12), 255).save(mask)
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "id": "case", "image": "images/scan.png", "question": "Finding?", "answer": "normal",
        "masks": [{"entity": "lung", "path": "masks/lung.png", "confidence": 91.3}],
    }) + "\n")
    output = root / "processed" / "all_views.jsonl"
    result = prepare_data({
        "operation": "build_evidence", "input": str(source), "output": str(output),
        "image_root": str(root), "mask_threshold": 70,
    })
    assert result["records"] == 3
    rows = list(read_jsonl(output))
    assert {row["metadata"]["evidence_mode"] for row in rows} == {"global", "mask", "zoom"}
    assert all(row["conversations"][1]["value"] == "normal" for row in rows)
    mask_row = next(row for row in rows if row["metadata"]["evidence_mode"] == "mask")
    assert "confidence: 91.30%" in mask_row["conversations"][0]["value"]


def test_normalize_vqa_rebases_images_and_preserves_legacy_metadata(tmp_path):
    source_root = tmp_path / "data" / "OmniMedVQA"
    source_root.mkdir(parents=True)
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "id": 7,
        "image": "Images/scan.png",
        "conversations": [
            {"from": "human", "value": "<image>\nFinding?"},
            {"from": "gpt", "value": "A"},
        ],
        "accu_reward_method": "mcq",
    }) + "\n")
    output = tmp_path / "evaluation.jsonl"
    prepare_data({
        "operation": "normalize_vqa",
        "input": str(source),
        "output": str(output),
        "source_image_root": str(source_root),
        "image_root": str(tmp_path / "data"),
        "split": "test",
    })
    row = next(read_jsonl(output))
    assert row["image"] == "OmniMedVQA/Images/scan.png"
    assert row["split"] == "test"
    assert row["metadata"]["accu_reward_method"] == "mcq"
    with pytest.raises(ConfigError, match="references a missing image"):
        prepare_data({
            "operation": "normalize_vqa",
            "input": str(source),
            "output": str(output),
            "source_image_root": str(source_root),
            "image_root": str(tmp_path / "data"),
            "validate_images": True,
        })


def test_build_evidence_can_skip_blank_training_targets(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "id": "blank", "image": "missing.png", "question": "Finding?", "answer": ""
    }) + "\n")
    result = prepare_data({
        "operation": "build_evidence",
        "input": str(source),
        "output": str(tmp_path / "output.jsonl"),
        "evidence_modes": ["mask", "zoom"],
        "missing_answer_policy": "skip",
    })
    assert result["records"] == 0
    assert result["skipped_missing_answers"] == 1


def test_build_evidence_rejects_blank_training_targets_by_default(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "id": "blank", "image": "missing.png", "question": "Finding?", "answer": " "
    }) + "\n")
    with pytest.raises(ConfigError, match="non-empty reference answer"):
        prepare_data({
            "operation": "build_evidence",
            "input": str(source),
            "output": str(tmp_path / "output.jsonl"),
        }, dry_run=True)


def test_build_evidence_dry_run_counts_selected_modes(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({
        "id": "case", "image": "missing.png", "question": "Finding?", "answer": "normal"
    }) + "\n")
    result = prepare_data({
        "operation": "build_evidence",
        "input": str(source),
        "output": str(tmp_path / "output.jsonl"),
        "evidence_modes": ["mask", "zoom"],
    }, dry_run=True)
    assert result["records"] == 2


def test_build_evidence_namespaces_generated_images_by_output(tmp_path):
    root = tmp_path / "data"
    source_a = tmp_path / "a.jsonl"
    source_b = tmp_path / "b.jsonl"
    image_a = root / "images" / "a.png"
    image_b = root / "images" / "b.png"
    image_a.parent.mkdir(parents=True)
    Image.new("RGB", (20, 20), "white").save(image_a)
    Image.new("RGB", (40, 40), "black").save(image_b)
    template = {"id": "shared-id", "question": "Finding?", "answer": "normal"}
    source_a.write_text(json.dumps({**template, "image": "images/a.png"}) + "\n")
    source_b.write_text(json.dumps({**template, "image": "images/b.png"}) + "\n")
    output_a = root / "processed" / "dataset_a_all_views.jsonl"
    output_b = root / "processed" / "dataset_b_all_views.jsonl"
    common = {"operation": "build_evidence", "image_root": str(root), "evidence_modes": ["global"]}

    prepare_data({**common, "input": str(source_a), "output": str(output_a)})
    row_a = next(read_jsonl(output_a))
    global_a = root / row_a["image"][1]
    assert Image.open(global_a).size == (20, 20)

    prepare_data({**common, "input": str(source_b), "output": str(output_b)})
    row_b = next(read_jsonl(output_b))
    global_b = root / row_b["image"][1]
    assert global_a != global_b
    assert Image.open(global_a).size == (20, 20)
    assert Image.open(global_b).size == (40, 40)
