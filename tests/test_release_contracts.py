from pathlib import Path

import pytest

from care.baselines import run_paper_baselines
from care.config import ConfigError, load_config
from care.data import prepare_data
from care.evaluate_cli import evaluate_from_config
from care.runtime import run_inference
from care.schemas import AnswerRecord, InferenceTrace, read_jsonl
from care.training import build_training_command


ROOT = Path(__file__).resolve().parents[1]


def test_placeholder_artifacts_do_not_break_dry_runs(tmp_path):
    missing = str(tmp_path / "not-released.jsonl")
    assert prepare_data({"operation": "validate_vqa", "input": missing}, dry_run=True)["input_available"] is False
    assert run_inference({"mode": "flow", "input": missing, "output": "out.jsonl"}, dry_run=True)["input_available"] is False
    assert evaluate_from_config({"task": "closed", "predictions": missing}, dry_run=True)["input_available"] is False
    baseline = {"input": missing, "output_dir": "out", "baselines": [{"name": "x", "backend": "transformers", "model": "x"}]}
    assert run_paper_baselines(baseline, dry_run=True)["input_available"] is False


def test_unknown_inference_mode_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="mode must be"):
        run_inference({"mode": "typo", "input": str(tmp_path / "x"), "output": "x"}, dry_run=True)


def test_canonical_commands_include_reproduction_controls():
    entity = build_training_command(load_config(ROOT / "configs" / "train" / "entity_dapo.yaml"))
    for flag in ("--max_anyres_num", "--max_pixels", "--attn_implementation", "--save_steps", "--seed"):
        assert flag in entity
    sft = build_training_command(load_config(ROOT / "configs" / "train" / "egvqa_sft_2b.yaml"))
    for flag in ("--down_sample_ratio", "--drop_path_rate", "--vision_select_layer", "--use_fast_tokenizer", "--group_by_length", "--ps_version"):
        assert flag in sft


def test_world_size_can_derive_per_device_batch():
    config = load_config(ROOT / "configs" / "train" / "egvqa_dapo_2b.yaml")
    del config["training"]["per_device_batch_size"]
    command = build_training_command(config)
    index = command.index("--per_device_train_batch_size")
    assert command[index + 1] == "8"


def test_inference_output_retains_evaluation_fields(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text('{"id":"1","image":"scan.png","question":"Q?","answer":"yes"}\n')
    output = tmp_path / "output.jsonl"

    class Pipeline:
        def run_flow(self, record):
            return InferenceTrace(record.id, (), (), {"global": AnswerRecord("reason", "yes")}, "yes", "flow")

    monkeypatch.setattr("care.runtime.build_pipeline", lambda config: (Pipeline(), None))
    run_inference({"mode": "flow", "input": str(source), "output": str(output), "image_root": str(tmp_path)})
    row = next(read_jsonl(output))
    assert row["question"] == "Q?"
    assert row["answer"] == "yes"
    assert row["final_answer"] == "yes"


def test_canonical_data_outputs_feed_both_trainers():
    meta = (ROOT / "configs" / "data" / "egvqa_sft_meta.json").read_text(encoding="utf-8")
    for dataset in ("vqa_rad", "slake", "omnimedvqa"):
        expected = f"data/processed/{dataset}_all_views.jsonl"
        assert expected in meta
        for scale in ("2b", "8b"):
            dapo = load_config(ROOT / "configs" / "train" / f"egvqa_dapo_{scale}.yaml")
            assert expected in dapo["data"]["paths"]


def test_canonical_inference_inputs_are_created_by_normalization():
    expected = "data/evaluation/vqa_rad.jsonl"
    normalization = load_config(ROOT / "configs" / "data" / "normalize_vqa_rad_test.yaml")
    assert normalization["output"] == expected
    for path in (ROOT / "configs" / "inference").glob("care*.yaml"):
        assert load_config(path)["input"] == expected
    assert load_config(ROOT / "configs" / "evaluation" / "paper_baselines.yaml")["input"] == expected


def test_vendored_checkpoint_loads_are_weights_only():
    vendor_root = ROOT / "third_party"
    load_sites = []
    for path in vendor_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "torch.load(" in text:
            load_sites.append(path)
            assert "weights_only=False" not in text
            for call in text.split("torch.load(")[1:]:
                assert "weights_only=True" in call.split(")", 1)[0]
    assert load_sites


def test_third_party_license_inventory_is_complete():
    license_dir = ROOT / "third_party" / "licenses"
    expected = {
        "COCO-API-BSD-2-Clause.txt",
        "InternVL-MIT.txt",
        "Med-VLLM-NOTICE.txt",
        "Open-R1-Apache-2.0.txt",
        "Segment-Anything-Apache-2.0.txt",
    }
    assert expected <= {path.name for path in license_dir.iterdir()}
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'license-files = ["LICENSE", "third_party/licenses/*.txt", "THIRD_PARTY_NOTICES.md"]' in pyproject
