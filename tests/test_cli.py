import json

from care.cli import main


def test_data_dry_run(tmp_path, capsys):
    source = tmp_path / "data.jsonl"
    source.write_text(json.dumps({"id": "1", "image": "x.png", "question": "Q?"}) + "\n")
    config = tmp_path / "config.yaml"
    config.write_text(f"operation: validate_vqa\ninput: {source}\n", encoding="utf-8")
    assert main(["data", "prepare", "--config", str(config), "--dry-run"]) == 0
    assert '"records": 1' in capsys.readouterr().out


def test_train_dry_run(tmp_path, capsys):
    config = tmp_path / "config.yaml"
    config.write_text("""stage: entity_dapo
model: {name_or_path: OpenGVLab/InternVL3-2B-Instruct}
data: {path: train.jsonl, image_root: data/}
training: {per_device_batch_size: 8, gradient_accumulation_steps: 2, global_batch_size: 64}
runtime: {gpus: 4}
""", encoding="utf-8")
    assert main(["train", "--config", str(config), "--dry-run"]) == 0
    assert "--use_dapo" in capsys.readouterr().out

