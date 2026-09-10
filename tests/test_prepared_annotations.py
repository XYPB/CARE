import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from care.data import _legacy_vqa


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


setup = load_script("prepare_annotations")


def fixture_annotations(tmp_path):
    annotations = tmp_path / "annotations"
    data = tmp_path / "data"
    (annotations / "omnimedvqa").mkdir(parents=True)
    entries = []
    for split in ("train", "test"):
        row = {"id": 1, "image": f"Images/{split}/same.png", "conversations": [
            {"from": "human", "value": "How many?"}, {"from": "gpt", "value": 2},
        ], "accu_reward_method": "closed_answer"}
        content = (json.dumps(row) + "\n").encode()
        (annotations / "omnimedvqa" / f"{split}.jsonl").write_bytes(content)
        entries.append({
            "dataset": "omnimedvqa", "split": split,
            "path": f"omnimedvqa/{split}.jsonl",
            "runtime_path": f"OmniMedVQA/QA_information/{split}.jsonl",
            "image_root": "OmniMedVQA", "records": 1, "unique_images": 1,
            "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
        })
        image = data / "OmniMedVQA" / row["image"]
        image.parent.mkdir(parents=True)
        image.write_bytes(b"image-existence fixture")
    (annotations / "manifest.json").write_text(json.dumps({"files": entries}))
    return annotations, data, entries


def test_setup_uses_exact_image_subdirectories_and_preflights_all_splits(tmp_path):
    annotations, data, entries = fixture_annotations(tmp_path)
    # The train image has the same basename; it must not stand in for the test image.
    (data / "OmniMedVQA/Images/test/same.png").unlink()
    with pytest.raises(ValueError, match="1 missing images"):
        setup.prepare_annotations(data, ["omnimedvqa"], annotation_root=annotations)
    assert not any((data / entry["runtime_path"]).exists() for entry in entries)


def test_setup_preserves_bytes_is_idempotent_and_supports_dry_run(tmp_path):
    annotations, data, entries = fixture_annotations(tmp_path)
    preview = setup.prepare_annotations(data, ["omnimedvqa"], dry_run=True, annotation_root=annotations)
    assert all(row["status"] == "would install" for row in preview)
    assert not any((data / entry["runtime_path"]).exists() for entry in entries)
    setup.prepare_annotations(data, ["omnimedvqa"], annotation_root=annotations)
    for entry in entries:
        assert (data / entry["runtime_path"]).read_bytes() == (annotations / entry["path"]).read_bytes()
    repeated = setup.prepare_annotations(data, ["omnimedvqa"], annotation_root=annotations)
    assert all(row["status"] == "already present" for row in repeated)


def test_setup_does_not_overwrite_or_partially_install_on_conflict(tmp_path):
    annotations, data, entries = fixture_annotations(tmp_path)
    conflict = data / entries[1]["runtime_path"]
    conflict.parent.mkdir(parents=True)
    conflict.write_text("existing local work\n")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        setup.prepare_annotations(data, ["omnimedvqa"], annotation_root=annotations)
    assert conflict.read_text() == "existing local work\n"
    assert not (data / entries[0]["runtime_path"]).exists()


def test_setup_rejects_modified_annotation_before_installing(tmp_path):
    annotations, data, entries = fixture_annotations(tmp_path)
    source = annotations / entries[1]["path"]
    source.write_bytes(source.read_bytes().replace(b"How many?", b"Changed Q"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        setup.prepare_annotations(data, ["omnimedvqa"], annotation_root=annotations)
    assert not any((data / entry["runtime_path"]).exists() for entry in entries)


@pytest.mark.parametrize("value", ["../scan.png", "/scan.png", "C:\\scan.png"])
def test_setup_rejects_nonportable_image_paths(value):
    with pytest.raises(ValueError, match="relative dataset path"):
        setup.relative_path(value)


@pytest.mark.parametrize("entry", json.loads((ROOT / "annotations/manifest.json").read_text())["files"],
                         ids=lambda entry: f"{entry['dataset']}-{entry['split']}")
def test_released_annotations_match_manifest_and_existing_vqa_reader(entry):
    source = ROOT / "annotations" / entry["path"]
    setup.inspect_annotation(source, entry)
    # Exercise the actual CARE consumer, including numeric VQA-RAD answers and
    # legacy conversation rows, without needing dataset images or model weights.
    for line in source.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            record = _legacy_vqa(row)
            assert record.id == str(row["id"])
            assert record.answer == str(row["conversations"][1]["value"])


def test_release_scanner_includes_jsonl(tmp_path, monkeypatch, capsys):
    scanner = load_script("check_release")
    monkeypatch.setattr(scanner, "ROOT", tmp_path)
    # Construct a synthetic key at runtime so the test source contains no key literal.
    (tmp_path / "annotation.jsonl").write_text(json.dumps({"key": "sk-" + "a" * 20}) + "\n")
    assert scanner.main() == 1
    assert "OpenAI key literal: annotation.jsonl" in capsys.readouterr().out
