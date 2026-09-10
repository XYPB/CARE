#!/usr/bin/env python3
"""Validate original-image links and install the released annotation snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath


ANNOTATIONS = Path(__file__).resolve().parents[1] / "annotations"
DATASETS = ("vqa_rad", "slake", "omnimedvqa", "vqamed2019", "entity")


def relative_path(value: str) -> Path:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise ValueError(f"Expected a relative dataset path: {value!r}")
    return Path(*path.parts)


def inspect_annotation(source: Path, entry: dict) -> set[Path]:
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != entry["sha256"]:
        raise ValueError(f"Annotation checksum mismatch: {source}")
    if len(content) != entry["bytes"]:
        raise ValueError(f"Annotation size mismatch: {source}")
    ids: set[str] = set()
    images: set[Path] = set()
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        record_id = str(row["id"])
        if record_id in ids:
            raise ValueError(f"Duplicate record ID {record_id!r}: {source}")
        ids.add(record_id)
        value = row["image"]
        paths = [value] if isinstance(value, str) else value
        if not isinstance(paths, list) or not paths or any(not isinstance(p, str) for p in paths):
            raise ValueError(f"Invalid image references for record {record_id}: {source}")
        images.update(relative_path(p) for p in paths)
    if len(ids) != entry["records"] or len(images) != entry["unique_images"]:
        raise ValueError(f"Annotation record/image count mismatch: {source}")
    return images


def prepare_annotations(
    data_root: Path, datasets: list[str], *, dry_run: bool = False,
    annotation_root: Path = ANNOTATIONS,
) -> list[dict]:
    manifest = json.loads((annotation_root / "manifest.json").read_text(encoding="utf-8"))
    selected = [entry for entry in manifest["files"] if entry["dataset"] in datasets]
    if set(datasets) != {entry["dataset"] for entry in selected}:
        raise ValueError("A selected dataset is missing from the annotation manifest")
    plans = []
    # Check every selected split before writing anything. A wrong image root or
    # an existing local annotation must not leave a partly installed dataset.
    for entry in selected:
        source = annotation_root / relative_path(entry["path"])
        images = inspect_annotation(source, entry)
        image_root = data_root / relative_path(entry["image_root"])
        missing = sorted(str(image_root / path) for path in images if not (image_root / path).is_file())
        if missing:
            examples = "\n".join(f"  {path}" for path in missing[:5])
            raise ValueError(
                f"{entry['dataset']}/{entry['split']}: {len(missing)} missing images.\n"
                f"{examples}\nSee annotations/README.md for the exact directory mapping."
            )
        destination = data_root / relative_path(entry["runtime_path"])
        if destination.exists() or destination.is_symlink():
            if not destination.is_file() or destination.read_bytes() != source.read_bytes():
                raise ValueError(f"Refusing to overwrite existing annotation: {destination}")
            status = "already present"
        else:
            status = "would install" if dry_run else "installed"
        plans.append((source, destination, entry, status))
    result = []
    for source, destination, entry, status in plans:
        if status == "installed":
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation also protects against files appearing after preflight.
            with source.open("rb") as reader, destination.open("xb") as writer:
                shutil.copyfileobj(reader, writer)
        result.append({
            "dataset": entry["dataset"], "split": entry["split"],
            "records": entry["records"], "unique_images": entry["unique_images"],
            "destination": str(destination), "status": status,
            **({"notes": entry["notes"]} if "notes" in entry else {}),
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--dataset", nargs="+", choices=DATASETS, default=list(DATASETS[:4]))
    parser.add_argument("--dry-run", action="store_true", help="Validate images and annotations without writing files")
    args = parser.parse_args()
    try:
        result = prepare_annotations(args.data_root, args.dataset, dry_run=args.dry_run)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
