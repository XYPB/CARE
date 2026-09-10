from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .schemas import EvidenceRecord, MaskRecord


def sigmoid(logits: np.ndarray) -> np.ndarray:
    positive = logits >= 0
    result = np.empty_like(logits, dtype=np.float64)
    result[positive] = 1 / (1 + np.exp(-logits[positive]))
    exp = np.exp(logits[~positive])
    result[~positive] = exp / (1 + exp)
    return result


def mask_confidence(logits: np.ndarray, entropy_threshold: float = 0.4) -> float:
    probabilities = sigmoid(np.asarray(logits, dtype=np.float64))
    selected = probabilities > entropy_threshold
    if not np.any(probabilities > 0.5) or not np.any(selected):
        return 0.0
    eps = 1e-6
    entropy = -probabilities * np.log(probabilities + eps) - (1 - probabilities) * np.log(1 - probabilities + eps)
    return round(max(0.0, min(100.0, 100.0 * (1.0 - float(entropy[selected].mean()) / math.log(2)))), 2)


def filter_masks(masks: Iterable[MaskRecord], threshold: float = 70.0) -> list[MaskRecord]:
    return [mask for mask in masks if mask.confidence >= threshold]


def build_evidence_views(image_path: str, masks: Iterable[MaskRecord], threshold: float = 70.0, output_dir: str | None = None) -> dict[str, EvidenceRecord]:
    retained = filter_masks(masks, threshold)
    directory = Path(output_dir or tempfile.mkdtemp(prefix="care-evidence-"))
    directory.mkdir(parents=True, exist_ok=True)
    image = Image.open(image_path).convert("RGB")
    global_path = directory / "global.png"
    Image.new("L", image.size, 255).save(global_path)
    global_view = EvidenceRecord(mode="global", image=image_path, auxiliary_images=(str(global_path),))
    views = {"global": global_view}
    if not retained:
        reason = f"no mask met the {threshold:g}% confidence threshold"
        views["mask"] = EvidenceRecord(mode="global", image=image_path, auxiliary_images=(str(global_path),), fallback=reason)
        views["zoom"] = EvidenceRecord(mode="global", image=image_path, auxiliary_images=(str(global_path),), fallback=reason)
        return views
    mask_paths: list[str] = []
    zoom_paths: list[str] = []
    for index, record in enumerate(retained):
        mask = Image.open(record.path).convert("L").resize(image.size, Image.Resampling.NEAREST)
        mask_array = np.asarray(mask) > 127
        mask_path = directory / f"mask-{index}.png"
        Image.fromarray((mask_array * 255).astype(np.uint8)).save(mask_path)
        mask_paths.append(str(mask_path))
        ys, xs = np.where(mask_array)
        if len(xs):
            padding_x = max(2, int((xs.max() - xs.min() + 1) * 0.1))
            padding_y = max(2, int((ys.max() - ys.min() + 1) * 0.1))
            box = (max(0, xs.min() - padding_x), max(0, ys.min() - padding_y), min(image.width, xs.max() + padding_x + 1), min(image.height, ys.max() + padding_y + 1))
            zoom = image.crop(box)
        else:
            zoom = image.copy()
        zoom_path = directory / f"zoom-{index}.png"
        zoom.save(zoom_path)
        zoom_paths.append(str(zoom_path))
    entities = tuple(record.entity for record in retained)
    confidences = tuple(record.confidence for record in retained)
    views["mask"] = EvidenceRecord("mask", image_path, tuple(mask_paths), entities, confidences)
    views["zoom"] = EvidenceRecord("zoom", image_path, tuple(zoom_paths), entities, confidences)
    return views

