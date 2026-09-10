import numpy as np
from PIL import Image

from care.evidence import build_evidence_views, filter_masks, mask_confidence
from care.schemas import MaskRecord


def test_confidence_bounds_and_empty_prediction():
    assert mask_confidence(np.full((4, 4), -20.0)) == 0.0
    confidence = mask_confidence(np.full((4, 4), 20.0))
    assert 99 <= confidence <= 100


def test_threshold_and_three_views(tmp_path):
    image = tmp_path / "image.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (20, 20), "white").save(image)
    mask_array = np.zeros((20, 20), dtype=np.uint8)
    mask_array[5:10, 8:12] = 255
    Image.fromarray(mask_array).save(mask)
    records = [MaskRecord("lung", str(mask), 71), MaskRecord("heart", str(mask), 69)]
    assert [item.entity for item in filter_masks(records, 70)] == ["lung"]
    views = build_evidence_views(str(image), records, 70, str(tmp_path / "views"))
    assert set(views) == {"global", "mask", "zoom"}
    assert len(views["global"].auxiliary_images) == 1
    assert len(views["mask"].auxiliary_images) == 1
    assert len(views["zoom"].auxiliary_images) == 1
    assert views["mask"].confidences == (71,)
    assert np.asarray(Image.open(views["global"].auxiliary_images[0])).min() == 255


def test_low_confidence_fallback_is_explicit(tmp_path):
    image = tmp_path / "image.png"
    Image.new("RGB", (8, 8), "white").save(image)
    views = build_evidence_views(str(image), [], 70)
    assert views["mask"].fallback
    assert views["zoom"].fallback
    assert views["mask"].mode == views["zoom"].mode == "global"
    assert views["mask"].auxiliary_images == views["global"].auxiliary_images

