"""End-to-end smoke test on the provided image (skipped if deps/models absent)."""
from pathlib import Path

import pytest

IMG = Path(__file__).resolve().parent.parent / "images" / "06_05_2026.png"


@pytest.mark.skipif(not IMG.exists(), reason="sample image not present")
def test_full_pipeline():
    pytest.importorskip("insightface")
    pytest.importorskip("rembg")
    import cv2

    from passport_photo.pipeline import analyze, process_preset
    from passport_photo.presets import load_preset

    img = cv2.imread(str(IMG), cv2.IMREAD_COLOR)
    an = analyze(img)
    assert an.face is not None
    assert 0 <= an.crown[1] < img.shape[0]

    preset = load_preset("turkey_passport")
    crop_bgr, plan, qreport, bg = process_preset(an, preset, replace_bg=True)
    # crop is rendered at the preset's default dpi (600)
    assert plan.dpi == preset.default_dpi
    assert (crop_bgr.shape[1], crop_bgr.shape[0]) == preset.px_size(preset.default_dpi)
    # head height should be within the allowed band after cropping
    assert plan.compliance["head_height"]["ok"]
    # the DPI-aware resolution guard must pass (high-res source, no upscaling)
    res = next(c for c in qreport.checks if c.name == "resolution")
    assert res.status == "PASS", res.value
    assert not plan.compliance["needs_upscale"]
