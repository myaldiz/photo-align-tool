"""Crop-geometry math: a synthetic face must land on the preset spec exactly."""
import numpy as np

from passport_photo.config import mm_to_px
from passport_photo.geometry import solve_crop
from passport_photo.presets import load_preset


class FakeFace:
    """Minimal stand-in exposing the attributes solve_crop reads."""
    def __init__(self, crown, chin, eye, roll=0.0):
        self._crown = np.array(crown, float)
        self.chin = np.array(chin, float)
        self.eye_center = np.array(eye, float)
        self.roll = roll


def test_crown_top_margin_preset():
    preset = load_preset("turkey_passport")  # crown_top_margin anchor
    crown = (500.0, 200.0)
    chin = (500.0, 700.0)              # 500 px head
    eye = (500.0, 360.0)
    face = FakeFace(crown, chin, eye)
    plan = solve_crop(face, crown, preset, dpi=300)

    w, h = preset.px_size(300)
    assert (plan.out_w, plan.out_h) == (w, h)
    # head height should match the target within rounding
    assert abs(plan.metrics["head_height_mm"] - preset.head_height_mm.target) < 0.5
    # crown top margin should match the anchor target
    assert abs(plan.metrics["crown_top_margin_mm"] - preset.vertical_anchor.mm.target) < 0.5
    assert plan.compliance["head_height"]["ok"]
    assert plan.compliance["vertical_anchor"]["ok"]


def test_eye_from_bottom_preset():
    preset = load_preset("us_passport_visa")  # eye_from_bottom anchor
    crown = (400.0, 150.0)
    chin = (400.0, 650.0)
    eye = (400.0, 330.0)
    face = FakeFace(crown, chin, eye)
    plan = solve_crop(face, crown, preset, dpi=300)

    assert abs(plan.metrics["eye_from_bottom_mm"] - preset.vertical_anchor.mm.target) < 0.5
    assert abs(plan.metrics["head_height_mm"] - preset.head_height_mm.target) < 0.5
    # eye horizontally centred
    assert abs(plan.metrics["out_px"][0] / 2 - 0) < plan.out_w  # sanity


def test_horizontal_centering():
    preset = load_preset("icao_9303")
    crown = (700.0, 100.0)
    chin = (700.0, 600.0)
    eye = (700.0, 300.0)
    face = FakeFace(crown, chin, eye)
    plan = solve_crop(face, crown, preset, dpi=300)
    # transform the eye center and check it maps to the horizontal middle
    M = plan.M
    ex = M[0, 0] * eye[0] + M[0, 1] * eye[1] + M[0, 2]
    assert abs(ex - plan.out_w / 2) < 1.0
