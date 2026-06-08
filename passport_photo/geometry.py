"""Solve the crop transform that places the head to a preset's spec.

Builds a similarity transform (level the eyes, scale so chin->crown == target head
height, position by the preset's vertical anchor, centre horizontally on the eyes)
mapping source pixels to the exact output canvas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import mm_to_px, px_to_mm


@dataclass
class CropPlan:
    M: np.ndarray              # 2x3 affine, source -> output
    out_w: int
    out_h: int
    dpi: float
    src_corners: np.ndarray    # (4,2) output-rect corners back-projected into source
    metrics: dict = field(default_factory=dict)
    compliance: dict = field(default_factory=dict)


def _apply(M, pt):
    x, y = pt
    return (M[0, 0] * x + M[0, 1] * y + M[0, 2],
            M[1, 0] * x + M[1, 1] * y + M[1, 2])


def solve_crop(face, crown, preset, dpi: float = None, level_eyes: bool = True) -> CropPlan:
    dpi = dpi or preset.default_dpi
    out_w, out_h = preset.px_size(dpi)

    crown = np.asarray(crown, dtype=np.float64)
    chin = face.chin.astype(np.float64)
    eye = face.eye_center.astype(np.float64)

    head_len_src = float(np.linalg.norm(chin - crown))
    head_target_px = mm_to_px(preset.head_height_mm.target, dpi)
    s = head_target_px / max(head_len_src, 1e-6)

    theta = math.radians(-face.roll) if level_eyes else 0.0
    cos, sin = math.cos(theta), math.sin(theta)
    a, b = s * cos, s * sin  # M = [[a,-b,tx],[b,a,ty]]

    if preset.vertical_anchor.mode == "eye_from_bottom":
        eye_from_bottom_px = mm_to_px(preset.vertical_anchor.mm.target, dpi)
        px_out = (out_w / 2.0, out_h - eye_from_bottom_px)
        tx = px_out[0] - (a * eye[0] - b * eye[1])
        ty = px_out[1] - (b * eye[0] + a * eye[1])
    else:  # crown_top_margin
        crown_top_px = mm_to_px(preset.vertical_anchor.mm.target, dpi)
        tx = out_w / 2.0 - (a * eye[0] - b * eye[1])
        ty = crown_top_px - (b * crown[0] + a * crown[1])

    M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float64)

    # back-project output corners into source (for preview overlay)
    Minv = cv2.invertAffineTransform(M.astype(np.float32))
    out_corners = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float64)
    src_corners = np.array([_apply(Minv, c) for c in out_corners])

    # --- measured metrics in the OUTPUT image, for compliance reporting ---
    crown_out = np.array(_apply(M, crown))
    chin_out = np.array(_apply(M, chin))
    eye_out = np.array(_apply(M, eye))
    head_mm = px_to_mm(float(np.linalg.norm(chin_out - crown_out)), dpi)
    crown_top_mm = px_to_mm(float(crown_out[1]), dpi)
    eye_from_bottom_mm = px_to_mm(float(out_h - eye_out[1]), dpi)

    metrics = {
        "dpi": dpi,
        "out_px": [out_w, out_h],
        "out_mm": [round(preset.width_mm, 2), round(preset.height_mm, 2)],
        "head_height_mm": round(head_mm, 2),
        "crown_top_margin_mm": round(crown_top_mm, 2),
        "eye_from_bottom_mm": round(eye_from_bottom_mm, 2),
        "scale_factor": round(s, 4),
        "level_rotation_deg": round(-face.roll if level_eyes else 0.0, 2),
    }
    compliance = {
        "head_height": _band(head_mm, preset.head_height_mm),
        "vertical_anchor": _band(
            crown_top_mm if preset.vertical_anchor.mode == "crown_top_margin"
            else eye_from_bottom_mm,
            preset.vertical_anchor.mm,
        ),
        "needs_upscale": s > 1.0,
    }
    return CropPlan(M.astype(np.float32), out_w, out_h, dpi, src_corners, metrics, compliance)


def _band(value, rng) -> dict:
    return {
        "value_mm": round(value, 2),
        "min": rng.min, "target": rng.target, "max": rng.max,
        "ok": rng.contains(value),
    }
