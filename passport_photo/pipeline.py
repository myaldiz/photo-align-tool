"""Shared analysis pipeline used by all CLI commands."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import crop as cropmod
from . import geometry, quality, segment
from .detect import detect_primary_face


@dataclass
class Analysis:
    image_bgr: np.ndarray
    face: object
    matte: np.ndarray
    crown: tuple


def analyze(image_bgr) -> Analysis:
    """Detect face, matte the foreground, estimate the crown. Done once per image."""
    face = detect_primary_face(image_bgr)
    matte = segment.get_matte(image_bgr)
    crown = segment.estimate_crown(matte, face)
    return Analysis(image_bgr, face, matte, crown)


def process_preset(an: Analysis, preset, dpi=None, replace_bg=False):
    """Return (crop_bgr, plan, quality_report, bg_stats) for one preset."""
    if replace_bg:
        working = segment.replace_background(an.image_bgr, an.matte, preset.background.replace_rgb)
        border = preset.background.replace_rgb
    else:
        working = an.image_bgr
        border = (255, 255, 255)

    plan = geometry.solve_crop(an.face, an.crown, preset, dpi=dpi)
    qreport = quality.assess(working, an.face, an.crown, an.matte, preset, dpi=plan.dpi)
    bg_stats = quality.assess_bg_stats(working, an.matte)
    crop_bgr = cropmod.render_crop(working, plan, border_rgb=border)
    return crop_bgr, plan, qreport, bg_stats
