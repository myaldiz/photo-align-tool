"""Algorithmic photo-quality assessment (no ML): sharpness, exposure, lighting,
shadows, head pose, eye openness, mouth, background uniformity/colour, red-eye, glare.

Every check yields PASS / WARN / FAIL with the measured value and concrete advice so
the user knows exactly what to fix before approving the crop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from .config import QUALITY, mm_to_px


@dataclass
class Check:
    name: str
    status: str          # PASS | WARN | FAIL
    value: str           # human-readable measured value
    advice: str = ""


@dataclass
class QualityReport:
    checks: List[Check] = field(default_factory=list)

    def add(self, *a, **k):
        self.checks.append(Check(*a, **k))

    @property
    def verdict(self) -> str:
        if any(c.status == "FAIL" for c in self.checks):
            return "FAIL"
        if any(c.status == "WARN" for c in self.checks):
            return "WARN"
        return "PASS"

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "checks": [c.__dict__ for c in self.checks],
        }


def _clamp_box(bbox, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def assess(image_bgr, face, crown, matte, preset, dpi=None) -> QualityReport:
    r = QualityReport()
    dpi = dpi or preset.default_dpi
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = _clamp_box(face.bbox, image_bgr.shape)
    face_img = image_bgr[y1:y2, x1:x2]
    if face_img.size == 0:
        face_img = image_bgr
    face_gray = _gray(face_img)

    # 1. Source resolution / no-upscale guard (DPI-aware). The source chin->crown
    # distance must cover the target output head height in px at this dpi, with a
    # small safety margin. FAIL => the crop would upscale (too low-res for this dpi).
    head_px = float(face.chin[1] - crown[1])
    target_head_px = mm_to_px(preset.head_height_mm.target, dpi)
    min_head = target_head_px * QUALITY["upscale_margin"]
    r.add(
        "resolution",
        "PASS" if head_px >= min_head else "FAIL",
        f"head = {head_px:.0f}px src vs {target_head_px:.0f}px target @ {dpi:g}dpi",
        "" if head_px >= min_head else
        f"Source head is only {head_px:.0f}px; need >={min_head:.0f}px to print "
        f"{preset.head_height_mm.target:.0f}mm at {dpi:g}dpi without upscaling. "
        "Use a higher-resolution photo or a lower --dpi.",
    )

    # 2. Sharpness (variance of Laplacian on the face region).
    sharp = float(cv2.Laplacian(face_gray, cv2.CV_64F).var())
    st = ("FAIL" if sharp < QUALITY["sharpness_fail_below"]
          else "WARN" if sharp < QUALITY["sharpness_warn_below"] else "PASS")
    r.add("sharpness", st, f"laplacian var = {sharp:.0f}",
          "" if st == "PASS" else "Photo looks soft/blurry; refocus or use a sharper source.")

    # 3. Exposure (mean luminance of the face).
    bright = float(face_gray.mean())
    if bright < QUALITY["brightness_fail_low"] or bright > QUALITY["brightness_fail_high"]:
        bs = "FAIL"
    elif bright < QUALITY["brightness_warn_low"] or bright > QUALITY["brightness_warn_high"]:
        bs = "WARN"
    else:
        bs = "PASS"
    r.add("exposure", bs, f"face mean luma = {bright:.0f}/255",
          "" if bs == "PASS" else
          ("Face is underexposed; add light." if bright < 120 else
           "Face is overexposed; reduce light/exposure."))

    # 4. Lighting balance (left vs right half of the face).
    mid = face_gray.shape[1] // 2
    lmean = float(face_gray[:, :mid].mean()) + 1e-6
    rmean = float(face_gray[:, mid:].mean()) + 1e-6
    imbalance = abs(lmean - rmean) / max(lmean, rmean)
    if imbalance > QUALITY["lighting_balance_fail"]:
        ls = "FAIL"
    elif imbalance > QUALITY["lighting_balance_warn"]:
        ls = "WARN"
    else:
        ls = "PASS"
    r.add("lighting_balance", ls, f"L/R diff = {imbalance*100:.0f}%",
          "" if ls == "PASS" else "Uneven side lighting; light both sides of the face evenly.")

    # 5. Shadows (3x3 illumination std across the face).
    gh, gw = face_gray.shape
    cells = [face_gray[i*gh//3:(i+1)*gh//3, j*gw//3:(j+1)*gw//3].mean()
             for i in range(3) for j in range(3)]
    shadow_std = float(np.std(cells))
    if shadow_std > QUALITY["shadow_fail_std"]:
        ss = "FAIL"
    elif shadow_std > QUALITY["shadow_warn_std"]:
        ss = "WARN"
    else:
        ss = "PASS"
    r.add("shadows", ss, f"illumination std = {shadow_std:.0f}",
          "" if ss == "PASS" else "Uneven illumination/shadows on the face; use diffuse, frontal light.")

    # 6. Head pose.
    roll = abs(face.roll)
    rs = ("FAIL" if roll > QUALITY["roll_fail_deg"]
          else "WARN" if roll > QUALITY["roll_warn_deg"] else "PASS")
    r.add("head_roll", rs, f"roll = {face.roll:+.1f} deg",
          "" if rs == "PASS" else "Head is tilted; keep it upright (eyes level).")
    yp = max(abs(face.yaw), abs(face.pitch))
    yps = ("FAIL" if yp > QUALITY["yawpitch_fail_deg"]
           else "WARN" if yp > QUALITY["yawpitch_warn_deg"] else "PASS")
    r.add("head_direction", yps, f"yaw = {face.yaw:+.1f}, pitch = {face.pitch:+.1f} deg",
          "" if yps == "PASS" else "Face not straight to camera; look directly at the lens.")

    # 7. Eyes open.
    ear = face.ear
    es = ("FAIL" if ear < QUALITY["ear_fail_below"]
          else "WARN" if ear < QUALITY["ear_warn_below"] else "PASS")
    r.add("eyes_open", es, f"EAR = {ear:.2f}",
          "" if es == "PASS" else "Eyes look partly closed; keep them open and visible.")

    # 8. Mouth closed (neutral expression). Inner-lip gap ~0 when closed.
    mor = face.mouth_open_ratio
    ms = "WARN" if mor > 0.12 else "PASS"
    r.add("mouth_closed", ms, f"open ratio = {mor:.2f}",
          "" if ms == "PASS" else "Mouth appears open/smiling; keep a neutral expression, mouth closed.")

    # 9. Background uniformity.
    bg = assess_bg_stats(image_bgr, matte)
    l_std = bg["l_std"]
    tol = preset.background.uniformity_max_std
    if np.isnan(l_std):
        us = "WARN"
    elif l_std <= tol:
        us = "PASS"
    elif l_std <= tol * 1.8:
        us = "WARN"
    else:
        us = "FAIL"
    r.add("background_uniformity", us,
          f"CIELAB L* std = {l_std:.1f} (tol {tol:.1f})",
          "" if us == "PASS" else
          "Background is uneven (shadow/gradient). Use --replace-bg or a flat, evenly-lit backdrop.")

    # 10. Background colour vs the document's required colour.
    cs, cmsg = _bg_color_check(bg["mean_rgb"], preset.background.type)
    r.add("background_color", cs,
          f"mean RGB = {_fmt_rgb(bg['mean_rgb'])} (need {preset.background.type})", cmsg)

    # 11. Red-eye (info/warn).
    res = _redeye(image_bgr, face)
    r.add("red_eye", "WARN" if res else "PASS",
          "detected" if res else "none", "Red-eye detected; disable flash/red-eye." if res else "")

    # 12. Glasses glare (info/warn).
    glare = _glare(image_bgr, face)
    r.add("eye_glare", "WARN" if glare else "PASS",
          "bright spots in eye area" if glare else "none",
          "Possible glare/reflection over the eyes (often glasses). Remove glasses if required." if glare else "")

    return r


def assess_bg_stats(image_bgr, matte, bg_thresh: float = 0.1):
    from .segment import assess_background
    return assess_background(image_bgr, matte, bg_thresh)


def _fmt_rgb(rgb):
    if rgb is None or rgb[0] is None:
        return "n/a"
    return f"({rgb[0]:.0f},{rgb[1]:.0f},{rgb[2]:.0f})"


def _bg_color_check(mean_rgb, bg_type):
    if mean_rgb is None or mean_rgb[0] is None:
        return "WARN", "Could not sample background."
    r, g, b = mean_rgb
    L = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = max(r, g, b) - min(r, g, b)
    if bg_type in ("white", "off_white"):
        if L >= 235 and chroma <= 12:
            return "PASS", ""
        if L >= 215:
            return "WARN", "Background is light but not bright/clean white; consider --replace-bg."
        return "FAIL", "Background is not white enough; use --replace-bg or a white backdrop."
    if bg_type == "light_gray":
        if 175 <= L <= 225 and chroma <= 18:
            return "PASS", ""
        if L > 235:
            return "FAIL", "Background looks white; Schengen needs LIGHT GRAY. Use --replace-bg."
        return "WARN", "Background tone off for light-gray requirement; consider --replace-bg."
    return "PASS", ""


def _eye_boxes(face):
    boxes = []
    for idx in ([36, 37, 38, 39, 40, 41], [42, 43, 44, 45, 46, 47]):
        pts = face.landmarks68[idx]
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad = 0.4 * (x2 - x1)
        boxes.append((x1 - pad, y1 - pad, x2 + pad, y2 + pad))
    return boxes


def _redeye(image_bgr, face) -> bool:
    """Flash red-eye = a cluster of vivid red pixels in the pupil (R >> G,B and bright).

    Uses an RGB-dominance test (not just red hue) so brown irises and reddish skin do
    not trigger it.
    """
    H, W = image_bgr.shape[:2]
    b, g, r = image_bgr[..., 0].astype(np.int32), image_bgr[..., 1].astype(np.int32), image_bgr[..., 2].astype(np.int32)
    for (x1, y1, x2, y2) in _eye_boxes(face):
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        rr, gg, bb = r[y1:y2, x1:x2], g[y1:y2, x1:x2], b[y1:y2, x1:x2]
        redeye = (rr > 110) & (rr > 1.8 * gg + 25) & (rr > 1.8 * bb + 25)
        if redeye.mean() > 0.03:
            return True
    return False


def _glare(image_bgr, face) -> bool:
    gray = _gray(image_bgr)
    H, W = gray.shape
    for (x1, y1, x2, y2) in _eye_boxes(face):
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(W, x2)), int(min(H, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = gray[y1:y2, x1:x2]
        if (roi > 245).mean() > 0.04:
            return True
    return False
