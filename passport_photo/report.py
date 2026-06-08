"""Annotated preview rendering and human/JSON reporting."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

_STATUS_TAG = {"PASS": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}


def draw_preview(image_bgr, face, crown, plan, max_w: int = 1100) -> np.ndarray:
    vis = image_bgr.copy()
    # landmarks
    for (x, y) in face.landmarks68.astype(int):
        cv2.circle(vis, (x, y), 3, (0, 200, 255), -1)
    # crop rectangle (back-projected corners)
    poly = plan.src_corners.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(vis, [poly], True, (0, 220, 0), 4)
    # key points
    cx, cy = int(crown[0]), int(crown[1])
    chn = face.chin.astype(int)
    eye = face.eye_center.astype(int)
    cv2.circle(vis, (cx, cy), 9, (0, 0, 255), -1)          # crown red
    cv2.circle(vis, (int(chn[0]), int(chn[1])), 9, (255, 0, 0), -1)  # chin blue
    cv2.circle(vis, (int(eye[0]), int(eye[1])), 9, (255, 0, 255), -1)  # eyes magenta
    cv2.line(vis, (cx, cy), (int(chn[0]), int(chn[1])), (0, 0, 255), 2)  # head height

    h, w = vis.shape[:2]
    if w > max_w:
        scale = max_w / w
        vis = cv2.resize(vis, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    return vis


def format_report(preset, quality_report, plan) -> str:
    lines = []
    lines.append(f"Document : {preset.document}")
    lines.append(f"Preset   : {preset.name}   "
                 f"{preset.width_mm:g}x{preset.height_mm:g} mm @ {plan.dpi:g} dpi "
                 f"= {plan.out_w}x{plan.out_h}px")
    lines.append("")
    lines.append("Quality checks (algorithmic):")
    for c in quality_report.checks:
        tag = _STATUS_TAG.get(c.status, c.status)
        lines.append(f"  {tag} {c.name:<22} {c.value}")
        if c.advice:
            lines.append(f"         -> {c.advice}")
    lines.append("")
    lines.append(f"Overall quality verdict: {quality_report.verdict}")
    lines.append("")
    lines.append("Crop geometry vs spec:")
    hh = plan.compliance["head_height"]
    va = plan.compliance["vertical_anchor"]
    anchor_name = preset.vertical_anchor.mode
    lines.append(f"  {_ok(hh['ok'])} head height   {hh['value_mm']:.1f} mm "
                 f"(allowed {hh['min']:g}-{hh['max']:g}, target {hh['target']:g})")
    lines.append(f"  {_ok(va['ok'])} {anchor_name:<13} {va['value_mm']:.1f} mm "
                 f"(allowed {va['min']:g}-{va['max']:g}, target {va['target']:g})")
    if plan.compliance.get("needs_upscale"):
        lines.append("  [WARN] crop requires upscaling the source (lower print sharpness).")
    return "\n".join(lines)


def _ok(b):
    return "[ OK ]" if b else "[FAIL]"


def write_json(path, preset, quality_report, plan, bg_stats=None, extra=None):
    data = {
        "preset": preset.name,
        "document": preset.document,
        "quality": quality_report.to_dict(),
        "geometry": {"metrics": plan.metrics, "compliance": plan.compliance},
    }
    if bg_stats is not None:
        data["background"] = bg_stats
    if extra:
        data.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return str(path)
