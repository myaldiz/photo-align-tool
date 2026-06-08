"""Render the crop and export print/digital files with exact physical size.

Embeds DPI (JPEG density / PNG pHYs) so print software reproduces the true mm size,
and an sRGB ICC profile for colour-correct printing.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import JPEG_QUALITY, UNSHARP


@lru_cache(maxsize=1)
def _srgb_icc() -> bytes:
    from PIL import ImageCms
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def render_crop(image_bgr: np.ndarray, plan, border_rgb=(255, 255, 255)) -> np.ndarray:
    """Warp the source into the exact output canvas, anti-aliased.

    The crop usually downscales the source several-fold. ``warpAffine`` cannot do
    area-averaging, so on large downscales ``INTER_LANCZOS4`` aliases badly (grainy,
    near nearest-neighbour). We therefore pre-shrink the source with ``INTER_AREA``
    (proper anti-aliasing) by the transform's scale factor, then warp the smaller
    image at ~1:1 (rotation + translation only).
    """
    border_bgr = tuple(int(c) for c in border_rgb[::-1])
    M = plan.M.astype(np.float64).copy()
    s = math.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2)  # output px per source px

    src = image_bgr
    if s < 0.95:  # downscaling -> anti-alias with area-averaging first
        f = s
        src = cv2.resize(image_bgr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        # source coords scale by f, so divide the linear part by f (translation unchanged)
        M[:, :2] = M[:, :2] / f

    out = cv2.warpAffine(
        src, M.astype(np.float32), (plan.out_w, plan.out_h),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=border_bgr,
    )
    if s < 0.95:  # only when we downscaled; restore micro-contrast lost in shrinking
        out = _unsharp(out)
    return out


def _unsharp(img_bgr: np.ndarray) -> np.ndarray:
    """Subtle unsharp mask: out = img + amount * (img - blur), thresholded.

    Tuned to restore crispness after downsampling without producing visible halos
    (passport photos must look natural). Controlled by config.UNSHARP.
    """
    if not UNSHARP.get("enabled") or UNSHARP.get("amount", 0) <= 0:
        return img_bgr
    amount = float(UNSHARP["amount"])
    radius = float(UNSHARP["radius"])
    thresh = float(UNSHARP["threshold"])

    src = img_bgr.astype(np.float32)
    blur = cv2.GaussianBlur(src, (0, 0), sigmaX=radius, sigmaY=radius)
    detail = src - blur
    if thresh > 0:  # leave smooth low-contrast areas (skin/background) untouched
        mask = np.abs(detail) >= thresh
        detail = detail * mask
    out = src + amount * detail
    return np.clip(out, 0, 255).astype(np.uint8)


def _to_pil(crop_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))


def save_print_files(crop_bgr, out_dir, basename, dpi) -> dict:
    """Write full-resolution JPEG (q92) + PNG with embedded DPI and sRGB ICC."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img = _to_pil(crop_bgr)
    icc = _srgb_icc()
    paths = {}

    jpg = out_dir / f"{basename}.jpg"
    img.save(jpg, "JPEG", quality=JPEG_QUALITY, dpi=(dpi, dpi),
             icc_profile=icc, subsampling=0)
    paths["jpeg"] = str(jpg)

    png = out_dir / f"{basename}.png"
    img.save(png, "PNG", dpi=(dpi, dpi), icc_profile=icc)
    paths["png"] = str(png)
    return paths


def save_digital_variant(crop_bgr, out_dir, basename, digital, dpi) -> dict:
    """Downscale to the portal's pixel cap and shrink JPEG quality to fit max_bytes."""
    out_dir = Path(out_dir)
    img = _to_pil(crop_bgr)
    w, h = img.size
    long_edge = max(w, h)
    if long_edge > digital.long_edge_px:
        scale = digital.long_edge_px / long_edge
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))),
                         Image.LANCZOS)

    icc = _srgb_icc()
    path = Path(out_dir) / f"{basename}_digital.jpg"
    q = JPEG_QUALITY
    while q >= 40:
        img.save(path, "JPEG", quality=q, dpi=(dpi, dpi), icc_profile=icc,
                 optimize=True, subsampling=0)
        if path.stat().st_size <= digital.max_bytes:
            break
        q -= 4
    return {"digital": str(path), "bytes": path.stat().st_size, "quality": q,
            "px": list(img.size)}
