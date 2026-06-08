"""Foreground matting (rembg), crown (top-of-head) estimation, background ops.

The crown of the head (top of the hair) is NOT a facial landmark, so we recover it
from the segmentation alpha matte: the topmost foreground pixel within the head's
horizontal band.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import cv2
import numpy as np


@lru_cache(maxsize=2)
def _get_session(model: str = "isnet-general-use"):
    from rembg import new_session

    from .gpu import onnx_providers
    return new_session(model, providers=onnx_providers())


def get_matte(image_bgr: np.ndarray, model: str = "isnet-general-use") -> np.ndarray:
    """Return a float32 alpha matte in [0,1], same HxW as the image."""
    from rembg import remove

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mask = remove(rgb, session=_get_session(model), only_mask=True,
                  post_process_mask=True)
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    return (mask.astype(np.float32) / 255.0)


def estimate_crown(matte: np.ndarray, face, thresh: float = 0.5):
    """Topmost foreground point within the head's horizontal band -> (x, y) float.

    Restricts the search to a band around the face so raised shoulders/hands or
    stray foreground do not get mistaken for the crown.
    """
    h, w = matte.shape
    x1, _, x2, _ = face.bbox
    fw = x2 - x1
    cx = float(face.eye_center[0])
    half = max(fw, 1.0) * 0.9  # hair can be a bit wider than the face box
    lo = int(max(0, cx - half))
    hi = int(min(w, cx + half))

    band = (matte[:, lo:hi] >= thresh)
    smooth = cv2.GaussianBlur(band.astype(np.float32), (0, 0), sigmaX=2.0) >= 0.5
    rows = np.where(smooth.any(axis=1))[0]
    if len(rows) == 0:
        # fallback: extrapolate above the bbox top by 25% of face height
        fh = face.bbox[3] - face.bbox[1]
        return (cx, float(face.bbox[1] - 0.25 * fh))
    top_y = int(rows.min())
    cols = np.where(smooth[top_y])[0]
    crown_x = float(lo + np.median(cols))
    return (crown_x, float(top_y))


def assess_background(image_bgr: np.ndarray, matte: np.ndarray, bg_thresh: float = 0.1):
    """Measure the real background: mean colour and CIELAB-L* uniformity (std).

    Returns dict: mean_rgb, l_std (uniformity; lower=better), n_pixels.
    """
    bg = matte < bg_thresh
    # ignore a thin border to avoid vignetting artifacts dominating
    if bg.sum() < 100:
        return {"mean_rgb": (None, None, None), "l_std": float("nan"), "n_pixels": int(bg.sum())}
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L = lab[..., 0].astype(np.float32)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mean_rgb = tuple(float(rgb[..., c][bg].mean()) for c in range(3))
    l_std = float(L[bg].std())
    return {"mean_rgb": mean_rgb, "l_std": l_std, "n_pixels": int(bg.sum())}


def replace_background(image_bgr: np.ndarray, matte: np.ndarray, target_rgb) -> np.ndarray:
    """Composite the subject onto a flat target colour, feathering the matte edge."""
    a = np.clip(matte, 0.0, 1.0)
    # light edge feather for clean hair transition
    a = cv2.GaussianBlur(a, (0, 0), sigmaX=1.0)
    a3 = a[..., None]
    target_bgr = np.array(target_rgb[::-1], dtype=np.float32).reshape(1, 1, 3)
    out = image_bgr.astype(np.float32) * a3 + target_bgr * (1.0 - a3)
    return np.clip(out, 0, 255).astype(np.uint8)
