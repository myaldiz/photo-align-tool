"""Colour-managed image loading: read any image to an **sRGB** BGR array.

Phone/camera exports are frequently *wider than sRGB* -- Adobe RGB (1998),
Display-P3, or genuine HDR (PQ / SMPTE ST 2084). OpenCV's ``imread`` ignores the
embedded ICC profile and returns the raw code values, so feeding them to the
pipeline (which assumes sRGB and tags its outputs sRGB) shifts every colour:
Adobe RGB renders desaturated, P3/HDR render wrong. We therefore load with Pillow,
colour-manage the embedded profile -> sRGB (perceptual, which also tone-maps HDR
sources sensibly), and hand the rest of the pipeline the BGR ``uint8`` array
OpenCV expects.

Centralising the read here keeps the device-agnostic rule intact and means every
entry point (``cli.py``, ``make_collage.py``) gets identical colour handling.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms


@lru_cache(maxsize=1)
def _srgb_profile() -> ImageCms.ImageCmsProfile:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def to_srgb_rgb(img: Image.Image) -> Image.Image:
    """Return ``img`` as an sRGB RGB image, colour-managing any embedded profile.

    Intent is PERCEPTUAL, which adapts to the source profile: a genuine HDR profile
    that ships a perceptual A2B table (Apple's PQ "adaptive gain curve") gets a true
    perceptual tone-map, while a matrix/TRC profile (Adobe RGB, Display-P3-SDR, sRGB)
    falls back to relative-colorimetric. We pair it with BLACKPOINTCOMPENSATION so the
    matrix-profile case keeps shadow detail and softens out-of-gamut clipping instead
    of hard-clipping saturated reds/greens at the sRGB boundary.

    No embedded profile -> the pixels are assumed already sRGB and passed through.
    A broken/unparseable profile falls back to a plain RGB conversion rather than
    failing the load.
    """
    icc = img.info.get("icc_profile")
    if not icc:
        return img.convert("RGB")
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        return ImageCms.profileToProfile(
            img.convert("RGB"), src, _srgb_profile(),
            renderingIntent=ImageCms.Intent.PERCEPTUAL, outputMode="RGB",
            flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
        )
    except (ImageCms.PyCMSError, OSError):
        return img.convert("RGB")


def read_image_bgr(path) -> np.ndarray:
    """Read ``path`` into an sRGB ``uint8`` BGR array for the OpenCV pipeline.

    Raises ``FileNotFoundError`` / ``OSError`` (via Pillow) if the file cannot be
    read, so callers can surface a clear error.
    """
    img = Image.open(Path(path))
    img.load()
    rgb = np.asarray(to_srgb_rgb(img))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
