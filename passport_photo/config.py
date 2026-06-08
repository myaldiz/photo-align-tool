"""Project paths and global default thresholds."""
from __future__ import annotations

from pathlib import Path

# --- paths -------------------------------------------------------------------
PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parent
PRESETS_DIR = REPO_DIR / "presets"
OUTPUT_DIR = REPO_DIR / "output"

MM_PER_INCH = 25.4


def mm_to_px(mm: float, dpi: float) -> float:
    """Convert millimetres to pixels at a given DPI (float, round at the edges)."""
    return mm / MM_PER_INCH * dpi


def px_to_mm(px: float, dpi: float) -> float:
    return px * MM_PER_INCH / dpi


# --- global quality thresholds (algorithmic checks) --------------------------
# These are deliberately conservative defaults; presets may override background
# tolerances. Each entry: (warn below/above, fail below/above) where relevant.
QUALITY = {
    # variance-of-Laplacian sharpness on the full image (8-bit gray)
    "sharpness_fail_below": 80.0,
    "sharpness_warn_below": 150.0,
    # mean luminance (0-255), face region
    "brightness_fail_low": 95.0,
    "brightness_warn_low": 120.0,
    "brightness_warn_high": 195.0,
    "brightness_fail_high": 225.0,
    # left/right face luminance ratio (even lighting); |1 - L/R| tolerance
    "lighting_balance_warn": 0.12,
    "lighting_balance_fail": 0.22,
    # face 3x3 illumination std (shadow detection)
    "shadow_warn_std": 28.0,
    "shadow_fail_std": 45.0,
    # head pose degrees
    "roll_warn_deg": 3.0,
    "roll_fail_deg": 6.0,
    # solvePnP pitch with a generic 3D model carries a small systematic offset,
    # so tolerances are a touch wider than the strict ICAO +-5 deg.
    "yawpitch_warn_deg": 10.0,
    "yawpitch_fail_deg": 16.0,
    # eye aspect ratio (open eyes)
    "ear_fail_below": 0.13,
    "ear_warn_below": 0.17,
    # Resolution / no-upscale guard (DPI-aware). The source chin->crown pixel
    # distance must be at least the target output head height in px at the chosen
    # dpi, times this safety margin (so warpAffine never has to invent detail).
    # FAIL means "would upscale / too low-res for this dpi".
    "upscale_margin": 1.05,
}

# Print/export defaults
JPEG_QUALITY = 92
DEFAULT_DPI = 600  # State Dept allows 300-600 dpi for prints; others require >= 300
SRGB_ICC = True  # embed an sRGB ICC profile in exported JPEG/PNG

# Post-downscale sharpening (unsharp mask) to restore micro-contrast lost when the
# high-res source is shrunk into the small output. Subtle by design (passport photos
# must look natural; no halos). Disable by setting "enabled": False or amount: 0.
UNSHARP = {
    "enabled": True,
    "amount": 0.6,     # blend strength of the high-pass detail (0 = off, 1 = strong)
    "radius": 1.0,     # Gaussian sigma in output px
    "threshold": 2,    # only sharpen where |detail| exceeds this (suppresses noise)
}
