"""Load and validate document presets from presets/*.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from .config import PRESETS_DIR


@dataclass(frozen=True)
class Range:
    min: float
    target: float
    max: float

    @classmethod
    def from_dict(cls, d: dict) -> "Range":
        return cls(float(d["min"]), float(d["target"]), float(d["max"]))

    def contains(self, v: float) -> bool:
        return self.min <= v <= self.max


@dataclass(frozen=True)
class VerticalAnchor:
    mode: str  # "crown_top_margin" | "eye_from_bottom"
    mm: Range

    VALID_MODES = ("crown_top_margin", "eye_from_bottom")


@dataclass(frozen=True)
class Background:
    type: str
    replace_rgb: tuple
    uniformity_max_std: float


@dataclass(frozen=True)
class Digital:
    enabled: bool
    long_edge_px: int
    max_bytes: int


@dataclass(frozen=True)
class Preset:
    name: str
    document: str
    description: str
    sources: tuple
    width_mm: float
    height_mm: float
    default_dpi: int
    head_height_mm: Range
    vertical_anchor: VerticalAnchor
    background: Background
    digital: Optional[Digital]
    notes: tuple

    @property
    def aspect(self) -> float:
        """width / height of the final photo."""
        return self.width_mm / self.height_mm

    def px_size(self, dpi: Optional[float] = None) -> tuple:
        """Exact output (width_px, height_px) for the given dpi (rounded)."""
        from .config import mm_to_px

        dpi = dpi or self.default_dpi
        return (round(mm_to_px(self.width_mm, dpi)), round(mm_to_px(self.height_mm, dpi)))


def _parse(d: dict, name: str) -> Preset:
    va = d["vertical_anchor"]
    if va["mode"] not in VerticalAnchor.VALID_MODES:
        raise ValueError(f"{name}: invalid vertical_anchor.mode {va['mode']!r}")
    bg = d["background"]
    dig = d.get("digital")
    digital = None
    if dig and dig.get("enabled"):
        digital = Digital(True, int(dig["long_edge_px"]), int(dig["max_bytes"]))
    preset = Preset(
        name=d["name"],
        document=d["document"],
        description=d.get("description", ""),
        sources=tuple(d.get("sources", [])),
        width_mm=float(d["photo"]["width_mm"]),
        height_mm=float(d["photo"]["height_mm"]),
        default_dpi=int(d["print"]["default_dpi"]),
        head_height_mm=Range.from_dict(d["head_height_mm"]),
        vertical_anchor=VerticalAnchor(va["mode"], Range.from_dict(va["mm"])),
        background=Background(
            bg["type"], tuple(int(c) for c in bg["replace_rgb"]),
            float(bg["uniformity_max_std"]),
        ),
        digital=digital,
        notes=tuple(d.get("notes", [])),
    )
    if preset.name != name:
        raise ValueError(f"preset name {preset.name!r} != filename {name!r}")
    return preset


def load_preset(name: str, presets_dir: Path = PRESETS_DIR) -> Preset:
    path = presets_dir / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"preset {name!r} not found at {path}. Available: {', '.join(list_presets(presets_dir))}"
        )
    with open(path) as f:
        return _parse(yaml.safe_load(f), name)


def list_presets(presets_dir: Path = PRESETS_DIR) -> list:
    return sorted(p.stem for p in presets_dir.glob("*.yaml") if not p.stem.startswith("_"))


def load_all(presets_dir: Path = PRESETS_DIR) -> dict:
    return {n: load_preset(n, presets_dir) for n in list_presets(presets_dir)}
