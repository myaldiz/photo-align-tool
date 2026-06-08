"""Vector-PDF sheet output: layout packing + PDF page geometry.

Dependency-light and ML-free -- tiles are synthetic numpy arrays, so this runs in CI
without face/segmentation models.
"""
import numpy as np
import pytest

from passport_photo.tiling import PT_PER_MM, layout_sheets, render_sheets_pdf


def _tile(w_mm, h_mm, label="x"):
    return {"img_bgr": np.full((20, 20, 3), 128, np.uint8),
            "w_mm": w_mm, "h_mm": h_mm, "label": label}


def test_layout_packs_and_wraps():
    lay = layout_sheets([_tile(50, 60)] * 8, paper="a4")
    assert (lay.page_w_mm, lay.page_h_mm) == (210.0, 297.0)
    assert sum(len(p) for p in lay.pages) == 8


def test_layout_rejects_oversize():
    with pytest.raises(ValueError):
        layout_sheets([_tile(500, 500)], paper="a4")


def test_pdf_page_geometry(tmp_path):
    pytest.importorskip("reportlab")
    pypdf = pytest.importorskip("pypdf")

    tiles = [_tile(35, 45)] * 30          # >25/page -> forces more than one A4 page
    lay = layout_sheets(tiles, paper="a4")
    out = render_sheets_pdf(lay, tiles, dpi=300, out_path=tmp_path / "s.pdf")

    data = out.read_bytes()
    assert data[:5] == b"%PDF-"
    assert len(data) > 1000

    rdr = pypdf.PdfReader(str(out))
    assert len(rdr.pages) == len(lay.pages) > 1
    box = rdr.pages[0].mediabox
    assert abs(float(box.width) - 210.0 * PT_PER_MM) < 0.5
    assert abs(float(box.height) - 297.0 * PT_PER_MM) < 0.5
