"""Lay out multiple ID photos on US-Letter / A4 sheets and render them as a
vector PDF with cut guides.

Layout (shelf-packing) is computed once in millimetres, top-left origin, y-down --
a DPI-independent ground truth (`layout_sheets`). The renderer (`render_sheets_pdf`)
then embeds each photo as a raster image placed at its exact physical size, while the
thin cut-guide rectangles and corner crop marks are drawn as true vector lines. The
PDF carries the real A4/Letter page geometry (MediaBox in points) so printing at
"100% / Actual Size" reproduces the exact millimetre dimensions. Supports mixing
document types on one sheet.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image

from .config import mm_to_px

PAPERS_MM = {
    "letter": (215.9, 279.4),   # 8.5 x 11 in
    "a4": (210.0, 297.0),
    "a5": (148.0, 210.0),
    # 4x6in photo paper, laid out LANDSCAPE (152.4 wide x 101.6 tall). Photo labs
    # print small multi-up ID photos this way round because 35-50mm-wide tiles
    # only fit 2-across on a 101.6mm-wide portrait sheet, vs 3-4-across when the
    # 152.4mm dimension is used as the row-wrap width.
    "4x6": (152.4, 101.6),
    # Same sheet, PORTRAIT (101.6 wide x 152.4 tall) -- forces a 2-across wrap for
    # 35-50mm-wide tiles, e.g. a clean 2x2 grid of four 35x45mm photos.
    "4x6-portrait": (101.6, 152.4),
}

# Cut-guide / crop-mark styling (physical, DPI-independent).
GUIDE_RGB = (170 / 255, 170 / 255, 170 / 255)   # light gray
GUIDE_LW_MM = 0.18                              # ~0.5 pt hairline
PT_PER_MM = 72.0 / 25.4


@dataclass
class Placement:
    """One photo placed on a page, top-left origin, y-down, millimetres."""
    tile_index: int
    x_mm: float
    y_mm: float
    w_mm: float
    h_mm: float
    label: str


@dataclass
class SheetLayout:
    paper: str
    page_w_mm: float
    page_h_mm: float
    margin_mm: float
    gap_mm: float
    cut_guides: bool
    crop_marks: bool
    pages: list[list[Placement]]


def _crop_to_pil(img_bgr, w_px, h_px):
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    if img.size != (w_px, h_px):
        img = img.resize((w_px, h_px), Image.LANCZOS)
    return img


def layout_sheets(tiles, paper="a4", margin_mm=6.0, gap_mm=4.0,
                  cut_guides=True, crop_marks=True) -> SheetLayout:
    """Shelf-pack ``tiles`` onto pages. Pure geometry, no image work.

    tiles: list of {img_bgr, w_mm, h_mm, label}. Returns a SheetLayout whose
    placements are in millimetres (top-left origin, y-down). Raises ValueError if a
    photo is larger than the printable area.
    """
    if paper not in PAPERS_MM:
        raise ValueError(f"unknown paper {paper!r}; choose from {list(PAPERS_MM)}")
    pw_mm, ph_mm = PAPERS_MM[paper]
    avail_w = pw_mm - 2 * margin_mm
    avail_h = ph_mm - 2 * margin_mm

    for t in tiles:
        if t["w_mm"] > avail_w or t["h_mm"] > avail_h:
            raise ValueError(f"photo {t.get('label')} ({t['w_mm']:g}x{t['h_mm']:g}mm) "
                             f"does not fit on {paper}")

    pages: list[list[Placement]] = []
    i = 0
    while i < len(tiles):
        page: list[Placement] = []
        x = margin_mm
        y = margin_mm
        row_h = 0.0
        while i < len(tiles):
            t = tiles[i]
            w_mm, h_mm = t["w_mm"], t["h_mm"]
            if x + w_mm > pw_mm - margin_mm:  # wrap row
                x = margin_mm
                y += row_h + gap_mm
                row_h = 0.0
            if y + h_mm > ph_mm - margin_mm:  # page full
                break
            page.append(Placement(i, x, y, w_mm, h_mm, t.get("label", "")))
            x += w_mm + gap_mm
            row_h = max(row_h, h_mm)
            i += 1
        if not page:  # first photo on a fresh page still doesn't fit -> guard
            break
        pages.append(page)

    return SheetLayout(paper, pw_mm, ph_mm, margin_mm, gap_mm,
                       cut_guides, crop_marks, pages)


def render_sheets_pdf(layout: SheetLayout, tiles, dpi, out_path) -> Path:
    """Render ``layout`` to a single multipage vector PDF at ``out_path``.

    Each photo is embedded as a lossless (Flate) raster image at its exact physical
    box; cut guides and crop marks are drawn as vector lines.
    """
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    page_w_pt = layout.page_w_mm * PT_PER_MM
    page_h_pt = layout.page_h_mm * PT_PER_MM

    def pt(x_mm, y_mm):
        """mm (top-left, y-down) -> points (bottom-left, y-up)."""
        return x_mm * PT_PER_MM, page_h_pt - y_mm * PT_PER_MM

    c = canvas.Canvas(str(out_path), pagesize=(page_w_pt, page_h_pt))

    # One ImageReader per distinct source image+size so ReportLab dedupes the XObject
    # (the common `--add preset:4` case becomes a single embedded image).
    readers: dict[tuple, ImageReader] = {}

    def reader_for(tile, w_px, h_px):
        key = (id(tile["img_bgr"]), w_px, h_px)
        r = readers.get(key)
        if r is None:
            r = ImageReader(_crop_to_pil(tile["img_bgr"], w_px, h_px))
            readers[key] = r
        return r

    mark_len_mm = max(1.0, layout.gap_mm / 2)
    line_w_pt = GUIDE_LW_MM * PT_PER_MM

    for page in layout.pages:
        # Photos first, vector guides/marks on top.
        for p in page:
            w_px = round(mm_to_px(p.w_mm, dpi))
            h_px = round(mm_to_px(p.h_mm, dpi))
            x_pt, y_bot = pt(p.x_mm, p.y_mm + p.h_mm)   # bottom-left of the box
            c.drawImage(reader_for(tiles[p.tile_index], w_px, h_px),
                        x_pt, y_bot,
                        width=p.w_mm * PT_PER_MM, height=p.h_mm * PT_PER_MM,
                        preserveAspectRatio=False)

        if layout.cut_guides or layout.crop_marks:
            c.setStrokeColorRGB(*GUIDE_RGB)
            c.setLineWidth(line_w_pt)
            for p in page:
                if layout.cut_guides:
                    x_pt, y_bot = pt(p.x_mm, p.y_mm + p.h_mm)
                    c.rect(x_pt, y_bot, p.w_mm * PT_PER_MM, p.h_mm * PT_PER_MM,
                           stroke=1, fill=0)
                if layout.crop_marks:
                    _crop_marks(c, p, mark_len_mm, pt)

        c.showPage()

    c.save()
    embed_srgb_output_intent(out_path)
    return out_path


def embed_srgb_output_intent(pdf_path) -> Path:
    """Tag a finished PDF with an sRGB ``OutputIntent`` and rewrite it in place.

    ReportLab embeds raster photos as *untagged* ``/DeviceRGB`` XObjects -- it drops
    the sRGB ICC profile that the source PNG/JPEG carries. An untagged PDF forces the
    print/view pipeline to guess the source colour space, which is why a wide-gamut
    photo printer (e.g. Canon PRO-300) reproduces the colours wrong even though the
    images look right on screen. A document-level sRGB OutputIntent declares "treat the
    DeviceRGB content as sRGB", which is the standard, colour-managed fix.
    """
    from PIL import ImageCms
    from pypdf import PdfWriter
    from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject,
                               NameObject, NumberObject, TextStringObject)

    pdf_path = Path(pdf_path)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    writer = PdfWriter(clone_from=str(pdf_path))

    icc_stream = DecodedStreamObject()
    icc_stream.set_data(icc)
    icc_stream[NameObject("/N")] = NumberObject(3)
    icc_ref = writer._add_object(icc_stream)

    output_intent = DictionaryObject({
        NameObject("/Type"): NameObject("/OutputIntent"),
        NameObject("/S"): NameObject("/GTS_PDFX"),  # print output intent (file is not PDF/A)
        NameObject("/OutputConditionIdentifier"): TextStringObject("sRGB IEC61966-2.1"),
        NameObject("/Info"): TextStringObject("sRGB IEC61966-2.1"),
        NameObject("/DestOutputProfile"): icc_ref,
    })
    oi_ref = writer._add_object(output_intent)
    writer._root_object[NameObject("/OutputIntents")] = ArrayObject([oi_ref])

    tmp = pdf_path.with_suffix(pdf_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        writer.write(f)
    tmp.replace(pdf_path)
    return pdf_path


def _crop_marks(c, p: Placement, mark_len_mm, pt):
    """Draw small outward corner marks at each corner of placement ``p``."""
    for (cx, cy, dx, dy) in [
        (p.x_mm, p.y_mm, -1, -1),
        (p.x_mm + p.w_mm, p.y_mm, 1, -1),
        (p.x_mm, p.y_mm + p.h_mm, -1, 1),
        (p.x_mm + p.w_mm, p.y_mm + p.h_mm, 1, 1),
    ]:
        hx0, hy0 = pt(cx, cy)
        hx1, hy1 = pt(cx + dx * mark_len_mm, cy)
        c.line(hx0, hy0, hx1, hy1)                 # horizontal stroke
        vx0, vy0 = pt(cx, cy)
        vx1, vy1 = pt(cx, cy + dy * mark_len_mm)
        c.line(vx0, vy0, vx1, vy1)                 # vertical stroke
