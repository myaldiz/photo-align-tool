# Printing guide — Canon PIXMA PRO-300 (highest quality)

This tool writes files at the **exact physical size**. Single crops embed DPI metadata
(JPEG density / PNG `pHYs`) and an **sRGB ICC** profile; tiled **print sheets are vector
PDFs** (see below). To preserve the size, print at **100% / Actual Size — never "Scale
to fit"**.

## 0. Print sheets are vector PDF
`papt sheet` writes a single multipage **PDF** (`<img>_sheet_<paper>.pdf`). Each photo is
embedded as a lossless raster image placed at its exact millimetre size, while the cut
guides and corner crop marks are **true vector lines** (crisp at any zoom). The page
carries the real A4/Letter geometry (MediaBox in points), so any PDF viewer or print
dialog reproduces the exact size as long as you choose **Actual Size / 100%** — not "Fit
to page". The embedded images are sRGB; let PPL / the printer driver manage colour.

Files default to **600 DPI**. The US Department of State explicitly allows **300–600 DPI**
for printed photos, and Turkey, Schengen (EU/ICAO) and ICAO 9303 require a **minimum of
300 DPI**, so 600 DPI is compliant for every preset and gives extra edge detail with no
upscaling. Pass `--dpi 300` if you prefer 300 DPI files; the physical mm size is identical
either way (only the pixel count changes).

## 1. Verify the file is correct size
- Single crops are exactly `width_mm × height_mm` at the chosen DPI. At the default
  **600 DPI**: Turkey = 50×60 mm = 1181×1417 px, US = 51×51 mm = 1205×1205 px, Schengen =
  35×45 mm = 827×1063 px. (At `--dpi 300`, Turkey = 591×709 px, etc.) Print sheets are
  full Letter/A4 PDFs; each embedded photo is the same px size as the single crop at the
  chosen `--dpi` (A4 photo area packs at that resolution).
- After printing, measure a photo with a ruler — it must match the spec exactly.

## 2. Recommended software
Use **Canon Professional Print & Layout (PPL)** (free Canon plugin/app) for the
PRO-300 — it gives reliable sizing and colour management. Lightroom/Photoshop or the
OS print dialog also work if you disable scaling.

## 3. Paper
- **Canon Pro Luster (LU-101)** — best all-round for ID photos (semi-gloss, accurate
  skin tone). Alternatives: **Photo Paper Pro Platinum (PT-101)** (glossy) or
  **Premium Matte (PM-101)**.

## 4. Print recipe (PPL)
| Setting | Value |
|---|---|
| Printer | Canon PIXMA PRO-300 |
| Media type | match the loaded paper (e.g. Pro Luster) |
| Print quality | **Highest / Maximum** |
| Paper size | Letter or A4 (match the sheet you generated) |
| Scaling | **100% / Actual Size (no scaling, no fit-to-page)** |
| Borders | **Bordered** (NOT borderless — borderless rescales and breaks exact sizing) |
| Colour management | **Application/PPL manages colour** |
| ICC profile | the Canon profile for your exact paper (Canon PRO-300 + paper) |
| Rendering intent | Perceptual (or Relative Colorimetric) |
| Input profile | sRGB (the files are sRGB) |

## 5. Colour space
Files are **sRGB** (the correct choice for ID/government photos and consistent home
printing). Do not convert to Adobe RGB. Source photos that are wider-gamut (Adobe RGB,
Display-P3) or HDR are colour-managed down to sRGB on load (`passport_photo/loader.py`),
and the sheet/collage PDFs carry a document-level **sRGB OutputIntent** so the printer
interprets their colour correctly instead of guessing.

## 6. Bit depth & dynamic range — PDFs are 8-bit SDR
**Every generated PDF (sheets and collage) is 8-bit-per-channel, sRGB, SDR.** Each photo
is embedded losslessly (Flate) at full resolution, but at **8 bits/channel** and in the
**standard-dynamic-range sRGB** gamut. This is intentional and is the right target for a
Canon PRO-300 print: the printer is an 8-bit SDR device on reflective paper, so it cannot
reproduce HDR brightness or a wider-than-sRGB gamut no matter what the PDF contains.

**Limitations of 8-bit SDR:**
- **No HDR on paper.** HDR captures (e.g. Apple PQ / Display-P3 photos) are *tone-mapped*
  to SDR sRGB (`images_other/fix_hdr.py`); their extra highlight/shadow range is
  compressed to fit, not reproduced. The print is a faithful SDR rendition, not HDR.
- **Banding risk.** Heavily tone-mapped HDR content can show faint gradient banding
  (skies, smooth skin) because the tone-map redistributes a narrow band of input levels
  across the 8-bit output with no spare precision to absorb the rounding.
- **Source ceiling.** If the input is already an 8-bit PNG/JPEG, that 8-bit depth is the
  hard ceiling — nothing downstream can recover dynamic range the file no longer holds.

**Possible changes for higher quality:**
- **Start from the original 10-bit HDR file** (the camera HEIC/DNG straight off the
  phone), not an already-flattened 8-bit PNG. `fix_hdr.py` would need to ingest HEIC, but
  this is the only change that adds *real* dynamic range to the tone-map.
- **Tone-map in a 16-bit / float working space and dither down to 8-bit** on final write.
  This won't raise the print's bit depth but materially reduces visible banding.
- **16-bit PDF embedding** (`/BitsPerComponent 16`) is technically possible but offers
  little practical gain: ReportLab embeds 8-bit, and typical print drivers (incl. the
  PRO-300 path) consume 8-bit from PDF — so the device stays the limiting factor.
- For a true wide-gamut workflow you would tag outputs Adobe RGB/P3 and use a wide-gamut
  printer/paper profile — **not recommended here**, since ID/government photos require
  sRGB and home-print consistency favours it.

## 7. Tips
- Single crops are 8-bit JPEG q92 with **4:4:4 (no chroma subsampling)** + lossless PNG.
  For printing either is fine; PNG is lossless if you want zero JPEG artifacts.
- A subtle unsharp mask is applied after downscaling to restore micro-contrast lost in
  shrinking the high-res source. It is edge-only and threshold-limited so skin and
  background stay smooth (no halos). Tune or disable it via `config.UNSHARP`.
- Cut along the thin gray guide lines / corner crop marks on the sheets.
- Let prints dry a few minutes before handling; store away from direct sunlight.
- Output is 600 DPI by default. Use `--dpi 300` for smaller files; 300 DPI is the
  professional minimum and is fully compliant. The physical print size is unchanged.
