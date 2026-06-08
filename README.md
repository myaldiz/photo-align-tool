# photo-align-tool — passport / visa photo toolkit

Turn a raw portrait into **compliant, print-ready passport/visa photos**. The tool
detects the face and head, **algorithmically assesses** photo quality (so you can fix
issues before committing), crops precisely to per-document specs, optionally replaces
the background, and produces single photos, **tiled print sheets**, and
**digital-submission** variants.

Runs on **NVIDIA/CUDA, Apple Silicon (CoreML), or plain CPU** — the platform is
auto-detected at install and at runtime (CUDA gives the best speed). Uses conda.
Primary target: **Turkey passport (50×60 mm)** — valid both in Turkey and at Turkish
consulates in the US.

## Pipeline

1. **Detect** — InsightFace `buffalo_l` (68-pt landmarks + 5-pt) on GPU; head **crown**
   (top of hair, not a landmark) recovered from a `rembg` segmentation matte.
2. **Assess (algorithmic)** — sharpness, exposure, lighting balance, shadows, head
   pose (roll/yaw/pitch), eye openness, mouth, background uniformity & colour,
   red-eye, glare. Each check is PASS/WARN/FAIL with advice. Writes an annotated
   preview + JSON. **Nothing is cropped until you approve.**
3. **Presets** — `presets/*.yaml` define exact geometry per document (head height,
   vertical anchor, background colour). Ships: `turkey_passport`, `us_passport_visa`,
   `schengen_visa`, `icao_9303`.
4. **Crop & export** — exact mm/DPI sizing (**600 DPI by default**), sRGB ICC embedded,
   JPEG (q92, 4:4:4 no chroma subsampling) + lossless PNG, a subtle post-downscale
   unsharp mask for crispness, plus an optional `--replace-bg` onto a compliant uniform
   background (white / light-gray).
5. **Tiled sheets** — vector PDF on Letter/A4 with photos embedded at exact size and
   thin vector cut guides + crop marks; mix document types.
6. **Print** — see [PRINTING.md](PRINTING.md) for the Canon PRO-300 recipe.

## Setup

```bash
bash setup.sh            # auto-detects platform, creates the env, installs, verifies
conda activate <env>     # setup.sh prints the exact env name for your platform
```

`setup.sh` is the supported path. It **auto-detects your platform** and picks the
right conda env file, env name, and install steps — no manual choice needed:

| Platform | Env file | Conda env name | Acceleration |
|---|---|---|---|
| Linux + NVIDIA | `environment.yml` | `passport-photo` | CUDA |
| Apple Silicon (macOS) | `environment-mac.yml` | `passport-photo-mac` | CoreML (+ MPS torch) |
| CPU-only (any OS) | `environment-cpu.yml` | `passport-photo-cpu` | none (CPU) |

On the CUDA path only, `setup.sh` also resolves a known packaging conflict: `rembg`
and `insightface` pull the **CPU** `onnxruntime`, which shadows `onnxruntime-gpu` and
disables CUDA — the script removes it and installs the CUDA 12 runtime wheels that
`onnxruntime-gpu` needs (torch ships CUDA 13); `passport_photo/gpu.py` preloads them at
runtime. The CPU and Mac env files use the plain `onnxruntime` wheel (which already
includes the CoreML provider on macOS), so that step is skipped. setup.sh prints the
correct `conda activate` line at the end.

Manual equivalent (CUDA):

```bash
conda env create -f environment.yml && conda activate passport-photo
pip uninstall -y onnxruntime && pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.17"
pip install -e .
python -c "import torch; from passport_photo.gpu import onnx_providers; print(torch.cuda.is_available(), onnx_providers())"
```

Manual equivalent (CPU / Apple Silicon) — uses plain `onnxruntime`, no onnxruntime-gpu dance:

```bash
# CPU:  environment-cpu.yml -> passport-photo-cpu
# Mac:  environment-mac.yml -> passport-photo-mac
conda env create -f environment-cpu.yml && conda activate passport-photo-cpu
pip install -e .
python -c "from passport_photo.gpu import onnx_providers; print(onnx_providers())"
```

Model weights (InsightFace `buffalo_l`, rembg `isnet-general-use`) download
automatically on first run (~0.5 GB).

The full pipeline runs on every platform. On CPU the inference stages (face detection +
background segmentation) are noticeably slower; on Apple Silicon the CoreML provider
accelerates them, and CUDA is fastest.

## Usage

```bash
# list document presets
papt list-presets

# 1) ASSESS — quality report + proposed crop overlay, no files cropped
papt assess images/06_05_2026.png --preset turkey_passport
#    -> output/06_05_2026_turkey_passport_assess.png   (landmarks + crop box + crown/chin)
#    -> output/06_05_2026_turkey_passport_report.json

# 2) PROCESS — crop & export (requires --approve). Export several docs at once.
papt process images/06_05_2026.png --preset turkey_passport \
      --also us_passport_visa schengen_visa --replace-bg --approve
#    -> output/<img>_<preset>.jpg / .png / _digital.jpg per preset

# 3) SHEET — tiled print sheet (vector PDF), mix document types, with cut guides
papt sheet images/06_05_2026.png --paper a4 \
      --add turkey_passport:4 --add schengen_visa:2 --replace-bg
#    -> output/<img>_sheet_a4.pdf  (single multipage PDF)
```

Useful flags: `--dpi <n>` (override the default 600 DPI, e.g. `--dpi 300`),
`--replace-bg` (composite onto the required background; use for Schengen since white is
rejected), `--no-digital`, `--out <dir>`.

### Resolution / DPI

Output prints default to **600 DPI**. This is grounded in each authority's rules:
the US Department of State explicitly allows **300–600 DPI** for printed photos, and
Turkey (MFA), Schengen (EU Visa Code / ICAO) and ICAO 9303 all require a **minimum of
300 DPI** — so 600 is compliant everywhere. With the supplied high-resolution source
(head ≈ 1894 px chin→crown) there is no upscaling at 600 DPI for any preset (target head
is only 709–803 px, a ≥2.3× margin). A DPI-aware quality check FAILs the `resolution`
test if the chosen DPI would require upscaling a given source. **Digital-upload variants
are pinned to each portal's pixel/byte caps** (US 600×600, ≤240 KB sRGB JPEG; Turkey
709 px / Schengen·ICAO 531 px long edge, all ≤240 KB) and are unaffected by the print
DPI. Use `--dpi 300` if you specifically want 300 DPI files.

## Backgrounds by document

| Preset | Background | Notes |
|---|---|---|
| `turkey_passport` | pure white | consulates in US also require 50×60 mm |
| `us_passport_visa` | white/off-white | glasses not allowed; sRGB; 600×600 digital |
| `schengen_visa` | **light gray** | white is a top rejection reason — use `--replace-bg` |
| `icao_9303` | off-white | generic biometric baseline |

## How geometry works

The crop levels the eyes (rotates by `-roll`), scales so **chin→crown == the preset's
target head height**, positions the head by the preset's vertical anchor
(`crown_top_margin` or `eye_from_bottom`), and centres horizontally on the eyes. The
measured head height and anchor are reported so compliance against the allowed range
is auditable (see the JSON / `assess` output).

## Project layout

```
presets/             per-document specs (YAML) + _schema.md
passport_photo/      detect, segment, pose, quality, geometry, crop, tiling, report, cli
tests/               preset + geometry unit tests, end-to-end smoke test
PRINTING.md          Canon PRO-300 print recipe
environment.yml      conda env, CUDA / Linux+NVIDIA   (passport-photo)
environment-cpu.yml  conda env, CPU-only / any OS     (passport-photo-cpu)
environment-mac.yml  conda env, Apple Silicon / CoreML (passport-photo-mac)
```

Run tests: `pytest tests/` (geometry/preset tests need no GPU; the smoke test runs the
full model pipeline if deps + the sample image are present).

### For AI agents / contributors

- **Entry point:** `passport_photo/cli.py` (console script `papt`, defined in
  `pyproject.toml`). Subcommands: `list-presets | assess | process | sheet`.
- **Device selection:** always go through `passport_photo/gpu.py:onnx_providers()`,
  which picks CUDA on NVIDIA, CoreML on macOS, else CPU at runtime. **Never hardcode a
  provider** — the tool must keep working on CUDA, Apple Silicon, and CPU.
- **Presets / specs:** `presets/*.yaml`, documented in `presets/_schema.md`.
- **Quality thresholds:** `passport_photo/config.py` (`QUALITY`, DPI, sharpening); per-
  document background tolerances live in each preset.
- **Tests:** `pytest tests/`.
- **Outputs:** written to `output/` (gitignored).
- **Install:** `bash setup.sh` is the supported install and auto-detects the platform.

## Notes & limitations

- Quality thresholds live in `passport_photo/config.py`; per-document background
  tolerances live in each preset.
- Head **crown** estimation uses the segmentation matte; for unusual hairstyles check
  the red crown marker in the `assess` preview and adjust the source if it looks off.
- This is a preparation aid, not an official validator — always double-check against
  the issuing authority's current requirements before submitting.
