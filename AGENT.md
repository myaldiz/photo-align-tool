# AGENT.md

This repo is a **passport / visa photo toolkit** (`photo-align-tool`): it detects a
face, assesses photo quality, crops to per-document specs, optionally replaces the
background, and produces print sheets + digital-upload variants.

**Read `README.md` first** — it is the primary source of truth for the pipeline,
usage, geometry, and DPI/resolution rules. This file is a quick orientation.

## Orientation

- **Entry point:** `passport_photo/cli.py` — console script `papt` (see
  `pyproject.toml`).
- **Subcommands:** `list-presets | assess | process | sheet`.
  - `assess` detects + quality-reports + draws the proposed crop (writes nothing final).
  - `process` crops/exports the final files (requires `--approve`).
  - `sheet` builds tiled Letter/A4 print sheets.
- **Device / provider selection:** ONLY via `passport_photo/gpu.py:onnx_providers()`.
  It auto-selects CUDA (NVIDIA), CoreML (macOS), or CPU at runtime. **Never hardcode a
  provider** — the tool must keep working across CUDA, Apple Silicon, and CPU.
- **Install:** `bash setup.sh` — auto-detects the platform and picks the matching conda
  env file/name (`environment.yml` → `passport-photo`,
  `environment-cpu.yml` → `passport-photo-cpu`,
  `environment-mac.yml` → `passport-photo-mac`). This is the supported install path.
- **Presets / specs:** `presets/*.yaml`, schema in `presets/_schema.md`. Ships
  `turkey_passport`, `us_passport_visa`, `schengen_visa`, `icao_9303`.
- **Quality thresholds:** `passport_photo/config.py` (`QUALITY`, DPI, sharpening);
  per-document background tolerances live in each preset.
- **Tests:** `pytest tests/` (geometry/preset tests need no GPU; smoke test runs the
  full model pipeline if deps + sample image are present).
- **Outputs:** written to `output/` (gitignored).

## Conventions

- Don't hardcode CUDA/CoreML/CPU anywhere — route through `onnx_providers()`.
- Add/adjust document rules via `presets/*.yaml` per `presets/_schema.md`, not in code.
- Heavy ML deps (torch, onnxruntime, insightface, rembg) come from the conda env files
  and are imported lazily; keep them out of `pyproject.toml` runtime deps.

See **`README.md`** for full details and **`PRINTING.md`** for the Canon PRO-300 recipe.
