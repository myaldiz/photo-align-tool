# CLAUDE.md

Passport / visa photo toolkit (`photo-align-tool`). See **`AGENT.md`** and
**`README.md`** for full project guidance — they are the source of truth.

Load-bearing rules (enforce these even if you only read this file):

1. **Device/provider selection goes through `passport_photo/gpu.py:onnx_providers()`.**
   Never hardcode CUDA / CoreML / CPU. The tool must keep working on NVIDIA (CUDA),
   Apple Silicon (CoreML), and plain CPU — `onnx_providers()` picks the right one at
   runtime.
2. **Install is `bash setup.sh`** — it auto-detects the platform and selects one of
   three conda env files (`environment.yml`, `environment-cpu.yml`,
   `environment-mac.yml`) and the matching env name. This is the supported install.
3. **Presets live in `presets/*.yaml`** per `presets/_schema.md`; quality thresholds
   live in `passport_photo/config.py`. Add/adjust document rules in YAML, not code.
4. **Outputs go to `output/`** (gitignored).
5. **Run tests with `pytest tests/`.**

Entry point: `passport_photo/cli.py` (console script `papt`; subcommands
`list-presets | assess | process | sheet`).
