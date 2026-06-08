#!/usr/bin/env bash
# One-shot reproducible setup for the passport-photo toolkit.
#
#   bash setup.sh
#
# Auto-detects the platform and picks the matching conda env:
#   * macOS            -> environment-mac.yml  (CoreML via plain onnxruntime, torch MPS)
#   * Linux + NVIDIA   -> environment.yml      (CUDA; onnxruntime-gpu fix applied)
#   * everything else  -> environment-cpu.yml  (plain CPU onnxruntime / torch)
# Then installs the package editable and verifies the accelerator is usable.
set -euo pipefail

OS="$(uname -s)"
if [ "${OS}" = "Darwin" ]; then
  ENV_FILE=environment-mac.yml
  ENV_NAME=passport-photo-mac
  GPU_MODE=mac
elif [ "${OS}" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
  ENV_FILE=environment.yml
  ENV_NAME=passport-photo
  GPU_MODE=cuda
else
  ENV_FILE=environment-cpu.yml
  ENV_NAME=passport-photo-cpu
  GPU_MODE=cpu
fi

echo ">> platform: ${OS}  |  mode: ${GPU_MODE}  |  env: ${ENV_NAME} (${ENV_FILE})"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | grep -q "/${ENV_NAME}\$"; then
  echo ">> creating conda env '${ENV_NAME}' ..."
  conda env create -f "${ENV_FILE}"
else
  echo ">> conda env '${ENV_NAME}' already exists; updating ..."
  conda env update -f "${ENV_FILE}" --prune
fi

conda activate "${ENV_NAME}"

if [ "${GPU_MODE}" = "cuda" ]; then
  echo ">> ensuring only onnxruntime-gpu is installed (CUDA provider) ..."
  pip uninstall -y onnxruntime >/dev/null 2>&1 || true
  pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.17" -q
fi

echo ">> installing the package (editable) ..."
pip install -e . -q

echo ">> verifying ..."
GPU_MODE="${GPU_MODE}" python - <<'PY' || true
import os, platform
mode = os.environ.get("GPU_MODE", "cpu")
print("platform        :", platform.system(), platform.machine())
try:
    from passport_photo.gpu import onnx_providers
    print("onnx providers  :", onnx_providers())
except Exception as e:  # pragma: no cover - env diagnostics only
    print("onnx providers  : <import failed>", e)
try:
    import torch
    if mode == "cuda":
        print("torch CUDA      :", torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    elif mode == "mac":
        print("torch MPS       :", torch.backends.mps.is_available())
    else:
        print("torch           :", torch.__version__, "(CPU)")
except Exception as e:  # pragma: no cover - env diagnostics only
    print("torch           : <import failed>", e)
PY

echo ">> done. Activate with:  conda activate ${ENV_NAME}"
echo ">> try:  papt assess images/06_05_2026.png --preset turkey_passport"
