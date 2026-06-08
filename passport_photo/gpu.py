"""Enable onnxruntime's CUDA provider (Linux/NVIDIA) or CoreML provider (macOS).

onnxruntime-gpu needs the CUDA 12 runtime libraries, but torch pulls CUDA 13, so the
versioned .so.12 files are present (via the nvidia-*-cu12 wheels) yet not on the
loader path. We ctypes-preload them with RTLD_GLOBAL before any CUDA session is
built so onnxruntime's provider library can resolve its symbols. No-ops cleanly (CPU
fallback) if the libs are absent. On macOS the plain onnxruntime wheel ships the
CoreMLExecutionProvider, which we request when available.
"""
from __future__ import annotations

import ctypes
import glob
import os
import platform

_DONE = False

# Load order matters: runtime + jit first, then math libs, then cudnn.
_PRELOAD = [
    "cuda_runtime/lib/libcudart.so.12",
    "nvjitlink/lib/libnvJitLink.so.12",
    "cuda_nvrtc/lib/libnvrtc.so.12",
    "cublas/lib/libcublas.so.12",
    "cublas/lib/libcublasLt.so.12",
    "cufft/lib/libcufft.so.11",
    "curand/lib/libcurand.so.10",
    "cudnn/lib/libcudnn.so.9",
]


def preload_cuda() -> bool:
    """Preload cu12 libs so onnxruntime's CUDA EP loads. Returns True if attempted."""
    global _DONE
    if _DONE:
        return True
    _DONE = True
    try:
        import nvidia
    except Exception:
        return False
    base = os.path.dirname(nvidia.__file__)
    for rel in _PRELOAD:
        for path in glob.glob(os.path.join(base, rel)):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    return True


def onnx_providers() -> list:
    """Preload CUDA, then return the provider list to request (accelerator first).

    Linux+CUDA -> ["CUDAExecutionProvider", "CPUExecutionProvider"]
    macOS+CoreML -> ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    otherwise -> ["CPUExecutionProvider"]
    """
    preload_cuda()
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if platform.system() == "Darwin" and "CoreMLExecutionProvider" in avail:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
