"""Face detection + dense landmarks via InsightFace (buffalo_l).

We rely on the standard 68-point 3D landmark model (dlib-style ordering) for stable,
well-documented indices: chin=8, left eye=36-41, right eye=42-47, nose tip=30.
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np


@contextlib.contextmanager
def _quiet_stdout():
    """Silence InsightFace/onnxruntime chatter printed to stdout during model init."""
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        yield

# dlib-style 68-point indices
JAW = list(range(0, 17))
CHIN = 8
LEFT_EYE = list(range(36, 42))   # subject's left (image right)
RIGHT_EYE = list(range(42, 48))
NOSE_TIP = 30
LEFT_MOUTH = 48
RIGHT_MOUTH = 54
INNER_TOP_LIP = 62     # inner upper-lip centre
INNER_BOTTOM_LIP = 66  # inner lower-lip centre


@dataclass
class Face:
    bbox: np.ndarray            # (4,) x1,y1,x2,y2
    landmarks68: np.ndarray     # (68,2) image coords
    kps5: np.ndarray            # (5,2)
    det_score: float
    # filled in by detect()/pose
    roll: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    insight_pose: Optional[tuple] = None  # raw (pitch,yaw,roll) from model if present

    # --- derived geometry -------------------------------------------------
    @property
    def chin(self) -> np.ndarray:
        return self.landmarks68[CHIN]

    @property
    def left_eye_center(self) -> np.ndarray:
        return self.landmarks68[LEFT_EYE].mean(axis=0)

    @property
    def right_eye_center(self) -> np.ndarray:
        return self.landmarks68[RIGHT_EYE].mean(axis=0)

    @property
    def eye_center(self) -> np.ndarray:
        return (self.left_eye_center + self.right_eye_center) / 2.0

    @property
    def nose_tip(self) -> np.ndarray:
        return self.landmarks68[NOSE_TIP]

    def eye_aspect_ratio(self, eye_idx) -> float:
        pts = self.landmarks68[eye_idx]
        # standard EAR: (|p2-p6| + |p3-p5|) / (2 |p1-p4|)
        a = np.linalg.norm(pts[1] - pts[5])
        b = np.linalg.norm(pts[2] - pts[4])
        c = np.linalg.norm(pts[0] - pts[3])
        return (a + b) / (2.0 * c + 1e-6)

    @property
    def ear(self) -> float:
        return 0.5 * (self.eye_aspect_ratio(LEFT_EYE) + self.eye_aspect_ratio(RIGHT_EYE))

    @property
    def mouth_open_ratio(self) -> float:
        # Inner lip gap relative to mouth width -> ~0 when the lips are together.
        gap = np.linalg.norm(self.landmarks68[INNER_TOP_LIP] - self.landmarks68[INNER_BOTTOM_LIP])
        width = np.linalg.norm(self.landmarks68[LEFT_MOUTH] - self.landmarks68[RIGHT_MOUTH])
        return gap / (width + 1e-6)


@lru_cache(maxsize=2)
def _get_app(det_size: int = 1024):
    """Lazily build a cached InsightFace FaceAnalysis app (GPU if available)."""
    from insightface.app import FaceAnalysis

    from .gpu import onnx_providers
    providers = onnx_providers()

    ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
    with _quiet_stdout():
        app = FaceAnalysis(name="buffalo_l", providers=providers)
        app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
    return app


def detect_primary_face(image_bgr: np.ndarray, det_size: int = 1024) -> Face:
    """Detect the largest face in a BGR image. Raises if none found."""
    app = _get_app(det_size)
    faces = app.get(image_bgr)
    if not faces:
        raise RuntimeError("No face detected in the image.")
    # pick largest by bbox area
    faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    f = faces[0]

    lmk = getattr(f, "landmark_3d_68", None)
    if lmk is None:
        lmk = getattr(f, "landmark_2d_106", None)
        if lmk is None:
            raise RuntimeError("InsightFace returned no 68/106 landmarks; check buffalo_l install.")
    lmk2d = np.asarray(lmk)[:, :2].astype(np.float32)

    face = Face(
        bbox=np.asarray(f.bbox, dtype=np.float32),
        landmarks68=lmk2d,
        kps5=np.asarray(f.kps, dtype=np.float32),
        det_score=float(getattr(f, "det_score", 1.0)),
    )
    pose = getattr(f, "pose", None)
    if pose is not None:
        p = np.asarray(pose).ravel()
        face.insight_pose = (float(p[0]), float(p[1]), float(p[2]))  # pitch,yaw,roll

    from .pose import estimate_pose
    face.pitch, face.yaw, face.roll = estimate_pose(face, image_bgr.shape)
    return face
