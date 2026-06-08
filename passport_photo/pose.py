"""Head pose (pitch, yaw, roll) in degrees via OpenCV solvePnP from 68 landmarks.

Roll is taken from the eye-line angle (most robust measure of in-plane tilt);
yaw/pitch come from a generic 3D head model fitted with solvePnP.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# Generic 3D face model points (arbitrary mm units), matched to dlib-68 indices.
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),         # nose tip      -> 30
    (0.0, -63.6, -12.5),     # chin          -> 8
    (-43.3, 32.7, -26.0),    # left eye L    -> 36
    (43.3, 32.7, -26.0),     # right eye R   -> 45
    (-28.9, -28.9, -24.1),   # mouth left    -> 48
    (28.9, -28.9, -24.1),    # mouth right   -> 54
], dtype=np.float64)
_IDX = [30, 8, 36, 45, 48, 54]


def _rotation_to_euler(R: np.ndarray):
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def estimate_pose(face, image_shape) -> tuple:
    """Return (pitch_deg, yaw_deg, roll_deg). Roll from eye line, yaw/pitch from PnP."""
    h, w = image_shape[:2]
    image_points = face.landmarks68[_IDX].astype(np.float64)

    focal = float(w)
    cam = np.array([[focal, 0, w / 2.0], [0, focal, h / 2.0], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1))

    pitch = yaw = 0.0
    try:
        ok, rvec, _ = cv2.solvePnP(
            _MODEL_POINTS, image_points, cam, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if ok:
            R, _ = cv2.Rodrigues(rvec)
            p, y, _r = _rotation_to_euler(R)
            # PnP pitch is often offset by ~180; normalise to [-90,90]-ish
            pitch = _wrap(p)
            yaw = _wrap(y)
    except cv2.error:
        pass

    # Robust in-plane roll from the eye line.
    d = face.right_eye_center - face.left_eye_center
    roll = math.degrees(math.atan2(float(d[1]), float(d[0])))
    roll = _wrap(roll)
    return pitch, yaw, roll


def _wrap(deg: float) -> float:
    """Wrap an angle to (-180,180] then fold near-180 flips toward 0."""
    while deg > 180:
        deg -= 360
    while deg <= -180:
        deg += 360
    if deg > 90:
        deg -= 180
    elif deg < -90:
        deg += 180
    return deg
