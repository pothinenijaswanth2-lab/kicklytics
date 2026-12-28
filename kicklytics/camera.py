"""Camera frames and MediaPipe body points."""
import ssl
import urllib.request
from pathlib import Path

import certifi
import cv2
import numpy as np

URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task'


def pose_model():
    """Google's pose model, downloaded once."""
    path = Path(__file__).resolve().parent.parent / 'outputs' / 'pose_full_v1.task'
    if not path.exists():
        print("Downloading Google's pose model for first use...", flush=True)
        path.parent.mkdir(exist_ok=True)
        part = path.with_suffix('.part')
        try:
            context = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(URL, timeout=45, context=context) as r:
                part.write_bytes(r.read())
            if part.stat().st_size < 1_000_000:
                raise ValueError('Incomplete model download')
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    return str(path)


def upright(frame, degrees):
    turn = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if degrees:
        frame = cv2.rotate(frame, turn[degrees])
    h, w = frame.shape[:2]
    scale = min(960 / w, 720 / h, 1.0)
    return cv2.resize(frame, (round(w * scale), round(h * scale))) if scale < 1 else frame


def points(result, w, h):
    image, world = np.full((33, 2), np.nan), np.full((33, 3), np.nan)
    if result.pose_landmarks:
        image[:] = [(round(p.x * w, 2), round(p.y * h, 2)) for p in result.pose_landmarks[0]]
    if result.pose_landmarks and result.pose_world_landmarks:
        world[:] = [(round(p.x, 6), round(p.y, 6), round(p.z, 6)) for p in result.pose_world_landmarks[0]]
    return image, world


def visibility(result):
    if not result.pose_landmarks:
        return np.full(33, np.nan)
    return np.array([np.nan if p.visibility is None else p.visibility for p in result.pose_landmarks[0]], float)
