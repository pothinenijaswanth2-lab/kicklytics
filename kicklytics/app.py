"""The live window. Saves no video and no pose data."""
import time
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from . import KINDS, camera
from .recognizer import Recognizer, load
from .stats import Stats, lines
from .window import Window


def empty():
    return {k: dict(left=0, right=0) for k in KINDS}


def run(model_path, camera_number=0, rotate=90):
    model = load(model_path)
    recognizer, stats, window = Recognizer(model), Stats(), Window()
    count, card, last, calls = empty(), None, -1, []
    times = deque(maxlen=30)
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=camera.pose_model()),
                                           running_mode=vision.RunningMode.VIDEO)
    video = cv2.VideoCapture(camera_number)
    try:
        with vision.PoseLandmarker.create_from_options(options) as pose:
            origin = time.monotonic_ns()
            while True:
                ok, frame = video.read()
                if not ok:
                    print('Cannot read the camera. Check permission, or try --camera 1.')
                    break
                ms = max(last + 1, (time.monotonic_ns() - origin) // 1_000_000)
                last = ms
                times.append(ms)
                frame = camera.upright(frame, rotate)
                h, w = frame.shape[:2]
                result = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ms)
                image, world = camera.points(result, w, h)
                seen = camera.visibility(result)
                events = recognizer.feed(ms, image, world)
                stats.feed(ms, image, world, seen)
                for e in events:
                    calls.append(e)
                    if e['type'] not in KINDS:
                        continue        # knee raise or similar: not a kick
                    count[e['type']][e['leg']] += 1
                    print(f"{ms / 1000:6.1f}s  {e['leg']} {e['type']}".upper(), flush=True)
                    card = stats.add(e)
                    print('\n'.join('        ' + s for s in lines(card) + ['- ' + n for n in card['notes']]))
                fps = 1000 * (len(times) - 1) / max(times[-1] - times[0], 1)
                status = ('Step into view' if not result.pose_landmarks else
                          'Laggy - close other apps' if len(times) == 30 and fps < 20 else 'Ready')
                cv2.imshow('Kicklytics', window.draw(frame, image, seen, card, count, status))
                key = cv2.waitKey(1) & 255
                if key in (ord('r'), ord('R')):
                    count, card, stats = empty(), None, Stats()
                if key in (27, ord('q'), ord('Q')) or cv2.getWindowProperty('Kicklytics', cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        video.release()
        cv2.destroyAllWindows()
    for k in KINDS:
        print(f"{k.title():11} left {count[k]['left']}   right {count[k]['right']}")
    return calls
