"""See the stats and notes without a camera or the private model.

  python demo.py                 opens a window; Q quits
  python demo.py --save demo.mp4 writes a video instead

A stick figure with made-up movement goes through the same kick finder, stats, notes and window
as the live tracker. Its kick names come from the script below, because naming real kicks needs
the private model.
"""
import argparse

import cv2
import numpy as np

from kicklytics import KINDS
from kicklytics.finder import find
from kicklytics.stats import Stats, lines
from kicklytics.window import Window

STEP = 40                   # ms per frame, 25 fps
W, H = 405, 720
HIP, THIGH, SHIN, TORSO = np.array([210., 330.]), 105, 105, 130

# Knee angle and thigh lift, in degrees, frame by frame. Invented movement, not anyone's recording.
SNAP = ([165, 135, 105, 80, 70, 85, 125, 160, 170, 150, 110, 80, 72, 85, 115, 150],
        [10, 28, 48, 66, 78, 86, 92, 96, 97, 95, 90, 80, 64, 46, 28, 12])
STIFF = ([176] * 14, [10, 24, 40, 56, 70, 80, 86, 86, 80, 68, 54, 38, 24, 10])
KICKS = [('front', 'right', SNAP, 1), ('front', 'right', SNAP, 1), ('front', 'right', SNAP, 1),
         ('front', 'right', SNAP, 2), ('side', 'left', STIFF, 1), ('roundhouse', 'right', SNAP, 1),
         ('hook', 'left', SNAP, 1)]


def figure(knee=176, lift=2, leg='right'):
    """33 body points in pixels, seen from the side."""
    p = np.zeros((33, 2))
    lean = np.radians(lift * .12)
    neck = HIP + TORSO * np.array([-np.sin(lean), -np.cos(lean)])
    p[:11] = neck + (4, -40)
    p[[11, 12]], p[[23, 24]] = neck + [[-6, 0], [6, 0]], HIP + [[-5, 0], [5, 0]]
    p[[13, 14]], p[[15, 16]] = neck + [[14, 48], [26, 44]], neck + [[52, 14], [64, 22]]
    for side in (0, 1):
        kicking = side == int(leg == 'right')
        up, bend = (np.radians(lift), 180 - knee) if kicking else (np.radians(-3), 4)
        p[25 + side] = p[23 + side] + THIGH * np.array([np.sin(up), np.cos(up)])
        low = up - np.radians(bend)
        shin = np.array([np.sin(low), np.cos(low)])
        p[27 + side] = p[25 + side] + SHIN * shin
        p[29 + side] = p[27 + side] + 10 * shin - 8 * np.array([shin[1], -shin[0]])
        p[31 + side] = p[27 + side] + 8 * shin + 30 * np.array([shin[1], -shin[0]])
    return p


def movement():
    """Every frame of the demo as body points, and the name of each scripted kick."""
    poses, names = [figure()] * 25, []
    for kind, leg, (knees, lifts), slow in KICKS:
        half = len(knees) // 2
        rate = np.r_[np.ones(half, int), np.full(len(knees) - half, slow)]      # slow = slow return
        poses += [figure(k, f, leg) for k, f in zip(np.repeat(knees, rate), np.repeat(lifts, rate))]
        poses += [figure()] * 60
        names.append((kind, leg))
    return np.array(poses), names


def play():
    """Yield each window image and the card of any kick that just finished."""
    poses, names = movement()
    world = np.concatenate([poses / 250, np.zeros((len(poses), 33, 1))], 2)
    world -= world[:, 23:25].mean(1, keepdims=True)
    t, seen = np.arange(len(poses)) * float(STEP), np.ones(33)
    kicks = find(t, poses)
    assert [k['leg'] for k in kicks] == [leg for _, leg in names]
    events = [dict(k, type=kind) for k, (kind, _) in zip(kicks, names)]
    stats, window, card = Stats(), Window(), None
    count = {k: dict(left=0, right=0) for k in KINDS}
    back = np.full((H, W, 3), (38, 33, 29), np.uint8)
    cv2.line(back, (0, 548), (W, 548), (70, 62, 56), 2)
    for ms, image, points in zip(t, poses, world):
        stats.feed(ms, image, points, seen)
        new = None
        if events and ms >= events[0]['end_ms'] + 400:
            e = events.pop(0)
            count[e['type']][e['leg']] += 1
            new = card = stats.add(e)
        scene = back.copy()
        cv2.circle(scene, tuple(int(v) for v in image[0]), 26, (248, 244, 242), 2, cv2.LINE_AA)
        yield window.draw(scene, image, seen, card, count, 'Demo: made-up movement'), new


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--save', help='write an .mp4 instead of opening a window')
    a = p.parse_args()
    out = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*'mp4v'), 1000 / STEP, (1280, 720)) if a.save else None
    for view, card in play():
        if card:
            print(f"\n{card['leg']} {card['kind']}".upper())
            print('\n'.join('  ' + s for s in lines(card) + ['- ' + n for n in card['notes']]))
        if out:
            out.write(view)
            continue
        cv2.imshow('Kicklytics demo', view)
        if cv2.waitKey(STEP) & 255 in (27, ord('q'), ord('Q')):
            break
    if out:
        out.release()
    cv2.destroyAllWindows() if not out else print(f'\nSaved {a.save}')


if __name__ == '__main__':
    main()
