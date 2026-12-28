"""Stats and short improvement notes for each kick the live counter names.

Read-only: it watches the calls the model already made and never changes them.
No grades and no ideal numbers. A note is either about a kick stage the camera clearly
saw (or clearly did not see), or a comparison with your own earlier kicks of the same
kind and leg since the program started (or since R was pressed).
"""
from collections import deque
from statistics import median

import numpy as np

from . import KINDS

# How sure the camera must be. These are measurement limits, not technique targets.
AGREE = 25          # degrees: the picture and the estimated 3D knee angle must be this close
MOSTLY = .6         # share of the lift where the two angles must agree before any knee number is shown
STRAIGHT = 130      # degrees: a knee that never bent past this, in both angles, counts as "stayed nearly straight"
SEEN = .5           # MediaPipe visibility for hip, knee and ankle
GAP = 150           # ms: longer holes in the video make timing unreliable
BEFORE = 3          # earlier clear kicks needed before comparing
HEIGHT_DIFF = 10    # percent of hip height that counts as a change
SPEED_DIFF = .1     # 10 percent faster or slower foot counts as a change
TIME_DIFF = .25     # 25 percent slower counts as a noticeable change
KNEE_DIFF = 20      # degrees


def knee_angles(points, leg):
    """Hip-knee-ankle angle per frame (180 is straight), smoothed over 3 frames."""
    i = int(leg == 'right')
    u, v = points[:, 23 + i] - points[:, 25 + i], points[:, 27 + i] - points[:, 25 + i]
    scale = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        angle = np.degrees(np.arccos(np.clip((u * v).sum(1) / scale, -1, 1)))
    if len(angle) < 3:
        return angle
    smooth = angle.copy()
    smooth[1:-1] = np.median(np.stack([angle[:-2], angle[1:-1], angle[2:]]), 0)
    return smooth


def stance(t, image, leg, start):
    """Heights of hips, shoulders and floor while standing just before the lift."""
    pick = (t >= start - 800) & (t <= start - 150)
    p = image[pick]
    p = p[np.isfinite(p[:, [11, 12, 23, 24, 27, 28]]).all((1, 2))]
    if len(p) < 4:
        return None
    hips = float(np.median(p[:, [23, 24], 1].mean(1)))
    shoulders = float(np.median(p[:, [11, 12], 1].mean(1)))
    torso = float(np.median(np.linalg.norm(p[:, [11, 12]].mean(1) - p[:, [23, 24]].mean(1), axis=1)))
    floor = float(np.median(p[:, [27, 28], 1].max(1)))
    feet_apart = float(np.median(np.abs(p[:, 27, 1] - p[:, 28, 1])))
    if torso <= 0 or floor - hips <= 0 or feet_apart > .3 * torso:
        return None
    return dict(hips=hips, shoulders=shoulders, floor=floor, torso=torso)


def measure(t, image, world, vis, event):
    """Numbers for one kick. Anything the camera could not support is None."""
    leg = event['leg']
    i = int(leg == 'right')
    joints = [23 + i, 25 + i, 27 + i]
    near = (t >= event['start_ms'] - 300) & (t <= event['end_ms'] + 350)
    t, image, world, vis = t[near], image[near], world[near], vis[near]
    out = dict(bent=None, reach=None, back=None, height=None, height_3d=None, rise_s=None,
               return_s=None, total_s=None, speed=None, no_fold=False, no_pull_back=False,
               leg_seen=False)
    up = (t >= event['start_ms']) & (t <= event['end_ms'])
    if not up.any():
        return out
    seen = np.nan_to_num(vis[:, joints]).min(1) >= SEEN
    out['leg_seen'] = bool(seen[up].mean() >= .8)
    steady = len(t) > 2 and np.max(np.diff(t[(t >= event['start_ms']) & (t <= event['end_ms'])]), initial=0) <= GAP
    a3, a2 = knee_angles(world, leg), knee_angles(image, leg)

    # Full reach is looked for only after the knee has folded, so the straight leg at lift-off is not mistaken for it.
    lift_part = np.flatnonzero((t <= event['peak_ms']) & np.isfinite(a3))
    if not len(lift_part):
        return out
    fold = t[lift_part[np.argmin(a3[lift_part])]]
    # It also has to come near the top, because the leg straightens again to land.
    top = up & (t >= event['peak_ms'] - 300) & (t <= event['peak_ms'] + 150) & (t >= fold) & np.isfinite(a3)
    if not top.any():
        return out
    at = int(np.flatnonzero(top)[np.argmax(a3[top])])      # full reach: knee at its straightest

    with np.errstate(invalid='ignore'):
        agree = np.abs(a3 - a2) <= AGREE
    trusted = agree[up].mean()

    def clear(k):
        ok = trusted >= MOSTLY and seen[k] and np.isfinite(a2[k]) and abs(a3[k] - a2[k]) <= AGREE
        return float(a3[k]) if ok else None

    out['reach'] = clear(at)
    for key, part, missing in (('bent', (t <= t[at]), 'no_fold'), ('back', (t >= t[at]), 'no_pull_back')):
        usable = part & np.isfinite(a3) & np.isfinite(a2)
        if not usable.any():
            continue
        k = int(np.flatnonzero(usable)[np.argmin(a3[usable])])
        out[key] = clear(k)
        # Only claimed when the picture AND the 3D estimate both show a nearly straight leg throughout.
        if out['reach'] is not None and out['leg_seen'] and trusted >= .8 and usable.sum() >= 4 and steady:
            out[missing] = bool(min(a3[usable].min(), a2[usable].min()) >= STRAIGHT)

    if steady:
        # "out" and "back" hinge on seeing full reach, so they are only given when the knee was clear there
        if out['reach'] is not None and t[at] - event['start_ms'] >= 60:
            out['rise_s'] = round(float(t[at] - event['start_ms']) / 1000, 2)
            out['return_s'] = round(float(event['end_ms'] - t[at]) / 1000, 2)
        out['total_s'] = round(float(event['end_ms'] - event['start_ms']) / 1000, 2)

    base = stance(t, image, leg, event['start_ms'])
    if base:
        foot = 27 + i
        ok = up & (np.nan_to_num(vis[:, foot]) >= SEEN) & np.isfinite(image[:, foot, 1])
        if ok.any():
            k = int(np.flatnonzero(ok)[np.argmin(image[ok, foot, 1])])
            y = image[k, foot, 1]
            if y > 2:       # at the very top edge the foot may be out of the picture
                out['height'] = round(float(100 * (base['floor'] - y) / (base['floor'] - base['hips'])))
                out['above_shoulders'] = bool(y < base['shoulders'])
                stand = 28 - i
                leg_3d = world[k, stand, 1] - (world[k, 23, 1] + world[k, 24, 1]) / 2
                if np.isfinite(leg_3d) and leg_3d > .2:
                    out['height_3d'] = round(float(100 * (world[k, stand, 1] - world[k, foot, 1]) / leg_3d))
        out['speed'] = foot_speed(t, image[:, foot], up, base['torso']) if seen[up].all() else None
    return out


def foot_speed(t, ankle, up, torso):
    """Average ankle path speed in torso lengths, so distance to the camera matters less."""
    step, dt = np.linalg.norm(np.diff(ankle[up], axis=0), axis=1), np.diff(t[up])
    if len(dt) < 2 or not np.isfinite(step).all() or dt.max() > 100:
        return None
    return round(float(step.sum() * 1000 / dt.sum() / torso), 1)


def height_words(m):
    if m['height'] is None:
        return None
    if m.get('above_shoulders'):
        return 'above shoulders'
    if m['height'] >= 100:
        return 'above hip'
    if m['height'] >= 55:
        return 'knee to hip'
    return 'knee or lower'


class Note(str):
    """A note with a tone: 'good' is shown green, 'fix' red, 'info' yellow."""
    tone = 'info'

    def __new__(cls, text, tone='info'):
        note = super().__new__(cls, text)
        note.tone = tone
        return note


def notes(m, kind, leg, earlier):
    """At most two short lines. Every one must rest on something the camera saw."""
    good, fix = [], []
    finish = 'the hook' if kind == 'hook' else 'the kick'
    if not m['leg_seen']:
        return [Note('Camera lost part of your kicking leg. Keep your whole body in view.')]
    if m['no_pull_back']:
        fix.append(f'Leg stayed nearly straight after {finish}. Pull your heel back before you set it down.')
    if m['no_fold']:
        fix.append('Leg went up nearly straight. Lift with a bent knee first, then extend.')
    name = f'{leg} {kind} kick'

    def usual(key):
        values = [e[key] for e in earlier if e.get(key) is not None]
        return median(values) if m.get(key) is not None and len(values) >= BEFORE else None

    typical = usual('return_s')
    if typical and m['return_s'] > typical * (1 + TIME_DIFF) and m['return_s'] - typical >= .1:
        fix.append(f'Slower coming back than your usual {name}. Snap the leg back.')
    elif typical and m['return_s'] < typical * (1 - TIME_DIFF) and typical - m['return_s'] >= .1:
        good.append(f'Faster coming back than your usual {name}.')
    typical = usual('rise_s')
    if typical and m['rise_s'] > typical * (1 + TIME_DIFF) and m['rise_s'] - typical >= .1:
        fix.append(f'Slower going out than your usual {name}.')
    height, typical_3d = usual('height'), usual('height_3d')
    if height is not None and typical_3d is not None:
        d, d3 = m['height'] - height, m['height_3d'] - typical_3d
        if abs(d) >= HEIGHT_DIFF and d * d3 > 0:
            (good if d > 0 else fix).append(f'Foot went {"higher" if d > 0 else "lower"} than your usual {name} '
                                            f'({m["height"]}% of hip height, usually {height:.0f}%).')
    speed = usual('speed')
    if speed and abs(m['speed'] / speed - 1) >= SPEED_DIFF:
        faster = m['speed'] > speed
        (good if faster else fix).append(f'{"Faster" if faster else "Slower"} foot than your usual {name} '
                                         f'({m["speed"]:.1f}, usually {speed:.1f}).')
    typical = usual('reach')
    if typical is not None and typical - m['reach'] >= KNEE_DIFF:
        fix.append(f'Leg stayed more bent at full reach than your usual {name}.')
    elif typical is not None and m['reach'] - typical >= KNEE_DIFF:
        good.append(f'Leg got straighter at full reach than your usual {name}.')
    if good or fix:         # one of each when there is one of each
        picked = [(good[0], 'good'), (fix[0], 'fix')] if good and fix else (
            [(n, 'good') for n in good] + [(n, 'fix') for n in fix])
        return [Note(*n) for n in picked[:2]]
    if all(m[k] is None for k in ('reach', 'back', 'height')):
        return [Note('Camera could not see this one well enough to give a note.')]
    count = sum(e.get('height') is not None or e.get('return_s') is not None for e in earlier)
    if count < BEFORE:
        more = BEFORE - count
        return [Note(f'Throw {more} more {name}{"s" if more > 1 else ""} to start comparing.')]
    if height is not None and typical_3d is not None and speed and abs(m['height'] - height) < HEIGHT_DIFF:
        return [Note(f'Consistent: height and foot speed are close to your usual {name}.', 'good')]
    return [Note(f'Nothing stood out against your earlier {name}s.')]


def lines(card):
    """Plain lines for the terminal."""
    m = card['measures']
    angle = lambda v: '?' if v is None else str(int(5 * round(v / 5)))  # noqa: E731
    second = lambda v: '?' if v is None else f'{v:.1f}'  # noqa: E731
    words = height_words(m)
    out = [f"Knee (deg): bent {angle(m['bent'])}, out {angle(m['reach'])}, back {angle(m['back'])}",
           'Height: ?' if words is None else f"Height: {words} ({m['height']}% of hip height)",
           f"Time (s): whole {second(m['total_s'])}, out {second(m['rise_s'])}, back {second(m['return_s'])}",
           'Foot speed: ?' if m['speed'] is None else f"Foot speed: {m['speed']} torso lengths/s"]
    if any('?' in s for s in out):
        out.append('? = camera could not see it well enough')
    return out


class Stats:
    """Keeps a short memory of frames; add() describes each kick the counter named."""

    def __init__(self):
        self.frames = deque()
        self.earlier = {}
        self.cards = []

    def feed(self, ms, image, world, vis):
        self.frames.append((ms, image, world, vis))
        while ms - self.frames[0][0] > 15000:
            self.frames.popleft()

    def add(self, event):
        if event.get('type') not in KINDS or not self.frames:
            return None
        t, image, world, vis = (np.array(v, float) for v in zip(*self.frames))
        m = measure(t, image, world, vis, event)
        history = self.earlier.setdefault((event['type'], event['leg']), [])
        card = dict(kind=event['type'], leg=event['leg'], measures=m,
                    notes=notes(m, event['type'], event['leg'], history))
        if m['leg_seen']:
            history.append(m)
        self.cards.append(card)
        return card
