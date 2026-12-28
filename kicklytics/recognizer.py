"""Name each finished kick live, using only frames already seen.

The model (version C9) compares the movement around a kick with the kicks it was trained on:
a kernel classifier over the picture, the 3D estimate and both together. The trained file holds
body-position data from our own recordings, so it is not in this repository.
"""
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import KINDS
from .finder import JOIN, NEUTRAL_MS, ankle_difference, clear_reset, find, windows

C9_SHA = 'd22dd65f78ee6aece25ccdbd511f739b7addf7dd6be550e9579218f6ba062174'
CLASSES = (*KINDS, 'other')
SPACES = {'image': ('image',), 'world': ('world',), 'both': ('image', 'world')}
SCOPES = ('all', 'left', 'right')
GAMMAS = (.25, 1.0)
BAR = .2            # how clearly a roundhouse must win
MEMORY = 15000      # ms of movement kept
SETTLE = 850        # wait after the peak so the whole kick has been seen
LATE = 5000         # older than this is a leftover


def load(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise SystemExit(f'Model file not found: {path}\nIt is private. Try "python demo.py", which needs no model.')
    if sha256(path.read_bytes()).hexdigest() != C9_SHA:
        raise SystemExit('This is not the locked C9 model file.')
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def fit(x, kind, leg, weight):
    """How the model is trained. x holds the 'image' and 'world' windows, one row per example."""
    m = dict(leg=leg)
    for s in ('image', 'world'):
        m['mid_' + s] = np.median(x[s], 0)
        m['sd_' + s] = np.maximum(x[s].std(0), 1e-5)
        m['z_' + s] = np.clip((x[s] - m['mid_' + s]) / m['sd_' + s], -5, 5).astype(np.float32)
    for space, parts in SPACES.items():
        z = np.concatenate([m['z_' + p] for p in parts], 1)
        q = (z * z).sum(1)
        d = np.maximum(q[:, None] + q[None] - 2 * z @ z.T, 0) / z.shape[1]
        for scope in SCOPES:
            a = np.arange(len(leg)) if scope == 'all' else np.flatnonzero(leg == scope)
            for gamma in GAMMAS:
                kernel = np.exp(-gamma * d[np.ix_(a, a)]).astype(float)
                alpha = np.zeros((len(a), 5))
                for c, name in enumerate(CLASSES):
                    pos, neg = weight[a] * (kind[a] == name), weight[a] * (kind[a] != name)
                    if not pos.sum():
                        continue
                    pos, neg = pos / pos.sum(), neg / neg.sum()
                    w, y = pos + neg, (pos - neg) / (pos + neg)
                    w = w * len(a) / w.sum()
                    alpha[:, c] = np.linalg.solve(kernel + np.diag(.1 / np.maximum(w, 1e-7)), y)
                m[f'alpha_{space}_{scope}_{gamma}'] = alpha
                m[f'has_{space}_{scope}_{gamma}'] = np.array([(kind[a] == k).any() for k in CLASSES])
    return m


def scores(m, w, leg):
    """One score per class: front, side, roundhouse, hook, other."""
    u = {s: np.clip((w[s] - m['mid_' + s]) / m['sd_' + s], -5, 5).astype(np.float32) for s in ('image', 'world')}
    each = {s: ((m['z_' + s] - u[s]) ** 2).sum(1) for s in u}
    out = []
    for space, parts in SPACES.items():
        d = sum(each[p] for p in parts) / sum(len(u[p]) for p in parts)
        for scope in ('all', leg):
            a = slice(None) if scope == 'all' else m['leg'] == scope
            for gamma in GAMMAS:
                s = np.exp(-gamma * d[a]).astype(float) @ m[f'alpha_{space}_{scope}_{gamma}']
                out.append(np.where(m[f'has_{space}_{scope}_{gamma}'], s, -1))
    return np.mean(out, 0)


def pick_name(s):
    if s[2] - np.delete(s, 2).max() > BAR:
        return 'roundhouse'
    s = s.copy()
    s[2] = -np.inf
    return CLASSES[int(np.argmax(s))]


def knee(p, leg):
    off = int(leg == 'right')
    a, b, c = 23 + off, 25 + off, 27 + off
    u, v = p[:, a] - p[:, b], p[:, c] - p[:, b]
    den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    dot = np.divide((u * v).sum(1), den, out=np.full(len(den), np.nan), where=den > 1e-8)
    return np.degrees(np.arccos(np.clip(dot, -1, 1)))


def looks_wrong(event, w, i, kind):
    """Knee angles while the leg was up (3D and picture) that do not fit a real kick."""
    if event['height'] < .45 and ((event['end_ms'] - event['start_ms'] < 250 and np.ptp(w) < 20)
                                  or (np.min(w) > 120 and np.min(i) > 110)):
        return 'step'
    if np.max(w) < 105 and (np.ptp(w) < 30 or np.max(i) < 100):
        return 'bent'
    if kind == 'hook' and np.max(w) < 130 and np.max(i) < 115:
        return 'no extension'
    return None


def check_smooth(t, image, world, event):
    """The check above on well-tracked video. Unclear tracking keeps the model's answer."""
    if event['type'] not in KINDS:
        return None
    d = ankle_difference(image) * (-1 if event['leg'] == 'right' else 1)
    within = (t >= event['start_ms']) & (t <= event['end_ms'])
    if within.sum() < 5 or np.isfinite(d[within]).sum() < .9 * within.sum():
        return None
    top = np.nanmax(d[within])
    if not np.isfinite(top) or top <= 0:
        return None
    raised = within & (d >= .55 * top)
    a, b = knee(world, event['leg']), knee(image, event['leg'])
    good = raised & np.isfinite(a) & np.isfinite(b)
    if good.sum() < 4 or good.sum() < .85 * raised.sum() or np.diff(t[good]).max(initial=0) > 120:
        return None
    return looks_wrong(event, a[good], b[good], event['type'])


def check_sparse(t, image, world, event):
    """The same check when the camera dropped frames."""
    d = ankle_difference(image) * (-1 if event['leg'] == 'right' else 1)
    within = (t >= event['start_ms']) & (t <= event['end_ms'])
    if within.sum() < 5 or not np.isfinite(d[within]).all():
        return None
    top = np.max(d[within])
    if top <= 0:
        return None
    a, b = knee(world, event['leg']), knee(image, event['leg'])
    if not np.isfinite(a[within]).all() or not np.isfinite(b[within]).all():
        return None
    raised = within & (d >= .55 * top)
    if raised.sum() < 5:
        return None
    ts, gaps = t[raised], np.diff(t[raised])
    span = ts[-1] - ts[0]
    if (span < 150 or np.any(gaps <= 0) or gaps.max() > 200 or np.minimum(gaps, 75.).sum() / span < .7
            or gaps.max() <= 120):
        return None
    return looks_wrong(event, a[raised], b[raised], 'hook')


def recover_hook(model, t, image, world, event):
    """A hook can be highest while the leg folds back, so an unnamed kick is retried at full extension."""
    if event['type'] != 'other' or event['height'] < .30:
        return event
    d = ankle_difference(image) * (-1 if event['leg'] == 'right' else 1)
    within = (t >= event['start_ms']) & (t <= event['end_ms'])
    if within.sum() < 5 or np.isfinite(d[within]).sum() < .9 * within.sum():
        return event
    top = np.nanmax(d[within])
    if not np.isfinite(top) or top <= 0:
        return event
    angle = knee(world, event['leg'])
    raised = within & (d >= .55 * top) & np.isfinite(angle)
    if raised.sum() < 4 or np.diff(t[raised]).max(initial=0) > 120:
        return event
    anchor = float(t[raised][np.argmax(angle[raised])])
    if anchor >= event['peak_ms'] or t[-1] < anchor + 800 or t[0] > anchor - 600:
        return event
    try:
        s = scores(model, windows(t, image, world, event, anchor - event['peak_ms']), event['leg'])
    except (ValueError, IndexError, FloatingPointError):
        return event
    if (not np.isfinite(s).all() or pick_name(s) != 'hook' or s[3] <= BAR
            or s[3] - np.delete(s, 3).max() <= BAR):
        return event
    hook = dict(event, type='hook')
    return event if check_smooth(t, image, world, hook) else hook


class Recognizer:
    """Feed one pose per frame; returns each finished kick once. Type 'other' means not a kick."""

    def __init__(self, model):
        self.model = model
        self.frames = deque()
        self.handled = {'left': -1e9, 'right': -1e9}
        self.tried = set()

    def feed(self, ms, image, world):
        self.frames.append((ms, image, world))
        while ms - self.frames[0][0] > MEMORY:
            self.frames.popleft()
        if len(self.frames) < 30:
            return []
        t, im, w = map(np.asarray, zip(*self.frames))
        self.tried = {k for k in self.tried if ms - k[1] <= LATE}
        done = []
        for e in find(t, im):
            if e['peak_ms'] <= self.handled[e['leg']] or not SETTLE <= ms - e['peak_ms'] <= LATE:
                continue
            early = ms - e['end_ms'] < JOIN
            if early:       # a hook may be named as soon as both feet are clearly down
                key = e['leg'], e['peak_ms'], e['end_ms']
                if ms - e['end_ms'] < NEUTRAL_MS or not clear_reset(t, im, e['end_ms'], ms + 1) or key in self.tried:
                    continue
                self.tried.add(key)
            named, clear_hook = self.name(t, im, w, e)
            if early and not clear_hook:
                continue
            self.handled[e['leg']] = e['end_ms']
            done.append(named)
        return done

    def name(self, t, im, w, e):
        """The named event, and whether it is a hook clear enough to call early."""
        other = dict(e, type='other')
        try:
            s = scores(self.model, windows(t, im, w, e), e['leg'])
        except (ValueError, IndexError, FloatingPointError):
            return other, False
        if not np.isfinite(s).all():
            return other, False
        e = recover_hook(self.model, t, im, w, dict(e, type=pick_name(s)))
        hook = e['type'] == 'hook'
        if e['type'] == 'other':
            return e, False
        why = check_smooth(t, im, w, e)
        if why:
            # A leg hooking toward the camera can look bent throughout, so that is not held against a hook.
            return (e if hook and why == 'bent' else other), False
        why = check_sparse(t, im, w, e)
        if (why == 'bent' and hook) or (why == 'no extension' and not hook):
            why = None
        return (other if why else e), hook
