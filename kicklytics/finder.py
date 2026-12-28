"""Find each kick (one foot leaving the ground) and cut out the movement around it.

One signal: how much higher the left ankle is than the right ankle, in torso lengths,
minus its usual standing value. Positive means the left foot is up.

MediaPipe gives 33 body points per frame. `image` holds them in pixels (n, 33, 2) and
`world` holds its 3D estimate in metres (n, 33, 3).
"""
import numpy as np

LEFT, RIGHT = (11, 23, 25, 27, 29, 31), (12, 24, 26, 28, 30, 32)   # shoulder, hip, knee, ankle, heel, toe
START, PEAK = .30, .30      # torso lengths: foot is up / high enough to look at
STEPS = 16
GHOST = 300                 # ms: the lower of two opposite-leg lifts this close is a left/right mix-up
JOIN = 500                  # ms: the same foot up again this soon is one kick dipping
NEUTRAL, NEUTRAL_MS = .18, 200      # unless both feet were clearly down in between
TRACKING_GAP = 75


def lifts(ms, image):
    """Every time one foot goes up and comes back down."""
    ok = np.isfinite(image[:, [11, 12, 23, 24, 27, 28]]).all((1, 2))
    if ok.sum() < 10:
        return []
    t, p = ms[ok], image[ok]
    torso = np.median(np.linalg.norm(p[:, [11, 12]].mean(1) - p[:, [23, 24]].mean(1), axis=1))
    d = (p[:, 28, 1] - p[:, 27, 1]) / torso
    d = d - np.median(d)
    # median of 3 removes single-frame left/right swaps
    d = np.median(np.stack([np.r_[d[0], d[:-1]], d, np.r_[d[1:], d[-1]]]), 0)
    found = []
    for sign, leg in ((1, 'left'), (-1, 'right')):
        up = sign * d > START
        edges = np.flatnonzero(np.diff(np.r_[0, up.astype(int), 0]))
        spans = []
        for a, b in zip(edges[::2], edges[1::2] - 1):
            if spans and t[a] - t[spans[-1][1]] <= 200:
                spans[-1][1] = b
            else:
                spans.append([a, b])
        for a, b in spans:
            k = a + int(np.argmax(sign * d[a:b + 1]))
            if sign * d[k] >= PEAK and t[b] - t[a] <= 4000:
                found.append(dict(leg=leg, peak_ms=float(t[k]), start_ms=float(t[a]), end_ms=float(t[b]),
                                  height=float(sign * d[k])))
    return sorted(found, key=lambda e: e['peak_ms'])


def ankle_difference(image):
    torso = np.linalg.norm(image[:, [11, 12]].mean(1) - image[:, [23, 24]].mean(1), axis=1)
    return np.divide(image[:, 28, 1] - image[:, 27, 1], torso,
                     out=np.full(len(torso), np.nan), where=torso > 1e-6)


def clear_reset(t, image, first_end, second_start):
    """Were both feet clearly on the ground for a moment between two lifts?"""
    if second_start - first_end < NEUTRAL_MS:
        return False
    d = ankle_difference(image)
    usable = np.isfinite(d)
    if usable.sum() < 10:
        return False
    baseline = float(np.median(d[usable]))
    between = (t > first_end) & (t < second_start)
    start = last = None
    for ms, offset in zip(t[between], d[between]):
        if not np.isfinite(offset) or abs(offset - baseline) > NEUTRAL:
            start = last = None
            continue
        if last is None or ms - last > TRACKING_GAP:
            start = ms
        last = ms
        if last - start >= NEUTRAL_MS:
            return True
    return False


def find(t, image):
    """Lifts with left/right mix-ups removed and split kicks joined."""
    raw = lifts(t, image)
    raw = [e for e in raw if not any(o['leg'] != e['leg'] and abs(o['peak_ms'] - e['peak_ms']) <= GHOST
                                     and o['height'] > e['height'] for o in raw)]
    out = []
    for leg in ('left', 'right'):
        last = None
        for e in sorted((e for e in raw if e['leg'] == leg), key=lambda e: e['start_ms']):
            if (last and e['start_ms'] - last['end_ms'] <= JOIN
                    and not clear_reset(t, image, last['end_ms'], e['start_ms'])):
                top = max(last, e, key=lambda q: q['height'])
                last.update(end_ms=e['end_ms'], peak_ms=top['peak_ms'], height=top['height'])
            else:
                last = dict(e)
                out.append(last)
    return sorted(out, key=lambda e: e['peak_ms'])


def windows(ms, image, world, event, shift=0.0):
    """Body-centred movement around the kick: 3D (turned to a common start) and image."""
    peak = event['peak_ms'] + shift
    kick, stand = (LEFT, RIGHT) if event['leg'] == 'left' else (RIGHT, LEFT)
    order = [i for pair in zip(kick, stand) for i in pair]
    pick = (ms >= peak - 900) & (ms <= peak + 800)
    t = ms[pick]
    grid = np.linspace(peak - 600, peak + 500, STEPS)
    before = t < peak - 350
    if not before.any():
        before = t <= t[0] + 150
    out = {}
    for name, source in (('image', image), ('world', world)):
        p = source[pick][:, order].astype(float)
        hips, shoulders = p[:, 2:4].mean(1), p[:, 0:2].mean(1)
        torso = np.nanmedian(np.linalg.norm(shoulders - hips, axis=1))
        if name == 'image':
            p = (p - np.nanmedian(hips[before], 0)) / torso
            if event['leg'] == 'left':
                p[..., 0] *= -1
        else:
            p = (p - hips[:, None]) / torso
            h = np.nanmedian(p[before, 2] - p[before, 3], 0)
            c, s = np.array([h[0], h[2]]) / max(np.hypot(h[0], h[2]), 1e-6)
            x, z = p[..., 0].copy(), p[..., 2].copy()
            p[..., 0], p[..., 2] = c * x + s * z, -s * x + c * z
        flat = p.reshape(len(t), -1)
        good = np.isfinite(flat).all(1)
        seq = np.stack([np.interp(grid, t[good], flat[good, j]) for j in range(flat.shape[1])], 1)
        out[name] = np.concatenate([seq.ravel(), np.diff(seq, axis=0).ravel() * 3])
    return out
