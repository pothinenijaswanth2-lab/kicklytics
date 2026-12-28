"""The recognizer with a small model trained on made-up movement. No recordings needed."""
import numpy as np
import pytest

from demo import SNAP, STEP, figure
from kicklytics.finder import find, windows
from kicklytics.recognizer import Recognizer, fit, load
from kicklytics.stats import Stats


def sequence(*kicks):
    """Stand, then each (knee angles, thigh lifts, leg), standing in between."""
    poses = [figure()] * 25
    for knees, lifts, leg in kicks:
        poses += [figure(k, f, leg) for k, f in zip(knees, lifts)] + [figure()] * 40
    image = np.array(poses)
    world = np.concatenate([image / 250, np.zeros((len(image), 33, 1))], 2)
    world -= world[:, 23:25].mean(1, keepdims=True)
    return np.arange(len(image)) * float(STEP), image, world


RAISE = ([150, 110, 85, 80, 80, 80, 80, 85, 110, 150], [10, 30, 55, 75, 85, 85, 75, 55, 30, 10])


@pytest.fixture(scope='module')
def model():
    rng, rows, kinds, legs = np.random.default_rng(0), dict(image=[], world=[]), [], []
    for _ in range(12):
        for (knees, lifts), kind in ((SNAP, 'front'), (RAISE, 'other')):
            for leg in ('left', 'right'):
                t, im, w = sequence((np.array(knees) + rng.normal(0, 3, len(knees)),
                                     np.array(lifts) + rng.normal(0, 3, len(lifts)), leg))
                x = windows(t, im, w, find(t, im)[0])
                for s in rows:
                    rows[s].append(x[s])
                kinds.append(kind)
                legs.append(leg)
    return fit({s: np.array(v) for s, v in rows.items()}, np.array(kinds), np.array(legs), np.ones(len(kinds)))


def play(recognizer, data, stats=None):
    calls = []
    for ms, im, w in zip(*data):
        if stats:
            stats.feed(ms, im, w, np.ones(33))
        for e in recognizer.feed(ms, im, w):
            calls.append((ms, dict(e)))
            if stats:
                stats.add(e)
    return calls


def test_names_kicks_and_legs_once_and_ignores_knee_raises(model):
    data = sequence((*SNAP, 'right'), (*RAISE, 'left'), (*SNAP, 'left'))
    calls = [e for _, e in play(Recognizer(model), data)]
    assert [(e['leg'], e['type']) for e in calls] == [('right', 'front'), ('left', 'other'), ('left', 'front')]


def test_stats_never_change_the_calls_or_the_frames(model):
    data = sequence((*SNAP, 'right'), (*SNAP, 'right'), (*RAISE, 'left'))
    before, stats = [a.copy() for a in data], Stats()
    assert play(Recognizer(model), data) == play(Recognizer(model), data, stats)
    assert len(stats.cards) == 2 and all(np.array_equal(a, b) for a, b in zip(before, data))


def test_missing_body_points_never_crash_or_invent_a_kick(model):
    t, image, world = sequence((*SNAP, 'right'))
    assert play(Recognizer(model), (t, np.full_like(image, np.nan), np.full_like(world, np.nan))) == []
    assert all(e['type'] == 'other' for _, e in play(Recognizer(model), (t, image, np.full_like(world, np.nan))))


def test_only_the_locked_model_file_is_accepted(tmp_path):
    with pytest.raises(SystemExit, match='private'):
        load(tmp_path / 'missing.npz')
    (tmp_path / 'other.npz').write_bytes(b'something else')
    with pytest.raises(SystemExit, match='locked'):
        load(tmp_path / 'other.npz')
