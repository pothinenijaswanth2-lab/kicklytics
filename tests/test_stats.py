"""Kick stats and notes on made-up stick figures. No recordings or private model needed."""
from types import SimpleNamespace

import numpy as np

from kicklytics import camera, stats as kick_stats, window as kick_window

STEP = 40


def figure(knee, lift, leg='right'):
    """Side view of one frame: thigh raised by `lift` degrees, knee angle `knee` (180 is straight)."""
    p = np.zeros((33, 2))
    p[[11, 12]], p[[23, 24]], p[[25, 26]], p[[27, 28]] = (200, 100), (200, 250), (200, 350), (200, 450)
    i = int(leg == 'right')
    a = np.radians(lift)
    thigh = np.array([np.sin(a), np.cos(a)])
    b = np.radians(lift - (180 - knee))
    p[25 + i] = p[23 + i] + 100 * thigh
    p[27 + i] = p[25 + i] + 100 * np.array([np.sin(b), np.cos(b)])
    for foot in (29, 30, 31, 32):
        p[foot] = p[27 + (foot % 2 == 0)]
    return p


def kick(knees, lifts, leg='right', slow=1):
    """Stand, kick, stand. Returns time, image, world, visibility and the event the finder would give."""
    knees, lifts = np.repeat(knees, slow), np.repeat(lifts, slow)
    still = 25
    k = np.r_[np.full(still, 178), knees, np.full(still, 178)]
    f = np.r_[np.zeros(still), lifts, np.zeros(still)]
    image = np.stack([figure(a, b, leg) for a, b in zip(k, f)])
    world = np.concatenate([image / 200, np.zeros((len(k), 33, 1))], 2)
    world -= world[:, 23:25].mean(1, keepdims=True)
    t = np.arange(len(k)) * float(STEP)
    ankle = image[:, 27 + int(leg == 'right'), 1]
    peak = int(np.argmin(ankle))
    up = np.flatnonzero(450 - ankle > 45)
    return t, image, world, np.ones((len(k), 33)), dict(
        type='front', leg=leg, start_ms=t[up[0]], peak_ms=t[peak], end_ms=t[up[-1]])


GOOD = ([130, 90, 70, 80, 120, 160, 165, 140, 90, 75, 90, 120],
        [20, 50, 80, 90, 95, 95, 95, 90, 80, 60, 40, 20])
STIFF = ([176] * 10, [15, 35, 60, 80, 95, 95, 80, 60, 35, 15])


def test_a_clear_kick_gets_all_numbers():
    m = kick_stats.measure(*kick(*GOOD))
    assert 60 <= m['bent'] <= 95 and m['reach'] >= 150 and m['back'] <= 100
    assert m['height'] > 90 and m['total_s'] > 0 and m['speed'] > 0
    assert not m['no_fold'] and not m['no_pull_back']


def test_a_stiff_leg_gets_both_stage_notes():
    m = kick_stats.measure(*kick(*STIFF))
    assert m['no_fold'] and m['no_pull_back']
    said = ' '.join(kick_stats.notes(m, 'front', 'right', []))
    assert 'Pull your heel back' in said and 'bent knee first' in said


def test_no_knee_number_or_knee_note_when_picture_and_3d_disagree():
    t, image, world, vis, e = kick(*STIFF)
    other = kick([100] * 10, STIFF[1])[2]
    m = kick_stats.measure(t, image, other, vis, e)
    assert m['bent'] is m['reach'] is m['back'] is None
    assert not m['no_fold'] and not m['no_pull_back']
    assert any('?' in s for s in kick_stats.lines(dict(measures=m)))


def test_hidden_leg_only_gets_a_camera_note():
    t, image, world, vis, e = kick(*STIFF)
    vis[:, 28] = .1
    m = kick_stats.measure(t, image, world, vis, e)
    assert m['reach'] is m['height'] is m['speed'] is None
    notes = kick_stats.notes(m, 'front', 'right', [])
    assert len(notes) == 1 and 'Camera' in notes[0]
    # no visibility at all is treated as not seen
    assert not kick_stats.measure(t, image, world, np.full_like(vis, np.nan), e)['leg_seen']


def test_long_video_gap_gives_no_timing():
    t, image, world, vis, e = kick(*GOOD)
    late = t > e['peak_ms']
    t = np.where(late, t + 400, t)
    m = kick_stats.measure(t, image, world, vis, dict(e, end_ms=e['end_ms'] + 400))
    assert m['total_s'] is m['rise_s'] is m['speed'] is None


def test_comparison_waits_for_three_earlier_kicks_of_the_same_leg():
    usual, slow = kick_stats.measure(*kick(*GOOD)), kick_stats.measure(*kick(*GOOD, slow=2))
    assert '1 more right front kick ' in kick_stats.notes(slow, 'front', 'right', [usual] * 2)[0]
    said = ' '.join(kick_stats.notes(slow, 'front', 'right', [usual] * 3))
    assert 'Slow' in said and 'to start comparing' not in said
    same = kick_stats.notes(usual, 'front', 'right', [usual] * 3)
    assert 'fix' not in [n.tone for n in same]
    assert 'fix' in [n.tone for n in kick_stats.notes(slow, 'front', 'right', [usual] * 3)]


def test_height_note_needs_picture_and_3d_to_move_the_same_way():
    usual = dict(kick_stats.measure(*kick(*GOOD)), height=120, height_3d=120)
    low = dict(usual, height=80, height_3d=85)
    assert 'Lower' in kick_stats.notes(low, 'front', 'right', [usual] * 3)[0]
    assert 'Lower' not in ' '.join(kick_stats.notes(dict(low, height_3d=125), 'front', 'right', [usual] * 3))


def test_visibility_is_read_beside_the_pose_points():
    result = SimpleNamespace(pose_landmarks=[[SimpleNamespace(visibility=.25)] * 33])
    assert (camera.visibility(result) == .25).all()
    assert np.isnan(camera.visibility(SimpleNamespace(pose_landmarks=[]))).all()


def test_window_fits_every_card_for_upright_and_sideways_cameras():
    count = {k: dict(left=12, right=3) for k in kick_stats.KINDS}
    image, vis = figure(120, 80), np.ones(33)
    good, unseen = kick(*GOOD), kick(*GOOD)
    unseen[3][:] = np.nan
    for kind in kick_stats.KINDS:
        for data in (good, unseen):
            m = kick_stats.measure(*data)
            card = dict(kind=kind, leg='right', measures=m, notes=kick_stats.notes(m, kind, 'right', []))
            for shape in ((720, 405, 3), (720, 1280, 3)):
                frame = np.zeros(shape, np.uint8)
                view = kick_window.Window().draw(frame, image, vis, card, count, 'Ready')
                assert view.shape == (720, 1280, 3) and not frame.any()
    assert kick_window.Window().draw(frame, np.full((33, 2), np.nan), np.full(33, np.nan), None, count,
                                     'Step into view').shape == (720, 1280, 3)


def test_better_is_green_and_worse_is_red_with_a_tip_from_the_measurements():
    usual = dict(leg_seen=True, no_fold=False, no_pull_back=False, bent=80, reach=160, back=80, height=100, height_3d=100,
                 rise_s=.3, return_s=.4, total_s=.7, speed=5.)

    def note(**k):
        return [(n.tone, str(n)) for n in kick_stats.notes(dict(usual, **k), 'front', 'right', [usual] * 3)]
    for change, tone, tip in ((dict(speed=6.), 'good', 'Fast foot'), (dict(height=80, height_3d=80), 'fix', 'Lift your knee higher'),
                              (dict(return_s=.2), 'good', 'Fast coming back'), (dict(back=95), 'fix', 'Pull your heel in'),
                              (dict(bent=60), 'good', 'tight knee'), (dict(reach=130), 'fix', 'Straighten your knee'),
                              (dict(speed=5.2), 'good', 'matched your usual')):
        (got, text), = note(**change)
        assert got == tone and tip in text, (change, got, text)
    assert [tone for tone, _ in note(speed=6., return_s=.9)] == ['good', 'fix']
