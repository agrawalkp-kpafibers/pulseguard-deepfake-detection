import numpy as np
import pytest
from pulseguard.signals import analyze_pulse
from pulseguard.decision import combine_evidence

QUALITY = dict(face_width_px=180, brightness=120, blur=90, motion=0.001, coverage=1.0)


def rgb_sequence(seconds=15, bpm=72):
    t = np.arange(0, seconds, 1/30)
    rng = np.random.default_rng(4)
    p = np.sin(2*np.pi*(bpm/60)*t)
    rgb = np.empty((len(t), 3, 3))
    for region in range(3):
        for c, amp in enumerate([0.2, 1.2, 0.1]):
            rgb[:, region, c] = [160,120,90][c] + amp*p + rng.normal(0,0.01,len(t))
    return t, rgb


def test_recovers_known_pulse_frequency():
    t, rgb = rgb_sequence()
    out = analyze_pulse(t, rgb, QUALITY)
    assert out['usable'] and out['status'] == 'Consistent'
    assert abs(out['bpm'] - 72) < 5
    assert out['agreement'] > 0.8


def test_static_pixels_do_not_produce_heartbeat():
    t, rgb = rgb_sequence()
    rgb[:] = [160,120,90]
    out = analyze_pulse(t, rgb, QUALITY)
    assert not out['usable'] and out['bpm'] is None


def test_missing_faces_are_not_interpolated_across_long_gap():
    t, rgb = rgb_sequence()
    rgb[180:270] = np.nan
    out = analyze_pulse(t, rgb, QUALITY)
    assert not out['usable']
    assert '8 continuous' in out['reasons'][0]


def test_bright_motion_artifacts_fail_quality():
    t, rgb = rgb_sequence()
    out = analyze_pulse(t, rgb, dict(QUALITY, motion=0.1, brightness=245))
    assert not out['usable'] and out['bpm'] is None


def test_different_region_frequencies_are_not_consistent():
    t, rgb = rgb_sequence()
    for region, bpm in enumerate([60, 90, 120]):
        _, one = rgb_sequence(bpm=bpm)
        rgb[:, region] = one[:, region]
    out = analyze_pulse(t, rgb, QUALITY)
    assert out['usable'] and out['status'] == 'Inconsistent'
    assert out['bpm'] is None


def test_absent_pulse_does_not_imply_fake():
    out = combine_evidence(dict(mean_fake_score=.1, frames=10, fake_vote_fraction=0, real_vote_fraction=1),
                           dict(usable=False, status='Unavailable'), QUALITY)
    assert out['label'] == 'Low visual suspicion'
    assert 'visual only' in out['reason']


def test_pulse_cannot_override_strong_visual_flag():
    out = combine_evidence(dict(mean_fake_score=.95, frames=10, fake_vote_fraction=1, real_vote_fraction=0),
                           dict(usable=True, status='Consistent'), QUALITY)
    assert out['label'] == 'Potential manipulation'


def test_conflict_returns_inconclusive():
    out = combine_evidence(dict(mean_fake_score=.05, frames=10, fake_vote_fraction=0, real_vote_fraction=1),
                           dict(usable=True, status='Inconsistent'), QUALITY)
    assert out['label'] == 'Inconclusive'


def test_frozen_video_cannot_receive_video_assessment():
    out = combine_evidence(dict(mean_fake_score=.99, frames=12, fake_vote_fraction=1, real_vote_fraction=0),
                           dict(usable=False, status='Unavailable'), dict(QUALITY,repeated_frame_fraction=1))
    assert out['label'] == 'Inconclusive'
