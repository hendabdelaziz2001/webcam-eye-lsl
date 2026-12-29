"""Tests of the blink and fixation detectors. No camera needed: pytest"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from webcam_eye_lsl import BlinkDetector, Config, FixationDetector

FRAME = 1 / 30


def run_blinks(ears):
    detector = BlinkDetector(Config())
    events = [detector.update(e, e, i * FRAME) for i, e in enumerate(ears)]
    return detector, [e for e in events if e]


def test_blink_is_counted_with_onset_and_offset():
    detector, events = run_blinks([0.3] * 5 + [0.1] * 4 + [0.3] * 5)
    assert detector.count == 1
    onset, offset = events[0]
    assert abs(onset - 5 * FRAME) < 1e-9
    assert abs(offset - 9 * FRAME) < 1e-9


def test_long_closure_is_not_a_blink():
    detector, events = run_blinks([0.3] * 5 + [0.1] * 30 + [0.3] * 5)
    assert detector.count == 0 and not events


def test_one_closed_eye_is_not_a_blink():
    detector = BlinkDetector(Config())
    for i in range(10):
        detector.update(0.1 if 3 <= i < 6 else 0.3, 0.3, i * FRAME)
    assert detector.count == 0


def test_gaze_shift_ends_a_fixation():
    detector = FixationDetector(Config())
    xs = [0.40] * 15 + [0.60] * 15
    events = [detector.update(x, 0.5, i * FRAME) for i, x in enumerate(xs)]
    events = [e for e in events if e] + [detector.finish(29 * FRAME)]
    assert [round(e[2], 2) for e in events] == [0.40, 0.60]
    assert abs(events[0][1] - 14 * FRAME) < 1e-9


def test_moving_gaze_is_not_a_fixation():
    detector = FixationDetector(Config())
    for i in range(20):
        detector.update(0.03 * i, 0.5, i * FRAME)
        assert not detector.active
