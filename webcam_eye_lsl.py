"""
Webcam eye features to Lab Streaming Layer (LSL).

Reads a webcam, runs MediaPipe Face Mesh with iris refinement, and publishes
eight eye features per frame as an LSL stream. Features and events are also
saved as CSV. Video recording is optional and off by default.

LSL channels (stream "EyeTracking_Data", float32):
    0 gaze_relative_x       iris position within the eye, 0-1
    1 gaze_relative_y       iris position within the eye, 0-1
    2 iris_diam_proxy       iris width / eye width
    3 avg_ear               eye aspect ratio, mean of both eyes
    4 blink                 1 while both eyes are below the EAR threshold
    5 fixation              1 during a fixation of the relative gaze (I-DT)
    6 face_detected         1 if a face was found in the frame
    7 gaze_velocity_rel_s   change in relative gaze per second

The gaze is not calibrated screen gaze and the iris proxy is not pupil size.
When no face is found, channels 0-5 and 7 are 0: filter on face_detected.

Run "python webcam_eye_lsl.py --help" for the options.
"""

import argparse
import csv
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
import pylsl

# MediaPipe Face Mesh landmark indices
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249,
            263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155,
             133, 173, 157, 158, 159, 160, 161, 246]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
# upper lid, lower lid, eye corner, eye corner
LEFT_LIDS_CORNERS = [386, 374, 362, 263]
RIGHT_LIDS_CORNERS = [159, 145, 33, 133]

CHANNELS = [
    ('gaze_relative_x', 'normalized_eye_coordinate'),
    ('gaze_relative_y', 'normalized_eye_coordinate'),
    ('iris_diam_proxy', 'iris_diameter_over_eye_width'),
    ('avg_ear', 'ratio'),
    ('blink', 'boolean'),
    ('fixation', 'boolean_relative_gaze'),
    ('face_detected', 'boolean'),
    ('gaze_velocity_rel_s', 'normalized_eye_coordinate_per_s'),
]
MEASURES = [
    'gaze_relative_x_raw', 'gaze_relative_y_raw',
    'gaze_relative_x', 'gaze_relative_y',
    'left_iris_x', 'left_iris_y', 'right_iris_x', 'right_iris_y',
    'left_iris_diam_proxy', 'right_iris_diam_proxy', 'iris_diam_proxy',
    'left_ear', 'right_ear', 'avg_ear', 'gaze_velocity_rel_s',
]

VIDEO_CODEC = 'mp4v'
VIDEO_QUEUE_SIZE = 120
MAX_READ_FAILURES = 30
STATUS_EVERY_S = 10


@dataclass
class Config:
    """Settings. The detection defaults are those used in SIRR-Paradigm."""
    camera: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    recording_id: str = 'recording'   # use a code, never a person's name
    output: str = 'recordings'
    record_video: bool = False        # original camera frames
    record_annotated: bool = False    # frames with landmarks drawn
    draw_overlay: bool = False        # needed for preview()
    data_stream: str = 'EyeTracking_Data'
    marker_stream: str = 'EyeTrackingMarkers'
    ear_threshold: float = 0.15
    blink_min_ms: float = 40
    blink_max_ms: float = 500
    blink_refractory_s: float = 0.15
    fixation_dispersion: float = 0.04
    fixation_min_ms: float = 100
    smoothing_frames: int = 3
    min_confidence: float = 0.7


class BlinkDetector:
    """Threshold on the eye aspect ratio (EAR) of both eyes."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.closed = False
        self.count = 0
        self._onset = None
        self._last_blink = None

    def update(self, left_ear, right_ear, t):
        """Return (onset, offset) when a blink ends, otherwise None."""
        closed = (left_ear < self.cfg.ear_threshold and
                  right_ear < self.cfg.ear_threshold)
        blink = None
        if closed and not self.closed:
            self._onset = t
        elif self.closed and not closed:
            duration_ms = (t - self._onset) * 1000
            rested = (self._last_blink is None or
                      t - self._last_blink > self.cfg.blink_refractory_s)
            if (self.cfg.blink_min_ms <= duration_ms <= self.cfg.blink_max_ms
                    and rested):
                self.count += 1
                self._last_blink = t
                blink = (self._onset, t)
        self.closed = closed
        return blink

    def reset(self):
        """Forget an unfinished blink, for example when the face is lost."""
        self.closed = False
        self._onset = None


class FixationDetector:
    """Dispersion-threshold identification (I-DT) on the relative gaze."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.active = False
        self.count = 0
        self._window = deque()

    def _dispersion(self):
        if len(self._window) < 2:
            return 0.0
        pts = np.asarray([p[1:] for p in self._window])
        return float((pts.max(axis=0) - pts.min(axis=0)).max())

    def update(self, x, y, t):
        """Return (onset, offset, x, y) when a fixation ends, else None."""
        self._window.append((t, x, y))
        if not self.active:
            while (len(self._window) > 1 and
                   self._dispersion() > self.cfg.fixation_dispersion):
                self._window.popleft()
            span_ms = (self._window[-1][0] - self._window[0][0]) * 1000
            self.active = span_ms >= self.cfg.fixation_min_ms
            return None
        if self._dispersion() <= self.cfg.fixation_dispersion:
            return None
        # The newest point starts the next candidate.
        newest = self._window.pop()
        fixation = self.finish(self._window[-1][0])
        self._window.append(newest)
        return fixation

    def finish(self, t):
        """Close the current fixation at time t and clear the window."""
        fixation = None
        if self.active and len(self._window) >= 2:
            onset = self._window[0][0]
            if (t - onset) * 1000 >= self.cfg.fixation_min_ms:
                x, y = np.mean([p[1:] for p in self._window], axis=0)
                self.count += 1
                fixation = (onset, t, float(x), float(y))
        self.active = False
        self._window.clear()
        return fixation


class VideoRecorder:
    """Write frames in a background thread so that tracking never waits."""

    def __init__(self, path, fps, size, frame_map=False):
        self.path = path
        self.saved = 0
        self.dropped = 0
        self._writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*VIDEO_CODEC), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot open video file for writing: {path}")
        self._map_file = None
        if frame_map:
            self._map_file = open(
                os.path.splitext(path)[0] + '_frames.csv', 'w', newline='')
            self._map = csv.writer(self._map_file)
            self._map.writerow(['video_frame', 'capture_frame', 'lsl_time'])
        self._queue = queue.Queue(maxsize=VIDEO_QUEUE_SIZE)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def add(self, frame, number, lsl_time):
        """Queue a frame. Return False if it was dropped."""
        try:
            self._queue.put_nowait((frame, number, lsl_time))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                break
            frame, number, lsl_time = item
            self._writer.write(frame)
            self.saved += 1
            if self._map_file:
                self._map.writerow([self.saved, number, f"{lsl_time:.6f}"])
        self._writer.release()
        if self._map_file:
            self._map_file.close()

    def close(self):
        self._queue.put(None)
        self._thread.join()


class WebcamEyeTracker:
    """
    Webcam eye tracker with LSL output.

        tracker = WebcamEyeTracker(Config(recording_id='P001'))
        tracker.start()
        tracker.send_marker(1, 'task start')
        ...
        tracker.close()
    """

    def __init__(self, config=None):
        self.cfg = config or Config()
        self.running = False
        self.frame_number = 0
        self.face_frames = 0
        self.latest = self._no_face()
        self.blinks = BlinkDetector(self.cfg)
        self.fixations = FixationDetector(self.cfg)
        self._gaze_history = deque(maxlen=self.cfg.smoothing_frames)
        self._previous_gaze = None
        self._start_lsl = None
        self._last_lsl = None
        self._thread = None
        self._cap = None
        self._face_mesh = None
        self._frames_file = self._events_file = None
        self._video = self._annotated = None
        self._overlay = None
        self._overlay_lock = threading.Lock()
        self._events_lock = threading.Lock()

    # ── Start and stop ──────────────────────────────────────────────────────

    def start(self):
        """Open the camera, the LSL outlets and the files, then track."""
        if self._cap is not None:
            raise RuntimeError("This tracker was already started")
        try:
            self._open_camera()
            self._open_outlets()
            self._open_files()
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=self.cfg.min_confidence,
                min_tracking_confidence=self.cfg.min_confidence)
        except Exception:
            self.close()
            raise
        self._start_lsl = pylsl.local_clock()
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def close(self):
        """Stop tracking and close everything. Safe to call twice."""
        self.running = False
        if self._thread:
            self._thread.join()
            self._thread = None
            self._save_fixation(self.fixations.finish(self._last_lsl or 0.0),
                                'tracking_stop')
        if self._cap:
            self._cap.release()
        if self._face_mesh:
            self._face_mesh.close()
            self._face_mesh = None
        for recorder in (self._video, self._annotated):
            if recorder:
                recorder.close()
                print(f"Video: {recorder.path} "
                      f"({recorder.saved} frames, {recorder.dropped} dropped)")
        self._video = self._annotated = None
        for f in (self._frames_file, self._events_file):
            if f:
                f.close()

    def _open_camera(self):
        cfg = self.cfg
        self._cap = cv2.VideoCapture(cfg.camera)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {cfg.camera}")
        # The camera may not accept the requested settings.
        self.size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 120 else cfg.fps
        print(f"Camera {cfg.camera}: {self.size[0]}x{self.size[1]} "
              f"at {self.fps:.0f} fps")

    def _open_outlets(self):
        cfg = self.cfg
        info = pylsl.StreamInfo(cfg.data_stream, 'Gaze', len(CHANNELS),
                                self.fps, 'float32',
                                f'{cfg.data_stream}_{cfg.recording_id}')
        channels = info.desc().append_child('channels')
        for label, unit in CHANNELS:
            channel = channels.append_child('channel')
            channel.append_child_value('label', label)
            channel.append_child_value('unit', unit)
        info.desc().append_child_value('recording_id', cfg.recording_id)
        info.desc().append_child_value(
            'note', 'Webcam-relative eye features. Not calibrated screen '
                    'gaze and not pupil diameter.')
        self._data_outlet = pylsl.StreamOutlet(info)
        self._marker_outlet = pylsl.StreamOutlet(pylsl.StreamInfo(
            cfg.marker_stream, 'Markers', 1, pylsl.IRREGULAR_RATE, 'string',
            f'{cfg.marker_stream}_{cfg.recording_id}'))
        print(f"LSL streams: {cfg.data_stream}, {cfg.marker_stream}")

    def _open_files(self):
        cfg = self.cfg
        os.makedirs(cfg.output, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base = os.path.join(cfg.output, f'{cfg.recording_id}_{stamp}')
        self._frames_file = open(base + '_frames.csv', 'w', newline='')
        self._frames = csv.writer(self._frames_file)
        self._frames.writerow(['frame', 'lsl_time', 'elapsed_s',
                               'face_detected', 'blink', 'fixation',
                               *MEASURES, 'video_queued'])
        self._events_file = open(base + '_events.csv', 'w', newline='')
        self._events = csv.writer(self._events_file)
        self._events.writerow(['event', 'lsl_onset', 'lsl_offset',
                               'duration_ms', 'frame', 'gaze_relative_x',
                               'gaze_relative_y', 'code', 'note'])
        if cfg.record_video:
            self._video = VideoRecorder(
                base + '_video.mp4', self.fps, self.size, frame_map=True)
        if cfg.record_annotated:
            self._annotated = VideoRecorder(
                base + '_annotated.mp4', self.fps, self.size)
        print(f"Files: {os.path.abspath(base)}_*")

    # ── Tracking loop ───────────────────────────────────────────────────────

    def _loop(self):
        try:
            self._track()
        except Exception as error:
            print(f"Tracking stopped by an error: {error!r}", file=sys.stderr)
        finally:
            self.running = False

    def _track(self):
        failures = 0
        next_status = STATUS_EVERY_S
        while self.running:
            ok, frame = self._cap.read()
            if not ok:
                failures += 1
                if failures >= MAX_READ_FAILURES:
                    print("The camera stopped sending frames.",
                          file=sys.stderr)
                    return
                time.sleep(0.01)
                continue
            failures = 0
            t = pylsl.local_clock()   # LSL time at which the frame arrived
            self.frame_number += 1
            self._last_lsl = t
            queued = (self._video.add(frame, self.frame_number, t)
                      if self._video else False)

            result = self._face_mesh.process(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            landmarks = None
            if result.multi_face_landmarks:
                h, w = frame.shape[:2]
                landmarks = np.array(
                    [(p.x * w, p.y * h)
                     for p in result.multi_face_landmarks[0].landmark])
                self.face_frames += 1
                m = self._measure(landmarks, t)
                self._save_blink(self.blinks.update(
                    m['left_ear'], m['right_ear'], t), m)
                self._save_fixation(self.fixations.update(
                    m['gaze_relative_x'], m['gaze_relative_y'], t),
                    'gaze_shift')
            else:
                m = self._no_face()
                self._save_fixation(self.fixations.finish(t), 'face_lost')
                self.blinks.reset()
                self._gaze_history.clear()
                self._previous_gaze = None
            m['blink'] = self.blinks.closed
            m['fixation'] = self.fixations.active
            self.latest = m

            self._data_outlet.push_sample(
                [_finite(m[label]) for label, _ in CHANNELS], timestamp=t)
            self._frames.writerow([
                self.frame_number, f"{t:.6f}", f"{t - self._start_lsl:.6f}",
                int(m['face_detected']), int(m['blink']), int(m['fixation']),
                *[_text(m[name]) for name in MEASURES], int(queued)])
            if self.frame_number % 30 == 0:
                self._frames_file.flush()

            if self.cfg.draw_overlay or self._annotated:
                overlay = self._draw(frame.copy(), landmarks, m)
                with self._overlay_lock:
                    self._overlay = overlay
                if self._annotated:
                    self._annotated.add(overlay, self.frame_number, t)

            if t - self._start_lsl >= next_status:
                next_status += STATUS_EVERY_S
                print(f"{self.frame_number} frames, face in "
                      f"{100 * self.face_frames / self.frame_number:.0f}%, "
                      f"{self.blinks.count} blinks, "
                      f"{self.fixations.count} fixations")

    # ── Features ────────────────────────────────────────────────────────────

    def _measure(self, pts, t):
        left = self._eye_features(pts, LEFT_LIDS_CORNERS, LEFT_IRIS)
        right = self._eye_features(pts, RIGHT_LIDS_CORNERS, RIGHT_IRIS)
        raw = ((left['x'] + right['x']) / 2, (left['y'] + right['y']) / 2)
        self._gaze_history.append(raw)
        gaze = tuple(float(v) for v in np.mean(self._gaze_history, axis=0))

        velocity = 0.0
        if self._previous_gaze:
            previous, previous_t = self._previous_gaze
            if t > previous_t:
                velocity = math.dist(gaze, previous) / (t - previous_t)
        self._previous_gaze = (gaze, t)

        return dict(
            face_detected=True,
            gaze_relative_x_raw=raw[0], gaze_relative_y_raw=raw[1],
            gaze_relative_x=gaze[0], gaze_relative_y=gaze[1],
            left_iris_x=left['iris'][0], left_iris_y=left['iris'][1],
            right_iris_x=right['iris'][0], right_iris_y=right['iris'][1],
            left_iris_diam_proxy=left['iris_proxy'],
            right_iris_diam_proxy=right['iris_proxy'],
            iris_diam_proxy=(left['iris_proxy'] + right['iris_proxy']) / 2,
            left_ear=left['ear'], right_ear=right['ear'],
            avg_ear=(left['ear'] + right['ear']) / 2,
            gaze_velocity_rel_s=velocity)

    @staticmethod
    def _eye_features(pts, lids_corners, iris_indices):
        top, bottom, corner_a, corner_b = pts[lids_corners]
        iris_pts = pts[iris_indices]
        iris = iris_pts.mean(axis=0)
        eye_width = float(np.linalg.norm(corner_a - corner_b))
        x0, x1 = sorted((corner_a[0], corner_b[0]))
        y0, y1 = sorted((top[1], bottom[1]))
        x = (iris[0] - x0) / (x1 - x0) if x1 - x0 > 1 else 0.5
        y = (iris[1] - y0) / (y1 - y0) if y1 - y0 > 1 else 0.5
        return dict(
            iris=iris,
            x=float(np.clip(x, 0, 1)),
            y=float(np.clip(y, 0, 1)),
            ear=(float(np.linalg.norm(top - bottom)) / eye_width
                 if eye_width > 1 else 0.0),
            iris_proxy=(float(np.ptp(iris_pts[:, 0])) / eye_width
                        if eye_width > 1 else math.nan))

    @staticmethod
    def _no_face():
        return dict(dict.fromkeys(MEASURES, math.nan),
                    face_detected=False, blink=False, fixation=False)

    # ── Events ──────────────────────────────────────────────────────────────

    def send_marker(self, code, note=''):
        """Push a marker to LSL and save it with the current frame number."""
        if self._start_lsl is None:
            raise RuntimeError("Call start() before send_marker()")
        t = pylsl.local_clock()
        self._marker_outlet.push_sample([str(code)], timestamp=t)
        m = self.latest
        self._write_event('marker', t, t, m['gaze_relative_x'],
                          m['gaze_relative_y'], code, note)

    def _save_blink(self, blink, m):
        if blink:
            self._write_event('blink', *blink, m['gaze_relative_x'],
                              m['gaze_relative_y'])

    def _save_fixation(self, fixation, note):
        if fixation:
            self._write_event('fixation', *fixation, note=note)

    def _write_event(self, event, onset, offset, x, y, code='', note=''):
        with self._events_lock:
            self._events.writerow([
                event, f"{onset:.6f}", f"{offset:.6f}",
                f"{(offset - onset) * 1000:.1f}", self.frame_number,
                _text(x), _text(y), code, note])
            self._events_file.flush()

    # ── Preview ─────────────────────────────────────────────────────────────

    def preview(self, window='webcam-eye-lsl'):
        """
        Show the newest frame. Call it repeatedly from the main thread, with
        Config(draw_overlay=True). Returns False when the user presses q/Esc.
        """
        with self._overlay_lock:
            overlay = self._overlay
        if overlay is not None:
            cv2.imshow(window, overlay)
        return (cv2.waitKey(10) & 0xFF) not in (ord('q'), 27)

    def _draw(self, frame, pts, m):
        green, red = (0, 255, 0), (0, 0, 255)
        if pts is None:
            cv2.putText(frame, 'NO FACE', (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, red, 2)
            return frame
        for eye, side in ((LEFT_EYE, 'left'), (RIGHT_EYE, 'right')):
            cv2.polylines(frame, [pts[eye].round().astype(np.int32)],
                          True, green, 1)
            centre = (round(m[f'{side}_iris_x']), round(m[f'{side}_iris_y']))
            cv2.circle(frame, centre, 3, (0, 255, 255), -1)
        lines = [
            f"frame {self.frame_number}",
            f"gaze {m['gaze_relative_x']:.2f}, {m['gaze_relative_y']:.2f}",
            f"EAR {m['left_ear']:.2f}, {m['right_ear']:.2f} "
            f"(threshold {self.cfg.ear_threshold:.2f})",
            f"blinks {self.blinks.count}  fixations {self.fixations.count}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (8, 22 + 22 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, green, 1)
        if m['blink']:
            cv2.putText(frame, 'BLINK', (frame.shape[1] - 95, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, red, 2)
        return frame


def _finite(value):
    return float(value) if math.isfinite(value) else 0.0


def _text(value):
    return f"{value:.6f}" if math.isfinite(value) else ''


def main():
    d = Config()
    parser = argparse.ArgumentParser(
        description='Stream webcam eye features to LSL.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add = parser.add_argument
    add('--camera', type=int, default=d.camera, help='camera index')
    add('--width', type=int, default=d.width, help='requested frame width')
    add('--height', type=int, default=d.height, help='requested frame height')
    add('--fps', type=int, default=d.fps, help='requested frame rate')
    add('--duration', type=float, default=0,
        help='seconds to record, 0 = until q, Esc or Ctrl+C')
    add('--id', default=d.recording_id,
        help='recording code used in file names and stream metadata')
    add('--output', default=d.output, help='output folder')
    add('--record-video', action='store_true',
        help='save the original camera video (shows the face)')
    add('--record-annotated', action='store_true',
        help='save the video with landmarks (shows the face)')
    add('--no-preview', action='store_true', help='do not open a window')
    add('--ear-threshold', type=float, default=d.ear_threshold,
        help='eyes count as closed below this eye aspect ratio')
    add('--fixation-dispersion', type=float, default=d.fixation_dispersion,
        help='largest gaze range within a fixation')
    add('--fixation-min-ms', type=float, default=d.fixation_min_ms,
        help='shortest fixation')
    add('--smoothing-frames', type=int, default=d.smoothing_frames,
        help='frames averaged for the gaze, 1 = no smoothing')
    a = parser.parse_args()

    tracker = WebcamEyeTracker(Config(
        camera=a.camera, width=a.width, height=a.height, fps=a.fps,
        recording_id=a.id, output=a.output, record_video=a.record_video,
        record_annotated=a.record_annotated, draw_overlay=not a.no_preview,
        ear_threshold=a.ear_threshold,
        fixation_dispersion=a.fixation_dispersion,
        fixation_min_ms=a.fixation_min_ms,
        smoothing_frames=a.smoothing_frames))
    try:
        tracker.start()
        print("Press q or Esc in the preview, or Ctrl+C here, to stop.")
        begin = time.monotonic()
        while tracker.running:
            if a.duration and time.monotonic() - begin >= a.duration:
                break
            if a.no_preview:
                time.sleep(0.05)
            elif not tracker.preview():
                break
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        sys.exit(f"Error: {error}")
    finally:
        tracker.close()
        if not a.no_preview:
            cv2.destroyAllWindows()
    print(f"Done: {tracker.frame_number} frames, "
          f"{tracker.blinks.count} blinks, "
          f"{tracker.fixations.count} fixations")


if __name__ == '__main__':
    main()
