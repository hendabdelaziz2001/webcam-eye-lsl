"""Run the tracker inside another script and send markers."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from webcam_eye_lsl import Config, WebcamEyeTracker

tracker = WebcamEyeTracker(Config(recording_id='P001'))
tracker.start()
try:
    for trial in range(1, 4):
        tracker.send_marker(trial, f'trial {trial} start')
        time.sleep(2)   # your trial goes here
finally:
    tracker.close()
