# webcam-eye-lsl

Streams eye features from an ordinary webcam to the
[Lab Streaming Layer (LSL)](https://github.com/sccn/labstreaminglayer), so they can be recorded together with EEG,
ECG or any other LSL stream. Face landmarks come from
[MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe) with iris refinement.

For each camera frame it gives the relative gaze, eye aspect ratio (EAR), blink state, fixation state and an
iris-size proxy. It needs no calibration, and no video is saved unless you ask for it.

## Before you use it

- **The gaze is relative, not screen gaze.** The values say where the iris sits inside the eye, from 0 to 1. They
  change with head movement and do not tell you which point on the screen a person looked at.
- **The iris proxy is not pupil size.** Do not use it for pupillometry.
- **Vertical gaze depends on the eyelids**, so it is unreliable around blinks.
- **Fixations are computed from the relative gaze** at webcam frame rate. They are not comparable with those of a
  research eye tracker.
- **Timestamps mark when a frame reached the computer**, which is later than when it was exposed. The delay depends
  on the camera. If timing matters, measure it on your own setup.
- Gaze accuracy has not been tested against a reference eye tracker.

## Install

Python 3.9 to 3.11 (tested with 3.10 on Windows 11).

```
pip install -r requirements.txt
```

## Run

```
python webcam_eye_lsl.py
```

A preview opens; press `q` or `Esc` to stop. The two LSL streams can now be recorded with
[LabRecorder](https://github.com/labstreaminglayer/App-LabRecorder), or watched live with
`python examples/read_stream.py`.

Common options (`--help` lists all of them):

```
python webcam_eye_lsl.py --camera 1 --duration 60 --id P001 --output recordings
python webcam_eye_lsl.py --ear-threshold 0.18
python webcam_eye_lsl.py --record-video --no-preview
```

The EAR threshold (default 0.15) suits some eyes better than others. Watch the EAR in the preview with the eyes open
and closed, and set the threshold between the two.

To run it inside your own experiment and send event markers, see `examples/use_in_experiment.py`.

## LSL streams

`EyeTracking_Data`: 8 channels, float32, one sample per frame.

| Channel | Name | Meaning |
|---|---|---|
| 0 | `gaze_relative_x` | horizontal iris position in the eye, 0-1, mean of both eyes |
| 1 | `gaze_relative_y` | vertical iris position in the eye, 0-1, mean of both eyes |
| 2 | `iris_diam_proxy` | iris width / eye width |
| 3 | `avg_ear` | eye aspect ratio, mean of both eyes |
| 4 | `blink` | 1 while both eyes are below the EAR threshold, however long |
| 5 | `fixation` | 1 during a fixation of the relative gaze |
| 6 | `face_detected` | 1 if a face was found |
| 7 | `gaze_velocity_rel_s` | change in relative gaze per second |

When no face is found, the other channels are 0. Keep only samples with `face_detected` = 1 before analysis.

`EyeTrackingMarkers`: string markers sent with `send_marker()`.

## Files

| File | Content |
|---|---|
| `*_frames.csv` | all features of every frame, with LSL time; empty cells when no face was found |
| `*_events.csv` | blinks (40-500 ms), fixations (at least 100 ms) and markers, with LSL onset and offset |
| `*_video.mp4` | original video, only with `--record-video` |
| `*_video_frames.csv` | LSL time of each frame in the video |
| `*_annotated.mp4` | video with landmarks, only with `--record-annotated` |

**Privacy:** videos show the participant's face. Use a code for `--id`, never a name, and record video only with
consent. `.gitignore` keeps recordings out of the repository.

## Tests

`pip install pytest`, then `pytest`. The tests check the blink and fixation detectors and need no camera.

## Origin

The tool was developed for the [SIRR paradigm](https://github.com/hendabdelaziz2001/SIRR-Paradigm) at the Human
Centered Mechatronics (HCM) Lab, Ain Shams University. That repository keeps the version used for data collection;
this one is a cleaned-up standalone version with the same feature calculations and default thresholds.

## License

MIT, see `LICENSE`.
