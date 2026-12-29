"""Print the eye stream live. Start webcam_eye_lsl.py first."""
import pylsl

streams = pylsl.resolve_byprop('name', 'EyeTracking_Data', timeout=10)
if not streams:
    raise SystemExit('Stream EyeTracking_Data not found.')
inlet = pylsl.StreamInlet(streams[0])
print('time        gaze_x gaze_y  EAR  blink face')
while True:
    s, t = inlet.pull_sample()
    print(f'{t:11.3f} {s[0]:6.3f} {s[1]:6.3f} {s[3]:5.3f} {s[4]:4.0f} {s[6]:4.0f}')
