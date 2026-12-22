# Syncing a glove to your camera

```bash
uv run examples/sync/sync.py recordings/<date>_<time>/recording.mcap head_camera.mcap
```

prints how each glove's clock relates to the clock of a head camera that sees the markers on
the cuffs. It takes the gloves' offloaded recording and the camera's, and only reads them.

## Sample data

```bash
uvx --from huggingface_hub hf download aprilrobotics/devkit-sample \
  --repo-type dataset --include "devkit-sync-demo/*" --local-dir samples
uv run examples/sync/sync.py samples/devkit-sync-demo/recording.mcap samples/devkit-sync-demo/head_camera.mcap
```

`devkit-sync-demo/recording.mcap` is a regular unsynced glove recording, and `head_camera.mcap`
holds the raw head video and its intrinsics. `examples/fused/fused.py` has a sample of its own,
`devkit-fuse-demo`.

## The method

A glove and a camera each count time on their own clock. Both see the wrist turn: the camera
from the markers on the cuff, the glove from the gyroscope on the same cuff. The script shifts
one speed of turning against the other and keeps the shift at which they agree best.

Only the speed is compared, so it does not matter how the gyroscope sits on the cuff, or where
the camera is. It does matter that the camera hardly turns itself: a head that turns adds its
own motion to what the camera sees. Over a take, wrists turn much more than heads, and the match
stands out.

## What it reads

From the head camera's file:

| Topic | Message | What |
| --- | --- | --- |
| `/ego/camera/0` | `foxglove.CompressedVideo` | the camera's video in any `format` of that message (`h264`, `h265`, `vp9`, `av1`), one frame per message, without B-frames |
| `/ego/camera/0/intrinsics` | `foxglove.CameraCalibration` | its intrinsics, `kannala_brandt` or `plumb_bob` |

From the gloves' recording:

| Topic | Message | What |
| --- | --- | --- |
| `/<side>/wrist-imu/raw` | `glove.WristRawImu` | the [cuff IMU](../../docs/recording-format.md#cuff-imu-sidewrist-imuraw) |
| `/<side>/calibration/cuff` | `glove.CuffCalibration` | the [cuff's markers](../../docs/recording-format.md#cuff-markers-sidecalibrationcuff), of the family `custom aruco 3x3` |

Write the head camera's file from your own camera, with its frames at the log times of the camera's
clock. That clock can start at another time than the gloves'.

Two markers of a cuff have to show in a picture to give its rotation. The script searches every
third frame of the video; `--every 1` searches them all. A take of 16 minutes in full HD
takes 5 to 10 minutes on a laptop with 4 cores.

## What it prints

For each glove:

- **offset** and **drift:** they turn a time of the glove into the camera's, in seconds:
  `t_camera = t_glove + offset + drift × t_glove`. The drift is printed in parts per million, so
  divide it by a million first.
- **residual:** how far the offsets of ten parts of the take lie from that line.
- **correlation:** how well the two speeds agree, up to 1. Below 0.5 no clock is given.

## What the take needs

- **At least a minute** with the wrist in view and moving. A still wrist has no speed to compare.
- **At least 10 minutes for the drift.** On a shorter take only the offset is given. It holds for
  the take as a whole.

## Without the markers

`fit_clock` in [`sync.py`](sync.py) takes a `Track`, the wrist's rotation in
the camera's frame at each time, from any source. With a hand tracker of your own, build a
`Track` from its wrist and call it with the glove's `Gyro`:

- Give each rotation the time of the picture it was seen in, not the time it was computed at.
- Leave out the pictures in which the wrist is not seen, rather than repeat the last rotation.
- Poses have to come at least every 0.2 s. Smoothing that looks only at the past makes the track
  late, and the offset with it.
