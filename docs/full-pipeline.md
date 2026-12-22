# The full pipeline: from a take to fused hands

How to get from a recording with a head camera to both hands' keypoints in the world. The kit has a
script for every step except head SLAM, which you bring.

```mermaid
flowchart TD
    take([Take]) --> gloves[recording.mcap<br>both gloves]
    take --> video[head_camera.mcap<br>video and intrinsics]
    gloves --> sync[Sync the clocks<br>sync.py]
    video --> sync
    video --> keypoints[Find the hands<br>keypoints.py]
    video --> slam[Head SLAM<br>your own]
    sync --> fused[Fuse<br>fused.py]
    keypoints --> fused
    slam --> fused
    fused --> out([recording_camera_clock.fused.mcap])
```

Steps 2, 3 and 4 do not need each other's results. Run them in any order, or at the same time.

## 1. Record and offload

Follow [recording-procedure.pdf](recording-procedure.pdf), with the head camera. Then copy the gloves'
cards:

```bash
uv run april-glove offload
```

This writes `recordings/<date>_<time>/recording.mcap`. Write the camera's video and intrinsics to
`head_camera.mcap` beside it, with [these topics](../examples/sync/README.md#what-it-reads). The
commands below run in the kit's folder and use:

```bash
TAKE=recordings/<date>_<time>
```

## 2. Sync the clocks

Each glove and the camera count time on their own clock. The markers on the cuffs relate them:

```bash
uv run examples/sync/sync.py $TAKE/recording.mcap $TAKE/head_camera.mcap
```

This prints an offset for each glove, and on takes of at least 10 minutes a drift. Use them to write
`recording_camera_clock.mcap`, with every time of a glove moved to the camera's clock:

`t_camera = t_glove + offset + drift × t_glove`, with the printed drift (ppm) divided by a million

Move the log times **and the stamps inside the messages**. `fused.py` reads the finger IMUs'
`timestamp_us`: if only the log times are moved, it runs without an error and gives wrong hands.
Leave the calibrations, at log time 0, where they are.

## 3. Find the hands in the video

Needs an NVIDIA graphics card and [two models' weights](../examples/keypoints/README.md#what-it-needs).

```bash
uv run examples/keypoints/keypoints.py $TAKE/head_camera.mcap --recording $TAKE/recording.mcap
```

This finds the cuffs in every frame and 21 keypoints a hand in every tenth, and writes
`head_camera.keypoints.mcap`. It takes only the cuffs' measured markers from the gloves' recording,
so it need not be synced.

## 4. Track the head

Fusion needs the camera's pose in the world, from a SLAM of your own. Write it to `head_pose.mcap`:

- topic `/head/pose`, in JSON: `{"T": [[…], […], […], […]]}`, the 4 × 4 matrix from the camera to a
  world whose z points up, in metres
- a message for each video frame, **at exactly the frame's log time**; hands in frames without one
  are left out

## 5. Fuse

Put the keypoints and the head's pose into one file, with Foxglove's
[`mcap`](https://github.com/foxglove/mcap/releases) tool, then fuse them with the gloves:

```bash
mcap merge $TAKE/head_camera.keypoints.mcap $TAKE/head_pose.mcap -o $TAKE/april_processed.mcap
uv run examples/fused/fused.py $TAKE/recording_camera_clock.mcap $TAKE/april_processed.mcap
```

## What you get

`recording_camera_clock.fused.mcap`, on the camera's clock. The hands come at 60 Hz, also between the
frames in which the camera sees them:

| Topic | What |
| --- | --- |
| `/hand/<side>/fused_keypoints` | 21 keypoints in the wrist's frame, in metres: each finger from tip to base, thumb first, then the wrist |
| `/hand/<side>/fused_bone_rotations` | the rotation of 12 bones in the wrist's frame, as `x`, `y`, `z`, `w` |
| `/hand/<side>/fused_wrist_pose_cuff` | `T`: the wrist in the cuff |
| `/hand/<side>/cuff_track` | `T`: the cuff in the camera |
| `/head/pose` | `T`: the camera in the world |
| `/tf`, `/hand/<side>/fused/scene` | the same, for Foxglove |

A keypoint in the world is `T_head · T_cuff · T_wrist · p`, each pose taken at the keypoint's time.
The wrist has no pose where the cuff is out of view for more than 0.2 s.

## Try it without a recording

The [fusion sample](../examples/fused/README.md#sample-data) holds steps 2 to 4 already done, so
step 5 runs on it without a camera, a SLAM or a graphics card.
