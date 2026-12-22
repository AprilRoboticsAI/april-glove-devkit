# Fusing finger IMUs with head-camera tracking

```bash
uv run examples/fused/fused.py <recording.mcap> <april_processed.mcap> [-o OUT.mcap]
```

Fuses a head camera's view of the hands with the 12 finger IMUs on each glove as one factor
graph per hand over the whole recording, and writes `<recording>.fused.mcap` (or `-o OUT.mcap`).

## Sample data

```bash
uvx --from huggingface_hub hf download aprilrobotics/devkit-sample \
  --repo-type dataset --include "devkit-fuse-demo/*" --local-dir samples
uv run examples/fused/fused.py \
  samples/devkit-fuse-demo/recording.mcap samples/devkit-fuse-demo/april_processed.mcap
```

## What it reads

`recording.mcap` is an offloaded glove recording whose times are already on the head camera's
clock (see [`examples/sync/sync.py`](../sync/sync.py)):

| Topic | What |
| --- | --- |
| `/<side>/glove-imu/sflp` | the 12 finger IMUs' on-chip orientations |
| `/<side>/calibration/bone_to_imu` | how each IMU sits on its bone |

`april_processed.mcap` holds what the head camera gives, in JSON, each message at the time of
its picture (poses are 4×4 matrices in metres):

| Topic | What |
| --- | --- |
| `/head/pose` | `T`: the camera in a world whose `z` points up |
| `/hand/<side>/cuff_pose_cam` | `T`: the cuff in the camera |
| `/hand/<side>/vision/cam0/view` | `keypoints_cam` (21×3, m), `keypoints_2d` (21×2, undistorted px), `occluded` (21 flags) |
| `/hand/<side>/vision/cam0/mask` | hand mask in the same picture (`origin`, `size`, run-length `counts`); keypoints off it are left out |

[`examples/keypoints/keypoints.py`](../keypoints/) writes the three `/hand/<side>/` topics from the
head camera's video.

`/head/pose` comes from SLAM, which the kit does not provide: the implementation is left to you.
Write the poses to the same file. For reference, our own SLAM uses stereo cameras and an IMU, and
its usual position error is 5 mm, benchmarked against motion capture.

## The method

A finger IMU knows how it turns and which way is up, but not its heading, and it drifts. The
camera sees the hand only now and then, and poorly in depth.

The unknowns are, at each knot (every camera view, and `KNOT_S` apart where there is none):

- `C[k, i]` — the rotation correcting IMU `i`'s own orientation, in the world
- `d[k]` — how far the wrist has slid from its mean place in the cuff

and, constant over the recording: each bone's mounting on its IMU, each bone's length over the
camera's median for it, and the wrist's mean place in the cuff.

The factors:

- **drift** — `C` changes slowly between knots (the IMU's own error)
- **gravity** — `C` keeps the vertical
- **slide** — `d` is small, and forgets itself in `SLIDE_TAU_S`
- **ray** — each visible keypoint lies on its camera ray
- **direction** — each finger bone points as the camera's 3D keypoints say
- **joint** — a knuckle does not twist; the other joints are hinges
- **prior** — mountings as calibrated, lengths near the camera's, the wrist in the cuff

Knots are linked to their neighbours only, so each Gauss-Newton step is one sweep along the
recording (`solve`).
