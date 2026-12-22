# Hand keypoints from your head camera

```bash
uv run examples/keypoints/keypoints.py head_camera.mcap
```

finds both hands in the video of a head camera that sees the gloves and the markers on the
cuffs, and writes `head_camera.keypoints.mcap`. With the head's pose added, that is the file
[`examples/fused/fused.py`](../fused/fused.py) reads.

## The method

1. **Cuffs, in every frame:** the markers give each cuff's pose in the camera.
2. **Gloves, in every tenth frame:** SAM3 masks what looks like a "beige glove" or a "white
   glove".
3. **Sides:** the cuffs tell which glove is the left hand and which the right, and leave out
   other people's. The mask gives a box around the hand.
4. **Keypoints:** EgoHand estimates 21 keypoints in each box, in 2D and 3D, and how likely the
   camera sees each one.

A hand gets keypoints only where its cuff was seen in the last 0.3 s.

## What it reads

From the head camera's file, the same topics as
[`examples/sync/sync.py`](../sync/README.md#what-it-reads): `/ego/camera/0` and `/ego/camera/0/intrinsics`. The camera has to be a fisheye
(`kannala_brandt`).

Where the markers sit on the cuffs is built in, as the average of measured cuffs with 32 mm
markers. `--recording recording.mcap` takes it from the gloves' recording instead, as
[measured on your own cuffs](../../docs/recording-format.md#cuff-markers-sidecalibrationcuff). Use
it when you have the recording: the average places a cuff about 3 mm off. Only
`/<side>/calibration/cuff` is read, so the clocks of the gloves and the camera do not matter here;
`fused.py` needs them [synced](../sync/README.md).

## What it writes

JSON messages, each at the log time of its frame:

| Topic | What |
| --- | --- |
| `/hand/<side>/cuff_pose_cam` | `T`: the cuff in the camera, a 4 × 4 matrix in metres |
| `/hand/<side>/vision/cam0/mask` | the glove's mask: `origin` and `size` of its box, `counts`: its runs row by row, off the glove first |
| `/hand/<side>/vision/cam0/view` | the hand, below |

| Field of the view | Meaning |
| --- | --- |
| `keypoints_cam` | 21 × 3, in metres in the camera's frame |
| `keypoints_2d` | 21 × 2, in pixels |
| `keypoint_confidence` | 21, how likely the camera sees each keypoint |
| `occluded` | 21 flags, those below 0.5 |
| `score`, `bbox` | SAM3's score of the glove, and the mask's box: `x0`, `y0`, `x1`, `y1` |

The keypoints are the wrist, then each finger from base to tip, thumb first.

The mask, `bbox` and `keypoints_2d` are in the picture with the lens distortion taken out
(`april_glove.vision.rectify.rectify_image`). To draw on the video as recorded, project
`keypoints_cam` with `cv2.fisheye.projectPoints` and the camera's own `K` and `D`.

`fused.py` also needs `/head/pose`, the camera in a world whose z points up, from your own SLAM.
Write it to the same file, a message for each frame, at the frame's log time.

## What it needs

- **Linux on x86-64 with an NVIDIA graphics card** and a driver for CUDA 12.8. It was run on an
  L4 with 24 GB. `uv run` puts PyTorch and both models in an environment of the script's own; the
  rest of the kit does not need them.
- **SAM3's weights** (3.5 GB). Ask for access at
  [facebook/sam3](https://huggingface.co/facebook/sam3), then log in with
  `uvx --from huggingface_hub hf auth login`. The script downloads them.
- **EgoHand's weights** (3.6 GB), trained further on the gloves:
  [aprilrobotics/april-soma-3d](https://huggingface.co/aprilrobotics/april-soma-3d). The script
  downloads them. NVIDIA's own weights place the wrist of a gloved hand 42 to 75 mm too close to
  the camera.
- **Time:** on the L4, a minute of video at 30 frames a second takes about two.

## Licences

| What | Licence |
| --- | --- |
| [SAM3](https://github.com/facebookresearch/sam3), code and weights | Meta's SAM License: commercial use allowed, with conditions |
| [EgoHand](https://github.com/NVIDIA/IsaacCapture), code | OpenMDW-1.1 |
| [DINOv3](https://github.com/facebookresearch/dinov3), the code of EgoHand's backbone | Meta's DINOv3 License |
| [EgoHand's weights for the gloves](https://huggingface.co/aprilrobotics/april-soma-3d) | OpenMDW-1.1 |
| [SOMA-X](https://huggingface.co/nvidia/SOMA-X), the hand model EgoHand poses | Apache-2.0 |

## Another camera or glove

- **Another lens:** `read_camera` takes a fisheye. For a pinhole camera, replace the functions of
  `april_glove.vision.rectify` with your own undistortion, and give `detect_cuffs` a `D` of `None`
  on undistorted pictures.
- **Another glove colour:** change `PROMPTS`. Ask for the glove by its colour: "glove" alone also
  finds other people's, and two things named in one prompt are read as one phrase.
- **No markers in view:** the cuffs' poses tell the hands apart, so give `find_hands` poses from
  another tracker.
