# <a href="https://aprilrobotics.ai"><img src="assets/april-logo.svg" alt="April Robotics" width="32" height="32" align="absmiddle"></a> april-glove-devkit

The developer kit for the April Glove by [April Robotics](https://aprilrobotics.ai): tools,
examples, and format docs for offloading, synchronizing, and working with April Glove MCAP
recordings.

Requires [uv](https://docs.astral.sh/uv/) (Python 3.11+). Run all commands from this folder.

## Quick Start

A first look with the gloves alone: record a take, copy it to your computer, and view the wrist
cameras and the hand pressure in [Foxglove](https://foxglove.dev). No head camera or graphics card
needed.

Follow **[docs/quick-start.md](docs/quick-start.md)**.

## Full Pipeline

For production recordings, and to get the most out of the gloves: both hands' keypoints and bone
rotations at 60 Hz, placed in the world. You need a calibrated head camera, an NVIDIA graphics card,
and a head SLAM of your own.

```mermaid
flowchart LR
    gloves[Gloves] --> sync[Sync the clocks<br>sync.py]
    camera[Head camera] --> sync
    camera --> keypoints[Find the hands<br>keypoints.py]
    camera --> slam[Head SLAM<br>your own]
    sync --> fused[Fuse<br>fused.py]
    keypoints --> fused
    slam --> fused
    fused --> hands[Both hands<br>in the world]
```

Follow **[docs/full-pipeline.md](docs/full-pipeline.md)**.
[docs/recording-procedure.pdf](docs/recording-procedure.pdf) is a one-page sheet to have at hand
while recording a take with a head camera.

## Offload Recordings from the Gloves

Use this command to copy a take from the gloves' SD cards to your computer:

```bash
uv run april-glove offload
```

It asks for the cards one after the other, takes the newest take on each, and writes:

```
recordings/<date>_<time>/
  left.mcap         the left glove
  right.mcap        the right glove
  recording.mcap    both gloves, written once the second card is read
```

See [docs/offload.md](docs/offload.md) for single-glove offloads, older sessions, platform notes
and troubleshooting, [docs/sd-card.md](docs/sd-card.md) for what a glove writes to its card,
and [docs/recording-format.md](docs/recording-format.md) for every topic, field, calibration,
and timestamp convention.

## Examples

Use these scripts to process a take after the offload:

| Example | Command & what it does |
| --- | --- |
| [`examples/sync/`](examples/sync/) | `uv run examples/sync/sync.py <recording.mcap> <head_camera.mcap>` — syncs each glove to a head camera from cuff markers; the preferred way when an external camera sees the cuffs |
| [`examples/keypoints/`](examples/keypoints/) | `uv run examples/keypoints/keypoints.py <head_camera.mcap>` — finds the hands' keypoints in a head camera's video, for `fused.py`; needs an NVIDIA graphics card |
| [`examples/fused/`](examples/fused/) | `uv run examples/fused/fused.py <recording.mcap> <april_processed.mcap>` — fuses the 12 finger IMUs with head-camera tracking into `recording.fused.mcap` |
| [`examples/tactile_processing/`](examples/tactile_processing/) | `uv run examples/tactile_processing/tactile_processing.py <recording.mcap>` — writes hand pressure video and Pa frames to `tactile.mcap` |
| [`examples/clap_sync/`](examples/clap_sync/) | `uv run examples/clap_sync/clap_sync.py <recording.mcap>` — aligns the right glove's clock to the left from claps and writes `recording_synced.mcap`; for takes without an external camera |

Sample recordings for `sync.py` (`devkit-sync-demo`) and `fused.py` (`devkit-fuse-demo`) are on
[aprilrobotics/devkit-sample](https://huggingface.co/datasets/aprilrobotics/devkit-sample):

```bash
uvx --from huggingface_hub hf download aprilrobotics/devkit-sample \
  --repo-type dataset --include "devkit-sync-demo/*" --local-dir samples
```
