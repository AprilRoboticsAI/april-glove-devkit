# Rendering hand pressure video

```bash
uv run examples/tactile_processing/tactile_processing.py recordings/<date>_<time>/recording.mcap
```

Draws each glove's pressure mat onto a picture of the hand for every frame of the wrist camera
in an offloaded take (see [docs/offload.md](../../docs/offload.md)), and writes `tactile.mcap`
beside the input recording.

## What it writes

| Topic | Message | What |
| --- | --- | --- |
| `/<side>/pressure/hand` | `foxglove.CompressedVideo` (H.264) | the pressure drawn on the hand, one frame per wrist-camera frame |
| `/<side>/pressure/pa` | `foxglove.RawImage` (`32FC1`, 16×16) | pressure converted to pascals (Pa) for 16-bit (`mono16`) recordings |

On the hand (drawn from the back), a 16-bit recording shows its contacts. A taxel is in contact
from 6 kPa above its resting level, or from 3 kPa beside one that is; the others are grey. The
colour ramp ends at 54 kPa with `gamma = 0.5`. `/<side>/pressure/pa` holds every reading.

An ellipse goes around each group of adjacent taxels in contact, with the group's force in newtons
and grams: the sum of each taxel's pressure above rest times the skin area it covers. Bending the
hand presses the mat too, and this is not corrected for, so a small contact can appear where
nothing touches, mostly at the edges of the palm.

## Visualizing

Open `tactile.mcap` together with `recording.mcap` (or `recording_synced.mcap`) in Foxglove and
import [assets/foxglove-layout.json](../../assets/foxglove-layout.json).

`tactile.mcap` carries the log times of the recording it was made from. To play it in step with
`recording_synced.mcap`, run [`clap_sync.py`](../clap_sync/clap_sync.py) first and pass
`recording_synced.mcap` here.

See [Pressure format](../../docs/recording-format.md#pressure-sidepressureimage) for the wire
grid layout and tactile gain calibration.
