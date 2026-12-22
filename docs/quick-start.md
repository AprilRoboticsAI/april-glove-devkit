# Quick start, without a head camera

From putting on the gloves to viewing the wrist cameras and the hand pressure. For production
recordings, use a head camera: see [recording-procedure.pdf](recording-procedure.pdf), which also
shows how to put the gloves on and what each LED colour means.

## 1. Record

1. Connect each glove to a USB power bank. The LED on the palm board, on the back of the hand, is
   red for a few seconds while the glove starts. Wait until it turns white: the glove is ready.
2. Hold the button on each glove's palm board for about a second, then let go. Both LEDs turn
   green: the gloves are recording. A quick tap does nothing.
3. Once both LEDs are green, clap your hands twice, cleanly.
4. Do your task. If the take lasts longer than 10 minutes, clap twice again before you stop.
5. Hold each button for about a second again, then let go. Both LEDs turn from green to white.
6. Unplug the gloves only now that both LEDs are white. Do not cut the power while an LED is green.

## 2. Copy to the computer

```bash
uv run april-glove offload
```

Insert the gloves' SD cards one after the other, as the command asks. The take is saved in
`recordings/<date>_<time>/recording.mcap`. If something goes wrong, see
[Offloading a take](offload.md#troubleshooting).

## 3. Put both gloves on one clock

```bash
uv run examples/clap_sync/clap_sync.py recordings/<date>_<time>/recording.mcap
```

Each glove counts time on its own clock. The [clap sync](../examples/clap_sync/) aligns them from
your claps and writes `recording_synced.mcap` beside the recording.

Without claps, or with one glove only, skip this step and use `recording.mcap` (for one glove,
`left.mcap` or `right.mcap`) below. Everything still works, but the left and the right glove are
not in sync with each other.

## 4. Process the hand pressure

```bash
uv run examples/tactile_processing/tactile_processing.py recordings/<date>_<time>/recording_synced.mcap
```

The [tactile processing](../examples/tactile_processing/) writes `tactile.mcap`: the pressure drawn
on a picture of each hand, and the pressure in pascals. It keeps the times of the recording it
reads, so run it after the clap sync, on the file you want to view.

## 5. View

Open `recording_synced.mcap` and `tactile.mcap` together in [Foxglove](https://foxglove.dev) and
import [`assets/foxglove-layout.json`](../assets/foxglove-layout.json). It shows the wrist cameras
and the hand pressure of both gloves side by side.

To read the recording in your own code, see [What a recording holds](recording-format.md).
