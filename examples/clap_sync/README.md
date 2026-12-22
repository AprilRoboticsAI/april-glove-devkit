# Syncing the two gloves from claps

```bash
uv run examples/clap_sync/clap_sync.py recordings/<date>_<time>/recording.mcap
```

Aligns the right glove's clock to the left glove's from the claps in an offloaded take (see
[docs/offload.md](../../docs/offload.md)), and writes `recording_synced.mcap` beside the input
recording.

If an external camera sees the cuffs, prefer [`examples/sync/`](../sync/): it syncs each glove to
the camera from the cuff markers, without claps.

## How it works

Each glove stamps its messages on its own clock. Clapping both hands together produces a sharp
spike at the same instant across the cuff IMU, finger IMUs, and pressure mat on both gloves.
The script matches those claps to find the clock offset—and, on takes spanning at least 10
minutes, the linear drift—then writes `recording_synced.mcap` with the right glove's log times
and internal message timestamps shifted onto the left glove's clock.

## What the take needs

- **At least two claps** on both gloves (clap twice, cleanly, right after starting a take).
- **Two more claps after 10 minutes** if you want the drift fitted in addition to the offset.

See [Synchronising the two gloves](../../docs/recording-format.md#synchronising-the-two-gloves)
for the timestamp conventions.
