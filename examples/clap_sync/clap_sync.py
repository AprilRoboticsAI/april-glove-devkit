"""Find the clock offset and drift between the two gloves from the claps in a take, and write a
synced recording beside it.

Run it as ``uv run examples/clap_sync/clap_sync.py recordings/<date>_<time>/recording.mcap``.
Each glove stamps its messages on a clock of its own; clapping both hands together shows on both
gloves at once, so the matched claps give the offset (and, on takes spanning at least 10 minutes,
the drift) to put both gloves on one clock. Writes ``recording_synced.mcap`` beside the recording
with the shifted log times and internal message timestamps.
"""

import argparse
import heapq
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

from april_glove.sync import (
    CLAP_PROBABILITY,
    MIN_CLAP,
    GloveSync,
    clap_candidates,
    clap_scores,
    match_claps,
    read_magnitudes,
)
from mcap.reader import make_reader
from mcap.records import Channel, Message, Schema
from mcap.writer import Writer
from mcap_protobuf.decoder import DecoderFactory

from april_glove_devkit.recording import RecordingError, open_gloves

CLAPS_LISTED = 6


def moved_messages(
    recording: Path, side: str, move: Callable[[int], int] | None
) -> Iterator[tuple[int, Schema, Channel, Message, bytes]]:
    """One glove's messages with their times shifted by ``move`` (or untouched when ``None``)."""
    with recording.open("rb") as stream:
        if move is None:
            reader = make_reader(stream)
            topics = [
                channel.topic
                for channel in reader.get_summary().channels.values()
                if channel.topic.startswith(f"/{side}/")
            ]
            for schema, channel, message in reader.iter_messages(topics=topics):
                yield message.log_time, schema, channel, message, message.data
            return

        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        topics = [
            channel.topic
            for channel in reader.get_summary().channels.values()
            if channel.topic.startswith(f"/{side}/")
        ]
        for schema, channel, message, decoded in reader.iter_decoded_messages(topics=topics):
            # Calibrations are written once, at time 0.
            if message.log_time == 0:
                yield 0, schema, channel, message, message.data
                continue
            t_ns = move(message.log_time)
            fields = decoded.DESCRIPTOR.fields_by_name
            if "timestamp" in fields:
                decoded.timestamp.FromNanoseconds(t_ns)
            if "timestamp_us" in fields:
                decoded.timestamp_us[:] = [
                    round(move(t_us * 1000) / 1000) for t_us in decoded.timestamp_us
                ]
            if "device_timestamp_s" in fields:
                decoded.device_timestamp_s = t_ns / 1e9
            yield t_ns, schema, channel, message, decoded.SerializeToString()


def write_synced(recording: Path, sync: GloveSync, output: Path) -> None:
    """Write both gloves on one shared clock, interleaved by log time."""
    # If the right glove started before the left, shift both forward so no log time is negative.
    base_ns = max(0, -sync.to_left_ns(0))
    moves: dict[str, Callable[[int], int] | None] = {
        "left": (lambda t_ns: t_ns + base_ns) if base_ns else None,
        "right": lambda t_ns: max(0, sync.to_left_ns(t_ns) + base_ns),
    }
    partial = output.with_name(output.name + ".partial")
    try:
        with recording.open("rb") as source, partial.open("wb") as target:
            reader = make_reader(source)
            writer = Writer(target)
            writer.start()
            schemas: dict[int, int] = {}
            channels: dict[int, int] = {}
            streams = [moved_messages(recording, side, move) for side, move in moves.items()]
            for t_ns, schema, channel, message, data in heapq.merge(
                *streams, key=lambda row: row[0]
            ):
                if schema.id not in schemas:
                    schemas[schema.id] = writer.register_schema(
                        schema.name, schema.encoding, schema.data
                    )
                if channel.id not in channels:
                    channels[channel.id] = writer.register_channel(
                        channel.topic,
                        channel.message_encoding,
                        schemas[schema.id],
                        channel.metadata,
                    )
                writer.add_message(
                    channels[channel.id], t_ns, data, message.publish_time, message.sequence
                )
            for record in reader.iter_metadata():
                writer.add_metadata(record.name, record.metadata)
            writer.finish()
        partial.rename(output)
    finally:
        partial.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Align the right glove's clock to the left glove's from the claps in a take."
    )
    parser.add_argument("recording", type=Path, help="an offloaded recording (.mcap)")
    recording = parser.parse_args().recording
    try:
        devices = open_gloves(recording)
    except RecordingError as error:
        sys.exit(str(error))

    sides = list(devices)
    series = read_magnitudes(recording)
    scores = {side: clap_scores(series, side) for side in sides}
    candidates = {
        side: clap_candidates(series, side, score) if score else []
        for side, score in scores.items()
    }
    for side in sides:
        found = [c for c in candidates[side] if c.probability >= CLAP_PROBABILITY]
        times = [f"{c.t_ns / 1e9:.2f}" for c in found[:CLAPS_LISTED]]
        if len(found) > CLAPS_LISTED:
            times.append("…")
        where = f", at {', '.join(times)} s of its own clock" if times else ""
        print(f"claps, {side:5}    {len(found)}{where}")

    if len(sides) < 2:
        sys.exit("one glove alone: nothing to sync")

    matched = match_claps(candidates.get("left", []), candidates.get("right", []))
    sure = f", confidence {matched.confidence:.2f}" if matched.claps else ""
    print(f"claps matched   {matched.clap_count}{sure}")
    if matched.sync is None:
        sys.exit(
            f"fewer than {MIN_CLAP} claps matched on both gloves; "
            "clap twice, hard, at the start of a take"
        )

    sync = matched.sync
    fitted = sync.skew_source == "fit"
    drift = f"{sync.skew_ppm:+.1f} ppm" if fitted else f"not fitted ({sync.skew_source})"
    print(f"offset          {sync.offset_s:+.4f} s, added to the right glove's clock")
    print(f"drift           {drift}")
    print(f"residual        {sync.residual_ms:.1f} ms")

    output = recording.with_name("recording_synced.mcap")
    write_synced(recording, sync, output)
    print(f"wrote           {output}")


if __name__ == "__main__":
    main()
