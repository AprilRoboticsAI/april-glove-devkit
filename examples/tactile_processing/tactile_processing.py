"""Each glove's pressure drawn on the hand, as a video to play beside the recording.

Run it as:

    uv run examples/tactile_processing/tactile_processing.py recordings/<date>_<time>/recording.mcap

It writes ``tactile.mcap`` beside the recording, with ``/<side>/pressure/hand``: a picture
of the hand for every frame of the glove's wrist camera, at the frame's log time, as H.264
video. For 16-bit recordings the picture circles each contact with its force, and it also writes
``/<side>/pressure/pa`` (``foxglove.RawImage``, ``32FC1``) with each 16x16 pressure frame converted
to pascals (Pa). Opened in Foxglove together with the recording, it plays in step with the camera.
"""

import argparse
import sys
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from april_glove.tactile import frames, pressure, tare, taxel_map
from april_glove.tactile.blobs import BlobRenderer
from april_glove.tactile.contact_renderer import ContactRenderer
from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
from foxglove_schemas_protobuf.RawImage_pb2 import RawImage
from mcap.reader import make_reader
from mcap_protobuf.writer import Writer

from april_glove_devkit.recording import RecordingError, open_gloves, read_tactile_calibrations

CAMERA_RATE = 30
# Seeking in Foxglove starts at a keyframe: one a second.
KEYFRAME_INTERVAL = CAMERA_RATE


def _make_processors(
    versions: dict[str, str | None],
    calibrations: dict[str, pressure.TactileCalibration],
) -> dict[str, pressure.PressureProcessor]:
    return {
        side: pressure.PressureProcessor(
            side=side, version=version, calibration=calibrations.get(side)
        )
        for side, version in versions.items()
        if taxel_map.known(version)
    }


def decode_cells(
    payload: bytes,
    side: str,
    log_time: int,
    processors: dict[str, pressure.PressureProcessor],
    last_time: dict[str, int],
) -> tuple[np.ndarray, bool]:
    """One frame's cells in wire order and whether 16-bit Pa processing ran."""
    frame = frames.decode_frame(payload)
    counts = frame.counts
    processor = processors.get(side)
    if counts.dtype == np.uint16 and processor is not None:
        dt = 0.0 if side not in last_time else (log_time - last_time[side]) / 1e9
        last_time[side] = log_time
        return processor.process(counts, dt), True
    return frame.levels, False


def resting_levels(
    recording: Path,
    versions: dict[str, str | None],
    calibrations: dict[str, pressure.TactileCalibration],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, bool],
    dict[str, tuple[list[int], list[np.ndarray]]],
]:
    """What each cell of each glove reads untouched: its tenth percentile over the take.

    For 16-bit recordings, also returns the computed Pa frames ``(times_ns, cells)`` per side so
    the second pass does not re-decode or re-run ``PressureProcessor``.
    """
    histograms: dict[str, np.ndarray] = {}
    pa_frames: dict[str, tuple[list[int], list[np.ndarray]]] = {}
    processed: dict[str, bool] = {}
    processors = _make_processors(versions, calibrations)
    last_time: dict[str, int] = {}
    with recording.open("rb") as stream:
        topics = list(frames.PRESSURE_TOPICS)
        reader = make_reader(stream)
        for _, channel, message in reader.iter_messages(topics=topics):
            side = frames.pressure_side(channel.topic)
            cells, is_pa = decode_cells(message.data, side, message.log_time, processors, last_time)
            processed[side] = is_pa
            if is_pa:
                times, samples = pa_frames.setdefault(side, ([], []))
                times.append(message.log_time)
                samples.append(cells)
            else:
                histogram = histograms.setdefault(side, np.zeros((cells.size, 256), dtype=np.int64))
                histogram[np.arange(cells.size), cells] += 1
    rest: dict[str, np.ndarray] = {
        side: np.rint(tare.p10(h)).astype(np.uint8) for side, h in histograms.items()
    }
    for side, (_, samples) in pa_frames.items():
        rest[side] = np.percentile(np.asarray(samples, dtype=np.float32), 10, axis=0).astype(
            np.float32
        )
    return rest, processed, pa_frames


def h264_encoder(width: int, height: int) -> av.VideoCodecContext:
    """An encoder whose every frame comes out at once, as Foxglove plays it: no B-frames,
    and the stream's parameters repeated at each keyframe, where playing can start."""
    encoder = av.CodecContext.create("libx264", "w")
    encoder.width, encoder.height = width, height
    encoder.pix_fmt = "yuv420p"
    encoder.time_base = Fraction(1, CAMERA_RATE)
    encoder.options = {
        "preset": "veryfast",
        "tune": "zerolatency",
        "x264-params": f"bframes=0:keyint={KEYFRAME_INTERVAL}:repeat-headers=1",
    }
    return encoder


def write_packets(writer: Writer, side: str, packets: list[av.Packet], log_time: int) -> None:
    for packet in packets:
        video = CompressedVideo(frame_id=f"{side}_pressure_hand", data=bytes(packet), format="h264")
        video.timestamp.FromNanoseconds(log_time)
        writer.write_message(f"/{side}/pressure/hand", video, log_time, log_time)


def write_pa_frame(writer: Writer, side: str, cells: np.ndarray, log_time: int) -> None:
    """Write one 16x16 float32 pressure frame in pascals (Pa) as a ``foxglove.RawImage``."""
    pa = np.asarray(cells, dtype="<f4")
    image = RawImage(
        frame_id=f"{side}_pressure_mat",
        width=16,
        height=16,
        encoding="32FC1",
        step=16 * 4,
        data=pa.tobytes(),
    )
    image.timestamp.FromNanoseconds(log_time)
    writer.write_message(f"/{side}/pressure/pa", image, log_time, log_time)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write each glove's pressure on the hand as video beside the recording."
    )
    parser.add_argument("recording", type=Path, help="an offloaded recording (.mcap)")
    recording = parser.parse_args().recording
    try:
        devices = open_gloves(recording)
    except RecordingError as error:
        sys.exit(str(error))
    # The mat's version, in the glove's device record, says which cell is which taxel.
    versions = {side: device.get("tactile_version") for side, device in devices.items()}
    calibrations = read_tactile_calibrations(recording)
    rest, processed, pa_frames = resting_levels(recording, versions, calibrations)
    if not rest:
        sys.exit(f"{recording} holds no pressure frames")
    for side in rest:
        if not taxel_map.known(versions[side]):
            sys.exit(f"the {side} glove's mat, version {versions[side]}, has no taxel map")

    renderers = {
        side: (
            ContactRenderer(side, versions[side])
            if processed[side]
            else BlobRenderer(side, versions[side], view="dorsal")
        )
        for side in rest
    }
    baselines = {side: renderers[side].values(rest[side]) for side in rest}
    raw_pressure_topics = [
        topic
        for topic, side in frames.PRESSURE_TOPICS.items()
        if side in rest and not processed[side]
    ]
    pa_index = {side: 0 for side in pa_frames}
    processors = _make_processors(versions, calibrations) if raw_pressure_topics else {}
    last_pressure_time: dict[str, int] = {}
    encoders: dict[str, av.VideoCodecContext] = {}
    latest: dict[str, np.ndarray] = {}
    last_log_time: dict[str, int] = {}
    pictures: dict[str, int] = {}
    output = recording.with_name("tactile.mcap")
    partial = output.with_name(output.name + ".partial")
    cameras = {f"/{side}/camera/video": side for side in rest}

    def encode_and_write(writer: Writer, side: str, log_time: int, picture: np.ndarray) -> None:
        if side not in encoders:
            encoders[side] = h264_encoder(picture.shape[1], picture.shape[0])
            pictures[side] = 0
        frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
        frame.pts = pictures[side]
        pictures[side] += 1
        last_log_time[side] = log_time
        write_packets(writer, side, encoders[side].encode(frame), log_time)

    try:
        with (
            recording.open("rb") as source,
            partial.open("wb") as target,
            ThreadPoolExecutor() as pool,
        ):
            writer = Writer(target)
            reader = make_reader(source)
            topics = [*raw_pressure_topics, *cameras]
            pending: deque[tuple[str, int, Future[np.ndarray]]] = deque()
            for _, channel, message in reader.iter_messages(topics=topics):
                side = frames.pressure_side(channel.topic)
                if side is not None:
                    latest[side], _ = decode_cells(
                        message.data,
                        side,
                        message.log_time,
                        processors,
                        last_pressure_time,
                    )
                    continue
                # A camera frame: the hand as the glove's latest pressure frame shows it.
                side = cameras[channel.topic]
                if side in pa_frames:
                    times, samples = pa_frames[side]
                    idx = pa_index[side]
                    while idx < len(times) and times[idx] <= message.log_time:
                        write_pa_frame(writer, side, samples[idx], times[idx])
                        latest[side] = samples[idx]
                        idx += 1
                    pa_index[side] = idx
                if side not in latest:
                    continue
                pending.append(
                    (
                        side,
                        message.log_time,
                        pool.submit(renderers[side].render, latest[side], baseline=baselines[side]),
                    )
                )
                if len(pending) > 32:
                    p_side, p_time, fut = pending.popleft()
                    encode_and_write(writer, p_side, p_time, fut.result())
            while pending:
                p_side, p_time, fut = pending.popleft()
                encode_and_write(writer, p_side, p_time, fut.result())
            for side, (times, samples) in pa_frames.items():
                for idx in range(pa_index[side], len(times)):
                    write_pa_frame(writer, side, samples[idx], times[idx])
            for side, encoder in encoders.items():
                write_packets(writer, side, encoder.encode(None), last_log_time[side])
            writer.finish()
        partial.rename(output)
    finally:
        partial.unlink(missing_ok=True)
    counted = ", ".join(f"{count} of the {side} hand" for side, count in sorted(pictures.items()))
    print(f"wrote    {output}  ({counted})")


if __name__ == "__main__":
    main()
