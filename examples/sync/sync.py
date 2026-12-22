"""Find each glove's clock offset and drift against a head camera that sees the cuff markers.

Run it as ``uv run examples/sync/sync.py recording.mcap head_camera.mcap``, with the gloves'
offloaded recording and the camera's. It prints what to add to a glove's times to get the
camera's, and leaves both files as they are.

The camera sees the cuff turn, and the gyro on the same cuff measures that turn on the glove's
clock. The shift in time at which the two speeds agree best is the offset. A speed does not
depend on how the gyro or the camera is mounted, so neither has to be known.

``fit_clock`` does not need the markers: it takes the wrist's rotation from any tracker.
"""

import argparse
import sys
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
from april_glove.sync import MIN_DRIFT_SPAN_S
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory

from april_glove_devkit.recording import SIDES, RecordingError, open_gloves

CAMERA_TOPIC = "/ego/camera/0"
INTRINSICS_TOPIC = "/ego/camera/0/intrinsics"
# The video formats whose decoder has another name. The one called av1 needs a graphics card.
DECODERS = {"h265": "hevc", "av1": "libdav1d"}

# The cuff's markers: 3 x 3 cells each, row by row, 1 for white. The index is the marker's id.
MARKER_FAMILY = "custom aruco 3x3"
MARKER_CELLS = (
    "111110100",
    "011001011",
    "010001100",
    "101101110",
    "100110000",
    "110000000",
    "101010010",
    "101111011",
)
# One flat marker fits two poses, mirror images of each other. Two on the round cuff fit one.
MIN_MARKERS = 2
MAX_REPROJECTION_PX = 3.0
# Wrong readings of the small markers can fit a cuff far away; the wearer's is within reach.
MAX_DISTANCE_M = 1.5

# The turn is measured over this long: much longer and fast motion averages out, much shorter
# and the noise of the poses shows.
TURN_S = 0.2
TURN_TOLERANCE_S = 0.06
MIN_SHARED_S = 60.0
# Of the shorter of the two tracks. Without it a few seconds that look alike could win.
MIN_OVERLAP = 0.8
MIN_CORRELATION = 0.5
DRIFT_WINDOWS = 10
MIN_DRIFT_WINDOWS = 4


@dataclass(frozen=True)
class Camera:
    matrix: np.ndarray
    distortion: np.ndarray
    fisheye: bool

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Where each pixel looks, as ``x / z`` and ``y / z`` in the camera's frame."""
        undistort = cv2.fisheye.undistortPoints if self.fisheye else cv2.undistortPoints
        return undistort(pixels.reshape(-1, 1, 2), self.matrix, self.distortion).reshape(-1, 2)


@dataclass(frozen=True)
class Track:
    """A wrist's rotation in the camera's frame, on the camera's clock."""

    t_s: np.ndarray
    rotations: np.ndarray  # n x 3 x 3


@dataclass(frozen=True)
class Gyro:
    """A cuff's angular rate, on the glove's clock."""

    t_s: np.ndarray
    rad_s: np.ndarray  # n x 3


@dataclass(frozen=True)
class Clock:
    """``t_camera = t_glove + offset_s + skew_ppm * 1e-6 * t_glove``, in seconds."""

    offset_s: float
    # None on a take too short to tell; the offset then holds for the take as a whole.
    skew_ppm: float | None
    residual_ms: float | None
    correlation: float


class SyncError(Exception):
    """A track and a gyro that do not give a clock."""


def read_camera(head: Path) -> Camera:
    with head.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, _, _, message in reader.iter_decoded_messages(topics=[INTRINSICS_TOPIC]):
            fisheye = message.distortion_model == "kannala_brandt"
            return Camera(
                matrix=np.array(message.K).reshape(3, 3),
                distortion=np.array(message.D)[: 4 if fisheye else None],
                fisheye=fisheye,
            )
    raise RecordingError(f"{head} holds no camera intrinsics on {INTRINSICS_TOPIC}")


def read_cuffs(gloves: Path) -> dict[str, dict[int, np.ndarray]]:
    """The corners of each cuff's markers, by their id, in the cuff's frame."""
    cuffs: dict[str, dict[int, np.ndarray]] = {}
    with gloves.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        topics = [f"/{side}/calibration/cuff" for side in SIDES]
        for _, channel, _, message in reader.iter_decoded_messages(topics=topics):
            if message.present and message.tag_family == MARKER_FAMILY:
                cuffs[channel.topic.split("/")[1]] = {
                    marker.id: np.array(marker.corners_m, dtype=float).reshape(4, 3)
                    for marker in message.markers
                }
    if not cuffs:
        raise RecordingError(f"{gloves} holds no calibration of '{MARKER_FAMILY}' markers")
    return cuffs


def marker_detector() -> cv2.aruco.ArucoDetector:
    codes = [np.array(list(cells), dtype=np.uint8).reshape(3, 3) for cells in MARKER_CELLS]
    dictionary = cv2.aruco.Dictionary(
        np.vstack([cv2.aruco.Dictionary.getByteListFromBits(code) for code in codes]), 3
    )
    # One wrong cell still names its marker. OpenCV rounds the product of the two down.
    dictionary.maxCorrectionBits = 1
    parameters = cv2.aruco.DetectorParameters()
    parameters.errorCorrectionRate = 1.0
    parameters.perspectiveRemovePixelPerCell = 8
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(dictionary, parameters)


def cuff_rotation(
    found: list[tuple[int, np.ndarray]], cuff: dict[int, np.ndarray], camera: Camera
) -> np.ndarray | None:
    """A cuff's rotation in the camera's frame from the markers found in one picture."""
    ids = [marker for marker, _ in found]
    # An id read twice is wrong at least once, and nothing says which.
    own = [(marker, px) for marker, px in found if marker in cuff and ids.count(marker) == 1]
    if len(own) < MIN_MARKERS:
        return None
    corners = np.vstack([cuff[marker] for marker, _ in own])
    rays = camera.rays(np.vstack([pixels for _, pixels in own]))
    solved, turn, position = cv2.solvePnP(corners, rays, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
    if not solved:
        return None
    turn, position = cv2.solvePnPRefineLM(corners, rays, np.eye(3), None, turn, position)
    rotation = cv2.Rodrigues(turn)[0]
    seen = corners @ rotation.T + position.ravel()
    if (seen[:, 2] <= 0).any() or np.linalg.norm(position) > MAX_DISTANCE_M:
        return None
    error = np.linalg.norm(seen[:, :2] / seen[:, 2:] - rays, axis=1) * camera.matrix[0, 0]
    return rotation if np.median(error) <= MAX_REPROJECTION_PX else None


def video_frames(head: Path, every: int) -> Iterator[tuple[float, np.ndarray]]:
    """Every so many frames of the camera in grey, with their log times in seconds."""
    decoder = None
    count = 0
    with head.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, _, message, video in reader.iter_decoded_messages(topics=[CAMERA_TOPIC]):
            if decoder is None:
                name = DECODERS.get(video.format, video.format)
                decoder = av.CodecContext.create(name, "r")
                # Decoding every frame takes longer than searching a few of them for markers.
                decoder.thread_type = "AUTO"
            packet = av.Packet(video.data)
            # The decoder gives frames back later than it takes them, with the pts they had.
            packet.pts = message.log_time
            for frame in decoder.decode(packet):
                if count % every == 0:
                    yield frame.pts / 1e9, frame.to_ndarray(format="gray")
                count += 1
        for frame in decoder.decode(None) if decoder else ():
            if count % every == 0:
                yield frame.pts / 1e9, frame.to_ndarray(format="gray")
            count += 1


def track_cuffs(gloves: Path, head: Path, every: int) -> dict[str, Track]:
    """Each cuff's rotation wherever the camera sees enough of its markers."""
    cuffs = read_cuffs(gloves)
    camera = read_camera(head)

    def rotations(picture: np.ndarray) -> dict[str, np.ndarray | None]:
        quads, ids, _ = marker_detector().detectMarkers(picture)
        if ids is None:
            return {}
        found = [
            (int(marker), quad.reshape(4, 2).astype(float))
            for marker, quad in zip(ids.ravel(), quads, strict=True)
        ]
        return {side: cuff_rotation(found, cuff, camera) for side, cuff in cuffs.items()}

    seen: dict[str, list[tuple[float, np.ndarray]]] = {side: [] for side in cuffs}

    def collect(t_s: float, result: Future) -> None:
        for side, rotation in result.result().items():
            if rotation is not None:
                seen[side].append((t_s, rotation))

    # A picture a thread, instead of OpenCV's threads within each picture.
    cv2.setNumThreads(1)
    with ThreadPoolExecutor() as pool:
        pending: deque[tuple[float, Future]] = deque()
        for count, (t_s, picture) in enumerate(video_frames(head, every), start=1):
            pending.append((t_s, pool.submit(rotations, picture)))
            # Full pictures: only a few wait at a time.
            if len(pending) > 32:
                collect(*pending.popleft())
            if count % 100 == 0:
                print(f"\r{count} pictures searched for markers", end="", file=sys.stderr)
        while pending:
            collect(*pending.popleft())
    print(file=sys.stderr)
    return {
        side: Track(
            t_s=np.array([t_s for t_s, _ in poses]),
            rotations=np.array([rotation for _, rotation in poses]).reshape(-1, 3, 3),
        )
        for side, poses in seen.items()
    }


def read_gyros(gloves: Path) -> dict[str, Gyro]:
    samples: dict[str, tuple[list[int], list[list[float]]]] = {side: ([], []) for side in SIDES}
    with gloves.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        topics = [f"/{side}/wrist-imu/raw" for side in SIDES]
        for _, channel, message, imu in reader.iter_decoded_messages(topics=topics):
            times, rates = samples[channel.topic.split("/")[1]]
            times.append(message.log_time)
            rates.append(list(imu.gyro))
    return {
        side: Gyro(t_s=np.array(times) / 1e9, rad_s=np.deg2rad(rates))
        for side, (times, rates) in samples.items()
        if times
    }


class _Turns:
    """How fast the camera saw the wrist turn, each turn between two poses of the track, and
    how well the gyro agrees when the glove's clock is shifted."""

    def __init__(self, track: Track, gyro: Gyro) -> None:
        t_s = track.t_s
        # The gyro is read between the two poses' own times. Times rounded to a grid would be
        # late by a part of a frame, and the offset wrong by as much.
        end = np.searchsorted(t_s, t_s + TURN_S - TURN_TOLERANCE_S / 2)
        start = np.flatnonzero(end < len(t_s))
        end = end[start]
        near = np.abs(t_s[end] - t_s[start] - TURN_S) <= TURN_TOLERANCE_S
        start, end = start[near], end[near]
        self.start_s, self.end_s = t_s[start], t_s[end]
        # The trace of the rotation from one pose to the other gives its angle.
        trace = np.einsum("nij,nij->n", track.rotations[start], track.rotations[end])
        angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
        self.speed = angle / (self.end_s - self.start_s)

        self._gyro_t_s = gyro.t_s
        steps = (gyro.rad_s[1:] + gyro.rad_s[:-1]) / 2 * np.diff(gyro.t_s)[:, None]
        self._turned = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])

    def correlation(self, offset_s: float, chosen: np.ndarray | slice = slice(None)) -> float:
        start_s, end_s = self.start_s[chosen] - offset_s, self.end_s[chosen] - offset_s
        inside = (start_s >= self._gyro_t_s[0]) & (end_s <= self._gyro_t_s[-1])
        start_s, end_s = start_s[inside], end_s[inside]
        turned = [
            np.interp(end_s, self._gyro_t_s, axis) - np.interp(start_s, self._gyro_t_s, axis)
            for axis in self._turned.T
        ]
        speed = np.linalg.norm(turned, axis=0) / (end_s - start_s)
        return _correlation(self.speed[chosen][inside], speed)

    def search(self, overlap_s: float) -> float:
        """The offset to about 50 ms, among all that let the two tracks share ``overlap_s``."""
        grid_s = np.arange(self._gyro_t_s[0], self._gyro_t_s[-1] - TURN_S, 0.01)
        turned = [
            np.interp(grid_s + TURN_S, self._gyro_t_s, axis)
            - np.interp(grid_s, self._gyro_t_s, axis)
            for axis in self._turned.T
        ]
        speed = np.linalg.norm(turned, axis=0) / TURN_S
        offsets = np.arange(
            self.start_s[0] - self._gyro_t_s[-1] + overlap_s,
            self.end_s[-1] - self._gyro_t_s[0] - overlap_s,
            0.05,
        )

        def correlation(offset_s: float) -> float:
            at = self.start_s - offset_s
            inside = (at >= grid_s[0]) & (at <= grid_s[-1])
            return _correlation(self.speed[inside], np.interp(at[inside], grid_s, speed))

        return float(max(offsets, key=correlation))

    def refine(
        self, offset_s: float, reach_s: float, chosen: np.ndarray | slice = slice(None)
    ) -> float:
        """The best offset within ``reach_s`` of one that is close, to a millisecond."""
        for reach, step in ((reach_s, 0.01), (0.01, 0.001)):
            offsets = offset_s + np.arange(-reach, reach + step / 2, step)
            offset_s = float(max(offsets, key=lambda at: self.correlation(at, chosen)))
        return offset_s


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 30 or a.std() < 1e-6 or b.std() < 1e-6:
        return -1.0
    return float(np.corrcoef(a, b)[0, 1])


def fit_clock(track: Track, gyro: Gyro) -> Clock:
    """The glove's clock against the camera's, from the same wrist seen by both."""
    if len(track.t_s) < 2 or len(gyro.t_s) < 2:
        raise SyncError("the wrist is not seen, or its gyro is missing")
    shared_s = min(np.ptp(track.t_s), np.ptp(gyro.t_s))
    if shared_s < MIN_SHARED_S:
        raise SyncError(f"{shared_s:.0f} s of shared motion, at least {MIN_SHARED_S:.0f} needed")
    turns = _Turns(track, gyro)
    if not len(turns.speed):
        raise SyncError(f"no two poses of the wrist are {TURN_S} s apart")
    offset_s = turns.refine(turns.search(MIN_OVERLAP * shared_s), 0.1)
    correlation = turns.correlation(offset_s)
    if correlation < MIN_CORRELATION:
        raise SyncError(f"the camera and the gyro do not agree (correlation {correlation:.2f})")
    whole_take = Clock(offset_s, skew_ppm=None, residual_ms=None, correlation=correlation)
    if shared_s < MIN_DRIFT_SPAN_S:
        return whole_take

    # An offset for each part of the take; the line through them is the drift.
    edges = np.linspace(turns.start_s[0], turns.start_s[-1], DRIFT_WINDOWS + 1)
    middles, offsets = [], []
    for first, last in zip(edges[:-1], edges[1:], strict=True):
        chosen = (turns.start_s >= first) & (turns.start_s < last)
        window_offset_s = turns.refine(offset_s, 1.0, chosen)
        if turns.correlation(window_offset_s, chosen) >= MIN_CORRELATION:
            middles.append(turns.start_s[chosen].mean() - window_offset_s)
            offsets.append(window_offset_s)
    if len(offsets) < MIN_DRIFT_WINDOWS:
        return whole_take
    skew, at_zero_s = np.polyfit(middles, offsets, 1)
    residuals = np.array(offsets) - np.polyval((skew, at_zero_s), middles)
    return Clock(
        offset_s=float(at_zero_s),
        skew_ppm=float(skew * 1e6),
        residual_ms=float(residuals.std() * 1e3),
        correlation=correlation,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find each glove's clock against a head camera that sees the cuff markers."
    )
    parser.add_argument("gloves", type=Path, help="the gloves' offloaded recording (.mcap)")
    parser.add_argument("head", type=Path, help="the head camera's video and intrinsics (.mcap)")
    parser.add_argument(
        "--every", type=int, default=3, help="search every so many video frames (default: 3)"
    )
    arguments = parser.parse_args()
    if arguments.every < 1:
        parser.error("--every must be at least 1")
    try:
        open_gloves(arguments.gloves)
        tracks = track_cuffs(arguments.gloves, arguments.head, arguments.every)
    except RecordingError as error:
        sys.exit(str(error))
    gyros = read_gyros(arguments.gloves)
    synced = False
    for side, track in tracks.items():
        try:
            if side not in gyros:
                raise SyncError("its gyro is missing")
            clock = fit_clock(track, gyros[side])
        except SyncError as error:
            print(f"{side:5}  no clock: {error}")
            continue
        synced = True
        drift = "not measured" if clock.skew_ppm is None else f"{clock.skew_ppm:+.1f} ppm"
        residual = "" if clock.residual_ms is None else f"  residual {clock.residual_ms:.1f} ms"
        print(
            f"{side:5}  offset {clock.offset_s:+.4f} s  drift {drift}{residual}"
            f"  correlation {clock.correlation:.2f}"
        )
    if not synced:
        sys.exit(1)


if __name__ == "__main__":
    main()
