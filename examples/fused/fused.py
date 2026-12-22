"""Fuse a head camera's view of the hands with the gloves, as one factor graph per hand over
the whole recording.

Run it as ``uv run examples/fused/fused.py RECORDING.mcap PROCESSED.mcap [-o OUT.mcap]``.
See ``examples/fused/README.md`` for the inputs, unknowns, and factors.
"""

import argparse
import heapq
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from april_glove.vision.mask import from_run_lengths
from mcap.reader import make_reader
from mcap.writer import Writer
from mcap_protobuf.decoder import DecoderFactory
from scipy.ndimage import binary_dilation, gaussian_filter1d
from scipy.spatial.transform import Rotation

log = logging.getLogger("fused")

# Noise, as standard deviations.
GYRO_WALK = 3.3e-3  # rad/sqrt(s), the IMU's white noise
GYRO_TIMING_S = 2e-3  # rad per rad/s at each sample: the 12 IMUs are read one after another
DRIFT_RATE = np.radians(0.1)  # rad/s, what the IMU's own bias correction leaves
GRAVITY = 0.1  # rad, at each knot
RAY_M = 0.006  # across the ray
DIRECTION = np.radians(12)
JOINT = 0.18  # rad
SLIDE_M, SLIDE_TAU_S = 0.003, 1.0
MOUNT = np.radians(15)
LENGTH_HAND, LENGTH_BONE = 0.08, 0.02  # the whole hand's size, and each bone on its own
WRIST_M = 0.02

WRIST_IN_CUFF = np.array([0.0, 0.056, 0.0])  # m, before the recording is fitted
DIP_PER_PIP = 0.67  # no IMU sits past the last finger joint: it bends with the one before
IMU_RATE = 60  # Hz
MAX_GAP_NS = 10**9  # without samples, an IMU has stopped
KNOT_S = 1 / 3
HEADING_KNOTS = 90  # half a minute: headings drift slowly, and a finger can be rarely seen
MASK_PX = 2  # a keypoint further off the mask is not on the hand
PLACED_NS = 200_000_000  # a cuff unseen for longer does not place the wrist
MIN_VIEWS = 10  # of a bone, to take its length from the camera
CHUNK = 512
ITERATIONS = 10

UP = np.array([0.0, 0.0, 1.0])

# Keypoints are MediaPipe's 21: the wrist, then each finger from base to tip. Each segment is the
# part of the hand one IMU rides on, with that IMU's ``imu_id``.
SEGMENTS = {
    "wrist": 0, "thumb_cmc": 1, "thumb_mcp": 10, "thumb_ip": 11,
    "index_mcp": 8, "index_pip": 9, "middle_mcp": 2, "middle_pip": 3,
    "ring_mcp": 6, "ring_pip": 7, "pinky_mcp": 4, "pinky_pip": 5,
}  # fmt: skip
IMUS = list(SEGMENTS.values())
KEYPOINTS = ["wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"] + [
    f"{finger}_{joint}"
    for finger in ("index", "middle", "ring", "pinky")
    for joint in ("mcp", "pip", "dip", "tip")
]
# (parent keypoint, child keypoint, segment), each bone after its parent.
BONES = [(0, base, 0) for base in (1, 5, 9, 13, 17)] + [(1, 2, 1), (2, 3, 2), (3, 4, 3)]
for f, base in enumerate((5, 9, 13, 17)):
    BONES += [(base + j, base + j + 1, 4 + 2 * f + min(j, 1)) for j in range(3)]
PARENT, CHILD, SEGMENT = np.array(BONES).T
# The left hand at rest, each bone in the palm's axes; the right is its mirror image. From
# SOMA-Hand's mean hand (https://github.com/NVlabs/SOMA-X, Apache-2.0).
REST_BONES_MM = np.array(
    [
        [22.2, -17.0, 27.1], [96.5, -7.7, 16.8], [91.7, -0.2, -6.8],
        [84.2, -3.2, -23.7], [73.4, -11.0, -40.5],
        [40.1, -19.7, 11.0], [24.3, -10.2, 6.2], [27.4, -11.4, 9.0],
        [34.9, 2.0, -0.7], [20.9, -4.6, -1.7], [24.3, -7.0, -3.2],
        [40.2, -5.2, -10.8], [25.9, -10.2, -6.2], [19.5, -10.8, -5.2],
        [38.8, -7.4, -12.7], [20.8, -13.0, -5.5], [16.3, -9.3, -4.3],
        [25.0, -12.1, -13.7], [15.5, -5.9, -5.6], [17.1, -8.2, -5.8],
    ]
)  # fmt: skip
FINGER_BONES = np.flatnonzero(SEGMENT > 0)
# The bone each segment hangs from, and the segment's own first bone.
HANGS_FROM = [0] + [CHILD.tolist().index(KEYPOINTS.index(s)) for s in list(SEGMENTS)[1:]]
FIRST = [SEGMENT.tolist().index(s) for s in range(12)]
# (segment, axis) the joint does not turn about: x twists the bone, y spreads it, z bends it.
LIMITS = [(s, 0) for s in range(1, 12)] + [
    (s, 1) for s, name in enumerate(SEGMENTS) if name.endswith(("_pip", "_ip", "thumb_mcp"))
]
# The published order of the keypoints: tips first, the wrist last.
PUBLISHED = [4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 0]

COLORS = {"left": (0.2, 0.8, 1.0, 1.0), "right": (1.0, 0.45, 0.2, 1.0)}

N_POSE = 3 * 12  # C, per knot
N_KNOT = N_POSE + 3  # and d
N_SHARED = N_POSE + len(BONES) + 3  # mountings, lengths, the wrist in the cuff


def matvec(a, v):
    return (a @ v[..., None])[..., 0]


def exp(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape, 3)


def log_so3(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-1])


def quat(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*r.shape[:-2], 4)


def skew(v):
    return np.cross(np.eye(3), v[..., None, :]).swapaxes(-1, -2) * -1


def interpolate(times, rotations, at):
    """Rotations ``(n, ..., 3, 3)`` at ``times``, turned at a constant rate in between."""
    k = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 2)
    a = np.clip((at - times[k]) / (times[k + 1] - times[k]), 0, 1)
    turn = log_so3(rotations[k + 1] @ rotations[k].swapaxes(-1, -2))
    return exp(a.reshape(-1, *[1] * (turn.ndim - 1)) * turn) @ rotations[k]


# -- reading ----------------------------------------------------------------------------------


def messages(path, *topics):
    """``(topic, log time, message)``; JSON or protobuf, by the channel's encoding."""
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for schema, channel, message in reader.iter_messages(topics=topics):
            if channel.message_encoding == "json":
                yield channel.topic, message.log_time, json.loads(message.data)
            else:
                decode = DecoderFactory().decoder_for(channel.message_encoding, schema)
                yield channel.topic, message.log_time, decode(message.data)


def poses(path, topic):
    rows = [(t, m["T"]) for _, t, m in messages(path, topic)]
    return np.array([t for t, _ in rows]), np.array([T for _, T in rows])


def read_imus(path, side):
    """One glove's IMU orientations ``(n, 12, 3, 3)`` by segment, at ``IMU_RATE``. Each IMU samples
    at moments of its own, so they are interpolated."""
    times, quaternions = [[] for _ in range(12)], [[] for _ in range(12)]
    for _, _, m in messages(path, f"/{side}/glove-imu/sflp"):
        times[m.imu_id].extend(m.timestamp_us)
        quaternions[m.imu_id].extend(m.quaternion)
    if not all(times):
        raise ValueError(f"{side}: IMUs {[i for i in range(12) if not times[i]]} have no samples")
    times = [np.array(t) * 1000 for t in times]
    end = max(t[-1] for t in times)
    for i, t in enumerate(times):
        if np.diff(np.r_[t, end]).max() > MAX_GAP_NS:
            raise ValueError(f"{side}: IMU {i} stops for over {MAX_GAP_NS * 1e-9:g} s")
    at = np.arange(max(t[0] for t in times), min(t[-1] for t in times), 10**9 // IMU_RATE)
    imus = np.empty((len(at), 12, 3, 3))
    for segment, i in enumerate(IMUS):
        rotations = Rotation.from_quat(np.reshape(quaternions[i], (-1, 4))).as_matrix()
        imus[:, segment] = interpolate(times[i], rotations, at)
    return at, imus


def read_mounts(path):
    """Each glove's calibration: the rotation from each segment's bone to its IMU."""
    mounts = {}
    topics = ("/left/calibration/bone_to_imu", "/right/calibration/bone_to_imu")
    for topic, _, m in messages(path, *topics):
        mounts[topic.split("/")[1]] = np.reshape(m.matrices, (-1, 3, 3))[IMUS].swapaxes(1, 2)
    return mounts


def on_mask(mask, pixels):
    """Whether each pixel is on the mask, or within ``MASK_PX`` of it."""
    near = np.pad(from_run_lengths(mask["counts"], *mask["size"]), MASK_PX + 1)
    near = binary_dilation(near, iterations=MASK_PX)
    x, y = (np.rint(pixels).astype(int) - mask["origin"] + MASK_PX + 1).T
    inside = (x >= 0) & (x < near.shape[1]) & (y >= 0) & (y < near.shape[0])
    return inside & near[np.where(inside, y, 0), np.where(inside, x, 0)]


def read_views(path, side):
    """The camera's views of one hand: their times, keypoints in cam0, and which are usable."""
    masks = messages(path, f"/hand/{side}/vision/cam0/mask")
    masks = {t: mask for _, t, mask in masks}
    times, points, usable = [], [], []
    for _, t, m in messages(path, f"/hand/{side}/vision/cam0/view"):
        if m["keypoints_cam"] is None or t not in masks or not masks[t]["counts"]:
            continue
        seen = ~np.array(m.get("occluded") or [False] * 21, bool)
        off = seen & ~on_mask(masks[t], np.array(m["keypoints_2d"]))
        off[0] = False  # the wrist is at the mask's end
        for tip in (4, 8, 12, 16, 20):  # a tip off the hand takes its finger's end with it
            off[tip - 2 : tip] |= off[tip]
        times.append(t)
        points.append(m["keypoints_cam"])
        usable.append(seen & ~off)
    return SimpleNamespace(t=np.array(times), points=np.array(points), usable=np.array(usable))


# -- the hand ---------------------------------------------------------------------------------


def joint_axes(bone, side, thumb):
    """The axes of the joint at a bone's end: x back along the bone, z the axis it bends about."""
    x = -bone / np.linalg.norm(bone)
    outward = 0.0 if not thumb else 1.0 if side == "right" else -1.0
    z = np.cross(x, (outward, 1.0, abs(outward)))
    z /= np.linalg.norm(z)
    return np.column_stack([x, np.cross(z, x), z])


def rest_hand(side):
    """The rest hand's bones ``(20, 3)`` in metres and, per bone, its end's ``joint_axes``."""
    bones = REST_BONES_MM * 1e-3 * ([1, 1, 1] if side == "left" else [-1, 1, 1])
    axes = [joint_axes(b, side, child <= 4) for b, child in zip(bones, CHILD, strict=True)]
    return SimpleNamespace(bones=bones, axes=np.array(axes))


def resize(hand, views):
    """Give each bone the length the camera's 3D keypoints have for it, over the recording."""
    both = views.usable[:, PARENT] & views.usable[:, CHILD]
    seen = np.linalg.norm(views.points[:, CHILD] - views.points[:, PARENT], axis=-1)
    for b, bone in enumerate(hand.bones):
        if both[:, b].sum() >= MIN_VIEWS:
            bone *= np.median(seen[both[:, b], b]) / np.linalg.norm(bone)


def forward_kinematics(hand, B, length):
    """The keypoints ``(n, 21, 3)`` from the wrist, in the world, of bones turned by ``B``, and
    their derivative on each segment's (world) rotation and each bone's length."""
    n = len(B)
    points = np.zeros((n, 21, 3))
    J = np.zeros((n, 21, 3, N_POSE + len(BONES)))
    for b, (parent, child, s) in enumerate(BONES):
        turn = 3 * s
        J[:, child] = J[:, parent]
        step = matvec(B[:, s], hand.bones[b])
        if parent in (7, 11, 15, 19):  # the last joint: it bends with the one before, never back
            relative = (B[:, s - 1] @ hand.axes[b - 2]).swapaxes(1, 2) @ B[:, s] @ hand.axes[b - 2]
            bend = np.arctan2(-relative[:, 0, 1], relative[:, 0, 0])
            z = B[:, s] @ hand.axes[b - 1][:, 2]
            step = matvec(exp(DIP_PER_PIP * np.maximum(bend, 0)[:, None] * z), step)
            by_bend = DIP_PER_PIP * (bend > 0)[:, None] * np.cross(z, step) * length[b]
            J[:, child, :, turn : turn + 3] += by_bend[..., None] * z[:, None]
            J[:, child, :, turn - 3 : turn] -= by_bend[..., None] * z[:, None]
        points[:, child] = points[:, parent] + length[b] * step
        J[:, child, :, turn : turn + 3] -= skew(length[b] * step)
        J[:, child, :, N_POSE + b] = step
    return points, J


# -- the graph --------------------------------------------------------------------------------


class Graph:
    """The normal equations of the factors, linearised: knots in a chain, and shared unknowns.

    ``diag`` each knot's own block, ``upper`` its link to the next, ``cross`` its link to the
    shared unknowns and, in the last column, its right-hand side."""

    def __init__(self, n):
        self.diag = np.zeros((n, N_KNOT, N_KNOT)) + 0.1 * np.eye(N_KNOT)
        self.upper = np.zeros((n, N_KNOT, N_KNOT))
        self.cross = np.zeros((n, N_KNOT, N_SHARED + 1))
        self.shared = np.zeros((N_SHARED, N_SHARED + 1))

    def at_knots(self, k, J, residual):
        """Factors ``residual (n, m)`` at knots ``k``, in units of their standard deviation, with
        ``J (n, m, N_KNOT + N_SHARED)``."""
        A = np.concatenate([J, -residual[..., None]], -1)
        H = J.swapaxes(1, 2) @ A
        self.diag[k] += H[:, :N_KNOT, :N_KNOT]
        self.cross[k] += H[:, :N_KNOT, N_KNOT:]
        self.shared += H[:, N_KNOT:, N_KNOT:].sum(0)

    def between(self, columns, residual, keep, sigma):
        """Factors ``x[k+1] - keep * x[k]`` on the knots' ``columns``, all ``(n - 1, m)``."""
        w = 1 / sigma**2
        self.diag[:-1, columns, columns] += keep**2 * w
        self.diag[1:, columns, columns] += w
        self.upper[:-1, columns, columns] -= keep * w
        self.cross[:-1, columns, -1] += keep * w * residual
        self.cross[1:, columns, -1] -= w * residual

    def prior(self, columns, residual, information):
        self.shared[np.ix_(columns, columns)] += information
        self.shared[columns, -1] -= information @ residual

    def solve(self):
        """Eliminate each knot onto the next and the shared unknowns, then substitute back."""
        diag, upper, cross, shared = self.diag, self.upper, self.cross, self.shared
        for k in range(len(diag)):
            if k:
                diag[k] -= upper[k - 1].T @ diag[k - 1]
                cross[k] -= upper[k - 1].T @ cross[k - 1]
            gain = np.linalg.solve(diag[k], np.concatenate([upper[k], cross[k]], 1))
            shared -= cross[k, :, :-1].T @ gain[:, N_KNOT:]
            diag[k], cross[k] = gain[:, :N_KNOT], gain[:, N_KNOT:]
        constant = np.linalg.solve(shared[:, :-1], shared[:, -1])
        step = cross[..., -1] - cross[..., :-1] @ constant
        for k in reversed(range(len(diag) - 1)):
            step[k] -= diag[k] @ step[k + 1]
        return step, constant


def vision_factors(hand, views, knots, state, part):
    """Every factor of the knots ``part`` that depends on the hand's pose: its Jacobian on the
    knot's and the shared unknowns, and its residual."""
    n = len(part)
    R = state.C[part] @ knots.imu[part]  # each IMU in the world
    B = R @ state.mount
    head, cuff = knots.head[part], knots.cuff[part]
    usable, seen = knots.usable[part], knots.view[part]
    target = np.where(usable[..., None], views.points[seen], UP)
    points, J_hand = forward_kinematics(hand, B, state.length)
    to_cam = head[:, None].swapaxes(-1, -2)
    in_cam = matvec(to_cam, points)
    in_cam += (matvec(cuff[:, :3, :3], state.wrist + state.slide[part]) + cuff[:, :3, 3])[:, None]

    def on_unknowns(J_pose, J_length=0, J_wrist=0):
        """A Jacobian on the bones' world rotations, the lengths and the wrist, on the unknowns:
        C and the mounting both turn the bone, the slide and the mean place both move the wrist."""
        J = np.zeros((n, J_pose.shape[1], N_KNOT + N_SHARED))
        J[..., :N_POSE] = J_pose
        by_mount = J_pose.reshape(n, -1, 12, 1, 3) @ R[:, None]
        J[..., N_KNOT : N_KNOT + N_POSE] = by_mount.reshape(n, -1, N_POSE)
        J[..., N_KNOT + N_POSE : -3] = J_length
        J[..., N_POSE:N_KNOT] = J[..., -3:] = J_wrist
        return J

    # ray: the keypoint's distance across its measured ray, heavy-tailed past two sigmas.
    ray = target / np.linalg.norm(target, axis=-1, keepdims=True)
    across = np.eye(3) - ray[..., None] * ray[..., None, :]
    error = matvec(across, in_cam)
    weight = usable / np.sqrt(RAY_M**2 + (error**2).sum(-1) / 4)
    A = across * weight[..., None, None]
    J = (A @ to_cam @ J_hand).reshape(n, 63, -1)
    # Only the wrist's own ray places it in the cuff: the fingers' would slide it to make up for
    # a hand model that does not quite fit.
    J_wrist = np.zeros((n, 63, 3))
    J_wrist[:, :3] = A[:, 0] @ cuff[:, :3, :3]
    residual = (error * weight[..., None]).reshape(n, 63)
    yield on_unknowns(J[..., :N_POSE], J[..., N_POSE:], J_wrist), residual

    # direction: where each finger bone points, whatever its length and depth.
    a, b, s = PARENT[FINGER_BONES], CHILD[FINGER_BONES], SEGMENT[FINGER_BONES]
    model = points[:, b] - points[:, a]
    measured = matvec(head[:, None], target[:, b] - target[:, a])
    model /= np.linalg.norm(model, axis=-1, keepdims=True)
    measured /= np.maximum(np.linalg.norm(measured, axis=-1, keepdims=True), 1e-6)
    error = model - measured
    weight = (usable[:, a] & usable[:, b]) / np.sqrt(DIRECTION**2 + (error**2).sum(-1) / 4)
    J = np.zeros((n, len(s), 3, 12, 3))
    J[:, np.arange(len(s)), :, s] = (-skew(model) * weight[..., None, None]).swapaxes(0, 1)
    yield on_unknowns(J.reshape(n, -1, N_POSE)), (error * weight[..., None]).reshape(n, -1)

    # joint: what the joint's axes do not allow, from the rotation between its two segments.
    J = np.zeros((n, len(LIMITS), 12, 3))
    error = np.zeros((n, len(LIMITS)))
    for row, (s, axis) in enumerate(LIMITS):
        bone = HANGS_FROM[s]
        before = B[:, SEGMENT[bone]] @ hand.axes[bone]
        q = quat(before.swapaxes(1, 2) @ B[:, s] @ hand.axes[bone])
        error[:, row] = 2 * q[:, axis] / JOINT
        by_turn = q[:, 3:] * np.eye(3)[axis] - skew(q[:, :3])[:, axis]
        J[:, row, s] = matvec(before, by_turn) / JOINT
        J[:, row, SEGMENT[bone]] = -J[:, row, s]
    yield on_unknowns(J.reshape(n, -1, N_POSE)), error


def linearise(hand, views, knots, state, mount0):
    graph = Graph(len(knots.t))
    for start in range(0, len(knots.t), CHUNK):
        part = np.arange(start, min(start + CHUNK, len(knots.t)))
        for J, residual in vision_factors(hand, views, knots, state, part):
            graph.at_knots(part, J, residual)

    # gravity: never off by much, so a large error counts in full.
    up = matvec(state.C, UP)
    J = np.zeros((len(up), 12, 3, 12, 3))
    J[:, np.arange(12), :, np.arange(12)] = (-skew(up) / GRAVITY).swapaxes(0, 1)
    J = np.pad(J.reshape(len(up), N_POSE, N_POSE), ((0, 0), (0, 0), (0, 3 + N_SHARED)))
    graph.at_knots(slice(None), J, ((up - UP) / GRAVITY).reshape(len(up), -1))

    # drift and slide
    turn = log_so3(state.C[1:] @ state.C[:-1].swapaxes(-1, -2)).reshape(-1, N_POSE)
    graph.between(np.arange(N_POSE), turn, 1.0, knots.drift.repeat(3, 1))
    keep = np.exp(-np.diff(knots.t) * 1e-9 / SLIDE_TAU_S)[:, None]
    slide = np.arange(N_POSE, N_KNOT)
    change = state.slide[1:] - keep * state.slide[:-1]
    graph.between(slide, change, keep, SLIDE_M * np.sqrt(1 - keep**2))
    graph.diag[0, slide, slide] += 1 / SLIDE_M**2
    graph.cross[0, slide, -1] -= state.slide[0] / SLIDE_M**2

    # prior
    mounts, lengths, wrist = np.split(np.arange(N_SHARED), [N_POSE, N_SHARED - 3])
    off = log_so3(state.mount @ mount0.swapaxes(1, 2)).ravel()
    graph.prior(mounts, off, np.eye(N_POSE) / MOUNT**2)
    spread = LENGTH_BONE**2 * np.eye(len(BONES)) + LENGTH_HAND**2
    graph.prior(lengths, state.length - 1, np.linalg.inv(spread))
    graph.prior(wrist, state.wrist - WRIST_IN_CUFF, np.eye(3) / WRIST_M**2)
    return graph


# -- fusion -----------------------------------------------------------------------------------


def make_knots(imu_t, imu, views, head, cuff):
    """The views with a head and a cuff pose of their own frame, and the knots between them."""
    t = views.t
    (head_t, T_world_cam), (cuff_t, T_cam_cuff) = head, cuff
    h, c = (np.searchsorted(p, t).clip(max=len(p) - 1) for p in (head_t, cuff_t))
    ok = (head_t[h] == t) & (cuff_t[c] == t) & views.usable.any(1)
    ok &= (t > imu_t[0]) & (t < imu_t[-1])
    # A hand whose wrist is not where the cuff is, is another person's.
    wrist = matvec(T_cam_cuff[c, :3, :3], WRIST_IN_CUFF) + T_cam_cuff[c, :3, 3]
    ray = views.points[:, 0] / np.linalg.norm(views.points[:, 0], axis=1, keepdims=True)
    ok &= np.linalg.norm(np.cross(ray, wrist), axis=1) < 0.05
    seen = np.flatnonzero(ok)

    ends = np.unique(np.r_[imu_t[0], t[seen], imu_t[-1]])
    pieces = np.ceil(np.diff(ends) / (KNOT_S * 1.2e9)).astype(int)  # views jitter around KNOT_S
    times = [
        a + np.arange(n) * step // n
        for a, step, n in zip(ends[:-1], np.diff(ends), pieces, strict=True)
    ]
    times = np.r_[np.concatenate(times), ends[-1]]
    at = np.searchsorted(times, t[seen])
    n = len(times)
    knots = SimpleNamespace(
        t=times, imu=interpolate(imu_t, imu, times),
        view=np.zeros(n, int), usable=np.zeros((n, 21), bool),
        head=np.tile(np.eye(3), (n, 1, 1)), cuff=np.tile(np.eye(4), (n, 1, 1)),
    )  # fmt: skip
    knots.view[at], knots.usable[at] = seen, views.usable[seen]
    knots.head[at], knots.cuff[at] = T_world_cam[h[seen], :3, :3], T_cam_cuff[c[seen]]

    # How far the IMU may drift from one knot to the next, from how it turned in between.
    dt = np.diff(imu_t) * 1e-9
    rate = np.linalg.norm(log_so3(imu[1:] @ imu[:-1].swapaxes(-1, -2)), axis=-1) / dt[:, None]
    walked = np.cumsum(GYRO_WALK**2 * dt[:, None] + (GYRO_TIMING_S * rate) ** 2, 0)
    walked = np.diff(walked[np.searchsorted(imu_t[1:], times).clip(max=len(dt) - 1)], axis=0)
    drifted = (DRIFT_RATE * np.diff(times)[:, None] * 1e-9) ** 2
    knots.drift = np.sqrt(np.maximum(walked, 1e-8) + drifted)
    return knots


def first_headings(hand, views, knots, mount):
    """``C`` as a heading alone: each IMU's, from how its bone points in the views, smoothed over
    a minute and carried through the gaps. A bone no view shows starts in line with the one it
    hangs from."""
    B = knots.imu @ mount
    C = np.empty_like(knots.imu)
    target = views.points[knots.view]
    for s in range(12):
        z = np.zeros(len(knots.t), complex)
        for b in np.flatnonzero(s == SEGMENT):
            if s > 0 and b != FIRST[s]:
                continue  # the last joint has no IMU
            ok = knots.usable[:, PARENT[b]] & knots.usable[:, CHILD[b]]
            model = matvec(B[:, s], hand.bones[b])
            seen = matvec(knots.head, target[:, CHILD[b]] - target[:, PARENT[b]])
            if s > 0 and not ok.any():
                parent = SEGMENT[HANGS_FROM[s]]
                ok, seen = True, matvec(C[:, parent] @ B[:, parent], hand.bones[b])
            z += ok * (seen[:, 0] + 1j * seen[:, 1]) * (model[:, 0] - 1j * model[:, 1])
        z = gaussian_filter1d(z, HEADING_KNOTS)
        good = np.flatnonzero(abs(z) > 1e-6)
        heading = np.interp(np.arange(len(z)), good, np.unwrap(np.angle(z[good])))
        C[:, s] = exp(heading[:, None] * UP)
    return C


def fuse(side, imu_t, imu, views, head, cuff, mount0):
    """One hand at each of its IMU messages: keypoints and bone rotations in the wrist's axes, the
    wrist's rotation in the world and its place in the cuff; and the fitted constants."""
    hand = rest_hand(side)
    resize(hand, views)
    knots = make_knots(imu_t, imu, views, head, cuff)
    state = SimpleNamespace(
        C=first_headings(hand, views, knots, mount0), slide=np.zeros((len(knots.t), 3)),
        mount=mount0, length=np.ones(len(BONES)), wrist=WRIST_IN_CUFF,
    )  # fmt: skip
    log.info("%s: %d views, %d knots", side, knots.usable.any(1).sum(), len(knots.t))
    for i in range(ITERATIONS):
        step, constant = linearise(hand, views, knots, state, mount0).solve()
        turn = step[:, :N_POSE].reshape(-1, 12, 3)
        state.C = exp(turn) @ state.C
        state.slide = state.slide + step[:, N_POSE:]
        state.mount = exp(constant[:N_POSE].reshape(12, 3)) @ state.mount
        state.length = state.length + constant[N_POSE:-3]
        state.wrist = state.wrist + constant[-3:]
        size = np.degrees(np.linalg.norm(turn, axis=-1))
        log.info("%s: step %d: %.3f deg, at most %.2f", side, i + 1, np.median(size), size.max())
        if size.max() < 0.05:
            break
    B = interpolate(knots.t, state.C, imu_t) @ imu @ state.mount
    parts = np.array_split(np.arange(len(B)), len(B) // 4096 + 1)
    points = np.concatenate([forward_kinematics(hand, B[p], state.length)[0] for p in parts])
    in_wrist = B[:, 0].swapaxes(1, 2)
    slide = np.column_stack([np.interp(imu_t, knots.t, x) for x in state.slide.T])
    return SimpleNamespace(
        t=imu_t, points=matvec(in_wrist[:, None], points), bones=in_wrist[:, None] @ B,
        R_world_wrist=B[:, 0], in_cuff=state.wrist + slide, length=state.length, wrist=state.wrist,
    )  # fmt: skip


# -- writing ----------------------------------------------------------------------------------


def stamp(t):
    return {"sec": int(t // 10**9), "nsec": int(t % 10**9)}


def named(names, values):
    return dict(zip(names, np.asarray(values).round(6).tolist(), strict=True))


def transform(t, parent, child, T):
    return {
        "timestamp": stamp(t),
        "parent_frame_id": parent,
        "child_frame_id": child,
        "translation": named("xyz", T[:3, 3]),
        "rotation": named("xyzw", quat(T[:3, :3])),
    }


def scene(t, side, points):
    """The hand as Foxglove draws it, in the wrist's frame."""
    color = named("rgba", COLORS[side])
    xyz = [named("xyz", p) for p in points]
    origin = {"position": named("xyz", np.zeros(3)), "orientation": named("xyzw", (0, 0, 0, 1))}
    dot = named("xyz", np.full(3, 0.006))
    spheres = [{"pose": origin | {"position": p}, "size": dot, "color": color} for p in xyz]
    ends = [xyz[k] for bone in BONES for k in bone[:2]]
    line = {"type": 2, "pose": origin, "thickness": 0.003, "points": ends, "color": color}
    unused = ("metadata", "arrows", "cubes", "cylinders", "triangles", "texts", "models")
    entity = {"timestamp": stamp(t), "frame_id": f"{side}_fused_wrist", "id": side}
    entity |= {"lifetime": stamp(0), "frame_locked": True, "spheres": spheres}
    entity |= {"lines": [line | {"scale_invariant": False, "colors": [], "indices": []}]}
    return {"deletions": [], "entities": [entity | {kind: [] for kind in unused}]}


def head_rows(head):
    """``(time, topic, schema, message)`` of the head pose, in time order."""
    for t, T in zip(*head, strict=True):
        yield t, "/head/pose", "Pose", {"T": T.tolist()}
        yield t, "/tf", "foxglove.FrameTransform", transform(t, "world", "cam0", T)


def cuff_rows(side, cuff):
    for t, T in zip(*cuff, strict=True):
        yield t, f"/hand/{side}/cuff_track", "Pose", {"T": T.tolist()}
        yield t, "/tf", "foxglove.FrameTransform", transform(t, "cam0", f"{side}_cuff", T)


def hand_rows(side, hand, head, cuff):
    """The hand, its wrist hung on the cuff where both the head and the cuff have a pose."""
    t, h, c = np.intersect1d(head[0], cuff[0], return_indices=True)
    R_world_cuff = interpolate(t, head[1][h, :3, :3] @ cuff[1][c, :3, :3], hand.t)
    T = np.tile(np.eye(4), (len(hand.t), 1, 1))
    T[:, :3, :3] = R_world_cuff.swapaxes(1, 2) @ hand.R_world_wrist
    T[:, :3, 3] = hand.in_cuff
    k = np.searchsorted(t, hand.t).clip(1, len(t) - 1)
    frame = f"{side}_cuff", f"{side}_fused_wrist"
    placed = (t[k] - t[k - 1] < PLACED_NS) & (hand.t <= t[-1]) & (hand.t >= t[0])
    q = quat(hand.bones)
    for i, t in enumerate(hand.t):
        if placed[i]:
            yield t, f"/hand/{side}/fused_wrist_pose_cuff", "Pose", {"T": T[i].tolist()}
            yield t, "/tf", "foxglove.FrameTransform", transform(t, *frame, T[i])
        points = hand.points[i, PUBLISHED].tolist()
        yield t, f"/hand/{side}/fused_keypoints", "Keypoints", {"data": points}
        yield t, f"/hand/{side}/fused/scene", "foxglove.SceneUpdate", scene(t, side, hand.points[i])
        bones = [{"name": s, "q": x} for s, x in zip(SEGMENTS, q[i].tolist(), strict=True)]
        yield t, f"/hand/{side}/fused_bone_rotations", "BoneRotations", {"bones": bones}


def write(path, rows, hands):
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        schemas, channels = {}, {}
        for t, topic, schema, message in heapq.merge(*rows, key=lambda row: row[0]):
            if topic not in channels:
                if schema not in schemas:
                    definition = b'{"type":"object"}'
                    schemas[schema] = writer.register_schema(schema, "jsonschema", definition)
                channels[topic] = writer.register_channel(topic, "json", schemas[schema])
            writer.add_message(channels[topic], int(t), json.dumps(message).encode(), int(t))
        for side, hand in hands.items():
            names = [f"{KEYPOINTS[a]}_to_{KEYPOINTS[b]}" for a, b, _ in BONES]
            fitted = named(names, hand.length) | {"wrist_in_cuff_m": hand.wrist.tolist()}
            writer.add_metadata(f"fitted/{side}", {k: str(v) for k, v in fitted.items()})
        writer.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recording", type=Path, help="both gloves, on the head camera's clock")
    parser.add_argument("processed", type=Path, help="what the head camera gives")
    parser.add_argument("-o", "--out", type=Path, help="default: RECORDING.fused.mcap")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    mounts = read_mounts(args.recording)
    head = poses(args.processed, "/head/pose")
    cuffs = {side: poses(args.processed, f"/hand/{side}/cuff_pose_cam") for side in mounts}
    hands = {}
    for side, mount in mounts.items():
        t, imus = read_imus(args.recording, side)
        views = read_views(args.processed, side)
        hands[side] = fuse(side, t, imus, views, head, cuffs[side], mount)
    out = args.out or args.recording.with_suffix(".fused.mcap")
    rows = [head_rows(head)]
    for side, hand in hands.items():
        rows += [cuff_rows(side, cuffs[side]), hand_rows(side, hand, head, cuffs[side])]
    write(out, rows, hands)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
