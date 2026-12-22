# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "april-glove[vision]",
#     "av>=18.1.1",
#     "dinov3",
#     "egohand",
#     "foxglove-schemas-protobuf>=0.4.0",
#     "huggingface-hub",
#     "mcap>=1.3",
#     "mcap-protobuf-support>=0.5",
#     "numpy>=2,<3",
#     "pillow",
#     "sam3",
#     "torch==2.9.1",
#     "torchvision==0.24.1",
#     # What SAM3 imports and does not declare.
#     "einops",
#     "psutil",
#     "pycocotools",
#     "setuptools<81",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-20T00:00:00Z"
# # SAM3 declares numpy 1, EgoHand needs 2, and SAM3 runs on 2.
# override-dependencies = ["numpy>=2,<3"]
#
# [tool.uv.sources.april-glove]
# url = "https://github.com/AprilRoboticsAI/april-glove-devkit/releases/download/wheel-0.1.0/april_glove-0.1.0-py3-none-any.whl"
#
# # What EgoHand's wheel needs and PyPI does not have, at the commit NVIDIA names.
# [tool.uv.sources.dinov3]
# git = "https://github.com/facebookresearch/dinov3.git"
# rev = "5aa7e93ab42ae3526291f6b4e3fcd22637e03326"
#
# [tool.uv.sources.egohand]
# url = "https://huggingface.co/aprilrobotics/april-soma-3d/resolve/9846a756b5db93b0ef7964693ccca6790b923456/egohand-1.0.0-py3-none-any.whl"
#
# [tool.uv.sources.sam3]
# git = "https://github.com/facebookresearch/sam3.git"
# rev = "2e0009e23f0ad0fbcbd0488df893d30d5c8c2565"
#
# [tool.uv.sources.torch]
# index = "pytorch-cu128"
#
# [tool.uv.sources.torchvision]
# index = "pytorch-cu128"
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Find the hands' keypoints in a head camera's video: segment the gloves, take a box around each
hand, estimate its keypoints.

    uv run examples/keypoints/keypoints.py HEAD_CAMERA.mcap [--recording RECORDING.mcap]

``HEAD_CAMERA.mcap`` gives the video and its fisheye calibration, ``RECORDING.mcap`` where the
markers were measured on each cuff, in place of an average cuff. What it writes is what
``examples/fused/fused.py`` reads, apart from the head's pose. See
``examples/keypoints/README.md`` for the formats, the weights and the hardware.

The markers are searched in every frame, since ``fused.py`` places a wrist only between cuff poses
less than 0.2 s apart. The two models run on every tenth. They are imported where they are loaded:
the rest runs without a graphics card.
"""

import argparse
import hashlib
import json
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from april_glove.cuff.detector import detect_cuffs, make_detector, pose_T
from april_glove.cuff.model import load_cuff_model, load_dictionary
from april_glove.hand import ObservedHand
from april_glove.vision.joints import crop_box, to_mediapipe
from april_glove.vision.mask import Mask
from april_glove.vision.rectify import project_point, rectify_image, rectify_mask, rectify_point
from april_glove.vision.sides import CUFF_THRESHOLD, choose_gloves, cuff_box, mask_box
from mcap.reader import make_reader
from mcap.writer import Writer
from mcap_protobuf.decoder import DecoderFactory

log = logging.getLogger("keypoints")

SIDES = ("left", "right")
CAMERA_TOPIC = "/ego/camera/0"
INTRINSICS_TOPIC = "/ego/camera/0/intrinsics"
MARKER_FAMILY = "custom aruco 3x3"
MARKER_SIZE_M = 0.03168
# The average of five measured cuffs a side, each within 1.1 mm of it: the markers' corners by
# their id, in mm in the cuff's frame.
AVERAGE_CUFFS_MM = {
    "left": {
        0: [[30.9, 14.8, -28.2], [2.9, 14.6, -42.9], [3.2, -17.0, -43.1], [31.2, -16.9, -28.3]],
        1: [
            [-15.1, 14.8, -41.7],
            [-41.8, 14.4, -24.6],
            [-41.6, -17.3, -24.9],
            [-14.9, -16.9, -42.0],
        ],
        2: [[-49.7, 14.3, -8.3], [-47.4, 14.1, 23.3], [-47.2, -17.6, 23.1], [-49.6, -17.4, -8.5]],
        3: [[-37.2, 14.0, 38.3], [-8.7, 14.1, 52.1], [-8.5, -17.6, 51.9], [-36.9, -17.7, 38.0]],
    },
    "right": {
        4: [[25.3, 16.1, -32.4], [-5.7, 16.7, -39.2], [-6.1, -15.0, -39.8], [24.8, -15.6, -33.0]],
        5: [
            [-23.0, 16.7, -33.9],
            [-44.1, 16.5, -10.3],
            [-44.5, -15.2, -10.8],
            [-23.4, -15.0, -34.4],
        ],
        6: [[-47.6, 16.1, 7.1], [-37.5, 15.4, 37.2], [-37.8, -16.3, 36.6], [-47.9, -15.6, 6.6]],
        7: [[-23.8, 14.9, 49.2], [7.3, 14.4, 55.5], [6.9, -17.2, 54.9], [-24.1, -16.8, 48.6]],
    },
}
DECODERS = {"h265": "hevc", "av1": "libdav1d"}

# The gloves as they look, and as they look overexposed.
PROMPTS = ("beige glove", "white glove")
SAME_GLOVE_IOU = 0.5
EVERY = 10
CUFF_MAX_AGE_NS = 300_000_000

SAM3 = {"repo_id": "facebook/sam3", "revision": "3c879f39826c281e95690f02c7821c4de09afae7"}
SOMA = {"repo_id": "nvidia/SOMA-X", "revision": "75acbe89a5082d2d36f1150bde8fb7d7b8d77f42"}
SOMA_FILES = [
    "SOMAHand.npz",
    "SOMA_neutral.npz",
    "SOMA_template_rig.usda",
    "SOMA_procedural_transforms.json",
    "MHR/mhr_model_lod1.pt",
    "MHR/base_body_lod1.obj",
    "MHR/SOMA_wrap_lod1.obj",
]
# EgoHand trained further on the gloves, with a readout of which joints are in sight.
EGOHAND = {
    "repo_id": "aprilrobotics/april-soma-3d",
    "filename": "glove3d-soma-vishead-20261202.ckpt",
    "revision": "9846a756b5db93b0ef7964693ccca6790b923456",
}
EGOHAND_SHA256 = "0819c54e65692a5bddc97629ba08f77c85c2c417fd9f77fbf013d3156a2a45f0"
SEEN = 0.5


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    D: np.ndarray  # OpenCV's four fisheye coefficients


@dataclass(frozen=True)
class Joints:
    """EgoHand's 25 joints of one hand, in the camera's frame."""

    metres: np.ndarray  # 25 x 3
    seen: np.ndarray  # 25, the probability that the camera sees each


# The gloves in a raw picture, each prompt's masks and their scores.
Segment = Callable[[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]
# The joints of the hands in a rectified picture, from its K and each side's square crop.
Regress = Callable[[np.ndarray, np.ndarray, Mapping[str, np.ndarray]], dict[str, Joints]]


# -- input --------------------------------------------------------------------------------------


def decoded(path: Path, *topics: str) -> Iterator[tuple[str, int, object]]:
    with path.open("rb") as stream:
        reader = make_reader(stream, decoder_factories=[DecoderFactory()])
        for _, channel, message, content in reader.iter_decoded_messages(topics=topics):
            yield channel.topic, message.log_time, content


def read_camera(head: Path) -> Camera:
    for _, _, message in decoded(head, INTRINSICS_TOPIC):
        if message.distortion_model != "kannala_brandt":
            raise SystemExit(f"{head}: a fisheye camera is needed, not {message.distortion_model}")
        return Camera(np.array(message.K).reshape(3, 3), np.array(message.D)[:4])
    raise SystemExit(f"{head} holds no camera intrinsics on {INTRINSICS_TOPIC}")


def average_cuffs() -> dict[str, dict[int, np.ndarray]]:
    """The corners of each cuff's markers, by their id, in the cuff's frame."""
    cuffs = {}
    for side, corners in AVERAGE_CUFFS_MM.items():
        markers = [{"id": i, "corners_m": np.array(mm) / 1000} for i, mm in corners.items()]
        spec = {"tag_size_m": MARKER_SIZE_M, "markers": markers}
        cuffs[side] = load_cuff_model(side, spec=spec)
    return cuffs


def read_cuffs(recording: Path) -> dict[str, dict[int, np.ndarray]]:
    """The same as measured on the recording's own cuffs."""
    cuffs = {}
    for topic, _, message in decoded(recording, *(f"/{side}/calibration/cuff" for side in SIDES)):
        if message.present and message.tag_family == MARKER_FAMILY:
            side = topic.split("/")[1]
            markers = [{"id": m.id, "corners_m": m.corners_m} for m in message.markers]
            spec = {"tag_size_m": message.tag_size_m, "markers": markers}
            cuffs[side] = load_cuff_model(side, spec=spec)
    if not cuffs:
        raise SystemExit(f"{recording} holds no calibration of '{MARKER_FAMILY}' markers")
    return cuffs


def video_frames(head: Path) -> Iterator[tuple[int, av.VideoFrame]]:
    """The camera's frames with their log times."""
    decoder = None
    for _, t, video in decoded(head, CAMERA_TOPIC):
        if decoder is None:
            decoder = av.CodecContext.create(DECODERS.get(video.format, video.format), "r")
            decoder.thread_type = "AUTO"
        packet = av.Packet(video.data)
        # The decoder gives frames back later than it takes them, with the pts they had.
        packet.pts = t
        yield from ((frame.pts, frame) for frame in decoder.decode(packet))
    if decoder is None:
        raise SystemExit(f"{head} holds no video on {CAMERA_TOPIC}")
    yield from ((frame.pts, frame) for frame in decoder.decode(None))


# -- models -------------------------------------------------------------------------------------


def load_sam3() -> Segment:
    import torch
    from huggingface_hub import hf_hub_download
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    weights = hf_hub_download(filename="sam3.pt", **SAM3)
    model = build_sam3_image_model(checkpoint_path=weights)
    processor = Sam3Processor(model, confidence_threshold=CUFF_THRESHOLD)

    def segment(rgb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        found = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(Image.fromarray(rgb))
            # A prompt each: two things named in one are read as one phrase.
            for prompt in PROMPTS:
                state = processor.set_text_prompt(prompt, state)
                masks, scores = state["masks"][:, 0], state["scores"].float()
                found.append((masks.cpu().numpy(), scores.cpu().numpy()))
        return found

    return segment


def load_egohand() -> Regress:
    import torch
    from april_visibility import install
    from huggingface_hub import hf_hub_download, snapshot_download
    from inference.pipeline.predictor import EgoHandPredictor

    checkpoint = Path(hf_hub_download(**EGOHAND))
    with checkpoint.open("rb") as stream:
        # Loading a checkpoint runs code from it, so only the one known by its hash is.
        if hashlib.file_digest(stream, "sha256").hexdigest() != EGOHAND_SHA256:
            raise SystemExit(f"{checkpoint} is not the checkpoint with SHA-256 {EGOHAND_SHA256}")

    # SAM3 turns this on for the whole process, and it moves EgoHand's joints by up to 0.5 mm.
    torch.backends.cuda.matmul.allow_tf32 = False
    # It logs a warning for every batch.
    logging.getLogger("inference.pipeline.predictor").setLevel(logging.ERROR)
    soma = snapshot_download(allow_patterns=SOMA_FILES, **SOMA)
    predictor = EgoHandPredictor.from_checkpoint(
        checkpoint, soma, batch_size=len(SIDES), dtype=torch.bfloat16
    )
    install(predictor.model, checkpoint)

    def regress(
        rgb: np.ndarray, K: np.ndarray, crops: Mapping[str, np.ndarray]
    ) -> dict[str, Joints]:
        bgr, sides = np.ascontiguousarray(rgb[:, :, ::-1]), list(crops)
        found = predictor.run(
            [bgr],
            ["picture"],
            {"picture": crops},
            sides,
            intrinsics_per_image={"picture": K.astype(np.float32)},
            defer_smoothing=True,
        )
        hands = {side: found[side]["picture"] for side in sides}
        return {
            side: Joints(hand["pred_keypoints_3d"] + hand["transl"], hand["pred_kp2d_visibility"])
            for side, hand in hands.items()
        }

    return regress


# -- one picture --------------------------------------------------------------------------------


def iou(a: np.ndarray, b: np.ndarray) -> float:
    width, height = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    both = max(width, 0) * max(height, 0)
    return both / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - both)


def one_per_glove(found: Sequence[tuple[np.ndarray, np.ndarray]], t: int) -> list[Mask]:
    """The masks of all prompts, with a glove that two of them found kept once, at its best. Left
    twice, it could be taken for both hands."""
    masks = [
        (prompt, Mask.from_image(image, score=score, frame_ns=t))
        for prompt, (images, scores) in enumerate(found)
        for image, score in zip(images, scores, strict=True)
    ]
    kept = []
    for prompt, mask in sorted(masks, key=lambda row: -row[1].score):
        others = (mask_box(other) for p, other in kept if p != prompt)
        if mask.area and all(iou(mask_box(mask), box) < SAME_GLOVE_IOU for box in others):
            kept.append((prompt, mask))
    return [mask for _, mask in kept]


def find_hands(
    rgb: np.ndarray,
    t: int,
    camera: Camera,
    cuffs: Mapping[str, np.ndarray],
    segment: Segment,
    regress: Regress,
) -> dict[str, tuple[Mask, ObservedHand]]:
    """Each side's glove and keypoints, in the picture without its lens distortion."""
    K, D = camera.K, camera.D
    size = (rgb.shape[1], rgb.shape[0])
    picture, K_flat = rectify_image(rgb, K, D)
    hints, boxes = {}, {}
    for side, T in cuffs.items():
        pixel = project_point(T[:3, 3], K, D)
        hints[side] = None if pixel is None else rectify_point(pixel, K, D, K_flat)
        box = cuff_box(T, K_flat, size)
        if box is not None:
            boxes[side] = box

    masks = [
        Mask.from_image(rectify_mask(mask.image(*size), K, D), score=mask.score, frame_ns=t)
        for mask in one_per_glove(segment(rgb), t)
    ]
    gloves = {side: masks[i] for side, i in choose_gloves(masks, hints, boxes, size).items()}
    if not gloves:
        return {}
    crops = {side: crop_box(mask_box(mask)) for side, mask in gloves.items()}
    hands = {}
    for side, joints in regress(picture, K_flat, crops).items():
        points = to_mediapipe(joints.metres).astype(float)
        pixels = points @ K_flat.T
        seen = to_mediapipe(joints.seen[:, None])[:, 0]
        hands[side] = (
            gloves[side],
            ObservedHand(
                keypoints_2d=pixels[:, :2] / pixels[:, 2:],
                keypoints_cam=points,
                keypoint_confidence=seen,
                occluded=tuple(seen < SEEN),
                score=gloves[side].score,
                bbox=tuple(mask_box(gloves[side])),
                frame_ns=t,
            ),
        )
    return hands


# -- the video ----------------------------------------------------------------------------------


def estimate(
    head: Path, cuffs: Mapping[str, dict[int, np.ndarray]], segment: Segment, regress: Regress
) -> Iterator[tuple[int, str, dict]]:
    """``(time, topic, message)`` of the cuffs, and on every tenth frame of the hands."""
    camera = read_camera(head)
    detector = make_detector(load_dictionary())
    crops, latest, count = {}, {}, dict.fromkeys(cuffs, 0)
    for index, (t, frame) in enumerate(video_frames(head)):
        _, fits, searches = detect_cuffs(
            frame.to_ndarray(format="gray"),
            detector,
            list(cuffs),
            cuffs,
            camera.K,
            camera.D,
            min_markers=2,
            max_reproj_px=3.0,
            rois=crops,
            roi_padding_px=96,
            fallback_upsample=2,
        )
        crops = {side: search.next_roi for side, search in searches.items()}
        for side, fit in fits.items():
            if fit is not None:
                latest[side] = t, pose_T(fit[0], fit[1])
                yield t, f"/hand/{side}/cuff_pose_cam", {"T": latest[side][1].tolist()}

        if index % EVERY:
            continue
        near = {side: T for side, (at, T) in latest.items() if t - at <= CUFF_MAX_AGE_NS}
        if near:
            rgb = frame.to_ndarray(format="rgb24")
            hands = find_hands(rgb, t, camera, near, segment, regress)
            for side, (mask, hand) in hands.items():
                count[side] += 1
                yield t, f"/hand/{side}/vision/cam0/mask", mask.to_payload()
                yield t, f"/hand/{side}/vision/cam0/view", hand.to_payload()
        if index % (100 * EVERY) == 0:
            log.info("frame %d, hands found: %s", index, count)


def write(path: Path, rows: Iterator[tuple[int, str, dict]]) -> None:
    with path.open("wb") as stream:
        writer = Writer(stream)
        writer.start()
        schema = writer.register_schema("Json", "jsonschema", b'{"type":"object"}')
        channels = {}
        for t, topic, message in rows:
            if topic not in channels:
                channels[topic] = writer.register_channel(topic, "json", schema)
            writer.add_message(channels[topic], t, json.dumps(message).encode(), t)
        writer.finish()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("head", type=Path, help="the head camera's video and calibration")
    parser.add_argument(
        "--recording", type=Path, help="the gloves' recording, for its own cuffs' measured markers"
    )
    parser.add_argument("-o", "--out", type=Path, help="default: HEAD.keypoints.mcap")
    args = parser.parse_args()
    logging.basicConfig(format="%(asctime)s %(message)s")
    log.setLevel(logging.INFO)

    out = args.out or args.head.with_suffix(".keypoints.mcap")
    cuffs = read_cuffs(args.recording) if args.recording else average_cuffs()
    write(out, estimate(args.head, cuffs, load_sam3(), load_egohand()))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
