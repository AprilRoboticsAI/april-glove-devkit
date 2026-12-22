"""Offload a take from the gloves' SD cards into a folder.

A glove writes each take into a folder of its own on its card, ``SESS0001``, ``SESS0002``
and so on. The take is one MCAP without chunks or an index, cut wherever a file reaches the
firmware's size limit: ``stream.mcap``, then ``stream.mcap.part002``, ``part003``... A glove
that loses power stops in the middle of a record. ``april_glove.offload`` joins and recovers
such a session into one indexed MCAP.

The cards are read one after another, so a take is gathered in a folder: each glove's
session as ``left.mcap`` or ``right.mcap``, and once both are there ``recording.mcap``, the
two gloves interleaved by log time. All three are chunked, compressed and indexed. The folder
is the only state: a glove is offloaded when its file is there.

The two gloves' cards share no take id, so the session offloaded from a card is its newest,
unless a session is named. The cards are only read.
"""

import getpass
import struct
from dataclasses import dataclass
from pathlib import Path

from april_glove.offload import OffloadError, Progress, ProgressCallback, offload_and_merge
from mcap.exceptions import McapError
from mcap.reader import make_reader
from mcap.records import Channel, Message
from mcap.stream_reader import StreamReader

from april_glove_devkit.recording import SIDES

__all__ = ["OffloadError", "Progress", "ProgressCallback"]

RECORDING = "recording.mcap"


@dataclass(frozen=True)
class Glove:
    """What one glove's session held."""

    messages: int
    # False when the session stops in the middle of a record: everything before it is kept.
    complete: bool
    # The glove's device record: its id, firmware, and the version of its pressure mat.
    device: dict[str, str]
    # From the first message's log time to the last's.
    duration_ns: int


def find_cards() -> list[Path]:
    """The mounted volumes that hold glove sessions."""
    user = getpass.getuser()
    roots = (Path("/media", user), Path("/run/media", user), Path("/mnt"), Path("/Volumes"))
    cards: list[Path] = []
    for root in roots:
        try:
            volumes = [root, *root.iterdir()] if root.is_dir() else []
        except OSError:
            continue
        for volume in volumes:
            try:
                if volume.is_dir() and _sessions(volume):
                    cards.append(volume)
            except OSError:
                continue
    return sorted(cards)


def newest_session(source: Path) -> Path:
    """The session to offload from a card, its newest, or the session folder that is named."""
    if (source / "stream.mcap").is_file():
        return source
    sessions = _sessions(source)
    if not sessions:
        raise OffloadError(f"{source} is neither a glove's SD card nor one of its sessions")
    return sessions[-1]


def side_of(session: Path) -> str:
    """Which glove wrote a session: the side in the topic of its first message.

    The first message is in ``stream.mcap``: the firmware cuts a take at a size limit far
    beyond it.
    """
    topics: dict[int, str] = {}
    try:
        with (session / "stream.mcap").open("rb") as stream:
            for record in StreamReader(stream).records:
                if isinstance(record, Channel):
                    topics[record.id] = record.topic
                elif isinstance(record, Message):
                    side = topics.get(record.channel_id, "").removeprefix("/").split("/")[0]
                    if side in SIDES:
                        return side
                    break
    except (FileNotFoundError, McapError, struct.error, UnicodeDecodeError):
        pass
    raise OffloadError(f"{session} is not a glove's recording")


def missing_gloves(folder: Path) -> list[str]:
    """The gloves a take's folder holds no file of."""
    return [side for side in SIDES if not (folder / f"{side}.mcap").exists()]


def offload_glove(
    session: Path, folder: Path, *, progress: ProgressCallback | None = None
) -> tuple[str, Glove]:
    """Write a glove's session into a take's folder, as ``left.mcap`` or ``right.mcap``."""
    side = side_of(session)
    output = folder / f"{side}.mcap"
    if output.exists():
        raise OffloadError(f"{output} exists; it is not overwritten")
    # The progress lines of the mcap tool are left out; the result says what the take held.
    result = offload_and_merge([session], output, log=lambda line: None, progress=progress)
    with output.open("rb") as stream:
        reader = make_reader(stream)
        statistics = reader.get_summary().statistics
        devices = {record.name: record.metadata for record in reader.iter_metadata()}
    return side, Glove(
        messages=statistics.message_count,
        complete=not result.lost_trailing_data,
        device=devices.get(f"device_{side}", {}),
        duration_ns=statistics.message_end_time - statistics.message_start_time,
    )


def merge_gloves(folder: Path, *, progress: ProgressCallback | None = None) -> dict[str, int]:
    """Write both gloves of a take's folder as its ``recording.mcap``.

    Gives the number of messages of each glove.
    """
    output = folder / RECORDING
    if output.exists():
        raise OffloadError(f"{output} exists; it is not overwritten")
    gloves = {side: folder / f"{side}.mcap" for side in SIDES}
    offload_and_merge(gloves.values(), output, log=lambda line: None, progress=progress)
    return {side: _message_count(glove) for side, glove in gloves.items()}


def _message_count(path: Path) -> int:
    with path.open("rb") as stream:
        summary = make_reader(stream).get_summary()
    return summary.statistics.message_count if summary and summary.statistics else 0


def _sessions(card: Path) -> list[Path]:
    """A card's session folders, oldest first."""
    folders = (path for path in card.glob("SESS*") if path.is_dir() and path.name[4:].isdigit())
    return sorted(folders, key=lambda path: int(path.name[4:]))
