"""The ``april-glove`` command."""

import argparse
import os
import sys
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from mcap.exceptions import McapError

from april_glove_devkit import offload
from april_glove_devkit.recording import RecordingError

CARD_POLL_SECONDS = 1.0
# Two gloves record nearly the same number of messages in a take. Below this ratio the two
# sessions are probably different takes.
SAME_TAKE_MESSAGE_RATIO = 0.8

# The logo of assets/april-logo.svg, pixel by pixel: light on a dark square.
LOGO = (".....", ".#.#.", ".###.", "...#.", ".....")
LOGO_LIGHT, LOGO_DARK = (241, 236, 226), (27, 26, 24)

STEPS = """\
  1. Insert one glove's SD card, left or right. Its newest take is copied;
     nothing on the card is changed.
  2. Swap in the other glove's card. The two gloves are then merged into
     recording.mcap.
  Ctrl-C stops; a glove copied so far is kept.  More: docs/offload.md
"""


def main() -> int:
    parser = argparse.ArgumentParser(prog="april-glove")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser(
        "offload", help="offload a take from the gloves' SD cards, read one after another"
    )
    command.add_argument(
        "cards",
        nargs="*",
        type=Path,
        metavar="CARD",
        help="an SD card or a session folder to offload now, instead of waiting for the cards",
    )
    command.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="the take's folder, to add a glove to it; without it, a new recordings/<date>_<time>",
    )
    command.set_defaults(run=_offload)
    arguments = parser.parse_args()
    try:
        arguments.run(arguments)
    except (offload.OffloadError, RecordingError, McapError, OSError) as error:
        sys.stdout.flush()  # what led to the error comes first, also when piped
        print(f"{_red('error:')} {error}", file=sys.stderr)
        return 1
    return 0


def _offload(arguments: argparse.Namespace) -> None:
    cards: list[Path] = arguments.cards
    folder = arguments.out or Path("recordings", f"{datetime.now():%Y-%m-%d_%H-%M-%S}")
    _header(
        _bold("April Glove developer kit") + _dim(" · offload"),
        "Adds a glove to the take in"
        if len(offload.missing_gloves(folder)) == 1
        else "Copies one take from the gloves' SD cards into",
        f"{folder}/",
    )
    if not cards:
        print(STEPS)
    try:
        for card in cards or _sessions_as_inserted(folder):
            session = offload.newest_session(card)
            parts = sorted(session.glob("stream.mcap*"))
            in_parts = f" in {len(parts)} parts" if len(parts) > 1 else ""
            size = _size(sum(part.stat().st_size for part in parts))
            print(
                f"{_bold(offload.side_of(session) + ' glove')}  {session}  {_dim(size + in_parts)}"
            )
            with _ProgressBar("offloading") as bar:
                side, glove = offload.offload_glove(session, folder, progress=bar)
            output = folder / f"{side}.mcap"
            print(
                f"  {_green('✓')} {output.name}  {_size(output.stat().st_size)} · "
                f"{glove.messages:,} messages · {_duration(glove.duration_ns)}"
            )
            device = [
                f"{name} {glove.device[key]}"
                for key, name in (
                    ("device_id", "device"),
                    ("firmware_version", "firmware"),
                    ("tactile_version", "mat version"),
                )
                if key in glove.device
            ]
            if device:
                print(_dim("    " + " · ".join(device)))
            if not glove.complete:
                print(
                    f"  {_yellow('note:')} the {side} glove stopped in the middle of a record, "
                    "as when it\n        loses power; everything before it is kept"
                )
            print()
    except KeyboardInterrupt:
        print("\n")
    missing = offload.missing_gloves(folder)
    if len(missing) == 1:
        print(
            f"The {missing[0]} glove is missing: "
            f"`uv run april-glove offload --out {folder}` adds it.\n"
        )
    if not missing:
        with _ProgressBar("merging") as bar:
            messages = offload.merge_gloves(folder, progress=bar)
        print(f"  {_green('✓')} {offload.RECORDING}  both gloves\n")
        if min(messages.values()) < SAME_TAKE_MESSAGE_RATIO * max(messages.values()):
            print(
                f"{_yellow('warning:')} one glove recorded far fewer messages than the other. If "
                "these are two\n         different takes, offload each glove's session folder "
                "by name.\n"
            )
    written = [folder / name for name in ("left.mcap", "right.mcap", offload.RECORDING)]
    written = [path for path in written if path.exists()]
    if written:
        print(f"{_bold('Done:')} {folder}/  {_dim('  '.join(path.name for path in written))}")
        _next_steps(written[-1], both_gloves=not missing)


def _next_steps(recording: Path, both_gloves: bool) -> None:
    clap_sync = "uv run examples/clap_sync/clap_sync.py"
    draw_pressure = "uv run examples/tactile_processing/tactile_processing.py"
    if both_gloves:
        # The pressure video keeps the times of the file it is drawn from, so it has to be drawn
        # from the synced one.
        print(
            f"\n{_bold('If you clapped to sync the gloves')}, run these in order:\n"
            f"  1. {clap_sync} {recording}\n"
            f"  2. {draw_pressure} {recording.with_name('recording_synced.mcap')}\n"
            f"\n{_bold('If you did not clap')}, draw the pressure directly:"
        )
    else:
        print("\nTo draw the pressure:")
    print(f"  {draw_pressure} {recording}")
    if both_gloves:
        print(f"\n{_bold('If you used a head camera')}, go on with docs/full-pipeline.md.")


def _sessions_as_inserted(folder: Path) -> Iterator[Path]:
    """The session of each glove the take's folder misses, as its card is inserted."""
    asked: list[str] = []
    seen: set[Path] = set()
    while missing := offload.missing_gloves(folder):
        if missing != asked:
            print(f"Waiting for the SD card of the {' or '.join(missing)} glove …\n")
            asked = missing
        mounted = {offload.newest_session(card) for card in offload.find_cards()}
        for session in sorted(mounted - seen):
            side = offload.side_of(session)
            if side in offload.missing_gloves(folder):
                yield session
            else:
                print(f"{session} is the {side} glove's, which is offloaded already.")
        seen = mounted
        time.sleep(CARD_POLL_SECONDS)


def _header(*lines: str) -> None:
    """The logo with the lines beside it."""
    if _styled():
        light, dark = ";".join(map(str, LOGO_LIGHT)), ";".join(map(str, LOGO_DARK))
        logo = [
            f"\033[38;2;{light};48;2;{dark}m"
            + row.replace("#", "██").replace(".", "  ")
            + "\033[0m"
            for row in LOGO
        ]
    else:
        # Without colour the dark square is the terminal's; only the light pixels are drawn.
        logo = [row[1:4].replace("#", "██").replace(".", "  ") for row in LOGO[1:4]]
    top = (len(logo) - len(lines)) // 2
    for index, row in enumerate(logo):
        line = lines[index - top] if 0 <= index - top < len(lines) else ""
        print(f"  {row}   {line}".rstrip())
    print()


def _styled() -> bool:
    """Whether the output is a terminal that takes colour: https://no-color.org."""
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _style(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _styled() else text


def _bold(text: str) -> str:
    return _style(text, "1")


def _dim(text: str) -> str:
    return _style(text, "2")


def _green(text: str) -> str:
    return _style(text, "32")


def _yellow(text: str) -> str:
    return _style(text, "33")


def _red(text: str) -> str:
    return _style(text, "31")


_BAR_WIDTH = 20


class _ProgressBar:
    """Single-line TTY progress bar for an offload or merge; silent when stdout is not a TTY."""

    def __init__(self, label: str) -> None:
        self._label = label
        self._tty = sys.stdout.isatty()
        self._shown = False
        self._ratio = 0.0
        self._seen: set[str] = set()

    def __enter__(self) -> "_ProgressBar":
        return self

    def __exit__(self, *_: object) -> None:
        if self._shown:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self._shown = False

    def __call__(self, update: offload.Progress) -> None:
        if not self._tty:
            return
        self._seen.add(update.stage)
        if update.stage == "download":
            ratio = (
                min(max(update.done / update.total, 0.0), 1.0)
                if update.done is not None and update.total
                else 0.0
            )
            self._draw("downloading", ratio)
            return
        self._ratio = max(self._ratio, self._overall(update))
        self._draw(self._label, self._ratio)

    def _overall(self, update: offload.Progress) -> float:
        stage_ratio = (
            min(max(update.done / update.total, 0.0), 1.0)
            if update.done is not None and update.total
            else 0.0
        )
        if update.stage == "join":
            return 0.20 * stage_ratio
        if update.stage == "recover":
            start = 0.20 if "join" in self._seen else 0.0
            return start + (0.70 - start) * stage_ratio
        if update.stage == "merge":
            start = 0.70 if "recover" in self._seen else (0.20 if "join" in self._seen else 0.0)
            return start + (0.97 - start) * stage_ratio
        return 0.98

    def _draw(self, label: str, ratio: float) -> None:
        filled = round(ratio * _BAR_WIDTH)
        bar = "█" * filled + _dim("░" * (_BAR_WIDTH - filled))
        sys.stdout.write(f"\r\033[K  {label:11} {bar}  {ratio * 100:3.0f}%")
        sys.stdout.flush()
        self._shown = True


def _size(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def _duration(nanoseconds: int) -> str:
    seconds = round(nanoseconds / 1e9)
    hours, minutes = divmod(seconds // 60, 60)
    if hours:
        return f"{hours} h {minutes} min"
    if minutes:
        return f"{minutes} min {seconds % 60} s"
    return f"{seconds} s"
