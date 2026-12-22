"""Open a recording and read its gloves' device records and calibrations."""

from pathlib import Path

from april_glove.tactile import pressure
from mcap.reader import make_reader

SIDES = ("left", "right")


class RecordingError(Exception):
    """A file the kit does not read."""


def open_gloves(recording: Path) -> dict[str, dict[str, str]]:
    """The device record of each glove in a recording; a ``RecordingError`` without any."""
    with recording.open("rb") as stream:
        records = {record.name: record.metadata for record in make_reader(stream).iter_metadata()}
    devices = {side: records[f"device_{side}"] for side in SIDES if f"device_{side}" in records}
    if not devices:
        raise RecordingError(f"{recording} holds no glove's recording")
    return devices


def read_tactile_calibrations(recording: Path) -> dict[str, pressure.TactileCalibration]:
    """Each glove's ``TactileGainCalibration`` message from a recording, keyed by side."""
    calibrations: dict[str, pressure.TactileCalibration] = {}
    with recording.open("rb") as stream:
        reader = make_reader(stream)
        summary = reader.get_summary()
        topics: list[str] | None = None
        if summary is not None:
            topics = [
                channel.topic
                for channel in summary.channels.values()
                if (schema := summary.schemas.get(channel.schema_id)) is not None
                and pressure.is_calibration_schema(schema.name)
            ]
            if not topics:
                return calibrations
        for schema, channel, message in reader.iter_messages(topics=topics):
            if schema is None or not pressure.is_calibration_schema(schema.name):
                continue
            cal = pressure.decode_calibration(message.data)
            if not cal.present:
                continue
            side = cal.hand or channel.topic.lstrip("/").split("/", 1)[0]
            if side in SIDES:
                calibrations[side] = cal
                if len(calibrations) == len(SIDES):
                    break
    return calibrations
