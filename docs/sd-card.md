# What a glove writes to its SD card

Each glove records onto its own card. This page describes the folders and files the
firmware leaves there.

## One folder per recording

```
SESS0001/
  stream.mcap
SESS0002/
  stream.mcap
  stream.mcap.part002
  stream.mcap.part003
```

- Every recording gets a folder of its own at the root of the card: `SESS` and a number.
- A new recording takes the highest number on the card plus one. Earlier recordings stay on
  the card until they are deleted.
- On an emptied card the numbers start again at `SESS0001`. A number names a session on one
  card: the two gloves of one take usually carry different numbers.
- The glove has no calendar clock, so the dates the card shows for these folders and files
  are arbitrary. A take gets its date when it is offloaded.

## Inside a folder

- `stream.mcap` is the recording: an MCAP written record by record, without chunks and
  without an index.
- The card's file system, FAT32, holds files of up to 4 GB. A recording that reaches
  4000 MB, after roughly an hour, continues in `stream.mcap.part002`, then `part003`, and so
  on.
- The parts are one file cut at an arbitrary byte. Joined in order they are the MCAP; a part
  alone is not one.

## How a recording ends

- **Stopped:** the file is closed with the MCAP's end records, still without an index.
- **Power lost:** the file ends in the middle of a record. Everything before it is intact.
- **Card full:** with under 20 MB free the firmware stops the recording and closes the file
  as when it is stopped.

[Offloading a take](offload.md) turns these files into indexed MCAPs.
