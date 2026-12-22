# Offloading a take

A take is on two SD cards, one in each glove. The cards are read one after the other, so a
card reader with one slot is enough.

## Steps

1. Run `uv run april-glove offload`. It waits for a card.
2. Insert the first glove's card, left or right. The command writes that glove's file and
   asks for the other glove's card.
3. Eject the card and take it out.
4. Insert the other glove's card. The command writes that glove's file, then the recording
   of both gloves, and ends.

## Which take is offloaded

The newest one on each card: the session folder with the highest number. A card that holds
`SESS0001`, `SESS0002` and `SESS0003` gives `SESS0003`. To get an earlier take, name its
folder (below).

The cards are only read. Nothing on them is changed or deleted.
[What a glove writes to its SD card](sd-card.md) describes these folders.

## Result

```
recordings/<date>_<time>/
  left.mcap         the left glove
  right.mcap        the right glove
  recording.mcap    both gloves, their messages interleaved by log time
```

Each file is a chunked, compressed and indexed MCAP.

## Other cases

- **One glove only:** press Ctrl-C while the command waits for the second card. The first
  glove's file is a complete recording; no `recording.mcap` is written.
- **The other glove later:** `uv run april-glove offload --out recordings/<date>_<time>`
  waits only for the glove that folder misses.
- **A session that is not the newest, or one already copied from a card:** name its folder,
  `uv run april-glove offload CARD/SESS0007`. Add `--out` to put it into a take's folder
  that exists.
- **The same card twice:** the command says which glove's card it is and keeps waiting.

## Troubleshooting

- **The command keeps waiting with a card in the reader.** The card is not mounted, or it is
  mounted where the command does not look. Open the card in the file manager, or name it:
  `uv run april-glove offload /path/to/card`.
- **`... is not a glove's recording`.** The newest session holds no glove messages, as when
  a glove was switched on and off again. Name the session folder of the take you want.
- **`missing MCAP fragment(s) in ...`.** A long take is cut into `stream.mcap`,
  `stream.mcap.part002`, `part003`..., and one of them is not on the card.
- **`could not download mcap CLI`.** Reading a session runs Foxglove's
  [`mcap` command-line tool](https://github.com/foxglove/mcap/releases). Without one on
  `PATH`, the kit downloads its pinned release the first time, which needs the internet.
  Connect once, or install it and put it on `PATH`.
- **`... exists; it is not overwritten`.** The take's folder has that glove's file, or its
  recording, already. Run the command without `--out` to start a new take.
- **`warning: one glove recorded far fewer messages than the other`.** The two newest
  sessions are probably different takes. Offload each glove's session folder by name.

## Linux, macOS and Windows

The kit is developed and tested on Linux. Windows support is experimental. The `mcap`
command-line tool it downloads exists for Linux, macOS and Windows, on x86_64 and on ARM.
Finding the cards depends on the system too. `find_cards` in
`src/april_glove_devkit/offload.py` lists the folders the command looks in: the usual ones on
Linux, and `/Volumes` on macOS. On Windows a card is a drive, so name it,
`uv run april-glove offload E:\`, or add your drives to that list.

## Two cards, one take

- **Pairing the sessions.** The command pairs the newest session of each card. Start and stop
  both gloves together, or offload after each take, so the newest sessions are one take. When
  one glove has an extra session, name the session folders. The command warns when one glove
  has far fewer messages than the other.
- **Relating the clocks.** Each glove stamps its messages with its own clock, and the
  recording keeps those stamps.
  [Synchronising the two gloves](recording-format.md#synchronising-the-two-gloves) aligns
  them.
