# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

The developer kit for the April Glove: an offload tool that turns a pair of gloves' SD cards
into one MCAP per take, example scripts, and the documentation of the recording
format. It is a reference implementation for people who build their own processing on the
gloves.

## Layout

- `src/april_glove_devkit/` — the package (`import april_glove_devkit`).
- `examples/` — one subfolder per example, each with its own script and `README.md`, for
  syncing gloves, rendering pressure video, and combining gloves with a head camera.
- `docs/` — short pages: guides to recording a take, one page per command, what the firmware
  writes to a card, and the reference of what a recording holds.

## Commands

```bash
uv sync
uv run ruff check .
prek run --all-files    # ruff check and format, uv lock --check, gitleaks
```

## Keep it small

The kit is read by people who build on it, so the code is the explanation.

- **The code explains itself.** Names and structure say what it does. A comment or docstring
  says why, in the present tense, and only where the code cannot. What changed and why it
  changed belongs in the commit message.
- **Nothing ahead of need.** No file, module, flag, option or document is added until the
  code in the same change uses it. A module is split when it has outgrown one file.
- **A short README.** It holds the install and the commands. A page under `docs/` is written
  when the code it describes exists.

## Conventions

- Python 3.11 or newer; always go through `uv run`.
- No credentials, tokens, keys or passwords in the tree, and no recordings.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/).
- A dependency is declared in `pyproject.toml`; nothing is made importable through
  `sys.path` or `PYTHONPATH`. The kit runs from a clean machine with `uv` alone, so prefer
  a Python dependency over a binary the user has to install.
