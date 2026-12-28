# Contributing to Mister Fritz

Thanks for the interest. This is a personal project that's growing into something
others can use; pull requests are welcome.

## Development setup

```bash
git clone https://github.com/NickSanft/MisterFritz.git
cd MisterFritz

# Windows
py -3.12 -m venv .venv
.venv\Scripts\activate
# macOS / Linux
python3.12 -m venv .venv
source .venv/bin/activate

# Core + dev tooling. Deliberately torch-free — the GPU stack lives in
# the [voice] and [image] extras and the test suite does not need it.
# `-c requirements.txt`: at the versions he ships with, as CI installs them.
pip install -c requirements.txt -e ".[dev]"
```

To run him you will also need [Ollama](https://ollama.com) running locally; the
tests don't need it. See
[README.md](README.md) for the full list of models to pull.

## Running tests

```bash
pytest tests/ -v
```

For coverage:

```bash
pytest tests/ --cov=. --cov-report=term-missing
```

CI requires ≥ 60% coverage to pass.

The desktop app has tests of its own. From `desktop/`, after `pnpm install`:

```bash
pnpm test:run
pnpm build
cargo test --locked --features custom-protocol --lib --manifest-path src-tauri/Cargo.toml
```

[desktop/README.md](desktop/README.md) says more, under *Test*.

## Linting

```bash
ruff check .
```

CI runs the same command. Fix any reported issues before opening a PR.

## Branching and commits

- Branch off `master`. Use a short descriptive name (`fix-chroma-lock`,
  `add-weather-tool`).
- Keep commits focused. One logical change per commit is ideal but not required.
- Commit messages: first line is a short imperative summary (under 72 chars).
  Body explains the *why* if it's not obvious from the diff.
- Don't squash PRs into a single uninformative commit. Multiple meaningful
  commits are better than one mega-commit.

## Pull requests

- Open against `master`.
- Fill in the PR template — at minimum a one-paragraph summary and a
  test-plan checklist.
- All checks must pass: tests, coverage gate, lint, `python scripts/check_imports.py`,
  and the desktop app's build and tests.
- Don't include regenerated artifacts in commits — the Mermaid diagrams
  (`mister_fritz_diagram.mmd`, `document_engine_diagram.mmd`) are rewritten
  on every import. They are gitignored; render them with any Mermaid viewer.

## Adding a new agent tool

Tools live in [agent_tools.py](agent_tools.py) and are registered in
`get_conversation_tools_description()` at the bottom of the file. Add a new
`@tool(parse_docstring=True)` function, write its docstring carefully (the
LLM uses it to decide when to call), and add a `(tool, "short description")`
entry to the registry dict. Drop-in tools that live in `skills/` and expose a
`register() -> dict` function are auto-discovered. A new top-level module has
to be named in `py-modules` in [pyproject.toml](pyproject.toml); a test checks it.

Say what it sends out of the owner's PC, and to whom, in
[leaves.json](desktop/src/control/leaves.json), or that it sends nothing
(`stays`): the desktop app shows that list as *What leaves this PC*, and a test
asks for every tool, address and library.

## Adding a new slash command

Slash commands live in [bot_commands.py](bot_commands.py), inside the
`FritzCommands` cog (`/gw2` has a cog of its own, `GW2Commands`). Use
`@app_commands.command(...)`, and add the command to the README's table, where a
test looks for it. If the command mutates
state and should only be available to admins, wrap the body with
`if not await _require_admin(interaction): return`.

## Adding a new env-var knob

Don't hardcode tunables. Put them in [fritz_utils.py](fritz_utils.py) with
a sensible default. Each needs a line in [.env.example](.env.example), a row in
the README's *Configuration Reference*, and a place in one of the three lists in
[bring_over.py](bring_over.py) (`BROUGHT`, `HIS_PLACES` or `LEFT_BEHIND`), which
say what comes along when an older Fritz is brought over. Tests ask for all three.

## Changing a picture

His icons, and his picture, banners and seals for Discord, are drawn by
[`art/build.py`](art/build.py), from marks kept as numbers: his face's in
`desktop/model/design/face.json`, the desktop app's sigils in `Sigil.tsx`, and
the rest in `art/design/marks.json`. On the banners he is drawn from the model
the desk wears, in a pose of `art/design/poses.json`. Change those, never a PNG.
Then run

```
python art/build.py
```

and look at what it drew at the size it is seen at. `tests/test_art.py` draws
everything again and compares, so one that is out of date fails it. A seal
that changes gets the next number in `discord_art/seals.json`, which is how
every Fritz knows to put the new one on Discord. The marks are all rights
reserved, whatever the scripts' own licence: see the `NOTICE` beside them.

## Reporting bugs

Open a GitHub issue using the **Bug report** template. Include the bot
version (`/about` in Discord shows it, and so does *Settings › About* in the
desktop app), the relevant log lines, and a
reproduction if possible.
