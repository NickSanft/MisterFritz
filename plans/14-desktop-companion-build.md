# 14 (build). Desktop companion — the build plan for Claude Code

[← back to index](README.md) · [plan 14 — why and what](14-desktop-companion.md) · [decisions](DECISIONS.md)

_Written November 2026 as the execution companion to plan 14. Plan 14 holds the reasoning, the interview decisions, the risks and the open questions; this document holds what to type. Signatures and behaviours below were read from the working trees at MisterFritz `aecfe90`, LorraineAtelier `d62b7ec` and DivoraVoiceMod `c9f066b`. Line numbers are given as a courtesy and **will drift — find the symbol, don't trust the line.**_

---

## 0. How to work this plan

**Order.** Sections 3 and 4 are PR-sized units in dependency order: P0 → P5 (brain prerequisites), then Spike 0, then PR 1 … PR 17. A PR is done when its *Tests* pass and its *Acceptance* line is true. Do not start a body PR before its brain dependency is merged; the dependency is stated on each.

**Gates.** Three things stop the line and go back to the owner: Spike 0 failing its table (§ 4.1); any test in § 3 that would require weakening an existing test; and any decision in § 7 whose default you cannot apply (for example Q1, hardware you cannot see).

**Repo conventions (brain).** Python ≥ 3.12, `ruff check .` (E/F/W, line length 160, E501/E701 ignored), `pytest tests/ -v`, `python scripts/check_imports.py`. New tunables go in the `# Tunables` block of `fritz_utils.py` (below `_at_least_one`, as `TTS_MAX_CONCURRENCY` does), in `.env.example`, *and* in the root README's **Configuration Reference** (`CONTRIBUTING.md:85-88`), batched in one commit per `plans/README.md`'s "one batched config-knob PR". Butler-voiced errors go through `bot_adapters.fritz_error`. Nothing user-visible leaks a raw exception.

**Repo conventions (body, `desktop/`).** pnpm ≥ 10, Node ≥ 20 (*as built, PR 7*: pnpm 12, `package.json`'s `packageManager`; Node 22.12+, 24 or 26+, the locked vitest 5's range), Rust stable with **MSRV 1.89** (DivoraVoice's `rust-version`; the lifted `mark_non_rude` uses `std::ptr::without_provenance_mut`, Rust ≥ 1.84 — Lorraine's 1.77 is too low), Tauri 2.11.x pinned to Lorraine's lockfile versions (tauri 2.11.3, tauri-build 2.6.3, tauri-plugin-global-shortcut 2.3.2, windows 0.61, webview2-com 0.38). `pnpm build` runs `check-no-input.mjs`, `check-no-css-animation.mjs` and the protocol check (*as built, PR 7*: `check-paced.mjs` and `check-no-css-animation.mjs`, then `tsc --noEmit`, which type-checks `src/shared/protocol.ts`, and `vite build`, then `check-no-css-animation.mjs --dist` on the built pages; there is no `check-no-input.mjs` yet, and protocol drift is held by `tests/test_gen_protocol_ts.py` in the core job, so the build needs no Python). **Type-check Rust with `cargo check --manifest-path src-tauri/Cargo.toml` (no feature needed; it doesn't clobber), and never run a bare `cargo test`/`cargo build` in `src-tauri/` without `--features custom-protocol`** — without it the debug exe is rebuilt as a dev build that loads `localhost:1431` and every window shows "refused to connect" (Lorraine's `CLAUDE.md`). PowerShell mangles `git commit -m` when the message has embedded double quotes or a bare `/`: use single-quoted ASCII, or pipe a heredoc to `git commit -F -` from a Bash shell.

**Source trees you need on disk, read-only:** `LorraineAtelier/` (private — copy plumbing, never gift content or history; the lift list is plan 14 Appendix B) and `DivoraVoiceMod/` (MIT — lift the files named in § 4 with their licence header intact).

**When the owner is not there**, apply the defaults in § 7 and say which you applied at the top of the PR description.

---

## 1. Target layout

```
MisterFritz/
  companion_protocol.py          # pydantic models: the wire, versioned (§ 2)
  companion_api.py               # WebSocketRoute /companion, sessions, turn runner, widget feed (Ph3)
  companion_tts.py               # SentenceChunker + TTS worker (Ph2, PR 9)
  google_mcp.py                  # MultiServerMCPClient → owner-only tools (Ph4, PR 15)
  main_local.py                  # the brain without Discord (P1)
  scripts/gen_protocol_ts.py     # companion_protocol.py → desktop/src/shared/protocol.ts
  tests/test_companion_protocol.py
  tests/test_companion_api.py
  tests/test_companion_tts.py
  tests/test_google_mcp.py
  desktop/
    package.json  pnpm-lock.yaml  vite.config.ts  tsconfig.json  vitest.config.ts
    tailwind.config.js  postcss.config.js
    index.html        # avatar window page
    prompt.html       # prompt window page
    control.html      # control (settings) window page
    wallpaper.html    # Ph3
    src/
      avatar/   main.tsx  VrmActor.ts  PacedLoop.ts  LipSync.ts  Bubble.tsx  state.ts  hitRect.ts
      prompt/   main.tsx  Prompt.tsx
      control/  main.tsx  Control.tsx  sections/{Brain,Avatar,Hotkeys,Appearance,About}.tsx
      wallpaper/ main.tsx  StudyCircle.ts  widgets/{Clock,Weather,Desk,Agenda,Inbox}.tsx   # Ph3
      shared/   companion.ts  protocol.ts(generated)  settings.ts  motion.ts  inOrder.ts(lifted)  tauri.ts
      divora/   tokens.css(synced)  theme.ts  fonts/*.woff2  sigils/{index.ts,*.svg}  components/*.tsx(ported)
    src-tauri/
      Cargo.toml  tauri.conf.json  build.rs  capabilities/default.json  icons/
      src/
        main.rs  lib.rs
        overlay_machine.rs   # lifted from DivoraVoice, charms/recorder removed
        overlay_windows.rs   # lifted from DivoraVoice, trimmed (§ 4.2)
        non_rude.rs          # mark_non_rude / unmark_non_rude (from divora-capture native/window.rs)
        windows_ext.rs       # park/unpark, WS_EX_TOOLWINDOW, set_focusable, monitor helpers
        cursor.rs            # 15 Hz cursor poll → `cursor` event
        hook.rs              # from Lorraine (generic WH_MOUSE_LL + rect gate)
        hotkeys.rs           # global-shortcut registration, PTT press/release edges
        tray.rs
        settings.rs          # from Lorraine's store (atomic save), new schema
        audio_in.rs          # Ph2: mic capture → PCM16 16 kHz
        kokoro_tts.rs        # Ph2, only if Q2 = (c): lifted divora-core tts
        power.rs             # from Lorraine
        workerw.rs  host.rs  # Ph3, from Lorraine
        autostart.rs         # Ph5, from Lorraine
    assets/avatar/placeholder.vrm      # CC0, tiny; the real model lives in %APPDATA%
    scripts/check-no-input.mjs  check-no-css-animation.mjs  sync-divora-tokens.mjs
    tests/visual/                      # Ph3
    README.md
```

Identifier `com.divora.fritz`; app data `%APPDATA%\com.divora.fritz\` holding `settings.json`, `companion.token`, `avatar\fritz.vrm`, `crash.log`, `startup.log`.

---

## 2. The companion protocol (normative)

Transport: WebSocket at `ws://{COMPANION_BIND}:{ADMIN_PANEL_PORT}/companion`. Text frames are UTF-8 JSON objects with a `type` field. Binary frames carry audio only and are always followed by an `audio_end` text frame. `protocol: 1` is negotiated in `hello`/`welcome`; a server that does not support the client's version closes with **4426**.

### 2.1 Models (`companion_protocol.py`)

```python
from typing import Literal, Annotated
from pydantic import BaseModel, Field, StringConstraints

PROTOCOL_VERSION = 1
ClientId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9-]{0,31}$")]
Cap = Literal["text", "audio-in", "audio-out", "speak-local", "vrm", "widgets"]
TurnState = Literal["listening", "transcribing", "thinking", "speaking", "idle"]

# ── client → server ──────────────────────────────────────────
class ClientInfo(BaseModel):
    id: ClientId                     # becomes canonical "desktop-<id>"
    name: str = Field(max_length=64) # display name, e.g. "Nick's PC"
    caps: list[Cap]

class Hello(BaseModel):
    type: Literal["hello"]
    protocol: int = PROTOCOL_VERSION
    token: str
    client: ClientInfo

class Say(BaseModel):
    type: Literal["say"]; turn_id: str; text: str = Field(min_length=1, max_length=8000)

class AudioEnd(BaseModel):          # follows one or more binary frames
    type: Literal["audio_end"]; turn_id: str
    sample_rate: int = 16000; channels: int = 1; format: Literal["pcm16"] = "pcm16"

class Cancel(BaseModel):
    type: Literal["cancel"]; turn_id: str

class Subscribe(BaseModel):         # Ph3
    type: Literal["subscribe"]; widgets: list[str]

class Ping(BaseModel):
    type: Literal["ping"]; t: int

ClientFrame = Hello | Say | AudioEnd | Cancel | Subscribe | Ping

# ── server → client ──────────────────────────────────────────
class Welcome(BaseModel):
    type: Literal["welcome"]; protocol: int; identity: str; display_name: str
    server_caps: list[Cap]; thread_id: str

class State(BaseModel):
    type: Literal["state"]; turn_id: str; state: TurnState

class Stt(BaseModel):
    type: Literal["stt"]; turn_id: str; text: str

class Token(BaseModel):
    type: Literal["token"]; turn_id: str; delta: str
    restart: bool = False           # _DeltaEmitter's segment restart; client clears its buffer

class Progress(BaseModel):
    type: Literal["progress"]; turn_id: str; text: str

class Speech(BaseModel):            # brain-side TTS: one sentence of audio
    type: Literal["speech"]; turn_id: str; seq: int; mime: Literal["audio/wav"]; b64: str; final: bool

class Speak(BaseModel):             # body-side TTS (Q2 = c): text to synthesise locally
    type: Literal["speak"]; turn_id: str; seq: int; text: str; final: bool

class Done(BaseModel):
    type: Literal["done"]; turn_id: str; text: str; images: list[str] = []; interrupted: bool = False

ErrorCode = Literal["busy", "bad_frame", "turn_failed", "stt_failed", "not_allowed", "internal"]
class Error(BaseModel):
    type: Literal["error"]; turn_id: str | None = None; code: ErrorCode; text: str  # text is butler-voiced

class Widget(BaseModel):            # Ph3
    type: Literal["widget"]; name: str; payload: dict; ttl_s: int

class Reminder(BaseModel):          # Ph3/5
    type: Literal["reminder"]; schedule_id: int; text: str

class Pong(BaseModel):
    type: Literal["pong"]; t: int

ServerFrame = Welcome | State | Stt | Token | Progress | Speech | Speak | Done | Error | Widget | Reminder | Pong
```

`parse_client_frame(raw: str) -> ClientFrame` uses a discriminated union on `type`; a parse failure yields `Error(code="bad_frame")` and, for a frame before `hello`, close **4400**.

*As built (PR 11).* One more server frame, `Mood(turn_id, mood)`, with `MoodName = Literal["dry", "pleased", "alarmed", "weary"]`: his mood from the tag the model began the reply (or a part of it) with, sent ahead of that part's first `token`. The sketch called it only "state-adjacent".

### 2.2 Session rules

- First frame must be `hello` within 5 s or close **4408**. Bad token → close **4401**. More than `COMPANION_MAX_CLIENTS` live sessions → close **4409**. Unsupported `protocol` → close **4426**.
- One active turn per session. A `say`/`audio_end` while a turn is active → `Error(code="busy")` referencing the *new* `turn_id`; the client must `cancel` first. (Barge-in is `cancel` + new turn; the body does this in one go.)
- `cancel` for an unknown or finished `turn_id` is ignored.
- Server sends `ping` every 20 s and closes **4000** after two missed `pong`s; client mirrors.
- Every turn emits exactly one `done` or one `error` with that `turn_id`, after all `token`/`speech`/`speak` frames for it.
- Identity: `identity = resolve_identity(canonical_user_id("desktop", client.id))`; `thread_id = f"{identity}#desktop"` (explicit, independent of `THREADS_PER_CHANNEL`, per plan 14 § Identity).

### 2.3 Example turn

```
→ {"type":"hello","protocol":1,"token":"…","client":{"id":"nick-pc","name":"Nick's PC","caps":["text","audio-in","audio-out","vrm"]}}
← {"type":"welcome","protocol":1,"identity":"discord-1234","display_name":"Nick","server_caps":["text","audio-in","audio-out"],"thread_id":"discord-1234#desktop"}
→ {"type":"say","turn_id":"7f3…","text":"good evening"}
← {"type":"state","turn_id":"7f3…","state":"thinking"}
← {"type":"token","turn_id":"7f3…","delta":"Good evening, sir.","restart":true}
← {"type":"token","turn_id":"7f3…","delta":" The hour is late"}
← {"type":"state","turn_id":"7f3…","state":"speaking"}          # Ph2 only
← {"type":"speech","turn_id":"7f3…","seq":0,"mime":"audio/wav","b64":"UklG…","final":false}
← {"type":"done","turn_id":"7f3…","text":"Good evening, sir. The hour is late…","images":[],"interrupted":false}
← {"type":"state","turn_id":"7f3…","state":"idle"}
```

### 2.4 TypeScript generation

`scripts/gen_protocol_ts.py` imports `companion_protocol`, walks the unions and writes `desktop/src/shared/protocol.ts` with one `interface` per model, a `ClientFrame`/`ServerFrame` union, `PROTOCOL_VERSION`, and `isServerFrame(x): x is ServerFrame`. `--check` exits 1 if the file on disk differs. Run in both CI jobs.

---

## 3. Brain-side work

### P0 — declare `websockets` (XS)

`pyproject.toml` core `dependencies`: add `"websockets>=13"` next to `uvicorn`, and change the uvicorn comment to say the WebSocket route needs it. `requirements.txt` already pins `websockets==15.0.1` (transitive) — leave the pin, it now has a direct consumer. **Test:** `python -c "import websockets"` in CI's core job (it is already imported transitively, so this is a declaration fix; the test is `scripts/check_imports.py` not regressing).

### P1 — the brain without Discord (S)

*Change sites.* `admin_panel.py::start_admin_panel(schedule_manager=None) -> Optional[int]` already owns the port guard and the thread; nothing to extract. **Add** `main_local.py`:

```python
"""Run the web surfaces (admin panel, web chat, companion) without Discord or Telegram."""
import signal, threading, logging
from dotenv import load_dotenv

def main() -> int:
    load_dotenv()
    from fritz_utils import ADMIN_PANEL_PASSWORD, ADMIN_PANEL_PORT
    import identity_store
    from admin_panel import start_admin_panel
    logging.basicConfig(level=logging.INFO)
    if not ADMIN_PANEL_PASSWORD:
        print("ADMIN_PANEL_PASSWORD is not set; nothing to serve."); return 2
    # identity_store initialises itself lazily on first record()/display_name(); nothing to call here.
    port = start_admin_panel(schedule_manager=None)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    print(f"Serving on 127.0.0.1:{port}. Ctrl+C to stop.")
    stop.wait()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

Verify what `main_discord.py` initialises before `start_admin_panel` (identity store, Chroma warm-up, `prewarm_models`) and mirror the ones the web surfaces need. Add `main_local` and `companion_api`/`companion_protocol` to `pyproject.toml`'s explicit `py-modules` list (`pyproject.toml:172`). **Tests:** `tests/test_main_local.py` — importing `main_local` has no side effects; `main()` returns 2 with no password (monkeypatch). **Acceptance:** `python main_local.py` serves `/chat` with Discord unconfigured.

### P2 — `MessageSource.DESKTOP_*` (XS)

`fritz_utils.py` `class MessageSource(Enum)`: append `DESKTOP_TEXT = 6,` and `DESKTOP_VOICE = 7,` (keep the file's trailing-comma style — the existing members are tuples and the code compares by identity). `KNOWN_PLATFORMS`: add `"desktop"`; update the docstring of `canonical_user_id` that lists platforms.

`mister_fritz.py::get_source_info` — add before the CLI fallthrough:

```python
    elif source == MessageSource.DESKTOP_TEXT:
        return f"User is typing to you at their desk, where you are present as a figure on their screen ({who})"
    elif source == MessageSource.DESKTOP_VOICE:
        return f"User is speaking to you at their desk ({who}). Please answer in 30 words or less."
```

**Tests:** extend `tests/test_agent_tools.py::test_get_source_info_*` (`:60-66`) with both new members; `canonical_user_id("desktop", "nick-pc") == "desktop-nick-pc"`.

### P3 — cooperative cancel (M) · *also fixes the web chat's "Enough"*

*Change sites.*

1. `mister_fritz.py::ask_stuff` — add keyword-only `cancel_event: threading.Event | None = None`; build `turn_flags = {"interrupted": False}` and put both `"cancel_event": cancel_event` and `"turn_flags": turn_flags` into `config["metadata"]` (the dict built at `:984-986`). LangGraph shallow-copies `metadata` before a node runs, so the executor must mutate the **inner** `turn_flags` dict, never add keys to `metadata` itself. Add `"interrupted": turn_flags["interrupted"]` to the returned dict — on the normal path **and** the `ThreadBusy` path (`:1025`), which returns the same keys.
2. `mister_fritz.py::executor` — read `cancel_event = metadata.get("cancel_event")` beside the other metadata reads; in the inner loop:

   BEFORE
   ```python
   for mode, payload in _until_the_bound(
       agent.stream(inputs, config=get_config_values(config), stream_mode=stream_modes),
       lambda: bound_hit.append(True),
   ):
       if mode == "values":
   ```
   AFTER
   ```python
   interrupted = False
   for mode, payload in _until_the_bound(
       agent.stream(inputs, config=get_config_values(config), stream_mode=stream_modes),
       lambda: bound_hit.append(True),
   ):
       if cancel_event is not None and cancel_event.is_set():
           interrupted = True
           break                      # closes the generator → closes the Ollama stream
       if mode == "values":
   ```
   After `emitter.flush()`: when `interrupted`, the reply text is the text streamed so far plus `INTERRUPTED_MARK = " [interrupted]"` — keep a running concatenation across segments in the executor for this, because `_DeltaEmitter`'s `accumulated` is per *segment*, not per reply — and set `metadata["turn_flags"]["interrupted"] = True` (mutating the inner dict, see step 1).
3. `admin_panel.py::chat_stream` — create `cancel_event = threading.Event()` per request, pass it to `ask_stuff`, and set it when the client disconnects (`await request.is_disconnected()` checked in `_event_generator`'s poll loop). Update the "Enough" notice copy in `admin_templates/chat.html` to say the reply has been stopped.

**Tests** (`tests/test_mister_fritz.py` or a new `tests/test_cancel.py`): a fake `agent.stream` that yields 50 `("messages", (AIMessageChunk("x"), {}))` with a 10 ms sleep each and records `GeneratorExit` on close; set the event after 5 → the stored reply ends with `[interrupted]`, fewer than 50 chunks were consumed, `GeneratorExit` was seen (proves the upstream stream is closed), and `ask_stuff(...)["interrupted"] is True`. A second test with no event → unchanged behaviour. **Acceptance:** web chat "Enough" measurably stops Ollama (`ollama ps` load drops / GPU utilisation falls).

### P4 — knobs (XS, one commit)

`fritz_utils.py` `# Tunables` block, below `_at_least_one`, with the file's `# ---` banner style:

```python
# ---------------------------------------------------------------------------
# Desktop companion (plan 14)
# ---------------------------------------------------------------------------
COMPANION_ENABLED: bool = os.environ.get("COMPANION_ENABLED", "false").lower() in ("1", "true", "yes")
COMPANION_TOKEN: str | None = os.environ.get("COMPANION_TOKEN") or None
COMPANION_BIND: str = os.environ.get("COMPANION_BIND", "127.0.0.1")   # Ph5 may widen to a Tailscale address; never 0.0.0.0
COMPANION_MAX_CLIENTS: int = _at_least_one("COMPANION_MAX_CLIENTS", "2")
COMPANION_TTS: str = os.environ.get("COMPANION_TTS", "local")         # "local" (body speaks: `speak` frames) | "xtts" | "off"
GOOGLE_MCP_ENABLED: bool = os.environ.get("GOOGLE_MCP_ENABLED", "false").lower() in ("1", "true", "yes")
```

`.env.example`: a matching commented block under the admin-panel section, with the sentence "COMPANION_TOKEN is deliberately separate from CHAT_PASSWORD and ADMIN_PANEL_PASSWORD (decision 32)". `COMPANION_BIND` only changes the uvicorn `host` when the companion is enabled — today's `127.0.0.1` stays the default; refuse `0.0.0.0` at startup with a clear log line.

### P5 — test scaffold (XS)

`tests/test_companion_api.py` with a fixture that builds `admin_panel.create_app(PASSWORD, schedule_manager=None)` under `COMPANION_ENABLED=True, COMPANION_TOKEN="t0k"` (monkeypatch the `fritz_utils` names, then reload-free: `companion_api` must read them at call time like `is_admin` does) and a `fake_ask_stuff` that replays scripted deltas through `streaming_callback` and honours `cancel_event`. Use `with client.websocket_connect("/companion") as ws:`. **Acceptance:** the fixture connects and is closed cleanly with 4401 on a bad token — the first real test lands in PR 1.

### P6 — the VRM (owner)

VRoid Studio → VRM 1.0 → `%APPDATA%\com.divora.fritz\avatar\fritz.vrm`. Confirm in VRoid's export dialog that expressions `aa ih ou ee oh happy angry sad relaxed surprised blink blinkLeft blinkRight lookUp lookDown lookLeft lookRight` are present (they are by default). Commit `desktop/assets/avatar/placeholder.vrm` (any CC0 VRM 1.0 under 2 MB) for CI and first run.

### PR 1 — `companion_api.py` (brain, M) · depends on P0–P5

```python
# companion_api.py — structure
import asyncio, base64, json, secrets, threading, time, uuid
from starlette.websockets import WebSocket, WebSocketDisconnect
from starlette.routing import WebSocketRoute
from fritz_utils import (MessageSource, canonical_user_id, resolve_identity, ROOT_USER)
import fritz_utils  # read COMPANION_* at call time
from bot_adapters import run_blocking, fritz_error
from companion_protocol import *

_SESSIONS: dict[str, "Session"] = {}        # keyed by ws id; guarded by _SESSIONS_LOCK

class Session:
    ws: WebSocket; canonical_id: str; identity: str; display_name: str; thread_id: str   # identity = resolve_identity(canonical_id)
    caps: set[str]; out: asyncio.Queue[ServerFrame]
    active: "Turn | None"; audio_buf: bytearray; last_pong: float

class Turn:
    turn_id: str; cancel: threading.Event; started: float

async def companion_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    hello = await _handshake(ws)                  # 5 s, 4400/4401/4409/4426
    session = _open_session(ws, hello)            # identity_store.record(identity, name, "desktop")
    sender = asyncio.create_task(_drain(session)) # out → ws.send_text(frame.model_dump_json())
    heart = asyncio.create_task(_heartbeat(session))
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect": break
            if "bytes" in msg and msg["bytes"] is not None:
                session.audio_buf += msg["bytes"]; continue
            frame = parse_client_frame(msg["text"])  # Error(bad_frame) on failure
            await _dispatch(session, frame)
    finally:
        _close_session(session); sender.cancel(); heart.cancel()

def routes() -> list[WebSocketRoute]:
    return [WebSocketRoute("/companion", companion_endpoint, name="companion")]
```

`_dispatch`: `say` → `_start_turn(session, text, MessageSource.DESKTOP_TEXT)`; `audio_end` → PR 9; `cancel` → `session.active.cancel.set()` if ids match; `subscribe` → Ph3; `ping` → `Pong`.

`_start_turn` refuses with `Error(busy)` if `session.active`; otherwise builds `Turn`, emits `State(thinking)`, and runs on the bounded pool:

```python
loop = asyncio.get_running_loop()
def emit(frame): loop.call_soon_threadsafe(session.out.put_nowait, frame)
def streaming_callback(delta, accumulated, restart): emit(Token(turn_id=t.turn_id, delta=delta, restart=restart))
def progress_callback(text): emit(Progress(turn_id=t.turn_id, text=text))
result = await run_blocking(ask_stuff, text, source, session.canonical_id,   # the unresolved desktop-<id>; ask_stuff resolves one hop itself (:960)
                            progress_callback=progress_callback, streaming_callback=streaming_callback,
                            thread_id=session.thread_id, display_name=session.display_name,
                            cancel_event=t.cancel)
emit(Done(turn_id=t.turn_id, text=result["text"], images=[...], interrupted=result.get("interrupted", False)))
emit(State(turn_id=t.turn_id, state="idle"))
```

Exceptions → `Error(code="turn_failed", text=fritz_error("companion_turn", e))`, then `State(idle)`. `audit_log("companion_turn", user_id=identity, ...)` on both paths, mirroring `chat_stream`.

*Registration.* In `admin_panel.create_app`, after the `/static` mount: `if fritz_utils.COMPANION_ENABLED and fritz_utils.COMPANION_TOKEN: routes += companion_api.routes()` (import inside the function to keep `admin_panel` importable without the new module's dependencies). In `start_admin_panel`, `host=fritz_utils.COMPANION_BIND if COMPANION_ENABLED else "127.0.0.1"`. All **three** middlewares (`_SecurityHeadersMiddleware`, `_BasicAuthMiddleware`, `_SameOriginMiddleware`, `admin_panel.py:1327-1332`) are `BaseHTTPMiddleware`, and Starlette passes non-`http` scopes straight through it (`starlette/middleware/base.py`, `if scope["type"] != "http"`), so no exemption code is needed — which also means **the token is the only gate on `/companion`**: no Basic auth, no CSP, no same-origin check. Treat `COMPANION_TOKEN` accordingly (≥ 32 random chars; `scripts/setup.py` generates it with `secrets.token_urlsafe(32)`).

**Tests** (`tests/test_companion_api.py`): handshake ok → `welcome.identity == "desktop-nick-pc"` (no links configured) and `thread_id` ends `#desktop`; bad token → close 4401; no hello in time → 4408 (use a short monkeypatched deadline); third client → 4409; one streamed turn → `state thinking`, tokens in order with `restart` on the first, `done`, `state idle`; `busy` on overlapping `say`; cancel mid-stream → `done.interrupted is True` and the fake saw its event; heartbeat `ping`→`pong`; **middleware** — the connect succeeds with no `Authorization` header and no `Sec-Fetch-Site`; `monkeypatch.setitem(fritz_utils.IDENTITY_LINKS, "desktop-nick-pc", "discord-1")` → `welcome.identity == "discord-1"` (the dict is parsed at import from `alias=primary,…`; setting the env var in a test does nothing). **Acceptance:** `websocat ws://127.0.0.1:8001/companion` by hand completes the § 2.3 exchange against the live brain.

*As built (PR 1), where it departs from the text above:*

- **`COMPANION_BIND` is not applied yet; it stays reserved until Phase 5.** `host=COMPANION_BIND` would move the whole app, so the admin panel and the web chat would leave loopback with `/companion`, and a desk on the same PC could no longer reach `127.0.0.1`. The server stays on `127.0.0.1` (`admin_panel.server_config`). Phase 5 has to listen on a second address for `/companion` alone.
- **`ping` and `pong` are in both unions**, since § 2.2 has the client mirror the server's heartbeat.
- **The client's name is the machine's, so it is recorded against `desktop-<id>`**, never against a linked identity, whose name is a person's. Recording it against the linked identity would rename the owner "Nick's PC". For the same reason `ask_stuff` gets no `display_name`; it looks the name up itself.
- **`done.images` are `data:` URLs**, read from the web chat's asset roots and types only, each up to 8 MiB. `/chat/assets` needs the chat cookie, which the desk doesn't have.
- **Bounds:** `turn_id` is 1–64 of `[A-Za-z0-9_-]`, and `say.text` is stripped before its length is checked. A broken `say` that names a well-formed `turn_id` is answered `bad_frame` under that id, so the turn the client is waiting on still ends.
- **Barge-in works in one go, as § 2.2 has the body send it.** A `say` that arrives once the running turn is cancelled waits for that turn to end and then starts: `done` and `idle` for the old turn, then `thinking` for the new. Refusing it `busy` would lose it, because a cancel only takes effect at the model's next token, or when the tool in flight returns. One `say` waits like this; another gets `busy`, and a `cancel` naming the waiting one drops it (`done` with empty text and `interrupted`, then `idle`). A turn cancelled, or whose desk left, before a pool thread is free never reaches `ask_stuff`. That matches how `ask_stuff` treats a turn cancelled while queued.
- **A newer client's hello gets 4426 even when version 1 cannot parse it** (a cap it does not know, say), but only when the token is right, so a stranger still learns nothing. Other malformed hellos get 4400.
- **Frame limits:** uvicorn's `ws_max_size` is 1 MiB (its default was 16 MiB, read whole before the token is seen); 1 MiB still fits a 30-second PCM16 clip in one frame for PR 9. Over it, the close is 1009. Text frames over 128 Ki characters are refused unread, answered under the turn they name if that is in their first or last KiB. `permessage-deflate` is off: over loopback it saves nothing, and it let a 16 KiB frame on the wire become 16 MiB to parse. A refused frame is logged with `%r`, because pydantic quotes the client's `type`.
- **Not served yet:** `server_caps` is `["text"]`; a binary frame is dropped unread; `audio_end` and `subscribe` are answered `bad_frame`. (*As built, PR 9:* audio is served once faster-whisper is installed; see PR 9's notes.)
- **uvicorn runs with `ws="websockets-sansio"`**, because `"auto"` picks the deprecated `websockets.legacy`. The sans-I/O protocol sends no keepalive pings, so the app's heartbeat is the only one.

### PR 6 — `IDENTITY_LINKS` for the desk, and the docs (brain+body, S)

*As built (PR 6).* Five commits, each reviewed: the startup check and the connect line (08fafe3), its review's fixes (8f1233b), the admin panel's row for a linked identity (4efc222), the root README and `.env.example` (d515234), then `desktop/README.md` and these notes.

- **Linking a desk needed no new resolving**: PR 1 already passes `desktop-<id>` to `ask_stuff`, which follows `IDENTITY_LINKS`. What PR 6 adds is what tells the owner a link is right or wrong. Importing `fritz_utils` only parses the setting. At startup, when an entry point calls `validate_config()` (`main_discord.py`, `main_local.py`, `main_telegram.py`, `preflight.py`), `_validate_identity_links` logs a WARNING for each link that can never work, or works otherwise than it reads (a wrong case, a PC's name pasted as Windows shows it, a username where a numeric id belongs, a pair written backwards, a chain, a ring, and more), then, when any link was read, one INFO line, `IDENTITY_LINKS: read as a=b (ROOT_USER); ...`. Nothing about a link refuses to start. Another setting's line run onto `IDENTITY_LINKS` by a lost newline is named as another setting when it lands as a piece of its own (the whole value, or after a comma) or after a pair with no "=". Run straight onto a complete pair, the likeliest case, it is not: the warning says that pair links its alias to an identity no surface makes, one with an "=" or a space in it. Either way, no part of its value is logged, at startup or in the connect line. The connect line says `connected as <identity> (linked by IDENTITY_LINKS)`, or `connected as itself`, and then names the desks `IDENTITY_LINKS` links, to it or elsewhere, if there are any.
- **What a link carries is less than plan 14's Identity section says** ("memories and `ROOT_USER` privileges follow them"). The linked identity's memories and profile follow, read and written, and so does the name recorded for it. Nothing admin-gated is reachable from a desk turn: `is_admin` gates `/schedule list_all`, `/workspace set` and `execute_command`, and a desk turn has no slash commands, no workspace and no schedule tools. The thread is always `<identity>#desktop` (Q7's separation, as PR 1 built it), so two desks linked to one identity share one. The client's id is its own claim in the hello, so whoever holds the token can be any desk. (PR 13's third commit offers the owner, and only the owner, `desk_note` at a desk linked to them: an owner's tool, not an admin's.)
- **Nothing is moved by a link.** What a desk learned before it was linked stays under `desktop-<id>`, and nothing reads, forgets or exports it while the link stands. The docs say to link a desk before using it.
- **The admin panel** (4efc222): a linked identity's row says *treated as* and counts nothing of the other's; its page reads nothing through the link and offers neither Forget nor Disable workspace (either, if posted anyway, is refused, logged and audited); what it keeps under its own id (a linked Discord account's own schedules and workspace) is listed there, each schedule with the Cancel `/schedules` has, the workspace read only.
- **Phase 1's definition of done says the exchange "appears under the desk thread in the admin panel's user page"**. The page shows no transcript: its *Conversation checkpoints* count `<id>` and its `<id>#…` threads together, so the desk thread shows only as that count, and the turn as a `companion_turn` line in the audit log.
- **Docs**: the root README's *Desktop companion* section, with the ROOT_USER and IDENTITY_LINKS rows corrected; `.env.example`'s `desktop-nick-pc=discord-123456789`; `desktop/README.md`'s *Who he is to the brain* and two more build gotchas (quit Fritz before building; Defender, per SHA-256). `plans/README.md` already had Appendix D's entry.
- **Found, and left for a change of its own:** `/forget schedules` and `/forget all` run from a linked second Discord account resolve to the primary first, so they remove the primary's schedules (and, for `/forget all`, the primary's workspace registration), while what that account's own `/schedule add` and `/workspace enable` keep under its own id survives them.

### PR 9 — audio turn + brain-side TTS (brain, M) · depends on PR 1 · Phase 2

`_dispatch(audio_end)`: write `session.audio_buf` as a WAV (`wave` module, 16 kHz mono 16-bit) to `temp_audio/companion_<turn>.wav`; clear the buffer; `State(transcribing)`; `text = await run_blocking(stt.transcribe, path)`; `None`/`""` → `Error(stt_failed, fritz_error(...))`; else `Stt(text)` and `_start_turn(..., MessageSource.DESKTOP_VOICE)`. Delete the temp file in `finally`.

`companion_tts.py`:

```python
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+")
class SentenceChunker:
    """Feed streaming deltas; yields complete sentences ≥ MIN_CHARS; flush() yields the tail."""
    def __init__(self, min_chars: int = 12): ...
    def feed(self, delta: str, restart: bool) -> list[str]: ...   # restart drops the buffer
    def flush(self) -> list[str]: ...
```

Mode by `COMPANION_TTS`: `"local"` → each sentence becomes `Speak(seq, text, final)` immediately (no audio work in the brain); `"xtts"` → a per-session single-worker thread calls a shared `TTSEngine` (`get_tts_engine()` lazy accessor added to `tts.py`, replacing the construction at `main_discord.py:249-250` so both entry points share one instance), reads the returned **WAV path** and emits `Speech(seq, b64 wav, final)`. `TTS_MAX_CONCURRENCY` is today an `asyncio.Semaphore` on the Discord cog (`bot_commands.py:581`), not on the engine — move the gate into `tts.py` as a `threading.Semaphore(TTS_MAX_CONCURRENCY)` taken inside `generate_speech`, so Discord and the companion share one limit; `"off"` → nothing. `State(speaking)` is emitted before the first `speech`/`speak`; `Done` follows the last one, which carries `final=true`. Cancel flushes the chunker and stops the worker between sentences.

**Tests:** `SentenceChunker` on a scripted delta sequence (sentence splits, restart drops, flush tail, min-chars merge); audio turn with a fake `transcribe`; `COMPANION_TTS=local` emits `speak` frames in order ending `final`; `xtts` with a fake engine emits `speech` with increasing `seq`; cancel between sentences stops at the next boundary. **Acceptance:** § 4.6.

*As built (PR 9, first commit: the audio turn).* The owner's calls (2026-11-24): faster-whisper installed in the brain's venv (CPU int8 `small`, no torch); speak frames now and XTTS later; only voice turns spoken. `server_caps` offers `audio-in` once faster-whisper is installed (`importlib.util.find_spec`), since without it every clip would come back unheard. Binary frames build the session's clip (`AUDIO_MAX_BYTES`, 30 s of 16 kHz mono PCM16: over it the clip is dropped whole and its `audio_end` says so); without `audio-in` they are dropped unread as before. `_dispatch` is synchronous, so `audio_end` starts the turn as a `say` does, `_start_turn` with the clip: the turn is active from `state transcribing`, so a `say` meanwhile is `busy`, a `cancel` ends it `done` interrupted once the transcriber returns, a desk gone stops it before the model, and a clip sent with a barge-in's cancel waits as a `say` would (`_Waiting.pcm`). The clip is written to a WAV of its own (`tempfile.mkstemp`, not `temp_audio/companion_<turn>.wav`, where two desks' turn ids could meet) and transcribed in one pool call, the WAV deleted after; then `stt`, `state thinking`, and the turn as `DESKTOP_VOICE`. A clip with no speech, or one the transcriber failed on, ends `stt_failed`, each in words of its own (the first after Discord's for a voice note it could not make out); an empty clip, half a sample, or one not 16 kHz mono is `bad_frame`. `companion_audio` is audited with the clip's length, the characters heard and the result, never the words; and `stt.transcribe` now logs how many characters it heard at INFO, the words only at DEBUG (the owner's call, for every caller of it; main_discord's own `Voice text` line still logs a Discord voice note's words at INFO, left as it was). The desk doesn't show `stt` yet; the speech frames are the next commit.

*As built (PR 9, second commit: speak frames).* `COMPANION_TTS=local` is built, and `off`; `xtts` is still reserved (validate_config says nothing is spoken), so `get_tts_engine`, the `TTS_MAX_CONCURRENCY` move and `Speech` wait for it. A spoken turn's reply only (the owner's call: a typed one is answered in the bubble alone), to a desk whose hello says `speak-local` (it voices text itself; the desktop says so once PR 10 gives it Kokoro, so it is sent none yet): the welcome offers `speak-local` with local TTS, and `_Speaker` feeds the reply's deltas to `companion_tts.SentenceChunker` on the turn's pool thread, sending `state speaking`, then `speak` frames in order, all before `done`. A sentence is let go once something to say has begun after its end, not at the next boundary, so the first is spoken a token after it is written, and the last always comes from `flush()` with `final`; an empty final when a restart left nothing more to say. Short sentences (under 12 characters) join the next; a stop after an abbreviation (Mr., e.g., ...) is no end unless a line break follows, nor is a numbered item's "1." at the start of a line. `speakable` leaves out Markdown's marks, headings, bullets and item numbers, a code fence's line with its language, and a link's address (a bare one is "a link", its punctuation kept). A cancel stops the frames at the next sentence, and an interrupted reply ends with no tail and no final. A sentence said before a tool call stays said when the client clears it. The note the brain adds to a turn stopped at its super-step bound is now streamed as well (`_DeltaEmitter.end_with`), so the voice says why it stopped.

### PR 11 — mood tags (brain, S) · Phase 2

*As built (PR 11, first commit: the tag).* The owner's calls (2026-11-26): build it (Q3 flipped from "none" to inline tags), brain then face in two commits, and a probe of the real model first. Probed straight against Ollama's gpt-oss with Fritz's character as the system prompt and the desk's context line (no tools bound), 12 of 12 replies began with a valid tag and all four moods came up; gpt-oss usually writes whitespace or a newline after it. New `mood_tags.py`: `ASK`, added to the `DESKTOP_TEXT` and `DESKTOP_VOICE` context lines (`get_source_info`: the per-turn framing, kept beside the turn as its `ctx` and re-applied only to the turn being answered, so the model is never sent it again and the transcript's words never hold it), and `LeadingTag`, which reads a part of a reply as it streams. A tag counts only at a part's start (leading whitespace allowed, the whitespace after it dropped, matched case-insensitively); its name is a letter and up to 15 more letters, spaces, hyphens or underscores, and one naming no mood of his is dropped all the same; one followed at once by `(` is a Markdown link's text (`[Mood: Chill](url)`) and is left alone. Text that only starts like a tag is held at most 35 characters after any leading whitespace, the longest tag; a whole tag waits for the character after it, which says whether it is a link's text and is never held itself. `_DeltaEmitter` keeps one per segment, so a reply that writes, calls a tool and writes again may name a mood per part; `on_mood` hears it before the part's first emission, a part that is only a tag emits nothing and tells its mood as the next begins, and `finish()` (the executor's end of stream, and `end_with`) settles what is held: a tag never finished is dropped. The generated TypeScript calls the frame `MoodFrame`, so it is not taken for the theme's `Mood`. The executor strips the checkpointed reply and an interrupted one's parts too, so every source (Discord, Telegram, the web chat) loses a leading tag, though only the desk is asked. `ask_stuff(mood_callback=)`; `companion_api` sends `Mood` from the turn's pool thread, as it does the tokens.

*As built (PR 11, second commit: his face).* The owner's mapping, subtle (2026-11-26): dry is his resting face, pleased `happy` at 0.4, alarmed `surprised` (or the owner's VRoid export's custom `Surprised`) at 0.5, weary `sad` at 0.4 (three-vrm names a 0.x export's Joy and Sorrow `happy` and `sad`). New `face.ts`: `Face` eases each mood's way in linearly over 300 ms and out over 1000 ms, drawn through a smoothstep, settling exactly; a new mood eases the old out as it comes in. `state.ts` keeps the shown turn's `mood` (the newest standing, not a bubble revision, cleared by the next turn). The sketch's `setMood(name, weight)` is `VrmActor.setFace(faces)`: each expression by the first of its names the model has, applied after the blink and the mouth, before three-vrm applies them, at any motion. `main.ts` hears `mood` and, from the paced tick, shows the shown turn's mood while the bubble stands (`BubbleClock.standing`: coming in, shown, holding, or brought back by the cursor while it fades), his resting face after.

### PR 14 — widget feed + `DeliverySink` (brain, M) · Phase 3

`companion_api`: `subscribe` starts one `asyncio.Task` per session that calls `widgets.compute(name)` on a per-widget cadence (`clock` 60 s — the body ticks seconds itself; `weather` 15 min via Open-Meteo `httpx`; `desk` on every `done`; `agenda`/`inbox` 5 min/2 min in Phase 4) and emits `Widget(name, payload, ttl_s)`. Payload schemas live in `companion_protocol.py` as `WeatherPayload`, `DeskPayload`, … and are generated to TS.

`scheduler.py`: introduce

```python
class DeliverySink(Protocol):
    def deliver(self, identity: str, text: str, *, schedule_id: int) -> bool: ...
```

with `DiscordChannelSink(bot, channel_id)` wrapping today's `channel.send` path and `CompanionSink()` that emits `Reminder` to every live session whose identity matches. `_run_task` iterates the sinks registered for the identity; the Discord sink remains first so behaviour is unchanged when no desk is connected. Answer plan 13 Q1 (timezone) before this lands; store the zone the reminder was created in.

*As built (PR 14, first commit: the widgets).* The owner's calls (2026-11-26): one zone, kept with each reminder (plan 13 Q1); the weather on by default, for Murfreesboro, Tennessee (the owner's choice, so the default lives in the code, at city precision, 35.85, -86.39); reminders as planned, Discord first and then the desk; widgets, then reminders, in two commits. New `widgets.py`: `clock` (the brain's time in the new `SCHEDULE_TIMEZONE`, the host's zone by default through tzlocal, now declared with tzdata) every 60 s, `weather` (Open-Meteo, `WEATHER_LATITUDE`/`WEATHER_LONGITUDE`/`WEATHER_UNIT`, one fetch every 15 minutes whoever asks (every two while fetches fail, each offered a second past its due time), run as one task its askers share so a desk going doesn't cut it off; a failure logged once, and the weather offered again after two minutes while fetches fail; the last kept while its 30-minute ttl holds, and sent with the time it has left) and `desk` (the identity's last exchange at a desk, in memory, cut to 200 and 400 characters, with his mood; told to watchers, and forgotten by `privacy.forget_conversation` with the identity's conversation or its desk thread; a turn under way when it is forgotten records nothing, by a per-identity count of forgettings the turn notes as it begins). `companion_protocol`: `ClockPayload`, `WeatherPayload`, `DeskExchange`, `DeskPayload` and `WIDGET_PAYLOADS` (the Widget frame keeps `payload: dict`, and `ttl_s` 0 means until the next); `Subscribe.widgets` at most `WIDGETS_MAX` (8), a name the brain doesn't feed let be. The generator maps `float` to a finite number and writes `WidgetPayloads`, `WIDGET_NAMES` and `isWidgetPayload`, with payload fixtures varied and broken down into nested models (the desk's tests run them); `widgets.WIDGETS` is the protocol's list. `companion_api`: the welcome offers `widgets`; `subscribe` replaces the session's set and its feed, a task for each widget (so the clock never waits on the weather), gone with the session; each widget is sent at once, the timed ones again on their cadence (`widgets.next_in`); `desk` again to every desk of the identity that wants it after each turn that ends whole (each on its own loop). The desktop app doesn't show them yet (PRs 12 and 13).

*As built (PR 14, second commit: reminders).* Plan 13 Q1 answered as the owner chose: one zone, `SCHEDULE_TIMEZONE`, kept with each schedule (a `timezone` column, added to an older table on start; a row from before has none and keeps the host's zone, as it always had), so a cron's hours fire in the zone it was made in across a daylight-saving change, a move of the host, or a later change to the setting; `/schedule add`, `/schedule list`, `/schedule list_all` and Fritz's `list_my_schedules` show a cron's zone (`scheduler.when`), and the panel's `/schedules` and user pages do too (`scheduler.zone_of`, a Jinja filter), "the host's zone" for one made before. `DeliverySink` is async and has `ready(identity, schedule_id)` as well as `deliver`, because Discord's placeholder goes up before the turn runs: `DiscordChannelSink` is today's path (the channel fetched when the cache has lost it, one gone or unreadable unable to take it), `CompanionSink` sends `Reminder` to every desk connected as the schedule's owner (resolved through `IDENTITY_LINKS`, as a desk's identity is), each on its own loop. `_run_task` asks each in order, Discord first; a reminder with nowhere to go when it fires is not run (as before when its channel was gone, unless a desk can take it now), one sink failing leaves the others, and the desk sink delivers even if no desk was there at the start (`late`), to one that connected while the turn ran. A stored zone the host can't load falls back to the host's, logged; `SCHEDULE_TIMEZONE` must be spelled exactly (Windows would take `America/chicago`). On the nights the clocks change, APScheduler fires a cron in the hour they go back twice and one in the hour they skip an hour late: said in the README, not worked round. `Reminder.schedule_id` is a string, the schedule's 8 characters (what `/schedule list` shows, or what Fritz gave for a one-shot). `main_local` still doesn't run the scheduler (Q8), so reminders reach a desk when `main_discord` is the brain it is connected to.

### PR 15–17 — Google, read-only, owner-only (brain, M+S+M) · Phase 4

`google_mcp.py`:

```python
async def load_google_tools() -> dict[str, tuple[BaseTool, str]]:
    client = MultiServerMCPClient({"google": {
        "transport": "stdio", "command": "uvx",
        "args": ["workspace-mcp", "--tools", "gmail", "drive", "calendar"],
        "env": {**os.environ, "WORKSPACE_MCP_PERMISSIONS": "gmail:readonly drive:readonly calendar:readonly",
                "GOOGLE_MCP_CREDENTIALS_DIR": str(GOOGLE_CRED_DIR)},
    }})
    tools = await client.get_tools()
    return {t.name: (t, t.description) for t in tools}
```

Loaded once at startup when `GOOGLE_MCP_ENABLED` (cache in a module global; a failure logs and leaves the dict empty — Fritz must boot without Google). **Gate:** in `mister_fritz.executor`, `extra_tools` gains the Google dict **only if** `resolve_identity(user_id) == ROOT_USER`. Put the check in one helper, `owner_only_tools(user_id) -> dict`, and nowhere else. **Tests** (`tests/test_google_mcp.py`): with a fake loaded dict, the tool list for `ROOT_USER` contains `gmail_*`; for `discord-999` it contains none; with `GOOGLE_MCP_ENABLED=false` nothing is attempted. Verify the exact CLI flags against the installed `workspace-mcp --help` before relying on them — the permission variable name was read from its README, not run.

PR 16 is the owner's OAuth setup (plan 14 PR 16; the one non-negotiable step is *Publishing status → In production*). PR 17 adds `agenda`/`inbox` widget computations that call the loaded MCP tools directly with `tool.ainvoke({...})` on the widget cadence — never through the LLM.

*As built (PR 15: the owner's Google, read-only).* The owner chose to install it and wire it (2026-12-01), and to commit the dependency first, apart (1ae5e7e). workspace-mcp 2.8.0 is in a venv of its own (18 required dependencies, 88 packages in all, apart from the brain's). Read from its source: `--permissions` is a flag that can't be used with `--read-only` or `--tools`, and `WORKSPACE_MCP_PERMISSIONS` is ignored beside either (so the sketch's variable plus `--tools` would have run with every scope `--tools` gives, writing ones too); the credentials folder is `WORKSPACE_MCP_CREDENTIALS_DIR` (the sketch's `GOOGLE_MCP_CREDENTIALS_DIR` is still honoured); every tool takes `user_google_email`, which the server fills from `USER_GOOGLE_EMAIL`; a call without valid tokens starts its sign-in, binding a callback port and opening a browser on this computer, which can't finish in a server that lives for one call; `full=True` on `get_gmail_message_content` saves the whole message to disk; and its results name the address. Read-only Gmail, Drive and Calendar are 18 tools; 15 are offered. `google_mcp.py` drives the `mcp` package's stdio client itself, not langchain-mcp-adapters (which can't keep the server's stderr out of the brain's log; `mcp` replaced it as the core dependency): a session per call (`--single-user --transport stdio --read-only --tools gmail drive calendar --disabled-tools start_google_auth get_gmail_attachment_content get_drive_file_download_url`; uvx runs the pinned `workspace-mcp==2.8.0`, `GOOGLE_MCP_COMMAND` may name a pip-installed one), on the module's own event loop, its cwd, tokens, logs, stderr (`workspace-mcp.log`, begun afresh past 1 MB) and anything it saves in `GOOGLE_MCP_CREDENTIALS_DIR` (absolute; default `%APPDATA%\com.divora.fritz\google`), handed only what a process needs and its own settings (never `os.environ` whole, as the sketch had it). Its tools are listed once as each brain starts (`google_mcp.start()`: `main_discord`, `main_local`, `main_telegram`), on a thread; a failure is logged by type and leaves none. Each is wrapped: the model never sees `user_google_email` or the full export's arguments (`full` is always off), the address is taken out of what comes back (by a pattern of the owner's own: any case, a +tag, a Gmail address's dots, each character plain, URL-quoted once or more, quoted-printable, or as HTML or JSON escape it, with what can sit unseen between its characters (a line break, quoted-printable's, an iCalendar fold or a PDF's wrap, a zero-width character or soft hyphen, an HTML tag; each as JSON escapes it too, for an answer that comes as JSON), or as a bounce address holds it, whatever it runs into, as workspace-mcp's text of an HTML mail runs a table's cells together, a stranger's that holds it whole marked too; and any run of base64 holding the mailbox, as a Calendar link's eid does), a mail's raw source refused (`body_format` "raw", taken out of the choices and words shown; a saved mail read from Drive, its parts still encoded), a tool's description, and its arguments', shown without what tells of what it is never given, no reading on past the cap (`page_offset`, `offset`, `full_content` refused when set, and hidden), an argument by another name taken as workspace-mcp takes it (`calendarId` for `calendar_id`, `bodyFormat` for `body_format`, so refused too), one it doesn't take refused, not dropped, and a hidden one not passed; an answer is cut at 8,000 characters, no call is made before the owner's tokens exist (found whatever the address's case, as workspace-mcp finds them) nor, after Google has asked for a sign-in again (its own words: `ACTION REQUIRED: Google`, `Token Expired/Revoked`, `Authentication error occurred for`; Google's HTTP errors by their status alone, a 401 or a 403 for the tokens' scopes, since workspace-mcp adds `re-authenticate` to every 401 and 403 and most 403s are a file that can't be read), for half an hour or until they change, and one call is made at a time, Google's errors reach the model as a `ValueError`'s (the address and links out: a URL would have `_tool_error_message` read it as a path and say nothing), and the turn is marked (`_TurnFlags.untrusted`) as a call is made (not when none is). Google's tools refuse on a turn that has read the web (`_TurnFlags.read_the_web`, set by `scrape_web` and `search_web`), as a page can steer him to read the owner's own and repeat it, nor books the owner a reminder (its turn runs later as them, with Google), the two flags looked at and set under one lock (one model step can call a Google tool and `scrape_web` at once); and after a Google read, the tools that send anything out refuse for the rest of the turn (`scrape_web`, `search_web`, `schedule_message`, `execute_command`): an email can be written to steer him, and the first thing it would steer him to do is send what he read elsewhere. A reply is a way out too, as Discord and Telegram fetch a link to preview it: on the owner's turns, while Google is on (not only once loaded: a turn begun before may be given the tools), both send his replies without previews (`google_mcp.quiet_links`), the scheduler's Discord delivery too. The gate is `mister_fritz._per_user_tools` (`owner_only_tools` here being that helper): the resolved user is `ROOT_USER`, with no second hop, and the loaded names are in what it decided, so the owner's agent is built again when they come. Their failures, raised or not, are logged by name alone (`_words_tool`), and their notices, in his voice, show only on a turn they were offered. Signing in (PR 16) is next, and must give workspace-mcp's callback a port other than 8000, the brain's metrics port. Review, round 1: 27 confirmed (the reply's link previews; errors that came back as answers; the address in results; the server's stderr in the brain's log; a browser opened by any call before sign-in; the full export to disk; answers uncapped; the folder relative; notices to others; a README anchor; the facts above; a Windows path on Linux). Round 2: 28 confirmed (scheduled replies with previews; previews decided before the tools loaded; the folder's and log's permissions; the address's other forms, and other addresses mangled; the sign-in pause tripped by any mention of Google's sign-in page and lasting till a restart; parallel calls each starting a sign-in; Google's errors swallowed by the path filter; `%APPDATA%` unexpanded; the tokens' case; docs). Round 3: 12 confirmed, 6 issues (the address URL-quoted after another escape or twice, in a file's name, with an apostrophe, or in a Calendar link's base64; every 403 taken for a sign-in, and errors' quoted requests read for one; the server's log written from its start on Windows, as O_APPEND is the C runtime's; `GOOGLE_MCP_COMMAND` unexpanded; a Discord voice note's words logged at INFO; a docstring). Round 4: 10 confirmed, 7 issues (the address after a twice-quoted escape, in a mail's raw source, in base64's last partial group or after a path's junk; the turn marked though no call was made; a `/voice` reply's start logged at INFO; workspace-mcp's own debug log never trimmed). Round 5: 15 confirmed, 9 issues (the address run into a neighbouring word by workspace-mcp's text of an HTML mail, and the guards that let a stranger's be half-taken; the raw source by a camelCase name, from a Drive file, or swapped for text unsaid; wrapped base64 swallowing the next line; reading on that the cap made blind and that can split the address; a failed tool's arguments logged after a read; coqui-tts logging the spoken reply). Round 6: 10 confirmed, 7 issues (the address with a zero-width character, a tag or a calendar fold inside it; the guard one way only, a page steering a Google read; which of the owner's tools ran shown on `/health`; any Gmail answer quoting a header block refused as a saved mail; a mail's `page_size` shown, which fails without `page_offset`; what the tools' descriptions still said of raw and reading on; `document_engine` printing a search's question and answer). Round 7: 11 confirmed, 6 issues (a reminder booked after the web, its later turn reading Gmail; a plain line break inside the address; include_headers' words still telling of full=True and raw; the two guards racing in one model step; a stale comment; a test blind to the log's level). Round 8: 2 confirmed (`get_current_time` logging an unknown zone's words at WARNING, which after a read may be the mail's: its length now, the words at DEBUG; no test of the owner's ordinary reminder with Google on). Round 9: 4 confirmed (a line break inside the address as JSON escapes it, in `get_gmail_thread_content`'s answer with `include_analysis`; an argument named as Google names it dropped, the call answering something else; a stale comment; a failed Google call counted in the metrics by its tool's name, now as Google's). Round 10: 2 confirmed (a stranger's mail of nothing but what can sit inside an address made the scrub quadratic for an owner whose address begins with a letter one ends in, holding the brain's one interpreter for minutes: what sits between two characters is now a few at most, as are an indent's spaces, and no more than 200,000 characters are looked through; two comments on how a failure is counted). Round 11 (a lean round, two reviewers): 2 confirmed (Gmail's dots shared one bound with what sits around them, now each gap its own; a URL's quoting bounded for no gain, unbounded again).

*As built (PR 16: signing in).* `python scripts/setup.py --google` (the wizard's own step; the rest of it stays stdlib-only) prints the steps in Google Cloud (the three APIs, the read-only scopes, *In production*, a *Desktop app* client), asks whether the publishing status is *In production* (no: a warning, and it goes on only if asked to), keeps or asks for `GOOGLE_USER_EMAIL` and the client's ID and secret (none shown back), writes them and `GOOGLE_MCP_ENABLED` to `.env`, and calls `google_mcp.sign_in()`: a workspace-mcp of its own with `start_google_auth` not withheld (`server_command(signing_in=True)`), which binds its callback on `localhost`, opens a browser on Google's consent page and is kept running until the owner's tokens are written anew (polled each second, five minutes at most), its words and link said to the owner; an error it gives as words (`**Error:** ...`, a taken port among them) ends it at once. Every workspace-mcp the brain starts is handed `WORKSPACE_MCP_PORT=8765` (`SIGN_IN_PORT`), so a sign-in's callback is never on 8000, the brain's metrics; workspace-mcp reads `PORT` first, which it is never handed, and takes the next free of four if 8765 is taken (a Desktop app client answers to any loopback port). The sign-in itself is the owner's to run (it opens a browser and asks Google); 11 mutants, all caught.

---

## 4. Body-side work (`desktop/`)

### 4.0 Scaffold (part of Spike 0, kept for PR 2)

`pnpm create tauri-app` is not used; copy Lorraine's `package.json`/`vite.config.ts`/`tsconfig.json`/`vitest.config.ts` shapes (multi-page Vite, dev port **1431** so both apps can run), then add `solid-js`, `vite-plugin-solid`, `tailwindcss@3`, `three`, `@pixiv/three-vrm@^3`, `@pixiv/three-vrm-animation@^3`, `@tauri-apps/api`, `@tauri-apps/plugin-global-shortcut`. `tsconfig`: `"jsx": "preserve", "jsxImportSource": "solid-js"` (Lorraine's leftover, now true).

`src-tauri/tauri.conf.json` essentials:

```json
{
  "productName": "Mister Fritz", "identifier": "com.divora.fritz", "version": "0.1.0",
  "build": { "beforeDevCommand": "pnpm dev", "devUrl": "http://localhost:1431", "beforeBuildCommand": "pnpm build", "frontendDist": "../dist" },
  "app": { "windows": [
    { "label": "control", "url": "control.html", "title": "Mister Fritz", "width": 900, "height": 640, "minWidth": 760, "minHeight": 520, "decorations": false, "visible": false, "center": true, "additionalBrowserArgs": "<LORRAINE_ARGS>" },
    { "label": "prompt", "url": "prompt.html", "width": 640, "height": 120, "decorations": false, "transparent": true, "alwaysOnTop": true, "skipTaskbar": true, "shadow": false, "resizable": false, "focus": false, "visible": false, "additionalBrowserArgs": "<LORRAINE_ARGS>" }
  ], "security": { "csp": null } },
  "bundle": { "active": true, "targets": ["nsis"], "windows": { "nsis": { "installMode": "currentUser" } } }
}
```

`<LORRAINE_ARGS>` is Lorraine's string, byte-identical in every window **and** in `overlay_windows.rs`'s builder (`.additional_browser_args(...)`), or WebView2 forks environments. The avatar window is built at runtime by the lifted overlay code (label `avatar`), as DivoraVoice does.

`capabilities/default.json`: `core:default`, `core:window:allow-set-ignore-cursor-events`, `core:window:allow-set-position`, `core:window:allow-set-size`, `core:window:allow-show`, `core:window:allow-hide`, `core:window:allow-set-focus` (prompt only — scope by window label `prompt`), `global-shortcut:allow-register`, `global-shortcut:allow-unregister`, `core:event:default`, for windows `["control","prompt","avatar"]`.

### 4.1 Spike 0 (1 day) — gates PR 2

Build the scaffold with only the avatar window and this `index.html`: a three.js scene (see `VrmActor` § 4.3) loading `placeholder.vrm`, idle breathing, `PacedLoop` at 30 fps. Run the table from plan 14 § Spike 0 for a working session. Record results in `desktop/docs/SPIKE0.md` (foreground log, PresentMon capture summary, GPU %, screenshots of edges). **Pass → PR 2. Fail → stop; plan 14 Fallback A/B is an owner decision.**

Foreground logger for the spike (Rust, debug-only): a thread calling `GetForegroundWindow` at 10 Hz, mapping to PID with `GetWindowThreadProcessId`, writing a line whenever the PID equals ours.

### 4.2 Rust: the overlay (lifted) and the shell — PR 2

**`overlay_machine.rs`** — copy from DivoraVoice verbatim, then delete the recorder paths: `Input::HideWanted(bool)`, `Input::Capturing(bool)`, `CAPTURE_ACK`, the `affinity_call` helper and the tests that exercise them (about 18 references; `affinity_call` tests near `:2109`). Rename `OVERLAY_TITLE` to `"Mister Fritz"`, `TRAY_LOCK_LABEL` to "Lock Fritz in place", `HOTKEY_ARRANGE` to `"avatar:arrange"`. Keep `Input::{Open, Built, BuildFailed, Ready, Painted, Placed, Watchdog, Close, CloseRequested, Destroyed, Mode, Alive, LeaseTick}` (`Placed { fit }` is used by several tests — keep it), `Effect::{Build, ApplyWindow, Show, Focus, ReturnFocus, ArmWatchdog, ArmLease, CloseWindow, DestroyWindow, Emit, RefreshTray}`, `Mode::{Locked, Arrange}`, `ModeRequest::{Arrange, Toggle, …}`, `WATCHDOG` 10 s, `LEASE_TICK`/`LEASE_MISSES`, and **every test for the inputs you kept**. The charm/asset code is not in this file (it lives in `overlay_windows.rs`). Add `Input::Park { on: bool }` → `Effect::Park { on: bool }` (position change; no show/hide) and a `parked: bool` on `WindowState`.

**`overlay_windows.rs`** — copy, then: drop charm serving, `ServeGate`, recorder hooks and `divora_capture` imports (replace `mark_non_rude` with `crate::non_rude::mark_non_rude`); keep `build_window` with the flags exactly as DivoraVoice has them plus `.focusable(false)` (WebviewWindowBuilder method since Tauri 2.8 — verify the exact name against the pinned tauri docs; DivoraVoice doesn't use it) and `.additional_browser_args(LORRAINE_ARGS)`; keep `set_ignore_cursor_events(true)` *before* the HWND is stored; keep the ready handshake and lease beats — DivoraVoice's commands are `overlay_handshake` / `overlay_alive`; rename to `avatar_ready` / `avatar_beat` (Tauri commands are named after the Rust fn), called from the page on first paint and every 1 s from the paced loop — the watchdog, `focus`/`return_focus` via `SetForegroundWindow`, and the test `the_overlay_never_calls_set_focus` (the needles stay — the file still must not call it). Implement `Effect::Park` as `set_position(PhysicalPosition{x: -10000, y: 0})` and restore to the saved rect.

**`non_rude.rs`** — `mark_non_rude(hwnd: isize) -> bool` / `unmark_non_rude` from `divora-capture/src/native/window.rs` (`SetPropW(hwnd, w!("NonRudeHWND"), 1)`), `cfg(windows)`.

**`windows_ext.rs`**:

```rust
pub fn apply_toolwindow(hwnd: isize);          // GWL_EXSTYLE |= WS_EX_TOOLWINDOW, &= !WS_EX_APPWINDOW; SetWindowPos(... SWP_FRAMECHANGED|SWP_NOACTIVATE|SWP_NOMOVE|SWP_NOSIZE)
pub fn monitor_covered(hwnd: isize) -> bool;   // Lorraine workerw.rs::monitor_covered, generalised to "monitor containing hwnd"
pub fn work_area_of(hwnd: isize) -> Rect;      // for default placement bottom-right
```

**`cursor.rs`** — thread, 15 Hz, `GetCursorPos`; emits `cursor {x, y, over_avatar: bool}` to `avatar` only when moved ≥ 2 px; `over_avatar` from the current hit rect (so the page needn't do the math).

**`hook.rs`** — Lorraine's, with `HitTarget` reduced to `enum HitTarget { Avatar }` and the exposure test replaced by "rect only" (the avatar is topmost; `WindowFromPoint` would skip our click-through window). Right-button-up inside → `tray::popup_at(x, y)`; left double-click → `prompt::open()`; both return `LRESULT(1)` to swallow the click so the window behind Fritz doesn't also receive it (Lorraine's buddy-drag does the same). Left-drag is **not** handled here in Locked mode (moving is Arrange's job).

**`hotkeys.rs`** — registers from `settings.hotkeys` via `tauri_plugin_global_shortcut::Builder::with_handler`; emits `hotkey {id, state: "pressed"|"released"}`; ids `prompt`, `ptt`, `arrange`, `park`. PTT is a **held level**, the DivoraVoice way (`set_ptm_held`-style, `lib.rs:3413`): `pressed` sets `ptt_held = true`, `released` sets it `false`, both idempotent, and the page reacts to level changes — so a reordered or duplicated edge cannot leave the mic stuck on.

**`tray.rs`** — `Show/Hide Fritz` (park), `Arrange…`/`Lock in place`, `Mute`, `Appearance ▸` (Mood: Ink/Dusk/Midnight · Accent: Brand/Abyssal/Ember · Light theme ✓ · Motion: Functional/Ambient/Rich), `Settings…`, `Quit`. Re-created on `TaskbarCreated` (Tauri handles this; verify).

**`settings.rs`** — Lorraine's store (load/get/atomic save/corrupt-quarantine) with this schema:

```rust
#[derive(Serialize, Deserialize, Clone)]
pub struct Settings {
  pub version: u32,                                  // 1
  pub brain: Brain { url: String /* ws://127.0.0.1:8001/companion */, client_id: String, client_name: String },
  pub avatar: Avatar { x: i32, y: i32, w: u32, h: u32, scale: f32, parked: bool, vrm_path: Option<String>, lookat_cursor: bool },
  pub theme: Theme { theme: String /*dark|light*/, mood: String /*ink*/, accent: String /*brand*/, motion: f32 /*0.6*/, grain: bool, motion_user: bool },
  pub hotkeys: Hotkeys { prompt: String, ptt: String, arrange: String, park: String },  // "Ctrl+Alt+F", "Ctrl+Alt+V" (as built, PR 8: was "Ctrl+Alt+Space"), "Ctrl+Alt+A", "Ctrl+Alt+H"
  pub audio: Audio { input_device: Option<String>, output_device: Option<String>, muted: bool, tts_voice: String /* "bm_george" */ },
  pub widget_layout: HashMap<String, WidgetPos>,     // Ph3, Lorraine's WidgetPos
  pub run_at_startup: bool,                          // Ph5
}
```

The token is **not** in settings: `companion.token` beside it, `0600`-equivalent (owner-only ACL via `icacls` is overkill — document that `%APPDATA%` is already per-user), written by the control window's "Connect" section.

**Commands** (all `#[tauri::command]`, sync unless noted): `get_settings() -> Settings`, `set_setting(path: String, value: serde_json::Value) -> Settings` (one generic setter; emits `settings:changed` to all windows), `set_avatar_rect(rect)` (from the page; physical px, window-local → stored as screen px), `avatar_ready()`, `avatar_beat()`, `set_arrange(on: bool)`, `set_parked(on: bool)`, `open_prompt()`, `close_prompt()`, `get_token_present() -> bool`, `set_token(token: String)`, `companion_url() -> String`. **Events:** `cursor`, `hotkey`, `power:display`, `settings:changed`, `avatar:status` (the lifted `OverlayStatus`), `monitor:covered`.

**Startup (`lib.rs::run`)**: `set_dpi_awareness()` (Lorraine) → settings load → tray → hotkeys → `power::start` → overlay machine `Input::Open` (builds `avatar`) → cursor thread → hook (if enabled). `control` window shows on first run (no token) or from the tray.

**Tests (`cargo test --features custom-protocol --lib`, never bare)**: all lifted `overlay_machine` tests; `Park` round-trip; `the_overlay_never_calls_set_focus`; settings load/save/corrupt; hotkey edge guard; `apply_toolwindow` style math on a fake ex-style value.

*As built (PR 2, first commit: settings, logs, the display watch).* PR 2 lands in three commits, each reviewed: this one, the cursor look-at, then the control window.
- **Settings** are this schema plus `diagnostics.foregroundLog`. `avatar.rect` is an `Option` (`{x, y, width, height}`) rather than bare `x, y, w, h`, so "never placed" has a value. A file that doesn't parse goes to `settings.corrupt-<unix seconds>.json`, each under its own name; one that exists but can't be read is never saved over (this run's changes stay in memory). Saves are serialised, durable and atomic, and a failed one is tried again by the next change or the saver's next look. A value serde accepts but Fritz can't use (a hand-typed `Win+Shift+H`: global-hotkey says `Super`) is put back to its default at load, alone, with a `startup.log` line, so it can't block later changes. Spike 0's `avatar-state.json` is imported once (then renamed `avatar-state.imported.json`). `set_setting(path, value)` takes a camelCase path that must already exist, replaces an object only whole, re-checks the result (client id pattern, theme names, ranges, hotkeys that parse), and refuses `version`, `avatar.rect`, `avatar.parked` and any group holding them: those are the shell's, saved as they change (every 5 s and at Quit, as Spike 0 did). A change is applied to the store as it is under the lock, so concurrent changes (async commands run in parallel) and the saver never undo each other, and every window hears `settings:changed` with all the settings, in the order the changes were made.
- **Commands** keep Spike 0's names (`avatar_handshake` with its two stages, `avatar_beat`, `set_avatar_mode`, `avatar_status`, `avatar_vrm`) rather than this section's `avatar_ready`/`set_arrange`; added `get_settings`, `set_setting`, `power_display`. All are `async fn` in `lib.rs`, held to the wire fixture by a test. `avatar_vrm` reads `avatar.vrmPath` when it is set.
- **Hotkeys**: `arrange` and `park` from the settings, read at start; one that doesn't parse, or that another of ours has, falls back to its default. Live rebinding comes with the Hotkeys section (PR 4). The ids stay `avatar:arrange` and `avatar:park`.
- **`power.rs`** (Lorraine's) watches the display and resume only. The lock screen stays the cover watch's (WTS), since Lorraine's merged "locked" into "display off" and a display waking to show the lock screen would have unpaused him. `power:display` is sent only on a change, `power_display` answers a page that starts later, and the page draws only while `shouldDraw(status, displayOn)` (`src/avatar/run.ts`), so a status event no longer restarts the loop with the display off. Arrange draws on with the display off: the loop beats its lease, which would otherwise end it as "stopped responding".
- **Logs**: `startup.log` and `crash.log` beside the settings, the last kept as `.old` past 64 KiB; the panic hook chains to the default; `guard` wraps the shell's main-thread effects, the tray, the hotkey handler and the power watch's window procedure.
- **Spike 0's foreground logger** stays, opt-in through `diagnostics.foregroundLog` rather than debug-only (the Phase 1 gate runs it in the release exe), writing `diagnostics\foreground.log`. The tray's *Open the spike logs* is *Open Fritz's logs*.
- **Not in PR 2:** Mute (PR 8: there is nothing to mute until then), the Appearance submenu (PR 3, with the theme), the prompt window (PR 4), `hook.rs` (PR 5).

*As built (PR 2, second commit: the cursor look-at).*
- **`cursor.rs`** polls at 15 Hz and sends `cursor {active, x, y, width, height, over}` to the avatar window only: x and y from his window's top-left in physical pixels, with the window's size so the page scales to CSS pixels without knowing the monitor's DPI. Only a move of 2 px or more, or a change in his window, is sent, and only while he is open, not parked, the display is on and `avatar.lookatCursor` is set. A pause (parked, display off) sends nothing and forgets nothing, so shown again over a still cursor he hasn't glanced away; a stop (no window, or look-at turned off) sends one `active: false` and the page looks ahead. `over` is the window's rectangle; the model's own hit rect is PR 5's. Since a still cursor sends nothing, the page also asks `cursor_now` at start (taken only if no event came while asking), and keeps the last frame, working out the gaze from it every frame: a cursor that hadn't moved since he opened, or an event that came before the model loaded, is still looked at (the live check found the first missing), and the gaze follows his head when Arrange resizes him.
- **The page** (`src/avatar/look.ts`) turns the cursor's offset from his eyes on the page into a gaze, `atan` over a viewing distance of 1.2 window heights, clamped to yaw ±35° and pitch ±20°, and eases toward it (eyes τ 0.08 s, head 0.3 s). `VrmActor.setLook` gives three-vrm's look-at a world target the whole gaze away, which turns the eyes by what the head hasn't, and turns the head 40% of the yaw and 30% of the pitch on top of the breathing nod. The head's share is what shows on the placeholder, which has no eyes or look expressions; a VRoid export's eyes do the rest. Tested on the placeholder in a 1.0 rig and a 0.x rig.
- `boundingRect`, `setPhase`, `setMouth`, `setMood` and `setTint` arrive with the PRs that use them (5, 3, 10, 11, 3). `setLookAt(screenX, screenY)` became `setLook(gaze)` (the page works out the gaze, in degrees) and `headScreenPosition(camera)` became `headScreen(camera, width, height)`; PR 3's bubble uses the latter.
- **A Spike 0 fix it needed:** the shell knew he was parked by his window's left edge being at or beyond −5000 px, which a monitor far to the left of the primary also has, so a Fritz dragged there was "parked" to `standing()` (the cursor measured from his old spot, and the old spot saved). The shell now records its own park move (`window_parked`, set before the move off screen, cleared after the move back).

*As built (PR 2, third commit: the control window).*
- **Declared in tauri.conf.json** (`control`, 900×640, min 760×520, undecorated, hidden, centred, the shared browser arguments, and `"focus": false`: hidden is not enough, since a webview made with focus takes the keyboard from the owner's app at every start, unseen; a test pins it), shown by the tray's *Settings…* (show, unminimise, then `SetForegroundWindow`, which the tray's click allows: never tao's `set_focus`, which taps Alt into the owner's app when Windows refuses), and only hidden on close. It is an ordinary window, in the taskbar and Alt-Tab; Arrange started from it, or Arrange or Lock from the tray while it was the app in use, hands the keyboard back to it, not to the app beneath (of Fritz's windows, the z-order walk counts it alone as an app). Not shown on first run yet: that needs the token, PR 3. `FRITZ_SHOW_SETTINGS` shows it at start, for a test run.
- **Solid** (§ 4.0, Q12), pinned exactly to releases weeks old (`solid-js` 1.9.16, `vite-plugin-solid` 2.11.14, which allows Vite 8); Tailwind and DivoraVoice's Solid components (`Toggle`, `Segmented`, `HotkeyCapture`) are left for PR 3, with the theme and fonts. The styling is DivoraVoice's tokens (`src/divora/tokens.css`, lines 17–265) and its eyebrow, button and toggle classes, with a little layout of its own; `theme.ts` sets the mood, accent and light-theme attributes from `settings.theme` (PR 3's `theme.ts` adds motion and the avatar's tint).
- **Sections in PR 2:** *Fritz* (Show/Hide, Arrange…, "his eyes follow the cursor"), *Model* (which model he wears: the export, one too large, nothing at `avatar.vrmPath`, or the placeholder; its folder; *Load it again*, which disposes of the old model once the new one is ready), *Diagnostics* (the logs folder; the foreground log, from the next start), *About*. Brain and Appearance are PR 3's, Hotkeys PR 4's, Voice PR 8's; the VRM file picker (`tauri-plugin-dialog`) waits for a section that needs a dependency for it, the folder button covering the export for now.
- **Commands:** `set_parked(on)` (the tray's Hide and Show), `avatar_model()`, `open_folder(which)` (`"logs"` or `"avatar"` only), `reload_model()` (sends `avatar:reload` to the avatar's page), and `avatar_loaded(wearing, error)`, by which the page says after every load whether it wears the export or the placeholder, and why not the export when one is there: the file on disk can't say that a VRoid export failed to parse. The shell keeps it for `avatar_model` and tells the windows (`avatar:loaded`), with which file `avatar_vrm` handed the page for that load (where, its size and when it was written), so a report is never pinned on another file: an export dropped in since, taken away, or a changed `avatar.vrmPath` is `changed` ("A new model is here", until it is loaded), and an old error is never shown against a new file. What the window says is `view.ts`, pure and tested; the components are thin over it.
- **The foreground logger** treats the control window having the keyboard, while it is visible, as deliberate: a `SETTINGS` line (counted in the heartbeat as such), never a `HIT`, and Arrange handing the keyboard back to it isn't Fritz keeping it. Hidden, it holding the keyboard is a `HIT`, like any theft.

### 4.3 Frontend: the avatar page — PR 2 (render) and PR 3 (chrome)

**`PacedLoop.ts`**

```ts
export class PacedLoop {
  constructor(private tick: (dt: number) => void, fps = 30) {}
  start(); stop(); setFps(fps: number); get running(): boolean;
  // setTimeout toward an absolute next-frame time; resync if > 2 periods behind (Lorraine wallpaper.ts:1189-1292). Never rAF.
}
```

**`VrmActor.ts`**

```ts
export type Phase = 'idle'|'listening'|'transcribing'|'thinking'|'speaking';
export class VrmActor {
  static async load(url: string, renderer: THREE.WebGLRenderer): Promise<VrmActor>;   // GLTFLoader + VRMLoaderPlugin; VRMUtils.rotateVRM0 if 0.x
  update(dt: number): void;                   // breathing (chest/upperChest sin), blink scheduler, lookAt easing, expression easing, vrm.update(dt)
  setPhase(p: Phase): void;                   // thinking: head tilt + lookAt away; listening: lean in; speaking: handled by setMouth
  setLookAt(screenX: number, screenY: number): void;   // window-local px → world point on a plane 1 m in front; yaw ±35°, pitch ±20°
  setMouth(v: number): void;                  // expressionManager.setValue('aa', v) with attack 80 ms / decay 150 ms
  setMood(name: 'happy'|'angry'|'sad'|'relaxed'|'surprised'|'neutral', weight: number): void;
  setTint(outline: string, rim: string): void;// MToon outlineColorFactor / rim tint per theme
  headScreenPosition(camera): {x,y};          // for the bubble anchor
  boundingRect(camera): {x,y,w,h};            // projected mesh AABB for hit rects
}
```

Renderer: `new THREE.WebGLRenderer({ alpha: true, antialias: true, premultipliedAlpha: true })`, `setClearColor(0x000000, 0)`, `outputColorSpace = SRGBColorSpace`; camera framing from the VRM's `head` and `hips` bone heights so any VRoid export fits. Lighting: one hemisphere + one directional; MToon doesn't need more.

**`state.ts`** — the plan 14 state machine as a Solid store: `{ phase, turnId, transcript, reply, progress[], mood, connected }`; transitions driven by `CompanionClient` events; `cancel()` returns to idle and clears the audio queue.

**`hitRect.ts`** — `publishHitRect(actor, camera)`: project `boundingRect` each frame, call `invoke('set_avatar_rect', …)` only when any edge moved ≥ 2 px (idempotent — safe under Tauri's invoke reordering).

**`Bubble.tsx`** (PR 3) — Solid component anchored at `headScreenPosition` + offset; a `--surface-2` glass panel with `--line` border and `--shadow-2`; body text `--text-hi` in Space Grotesk 14 px; `progress` as `.eyebrow` lines; streams `reply` with `restart` clearing. Materialise: scale 0.6→1, blur 8→0 over `400 * motion` ms, **driven by the paced loop** (write `style.transform/filter` from `tick`), never CSS transitions. Fades 6 s after `done` unless hovered (hover known from `cursor.over_avatar`).

**`companion.ts`** (PR 3)

```ts
export class CompanionClient {
  constructor(url: string, token: string, client: ClientInfo);
  connect(): void;                 // backoff 1,2,4,…,30 s; sends hello; resolves welcome
  say(text: string): string;       // returns turn_id (crypto.randomUUID())
  sendAudio(pcm16: ArrayBuffer, meta: Omit<AudioEnd,'type'|'turn_id'>): string;
  cancel(turnId: string): void;
  subscribe(widgets: string[]): void;
  on<K extends ServerFrame['type']>(type: K, cb: (f: Extract<ServerFrame,{type:K}>) => void): () => void;
  readonly status: Accessor<'offline'|'connecting'|'online'>;
}
```

Heartbeat: answer `ping` with `pong`; send `ping` every 20 s; two misses → reconnect.

**`theme.ts`** — `applyTheme(doc, settings.theme)` sets `data-theme`, `data-mood`, `data-accent`, `style.setProperty('--motion', …)`, `data-motion-user`; listens to `settings:changed`. The avatar page also calls `actor.setTint(...)` from a small per-mood/accent table.

**Build gates (`scripts/`)**: `check-no-input.mjs` (Lorraine's, pointed at `src/avatar/**` and `src/wallpaper/**` — the avatar page is click-through, so pointer handlers there are dead code); `check-no-css-animation.mjs` — fails on `@keyframes`, `animation:`, `transition:` in any CSS or `style=` reached by `index.html`/`wallpaper.html` (allow-list `prompt.html`/`control.html`); `sync-divora-tokens.mjs` — downloads `src/styles.css` from `NickSanft/DivoraVoiceMod@<pinned sha>` and diffs against `src/divora/tokens.css`, `--write` to update.

**Tests (vitest)**: `PacedLoop` with fake timers (30 fps → 30 ticks/s ± 1, resync after a 200 ms stall, `stop()` stops); `state.ts` transitions incl. cancel; `LipSync` smoothing (PR 10); `hitRect` 2-px hysteresis; `companion.ts` against a `ws` mock (hello/welcome, token order, busy, reconnect backoff, heartbeat); `theme.ts` attribute writes; `protocol.ts` type guard against fixtures exported by `gen_protocol_ts.py --fixtures`.

*As built (PR 3, first commit: the theme on every window).*
- **Fonts:** self-hosted woff2 in `src/divora/fonts/`, the latin subsets of the Fontsource packages DivoraVoice pins (`@fontsource-variable/bricolage-grotesque` 5.2.10, `@fontsource-variable/space-grotesk` 5.2.10, `@fontsource/space-mono` 5.2.9, each tarball's sha512 checked against DivoraVoice's lockfile). Our own `@font-face` rules (`src/divora/fonts.css`) use the family names tokens.css expects. OFL texts in `desktop/LICENSES/`. Both pages load them, 97 KB in all.
- **`src/divora/theme.ts`** (replacing the control window's): `data-theme`, `data-mood`, `data-accent`, `data-motion` and `data-motion-user` on every page. Motion is a level, never an inline `--motion`: tokens.css maps `data-motion` to `--motion`, and an inline value or the attribute both outrank its reduced-motion rule. So reduced motion is worked out in JS, once, for CSS and the paced loop alike: Windows asking for less (WebView2 follows its animation switch), without `theme.motionUser`, is functional. `theme.motion` snaps to a level as DivoraVoice does (0 functional, below 0.8 ambient, else rich), with factors 0, 0.6 and 1. The event is the existing `settings:changed`, not a new `settings:theme`. `watchTheme` (listen, then ask, `afterAsking`, re-apply on the reduced-motion switch) is what PR 4's prompt and Phase 3's wallpaper call too.
- **The avatar:** `setTint(outline, rim, strength)` (Q10): his MToon outlines lean 35% toward the mood's `--text-lo` and his rim light gains the accent's `--indigo` (0.25 on dark, 0.15 on light), always from the model's own colours. Where the model's own rim is off (black, as a VRoid 0.x export leaves it, with a falloff of 1 that would spread the accent over half of him), the tint gives it a rim's falloff (fresnel 5, no lift); a rim the model lights itself keeps its shape. Colours an expression owns (three-vrm's colour binds, put back to the file's every frame) get the tint again after each update. `tint.ts` holds the colours, and a test checks each against tokens.css. `setMotion(factor)`: the sway scales with it, and at 0 he looks ahead whatever the cursor does, leaving only the blink and the breathing (the DoD's "--motion: 0"). That stills his eyes under Windows' reduced motion unless the owner keeps his motion. Grain is never on the avatar.
- **Gates:** `scripts/reach.mjs` follows `avatar.html`'s imports (into `src/divora`, `src/shared`) with the TypeScript compiler's own reading of imports and comments, and both checks read exactly that. `check-paced.mjs` reads our own modules (packages are listed, not read) and also forbids motion set from code (`style.transition =`, `transitionDuration:`, a transition or animation property named in a string, quoted or vendor-prefixed, as a Solid style key would be, and smooth scrolling). `check-no-css-animation.mjs` checks the reached stylesheets and avatar.html's own, then (`--dist`, after `vite build`) the built page's stylesheets, packages included; a built page it refuses is removed, so a cargo build after it stops instead of embedding it. `pnpm build` runs both. `check-no-input.mjs` waits for the wallpaper (PR 12): pointed at `src/avatar/**` it would fail on Arrange's handlers. `scripts/sync-divora-tokens.mjs` (`pnpm sync:divora`, `--write`) compares tokens.css with DivoraVoice's token block at the commit tokens.css's header names (the one place the pin is kept; `--sha <sha> --write` moves it and the line range), through `gh`, by markers, not line numbers. It needs the network, so it is not in the build.
- **Settings:** no new fields. The wire fixture pins `themeDefaults` (Q9), `motionLevels` and `motionSnap` for both sides. Tailwind is not added (Q12, the owner's choice).

*As built (PR 3, second commit: Appearance, in Settings and the tray).*
- **Lifted:** DivoraVoice's `Toggle`, `Segmented` and `blurOnPointer` (`src/divora/components/`) and `Sigil` (`src/divora/sigils/`, an inline Solid component rather than `sigils/{index.ts,*.svg}`, since `currentColor` needs inline SVG), with their own tests, its test setup (jsdom, `@solidjs/testing-library`, jest-dom; vitest's "dom" project beside the "node" one) and the CSS for the segmented control, the grain and the functional-motion switch. `Sigil` loses `github` (no borrowed artwork) and gains the body's eight glyphs in the same hand: `butler`, `desk`, `calendar`, `inbox`, `weather`, `listening`, `thinking`, `speaking`.
- **Settings › Appearance:** Theme, Colour mood, Accent and Motion as radio groups, "Keep his motion when Windows asks for less" (`theme.motionUser`, the plan's "unless the user lifts it in settings"; the Motion row says when Windows has him keeping still) and Parchment grain, on this window only. Sections now carry a sigil (Fritz's is `butler`).
- **The tray:** an Appearance submenu of check items (the moods, the accents, Light theme, the three motion levels), built once and held by every rebuilt menu. A pick and a change in Settings both go through `change_setting`, which tells every window and, for the theme, moves the submenu's ticks in place, so they follow Settings. Nothing is rebuilt for it: muda never reuses a menu id and matches clicks on 16 bits, so each object built shortens the tray's life (the Show/Hide rebuild PR 2 does on park and Arrange still spends about eight a time). The tray ticks the level `theme.motion` stands for, as the Motion row does. `settings::motion_level` snaps as theme.ts does, both held to the fixture's rows; `settings::{THEMES, MOODS, ACCENTS}` are what the settings accept and what the tray offers.
- **`control_opening`:** `FRITZ_SHOW_SETTINGS=<section>` opens the control window at that section (any other value only shows it, as before): the first-run Brain opening (commit 3) and the live checks use it.

*As built (PR 3, third commit: the brain's companion client).*
- **Protocol TS:** `scripts/gen_protocol_ts.py` writes `desktop/src/shared/protocol.ts` and `protocol.fixtures.json` together (the plan's `--fixtures` is the default output; `--check` exits 1 naming the file that differs; `--out DIR`). An interface per frame (`Error` as `ErrorFrame`), the unions, `PROTOCOL_VERSION`, the turn and client id patterns, `SAY_MAX_CHARS`, `CLIENT_NAME_MAX_CHARS`, the close codes and `isServerFrame` (a structural check per frame, its types in a Map so no `type` reaches `Object.prototype`; extra fields allowed). A server frame's fields are all required (the server sends `model_dump_json`); a client frame's defaulted ones are optional. The valid fixtures (every value of each Literal among them) are parsed back through `companion_protocol`; the invalid ones break one field each. The shell's client-id and client-name rules are held to the generated file by a Rust test. The drift is held by `tests/test_gen_protocol_ts.py`, so CI's Python job enforces it with no workflow edit (PR 7 adds the desktop job); `pnpm build` doesn't run it, so the desktop build needs no Python. The close codes moved into `companion_protocol.py` (`companion_api.CLOSE_*` still import), so the generator emits them.
- **`CompanionClient`** (`src/shared/companion.ts`), held by the avatar's page alone: the control window never opens a socket (one session per device, so `COMPANION_MAX_CLIENTS` is free for a second desk). The hello first; online only on the welcome (a welcome in another version is a refusal); 4401, 4426 and 4400 are refused, never retried by itself; anything else (4409 full, 4000 and 4408 quiet, the client's own 10 s with no welcome, 1006 and the rest unreachable) is retried after 1, 2, 4, 8, 16, then 30 s, the count started again by a welcome. While it retries, the link stays offline with its reason (no flicker through "connecting"). The heartbeat: a ping answered with its `t`; a ping every 20 s; nothing at all heard for 45 s drops the socket at the next ping and connects again. `say` (trimmed of Unicode's White_Space as the brain's `strip_whitespace` trims, not JS's `trim`; 1 to 8000 code points; online) and `cancel` are there for commit 4; `sendAudio` and `subscribe` wait for PRs 8 and 13. The page's `companionLink.ts` asks the shell for its config at start, when `brain.*` changes and when told (`companion:config`: the token saved, or Reconnect, which connects anew even with nothing changed), and reports every change of the link, one report at a time, so the shell never keeps an older one last. The `Clock` moved to `src/shared/clock.ts` with a `FakeClock` for tests.
- **The token** is `companion.token` beside settings.json, never a setting, never logged, never sent to the control window. `set_token` takes it as pasted (trimmed, `COMPANION_TOKEN=` and quotes taken off, refused with a space, a control character, or over 1024 characters; never mended) and writes it atomically (`settings::write_atomic`, factored out). `companion_config` (url, token, client id and name) and `companion_report` refuse any webview but the avatar's. The shell keeps the last report for `companion_status`, emits `companion:status` to every window, and logs only when the link or its reason changes (a refusal as a warning). `brain.url` (ws:// or wss://, a host, a numeric port if any, no spaces and no `#fragment`, which the page's WebSocket refuses, at most 2048) and `brain.clientName` (1 to 64 characters, as the protocol counts them, no control characters) are checked at load and on `set_setting`: a name over 64 would have been a 4400 at every hello.
- **Settings › Brain**, first in the window: the address (saved on Enter or leaving the field; a refused one stays to be mended), the token (a password field cleared once sent, with *Connect*, or *Reconnect* when it is empty and a token is saved), the link and what to do about it (`connectionLines`), and who the brain takes him to be while online. An *On-device* shield when the address is this PC. The titlebar carries DivoraVoice's `LOCAL · NO ACCOUNT` mark. With no token, Settings shows at start, opened at Brain (`FRITZ_SHOW_SETTINGS` still names another section). The first-run wizard, and *Test connection* as a probe, are not built: *Connect* plus the live status line is the test, and a probe would take a slot and an audit line.

*As built (PR 3, fourth commit: the speech bubble).*
- **The turn** (`src/avatar/state.ts`): a pure reducer, not a Solid store (the avatar page stays vanilla, and every write comes from the paced tick anyway). Asking shows the new turn at once, and anything later for another turn is ignored (after a barge-in the cancelled turn's last tokens, done and idle still arrive). A token appends, or replaces on `restart`; progress shows the latest only until the end; `done` supersedes the tokens, its `" [interrupted]"` mark taken off and shown as a note, its pictures counted and never kept (each a data: URL); an `error` for the shown turn ends it with the apology, backticks taken off (`fritz_error`'s ref), the reply so far kept; an error for no turn isn't shown; the link lost mid-turn ends it with an apology of the page's own. `revision` moves only on a change the bubble shows. Barge-in: the page cancels the shown turn, then says the new one (the brain starts it once the old has stopped).
- **The bubble** (`bubble.ts`, `BubbleView.ts`, `bubble.css`): plain DOM over his head, pointed at a point 0.2 m above his head bone, `pointer-events: none` with nothing focusable, text only ever set with `textContent`. Its envelope is moved only by the paced tick, so it waits while he is parked or the display is off. The shared motion spec (`src/shared/motion.ts`): materialise scale 0.6→1 and blur 8→0 px over `400 × motion` ms, opacity over at least 330 ms at any motion (so at functional it only crossfades, D14); a hold of `clamp(6000, 50 ms × chars, 30000)` after done (the plan's "6 s", lengthened for long replies, D13; `READ_MS_PER_CHAR = 0` gives the literal 6 s), paused while the cursor is over his window and turned back while it fades; then a 600 ms fade. The latest progress is a smaller `--text-mid` line after an `--indigo` orb, not `.eyebrow` (9.5 px `--text-lo`, under AA there, D15). The panel is opaque `--surface-2` with `--line-strong` and `--shadow-2`; `--text-hi` and `--text-mid` are tested at 4.5:1 or more on it in all six mood and theme pairs, and the dimmer tokens are kept out of the stylesheet by a test. The reply drops Markdown's marks (bold, italics, code, headings, links, fences). Pictures aren't shown yet; a note says how many came. Styles are written only when they change, and the text written and measured only on a new revision. With no room over his head (under 64 px), it sits at the top of the window, over him, without a tail.
- **His window** gains headroom: `frameSpan(…, headroom)` keeps the top 28% clear (`HEADROOM`), and `FIRST_SIZE` is 340×640 (640 × 0.72 ≈ PR 2's 460), which `build_window` now uses too. A saved `avatar.rect` keeps its size, so he is smaller in it until Arranged taller (no migration). The gaze measures its distances in the height he is framed in, so the headroom doesn't change his look.
- **`setPhase`**: thinking starts a 1.2 s glance up and to his left (yaw −14°, pitch 12°, eased as any look) and tilts his head 4° while the turn thinks, easing in and out; with no motion, neither. Listening, transcribing and speaking are kept with no pose of their own (PRs 8 and 10).
- **The say bridge** (D5): `companion_say(text)` from any window emits `companion:say {text}` to his page, which asks the brain; refused with why when the text is blank or over 8,000 characters, his window is closed, or the link isn't online (`companion::say_refusal`), and logged by its length, never its text. Its first caller is Settings › Brain's *Ask him something* (a field and *Ask*, enabled while connected; cleared once taken, "He's answering on your desktop."); PR 4's prompt is the second. `FRITZ_PRETEND_SAY`, in a debug build only, asks once at the first online report, for a live check with no click.
- **From the review:** everything the bubble says is one bottom-anchored, clipped column inside the panel, so a long apology in a small window loses its oldest lines off the top rather than spilling past the panel; the top fade is at most a third of what shows, and is looked at again when the width changes. A turn that ends with nothing to show says so in his words rather than leaving an empty bubble. The tail's tip, not the panel's edge, is `GAP` above the point, and that point is never below the model's own top (his hair). The first window is made to fit a work area too short for 640, never placed above its top. His window closing forgets the page's last report (its session went with it), so an Ask is refused until the next page is online.
- **Not in this commit:** images in the bubble, a hit rect for "over him" (PR 5: hover is his window's rectangle, and only heard while his eyes follow the cursor), the phase reported to the shell (nothing reads it yet).

### 4.4 The prompt window — PR 4

`Prompt.tsx`: a single-line input (Space Grotesk 16 px) on a `--surface-1` panel with the brand gradient as a 2 px bottom rule while connected; placeholder "Ask Fritz…"; Enter → `say`, hide; Shift+Enter → newline; ↑ recalls last prompt; Esc hides; a `.eyebrow` shows `LOCAL · NO ACCOUNT` and the connection dot (`--success` online, `--warning` connecting, `--danger` offline).

Rust `prompt::open()`: `snapshot_foreground()` (Lorraine `workerw.rs:480`; `restore_foreground()` at `:515`) → position centred horizontally 160 px above the avatar's top edge (clamped to the work area) → `show()` → `set_focus()` (this window is allowed to; it is not the overlay) → emit `prompt:open`. `prompt::close()`: `hide()` → `restore_foreground()`. The page sends `invoke('close_prompt')` on Enter/Esc. Hotkey `prompt` toggles.

**Test (vitest):** input semantics (Enter/Shift+Enter/↑/Esc) via DOM events. **Manual:** opening from a fullscreen game does nothing while `monitor:covered` is true.

*As built (PR 4, first commit: who gets the keyboard back, in one place).* PR 4 lands in six commits, each reviewed: this one, the hidden prompt and its way out, the way in (the hotkey), hotkeys rebound live, Settings › Hotkeys, then the first run.
- **`keyboard.rs`:** the `Keyboard` trait (who has the foreground, taking it with plain `SetForegroundWindow`, who may take it back, which windows are ours, the control window, the app in use) and the two rules every window that takes the keyboard follows: `return_target` (whom to save before taking it: someone else's usable window, else the app beneath; of ours, only the control window) and `hand_back` (the saved window if it can still take it, else the app in use). Arrange's `focus` and Lock's `return_focus` now call them; the overlay's `Native` is `Native: Keyboard`. No behaviour changes: every overlay test passes as it was. Lorraine's `snapshot_foreground`/`restore_foreground` are not lifted: they aren't in `desktop/`, and their restore is unconditional where Fritz's is gated (`should_return_focus`); the prompt follows only their pattern (save before show, hand back on close).
- **The `set_focus` scan** (DivoraVoice's `the_overlay_never_calls_set_focus`) covers the whole shell (`the_shell_never_calls_set_focus`, every module's source), and a second test holds its list to lib.rs's `mod` lines, so a new module can't slip past it.

*As built (PR 4, second commit: the prompt window, and its way out).* Nothing opens it yet; the next commit does, from its hotkey.
- **The window** is declared in tauri.conf.json (`prompt`, 640×120, transparent, on top, out of the taskbar, `visible` and `focus` false, autofill off, the shared browser arguments) and pinned out of Alt-Tab at setup, as the avatar is. Its capability grants only listening; `prompt_say` and `prompt_close` check the calling window first, as `companion_config` does.
- **One close** (`prompt.rs`) for every way out: Enter taken, Esc, Alt+F4, the page loading again, and the owner going elsewhere. While the prompt (or a window it owns) has the keyboard, it hands it back by `keyboard::hand_back`, gated by `should_return_focus`; then it hides; then, if the hidden prompt still has the keyboard, the app in use is given it. Going elsewhere only hides it. It runs once (`open` is swapped), and each close carries the open it was asked in, so a close left from an earlier open never closes a later one. Closes are posted through the async runtime: tauri runs a main-thread task inline when asked from the main thread, so a close asked in a window procedure or a WebView2 callback would otherwise run there. Departures from §4.4 above: no `set_focus` (it taps Alt into the owner's app when Windows refuses), and the keyboard is handed back before the hide, not after.
- **Blur** comes from Windows (`WM_ACTIVATE`, a subclass: `windows_ext::watch_deactivation`) as well as the webview, which alone misses a deactivation when its page never had focus.
- **A turn is taken once his page has sent it.** `companion:say` now carries a number. The avatar's page first takes the turn (`companion_take`, which the shell grants only while it still waits for it), then asks it and answers `companion_said` with whether the link took it. The shell waits 5 s for the take, and 5 s more for the answer of a turn the page took. So the prompt (and Settings' Ask) hears when the link dropped between its last report and the turn, instead of the question vanishing after the prompt closed; and a turn the shell has given up on (saying "try again") is never asked after all, so the owner never asks twice. A turn the page took but never answered may have been asked, so it says to look at his bubble before asking again, never "try again". The shell alone decides, by its own monotonic wait: no clocks are compared between processes.
- **The page** (`src/prompt/`, Solid): a two-row field (a single line with Shift+Enter for a new line contradicts itself); Enter and Esc armed on the key's way down and acting on its way up, so the closing key's release never reaches the owner's app and the hotkey's own release does nothing; ↑ recalls only into an empty field; Tab and the browser's keys swallowed, by `e.code` too on a layout that isn't Latin (Chromium acts on the key's place: Ctrl and the R key reloads though it types к); the right-click menu off. A click anywhere but the field leaves the keyboard in it. The line says *Asking him…* while the shell decides; a refusal is cleared by typing, by a retry (so the same words are said afresh) and by a change in what the line says; and a question still out from an earlier open is let go, its answer touching nothing in the new one (but a question taken, in any open, leaves the field if it is still what's there, so Enter can't ask it twice and nothing typed meanwhile is lost). AltGr letters (Ctrl and Alt) are never matched by place, so Polish ś types. The line under it says in words whether he can be asked (the control window's `connectionLines`, now in `src/shared/link.ts` with `parseCompanionStatus`), and the dot only repeats them: on light themes `--warning` is far below 3:1, and the words carry the meaning. `LOCAL · NO ACCOUNT` is `--font-mono` 11 px in `--text-mid`, not `.eyebrow` (9.5 px `--text-lo` fails AA). Its text is AA on `--surface-1` in every mood (a test), and nothing in it moves: prompt.html joins both build gates (`PAGES`).
- **Readiness** (the page saying it has mounted, for the hotkey's gate) comes with the next commit, which first reads it.

*As built (PR 4, third commit: Ctrl+Alt+F opens the prompt).*
- **The key** (`hotkeys.prompt`, id `prompt:toggle`, registered last so an older action keeps its key) opens the prompt inline in `WM_HOTKEY`, while the press's right to the foreground is fresh (a test holds `on_shortcut` to it: never posted or spawned); its key again closes it, handing the keyboard back. `prompt.rs` never calls the global-shortcut plugin, whose lock is held there.
- **Gates**, checked before any window is touched, each refusal one log line and nothing shown: its page not ready; Fritz being arranged; no monitor; and anything nothing should open over: the lock screen, another app's fullscreen window on any monitor, a Direct3D fullscreen app or presentation mode (`SHQueryUserNotificationState`), a fullscreen window on the prompt's own monitor. Departure from §4.4: no `monitor:covered` event was ever built, so the gate asks `cover::covered_by` itself. The lock and the shell's busy state come from the cover watch's last look (about a second old), so nothing inside `WM_HOTKEY` waits on Windows' session service; only a lock or a busy state the cache still says (just after sign-in, or just after a game quit) is checked with Windows. A window counts as fullscreen when it covers a monitor and isn't a *framed* window merely maximised (Chromium's test): a borderless window maximised to fill its monitor (a player, a kiosk, a presentation) is fullscreen, for the prompt's gate and for the cover watch's park alike.
- **Readiness** is the page's own `prompt_ready`, sent once it has mounted and listens, and cleared when its page starts loading again: a page that failed to load never says so, so the prompt never opens empty (WebView2's "finished" fires on failed loads too).
- **Placement** (`prompt_rect`, pure, a table of tests): centred on his window (where he would stand while hidden, else his first spot), its bottom 12 px above his top, or 12 px below him with no room above; shrunk and kept inside his monitor's work area at that monitor's DPI; a third of the way down with no anchor. Placed on the main thread, where tao's setters are synchronous, read back with Win32, up to three passes. Departure from §4.4: not "160 px above the top edge", which predates the bubble's headroom.
- **The open**: who had the keyboard is saved (`keyboard::return_target`), the prompt placed and shown without activating, then the keyboard taken with `SetForegroundWindow`; refused, the prompt hides again at once and the open is undone. Each open is numbered (a close carries its number), and the opens that took the keyboard are counted apart, before the take, for the foreground log.
- **The foreground log** learns PROMPT: the prompt in front is PROMPT only for an owner's open that took the keyboard since its last PROMPT line (or carrying on a PROMPT run); without one it is a HIT, and its window keeping the keyboard after it closed is one HIT, "kept after the prompt closed". Each poll reads the foreground, then who is showing, then the foreground again, and judges only readings that agree, so a close landing between them (keyboard handed back, then hidden) is never logged as the prompt keeping the keyboard; the control window's HWND is looked up once, not through a main-thread round trip each poll.
- **`FRITZ_PRETEND_PROMPT`** (a debug build only, read at one call site with `cfg!(debug_assertions)`): once the page is first ready, the real open path, gates and all, but off screen and never taking the keyboard, logging where it would stand; never counted as an owner's open.

*As built (PR 4, fourth commit: hotkeys rebound live).* The shell half of Settings › Hotkeys; the section itself is the next commit.
- **`set_hotkey(action, accelerator)`** (`prompt`, `arrange` or `park`; from the control window only) binds the key the moment it is saved. It is checked first (`hotkeys::check`): it must parse; hold Ctrl and Alt together, or Win, unless it is F13 to F24 alone; and be no other action's, as set or as bound (one that fell back at start holds its default), nor push-to-talk's. Then it is registered, saved, swapped into the bound list, and only then is the old key let go, so the action always has a key: a key Windows refuses ("Another app already uses …", from global-hotkey's own error text, which the plugin flattens) is never saved, and a failed save lets the new key go again. The same key spelled anew is only saved. Departure from DivoraVoice, which lets the old key go first.
- **Threads and locks.** A rebind runs on a blocking worker (the plugin's register and unregister wait on the main thread), one at a time. The bound list is locked only in `with_bound`, never across a plugin call, since the handler takes it on the main thread inside the plugin's own lock; the handler never rebinds. Tests hold all three by scanning the source.
- **`hotkeys_bound`** says each action's key as Windows holds it now, or null, so Settings can tell the owner truthfully when a setting fell back or was refused.
- **`set_setting` refuses `hotkeys` and `hotkeys.*`** (`window_may_set`, its first line): a key saved by its path alone would be unchecked and wait for the next start. The store's own `settings::set`, and the shell's `change_setting` that `set_hotkey` saves through, are unchanged, as is the load repair: a hand edit still only has to parse.
- **The modifier rule is stricter than D24** (owner to confirm): Ctrl or Alt by itself (with or without Shift) is refused too, not only a key with no modifier, since `RegisterHotKey` would take Ctrl+S, Alt+F or Alt+F4 from every app. Not refused, and the owner's call: on a layout with AltGr, Ctrl+Alt and a letter types a character (Polish ą is AltGr+A, which is Arrange's default).

*As built (PR 4, fifth commit: Settings › Hotkeys).*
- **The section** (`src/control/sections/Hotkeys.tsx`, after *Fritz*, which `FRITZ_SHOW_SETTINGS=hotkeys` opens) has three rows, *Ask Fritz*, *Arrange him* and *Hide or show him*; push-to-talk's comes with PR 8. Each row has DivoraVoice's `HotkeyCapture` (click, press the chord, Esc cancels; the Windows key shows as *Win* and is saved as *Super*) and *Default*, which waits while the key is already its default. A key goes to `set_hotkey`; a refusal is said on its own row as an alert, never the window's banner, followed by whether the row's key is working, and the row keeps the old key, which still works. A refusal lasts until what the shell holds is read again (the window comes forward, or any key is tried); the same refusal twice is a new alert; while a key is being tried its row's line waits, since the new setting arrives before what is held. Keys are named with *Win*, never *Super*, in every line. *Default* pressed from the keyboard leaves the focus in its row, and a held Enter acts only once there (its repeats would click the field it moves to, arming it and trying Enter). Each row's line says what the key does, or, from `hotkeys_bound`, that the key set isn't the one working: none at all ("Not working: he couldn't have … when he started"), or the default it fell back to at start ("Working on …"). The *Fritz* rows' "Or press …" now name the key Windows holds, and say nothing when there is none.
- **A chord Fritz or another app already holds never reaches the field**: Windows hands it to its owner, so it does its job (D29). The section says so; there is no pause of Fritz's keys while capturing.
- **Lifted from DivoraVoice** (`docs/LIFTED.md`): `HotkeyCapture`, `Kbd` and their test, verbatim; the three accelerator converters from its `src/data/hotkeys.ts` and their tests; the capture's CSS, keycaps and shimmer, with two changes: the hint in `--text-mid` (its `--text-lo` at 11 px is below AA on `--surface-2`, a test says so), and the capturing ring in the accent rather than a fixed violet. The shimmer is quieted by the functional-motion switch already there. FLAG (D28, the owner's call): the capture reads `e.key`, so Shift+1 or an AltGr chord is refused by the shell with its reason; reading `e.code` would be a change to the lift.

*As built (PR 4, sixth commit: the first run).*
- **When it shows:** `control_opening` answers `wizard` (`CONTROL_WIZARD`) with no token yet, unless `FRITZ_SHOW_SETTINGS` names a section, and whenever it says `wizard`. At start, Settings is shown through a wait: never over the lock screen, another app's fullscreen window in front or on the monitor where Settings stands (its hidden window is already placed), or the shell's busy states (the prompt's gate, asked of Windows itself since the cover watch may not have looked yet), looked at again every 2 s off the main thread and said once in startup.log; and not at all if the owner has opened Settings meanwhile from the tray. Departure from §4.8's first run, which showed it at once over whatever was in front.
- **The wizard** (`src/control/Wizard.tsx`, Fritz's own code after DivoraVoice's layout) takes the sections' place while it is open, so no id appears twice: a rail of the four steps (`aria-current="step"`, the ones before marked done), the step's heading (focused as each step comes, inside the page only), a polite live line ("Step n of 4: …"), and a footer of *Skip setup*, *Back* and *Continue*, which on the last step is *Summon Fritz*. The steps are Settings' own rows: Brain (the token, the link, and Ask to try him), the Model rows (now `sections/Model.tsx`, shared), Hotkeys, and lines on what is ready and what isn't (`firstRun.ts`, pure). *Summon Fritz* unparks him (`set_parked(false)`, which opens his window again if need be), then closes the wizard and hides the window as the × does; refused, both stay and the banner says why. Esc does nothing special, and nothing is kept: About › *Replay the first run* shows it again, at its first step. Departures from §4.8's first run: no file picker for his look (it would need `tauri-plugin-dialog`), and no lifted wizard code.
- **Brain › Ask stays** (the owner's call), its line naming the prompt's key as Windows holds it: "Anywhere else, press …". A token pasted and left is saved, as the address is, so the first run's *Continue* never drops one; left for its own *Connect*, the press saves it, once, and *Connect* stays where the focus can be while it saves (busy, not disabled), giving the focus back to the field after a refusal with no token saved. Ask's field is unavailable rather than disabled while he isn't connected, so a reconnect never drops the focus from it. The window's own refresh clears only its own failure from the banner, so a refusal said while the window was away is still there when it comes back. The last step's lines never claim the placeholder while he still wears an export loaded before.

### 4.5 Avatar interaction — PR 5

Arrange: `set_arrange(true)` → `Input::Mode(ModeRequest::Arrange)` (lifted) → the overlay lifts click-through, takes the foreground with `try_foreground`, the page shows a dashed `--line-glow` frame and a resize grip; drag moves the window (Tauri `startDragging` works here because the window is now focusable? — **no**: keep `focusable(false)` and move with `SetWindowPos` from mouse deltas the page reports via `invoke('arrange_drag', dx, dy)`); Esc, the tray or a 30 s lease without a beat → `Locked`, `return_focus`, save the rect. Locked: hook right-click → tray popup; double-click → prompt. **Tests:** machine transitions (cargo); drag maths (vitest).

*As built (PR 5, first commit: his shape).* PR 5 lands in commits, each reviewed: his shape, the mouse hook (watching only, with its switch), a right-click on him opening his menu, a prompt that waits for a click, then a double-click on him asking him. The owner's calls, 2026-11-15: his body is solid to the left and right buttons while the hook is in (a click beside him still lands behind him, which rewords Spike 0's click-through row); his right-click menu never takes the keyboard; a double-click Windows won't give the keyboard to leaves the prompt waiting for a click.
- **Arrange is as PR 1 and 2 built it**, which the paragraph above predates: he is made focusable and dragged with `startDragging` (resized with `startResizeDragging` from the grip), not moved by `SetWindowPos` from page deltas, and the lease is the page's 1 s beat missed three times, not 30 s.
- **His shape** (`src/avatar/hitShape.ts`): not one box (`boundingRect`), whose empty corners beside his head would be his too, but up to six. Once per model, standing at rest, his triangles are read with each corner as three's precise box reads a vertex (morphs and skinning, then the mesh's place in the world; every nth triangle past 200 000) and cut into 12 horizontal bands over his height, each as wide and deep as he is there. Triangles, not vertices alone: a long flat face has no vertex between its ends (the placeholder's shin is one), and a band it only passes through would otherwise be left out, a gap across his legs that the first screenshots showed; each triangle is cut at a band's edges, so a slanting arm widens a band only as far as it reaches there. Then neighbouring bands are merged, least added area first, until six are left. At every `fit()` (a model loaded, a resize, a new scale) each band's eight corners are projected through the camera into CSS pixels, padded by 3% of the view's shorter side for his idle's sway, rounded outward and kept inside the view. The bubble's room over his head is no part of it. Between his feet, and between an arm and his side, a band is still one box: that gap is his.
- **`set_hit_rects(instance, page, seq, view, rects)`** (plan 14's name; `avatar.rect` already names his saved window), from his page alone. The boxes are CSS pixels of a page `view` big, and the shell keeps them as 16-bit shares of his window in atomics (`src-tauri/src/hit_shape.rs`), mapped onto wherever his window stands when asked: a drag, a park or a new DPI needs no new send. Refused: more than six boxes, a number that isn't one, a view no window has, or boxes covering more than 85% of the view (a page's mistake must never make his whole window solid). Departure from §4.2, which had physical pixels stored as screen pixels.
- **Order and freshness.** Sends go one at a time, the newest only (`oneAtATime`, now in `src/shared/` and generic; his link's reports use the same one), and only when an edge has moved 2 px or the view or the count changed. The shell numbers every load of his page (`PageLoadEvent::Started`), the page asks its number once (`avatar_page`) and stamps each send with it and its own count; the shell keeps a send only if it is the live window's, the current load's and later than the one kept, so no clock is compared between processes and a send still on its way from the page before a reload is never taken for the new one's. A send the shell takes for an older page's has the page ask its number again. While the page draws it sends the shape again every 5 s, and the shell counts a shape unheard for 15 s as gone, so a hung or crashed page can't leave an invisible patch of the desktop his. The shape is forgotten when his page starts loading and when his window is destroyed, and the page sends none while its WebGL context is lost (a GPU reset draws nothing of him).
- **Not in this commit:** anything that reads the shape (the hook is next), and `cursor.over`, which stays his window's rectangle: the bubble's hover hold is read over the headroom too.

*As built (PR 5, second commit: the mouse hook, watching only).* `src-tauri/src/hook.rs`: a `WH_MOUSE_LL` hook that decides every press as the later commits will act on it, and in this commit only logs what it would do (`ACTS` lifts one button per commit: the right with the menu, the left with the double-click). Nothing is swallowed.
- **In only while he can be clicked**, a departure from §4.2's "installed once at start, if enabled": the switch (`avatar.clicks`, on by default; Settings › Fritz › *Clicks on him*) on; his window open, drawn, Locked and not hidden (by the owner or the cover watch); the display on; the session unlocked; the shell calling nothing busy (a Direct3D fullscreen app, presentation mode); and no other app fullscreen in front (the cover watch keeps that in an atomic once a second). One thread, `fritz-mouse`, decides at every overlay step, display change, setting change and lock or busy change (a non-blocking poke), and every 500 ms, and is the only one that puts the hook in or takes it out; `fritz-mouse-hook` only installs it, at the highest priority, and pumps. So under a fullscreen game, on the lock screen, with the display asleep or while he is arranged there is no hook at all.
- **A press is his** (§4.2's "rect only", made explicit as plan 14 asks): the hook is armed; the press is real (an injected one, from a script or a remote tool, passes and counts for nothing); the gate is open; his window is shown and click-through; the point is in his window and inside a fresh shape of the live window; the app in front isn't in a menu, moving or sizing a window, holding the mouse capture or showing a shell flyout (Start, Search, the notification centre); and no window above his takes the click there (visible, holding the point, not click-through, not cloaked; past 512 windows it counts as covered). Left and right only: the middle and X buttons, the wheel and moves always pass. A press's release goes with it wherever it lands, and a double-click is timed as Windows times one (its time, down to down, and half its rectangle each way at his window's DPI).
- **The procedure takes no lock, writes no log and waits on nothing**: everything it runs lies between two markers a test scans, with every function of another module it calls, and the overlay's state is mirrored for it into one atomic at every step (managed state is looked up under a lock). Its panic is caught and disarms the hook until it is put in again; the panic hook writes nothing for its thread, and the owner thread writes the line instead. Windows can drop a slow hook silently, so while it is in the owner looks every 2 s: the cursor moved 8 px or more and the procedure heard nothing, twice in a row, puts it back, at most once a minute. The mouse over an app run as administrator looks the same (Windows shows a hook of ours no input going there), and so does a cursor another app moves; each costs at most one needless put-back a minute, warned of once and counted after.
- **What it keeps**: the last left press on him, for a double-click, and counts (events, presses, presses on his shape, the slowest answer, put-backs), which `mouse_hook_status` reports and Settings › Diagnostics › *The mouse hook* shows. The window reads them as it opens, whenever it comes forward and after the switch, and `hook:status` brings them up to date when the hook goes in or out, is put back or fails; there is no polling, so while the window stays in front the counts stand as last read. The log names gestures, never a point.
- **Debug builds only**: `FRITZ_HOOK_WHILE_HIDDEN` puts the hook in while he is hidden, undrawn (hidden from the start, he never draws) or the display is off (nothing is his: the procedure's own gate never takes this override, and always asks `why_off` with `while_hidden` false), and `FRITZ_PRETEND_CLICK=right|double` runs a pretend click through the decision once his shape is held, its spot forced to "him", and its gesture over the channel to the owner thread as a real one goes.

*As built (PR 5, third commit: his menu).* A right-click on his body opens the tray's own menu where the button was released (`ACTS.right`; the press and its release are his, so nothing beneath gets them).
- **On the tray's own window** (`src-tauri/src/popup.rs`): a subclass on tray-icon's hidden `tray_icon_app` window shows the menu the tray holds now (`TrackPopupMenu` with `TPM_RETURNCMD`, then the chosen id sent to that window as `WM_COMMAND`, which muda dispatches as a click on the tray icon's menu). Asked for by a registered message from the hook's owner thread, it runs from the main thread's message loop, outside tao's event handler, so the shell's main-thread work goes on while the menu is open. No menu object is built and no muda id spent.
- **Mouse only, always** (the owner's call, 2026-11-15, over the design's D19-D20): the foreground is never asked for, so the app in front keeps the keyboard, nothing is handed back, and the foreground log writes nothing for it. A menu shown without the foreground doesn't close itself on a click elsewhere, so the hook reports such a press and the menu is ended (`EndMenu`, on its own thread); 20 s with no click ends it too, and so does the hook going out. Each of his menus has a number, and an end asked for one never closes a later one (the critique's (c)3).
- **A menu late to open never opens.** A right-click on him marks his menu asked for; any real press after it, or the hook going out, takes that back, and the main thread opens the menu only if it still holds when it gets there (it may be busy). Both sides store, then read (the menu marked up before the answer is taken; the answer cleared before the press reads which menu is up), so either the menu stays shut or the press sees it and ends it.
- **The tray icon's own menu** is untouched, and while it is open presses pass to it (the hook's gate), so it closes as any menu does.
- **Rebuilds wait** while any menu of Fritz's is open, and the check now runs on the main thread just before the rebuild (`tray::refresh` posts itself there), so a menu can't open between the check and the swap, a race the design's own version left on the path from `open_avatar` (the critique's (a)2). A rebuild asked for meanwhile runs once the menu has closed and no click for the tray's window is still queued, so a click always meets the menu it came from. This changes the tray icon's own menu too: a Hide from the hotkey while it is open no longer swaps it underneath.

*As built (PR 5, fourth commit: a prompt that waits for a click).* The state the double-click needs, which nothing opens yet (the next commit does). A gesture's open (`Opener::Click`) is the hotkey's while Windows gives the prompt the keyboard; refused, it stays shown and waits for a click rather than hiding.
- **Waiting** (`src-tauri/src/prompt.rs`): its page is told before it shows (`prompt:waiting`), and until the window has the keyboard the field says "Click here to type…" and the line "Click in the box to ask him; anywhere else closes it." A status that says he can't be asked (his window closed, no brain) wins over that line (the critique's (b)8). The owner's click into it is a click on a window of ours, which Windows activates (`WA_CLICKACTIVE`); the prompt is then the ordinary one, and the page is told it no longer waits. It closes, unanswered, after 20 s, and (from the next commit) on a click elsewhere; neither close touches a prompt that has had the keyboard, or a later open. Its key on a waiting prompt takes the keyboard into it rather than closing it: the owner asked to type; who had the keyboard is saved then, not at the open (they may have moved on during the wait). A prompt still waiting never had the keyboard, so its close hands nothing back (a tray icon menu opened meanwhile keeps it).
- **Every open starts afresh** (the critique's (b)1): whether it waits, whether it has had the keyboard and whether it is counted are reset at each open, and a gesture's open the keyboard is given to tells its page at once that it doesn't wait. Told it waits, the page treats it as a new open, as it does the window getting the keyboard: a refusal or question from the open before is no part of it.
- **The foreground log** (the owner's call, 2026-11-15): a waiting open isn't counted as the owner's (`prompt::takes`) until its key takes the keyboard into it or, from the next commit, the hook reports a click into it; the prompt coming to the front any other way is a HIT, so a window activated unasked can't pass as the owner's.
- **Debug builds**: `FRITZ_PRETEND_PROMPT=wait` opens a waiting prompt off screen, never asking for the keyboard and never counted; any other value keeps PR 4's pretend open.

*As built (PR 5, fifth commit: a double-click asks him).* The left button on his body is his too (`ACTS.left`), and a double-click on him opens the prompt (`Opener::Click`, posted to the main thread), which takes the keyboard or, refused, waits for a click.
- **While it waits** (D18): a press anywhere but on it or on his body closes it (the hook reports it and lets it pass); so do the double-click on him again (its own close, "a double-click on him again"), 20 s with no click, and the hook going out (he was hidden or arranged, the switch turned off). A left or right press on his body leaves it waiting (a right-click opens his menu over it); a middle or X press there isn't his, passes to the window beneath and closes it. A press inside the prompt's window that the hook can't place (a window above it there) neither counts nor closes it. A waiting prompt found in front (by a close meant for a wait, by its key, or after the hook's report of a press into it) is in use, its activation unseen (Windows may send none for a click into a prompt it already made its thread's active window): it no longer waits, a close meant for a wait keeps it, and its key closes it rather than taking it again. The take of the prompt (a gesture's, or its key's into a waiting one) alone decides whether it waits: an activation Windows sends inside the take, refused or not, changes nothing (whether Windows activates it within its own thread as it refuses is the owner's O10 to see).
- **A press into it is the owner's** (the owner's call, 2026-11-15): the hook's procedure counts it as the owner's open there and then, before the press reaches the prompt and Windows activates it, so the foreground log's PROMPT rests on the hook's evidence; the prompt coming to the front any other way is a HIT. The count is one word, the open counted (`credit`): the main thread counts its opens, the procedure a press into a waiting one, whoever claims it first counts it, a claim from an open that has ended is taken back, and an open that never had the keyboard gives its count back as it closes. The press also says who had the keyboard then: that app gets it back as the prompt closes, even if the owner moved on during the wait.
- **Settings › Fritz › Clicks on him** now begins "Double-click him to ask him something; right-click him for his menu."; the README and Spike 0's clicks row say the same, and Phase 1 gate (4) is reworded below.

*As built (PR 5, sixth commit: Ask Fritz… in his menu).* The owner's yes to D23 (2026-11-16), reversing PR 4's D22: *Ask Fritz…* is the first item of the tray's menu, which is also his right-click menu, then a separator, both built once and held by every rebuilt menu, as the Appearance submenu is, so a rebuild spends no muda id on them. A click on it is input Fritz's process received, so the prompt it opens (`Opener::Menu`) takes the keyboard as the hotkey's does, counted first; refused, it hides again (it never waits). On a waiting prompt it takes the keyboard in (a press on his own menu while it is up spares a waiting prompt, so the menu's choice decides: Ask Fritz… takes the keyboard in, and any other choice closes it; a click on the tray icon itself is a click elsewhere, which closes a waiting prompt first, and Ask Fritz… then opens it again with the keyboard); on one in use, or a pretend one, it changes nothing.

*As built (PR 5): Arrange.* PR 5 only stands the hook aside while he is arranged; Arrange itself is as PR 2 built it, which differs from this section's plan in three ways:
- the lease is a 3 s heartbeat (`LEASE_TICK` 1 s × `LEASE_MISSES` 3, `overlay_machine.rs`), not 30 s;
- Arrange makes him focusable and drags with `startDragging` (the avatar page's `main.ts`), not `arrange_drag` and `SetWindowPos`;
- the frame keeps its fixed colours (`avatar.html`); the `--line-glow` frame is left for later.

### 4.6 Voice — PR 8 (capture) and PR 10 (playback + lip-sync) · Phase 2 · depend on PR 9

**`audio_in.rs`**: `cpal` default input device (DivoraVoice's path) → resample to 16 kHz mono (`rubato`, as DivoraVoice) → PCM16 ring buffer; `start()` on `hotkey ptt pressed`, `stop() -> Vec<u8>` on `released` or at 30 s; the bytes go to the page via a `ptt:clip` event (base64; a 30 s clip is ~960 KB — acceptable; or write to a temp file and pass the path), and the page sends one binary WS frame + `audio_end`. Emit `ptt:level` RMS at 20 Hz while recording for the bubble's meter (DivoraVoice's emerald→gold→crimson meter component). Tray `Mute` unregisters the PTT hotkey and shows the `muted` sigil on the avatar's bubble.

**`LipSync.ts`**:

```ts
export class LipSync {
  constructor(ctx: AudioContext) { analyser = ctx.createAnalyser(); analyser.fftSize = 1024; }
  attach(node: AudioNode): void;          // playback graph: source → analyser → destination
  sample(dt: number): number;             // RMS of time-domain data → target = clamp((rms - 0.02) * 6, 0, 1); attack 80 ms, decay 150 ms
}
```

Playback queue: `speech` frames decoded with `ctx.decodeAudioData` and scheduled back-to-back on `ctx.currentTime`; `speak` frames (local TTS) go to `invoke('tts_synthesize', {text, voice})` which returns WAV bytes from `kokoro_tts.rs` (lifted `divora-core/src/tts/{kokoro,phonemize,speaker,tokens}.rs`, models in `%APPDATA%\com.divora.fritz\tts\`, fetched by a `scripts/fetch-voice-assets.ps1` adapted from DivoraVoice's). `state → speaking` while the queue is non-empty; `cancel` (PTT pressed while speaking) stops all sources, clears the queue, sends `cancel`, then starts the new recording — barge-in.

*As built (PR 8, first commit: his ears).* `audio_in.rs` captures through WASAPI in shared mode with Windows' own converter (`AUTOCONVERTPCM`) to 16 kHz mono PCM16, not `cpal` and `rubato` (the owner's call: no crate beyond `windows`). The microphone opens on a thread of its own only while push-to-talk is held, is never started if let go while it opens, and closes at release, 30 s, or an error. Push-to-talk is a held level (`Ears`); its key is `Ctrl+Alt+V` (§ 7, Q6), settings version 2 moving an old file's `Ctrl+Alt+Space`. A debug-only `FRITZ_SAVE_CLIPS` saves clips as WAVs for a live check. No level is emitted yet: `ptt:level` and the meter come later (the fifth commit).

*As built (PR 8, second commit: heard by a brain that can hear).* The page reports the welcome's `server_caps`, and its hello offers `audio-in`. The shell opens the microphone only for a brain whose welcome offered `audio-in` (`companion::ptt_refusal`, his window first); otherwise `ptt:refused {why}`. Each press for the brain is numbered: `ptt:listening {press}` from the ears' thread before the device opens, then `ptt:nothing {press, why}` or `ptt:clip {id, millis, press}`. The clip is not sent in the event as base64: it waits in the shell (`Handoff`, one clip, 10 s) for the page to take it as raw bytes (`ptt_take`, a `tauri::ipc::Response`, an ArrayBuffer on the page's side), which sends it with `CompanionClient.sendAudio` (one binary frame, then `audio_end`) and says so (`ptt_sent`). The bubble says *Listening…*, or why not (as a running reply's notice, the reply kept); a newer press's listening supersedes an older press's clip.

*As built (PR 8, third commit: push-to-talk's row).* Settings › Hotkeys has a fourth row, *Talk to him*, and `set_hotkey` takes `ptt`: push-to-talk is one of `hotkeys::ACTIONS`, checked as the others are (PR 4's "kept for push-to-talk" refusal is now the usual "already Fritz's key to talk to him"). Push-to-talk moved to a new key is let go (`audio_in::release`, when `hotkeys::rebind` answers that the key moved, decided under its lock), since the old key's release would no longer reach Fritz; refused, or respelled as the same key, it is left held, the old key still bound and still letting go itself. The page's settings and `hotkeys_bound` parsers are built from `HOTKEY_ACTIONS`, and the wire fixture's `hotkeyActions`/`hotkeyDefaults` name `ptt` for both sides.

*As built (PR 8, fourth commit: the tray's Mute).* The owner's calls (2026-11-23): one check item, *Mute push-to-talk*, built once and held like *Ask Fritz…* (his menu is the same menu); the muted sign over his head the whole time; push-to-talk's key refused in Settings while muted. Muting (`set_muted`, on a worker, one at a time) tells his ears first (`Ears` holds a muted flag under its held lock: a held press is let go, a press opens nothing), saves `audio.muted` (now kept by Fritz: no window sets it), lets go of the key (`hotkeys::mute`, in a rebind's turn), and only then tells the windows. Unmuting takes the key again, the setting's or its default as at start. Muted at start, his ears are told before any key is taken, and push-to-talk's key is left to other apps. The sign is DivoraVoice's `muted` sigil built as DOM (his page has no Solid): in the bubble's corner while one shows, else on its own where its tail would point. Settings › Hotkeys' push-to-talk row says it is muted, and asks again which keys are held when Mute changes. A row's "Not working" no longer says *when he started*, as a key can now be taken later too.

*As built (PR 8, fifth commit: the level meter).* `ptt:level {press, level}` is sent from the ears' thread 20 times a second while he listens for the brain (the RMS of what came since the last, 0 to 1, as `audio_in` measured it from the first commit; a clip only saved for a live check sends none). His bubble shows DivoraVoice's horizontal meter (`HMeter`'s three elements, its CSS lifted) under *Listening…*: shown or hidden with the turn, so the bubble is measured as ever, its level and cap moved at every paint. RMS is read in decibels, −60 dBFS empty to 0 full (speech is a few hundredths as RMS goes, too little to see on a linear meter), and the cap holds the loudest of the last second (DivoraVoice's comes from its engine's peak).

*As built (PR 10, first commit: his voice in the shell).* The owner's calls (2026-11-25): `ort` 2.0.0-rc.12 with `load-dynamic` (asked again when its `std` turned out to force ndarray in: ten new crates, accepted), the CPU runtime rather than DivoraVoice's DirectML pair, three commits (the voice, then his speech, then his mouth; Settings › Voice after PR 10). The lift is `tokens.rs` (verbatim, as `tts_tokens.rs`), `phonemize.rs` (as `tts_phonemize.rs`, the text on espeak-ng's stdin as UTF-8 instead of an argument, which Windows passes through the ANSI code page) and the Kokoro parts of `kokoro.rs` and `mod.rs` (`kokoro_tts.rs`); not `speaker.rs`, which is VoxCPM's speaker check and no part of Kokoro. DivoraVoice loads Kokoro for every line; Fritz loads it once, at the first sentence, and keeps it, four threads and no spinning. A sentence is said whole: DivoraVoice's `split_text` cuts at every stop ("3.50" read as two), so it is kept for a text too long to say at once; a chunk whose phonemes pass Kokoro's 510 (twelve seven-digit numbers, 95 characters, are 748) is halved at a word rather than cut short; and espeak-ng's `--stdin` is given a newline after the text, since it overwrites the last byte of its input ("Buy milk" was read "Buy mil"). Both found by review. With the last byte read, a piece with no letter or digit in it is left unsaid, as espeak-ng would name it (a lone "!" is "exclamation", a "*" "asterisk"). The files live in `%APPDATA%\com.divora.fritz\tts\`, put there by `desktop/scripts/fetch_voice.py` (Python, standard library only: the owner's PowerShell runs no scripts), each checked against a pinned size and SHA-256: Kokoro and espeak-ng from DivoraVoice's `voice-assets-v2` release, `onnxruntime.dll` out of PyPI's onnxruntime 1.26.0 wheel, 121.8 MB in all. ONNX Runtime is opened only from there, by its full path (`ort::init_from`): System32's own copy is 1.17, which `ort` refuses, and `ort` panics when a load by name fails. And only after Fritz has loaded the DLL himself and found it a 1.24 or later (`runtime_usable`, through the `windows` crate): `ort::init_from` deadlocks on any DLL it can't load or won't take, since it builds its error through the library it failed to load and so re-enters its own once-lock (found by review, seen with a missing DLL and a fake one). `tts_ready` says whether the files are there, and `tts_synthesize` gives the page one sentence as raw f32 samples at 24 kHz (not WAV: the page builds an AudioBuffer from them), in `audio.ttsVoice`'s voice or George's. On the owner's PC a first sentence took 2.1 s for 2.2 s of speech, the load included, and the next 1.8 s for 3.9 s.

*As built (PR 10, second commit: he speaks).* The owner's defaults (2026-11-25): his hello offers `speak-local` only when the shell says his voice is installed (`tts_ready`, asked once as the page starts: files fetched later count from the next start); a push-to-talk press, a typed question or the link lost stops him mid-sentence; the bubble stays up while he speaks; he goes on speaking while parked; Kokoro is loaded as push-to-talk opens his ears (on a thread of the shell's own, only for a brain whose welcome offered `speak-local`), then kept. `speech.ts` takes the shown turn's `speak` frames, has the shell speak one at a time in order, and plays each through Web Audio as it comes, after the one before; `stop()` stops what plays, drops what waits and the rest of the turn. The AudioContext is made at his first sentence and suspended after five quiet seconds. Not WAV and `decodeAudioData`: the shell's raw 24 kHz samples go straight into an AudioBuffer. His window is never clicked, and Chromium's autoplay policy lets a page's audio start only after a gesture: wry adds `--autoplay-policy=no-user-gesture-required` itself only when an app passes no browser arguments, and this one passes `BROWSER_ARGS`, so the flag is now its last (found by review; the live check's DevTools calls give the page activation, so it couldn't show the block). A sentence that hasn't ended two seconds after it should have drops the rest of the turn and says so in the page's console, so a voice nobody hears can't hold the bubble up. The bubble shows the brain's `stt` in quotes over the reply (`heard`). No speaking pose and no mouth yet: the next commit.

*As built (PR 10, third commit: his mouth).* The sketch's `LipSync` as `lipSync.ts`, its numbers checked against Kokoro: run offline on three sentences, its 21 ms windows measured an RMS of 0.06 at the middle, 0.14 at the 90th percentile and 0.22 at the loudest, with a third of them (the gaps) under 0.02, so the sketch's `clamp((rms - 0.02) × 6)` opens his mouth about a quarter for most of a sentence and wide at its loudest. Attack 80 ms and decay 150 ms are time constants, so a frame's step is the same at any rate. The analyser (1024 samples) is one bus between his sentences and the speakers, made with the AudioContext; without one he still speaks, his mouth still. The paced tick samples it and sets `VrmActor.setMouth`, applied to the model's `aa` after the blink and before three-vrm applies the expressions; it moves at motion 0 too (the owner's call), and three-vrm maps a VRM 0.x model's `a` to `aa`, so the owner's VRoid export and the placeholder both move. While he is parked nothing is drawn, so his mouth waits with the loop. The three-band vowel estimate (`aa/ih/ou`) stays a stretch goal.

**Acceptance (Phase 2):** hold PTT, "what time is it?", release → `stt` text in the bubble ≤ 1 s after release on the owner's machine; first audio ≤ 3 s after release with `COMPANION_TTS=local`; mouth moves with the audio; PTT mid-sentence stops playback and `ollama ps` shows the model idle within a second.

### 4.7 Ambient layer — PR 12 (wallpaper) and PR 13 (widgets) · Phase 3 · depend on PR 14

Lift `workerw.rs`, `host.rs`, the slot/`ensure_attached`/watchdog code from Lorraine's `lib.rs:387-559` into `wallpaper.rs`, `power.rs` wiring, and declare `wallpaper-0..3` windows (transparent, `visible:false`) in `tauri.conf.json` with the shared browser args. `wallpaper/main.tsx`: the study scene (`StudyCircle.ts` draws the ring, ticks and threads on a canvas inside the paced loop; widgets are Solid components absolutely positioned from `widget_layout`), `power:display` pauses the loop, `check-no-input.mjs` guards the page. Widgets consume `Widget` frames from a second `CompanionClient` instance (caps `["widgets"]`) or the avatar window re-broadcasts them via Tauri events — choose the re-broadcast (one brain connection per device) and document it. `control/sections/Layout.tsx` is Lorraine's `control.ts:400-490` editor ported to Solid.

*As built (PR 12, first commit: the shell behind the icons).* The owner's calls (2026-11-27): the scene is **on by default** (`wallpaper.on`, Settings › Appearance › *Study scene behind the icons*; off gives the owner's wallpaper back at once); the shell, then the scene, in two commits; the study circle around Fritz (the next commit); a monitor covered by another app's fullscreen window stops drawing. Lifted from Lorraine at d62b7ec, as fresh files (desktop/docs/LIFTED.md): `workerw.rs` (Progman's `0x052C`, the WorkerW by Lorraine's three paths, the monitors with their DPI), `host.rs` (a host window per monitor in the layer) and `wallpaper.rs` (the slots, the controller moved into its host, the 600 ms watch, the resume rebuild), and `scripts/check-no-input.mjs`. Where it departs from the sketch above: the windows are **built at runtime**, not declared in `tauri.conf.json` (a declared window is made at every start, wanted or not; these are made for the monitors there are while the setting is on, labelled `wallpaper-<slot>-<n>`, and `capabilities/wallpaper.json` grants `wallpaper-*` the event listeners); the watch is a thread of its own, asking for windows from there (`build()` off the main thread only posts the window's making, so the watch then asks for its handle, which waits for it and fails if it wasn't made) and sending only host and controller work to the main thread; a host is put back over its monitor when it isn't (the layer moves with the desktop's top-left, and wry moves a controller's parent to the corner whenever its own hidden window is resized), and hosts tell Explorer nothing as they come and go (`WS_EX_NOPARENTNOTIFY`); a window closed by anyone else is refused, or built anew; `wallpaper/main.ts` (no Solid until PR 13's widgets) paints `backdrop.ts`'s radial light at 10 fps inside `PacedLoop`, scene time running at the motion factor, one still frame at functional; the fullscreen pause is Lorraine's opt-in `PAUSE_ON_FULLSCREEN` made a page pause (`wallpaper:covered`, per window, and `wallpaper_covered` for a page that starts late), the lock screen covering every monitor, and nothing hidden, so nothing flashes; a resume (`power.rs`) builds every homed slot anew, Lorraine's lesson. `check-no-input.mjs` reads what `wallpaper.html` reaches, as the paced-loop gate does, and the paced-loop and CSS-motion gates read the page too. `reach.mjs`'s `blankComments`, which both code gates read through, now takes the comments from the TypeScript parser (the trivia before each token, each file read as TSX or TS by its extension): the bare scanner it used lost its place after a template's `${...}`, which the study scene's own `main.ts` has. Live (the owner's say, twice, 2026-11-27, the second on the reviewed build): one 3840×2400 monitor; behind the icons in Progman's WorkerW, under `SHELLDLL_DefView`; 10 frames a second at its monitor's size; a new mood and functional motion followed; its host, moved off its place, put back with nothing reloaded; a close from another app refused; a fullscreen window over it stopped it and its going started it again; after an Explorer restart it was back in about 2 s; off and on; 1 to 4% of one core for the whole app while drawing; the foreground never ours. The owner's windows covered the whole desktop both times, so what shows on screen there was not sampled.

*As built (PR 12, second commit: the study circle).* The owner's calls (2026-11-28): the desk subscribes to clock, weather and desk (so the brain now fetches Open-Meteo while it is connected); the circle fades while Fritz is hidden; the parchment grain follows its switch onto the scene; faint, like a watermark. `circle.ts` (the plan's `StudyCircle.ts`): a ring at 0.62 of his window's height (120 to 560 px) with 72 ticks, an inner ring, a soft light at the core, one turn in 15 minutes of scene time; the three widgets as sigil-nodes (Sigil.tsx's own weather and desk, path for path, and a clock of its own) spread on the longest stretch of the ring that is on the page; threads lit while fresh (`feed.ts`: a widget holds for its `ttl_s`, 0 until the next, none while the link is down), dotted while not, a spark along a lit one while the loop runs. `follow.ts` eases after him (0.25 s) and fades (0.4 s) in real time (the paced loop's painter now hears real time beside scene time) and the loop runs at 30 fps until it settles. The shell (`wallpaper.rs`) sends each homed slot where his core is on its monitor (`wallpaper:fritz`, physical pixels, his height, whether he is shown; `null` to the others; `wallpaper_fritz` for a page that starts late), his core being his window's middle at the height of his body's middle below the bubble's 28% (framing.ts's `HEADROOM`); his window's moves and resizes poke the watch, the pokes coalesced. The re-broadcast, as chosen above: `widgetLink.ts` on his page subscribes on each welcome that offers `widgets` (`CompanionClient.subscribe`) and hands each frame to `companion_widget` (his window's alone), which `widget_feed.rs` keeps (the newest of each, eight at most, payloads to 64 KiB) and passes to the scene's windows (`widget:seen`; `widgets_now` with ages for a late page); the payloads wait for PR 13. `grain.ts`: a fixed-seed noise tile, one noise pixel to a device pixel, in the mood's `--grain-blend` at a third of `--grain-opacity`. The watch looks no oftener than every 33 ms however fast his window's moves poke it, and what counts looks (a homing unheard, a failed build's wait, the layer's fallback) counts only its 600 ms ticks. A covered page keeps its last frame, which shows the moment the cover goes, so it is drawn once as the cover comes and at each change of his place under it (or once the display is back), with the circle put where it now is, never left around an empty spot. Live (the owner's say, 2026-11-28; Fritz shown, the placeholder model, a stand-in brain and Open-Meteo on 127.0.0.1): all three widgets lit; the circle's core on his body's middle to the pixel; a clock fresh 3 s of every 6 went out and came back; moved 600 px, the circle followed at 30 fps and settled back to 10; hidden, it faded, and came back where he was; under a fullscreen window his parked circle was gone from the kept frame, and came back with him without a blink; the grain followed its switch; the brain gone, every thread went out; about 13% of one core for the whole app with him drawing at 30 fps; the foreground never ours.

*As built (PR 13, first commit: the widgets on the scene).* The owner's calls (2026-11-29): three commits (the widgets, then Settings › Layout, then the `desk_note` tool); "now playing" left out (Fritz has no system-audio capture: the plan's "`audio.rs` loopback already exists" is Lorraine's); the widgets on the primary monitor; quiet cards (a faint panel in the mood's surface, the title in the display face, times in the monospace); the clock in hours and minutes. The shell tells each page its monitor (`wallpaper:screen`: primary or not, and its work area from `rcWork`, from the monitor's corner; `wallpaper_screen` for a late page). `src/wallpaper/widgets/`: `Widgets.tsx` (Solid, the first on this page) draws a card per widget once its payload passes `isWidgetPayload`, dimmed (`.stale`) while it isn't fresh by the circle's own `Freshness`; `layout.ts` places each from `settings.widgetLayout` (top-left corner in percent of the work area, a scale) or its default down the left, scaled from the corner as Lorraine's `applyWidgetLayout` did (`uiScale` = height/960, 1 to 2.2, her numbers); `text.ts` words them (the clock in the brain's zone through `Intl.DateTimeFormat`, kept between payloads by the time since, written in Windows' Regional format (an alternate sort's `_suffix` cut off), its 12- or 24-hour clock and its hour's digits (in 0-9; a format's own digits are left as it writes them), which the shell reads, `region.rs` and `wallpaper_clock`, since WebView2 knows only its own language; the weather rounded; the desk's exchange and its time, in the clock's zone); `widgets.css`, still. The clock card turns on a timer to the next minute; freshness on a timer to the soonest stale; neither is animation. The page now loads fonts.css for the type roles; `feed.ts` keeps payloads. Review: the primary monitor is always among the four slots (`slotted`), or the widgets could be drawn nowhere; the defaults are spaced for a 480-pixel work area, where the cards keep their size; the brain sends the clock to the millisecond (a time cut to the second turned the card's minute up to a second late) and his answer as plain text (`widgets.plain`, the bubble's `plainText` rule for rule, before the lines are run together). Round 2: a fence is only a fence's own line, and code may be in several backticks (in the bubble too); an answer with nothing left as plain text leaves no exchange; the freshness timers never wait past what a timer can (`delayOf`). Round 3: code is a run of backticks closed by one of the same length, a fence three or more. Round 4: code keeps its own marks (`__init__`, `*.tmp`): the lines between fences are kept as written, and on other lines code spans are set aside before bold and italic are taken off, in the bubble and the brain alike. Round 5: a fence closes as CommonMark closes one (backticks alone, as many as opened it or more), so a block may show fences of its own; an opener after a list item's marker is seen, the marker kept; a code span loses one space of padding each side; the brain's port goes by JavaScript's white space. Round 6: a fence never closed is none (its line goes, what follows is text), so a misread fence line can't leave the rest of a reply with its marks; a link's words hold no "[" (the rule was quadratic on a long line of them, on the brain's event loop); whether a turn said something is left to record_exchange, by the bubble's white space. Round 7: ~~~ fences are fences (a ``` in one is code); an indented fence is a list item's and ends with the item; a link's address takes one level of brackets ("Mars_(planet)") and no more, so it is linear too. The desk's "current state" waits for the third commit.

*As built (PR 13, second commit: Settings › Layout).* `src/control/sections/Layout.tsx` is Lorraine's `control.ts:400-490` editor in Solid (docs/LIFTED.md), its arithmetic in `src/control/layoutEdit.ts`: a copy of the primary monitor's work area (its shape from Windows, `widget_layout_view`) with a chip for each card at its card's size, which the primary monitor's scene measures (`mount.tsx` and `measure.ts`: each card's drawn box less its own scale, with the monitor's in it, as a share of the work area; a ResizeObserver, never an animation frame) and tells the shell (`widget_sizes_seen`, with the screen it measured on; heard from the primary's page alone), which keeps each page's newest (`widget_layout.rs`) and passes on to Settings (`widget:sizes`) the one measured on the primary monitor now, when what Settings shows changes; a card not drawn yet has its usual size. Press a chip to choose it (Space or Enter too) and drag it (the pointer captured, the grab's offset kept, one pointer at a time), or move it with the arrow keys (Shift for five); the *Across* and *Down* sliders put the chosen card without a drag (and a screen reader's own keys work them), the size slider sizes it from 0.5 to 2.5 on top of the monitor's own scale; *Put back* returns it to its default and leaves the focus on its chip. A change shows at once and is saved 60 ms after the last (at once when a drag or a slider is let go of, or a card put back), one save at a time in the order made, each shown until its save is answered; a refusal is said in the window's banner and the chip goes back. A card not drawn yet is shown at its usual size as the scene would draw it: the view carries the primary monitor's page (its height in CSS pixels and its scale). Settings is told a changed view when the scene's report finds it, and asks for it itself as it opens and comes forward (so a monitor changed with the scene off shows when Settings is next looked at). Review, round 1: a change made while a save is out waits its 60 ms, and the slider's key steps do too; a second pointer can't take over a drag; a chip is chosen when pressed, not as the focus passes it (so every card's sliders can be reached by keyboard); Put back no longer drops the focus to the page; the copy clips rather than scrolls; the chosen chip's border is in the text's colour, which stands out in every theme, with a Windows contrast-theme fallback. Round 2: Put back's focus scrolls the chip into sight; a card waiting behind another card's save waits its moment again when changed; sizes measured on another primary monitor are never shown (they are shares of the monitor they were measured on); a card is its own width wherever it is put (`width: max-content`; the page's right edge squeezed it); the scene reports again when its screen changes with no card drawn, and its reports go one at a time, so the shell keeps them in order; the chips' edges and the copy's frame are in the mid text colour, a smaller chip lies over a bigger one, the focus ring is inside the chip, and the sliders' read-outs are left to the sliders' own values for a screen reader. Round 3: a press moves a card only once it has gone 4 pixels, so a press to choose one never nudges it; the page sends the screen it measured on with each report, and the shell keeps each page's newest and shows the one measured on the primary monitor now (a report from a page whose screen is a tick behind Windows', or from the old primary, is never shown on another), and Settings' own look counts as told; the copy is square-cornered and shows at least 8 pixels of every card (a card in its far corner was clipped away entirely); the stack goes by how much of each chip is on the copy; the sliders show *Across* and *Down*; the focus ring stands apart from the chosen chip's border, in a Windows contrast theme too. Round 4: a card moved or sized in Settings is kept wholly on the screen (`reach`: the corner no further than 100% less the card's size at its scale), which retires round 3's sliver (a chip drawn in from its corner broke the drag's grab, and two cards in one corner hid each other); a place saved by hand is still only held to 0 to 99%; the sliders' thumbs are in the text's colour (the accent fell under 3:1 on the light theme's panel). Round 5: a card's size is measured to the fraction of a pixel (its drawn box less its scale; offsetWidth is a whole pixel, snapped to its place); the room a card is kept on the screen by is the larger of its size and its usual one, his desk's usual being its tallest, so a card put against an edge stays on the screen as its words change; a place slider's end is never short of its value; the copy's frame lights while a chip in it has the focus (a chip put by hand nearly past an edge shows too little of itself for its ring). Round 6: a slider's bounds are set before its value, in one effect (Solid set each in its own, so one card's bounds could clamp another's value); the clock's and the weather's usual sizes are their widest usual words (a 12-hour "10:00 PM", a three-figure temperature), though words longer still can widen a card; the size slider stops at the largest size that fits the screen (a portrait screen's card could be sized past its width). Round 7: a card put past where it can be kept on this screen (from another monitor) is taken hold of again, once, as its drag's first move draws it in, so it follows the pointer at once (any other keeps where it was taken hold of for the whole drag, round 8); the sliders step in the place's own units (a tenth of a percent, a hundredth of the scale), so their ends can be reached (a range input holds its value to its step). Round 8: the place sliders' arrow keys move the card a percent (five with Shift), as the chips' do, and their words go to a tenth, so each press is said; a place saved by hand is read on the editor's grid. Rounds 9 to 12, and the live run: Put back's name says which card, its own words first ("Put back his desk"); the chips' names to a tenth; a chip's name keeps its start when the chip is narrower, and a chip hides one below it (an opaque fill); the rows' lines in --text-mid, AA in every mood (--text-lo was under 4.5:1 in all but one); the pointer is measured inside the copy's border, where the chips are placed (the live run found a drag ending a pixel short). Round 13: a test that the scene measures a card at the scale it is drawn at now, through the real measuring path; the words no longer say a clock or weather card can't outgrow its room. Rounds 14 and 15: the size slider works from the card's corner before it drew it in, from one of its steps to the next, so a card sized up and back down has its corner back (it was left drawn in, and saved there); after any other change, another card chosen, or the card's settings no longer having it where the slider put it, it works from where the card is. Saved by commands of their own, since `set_setting` can't add a widget's place: `place_widget` (the name one of the scene's, the corner from 0 to 99%, the scale from 0.5 to 2.5, all checked) and `unplace_widget`, Settings' alone; `set_setting` now refuses `widgetLayout`, whose places it could otherwise set to anything with the same keys. The section sits after Appearance (`layout` in `CONTROL_SECTIONS`) and says when the study scene is off; where the cards are put is kept either way.

*As built (PR 13, third commit: the desk_note tool).* The owner's calls (2026-12-01, the recommended answers, the owner having said to carry on): the tool is the owner's alone; he sees the note he left on the owner's turns; one line with its time; the plan's "current state" is left out (it was never said what it would be). `widgets.py` keeps a note per identity beside the last exchange (`_NOTES`, `leave_note`, `note_of`), held as the exchange is: in memory only, under `_DESK_LOCK`, told to every watcher (so `companion_api._desk_changed` sends it at once to every desk of the identity that wants his desk, from the tool's thread), gone with the conversation (`forget`, which `privacy.forget_conversation` calls), and never left by a turn under way when it was forgotten (`desk_since`, the resolved identity's generation once `ask_stuff` holds its thread's turn gate, in the turn's metadata; `leave_note` raises `Forgotten` when it has moved). The note is `note_line`: plain text (the exchange's `plain`), on one line, cut to `NOTE_MAX_CHARS` (80); an empty one takes it away. `DeskPayload` gains `note: DeskNote | None` (`text`, `at`), required as `last` is, so the generated check and its type agree (an older desk lets the new field be; a newer desk refuses an older brain's desk payload). `agent_tools.make_desk_note_tool(user_id)`, a closure as the schedule tools are, reads `desk_since` from the turn's config and never logs the note's words. `mister_fritz._per_user_tools(user_id)` is the one place tools only some people get are given (plans/15's "one helper"): `desk_note` when the resolved user is `ROOT_USER` (read at call time; no second hop), and what it decided is in the agent cache key, so the owner's turns on every surface (a linked desk, a linked web chat, scheduled turns) take cached agents of their own (one per channel and schedule manager, as the key has them); the note is added to the owner's per-turn prompt ("Your note on your desk (left …): …"), never to the cached one. On the scene, his desk's card ends with the note on three lines at most (its 80 characters and its label take about two), "Note, " and the time it was left by the clock's zone before it (`deskNoteText`), shown with or without an exchange; the card's usual tallest is now 210 CSS pixels (`USUAL_PX`, the layout tests' `TALL`, and a test that works it out from widgets.css). A desk saved low down at commit 2's size (below the new reach) keeps its place until it is moved again, so a note may run past the bottom until then. Review, round 1: a bad call's arguments (LangGraph writes them into its error) are kept out of the failure log (`_WORDS_TOOLS`); `desk_since` is read inside the turn gate, so a turn queued behind a forget may leave a note on the fresh conversation; the note's three lines (two cut the end off a long one); the tool tells the model what clears the note (a forgotten conversation, a restart), and the web chat's *New conversation* doesn't; the progress notice no longer says pinning when he takes a note away. Round 2: the tool is offered only by a brain that serves desks (`COMPANION_ENABLED` with its token, and, round 3, the admin panel's password, as the panel serves them; `main_telegram.py` and the Docker Compose bot, which serve none, are not told apart, and the README says so); a long word (an address, a path) breaks on the card rather than running past its edge, in the exchange's lines too (`overflow-wrap: anywhere`); the note's label is in the note's colour (`--text-lo` is under AA at 11 pixels); a tool call Ollama can't read no longer carries its arguments into the error every surface logs and audits (`ollama_recovery.without_the_call`); the tool's words say the web chat's *New conversation* leaves the note. Round 3: the retry after a runner crash goes without the call too (and an error after the first chunk, a model's thinking before its call), and the card's note is in the owner's time format, tested.

### 4.8 Control window — spread across PRs 2–4, 8

Sections (DivoraVoice's Settings page shape: `sigil + title + desc + panel of rows`, max-width 680): **Brain** (URL, token field with "Test connection", status line, `LOCAL · NO ACCOUNT` eyebrow, on-device shield); **Avatar** (VRM file picker via `tauri-plugin-dialog`, scale slider, "Look at cursor" toggle, "Arrange…" button); **Hotkeys** (four `HotkeyCapture` rows, lifted); **Appearance** (Theme segmented Dark/Light · Mood segmented · Accent segmented · Motion segmented Functional/Ambient/Rich · Parchment grain toggle); **Voice** (Ph2: input/output device `Select`s, PTT meter, TTS voice `Select` listing Kokoro presets with `bm_george` default, "Audition"); **Layout** (Ph3); **About** (version, MIT, GitHub, "Replay first run").

First-run wizard (DivoraVoice's shell, 3 steps): *Brain* (paste token, test) → *Avatar* (pick VRM or keep the placeholder) → *Hotkeys* (confirm/change) → "Summon Fritz".

---

## 5. CI

`.github/workflows/ci.yml` gains a job:

```yaml
  desktop:
    runs-on: windows-latest
    defaults: { run: { working-directory: desktop } }
    steps:
      # Every `uses:` MUST be pinned to a full commit SHA with an exact-version comment —
      # tests/test_workflows.py fails the suite on tag pins or `# v4`-style comments.
      # Copy the checkout pin from the existing jobs; resolve the others with
      # `gh api repos/<owner>/<repo>/git/ref/tags/<tag>` at PR time.
      - uses: actions/checkout@<sha>            # v7.0.1 (same pin as the core job)
      - uses: pnpm/action-setup@<sha>           # v4.x.y
        with: { version: 10 }
      - uses: actions/setup-node@<sha>          # v4.x.y
        with: { node-version: 20, cache: pnpm, cache-dependency-path: desktop/pnpm-lock.yaml }
      - uses: dtolnay/rust-toolchain@<sha>      # stable, pinned by commit
        with: { toolchain: "1.89" }
      - uses: Swatinem/rust-cache@<sha>         # v2.x.y
        with: { workspaces: desktop/src-tauri }
      - run: pnpm install --frozen-lockfile
      - run: pnpm test
      - run: pnpm build            # runs the three check scripts
      - run: cargo check --manifest-path src-tauri/Cargo.toml
      - run: cargo test --features custom-protocol --lib
        working-directory: desktop/src-tauri
      - run: python ../scripts/gen_protocol_ts.py --check
```

The Python jobs add `python scripts/gen_protocol_ts.py --check` after `ruff`. No overlay/WorkerW behaviour is tested in CI; the Spike 0 table is the manual checklist and lives in `desktop/docs/SPIKE0.md`.

*As built (PR 7).* The job is `desktop` in `ci.yml`, named "the desktop app (Windows)", where the sketch above departs:
- **pnpm's version is read, not restated**: `pnpm/action-setup` (v6.1.1) reads `desktop/package.json`'s `packageManager` (pnpm 12) and caches the store itself (`cache: true`); `setup-node` (v7.1.0) caches nothing.
- **Node 26**, and the app's `engines` now says what the locked vitest 5 runs on (`^22.12.0 || ^24.0.0 || >=26.0.0`, not `>=20.19`). `tests/test_workflows.py` holds the job's Node to every Node range in the lockfile.
- **Rust is the image's own rustup** installing `RUSTUP_TOOLCHAIN` "1.89", set job-wide: `dtolnay/rust-toolchain`'s only tag is the moving major `v1` (its toolchains are branches such as `1.89`), so no pin of it can carry the exact vMAJOR.MINOR comment `tests/test_workflows.py` requires. The test also holds "1.89" equal to `Cargo.toml`'s `rust-version`. `Swatinem/rust-cache` (v2.9.3) caches `desktop/src-tauri/target`.
- **`core.autocrlf` is set false before the checkout**: Windows images default to true, which would test CRLF copies of files committed, and tested, as LF.
- **Steps, all from `desktop/`:** `pnpm install --frozen-lockfile`, `pnpm test:run` (vitest once, not in watch mode), `pnpm build` (the gates, tsc and `dist/`, before the Rust that embeds it), `cargo check --locked`, and `cargo test --locked --features custom-protocol --lib --bins`. Every cargo run is `--locked`, and every one that compiles has the feature.
- **No `gen_protocol_ts.py --check` step, here or in the Python jobs**: `tests/test_gen_protocol_ts.py`, in the core job's pytest, already fails on any drift, and `pnpm build` type-checks the generated file.
- **On every push to `master`, every pull request and nightly**, like the core job, with a 45-minute timeout. Its steps were run locally first, with Rust 1.99; 1.89 is tried on the runner.

---

## 6. Phase gates (manual acceptance scripts)

**Phase 1.** (1) Brain: `python main_local.py` with `COMPANION_ENABLED=true`. (2) Body: first run → wizard → token → "Summon Fritz" → avatar appears bottom-right, breathing, eyes following the cursor. (3) Alt-Tab: Fritz is not listed. (4) A click on Fritz's window around his body, or anywhere on him with Settings › Fritz › *Clicks on him* off, lands behind him (*as built, PR 5*: his body is his while the switch is on). (5) `Ctrl+Alt+F` from Notepad, type "good evening", Enter: prompt vanishes, bubble streams, Notepad keeps focus (caret still blinking). (6) `Ctrl+Alt+A`, drag Fritz to another monitor, Esc: position persists across restart. (7) Borderless-fullscreen game: Fritz parks; Alt-Tab out: Fritz returns. (8) Sleep/resume and explorer restart (`taskkill /f /im explorer.exe && start explorer`): Fritz is still there. (9) Tray → Appearance → Midnight: bubble, prompt and control recolour live. (10) Spike 0's foreground logger run for the whole session shows zero hits.

**Phase 2.** § 4.6 acceptance, plus Mute hides the PTT path and the bubble shows the muted sigil.

**Phase 3.** Study scene on every monitor behind icons; widgets drag/resize from Layout and survive explorer restart, sleep, DPI change; `/schedule` from Discord lands in the desk widget and bubble.

**Phase 4.** "What's on my calendar tomorrow?" answers from Google at the desk; agenda widget refreshes without a turn; a non-owner Discord user asking the same gets a refusal and the audit log shows no Google tool call.

---

## 7. Decision defaults applied by this plan (flip here, not in code)

| Q (plan 14) | Default this plan builds | How to flip |
|---|---|---|
| Q1 GPU/VRAM | Assume 16 GB; keep `WHISPER_DEVICE=cpu`; TTS off the GPU | Owner states the card; if ≥ 24 GB, `COMPANION_TTS=xtts` becomes viable |
| Q2 TTS | **(c) local Kokoro in the body**, voice `bm_george`; `COMPANION_TTS=local` | `COMPANION_TTS=xtts` for brain-side XTTS; the protocol carries both |
| Q3 mood source | None in Phase 2; expressions follow `state` only. *As applied (PR 11):* inline `[mood:dry\|pleased\|alarmed\|weary]` tags, the owner's call on 2026-11-26 | PR 11 adds inline `[mood:…]` tags |
| Q4 mic | Rust `cpal` capture | WebView `getUserMedia` + Tauri 2.12 `on_permission_request` |
| Q5 cancel | Partial reply checkpointed with ` [interrupted]` | Drop the exchange in `executor` when interrupted |
| Q6 hotkeys | `Ctrl+Alt+F` prompt · `Ctrl+Alt+Space` PTT · `Ctrl+Alt+A` arrange · `Ctrl+Alt+H` park. *As applied (PR 8):* PTT is `Ctrl+Alt+V`, the owner's call on 2026-11-21, when another app on their PC turned out to hold `Ctrl+Alt+Space` | Settings → Hotkeys |
| Q7 thread | Own thread `…#desktop` | Pass `thread_id=identity` in `companion_api` |
| Q8 scheduler in `main_local` | No (Phase 1) | After PR 14 |
| Q9 default look | `ink` · brand · dark · motion 0.6 · grain on (control only; *as built, PR 12*: the study scene draws a faint grain of its own under the same switch) | Settings → Appearance |
| Q10 VRM per theme | Tint only | Add `vrm_path_by_mood` to settings |
| Q11 UI sounds | None | A `sounds/` set behind a toggle |
| Q12 framework | SolidJS + Tailwind (DivoraVoice's). *As applied:* Solid, without Tailwind: DivoraVoice uses no Tailwind utility class anywhere (its look is its own CSS, lifted), so the owner chose to leave it out (PR 3) | Vanilla TS port of the CSS only; or add Tailwind 3.4.19 with postcss and autoprefixer and `@tailwind` at the top of `control.css` |
| Q13 glyphs | None | Lift DivoraVoice's `src/data/glyphs.ts` (`detectShape`) + `src/components/SparkLayer.tsx` later |

---

## 8. Appendix — command cheat sheet

```powershell
# brain
python -m pip install -c requirements.txt -e ".[dev,voice]"
python main_local.py                                   # COMPANION_ENABLED=true in .env
pytest tests/ -v ; ruff check . ; python scripts/gen_protocol_ts.py --check
# body
cd desktop ; pnpm install ; pnpm dev                   # Vite on :1431
pnpm tauri dev                                         # dev build (loads localhost:1431)
pnpm build ; cargo check --manifest-path src-tauri/Cargo.toml ; cd src-tauri ; cargo test --features custom-protocol --lib
pnpm tauri build                                       # NSIS per-user installer
node scripts/sync-divora-tokens.mjs --write            # refresh tokens.css from the pinned DivoraVoice sha
# protocol by hand
websocat ws://127.0.0.1:8001/companion
```

Lifted-file inventory with sources: `desktop/docs/LIFTED.md` is created by PR 2 and lists every file copied from LorraineAtelier or DivoraVoiceMod with the source path and commit, so a later sync is a diff rather than an archaeology.
