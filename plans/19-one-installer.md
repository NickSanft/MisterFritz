# 19. One installer for both sides, and a setup that asks for the keys

[← back to index](README.md) · [plan 14 — the build plan](14-desktop-companion-build.md) · [plan 17 — Phase 5](17-desktop-phase-5.md) · [plan 18 — his body](18-fritz-model.md) · [decisions](DECISIONS.md)

_Written 15 December 2026, from the tree at `9912be0` and the sources at the end. The owner asked for an installer on GitHub that runs both sides of Mister Fritz, and a setup process for the configuration and the Discord and Guild Wars 2 keys. Its slices are I1–I8 (I for installer). Plan 14's build conventions hold (build plan § 0): tests and mutants in scratch, one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol. I1–I8 were built on 15 and 16 December 2026._

---

## Goal

Someone with a Windows PC downloads one file from the repository's Releases page and runs it. Fritz opens, asks what he needs in a few steps, and is then on their desktop and on their Discord server. They never see Python, a terminal, a `.env` or a token to copy between the two sides.

**The two sides** are the brain (Python: the Discord bot, the agent, memory, schedules, Guild Wars 2) and the desk (the Tauri app). One thing stays outside: **Ollama**, which is its own program with its own updates, and the models it downloads (about 15 GB).

## What was verified (15 December 2026)

**The desk's installer.**
- It builds already (plan 17, PR 19): NSIS, per user, no administrator, version 0.5.0, unsigned. It carries the desk alone.
- Nothing publishes it. The repository is public, with no release and no licence. `release.yml` runs on tags `v*`, and builds the Docker image and a canary deploy: no desktop build.
- The old version's uninstaller runs at each upgrade, and removes what that version installed. *Delete the application data*, unticked by default, removes `%APPDATA%\com.divora.fritz` and `%LOCALAPPDATA%\com.divora.fritz`.

**The brain, as something to ship.**
- Its core needs 175 packages: 18,186 files, 428 MB, no torch. Packed with LZMA they come to 79 MB, and Python adds about 20 more. The longest path inside is 100 characters, so nothing nears Windows' 260.
- No core package declares the GPL or LGPL. Hearing is different: `faster-whisper` needs `av`, whose Windows wheel carries FFmpeg with x264 and x265, which are GPL. `faster-whisper`, `av` and `ctranslate2` add 129 MB, and the Whisper model more.
- **Eight of the 175 aren't pinned by `requirements.txt`**: `aiofiles`, `brotli`, `h2`, `hpack`, `httptools`, `hyperframe`, `socksio` and `watchfiles`, which arrive through other packages' extras. `nh3` is a range. No package has a hash there.
- Python 3.12 from python.org stopped shipping Windows builds at 3.12.10 (April 2025). `python-build-standalone` has 3.12.16 for Windows x64: 22 MB, with a SHA-256 for each file.

**The brain, as something to run from anywhere.**
- Nearly everything it writes is relative to the folder it is started in: `fritz.db`, `chroma_store`, `input`, `output`, `workspaces`, `temp_images`, `temp_audio`, `audit.log`, `.chat_cookie_secret`. Started in a data folder, it keeps them all there.
- What it reads is found beside its own code: templates, `skills`, `gw2_data`.
- **The `.env` is the exception.** `load_dotenv()` looks beside `fritz_utils.py` and then in every folder above it, so an installed brain would look in the program folder, and take a stray `.env` from the person's home folder. A variable already in the environment wins over the file.
- **The desk's link waits for Discord.** Under `main_discord.py` the panel, and `/companion` with it, starts in `on_ready`. With no network at sign-in, Discord's login fails and the process ends: no brain for the desk either, though everything else is local.
- `main_local.py` runs with no Discord at all, but its schedules don't fire. (*Since 2026-12-22 they do: plan 22.*)
- A hidden child process on Windows gets no Ctrl+C, so there is no clean way to stop either entry point from another program today.
- The one-brain lock is on the memory store. Two brains with two stores and one Discord token don't see each other, and both would answer.

**Setting it up.**
- `scripts/setup.py` already does much of this in a terminal, with the standard library alone: it finds Ollama, makes the four models, checks the Discord token, asks for the owner's id, writes `.env`.
- The desk's first run has four steps (connect his brain, look, keys, summon). The first asks for `COMPANION_TOKEN`, pasted from the brain's `.env`.
- The Guild Wars 2 key already has its form (G8): the desk sends it to the brain, which checks it with ArenaNet and seals it with Windows' own protection (DPAPI). It needs `GW2_ENABLED` and a brain that is running.
- Discord answers `GET /applications/@me` for a bot's own token with the application's name, its owner, and flags that say whether *Message Content Intent* is on. So one pasted token gives the bot's name, the owner's id (no Developer Mode, no copying a number), and the setting people most often miss.
- Ollama's API makes a model from JSON (`POST /api/create` with `from` and `parameters`) and streams a download's progress (`POST /api/pull`). Neither the `ollama` command nor a modelfile is needed.
- Ollama's own installer needs no administrator. Download sizes: `gpt-oss:20b` 14 GB, `llama3.2` 2.0 GB, `llava` 4.7 GB, `mxbai-embed-large` 670 MB.

**One wrong line found on the way:** the README says twice that the repository ships `ffmpeg.exe` and `ffprobe.exe`. It doesn't. I1 corrects it.

## Design

### What is in the installer

One `Mister Fritz_<version>_x64-setup.exe`, still per user and without an administrator:

```
%LOCALAPPDATA%\Mister Fritz\          the program: replaced by each version
  mister-fritz-desktop.exe            the desk, as now
  brain\python\                       Python 3.12.16, with the 176 packages
  brain\app\                          the brain's own modules, templates, skills, gw2_data
  brain\nltk_data\                    what Word and Excel files are read with
  brain\LICENSES.txt                  every package's licence, gathered by the build
```

- **Bundled, not fetched** (question 1). What is installed is then exactly what the build tested, and installing needs no network.
- **Built by a script, `scripts/build_brain_pack.py`.** It copies from a list: the modules `pyproject.toml` names, and the folders above. It never copies the tree, so no `.env`, database or log can get in, and a test holds that.
- **Pinned by hash.** `desktop/brain/lock.txt` lists every package with its version and SHA-256, for Windows and Python 3.12. The build installs with `--require-hashes --no-deps`. A test holds it to `requirements.txt` where that has a pin, and it pins the eight that float today. `requirements.txt` stays as decision 9 has it.
- **Licences are checked by the build:** a package that mentions the GPL or LGPL, in what it declares or in its licence files, or declares nothing at all, fails it until someone looks. What the look found is in the script, and goes into `LICENSES.txt`.
- Python's compiled files are in it, so no start of his writes one: the program folder stays as installed and uninstalls cleanly.

### Where he keeps things

```
%LOCALAPPDATA%\com.divora.fritz\brain\   his data: kept by upgrades
  .env            settings, the README's own names; no secret in it
  fritz.db, chroma_store\, workspaces\, input\, output\, …
  secrets.bin     the Discord token and the passwords, sealed
  backups\        fritz.db as it was before each new version, the last three
  logs\           what the brain prints, kept to a size
```

- A new setting, `FRITZ_HOME`, names this folder. With it set, the brain reads `.env` from there and nowhere else. Unset, nothing changes for a brain run from the repository or in Docker.
- **Secrets are sealed with DPAPI**, by the desk, and handed to the brain in its environment as it starts. They are in no file as text and on no command line. Another program running as the same person could still unseal them: DPAPI protects a copied or backed-up file, and the README says so.

### The desk runs the brain

A new module, `brain_host.rs`:

- **Starts it** hidden, in the data folder, with a clean environment: `main_discord.py` with a Discord token, `main_local.py` without one.
- **Pairs itself.** It makes `COMPANION_TOKEN` and the panel's password at random, and picks free ports. Nothing is pasted. *Open his panel* in Settings opens the admin panel and copies its password.
- **Stops it cleanly.** The brain watches its standard input: closed means stop, as Ctrl+C does. After ten seconds a Windows job object ends it. The same two cover a desk that crashes: the pipe closes by itself, and the job ends with the desk.
- **Restarts it** when it dies, waiting longer each time, and gives up after five failures in ten minutes. Settings then shows why, with the log's last lines.
- **Quit stops both** (question 2). Hidden is not quit: he stays on Discord while his window is away. *Start with Windows* starts both.
- **A brain elsewhere stays possible.** Settings › Brain gains *Where his brain runs*: *on this PC, run by Fritz*, or *one I run myself* (today's address and token). A desk that already has a token stays on the second, so **the owner's own setup doesn't change** until they choose.
- **Two brains.** Where a brain already answers on port 8001, setup offers to connect to it before starting another.

**The brain's own change:** the panel and `/companion` start before Discord's login, and a login that fails for want of a network is tried again instead of ending the process. A token Discord refuses still stops it, and says so. This helps every way of running it.

### The setup

The first run grows from four steps to eight. It can be left and taken up again, and Settings shows the same rows afterwards.

1. **Where his brain runs.** *On this PC* (the default), or *one I run myself*, which is today's first step and skips to 6.
2. **Ollama and his models.** Finds Ollama, or opens its download page and waits for it. Reads the graphics card's memory, and proposes models with their sizes. The download starts on a click, shows its progress, and can be stopped and resumed.
   - 16 GB or more: `gpt-oss` for everything, the README's measured advice (24 GB or more adds `llama3.2` as the fast one).
   - Less: `llama3.2` for everything, saying plainly that he will be less able.
   - `llava` is a tick: *let him look at pictures*, 4.7 GB.
3. **Discord.** Optional: *Skip* gives a Fritz on the desktop alone, whose recurring schedules don't run.
   - The steps in Discord's developer page, with a button that opens it.
   - One field for the token. *Check* asks Discord, then shows the bot's name and *You are \<owner\>?*, which sets `ROOT_USER` and links the desk to the same person, so his memory is one.
   - *Message Content Intent* off: it says where to turn it on, and checks again. (Until 2026-12-23: he no longer needs it, plan 23's R12.)
   - A button opens the invitation to add him to a server.
4. **His settings.** Few, with working defaults: the time zone (Windows' own), where the weather is for (none until given: the code's own default is the owner's town, so setup always writes this one), units, and whether they play Guild Wars 2.
5. **Guild Wars 2**, only if they said so. The brain starts here, and the key goes through the form that exists. ArenaNet's page for making a key is a button, with the permissions to tick listed.
6. **His look.** As now.
7. **His keys.** As now.
8. **Summon him.** As now, with *Start with Windows* and *Fetch his voice*, both unticked.

**Afterwards, Settings › Brain** has the same settings to change, *Restart his brain*, *Open his settings file* (for the rest of the README's table), *Open his documents folder* and his log.

**Where the checks run.** `setup_steps.py`, standard library only, holds what `scripts/setup.py` does today, as steps that take JSON on standard input and report progress as JSON lines. The desk runs it with the bundled Python, and the terminal wizard calls the same functions. A token goes in on standard input, never as an argument, and never comes back out in a message or a log.

### Publishing it

A new workflow, `installer.yml`, on tags `desktop-v*` (`release.yml`'s `v*` doesn't match those) and by hand:

1. **Build**, on GitHub's Windows machine, with read-only permission: the brain pack from its lock, then the installer.
2. **Try it** there: install silently, boot the installed brain with `--preflight`, check the `.env` search finds nothing, uninstall, and check nothing is left in the program folder.
3. **Draft a release**, in a job of its own that alone may write: the installer, `SHA256SUMS.txt`, and GitHub's attestation that this workflow built it from this commit. **It stays a draft until the owner presses Publish.**

Run by hand it stops after step 2 and keeps the installer as a build artifact, so it can be tried with nothing published.

**Updates:** About says which version is installed, with a link to the releases page. No automatic updates: Tauri's updater needs a signing key kept safe for good, and would run code unasked. _(Since I8 he updates himself, on a click: below.)_

**What a downloader sees.** The installer is unsigned, so SmartScreen says *Windows protected your PC*, and they choose *More info*, then *Run anyway*. Where Smart App Control is on, it is blocked outright. The README and the release say so, with how to check the file against its hash.

## Slices

Each is one commit or two, with the owner's review.

- **I1. The brain runs from anywhere (M).** `FRITZ_HOME` and the one place `.env` is read from. The panel before Discord, and a login tried again. Stopping when standard input closes, only when asked to watch it. The README's ffmpeg lines.
  - *As built:* `FRITZ_HOME` moves the whole process into the folder, so his relative paths and chromadb's own `.env` follow it, and `gw2_store.py` and `merge_identity.py` with them. A folder that isn't there is refused, so I3 makes it. `FRITZ_STOP_WITH_STDIN` (`lifeline.py`) is the stop; I3 must start `python.exe` with `CREATE_NO_WINDOW`, as under `pythonw.exe` the brain then can't start a program of its own. He ends with status 3 for a token Discord refuses and 4 for *Message Content Intent* being off: settings to change, which I3 must not restart him for.
- **I2. The brain pack (M).** The lock and its test, the build script, the licence check, `setup_steps.py` split out of `scripts/setup.py`. Two commits, the steps first. *Building it downloads Python and the packages, about 150 MB: the owner's say first.*
  - *The steps, as built:* `python setup_steps.py ollama|models|discord`, one JSON object in on standard input, JSON lines out, the last `done` or `failed`. The wizard asks its questions and calls the same three; writing `.env` stays in it, as the desk hands settings over in its own way. A model counts as ready only with a context set on it: one pulled by hand has Ollama's default, which can be too small to hold him, and the old wizard took it as done. A model the person made under the same name is kept, with only the context added. A stopped download goes on later, but Ollama clears what is half done when it restarts (from 0.30, only if it is more than an hour old), so step 2 mustn't promise more. Discord's answer gives the bot's owner, so the wizard no longer needs their number, and says whether *Message Content Intent* is on.
  - *The pack, as built:* `python scripts/build_brain_pack.py OUT` makes it in under a minute once the parts are fetched, then has the pack's own Python run `--preflight` with nothing of the PC in its environment. It is 31,700 files and 674 MB, or 127 MB with LZMA. What is his in it comes from the last commit. Some things weren't as this plan had them:
    - **176 packages.** Reading an `.xlsx` needs `networkx`, which core didn't declare, so no core install read one. `--preflight` now reads a file of each kind.
    - **Visual C++'s files.** `chromadb` and `onnxruntime` need `msvcp140.dll`, which Windows doesn't come with. The build reads what every native file asks for, and puts Microsoft's own beside `python.exe` from the Visual Studio build tools, where the desk's compiler is already.
    - **The person's own Python packages** came before the pack's. `python312._pth` without `import site` keeps them out.
    - **Part of `pywin32` is under the LGPL** (`adodbapi`), in a package that declares the Python licence. It is left out, with the rest of pywin32 he doesn't use.
    - **`lxml` has GNU libiconv in it**, under the LGPL, and Word and Excel files need `lxml`. `LICENSES.txt` says so, with the licence and where the sources are. The owner's to know before I6 (question 3).
    - **`punkt_tab` isn't in it**, one of the two corpora the Docker image bakes: NLTK says nobody knows its licence, and not to assume it may be passed on. The pack has a list of abbreviations of its own in its place. `unstructured` only counts sentences with it, and judged all but 6 of the 2,299 paragraphs in these plans as before.
    - **Compiled files are in the pack**, for 170 MB of it. The plan had them kept in his data folder, but the processes he reads files in aren't told of that, and wrote 1,900 of them into the program's folder.
- **I3. The desk runs the brain (L).** `brain_host.rs`, the job object, pairing, ports, the log, backups, *Where his brain runs*.
  - *For the pack:* start `brain\python\python.exe` on `brain\app\main_discord.py` with `-X utf8`, `NLTK_DATA` and `AUTO_DOWNLOAD_NLTK=false`, and an environment made for him, as a few `PYTHON*` settings still reach Python. He answers 2.7 s after his start here, the first time as every time.
  - *To settle there:* with a proxy set in Windows, the brain's own Ollama client (httpx) sends even `127.0.0.1` to it, so an office PC would pass setup and then get no answer from him. The setup steps go to this PC directly. *Settled:* he now names this PC in `NO_PROXY` himself, however he is run.
  - *As built:* off until chosen (`brain.hosted`), and offered only when there is a pack beside the exe, so nothing shows before I6. A real pack answers 2.6 s after its start under the desk, and stops in half a second.
    - It runs `main_local.py` alone for now. `main_discord.py` comes with I4, where a Discord token has somewhere to be kept; that it isn't started again on statuses 3 and 4 is in already.
    - A brain that never answers is ended after two minutes, not three: five of those then fit in the ten minutes, so he gives up on that too.
    - The token and the panel's password are made at each run of Fritz and kept nowhere. `secrets.bin` is then I4's, for the Discord token.
    - **Left to the later slices:** *Open his panel* (I5's rows), the offer to connect to a brain already on port 8001 (I4's first step), and the installer waiting for him at an upgrade (I6).
- **I4. Setup: Ollama, models and Discord (L).** Steps 1 to 3, and the sealed secrets. *Checked live with a Discord token the owner pastes; Claude never enters one.*
  - *The desk's side, as built* (the pages come after it): `setup.rs` runs `setup_steps.py` with the pack's Python, `secrets.rs` seals the token, `env_file.rs` changes one line of his `.env` and leaves the rest.
    - **Keeping a token needs *Message Content Intent* on**, as he can't connect without it. (Until 2026-12-23, as above.)
    - **What he learned at the desk before Discord comes along.** Linking the desk to the owner's account would have left it behind, so his next start runs `merge_identity.py` first, which copies his database and memories before it moves anything. Forgetting the token leaves the link, so nothing has to move back.
    - **His models' names are written once they are there**, so a download that is stopped leaves him what he had.
    - **An `OLLAMA_HOST` of `0.0.0.0`**, which many set so that other PCs can reach Ollama, can't be called by Windows: he is given `127.0.0.1` with the same port.
  - *The pages, as built:* the first run has six steps when Fritz runs his brain, and its old four when the owner does. Without the first page's answer it is Fritz's to run, unless the desk has a token already or a brain answers on port 8001.
    - **A download goes on whichever step shows,** as the window keeps what is said of it. The last step says whether his models are there, still coming, or not asked for.
    - **The pasted token stays in its field until it is kept,** as the shell asks Discord only about the one it is given, or the one he has. A typed Discord ID is asked about once more before it is kept, as what he knows of the desk moves to whoever it is.
    - **What is kept is what the page showed:** only the answer about the token asked about last counts, so a late one about another can't put the wrong bot, or the wrong owner, in its place. An invitation is only ever for the bot he has.
- **I5. Setup: his settings and Guild Wars 2 (M).** Steps 4 and 5, the rows in Settings › Brain, the whole run in order.
  - *As built:* the first run has seven steps when Fritz runs his brain, and an eighth, for the key, when the owner says they play Guild Wars 2.
    - **Each choice is kept as it is made, and he starts again with it.** He reads his `.env` only as he starts. Choices made while he is stopping are read together, as one start.
    - **The town is asked for, never guessed.** *Find* asks Open-Meteo, whom he has the weather from, so nobody new hears of it. Where it is goes into his `.env` to two decimals, about a kilometre, with the town's name in `WEATHER_PLACE`, for the pages alone.
    - **With no town he shows no weather.** The terminal's default, the owner's own town, is no default for anyone else: his `.env` is made with both coordinates empty. The units are Windows' own until chosen.
    - **His models and his bot open by a button in Settings**, as each looks around when it shows: for Ollama, or with Discord.
    - **His panel's password is copied when it is opened**, marked to stay out of Windows' clipboard history and its cloud. It is new at each start and in no file.
    - **A setup left halfway is taken up again** at the step it was left at, kept as `firstRun.at` in `settings.json`. Skipped, summoned from, or at its last step with nothing left to do, it is forgotten; a replay keeps nothing. (Since plan 22's R22, *Skip setup* is *Finish later*, which keeps the step and offers it at the top of Settings; *Skip the rest* there is what forgets it.)
    - **With no town, a desk is told that it is fed no weather**, so a card of the last one goes. That is the brain's side (`widgets.fed_to`), and true of any brain.
    - **No real town was looked up**: the lookup is tested against answers written from Open-Meteo's documentation.
- **I6. Publishing (M).** `installer.yml`, the README's *Install* section put first, the licence files, About's link. Then a hand run, the owner installs that build, and the first tag. **Both the run and the tag need the owner's say.**
  - *As built*, version 0.6.0 (since tagged `desktop-v0.6.0`):
    - **The installer is 128 MB**, from the brain pack's 31,667 files and 674 MB. Compressing it takes about four minutes here, and installing one like it took over two.
    - **The pack's longest path is 150 characters, not the 100 measured above**, with Python's compiled files counted. Installed, that fits Windows' 259 for an account name of any length Windows allows, and the pack's build stops at one over 190. NSIS opens no longer path either, so the pack must be built in a short folder.
    - **An upgrade waits for his brain, and takes it out whole or not at all.** The installer closes Fritz, then asks Windows two things: whether `python.exe` opens for writing, which it doesn't while it runs, and whether his folder can take another name, which it can't while a file in it is open. After ten seconds of no it asks the person, and cancelled, or silent, it stops with nothing changed. Only the pack's own parts are deleted, never the folder whole, so a file of the person's beside them stays.
    - **The desk's licences are gathered as the installer is built**, 270 packages, and one under a licence nobody has looked at stops it. CI does the same on every push. Four projects leave the text out of what they publish, so theirs are in the repository.
    - **The terms are the short notice** (`LICENSE.txt`, question 3's default). It leaves room for what the LGPL asks for libiconv, in `lxml`.
    - **Nothing in the release's build comes from a cache**, where anything that ran on this branch could have put it. The job that drafts has no checkout, so it runs nothing of the repository's.
    - **What the workflow can't show:** GitHub's machine has Visual C++ and no SmartScreen, so the first real PC without them is the owner's to find. The exe is read for what it asks of Visual C++ instead.
- **I7. Extras (M), if wanted.** *Let him hear you*: `faster-whisper` and its model, fetched on a click and checked by hash, so the GPL parts are never in the installer. *Bring over what he knows*: copy a repository brain's database, memory and settings into the installed one.
  - *As built*, the first of the two, *Let him hear you*:
    - **Three packages and a model, 535 MB**, from PyPI and Hugging Face. The pack has everything else they need already, and a test holds the two together. They go into `hearing\` in his folder, never into the program's, so an update leaves them.
    - **He is told of the folder only once it is whole** (`FRITZ_HEARING`), and looks there after his own packages. After an update that comes with other versions he does without until they are fetched, about 49 MB, and the model stays.
    - **A failed fetch goes on from the last whole file.** Within a file it starts again: the model is one of 484 MB.
    - **Discord's voice messages need no ffmpeg.** `faster-whisper` carries a decoder of its own (PyAV), which reads them where there is no ffmpeg. That holds for a brain run from the repository too.
    - **Not shown by the trial on GitHub's machine:** the fetch, which would be 535 MB each time. The three packages were put together by the desk's own code and loaded in the pack's Python here, where they wanted no file the pack or Windows doesn't have.
  - *As built*, the second, *Bring over what he knows*:
    - **It replaces what the installed brain has, and never merges.** Two brains each have their own memory of the same person, their own document index and their own schedules, and no rule puts those together well. What was there is set aside whole in `backups\before-bringing-1`.
    - **The owner chooses the folder in Windows' own window**, and sees what is there before anything is copied. The page never names a folder to the shell.
    - **The brain's Python copies** (`bring_over.py`), holding the other brain's lock meanwhile, so it can't run or be started. Each database is copied with its logs and looked through, so a brain that was killed loses nothing, and a damaged one is refused.
    - **Settings come by name, from a list.** A test has every setting the code reads either on it or said to be left, so a new one has to be decided on.
    - **The token never passes through the step**: the shell reads it there and seals it.
    - **It takes its place as he starts,** by renames, each of which says what is left to do. He can be cut short at any of them, and a test does so at each. Until it has, Settings changes nothing of his, and what a button there made meanwhile is set aside too, over nothing.
- **I8. He updates himself (M).** Asked for after 0.6.0 was published.
  - *As built*, version 0.7.0:
    - **Once a day, and on *Look now*, he reads `update.json` from the latest release**, which the workflow writes: the version, and its installer's size and SHA-256. The address and the file's name are made from the version, so it can name nothing but a release of this repository's. Only a higher version counts.
    - **One click does the rest.** He fetches the installer and checks it, waits until he isn't listening, thinking or speaking at this desk (five minutes at most; an answer on Discord is cut short, as by quitting), starts it held, quits as from the tray, and lets it go on as the last thing he does. Started first, because Smart App Control or a scanner may refuse it, and then he stays and says why.
    - *Since plan 22's R31* fetching and putting in are two steps: he fetches it while he carries on, and it goes in on *Restart now* or as he is quit from his menu (without `/R`, so he stays closed). `update.json` says what is new too.
    - **The installer is Tauri's own, with Tauri's own switches for an update** (`/P /UPDATE /R`), so the old uninstaller doesn't run and the shortcuts stay. Not its updater plugin: that needs a signing key and more libraries, and this needs neither.
    - **No signature, so GitHub is what is trusted**, as for a first download. Whoever could publish a release here could update every copy whose owner presses *Update*. A key kept off GitHub would close that: worth having before many other people use him.
    - **0.6.0 can't**, and reading the release page is all it does. Its people install 0.7.0 by hand, once.
    - **What can't be shown before there is a 0.7.1:** the whole of it, from a published release to him back on the screen. GitHub's trial runs the installer as he does, over him running.

**Order:** I1 to I6 as listed. Plan 18's M2b waits or goes first, as the owner prefers (question 6).

**Tests** follow each side's habit: pytest for `FRITZ_HOME`, the login, the stop and the steps (a fake Discord and a fake Ollama on loopback); Rust for the restart table, the environment handed over, sealing and reading back, and a real small child started, stopped and killed; vitest for the steps and rows; `tests/test_workflows.py` for the new workflow's permissions, pins and tag.

## What this plan doesn't do

- **No macOS or Linux installer.** The desk is Windows only. The brain still runs there from the repository or Docker.
- **No Ollama inside.** Setup opens its page and waits. Its installer changes too often to pin, and Fritz never runs one it can't check.
- **No `/voice`, `/gen` or OCR** in an installed brain: each needs torch, several GB. His desktop voice is separate and works.
- **No Google or Telegram steps.** Both still work through his settings file or `scripts/setup.py --google`, from the repository.
- **No change to any security setting**, on the owner's PC or anyone's.

## Risks, ranked

1. **Unsigned, and now from the internet.** A browser marks the file as downloaded, so SmartScreen warns every time, and Defender may object to a new program that starts a Python. The README says what to expect; question 4 is the way out.
2. **An upgrade while he is running.** The installer ends the desk, and the job object must end the brain before its files are replaced. A hook waits for it, and I6 tries an upgrade over a running copy.
3. **Two brains on one Discord token**, the owner's case above all. The check on port 8001, and *one I run myself* kept for a desk that has a token.
4. **A package that won't run from the pack.** 32,000 files, several native. `--preflight` on the pack at the end of its build, and on the installed copy in I6, is the test. Neither can show a DLL that the PC building it has and another lacks: the build looks for those by itself, against a list of Windows' own.
5. **His memories deleted by one tick.** *Delete the application data* now means `fritz.db` too. The README and the release notes say it, and it stays unticked.
6. **A small graphics card.** `llama3.2` can talk but uses tools poorly. Setup says so before the download, not after. M9's spike may find a better small model.
7. **Python 3.12 ends in October 2028**, and gets no fixes after. `python-build-standalone` carries each 3.12 release until then; the version is one line in the lock.

## Open questions for the owner

Each has a recommended default, and the plan is written to the defaults.

1. **Is the brain inside the installer, or fetched at first start?** **Default: inside.** The download is larger at every version, but nothing can be missing or changed. The alternative is a small installer that fetches it once.
2. **Does quitting Fritz stop the brain?** **Default: yes**, one program, one Quit. The alternative is a Windows service, always on Discord, which needs an administrator and runs where nobody sees it.
3. **What may people do with it?** The repository has no licence, so a public download says nothing of anyone's rights. **Default: a short notice in the installer**: free to install and use, all other rights reserved, his body included, with the third parties' own licences beside it. The alternative is an open-source licence for the code (MIT, say) with his body still reserved. That is the owner's to choose, and I6 waits for it.
4. **Sign it?** **Default: not yet**, as plan 17 chose. About $10 a month for Microsoft's service, which shows the owner's legal name. SignPath Foundation signs open-source projects for nothing, but takes none with a proprietary part, so his reserved body would rule that out.
5. **Who publishes?** **Default: the workflow drafts, the owner presses Publish.**
6. **This, or his body, first?** **Default: I1 to I6, then back to M2b**, as this is the newer request.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 53)

- **54.** One installer carries both sides: the desk, and the brain with its own pinned Python. Ollama and its models stay outside, fetched by the person or on their click.
- **55.** The desk runs the installed brain as its child: started with it, stopped by closing its input, ended by a job object, paired without a token to paste. A brain run elsewhere stays supported, and an existing desk keeps it.
- **56.** An installed brain keeps its data in `%LOCALAPPDATA%\com.divora.fritz\brain` (`FRITZ_HOME`), reads `.env` only there, and keeps no secret in it: they are sealed with DPAPI and handed over in the environment.
- **57.** Installers are built only by GitHub's workflow, from a hash-checked lock, and published as a draft that the owner releases.
- **58.** An installed copy looks once a day for a newer release of this repository's, and puts it in only when the person presses *Update*: never unasked, and unsigned for now, so GitHub is what is trusted.

## Sources (checked 15 December 2026)

- **Python:** the embeddable package (docs.python.org/3.12/using/windows.html); Windows downloads (python.org/downloads/windows); `python-build-standalone`'s releases (github.com/astral-sh/python-build-standalone/releases) and its notes on running and licences (gregoryszorc.com/docs/python-build-standalone/main/running.html).
- **Ollama:** Windows (docs.ollama.com/windows); create and pull (docs.ollama.com/api/create, /api/pull); the four models' pages (ollama.com/library).
- **Discord:** the application object, its flags and `GET /applications/@me` (docs.discord.com/developers/resources/application); the invitation link (docs.discord.com/developers/topics/oauth2).
- **Tauri:** resources (v2.tauri.app/develop/resources); the Windows installer and its hooks (v2.tauri.app/distribute/windows-installer); GitHub builds (v2.tauri.app/distribute/pipelines/github).
- **GitHub:** releases, 2 GiB a file (docs.github.com/en/repositories/releasing-projects-on-github/about-releases); artifact attestations (docs.github.com/en/actions, *Use artifact attestations*).
- **Signing:** SignPath Foundation's terms (signpath.org/terms).
- **Measured here:** the core's packages, files, size, licences and longest path, from their installed metadata; what `av` carries, from its folder.
