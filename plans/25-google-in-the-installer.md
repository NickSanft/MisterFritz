# 25. Google in the installer

[← back to index](README.md) · [plan 14 — the desktop companion](14-desktop-companion.md) · [plan 19 — one installer](19-one-installer.md) · [decisions](DECISIONS.md)

_Written 21 December 2026, from the tree at `5902422`. The owner asked whether Google's setup is part of the installer. It isn't: plan 19 left it out on purpose ("No Google or Telegram steps"). They asked for a plan once plan 22's U1 was done, and it is. The slices are W0–W5, numbered in the order they run (W for workspace-mcp: plan 15 already used G1–G8). Plan 14's build conventions hold (build plan § 0): tests and mutants in scratch, one commit at a time, and the owner's review before each push. Line numbers drift: find the symbol._

_The research turned up one thing that changes the setup: Google's **Personal mode** for OAuth apps ([below](#personal-mode)). It does away with the unverified-app warning and the seven-day sign-in, and makes the project and the client in one step. Whether it allows Gmail's and Drive's restricted scopes isn't written anywhere, so W0 is a quarter of an hour of the owner's, finding out._

_Built 21 December 2026, W0 to W5. Personal mode allowed all three on a Workspace account; a personal Gmail one is still untried._

---

## Goal

Someone installs Fritz with the installer, without the repository, Python or a console. They open Settings › Google, follow its steps, sign in, and ask him "what's on today?". Nothing is hand-edited.

## What there is now (read from `5902422`)

- **The brain's Google** (plan 14, PR 15–17, `google_mcp.py`) runs workspace-mcp 2.8.0 over stdio for each call, read-only, for the owner alone, with its guards: no call after the web, nothing sent out after a read, the owner's address taken out.
  - Six settings: `GOOGLE_MCP_ENABLED`, `GOOGLE_MCP_COMMAND` (default `uvx`), `GOOGLE_USER_EMAIL`, `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET` and `GOOGLE_MCP_CREDENTIALS_DIR`. The token folder defaults to `%APPDATA%\com.divora.fritz\google`, whatever `FRITZ_HOME` is.
  - All six are read once, as the brain starts (`fritz_utils`). With Google on, he lists its tools then, signed in or not, and checks the token file at each call. So a sign-in needs no restart, but a changed setting does.
- **Signing in** is `python scripts/setup.py --google` alone: the Cloud steps as text, two confirmations and three questions, `.env` written, then `google_mcp.sign_in`.
  - `sign_in` starts a workspace-mcp of its own with `start_google_auth`, which opens Google's page in a browser. Google answers on `localhost:8765`, or the first free of the four after it.
  - The sign-in waits five minutes for the token file. It refuses to start without an address, a client ID and a secret.
- **An installed brain** (plan 19) has none of it. The pack carries the brain's packages, not workspace-mcp, and a fresh PC has no `uvx`. So `GOOGLE_MCP_COMMAND`'s default fails. With Google on, `load()` logs it, and he runs without Google.
  - His settings are in `.env` in `%LOCALAPPDATA%\com.divora.fritz\brain`, and his one sealed secret is the Discord token (`secrets.bin`).
  - The pack's Python has a `python312._pth`: its whole `sys.path`, the pack's packages and his own code among it. `-I` and `-S` don't take those entries out.
- **Bring him over** (I7) copies the `GOOGLE_*` settings into the installed `.env`, the client secret among them, as text, as it does `CHAT_PASSWORD` and `GW2_KEY_SECRET`. It also copies the token folder's path. So the owner's own installed brain works, through their own venv. A PC without one has no way in short of editing `.env`.
- **The setup's steps** run in the pack's Python (`setup.rs`'s `Packed`), with only the PC's harmless variables passed on: no `FRITZ_HOME`. They run inside the setup's job object, which ends everything they start when they end.
- **The desk** shows the agenda and inbox cards the brain feeds it with Google on, and the tour knows whether Google is on (`tour_host.rs`). Settings has no Google page. Its sections run Brain, Fritz, Hotkeys, Voice, Appearance, Layout, Model, Guild Wars 2, Diagnostics, About.
- **workspace-mcp's own tree**, as the owner's venv (`~/.venvs/workspace-mcp`) holds it today: 90 packages, 275 MB, of which 111 MB is `google-api-python-client`'s discovery files.
  - 37 of its packages are at other versions than the pack's: `mcp` 2.3.0 against 1.30.0, `pydantic`, `starlette`, `cryptography` 51 against 46, and more. Another 41 aren't in the pack.
  - Its top-level modules have common names: `main`, `core`, `auth`, `scripts`.
  - It is MIT and needs Python 3.11 or later. Its own wheel is pure Python. Every dependency floats (lower bounds only), so `uvx` resolves a new set whenever its cache is empty.
  - **Its token file** holds the access token, the refresh token, the client ID and the client secret, as plain JSON (`auth/credential_store.py`).
  - The latest is 2.10.2 (13 December 2026). Nothing since 2.8.0 renames or removes a flag, setting or tool `google_mcp` uses. 2.10.0's Gmail draft tools write, so `--read-only` hides them; 2.10.2 fixes Calendar's `get_events` and `query_freebusy` output.
  - `start_google_auth` is now called its "legacy OAuth 2.0" tool, off only when OAuth 2.1 is on, which `google_mcp` never turns on. A `PORT` variable would override `WORKSPACE_MCP_PORT`; `PASSED_ENV` doesn't pass it on, and W1 adds a test that holds it there.

## What is hard, and what isn't

1. **workspace-mcp has to reach a PC with no Python tooling.** The pack's Python can run it, but not with the pack's packages, which clash with 37 of its own. Nor beside them: names like `main` and `core` would shadow each other.
2. **The Google Cloud part can't be automated.** No API or `gcloud` command makes a Desktop-app client or sets up the consent screen for an ordinary project. The IAP one that came close was deprecated in January 2025 and only ever made IAP clients. `gcloud` can turn the APIs on, but the owner has no `gcloud`. So the desk can only guide: the steps, buttons that open each page, and checks of what is pasted.
3. **The sign-in needs workspace-mcp, a browser on this PC and a free port.** All three already work from the console. The desk needs the same without one.
4. **What is secret.** Google's own words: "Desktop apps are public clients and cannot keep secrets confidential." Its token requests even mark `client_secret` optional. The refresh token is the real secret, in workspace-mcp's token file, beside a copy of the client secret. workspace-mcp reads and writes that file itself.
5. **The secret is shown once.** Since June 2025 the console shows a client's secret only as it is made, then its last four characters. So Settings takes the JSON file Google offers to download then, as well as a pasted ID and secret.

### Personal mode

Google Auth Platform has a third user type besides *Internal* and *External*: **Personal**.

- **Only the Google account that made the app can sign in to it.** Others, even the project's other owners, get `client_user_mismatch`.
- **Unlike an unverified *External* app**, it needs no verification, shows no "Google hasn't verified this app" screen, has no cap on users, and is free of the seven-day expiry that *Testing* has.
- **One page makes it**, `console.cloud.google.com/auth/overview/personal`: a project (named *personal-mode-app* unless changed) and a client of the type chosen, *Desktop app* among them, in one step.
- **It is for good.** A Personal project can't become External, nor the other way. The owner's own project (External, *In production*) stays as it is and keeps working.
- **Not written anywhere:** which scopes it allows. Gmail's and Drive's read-only scopes are *restricted*. Google's native-app page says an app asking for sensitive scopes must be verified, without naming Personal mode. For Workspace accounts, an administrator may have to allow restricted scopes. W0 settles it for a personal `@gmail.com` account.

## Design

### W0. Does Personal mode reach Gmail? (the owner, a quarter of an hour)

Before anything is built, as it decides what the steps say:

1. Signed in to their Google account, the owner opens `console.cloud.google.com/auth/overview/personal`, makes a *Desktop app* client, and downloads its JSON.
2. In that project, under *APIs & Services › Library*, they turn on the Gmail, Google Calendar and Google Drive APIs.
3. A small script of mine signs in with that client, through `google_mcp.sign_in`, and makes one read of each kind, as the brain would: a mail search, a file list, today's events.
   - It runs with its own scratch folder as `FRITZ_HOME` **and** as `GOOGLE_MCP_CREDENTIALS_DIR`. The token folder's default is the live one whatever `FRITZ_HOME` is, and the file is named for the address: without both, the trial would overwrite the owner's live token.
   - Signing in is theirs, at their browser.
4. Once more with no secret, to see whether Google takes a Desktop client's sign-in without one, as its page says it may. The script does this itself: `setup.py` won't take an empty answer, and `sign_in` refuses one. workspace-mcp takes an ID without a secret as a public client.

What it decides:

- **All three read:** the steps are Personal mode's. The *External* path becomes a fold-out for a Workspace account whose administrator blocks it.
- **Gmail or Drive refused:** the steps stay *External* and *Publish app*, as `scripts/setup.py` has them now, warning and all.
- **No secret needed:** the secret becomes optional in W1's steps and W4's row.

*As done (21 December 2026, by Claude with the owner, in a project of its own, on the owner's Workspace account):* with its secret, the sign-in and all three reads worked. With its ID alone Google refused the token exchange (`client_secret is missing`), so the secret stays required, as W4 has it. The steps stay Personal mode's. A personal `@gmail.com` account is still untried.

### W1. The brain runs workspace-mcp from a folder of its own

- **A new setting, `FRITZ_GOOGLE`**: the `google` folder in his data folder, with the packages in `google\lib`, as `FRITZ_HEARING` names `hearing` with its own `lib`. The desk sets it only when the folder is whole and holds this version's pins.
- **With it set**, and `GOOGLE_MCP_COMMAND` left at its default, `server_command` runs the brain's own Python with a launcher, then workspace-mcp's usual arguments: `python -I -S -c <launcher> <lib>`.
  - `-I` ignores the `PYTHON*` variables, the user's site and the working folder. `-S` keeps `site` from adding anything.
  - **The launcher rebuilds `sys.path` itself**, as the pack's `._pth` would otherwise keep its packages and his code first: the standard library (`Lib`, `DLLs`, beside the executable), then `lib`, nothing else.
  - It then runs `site.addsitedir(lib)`, so the `.pth` files there work (pywin32's among them). Last, it calls workspace-mcp's entry point, `main:main`, read from its `entry_points.txt`.
  - *Tried here, 21 December 2026:* Python 3.12 with `-I -S` (a stock one, with no `._pth`), with the owner's venv's packages as a bare folder, run from an empty folder with no Google settings. It started workspace-mcp and listed its 15 tools over stdio: the 18 read-only ones less the three withheld. It wrote nothing to the working folder. That shows workspace-mcp needs nothing outside its folder. It doesn't show the `._pth` handled, or wheels unpacked by the desk rather than installed; W1's tests and W5 do.
- **A `GOOGLE_MCP_COMMAND` of the owner's own** still wins: a venv's path (one bring-over copied among them), or a `uvx` they installed. A brain run from the repository doesn't change.
- **`google_mcp.py` gains three steps**, run by the desk with the pack's Python. They keep `setup_steps.py`'s contract: one JSON object in on standard input; JSON lines out; `done` or `failed {why, say}`; ending the process stops the step. They live here rather than in `setup_steps.py`, which is standard library only and holds nothing of Fritz's own.
  - **They are run with `FRITZ_HOME`, and `FRITZ_GOOGLE` as the brain is given it**, by a `Packed` that adds them to what is passed on. So `fritz_utils` reads the installed `.env`, the sign-in runs the fetched workspace-mcp, and the steps see what the brain will.
  - `status`: whether there are tokens for the address (`credentials_file`, with its expansion of `%VAR%` and `~`, its unquoting and its case-blind match), and where the folder is. Settings asks this rather than doing it again in Rust.
  - `sign-in`: `progress {doing: "browser", link}`, then `done`. The workspace-mcp it starts gets `no_browser()` as every other does. **The desk opens the link**, outside the setup's job, so the browser doesn't die with the step, and offers *Open it again*. Failures say which: `settings`, `port` (8765 and the four after it all taken), `timeout`, `server`. A refusal at Google reaches only workspace-mcp's log, so it waits out as `timeout`, and the row says so.
  - `forget`: revokes the refresh token at Google (`https://oauth2.googleapis.com/revoke`, the token read from the file `status` finds), then deletes the file. With no network it deletes the file anyway and says where to remove access by hand (Google Account › Security › Third-party connections).
- `scripts/setup.py --google` keeps calling `sign_in` directly, as now.

### W2. Google's parts, pinned

- **`desktop/google-assets.json`** lists every wheel of workspace-mcp's tree for Windows x64 and CPython 3.12, each by its URL on `files.pythonhosted.org`, its size and its SHA-256, and the whole set's size unpacked. It is `hearing-assets.json`'s shape, with packages and no model.
- **Written by `scripts/pin_google_parts.py`.** It pins `workspace-mcp==2.8.0` and the versions the owner's venv runs today (the set used live since PR 15), minus `pip`.
  - It downloads each wheel with no dependencies (`pip download --only-binary :all: --platform win_amd64 --python-version 3.12 --no-deps`) into scratch, hashes it, and takes its URL from PyPI's JSON.
  - It records each wheel's `Requires-Dist`, and whether it has a `*.data` folder.
- **A test holds the set:** closed (every requirement, under Windows and Python 3.12 markers, is met within it); no package that declares the GPL or LGPL (plan 19's licence check, reused); and no `*.data/purelib` or `*.data/platlib` folder, which unpacking as it stands would leave in the wrong place.
- **The download is the owner's say** (question 7), as I2's was.
- *As built:* the script picks each wheel itself, by `packaging`'s tags in pip's order, from PyPI's JSON (which gives its address, size and SHA-256), rather than through `pip download`; all 89 are the builds pip put in the owner's venv. It fetches them itself, with a user agent that names nobody, and checks each against PyPI's size and digest. It works out the tree twice: from the venv, before anything is fetched (`--sizes` stops there), and from the wheels, which must agree. Licence texts that mention the GPL are looked at in the pins' own list, not the pack's, whose notes are of the pack as built: typing-extensions 4.16.0's only names it (as 4.15.0's did for the pack); rich-rst 2.2.0's Docutils is public domain or BSD, without Docutils' one GPL file; pywin32 312's adodbapi is under the LGPL, so the pins name it in pywin32's `leave_out`, which W3 doesn't unpack (the pack deletes it too), and the rest of pywin32 only names the GPL. The parts built into a wheel count too, as its SBOMs list them: cryptography 51.0.0's self_cell (Apache-2.0 OR GPL-2.0-only) and pydantic-core 2.50.5's r-efi (MIT OR Apache-2.0 OR LGPL-2.1-or-later) are taken under the licence that isn't the GPL. Each wheel's `Requires-Python` must hold for the pack's Python. Only pywin32 has a `*.data` folder, of scripts; the test allows nothing else there.

### W3. Google's parts, fetched on a click

- **`google_parts.rs`**, as `hearing.rs` does: it fetches and checks with `voice_fetch.rs`'s transport, picking up from the last whole file. It unpacks every wheel into `google\lib.new`, without each one's `leave_out` folders (W2: pywin32's adodbapi, under the LGPL), swaps that in whole, and marks what it came from. It runs nothing. Settings hears a status event. The user agent is generic.
- **Its room check uses the pins' unpacked size.** Hearing allows three times the download, and the discovery files grow far more than that.
- **`brain_host` hands over `FRITZ_GOOGLE`** only for a whole folder of this version's pins. After an update that brings other pins, he goes without Google until they are fetched, and Settings says so.
- **Size:** 89 wheels, 44.7 MB fetched and 196 MB unpacked without what is left out (W2 measured them; the owner's venv, at about 260 MB, has Python's compiled caches too).
- *As built:* a click fetches only the wheels not already there and right, then unpacks all 89 together into `google\lib.new`, without pywin32's `adodbapi`, and swaps it in only if it comes to the pins' 196,096,457 bytes (two wheels with a file of the same name would come to less). The mark in `lib\.from` names each wheel by its SHA-256, with the count of files and bytes; Python's `__pycache__` folders don't count, so the brain running from there changes nothing. The room check asks for the wheels still to fetch plus all of them unpacked: 0.3 GB from nothing. The user agent, `wheel-fetch/1`, names nobody (hearing's names Fritz). The fetch doesn't restart him: he reads the folder as he starts, with the rest of Google's settings, at W4's *Restart his brain*. Bringing another brain over leaves `google\` where it is, as it does `hearing\`. The shell has the two commands (`google_parts_status`, `fetch_google_parts`) and the `google:parts` event; nothing calls them until W4. Tried on the 89 wheels W2 fetched: about 4 seconds to check and unpack them, 6,944 files and exactly the pins' bytes, and the brain listed the 15 tools from there.
  - A `lib` that loses a file while the brain runs from it can't be swapped, as Windows holds its folder: the fetch says it couldn't move the old data aside, and his next start, without `FRITZ_GOOGLE`, frees it. W4 says so, as Settings › Voice's README does for hearing.
  - A re-pin should be tried with the ignored test `the_real_packages` (`FRITZ_TEST_WHEELS` naming a folder of the wheels). The shell counts what it unpacks, leaving `__pycache__` out and a path two wheels share counted once, where the pin script adds up every entry: wheels that differ there would fail every fetch.

### W4. Settings › Google

A section of its own, after Guild Wars 2: both are the owner's accounts that he reads. It serves a brain Fritz runs. For *one I run myself* it shows the README's way instead (`python scripts/setup.py --google` on that computer) and links it.

Its rows, top to bottom. Each waits, greyed, until the one before is done:

1. **What he'd read.** "Your Gmail, Drive and Google Calendar: read-only, and only for you. He reads them when you ask, and for your agenda and inbox cards. Nothing goes anywhere but Google." A link to the README's guards.
2. **His Google parts.** *Fetch them* with the size; progress, *Stop*, and picking up where it stopped; then *Fetched*, with *Remove*.
3. **Your Google client** (once, a few minutes in Personal mode). The steps, each with a button that opens its page. As read today, and as W0 leaves them:
   - **Personal mode:** "Signed in to Google as the account he'll read, open Google's page for a personal app, choose *Desktop app*, and download the file it offers: Google shows the secret only then." Then "Turn on the Gmail, Google Calendar and Google Drive APIs in that project", with a button for each API's page.
   - **External**, folded away (or the only path, if W0 says so): *Google Auth Platform › Branding › Get started*, with the audience *External*; *Audience › Publish app*; *Data Access › Add or remove scopes* (`gmail.readonly`, `calendar.readonly`, `drive.readonly`); *Clients › Create client › Desktop app*; the three APIs.
   - **What he takes:** *Load the file you downloaded* (Google's `client_secret_….json`, read for its ID and secret and nothing else), or the ID and secret pasted. The ID is checked to end in `.apps.googleusercontent.com`. The secret is shown afterwards by its last four characters, as Google shows it (*Replace*). And *Your Google address*, which must be the account that made a Personal client.
   - They go into `.env` (question 3), through `env_file.rs`.
4. **Sign in.** While it runs: "A browser opened on Google's page. Choose your account and allow read-only access. This waits five minutes." On the External path it adds: "Google will warn that the app isn't verified: it's your own client, so choose *Advanced*, then go on." With *Open it again* and *Stop*. Once done: "Signed in as ⟨address⟩".
   - Google shows some refusals on its own page and never sends them back, so the waiting text names the two likeliest: `client_user_mismatch` (sign in there as the account that made a Personal client) and `invalid_client` (the client is gone: Google deletes clients unused for six months, so make another).
   - *Cancel* on Google's page leaves it waiting, so the text says to press *Stop* and start again.
5. **Let him read it.** A switch for `GOOGLE_MCP_ENABLED`, turned on by the first sign-in. "He reads these settings as he starts", with *Restart his brain*. The address, the client and the parts' folder are all read then, so this is the one restart. It doesn't restart him on its own, which would cut short an answer on Discord.
6. **Forget.** Revokes and deletes the tokens and turns the switch off. It keeps the client, so signing in again is one click; *Forget the client too* empties those settings as well.

- **Signed in** comes from the `status` step, when the section opens and after each step.
- **The first run gets no step** (question 2). *Summon him* gains one line: "Gmail, Calendar and Drive can be his too: Settings › Google, when you have a quarter of an hour."
- **When plan 22's "needs Google" chips are built** (R12, not yet), they open this section.
- *As built, the first half (rows 1 to 3):*
  - **Stop** is `voice_fetch.rs`'s, for any fetch: a `Stoppable` network ends each request at the next piece once it is asked, and a stopped fetch says nothing failed. The packages it has whole are kept, so *Fetch them* goes on from there. One putting what it fetched in place ends as it would have. The row says *Stopping…* until it has ended: on a connection that has stalled, that is once WinHTTP gives up on it, within a minute.
  - **Remove** renames `lib` aside first, which Windows refuses while the brain is reading Google with it, so it is all there or none of it is; then it deletes that, `lib.new`, the wheels and their halves, and the folder if nothing else is in it. It is refused while a fetch is under way, and no fetch begins until it is done (`Fetches::idle` marks the folder as being changed; how it stands can still be read meanwhile). It is offered for anything of them there, whole or not (the status's `anything`): what a stopped or failed fetch left, or older packages after an update. An earlier `lib.old` that can't be deleted is said to be, rather than blamed on the brain. Asked first, in the window.
  - **The client's pages**, as Google's own guides link them (read 21 December 2026): `console.cloud.google.com/auth/overview/personal` for a personal app, and `apis/enableflow;apiid=` for each of the three APIs. The External fold opens Get started, Audience and Clients; Data Access is named, as the guides give it no page of its own.
  - **What is taken** is checked in the window and again in `google.rs`, from the same samples in the wire fixture: an ID ending `.apps.googleusercontent.com`, a secret of Google's characters, an address. Google's file is read in the window for its ID and secret alone, and refused if it is a Web application's. The secret stays required: W0 hasn't been done, and Google's pages don't settle whether a Desktop client's is optional. Without one given, the one kept stays, for the same client only.
  - **For a brain the owner runs**, the section shows the README's way. Its id is `google`, between `gw2` and `diagnostics`.
- *As built, the second half (rows 4 to 6):*
  - **The steps** run as the brain is (`google_account.rs`'s `HisSteps`): the pack's Python with what is passed on of the PC's environment, his folder as `FRITZ_HOME` and as the working folder (a relative `GOOGLE_MCP_CREDENTIALS_DIR` means the same to both), and `FRITZ_GOOGLE` when his parts are whole. Nothing of `GOOGLE_*` comes from the PC's environment, only from his `.env`.
  - **The sign-in** goes on by itself, as his models do, and says how it goes (`google:sign-in`). Only a link that begins `https://accounts.google.com/` is opened, outside the step's job, and kept for *Open it again*; nothing logs it or answers with it, and a browser that won't open is said without it. *Stop* ends the step's job, even one not yet begun, and a stopped sign-in fails nothing. It is ended past eight minutes (five for Google, two for workspace-mcp to start, one more). Every sign-in that ends signed in turns the switch on.
  - **Signed in** is the `status` step's, kept for half a minute and only while his settings are as they were, so a focused window doesn't start Python each time, and a changed address is asked again at once. A step begun before a sign-in ended or a Forget was done is older than what they heard, and isn't kept. The window asks only for a brain Fritz runs; a read it asked before one of its acts is set aside, and another address isn't shown signed in until it is asked.
  - **The switch** is `GOOGLE_MCP_ENABLED`, read as fritz_utils reads it (`1`, `true`, `yes`, any case). It shows once he is signed in, or while it is on. Beside it, *Restart his brain*: always there, as every Google setting is read at the start.
  - **Forget** asks first, with *Forget* and *Forget the client too* (a second act on `Confirm`), and says *Forgetting…* until it is answered. It is greyed until he is signed in, and while a sign-in is under way (the shell refuses it then too); what the step says Google didn't do is said on the sign-in row, the client's row read again. A refused Forget changes nothing.
  - **The first run's last page** says Gmail, Calendar and Drive can be his too, in Settings › Google (question 2's default).

### W5. Tried on GitHub's machine, and by the owner

- **`installer.yml`'s trial gains a step.** A Python script fetches the pinned parts as the desk would: checked by hash, unpacked into a folder. It then runs the launcher under the pack's own Python, `._pth` and all, and lists workspace-mcp's tools. Listing needs no sign-in and no Google.
  - It checks that the 15 tools `google_mcp` offers (the 18 read-only ones, less the three withheld) are there by name.
  - It checks that `mcp`, `pydantic` and `main` are imported from the folder, not from the pack.
  - It runs only where the trial already runs (tags and manual runs).
- **The owner's check**, on a Windows user without the venv: fetch, make a client, sign in, ask "what's on today?", then *Forget*.
- *As built:* `scripts/try_google_parts.py PACK`, the step after `try_installer.py` (Python may leave its caches in the pack, which the installer has carried by then). It fetches the wheels with the pack's own checked fetch, unpacks them as `google_parts.rs` does (the size pinned, what is left out left out), and has the pack's Python run the brain's own `google_mcp.load()`, which lists workspace-mcp's tools by the launcher; then the launcher's `sys.path`, ending with a probe in place of `main`, finds `mcp`, `pydantic` and `main`. The 15 are named in the script, as workspace-mcp 2.8.0 lists them here (`check_drive_file_public_access` among them). It refuses a wheel the desk's zip reader would (a zip64, a name that isn't UTF-8, an entry encrypted or packed other than stored or deflated), and compares paths by their long names, as GitHub's machine's TEMP is a short one (`RUNNER~1`). Tried on this PC with the brain's venv standing in for the pack, from W2's wheels; the pack itself is tried on GitHub's machine, on a tag or a run by hand.
- *The owner's check, as done (21 December 2026):* the run's installer, on the owner's own Windows user (their settings and tokens set aside first and put back after), through to *Forget*: he answered "what's on today?" from the calendar and inbox, and *Forget* revoked the client at Google. It found one thing: the brain the desk runs kept its tokens where a brain the owner runs does (the default, whatever `FRITZ_HOME` is), so Settings showed that brain's sign-in, another client's, as his, and *Forget* would have revoked it. Now the desk tells him of a token folder of his own, `google-tokens` in his folder (`FRITZ_GOOGLE_TOKENS`, by `google::told`, for him and his steps alike), which `GOOGLE_MCP_CREDENTIALS_DIR` in his `.env` wins over, as python-dotenv reads it (the desk doesn't read it for this: its reading and dotenv's differ at the edges). *Bring him over*, bringing a client, names the folder its sign-in was in, so that it comes along as before; saving another client, or *Forget the client too*, empties a folder `.env` names. A brain brought over by 0.8 or 0.9 that read Google from the shared folder, through the owner's own workspace-mcp, starts signed out, and is signed in again in Settings › Google. *Forget* asks Google to revoke the client's access to the account, which may end it for another brain signed in with the same client too (not tried): said in the desktop README.

## Slices

Each is one commit or two, with the owner's review.

- **W0. Personal mode, tried (the owner's, 15 minutes).** No commit; what it found goes into W4's steps and this plan's notes.
- **W1. The brain's side (M).** The `FRITZ_GOOGLE` launcher, the `status`, `sign-in` and `forget` steps, and the revoke, with the README. *As built:* the `Packed` that passes `FRITZ_HOME` and `FRITZ_GOOGLE` moved to W4, where it is first used.
  - Tests: pytest with a fake workspace-mcp, a small stdio MCP server that answers `list_tools` and `start_google_auth` and writes a token file; a fake revoke endpoint on loopback; the launcher's `sys.path` under a `._pth` like the pack's; and `PORT` never passed on.
- **W2. The pins (M).** The script, `google-assets.json`, and the test of closure, licences and `*.data`. *The pin script downloads every wheel from PyPI: the owner's say first.*
- **W3. The fetch (M).** `google_parts.rs`, its room check, and `FRITZ_GOOGLE` from `brain_host`. Rust tests with a fake transport, as `hearing.rs` has.
- **W4. Settings › Google (L).** Two commits: the section with the parts and client rows; then the sign-in, the switch and *Forget*. Tests in vitest and Rust.
- **W5. The trial and the check (S).** The `installer.yml` step, the release note and the owner's check list.

W1 doesn't need W0's answer, so it can start at once; W4 needs everything before it.

## What this plan doesn't do

- **No Telegram.** It stays in the settings file.
- **No more of Google.** It stays read-only, and to the three services PR 15 chose.
- **No sealed client secret** (question 3). Google counts it public, and workspace-mcp's token file holds a copy beside the refresh token anyway.
- **No OAuth client of Fritz's own.** One client shared by every install would be an *External* app asking for restricted scopes from many people: Google's verification, with a yearly security assessment. Each owner makes their own, which Personal mode makes short. workspace-mcp has no shared client either.
- **No `uv` or `uvx`.** `uv` is small (15.8 MB zipped) and may be shipped (MIT or Apache-2.0). But `uvx` resolves workspace-mcp's floating dependencies when it runs, without hashes, and needs the network the first time. The pins do the same job once, checked.
- **No sign-in for a brain elsewhere.** That stays the console's, on that computer.
- **No newer workspace-mcp** (question 5).

## Risks, ranked

1. **Personal mode turns out not to allow Gmail or Drive.** Then the steps are the External path's, with its warning and its *Publish app* step, as `scripts/setup.py` has them today. W0 finds out before anything depends on it.
2. **The pack's own packages leak into workspace-mcp.** The `._pth` puts them first unless the launcher rebuilds `sys.path`. W1 tests it under a `._pth`, and W5 checks where `mcp` came from in the real pack.
3. **Google's pages change.** They did in 2025 (Google Auth Platform's new pages, the secret shown once). The steps are as read on 21 December 2026. Each button opens its page by URL, and the text says what to look for, so a renamed menu still lands. Google's own guide is linked.
4. **The wrong account.** A Personal client answers only to the account that made it. Settings asks for the address with that said beside it, and names `client_user_mismatch` while it waits.
5. **External only: *Testing*, and the warning.** Left in *Testing*, a sign-in lasts seven days; the client row says so and *Publish app* is a step. The unverified-app warning reads like a threat, so Settings says beforehand what it will look like, and why.
6. **Google deletes a client unused for six months**, emailing 30 days before. A brain that reads Google uses it, so this bites only after a long time with Google off. Signing in then shows `invalid_client`, and Settings says what that means.
7. **The pins go stale.** A fix in any of about 89 packages needs a new desk release. The pin script makes that one command, and the test catches a broken set.
8. **Port 8765 and the four after it are all taken.** The sign-in fails with `port` and says so.
9. **The token file is plain**, readable by any program this Windows user runs, as a browser's cookies are, and it holds the client secret too. The README says so, and *Forget* revokes it.
10. **workspace-mcp under the pack's Python.** The brain's `mcp` 1.30 client talks to the server's `mcp` 2.3.0 today, on the owner's PC; W5 tries it on GitHub's machine.
11. **Python versions.** The pack has 3.12, and workspace-mcp needs 3.11 or later. A later version may need more, so the pins stay at 2.8.0 until moved on purpose.

## Questions only you can answer, with the defaults I'd take

1. **Fetched or bundled?** Fetch Google's parts on a click, as hearing is fetched, or carry them in the installer for everyone. **Default: fetched.** Most installs never turn Google on, and the pack's lock stays its own.
2. **The first run?** A line on *Summon him* pointing to Settings › Google, or an optional step after *Tell him about you*. **Default: the line.** The Cloud part takes a few minutes even in Personal mode, and the first run already has eight steps.
3. **The client secret?** Keep it in `.env` with the client ID, or seal it as the Discord token is. **Default: `.env`.** Google says a desktop client's secret can't be kept secret, and workspace-mcp's token file holds a copy anyway, so sealing guards nothing. It would also mean reworking `secrets.bin`, whose Discord token is written and deleted whole. `.env` already holds secrets bring-over copied (`CHAT_PASSWORD`, `GW2_KEY_SECRET`); see *Found along the way*. (If W0 finds no secret is needed, this goes away.)
4. **Forget?** Revoke the tokens at Google as well, or only delete the file. **Default: revoke too.**
5. **Which workspace-mcp?** 2.8.0 with the versions the owner's venv runs today, or 2.10.2, the latest, after reading its flags and tools again (nothing we use changed, and its Calendar fixes touch the agenda). **Default: 2.8.0**, the set used live since PR 15. Moving on is one run of the pin script and a live check.
6. **Personal mode first?** Make Personal mode the steps Settings walks through, with External folded away, if W0 shows it reads all three. **Default: yes.** It's shorter, and has no warning and no seven-day trap. W0 is yours to do, at your browser, when you like; nothing before W4 waits on it.
7. **W2's download?** The pin script downloads each of about 89 wheels from PyPI into scratch. **Default: asked again when W2 starts**, with the total size, as I2 was.

## Found along the way

- **Bring-over writes secrets into the installed `.env` as text**: `CHAT_PASSWORD` and `GW2_KEY_SECRET` (`bring_over.py`'s `BROUGHT`), against decision 56. The installed `.env` is in `%LOCALAPPDATA%`, which nothing syncs by default, so it is a small risk. Sealing them is its own change, apart from this plan.
- **`secrets.bin` holds one thing.** `Kept.discord_token` is required, and keeping or forgetting the token rewrites or deletes the whole file. Anything else sealed there later needs it read, changed and written back.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 64)

- **65.** An installed brain runs workspace-mcp from a folder of its own, fetched on a click and pinned by hash, under its own Python with `-I -S` and a `sys.path` of the standard library and that folder alone. Never from the pack's packages, and never by `uvx`.
- **66.** The Google client secret is a setting, in `.env` with the client ID: Google counts a desktop client's secret public, and workspace-mcp's token file holds it too. The refresh token is the secret that matters; it stays workspace-mcp's own file, and *Forget* revokes it at Google.
- **67.** The Google Cloud setup stays the owner's, in a project of their own, in Personal mode where Google allows it. Fritz has no OAuth client of his own.
- **68.** The brain the desktop app runs keeps Google's tokens in a folder of its own unless its settings name one: never, by default, where a brain the owner runs keeps theirs.

## Sources (read 21 December 2026)

- **workspace-mcp:** PyPI (pypi.org/pypi/workspace-mcp/json, and 2.10.2's); its releases (github.com/taylorwilsdon/google_workspace_mcp/releases, v2.9.0 and v2.10.2); 2.10.2's `main.py` and `core/server.py`; its README and `auth/oauth_config.py`; its settings (workspacemcp.com/docs/deployment). Its dependencies' licences: fastmcp, py-key-value-aio and email-validator on PyPI; the rest are checked by W2's test.
- **The owner's venv** (`~/.venvs/workspace-mcp`), read here: its packages, sizes, `entry_points.txt`, `METADATA` and `auth/credential_store.py`, against `desktop/brain/lock.txt`.
- **Personal mode and audiences:** *Manage App Audience* (support.google.com/cloud/answer/15549945); *Get started with the Google Auth Platform* (support.google.com/cloud/answer/15544987).
- **Desktop clients:** *OAuth 2.0 for iOS & Desktop Apps* (developers.google.com/identity/protocols/oauth2/native-app).
- **The console's steps:** *Enable Google Workspace APIs* (developers.google.com/workspace/guides/enable-apis); *Configure the OAuth consent screen* (…/workspace/guides/configure-oauth-consent); *Create access credentials* (…/workspace/guides/create-credentials); *Manage OAuth Clients* (support.google.com/cloud/answer/15549257); *Manage App Data Access* (support.google.com/cloud/answer/15549135); Google's post *Usability and safety updates to Google Auth Platform* (developers.googleblog.com, 28 April 2025).
- **Verification and limits:** *Unverified apps* (support.google.com/cloud/answer/7454865); *Restricted scope verification* (support.google.com/cloud/answer/13464325); *When verification isn't needed* (support.google.com/cloud/answer/13464323); a forum thread on personal-use apps (discuss.google.dev, October 2026: one developer's account, not Google's).
- **No API for clients:** IAP's OAuth Admin API deprecation (docs.cloud.google.com/iap/docs/deprecations/migrate-oauth-client); Workforce Identity's OAuth clients, which are another thing (docs.cloud.google.com/iam/docs/workforce-manage-oauth-app).
- **uv:** its installation page (docs.astral.sh/uv/getting-started/installation), its licence (its `pyproject.toml`), and its latest release (0.14.0, 17 December 2026).

## Appendix: index entry for `plans/README.md`

| 25 | Google in the installer: workspace-mcp fetched on a click and run isolated, Settings › Google with a Personal-mode client, sign-in and Forget | W0–W5 | L |
