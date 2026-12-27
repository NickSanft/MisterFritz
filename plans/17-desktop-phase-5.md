# 17. Desktop companion, Phase 5: hardening and the second device

[← back to index](README.md) · [plan 14 — why and what](14-desktop-companion.md) · [plan 14 — the build plan](14-desktop-companion-build.md) · [decisions](DECISIONS.md)

_Written 13 December 2026, once PR 17 and its seven follow-ups had landed (through `4eb17e0`). Plan 14 names five things for Phase 5 (§ Phase 5 — hardening and the second device); this plan says what each needs now, from the tree as it stands, and in what order. It continues plan 14's PR numbers (PR 18 on), and the build plan's conventions (§ 0) hold: tests and mutants in scratch, one commit at a time, the owner's review before each push. Line numbers drift: find the symbol. Facts from outside the tree were checked the same day against the sources listed at the end. PRs 18–22 were built on 13 and 14 December 2026; the Android spike and the proactive notices aren't built._

---

## Goal

Fritz starts with Windows, installs like any app, and can be reached from a second Windows PC over Tailscale, as the same Fritz with the same memory. Two further items stay gated on the owner: an Android spike, and proactive notices ("a meeting in 10 minutes").

## What was verified (13 December 2026)

**The installer.**
- `tauri.conf.json` already bundles `nsis` with `installMode: currentUser` (`productName` *Mister Fritz*, `identifier` `com.divora.fritz`, `version` 0.1.0), installing to `%LOCALAPPDATA%\Mister Fritz`. No installer has ever been built: the desk is built with `pnpm build` plus `cargo build --release --features custom-protocol` (desktop/README.md), because Smart App Control blocked the Tauri CLI's native module on a machine where it was on.
- The CLI in the lockfile (2.11.5) carries Tauri's NSIS template inside it, and its bundler fetches NSIS 3.11 and the `nsis_tauri_utils` plugin from Tauri's own release repository the first time it bundles (a few MB, hash-checked, cached under `%LOCALAPPDATA%\tauri`). CLI 2.13 and later use an NSIS already on `PATH` or `NSIS_PATH` first.
- The uninstaller's confirm page has *Delete the application data*, unticked by default; ticked, it removes `%APPDATA%\com.divora.fritz` and `%LOCALAPPDATA%\com.divora.fritz`, and it is skipped during an updater's update.
- Hooks: `bundle.windows.nsis.installerHooks` names a `.nsh` file defining any of `NSIS_HOOK_PREINSTALL`, `NSIS_HOOK_POSTINSTALL`, `NSIS_HOOK_PREUNINSTALL`, `NSIS_HOOK_POSTUNINSTALL` (`tauri-utils` 2.9.3 `config.rs`, and the CLI's template). `PREUNINSTALL` runs before the uninstaller's *Fritz is running* check, so a cancel there comes too late. A per-user uninstaller runs unelevated with the current user's shell folders, so `$SMSTARTUP` is the owner's Startup folder.
- **An upgrade runs the old uninstaller.** Installing over an older version offers *Uninstall before installing*, ticked, and runs the old version's uninstaller in full (in update mode only when the installer itself was given `/UPDATE`, which only Tauri's updater does). Its uninstall hooks run.
- **Smart App Control**, on a PC where it is on, blocks unsigned files it doesn't know, with no per-app exception, whatever launches them. An unsigned installer and exe are likely blocked on such a PC.
- CI runs `cargo check` and `cargo test` on the shell, not a bundle.
- The Defender note exists (desktop/README.md, *Microsoft Defender may take a fresh build for malware*), and leaves signing to "consider in Phase 5".

**Starting with Windows.**
- Nothing starts Fritz with Windows: there is no `autostart.rs`, and nothing starts the brain at boot either (only the Docker bot restarts by itself, and it serves no panel).
- `windows` 0.61.3 makes a Startup-folder shortcut with `CoCreateInstance(ShellLink)`, `IShellLinkW`, `IPersistFile::Save` and `SHGetKnownFolderPath(FOLDERID_Startup)`, under `Win32_UI_Shell` and `Win32_System_Com`, which the shell already enables. Reading a shortcut's target back (`IShellLinkW::GetPath`) also needs `Win32_Storage_FileSystem`, and reading the registry needs `Win32_System_Registry` (on today only because tao's features merge in). Two feature lines, no new crate.
- Task Manager's *Startup apps* disables a Startup-folder shortcut without deleting it: a 12-byte `REG_BINARY` named after the `.lnk` under `HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder`, whose first byte is 02 or 06 while it is enabled and 03 once disabled. Undocumented by Microsoft; read the same way by other tools.

**Remote reach.**
- `COMPANION_BIND` is reserved. `fritz_utils.py` reads it, `validate_config` refuses a wildcard, and it warns that the setting does nothing yet. `admin_panel.server_config` binds `127.0.0.1` whatever is set, and serves `/companion` with the panel and the web chat. The build plan's PR 1 notes say why it can't simply be widened: `host=COMPANION_BIND` would move the panel and the chat off loopback with it, and a desk on this PC could no longer reach `127.0.0.1`.
- The companion code assumes one event loop. Each session keeps the loop it runs on (`companion_api`, `self.loop`), and the weather's shared fetch starts over whenever it is asked from another loop (`widgets.py`, `if self.loop is not loop`). A second listener must run on the panel's own loop, never on a thread of its own.
- uvicorn 0.38, failing to bind, logs and raises `SystemExit` in the thread serving it: `main_local` then stops, and `main_discord` runs on without a panel. Two `uvicorn.Server`s in one `asyncio.gather` on the panel's thread work (neither installs signal handlers off the main thread), but anything escaping either coroutine ends `asyncio.run`, and the panel and chat with it. A pre-bound socket can be served with `serve(sockets=[sock])`.
- `/companion` needs nothing from the panel's app (no `app.state`, no lifespan; the panel's middlewares are HTTP-only), and already logs a refused token with the peer's address.
- A Tailscale address stays the same while the device stays registered. It is on the adapter only while Tailscale is connected and signed in: logged out, disconnected, a key expired, or no one signed in at boot (unless *Unattended mode* is on), it is removed. Binding it while it is absent fails with `WSAEADDRNOTAVAIL` (WinError 10049), tried on this PC.
- Tailscale sets its adapter's network category to *Private* and adds an inbound allow rule (`Tailscale-In`) for its own address, so a listener on that address needs no rule of its own and shouldn't raise the firewall's prompt. Tailscale's default tailnet policy lets every device reach every port; grants can narrow it.
- A second desk is already a person: its identity is `desktop-<its PC's name>` (§ *Who the desk is* in the README), `IDENTITY_LINKS` makes it the owner, two desks linked to one identity share its desk thread (`<identity>#desktop`, PR 6), and `COMPANION_MAX_CLIENTS` (2) counts every desk.
- The desk sends a Guild Wars 2 key only over `wss://` or to a brain on this PC (`companion.ts` `privateUrl`); elsewhere the key form says to register on Discord with `/gw2 register`. WireGuard does encrypt a Tailscale link, but the desk can't tell a Tailscale address from any other in 100.64.0.0/10, which ISPs use for carrier-grade NAT.
- Tailscale is not installed on this PC. Remote reach can be built and tested on a second loopback address here; the live check needs Tailscale on both PCs and a second PC, the owner's.

**His voice.**
- `desktop/scripts/fetch_voice.py` (Python, standard library) fetches about 122 MB into `%APPDATA%\com.divora.fritz\tts`: Kokoro and espeak-ng from DivoraVoiceMod's `voice-assets-v2` release, and `onnxruntime.dll` out of PyPI's onnxruntime 1.26.0 wheel (a zip), each checked against a pinned size and SHA-256; espeak-ng's data comes as a zip too. A second PC with only the installer has neither the script nor Python. The shell's test `the_fetcher_fetches_every_file_the_shell_needs` reads the script with `include_str!`.
- The shell runs the fetched `espeak-ng.exe` and loads the fetched `onnxruntime.dll`: the pins are what make that safe.
- Settings has no voice section (Fritz, Brain, Hotkeys, Appearance, Layout, Model, Guild Wars 2, Diagnostics, About); *not installed* appears only in logs and errors.
- `windows` 0.61.3 has `Win32_Networking_WinHttp` (WinHTTP follows HTTPS redirects across hosts by default, uses the system proxy with `WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY`, and Windows' certificate store) and `Win32_Security_Cryptography` (SHA-256 through BCrypt). `sha2` and `miniz_oxide` are already in `Cargo.lock`, through Tauri's own crates and the PNG decoder: made direct dependencies, they add nothing to fetch or build. reqwest would add about 38 crates; ureq 3 with rustls needs aws-lc-rs, a C build.

**Android.**
- Twelve shell modules use `windows::` with no `#[cfg(windows)]` (audio_in, foreground_log, hook, host, kokoro_tts, non_rude, popup, power, region, wallpaper, windows_ext, workerw), and the global-shortcut plugin, `tauri::tray` and `tauri::menu` are desktop-only. `run()` has no `#[cfg_attr(mobile, tauri::mobile_entry_point)]`. The `[lib]` target is already right.

## Design

### Starting with Windows (PR 18)

A Startup-folder shortcut, as Lorraine does it (plan 14: the `HKCU\…\Run` key silently failed there): `Mister Fritz.lnk` in the owner's Startup folder (`FOLDERID_Startup`), pointing at the installed exe, with its folder as the working directory and the exe's own icon. New `autostart.rs`: `state() -> On | Off | OffInTaskManager`, `set(on: bool) -> Result<(), String>`, and `at_start()`.

- **The shortcut is the switch.** Deleting it in Explorer turns it off. Task Manager's switch is Windows' own: Settings then says *turned off in Task Manager* and changes nothing there.
- **An upgrade's uninstall.** The old uninstaller deletes the shortcut (below), and nothing else can tell an upgrade from an uninstall. So settings remember the owner's choice (`autostart.wanted`) and the version that last ran. At start, `at_start()`: a shortcut there means on; none there, wanted, and a new version since the last run means an upgrade took it, so it is made again, once; none there otherwise means the owner took it away, and `wanted` becomes false.
- **Where it points.** `at_start()` re-points a shortcut only when the exe it points at no longer exists (an install moved). A build run from another folder never takes it over. Settings shows where it points.
- **Where:** Settings › Fritz (*Where he is*), *Start with Windows*; the first-run wizard's last step (*Summon him*) offers it, unticked.
- **How it starts:** as he was left (shown or parked, on the monitor he was on), with nothing focused: the same start as today.
- **Uninstall:** `NSIS_HOOK_POSTUNINSTALL` deletes `$SMSTARTUP\Mister Fritz.lnk`: after the *Fritz is running* check, so a cancelled uninstall keeps it.
- **Cargo:** `Win32_Storage_FileSystem` and `Win32_System_Registry` added to the `windows` features; no new crate.
- **Tests:** the shortcut's path from a fake known-folder; on, off, on again; the upgrade rule (made again once after a version change while wanted; not made again after the owner deleted it; not made again on a second start of the same version); re-pointed only when its target is gone; the `StartupApproved` bytes (02, 06, 03, missing, short); the setting's command refuses anything but a bool. A live run writes a real shortcut only with the owner's say.

### The installer (PR 19)

The bundle config is there; what is missing is a build and its rough edges.

- **One build, on the owner's say:** `pnpm tauri build`, a release build whose bundler fetches NSIS (a download). If Smart App Control blocks the CLI's native module, the same CLI built from source (`cargo install tauri-cli --version 2.11.5 --locked`, crates fetched with the owner's say) runs no prebuilt module. If the bundler's own NSIS is blocked too, that is written down and the owner decides (question 4). Whichever ran is written in the README.
- `version` follows a tag (`0.5.0` for Phase 5).
- The README gains *Installing*: per user, no admin, `%LOCALAPPDATA%\Mister Fritz`. WebView2 is already on Windows 11, and the default bootstrapper adds nothing there.
- It also gains *Uninstalling*: settings, voice and logs stay under `%APPDATA%\com.divora.fritz` unless *Delete the application data* is ticked (it starts unticked).
- It also gains *Upgrading*: install the new one over the old. *Start with Windows* comes back by itself at the next start (PR 18).
- **Smart App Control:** where it is on, an unsigned installer and exe are likely blocked, with no exception to add. The README says how to see whether it is on (Windows Security › App & browser control). It also says what the choices are: signing (question 4); building from the repo on that PC; or the owner turning it off, a security setting that is theirs to change, after reading Microsoft's current word on turning it back on.
- **Signing: unsigned by default** (question 4). The README's Defender note gains the installer's name.
- **Tests:** none new beyond the build itself; CI checks and tests the shell without bundling.

### Remote reach (PR 20)

**Default (question 1): `/companion` alone, on a second address, on the panel's loop.** With `COMPANION_BIND` set to one address of this PC (its Tailscale address), and `/companion` enabled (`COMPANION_ENABLED` with `COMPANION_TOKEN`, `create_app`'s own gate), the brain also listens there, on `ADMIN_PANEL_PORT`, for `/companion` and nothing else. Left at `127.0.0.1`, nothing changes: the panel already serves it there.

- **The app:** a Starlette app holding only `companion_api.routes()`. No panel, no chat, no assets: a request for anything else there is a 404.
- **A supervisor coroutine on the panel's loop**, gathered with the panel's own server, runs for the brain's whole life:
  - It binds a socket to the address itself, trying again every 30 seconds while the address isn't there (logged once).
  - It serves that socket with a second `uvicorn.Server` (`serve(sockets=[sock])`), with the panel's `ws`, frame-size and deflate settings (`server_config` gains a `host` argument).
  - Every 30 seconds it checks the address is still on this PC (a probe bind to it, port 0). When Tailscale disconnects or signs out and the address goes, it stops that server (`should_exit`) and goes back to binding.
  - It catches and logs every exception, `SystemExit` included, so nothing it does can end the panel's loop. Loopback serves throughout.
- **`validate_config`** keeps refusing a wildcard. It now also refuses anything but one IP literal, and warns when the address is outside Tailscale's ranges (100.64.0.0/10, fd7a:115c:a1e0::/48): anyone who can reach that address can try the token. The warning that the setting does nothing goes. The log line at start names both addresses.
- **The firewall:** with Tailscale's own rule, nothing to add. If Windows asks anyway, allow it on Private networks only, and never cancel the prompt: a cancel writes a block rule, which beats any allow. A rule of one's own must name the base interpreter, since a venv's `python.exe` only launches it.
- **The tailnet:** the README suggests a grant that lets only the desk's PC reach `tcp:8001` on the brain's. Tailscale's default policy allows every device every port. The grant is a tailnet setting, the owner's.
- **The desk** needs no change: Settings › Brain takes `ws://100.x.y.z:8001/companion` and the token. The key form keeps its private-link rule.

**The alternative:** `tailscale serve` with HTTPS, proxying `/companion` alone (`--set-path`) to loopback. That gives `wss://` with a real certificate, so the key form works there too, and the brain changes not at all. But:
- The certificates are public: the machine's name and the tailnet's go into the Certificate Transparency logs, which anyone can read.
- It needs MagicDNS and HTTPS turned on for the tailnet.
- It hands tailnet traffic to the loopback socket, so whatever the brain trusts on loopback would then trust the tailnet. uvicorn also takes `X-Forwarded-For` from `127.0.0.1` by default.

It goes in the README as the owner's choice, not the default.

**Tests** (`tests/test_companion_bind.py`, on CI's Linux and on Windows):
- The second listener on `127.0.0.2` with a free port: `/companion` completes a hello there; `/` and `/chat` are 404 there and still served on loopback.
- A session on each address shares one `COMPANION_MAX_CLIENTS` count and one weather fetch.
- A bind that fails is tried again, and serves once it binds.
- An address that goes away stops the second server and is bound again when it comes back (the probe faked).
- An exception in the supervisor leaves loopback serving.
- Nothing starts at `127.0.0.1`, or with the companion off.
- `validate_config` on a wildcard, a host name and an address outside Tailscale's ranges.
- `127.0.0.2` is loopback to `_private_link`, so a peer that isn't is faked to test the not-private path.

### His voice without the repo (PR 21)

**Default (question 3): the desk fetches it itself, on a click.** A new Settings section, *Voice*, shows whether his voice is there (a new command, `voice_status`, from the checks `kokoro_tts.rs` makes) and offers *Fetch his voice* while it isn't.

**What the shell does:**
- It fetches the same files from the same two places, checks the same pinned sizes and SHA-256s, writes `.part` files and renames them.
- It takes `onnxruntime.dll` out of the wheel and unpacks espeak-ng's data, every path checked to stay inside its folder.
- The fetch itself runs nothing. The shell later runs espeak-ng and loads ONNX Runtime from these files, as it does today, which is why each is pinned.
- The pins move from `fetch_voice.py` into one file both read (`desktop/voice-assets.json`), so they can't drift. The shell's `include_str!` test moves with them. `fetch_voice.py` stays, for a desk built from the repo.
- Progress shows in Settings; a failure names the file and why.

**How:**
- WinHTTP through `windows` (`Win32_Networking_WinHttp`; a worker thread, synchronous calls, `WinHttpReceiveResponse` before reading, the end being a read of 0 bytes, the status from `WINHTTP_QUERY_STATUS_CODE`).
- `sha2` for the hashes, and `miniz_oxide` with a small reader of the zip's central directory (stored and deflated entries) for the two zips. Both crates are already in `Cargo.lock`, so nothing new is fetched or built.
- **Alternatives:** BCrypt for the hashes (`Win32_Security_Cryptography`); the `zip` crate; reqwest or ureq (see above).

**The click** is the owner's own act on their own PC. Claude runs a real fetch only with the owner's say each time.

**Other routes:**
- Bundle the voice in the installer: +122 MB to every upgrade, and the GPL-3.0 espeak-ng then ships inside it, with its source offer.
- Keep the script and say *install Python first* on the second PC.

**Tests:**
- The pins file read by both the Python test and a Rust test.
- A fake transport: a right file kept; a short one, a long one and a wrong hash each refused with nothing kept; one already there and right not fetched again; a redirect followed.
- A zip whose path climbs out refused, and a deflated entry read back to its pinned hash.

### Another PC (PR 22)

No new mechanism: the installer, Settings › Brain, and `IDENTITY_LINKS`. This PR is the walkthrough and the gate.

- **README, *Another PC*:**
  1. On the second PC, see whether Smart App Control is on (PR 19).
  2. Install Tailscale on both PCs and sign in to one tailnet (on the brain's PC, *Unattended mode* if it should be reachable before anyone signs in).
  3. Set `COMPANION_BIND` to the brain's Tailscale address and restart the brain.
  4. On the second PC, install Fritz, set the brain's address and paste the token, then fetch his voice (PR 21).
  5. Copy *Who he is to it* from Settings › Brain into `IDENTITY_LINKS` on the brain's PC and restart the brain.
  6. Optionally, the tailnet grant.
- **What each PC keeps:** settings, window places, hotkeys and the voice are per PC; memory, threads, reminders and the desk widget are the brain's. One `COMPANION_TOKEN` for every desk: taking one PC's access away means a new token for all. Per-device tokens are left out (question 7).
- **Plan 14 build § 6 gains Phase 5's gate:**
  1. Fritz starts with Windows on both PCs, parked or shown as left, nothing focused, and still does after an upgrade.
  2. From the second PC, "good evening" streams back, and the first PC's desk widget shows the exchange.
  3. Push-to-talk from the second PC is answered aloud there.
  4. From the second PC, `http://<brain's Tailscale IP>:8001/` is a 404, and the panel still opens on `127.0.0.1` at the brain's PC.
  5. Start the brain with Tailscale disconnected: loopback works. Connect Tailscale: within a minute the second desk connects. Disconnect and reconnect Tailscale: it comes back, with no restart of the brain.

### The Android spike (S1, gated)

Plan 14 calls it a spike, not a promise. **Default (question 5): not scheduled** until the owner asks. If asked, it is larger than a day.

- **Downloads,** each with the owner's say, about 4 to 6 GB: Android Studio (about 1.5 GB) with its SDK parts, the NDK (about 0.7 GB), Gradle's first build and the four Rust Android targets; an emulator image adds more. A real phone is better (WebGL in emulators is unreliable). Its JDK is Android Studio's own (`JAVA_HOME`), with `ANDROID_HOME` and `NDK_HOME` set. Windows symlinks may need Developer Mode.
- **The crate first:**
  - `#[cfg_attr(mobile, tauri::mobile_entry_point)]` on `run()`.
  - `#[cfg(windows)]` on the twelve modules above.
  - Desktop-only gates on the hotkeys, the tray and the menu.
  - The `windows` dependency is already target-gated.
- **What it would show:** the avatar page and the companion client, text only, over the Tailscale app (a VPN service that routes other apps to 100.x addresses).
- **Android's limits:**
  - A release build blocks cleartext `ws://` unless a network security config allows it (Tauri's template allows it only in debug).
  - Android 14 freezes a backgrounded app after about 10 seconds and closes its sockets, so it reconnects on resume.
  - The rest (hotkeys, overlay, wallpaper, WASAPI) stays out.
- **The result** is a written finding, not a release.

### Proactive notices (PR 23, gated)

Plan 14's *What not to build* says no unprompted speech until a decision adds it. **Default (question 6): not built.** If chosen, the narrowest version: from the agenda the brain already reads, a quiet card and bubble ten minutes before an event that has a start time, on the owner's desks only, never spoken, never on Discord. Quiet hours (`PROACTIVE_QUIET_HOURS`, say `22-08` in `SCHEDULE_TIMEZONE`) and an off switch (`PROACTIVE_ENABLED`, off by default) come with it. Delivered as reminders are (`DeliverySink`), so no new frame, and only while Google is on.

## The PR sequence

**P5-0: answers, no code.** The owner's answers to the questions below, or the defaults.

- **PR 18, start with Windows (body, S).** `autostart.rs`, the setting, the wizard's offer, the uninstall hook. No visible change until turned on.
- **PR 19, the installer (body, S).** One release build on the owner's say, the version, the README's *Installing*, *Uninstalling* and *Upgrading*. Depends on PR 18 for the hook.
- **PR 20, `/companion` on a second address (brain, M).** Independent of 18 and 19, so it could go first.
- **PR 21, his voice without the repo (body, M).** Independent; needed before PR 22's walkthrough works on a fresh PC.
- **PR 22, another PC (docs, S).** The walkthrough and Phase 5's gate. Depends on 19 to 21; its live run is the owner's (two PCs, Tailscale).
- **S1, Android (spike, M)** and **PR 23, proactive notices (brain + body, M):** only if chosen.

Each PR gets the owner's checks in `plans/owner-checks.md`, as before.

## What not to build

- **No wildcard bind, and no panel or chat beyond loopback.** The second address serves `/companion` alone.
- **No `HKCU\…\Run` key**, and no change to Task Manager's own switch.
- **No auto-update** in Phase 5: Tauri's updater needs a signing key pair of its own and a hosted endpoint, and neither exists.
- **No voice fetched unasked**, and nothing run by the fetch.
- **No per-device tokens or device management UI** (question 7).
- **No change to the owner's security settings** (Smart App Control, the firewall, the tailnet's policy): the README says what each does, and the owner decides.
- **No unprompted speech**, even with proactive notices chosen.

## Risks, ranked

1. **The Tailscale address comes and goes** (not there at boot, gone while Tailscale is signed out). The supervisor binds again whenever it returns (PR 20), with loopback unaffected.
2. **Smart App Control blocks unsigned code.** On the build PC, the CLI's module (hence the CLI built from source). On another PC, the installer and exe themselves: then it is signing, a build from the repo there, or the owner's own call on the setting (question 4).
3. **Defender quarantines the installer or the installed exe.** Documented, per-file clearance. Signing doesn't stop its machine-learning detections (an EV-signed app has been flagged too), though it carries SmartScreen reputation from one version to the next.
4. **One token for every desk.** A lost laptop means rotating it everywhere. Said in the README; per-device tokens can come later.
5. **An upgrade's uninstall takes the Startup shortcut.** Put back once at the next start when the owner had chosen it (PR 18).
6. **Android Tauri is young** (Tauri's own 2.0 post says so of mobile). Hence a spike with a written finding, not a promise.

## Open questions for the owner

Each has a recommended default; this plan is written to the defaults.

1. **How does a second PC reach the brain?** **Default: `COMPANION_BIND`, `/companion` alone on the brain's Tailscale address** (PR 20). The alternative is `tailscale serve` with HTTPS: `wss://` and no brain change, but the machine's and tailnet's names go into public certificate logs, and tailnet traffic arrives as loopback.
2. **Start with Windows: on by default?** **Default: offered in the first-run wizard's last step, unticked**, and a switch in Settings › Fritz.
3. **His voice on a second PC.** **Default: the desk fetches it on a click**, checked as the script checks it, with no new crate. Alternatives: bundle it in the installer (+122 MB), or Python on every PC.
4. **Sign the exe?** **Default: no**, documented.
   - Microsoft's Artifact Signing (once Trusted Signing) is about $10 a month. It is for individuals in the US or Canada, after ID verification, and the certificate shows the signer's legal name.
   - An OV certificate is roughly $130 to $400 a year, on a hardware token or cloud HSM, for at most 460 days since March 2026.
   - Signing builds SmartScreen reputation and passes Smart App Control, but doesn't stop Defender's machine-learning detections.
   - If the second PC has Smart App Control on, this question decides how Fritz gets there.
5. **The Android spike.** **Default: not scheduled** until asked.
6. **Proactive notices.** **Default: not built.** If chosen, the narrow version above: a quiet card ten minutes before a meeting, never spoken, off by default.
7. **Per-device tokens.** **Default: no**, one `COMPANION_TOKEN` as now.

## Decisions to record (proposed for `DECISIONS.md`, continuing from 44)

- **45.** A second device reaches `/companion` on one named address of the brain's PC (`COMPANION_BIND`), served alone (no panel, no chat) by a supervisor on the panel's own event loop that binds it whenever it exists; never a wildcard, and loopback is unchanged.
- **46.** Fritz starts with Windows through a Startup-folder shortcut, never the Run key. The shortcut is the switch; settings remember the choice only to put it back after an upgrade's uninstall.
- **47.** The desk can fetch its own voice, on the owner's click, from the pins the script uses (one file both read). The fetch runs nothing; every file the shell later runs or loads is pinned by SHA-256.
- **48.** Phase 5 ships unsigned unless the owner chooses otherwise; proactive notices and Android stay gated on the owner.

## Sources (checked 13 December 2026)

- **Tauri:**
  - Windows installer and signing guides (v2.tauri.app/distribute/windows-installer, /distribute/sign/windows); the updater plugin (v2.tauri.app/plugin/updater).
  - The NSIS template (`installer.nsi`, `includes/context.nsh`, `includes/pages/uninstall-confirm.nsh`) and the bundler's `nsis/mod.rs` in tauri-apps/tauri.
  - The 2.0 release post on mobile (v2.tauri.app/blog/tauri-20); mobile prerequisites (v2.tauri.app/start/prerequisites).
- **Microsoft:**
  - Smart App Control (learn.microsoft.com/windows/apps/develop/smart-app-control); SmartScreen reputation (learn.microsoft.com/windows/apps/package-and-deploy/smartscreen-reputation).
  - Artifact Signing (learn.microsoft.com/azure/artifact-signing); firewall rules (learn.microsoft.com/windows/security/operating-system-security/network-security/windows-firewall/rules).
  - Run and RunOnce keys (learn.microsoft.com/windows/win32/setupapi/run-and-runonce-registry-keys); WinHTTP's `WinHttpOpen` and option flags (learn.microsoft.com/windows/win32/winhttp).
  - Android's cleartext policy (developer.android.com/privacy-and-security/security-config); the cached-apps freezer (source.android.com/docs/core/perf/cached-apps-freezer).
- **CA/Browser Forum:** ballot CSC-31 (code-signing certificates at most 460 days).
- **Tailscale:**
  - IP addresses (tailscale.com/kb/1033), Unattended mode (/kb/1088), HTTPS certificates (/kb/1153), `serve` (/kb/1312), grants (/docs/reference/syntax/grants), Android split tunnelling (/kb/1444).
  - Its Windows router source (`wgengine/router/osrouter/router_windows.go`: the adapter's category and the `Tailscale-In` rule).
- **The `StartupApproved` format:** undocumented; read by other tools (ShareX's `StartupManager.cs`) and seen on this PC's own entries.
- **Local:** `windows` 0.61.3, `tauri-utils` 2.9.3 and uvicorn 0.38 in the local caches; the Tauri CLI 2.11.5 binary's embedded template.

## Appendix: index entry for `plans/README.md`

> [17. Desktop companion, Phase 5](17-desktop-phase-5.md) — hardening and the second device: Fritz starts with Windows (a Startup-folder shortcut, put back after an upgrade), installs per user (NSIS), and is reached from a second Windows PC over Tailscale (`COMPANION_BIND`: `/companion` alone on the brain's Tailscale address, on the panel's loop, bound whenever Tailscale is up), with the desk fetching its own voice so the second PC needs no repo. Android and proactive notices stay gated. PRs 18–22, one spike and one gated PR.
