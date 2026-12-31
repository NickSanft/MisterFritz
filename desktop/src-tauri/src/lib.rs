//! Mister Fritz's body on the Windows desktop (plan 14): one persistent,
//! transparent, click-through, never-focused avatar window with a WebGL VRM
//! in it, a tray, global hotkeys, the control window (Settings) and the
//! prompt (`prompt.rs`), both declared and hidden at rest. Windows only.
//!
//! What it keeps lives in `%APPDATA%\com.divora.fritz\`: `settings.json`,
//! `companion.token` (the brain's token, `companion.rs`), `startup.log` and
//! `crash.log` (`logs.rs`), `logs\fritz.log` (this run's), and, if the owner
//! turns it on, `diagnostics\foreground.log`. A model at
//! `avatar\fritz.vrm`, or wherever `avatar.vrmPath` says, is worn instead of
//! his own body, which ships with the page. A brain he runs himself
//! (`brain_host.rs`) keeps its own things apart, in
//! `%LOCALAPPDATA%\com.divora.fritz\brain\`.
//!
//! The study scene's widget layout commands (`place_widget`,
//! `unplace_widget`, `widget_sizes_seen`, `widget_layout_view`; not
//! `widget_states`) follow LorraineAtelier's (the owner's own app; in
//! docs/LIFTED.md).

mod altgr;
mod announce;
mod audio_in;
mod autostart;
mod avatar_state;
mod brain_host;
mod bring;
mod choose;
mod cinema_box;
mod cinema_door;
mod cinema_host;
mod clipboard;
mod companion;
mod converter;
mod cover;
mod cursor;
mod desktop_icons;
mod door_certificate;
mod door_name;
mod door_rule;
mod easy;
mod env_file;
mod foreground_log;
mod google;
mod google_account;
mod google_parts;
mod hearing;
mod hit_shape;
mod hook;
mod host;
mod hotkeys;
mod keyboard;
mod kokoro_tts;
mod logs;
mod lost_page;
mod non_rude;
mod ollama_memory;
mod overlay_machine;
mod overlay_windows;
mod popup;
mod peek;
mod pictures;
mod plex_server;
mod power;
mod prompt;
mod quiet;
mod region;
mod said;
mod scratch;
mod secrets;
mod settings;
mod setup;
mod sharing;
mod single;
mod study;
mod taskbar;
mod text_size;
mod tips;
mod tour;
mod tour_host;
mod tour_panel;
mod tray;
mod tts_phonemize;
mod tts_tokens;
mod updates;
mod visit;
mod voice_fetch;
mod wallpaper;
mod web_server;
mod widget_feed;
mod widget_layout;
mod windows_ext;
mod workerw;

use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex, MutexGuard};
use std::time::Duration;

use tauri::webview::PageLoadEvent;
use tauri::{AppHandle, Emitter, Manager, RunEvent, WindowEvent};
use tauri_plugin_global_shortcut::{Shortcut, ShortcutEvent, ShortcutState};

use overlay_machine::{
    HandshakeStage, ModeRequest, OverlayRect, OverlayStatus, Refusal, BAD_STAGE, OVERLAY_LABEL,
};
use settings::Settings;
use tour::Stop;

/// The largest VRM the page is handed. VRoid exports are 5–50 MB.
const MAX_VRM_BYTES: u64 = 256 * 1024 * 1024;

/// Fritz's first spot: the bottom-right of the primary work area, this many
/// logical pixels in, and this big. The top 28% is room for his speech
/// bubble (the page's `HEADROOM`), so he stands as tall as PR 2's 300×460
/// framed him; a window opened with no place yet is built this size too.
pub(crate) const FIRST_SIZE: (f64, f64) = (340.0, 640.0);
const FIRST_MARGIN: f64 = 24.0;

/// Sent to every window when a setting changes, with all of them.
pub const SETTINGS_EVENT: &str = "settings:changed";
/// Sent to every window when the avatar's page reports the brain's link.
pub const COMPANION_STATUS_EVENT: &str = "companion:status";
/// Sent to the avatar's page to ask for its config again and connect anew:
/// the token was saved, or the owner pressed Reconnect.
pub const COMPANION_CONFIG_EVENT: &str = "companion:config";
/// Sent to the avatar's page with `{text, id}`: a turn to ask the brain,
/// from Settings › Brain's Ask or the prompt. The page takes it
/// (`companion_take`), asks it only if the shell still waits for it, and
/// answers `companion_said` with whether it went on.
pub const COMPANION_SAY_EVENT: &str = "companion:say";
/// Sent to the avatar's page with `{id, action, key?}`: Settings › About you
/// asks the brain to register a Guild Wars 2 key, or to say or forget the
/// one it holds (plan 15 G8). The page sends it on and answers
/// `companion_gw2_answer` once, with the brain's words or why there are none.
pub const COMPANION_GW2_EVENT: &str = "companion:gw2";
/// Settings › About you wants a new conversation (`{id}`): answered the same way.
pub const COMPANION_AFRESH_EVENT: &str = "companion:afresh";
/// Settings › Discord sees to his banner there (`{id, action}`): answered the same way.
pub const COMPANION_BANNER_EVENT: &str = "companion:banner";
/// Settings › Plex asks his brain (`{id, ask}`): answered the same way.
pub const COMPANION_PLEX_EVENT: &str = "companion:plex";
/// Sent to the avatar's page with `{press}`, from the ears' own thread, as
/// push-to-talk opens the microphone for the brain: he is listening. Each
/// press for the brain is numbered, and its outcome (`ptt:nothing` or
/// `ptt:clip`) carries the number, so the page never takes one press's
/// outcome for another's.
pub const PTT_LISTENING_EVENT: &str = "ptt:listening";
/// The presses for the brain so far.
static PRESSES: AtomicU64 = AtomicU64::new(0);
/// Sent to the avatar's page with `{why}` when push-to-talk can't be heard
/// (his brain can't hear yet, or isn't connected): the microphone stayed
/// closed.
pub const PTT_REFUSED_EVENT: &str = "ptt:refused";
/// Sent to the avatar's page with `{press, thrown, why}` when a clip came to
/// nothing: too short, the microphone failed, or the owner threw it away
/// (`thrown`).
pub const PTT_NOTHING_EVENT: &str = "ptt:nothing";
/// Sent to the avatar's page with `{press, level}` 20 times a second while
/// he listens for the brain, from the ears' thread: the RMS of what came
/// since the last, 0 to 1, for his bubble's meter.
pub const PTT_LEVEL_EVENT: &str = "ptt:level";
/// `{level}`, 20 times a second while Settings tries the microphone: as
/// `ptt:level` has it, to Settings alone.
pub const MIC_LEVEL_EVENT: &str = "mic:level";
/// Sent to the avatar's page with `{press}` once Esc throws away what he
/// hears (plan 22, R32): his bubble says so only then.
pub const PTT_ESC_EVENT: &str = "ptt:esc";
/// Sent to the avatar's page with `{id, millis, press, full, heard}`: a clip
/// waits for it, held to the limit (`full`) or not, and heard so well
/// (`audio_in::Heard`). The page takes it (`ptt_take`), sends it to the
/// brain, and says whether it went on (`ptt_sent`).
pub const PTT_CLIP_EVENT: &str = "ptt:clip";
/// What he says of a clip the owner threw away.
pub const THROWN_AWAY: &str = "Forgotten, sir.";
/// What he says of one too short to be anything said.
pub const TOO_SHORT: &str = "That was too short for me to hear: hold the key while you speak.";
/// What he says of one over an app Windows keeps from him: whether a key is
/// down is found by asking (global-hotkey), and over one run as administrator
/// Windows answers an ordinary program that none is.
pub const CUT_SHORT: &str = "I heard only the start of that. The app in front seems to run as administrator, and \
     over those Windows doesn't tell me that you are still holding the key: click another window first, then hold \
     it and speak.";
/// A debug build only: once the link is first online, ask the brain this,
/// through the same path as Ask (a live check's turn with no click).
pub const PRETEND_SAY_ENV: &str = "FRITZ_PRETEND_SAY";
/// The pretend say is asked once a run.
static PRETENDED: AtomicBool = AtomicBool::new(false);

fn data_dir() -> PathBuf {
    settings::app_dir()
}

/// The model the page draws: `avatar.vrmPath`, or `avatar\fritz.vrm` in the
/// data folder.
fn model_path(s: &Settings) -> PathBuf {
    s.avatar
        .vrm_path
        .as_deref()
        .map_or_else(|| data_dir().join("avatar").join("fritz.vrm"), PathBuf::from)
}

/// Where Spike 0's foreground logger writes, if the owner has turned it on:
/// it records other apps' window titles, so it is off unless asked for.
fn foreground_log_path(s: &Settings) -> Option<PathBuf> {
    s.diagnostics
        .foreground_log
        .then(|| data_dir().join("diagnostics").join("foreground.log"))
}

/// The first placement, in physical pixels.
pub(crate) fn first_rect() -> Option<OverlayRect> {
    first_spot().map(|s| s.rect)
}

/// [`first_rect`], with the DPI it is for.
fn first_spot() -> Option<overlay_windows::Spot> {
    let (work, dpi) = windows_ext::primary_work_area()?;
    first_rect_in(work, dpi).map(|rect| overlay_windows::Spot { rect, dpi })
}

/// The first placement in work area `work` at `dpi`: `FIRST_SIZE` at its
/// bottom right, `FIRST_MARGIN` in. On a work area too short (or narrow)
/// for it, the window is made to fit rather than placed off its top: the
/// top of his window is the bubble's room.
fn first_rect_in(work: windows_ext::Bounds, dpi: u32) -> Option<OverlayRect> {
    let s = f64::from(dpi) / 96.0;
    #[allow(clippy::cast_possible_truncation)]
    let (w, h, m) = (
        (FIRST_SIZE.0 * s) as i32,
        (FIRST_SIZE.1 * s) as i32,
        (FIRST_MARGIN * s) as i32,
    );
    let (w, h) = (w.min(work.width() - 2 * m), h.min(work.height() - 2 * m));
    let (width, height) = (u32::try_from(w).ok()?, u32::try_from(h).ok()?);
    if width == 0 || height == 0 {
        return None;
    }
    Some(OverlayRect {
        x: work.right - w - m,
        y: work.bottom - h - m,
        width,
        height,
    })
}

/// Open (or reopen) the avatar window where Fritz last stood, brought onto a
/// live monitor if that spot's monitor is gone, and sized for the scale of
/// the one he opens on.
pub(crate) fn open_avatar(app: &AppHandle) {
    let spot = overlay_windows::standing(app)
        .or_else(avatar_state::saved_spot)
        .map(overlay_windows::onto_screen)
        .or_else(first_spot);
    let h = app.clone();
    tauri::async_runtime::spawn(async move {
        if let Err(e) = overlay_windows::open(h.clone(), spot).await {
            tracing::warn!(error = %e, "couldn't open the avatar");
        }
        tray::refresh(&h);
    });
}

/// Show Fritz, whatever state he is in: unparked, and reopened if his window
/// is gone (Alt+F4 in Arrange, the watchdog). Unparking first means a
/// reopened window isn't built off screen.
pub(crate) fn show_avatar(app: &AppHandle) {
    overlay_windows::set_parked(app, false);
    if !overlay_windows::status(app).open {
        open_avatar(app);
    }
}

/// Fritz is on his way out: the brain he runs may take a few seconds.
static QUITTING: AtomicBool = AtomicBool::new(false);

/// Whether he is quitting, when nothing more is to be opened.
pub(crate) fn quitting() -> bool {
    QUITTING.load(Ordering::SeqCst)
}

/// The tray's Quit; `updating` is what it said, that a newer version goes
/// in as he does.
pub(crate) fn quit(app: &AppHandle, updating: bool) {
    let last = if updating { Some(Box::new(updates::quitting) as Last) } else { updates::standing_down().map(|last| Box::new(last) as Last) };
    leave(app, "quit from the tray", last);
}

/// The last thing he does as he quits: an update's installer started.
type Last = Box<dyn FnOnce() + Send>;

/// Quit: the mouse hook out first, save, take the shell's mark off, and go.
/// A brain he runs is seen out first, with nothing left on screen
/// meanwhile; its job would end it, but in the middle of whatever it was
/// doing. `last` is done with that brain gone, and takes a while too; it is
/// dropped undone if he is quitting already. Main thread.
fn leave(app: &AppHandle, why: &str, last: Option<Last>) {
    if QUITTING.swap(true, Ordering::SeqCst) {
        return;
    }
    // A tour leaves him as the person had him: the state below keeps it.
    tour_host::stop(app, Stop::Quit);
    hook::stop();
    // The microphone closes with the key, and the key goes with Fritz; so
    // does Settings' try of it.
    audio_in::release();
    settings_away(app, false);
    avatar_state::save_now(app);
    logs::startup(why);
    overlay_windows::before_exit(app);
    // The owner's own wallpaper back before the app has gone.
    wallpaper::before_exit();
    // The cinema goes while his brain does, not after it.
    cinema_host::let_go();
    let (up, cinema) = (brain_host::is_up(), cinema_host::is_up());
    if up || cinema || last.is_some() {
        for (label, window) in app.webview_windows() {
            // His own goes altogether: hidden, he'd still say what comes.
            let _ = if label == OVERLAY_LABEL { window.destroy() } else { window.hide() };
        }
        tray::hide(app);
        let h = app.clone();
        let spawned = std::thread::Builder::new().name("brain-out".into()).spawn(move || {
            // Let go of at once: they are other apps' again while his brain
            // goes.
            hotkeys::release(&h);
            if up {
                brain_host::see_out(brain_host::SEE_OUT);
            }
            if cinema {
                cinema_host::see_out(cinema_host::SEE_OUT);
            }
            if let Some(last) = last {
                last();
            }
            h.exit(0);
        });
        // Without the thread, `last` went with it.
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "neither his brain nor an update is waited for");
            app.exit(0);
        }
        return;
    }
    app.exit(0);
}

/// How long his brain has to stop as Windows ends the session: it ends an app
/// that hasn't answered it in five seconds.
const SESSION_ENDS: Duration = Duration::from_secs(4);

/// The app is ending, and not by Quit: the person signs out, or shuts the PC
/// down, which is how he ends on most days. His brain is asked to stop as it
/// is at a quit, or it would be ended in the middle of whatever it is at.
/// Main thread, inside Windows' own message, and it is waited for there: what
/// the brain's stop tells the windows is only posted (brain_host's `heard`).
fn session_ends(app: &AppHandle) {
    if QUITTING.swap(true, Ordering::SeqCst) {
        return;
    }
    logs::startup("Windows is ending the session");
    avatar_state::save_now(app);
    // Not waited for: Windows gives them five seconds between them.
    cinema_host::let_go();
    if brain_host::is_up() {
        brain_host::see_out(SESSION_ENDS);
    }
}

/// None of his windows has anything to show any more (lost_page.rs): he
/// quits as ever, and another copy, started last, waits for him to be gone.
/// Main thread.
pub(crate) fn start_again(app: &AppHandle) {
    leave(app, "his windows were lost: quit, to start again", Some(Box::new(lost_page::start_another)));
}

/// Main thread, inside WM_HOTKEY (presses) or global-hotkey's poller
/// (releases).
fn on_shortcut(app: &AppHandle, shortcut: &Shortcut, event: ShortcutEvent) {
    logs::guard("hotkey", || {
        if quitting() {
            return;
        }
        let pressed = event.state == ShortcutState::Pressed;
        let Some(id) = hotkeys::id_of(shortcut) else {
            return;
        };
        // Push-to-talk's letter, down with it and until it is up, is kept
        // from the app in front; with fewer modifiers it does nothing else.
        if id == hotkeys::PTT || id == hotkeys::LEFT {
            hotkeys::letter_is(id, pressed, shortcut);
            mind_letter(app);
        }
        if id == hotkeys::LEFT {
            return;
        }
        // A tour gives way to his keys' presses (plan 20).
        if let Some(why) = tour_host::stop_for_hotkey(id).filter(|_| pressed) {
            tour_host::stop(app, why);
        }
        // Inline, inside WM_HOTKEY: the press's right to the foreground is
        // fresh only here, and the prompt needs it to take the keyboard.
        if id == hotkeys::PROMPT {
            if prompt::hotkey_request(id, pressed) {
                prompt::toggle(app, prompt::Opener::Hotkey);
            }
        } else if id == hotkeys::PTT {
            push_to_talk(app, pressed);
        } else if id == hotkeys::THROW {
            hotkeys::esc_is(pressed);
            if !pressed {
                // Come up: the app in front's again, unless he listens.
                mind_esc(app, None);
            } else if audio_in::throw_away() {
                tracing::info!("push-to-talk: Esc: what he heard is thrown away");
            }
        } else if id == hotkeys::PARK {
            if pressed {
                let status = overlay_windows::status(app);
                if status.open && !status.parked {
                    overlay_windows::set_parked(app, true);
                    tips::learn(app, tips::Tip::Hide);
                } else {
                    show_avatar(app);
                }
            }
        } else {
            overlay_windows::hotkey(app, id, pressed);
        }
    });
}

/// Push-to-talk, pressed or let go, from `on_shortcut`: a press on the main
/// thread inside WM_HOTKEY, a release on the poller thread global-hotkey
/// spawns for it (the microphone is opened on a thread of its own). The
/// microphone opens only for a brain that can hear (its welcome offered
/// `audio-in`), and his page is told why when it doesn't; a debug build
/// given `FRITZ_SAVE_CLIPS` saves each clip there instead, for a live check.
fn push_to_talk(app: &AppHandle, pressed: bool) {
    // Muted, its key is let go of: a press still coming for it opens
    // nothing, and says nothing (his sign over his head says he's muted).
    if pressed && audio_in::muted() {
        tracing::debug!("push-to-talk: pressed while muted; nothing opens");
        return;
    }
    let save_to = audio_in::save_clips_dir(cfg!(debug_assertions), std::env::var_os(audio_in::SAVE_CLIPS_ENV));
    let heard = if pressed { ptt_heard(app) } else { Ok(()) };
    let device = settings::get().audio.input_device;
    let outcome = match audio_in::on_edge(pressed, save_to, heard) {
        audio_in::Edge::LetGo => {
            audio_in::release();
            // Not left for the clip's end: the microphone may still be opening.
            mind_esc(app, None);
            return;
        }
        audio_in::Edge::StayClosed(why) => {
            tracing::info!("push-to-talk: {why} The microphone stays closed.");
            // Settings' try too: the key is his ears', whatever comes of it.
            audio_in::stop_trying();
            if let Err(e) = app.emit_to(OVERLAY_LABEL, PTT_REFUSED_EVENT, ptt_why_payload(why)) {
                tracing::warn!("push-to-talk: couldn't tell his window: {e}");
            }
            return;
        }
        audio_in::Edge::Save(dir) => {
            let (b, d) = (app.clone(), app.clone());
            let saved = move |clip| {
                mind_esc(&d, None);
                audio_in::save_clip(&dir, clip);
            };
            audio_in::press(device, move || mind_esc(&b, None), |_| {}, saved)
        }
        audio_in::Edge::Send => {
            // He will answer aloud: his voice is loaded while the owner
            // talks, so the first sentence isn't kept waiting for it.
            if companion::current(true).speaks_back() && kokoro_tts::installed() {
                kokoro_tts::warm_in_background();
            }
            let (h, k, m) = (app.clone(), app.clone(), app.clone());
            // A press that is AlreadyHeld leaves a gap: no outcome comes for it.
            let press = PRESSES.fetch_add(1, Ordering::SeqCst) + 1;
            // Told from the ears' thread, before it opens the microphone, so
            // his page hears it before whatever the clip comes to.
            let listening = move || {
                let _ = h.emit_to(OVERLAY_LABEL, PTT_LISTENING_EVENT, ptt_listening_payload(press));
                mind_esc(&h, Some(press));
            };
            // Each level as it is measured, on the same thread: after the
            // listening, and before the clip's outcome.
            let level = move |l: f32| {
                let _ = m.emit_to(OVERLAY_LABEL, PTT_LEVEL_EVENT, ptt_level_payload(press, l));
            };
            audio_in::press(device, listening, level, move |clip| clip_heard(&k, press, clip))
        }
    };
    match outcome {
        audio_in::Pressed::Started => tracing::info!("push-to-talk: pressed"),
        audio_in::Pressed::AlreadyHeld => tracing::debug!("push-to-talk: pressed again while held"),
        audio_in::Pressed::StartedAfterALostRelease => {
            tracing::warn!("push-to-talk: pressed, though it was never let go; listening anew");
        }
        audio_in::Pressed::Failed(e) => tracing::warn!("push-to-talk: {e}"),
        audio_in::Pressed::Muted => tracing::debug!("push-to-talk: muted as it was pressed; nothing opens"),
    }
}

/// Esc made Fritz's while his ears are at it, and let go of once they
/// aren't and it is up: asked as they begin, as push-to-talk is let go of
/// (by its key, moved, or muted), as a clip ends, whatever it came to, and
/// as Esc comes up. Each looks only as its turn comes, so the last one
/// leaves it right, however quick the presses. `press`: his page is told that Esc throws that
/// one away, if it does. On a worker: the plugin waits on the main thread.
fn mind_esc(app: &AppHandle, press: Option<u64>) {
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let his = hotkeys::hold_esc(&app, audio_in::listening);
        if let Some(press) = press.filter(|_| his) {
            let _ = app.emit_to(OVERLAY_LABEL, PTT_ESC_EVENT, ptt_listening_payload(press));
        }
    });
}

/// Push-to-talk's letter made Fritz's while it is down, whatever is left of
/// its modifiers, and every app's again once it is up (`hotkeys::hold_letter`).
/// On a worker: the plugin waits on the main thread.
fn mind_letter(app: &AppHandle) {
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || hotkeys::hold_letter(&app));
}

/// One mute or unmute at a time, so the ears, the setting and the key end
/// as the last one asked.
static MUTING: Mutex<()> = Mutex::new(());

/// Mute push-to-talk, or unmute it (Microphone off, the tray's or Settings
/// › Voice's). His ears are told first (muting lets go of a held press, and
/// a press opens nothing from then on), then it is saved, then its key let
/// go of, so other apps get the chord, or taken from Windows again; only then is
/// every window told, so one that asks which keys are held hears it as it
/// now is. On a worker: the plugin waits on the main thread, where the
/// tray's click arrives.
pub(crate) fn set_muted(app: &AppHandle, on: bool) {
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _one = MUTING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if audio_in::set_muted(on) {
            tracing::info!("push-to-talk muted while held: let go");
            mind_esc(&app, None);
        }
        let (_, after) = settings::update(|s| s.audio.muted = on);
        let key = hotkeys::mute(&app, on);
        tracing::info!(muted = on, key = key.as_deref().unwrap_or("none"), "push-to-talk's mute");
        if let Err(e) = app.emit(SETTINGS_EVENT, &after) {
            tracing::warn!(error = %e, "couldn't tell the windows push-to-talk was muted or unmuted");
        }
        let h = app.clone();
        let _ = app.run_on_main_thread(move || tray::retick(&h));
    });
}

/// Whether a clip would be heard now (`companion::ptt_refusal`). The page's
/// last report, or none yet, which is never online: no token file is read
/// here, inside WM_HOTKEY.
fn ptt_heard(app: &AppHandle) -> Result<(), &'static str> {
    let avatar = overlay_windows::status(app);
    let open = avatar.open && avatar.phase != overlay_machine::PhaseName::Closing;
    let deaf = companion::why_deaf(brain_host::hosting(), HEARS_NEXT.load(Ordering::SeqCst));
    companion::ptt_refusal(&companion::current(true), open, deaf).map_or(Ok(()), Err)
}

/// `{why}`, for `ptt:refused`.
fn ptt_why_payload(why: &str) -> serde_json::Value {
    serde_json::json!({ "why": why })
}

/// `{press}`, for `ptt:listening` and `ptt:esc`.
fn ptt_listening_payload(press: u64) -> serde_json::Value {
    serde_json::json!({ "press": press })
}

/// A level as measured, 0 to 1 (one that is no number as 0), kept to four
/// places.
fn level_on_the_wire(level: f32) -> f64 {
    let level = if level.is_finite() { level.clamp(0.0, 1.0) } else { 0.0 };
    (f64::from(level) * 10_000.0).round() / 10_000.0
}

/// `{press, level}`, for `ptt:level`.
fn ptt_level_payload(press: u64, level: f32) -> serde_json::Value {
    serde_json::json!({ "press": press, "level": level_on_the_wire(level) })
}

/// `{level}`, for `mic:level`.
fn mic_level_payload(level: f32) -> serde_json::Value {
    serde_json::json!({ "level": level_on_the_wire(level) })
}

/// `{press, thrown, why}`, for `ptt:nothing`.
fn ptt_nothing_payload(press: u64, why: &str, thrown: bool) -> serde_json::Value {
    serde_json::json!({ "press": press, "thrown": thrown, "why": why })
}

/// `{id, millis, press, full, heard}`, for `ptt:clip`.
fn ptt_clip_payload(id: u64, millis: u64, press: u64, full: bool, heard: audio_in::Heard) -> serde_json::Value {
    serde_json::json!({ "id": id, "millis": millis, "press": press, "full": full, "heard": heard })
}

/// What press `press`'s clip came to (the ears' thread): one long enough
/// waits for his page, which is told; anything else is told as nothing.
fn clip_heard(app: &AppHandle, press: u64, result: Result<audio_in::Captured, String>) {
    mind_esc(app, None);
    let came_to = |why: &str, thrown: bool| {
        if let Err(e) = app.emit_to(OVERLAY_LABEL, PTT_NOTHING_EVENT, ptt_nothing_payload(press, why, thrown)) {
            tracing::warn!("push-to-talk: couldn't tell his window: {e}");
        }
    };
    let nothing = |why: &str| came_to(why, false);
    let clip = match result {
        Ok(clip) => clip,
        Err(e) => {
            tracing::warn!("push-to-talk: {e}");
            nothing(&e);
            return;
        }
    };
    if clip.ended == audio_in::Ended::ThrownAway {
        came_to(THROWN_AWAY, true);
        return;
    }
    let what = audio_in::describe(&clip);
    if !clip.long_enough() {
        tracing::info!("push-to-talk: {what}; not sent");
        let kept_from_us = windows_ext::front_runs_above_us();
        if kept_from_us {
            tracing::info!("push-to-talk: the app in front runs with more rights than this one, which hides the key's coming up");
        }
        nothing(if kept_from_us { CUT_SHORT } else { TOO_SHORT });
        return;
    }
    let (millis, full, heard) = (clip.millis(), clip.ended == audio_in::Ended::Full, audio_in::Heard::by(clip.peak));
    let (id, dropped) = audio_in::hold_for_page(clip.pcm);
    if dropped {
        tracing::warn!("push-to-talk: a clip his window never took was dropped");
    }
    match app.emit_to(OVERLAY_LABEL, PTT_CLIP_EVENT, ptt_clip_payload(id, millis, press, full, heard)) {
        Ok(()) => tracing::info!(id, "push-to-talk: {what}; waiting for his window"),
        Err(e) => {
            let _ = audio_in::take_for_page(id);
            tracing::warn!("push-to-talk: {what}; couldn't reach his window: {e}");
        }
    }
}

fn init_logging() {
    let dir = data_dir().join("logs");
    let _ = std::fs::create_dir_all(&dir);
    // One session's log: started fresh each run.
    let Ok(file) = File::create(dir.join("fritz.log")) else {
        return;
    };
    let level = if cfg!(debug_assertions) {
        tracing::Level::DEBUG
    } else {
        tracing::Level::INFO
    };
    let _ = tracing_subscriber::fmt()
        .with_writer(Mutex::new(file))
        .with_ansi(false)
        .with_max_level(level)
        .try_init();
}

#[tauri::command]
async fn avatar_handshake(
    app: AppHandle,
    instance: u32,
    stage: String,
) -> Result<OverlayStatus, String> {
    let stage = HandshakeStage::parse(&stage).ok_or_else(|| BAD_STAGE.to_owned())?;
    Ok(overlay_windows::handshake(&app, instance, stage))
}

#[tauri::command]
async fn avatar_beat(app: AppHandle, instance: u32, gen: u32) {
    overlay_windows::alive(&app, instance, gen);
}

#[tauri::command]
async fn set_avatar_mode(app: AppHandle, mode: String) -> Result<OverlayStatus, String> {
    let req = ModeRequest::parse(&mode).ok_or_else(|| Refusal::BadMode.message().to_owned())?;
    if req == ModeRequest::Arrange {
        tour_host::stop(&app, Stop::Arrange);
    }
    let status = overlay_windows::set_mode(&app, req);
    let h = app.clone();
    let _ = app.run_on_main_thread(move || tray::refresh(&h));
    status
}

#[tauri::command]
async fn avatar_status(app: AppHandle) -> OverlayStatus {
    overlay_windows::status(&app)
}

/// His page asks to go to a card (plan 18, M7): granted, he is to vanish;
/// refused, why, and he does it where he stands.
#[tauri::command]
async fn avatar_visit(
    app: AppHandle,
    webview: tauri::Webview,
    instance: u32,
    card: String,
) -> Result<OverlayStatus, visit::Refused> {
    from_the_avatar(webview.label())?;
    overlay_windows::visit(app, instance, card).await
}

/// His page says he has vanished for a visit to a card, or is shown again
/// (plan 18, M7). Stepped on the main thread with the visit's other inputs.
#[tauri::command]
async fn avatar_presence(
    app: AppHandle,
    webview: tauri::Webview,
    instance: u32,
    gen: u32,
    shown: bool,
) -> Result<OverlayStatus, String> {
    from_the_avatar(webview.label())?;
    overlay_windows::presence(app, instance, gen, shown).await
}

/// What his page's tool placed on `card` shows there now: he has just laid
/// it down, or isn't going to (plan 22, R28). The card is rung if it is on
/// show; the answer is whether a window hides it, which he then says.
#[tauri::command]
async fn avatar_placed(app: AppHandle, webview: tauri::Webview, instance: u32, card: String) -> Result<bool, String> {
    from_the_avatar(webview.label())?;
    his_page_now(&app, instance)?;
    let card = study::card_named(&card).ok_or_else(|| format!("there is no card {card:?}"))?;
    Ok(study::placed(&app, card))
}

/// Give a tour (plan 20): Settings › Fritz's row, and the first run's
/// *Show me* once he is on screen. `carry_on`, from where the last one
/// stopped (plan 22, R30).
#[tauri::command]
async fn tour_start(app: AppHandle, webview: tauri::Webview, carry_on: bool) -> Result<(), String> {
    from_the_control(webview.label())?;
    tour_host::start(&app, carry_on)
}

/// Where the last tour stopped, and why, for the row that offers it.
#[tauri::command]
async fn tour_left(webview: tauri::Webview) -> Result<tour_host::LeftStatus, String> {
    from_the_control(webview.label())?;
    Ok(tour_host::left_status())
}

/// His figure is shown in Settings › Model and in the tour's Up close.
fn looks_at_him(label: &str) -> Result<(), String> {
    if label == CONTROL_LABEL || label == tour_panel::LABEL {
        Ok(())
    } else {
        Err(format!("only Fritz's Settings or the tour's panel may do that, not {label:?}"))
    }
}

/// The tour panel's commands are its own.
fn from_the_tour(label: &str) -> Result<(), String> {
    if label == tour_panel::LABEL {
        Ok(())
    } else {
        Err(format!("only the tour's panel may do that, not {label:?}"))
    }
}

/// Where the tour stands, for its panel's page (plan 20, T3).
#[tauri::command]
async fn tour_status(webview: tauri::Webview) -> Result<tour_host::PanelStatus, String> {
    from_the_tour(webview.label())?;
    Ok(tour_host::panel_status())
}

/// The panel's buttons and keys: `what` is next, back, pause, resume or
/// stop; or go, to step `step` (a dot, or Try again).
#[tauri::command]
async fn tour_press(app: AppHandle, webview: tauri::Webview, what: String, step: Option<usize>) -> Result<(), String> {
    from_the_tour(webview.label())?;
    tour_host::press(&app, &what, step)
}

/// The panel's sound toggle: kept as `tour.spoken`, then his page and the
/// panel told.
#[tauri::command]
async fn tour_sound(app: AppHandle, webview: tauri::Webview, on: bool) -> Result<(), String> {
    from_the_tour(webview.label())?;
    change_setting(&app, "tour.spoken", serde_json::Value::Bool(on))?;
    tour_host::sound_set(&app);
    Ok(())
}

/// His window as it is now: a page left from one since closed is not his.
fn his_page_now(app: &AppHandle, instance: u32) -> Result<(), String> {
    if overlay_windows::status(app).instance == instance {
        Ok(())
    } else {
        Err(format!("window {instance} isn't his now"))
    }
}

/// His page has done a step of the tour, the one it was handed as `turn`.
#[tauri::command]
async fn avatar_tour_step_done(app: AppHandle, webview: tauri::Webview, instance: u32, turn: u32) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    his_page_now(&app, instance)?;
    tour_host::step(&app, tour::Input::StepDone { turn });
    Ok(())
}

/// His page says what step turn `turn` shows now (plan 20, T4): the card it
/// rings, why it falls back, if it does, and how long it lasts.
#[tauri::command]
async fn avatar_tour_shows(
    app: AppHandle,
    webview: tauri::Webview,
    instance: u32,
    turn: u32,
    card: Option<String>,
    fallback: Option<visit::Why>,
    lasts_ms: u32,
) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    his_page_now(&app, instance)?;
    tour_host::shows(&app, turn, card.as_deref(), fallback, lasts_ms)
}

/// His page stops the tour, for what only it hears of: a turn asked at the
/// desk, or a reminder come due.
#[tauri::command]
async fn avatar_tour_stop(app: AppHandle, webview: tauri::Webview, instance: u32, why: String) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    his_page_now(&app, instance)?;
    let why = Stop::from_page(&why).ok_or_else(|| "his page can stop the tour only for a turn or a reminder".to_owned())?;
    tour_host::stop(&app, why);
    Ok(())
}

/// His page has vanished him at the tour's end: he is hidden again.
#[tauri::command]
async fn avatar_tour_gone(app: AppHandle, webview: tauri::Webview, instance: u32) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    his_page_now(&app, instance)?;
    tour_host::gone(&app);
    Ok(())
}

/// His page sends him home from a card: he has vanished there, or a new
/// turn began.
#[tauri::command]
async fn avatar_visit_home(
    app: AppHandle,
    webview: tauri::Webview,
    instance: u32,
    gen: u32,
) -> Result<OverlayStatus, String> {
    from_the_avatar(webview.label())?;
    overlay_windows::visit_home(app, instance, gen).await
}

/// The owner's own model, as raw bytes; an error ("none") when there is
/// none, and the page wears his own body, which it ships with. Which
/// file it was is kept for the page's report that follows (`HANDED`).
#[tauri::command]
async fn avatar_vrm() -> Result<tauri::ipc::Response, String> {
    let path = model_path(&settings::get());
    let file = ModelFile { stamp: stamp(&path), path };
    *HANDED.lock().unwrap_or_else(|e| e.into_inner()) = Some(file.clone());
    owners_model(&file).map(tauri::ipc::Response::new)
}

/// The same bytes for Settings › Model, which has him to turn round, and
/// for the tour's Up close. Not kept as handed over: what they look at isn't
/// what he wears.
#[tauri::command]
async fn model_bytes(webview: tauri::Webview) -> Result<tauri::ipc::Response, String> {
    looks_at_him(webview.label())?;
    let path = model_path(&settings::get());
    owners_model(&ModelFile { stamp: stamp(&path), path }).map(tauri::ipc::Response::new)
}

/// The owner's model's bytes, or "none" when there is no file, or why they
/// can't be had.
fn owners_model(file: &ModelFile) -> Result<Vec<u8>, String> {
    let size = file.stamp.ok_or_else(|| "none".to_owned())?.len;
    if size > MAX_VRM_BYTES {
        return Err(format!("{} is larger than {MAX_VRM_BYTES} bytes", file.path.display()));
    }
    std::fs::read(&file.path).map_err(|e| e.to_string())
}

#[tauri::command]
async fn get_settings() -> Settings {
    settings::get()
}

/// Whether what is changed in Settings outlasts him (settings.rs). Settings'
/// alone, as it is the one that says so.
#[tauri::command]
async fn settings_kept(webview: tauri::Webview) -> Result<settings::Keeping, String> {
    from_the_control(webview.label())?;
    Ok(settings::keeping())
}

/// His first day here, for Settings › About (settings.rs): in seconds since
/// 1970, or nothing where it can't be told.
#[tauri::command]
async fn first_day(webview: tauri::Webview) -> Result<Option<u64>, String> {
    from_the_control(webview.label())?;
    Ok(settings::first_day())
}

/// Settings › Fritz › *Start with Windows*: whether he does, and the exe the
/// Startup folder's shortcut starts (autostart.rs). On a worker: reading a
/// shortcut is COM's work. No window reads `autostart` from the settings;
/// they ask this.
#[tauri::command]
async fn autostart_status() -> Result<autostart::Status, String> {
    tauri::async_runtime::spawn_blocking(autostart::status).await.map_err(|e| e.to_string())?
}

/// Start with Windows, or stop: the shortcut made or deleted, and the
/// choice remembered for upgrades (autostart.rs). Only Fritz's Settings.
#[tauri::command]
async fn set_autostart(webview: tauri::Webview, on: bool) -> Result<autostart::Status, String> {
    from_the_control(webview.label())?;
    let status = tauri::async_runtime::spawn_blocking(move || autostart::set(on))
        .await
        .map_err(|e| e.to_string())??;
    tracing::info!(on, state = ?status.state, "start with Windows");
    Ok(status)
}

/// Settings › Voice: whether his voice is in his folder (the files
/// kokoro_tts checks: nothing is hashed or loaded), and how a fetch stands
/// (voice_fetch.rs).
#[tauri::command]
async fn voice_status() -> voice_fetch::Status {
    voice_fetch::fetches().status(&kokoro_tts::dir())
}

/// Settings › Voice's *Fetch his voice*: his voice's files fetched into his
/// folder on a thread of its own, each checked against its pin before it is
/// kept (voice_fetch.rs). Settings hears how it goes; once he can speak
/// where he couldn't, and has finished what he is saying here, the avatar's
/// page is told to ask again, so the link offers to voice his answers: it is
/// made anew for that, and an answer under way would be lost with the old
/// one. Only Fritz's Settings.
#[tauri::command]
async fn fetch_voice(app: AppHandle, webview: tauri::Webview) -> Result<voice_fetch::Status, String> {
    from_the_control(webview.label())?;
    let pins = voice_fetch::pins()?.clone();
    let tell = app.clone();
    let status = voice_fetch::fetches().start(
        &kokoro_tts::dir(),
        pins,
        voice_fetch::winhttp(voice_fetch::USER_AGENT),
        move |s| {
            let _ = tell.emit_to(CONTROL_LABEL, voice_fetch::STATUS_EVENT, s);
            taskbar::fill(&tell, taskbar::What::Voice, s.fetching.as_ref().map(voice_fetch::Progress::at));
        },
        move |speaks| {
            if speaks {
                once_he_is_done();
                let _ = app.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ());
            }
        },
    )?;
    tracing::info!("voice: fetching");
    Ok(status)
}

/// Settings › Voice's *Hear him*: a line of his in `voice`, one of his
/// presets, whichever he speaks in now: the samples, as `tts_synthesize`
/// gives them, for Settings to play. Only Fritz's Settings.
#[tauri::command]
async fn hear_voice(webview: tauri::Webview, voice: String) -> Result<tauri::ipc::Response, String> {
    from_the_control(webview.label())?;
    if !kokoro_tts::is_preset(&voice) {
        return Err(format!("he has no voice called {:?}", printable(&voice, 40)));
    }
    spoken(kokoro_tts::AUDITION.to_owned(), voice).await
}

/// Settings › Voice: the microphones Windows has now, by name. None is
/// opened. Only Fritz's Settings.
#[tauri::command]
async fn microphones(webview: tauri::Webview) -> Result<audio_in::Microphones, String> {
    from_the_control(webview.label())?;
    waiting(audio_in::microphones).await
}

/// Settings › Voice's *Try it*: the microphone push-to-talk would open,
/// opened for ten seconds at most, or until `stop_trying`, push-to-talk
/// pressed or muted, or Settings put away. Settings is told how loud it
/// hears the owner as it goes, and the answer is how well: nothing it hears
/// is kept, or sent. Only Fritz's Settings, and not as he quits.
#[tauri::command]
async fn try_microphone(app: AppHandle, webview: tauri::Webview) -> Result<audio_in::Tried, String> {
    from_the_control(webview.label())?;
    if quitting() {
        return Err("He is on his way out.".to_owned());
    }
    let device = settings::get().audio.input_device;
    let level = move |l: f32| {
        let _ = app.emit_to(CONTROL_LABEL, MIC_LEVEL_EVENT, mic_level_payload(l));
    };
    let tried = waiting(move || audio_in::try_out(device, level)).await.inspect_err(|e| tracing::warn!("the microphone couldn't be tried: {e}"))?;
    tracing::info!(heard = ?tried.heard, "the microphone was tried");
    Ok(tried)
}

/// Settings › Voice's *Stop*, or Settings put away: the try is over.
#[tauri::command]
async fn stop_trying(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    audio_in::stop_trying();
    Ok(())
}

/// Settings › Voice's *Microphone off*, the tray's own: every window hears
/// it by the setting once it is done. Only Fritz's Settings.
#[tauri::command]
async fn mute_microphone(app: AppHandle, webview: tauri::Webview, on: bool) -> Result<(), String> {
    from_the_control(webview.label())?;
    set_muted(&app, on);
    Ok(())
}

/// Settings › Voice: whether the brain Fritz runs can hear, and how a fetch
/// stands (hearing.rs). Only Fritz's Settings, as the one below.
#[tauri::command]
async fn hearing_status(webview: tauri::Webview) -> Result<hearing::Status, String> {
    from_the_control(webview.label())?;
    hearing::status(&brain_host::home())
}

/// Settings › Voice's *Let him hear you*: what his brain hears with, fetched
/// as his voice is. Once he can hear where he couldn't, and has finished
/// what he is saying here, his brain starts again with it. One the owner
/// runs has its own.
#[tauri::command]
async fn fetch_hearing(app: AppHandle, webview: tauri::Webview) -> Result<hearing::Status, String> {
    from_the_control(webview.label())?;
    if !brain_host::hosting() {
        return Err("it is for the brain Fritz runs, and he runs none".to_owned());
    }
    let status = hearing::start(
        &brain_host::home(),
        voice_fetch::winhttp(hearing::USER_AGENT),
        move |s| {
            let _ = app.emit_to(CONTROL_LABEL, hearing::STATUS_EVENT, s);
            taskbar::fill(&app, taskbar::What::Hearing, s.fetching.as_ref().map(voice_fetch::Progress::at));
        },
        |hears| {
            if hears {
                HEARS_NEXT.store(true, Ordering::SeqCst);
                once_he_is_done();
                let _ = brain_host::restart();
                HEARS_NEXT.store(false, Ordering::SeqCst);
            }
        },
    )?;
    tracing::info!("his hearing: fetching");
    Ok(status)
}

/// Settings › Google: whether the brain Fritz runs has what he reads Google
/// with, and how a fetch stands (google_parts.rs). Only Fritz's Settings.
#[tauri::command]
async fn google_parts_status(webview: tauri::Webview) -> Result<google_parts::Status, String> {
    from_the_control(webview.label())?;
    google_parts::status(&brain_host::home())
}

/// Settings › Google's *Fetch them*: what his brain reads Google with,
/// fetched as his hearing is. He reads it as he starts, with the rest of
/// Google's settings, so he isn't started again here: Settings leaves that
/// to the owner, as it could cut short an answer on Discord. One the owner
/// runs has its own.
#[tauri::command]
async fn fetch_google_parts(app: AppHandle, webview: tauri::Webview) -> Result<google_parts::Status, String> {
    from_the_control(webview.label())?;
    if !brain_host::hosting() {
        return Err("it is for the brain Fritz runs, and he runs none".to_owned());
    }
    let status = google_parts::start(&brain_host::home(), voice_fetch::winhttp(google_parts::USER_AGENT), move |s| {
        let _ = app.emit_to(CONTROL_LABEL, google_parts::STATUS_EVENT, s);
        taskbar::fill(&app, taskbar::What::Google, s.fetching.as_ref().map(voice_fetch::Progress::at));
    })?;
    tracing::info!("his Google parts: fetching");
    Ok(status)
}

/// Settings › Google's *Stop*: the fetch of his Google parts ends at its
/// next piece, keeping what it has whole. What it answers is the status as
/// it is asked; its end is told as a fetch's is.
#[tauri::command]
async fn stop_google_parts(webview: tauri::Webview) -> Result<google_parts::Status, String> {
    from_the_control(webview.label())?;
    google_parts::stop(&brain_host::home())
}

/// Settings › Google's *Remove*: what his brain reads Google with, deleted,
/// unless it is being fetched. One the owner runs has its own.
#[tauri::command]
async fn remove_google_parts(webview: tauri::Webview) -> Result<google_parts::Status, String> {
    from_the_control(webview.label())?;
    waiting(|| google_parts::remove(&brain_host::home())).await
}

/// Settings › Plex: whether this copy has the cinema, whether it is switched
/// on and how it runs (cinema_host.rs). Only Fritz's Settings.
#[tauri::command]
async fn cinema_status(webview: tauri::Webview) -> Result<cinema_host::Stands, String> {
    from_the_control(webview.label())?;
    once_looked_for(cinema_host::status).await
}

/// Settings › Plex's *The cinema*, switched on or off. Off, whatever goes on
/// there ends.
#[tauri::command]
async fn set_cinema_on(webview: tauri::Webview, on: bool) -> Result<cinema_host::Stands, String> {
    from_the_control(webview.label())?;
    cinema_host::set_on(on)?;
    tracing::info!(on, "the cinema is switched");
    Ok(cinema_host::status())
}

/// What the brain is told of the cinema by the avatar's page, which has the
/// line to him: their word is in it, so no other window may have it.
#[tauri::command]
async fn cinema_here(webview: tauri::Webview) -> Result<cinema_host::Here, String> {
    from_the_avatar(webview.label())?;
    waiting(|| Ok(cinema_host::here())).await
}

/// Settings › Plex: whether the cinema has its converter, and how a fetch
/// stands (converter.rs). Only Fritz's Settings.
#[tauri::command]
async fn converter_status(webview: tauri::Webview) -> Result<converter::Status, String> {
    from_the_control(webview.label())?;
    Ok(converter::status(&brain_host::home(), cinema_host::wanted()))
}

/// Settings › Plex's *Fetch it*, on the converter's row: ffmpeg, from its
/// maker. The cinema looks for it each time a film is to be cut, so nothing
/// is started again.
#[tauri::command]
async fn fetch_converter(app: AppHandle, webview: tauri::Webview) -> Result<converter::Status, String> {
    from_the_control(webview.label())?;
    if !cinema_host::wanted() {
        return Err("it is for the cinema, and that is off".to_owned());
    }
    let status = converter::start(&brain_host::home(), voice_fetch::winhttp(converter::USER_AGENT), move |s| {
        let _ = app.emit_to(CONTROL_LABEL, converter::STATUS_EVENT, s);
        taskbar::fill(&app, taskbar::What::Converter, s.fetching.as_ref().map(voice_fetch::Progress::at));
        if s.fetching.is_none() {
            cinema_host::changed();
        }
    })?;
    tracing::info!("the converter: fetching");
    Ok(status)
}

/// Settings › Plex's *Stop*: the fetch of the converter ends at its next
/// piece, and its end is told as a fetch's is.
#[tauri::command]
async fn stop_converter(webview: tauri::Webview) -> Result<converter::Status, String> {
    from_the_control(webview.label())?;
    Ok(converter::stop(&brain_host::home(), cinema_host::wanted()))
}

/// Settings › Plex's *Remove*: the converter deleted, unless it is being
/// fetched, or cuts a film.
#[tauri::command]
async fn remove_converter(webview: tauri::Webview) -> Result<converter::Status, String> {
    from_the_control(webview.label())?;
    let status = waiting(|| converter::remove(&brain_host::home(), cinema_host::wanted())).await?;
    cinema_host::changed();
    Ok(status)
}

/// Settings › Plex: whether the cinema's door has its web server, how a fetch
/// stands, and whether a newer one is out, which is asked for about once a day
/// (web_server.rs). Only Fritz's Settings.
#[tauri::command]
async fn web_server_status(app: AppHandle, webview: tauri::Webview) -> Result<web_server::Status, String> {
    from_the_control(webview.label())?;
    let wanted = cinema_door::wanted();
    if wanted {
        web_server::look(&brain_host::home(), voice_fetch::winhttp(web_server::USER_AGENT), move |s| {
            let _ = app.emit_to(CONTROL_LABEL, web_server::STATUS_EVENT, s);
        });
    }
    Ok(web_server::status(&brain_host::home(), wanted))
}

/// Settings › Plex's *Fetch it*, on the web server's row: Caddy, from its
/// makers. A door that is open keeps the one it has until the next evening.
#[tauri::command]
async fn fetch_web_server(app: AppHandle, webview: tauri::Webview) -> Result<web_server::Status, String> {
    from_the_control(webview.label())?;
    if !cinema_door::wanted() {
        return Err("it is for the cinema, and that is off".to_owned());
    }
    let status = web_server::start(&brain_host::home(), voice_fetch::winhttp(web_server::USER_AGENT), move |s| {
        let _ = app.emit_to(CONTROL_LABEL, web_server::STATUS_EVENT, s);
        taskbar::fill(&app, taskbar::What::WebServer, s.fetching.as_ref().map(voice_fetch::Progress::at));
        if s.fetching.is_none() {
            cinema_door::look();
        }
    })?;
    tracing::info!("the web server: fetching");
    Ok(status)
}

/// Settings › Plex's *Stop*: the fetch of the web server ends at its next
/// piece, and its end is told as a fetch's is.
#[tauri::command]
async fn stop_web_server(webview: tauri::Webview) -> Result<web_server::Status, String> {
    from_the_control(webview.label())?;
    Ok(web_server::stop(&brain_host::home(), cinema_door::wanted()))
}

/// Settings › Plex's *Remove*: the web server deleted, unless it is being
/// fetched, or runs.
#[tauri::command]
async fn remove_web_server(webview: tauri::Webview) -> Result<web_server::Status, String> {
    from_the_control(webview.label())?;
    let status = waiting(|| web_server::remove(&brain_host::home(), cinema_door::wanted())).await?;
    cinema_door::look();
    Ok(status)
}

/// Settings › Plex: how the cinema's door stands (cinema_door.rs). This PC's
/// address at home is in it, for the owner to give to their router, so only
/// Fritz's Settings has it.
#[tauri::command]
async fn door_status(webview: tauri::Webview) -> Result<cinema_door::Status, String> {
    from_the_control(webview.label())?;
    waiting(|| Ok(cinema_door::status())).await
}

/// Settings › Plex: what the cinema's links are called by, and the key that
/// has that name led here. No key given leaves the one there is, and an empty
/// one forgets it; none is ever answered.
#[tauri::command]
async fn set_door_name(webview: tauri::Webview, name: String, key: Option<String>) -> Result<cinema_door::Status, String> {
    from_the_control(webview.label())?;
    waiting(move || {
        let name = door_name::read(&name)?;
        cinema_door::may_be_called(&name)?;
        if let Some(key) = key {
            door_name::keep_key(&brain_host::home(), &key)?;
        }
        settings::update(|s| s.cinema.name = name);
        cinema_door::named();
        Ok(cinema_door::status())
    })
    .await
}

/// Settings › Plex: Windows' rule that lets callers in at the cinema's door,
/// made or taken away. Windows asks the owner first (door_rule.rs).
#[tauri::command]
async fn set_door_rule(webview: tauri::Webview, there: bool) -> Result<cinema_door::Status, String> {
    from_the_control(webview.label())?;
    waiting(move || {
        door_rule::ask(there)?;
        cinema_door::look();
        Ok(cinema_door::status())
    })
    .await
}

/// Settings › Plex's *Try the door*: it opens for a few minutes, or closes.
#[tauri::command]
async fn try_door(webview: tauri::Webview, on: bool) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(move || cinema_door::try_it(on)).await
}

/// Settings › Google: the client the owner made, and the address he reads,
/// as the settings of the brain beside him have them (google.rs); the
/// secret by its last four characters alone.
#[tauri::command]
async fn google_client(webview: tauri::Webview) -> Result<google::Client, String> {
    from_the_control(webview.label())?;
    brain_host::pack().ok_or(brain_host::NO_PACK)?;
    waiting(|| google::client(&brain_host::home())).await
}

/// Settings › Google's *Save*: the client and address into the settings of
/// the brain beside him, which he reads as he starts. `secret` None keeps
/// the one there.
#[tauri::command]
async fn set_google_client(
    webview: tauri::Webview,
    id: String,
    secret: Option<String>,
    address: String,
) -> Result<google::Client, String> {
    from_the_control(webview.label())?;
    brain_host::pack().ok_or(brain_host::NO_PACK)?;
    let desk = settings::peek(|s| s.brain.client_id.clone());
    waiting(move || google::set_client(&brain_host::home(), &desk, &id, secret.as_deref(), &address)).await
}

/// Settings › Google: whether the brain beside him is signed in to Google
/// (google_mcp.py's status, asked again once his settings change), whether
/// he reads it as he starts, and how a sign-in stands (google_account.rs).
#[tauri::command]
async fn google_account(webview: tauri::Webview) -> Result<google_account::Account, String> {
    from_the_control(webview.label())?;
    let accounts = google_account::get()?;
    waiting(move || accounts.account()).await
}

/// Settings › Google's *Sign in*, for the brain Fritz runs: Google's page
/// opened in the owner's browser, and its end told as it comes. It turns
/// the switch on, and doesn't start him again: he reads it at the restart
/// Settings leaves to the owner.
#[tauri::command]
async fn sign_in_to_google(app: AppHandle, webview: tauri::Webview) -> Result<google_account::Account, String> {
    from_the_control(webview.label())?;
    if !brain_host::hosting() {
        return Err("it is for the brain Fritz runs, and he runs none".to_owned());
    }
    google_account::get()?.sign_in(move |a| {
        let _ = app.emit_to(CONTROL_LABEL, google_account::SIGN_IN_EVENT, a);
    })
}

/// Settings › Google's *Open it again*: the sign-in's page on Google.
#[tauri::command]
async fn open_google_sign_in(webview: tauri::Webview) -> Result<google_account::Account, String> {
    from_the_control(webview.label())?;
    let accounts = google_account::get()?;
    waiting(move || accounts.open_again()).await
}

/// Settings › Google's *Stop*: the sign-in ends, failing nothing, and says
/// so as it does.
#[tauri::command]
async fn stop_google_sign_in(webview: tauri::Webview) -> Result<google_account::Account, String> {
    from_the_control(webview.label())?;
    google_account::get()?.stop_sign_in()
}

/// Settings › Google's switch: whether he reads Google as he starts.
#[tauri::command]
async fn set_google_enabled(webview: tauri::Webview, on: bool) -> Result<google_account::Account, String> {
    from_the_control(webview.label())?;
    let accounts = google_account::get()?;
    waiting(move || accounts.set_enabled(on)).await
}

/// Settings › Google's *Forget*: his tokens taken back from Google and
/// deleted, and the switch off; with `client_too`, his client and address
/// emptied as well.
#[tauri::command]
async fn forget_google(webview: tauri::Webview, client_too: bool) -> Result<google_account::Account, String> {
    from_the_control(webview.label())?;
    let accounts = google_account::get()?;
    waiting(move || accounts.forget(client_too)).await
}

/// Whether the brain Fritz runs has what it hears with, and waits to start
/// again with it.
static HEARS_NEXT: AtomicBool = AtomicBool::new(false);

/// Wait until he isn't listening, thinking or speaking here, for five
/// minutes at most: of an answer on Discord the desk knows nothing. Not on
/// the main thread.
fn once_he_is_done() {
    let since = std::time::Instant::now();
    while ANSWERING.load(Ordering::SeqCst) && since.elapsed() < Duration::from_secs(300) {
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Settings › About: whether there is a newer version of him, and how far
/// putting it in is (updates.rs).
#[tauri::command]
async fn update_status(webview: tauri::Webview) -> Result<updates::Status, String> {
    from_the_control(webview.label())?;
    Ok(updates::status())
}

/// Settings › About's *Look now*: GitHub is asked. How it went is in the
/// answer. Only Fritz's Settings, as the one below.
#[tauri::command]
async fn look_for_update(webview: tauri::Webview) -> Result<updates::Status, String> {
    from_the_control(webview.label())?;
    waiting(|| {
        let updates = updates::get()?;
        let _ = updates.look(true);
        Ok(updates.status())
    })
    .await
}

/// *Update to …*: the newer version fetched, and no more. He carries on.
#[tauri::command]
async fn fetch_update(webview: tauri::Webview) -> Result<updates::Status, String> {
    from_the_control(webview.label())?;
    updates::get()?.fetch()
}

/// *Cancel*: no more of fetching it, or of waiting to restart for it.
#[tauri::command]
async fn stop_update(webview: tauri::Webview) -> Result<updates::Status, String> {
    from_the_control(webview.label())?;
    updates::get()?.stop()
}

/// *Restart now*: once he has finished what he is saying, Fritz gone as from
/// the tray, with the newer version's installer let go on as the last thing
/// he does, which starts him again.
#[tauri::command]
async fn update_fritz(app: AppHandle, webview: tauri::Webview) -> Result<updates::Status, String> {
    from_the_control(webview.label())?;
    updates::get()?.restart(
        // Quit while he is waited for, with his page gone and silent, it is
        // for `quit` to put in.
        || !ANSWERING.load(Ordering::SeqCst) && !quitting(),
        move |installer| {
            let h = app.clone();
            app.run_on_main_thread(move || leave(&h, "updating", Some(Box::new(move || installer.go())))).map_err(|e| e.to_string())
        },
    )
}

/// Whether he is listening, thinking or speaking, as his page last said.
static ANSWERING: AtomicBool = AtomicBool::new(false);

/// The avatar's page says whether he is in the middle of something, when it
/// changes and as it opens.
#[tauri::command]
async fn avatar_answering(webview: tauri::Webview, on: bool) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    ANSWERING.store(on, Ordering::SeqCst);
    Ok(())
}

/// The avatar's page says whether there is anything for Never mind to stop
/// (a turn, his voice, a bubble standing), when it changes and as it opens:
/// his menu's item is on only then (plan 22, R15).
#[tauri::command]
async fn avatar_stoppable(app: AppHandle, webview: tauri::Webview, on: bool) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    tray::stoppable(&app, on);
    Ok(())
}

/// What he can be doing, in a word (src/shared/doing.ts, `DOINGS`): never
/// what he was asked, nor what he says.
const DOINGS: [&str; 4] = ["nothing", "listening", "thinking", "speaking"];
/// Which of them he is, as his page last said.
static DOING: AtomicUsize = AtomicUsize::new(0);
/// Sent to each study scene as he comes to do another: the light round him
/// goes by it (plan 28, F5).
const DOING_EVENT: &str = "wallpaper:doing";

/// The avatar's page says what he is doing, when it changes and as it opens.
#[tauri::command]
async fn avatar_doing(app: AppHandle, webview: tauri::Webview, doing: String) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    let now = DOINGS.iter().position(|d| *d == doing).ok_or_else(|| "he does no such thing".to_owned())?;
    tell_doing(&app, now);
    Ok(())
}

/// The study scenes told that he is doing `DOINGS[now]`, if he wasn't.
fn tell_doing(app: &AppHandle, now: usize) {
    if DOING.swap(now, Ordering::SeqCst) == now {
        return;
    }
    for label in wallpaper::labels() {
        if let Err(e) = app.emit_to(label.as_str(), DOING_EVENT, DOINGS[now]) {
            tracing::warn!(error = %e, "couldn't tell a study scene what he is doing");
        }
    }
}

/// What he is doing: for a study scene that starts after the last
/// `wallpaper:doing`. Only a wallpaper window is answered.
#[tauri::command]
async fn wallpaper_doing(webview: tauri::Webview) -> Result<&'static str, String> {
    if !wallpaper::is_wallpaper(webview.label()) {
        return Err("only the study scene asks that".to_owned());
    }
    Ok(DOINGS[DOING.load(Ordering::SeqCst)])
}

/// Settings › Brain: whether there is a brain for Fritz to run, whether he
/// runs it, and how it stands (brain_host.rs). Only Fritz's Settings: it
/// may hold the last lines that brain printed.
#[tauri::command]
async fn brain_host_status(webview: tauri::Webview) -> Result<brain_host::Status, String> {
    from_the_control(webview.label())?;
    once_looked_for(brain_host::status).await
}

/// Settings › Brain's *Where his brain runs*: on this PC, run by Fritz, or
/// one the owner runs, at the address and with the token saved for it. His
/// page connects to the other one. Only Fritz's Settings.
#[tauri::command]
async fn set_brain_hosted(app: AppHandle, webview: tauri::Webview, on: bool) -> Result<(), String> {
    from_the_control(webview.label())?;
    brain_host::set_hosted(on)?;
    tracing::info!(on, "his brain is run by Fritz");
    let _ = app.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ());
    // Where his brain is changed, even with his window closed (R4).
    tell_link(&app);
    Ok(())
}

/// Settings › Brain's *Restart*, of the brain Fritz runs. Only Fritz's
/// Settings.
#[tauri::command]
async fn restart_brain(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    brain_host::restart()
}

/// Run `work`, which waits (on a program, or on the network), on a thread
/// it may hold up.
async fn waiting<T: Send + 'static, E: From<String> + Send + 'static>(
    work: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> Result<T, E> {
    tauri::async_runtime::spawn_blocking(work)
        .await
        .unwrap_or_else(|e| Err(format!("That didn't come to an end: {e}").into()))
}

/// What turns on whether Fritz runs his brain, for a page: his windows are
/// made before the app is set up, so it may ask before that is known, and
/// would be told that he doesn't. Settings showed the first run for it.
async fn once_looked_for<T: Send + 'static>(ask: impl FnOnce() -> T + Send + 'static) -> Result<T, String> {
    waiting(move || {
        brain_host::once_looked_for();
        Ok(ask())
    })
    .await
}

/// Settings › Brain's *Bring over what he knows* (bring.rs): how it stands.
/// Only Fritz's Settings, as the two below.
#[tauri::command]
async fn bring_status(webview: tauri::Webview) -> Result<bring::Status, String> {
    from_the_control(webview.label())?;
    Ok(brought()?.status())
}

/// Have the owner choose the folder they ran him from, and look at what is
/// there. The page is never asked for a folder, and names none.
#[tauri::command]
async fn look_to_bring(webview: tauri::Webview) -> Result<bring::Status, String> {
    from_the_control(webview.label())?;
    let over = webview.window().hwnd().map_err(|e| e.to_string())?.0 as isize;
    waiting(move || {
        let its = brought()?;
        Ok(match bring::choose_folder(over)? {
            Some(folder) => its.look(&folder),
            None => its.status(),
        })
    })
    .await
}

/// Copy what was found there, for his brain to start with once he has
/// finished what he is saying here. `bring::STATUS_EVENT` says how it goes.
#[tauri::command]
async fn bring_over(app: AppHandle, webview: tauri::Webview) -> Result<bring::Status, String> {
    from_the_control(webview.label())?;
    let status = brought()?.bring(move |s| {
        let _ = app.emit_to(CONTROL_LABEL, bring::STATUS_EVENT, s);
    })?;
    tracing::info!("bringing him over");
    Ok(status)
}

/// What brings him over, for the brain Fritz runs alone.
fn brought() -> Result<&'static bring::Bring, String> {
    if !brain_host::hosting() {
        return Err("It is for the brain Fritz runs, and he runs none.".to_owned());
    }
    bring::get(|| {
        once_he_is_done();
        let _ = brain_host::restart();
    })
}

/// The setup's pages: the graphics card and what suits it, what he is set
/// to think with, how far his models are, and whether he has a bot on
/// Discord. Never its token. Only Fritz's Settings, as all of these.
#[tauri::command]
async fn setup_status(webview: tauri::Webview) -> Result<setup::Status, String> {
    from_the_control(webview.label())?;
    waiting(|| Ok(setup::get()?.status())).await
}

/// Whether Ollama is on this PC, and which of his models it has ready.
#[tauri::command]
async fn setup_ollama(webview: tauri::Webview) -> Result<setup::Ollama, setup::Failed> {
    from_the_control(webview.label())?;
    waiting(|| setup::get()?.ollama()).await
}

/// Have this PC's Ollama hold less of its RAM for old prompts, or no longer
/// (ollama_memory.rs): how that stands then. It is for all that Ollama runs,
/// so only the owner's tick has it.
#[tauri::command]
async fn setup_ollama_memory(webview: tauri::Webview, on: bool) -> Result<ollama_memory::Memory, String> {
    from_the_control(webview.label())?;
    let now = waiting(move || ollama_memory::set(on)).await?;
    tracing::info!(on, now = ?now, "how much Ollama may hold");
    Ok(now)
}

/// Get the models for `mind` ready, with his eyes or not, and have him think
/// with them: how that stands as it begins. `setup::MODELS_EVENT` says the
/// rest.
#[tauri::command]
async fn setup_models(app: AppHandle, webview: tauri::Webview, mind: setup::Mind, pictures: bool) -> Result<setup::Models, String> {
    from_the_control(webview.label())?;
    waiting(move || {
        setup::get()?.get_models(mind, pictures, move |m| {
            let _ = app.emit_to(CONTROL_LABEL, setup::MODELS_EVENT, m);
            taskbar::fill(&app, taskbar::What::Models, m.fetching());
        })
    })
    .await
}

/// Stop getting his models ready.
#[tauri::command]
async fn stop_setup_models(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    setup::get()?.stop_models();
    Ok(())
}

/// Ask Discord whose bot `token` is; without one, whose the one he has is.
/// The token is never logged or answered with.
#[tauri::command]
async fn check_discord(webview: tauri::Webview, token: Option<String>) -> Result<setup::Bot, setup::Failed> {
    from_the_control(webview.label())?;
    waiting(move || setup::get()?.check(token)).await
}

/// Keep the token Discord knew, sealed, and have him be on Discord. `owner`
/// is who his owner is there, by their number: the bot's own without it.
#[tauri::command]
async fn keep_discord(webview: tauri::Webview, owner: Option<String>) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(move || setup::get()?.keep(owner.as_deref())).await
}

/// Forget his bot's token: he is at this desk alone from then on.
#[tauri::command]
async fn forget_discord(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(|| setup::get()?.forget()).await
}

/// Set one of his settings, and start him anew to read it.
#[tauri::command]
async fn setup_choose(webview: tauri::Webview, choice: setup::Choice) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(move || setup::get()?.choose(choice)).await
}

/// The places called `name`, for his weather: Open-Meteo is asked.
#[tauri::command]
async fn find_place(webview: tauri::Webview, name: String) -> Result<Vec<setup::Place>, setup::Failed> {
    from_the_control(webview.label())?;
    waiting(move || setup::get()?.find_place(&name)).await
}

/// Open his settings file, for the rest of what the README's table names.
#[tauri::command]
async fn open_his_settings(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(|| setup::get()?.open_settings_file()).await
}

/// Open his panel in the owner's browser, with the password it asks for on
/// their clipboard: it is made anew at each run of Fritz, and no window is
/// told it.
#[tauri::command]
async fn open_his_panel(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    let window = webview.window().hwnd().map_or(0, |h| h.0 as isize);
    waiting(move || {
        let (url, password) = brain_host::panel().ok_or("His brain isn't running, so there is no panel to open yet.")?;
        clipboard::copy_secret(window, &password)?;
        setup::open(&url)
    })
    .await
}

/// Open the web chat in the owner's browser, with its password on their
/// clipboard, as his panel's is.
#[tauri::command]
async fn open_his_chat(webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    let window = webview.window().hwnd().map_or(0, |h| h.0 as isize);
    waiting(move || {
        let (panel, _) = brain_host::panel().ok_or("His brain isn't running, so there is no web chat to open yet.")?;
        let password = setup::get()?.chat_password().ok_or("The web chat is off: turn it on first.")?;
        clipboard::copy_secret(window, &password)?;
        setup::open(&format!("{panel}chat"))
    })
    .await
}

/// Open one of his pages (the setup's, and About's) in the owner's browser,
/// by its name.
#[tauri::command]
async fn open_page(webview: tauri::Webview, which: String) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(move || setup::open(&setup::address(&which)?)).await
}

/// Whether a brain the owner runs is answering on this PC already.
#[tauri::command]
async fn brain_already_here(webview: tauri::Webview) -> Result<bool, String> {
    from_the_control(webview.label())?;
    waiting(|| Ok(setup::one_here())).await
}

/// Set one setting by its camelCase path, from a window or the tray: every
/// window hears the result, in the order the changes were made, and the
/// tray's Appearance ticks follow a change to the theme (moved in place,
/// never a rebuilt menu: see tray.rs).
pub(crate) fn change_setting(
    app: &AppHandle,
    path: &str,
    value: serde_json::Value,
) -> Result<Settings, String> {
    let announce = |after: &Settings| {
        let _ = app.emit(SETTINGS_EVENT, after);
    };
    // Kept out of screen shares: his windows are told, then it is saved.
    let after = if path == sharing::PATH { sharing::set(app, value, announce)? } else { settings::set(path, value, announce)? };
    tracing::info!(path, "setting changed");
    // A new address may be this PC's or not (R4), even with his window
    // closed.
    if path == "brain.url" {
        tell_link(app);
    }
    // How wide the owner's line is, or what the cinema may take of the disk.
    if path.starts_with("cinema.") {
        cinema_host::changed();
    }
    if tray::follows(path) {
        let handle = app.clone();
        let _ = app.run_on_main_thread(move || tray::retick(&handle));
    }
    if path == text_size::PATH {
        text_size::changed(app);
    }
    if path == updates::ON_QUIT {
        tray::refresh(app);
    }
    // Clicks on him turned off (or on) take the mouse hook out (or put it in).
    hook::poke();
    // The study scene turned on or off, or a new mood for its backdrop.
    wallpaper::poke();
    Ok(after)
}

#[tauri::command]
async fn set_setting(
    app: AppHandle,
    path: String,
    value: serde_json::Value,
) -> Result<Settings, String> {
    window_may_set(&path)?;
    change_setting(&app, &path, value)
}

/// Why a window may not set the hotkeys with `set_setting`.
const HOTKEYS_ELSEWHERE: &str = "Hotkeys are set in Settings › Hotkeys, which binds them as it saves them.";

/// Why a window may not place the widgets with `set_setting`.
const LAYOUT_ELSEWHERE: &str = "The widgets are placed in Settings › Layout, which checks where they go.";

/// What a window may not set by its path: the hotkeys, which `set_hotkey`
/// binds as it saves them (one saved by its path alone would wait for the
/// next start, unchecked); and the widgets' places, which `place_widget`
/// and `unplace_widget` keep on the screen (by its path, a place already
/// saved could be set to anything with the same keys). The shell's own
/// `change_setting` is unaffected.
fn window_may_set(path: &str) -> Result<(), String> {
    let under = |group: &str| path == group || path.strip_prefix(group).is_some_and(|rest| rest.starts_with('.'));
    if under("hotkeys") {
        Err(HOTKEYS_ELSEWHERE.to_owned())
    } else if under("widgetLayout") {
        Err(LAYOUT_ELSEWHERE.to_owned())
    } else {
        Ok(())
    }
}

/// Only the control window (Settings, and its first run) sets hotkeys.
fn from_the_control(label: &str) -> Result<(), String> {
    if label == CONTROL_LABEL {
        Ok(())
    } else {
        Err(format!("only Fritz's Settings may do that, not {label:?}"))
    }
}

/// Set one of Fritz's keys (`prompt`, `arrange`, `park` or `ptt`): checked,
/// taken from Windows, saved, and only then is the old key let go. Refused
/// with the reason, the old key still working. Push-to-talk moved to a new
/// key is let go too. On a blocking worker: the plugin waits on the main
/// thread.
#[tauri::command]
async fn set_hotkey(
    app: AppHandle,
    webview: tauri::Webview,
    action: String,
    accelerator: String,
) -> Result<Settings, String> {
    from_the_control(webview.label())?;
    let ptt = action == "ptt";
    let on = app.clone();
    let (after, moved) = tauri::async_runtime::spawn_blocking(move || hotkeys::rebind(&on, &action, &accelerator))
        .await
        .map_err(|e| e.to_string())??;
    // The study's empty desk names the key that asks him: told once the new
    // one is held (the settings are heard before it is).
    for label in wallpaper::labels() {
        let _ = app.emit_to(label.as_str(), hotkeys::BOUND_EVENT, hotkeys::bound_now());
    }
    tray::rekey(&app);
    // Push-to-talk on a new key: the old one was let go of, so a release
    // coming for it now is no key of ours, and push-to-talk is let go here
    // (the microphone closes). Kept on the same key, it still lets go itself.
    if ptt && moved {
        audio_in::release();
        mind_esc(&app, None);
    }
    Ok(after)
}

/// Each action's key as Windows holds it now, or null: a setting that fell
/// back at start, or that Windows refused, shows here as it really is.
#[tauri::command]
async fn hotkeys_bound() -> std::collections::BTreeMap<&'static str, Option<String>> {
    hotkeys::bound_now()
}

/// What each action's key, as held now, would type on the owner's keyboards
/// were it not Fritz's, or null (altgr.rs), for Settings › Hotkeys.
#[tauri::command]
async fn hotkeys_typed(
    webview: tauri::Webview,
) -> Result<std::collections::BTreeMap<&'static str, Option<altgr::Typed>>, String> {
    from_the_control(webview.label())?;
    Ok(altgr::now())
}

/// The mouse hook: in or out and why, and what it has counted, for
/// Settings › Diagnostics. Counts only; never a point.
#[tauri::command]
async fn mouse_hook_status() -> hook::HookStatus {
    hook::status()
}

/// Whether Windows lets one of his windows show in screen shares though the
/// setting says not (sharing.rs), for Settings › Fritz's row. Settings' alone.
#[tauri::command]
async fn sharing_refused(webview: tauri::Webview) -> Result<bool, String> {
    from_the_control(webview.label())?;
    Ok(sharing::refused())
}

/// A turn's pictures, as the brain sent them, kept in Pictures › Mister
/// Fritz (plan 22, R33), named by `stamp`, the time his page heard them.
/// His alone. Open his last picture goes on once one is kept.
#[tauri::command]
async fn avatar_pictures(app: AppHandle, webview: tauri::Webview, stamp: String, images: Vec<String>) -> Result<pictures::Kept, String> {
    from_the_avatar(webview.label())?;
    let kept = waiting(move || pictures::save(&stamp, &images)).await?;
    if kept.kept > 0 {
        tray::picture_kept(&app, true);
    }
    Ok(kept)
}

/// Whether the owner is away: for his page as it starts, after the last
/// `avatar:away`. His alone.
#[tauri::command]
async fn avatar_away(webview: tauri::Webview) -> Result<bool, String> {
    from_the_avatar(webview.label())?;
    Ok(cover::away())
}

/// Whether he is to be quiet (quiet.rs): for his page or a study scene's as it
/// starts, after the last `avatar:quiet`. Theirs alone.
#[tauri::command]
async fn avatar_quiet(webview: tauri::Webview) -> Result<bool, String> {
    if !easy::may_ask(webview.label()) {
        return Err("only Fritz's page and the study scene ask that".to_owned());
    }
    Ok(quiet::on())
}

/// Whether the display is on: for a page that starts after the last
/// `power:display`.
#[tauri::command]
async fn power_display() -> bool {
    power::display_on()
}

/// Whether he is to go easy on the PC (easy.rs): for his page or a study
/// scene's as it starts, after the last `power:easy`. Theirs alone.
#[tauri::command]
async fn power_easy(webview: tauri::Webview) -> Result<bool, String> {
    if !easy::may_ask(webview.label()) {
        return Err("only Fritz's page and the study scene ask that".to_owned());
    }
    Ok(easy::on(webview.label()))
}

/// Whether the calling study scene's monitor is covered (another app's
/// fullscreen window, or the lock screen): for a page that starts after the
/// last `wallpaper:covered`. Only a wallpaper window is answered.
#[tauri::command]
async fn wallpaper_covered(webview: tauri::Webview) -> Result<bool, String> {
    let label = webview.label();
    if !wallpaper::is_wallpaper(label) {
        return Err("only the study scene asks that".to_owned());
    }
    Ok(wallpaper::covered(label))
}

/// Where Fritz is on the calling study scene's monitor (`null` when he isn't
/// on it): for a page that starts after the last `wallpaper:fritz`. Only a
/// wallpaper window is answered.
#[tauri::command]
async fn wallpaper_fritz(webview: tauri::Webview) -> Result<Option<wallpaper::Fritz>, String> {
    let label = webview.label();
    if !wallpaper::is_wallpaper(label) {
        return Err("only the study scene asks that".to_owned());
    }
    Ok(wallpaper::fritz_for(label))
}

/// The calling study scene's monitor (whether it is the primary, and its
/// work area): for a page that starts after the last `wallpaper:screen`.
/// Only a wallpaper window is answered.
#[tauri::command]
async fn wallpaper_screen(webview: tauri::Webview) -> Result<Option<wallpaper::Screen>, String> {
    let label = webview.label();
    if !wallpaper::is_wallpaper(label) {
        return Err("only the study scene asks that".to_owned());
    }
    Ok(wallpaper::screen_for(label))
}

/// The windows that draw the cards: the study scene's, and Settings, whose
/// Layout shows them small (plan 22, R27).
fn draws_the_cards(label: &str) -> Result<(), String> {
    if wallpaper::is_wallpaper(label) || label == CONTROL_LABEL {
        return Ok(());
    }
    Err("only the study scene and Settings ask that".to_owned())
}

/// How the owner writes the time (Windows' Regional format, and its 12- or
/// 24-hour clock), for the clock's card: WebView2 knows only its own
/// language. Only a window that draws the cards is answered.
#[tauri::command]
async fn wallpaper_clock(webview: tauri::Webview) -> Result<region::ClockFormat, String> {
    draws_the_cards(webview.label())?;
    Ok(region::clock_format())
}

/// A widget the brain sent the avatar's page: kept, and passed on to the
/// study scene's windows (`widget:seen`). Only his page hands them in.
#[tauri::command]
async fn companion_widget(
    app: AppHandle,
    webview: tauri::Webview,
    name: String,
    ttl_s: u32,
    payload: serde_json::Value,
) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    let seen = widget_feed::keep(&name, ttl_s, payload)?;
    for label in wallpaper::labels() {
        let _ = app.emit_to(label.as_str(), widget_feed::SEEN_EVENT, &seen);
    }
    tell_states(&app);
    Ok(())
}

/// Tell Settings how the widgets stand (`widget:states`), if it is open: not
/// what one says, which it asks for (`widgets_now`). One at a time, each
/// read as it is told: several widgets come at once, and the last told must
/// be the newest.
fn tell_states(app: &AppHandle) {
    static TELLING: Mutex<()> = Mutex::new(());
    if app.get_webview_window(CONTROL_LABEL).is_some() {
        let _one = TELLING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = app.emit_to(CONTROL_LABEL, widget_feed::STATES_EVENT, widget_feed::states());
    }
}

/// How the study scene's widgets stand, for Settings › Layout: which the
/// brain feeds this desk, and when each was last heard. Only Settings asks.
#[tauri::command]
async fn widget_states(webview: tauri::Webview) -> Result<widget_feed::States, String> {
    from_the_control(webview.label())?;
    Ok(widget_feed::states())
}

/// The widgets the brain feeds this desk now, its answer to the avatar
/// page's subscribe: every other kept is let go of, and the study scene's
/// windows are told which (`widget:gone`). Only his page says so.
#[tauri::command]
async fn companion_widgets_fed(app: AppHandle, webview: tauri::Webview, names: Vec<String>) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    let gone = widget_feed::keep_only(&names);
    if !gone.is_empty() {
        for label in wallpaper::labels() {
            let _ = app.emit_to(label.as_str(), widget_feed::GONE_EVENT, &gone);
        }
    }
    tell_states(&app);
    Ok(())
}

/// Every widget heard so far, with its age: for a study scene page that
/// starts after them, and for Settings › Layout, which draws the cards as
/// they are. They say what is in the owner's agenda and inbox, so only a
/// window that draws the cards is answered.
#[tauri::command]
async fn widgets_now(webview: tauri::Webview) -> Result<Vec<widget_feed::Seen>, String> {
    draws_the_cards(webview.label())?;
    Ok(widget_feed::now())
}

/// Settings › Layout's Peek: Settings out of sight while its button is held
/// (peek.rs). Answered once it is back. Only Settings asks.
#[tauri::command]
async fn peek_study(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    tauri::async_runtime::spawn_blocking(move || peek::study(&app)).await.map_err(|e| e.to_string())?
}

/// Settings' *Ask him…*: the prompt, as Ask Fritz… in his menu opens it, for
/// a click on Fritz's own window. Only Settings asks.
#[tauri::command]
async fn ask_him(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_control(webview.label())?;
    prompt::toggle_later(&app, prompt::Opener::Menu);
    Ok(())
}

/// Put one of the study scene's widgets somewhere (Settings › Layout): its
/// top-left corner in percent of the primary monitor's work area, and its
/// own scale. Checked and saved; every window hears the settings after it,
/// the scene's pages among them, which move the card. Only Settings places
/// them.
#[tauri::command]
async fn place_widget(
    app: AppHandle,
    webview: tauri::Webview,
    name: String,
    x: f64,
    y: f64,
    scale: f64,
) -> Result<Settings, String> {
    from_the_control(webview.label())?;
    settings::place_widget(&name, x, y, scale, |after| {
        let _ = app.emit(SETTINGS_EVENT, after);
    })
}

/// Put one of the study scene's widgets back where it sat at first, at its
/// first size (Settings › Layout's Put back). Only Settings does.
#[tauri::command]
async fn unplace_widget(app: AppHandle, webview: tauri::Webview, name: String) -> Result<Settings, String> {
    from_the_control(webview.label())?;
    settings::unplace_widget(&name, |after| {
        let _ = app.emit(SETTINGS_EVENT, after);
    })
}

/// How big the primary monitor's study scene draws each widget's card,
/// where it draws them (for Fritz's hop), and the screen it measured them
/// on: checked, kept, and passed on to Settings (`widget:sizes`) when what
/// it shows, with the primary monitor as it is now, isn't what it was last
/// told. Only that page is heard: the cards are drawn there alone.
#[tauri::command]
async fn widget_sizes_seen(
    app: AppHandle,
    webview: tauri::Webview,
    sizes: widget_layout::Sizes,
    rects: widget_layout::Rects,
    screen: widget_layout::Measured,
) -> Result<(), String> {
    let label = webview.label();
    if !wallpaper::is_wallpaper(label) {
        return Err("only the study scene says that".to_owned());
    }
    if !wallpaper::screen_for(label).is_some_and(|s| s.primary) {
        return Err("only the primary monitor's study scene draws the widgets".to_owned());
    }
    let resized = widget_layout::keep(label, sizes, rects, screen, |view| {
        let _ = app.emit_to(CONTROL_LABEL, widget_layout::SIZES_EVENT, view);
    })?;
    // The tour's panel was placed for the new size of text before the cards
    // were there at it: clear of them now.
    if resized {
        tour_panel::fit(&app);
    }
    // The card a click opens may be there now, or elsewhere.
    hook::poke();
    Ok(())
}

/// What Settings › Layout shows: the primary monitor's work area and page,
/// and the widgets' cards as the study scene last measured them there.
#[tauri::command]
async fn widget_layout_view() -> widget_layout::View {
    widget_layout::look()
}

/// The cursor now: for a page that starts after the last `cursor` event
/// (sent only on a move, so a still cursor would otherwise never be looked
/// at). Where it is even while he is parked or the display is off, so the
/// page has it when he is seen again; `active: false` only when look-at is
/// off or there is no window.
#[tauri::command]
async fn cursor_now(app: AppHandle) -> cursor::Cursor {
    cursor::now(&app)
}

/// The control window (tray > Settings…), declared in tauri.conf.json and
/// shown on demand.
pub const CONTROL_LABEL: &str = "control";
/// Sent to the avatar's page to load its model again (the control window's
/// "Load it again", after the owner drops a new export in).
pub const RELOAD_EVENT: &str = "avatar:reload";
/// Sent to the avatar's page for Never mind (plan 22, R15): his menu's, or
/// Esc in an empty prompt. He leaves off what he is doing.
pub const NEVER_MIND_EVENT: &str = "avatar:never-mind";

/// Sent to the avatar's page as the owner goes away (no key or mouse for a
/// minute) or comes back (cover.rs; plan 22, R13): `true` while away.
pub const AWAY_EVENT: &str = "avatar:away";

/// Sent to the avatar's page as he is to be quiet, or no longer (quiet.rs;
/// plan 22, R16): `true` while he is.
pub const QUIET_EVENT: &str = "avatar:quiet";

/// Why the prompt was refused (prompt.rs's `REFUSED_*`), for a note in his
/// bubble (plan 22, R17).
pub const REFUSED_EVENT: &str = "avatar:refused";

/// Tell his page why the prompt was refused: only while he is on the desk,
/// where a note can be seen; else the log has it, as ever.
pub fn tell_refused(app: &AppHandle, why: &'static str) {
    let s = overlay_windows::status(app);
    if !s.open || s.parked {
        return;
    }
    if let Err(e) = app.emit_to(OVERLAY_LABEL, REFUSED_EVENT, why) {
        tracing::warn!(error = %e, why, "couldn't tell his page why the prompt was refused");
    }
}

/// Whether the owner is away, to his page alone: it holds a reminder up
/// while they are (plan 22, R13).
pub fn tell_away(app: &AppHandle, away: bool) {
    if let Err(e) = app.emit_to(OVERLAY_LABEL, AWAY_EVENT, away) {
        tracing::warn!(error = %e, "couldn't tell his page whether the owner is away");
    }
}

/// Whether he is to be quiet, to his page, where his reminders wait and he
/// keeps still (plan 22, R16), and to the study scenes, where nothing passes
/// by the window (plan 28, F6). Not why: the tray's tooltip says that.
pub fn tell_quiet(app: &AppHandle, quiet: bool) {
    for label in std::iter::once(OVERLAY_LABEL.to_owned()).chain(wallpaper::labels()) {
        if let Err(e) = app.emit_to(label.as_str(), QUIET_EVENT, quiet) {
            tracing::warn!(error = %e, "couldn't tell a page whether he is to be quiet");
        }
    }
}

/// Never mind: his page cancels the turn shown, stops his voice and lets his
/// bubble go. Nothing is asked of a page that isn't there.
pub fn tell_never_mind(app: &AppHandle) {
    if let Err(e) = app.emit_to(OVERLAY_LABEL, NEVER_MIND_EVENT, ()) {
        tracing::warn!(error = %e, "couldn't tell his page Never mind");
    }
}
/// Shows the control window at start: for a test run, which can't click the
/// tray. Set to a section's name (`appearance`), or a place in one
/// (`about-updates`), it opens there; set to `wizard`, at the first run.
const SHOW_SETTINGS_ENV: &str = "FRITZ_SHOW_SETTINGS";
/// Sent to the control window to show one of its sections, or a place in
/// one, by its id.
pub const CONTROL_SECTION_EVENT: &str = "control:section";
/// Sent to Settings as the shell puts it away (Alt+F4, the taskbar's Close,
/// a tour beginning, or as he quits): its own × says so by itself. With
/// whether it comes back after, as after a tour.
pub const CONTROL_CLOSED_EVENT: &str = "control:closed";

/// Sent to Settings as it is shown, by whichever way: what its page let go
/// of while it was put away (the Fritz to turn round) comes back.
pub const CONTROL_SHOWN_EVENT: &str = "control:shown";

/// Settings is put away: nobody is left to see how loud the microphone
/// hears, or to stop a line of his it plays. `back`: it comes back after.
pub(crate) fn settings_away(app: &AppHandle, back: bool) {
    audio_in::stop_trying();
    let _ = app.emit_to(CONTROL_LABEL, CONTROL_CLOSED_EVENT, back);
}
/// The control window's sections, by the ids its page gives them, in order.
pub const CONTROL_SECTIONS: [&str; 14] = [
    "fritz", "hotkeys", "voice", "model", "brain", "you", "data", "appearance", "layout", "discord", "google", "plex", "diagnostics", "about",
];
/// The places within them it can be opened at: a section's id and a word.
pub const CONTROL_ANCHORS: [&str; 3] = ["fritz-tour", "fritz-autostart", "about-updates"];
/// What `control_opening` answers for the first run, which takes the
/// control window's place of its sections.
pub const CONTROL_WIZARD: &str = "wizard";

/// Where the control window opens: the section, or the place in one, that
/// `FRITZ_SHOW_SETTINGS` names, if it names one; else the first run, when it names that, there is no
/// token yet, or it was left `halfway`; else nowhere in particular.
fn opening(env: Option<&str>, token_present: bool, halfway: bool) -> Option<&'static str> {
    let want = env.map(str::trim);
    let named = want.and_then(|want| CONTROL_SECTIONS.iter().chain(&CONTROL_ANCHORS).copied().find(|s| s.eq_ignore_ascii_case(want)));
    let wizard = want.is_some_and(|w| w.eq_ignore_ascii_case(CONTROL_WIZARD)) || !token_present || halfway;
    named.or_else(|| wizard.then_some(CONTROL_WIZARD))
}

/// What Settings must not open over at start, or `None`, as the prompt's
/// gate has it: the lock screen, another app's fullscreen window in front,
/// the shell's busy states (a Direct3D fullscreen app, presentation mode),
/// or a fullscreen window on the monitor where Settings will stand (its
/// hidden window, `control`, already stands there). Asked of Windows
/// itself: the cover watch may not have looked yet.
fn in_front_now(control: isize) -> Option<String> {
    cover::covered_by(windows_ext::session_locked(), || {
        windows_ext::fullscreen_foreground()
            .or_else(|| windows_ext::busy_now().map(str::to_owned))
            .or_else(|| windows_ext::window_bounds(control).and_then(windows_ext::covering_app))
    })
}

/// Settings has been shown since start, by any way (the tray, the start).
static CONTROL_SHOWN: AtomicBool = AtomicBool::new(false);

/// How long Settings waits at start before looking again at what is in front.
const SETTINGS_WAIT: Duration = Duration::from_secs(2);

/// Wait while `in_front` names something, telling `waiting` once what it
/// waits for, and `pause` between looks. Pure, for tests.
fn wait_until_clear(
    mut in_front: impl FnMut() -> Option<String>,
    mut waiting: impl FnMut(&str),
    mut pause: impl FnMut(),
) {
    let mut said = false;
    while let Some(what) = in_front() {
        if !said {
            waiting(&what);
            said = true;
        }
        pause();
    }
}

/// Show Settings at start, as the first run or when asked to: at once, or,
/// while something it mustn't open over is in front, once that has gone;
/// and not at all if the owner opened it meanwhile (from the tray), which
/// would only show it again, unasked. Never over a game, a presentation or
/// the lock screen; the looks are made off the main thread, and the show
/// posted back to it, where the tray's own show runs too.
fn show_control_when_clear(app: AppHandle) {
    let control = app.get_webview_window(CONTROL_LABEL).and_then(|w| w.hwnd().ok()).map_or(0, |h| h.0 as isize);
    let spawned = std::thread::Builder::new().name("settings-at-start".into()).spawn(move || {
        wait_until_clear(
            || in_front_now(control),
            |what| {
                logs::startup(&format!("Settings waits: {what} is in front"));
                tracing::info!(what, "Settings waits until nothing it mustn't open over is in front");
            },
            || std::thread::sleep(SETTINGS_WAIT),
        );
        let h = app.clone();
        let _ = app.run_on_main_thread(move || {
            if CONTROL_SHOWN.load(Ordering::SeqCst) {
                tracing::info!("Settings was opened meanwhile: not shown again");
            } else {
                show_control(&h);
            }
        });
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't start the wait for Settings");
    }
}

/// Whether he has a token to connect with: the one the owner saved, or that
/// of the brain he runs.
fn token_present() -> bool {
    brain_host::hosting() || companion::read_token(&data_dir()).is_some()
}

/// Whether Fritz was quit in the middle of the first run. Left for later,
/// it was not: that waits in Settings.
fn left_halfway() -> bool {
    settings::peek(|s| halfway(&s.first_run))
}

fn halfway(first_run: &settings::FirstRun) -> bool {
    first_run.at.is_some() && !first_run.later
}

/// Where the control window's page scrolls to once it has loaded.
#[tauri::command]
async fn control_opening() -> Result<Option<&'static str>, String> {
    once_looked_for(|| opening(std::env::var(SHOW_SETTINGS_ENV).ok().as_deref(), token_present(), left_halfway())).await
}

/// Show the control window and give it the keyboard (it is an ordinary
/// window; only the avatar's must never take focus). By SetForegroundWindow,
/// which Windows allows from the tray's click and refuses otherwise (the
/// window then waits behind, its taskbar button flashing); never tao's
/// `set_focus`, which taps Alt into the owner's app to get its way.
pub(crate) fn show_control(app: &AppHandle) {
    CONTROL_SHOWN.store(true, Ordering::SeqCst);
    let Some(w) = app.get_webview_window(CONTROL_LABEL) else {
        tracing::warn!("there is no control window");
        return;
    };
    let _ = w.show();
    let _ = w.unminimize();
    let _ = app.emit_to(CONTROL_LABEL, CONTROL_SHOWN_EVENT, ());
    if let Ok(h) = w.hwnd() {
        peek::end(h.0 as isize);
        windows_ext::try_foreground(h.0 as isize);
    }
}

/// Mister Fritz was started again while he runs (single.rs): what was asked
/// for is Settings, so it opens at once, whatever is in front. While he
/// quits it doesn't, and that copy waits for him to be gone.
fn started_again(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        if !quitting() {
            show_control(&h);
            single::answered();
            tracing::info!("started again while he runs: Settings opened");
        }
    });
}

/// The control window, at one of its sections ([`CONTROL_SECTIONS`]) or a
/// place in one ([`CONTROL_ANCHORS`]).
pub(crate) fn show_control_at(app: &AppHandle, section: &str) {
    show_control(app);
    let _ = app.emit_to(CONTROL_LABEL, CONTROL_SECTION_EVENT, section);
}

/// Whether closing the window `label` only hides it: the control window
/// does, so the tray can bring it back; the avatar's and the prompt's have
/// their own shells (a bare hide would leave the keyboard with a hidden
/// prompt).
pub fn hides_on_close(label: &str) -> bool {
    label == CONTROL_LABEL
}

/// Which model the page draws, for the control window.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    /// `"setting"` when `avatar.vrmPath` names it, `"folder"` for
    /// `avatar\fritz.vrm` in the data folder.
    pub from: &'static str,
    pub path: String,
    /// Whether there is a file there to load (if not, he wears his own
    /// body).
    pub found: bool,
    pub bytes: Option<u64>,
    /// Larger than the page is handed: he wears his own body.
    pub too_big: bool,
    /// What the avatar's page last loaded, as it said (`avatar_loaded`):
    /// one of `WEARINGS`; `None` before its first load.
    pub wearing: Option<&'static str>,
    /// Why he isn't in the model meant for him: the file there now, if
    /// there is one (it isn't a VRM, say), else his own body.
    pub load_error: Option<String>,
    /// The file there now isn't the one the page last loaded (an export
    /// dropped in or taken away, or `avatar.vrmPath` changed): what he
    /// wears is from before, and loading again wears what's there.
    pub changed: bool,
}

/// A model file as it was seen: its size and when it was last written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stamp {
    pub len: u64,
    pub modified: Option<std::time::SystemTime>,
}

/// The model file at `path` (a file, not a folder), if there is one.
fn stamp(path: &std::path::Path) -> Option<Stamp> {
    std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|m| Stamp { len: m.len(), modified: m.modified().ok() })
}

/// Which file a load was of: where the page was told to look, and what was
/// there (`None`: nothing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    pub path: PathBuf,
    pub stamp: Option<Stamp>,
}

/// What `avatar_vrm` last handed the page, taken by the report that
/// follows it (the page loads one model at a time).
static HANDED: std::sync::Mutex<Option<ModelFile>> = std::sync::Mutex::new(None);

/// What the avatar's page last loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wearing {
    pub what: &'static str,
    pub error: Option<String>,
    /// The file it was of; `None` when the page never asked for one, so it
    /// matches no file.
    pub file: Option<ModelFile>,
}

/// The longest load error kept, in characters: it comes from the page and
/// goes into a window.
const LOAD_ERROR_CHARS: usize = 300;

/// `s` without its control characters (line breaks, escapes), cut to `max`
/// characters: text a page reports, made fit for a log line or a window.
pub(crate) fn printable(s: &str, max: usize) -> String {
    s.chars().filter(|c| !c.is_control()).take(max).collect()
}

/// What the page can wear: the owner's own model, his own body (which ships
/// with the page), or the placeholder, if even that won't load.
pub const WEARINGS: [&str; 3] = ["export", "fritz", "placeholder"];

/// The page's report, checked: one of `WEARINGS`, and an error cut to
/// printable text of a sensible length.
pub fn wearing_from(what: &str, error: Option<String>) -> Result<Wearing, String> {
    let what = WEARINGS
        .into_iter()
        .find(|w| *w == what)
        .ok_or_else(|| format!("{what:?} isn't a model the page wears"))?;
    let error = error
        .map(|e| printable(&e, LOAD_ERROR_CHARS))
        .filter(|e| !e.trim().is_empty());
    Ok(Wearing { what, error, file: None })
}

/// The page's report, checked, and tied to the file `avatar_vrm` handed it
/// for that load.
fn take_report(what: &str, error: Option<String>) -> Result<Wearing, String> {
    let mut w = wearing_from(what, error)?;
    w.file = HANDED.lock().unwrap_or_else(|e| e.into_inner()).take();
    Ok(w)
}

/// The page's last report, kept for `avatar_model`.
static WEARING: std::sync::Mutex<Option<Wearing>> = std::sync::Mutex::new(None);

/// Sent to every window when the avatar's page has loaded a model.
pub const LOADED_EVENT: &str = "avatar:loaded";

/// The model for the control window: the file there now (`stamp` looks),
/// and the page's last report, whose error counts only if it was of that
/// same file.
fn model_info(
    s: &Settings,
    stamp: impl FnOnce(&std::path::Path) -> Option<Stamp>,
    wearing: Option<&Wearing>,
) -> ModelInfo {
    let path = model_path(s);
    let now = stamp(&path);
    let bytes = now.map(|st| st.len);
    let display = path.display().to_string();
    let here = ModelFile { path, stamp: now };
    let fresh = wearing.filter(|w| w.file.as_ref() == Some(&here));
    ModelInfo {
        from: if s.avatar.vrm_path.is_some() { "setting" } else { "folder" },
        path: display,
        found: bytes.is_some(),
        bytes,
        too_big: bytes.is_some_and(|b| b > MAX_VRM_BYTES),
        wearing: wearing.map(|w| w.what),
        load_error: fresh.and_then(|w| w.error.clone()),
        changed: wearing.is_some() && fresh.is_none(),
    }
}

/// The folders the control window opens: `"logs"` is the data folder (the
/// logs and settings are in it), `"avatar"` where his model goes, `"brain"`
/// what the brain he runs has printed, `"documents"` where that one looks
/// for documents to read.
fn folder(which: &str) -> Option<PathBuf> {
    match which {
        "logs" => Some(data_dir()),
        "avatar" => Some(data_dir().join("avatar")),
        "brain" => Some(brain_host::log_dir()),
        "documents" => Some(setup::documents(&brain_host::home())),
        _ => None,
    }
}

/// Hide or show him, from the control window: as the tray's Hide and Show.
#[tauri::command]
async fn set_parked(app: AppHandle, on: bool) -> OverlayStatus {
    if on {
        tour_host::stop(&app, Stop::Hide);
        overlay_windows::set_parked(&app, true);
    } else {
        show_avatar(&app);
    }
    let h = app.clone();
    let _ = app.run_on_main_thread(move || tray::refresh(&h));
    overlay_windows::status(&app)
}

#[tauri::command]
async fn avatar_model() -> ModelInfo {
    let wearing = WEARING.lock().unwrap_or_else(|e| e.into_inner()).clone();
    model_info(&settings::get(), stamp, wearing.as_ref())
}

/// The avatar's page says what it has loaded (after every load): kept for
/// `avatar_model`, and every window is told, so the control window can say
/// when a model didn't load.
#[tauri::command]
async fn avatar_loaded(app: AppHandle, wearing: String, error: Option<String>) -> Result<(), String> {
    let w = take_report(&wearing, error)?;
    match &w.error {
        Some(e) => tracing::warn!(wearing = w.what, error = %e, "the avatar's model"),
        None => tracing::info!(wearing = w.what, "the avatar's model"),
    }
    *WEARING.lock().unwrap_or_else(|e| e.into_inner()) = Some(w);
    let _ = app.emit(LOADED_EVENT, ());
    Ok(())
}

/// His page's renderer, once a load (src/avatar/render.ts): which GPU draws
/// him, and with what, for plan 18's GPU runs. One line, kept to what
/// prints and to [`RENDERER_LINE_MOST`] characters.
#[tauri::command]
async fn avatar_renderer(webview: tauri::Webview, line: String) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    tracing::info!("his renderer: {}", printable(&line, RENDERER_LINE_MOST));
    Ok(())
}

/// The most of a renderer's line the log keeps.
const RENDERER_LINE_MOST: usize = 400;

/// His window as far as a shape goes: the one that is open and not on its
/// way out. A shape for any other is nobody's.
fn live_window(open: bool, phase: overlay_machine::PhaseName, instance: u32) -> Option<u32> {
    (open && phase != overlay_machine::PhaseName::Closing).then_some(instance)
}

/// Which load of his page this is, by the shell's count: his page asks
/// once, and stamps every shape it sends with the answer.
#[tauri::command]
async fn avatar_page(webview: tauri::Webview) -> Result<u32, String> {
    from_the_avatar(webview.label())?;
    Ok(hit_shape::page())
}

/// His page says where his body is on his window: up to six boxes, in CSS
/// pixels of a page `view` big. Whether it was kept: a send that isn't the
/// live window's, this load's and the latest is dropped, which is no
/// error. Refused with why when it can't be a shape (hit_shape.rs).
#[tauri::command]
async fn set_hit_rects(
    app: AppHandle,
    webview: tauri::Webview,
    instance: u32,
    page: u32,
    seq: u32,
    view: hit_shape::View,
    rects: Vec<hit_shape::PageRect>,
) -> Result<bool, String> {
    from_the_avatar(webview.label())?;
    let packed = hit_shape::pack(&view, &rects)?;
    let s = overlay_windows::status(&app);
    let live = live_window(s.open, s.phase, s.instance);
    Ok(match hit_shape::keep(live, hit_shape::Stamp { instance, page, seq }, &packed) {
        // His shape, never the owner's input: nothing here says where a click was.
        hit_shape::Kept::Changed { boxes, percent, news: true } => {
            tracing::info!("his hit shape: {boxes} boxes, {percent}% of his window (window {instance})");
            true
        }
        hit_shape::Kept::Changed { boxes, percent, news: false } => {
            tracing::debug!("his hit shape: {boxes} boxes, {percent}% of his window (window {instance})");
            true
        }
        hit_shape::Kept::Same => true,
        hit_shape::Kept::Older => false,
    })
}

/// Open one of Fritz's folders in Explorer (made first if it isn't there).
#[tauri::command]
async fn open_folder(which: String) -> Result<(), String> {
    let dir = folder(&which).ok_or_else(|| format!("there is no folder {which:?}"))?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    brain_host::start_program(std::process::Command::new("explorer").arg(&dir))
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Have the avatar's page load its model again.
#[tauri::command]
async fn reload_model(app: AppHandle) {
    let _ = app.emit_to(OVERLAY_LABEL, RELOAD_EVENT, ());
}

/// A model of the owner's, chosen in Windows' own window, for him to wear
/// from where it is (`avatar.vrmPath`): `reload_model` has him put it on. One
/// that isn't a VRM is refused with nothing changed; None when none was
/// chosen. Only Fritz's Settings.
#[tauri::command]
async fn choose_model(app: AppHandle, webview: tauri::Webview) -> Result<Option<Settings>, String> {
    from_the_control(webview.label())?;
    let over = webview.window().hwnd().map_err(|e| e.to_string())?.0 as isize;
    waiting(move || -> Result<Option<Settings>, String> {
        let Some(file) = choose::model(over)? else { return Ok(None) };
        let path = to_wear(&file)?;
        change_setting(&app, "avatar.vrmPath", serde_json::Value::String(path)).map(Some)
    })
    .await
}

/// The path of a model he can try on, or why `file` is none. A VRM is a
/// binary glTF file: its name, its version, how long it is, and first of its
/// parts what is in it, as JSON, with the VRM's own under `extensions` (`VRM`
/// for version 0, `VRMC_vrm` for 1). The rest is for his page to read, which
/// says what it couldn't (`avatar_loaded`).
fn to_wear(file: &std::path::Path) -> Result<String, String> {
    use std::io::Read;
    let name = file.file_name().unwrap_or(file.as_os_str()).to_string_lossy();
    let it = stamp(file).ok_or_else(|| format!("{name} isn't there any more."))?;
    if it.len > MAX_VRM_BYTES {
        return Err(format!("{name} is {} MB, and he can load up to {}.", it.len.div_ceil(1 << 20), MAX_VRM_BYTES >> 20));
    }
    let unread = |e: std::io::Error| format!("{name} couldn't be read: {e}");
    let mut f = std::fs::File::open(file).map_err(unread)?;
    let (mut head, mut json) = (Vec::new(), Vec::new());
    f.by_ref().take(20).read_to_end(&mut head).map_err(unread)?;
    let length = |at: usize| head.get(at..at + 4).map_or(0, |b| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])));
    if head.starts_with(b"glTF") && length(8) > it.len {
        return Err(format!("{name} isn't all there: it may still be on its way."));
    }
    f.take(length(12)).read_to_end(&mut json).map_err(unread)?;
    let of = serde_json::from_slice::<serde_json::Value>(&json).unwrap_or_default();
    if !head.starts_with(b"glTF") || !["VRM", "VRMC_vrm"].iter().any(|vrm| of["extensions"][vrm].is_object()) {
        return Err(format!("{name} isn't a VRM model."));
    }
    file.to_str().map(str::to_owned).ok_or_else(|| format!("{name} has a name he can't keep: rename it, or one of its folders."))
}

/// What the avatar's page connects with: the brain's URL, the token (null
/// when there is none) and this desk's id and name.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CompanionConfig {
    pub url: String,
    pub token: Option<String>,
    pub client_id: String,
    pub client_name: String,
}

/// `hosted` is where the brain Fritz runs answers, and its token: it wins
/// over the address in the settings and the `saved` token, both for a brain
/// the owner runs.
fn companion_config_for(
    s: &Settings,
    hosted: Option<(String, String)>,
    saved: impl FnOnce() -> Option<String>,
) -> CompanionConfig {
    let (url, token) = hosted.map_or_else(|| (s.brain.url.clone(), saved()), |(url, token)| (url, Some(token)));
    CompanionConfig {
        url,
        token,
        client_id: s.brain.client_id.clone(),
        client_name: s.brain.client_name.clone(),
    }
}

/// The brain's session is the avatar page's alone (the control window
/// hears of it through the shell): only that page is given the token, and
/// only it reports the link.
fn from_the_avatar(label: &str) -> Result<(), String> {
    if label == OVERLAY_LABEL {
        Ok(())
    } else {
        Err(format!("only Fritz's own window may do that, not {label:?}"))
    }
}

/// Whether there is a token, for the control window (never the token).
#[tauri::command]
async fn get_token_present() -> Result<bool, String> {
    once_looked_for(token_present).await
}

/// Save the token the owner pasted (checked: `companion::token_from`), and
/// have the avatar's page connect with it. The token is never logged.
#[tauri::command]
async fn set_token(app: AppHandle, token: String) -> Result<(), String> {
    let t = companion::token_from(&token)?;
    companion::write_token(&data_dir(), &t).map_err(|e| format!("Couldn't save the access code: {e}"))?;
    tracing::info!("the companion token was saved");
    let _ = app.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ());
    // There is a token now, even with his window closed (R4).
    tell_link(&app);
    Ok(())
}

/// The avatar's page asks what to connect with; any other window is refused.
#[tauri::command]
async fn companion_config(webview: tauri::Webview) -> Result<CompanionConfig, String> {
    from_the_avatar(webview.label())?;
    let saved = || companion::read_token(&data_dir());
    Ok(companion_config_for(&settings::get(), brain_host::connection(), saved))
}

/// The avatar's page says where the link stands (on every change): kept for
/// `companion_status`, logged when the link or its reason changes (a new
/// wait between tries is no news), and every window is told.
#[tauri::command]
async fn companion_report(app: AppHandle, webview: tauri::Webview, report: serde_json::Value) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    let s = companion::status_from(report)?;
    let was = companion::keep(s.clone());
    if was.as_ref().map(companion::CompanionStatus::headline) != Some(s.headline()) {
        if s.link == companion::Link::Refused {
            tracing::warn!("{}", s.describe());
        } else {
            tracing::info!("{}", s.describe());
        }
    }
    let _ = app.emit(COMPANION_STATUS_EVENT, link_now(s.clone()));
    tray::retip(&app);
    if s.link != companion::Link::Online && widget_feed::forget_fed() {
        tell_states(&app);
    }
    if s.link == companion::Link::Online && !PRETENDED.load(Ordering::SeqCst) {
        let env = std::env::var(PRETEND_SAY_ENV).ok();
        if let Some(text) = companion::pretend_say_text(cfg!(debug_assertions), env) {
            PRETENDED.store(true, Ordering::SeqCst);
            // Not awaited here: the page answers the turn with a command of
            // its own, while this report's is still open.
            let h = app.clone();
            tauri::async_runtime::spawn(async move {
                if let Err(e) = ask_the_brain(&h, &text, PRETEND_SAY_ENV).await {
                    tracing::warn!("{PRETEND_SAY_ENV}: {e}");
                }
            });
        }
    }
    Ok(())
}

/// Whether the brain the desk reaches runs on this PC (plan 22, R4): the
/// one Fritz runs, or an address that is this machine. The LOCAL mark says
/// so only then.
fn brain_local() -> bool {
    brain_host::hosting() || loopback(&settings::peek(|s| s.brain.url.clone()))
}

/// Whether `url`'s host is this machine: localhost, or a loopback address.
pub(crate) fn loopback(url: &str) -> bool {
    let Ok(u) = tauri::Url::parse(url) else {
        return false;
    };
    let Some(host) = u.host_str() else {
        return false;
    };
    let host = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')).unwrap_or(host);
    let named = host.to_ascii_lowercase();
    // `*.localhost` is this machine too (RFC 6761), as Settings › Brain's
    // "On this PC" has it (src/shared/companion.ts's `onThisPc`).
    named == "localhost" || named.ends_with(".localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// The link as every window is told it: the page's last report, with what
/// only the shell knows (plan 22, R4).
fn link_now(s: companion::CompanionStatus) -> companion::CompanionStatus {
    companion::CompanionStatus { local: brain_local(), host: brain_host::word(), ..s }
}

/// The link now, as every window is told it.
fn link_here() -> companion::CompanionStatus {
    link_now(companion::current_with(token_present))
}

/// Every window, and the tray's tooltip, told how the link stands now.
fn tell_link(app: &AppHandle) {
    let _ = app.emit(COMPANION_STATUS_EVENT, link_here());
    tray::retip(app);
}

/// His window is gone, and the brain's session with it (his page held it):
/// its last report is forgotten and every window told, so nothing is asked
/// of a page that isn't there, nor of the next one before it is online.
fn companion_page_gone(app: &AppHandle) {
    companion::forget();
    audio_in::forget_for_page();
    // Nor is he in the middle of anything, which an update would wait for,
    // or Never mind would stop, or the study's light would go by.
    ANSWERING.store(false, Ordering::SeqCst);
    tray::stoppable(app, false);
    tell_doing(app, 0);
    tell_link(app);
}

/// How long the avatar's page has to take a turn it was handed.
const SAY_WAIT: Duration = Duration::from_secs(5);
/// How much longer a turn the page has taken is waited for: it is asking
/// the brain, which is at once, unless the page dies meanwhile.
const SAY_GRACE: Duration = Duration::from_secs(5);
/// Why a turn wasn't taken when his page never took it (so it wasn't asked).
const SAY_UNANSWERED: &str = "His window didn't answer just now: try again.";
/// Why a turn wasn't taken when his page took it but never said whether it
/// went on: it may have been asked, so this never says to try again.
const SAY_UNSURE: &str = "His window took it but never said whether it went on: see his bubble before asking again.";

/// What the shell heard of a turn it handed to the avatar's page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Heard {
    /// The page's answer: whether the link took it.
    Answered(bool),
    /// The page never took it, and now never will: it wasn't asked.
    NotTaken,
    /// The page took it and never said: it may have been asked.
    Silent,
}

/// Where a turn handed to the avatar's page stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// Handed over, not yet taken: the shell may still give it up.
    Handed,
    /// Taken by the page, which is asking it: never given up now.
    Taken,
}

/// The turns handed to the avatar's page that it hasn't yet answered, by
/// their number, each with its stage and where its answer goes.
static SAYS: Mutex<Vec<(u64, Stage, mpsc::Sender<bool>)>> = Mutex::new(Vec::new());
static SAY_NUMBER: AtomicU64 = AtomicU64::new(0);

fn says() -> MutexGuard<'static, Vec<(u64, Stage, mpsc::Sender<bool>)>> {
    SAYS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A number for the next turn, and where the page's answer to it arrives.
fn await_say() -> (u64, mpsc::Receiver<bool>) {
    let id = SAY_NUMBER.fetch_add(1, Ordering::SeqCst) + 1;
    let (tx, rx) = mpsc::channel();
    says().push((id, Stage::Handed, tx));
    (id, rx)
}

/// The page takes turn `id` before asking it: true while the shell still
/// waits for it (it then waits for its answer), false once it has given it
/// up, or taken it already, and the page must not ask it. The shell alone
/// decides, so no clock of the page's is trusted.
fn take_say(id: u64) -> bool {
    let mut all = says();
    match all.iter_mut().find(|(n, _, _)| *n == id) {
        Some(entry) if entry.1 == Stage::Handed => {
            entry.1 = Stage::Taken;
            true
        }
        _ => false,
    }
}

/// Turn `id` off the list, at whatever stage; where its answer went, if it
/// was there.
fn stop_awaiting(id: u64) -> Option<mpsc::Sender<bool>> {
    let mut all = says();
    let at = all.iter().position(|(n, _, _)| *n == id)?;
    Some(all.swap_remove(at).2)
}

/// The wait is over: a turn the page hasn't taken is taken off the list, so
/// it is never asked (true). One it has taken, or already answered, isn't
/// given up: its answer is coming (false).
fn give_up(id: u64) -> bool {
    let mut all = says();
    match all.iter().position(|(n, stage, _)| *n == id && *stage == Stage::Handed) {
        Some(at) => {
            all.swap_remove(at);
            true
        }
        None => false,
    }
}

/// What the shell heard means for the turn.
fn say_outcome(heard: Heard) -> Result<(), &'static str> {
    match heard {
        Heard::Answered(true) => Ok(()),
        Heard::Answered(false) => Err(companion::NOT_CONNECTED),
        Heard::NotTaken => Err(SAY_UNANSWERED),
        Heard::Silent => Err(SAY_UNSURE),
    }
}

/// What `companion:say` carries: the turn's text and number.
fn say_payload(text: &str, id: u64) -> serde_json::Value {
    serde_json::json!({ "text": text, "id": id })
}

/// Wait for the page's answer to turn `id`. Once `wait` is over, a turn the
/// page never took is given up, so it is never asked; one it took is being
/// asked, and its answer is waited for `grace` longer.
fn wait_for_answer(id: u64, answer: &mpsc::Receiver<bool>, wait: Duration, grace: Duration) -> Heard {
    if let Ok(sent) = answer.recv_timeout(wait) {
        return Heard::Answered(sent);
    }
    if give_up(id) {
        return Heard::NotTaken;
    }
    answer.recv_timeout(grace).map_or(Heard::Silent, Heard::Answered)
}

/// Ask the brain `text`, through the avatar's page (it holds the session).
/// Refused, with why, when there is nothing to ask, his window is closed or
/// the link isn't online; and taken only once the page says it sent it on,
/// since the link can drop between its last report and the turn. Logs the
/// length, never the text.
async fn ask_the_brain(app: &AppHandle, text: &str, from: &str) -> Result<(), String> {
    let avatar = overlay_windows::status(app);
    let open = avatar.open && avatar.phase != overlay_machine::PhaseName::Closing;
    if let Some(why) = companion::say_refusal(text, &companion::current(token_present()), open) {
        return Err(why.to_owned());
    }
    // Answered aloud as well (R32): his voice is loaded while he thinks, as
    // it is while the owner talks.
    if settings::get().audio.read_typed && !quiet::on() && companion::current(true).speaks_back() && kokoro_tts::installed() {
        kokoro_tts::warm_in_background();
    }
    let (id, answer) = await_say();
    if let Err(e) = app.emit_to(OVERLAY_LABEL, COMPANION_SAY_EVENT, say_payload(text, id)) {
        stop_awaiting(id);
        return Err(format!("Couldn't reach his window: {e}"));
    }
    // A wait that failed (it can't, short of a panic) may have let the page
    // take the turn: unsure, never "try again".
    let heard = tauri::async_runtime::spawn_blocking(move || wait_for_answer(id, &answer, SAY_WAIT, SAY_GRACE))
        .await
        .unwrap_or(Heard::Silent);
    stop_awaiting(id);
    let chars = text.trim().chars().count();
    match heard {
        Heard::Answered(true) => tracing::info!("a turn asked from {from} ({chars} characters)"),
        Heard::Silent => tracing::warn!("a turn from {from} ({chars} characters) was taken by his page, which never said whether it went on"),
        Heard::Answered(false) | Heard::NotTaken => {
            tracing::warn!("a turn from {from} ({chars} characters) wasn't asked: {}", say_outcome(heard).unwrap_err());
        }
    }
    say_outcome(heard).map_err(str::to_owned)
}

/// The avatar's page takes turn `id` before asking it: whether the shell
/// still waits for it (if not, the page doesn't ask).
#[tauri::command]
async fn companion_take(webview: tauri::Webview, id: u64) -> Result<bool, String> {
    from_the_avatar(webview.label())?;
    Ok(take_say(id))
}

/// The avatar's page says whether it sent turn `id` on to the brain.
#[tauri::command]
async fn companion_said(webview: tauri::Webview, id: u64, sent: bool) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    match stop_awaiting(id) {
        Some(waiting) => {
            let _ = waiting.send(sent);
        }
        None => tracing::warn!(id, sent, "his page answered a turn after its wait"),
    }
    Ok(())
}

// ── Settings › About you: Guild Wars 2 (plan 15 G8) ─────────────────

/// The longest key Settings sends: the protocol's GW2_KEY_MAX (held to
/// protocol.ts by a test). A key is 72 characters; a paste brings white
/// space, which the brain takes out.
const GW2_KEY_MAX: usize = 100;
/// How long Settings › About you waits for his page: the page waits 70
/// seconds for the brain, which asks ArenaNet.
const GW2_WAIT: Duration = Duration::from_secs(75);
/// How long an answer his page sent as that wait ended is given to arrive.
const GW2_LATE: Duration = Duration::from_secs(2);
/// No answer: a key may have been kept meanwhile, so never "try again".
const GW2_UNSURE: &str = "His brain didn't answer in time. Press Check to see what he holds before registering again.";

/// The brain's answer, for Settings: its words, whether Guild Wars 2 is on
/// there, and whether it holds a key for this desk now (None: it couldn't
/// tell).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct Gw2Said {
    text: String,
    enabled: bool,
    held: Option<bool>,
}

type Gw2Waiting = (u64, mpsc::Sender<serde_json::Value>);

/// Settings' requests waiting for his page's answer, by their number.
static GW2_ASKS: Mutex<Vec<Gw2Waiting>> = Mutex::new(Vec::new());
static GW2_NUMBER: AtomicU64 = AtomicU64::new(0);

fn gw2_asks() -> MutexGuard<'static, Vec<Gw2Waiting>> {
    GW2_ASKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A number for the next request, and where his page's answer arrives.
fn await_gw2() -> (u64, mpsc::Receiver<serde_json::Value>) {
    let id = GW2_NUMBER.fetch_add(1, Ordering::SeqCst) + 1;
    let (tx, rx) = mpsc::channel();
    gw2_asks().push((id, tx));
    (id, rx)
}

/// Request `id` off the list; where its answer went, if it was there.
fn stop_awaiting_gw2(id: u64) -> Option<mpsc::Sender<serde_json::Value>> {
    let mut all = gw2_asks();
    let at = all.iter().position(|(n, _)| *n == id)?;
    Some(all.swap_remove(at).1)
}

/// His page's answer to request `id`, waited for `wait` (blocking). When
/// the wait ends, the request comes off the list then and there; if his page
/// had already taken it off, its answer is on its way, and is given `late`
/// more to arrive, rather than lost in between.
fn wait_for_gw2(id: u64, answer: &mpsc::Receiver<serde_json::Value>, wait: Duration, late: Duration) -> Option<serde_json::Value> {
    answer.recv_timeout(wait).ok().or_else(|| match stop_awaiting_gw2(id) {
        Some(_) => None,
        None => answer.recv_timeout(late).ok(),
    })
}

/// Why Settings may not ask this, or None: an action of the protocol's,
/// and a key with register alone, of a key's size.
fn gw2_refusal(action: &str, key: Option<&str>) -> Option<&'static str> {
    match (action, key) {
        ("register", Some(k)) if k.trim().is_empty() => Some("There's no key to register."),
        ("register", Some(k)) if k.chars().count() > GW2_KEY_MAX => Some("That's longer than a Guild Wars 2 key."),
        ("register", Some(_)) | ("status" | "forget", None) => None,
        ("register", None) => Some("There's no key to register."),
        ("status" | "forget", Some(_)) => Some("Only registering takes a key."),
        _ => Some("Settings asked something his brain doesn't know."),
    }
}

/// What `companion:gw2` carries: the request's number, its action, and the
/// key as typed (register only).
fn gw2_payload(id: u64, action: &str, key: Option<&str>) -> serde_json::Value {
    match key {
        Some(k) => serde_json::json!({ "id": id, "action": action, "key": k }),
        None => serde_json::json!({ "id": id, "action": action }),
    }
}

/// What his page's answer means for Settings: the brain's words, or why
/// there are none (gw2Link.ts's refusals).
fn gw2_outcome(answer: &serde_json::Value) -> Result<Gw2Said, &'static str> {
    if let Some(why) = answer.get("refused") {
        return Err(match why.as_str() {
            Some("offline") => companion::NOT_CONNECTED,
            Some("not_private") => {
                "His brain is on another machine and the link isn't encrypted (wss://), so the key wasn't sent. Register it on Discord with /gw2 register instead."
            }
            Some("unsupported") => "His brain doesn't know this form yet: update it, or register the key on Discord with /gw2 register.",
            Some("dropped") => "The link to his brain dropped before it answered. Press Check to see what he holds before registering again.",
            Some("silent") => GW2_UNSURE,
            _ => "His brain couldn't read that request.",
        });
    }
    let text = answer.get("text").and_then(serde_json::Value::as_str);
    let enabled = answer.get("enabled").and_then(serde_json::Value::as_bool);
    match (text, enabled, answer.get("held")) {
        (Some(text), Some(enabled), Some(held)) if held.is_null() || held.is_boolean() => {
            Ok(Gw2Said { text: text.to_owned(), enabled, held: held.as_bool() })
        }
        _ => Err("His window's answer didn't make sense."),
    }
}

/// Ask the brain, for Settings, through the avatar's page (it holds the
/// session): `event`, with what `payload` makes of the request's number. The
/// page's answer, or None when there was none in time. Refused, with why,
/// when his window is closed or the link isn't online.
async fn ask_through_his_page(
    app: &AppHandle,
    event: &str,
    payload: impl FnOnce(u64) -> serde_json::Value,
) -> Result<Option<serde_json::Value>, String> {
    let avatar = overlay_windows::status(app);
    if !avatar.open || avatar.phase == overlay_machine::PhaseName::Closing {
        return Err("His window is closed: show him first.".to_owned());
    }
    if companion::current(token_present()).link != companion::Link::Online {
        return Err(companion::NOT_CONNECTED.to_owned());
    }
    let (id, answer) = await_gw2();
    if let Err(e) = app.emit_to(OVERLAY_LABEL, event, payload(id)) {
        stop_awaiting_gw2(id);
        return Err(format!("Couldn't reach his window: {e}"));
    }
    let heard = tauri::async_runtime::spawn_blocking(move || wait_for_gw2(id, &answer, GW2_WAIT, GW2_LATE))
        .await
        .ok()
        .flatten();
    // Off the list already, unless the blocking task itself failed.
    stop_awaiting_gw2(id);
    Ok(heard)
}

/// Settings › About you: register a Guild Wars 2 key, or see or forget the one his
/// brain holds for this desk ([`ask_through_his_page`]). Logs the action and
/// whether it was answered, never the key nor the answer's words (they name
/// the account).
#[tauri::command]
async fn gw2_ask(app: AppHandle, webview: tauri::Webview, action: String, key: Option<String>) -> Result<Gw2Said, String> {
    from_the_control(webview.label())?;
    if let Some(why) = gw2_refusal(&action, key.as_deref()) {
        return Err(why.to_owned());
    }
    let heard = ask_through_his_page(&app, COMPANION_GW2_EVENT, |id| gw2_payload(id, &action, key.as_deref())).await?;
    let outcome = heard.as_ref().map_or(Err(GW2_UNSURE), gw2_outcome);
    match &outcome {
        Ok(_) => tracing::info!("Settings › About you: Guild Wars 2 {action} answered"),
        Err(why) => tracing::warn!("Settings › About you: Guild Wars 2 {action} not answered: {why}"),
    }
    outcome.map_err(str::to_owned)
}

/// No answer to a request for a new conversation: he may still see to it.
const AFRESH_UNSURE: &str = "His brain didn't answer in time. It may still be done: his next answer shows whether he remembers this conversation.";

/// What his page's answer to it means for Settings: the brain's words once
/// it is done, or why it isn't.
fn afresh_outcome(answer: &serde_json::Value) -> Result<String, &str> {
    if let Some(why) = answer.get("refused") {
        return Err(match why.as_str() {
            Some("offline") => companion::NOT_CONNECTED,
            Some("unsupported") => "His brain is from before this: update it.",
            Some("dropped" | "silent") => AFRESH_UNSURE,
            _ => "His brain couldn't read that request.",
        });
    }
    match (answer.get("text").and_then(serde_json::Value::as_str), answer.get("done").and_then(serde_json::Value::as_bool)) {
        (Some(text), Some(true)) => Ok(text.to_owned()),
        (Some(text), Some(false)) => Err(text),
        _ => Err("His window's answer didn't make sense."),
    }
}

/// Settings › About you: a new conversation at this desk (plan 27). The brain
/// deletes the one so far ([`ask_through_his_page`]).
#[tauri::command]
async fn begin_afresh(app: AppHandle, webview: tauri::Webview) -> Result<String, String> {
    from_the_control(webview.label())?;
    let heard = ask_through_his_page(&app, COMPANION_AFRESH_EVENT, |id| serde_json::json!({ "id": id })).await?;
    let outcome = heard.as_ref().map_or(Err(AFRESH_UNSURE), afresh_outcome);
    match &outcome {
        Ok(_) => tracing::info!("Settings › About you: a new conversation was begun"),
        Err(why) => tracing::warn!("Settings › About you: no new conversation: {why}"),
    }
    outcome.map_err(str::to_owned)
}

/// His banner on Discord, for Settings: his words, whether it is up (None:
/// nothing can be done about it from this desk), and the picture, a PNG in
/// base64.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct BannerSaid {
    text: String,
    up: Option<bool>,
    picture: String,
}

/// No answer about his banner: he may still see to it.
const BANNER_UNSURE: &str = "His brain didn't answer in time. It may still be done: his profile on Discord shows whether it is.";

/// What his page's answer about it means for Settings.
fn banner_outcome(answer: &serde_json::Value) -> Result<BannerSaid, &'static str> {
    if let Some(why) = answer.get("refused") {
        return Err(match why.as_str() {
            Some("offline") => companion::NOT_CONNECTED,
            Some("unsupported") => "His brain is from before this: update it.",
            Some("dropped" | "silent") => BANNER_UNSURE,
            _ => "His brain couldn't read that request.",
        });
    }
    let said = |field: &str| answer.get(field).and_then(serde_json::Value::as_str).map(str::to_owned);
    match (said("text"), answer.get("up"), said("picture")) {
        (Some(text), Some(up), Some(picture)) if up.is_null() || up.is_boolean() => Ok(BannerSaid { text, up: up.as_bool(), picture }),
        _ => Err("His window's answer didn't make sense."),
    }
}

/// Settings › Discord: see his banner there, put it up or take it down (plan
/// 28, F23). The brain has the picture ([`ask_through_his_page`]).
#[tauri::command]
async fn banner_ask(app: AppHandle, webview: tauri::Webview, action: String) -> Result<BannerSaid, String> {
    from_the_control(webview.label())?;
    if !["status", "put_up", "take_down"].contains(&action.as_str()) {
        return Err(format!("He can't do that with his banner: {action:?}"));
    }
    let heard = ask_through_his_page(&app, COMPANION_BANNER_EVENT, |id| serde_json::json!({ "id": id, "action": action })).await?;
    let outcome = heard.as_ref().map_or(Err(BANNER_UNSURE), banner_outcome);
    match &outcome {
        Ok(said) => tracing::info!(up = ?said.up, "Settings › Discord: his banner, {action}: answered"),
        Err(why) => tracing::warn!("Settings › Discord: his banner, {action}: {why}"),
    }
    outcome.map_err(str::to_owned)
}

/// What Settings › Plex may ask, as `PlexAction` has it: the log says which.
const PLEX_ACTIONS: [&str; 16] = [
    "status", "sign_in", "stop_sign_in", "sign_out", "add_library", "scan", "show", "hide", "places", "place", "find", "allow", "remove",
    "cinema", "end_evening", "drop_film",
];
/// No answer about the films: he may still see to it.
const PLEX_UNSURE: &str = "His brain didn't answer in time. It may still be done: come back to this window to see.";

/// What his page's answer about them means for Settings, whose page reads it.
fn plex_outcome(answer: &serde_json::Value) -> Result<serde_json::Value, &'static str> {
    if let Some(why) = answer.get("refused") {
        return Err(match why.as_str() {
            Some("offline") => companion::NOT_CONNECTED,
            Some("unsupported") => "His brain is from before this: update it.",
            Some("dropped" | "silent") => PLEX_UNSURE,
            _ => "His brain couldn't read that request.",
        });
    }
    let whole = ["text", "done", "state", "places", "people", "cinema"].iter().all(|field| answer.get(field).is_some());
    whole.then(|| answer.clone()).ok_or("His window's answer didn't make sense.")
}

/// Settings › Plex (plan 29, C3): how the Plex server by his brain stands and
/// who may ask him for a film, or something done about it
/// ([`ask_through_his_page`]). Logs the action alone: the rest names folders
/// and people.
#[tauri::command]
async fn plex_ask(app: AppHandle, webview: tauri::Webview, ask: serde_json::Value) -> Result<serde_json::Value, String> {
    from_the_control(webview.label())?;
    let asked = ask.get("action").and_then(serde_json::Value::as_str);
    let Some(action) = PLEX_ACTIONS.into_iter().find(|known| Some(*known) == asked) else {
        return Err("He can't do that with your films.".to_owned());
    };
    let heard = ask_through_his_page(&app, COMPANION_PLEX_EVENT, |id| serde_json::json!({ "id": id, "ask": ask })).await?;
    let outcome = heard.as_ref().map_or(Err(PLEX_UNSURE), plex_outcome);
    match &outcome {
        Ok(_) if ["status", "places", "find", "cinema"].contains(&action) => {}
        Ok(said) => tracing::info!(done = %said["done"], "Settings › Plex: {action} answered"),
        Err(why) => tracing::warn!("Settings › Plex: {action} not answered: {why}"),
    }
    outcome.map_err(str::to_owned)
}

/// The page of Plex's on which the owner lets him in, as his brain has it:
/// that site's and no other.
fn plex_approval(url: &str) -> Result<&str, String> {
    let plain = url.len() <= 2000 && url.bytes().all(|b| b.is_ascii_graphic() && !b"\"<>\\^`{|}".contains(&b));
    if plain && url.starts_with("https://app.plex.tv/auth#?") {
        return Ok(url);
    }
    Err("That isn't Plex's page for it, so it wasn't opened.".to_owned())
}

/// Open that page in the owner's browser.
#[tauri::command]
async fn open_plex_approval(webview: tauri::Webview, url: String) -> Result<(), String> {
    from_the_control(webview.label())?;
    waiting(move || setup::open(plex_approval(&url)?)).await
}

/// Settings › Plex: whether Plex Media Server is installed on this PC, and
/// what is being done about it (plex_server.rs). Only Fritz's Settings.
#[tauri::command]
async fn plex_server_status(webview: tauri::Webview) -> Result<plex_server::Status, String> {
    from_the_control(webview.label())?;
    Ok(plex_server::get()?.status())
}

/// Settings › Plex's *Install it…* and *Update Plex…*: which version Plex
/// has, and how big, for the owner to say yes to.
#[tauri::command]
async fn look_for_plex(webview: tauri::Webview) -> Result<plex_server::Offer, String> {
    from_the_control(webview.label())?;
    waiting(|| plex_server::get()?.look()).await
}

/// The yes: fetched from Plex, checked, and put in, which Windows asks the
/// owner about. For the server on this PC, whoever runs his brain.
#[tauri::command]
async fn install_plex(webview: tauri::Webview) -> Result<plex_server::Status, String> {
    from_the_control(webview.label())?;
    plex_server::get()?.install()
}

/// Settings › Plex's *Stop*: the fetch ends at its next piece.
#[tauri::command]
async fn stop_plex_install(webview: tauri::Webview) -> Result<plex_server::Status, String> {
    from_the_control(webview.label())?;
    Ok(plex_server::get()?.stop())
}

/// Settings › Plex's *Start it*, and *Open the page again* for one that has
/// no owner yet: it opens that page as it starts.
#[tauri::command]
async fn start_plex(webview: tauri::Webview) -> Result<plex_server::Status, String> {
    from_the_control(webview.label())?;
    plex_server::get()?.start()
}

/// A folder of films or shows, chosen in Windows' own window, for a Plex
/// server on this PC; None when none was.
#[tauri::command]
async fn choose_films(webview: tauri::Webview) -> Result<Option<String>, String> {
    from_the_control(webview.label())?;
    let over = webview.window().hwnd().map_err(|e| e.to_string())?.0 as isize;
    waiting(move || {
        choose::folder(over, "The folder your films or shows are in")?
            .map(|folder| folder.into_os_string().into_string().map_err(|_| "Plex can't be told that folder's name.".to_owned()))
            .transpose()
    })
    .await
}

/// The avatar's page says what became of Settings' request `id`.
#[tauri::command]
async fn companion_gw2_answer(webview: tauri::Webview, id: u64, answer: serde_json::Value) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    match stop_awaiting_gw2(id) {
        Some(waiting) => {
            if waiting.send(answer).is_err() {
                tracing::warn!(id, "his page answered Settings' request as its wait ended");
            }
        }
        None => tracing::warn!(id, "his page answered Settings' request after its wait"),
    }
    Ok(())
}

/// The avatar's page takes clip `id` (`ptt:clip`): its PCM16 bytes, raw
/// (an ArrayBuffer on the page's side), or why not when it isn't waiting
/// (taken, replaced by a newer one, or waited too long).
#[tauri::command]
async fn ptt_take(webview: tauri::Webview, id: u64) -> Result<tauri::ipc::Response, String> {
    from_the_avatar(webview.label())?;
    audio_in::take_for_page(id)
        .map(tauri::ipc::Response::new)
        .ok_or_else(|| "That clip isn't waiting any more.".to_owned())
}

/// Whether his voice's files are in his folder (Kokoro, espeak-ng and ONNX
/// Runtime, as Settings › Voice or `scripts/fetch_voice.py` puts them
/// there), for his page to say in its hello whether he speaks. Files only:
/// nothing is loaded.
#[tauri::command]
async fn tts_ready(webview: tauri::Webview) -> Result<bool, String> {
    from_the_avatar(webview.label())?;
    Ok(kokoro_tts::installed())
}

/// One of his sentences, spoken in the voice Settings names (George if it
/// names none he has): 24 kHz mono samples, f32 little-endian, raw (an
/// ArrayBuffer on the page's side, a Float32Array over it), or why not.
/// Kokoro is loaded by the first, and kept until a quiet spell; one sentence is spoken at a
/// time, on a blocking thread.
#[tauri::command]
async fn tts_synthesize(webview: tauri::Webview, text: String) -> Result<tauri::ipc::Response, String> {
    from_the_avatar(webview.label())?;
    spoken(text, settings::get().audio.tts_voice).await
}

/// `text` in `voice`, as a page takes it.
async fn spoken(text: String, voice: String) -> Result<tauri::ipc::Response, String> {
    let samples = tauri::async_runtime::spawn_blocking(move || kokoro_tts::synthesize(&text, &voice))
        .await
        .map_err(|e| format!("his voice stopped: {e}"))?;
    samples
        .map(|samples| tauri::ipc::Response::new(kokoro_tts::le_bytes(&samples)))
        .map_err(|e| e.to_string())
}

/// The avatar's page says whether it sent clip `id` on to the brain, and if
/// not, why (cut to a line for the log).
#[tauri::command]
async fn ptt_sent(webview: tauri::Webview, id: u64, sent: bool, why: Option<String>) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    if sent {
        tracing::info!(id, "push-to-talk: clip sent to the brain");
    } else {
        let why = why.map(|w| printable(&w, 200)).unwrap_or_default();
        tracing::warn!(id, "push-to-talk: clip not sent: {why}");
    }
    Ok(())
}

/// A turn asked from a window (Settings › Brain's Ask): the avatar's page
/// asks it, and his bubble shows the reply.
#[tauri::command]
async fn companion_say(app: AppHandle, text: String) -> Result<(), String> {
    ask_the_brain(&app, &text, "Settings").await
}

/// His page's word on a turn as it ended, a note in his voice, or a
/// reminder as it came (plan 22, R3): kept for What he said, in memory
/// only, and sent to its window alone.
#[tauri::command]
async fn avatar_said(app: AppHandle, webview: tauri::Webview, said: said::Report) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    let kept = said::keep(&said)?;
    said::tell(&app, &kept);
    Ok(())
}

/// What his bubble says now that a turn has ended, for a screen reader
/// (announce.rs; plan 22, R34). One *What he said* has too (`logged`) is
/// read there while that window is in front, its list being a live one.
#[tauri::command]
async fn avatar_announce(app: AppHandle, webview: tauri::Webview, words: String, logged: bool) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    if logged && said::in_front(&app) {
        return Ok(());
    }
    waiting(move || announce::say(&app, &words)).await
}

/// His page's answer to a tip offered it (tips.rs): whether it showed.
#[tauri::command]
async fn avatar_tipped(app: AppHandle, webview: tauri::Webview, tip: String, shown: bool) -> Result<(), String> {
    from_the_avatar(webview.label())?;
    tips::answered(&app, &tip, shown)
}

/// What he said's commands are its own.
fn from_the_said(label: &str) -> Result<(), String> {
    if label == said::LABEL {
        Ok(())
    } else {
        Err(format!("only What he said may do that, not {label:?}"))
    }
}

/// Every entry kept, oldest first, for What he said as it loads.
#[tauri::command]
async fn said_now(webview: tauri::Webview) -> Result<Vec<said::Kept>, String> {
    from_the_said(webview.label())?;
    Ok(said::all())
}

/// A link in What he said, opened in the owner's browser: only one an
/// entry kept holds, an http or https address with a host (`said::link`).
#[tauri::command]
async fn said_open(webview: tauri::Webview, url: String) -> Result<(), String> {
    from_the_said(webview.label())?;
    let url = said::link(&url)?;
    waiting(move || setup::open(url.as_str())).await
}

/// What he said's Close and Esc: the keyboard handed back, then hidden.
#[tauri::command]
async fn said_close(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_said(webview.label())?;
    said::close(&app);
    Ok(())
}

/// The prompt's commands are its own.
fn from_the_prompt(label: &str) -> Result<(), String> {
    if label == prompt::LABEL {
        Ok(())
    } else {
        Err(format!("only Fritz's prompt may do that, not {label:?}"))
    }
}

/// The prompt's Enter: ask the brain, and close the prompt once the turn is
/// taken. A refusal leaves it open, with the draft and the shell's words.
#[tauri::command]
async fn prompt_say(app: AppHandle, webview: tauri::Webview, text: String) -> Result<(), String> {
    from_the_prompt(webview.label())?;
    let open = prompt::opens();
    ask_the_brain(&app, &text, "the prompt").await?;
    prompt::close_later(&app, prompt::Why::Sent, open);
    Ok(())
}

/// The prompt's Esc.
#[tauri::command]
async fn prompt_close(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_prompt(webview.label())?;
    prompt::close_later(&app, prompt::Why::Esc, prompt::opens());
    Ok(())
}

/// The prompt's *Earlier ›*: What he said opens in its place, with the
/// keyboard (`prompt::earlier`).
#[tauri::command]
async fn prompt_earlier(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_prompt(webview.label())?;
    prompt::earlier(&app, prompt::opens());
    Ok(())
}

/// The prompt's Esc with nothing typed: Never mind, as his menu's is.
#[tauri::command]
async fn never_mind(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_prompt(webview.label())?;
    crate::tell_never_mind(&app);
    Ok(())
}

/// The prompt's page has mounted and listens: its hotkey may open it now.
#[tauri::command]
async fn prompt_ready(app: AppHandle, webview: tauri::Webview) -> Result<(), String> {
    from_the_prompt(webview.label())?;
    let pretend = prompt::pretend_kind(cfg!(debug_assertions), std::env::var_os(prompt::PRETEND_ENV));
    prompt::page_ready(&app, pretend);
    Ok(())
}

/// The link now, for a window that opens after the last report.
#[tauri::command]
async fn companion_status() -> Result<companion::CompanionStatus, String> {
    once_looked_for(link_here).await
}

/// The owner's Reconnect: the avatar's page asks for its config again and
/// connects anew, even with nothing changed.
#[tauri::command]
async fn companion_connect(app: AppHandle) {
    reconnect(&app);
}

/// His page asks for its config again and connects anew: Settings ›
/// Brain's Reconnect, and his menu's while he isn't connected (R4).
pub(crate) fn reconnect(app: &AppHandle) {
    let _ = app.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ());
}

pub fn run() {
    logs::install_panic_hook();
    logs::startup(&format!(
        "=== start {} pid {} exe {}",
        env!("CARGO_PKG_VERSION"),
        std::process::id(),
        std::env::current_exe().map_or_else(|_| "?".to_owned(), |p| p.display().to_string())
    ));
    if !single::first() {
        return;
    }
    // Before there is a window, or a second thread, and said when it matters.
    let _ = cinema_box::elsewhere();
    lost_page::begin();
    windows_ext::set_dpi_awareness();
    windows_ext::end_before_his_brain();
    // Before the app is built, so a window's first get_settings sees them.
    let (loaded, repaired) = settings::load();
    logs::startup(&format!("settings: {}", loaded.describe()));
    for problem in &repaired {
        logs::startup(&format!("settings: {problem}; put back to its default"));
    }
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().with_handler(on_shortcut).build())
        .plugin(tauri::plugin::Builder::<tauri::Wry>::new("lost-page").on_webview_ready(lost_page::watch).build())
        .invoke_handler(tauri::generate_handler![
            avatar_handshake,
            avatar_beat,
            set_avatar_mode,
            avatar_status,
            avatar_visit,
            avatar_presence,
            avatar_visit_home,
            avatar_placed,
            avatar_renderer,
            tour_start,
            tour_left,
            tour_status,
            tour_press,
            tour_sound,
            avatar_tour_step_done,
            avatar_tour_shows,
            avatar_tour_stop,
            avatar_tour_gone,
            avatar_vrm,
            get_settings,
            settings_kept,
            first_day,
            set_setting,
            set_hotkey,
            autostart_status,
            set_autostart,
            hotkeys_bound,
            hotkeys_typed,
            mouse_hook_status,
            sharing_refused,
            power_display,
            power_easy,
            avatar_away,
            avatar_quiet,
            avatar_pictures,
            wallpaper_covered,
            wallpaper_fritz,
            wallpaper_doing,
            wallpaper_screen,
            wallpaper_clock,
            companion_widget,
            companion_widgets_fed,
            widgets_now,
            peek_study,
            ask_him,
            widget_states,
            place_widget,
            unplace_widget,
            widget_sizes_seen,
            widget_layout_view,
            cursor_now,
            set_parked,
            avatar_model,
            model_bytes,
            open_folder,
            reload_model,
            choose_model,
            avatar_loaded,
            avatar_page,
            set_hit_rects,
            control_opening,
            get_token_present,
            set_token,
            companion_config,
            cinema_here,
            companion_report,
            companion_status,
            companion_connect,
            companion_say,
            companion_take,
            companion_said,
            gw2_ask,
            begin_afresh,
            banner_ask,
            plex_ask,
            open_plex_approval,
            plex_server_status,
            look_for_plex,
            install_plex,
            stop_plex_install,
            start_plex,
            choose_films,
            companion_gw2_answer,
            ptt_take,
            ptt_sent,
            tts_ready,
            tts_synthesize,
            voice_status,
            fetch_voice,
            hear_voice,
            microphones,
            try_microphone,
            stop_trying,
            mute_microphone,
            hearing_status,
            fetch_hearing,
            google_parts_status,
            fetch_google_parts,
            stop_google_parts,
            remove_google_parts,
            converter_status,
            fetch_converter,
            stop_converter,
            remove_converter,
            web_server_status,
            fetch_web_server,
            stop_web_server,
            remove_web_server,
            cinema_status,
            set_cinema_on,
            door_status,
            set_door_name,
            set_door_rule,
            try_door,
            google_client,
            set_google_client,
            google_account,
            sign_in_to_google,
            open_google_sign_in,
            stop_google_sign_in,
            set_google_enabled,
            forget_google,
            update_status,
            look_for_update,
            fetch_update,
            stop_update,
            update_fritz,
            avatar_answering,
            avatar_stoppable,
            avatar_doing,
            brain_host_status,
            set_brain_hosted,
            restart_brain,
            bring_status,
            look_to_bring,
            bring_over,
            setup_status,
            setup_ollama,
            setup_ollama_memory,
            setup_models,
            stop_setup_models,
            check_discord,
            keep_discord,
            forget_discord,
            setup_choose,
            find_place,
            open_his_settings,
            open_his_panel,
            open_his_chat,
            open_page,
            brain_already_here,
            prompt_say,
            prompt_close,
            prompt_earlier,
            never_mind,
            prompt_ready,
            avatar_said,
            avatar_announce,
            avatar_tipped,
            said_now,
            said_open,
            said_close
        ])
        .setup(move |app| {
            let handle = app.handle().clone();
            init_logging();
            tracing::info!(version = env!("CARGO_PKG_VERSION"), "Mister Fritz starting");
            tracing::info!(settings = %loaded.describe(), "settings");
            match kokoro_tts::Assets::in_dir(&kokoro_tts::dir()).missing() {
                missing if missing.is_empty() => tracing::info!("voice: installed"),
                missing => tracing::info!("voice: not installed (no {})", missing.join(", ")),
            }
            for problem in &repaired {
                tracing::warn!(%problem, "a setting was put back to its default");
            }
            // The Startup folder's shortcut mended, off the main thread: it
            // is COM's work, and nothing at start waits on it.
            let version = app.package_info().version.to_string();
            if let Err(e) = std::thread::Builder::new()
                .name("autostart-at-start".into())
                .spawn(move || autostart::at_start(&version))
            {
                tracing::warn!(error = %e, "couldn't start the look at the Startup folder");
            }
            // Before the avatar's window, which asks what to connect with;
            // the windows made already wait for it (once_looked_for). Once
            // his brain answers, his page is told to connect now: its own tries may
            // have come to a long wait, and the port is new at every start.
            let h = handle.clone();
            hearing::clear_unfinished(&brain_host::home());
            google_parts::clear_unfinished(&brain_host::home());
            converter::clear_unfinished(&brain_host::home());
            web_server::clear_unfinished(&brain_host::home());
            let settings = handle.clone();
            cinema_door::heard_by(move || {
                let _ = settings.emit_to(CONTROL_LABEL, cinema_door::STATUS_EVENT, cinema_door::status());
                cinema_host::changed();
            });
            if let Err(e) = bring::clear_unfinished(&brain_host::home()) {
                tracing::warn!(error = %e, "what was left of bringing him over stays for now");
            }
            brain_host::init(app.package_info().version.to_string(), move |s| {
                let _ = h.emit_to(CONTROL_LABEL, brain_host::STATUS_EVENT, s);
                // Starting or not is the link's to say too (R4).
                tell_link(&h);
                if s.state == brain_host::Standing::Running {
                    let _ = h.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ());
                }
            });
            let h = handle.clone();
            cinema_host::init(move || {
                let _ = h.emit_to(CONTROL_LABEL, cinema_host::STATUS_EVENT, cinema_host::status());
                let _ = h.emit_to(OVERLAY_LABEL, cinema_host::HERE_EVENT, ());
            });
            let h = handle.clone();
            plex_server::init(data_dir().join("plex"), move |s| {
                let _ = h.emit_to(CONTROL_LABEL, plex_server::STATUS_EVENT, s);
                taskbar::fill(&h, taskbar::What::Plex, (s.stage == plex_server::Stage::Fetching).then_some((s.got, s.size)));
            });
            // Whenever there is another version to offer, it is here, or there
            // is none any more, the tray's menu says so.
            let h = handle.clone();
            let shown = Mutex::new(None);
            updates::init(&app.package_info().version.to_string(), move |s| {
                let _ = h.emit_to(CONTROL_LABEL, updates::STATUS_EVENT, s);
                taskbar::fill(&h, taskbar::What::Update, (s.stage == updates::Stage::Fetching && !s.stopping).then_some((s.got, s.size)));
                let offered = updates::offered();
                let mut shown = shown.lock().unwrap_or_else(|e| e.into_inner());
                if *shown != offered {
                    *shown = offered;
                    tray::refresh(&h);
                }
            });
            let s = settings::get();
            hit_shape::init();
            overlay_windows::init(app);
            prompt::adopt(app);
            text_size::at_start(&handle);
            sharing::at_start(&handle);
            if s.avatar.parked {
                overlay_windows::set_parked(&handle, true);
            }
            // Muted at the last quit, muted still: told before any key is
            // taken, so no press can open the microphone first.
            audio_in::set_muted(s.audio.muted);
            // Before the tray, whose menu shows them.
            hotkeys::register(&handle, &s.hotkeys, s.audio.muted);
            tray::build(&handle)?;
            // His menu is the tray's, shown on its window.
            popup::adopt(&handle);
            if let Some(path) = foreground_log_path(&s) {
                foreground_log::start(handle.clone(), path);
            } else {
                tracing::info!("the foreground log is off (diagnostics.foregroundLog)");
            }
            cover::start(handle.clone());
            power::start(handle.clone());
            wallpaper::start(handle.clone());
            avatar_state::start_saver(handle.clone());
            open_avatar(&handle);
            cursor::start(handle.clone());
            hook::start(
                handle.clone(),
                hook::while_hidden_wanted(cfg!(debug_assertions), std::env::var_os(hook::WHILE_HIDDEN_ENV)),
                hook::pretend_click(cfg!(debug_assertions), std::env::var_os(hook::PRETEND_CLICK_ENV)),
            );
            let (has_token, halfway) = (token_present(), left_halfway());
            if companion::shows_control_at_start(has_token, halfway, std::env::var_os(SHOW_SETTINGS_ENV).is_some()) {
                if !has_token || halfway {
                    let why = if halfway { "it was left halfway" } else { "no companion token yet" };
                    logs::startup(&format!("the first run opens in Settings: {why}"));
                    tracing::info!("the first run opens in Settings: {why}");
                }
                show_control_when_clear(handle.clone());
            }
            tips::updated(&handle, has_token && !halfway);
            let h = handle.clone();
            single::listen(move || started_again(&h));
            logs::startup("started");
            Ok(())
        })
        .on_page_load(|webview, payload| {
            if webview.label() == prompt::LABEL && payload.event() == PageLoadEvent::Started {
                prompt::on_page_started(webview.app_handle());
            }
            // His page loading, for the first time or again: the load is
            // numbered, and the shape the page before it sent forgotten.
            if webview.label() == OVERLAY_LABEL && payload.event() == PageLoadEvent::Started {
                let page = hit_shape::page_started();
                tracing::debug!(page, "his page starts loading");
            }
        })
        .on_window_event(|window, event| {
            if window.label() == OVERLAY_LABEL {
                overlay_windows::on_window_event(window.app_handle(), event);
                if matches!(event, WindowEvent::Destroyed) {
                    // Nothing is worn by a page that is gone.
                    *WEARING.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    companion_page_gone(window.app_handle());
                    hit_shape::forget();
                }
            } else if window.label() == prompt::LABEL {
                prompt::on_window_event(window.app_handle(), event);
            } else if window.label() == tour_panel::LABEL {
                tour_panel::on_window_event(window.app_handle(), event);
            } else if window.label() == said::LABEL {
                said::on_window_event(window.app_handle(), event);
            } else if wallpaper::is_wallpaper(window.label()) {
                // Only the shell takes the study scene down (it destroys,
                // which asks no one): a close from anyone else is refused.
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                }
            } else if hides_on_close(window.label()) {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    let _ = window.hide();
                    settings_away(window.app_handle(), false);
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("Mister Fritz couldn't start");
    app.run(|app, event| match event {
        // The avatar window closing (Alt+F4 in Arrange) leaves the tray up;
        // only Quit ends the app.
        RunEvent::ExitRequested {
            code: None, api, ..
        } => api.prevent_exit(),
        RunEvent::Exit => {
            session_ends(app);
            logs::startup("stopped");
        }
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    /// The key Tauri looks up for a parameter: `#[tauri::command]` defaults to
    /// lowerCamelCase (`arrange_gen` is sent as `arrangeGen`), so the fixture
    /// holds the wire keys, and this maps the Rust names onto them.
    fn wire_key(param: &str) -> String {
        let mut parts = param.split('_').filter(|s| !s.is_empty());
        let mut key = parts.next().unwrap_or_default().to_owned();
        for part in parts {
            let mut c = part.chars();
            if let Some(first) = c.next() {
                key.extend(first.to_uppercase());
                key.push_str(c.as_str());
            }
        }
        key
    }

    /// What was chosen is looked at before it is kept, and he puts it on once
    /// it is.
    #[test]
    fn a_chosen_model_is_one_he_can_try_on() {
        let dir = crate::scratch::run().join("choose-model");
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, bytes: &[u8]| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            super::to_wear(&path).map(|p| assert_eq!(p, path.to_str().unwrap()))
        };
        let glb = |starts: &[u8], json: &str| {
            let part = [&(json.len() as u32).to_le_bytes()[..], b"JSON", json.as_bytes()].concat();
            [starts, &2u32.to_le_bytes(), &(12 + part.len() as u32).to_le_bytes(), &part].concat()
        };
        let mine = glb(b"glTF", r#"{"asset":{},"extensions":{"VRM":{"meta":{}}}}  "#);
        assert_eq!(file("mine.vrm", &mine), Ok(()));
        assert_eq!(file("newer.vrm", &glb(b"glTF", r#"{"extensions":{"VRMC_vrm":{}}}"#)), Ok(()));
        for (name, bytes) in [
            ("picture.vrm", b"\x89PNG".to_vec()),
            ("short.vrm", b"gl".to_vec()),
            ("empty.vrm", Vec::new()),
            ("start.vrm", b"glTF".to_vec()),
            ("other.vrm", glb(b"GLTF", r#"{"extensions":{"VRM":{}}}"#)),
            // A glTF of something else, or that only names a VRM.
            ("chair.vrm", glb(b"glTF", r#"{"asset":{"generator":"VRM"},"extensions":{"KHR_lights":{}}}"#)),
            ("used.vrm", glb(b"glTF", r#"{"extensionsUsed":["VRM"]}"#)),
            ("torn.vrm", glb(b"glTF", r#"{"extensions":{"VRM":"#)),
        ] {
            assert_eq!(file(name, &bytes), Err(format!("{name} isn't a VRM model.")));
        }
        assert_eq!(file("half.vrm", &mine[..mine.len() - 1]), Err("half.vrm isn't all there: it may still be on its way.".into()));
        // The two the app carries are read as his page reads them.
        for his in ["fritz.vrm", "placeholder.vrm"] {
            let his = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../public").join(his);
            assert!(super::to_wear(&his).is_ok(), "{}", his.display());
        }
        assert_eq!(super::to_wear(&dir.join("gone.vrm")), Err("gone.vrm isn't there any more.".into()));
        assert_eq!(super::to_wear(&dir), Err("choose-model isn't there any more.".into()), "a folder");
        // Its size alone is looked at: nothing of it is written, or read.
        let big = dir.join("big.vrm");
        std::fs::File::create(&big).unwrap().set_len(super::MAX_VRM_BYTES + 1).unwrap();
        assert_eq!(super::to_wear(&big), Err("big.vrm is 257 MB, and he can load up to 256.".into()));
        std::fs::remove_dir_all(&dir).unwrap();

        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let cmd = &src[src.find("async fn choose_model(").unwrap()..];
        let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
        let then = ["from_the_control(webview.label())?;", "choose::model(over)?", "return Ok(None)", "to_wear(&file)?", "change_setting(&app, \"avatar.vrmPath\""];
        assert!(then.map(|step| cmd.find(step).expect(step)).is_sorted(), "{cmd}");
    }

    /// The owner's model: `avatar.vrmPath` when set, else `avatar\fritz.vrm`
    /// in the data folder.
    #[test]
    fn the_model_is_where_the_settings_say() {
        let mut s = crate::settings::Settings::default();
        assert_eq!(
            super::model_path(&s),
            crate::settings::app_dir().join("avatar").join("fritz.vrm")
        );
        s.avatar.vrm_path = Some("D:\\models\\fritz-v2.vrm".into());
        assert_eq!(super::model_path(&s), std::path::PathBuf::from("D:\\models\\fritz-v2.vrm"));
    }

    /// The fixture's events are the shell's: each has its Rust half here or
    /// in overlay_machine.rs (status), and its page half in the TS tests.
    #[test]
    fn the_events_are_the_wire_contract() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let events = fixture["events"].as_object().unwrap();
        assert_eq!(events["settings"], super::SETTINGS_EVENT);
        assert_eq!(events["power"], crate::power::DISPLAY_EVENT);
        assert_eq!(events["easy"], crate::easy::EASY_EVENT);
        assert_eq!(events["status"], crate::overlay_machine::OVERLAY_STATUS_EVENT);
        assert_eq!(events["cursor"], crate::cursor::CURSOR_EVENT);
        assert_eq!(events["reload"], super::RELOAD_EVENT);
        assert_eq!(events["neverMind"], super::NEVER_MIND_EVENT);
        assert_eq!(events["away"], super::AWAY_EVENT);
        assert_eq!(events["quiet"], super::QUIET_EVENT);
        assert_eq!(events["refused"], super::REFUSED_EVENT);
        assert_eq!(events["tip"], crate::tips::TIP_EVENT);
        assert_eq!(
            fixture["refusedWhy"],
            serde_json::json!([crate::prompt::REFUSED_ARRANGING, crate::prompt::REFUSED_NOT_GIVEN, crate::prompt::REFUSED_NOT_READY])
        );
        assert_eq!(events["greet"], crate::prompt::GREET_EVENT);
        assert_eq!(events["loaded"], super::LOADED_EVENT);
        assert_eq!(events["companionStatus"], super::COMPANION_STATUS_EVENT);
        assert_eq!(events["companionConfig"], super::COMPANION_CONFIG_EVENT);
        assert_eq!(events["companionSay"], super::COMPANION_SAY_EVENT);
        assert_eq!(events["companionGw2"], super::COMPANION_GW2_EVENT);
        assert_eq!(events["companionAfresh"], super::COMPANION_AFRESH_EVENT);
        assert_eq!(events["companionBanner"], super::COMPANION_BANNER_EVENT);
        assert_eq!(events["companionPlex"], super::COMPANION_PLEX_EVENT);
        assert_eq!(events["hookStatus"], crate::hook::STATUS_EVENT);
        assert_eq!(events["promptWaiting"], crate::prompt::WAITING_EVENT);
        assert_eq!(events["pttListening"], super::PTT_LISTENING_EVENT);
        assert_eq!(events["pttRefused"], super::PTT_REFUSED_EVENT);
        assert_eq!(events["pttNothing"], super::PTT_NOTHING_EVENT);
        assert_eq!(events["pttClip"], super::PTT_CLIP_EVENT);
        assert_eq!(events["pttLevel"], super::PTT_LEVEL_EVENT);
        assert_eq!(events["pttEsc"], super::PTT_ESC_EVENT);
        assert_eq!(events["micLevel"], super::MIC_LEVEL_EVENT);
        assert_eq!(events["wallpaperCovered"], crate::wallpaper::COVERED_EVENT);
        assert_eq!(events["wallpaperFritz"], crate::wallpaper::FRITZ_EVENT);
        assert_eq!(events["wallpaperDoing"], super::DOING_EVENT);
        assert_eq!(fixture["doings"], serde_json::json!(super::DOINGS));
        assert_eq!(events["wallpaperPortal"], crate::wallpaper::PORTAL_EVENT);
        assert_eq!(events["wallpaperSpotlight"], crate::wallpaper::SPOTLIGHT_EVENT);
        assert_eq!(events["widgetSeen"], crate::widget_feed::SEEN_EVENT);
        assert_eq!(events["widgetGone"], crate::widget_feed::GONE_EVENT);
        assert_eq!(events["widgetStates"], crate::widget_feed::STATES_EVENT);
        assert_eq!(events["hotkeysBound"], crate::hotkeys::BOUND_EVENT);
        assert_eq!(events["wallpaperScreen"], crate::wallpaper::SCREEN_EVENT);
        assert_eq!(events["widgetSizes"], crate::widget_layout::SIZES_EVENT);
        assert_eq!(events["voiceStatus"], crate::voice_fetch::STATUS_EVENT);
        assert_eq!(events["hearingStatus"], crate::hearing::STATUS_EVENT);
        assert_eq!(events["googleParts"], crate::google_parts::STATUS_EVENT);
        assert_eq!(events["converter"], crate::converter::STATUS_EVENT);
        assert_eq!(events["webServer"], crate::web_server::STATUS_EVENT);
        assert_eq!(events["door"], crate::cinema_door::STATUS_EVENT);
        assert_eq!(events["cinema"], crate::cinema_host::STATUS_EVENT);
        assert_eq!(events["cinemaHere"], crate::cinema_host::HERE_EVENT);
        assert_eq!(events["googleSignIn"], crate::google_account::SIGN_IN_EVENT);
        assert_eq!(events["plexServer"], crate::plex_server::STATUS_EVENT);
        assert_eq!(events["brainHost"], crate::brain_host::STATUS_EVENT);
        assert_eq!(events["bringStatus"], crate::bring::STATUS_EVENT);
        assert_eq!(events["setupModels"], crate::setup::MODELS_EVENT);
        assert_eq!(events["updateStatus"], crate::updates::STATUS_EVENT);
        assert_eq!(events["controlSection"], super::CONTROL_SECTION_EVENT);
        assert_eq!(events["controlClosed"], super::CONTROL_CLOSED_EVENT);
        assert_eq!(events["controlShown"], super::CONTROL_SHOWN_EVENT);
        assert_eq!(events["saidKept"], crate::said::KEPT_EVENT);
        // The tour's ten: `tour_host::tests::the_names_are_his_pages`.
        assert_eq!(events.len(), 68, "an event with no Rust half: {events:?}");
        let sorted = |v: &Value| {
            let mut k: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
            k.sort_unstable();
            serde_json::json!(k)
        };
        assert_eq!(sorted(&super::ptt_why_payload("x")), fixture["pttWhyKeys"]);
        assert_eq!(sorted(&super::ptt_listening_payload(2)), fixture["pttListeningKeys"]);
        assert_eq!(sorted(&super::ptt_nothing_payload(2, "x", true)), fixture["pttNothingKeys"]);
        assert_eq!(sorted(&super::ptt_clip_payload(3, 2400, 2, false, crate::audio_in::Heard::Well)), fixture["pttClipKeys"]);
        assert_eq!(sorted(&super::ptt_level_payload(2, 0.5)), fixture["pttLevelKeys"]);
        assert_eq!(super::ptt_level_payload(2, 0.123_456), serde_json::json!({ "press": 2, "level": 0.1235 }));
        assert_eq!(super::ptt_level_payload(2, 1.5), serde_json::json!({ "press": 2, "level": 1.0 }));
        assert_eq!(super::ptt_level_payload(2, f32::NAN)["level"], serde_json::json!(0.0), "never NaN on the wire");
        assert_eq!(
            super::ptt_clip_payload(3, 2400, 2, true, crate::audio_in::Heard::Faint),
            serde_json::json!({ "id": 3, "millis": 2400, "press": 2, "full": true, "heard": "faint" })
        );
        assert_eq!(super::ptt_nothing_payload(2, "x", true), serde_json::json!({ "press": 2, "thrown": true, "why": "x" }));
        // How long a clip may be, how often its level is told, and what is too
        // quiet: his page counts down, and warns, by the same.
        let limits = &fixture["pttLimits"];
        assert_eq!(limits["clipSeconds"], crate::audio_in::MAX_SECONDS);
        assert_eq!(limits["levelEveryMs"], crate::audio_in::LEVEL_EVERY.as_millis() as u64);
        assert_eq!(limits["faint"].as_f64().unwrap() as f32, crate::audio_in::FAINT);
        assert_eq!(limits["silent"].as_f64().unwrap() as f32, crate::audio_in::SILENT);
        assert_eq!(super::ptt_listening_payload(2), serde_json::json!({ "press": 2 }));
        // The page says why a clip went unheard in the shell's own words.
        assert_eq!(fixture["pttWords"]["brainCantHear"], crate::companion::BRAIN_CANT_HEAR);
        assert_eq!(fixture["pttWords"]["notConnected"], crate::companion::PTT_NOT_CONNECTED);
        // Shown in his bubble, so he says them of himself (plan 22, R35),
        // and those Settings' try of the microphone shows too, of nobody.
        let codes = [0x8007_0490, 0x8007_0005, 0x8889_0004, 0x8889_0010, 0x8000_4005_u32];
        let troubles = codes.map(|c| crate::audio_in::trouble(c as i32, "opening the microphone"));
        let his = [
            crate::companion::BRAIN_CANT_HEAR,
            crate::companion::HE_COULD_HEAR,
            crate::companion::HE_WILL_HEAR,
            crate::companion::PTT_NOT_CONNECTED,
            super::TOO_SHORT,
            super::CUT_SHORT,
            super::THROWN_AWAY,
        ];
        for line in his.into_iter().chain(troubles.iter().map(String::as_str)) {
            let words: Vec<String> = line.split(|c: char| !c.is_alphabetic()).map(str::to_lowercase).collect();
            assert!(!words.iter().any(|w| ["he", "him", "his", "fritz"].contains(&w.as_str())), "{line}");
        }
        // His voice's samples, as the page reads them (PR 10).
        assert_eq!(fixture["voice"]["sampleRate"], crate::kokoro_tts::SAMPLE_RATE);
        assert_eq!(fixture["voice"]["maxChars"], crate::kokoro_tts::MAX_TEXT_CHARS);
        // The voices Settings offers, and what it is told of a microphone
        // (plan 22, R32).
        let presets: Vec<_> = crate::kokoro_tts::PRESET_VOICES.iter().map(|(id, name, _)| serde_json::json!({ "id": id, "name": name })).collect();
        assert_eq!(fixture["voice"]["presets"], serde_json::json!(presets));
        assert_eq!(fixture["voice"]["default"], crate::kokoro_tts::DEFAULT_VOICE);
        assert_eq!(super::mic_level_payload(0.123_456), fixture["micLevelSample"]);
        assert_eq!(super::mic_level_payload(f32::INFINITY), serde_json::json!({ "level": 0.0 }));
        use crate::audio_in::{Heard, Microphones, Tried};
        let tried = [Some(Heard::Well), Some(Heard::Faint), Some(Heard::Nothing), None].map(|heard| Tried { heard });
        assert_eq!(serde_json::json!(tried), fixture["triedSamples"]);
        let mics = Microphones { default: Some("Headset (HyperX Cloud)".into()), names: vec!["Headset (HyperX Cloud)".into(), "Microphone (USB)".into()] };
        assert_eq!(serde_json::json!(mics), fixture["microphonesSample"]);
        assert_eq!(fixture["debug"]["pretendSayEnv"], super::PRETEND_SAY_ENV);
        assert_eq!(fixture["debug"]["pretendPromptEnv"], crate::prompt::PRETEND_ENV);
        assert_eq!(fixture["debug"]["pretendPromptWait"], crate::prompt::PRETEND_WAIT);
        let say = super::say_payload("good evening", 7);
        let mut keys: Vec<&str> = say.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(serde_json::json!(keys), fixture["sayKeys"]);
        assert_eq!((say["text"].as_str(), say["id"].as_u64()), (Some("good evening"), Some(7)));
    }

    /// `FRITZ_SHOW_SETTINGS=<section>` opens the control window there, and
    /// `wizard` at the first run; any other value only shows it. With no
    /// token yet, it opens at the first run unless a section is named. The
    /// sections are the page's ids (the fixture holds both sides to them).
    #[test]
    fn the_control_window_opens_where_it_is_told() {
        let opening = |env| super::opening(env, true, false);
        assert_eq!(opening(None), None);
        assert_eq!(opening(Some("1")), None);
        assert_eq!(opening(Some("")), None);
        assert_eq!(opening(Some("appearance")), Some("appearance"));
        assert_eq!(opening(Some(" Appearance ")), Some("appearance"));
        assert_eq!(opening(Some("model")), Some("model"));
        assert_eq!(opening(Some("appearances")), None);
        assert_eq!(opening(Some("brain")), Some("brain"));
        // The first run: no token, so the wizard, unless a section is named;
        // or when asked for, token or not.
        assert_eq!(super::opening(None, false, false), Some("wizard"));
        assert_eq!(super::opening(Some("1"), false, false), Some("wizard"));
        assert_eq!(super::opening(None, true, true), Some("wizard"), "left halfway");
        let left = |at: Option<&str>, later| super::halfway(&crate::settings::FirstRun { at: at.map(str::to_owned), later });
        assert!(left(Some("you"), false));
        assert!(!left(Some("you"), true), "put off by the owner");
        assert!(!left(None, false));
        assert_eq!(super::opening(Some("model"), true, true), Some("model"));
        assert_eq!(opening(Some("wizard")), Some("wizard"));
        assert_eq!(opening(Some(" Wizard ")), Some("wizard"));
        assert_eq!(opening(Some("wizards")), None);
        assert_eq!(super::CONTROL_WIZARD, "wizard");
        assert_eq!(super::opening(Some("model"), false, false), Some("model"));
        assert_eq!(super::CONTROL_SECTIONS[0], "fritz", "first in the window");
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let want: Vec<&str> = fixture["controlSections"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        assert_eq!(super::CONTROL_SECTIONS.to_vec(), want);
        assert_eq!(fixture["controlAnchors"], serde_json::json!(super::CONTROL_ANCHORS));
        for s in super::CONTROL_SECTIONS.into_iter().chain(super::CONTROL_ANCHORS) {
            assert_eq!(opening(Some(s)), Some(s));
        }
        for a in super::CONTROL_ANCHORS {
            assert!(super::CONTROL_SECTIONS.contains(&a.split('-').next().unwrap()), "{a} is in a section");
        }
        assert_eq!(fixture["controlWizard"], super::CONTROL_WIZARD);
        assert!(!super::CONTROL_SECTIONS.contains(&super::CONTROL_WIZARD), "the wizard isn't a section");
    }

    /// Settings at start waits while something it mustn't open over is in
    /// front, says once what, and shows when that has gone; at once if
    /// nothing is.
    #[test]
    fn settings_at_start_waits_for_a_clear_screen() {
        let mut looks = vec![None, Some("Game".to_owned()), Some("the lock screen".to_owned()), Some("Game".to_owned())];
        let (mut said, mut pauses) = (Vec::new(), 0);
        super::wait_until_clear(|| looks.pop().flatten(), |w| said.push(w.to_owned()), || pauses += 1);
        assert_eq!(said, ["Game"], "said once, for the first");
        assert_eq!(pauses, 3);
        let (mut said, mut pauses) = (Vec::<String>::new(), 0);
        super::wait_until_clear(|| None, |w| said.push(w.to_owned()), || pauses += 1);
        assert!(said.is_empty() && pauses == 0, "nothing in front: at once");
    }

    /// A tour is given in any build (plan 20, T5): a debug build's tests
    /// can't see a refusal for the others, so its code is read.
    #[test]
    fn a_tour_is_given_in_any_build() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let at = src.find("async fn tour_start(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert_eq!(body.lines().count(), 3, "{body}");
        assert!(body.contains("    from_the_control(webview.label())?;\n    tour_host::start(&app, carry_on)"), "{body}");
    }

    /// Settings' page is made before the app is set up, and asks as it
    /// loads: told before it was known that Fritz runs his brain, it opened
    /// at the first run, for somebody long past it.
    #[test]
    fn what_turns_on_who_runs_his_brain_is_told_once_that_is_known() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |of: &str| {
            let at = all.find(&format!("\n{of}(")).unwrap_or_else(|| panic!("{of}"));
            &all[at..at + all[at..].find("\n}\n").unwrap()]
        };
        for command in ["control_opening", "get_token_present", "brain_host_status", "companion_status"] {
            assert!(body(&format!("async fn {command}")).contains("    once_looked_for("), "{command}");
        }
        let waits = ["waiting(move || {", "brain_host::once_looked_for();", "Ok(ask())"];
        assert!(waits.map(|step| body("async fn once_looked_for<T: Send + 'static>").find(step).expect(step)).is_sorted());
        // The avatar's window asks for its config, which isn't held up: it
        // is made after.
        assert!(all.find("            brain_host::init(").unwrap() < all.find("            overlay_windows::init(app);").unwrap());
        let config: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let made: Vec<_> = config["app"]["windows"].as_array().unwrap().iter().map(|w| w["label"].as_str().unwrap()).collect();
        assert!(!made.contains(&crate::OVERLAY_LABEL), "{made:?}");
    }

    /// The show at start goes through the wait, never straight to the
    /// window: the first run must not open over a game or the lock screen.
    #[test]
    fn settings_at_start_is_shown_only_through_the_wait() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let at = src.find(".setup(move |app| {").unwrap();
        let setup = &src[at..];
        assert!(setup.contains("show_control_when_clear(handle.clone());"));
        assert!(!setup.contains("show_control(&handle)"), "straight to the window");
        let at = src.find("fn show_control_when_clear(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("wait_until_clear(\n            || in_front_now(control),"), "{body}");
        // Posted to the main thread, where the tray's show runs, and only if
        // Settings wasn't opened meanwhile.
        assert!(body.contains("run_on_main_thread(move || {\n            if CONTROL_SHOWN.load(Ordering::SeqCst) {"), "{body}");
        assert!(body.contains("            } else {\n                show_control(&h);"), "{body}");
        let at = src.find("pub(crate) fn show_control(").unwrap();
        let first = src[at..].lines().nth(1).unwrap().trim();
        assert_eq!(first, "CONTROL_SHOWN.store(true, Ordering::SeqCst);", "every show marks it");
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("    let _ = w.show();\n    let _ = w.unminimize();\n    let _ = app.emit_to(CONTROL_LABEL, CONTROL_SHOWN_EVENT, ());\n"), "and tells its page");
        let at = src.find("fn in_front_now(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        for gate in [
            "windows_ext::session_locked()",
            "windows_ext::fullscreen_foreground()",
            "windows_ext::busy_now()",
            "windows_ext::window_bounds(control).and_then(windows_ext::covering_app)",
        ] {
            assert!(body.contains(gate), "{gate}");
        }
    }

    #[test]
    fn only_the_control_window_hides_on_close() {
        assert!(super::hides_on_close("control"));
        assert!(!super::hides_on_close("avatar"));
        assert!(!super::hides_on_close("prompt"));
    }

    /// The prompt's close comes before the bare hide, which would leave the
    /// keyboard with a hidden window; so does the tour panel's, whose close
    /// stops the tour.
    #[test]
    fn the_prompt_branch_comes_before_the_hide_rule() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let events = &code[code.find(".on_window_event(").unwrap()..];
        let prompt = events.find("prompt::on_window_event(").expect("a prompt branch");
        let panel = events.find("} else if window.label() == tour_panel::LABEL {\n                tour_panel::on_window_event(window.app_handle(), event);").expect("a panel branch");
        let said = events.find("} else if window.label() == said::LABEL {\n                said::on_window_event(window.app_handle(), event);").expect("a said branch");
        let hide = events.find("hides_on_close(window.label())").expect("the hide rule");
        assert!(prompt < hide && panel < hide && said < hide);
        assert!(!super::hides_on_close(crate::tour_panel::LABEL));
        assert!(!super::hides_on_close(crate::said::LABEL), "its close hands the keyboard back first");
    }

    /// Only the panel presses the tour's buttons or sets its sound.
    #[test]
    fn only_the_panel_works_the_tour() {
        assert!(super::from_the_tour(crate::tour_panel::LABEL).is_ok());
        // His figure: Settings and the panel, no one else.
        assert!(super::looks_at_him(crate::tour_panel::LABEL).is_ok());
        assert!(super::looks_at_him(super::CONTROL_LABEL).is_ok());
        for other in [crate::overlay_machine::OVERLAY_LABEL, crate::prompt::LABEL, "wallpaper-0", ""] {
            assert!(super::looks_at_him(other).is_err(), "{other}");
        }
        for other in [super::CONTROL_LABEL, crate::overlay_machine::OVERLAY_LABEL, "prompt", ""] {
            assert!(super::from_the_tour(other).is_err(), "{other:?}");
        }
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn tour_sound(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("change_setting(&app, \"tour.spoken\", serde_json::Value::Bool(on))?;\n    tour_host::sound_set(&app);"), "saved first: {body}");
    }

    /// The prompt is declared hidden, and never takes the keyboard by
    /// itself: hidden is not enough (a webview made with focus takes it at
    /// every start). It can be typed in, so it is focusable; it is out of
    /// the taskbar, on top, and drawn by its page alone.
    #[test]
    fn the_prompt_window_is_declared() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let windows = conf["app"]["windows"].as_array().unwrap();
        let prompt = windows.iter().find(|w| w["label"] == crate::prompt::LABEL).expect("a prompt window");
        assert_eq!(prompt["url"], "prompt.html");
        assert_eq!(prompt["visible"], false);
        assert_eq!(prompt["focus"], false, "a hidden window must not take the keyboard");
        assert_ne!(prompt["focusable"], false, "it is typed in");
        assert_eq!(prompt["transparent"], true);
        assert_eq!(prompt["alwaysOnTop"], true);
        assert_eq!(prompt["skipTaskbar"], true);
        assert_eq!(prompt["decorations"], false);
        assert_eq!(prompt["shadow"], false);
        assert_eq!(prompt["resizable"], false);
        assert_eq!(prompt["generalAutofillEnabled"], false, "nothing it is asked is kept for autofill");
        assert_eq!((prompt["width"].as_f64(), prompt["height"].as_f64()), (Some(640.0), Some(120.0)));
    }

    /// The control window is the one tauri.conf.json declares, so the tray
    /// and the close rule find it by that label.
    #[test]
    fn the_control_window_is_declared() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let windows = conf["app"]["windows"].as_array().unwrap();
        let control = windows.iter().find(|w| w["label"] == super::CONTROL_LABEL).unwrap();
        assert_eq!(control["url"], "control.html");
        assert_eq!(control["visible"], false, "shown from the tray, never at start");
        // Hidden is not enough: a webview made with focus takes the keyboard
        // from the owner's app at every start, though no one can see it.
        assert_eq!(control["focus"], false, "a hidden window must not take the keyboard");
    }

    /// A file of `len` bytes, last written at second `at`.
    fn file(len: u64, at: u64) -> Option<super::Stamp> {
        Some(super::Stamp {
            len,
            modified: Some(std::time::UNIX_EPOCH + std::time::Duration::from_secs(at)),
        })
    }

    #[test]
    fn the_control_window_says_which_model_he_wears() {
        let mut s = crate::settings::Settings::default();
        let found = super::model_info(&s, |_| file(12_000_000, 1), None);
        assert_eq!(found.from, "folder");
        assert!(found.found && !found.too_big);
        assert_eq!(found.bytes, Some(12_000_000));
        assert!(found.path.ends_with("fritz.vrm"), "{}", found.path);
        let none = super::model_info(&s, |_| None, None);
        assert!(!none.found && !none.too_big && none.bytes.is_none());
        s.avatar.vrm_path = Some(r"D:\models\big.vrm".into());
        let big = super::model_info(&s, |_| file(super::MAX_VRM_BYTES + 1, 1), None);
        assert_eq!(big.from, "setting");
        assert!(big.found && big.too_big);
        assert_eq!(big.path, r"D:\models\big.vrm");
    }

    /// The control window reads these keys, and asks for these folders.
    #[test]
    fn the_model_and_folders_are_the_wire_contract() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let info = serde_json::to_value(super::model_info(&crate::settings::Settings::default(), |_| None, None)).unwrap();
        let mut keys: Vec<&str> = info.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        let want: Vec<&str> =
            fixture["modelInfoKeys"].as_array().unwrap().iter().map(|k| k.as_str().unwrap()).collect();
        assert_eq!(keys, want);
        assert_eq!(fixture["wearings"], serde_json::json!(super::WEARINGS));
        for which in fixture["folders"].as_array().unwrap() {
            assert!(super::folder(which.as_str().unwrap()).is_some(), "{which}");
        }
    }

    /// The page's report, as of the file `stamp` at the model's place.
    fn report(s: &crate::settings::Settings, what: &str, error: Option<&str>, stamp: Option<super::Stamp>) -> super::Wearing {
        super::Wearing {
            file: Some(super::ModelFile { path: super::model_path(s), stamp }),
            ..super::wearing_from(what, error.map(str::to_owned)).unwrap()
        }
    }

    /// What the page said it loaded reaches the control window: a model of
    /// the owner's that didn't parse is his own body, with the page's reason.
    #[test]
    fn the_page_says_what_he_wears() {
        let s = crate::settings::Settings::default();
        let before = super::model_info(&s, |_| file(5, 1), None);
        assert_eq!((before.wearing, before.changed), (None, false), "before any load");
        let failed = report(&s, "fritz", Some("That file has no VRM in it."), file(5, 1));
        let info = super::model_info(&s, |_| file(5, 1), Some(&failed));
        assert_eq!(info.wearing, Some("fritz"));
        assert_eq!(info.load_error.as_deref(), Some("That file has no VRM in it."));
        assert!(!info.changed);
        let ok = report(&s, "export", None, file(5, 1));
        let info = super::model_info(&s, |_| file(5, 1), Some(&ok));
        assert_eq!((info.wearing, info.load_error, info.changed), (Some("export"), None, false));
        // Nothing there at the last load, and nothing now: his own body, and
        // no news.
        let nothing = report(&s, "fritz", None, None);
        let info = super::model_info(&s, |_| None, Some(&nothing));
        assert_eq!((info.wearing, info.load_error, info.changed), (Some("fritz"), None, false));
        // His own body that didn't load says why, though no file is missed.
        let broken = report(&s, "placeholder", Some("/fritz.vrm: 404"), None);
        let info = super::model_info(&s, |_| None, Some(&broken));
        assert_eq!((info.wearing, info.load_error.as_deref()), (Some("placeholder"), Some("/fritz.vrm: 404")));
    }

    /// A report is of the file the page was handed: once the file there
    /// isn't that one, the window hears that it changed, and an old error
    /// is never pinned on a new file. What he wears is still as reported.
    #[test]
    fn a_report_is_of_the_file_it_was_handed() {
        let mut s = crate::settings::Settings::default();
        let failed = report(&s, "fritz", Some("That file has no VRM in it."), file(5, 1));
        let ok = report(&s, "export", None, file(5, 1));
        let nothing = report(&s, "fritz", None, None);
        let cases = [
            (&nothing, file(5, 1), "an export dropped in where there was none"),
            (&failed, file(6, 1), "the broken export replaced by a larger one"),
            (&failed, file(5, 2), "the broken export written again"),
            (&ok, None, "the export he wears taken away"),
        ];
        for (was, now, case) in cases {
            let info = super::model_info(&s, |_| now, Some(was));
            assert!(info.changed, "{case}");
            assert_eq!(info.load_error, None, "{case}");
            assert_eq!(info.wearing, Some(was.what), "{case}");
        }
        // A report the page never asked a file for matches none.
        let unasked = super::wearing_from("placeholder", None).unwrap();
        assert!(super::model_info(&s, |_| None, Some(&unasked)).changed);
        // avatar.vrmPath changed: the same stamp somewhere else is another file.
        s.avatar.vrm_path = Some(r"D:\models\other.vrm".into());
        let info = super::model_info(&s, |_| file(5, 1), Some(&failed));
        assert!(info.changed && info.load_error.is_none());
    }

    /// A file is stamped with its size and when it was written; a folder
    /// or nothing at all is no model.
    #[test]
    fn a_model_file_is_stamped() {
        let dir = crate::scratch::run().join("stamp");
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("fritz.vrm");
        std::fs::write(&f, b"vrm").unwrap();
        let st = super::stamp(&f).unwrap();
        assert_eq!(st.len, 3);
        assert_eq!(st.modified, std::fs::metadata(&f).unwrap().modified().ok());
        assert!(st.modified.is_some());
        assert_eq!(super::stamp(&dir), None, "a folder");
        assert_eq!(super::stamp(&dir.join("none.vrm")), None, "nothing");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `avatar_vrm` keeps which file it handed over (here, none at the
    /// model's place), and the page's report takes it, once.
    #[test]
    fn the_report_takes_what_was_handed() {
        let none = tauri::async_runtime::block_on(super::avatar_vrm()).err();
        assert_eq!(none.as_deref(), Some("none"));
        let s = crate::settings::get();
        let w = super::take_report("placeholder", None).unwrap();
        assert_eq!(w.file, Some(super::ModelFile { path: super::model_path(&s), stamp: None }));
        assert!(!super::model_info(&s, |_| None, Some(&w)).changed);
        assert!(super::model_info(&s, |_| file(5, 1), Some(&w)).changed);
        assert_eq!(super::take_report("placeholder", None).unwrap().file, None, "taken");
    }

    /// The owner's model is read whole, for the page and for Settings alike,
    /// unless there is none or it is too large.
    #[test]
    fn the_owners_model_is_read_if_it_can_be() {
        let dir = crate::scratch::run().join("model");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fritz.vrm");
        std::fs::write(&path, b"glTF").unwrap();
        let of = |stamp| super::owners_model(&super::ModelFile { path: path.clone(), stamp });
        assert_eq!(of(super::stamp(&path)), Ok(b"glTF".to_vec()));
        assert_eq!(of(None), Err("none".to_owned()));
        let large = super::Stamp { len: super::MAX_VRM_BYTES + 1, modified: None };
        assert!(of(Some(large)).unwrap_err().contains("is larger than"));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(of(Some(super::Stamp { len: 4, modified: None })).is_err(), "gone since");
    }

    /// Settings looks at the model without its being taken for what he
    /// loaded: only the page's own read is kept.
    #[test]
    fn looking_at_the_model_in_settings_is_not_wearing_it() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |name: &str| {
            let cmd = &src[src.find(&format!("async fn {name}(")).unwrap()..];
            cmd[..cmd.find("\n}\n").unwrap()].to_owned()
        };
        assert!(body("avatar_vrm").contains("HANDED"));
        assert!(!body("model_bytes").contains("HANDED"));
    }

    #[test]
    fn the_pages_report_is_checked() {
        assert!(super::wearing_from("a hat", None).is_err());
        let w = super::wearing_from("placeholder", Some(format!("bad\r\nfile\u{0}{}", "x".repeat(500)))).unwrap();
        let e = w.error.unwrap();
        assert!(!e.contains(['\r', '\n', '\u{0}']), "{e}");
        assert_eq!(e.chars().count(), super::LOAD_ERROR_CHARS);
        assert_eq!(super::wearing_from("export", Some("  ".into())).unwrap().error, None);
    }

    #[test]
    fn the_control_window_opens_only_fritzs_folders() {
        let data = crate::settings::app_dir();
        assert_eq!(super::folder("logs"), Some(data.clone()));
        assert_eq!(super::folder("avatar"), Some(data.join("avatar")));
        assert_eq!(super::folder("brain"), Some(crate::brain_host::home().join("logs")));
        assert_eq!(super::folder(r"C:\Windows"), None);
        assert_eq!(super::folder(""), None);
    }

    #[test]
    fn the_foreground_log_runs_only_when_asked_for() {
        let mut s = crate::settings::Settings::default();
        assert_eq!(super::foreground_log_path(&s), None);
        s.diagnostics.foreground_log = true;
        assert_eq!(
            super::foreground_log_path(&s),
            Some(crate::settings::app_dir().join("diagnostics").join("foreground.log"))
        );
    }

    #[test]
    fn wire_keys_are_lower_camel_case() {
        assert_eq!(wire_key("instance"), "instance");
        assert_eq!(wire_key("arrange_gen"), "arrangeGen");
        assert_eq!(wire_key("client_id_2"), "clientId2");
    }

    /// Every command the page calls is registered, with the argument keys
    /// the page sends (Tauri matches them to these parameters, in
    /// lowerCamelCase).
    /// The page's half is src/avatar/status.test.ts and run.test.ts, against the same
    /// fixture, so renaming one side alone fails a test.
    #[test]
    fn the_commands_are_the_wire_contract() {
        let src: String = include_str!("lib.rs")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let handlers = {
            let at = src.find("generate_handler![").expect("a handler list") + 18;
            let end = at + src[at..].find(']').unwrap();
            src[at..end]
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        };
        let commands = fixture["commands"].as_object().expect("a commands block");
        assert_eq!(commands.len(), handlers.len(), "{handlers:?}");
        for cmd in commands.values() {
            let name = cmd["name"].as_str().unwrap();
            assert!(handlers.contains(&name), "{name} isn't registered");
            let sig = format!("async fn {name}(");
            let at = src
                .find(&sig)
                .unwrap_or_else(|| panic!("no command {name}"))
                + sig.len();
            let params: Vec<String> = src[at..at + src[at..].find(')').unwrap()]
                .split(',')
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(|p| p.split(':').next().unwrap().trim())
                // The app and the calling webview are Tauri's, not the page's.
                .filter(|p| *p != "app" && *p != "webview")
                .map(wire_key)
                .collect();
            let want: Vec<&str> = cmd["args"]
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a.as_str().unwrap())
                .collect();
            assert_eq!(params, want, "{name}");
        }
    }

    /// A renderer's line is logged as one line of what prints, no longer
    /// than its cap.
    #[test]
    fn a_renderers_line_is_kept_to_one_printable_line() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn avatar_renderer(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains(r#"tracing::info!("his renderer: {}", printable(&line, RENDERER_LINE_MOST));"#), "{body}");
        assert_eq!(super::RENDERER_LINE_MOST, 400);
    }

    /// Only the avatar's page is given the token, and only it reports.
    #[test]
    fn only_the_avatars_page_holds_the_brains_session() {
        assert!(super::from_the_avatar(crate::overlay_machine::OVERLAY_LABEL).is_ok());
        for other in [super::CONTROL_LABEL, "prompt", ""] {
            assert!(super::from_the_avatar(other).is_err(), "{other:?}");
        }
    }

    /// Only Settings starts him with Windows, or stops it: the check is
    /// `set_autostart`'s first line.
    #[test]
    fn only_the_control_window_starts_him_with_windows() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let cmd = &all[all.find("async fn set_autostart(").unwrap()..];
        let body = &cmd[cmd.find("{\n").unwrap() + 2..];
        assert!(body.starts_with("    from_the_control(webview.label())?;\n"), "{}", &body[..80]);
    }

    /// Only Settings fetches his voice, his hearing or his Google parts: the
    /// check is each command's first line, before anything is started.
    #[test]
    fn only_the_control_window_fetches_his_voice() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        for cmd in [
            "fetch_voice",
            "hearing_status",
            "fetch_hearing",
            "google_parts_status",
            "fetch_google_parts",
            "stop_google_parts",
            "remove_google_parts",
            "converter_status",
            "fetch_converter",
            "stop_converter",
            "remove_converter",
            "web_server_status",
            "fetch_web_server",
            "stop_web_server",
            "remove_web_server",
            "cinema_status",
            "set_cinema_on",
            "door_status",
            "set_door_name",
            "set_door_rule",
            "try_door",
            "google_client",
            "set_google_client",
            "google_account",
            "sign_in_to_google",
            "open_google_sign_in",
            "stop_google_sign_in",
            "set_google_enabled",
            "forget_google",
        ] {
            let cmd = &all[all.find(&format!("async fn {cmd}(")).unwrap()..];
            let body = &cmd[cmd.find("{\n").unwrap() + 2..];
            assert!(body.starts_with("    from_the_control(webview.label())?;\n"), "{}", &body[..80]);
        }
    }

    /// Bringing him over is for the brain Fritz runs, is put in its place
    /// once he has finished, and leaves nothing half done at the next start.
    #[test]
    fn he_is_brought_over_for_his_own_brain_once_he_has_finished() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let its = &all[all.find("\nfn brought()").unwrap()..];
        let its = &its[..its.find("\n}\n").unwrap()];
        let then = ["if !brain_host::hosting() {", "bring::get(", "once_he_is_done();", "brain_host::restart();"];
        assert!(then.map(|step| its.find(step).expect(step)).is_sorted(), "{its}");
        let start = ["bring::clear_unfinished(&brain_host::home())", "brain_host::init("];
        assert!(start.map(|step| all.find(step).expect(step)).is_sorted());
        let look = &all[all.find("async fn look_to_bring(").unwrap()..];
        assert!(look[..look.find("\n}\n").unwrap()].contains("None => its.status(),"), "none chosen: as it was");
    }

    /// His Google client is the settings of the brain beside him: with
    /// none, there is nothing to read or write, and nothing is.
    #[test]
    fn his_google_client_is_for_the_brain_beside_him() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        for cmd in ["google_client", "set_google_client"] {
            let cmd = &all[all.find(&format!("async fn {cmd}(")).unwrap()..];
            let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
            let then = ["from_the_control(webview.label())?;", "brain_host::pack().ok_or(brain_host::NO_PACK)?;", "waiting("];
            assert!(then.map(|step| cmd.find(step).expect(step)).is_sorted(), "{cmd}");
        }
    }

    /// His Google account is the brain beside him's, signed in to only for
    /// the one Fritz runs, and nothing of it starts him again: he reads it
    /// at the restart Settings leaves to the owner.
    #[test]
    fn his_google_account_is_the_brains_beside_him_and_never_restarts_him() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        for cmd in ["google_account", "sign_in_to_google", "open_google_sign_in", "stop_google_sign_in", "set_google_enabled", "forget_google"] {
            let cmd = &all[all.find(&format!("async fn {cmd}(")).unwrap()..];
            let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
            assert!(cmd.contains("google_account::get()?"), "{cmd}");
            assert!(!cmd.contains("restart") && !cmd.contains("once_he_is_done"), "{cmd}");
        }
        let cmd = &all[all.find("async fn sign_in_to_google(").unwrap()..];
        let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
        let then = ["if !brain_host::hosting() {", "google_account::get()?.sign_in(", "app.emit_to(CONTROL_LABEL, google_account::SIGN_IN_EVENT, a)"];
        assert!(then.map(|step| cmd.find(step).expect(step)).is_sorted());
    }

    /// His Google parts are fetched only for the brain Fritz runs, never
    /// start him again (he reads them at the restart Settings leaves to the
    /// owner), and leave nothing half done at the next start.
    #[test]
    fn his_google_parts_are_for_his_own_brain_and_never_restart_him() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let cmd = &all[all.find("async fn fetch_google_parts(").unwrap()..];
        let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
        assert!(cmd.find("if !brain_host::hosting() {").unwrap() < cmd.find("google_parts::start(").unwrap());
        assert!(!cmd.contains("restart") && !cmd.contains("once_he_is_done"), "{cmd}");
        for its in ["voice_fetch::winhttp(google_parts::USER_AGENT)", "app.emit_to(CONTROL_LABEL, google_parts::STATUS_EVENT, s)"] {
            assert!(cmd.contains(its), "{its}");
        }
        let start = ["google_parts::clear_unfinished(&brain_host::home())", "brain_host::init("];
        assert!(start.map(|step| all.find(step).expect(step)).is_sorted());
    }

    /// His brain starts again with his hearing once he has finished what he
    /// is saying here; and only the one Fritz runs is given it.
    #[test]
    fn his_brain_starts_again_with_his_hearing_once_he_has_finished() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let cmd = &all[all.find("async fn fetch_hearing(").unwrap()..];
        let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
        assert!(cmd.find("if !brain_host::hosting() {").unwrap() < cmd.find("hearing::start(").unwrap());
        let then = ["if hears {", "HEARS_NEXT.store(true,", "once_he_is_done();", "brain_host::restart();", "HEARS_NEXT.store(false,"];
        let at = then.map(|step| cmd.find(step).expect(step));
        assert!(at.is_sorted(), "{cmd}");
        super::ANSWERING.store(true, super::Ordering::SeqCst);
        let waits = std::thread::spawn(super::once_he_is_done);
        std::thread::sleep(super::Duration::from_millis(400));
        assert!(!waits.is_finished());
        super::ANSWERING.store(false, super::Ordering::SeqCst);
        waits.join().unwrap();
    }

    /// His voice is offered to the brain by a new link, made once he has
    /// finished: the answer he was giving as it arrived was cut off.
    #[test]
    fn his_voice_is_offered_once_he_has_finished() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let cmd = &all[all.find("async fn fetch_voice(").unwrap()..];
        let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
        let then = ["move |speaks| {", "if speaks {", "once_he_is_done();", "app.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ())"];
        assert!(then.map(|step| cmd.find(step).expect(step)).is_sorted(), "{cmd}");
    }

    #[test]
    fn only_the_control_window_sets_hotkeys() {
        assert!(super::from_the_control(super::CONTROL_LABEL).is_ok());
        for other in [crate::overlay_machine::OVERLAY_LABEL, crate::prompt::LABEL, ""] {
            assert!(super::from_the_control(other).is_err(), "{other:?}");
        }
    }

    /// A window sets a hotkey with `set_hotkey`, which binds it; by its
    /// path it would only wait, unchecked, for the next start. The check
    /// is `set_setting`'s first line.
    #[test]
    fn a_window_may_not_set_hotkeys_directly() {
        for path in ["hotkeys", "hotkeys.prompt", "hotkeys.arrange", "hotkeys.park", "hotkeys.ptt"] {
            assert_eq!(super::window_may_set(path), Err(super::HOTKEYS_ELSEWHERE.to_owned()), "{path}");
        }
        // Nor the widgets' places, which Settings › Layout keeps on the screen.
        for path in ["widgetLayout", "widgetLayout.clock", "widgetLayout.desk.scale"] {
            assert_eq!(super::window_may_set(path), Err(super::LAYOUT_ELSEWHERE.to_owned()), "{path}");
        }
        for path in ["avatar.lookatCursor", "theme.mood", "hotkeysExtra", "diagnostics.foregroundLog", "widgetLayoutX", "wallpaper.on"] {
            assert_eq!(super::window_may_set(path), Ok(()), "{path}");
        }
        assert_eq!(first_line("set_setting"), "window_may_set(&path)?;");
    }

    /// The first line of command `name`'s body.
    fn first_line(name: &str) -> String {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find(&format!("async fn {name}(")).unwrap();
        let body = &src[at + src[at..].find('{').unwrap() + 1..];
        body.lines().map(str::trim).find(|l| !l.is_empty()).unwrap().to_owned()
    }

    /// Only Settings places the widgets, and only the primary monitor's
    /// study scene says how big it draws them, which only Settings hears.
    #[test]
    fn only_settings_places_the_widgets() {
        assert_eq!(first_line("place_widget"), "from_the_control(webview.label())?;");
        assert_eq!(first_line("unplace_widget"), "from_the_control(webview.label())?;");
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn widget_sizes_seen(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let wallpaper = body.find("if !wallpaper::is_wallpaper(label) {").expect("a study scene's");
        let primary = body.find("if !wallpaper::screen_for(label).is_some_and(|s| s.primary) {").expect("the primary's");
        let kept = body.find("widget_layout::keep(label, sizes, rects, screen, |view| {").expect("kept");
        assert!(wallpaper < primary && primary < kept, "checked before it is kept");
        assert!(body.contains("app.emit_to(CONTROL_LABEL, widget_layout::SIZES_EVENT, view)"), "to Settings alone");
        assert!(body.find("    if resized {\n        tour_panel::fit(&app);\n    }\n").expect("the panel") > kept, "the panel after the cards");
    }

    /// Settings hears how the widgets stand as one comes and as the brain
    /// says which it feeds, after either is kept; and the scene hears the
    /// keys held once a new one is.
    #[test]
    fn settings_hears_how_the_widgets_stand_and_the_scene_the_keys() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |sig: &str| {
            let at = src.find(sig).unwrap_or_else(|| panic!("{sig}"));
            &src[at..at + src[at..].find("\n}\n").unwrap()]
        };
        for (name, kept) in [("companion_widget", "widget_feed::keep(&name, ttl_s, payload)?;"), ("companion_widgets_fed", "widget_feed::keep_only(&names);")] {
            let f = body(&format!("async fn {name}("));
            assert!(f.find(kept).expect(kept) < f.find("\n    tell_states(&app);\n    Ok(())").expect("told"), "{name}");
        }
        let tell = body("fn tell_states(");
        assert!(tell.contains("app.emit_to(CONTROL_LABEL, widget_feed::STATES_EVENT, widget_feed::states())"), "to Settings alone");
        assert!(tell.find("TELLING.lock()").expect("held") < tell.find("widget_feed::states()").unwrap(), "read and told in one hold");
        assert!(body("async fn companion_report(").contains(
            "if s.link != companion::Link::Online && widget_feed::forget_fed() {\n        tell_states(&app);\n    }"
        ), "a brain gone feeds nothing");
        // What they say, to the two that draw the cards.
        for (label, asks) in [("wallpaper-0-1", true), (super::CONTROL_LABEL, true), (crate::prompt::LABEL, false), (crate::overlay_machine::OVERLAY_LABEL, false), (crate::tour_panel::LABEL, false), ("", false)] {
            assert_eq!(super::draws_the_cards(label).is_ok(), asks, "{label:?}");
        }
        let set = body("async fn set_hotkey(");
        let bound = set.find("hotkeys::rebind(").expect("bound");
        let told = set.find("for label in wallpaper::labels() {\n        let _ = app.emit_to(label.as_str(), hotkeys::BOUND_EVENT, hotkeys::bound_now());").expect("told");
        assert!(bound < told, "the new key, once it is held");
    }

    #[test]
    fn only_the_prompt_may_use_its_commands() {
        assert!(super::from_the_prompt(crate::prompt::LABEL).is_ok());
        for other in [crate::overlay_machine::OVERLAY_LABEL, super::CONTROL_LABEL, ""] {
            assert!(super::from_the_prompt(other).is_err(), "{other:?}");
        }
    }

    /// A turn is taken once the page says it sent it on: not when it says
    /// it couldn't, nor when it never says.
    #[test]
    fn a_turn_is_taken_once_the_page_sent_it() {
        use super::Heard;
        assert_eq!(super::say_outcome(Heard::Answered(true)), Ok(()));
        assert_eq!(super::say_outcome(Heard::Answered(false)), Err(crate::companion::NOT_CONNECTED));
        assert_eq!(super::say_outcome(Heard::NotTaken), Err(super::SAY_UNANSWERED));
        // Taken and never answered: it may have been asked, so never "try again".
        assert_eq!(super::say_outcome(Heard::Silent), Err(super::SAY_UNSURE));
        assert!(super::SAY_UNANSWERED.contains("try again") && !super::SAY_UNSURE.contains("try again"));
    }

    /// Each turn is waited for by its own number; an answer reaches only
    /// that turn's waiter, and an answer to a turn no longer waited for
    /// (or never sent) reaches nobody.
    #[test]
    fn a_pages_answer_reaches_its_own_turn() {
        let (a, ra) = super::await_say();
        let (b, rb) = super::await_say();
        assert_ne!(a, b);
        super::stop_awaiting(b).unwrap().send(true).unwrap();
        assert_eq!(rb.try_recv(), Ok(true));
        assert!(ra.try_recv().is_err(), "the other turn heard nothing");
        assert!(super::stop_awaiting(b).is_none(), "answered once");
        assert!(super::stop_awaiting(a).is_some());
        assert!(super::stop_awaiting(a).is_none());
        assert!(super::stop_awaiting(u64::MAX).is_none());
    }

    /// The page may take a turn once, and only while the shell still waits
    /// for it; a turn given up can't be taken, so it is never asked.
    #[test]
    fn a_turn_is_taken_once_and_only_while_waited_for() {
        let (id, _rx) = super::await_say();
        assert!(super::take_say(id));
        assert!(!super::take_say(id), "taken once");
        assert!(!super::give_up(id), "a taken turn isn't given up");
        assert!(super::stop_awaiting(id).is_some());
        let (id, _rx) = super::await_say();
        assert!(super::give_up(id));
        assert!(!super::take_say(id), "given up, so never asked");
        assert!(!super::take_say(u64::MAX));
    }

    /// An answer in time is the answer. With none, a turn the page never
    /// took is given up; one it took is waited for a while longer, so an
    /// answer from a page that took it late is still heard.
    #[test]
    fn the_wait_hears_every_answer_the_page_sent() {
        use super::Heard;
        let short = std::time::Duration::from_millis(20);
        let long = std::time::Duration::from_secs(5);
        let (id, rx) = super::await_say();
        super::stop_awaiting(id).unwrap().send(false).unwrap();
        assert_eq!(super::wait_for_answer(id, &rx, short, short), Heard::Answered(false));
        // The real order: the wait starts, then the page takes the turn and
        // answers, and is heard at once, never sitting out the grace.
        let (id, rx) = super::await_say();
        let page = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            assert!(super::take_say(id), "taken during the wait");
            super::stop_awaiting(id).unwrap().send(true).unwrap();
        });
        let started = std::time::Instant::now();
        assert_eq!(super::wait_for_answer(id, &rx, std::time::Duration::from_secs(2), long), Heard::Answered(true));
        assert!(started.elapsed() < std::time::Duration::from_secs(1), "{:?}", started.elapsed());
        page.join().unwrap();
        // Never taken: given up after the wait, and too late to take.
        let (id, rx) = super::await_say();
        assert_eq!(super::wait_for_answer(id, &rx, short, long), Heard::NotTaken);
        assert!(!super::take_say(id));
        assert!(super::stop_awaiting(id).is_none(), "taken off the list");
        // Taken in time, answered after the wait: heard in the grace.
        let (id, rx) = super::await_say();
        assert!(super::take_say(id));
        let page = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(80));
            super::stop_awaiting(id).unwrap().send(true).unwrap();
        });
        assert_eq!(super::wait_for_answer(id, &rx, short, long), Heard::Answered(true));
        page.join().unwrap();
        // Taken, and never answered: silent, after the grace.
        let (id, rx) = super::await_say();
        assert!(super::take_say(id));
        assert_eq!(super::wait_for_answer(id, &rx, short, short), Heard::Silent);
        assert!(super::stop_awaiting(id).is_some(), "left for the caller to take off");
    }

    /// The handshake's links, held in place: the shell waits for the
    /// page's answer and goes by it, and `companion_said` passes the page's
    /// word on as it came.
    #[test]
    fn a_turn_goes_by_the_pages_answer() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |name: &str| {
            let at = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no fn {name}"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_owned()
        };
        let ask = body("ask_the_brain");
        let waits = ask.find("wait_for_answer(id, &answer, SAY_WAIT, SAY_GRACE)").expect("it waits for the answer");
        assert!(ask[waits..].contains("stop_awaiting(id);"), "then takes the turn off the list, whatever was heard");
        assert!(ask.trim_end().ends_with("say_outcome(heard).map_err(str::to_owned)"), "and goes by it");
        assert!(body("companion_said").contains("waiting.send(sent)"), "the page's word, as it came");
        assert!(body("companion_take").trim_end().ends_with("Ok(take_say(id))"), "the shell decides whether it may ask");
    }

    /// Earlier ›, from the prompt alone, opens What he said in place of the
    /// open it was pressed in.
    #[test]
    fn earlier_from_the_prompt_opens_what_he_said() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn prompt_earlier(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("from_the_prompt(webview.label())?;\n    prompt::earlier(&app, prompt::opens());\n    Ok(())"), "{body}");
    }

    /// The prompt closes only once its turn is taken, and with the open it
    /// was asked in (read before the wait, which a new open can outlast).
    #[test]
    fn a_turn_from_the_prompt_closes_it_only_once_taken() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn prompt_say(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let open = body.find("let open = prompt::opens();").expect("the open read first");
        let asked = body.find("ask_the_brain(&app, &text, \"the prompt\").await?;").expect("the turn asked");
        let closed = body.find("prompt::close_later(&app, prompt::Why::Sent, open);").expect("then closed");
        assert!(open < asked && asked < closed);
    }

    /// The page reads these keys from `companion_config`, and the control
    /// window these from a report; every sample the fixture holds is a
    /// report the shell keeps, as it was sent.
    #[test]
    fn the_companion_config_and_status_are_the_wire_contract() {
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let keys = |v: &Value| {
            let mut k: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
            k.sort_unstable();
            k
        };
        let want = |name: &str| -> Vec<String> {
            fixture[name].as_array().unwrap().iter().map(|k| k.as_str().unwrap().to_owned()).collect()
        };
        let config = serde_json::to_value(super::companion_config_for(
            &crate::settings::Settings::default(),
            None,
            || Some("t0k".into()),
        ))
        .unwrap();
        assert_eq!(keys(&config), want("companionConfigKeys"));
        assert_eq!(config["token"], "t0k");
        let s = crate::settings::Settings::default();
        let none = serde_json::to_value(super::companion_config_for(&s, None, || None)).unwrap();
        assert_eq!(none["token"], Value::Null);
        assert_eq!(none["url"], s.brain.url);
        // The brain Fritz runs, whatever the owner has saved for another:
        // it has a token without one being saved.
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        assert!(src.contains("fn token_present() -> bool {\n    brain_host::hosting() || companion::read_token("));
        let his = Some(("ws://127.0.0.1:50123/companion".to_owned(), "his".to_owned()));
        let hosted = super::companion_config_for(&s, his, || panic!("the saved token isn't read"));
        assert_eq!((hosted.url.as_str(), hosted.token.as_deref()), ("ws://127.0.0.1:50123/companion", Some("his")));
        assert_eq!((hosted.client_id, hosted.client_name), (s.brain.client_id, s.brain.client_name));
        let status = serde_json::to_value(crate::companion::CompanionStatus::before_any_report(true)).unwrap();
        assert_eq!(keys(&status), want("companionStatusKeys"));
        for (name, sample) in fixture["companionStatusSamples"].as_object().unwrap() {
            let kept = crate::companion::status_from(sample.clone()).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(&serde_json::to_value(kept).unwrap(), sample, "{name}");
        }
    }

    /// The check is in the commands, before anything else: there is no app
    /// manifest, so nothing else stops another window calling them (and
    /// `companion_config` hands over the token).
    #[test]
    fn who_is_calling_is_checked_first() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        for (name, guard) in [
            ("companion_config", "from_the_avatar"),
            ("companion_report", "from_the_avatar"),
            ("companion_take", "from_the_avatar"),
            ("companion_said", "from_the_avatar"),
            ("ptt_take", "from_the_avatar"),
            ("ptt_sent", "from_the_avatar"),
            ("tts_ready", "from_the_avatar"),
            ("tts_synthesize", "from_the_avatar"),
            ("prompt_say", "from_the_prompt"),
            ("prompt_close", "from_the_prompt"),
            ("prompt_earlier", "from_the_prompt"),
            ("prompt_ready", "from_the_prompt"),
            ("set_hotkey", "from_the_control"),
            ("widget_states", "from_the_control"),
            ("peek_study", "from_the_control"),
            ("ask_him", "from_the_control"),
            ("widgets_now", "draws_the_cards"),
            ("wallpaper_clock", "draws_the_cards"),
            ("update_status", "from_the_control"),
            ("look_for_update", "from_the_control"),
            ("fetch_update", "from_the_control"),
            ("stop_update", "from_the_control"),
            ("update_fritz", "from_the_control"),
            ("avatar_answering", "from_the_avatar"),
            ("avatar_doing", "from_the_avatar"),
            ("model_bytes", "looks_at_him"),
            ("choose_model", "from_the_control"),
            ("plex_ask", "from_the_control"),
            ("open_plex_approval", "from_the_control"),
            ("plex_server_status", "from_the_control"),
            ("look_for_plex", "from_the_control"),
            ("install_plex", "from_the_control"),
            ("stop_plex_install", "from_the_control"),
            ("start_plex", "from_the_control"),
            ("converter_status", "from_the_control"),
            ("fetch_converter", "from_the_control"),
            ("stop_converter", "from_the_control"),
            ("remove_converter", "from_the_control"),
            ("web_server_status", "from_the_control"),
            ("fetch_web_server", "from_the_control"),
            ("stop_web_server", "from_the_control"),
            ("remove_web_server", "from_the_control"),
            ("cinema_status", "from_the_control"),
            ("set_cinema_on", "from_the_control"),
            ("cinema_here", "from_the_avatar"),
            ("door_status", "from_the_control"),
            ("set_door_name", "from_the_control"),
            ("set_door_rule", "from_the_control"),
            ("try_door", "from_the_control"),
            ("choose_films", "from_the_control"),
            ("brain_host_status", "from_the_control"),
            ("set_brain_hosted", "from_the_control"),
            ("restart_brain", "from_the_control"),
            ("bring_status", "from_the_control"),
            ("look_to_bring", "from_the_control"),
            ("bring_over", "from_the_control"),
            ("setup_status", "from_the_control"),
            ("setup_ollama", "from_the_control"),
            ("setup_ollama_memory", "from_the_control"),
            ("setup_models", "from_the_control"),
            ("stop_setup_models", "from_the_control"),
            ("check_discord", "from_the_control"),
            ("keep_discord", "from_the_control"),
            ("forget_discord", "from_the_control"),
            ("open_page", "from_the_control"),
            ("brain_already_here", "from_the_control"),
            ("avatar_page", "from_the_avatar"),
            ("set_hit_rects", "from_the_avatar"),
            ("avatar_visit", "from_the_avatar"),
            ("avatar_presence", "from_the_avatar"),
            ("avatar_visit_home", "from_the_avatar"),
            ("avatar_placed", "from_the_avatar"),
            ("avatar_renderer", "from_the_avatar"),
            ("tour_start", "from_the_control"),
            ("tour_left", "from_the_control"),
            ("tour_status", "from_the_tour"),
            ("tour_press", "from_the_tour"),
            ("tour_sound", "from_the_tour"),
            ("avatar_tour_step_done", "from_the_avatar"),
            ("avatar_tour_shows", "from_the_avatar"),
            ("avatar_tour_stop", "from_the_avatar"),
            ("avatar_tour_gone", "from_the_avatar"),
            ("avatar_said", "from_the_avatar"),
            ("avatar_announce", "from_the_avatar"),
            ("avatar_tipped", "from_the_avatar"),
            ("avatar_away", "from_the_avatar"),
            ("sharing_refused", "from_the_control"),
            ("settings_kept", "from_the_control"),
            ("first_day", "from_the_control"),
            ("hear_voice", "from_the_control"),
            ("microphones", "from_the_control"),
            ("try_microphone", "from_the_control"),
            ("stop_trying", "from_the_control"),
            ("mute_microphone", "from_the_control"),
            ("hotkeys_typed", "from_the_control"),
            ("avatar_pictures", "from_the_avatar"),
            ("said_now", "from_the_said"),
            ("said_open", "from_the_said"),
            ("said_close", "from_the_said"),
        ] {
            let at = src.find(&format!("async fn {name}(")).unwrap_or_else(|| panic!("no command {name}"));
            let body = &src[at + src[at..].find('{').unwrap() + 1..];
            let first = body.lines().map(str::trim).find(|l| !l.is_empty()).unwrap();
            assert_eq!(first, format!("{guard}(webview.label())?;"), "{name}");
        }
    }

    /// Only his page as it is now has a card rung for what he put on it, and
    /// it hears whether a window hides that card (plan 22, R28).
    #[test]
    fn his_page_hears_whether_his_card_is_hidden() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn avatar_placed(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.ends_with(concat!(
            "    from_the_avatar(webview.label())?;\n    his_page_now(&app, instance)?;\n",
            "    let card = study::card_named(&card).ok_or_else(|| format!(\"there is no card {card:?}\"))?;\n",
            "    Ok(study::placed(&app, card))"
        )), "{body}");
    }

    /// What he said's list is its own to read and close; only his page adds
    /// to it, and each entry goes to that window alone (plan 22, R3).
    #[test]
    fn only_what_he_said_reads_his_words() {
        assert!(super::from_the_said(crate::said::LABEL).is_ok());
        for other in [super::CONTROL_LABEL, crate::overlay_machine::OVERLAY_LABEL, crate::prompt::LABEL, crate::tour_panel::LABEL, "wallpaper-0", ""] {
            assert!(super::from_the_said(other).is_err(), "{other:?}");
        }
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn avatar_said(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("let kept = said::keep(&said)?;\n    said::tell(&app, &kept);"), "{body}");
        assert!(!body.contains("emit"), "told through said::tell alone: {body}");
        // A link opens only once said::link has read it.
        let at = src.find("async fn said_open(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("from_the_said(webview.label())?;\n    let url = said::link(&url)?;\n    waiting(move || setup::open(url.as_str())).await"), "{body}");
        assert_eq!(src[..src.find("#[cfg(test)]").unwrap()].matches("said::link(").count(), 1, "said_open's alone");
    }

    /// The LOCAL mark is true only of a brain on this PC (plan 22, R4): the
    /// one Fritz runs, or an address that is this machine.
    #[test]
    fn a_brain_is_local_only_at_this_machines_address() {
        for here in [
            "ws://127.0.0.1:8765/companion",
            "ws://localhost:8765/companion",
            "ws://LocalHost:8765/companion",
            "wss://127.5.0.1/companion",
            "ws://[::1]:8765/companion",
            "http://localhost",
            "ws://fritz.localhost:8765/companion",
            "ws://Fritz.LOCALHOST/companion",
        ] {
            assert!(super::loopback(here), "{here}");
        }
        for away in [
            "ws://192.168.1.20:8765/companion",
            "ws://fritz.example.com/companion",
            "ws://localhost.example.com/companion",
            "ws://notlocalhost/companion",
            "ws://10.0.0.1/companion",
            "ws://[fe80::1]:8765/companion",
            "ws://0.0.0.0:8765/companion",
            "ws://128.0.0.1/companion",
            "localhost",
            "",
            "not a url",
        ] {
            assert!(!super::loopback(away), "{away}");
        }
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        assert!(body("fn brain_local(").contains("brain_host::hosting() || loopback(&settings::peek(|s| s.brain.url.clone()))"));
        assert!(body("fn link_now(").contains("companion::CompanionStatus { local: brain_local(), host: brain_host::word(), ..s }"));
        assert!(body("fn link_here(").contains("link_now(companion::current_with(token_present))"), "the token read only before a report");
    }

    /// Every window, and the tray's tooltip, hear how the link stands with
    /// what only the shell knows: at every report, when his window goes,
    /// when a window asks, and when the brain Fritz runs changes.
    #[test]
    fn every_window_hears_the_link_with_the_shells_word() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        let tell = body("fn tell_link(");
        assert!(tell.contains("app.emit(COMPANION_STATUS_EVENT, link_here())"), "{tell}");
        assert!(tell.contains("tray::retip(app);"), "{tell}");
        let report = body("async fn companion_report(");
        assert!(report.contains("let _ = app.emit(COMPANION_STATUS_EVENT, link_now(s.clone()));\n    tray::retip(&app);"), "{report}");
        assert!(body("fn companion_page_gone(").contains("tell_link(app);"));
        assert!(body("async fn companion_status(").contains("(link_here)"));
        // Never the bare report: every emit of the link goes through link_now.
        assert_eq!(code.matches("emit(COMPANION_STATUS_EVENT, link_now(s.clone()))").count(), 1);
        assert_eq!(code.matches("emit(COMPANION_STATUS_EVENT, link_here())").count(), 1);
        assert_eq!(code.matches("emit(COMPANION_STATUS_EVENT").count(), 2);
        // What changes the shell's word with his window closed tells too.
        assert!(body("async fn set_token(").contains("tell_link(&app);"));
        assert!(body("async fn set_brain_hosted(").contains("tell_link(&app);"));
        assert!(body("pub(crate) fn change_setting(").contains("if path == \"brain.url\" {\n        tell_link(app);\n    }"));
        let run = body("pub fn run(");
        assert!(run.contains("let _ = h.emit_to(CONTROL_LABEL, brain_host::STATUS_EVENT, s);\n                // Starting or not is the link's to say too (R4).\n                tell_link(&h);"), "the host's changes");
        assert!(body("async fn companion_connect(").contains("reconnect(&app);"));
        assert!(body("pub(crate) fn reconnect(").contains("app.emit_to(OVERLAY_LABEL, COMPANION_CONFIG_EVENT, ())"));
        let host = include_str!("brain_host.rs").replace("\r\n", "\n");
        assert!(host.contains("pub fn word() -> Option<crate::companion::Host> {\n    word_of(&hosted()?.host.status())\n}"));
    }

    /// His pictures (plan 22, R33): his window's alone, kept off the async
    /// thread, and Open his last picture turned on only once one is kept.
    #[test]
    fn his_pictures_are_his_windows_to_keep() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("async fn avatar_pictures(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(
            body.contains(
                "from_the_avatar(webview.label())?;\n    let kept = waiting(move || pictures::save(&stamp, &images)).await?;\n    \
                 if kept.kept > 0 {\n        tray::picture_kept(&app, true);\n    }\n    Ok(kept)"
            ),
            "{body}"
        );
    }

    /// The pretend say is read only where the build says debug: the one
    /// call passes `cfg!(debug_assertions)`, so a release build never asks.
    #[test]
    fn the_pretend_say_is_read_only_in_a_debug_build() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        // The code, not these tests (which name the call too).
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let calls: Vec<_> = src.match_indices("companion::pretend_say_text(").collect();
        assert_eq!(calls.len(), 1, "one caller");
        let call = &src[calls[0].0..];
        assert!(call.starts_with("companion::pretend_say_text(cfg!(debug_assertions), "), "{}", &call[..80]);
    }

    /// Settings › Voice's commands (plan 22, R32), read from the source: they
    /// need a window, a voice and a microphone.
    #[test]
    fn settings_hears_him_and_tries_the_microphone_only_as_it_says() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let body = |of: &str| {
            let b = &src[src.find(of).unwrap_or_else(|| panic!("no {of}"))..];
            b[..b.find("\n}\n").unwrap()].to_owned()
        };
        let hear = body("async fn hear_voice(");
        assert!(hear.find("if !kokoro_tts::is_preset(&voice) {").unwrap() < hear.find("spoken(kokoro_tts::AUDITION.to_owned(), voice).await").unwrap());
        let try_it = body("async fn try_microphone(");
        assert!(try_it.find("if quitting() {").unwrap() < try_it.find("audio_in::try_out(device, level)").unwrap());
        assert!(try_it.contains("let device = settings::get().audio.input_device;"), "the one push-to-talk would open");
        assert!(try_it.contains("app.emit_to(CONTROL_LABEL, MIC_LEVEL_EVENT, mic_level_payload(l))"), "to Settings alone");
        assert_eq!(src.matches("MIC_LEVEL_EVENT").count(), 2, "its const, and that");
        assert_eq!(src.matches("audio_in::try_out(").count(), 1, "one way to it");
        assert!(body("async fn stop_trying(").contains("audio_in::stop_trying();"));
        assert!(body("async fn mute_microphone(").contains("set_muted(&app, on);"), "the tray's own way");
        // Over as Settings is put away, and as he quits.
        let away = &src[src.find("} else if hides_on_close(window.label()) {").unwrap()..];
        assert!(away[..away.find("\n                }\n").unwrap()].contains("settings_away(window.app_handle(), false);"));
        assert!(body("fn leave(").contains("settings_away(app, false);"));
        let closed = body("fn settings_away(");
        assert!(closed.contains("audio_in::stop_trying();") && closed.contains("app.emit_to(CONTROL_LABEL, CONTROL_CLOSED_EVENT, back)"));
        // A tour puts it away too, and brings it back.
        let tour = include_str!("tour_panel.rs").replace("\r\n", "\n");
        assert!(tour.contains("            let _ = w.hide();\n            crate::settings_away(self.app, true);\n"));
    }

    /// FRITZ_SAVE_CLIPS writes what the microphone heard to disk, so only a
    /// debug build reads it; and push-to-talk opens the microphone only in
    /// on_edge's Save and Send arms: Send only for a brain that can hear,
    /// as ptt_heard says (the window first, then the link and its caps).
    #[test]
    fn the_microphone_opens_only_to_save_in_a_debug_build_or_for_a_brain_that_hears() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let calls: Vec<_> = src.match_indices("audio_in::save_clips_dir(").collect();
        assert_eq!(calls.len(), 1, "one caller");
        let call = &src[calls[0].0..];
        assert!(call.starts_with("audio_in::save_clips_dir(cfg!(debug_assertions), "), "{}", &call[..80]);
        let ptt = &src[src.find("fn push_to_talk(").unwrap()..];
        let ptt = &ptt[..ptt.find("\n}\n").unwrap()];
        assert!(ptt.contains("audio_in::on_edge(pressed, save_to, heard)"), "{ptt}");
        assert!(ptt.contains("let heard = if pressed { ptt_heard(app) } else { Ok(()) };"));
        assert_eq!(src.matches("audio_in::press(").count(), 2, "two places open the microphone");
        let save = ptt.find("audio_in::Edge::Save(dir) => {").expect("one to save");
        assert!(ptt[save..].contains("audio_in::press(device, move || mind_esc(&b, None), |_| {}, saved)"));
        let send = ptt.find("audio_in::Edge::Send => {").expect("one to send");
        assert!(ptt[send..].contains("audio_in::press(device, listening, level, move |clip| clip_heard(&k, press, clip))"));
        assert!(ptt[send..].contains("ptt_listening_payload(press)"), "listening says which press");
        // His voice is warmed only for a press to a brain that will answer
        // aloud, with his voice there to answer in; never one only saved.
        let warm = ptt.find("kokoro_tts::warm_in_background();").expect("a warm");
        assert!(send < warm && warm < ptt.find("audio_in::press(device, listening").unwrap());
        assert!(ptt[send..warm].contains("if companion::current(true).speaks_back() && kokoro_tts::installed() {"));
        // And for what is typed, once he reads those answers aloud and may.
        let asked = &src[src.find("async fn ask_the_brain(").unwrap()..];
        let asked = &asked[..asked.find("\n}\n").unwrap()];
        assert!(asked.contains(
            "if settings::get().audio.read_typed && !quiet::on() && companion::current(true).speaks_back() && kokoro_tts::installed() {\n        kokoro_tts::warm_in_background();"
        ), "{asked}");
        let refused = asked.find("companion::say_refusal(").expect("a refusal");
        assert!(refused < asked.find("kokoro_tts::warm_in_background();").unwrap(), "only for one he takes");
        assert_eq!(src.matches("kokoro_tts::warm_in_background()").count(), 2);
        // Its levels go to his page, each with its press; a clip only saved
        // has no page to tell.
        assert!(ptt[send..].contains("m.emit_to(OVERLAY_LABEL, PTT_LEVEL_EVENT, ptt_level_payload(press, l))"));
        assert!(!ptt[save..send].contains("PTT_LEVEL_EVENT") && ptt[save..send].contains("|_| {}"), "{}", &ptt[save..send]);
        assert_eq!(src.matches("PTT_LEVEL_EVENT").count(), 2, "its const, and the Send arm's");
        assert!(ptt[send..].contains("let press = PRESSES.fetch_add(1, Ordering::SeqCst) + 1;"), "each press its own number");
        let closed = ptt.find("audio_in::Edge::StayClosed(why) => {").unwrap();
        assert!(ptt[closed..save].contains("PTT_REFUSED_EVENT") && ptt[closed..save].contains("return;"));
        assert!(ptt[closed..save].contains("audio_in::stop_trying();"), "a press ends Settings' try, whatever comes of it");
        let heard = &src[src.find("fn ptt_heard(").unwrap()..];
        let heard = &heard[..heard.find("\n}\n").unwrap()];
        assert!(heard.contains("companion::why_deaf(brain_host::hosting(), HEARS_NEXT.load("), "{heard}");
        assert!(heard.contains("companion::ptt_refusal(&companion::current(true), open, deaf)"), "{heard}");
        assert!(heard.contains("avatar.open && avatar.phase != overlay_machine::PhaseName::Closing"));
    }

    /// A clip for the brain waits for his page only when it is long enough;
    /// anything else is told to the page as nothing. His page gone, nothing
    /// waits for it.
    #[test]
    fn a_clip_is_handed_to_his_page_only_when_it_could_be_heard() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let heard = &all[all.find("fn clip_heard(").unwrap()..];
        let heard = &heard[..heard.find("\n}\n").unwrap()];
        let short = heard.find("if !clip.long_enough() {").expect("the length is checked");
        let hold = heard.find("audio_in::hold_for_page(clip.pcm)").expect("a clip is held");
        assert!(short < hold);
        assert!(heard[short..hold].contains("nothing(if kept_from_us { CUT_SHORT } else { TOO_SHORT });\n        return;"));
        assert!(heard[short..hold].contains("let kept_from_us = windows_ext::front_runs_above_us();"));
        assert!(heard[..short].contains("nothing(&e);"), "a failed clip is told");
        assert!(
            heard.contains("app.emit_to(OVERLAY_LABEL, PTT_NOTHING_EVENT, ptt_nothing_payload(press, why, thrown))"),
            "nothing says its own press"
        );
        assert!(
            heard[hold..].contains("app.emit_to(OVERLAY_LABEL, PTT_CLIP_EVENT, ptt_clip_payload(id, millis, press, full, heard))"),
            "a clip says its own press, and the id it is held under"
        );
        // Thrown away, it is told so, before its length is looked at: it has
        // none, and isn't too short.
        let thrown = heard.find("if clip.ended == audio_in::Ended::ThrownAway {\n        came_to(THROWN_AWAY, true);\n        return;").expect("thrown away");
        assert!(thrown < short);
        assert!(heard.contains("let nothing = |why: &str| came_to(why, false);"));
        assert!(heard.contains("(clip.millis(), clip.ended == audio_in::Ended::Full, audio_in::Heard::by(clip.peak))"));
        let gone = &all[all.find("fn companion_page_gone(").unwrap()..];
        let gone = &gone[..gone.find("\n}\n").unwrap()];
        assert!(gone.contains("audio_in::forget_for_page();"));
        assert!(gone.contains("ANSWERING.store(false, Ordering::SeqCst);"), "an update doesn't wait for him");
        // Unless he is quitting, when that has it put in.
        assert!(all.contains("        || !ANSWERING.load(Ordering::SeqCst) && !quitting(),\n"));
        assert!(gone.contains("tray::stoppable(app, false);"), "nor has Never mind anything to stop");
        assert!(gone.contains("tell_doing(app, 0);"), "nor does the study's light stay as it was for him");
        assert_eq!(super::DOINGS[0], "nothing");
    }

    /// What he is doing (plan 28, F5): his page alone says it, one of four
    /// words and no other, and the study scenes alone are told, and answered.
    #[test]
    fn what_he_is_doing_goes_to_the_study_scenes_alone() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |sig: &str| {
            let at = all.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            all[at..at + all[at..].find("\n}\n").unwrap()].to_string()
        };
        let told = body("async fn avatar_doing(");
        let known = told.find("DOINGS.iter().position(|d| *d == doing).ok_or_else(").unwrap();
        assert!(known < told.find("tell_doing(&app, now);").unwrap());
        let tell = body("fn tell_doing(");
        assert!(tell.find("if DOING.swap(now, Ordering::SeqCst) == now {\n        return;").unwrap() < tell.find("for label in wallpaper::labels() {").unwrap(), "once for each change");
        assert!(tell.contains("app.emit_to(label.as_str(), DOING_EVENT, DOINGS[now])"));
        assert_eq!(all[..all.find("#[cfg(test)]\nmod tests").unwrap()].matches("DOING_EVENT").count(), 2, "told nowhere else");
        assert!(body("async fn wallpaper_doing(").contains("if !wallpaper::is_wallpaper(webview.label()) {\n        return Err("));
    }

    /// Never mind (plan 22, R15): his page alone says whether there is
    /// anything to stop, the prompt alone asks it from Esc (the tray's is
    /// the tray's own), and it is told to his page alone.
    #[test]
    fn never_mind_is_asked_and_told_by_the_right_windows() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |sig: &str| {
            let at = all.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            all[at..at + all[at..].find("\n}\n").unwrap()].to_string()
        };
        let stoppable = body("async fn avatar_stoppable(");
        assert!(stoppable.find("from_the_avatar(webview.label())?;").unwrap() < stoppable.find("tray::stoppable(&app, on);").unwrap());
        let asked = body("async fn never_mind(");
        assert!(asked.find("from_the_prompt(webview.label())?;").unwrap() < asked.find("crate::tell_never_mind(&app);").unwrap());
        assert!(body("pub fn tell_never_mind(").contains("app.emit_to(OVERLAY_LABEL, NEVER_MIND_EVENT, ())"));
        assert!(body("pub fn tell_away(").contains("app.emit_to(OVERLAY_LABEL, AWAY_EVENT, away)"), "to his window alone");
        let quiet = body("pub fn tell_quiet(");
        assert!(quiet.contains("for label in std::iter::once(OVERLAY_LABEL.to_owned()).chain(wallpaper::labels()) {"), "and his quiet, to the study's as well");
        assert!(quiet.contains("app.emit_to(label.as_str(), QUIET_EVENT, quiet)"));
        assert!(body("async fn avatar_quiet(").trim_start().contains("if !easy::may_ask(webview.label()) {\n        return Err("));
        let code = &all[..all.find("#[cfg(test)]\nmod tests").unwrap()];
        assert_eq!(code.matches("tell_never_mind(").count(), 2, "its definition and the command's call (the tray's is in tray.rs)");
    }

    /// A refusal's note goes to his page alone, and only while he is on the
    /// desk where it can be seen (plan 22, R17).
    #[test]
    fn a_refusal_is_told_only_while_he_can_be_seen() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let at = all.find("pub fn tell_refused(").unwrap();
        let body = &all[at..at + all[at..].find("\n}\n").unwrap()];
        let seen = body.find("if !s.open || s.parked {\n        return;\n    }").expect("on the desk, not hidden");
        let told = body.find("app.emit_to(OVERLAY_LABEL, REFUSED_EVENT, why)").unwrap();
        assert!(seen < told, "{body}");
    }

    /// Push-to-talk's key goes to push_to_talk, presses and releases alike.
    #[test]
    fn push_to_talks_key_is_handled_on_both_edges() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let handler = &all[all.find("fn on_shortcut(").unwrap()..];
        let handler = &handler[..handler.find("\n}\n").unwrap()];
        assert!(handler.contains("} else if id == hotkeys::PTT {\n            push_to_talk(app, pressed);"), "{handler}");
        // Its letter is minded on both too, before the microphone; told with
        // fewer modifiers it is nothing more: no tour stops for it.
        let minded = handler.find("if id == hotkeys::PTT || id == hotkeys::LEFT {\n            hotkeys::letter_is(id, pressed, shortcut);\n            mind_letter(app);\n        }\n        if id == hotkeys::LEFT {\n            return;").expect("the letter");
        assert!(minded < handler.find("tour_host::stop_for_hotkey(id)").unwrap() && minded < handler.find("push_to_talk(").unwrap());
        let ptt = handler.find("hotkeys::PTT").unwrap();
        assert!(!handler[..ptt].contains("if pressed"), "not only on a press");
    }

    /// Esc is made his as the microphone opens and let go of as push-to-talk
    /// is and as the clip ends, whether it is one for the brain or one to
    /// save, by what his ears are at as each runs; and as Esc comes up. It
    /// throws away what they hear, nothing else. His page is told of it only
    /// once it is his.
    #[test]
    fn esc_is_minded_at_both_ends_of_a_clip() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &all[..all.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        assert_eq!(code.matches("mind_esc(").count(), 9, "its definition, both ends of both, the three ways to let go, and Esc up");
        assert_eq!(code.matches("hotkeys::hold_esc(").count(), 1);
        let ptt = body("fn push_to_talk(");
        assert!(ptt.contains("let saved = move |clip| {\n                mind_esc(&d, None);\n"));
        assert!(ptt.contains("audio_in::release();\n            // Not left for the clip's end: the microphone may still be opening.\n            mind_esc(app, None);\n"));
        let muted = body("pub(crate) fn set_muted(");
        let after = &muted[muted.find("if audio_in::set_muted(on) {").unwrap()..muted.find("settings::update(").unwrap()];
        assert!(after.contains("mind_esc(&app, None);\n        }"), "{after}");
        let told = ptt.find("PTT_LISTENING_EVENT, ptt_listening_payload(press));\n                mind_esc(&h, Some(press));\n            };");
        assert!(told.is_some(), "after his page is told he listens: {ptt}");
        let ended = body("fn clip_heard(");
        assert!(ended.contains("result: Result<audio_in::Captured, String>) {\n    mind_esc(app, None);\n"), "whatever it came to");
        let minds = body("fn mind_esc(");
        assert!(minds.contains("spawn_blocking(move || {\n        let his = hotkeys::hold_esc(&app, audio_in::listening);"));
        assert!(minds.contains("if let Some(press) = press.filter(|_| his) {"));
        assert!(minds.contains("app.emit_to(OVERLAY_LABEL, PTT_ESC_EVENT, ptt_listening_payload(press))"));
        let handler = body("fn on_shortcut(");
        let esc = &handler[handler.find("} else if id == hotkeys::THROW {\n            hotkeys::esc_is(pressed);\n            if !pressed {").expect("said first")..];
        let (up, throws) = (esc.find("mind_esc(app, None);").unwrap(), esc.find("} else if audio_in::throw_away() {").unwrap());
        assert!(up < throws, "{esc}");
        assert_eq!(code.matches("audio_in::throw_away()").count(), 1);
    }

    /// Push-to-talk moved to a new key: its old key's release is no key of
    /// ours, so it is let go here, once the rebind has succeeded. Refused, or
    /// kept on the same key, the old key still lets go itself; whether it
    /// moved is the rebind's own answer, under its lock
    /// (`hotkeys::tests::a_rebind_says_whether_the_key_moved`).
    #[test]
    fn moving_push_to_talk_lets_go_of_it() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let cmd = &all[all.find("async fn set_hotkey(").unwrap()..];
        let cmd = &cmd[..cmd.find("\n}\n").unwrap()];
        let ptt = cmd.find("let ptt = action == \"ptt\";").expect("which action");
        let rebind = cmd.find("let (after, moved) = ").expect("the rebind's answer");
        let failed = cmd.find(".map_err(|e| e.to_string())??;").expect("a failed rebind returns first");
        let release = cmd.find("if ptt && moved {\n        audio_in::release();\n        mind_esc(&app, None);\n    }").expect("push-to-talk let go");
        assert!(ptt < rebind && rebind < failed && failed < release, "{cmd}");
        assert_eq!(cmd.matches("audio_in::").count(), 1, "let go there alone: {cmd}");
    }

    /// Muting push-to-talk (the tray's Microphone off), in its order, on a
    /// worker (the plugin waits on the main thread, where the tray's click
    /// comes), one at a time: his ears
    /// first, so nothing opens from then on and a held press is let go;
    /// then the setting; then the key; then the windows, told once the key
    /// is as it will be; then the tray's tick. Only set_muted mutes.
    #[test]
    fn muting_tells_his_ears_first_and_the_windows_last() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &all[..all.find("#[cfg(test)]").unwrap()];
        let f = &code[code.find("pub(crate) fn set_muted(").unwrap()..];
        let f = &f[..f.find("\n}\n").unwrap()];
        let steps = [
            "tauri::async_runtime::spawn_blocking(move || {",
            "let _one = MUTING.lock()",
            "if audio_in::set_muted(on) {",
            "let (_, after) = settings::update(|s| s.audio.muted = on);",
            "let key = hotkeys::mute(&app, on);",
            "app.emit(SETTINGS_EVENT, &after)",
            "tray::retick(&h)",
        ];
        let at: Vec<usize> = steps.iter().map(|s| f.find(s).unwrap_or_else(|| panic!("{s}: {f}"))).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{f}");
        for (name, src) in [("lib.rs", code), ("tray.rs", include_str!("tray.rs")), ("hotkeys.rs", include_str!("hotkeys.rs"))] {
            let src = &src[..src.find("#[cfg(test)]").unwrap_or(src.len())];
            let mutes = src.matches("hotkeys::mute(").count() + src.matches("audio_in::set_muted(").count();
            let expected = if name == "lib.rs" { 3 } else { 0 };
            assert_eq!(mutes, expected, "{name}: set_muted's two, and the start's ears");
        }
        let start = &code[code.find("audio_in::set_muted(s.audio.muted);").expect("his ears told at start")..];
        assert!(start.find("hotkeys::register(&handle, &s.hotkeys, s.audio.muted);").is_some(), "before the keys");
    }

    /// A press while muted opens nothing and says nothing: it returns before
    /// the brain is asked, or anything is told.
    #[test]
    fn a_press_while_muted_opens_nothing() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let f = &all[all.find("fn push_to_talk(").unwrap()..];
        let f = &f[..f.find("\n}\n").unwrap()];
        let guard = f.find("if pressed && audio_in::muted() {").expect("the guard");
        assert!(f[guard..].starts_with("if pressed && audio_in::muted() {\n        tracing::debug!(\"push-to-talk: pressed while muted; nothing opens\");\n        return;\n    }"));
        assert!(guard < f.find("ptt_heard(app)").unwrap() && guard < f.find("audio_in::on_edge(").unwrap());
    }

    /// Push-to-talk is let go when Fritz quits, so the microphone is never
    /// left open behind him.
    #[test]
    fn quitting_lets_go_of_push_to_talk() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let quit = &all[all.find("fn leave(").unwrap()..];
        let quit = &quit[..quit.find("\n}\n").unwrap()];
        assert!(quit.contains("audio_in::release();"), "{quit}");
        assert!(quit.find("audio_in::release();") < quit.find("app.exit(0)"));
    }

    /// Quit once, and while the brain he runs is seen out, off the main
    /// thread and after everything else, neither a hotkey (the microphone's
    /// among them) nor the tray opens anything.
    #[test]
    fn quitting_sees_his_brain_out_with_nothing_opened_meanwhile() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |src: &str, sig: &str| {
            let from = &src[src.find(sig).unwrap_or_else(|| panic!("no {sig}"))..];
            from[..from.find("\n}\n").unwrap()].to_owned()
        };
        let first = |body: &str| body.lines().nth(1).unwrap().trim().to_owned();
        let quit = body(&all, "fn leave(");
        assert_eq!(first(&quit), "if QUITTING.swap(true, Ordering::SeqCst) {");
        let at = |what: &str| quit.find(what).unwrap_or_else(|| panic!("no {what}"));
        let away = "if up || cinema || last.is_some() {";
        assert!(at("avatar_state::save_now(app);") < at(away));
        assert!(at("wallpaper::before_exit();") < at(away));
        assert!(at("label == OVERLAY_LABEL { window.destroy() } else { window.hide() }") < at("tray::hide(app);"));
        // On the worker: letting go of a key waits on the main thread.
        // An update's installer goes on with his brain gone, as its files do.
        let order = [".spawn(move || {", "hotkeys::release(&h);", "if up {\n                brain_host::see_out(brain_host::SEE_OUT);", "cinema_host::see_out(cinema_host::SEE_OUT);", "last();", "h.exit(0);", "    app.exit(0);"];
        assert!(quit.ends_with("        return;\n    }\n    app.exit(0);"), "{quit}");
        assert!(order.windows(2).all(|w| at(w[0]) < at(w[1])), "{quit}");
        let keys = body(&all, "fn on_shortcut(");
        assert!(keys.contains("logs::guard(\"hotkey\", || {\n        if quitting() {\n            return;"), "{keys}");
        let tray = include_str!("tray.rs").replace("\r\n", "\n");
        assert!(tray.contains("    if crate::quitting() {\n        return;\n    }\n"), "the tray's menu");
        // What was on its way as he quit: his window, shown once its page
        // is ready, and the study scene, homed behind the icons.
        let windows = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        assert!(body(&windows, "fn window_effect(").contains("Effect::Show if crate::quitting() => {}"));
        let wall = include_str!("wallpaper.rs").replace("\r\n", "\n");
        let home = body(&wall, "fn home_on_main(");
        assert!(home.find("if STOPPING.load(Ordering::SeqCst) {").unwrap() < home.find("crate::host::create(").unwrap());
    }

    /// Signing out or shutting the PC down never comes by Quit: the app is
    /// told as it ends, and sees his brain out there, sooner than Windows
    /// gives up on it. After a Quit there is nothing left to do.
    #[test]
    fn windows_ending_the_session_sees_his_brain_out() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &all[..all.find("#[cfg(test)]").unwrap()];
        let arm = &code[code.find("        RunEvent::Exit => {").expect("its arm")..];
        assert!(arm.starts_with("        RunEvent::Exit => {\n            session_ends(app);\n"), "{arm}");
        let f = &code[code.find("fn session_ends(").unwrap()..];
        let f = &f[..f.find("\n}\n").unwrap()];
        let at = |what: &str| f.find(what).unwrap_or_else(|| panic!("no {what}: {f}"));
        assert!(at("if QUITTING.swap(true, Ordering::SeqCst) {\n        return;") < at("avatar_state::save_now(app);"));
        assert!(at("avatar_state::save_now(app);") < at("brain_host::see_out(SESSION_ENDS);"));
        assert!(at("cinema_host::let_go();") < at("brain_host::see_out(SESSION_ENDS);"), "asked at once, and not waited for");
        // Windows calls an app hung after five seconds without an answer.
        assert!(super::SESSION_ENDS < std::time::Duration::from_secs(5));
        assert!(super::SESSION_ENDS < crate::brain_host::SEE_OUT);
        // Told before his brain is ended, and before anything can go wrong.
        let run = &code[code.find("pub fn run() {").unwrap()..];
        assert!(run.find("windows_ext::end_before_his_brain();").unwrap() < run.find("tauri::Builder::default()").unwrap());
    }

    /// Every webview there is, or will be, is listened to for its page being
    /// lost (lost_page.rs); without any, he quits as ever, and the copy that
    /// takes over is started last.
    #[test]
    fn a_lost_page_is_heard_of_in_every_window() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &all[..all.find("#[cfg(test)]").unwrap()];
        assert!(code.contains(".on_webview_ready(lost_page::watch)"));
        assert!(code.contains("leave(app, \"his windows were lost: quit, to start again\", Some(Box::new(lost_page::start_another)));"));
    }

    /// A shape is kept only for his window as it stands: open, and not on
    /// its way out (a closing window's page may still be sending).
    #[test]
    fn a_shape_is_only_for_his_open_window() {
        use crate::overlay_machine::PhaseName;
        for (open, phase, want) in [
            (true, PhaseName::Starting, Some(7)),
            (true, PhaseName::Shown, Some(7)),
            (true, PhaseName::Painted, Some(7)),
            (true, PhaseName::Closing, None),
            (false, PhaseName::Closed, None),
            (false, PhaseName::Painted, None),
        ] {
            assert_eq!(super::live_window(open, phase, 7), want, "{open} {phase:?}");
        }
    }

    /// His page starting to load numbers the load and forgets the shape of
    /// the page before it, and his window going forgets it too: a shape
    /// must never outlive the page that measured it.
    #[test]
    fn his_shape_is_forgotten_as_his_page_loads_again() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let at = src.find(".on_page_load(|webview, payload| {").unwrap();
        let body = &src[at..at + src[at..].find("\n        })\n").unwrap()];
        assert!(
            body.contains(
                "if webview.label() == OVERLAY_LABEL && payload.event() == PageLoadEvent::Started {\n                let page = hit_shape::page_started();"
            ),
            "{body}"
        );
        let at = src.find(".on_window_event(|window, event| {").unwrap();
        let body = &src[at..at + src[at..].find("\n        })\n").unwrap()];
        let gone = &body[body.find("if matches!(event, WindowEvent::Destroyed) {").unwrap()..];
        assert!(gone[..gone.find('}').unwrap()].contains("hit_shape::forget();"), "{gone}");
        assert!(gone[..gone.find('}').unwrap()].contains("into_inner()) = None;"), "nor is anything worn: {gone}");
        // The page's number is the shell's count, asked by his page alone.
        let at = src.find("async fn avatar_page(").unwrap();
        assert!(src[at..at + 200].contains("Ok(hit_shape::page())"));
    }

    /// The pretend prompt is read only where the build says debug: the one
    /// call passes `cfg!(debug_assertions)`, so a release build never opens it.
    #[test]
    fn the_pretend_prompt_is_read_only_in_a_debug_build() {
        let all = include_str!("lib.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let calls: Vec<_> = src.match_indices("prompt::pretend_kind(").collect();
        assert_eq!(calls.len(), 1, "one caller");
        assert!(src[calls[0].0..].starts_with("prompt::pretend_kind(cfg!(debug_assertions), "));
        use crate::prompt::{pretend_kind, Opener};
        assert_eq!(pretend_kind(false, Some("1".into())), None, "never in a release build");
        assert_eq!(pretend_kind(false, Some("wait".into())), None, "nor a waiting one");
        assert_eq!(pretend_kind(true, Some("1".into())), Some(Opener::Pretend));
        assert_eq!(pretend_kind(true, Some("wait".into())), Some(Opener::PretendWait));
        assert_eq!(pretend_kind(true, Some("".into())), None);
        assert_eq!(pretend_kind(true, None), None);
    }

    /// The prompt's key opens it right there in the hotkey handler, inside
    /// WM_HOTKEY, never posted or spawned: only there may it take the
    /// keyboard.
    #[test]
    fn the_prompt_key_opens_it_inline() {
        let src = include_str!("lib.rs").replace("\r\n", "\n");
        let at = src.find("fn on_shortcut(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("if prompt::hotkey_request(id, pressed) {"), "on its key's press only");
        assert!(body.contains("prompt::toggle(app, prompt::Opener::Hotkey);"));
        for posted in ["run_on_main_thread", "spawn", "close_later"] {
            assert!(!body.contains(posted), "on_shortcut must not {posted}");
        }
        assert_eq!(crate::hotkeys::PROMPT, "prompt:toggle");
    }

    /// The avatar window is built at the first size, which leaves the
    /// bubble its room (the page's HEADROOM is 0.28: 640 × 0.72 ≈ 460).
    #[test]
    fn the_first_size_leaves_room_for_the_bubble() {
        assert!((super::FIRST_SIZE.0 - 340.0).abs() < f64::EPSILON && (super::FIRST_SIZE.1 - 640.0).abs() < f64::EPSILON);
        let src = include_str!("overlay_windows.rs");
        assert!(src.contains(".inner_size(crate::FIRST_SIZE.0, crate::FIRST_SIZE.1)"), "build_window uses FIRST_SIZE");
        let framing = include_str!("../../src/avatar/framing.ts");
        assert!(framing.contains("export const HEADROOM = 0.28;"), "the page's headroom");
        assert!((super::FIRST_SIZE.1 * (1.0 - 0.28) - 460.0_f64).abs() < 1.0);
    }

    /// He starts at FIRST_SIZE in the work area's bottom right; a work area
    /// too short for it gets a shorter window, never one placed off its top
    /// (where the bubble goes).
    #[test]
    fn he_first_stands_inside_the_work_area() {
        use crate::windows_ext::Bounds;
        let big = Bounds { left: 0, top: 0, right: 3840, bottom: 2400 };
        let r = super::first_rect_in(big, 192).unwrap();
        assert_eq!((r.x, r.y, r.width, r.height), (3840 - 680 - 48, 2400 - 1280 - 48, 680, 1280));
        // 1366x768 at 125%, a 48-pixel taskbar: 800 pixels tall won't fit.
        let short = Bounds { left: 0, top: 0, right: 1366, bottom: 720 };
        let r = super::first_rect_in(short, 120).unwrap();
        assert_eq!(r.y, 30, "a margin from the top, not above it");
        assert_eq!(i64::from(r.y) + i64::from(r.height), 720 - 30);
        assert_eq!(r.width, 425);
        // A second monitor's work area, left of and above the primary's origin.
        let off = Bounds { left: -1920, top: -200, right: 0, bottom: 880 };
        let r = super::first_rect_in(off, 96).unwrap();
        assert!(r.y >= off.top + 24 && r.x >= off.left + 24, "{r:?}");
        assert!(super::first_rect_in(Bounds { left: 0, top: 0, right: 40, bottom: 40 }, 96).is_none());
    }

    /// The shell's limit on a turn's length is the protocol's.
    #[test]
    fn a_turns_length_is_the_protocols() {
        let ts = include_str!("../../src/shared/protocol.ts");
        assert!(ts.contains(&format!("export const SAY_MAX_CHARS = {};", crate::companion::SAY_MAX_CHARS)));
    }

    /// Settings › About you, Guild Wars 2: what may be asked, as the protocol takes it.
    #[test]
    fn a_gw2_request_is_one_the_protocol_takes() {
        let ts = include_str!("../../src/shared/protocol.ts");
        assert!(ts.contains(&format!("export const GW2_KEY_MAX = {};", super::GW2_KEY_MAX)));
        assert!(ts.contains(r#"export type Gw2Action = "register" | "status" | "forget";"#));
        let key = "0A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F90A1B2C3D-4E5F-6071-8293-A4B5C6D7E8F9";
        for (action, key, why) in [
            ("register", Some(key), None),
            ("register", Some(&*format!(" {key} ")), None),
            ("register", Some(&*"x".repeat(100)), None),
            ("status", None, None),
            ("forget", None, None),
            ("register", Some(&*"x".repeat(101)), Some("That's longer than a Guild Wars 2 key.")),
            ("register", Some(" \n "), Some("There's no key to register.")),
            ("register", None, Some("There's no key to register.")),
            ("status", Some(key), Some("Only registering takes a key.")),
            ("forget", Some(""), Some("Only registering takes a key.")),
            ("Register", Some(key), Some("Settings asked something his brain doesn't know.")),
            ("delete", None, Some("Settings asked something his brain doesn't know.")),
        ] {
            assert_eq!(super::gw2_refusal(action, key), why, "{action} {key:?}");
        }
        assert_eq!(super::gw2_payload(3, "status", None), serde_json::json!({ "id": 3, "action": "status" }));
        assert_eq!(super::gw2_payload(4, "register", Some(key)),
                   serde_json::json!({ "id": 4, "action": "register", "key": key }));
    }

    /// His page's answer, in Settings' words: the brain's, or why there are none.
    #[test]
    fn a_gw2_answer_in_settings_words() {
        use serde_json::json;
        let said = |text: &str, enabled, held| super::Gw2Said { text: text.to_owned(), enabled, held };
        assert_eq!(super::gw2_outcome(&json!({ "text": "t", "enabled": true, "held": true })), Ok(said("t", true, Some(true))));
        assert_eq!(super::gw2_outcome(&json!({ "text": "t", "enabled": false, "held": null })), Ok(said("t", false, None)));
        assert_eq!(super::gw2_outcome(&json!({ "refused": "offline" })), Err(crate::companion::NOT_CONNECTED));
        assert_eq!(super::gw2_outcome(&json!({ "refused": "silent" })), Err(super::GW2_UNSURE));
        for why in ["not_private", "unsupported", "dropped", "bad_frame", "bad", "nonsense"] {
            let words = super::gw2_outcome(&json!({ "refused": why })).unwrap_err();
            assert!(!words.is_empty(), "{why}");
        }
        assert!(super::gw2_outcome(&json!({ "refused": "not_private" })).unwrap_err().contains("wasn't sent"));
        assert!(super::gw2_outcome(&json!({ "refused": "dropped" })).unwrap_err().contains("Check"));
        for broken in [json!({}), json!({ "text": "t", "enabled": true }), json!({ "text": "t", "enabled": "yes", "held": true }),
                       json!({ "text": 1, "enabled": true, "held": true }), json!({ "text": "t", "enabled": true, "held": "no" })] {
            assert_eq!(super::gw2_outcome(&broken), Err("His window's answer didn't make sense."), "{broken}");
        }
        // What Settings is sent: the three, as protocol.ts's Gw2Said has them.
        assert_eq!(serde_json::to_value(said("t", true, None)).unwrap(), json!({ "text": "t", "enabled": true, "held": null }));
    }

    /// A new conversation: what he said once it is begun, or why it isn't.
    #[test]
    fn a_new_conversation_in_settings_words() {
        use serde_json::json;
        assert_eq!(super::afresh_outcome(&json!({ "text": "A new one, then.", "done": true })), Ok("A new one, then.".to_owned()));
        assert_eq!(super::afresh_outcome(&json!({ "text": "It is all still here.", "done": false })), Err("It is all still here."));
        assert_eq!(super::afresh_outcome(&json!({ "refused": "offline" })), Err(crate::companion::NOT_CONNECTED));
        // It may be done all the same: never said not to be.
        for why in ["dropped", "silent"] {
            assert_eq!(super::afresh_outcome(&json!({ "refused": why })), Err(super::AFRESH_UNSURE), "{why}");
        }
        assert!(super::afresh_outcome(&json!({ "refused": "unsupported" })).unwrap_err().contains("update it"));
        for broken in [json!({}), json!({ "text": "t" }), json!({ "done": true }), json!({ "text": 1, "done": true })] {
            assert_eq!(super::afresh_outcome(&broken), Err("His window's answer didn't make sense."), "{broken}");
        }
    }

    /// His banner on Discord: what he said of it and the picture, or why not.
    #[test]
    fn his_banner_in_settings_words() {
        use serde_json::json;
        let said = |up| super::BannerSaid { text: "t".to_owned(), up, picture: "iVBO".to_owned() };
        for up in [Some(true), Some(false), None] {
            assert_eq!(super::banner_outcome(&json!({ "text": "t", "up": up, "picture": "iVBO" })), Ok(said(up)));
        }
        assert_eq!(super::banner_outcome(&json!({ "refused": "offline" })), Err(crate::companion::NOT_CONNECTED));
        // It may be done all the same: never said not to be.
        for why in ["dropped", "silent"] {
            assert_eq!(super::banner_outcome(&json!({ "refused": why })), Err(super::BANNER_UNSURE), "{why}");
        }
        assert!(super::banner_outcome(&json!({ "refused": "unsupported" })).unwrap_err().contains("update it"));
        assert!(super::banner_outcome(&json!({ "refused": "bad_frame" })).is_err());
        for broken in [json!({}), json!({ "text": "t", "picture": "" }), json!({ "text": "t", "up": true }), json!({ "up": true, "picture": "" }),
                       json!({ "text": "t", "up": "yes", "picture": "" }), json!({ "text": "t", "up": true, "picture": 1 })] {
            assert_eq!(super::banner_outcome(&broken), Err("His window's answer didn't make sense."), "{broken}");
        }
        // What Settings is sent: the three, as api.ts's BannerAnswer has them.
        assert_eq!(serde_json::to_value(said(None)).unwrap(), json!({ "text": "t", "up": null, "picture": "iVBO" }));
    }

    /// Settings › Plex: the brain's answer as it is, or why there is none.
    #[test]
    fn the_films_in_settings_words() {
        use serde_json::json;
        let said = json!({ "text": "", "done": true, "state": null, "places": [], "people": null, "cinema": null });
        assert_eq!(super::plex_outcome(&said), Ok(said.clone()));
        assert_eq!(super::plex_outcome(&json!({ "refused": "offline" })), Err(crate::companion::NOT_CONNECTED));
        for why in ["dropped", "silent"] {
            assert_eq!(super::plex_outcome(&json!({ "refused": why })), Err(super::PLEX_UNSURE), "{why}");
        }
        assert!(super::plex_outcome(&json!({ "refused": "unsupported" })).unwrap_err().contains("update it"));
        assert!(super::plex_outcome(&json!({ "refused": "bad_frame" })).is_err());
        for field in ["text", "done", "state", "places", "people", "cinema"] {
            let mut broken = said.clone();
            broken.as_object_mut().unwrap().remove(field);
            assert_eq!(super::plex_outcome(&broken), Err("His window's answer didn't make sense."), "{field}");
        }
        assert!(super::plex_outcome(&json!("said")).is_err());
    }

    /// What it may ask is what the brain takes (companion_protocol.py).
    #[test]
    fn plex_actions_are_the_protocols() {
        let protocol = include_str!("../../src/shared/protocol.ts");
        let list = protocol.split("export const PLEX_ACTION_VALUES: readonly PlexAction[] = [").nth(1).unwrap().split(']').next().unwrap();
        let theirs: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
        assert_eq!(theirs, super::PLEX_ACTIONS);
    }

    /// An address from the brain is opened only when it is Plex's own.
    #[test]
    fn only_plexs_page_lets_him_in() {
        let good = "https://app.plex.tv/auth#?clientID=0f&code=abc&context%5Bdevice%5D%5Bproduct%5D=Mister%20Fritz";
        assert_eq!(super::plex_approval(good), Ok(good));
        let long = format!("{good}{}", "x".repeat(2000));
        for bad in ["", "https://app.plex.tv/", "https://app.plex.tv.example/auth#?code=a", "http://app.plex.tv/auth#?code=a",
                    "https://app.plex.tv/auth#?code=a b", "https://app.plex.tv/auth#?code=\"a\"", "https://app.plex.tv/auth#?code=a\n", &long,
                    " https://app.plex.tv/auth#?code=a", "file:///C:/Windows/System32/calc.exe"] {
            assert!(super::plex_approval(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_gw2_request_is_answered_once() {
        let (a, answer_a) = super::await_gw2();
        let (b, _answer_b) = super::await_gw2();
        assert!(b > a, "numbered in turn");
        super::stop_awaiting_gw2(a).unwrap().send(serde_json::json!({ "refused": "silent" })).unwrap();
        assert_eq!(answer_a.recv().unwrap(), serde_json::json!({ "refused": "silent" }));
        assert!(super::stop_awaiting_gw2(a).is_none(), "answered once");
        assert!(super::stop_awaiting_gw2(b).is_some());
        assert!(super::stop_awaiting_gw2(b).is_none());
    }

    #[test]
    fn a_gw2_answer_sent_as_the_wait_ends_isnt_lost() {
        use std::time::Duration;
        let short = Duration::from_millis(20);
        // Unanswered: off the list when the wait ends, so a later answer
        // finds nothing to send to.
        let (id, answer) = super::await_gw2();
        assert_eq!(super::wait_for_gw2(id, &answer, short, Duration::from_secs(5)), None);
        assert!(super::stop_awaiting_gw2(id).is_none(), "off the list");
        // His page took it off the list just before the wait ended, and its
        // answer comes just after.
        let (id, answer) = super::await_gw2();
        let tx = super::stop_awaiting_gw2(id).unwrap();
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            tx.send(serde_json::json!({ "refused": "silent" })).unwrap();
        });
        assert_eq!(
            super::wait_for_gw2(id, &answer, short, Duration::from_secs(5)),
            Some(serde_json::json!({ "refused": "silent" }))
        );
        late.join().unwrap();
    }

    #[test]
    fn printable_text_has_no_control_characters_and_a_length() {
        assert_eq!(super::printable("a\r\nb\u{1b}c", 10), "abc");
        assert_eq!(super::printable("😀😀😀", 2), "😀😀");
    }
}
