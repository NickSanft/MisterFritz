// Lifted from DivoraVoiceMod (MIT, Copyright (c) 2026 Divora Contributors),
// src-tauri/src/overlay_windows.rs at 62ed6a5. See desktop/LICENSES/DivoraVoiceMod.txt.

//! The avatar window's shell — the glue that runs [`OverlayCore`]'s effects
//! on the real window: building, placing, showing, parking and closing it,
//! its click-through, the page's handshake and beats, the hotkey, the
//! watchdog and the lease. DivoraVoice's recorder hooks and charm serving are
//! gone, and its capture protection is sharing.rs's; parking, `focusable(false)`, Alt-Tab and
//! Lorraine's browser arguments are new.
//!
//! Threads and locks. `core` is a leaf: while holding it, code only
//! computes, emits, and (off the main thread) posts. Window calls run on the
//! main thread — posted as one closure, or inline when already there, with
//! `core` released first, because an inline setter can send a window event
//! straight back into [`on_window_event`], which takes `core`. Getters
//! (`hwnd`, `outer_position`, `inner_size`) run only on worker threads,
//! never under `core`: `open` calls them under the placement lock, which the
//! main thread never takes. Main-thread code reads the stored HWND (and
//! Win32's `GetWindowRect`, which is no round trip). The page's handshake and
//! beats are commands, never event listeners: tauri parks Rust event
//! listeners on lock contention (event/listener.rs:137-143, 196-213).
//!
//! Focus is taken with plain `SetForegroundWindow`, never tauri's or tao's
//! focus call, which injects an Alt key press when Windows refuses
//! (`keyboard::the_shell_never_calls_set_focus`). Locked, the window is not
//! even focusable (`WS_EX_NOACTIVATE`); only Arrange makes it so. Who gets
//! the keyboard back is [`crate::keyboard`]'s to say.
//!
//! A visit to a card (plan 18, M7) is the machine's; the shell carries it
//! out. Its inputs are stepped on the main thread, so their effects run
//! there in order. The ask is too: what it reads of his window (where he
//! stands, his scale, his shape) is still so as it is stepped, and only
//! then does the ring flare on the study scene. While he is away, `home`
//! holds the spot he left, which the saver, a park, closing and the circle
//! read instead of the window.

use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use tauri::{
    AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, State, WebviewUrl, WebviewWindow,
    WebviewWindowBuilder, WindowEvent,
};

use crate::overlay_machine::{
    hotkey_overlay_request, placement_settled, should_return_focus, Effect, HandshakeStage, Input,
    Mode, ModeRequest, OverlayCore, OverlayRect, OverlayStatus, Phase, PhaseName, Refusal, Setter, Stage, CLOSING,
    LEASE_TICK, NOT_OPEN, NO_READY_GLOBAL, OVERLAY_LABEL, OVERLAY_STATUS_EVENT, OVERLAY_TITLE,
    PRETEND_NO_READY_ENV, R1_RUNG, RENDER_GLOBAL, WATCHDOG,
};
use crate::keyboard::{self, Keyboard};
use crate::visit::{self, Refused};
use crate::windows_ext::{self, Bounds};

/// Lorraine's WebView2 arguments, byte-identical in every window this app
/// ever builds (and in tauri.conf.json's windows), or WebView2 forks a second
/// browser environment. They also stop Chromium treating an unfocused or
/// covered window as backgrounded, which would throttle the paced loop. And
/// they let his voice play (PR 10): his window is never clicked, so under
/// Chromium's own autoplay policy its AudioContext would never be allowed to
/// start; wry adds this flag itself only when an app passes no arguments of
/// its own, and this app passes these.
pub const BROWSER_ARGS: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection,CalculateNativeWinOcclusion,UseEcoQoSForBackgroundProcess --disable-renderer-backgrounding --disable-backgrounding-occluded-windows --disable-background-timer-throttling --autoplay-policy=no-user-gesture-required";

/// Where a parked window stands: off every monitor, so it is never shown
/// again, re-activated or composed (the SnapShelf pattern), only moved back.
pub const PARK_AT: (i32, i32) = (-10_000, 0);

/// A visit's input the main thread never ran: the app is closing.
const NOT_STEPPED: &str = "Fritz's app is closing.";
/// Why the ask is refused before the machine is asked.
pub const NO_SUCH_CARD: &str = "there's no such card";
pub const NOT_HOME: &str = "his window isn't home yet";

/// How long `open` waits for a closing window to go before it gives up.
const CLOSE_WAIT: Duration = Duration::from_secs(2);
const CLOSE_POLL: Duration = Duration::from_millis(50);

/// The avatar's state, shared by the commands, the window events, the
/// watchdog, the lease, the hotkeys, the tray and the cover watch.
pub struct OverlayShared {
    /// The machine. A leaf lock (see the module comment).
    core: Mutex<OverlayCore>,
    /// The live window's HWND as an integer; 0 when none.
    hwnd: AtomicIsize,
    /// The core is in Arrange, for the tray menu, which mustn't take `core`.
    arranging: AtomicBool,
    /// The window to give the keyboard back to when Arrange ends; 0 when
    /// none.
    return_to: AtomicIsize,
    /// The current park is the cover watch's, not the owner's Hide: the
    /// watch may undo it, and it is never saved.
    cover_parked: AtomicBool,
    /// The window is at the park spot because the shell moved it there: set
    /// before the move off screen, cleared after the move back, so a reader
    /// in between gets `home`. Not a guess from the window's coordinates,
    /// which a monitor far to the left of the primary can also have.
    window_parked: AtomicBool,
    /// The window is at a card, or on its way there or back (plan 18, M7):
    /// set before the move to the card, cleared once the move home is
    /// made, so a reader in between gets `home`, the spot he left, and
    /// never the card's.
    window_away: AtomicBool,
    /// The last cloak failed: the visit's move then waits on two
    /// `DwmFlush` calls, not one (the plan's fallback).
    cloak_failed: AtomicBool,
    /// A dev build's `diagnostics.render.cloak` is false: no cloak is asked
    /// for, and a visit's move takes the fallback's way, to measure it. Set
    /// as the window is built.
    cloak_off: AtomicBool,
    /// Where Fritz stands when he isn't parked: set when the window is
    /// placed, from the window itself just before it is parked, and to the
    /// spot he left while he visits a card. A leaf lock, never held across
    /// a window call.
    home: Mutex<Option<Spot>>,
    /// Held while a park is decided and stepped, by the owner's Hide/Show and
    /// by the cover watch, so the watch's check and its act see the same
    /// state (an owner's Hide landing in between can't be taken for the
    /// watch's park). Taken before `core`, never after it.
    park_lock: Mutex<()>,
    /// Held by `open` from build to `Built`, so placements never interleave.
    placement: tauri::async_runtime::Mutex<()>,
}

impl OverlayShared {
    fn new() -> Self {
        Self {
            core: Mutex::new(OverlayCore::new()),
            hwnd: AtomicIsize::new(0),
            arranging: AtomicBool::new(false),
            return_to: AtomicIsize::new(0),
            cover_parked: AtomicBool::new(false),
            window_parked: AtomicBool::new(false),
            window_away: AtomicBool::new(false),
            cloak_failed: AtomicBool::new(false),
            cloak_off: AtomicBool::new(false),
            home: Mutex::new(None),
            park_lock: Mutex::new(()),
            placement: tauri::async_runtime::Mutex::new(()),
        }
    }

    fn core(&self) -> MutexGuard<'_, OverlayCore> {
        self.core.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn home(&self) -> MutexGuard<'_, Option<Spot>> {
        self.home.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Where Fritz stands, in physical pixels, and the DPI of the monitor they
/// were measured on (0: not known). The same pixels are another size on a
/// monitor of another scale, and he may come back to one: undocked while he
/// was parked, or at the next start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spot {
    pub rect: OverlayRect,
    pub dpi: u32,
}

/// The thread the event loop runs on, set at setup.
static MAIN_THREAD: OnceLock<ThreadId> = OnceLock::new();

/// The core's state as the mouse hook's procedure reads it, which may take
/// no lock (managed state is looked up under one): stored at every step,
/// still under `core`, packed so it is never read torn.
static MIRROR: AtomicU64 = AtomicU64::new(0);
/// The live window's HWND, beside `OverlayShared::hwnd`, for the same reader.
static HWND_NOW: AtomicIsize = AtomicIsize::new(0);

/// The avatar as the mouse hook sees it.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mirror {
    pub open: bool,
    pub painted: bool,
    pub arranging: bool,
    pub parked: bool,
    /// A visit has taken him from home: vanished, at the card, or on his
    /// way back. A cloak leaves the window visible to `IsWindowVisible`,
    /// so the hook's own look wouldn't notice.
    pub away: bool,
    pub instance: u32,
    pub hwnd: isize,
}

/// A status packed for [`MIRROR`]: the instance in the low 32 bits, then
/// open, painted, arranging, parked and away.
pub(crate) fn pack_mirror(s: &OverlayStatus) -> u64 {
    let away = s.visit.as_ref().is_some_and(|v| v.stage != Stage::Granted);
    u64::from(s.instance)
        | u64::from(s.open) << 32
        | u64::from(s.phase == PhaseName::Painted) << 33
        | u64::from(s.mode == Mode::Arrange) << 34
        | u64::from(s.parked) << 35
        | u64::from(away) << 36
}

pub(crate) fn unpack_mirror(v: u64, hwnd: isize) -> Mirror {
    Mirror {
        open: v >> 32 & 1 == 1,
        painted: v >> 33 & 1 == 1,
        arranging: v >> 34 & 1 == 1,
        parked: v >> 35 & 1 == 1,
        away: v >> 36 & 1 == 1,
        #[allow(clippy::cast_possible_truncation)]
        instance: v as u32,
        hwnd,
    }
}

/// The avatar now, from atomics only.
pub(crate) fn mirror() -> Mirror {
    unpack_mirror(MIRROR.load(Ordering::SeqCst), HWND_NOW.load(Ordering::SeqCst))
}

fn on_main_thread() -> bool {
    MAIN_THREAD.get() == Some(&thread::current().id())
}

fn shared(app: &AppHandle) -> Option<State<'_, OverlayShared>> {
    app.try_state::<OverlayShared>()
}

/// At setup, on the main thread.
pub fn init(app: &tauri::App) {
    let _ = MAIN_THREAD.set(thread::current().id());
    tracing::info!("avatar shell ready");
    app.manage(OverlayShared::new());
}

/// Build the window at `spot` (Windows' default one when `None`) and show it
/// once its page is ready.
pub async fn open(app: AppHandle, spot: Option<Spot>) -> Result<OverlayStatus, String> {
    let (status, effects) = match step_effects(&app, Input::Open { fit: false }) {
        Err(Refusal::Closing) => {
            // The last window is still going: wait for it, then try once more.
            let h = app.clone();
            let closed = tauri::async_runtime::spawn_blocking(move || {
                shared(&h).is_some_and(|s| wait_closed(&s, CLOSE_WAIT, CLOSE_POLL))
            })
            .await
            .unwrap_or(false);
            if !closed {
                return Err(CLOSING.to_owned());
            }
            step_effects(&app, Input::Open { fit: false }).map_err(|r| r.message().to_owned())?
        }
        other => other.map_err(|r| r.message().to_owned())?,
    };
    let build = effects.iter().find_map(|e| match *e {
        Effect::Build { instance } => Some(instance),
        _ => None,
    });
    match build {
        Some(instance) => build_window(&app, instance, spot).await,
        // Open, or still opening: nothing to build.
        None => Ok(status),
    }
}

/// Build window `instance` hidden, unfocusable and click-through, place it,
/// and step `Built`. Holds the placement lock throughout; never `core`
/// across a window call.
async fn build_window(
    app: &AppHandle,
    instance: u32,
    spot: Option<Spot>,
) -> Result<OverlayStatus, String> {
    let Some(shared) = shared(app) else {
        return Err(NOT_OPEN.to_owned());
    };
    let placing = shared.placement.lock().await;
    let url = WebviewUrl::App(avatar_url(instance).into());
    let mut builder = WebviewWindowBuilder::new(app, OVERLAY_LABEL, url)
        .title(OVERLAY_TITLE)
        .inner_size(crate::FIRST_SIZE.0, crate::FIRST_SIZE.1)
        .min_inner_size(120.0, 160.0)
        .transparent(true)
        .decorations(false)
        // An undecorated transparent window keeps a 1 px border unless the
        // shadow is off (tauri #8308).
        .shadow(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .resizable(true)
        .maximizable(false)
        .minimizable(false)
        // Hidden until the page is ready, and it never takes focus on open.
        .visible(false)
        .focused(false)
        // New relative to DivoraVoice (tauri >= 2.8): WS_EX_NOACTIVATE, so
        // nothing activates it while Locked. Arrange lifts it (`focus`).
        .focusable(false)
        .additional_browser_args(BROWSER_ARGS);
    let pretend = cfg!(debug_assertions) && std::env::var_os(PRETEND_NO_READY_ENV).is_some();
    if let Some(script) = no_ready_script(pretend) {
        tracing::warn!("{PRETEND_NO_READY_ENV} is set: the avatar page won't say it is ready");
        builder = builder.initialization_script(script);
    }
    // A dev build's diagnostics.render, for measuring him (plan 18, M8):
    // his page is handed it, and `cloak: false` moves him uncloaked.
    let debug = cfg!(debug_assertions);
    let diagnostics = crate::settings::get().diagnostics;
    if let Some(script) = render_script(debug.then_some(diagnostics.render.as_ref()).flatten()) {
        tracing::info!("diagnostics.render is set: his page is drawn as it says");
        builder = builder.initialization_script(script);
    }
    shared.cloak_off.store(debug && diagnostics.cloak_off(), Ordering::SeqCst);
    if shared.cloak_off.load(Ordering::SeqCst) {
        tracing::warn!("diagnostics.render.cloak is false: a visit moves him uncloaked");
    }
    adopt(&shared, 0);
    let window = match builder.build() {
        Ok(w) => w,
        Err(e) => {
            forget(&shared);
            let _ = step(app, Input::BuildFailed { instance });
            return Err(format!("Couldn't open Fritz's window: {e}"));
        }
    };
    // Click-through before anything can show it. Posted; the getter below
    // waits behind it.
    let _ = window.set_ignore_cursor_events(true);
    let hwnd = window_id(&window);
    shared.hwnd.store(hwnd, Ordering::SeqCst);
    HWND_NOW.store(hwnd, Ordering::SeqCst);
    // Out of screen shares, if the owner has him so, before he can show.
    crate::sharing::adopt(hwnd);
    let _ = app.run_on_main_thread(move || {
        if !crate::non_rude::mark_non_rude(hwnd) {
            tracing::warn!("couldn't mark the avatar window NonRudeHWND");
        }
        // Out of Alt-Tab for the window's life: tao rewrites the extended
        // style on every change, the subclass puts the bit back each time.
        if !windows_ext::pin_toolwindow(hwnd) {
            tracing::warn!("couldn't keep the avatar window out of Alt-Tab");
        }
    });
    if let Some(spot) = spot.filter(|s| s.rect.sane().is_some()) {
        place_window(&window, spot.rect);
        *shared.home() = Some(spot);
    }
    let status = step(app, Input::Built { instance }).map_err(|r| r.message().to_owned());
    drop(placing);
    status
}

/// `avatar.html?instance=<n>`: the page echoes `n` in its handshake and
/// beats, so a stale call from an earlier window never counts.
fn avatar_url(instance: u32) -> String {
    format!("avatar.html?instance={instance}")
}

/// The init script that hands his page settings.json's
/// `diagnostics.render` ([`RENDER_GLOBAL`]), when a dev build has one, as
/// written (his page names a block that isn't an object): JSON is a
/// JavaScript expression as it stands.
fn render_script(render: Option<&serde_json::Value>) -> Option<String> {
    render.map(|r| format!("window.{RENDER_GLOBAL} = {r};"))
}

/// The init script that makes the page skip its ready handshake, when
/// [`PRETEND_NO_READY_ENV`] is set in a debug build.
fn no_ready_script(pretend: bool) -> Option<String> {
    pretend.then(|| format!("window.{NO_READY_GLOBAL} = true;"))
}

/// The window's HWND as an integer. A main-thread round trip: worker threads
/// only, never under `core`.
fn window_id(window: &WebviewWindow) -> isize {
    window.hwnd().map_or(0, |h| h.0 as isize)
}

/// The cells for a new window: its HWND, nothing remembered yet.
fn adopt(shared: &OverlayShared, hwnd: isize) {
    shared.hwnd.store(hwnd, Ordering::SeqCst);
    HWND_NOW.store(hwnd, Ordering::SeqCst);
    shared.return_to.store(0, Ordering::SeqCst);
    shared.window_parked.store(false, Ordering::SeqCst);
    shared.window_away.store(false, Ordering::SeqCst);
}

/// The window is going (closing, being destroyed, or the app quitting):
/// remember where he stood (an Arrange may have moved him since `home` was
/// last set; parked or away at a card, `home` holds it already), and the
/// shell's mark comes off.
fn going(shared: &OverlayShared, n: &impl Native) {
    let hwnd = shared.hwnd.load(Ordering::SeqCst);
    if !shared.window_parked.load(Ordering::SeqCst) && !shared.window_away.load(Ordering::SeqCst) {
        if let Some(at) = n.spot(hwnd) {
            *shared.home() = Some(at);
        }
    }
    n.unmark_non_rude(hwnd);
}

/// The window is gone: no HWND, nothing remembered. `home` stays: the next
/// window opens where this one stood.
fn forget(shared: &OverlayShared) {
    shared.hwnd.store(0, Ordering::SeqCst);
    HWND_NOW.store(0, Ordering::SeqCst);
    shared.return_to.store(0, Ordering::SeqCst);
    shared.window_parked.store(false, Ordering::SeqCst);
    shared.window_away.store(false, Ordering::SeqCst);
}

/// Whether the core stepped back to Closed within `within`.
fn wait_closed(shared: &OverlayShared, within: Duration, poll: Duration) -> bool {
    let until = Instant::now() + within;
    loop {
        if shared.core().phase == Phase::Closed {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        thread::sleep(poll);
    }
}

/// Size, move, read back; at most three passes. Windows rescales a window
/// (`WM_DPICHANGED`) when most of it crosses onto a monitor with another
/// scale, on the resize as well as the move, so a second pass puts it right.
/// Worker threads only: the reads are main-thread round trips.
fn place_window(window: &WebviewWindow, rect: OverlayRect) {
    let size = PhysicalSize::new(rect.width, rect.height);
    let pos = PhysicalPosition::new(rect.x, rect.y);
    for _ in 0..3 {
        let _ = window.set_size(size);
        let _ = window.set_position(pos);
        let (Ok(p), Ok(s)) = (window.outer_position(), window.inner_size()) else {
            return;
        };
        if placement_settled(rect, (p.x, p.y), (s.width, s.height)) {
            return;
        }
    }
}

/// `set_avatar_mode`, the tray's Arrange / Lock and the hotkey.
pub fn set_mode(app: &AppHandle, req: ModeRequest) -> Result<OverlayStatus, String> {
    // Arranged, he stays: no goodbye goes on.
    crate::tips::settled();
    step(app, Input::Mode(req)).map_err(|r| r.message().to_owned())
}

/// The owner's Hide or Show (the tray, the hotkey, the saved state at
/// start). Whatever the cover watch did before, the park is the owner's now.
pub fn set_parked(app: &AppHandle, on: bool) -> OverlayStatus {
    crate::tips::settled();
    let Some(s) = shared(app) else {
        return closed();
    };
    let _deciding = s.park_lock.lock().unwrap_or_else(PoisonError::into_inner);
    s.cover_parked.store(false, Ordering::SeqCst);
    park_step(app, on)
}

/// The cover watch's tick: whether a fullscreen app covers a monitor Fritz
/// stands on. `cover::decide` says what to do with that, against the state
/// read under the park lock, so the check and the act agree; it does
/// nothing while he is being arranged (a drag would be yanked off screen,
/// and the window is the owner's then). Some(on) when it parked or unparked
/// him. The flag is set before the park and cleared after the unpark, so the
/// saver never takes the watch's park for the owner's.
pub fn set_covered(app: &AppHandle, covered: bool) -> Option<bool> {
    let s = shared(app)?;
    let _deciding = s.park_lock.lock().unwrap_or_else(PoisonError::into_inner);
    let (open, parked, arranging) = {
        let c = s.core();
        (c.phase != Phase::Closed, c.parked, c.mode == Mode::Arrange)
    };
    if !open {
        return None;
    }
    let on = crate::cover::decide(
        covered,
        parked,
        s.cover_parked.load(Ordering::SeqCst),
        arranging,
    )?;
    if on {
        s.cover_parked.store(true, Ordering::SeqCst);
    }
    park_step(app, on);
    if !on {
        s.cover_parked.store(false, Ordering::SeqCst);
    }
    Some(on)
}

/// The cover watch has him parked, for a fullscreen app or the lock screen.
pub fn stood_aside(app: &AppHandle) -> bool {
    shared(app).is_some_and(|s| s.cover_parked.load(Ordering::SeqCst))
}

/// Hidden by the owner, which is what the state file keeps (a park by the
/// cover watch is not: he comes back when the fullscreen app goes).
pub fn owner_parked(app: &AppHandle) -> bool {
    let Some(s) = shared(app) else {
        return false;
    };
    let _deciding = s.park_lock.lock().unwrap_or_else(PoisonError::into_inner);
    let parked = s.core().parked;
    parked && !s.cover_parked.load(Ordering::SeqCst)
}

fn park_step(app: &AppHandle, on: bool) -> OverlayStatus {
    let status = step(app, Input::Park { on }).unwrap_or_else(|_| status(app));
    // The tray's items follow; posted, as the cover watch calls this from
    // its own thread.
    let h = app.clone();
    let _ = app.run_on_main_thread(move || crate::tray::refresh(&h));
    status
}

/// `spot` moved, if need be, so its middle is on some monitor's work area: a
/// saved spot on a monitor that has since been unplugged comes back to the
/// nearest one. On a monitor of another scale than it was measured at, sized
/// for that.
pub fn onto_screen(spot: Spot) -> Spot {
    let (b, dpi) = windows_ext::onto_screen(bounds_of(spot.rect), spot.dpi);
    Spot { rect: rect_of(b), dpi }
}

/// `avatar_handshake`, from the page. A command rather than a listener:
/// tauri parks Rust event listeners on lock contention
/// (event/listener.rs:137-143, 196-213); keep this on commands.
pub fn handshake(app: &AppHandle, instance: u32, stage: HandshakeStage) -> OverlayStatus {
    let input = match stage {
        HandshakeStage::Ready => Input::Ready { instance },
        HandshakeStage::Painted => Input::Painted { instance },
        HandshakeStage::NoGraphics => {
            tracing::warn!(instance, "his window was given no WebGL to draw him with, so it is closed");
            Input::NoGraphics { instance }
        }
    };
    step(app, input).unwrap_or_else(|_| status(app))
}

/// `avatar_beat`, the page's beat while arranging. It only steps: a beat
/// emits nothing. A command for the same reason as [`handshake`].
pub fn alive(app: &AppHandle, instance: u32, gen: u32) {
    let _ = step(app, Input::Alive { instance, gen });
}

/// A global shortcut's press or release (the main thread, inside
/// `WM_HOTKEY`, so the change and its focus run inline while the hotkey's
/// right to the foreground is fresh). Never registers or unregisters a
/// shortcut: the plugin may hold its store's lock.
pub fn hotkey(app: &AppHandle, id: &str, pressed: bool) {
    if let Some(req) = hotkey_overlay_request(id, pressed) {
        if let Err(e) = set_mode(app, req) {
            tracing::debug!(error = %e, "avatar hotkey refused");
        }
    }
}

/// `avatar_status`.
pub fn status(app: &AppHandle) -> OverlayStatus {
    shared(app).map_or_else(closed, |s| s.core().status())
}

/// The avatar window's events (the caller checks the label). Main thread.
pub fn on_window_event(app: &AppHandle, event: &WindowEvent) {
    let Some(shared) = shared(app) else {
        return;
    };
    match event {
        WindowEvent::CloseRequested { .. } => {
            going(&shared, &Desktop(None, keyboard::Desk(0, 0)));
            let _ = step(app, Input::CloseRequested);
        }
        WindowEvent::Destroyed => {
            forget(&shared);
            let _ = step(app, Input::Destroyed);
            // A tour on has no page to play it now (plan 20).
            crate::tour_host::stop(app, crate::tour::Stop::Window);
        }
        // The study circle follows him (wallpaper.rs).
        WindowEvent::Moved(_) | WindowEvent::Resized(_) => crate::wallpaper::poke(),
        // His scale changed during a visit to a card: home at once.
        WindowEvent::ScaleFactorChanged { .. } => {
            let visit = shared.core().visit;
            if let Some(v) = visit {
                let _ = step(app, Input::VisitAbort { gen: v.gen });
            }
        }
        _ => {}
    }
}

/// The avatar is in Arrange, for the tray menu.
pub fn arranging(app: &AppHandle) -> bool {
    shared(app).is_some_and(|s| s.arranging.load(Ordering::SeqCst))
}

/// The live avatar window's HWND; 0 when none. For the foreground log.
pub fn avatar_hwnd(app: &AppHandle) -> isize {
    shared(app).map_or(0, |s| s.hwnd.load(Ordering::SeqCst))
}

/// Where Fritz stands (or would stand, when parked), in physical pixels:
/// the state file keeps it, a reopened window goes there, and the study's
/// circle is drawn there. While he visits a card, the spot he left.
pub fn standing(app: &AppHandle) -> Option<Spot> {
    spot(app, false)
}

/// Where his window is now, at a card too: his gaze follows the cursor from
/// there, the cover watch tests its monitor, and the prompt opens beside
/// it. Parked, where he would stand.
pub fn live(app: &AppHandle) -> Option<OverlayRect> {
    spot(app, true).map(|s| s.rect)
}

fn spot(app: &AppHandle, live: bool) -> Option<Spot> {
    spot_on(&*shared(app)?, live, &Desktop(None, keyboard::Desk(0, 0)))
}

/// The window's bounds, unless it is parked or, for home, away at a card:
/// then `home`.
fn spot_on(shared: &OverlayShared, live: bool, n: &impl Native) -> Option<Spot> {
    let parked = shared.core().parked;
    let on_screen = (!parked && !shared.window_parked.load(Ordering::SeqCst))
        .then(|| n.spot(shared.hwnd.load(Ordering::SeqCst)))
        .flatten()
        // Looked at after the bounds: the window is marked away before its
        // move to a card, so a read that saw the card sees the mark.
        .filter(|_| live || !shared.window_away.load(Ordering::SeqCst));
    let home = *shared.home();
    on_screen.or(home)
}

/// From the tray's Quit, before the app exits: the shell's mark comes off
/// (the window isn't closed through `CloseRequested` then).
pub fn before_exit(app: &AppHandle) {
    if let Some(shared) = shared(app) {
        going(&shared, &Desktop(None, keyboard::Desk(0, 0)));
    }
}

fn closed() -> OverlayStatus {
    OverlayCore::new().status()
}

pub(crate) fn bounds_of(r: OverlayRect) -> Bounds {
    Bounds {
        left: r.x,
        top: r.y,
        right: r
            .x
            .saturating_add(i32::try_from(r.width).unwrap_or(i32::MAX)),
        bottom: r
            .y
            .saturating_add(i32::try_from(r.height).unwrap_or(i32::MAX)),
    }
}

fn rect_of(b: Bounds) -> OverlayRect {
    OverlayRect {
        x: b.left,
        y: b.top,
        width: u32::try_from(b.width()).unwrap_or(0),
        height: u32::try_from(b.height()).unwrap_or(0),
    }
}

/// Step the core with `input`, emit, and run the effects.
fn step(app: &AppHandle, input: Input) -> Result<OverlayStatus, Refusal> {
    step_effects(app, input).map(|(status, _)| status)
}

/// [`step`], also handing back the effects (`open` builds the window
/// itself).
fn step_effects(app: &AppHandle, input: Input) -> Result<(OverlayStatus, Vec<Effect>), Refusal> {
    let Some(shared) = shared(app) else {
        return Err(Refusal::NotOpen);
    };
    let on_main = on_main_thread();
    let mut core = shared.core();
    let effects = core.step(input)?;
    let status = core.status();
    shared
        .arranging
        .store(core.mode == Mode::Arrange, Ordering::SeqCst);
    // Under `core`, so two steps' mirrors land in their steps' order.
    MIRROR.store(pack_mirror(&status), Ordering::SeqCst);
    if on_main {
        // The window calls run inline, and may come straight back here.
        drop(core);
        dispatch(app, &effects, true);
    } else {
        // Posting doesn't wait, and under `core` keeps the order across
        // threads.
        dispatch(app, &effects, false);
        drop(core);
    }
    // The mouse hook looks again: in only while he can be clicked.
    crate::hook::poke();
    Ok((status, effects))
}

/// Start the effects' threads, and run their window work on the main
/// thread: inline when already there, else posted as one closure (the event
/// loop runs closures in the order posted).
fn dispatch(app: &AppHandle, effects: &[Effect], on_main: bool) {
    for effect in effects {
        match *effect {
            Effect::ArmWatchdog { instance } => arm_watchdog(app, instance),
            Effect::ArmLease { instance, gen } => arm_lease(app, instance, gen),
            Effect::ArmVisit { gen, stage } => arm_visit(app, gen, stage),
            Effect::Reopen => reopen(app),
            _ => {}
        }
    }
    let work = main_thread_effects(effects);
    if work.is_empty() {
        return;
    }
    let h = app.clone();
    let run = move || run_on_main(&h, &work);
    if on_main {
        run();
    } else if app.run_on_main_thread(run).is_err() {
        tracing::debug!("avatar effects not run: the app is closing");
    }
}

/// The effects that are main-thread work, in order: the window's, the
/// tray's, the visit's moves, and the status event. `Build` is `open`'s,
/// `Reopen` opens him anew, and the three timers are threads.
fn main_thread_effects(effects: &[Effect]) -> Vec<Effect> {
    effects
        .iter()
        .copied()
        .filter(|e| {
            !matches!(
                e,
                Effect::Build { .. }
                    | Effect::ArmWatchdog { .. }
                    | Effect::ArmLease { .. }
                    | Effect::ArmVisit { .. }
                    | Effect::Reopen
            )
        })
        .collect()
}

/// Main thread, `core` released.
///
/// `Emit` sends the status as it is when the effect runs, not as it was at
/// the step, and only ever from here. An emit runs inline on the main
/// thread but is only queued from any other, so emitting at the step let a
/// worker's older status (the cover watch, a command) reach the page after
/// a hotkey's newer one. From the main thread, in order, and level-triggered,
/// the last status the page sees is always the current one.
fn run_on_main(app: &AppHandle, effects: &[Effect]) {
    // A panic here would unwind into the event loop's callback and abort.
    crate::logs::guard("avatar effects", || run_effects(app, effects));
}

fn run_effects(app: &AppHandle, effects: &[Effect]) {
    let Some(shared) = shared(app) else {
        return;
    };
    run_on(&shared, effects, &Desktop::of(app), &Running(app, &shared));
}

/// The app's side of the effects: a trait so their order, and the steps
/// they make, are tested over a fake.
trait Shell {
    fn refresh_tray(&self);
    /// Send the status as it is now.
    fn emit_status(&self);
    /// Start the move to a card ([`leave`]).
    fn start_leave(&self, gen: u32, to: OverlayRect);
    /// Step at once, as [`step`] does on the main thread.
    fn step_now(&self, input: Input);
}

/// The running app.
struct Running<'a>(&'a AppHandle, &'a OverlayShared);

impl Shell for Running<'_> {
    fn refresh_tray(&self) {
        crate::tray::refresh(self.0);
    }

    fn emit_status(&self) {
        let now = self.1.core().status();
        let _ = self.0.emit(OVERLAY_STATUS_EVENT, &now);
    }

    fn start_leave(&self, gen: u32, to: OverlayRect) {
        leave(self.0, self.1, gen, to);
    }

    fn step_now(&self, input: Input) {
        let _ = step(self.0, input);
    }
}

/// `effects` in order: main thread, `core` released.
fn run_on(shared: &OverlayShared, effects: &[Effect], n: &impl Native, s: &impl Shell) {
    for &effect in effects {
        match effect {
            Effect::RefreshTray => s.refresh_tray(),
            Effect::Emit => s.emit_status(),
            Effect::Leave { gen, to } => s.start_leave(gen, to),
            Effect::Return { gen, to } => {
                let ok = go_back(shared, to, n);
                tracing::info!(ok, "avatar: home from a card");
                // Inline, before the effects after it: a visit still
                // returning hears it, any other ignores it.
                s.step_now(Input::Moved { gen, home: true, ok });
            }
            _ => window_effect(shared, effect, n),
        }
    }
}

/// One window effect, on the main thread with `core` released.
fn window_effect(shared: &OverlayShared, effect: Effect, n: &impl Native) {
    match effect {
        Effect::ApplyWindow => {
            reconcile_on(shared, n);
        }
        // His page was loading when he was asked to quit: not shown now.
        Effect::Show if crate::quitting() => {}
        Effect::Show => show(shared, n),
        Effect::Focus => focus(shared, n),
        Effect::ReturnFocus => return_focus(shared, n),
        Effect::Park { .. } => {
            // Level-triggered, like ApplyWindow: a closure posted from a
            // worker may run after a newer inline step, so the window goes
            // where the core says now, not where it said when this was
            // queued.
            let (on, live) = {
                let c = shared.core();
                (c.parked, c.live())
            };
            if live {
                park(shared, on, n);
            }
        }
        Effect::Cloak => cloak(shared, true, n),
        Effect::Uncloak => cloak(shared, false, n),
        Effect::CloseWindow => n.close(),
        Effect::DestroyWindow => {
            going(shared, n);
            n.destroy();
        }
        Effect::Build { .. }
        | Effect::ArmWatchdog { .. }
        | Effect::ArmLease { .. }
        | Effect::ArmVisit { .. }
        | Effect::Reopen
        | Effect::Emit
        | Effect::RefreshTray => {}
        // `run_effects`' own: they step the machine again.
        Effect::Leave { .. } | Effect::Return { .. } => {}
    }
}

/// `Cloak` and `Uncloak`. A cloak failing is logged when it starts and
/// stops failing, and the visit's move then waits longer (`leave`).
fn cloak(shared: &OverlayShared, on: bool, n: &impl Native) {
    let hwnd = shared.hwnd.load(Ordering::SeqCst);
    if hwnd == 0 {
        return;
    }
    // Told not to (a dev build's diagnostics.render): as if it failed, so
    // the move takes the fallback's way. Said as the window was built.
    if on && shared.cloak_off.load(Ordering::SeqCst) {
        shared.cloak_failed.store(true, Ordering::SeqCst);
        return;
    }
    let ok = n.cloak(hwnd, on);
    if on {
        let failed_before = shared.cloak_failed.swap(!ok, Ordering::SeqCst);
        // It changed.
        if failed_before == ok {
            if ok {
                tracing::info!("the avatar window cloaks again");
            } else {
                tracing::warn!("couldn't cloak the avatar window: a visit moves it uncloaked, after two DwmFlush calls");
            }
        }
    } else if !ok {
        // Once more: a window left cloaked is out of sight for good.
        if !n.cloak(hwnd, false) && !shared.cloak_failed.load(Ordering::SeqCst) {
            tracing::warn!("couldn't uncloak the avatar window");
        }
    }
}

/// `Leave`: a worker waits for the cloak to reach the screen (one
/// `DwmFlush`; two when the cloak failed, the page having drawn its empty
/// frames), then the move runs on the main thread ([`arrive`]). From the
/// main thread.
fn leave(app: &AppHandle, shared: &OverlayShared, gen: u32, to: OverlayRect) {
    let flushes = flushes(shared);
    let h = app.clone();
    let spawned = thread::Builder::new()
        .name("fritz-avatar-leave".into())
        .spawn(move || {
            for _ in 0..flushes {
                if !windows_ext::dwm_flush() {
                    tracing::debug!("DwmFlush refused");
                }
            }
            let a = h.clone();
            let posted = h.run_on_main_thread(move || {
                crate::logs::guard("avatar visit", || arrive_now(&a, gen, to));
            });
            if posted.is_err() {
                tracing::debug!("avatar not moved to the card: the app is closing");
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't start the avatar's move to a card");
        // Inline, as `Return`'s `Moved` is: home at once.
        let _ = step(app, Input::VisitAbort { gen });
    }
}

/// How many compositions the move to a card waits for: one, or two when
/// the cloak failed.
fn flushes(shared: &OverlayShared) -> u32 {
    if shared.cloak_failed.load(Ordering::SeqCst) {
        2
    } else {
        1
    }
}

/// [`leave`]'s main-thread half: the move, then `Moved`.
fn arrive_now(app: &AppHandle, gen: u32, to: OverlayRect) {
    let Some(shared) = shared(app) else {
        return;
    };
    let Some(ok) = arrive(&shared, gen, to, &Desktop::of(app)) else {
        return;
    };
    let cloaked = !shared.cloak_failed.load(Ordering::SeqCst);
    tracing::info!(ok, cloaked, "avatar: at a card");
    let _ = step(app, Input::Moved { gen, home: false, ok });
}

/// The move to a card, on the main thread once the cloak is on screen:
/// only while visit `gen` is still leaving and unmoved, so a trip home
/// stepped since leaves it nothing to do (None). Home is the spot he left,
/// and the window is marked away, before it moves, so no reader takes the
/// card for home. Whether it was read back at `to`, size and all; a parked
/// window isn't moved, and sends him home.
fn arrive(shared: &OverlayShared, gen: u32, to: OverlayRect, n: &impl Native) -> Option<bool> {
    let visit = shared.core().visit;
    let back = visit
        .filter(|v| v.gen == gen && v.stage == Stage::Leaving && !v.moved)?
        .back;
    if shared.window_parked.load(Ordering::SeqCst) {
        return Some(false);
    }
    let dpi = n.dpi(shared.hwnd.load(Ordering::SeqCst));
    *shared.home() = Some(Spot { rect: back, dpi });
    shared.window_away.store(true, Ordering::SeqCst);
    Some(moved_to(shared, to, n))
}

/// `Return`, at once on the main thread: `to` is home, and the window goes
/// there, sized too if his scale changed, unless it is parked (the tray's
/// Hide ahead of this list), when the unpark takes it there. The away mark
/// comes off once it is home or off screen; a move Windows refused leaves
/// it on, so readers keep `home` until a park or a new window. Whether it
/// was read back at `to`; parked counts.
fn go_back(shared: &OverlayShared, to: OverlayRect, n: &impl Native) -> bool {
    let hwnd = shared.hwnd.load(Ordering::SeqCst);
    // The spot he left, as it was measured then; never left, as he is.
    let left = (*shared.home()).filter(|h| h.rect == to);
    *shared.home() = Some(left.unwrap_or_else(|| Spot { rect: to, dpi: n.dpi(hwnd) }));
    if shared.window_parked.load(Ordering::SeqCst) {
        // Off screen: the park took the away mark off.
        return true;
    }
    if !n.place(hwnd, to) {
        tracing::warn!("couldn't move the avatar window home from a card");
        return false;
    }
    shared.window_away.store(false, Ordering::SeqCst);
    n.bounds(hwnd).map(rect_of) == Some(to)
}

/// Move (and size) the window to `to`; whether it was read back there.
/// Like `go_back`'s move, only ever made in a main-thread closure, inside
/// tao's handler, so a scale change it causes is delivered after it (tao
/// buffers it), never in the middle.
fn moved_to(shared: &OverlayShared, to: OverlayRect, n: &impl Native) -> bool {
    let hwnd = shared.hwnd.load(Ordering::SeqCst);
    n.place(hwnd, to) && n.bounds(hwnd).map(rect_of) == Some(to)
}

/// Apply the latest window state, if the window is live; whether it was.
/// A closure that runs late reads the state as it is then.
fn reconcile_on(shared: &OverlayShared, n: &impl Native) -> bool {
    let plan = shared.core().reconcile_plan(R1_RUNG);
    let Some(plan) = plan else {
        return false;
    };
    apply_setters(shared, &plan, n);
    true
}

/// Run `plan` in its order. tao skips the flags that didn't change, so a
/// repeat apply makes no Win32 call.
fn apply_setters(shared: &OverlayShared, plan: &[Setter], n: &impl Native) {
    let hwnd = shared.hwnd.load(Ordering::SeqCst);
    for setter in plan {
        match *setter {
            Setter::IgnoreCursor(on) => {
                n.set_ignore_cursor(on);
                // Locked is click-through and never activated: the two go
                // together. (Arrange made it focusable in `focus`, before it
                // took the foreground.)
                if on {
                    n.set_focusable(false);
                }
            }
            Setter::LayerOpaque => n.make_layered_opaque(hwnd),
            Setter::Resizable(on) => n.set_resizable(on),
        }
    }
}

/// Apply the window state, then show it, back to back. A window no longer
/// live isn't shown.
fn show(shared: &OverlayShared, n: &impl Native) {
    if reconcile_on(shared, n) {
        n.show();
    }
}

/// Take the foreground for Arrange, remembering who to give it back to
/// ([`keyboard::return_target`]). The window must be able to activate first.
fn focus(shared: &OverlayShared, n: &impl Native) {
    let ours = shared.hwnd.load(Ordering::SeqCst);
    let back = keyboard::return_target(n.foreground(), ours, n);
    shared.return_to.store(back, Ordering::SeqCst);
    n.set_focusable(true);
    let ok = n.try_foreground(ours);
    tracing::info!(ok, "avatar focus");
}

/// On Lock: who gets the keyboard depends on who holds it now.
/// - Fritz: the window that had it before Arrange, if it can still take it,
///   else the app beneath.
/// - The tray's hidden window (a Lock from its menu): the app beneath, which
///   is the app in use before the menu opened (the control window, if it
///   was that) — not the pre-Arrange window, which the owner may have left
///   since.
/// - Anyone else (someone else's app, or a visible window of ours): left
///   alone, as DivoraVoice's Lock from Settings is.
///
/// Locked Fritz never keeps the keyboard: with no app open, the desktop
/// takes it (`next_app_window`'s last resort).
fn return_focus(shared: &OverlayShared, n: &impl Native) {
    let ours = shared.hwnd.load(Ordering::SeqCst);
    let saved = shared.return_to.swap(0, Ordering::SeqCst);
    let fg = n.foreground();
    let settings = n.settings_window();
    let target = if fg == ours {
        keyboard::hand_back(saved, ours, n)
    } else if fg != 0 && n.owned_by_us(fg) && !n.can_take_foreground(fg) {
        n.next_app_window(ours, settings)
    } else {
        return;
    };
    // `fg` is Fritz's, or stands in for him (the tray's window), here.
    if should_return_focus(ours, ours, target, n.can_take_foreground(target)) {
        let ok = n.try_foreground(target);
        tracing::debug!(ok, "avatar focus handed back");
    }
}

/// Park: remember where he stands (unless he's already off screen, or away
/// at a card, when `home` holds the spot he left) and move him off every
/// monitor. Unpark: back to where he stood, sized for the monitor there now,
/// which may be another, or have another scale, since. A move Windows
/// refused leaves him parked, so that readers keep `home`. A move, never a
/// hide or a show, so the window is never re-shown or re-activated.
fn park(shared: &OverlayShared, on: bool, n: &impl Native) {
    let hwnd = shared.hwnd.load(Ordering::SeqCst);
    if on {
        // Already off screen (parked twice): home stays where he stood.
        if !shared.window_parked.swap(true, Ordering::SeqCst)
            && !shared.window_away.load(Ordering::SeqCst)
        {
            if let Some(at) = n.spot(hwnd) {
                *shared.home() = Some(at);
            }
        }
        n.move_to(PARK_AT.0, PARK_AT.1);
        // Off screen, `home` is what every reader gets: no longer away.
        shared.window_away.store(false, Ordering::SeqCst);
    } else {
        let home = *shared.home();
        let Some(to) = home.map(|s| n.on_screen(s)) else {
            tracing::warn!("unparked with nowhere to stand; Fritz stays off screen");
            return;
        };
        *shared.home() = Some(to);
        if stand(hwnd, to.rect, n) {
            shared.window_parked.store(false, Ordering::SeqCst);
        } else {
            tracing::warn!("couldn't move the avatar window back onto the screen");
        }
    }
}

/// Size, move and read back, as `place_window` does off the main thread, and
/// for the same reason: crossing onto a monitor of another scale, tao sizes
/// the window anew inside the call. Its own event for that is delivered
/// later, and sizes nothing. Whether Windows moves the window at all.
fn stand(hwnd: isize, to: OverlayRect, n: &impl Native) -> bool {
    for _ in 0..3 {
        if !n.place(hwnd, to) {
            return false;
        }
        if n.bounds(hwnd).map(rect_of) == Some(to) {
            break;
        }
    }
    true
}

/// `Watchdog(instance)` once `WATCHDOG` has passed.
fn arm_watchdog(app: &AppHandle, instance: u32) {
    let h = app.clone();
    let spawned = thread::Builder::new()
        .name("fritz-avatar-watchdog".into())
        .spawn(move || {
            thread::sleep(WATCHDOG);
            // Nothing to do when it had started by then.
            if step_effects(&h, Input::Watchdog { instance }).is_ok_and(|(_, did)| !did.is_empty()) {
                tracing::warn!(instance, "his window didn't start within {} s, so it is closed", WATCHDOG.as_secs());
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't start the avatar watchdog");
    }
}

/// `Reopen`: where he last stood, as *Show him* does, and hidden if he is.
/// Not here: opening him asks for `core`, which may be held now.
fn reopen(app: &AppHandle) {
    let h = app.clone();
    tauri::async_runtime::spawn(async move {
        if !crate::quitting() {
            tracing::info!("his window didn't start: opening it once more");
            crate::open_avatar(&h);
        }
    });
}

/// How long a window whose page is lost may take to go. What took its page
/// may have the whole PC waiting for memory, and nobody waits for this.
const LOST_WAIT: Duration = Duration::from_secs(30);

/// His page's process has gone (lost_page.rs): his window goes at once, for
/// what stands in it now, and where he stood is kept for the next. Whether
/// it has gone, and is to be opened again: one that was closing already is
/// closed because somebody asked for that. It waits, so never on the main
/// thread.
pub fn page_lost(app: &AppHandle) -> bool {
    let Some(shared) = shared(app) else {
        return false;
    };
    if matches!(shared.core().phase, Phase::Closed | Phase::Closing { .. }) {
        return false;
    }
    let _ = step(app, Input::PageLost);
    let gone = wait_closed(&shared, LOST_WAIT, CLOSE_POLL);
    if !gone {
        tracing::warn!("his window hasn't closed, though its page is lost");
    }
    gone
}

/// `ArmVisit`: `VisitTimeout` once the stage's limit has passed, stepped on
/// the main thread with the visit's other inputs. Without its thread the
/// page's own steps still bring him home.
fn arm_visit(app: &AppHandle, gen: u32, stage: Stage) {
    let h = app.clone();
    let spawned = thread::Builder::new()
        .name("fritz-avatar-visit".into())
        .spawn(move || {
            thread::sleep(stage.limit());
            post_step(&h, Input::VisitTimeout { gen, stage });
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't time the avatar's visit");
    }
}

/// Step `input` on the main thread, posted from a worker (on the main
/// thread itself, tauri would run it at once).
fn post_step(app: &AppHandle, input: Input) {
    let h = app.clone();
    let posted = app.run_on_main_thread(move || {
        let _ = step(&h, input);
    });
    if posted.is_err() {
        tracing::debug!("avatar step not run: the app is closing");
    }
}

/// `avatar_presence`, from the page: he has vanished, or is shown again.
pub async fn presence(
    app: AppHandle,
    instance: u32,
    gen: u32,
    shown: bool,
) -> Result<OverlayStatus, String> {
    on_main(&app, Input::Presence { instance, gen, shown }).await
}

/// `avatar_visit_home`, from the page: he has vanished at the card, or a
/// new turn began.
pub async fn visit_home(app: AppHandle, instance: u32, gen: u32) -> Result<OverlayStatus, String> {
    on_main(&app, Input::VisitHome { instance, gen }).await
}

/// `avatar_visit`, from the page: may he go to the card `card`? Granted,
/// the status, his visit in it; refused, why.
pub async fn visit(app: AppHandle, instance: u32, card: String) -> Result<OverlayStatus, Refused> {
    let card = crate::settings::WIDGETS.into_iter().find(|w| *w == card).ok_or(NO_SUCH_CARD)?;
    on_main_with(&app, move |h| ask_now(h, instance, card)).await
}

/// The ask, on the main thread: nothing moves him between what it reads
/// and the step. Granted, the ring flares where he will appear.
fn ask_now(app: &AppHandle, instance: u32, card: &'static str) -> Result<OverlayStatus, Refused> {
    let Some(shared) = shared(app) else {
        return Err(Refusal::NotOpen.message().into());
    };
    let sight = Seeing { hwnd: shared.hwnd.load(Ordering::SeqCst), instance, card };
    let asked = ask_on(&shared, instance, &sight).and_then(|trip| {
        let back = rect_of(trip.back);
        step(app, Input::Visit { instance, card, spot: trip.spot, side: trip.side, back })
            .map(|_| trip)
            .map_err(|r| r.message().into())
    });
    match asked {
        Ok(trip) => {
            tracing::info!(card, side = ?trip.side, "avatar: off to a card");
            let now = status(app);
            // Its own guard: the page hears of the grant whatever befalls
            // the ring.
            let _ = crate::logs::guard("avatar portal", || crate::wallpaper::portal(app, &trip.page, trip.monitor, trip.at));
            Ok(now)
        }
        Err(no) => {
            tracing::info!(card, why = %no.text, "avatar: no visit to a card");
            Err(no)
        }
    }
}

/// Whether the page `instance` may ask for a visit, and where to: the
/// machine's refusals first (the cheapest, and the ones the page should
/// hear), then a window not home (still at a card from a move Windows
/// refused, or still parked, its unpark not yet run), then `visit::plan`.
fn ask_on(shared: &OverlayShared, instance: u32, sight: &impl visit::Sight) -> Result<visit::Trip, Refused> {
    shared.core().may_ask(instance).map_err(Refusal::message)?;
    if shared.window_away.load(Ordering::SeqCst) || shared.window_parked.load(Ordering::SeqCst) {
        return Err(NOT_HOME.into());
    }
    visit::plan(sight)
}

/// The screen as the ask reads it, for his window `hwnd`, his page
/// `instance` and the card `card`.
struct Seeing {
    hwnd: isize,
    instance: u32,
    card: &'static str,
}

impl visit::Sight for Seeing {
    fn display_on(&self) -> bool {
        crate::power::display_on()
    }

    fn primary(&self) -> Option<crate::workerw::Monitor> {
        crate::workerw::monitors().into_iter().find(|m| m.primary)
    }

    fn window(&self) -> Option<Bounds> {
        windows_ext::window_bounds(self.hwnd)
    }

    fn window_dpi(&self) -> u32 {
        windows_ext::window_dpi(self.hwnd)
    }

    fn fullscreen_over(&self, monitor: Bounds) -> bool {
        windows_ext::fullscreen_over(monitor)
    }

    fn card(&self, primary: crate::workerw::Monitor) -> Result<(Bounds, String), &'static str> {
        let (label, origin) = crate::wallpaper::primary_scene().ok_or_else(crate::study::no_scene)?;
        crate::widget_layout::card_now(&label, self.card, origin, primary).map(|card| (card, label))
    }

    fn body(&self, window: Bounds) -> Option<Bounds> {
        crate::hit_shape::body(window, self.instance)
    }

    fn cover(&self, card: Bounds, work: Bounds, scale: f64) -> Result<(), visit::Cover> {
        windows_ext::card_cover(card, self.hwnd, work, scale)
    }
}

/// Step a visit's input on the main thread, as all of them are, so their
/// effects run there in step order; the status once they have run (they
/// may step again: a move home says it is done at once). From a command.
async fn on_main(app: &AppHandle, input: Input) -> Result<OverlayStatus, String> {
    on_main_with(app, move |h| step(h, input).map(|_| status(h)).map_err(|r| r.message().to_owned())).await
}

/// `f` on the main thread, and its answer. From a command.
async fn on_main_with<E: From<&'static str> + Send + 'static>(
    app: &AppHandle,
    f: impl FnOnce(&AppHandle) -> Result<OverlayStatus, E> + Send + 'static,
) -> Result<OverlayStatus, E> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let h = app.clone();
    app.run_on_main_thread(move || {
        if let Some(r) = crate::logs::guard("avatar visit", || f(&h)) {
            let _ = tx.send(r);
        }
    })
    .map_err(|_| NOT_STEPPED)?;
    match tauri::async_runtime::spawn_blocking(move || rx.recv()).await {
        Ok(Ok(r)) => r,
        _ => Err(NOT_STEPPED.into()),
    }
}

/// A `LeaseTick` every `LEASE_TICK` while this Arrange lasts.
fn arm_lease(app: &AppHandle, instance: u32, gen: u32) {
    let h = app.clone();
    let spawned = thread::Builder::new()
        .name("fritz-avatar-lease".into())
        .spawn(move || loop {
            thread::sleep(LEASE_TICK);
            // A miss alone changes nothing; the last one locks him.
            if let Ok((OverlayStatus { error: Some(why), .. }, did)) = step_effects(&h, Input::LeaseTick { instance, gen }) {
                if !did.is_empty() {
                    tracing::warn!(instance, "arranging him: {why}");
                }
            }
            if !shared(&h).is_some_and(|s| s.core().in_lease(instance, gen)) {
                break;
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't start the avatar lease");
    }
}

/// The calls the effects make on the window and the desktop. A trait so the
/// order the shell makes them in is tested without a window.
trait Native: Keyboard {
    fn set_ignore_cursor(&self, on: bool);
    fn set_focusable(&self, on: bool);
    fn make_layered_opaque(&self, hwnd: isize);
    fn set_resizable(&self, on: bool);
    fn show(&self);
    fn close(&self);
    fn destroy(&self);
    fn unmark_non_rude(&self, hwnd: isize);
    fn bounds(&self, hwnd: isize) -> Option<Bounds>;
    /// The window's DPI: its monitor's (0 for none).
    fn dpi(&self, hwnd: isize) -> u32;
    /// Where the window is, with the DPI it is measured at.
    fn spot(&self, hwnd: isize) -> Option<Spot> {
        let dpi = self.dpi(hwnd);
        self.bounds(hwnd).map(|b| Spot { rect: rect_of(b), dpi })
    }
    fn move_to(&self, x: i32, y: i32);
    /// `s`, moved onto a live monitor if its middle is on none, and sized
    /// for the scale of the one it is on.
    fn on_screen(&self, s: Spot) -> Spot;
    /// Whether the cloak was taken.
    fn cloak(&self, hwnd: isize, on: bool) -> bool;
    /// Move and size in one call; whether it was taken.
    fn place(&self, hwnd: isize, r: OverlayRect) -> bool;
}

/// The real avatar window, if it still exists, and the desktop.
struct Desktop(Option<WebviewWindow>, keyboard::Desk);

impl Desktop {
    fn of(app: &AppHandle) -> Self {
        Self(app.get_webview_window(OVERLAY_LABEL), keyboard::Desk::of(app))
    }
}

impl Native for Desktop {
    fn set_ignore_cursor(&self, on: bool) {
        if let Some(w) = &self.0 {
            let _ = w.set_ignore_cursor_events(on);
        }
    }

    fn set_focusable(&self, on: bool) {
        if let Some(w) = &self.0 {
            let _ = w.set_focusable(on);
        }
    }

    fn make_layered_opaque(&self, hwnd: isize) {
        if !windows_ext::make_layered_opaque(hwnd) {
            tracing::debug!("avatar layered attributes refused");
        }
    }

    fn set_resizable(&self, on: bool) {
        if let Some(w) = &self.0 {
            let _ = w.set_resizable(on);
        }
    }

    fn show(&self) {
        if let Some(w) = &self.0 {
            let _ = w.show();
        }
    }

    fn close(&self) {
        if let Some(w) = &self.0 {
            let _ = w.close();
        }
    }

    fn destroy(&self) {
        if let Some(w) = &self.0 {
            let _ = w.destroy();
        }
    }

    fn unmark_non_rude(&self, hwnd: isize) {
        crate::non_rude::unmark_non_rude(hwnd);
    }

    fn bounds(&self, hwnd: isize) -> Option<Bounds> {
        windows_ext::window_bounds(hwnd)
    }

    fn dpi(&self, hwnd: isize) -> u32 {
        windows_ext::window_dpi(hwnd)
    }

    fn move_to(&self, x: i32, y: i32) {
        if let Some(w) = &self.0 {
            let _ = w.set_position(PhysicalPosition::new(x, y));
        }
    }

    fn on_screen(&self, s: Spot) -> Spot {
        onto_screen(s)
    }

    fn cloak(&self, hwnd: isize, on: bool) -> bool {
        windows_ext::cloak(hwnd, on)
    }

    fn place(&self, hwnd: isize, r: OverlayRect) -> bool {
        windows_ext::place(hwnd, bounds_of(r))
    }
}

impl Keyboard for Desktop {
    fn foreground(&self) -> isize {
        self.1.foreground()
    }

    fn try_foreground(&self, hwnd: isize) -> bool {
        self.1.try_foreground(hwnd)
    }

    fn can_take_foreground(&self, hwnd: isize) -> bool {
        self.1.can_take_foreground(hwnd)
    }

    fn owned_by_us(&self, hwnd: isize) -> bool {
        self.1.owned_by_us(hwnd)
    }

    fn settings_window(&self) -> isize {
        self.1.settings_window()
    }

    fn said_window(&self) -> isize {
        self.1.said_window()
    }

    fn next_app_window(&self, skip: isize, also: isize) -> isize {
        self.1.next_app_window(skip, also)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    use super::{
        adopt, apply_setters, arrive, ask_on, avatar_url, flushes, forget, go_back, going,
        main_thread_effects, no_ready_script, park, render_script, return_focus, run_on, show, spot_on,
        wait_closed, window_effect, Native, OverlayShared, Shell, Spot, BROWSER_ARGS, NOT_HOME, PARK_AT,
    };
    use crate::keyboard::Keyboard;
    use crate::overlay_machine::{
        should_return_focus, Effect, Input, OverlayRect, Phase, Setter, Side, Stage, Visit,
        VisitStatus, R1_RUNG,
    };
    use crate::windows_ext::Bounds;

    const OURS: isize = 7;
    const GAME: isize = 42;
    /// The tray's hidden window: ours, and never able to take the keyboard.
    const TRAY: isize = 9;
    /// The app beneath in z-order.
    const BENEATH: isize = 77;

    /// Records the shell's calls, in order.
    #[derive(Default)]
    struct Fake {
        calls: RefCell<Vec<String>>,
        foreground: isize,
        /// Windows that may take the foreground.
        takeable: Vec<isize>,
        /// Windows of our own process besides the avatar.
        ours: Vec<isize>,
        /// The control window, one of `ours` (0: none).
        settings: isize,
        /// The top-level windows, top first; empty: `next_app_window` is
        /// `next_app`. Else it walks them as the real one does: the first
        /// that isn't skipped, can take the keyboard (stands for visible
        /// and not minimised) and isn't ours unless it is `also`; failing
        /// any, `next_app` (the desktop).
        z: Vec<isize>,
        next_app: isize,
        bounds: Option<Bounds>,
        /// The window's DPI.
        dpi: u32,
        /// Where `on_screen` puts a spot; unchanged when None.
        screen: Option<Spot>,
        /// Cloaks fail.
        cloak_fails: bool,
        /// Where the last `place` left the window; `bounds` reads it first.
        placed: Cell<Option<Bounds>>,
        /// Where a `place` lands instead of where it was sent (a rescale).
        lands: Option<Bounds>,
        /// How many of the first `place`s land there; none: all.
        rescales: Cell<Option<u32>>,
        /// Windows refuses the moves.
        place_fails: bool,
        /// What `place` notes first, as it is called.
        on_place: Option<Box<dyn Fn() -> String>>,
    }

    impl Fake {
        fn log(&self, call: String) {
            self.calls.borrow_mut().push(call);
        }

        fn calls(&self) -> Vec<String> {
            self.calls.borrow().clone()
        }
    }

    impl Native for Fake {
        fn set_ignore_cursor(&self, on: bool) {
            self.log(format!("ignore {on}"));
        }
        fn set_focusable(&self, on: bool) {
            self.log(format!("focusable {on}"));
        }
        fn make_layered_opaque(&self, hwnd: isize) {
            self.log(format!("layered {hwnd}"));
        }
        fn set_resizable(&self, on: bool) {
            self.log(format!("resizable {on}"));
        }
        fn show(&self) {
            self.log("show".into());
        }
        fn close(&self) {
            self.log("close".into());
        }
        fn destroy(&self) {
            self.log("destroy".into());
        }
        fn unmark_non_rude(&self, hwnd: isize) {
            self.log(format!("unmark {hwnd}"));
        }
        fn bounds(&self, _hwnd: isize) -> Option<Bounds> {
            self.placed.get().or(self.bounds)
        }
        fn dpi(&self, _hwnd: isize) -> u32 {
            self.dpi
        }
        fn move_to(&self, x: i32, y: i32) {
            self.log(format!("move {x} {y}"));
        }
        fn on_screen(&self, s: Spot) -> Spot {
            self.screen.unwrap_or(s)
        }
        fn cloak(&self, _hwnd: isize, on: bool) -> bool {
            self.log(format!("cloak {on}"));
            !self.cloak_fails
        }
        fn place(&self, _hwnd: isize, r: OverlayRect) -> bool {
            if let Some(note) = &self.on_place {
                self.log(note());
            }
            self.log(placed(r));
            if self.place_fails {
                return false;
            }
            let rescaled = self.rescales.get() != Some(0);
            self.rescales.set(self.rescales.get().map(|n| n.saturating_sub(1)));
            self.placed.set(self.lands.filter(|_| rescaled).or(Some(super::bounds_of(r))));
            true
        }
    }

    /// A spot `at` that place.
    fn home_at(x: i32, y: i32) -> Spot {
        Spot { rect: OverlayRect { x, y, width: 300, height: 460 }, dpi: 96 }
    }

    /// Where `home` says he stands.
    fn stood(shared: &OverlayShared) -> Option<(i32, i32)> {
        shared.home().map(|s| (s.rect.x, s.rect.y))
    }

    fn placed(r: OverlayRect) -> String {
        format!("place {} {} {} {}", r.x, r.y, r.width, r.height)
    }

    impl Keyboard for Fake {
        fn foreground(&self) -> isize {
            self.foreground
        }
        fn try_foreground(&self, hwnd: isize) -> bool {
            self.log(format!("foreground {hwnd}"));
            true
        }
        fn can_take_foreground(&self, hwnd: isize) -> bool {
            self.takeable.contains(&hwnd)
        }
        fn owned_by_us(&self, hwnd: isize) -> bool {
            hwnd == OURS || self.ours.contains(&hwnd)
        }
        fn settings_window(&self) -> isize {
            self.settings
        }
        fn said_window(&self) -> isize {
            0
        }
        fn next_app_window(&self, skip: isize, also: isize) -> isize {
            self.z
                .iter()
                .copied()
                .find(|&w| {
                    w != skip
                        && self.can_take_foreground(w)
                        && (!self.owned_by_us(w) || w == also)
                })
                .unwrap_or(self.next_app)
        }
    }

    fn with_window(phase: Phase) -> OverlayShared {
        let shared = OverlayShared::new();
        adopt(&shared, OURS);
        shared.core().phase = phase;
        shared
    }

    fn at(left: i32, top: i32) -> Option<Bounds> {
        Some(Bounds {
            left,
            top,
            right: left + 300,
            bottom: top + 460,
        })
    }

    /// The build flags the spike stands on, and their order: click-through
    /// before the HWND is stored (and so before anything can show it).
    #[test]
    fn the_window_is_built_as_the_spike_requires() {
        let src = include_str!("overlay_windows.rs");
        let body =
            &src[src.find("async fn build_window").unwrap()..src.find("fn avatar_url").unwrap()];
        for flag in [
            ".transparent(true)",
            ".decorations(false)",
            ".shadow(false)",
            ".always_on_top(true)",
            ".skip_taskbar(true)",
            ".visible(false)",
            ".focused(false)",
            ".focusable(false)",
            ".additional_browser_args(BROWSER_ARGS)",
        ] {
            assert!(body.contains(flag), "build_window lost {flag}");
        }
        let through = body.find(".set_ignore_cursor_events(true)").unwrap();
        let stored = body.find("shared.hwnd.store(hwnd").unwrap();
        assert!(through < stored);
    }

    /// Every window in tauri.conf.json carries the same browser arguments as
    /// the avatar, or WebView2 forks a second environment. (Spike 0 declares
    /// none; PR 2's control and prompt windows must pass this.)
    #[test]
    fn every_window_shares_the_browser_arguments() {
        let conf: serde_json::Value =
            serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        for w in conf["app"]["windows"].as_array().unwrap() {
            assert_eq!(
                w["additionalBrowserArgs"].as_str(),
                Some(BROWSER_ARGS),
                "{}",
                w["label"]
            );
        }
        assert!(BROWSER_ARGS.contains("--disable-background-timer-throttling"));
        assert!(BROWSER_ARGS.ends_with(" --autoplay-policy=no-user-gesture-required"), "his voice plays with no click");
    }

    /// Opened again off the step that asks for it: a step on another thread
    /// holds `core`, which opening him takes. And never as he quits.
    #[test]
    fn he_is_opened_again_apart_from_the_step() {
        let src = include_str!("overlay_windows.rs").replace('\r', "");
        let of = |from: &str, to: &str| {
            let at = src.find(from).expect(from);
            &src[at..at + src[at..].find(to).expect(to)]
        };
        assert!(of("fn dispatch(", "\n}\n").contains("Effect::Reopen => reopen(app),"));
        let reopen = of("fn reopen(", "\n}\n");
        let spawned = reopen.find("tauri::async_runtime::spawn(async move {").unwrap();
        let quitting = reopen.find("if !crate::quitting() {").unwrap();
        assert!(spawned < quitting && quitting < reopen.find("crate::open_avatar(&h);").unwrap());
    }

    /// The window, tray, visit and status work keeps its order on the main
    /// thread; the window is built by `open`, and the timers are threads.
    #[test]
    fn main_thread_effects_keep_order_and_drop_the_rest() {
        let effects = [
            Effect::Build { instance: 1 },
            Effect::ApplyWindow,
            Effect::Park { on: true },
            Effect::ArmWatchdog { instance: 1 },
            Effect::Emit,
            Effect::Show,
            Effect::Focus,
            Effect::ArmLease {
                instance: 1,
                gen: 2,
            },
            Effect::RefreshTray,
            Effect::ReturnFocus,
            Effect::CloseWindow,
            Effect::DestroyWindow,
            Effect::Cloak,
            Effect::Leave { gen: 1, to: AT_CARD },
            Effect::ArmVisit {
                gen: 1,
                stage: Stage::Leaving,
            },
            Effect::Return { gen: 1, to: BACK },
            Effect::Reopen,
            Effect::Uncloak,
        ];
        assert_eq!(
            main_thread_effects(&effects),
            vec![
                Effect::ApplyWindow,
                Effect::Park { on: true },
                Effect::Emit,
                Effect::Show,
                Effect::Focus,
                Effect::RefreshTray,
                Effect::ReturnFocus,
                Effect::CloseWindow,
                Effect::DestroyWindow,
                Effect::Cloak,
                Effect::Leave { gen: 1, to: AT_CARD },
                Effect::Return { gen: 1, to: BACK },
                Effect::Uncloak,
            ]
        );
        assert_eq!(
            main_thread_effects(&[Effect::Emit, Effect::Build { instance: 3 }]),
            [Effect::Emit]
        );
    }

    /// Setters run in the plan's order, on the stored HWND, and Locked also
    /// makes the window unfocusable.
    #[test]
    fn setters_run_in_the_plan_order() {
        let shared = with_window(Phase::Starting { instance: 1 });
        let locked = [
            Setter::IgnoreCursor(true),
            Setter::LayerOpaque,
            Setter::Resizable(false),
        ];
        let fake = Fake::default();
        apply_setters(&shared, &locked, &fake);
        assert_eq!(
            fake.calls(),
            [
                "ignore true",
                "focusable false",
                "layered 7",
                "resizable false"
            ]
        );

        let arrange = [Setter::IgnoreCursor(false), Setter::Resizable(true)];
        let fake = Fake::default();
        apply_setters(&shared, &arrange, &fake);
        assert_eq!(fake.calls(), ["ignore false", "resizable true"]);
    }

    /// Show applies the state and shows only a live window; a window that
    /// closed before the posted Show ran is never shown.
    #[test]
    fn show_only_while_live() {
        for phase in [
            Phase::Closed,
            Phase::Creating {
                instance: 1,
                ready_early: true,
                cancel: false,
            },
            Phase::Closing { instance: 1 },
        ] {
            let shared = with_window(phase);
            let fake = Fake::default();
            show(&shared, &fake);
            assert_eq!(fake.calls(), Vec::<String>::new(), "{phase:?}");
        }
        let shared = with_window(Phase::Shown { instance: 1 });
        assert!(shared.core().reconcile_plan(R1_RUNG).is_some());
        let fake = Fake::default();
        show(&shared, &fake);
        let calls = fake.calls();
        assert_eq!(calls.last().map(String::as_str), Some("show"));
        assert!(
            calls.iter().position(|c| c == "ignore true") < calls.iter().position(|c| c == "show")
        );
    }

    /// Focus remembers who to give the keyboard back to: the foreground
    /// window when it is someone else's and usable, else the app beneath
    /// (Arrange from the tray finds the tray's own hidden window in front).
    /// It makes the window focusable before taking it.
    #[test]
    fn focus_remembers_who_gets_the_keyboard_back() {
        for (fg, back) in [(GAME, GAME), (OURS, BENEATH), (0, BENEATH), (TRAY, BENEATH)] {
            let shared = with_window(Phase::Painted { instance: 1 });
            let fake = Fake {
                foreground: fg,
                takeable: vec![GAME, BENEATH],
                ours: vec![TRAY],
                next_app: BENEATH,
                ..Fake::default()
            };
            window_effect(&shared, Effect::Focus, &fake);
            assert_eq!(shared.return_to.load(Ordering::SeqCst), back, "fg {fg}");
            assert_eq!(fake.calls(), ["focusable true", "foreground 7"], "fg {fg}");
        }
        // Someone else's window that can't take it back (minimised, gone).
        let shared = with_window(Phase::Painted { instance: 1 });
        let fake = Fake {
            foreground: GAME,
            next_app: BENEATH,
            ..Fake::default()
        };
        window_effect(&shared, Effect::Focus, &fake);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), BENEATH);
    }

    /// Arrange started from the control window gives the keyboard back to
    /// it on Lock; any other window of ours (the tray's) still never is.
    #[test]
    fn arrange_from_settings_returns_to_settings() {
        const SETTINGS: isize = 30;
        let shared = with_window(Phase::Painted { instance: 1 });
        let fake = Fake {
            foreground: SETTINGS,
            takeable: vec![SETTINGS, BENEATH],
            ours: vec![TRAY, SETTINGS],
            settings: SETTINGS,
            next_app: BENEATH,
            ..Fake::default()
        };
        window_effect(&shared, Effect::Focus, &fake);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), SETTINGS);
        let tray = Fake {
            foreground: TRAY,
            takeable: vec![TRAY, BENEATH],
            ours: vec![TRAY, SETTINGS],
            settings: SETTINGS,
            next_app: BENEATH,
            ..Fake::default()
        };
        let shared = with_window(Phase::Painted { instance: 1 });
        window_effect(&shared, Effect::Focus, &tray);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), BENEATH, "the tray's window isn't Settings");
        // Settings closed (hidden) meanwhile: it can't take it, the app beneath does.
        let gone = Fake {
            foreground: SETTINGS,
            takeable: vec![BENEATH],
            ours: vec![SETTINGS],
            settings: SETTINGS,
            next_app: BENEATH,
            ..Fake::default()
        };
        let shared = with_window(Phase::Painted { instance: 1 });
        window_effect(&shared, Effect::Focus, &gone);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), BENEATH);
    }

    /// Arrange or Lock from the tray while the control window was in use
    /// (on top of the z-order, under the tray's hidden window) hands the
    /// keyboard to it, not to the app beneath it; hidden or minimised, it
    /// is passed over, and no other window of ours ever counts.
    #[test]
    fn the_tray_returns_to_settings_in_use() {
        const SETTINGS: isize = 30;
        const PROMPT: isize = 11; // another visible window of ours
        let fake = |takeable: Vec<isize>, z: Vec<isize>| Fake {
            foreground: TRAY,
            takeable,
            ours: vec![TRAY, SETTINGS, PROMPT],
            settings: SETTINGS,
            z,
            next_app: BENEATH,
            ..Fake::default()
        };
        let cases = [
            (vec![SETTINGS, BENEATH], vec![TRAY, SETTINGS, BENEATH], SETTINGS),
            (vec![BENEATH], vec![TRAY, SETTINGS, BENEATH], BENEATH),
            (vec![SETTINGS, BENEATH], vec![TRAY, BENEATH, SETTINGS], BENEATH),
            (vec![PROMPT, BENEATH], vec![TRAY, PROMPT, BENEATH], BENEATH),
            (vec![SETTINGS, BENEATH, OURS], vec![TRAY, OURS, SETTINGS, BENEATH], SETTINGS),
        ];
        for (takeable, z, back) in cases {
            let case = format!("takeable {takeable:?} z {z:?}");
            // Arrange from the tray.
            let shared = with_window(Phase::Painted { instance: 1 });
            let tray = fake(takeable.clone(), z.clone());
            window_effect(&shared, Effect::Focus, &tray);
            assert_eq!(shared.return_to.load(Ordering::SeqCst), back, "arrange, {case}");
            // Lock from the tray, after an Arrange started elsewhere.
            let shared = with_window(Phase::Painted { instance: 1 });
            shared.return_to.store(GAME, Ordering::SeqCst);
            let tray = fake(takeable, z);
            return_focus(&shared, &tray);
            assert_eq!(tray.calls(), [format!("foreground {back}")], "lock, {case}");
        }
        // With no control window (0), every window of ours is passed over.
        let shared = with_window(Phase::Painted { instance: 1 });
        let none = Fake {
            settings: 0,
            ..fake(vec![SETTINGS, BENEATH], vec![TRAY, SETTINGS, BENEATH])
        };
        window_effect(&shared, Effect::Focus, &none);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), BENEATH);
    }

    /// With Fritz holding the keyboard, Lock gives it to the saved window if
    /// it can still take it, else to the app in use; and forgets the saved
    /// window either way.
    #[test]
    fn lock_gives_fritzs_keyboard_back() {
        for saved in [GAME, 0] {
            for takeable in [vec![], vec![GAME], vec![GAME, BENEATH], vec![BENEATH]] {
                let shared = with_window(Phase::Painted { instance: 1 });
                shared.return_to.store(saved, Ordering::SeqCst);
                let fake = Fake {
                    foreground: OURS,
                    takeable: takeable.clone(),
                    next_app: BENEATH,
                    ..Fake::default()
                };
                return_focus(&shared, &fake);
                let target = if saved != 0 && takeable.contains(&saved) {
                    saved
                } else {
                    BENEATH
                };
                let back = should_return_focus(OURS, OURS, target, takeable.contains(&target));
                let expected: Vec<String> = if back {
                    vec![format!("foreground {target}")]
                } else {
                    Vec::new()
                };
                let case = format!("saved {saved} takeable {takeable:?}");
                assert_eq!(fake.calls(), expected, "{case}");
                assert_eq!(shared.return_to.load(Ordering::SeqCst), 0, "{case}");
            }
        }
    }

    /// Lock from the tray finds the tray's hidden window in front, not
    /// Fritz: the app in use before the menu opened gets the keyboard — not
    /// the pre-Arrange window, which the owner may have left since.
    #[test]
    fn lock_from_the_tray_hands_on_to_the_app_in_use() {
        for saved in [GAME, TRAY, 0] {
            let shared = with_window(Phase::Painted { instance: 1 });
            shared.return_to.store(saved, Ordering::SeqCst);
            let fake = Fake {
                foreground: TRAY,
                takeable: vec![GAME, BENEATH],
                ours: vec![TRAY],
                next_app: BENEATH,
                ..Fake::default()
            };
            return_focus(&shared, &fake);
            assert_eq!(
                fake.calls(),
                [format!("foreground {BENEATH}")],
                "saved {saved}"
            );
        }
    }

    /// Someone else's window in front (Lock from Settings, the lease while
    /// the owner works elsewhere), or a visible window of ours: left alone.
    #[test]
    fn lock_leaves_someone_elses_keyboard_alone() {
        const PROMPT: isize = 11; // a visible window of ours (PR 2's prompt)
        for fg in [GAME, PROMPT, 0] {
            let shared = with_window(Phase::Painted { instance: 1 });
            shared.return_to.store(GAME, Ordering::SeqCst);
            let fake = Fake {
                foreground: fg,
                takeable: vec![GAME, BENEATH, PROMPT],
                ours: vec![PROMPT],
                next_app: BENEATH,
                ..Fake::default()
            };
            return_focus(&shared, &fake);
            assert_eq!(fake.calls(), Vec::<String>::new(), "fg {fg}");
            assert_eq!(shared.return_to.load(Ordering::SeqCst), 0, "fg {fg}");
        }
    }

    /// With no app open at all, the desktop takes the keyboard (that is what
    /// `next_app_window` returns then): Locked Fritz never keeps it.
    #[test]
    fn lock_over_an_empty_desktop_hands_it_to_the_desktop() {
        const DESKTOP: isize = 3;
        for fg in [OURS, TRAY] {
            let shared = with_window(Phase::Painted { instance: 1 });
            let fake = Fake {
                foreground: fg,
                takeable: vec![DESKTOP],
                ours: vec![TRAY],
                next_app: DESKTOP,
                ..Fake::default()
            };
            return_focus(&shared, &fake);
            assert_eq!(fake.calls(), [format!("foreground {DESKTOP}")], "fg {fg}");
        }
    }

    /// Parking remembers where he stood and moves him off every monitor;
    /// unparking puts him back there. Never a show or a hide.
    #[test]
    fn park_remembers_home_and_returns() {
        let shared = with_window(Phase::Painted { instance: 1 });
        let fake = Fake {
            bounds: at(1500, 600),
            dpi: 144,
            ..Fake::default()
        };
        park(&shared, true, &fake);
        park(&shared, false, &fake);
        assert_eq!(
            fake.calls(),
            [
                format!("move {} {}", PARK_AT.0, PARK_AT.1),
                "place 1500 600 300 460".into()
            ]
        );
        let home = shared.home().unwrap();
        assert_eq!(home, Spot { rect: OverlayRect { x: 1500, y: 600, width: 300, height: 460 }, dpi: 144 });
    }

    /// Parked twice (the window already off screen): home stays where he
    /// last stood, not at the parking spot.
    #[test]
    fn park_twice_keeps_the_real_home() {
        let shared = with_window(Phase::Painted { instance: 1 });
        park(
            &shared,
            true,
            &Fake {
                bounds: at(200, 300),
                ..Fake::default()
            },
        );
        park(
            &shared,
            true,
            &Fake {
                bounds: at(PARK_AT.0, PARK_AT.1),
                ..Fake::default()
            },
        );
        let fake = Fake::default();
        park(&shared, false, &fake);
        assert_eq!(fake.calls(), ["place 200 300 300 460"]);
    }

    /// Unparked to a spot no monitor shows any more (undocked since): he
    /// comes back onto a live one, sized for it, and that is home now.
    #[test]
    fn unpark_comes_back_onto_a_live_monitor() {
        let shared = with_window(Phase::Painted { instance: 1 });
        *shared.home() = Some(Spot { rect: OverlayRect { x: 4000, y: 500, width: 300, height: 460 }, dpi: 96 });
        let fixed = Spot { rect: OverlayRect { x: 1200, y: 500, width: 600, height: 920 }, dpi: 192 };
        let fake = Fake {
            screen: Some(fixed),
            ..Fake::default()
        };
        park(&shared, false, &fake);
        assert_eq!(fake.calls(), ["place 1200 500 600 920"]);
        assert_eq!(*shared.home(), Some(fixed));
    }

    /// The move back onto a monitor of another scale sizes the window anew
    /// (tao's), so it is made again until it is read back right, three times
    /// at most.
    #[test]
    fn unpark_sees_that_he_is_where_he_belongs() {
        let there = Spot { rect: OverlayRect { x: 1200, y: 500, width: 600, height: 920 }, dpi: 192 };
        let doubled = Some(Bounds { left: 1200, top: 500, right: 2400, bottom: 2340 });
        for (rescales, places) in [(Some(0), 1), (Some(1), 2), (Some(2), 3), (None, 3)] {
            let shared = with_window(Phase::Painted { instance: 1 });
            shared.window_parked.store(true, Ordering::SeqCst);
            *shared.home() = Some(there);
            let fake = Fake { lands: doubled, rescales: Cell::new(rescales), ..Fake::default() };
            park(&shared, false, &fake);
            assert_eq!(fake.calls(), vec![placed(there.rect); places], "{rescales:?}");
            assert_eq!(*shared.home(), Some(there));
            assert!(!shared.window_parked.load(Ordering::SeqCst), "on screen all the same");
        }
    }

    /// Off screen still, when Windows wouldn't move him: readers keep the
    /// spot he belongs at, never take the parking spot for it.
    #[test]
    fn an_unpark_windows_refused_leaves_him_parked() {
        let shared = with_window(Phase::Painted { instance: 1 });
        let refused = Fake { bounds: at(PARK_AT.0, PARK_AT.1), place_fails: true, ..Fake::default() };
        shared.window_parked.store(true, Ordering::SeqCst);
        *shared.home() = Some(home_at(200, 300));
        park(&shared, false, &refused);
        assert_eq!(refused.calls(), ["place 200 300 300 460"], "asked once");
        assert!(shared.window_parked.load(Ordering::SeqCst));
        assert_eq!(spot_on(&shared, false, &refused), Some(home_at(200, 300)));
        assert_eq!(spot_on(&shared, true, &refused), Some(home_at(200, 300)));
    }

    /// A Park effect goes where the core says when it runs, not where it
    /// said when it was queued: a posted park that lands after a newer
    /// inline unpark doesn't send him off screen behind the core's back.
    #[test]
    fn a_stale_park_follows_the_core() {
        let shared = with_window(Phase::Painted { instance: 1 });
        *shared.home() = Some(home_at(100, 200));
        shared.core().parked = false;
        let fake = Fake {
            bounds: at(100, 200),
            ..Fake::default()
        };
        window_effect(&shared, Effect::Park { on: true }, &fake);
        assert_eq!(fake.calls(), ["place 100 200 300 460"]);

        shared.core().parked = true;
        let fake = Fake {
            bounds: at(100, 200),
            ..Fake::default()
        };
        window_effect(&shared, Effect::Park { on: false }, &fake);
        assert_eq!(fake.calls(), [format!("move {} {}", PARK_AT.0, PARK_AT.1)]);

        // No live window: nothing to move.
        let shared = with_window(Phase::Closing { instance: 1 });
        shared.core().parked = true;
        let fake = Fake::default();
        window_effect(&shared, Effect::Park { on: true }, &fake);
        assert_eq!(fake.calls(), Vec::<String>::new());
    }

    /// With nowhere remembered, unparking leaves him where he is rather than
    /// guessing.
    #[test]
    fn unpark_without_home_stays_put() {
        let shared = with_window(Phase::Painted { instance: 1 });
        let fake = Fake::default();
        park(&shared, false, &fake);
        assert_eq!(fake.calls(), Vec::<String>::new());
    }

    /// A window going remembers where it stood, so a reopen after an
    /// Arrange drag and Alt+F4 comes back where he was dragged to; a parked
    /// one keeps the home it had.
    #[test]
    fn going_remembers_where_he_stood() {
        let shared = with_window(Phase::Painted { instance: 1 });
        *shared.home() = Some(home_at(1, 2));
        going(
            &shared,
            &Fake {
                bounds: at(900, 400),
                dpi: 120,
                ..Fake::default()
            },
        );
        assert_eq!(*shared.home(), Some(Spot { dpi: 120, ..home_at(900, 400) }));

        // Parked, then going: the park spot is not where he stood.
        park(
            &shared,
            true,
            &Fake {
                bounds: at(900, 400),
                ..Fake::default()
            },
        );
        going(
            &shared,
            &Fake {
                bounds: at(PARK_AT.0, PARK_AT.1),
                ..Fake::default()
            },
        );
        assert_eq!(stood(&shared), Some((900, 400)));
    }

    /// A monitor far to the left of the primary has coordinates like the
    /// park spot's. Dragged there, he stands there: parking, going and the
    /// next unpark all remember that spot.
    #[test]
    fn a_monitor_far_to_the_left_is_somewhere_to_stand() {
        let shared = with_window(Phase::Painted { instance: 1 });
        let far_left = Fake {
            bounds: at(-6500, 300),
            ..Fake::default()
        };
        going(&shared, &far_left);
        assert_eq!(stood(&shared), Some((-6500, 300)));
        park(&shared, true, &far_left);
        let fake = Fake::default();
        park(&shared, false, &fake);
        assert_eq!(fake.calls(), ["place -6500 300 300 460"]);
        assert!(!shared.window_parked.load(Ordering::SeqCst));
    }

    /// Set before the move off screen and cleared after the move back, so
    /// whoever reads where he stands mid-move gets home, never the park spot.
    #[test]
    fn the_shell_knows_its_own_park() {
        let shared = with_window(Phase::Painted { instance: 1 });
        let fake = Fake {
            bounds: at(1500, 600),
            ..Fake::default()
        };
        assert!(!shared.window_parked.load(Ordering::SeqCst));
        park(&shared, true, &fake);
        assert!(shared.window_parked.load(Ordering::SeqCst));
        park(&shared, false, &fake);
        assert!(!shared.window_parked.load(Ordering::SeqCst));
        // A new window, or none, starts unparked.
        park(&shared, true, &fake);
        shared.window_away.store(true, Ordering::SeqCst);
        adopt(&shared, 7);
        assert!(!shared.window_parked.load(Ordering::SeqCst));
        assert!(!shared.window_away.load(Ordering::SeqCst), "nor away");
        park(&shared, true, &fake);
        shared.window_away.store(true, Ordering::SeqCst);
        forget(&shared);
        assert!(!shared.window_parked.load(Ordering::SeqCst));
        assert!(!shared.window_away.load(Ordering::SeqCst));
    }

    const BACK: OverlayRect = OverlayRect {
        x: 100,
        y: 200,
        width: 300,
        height: 460,
    };
    const BACK_SPOT: Spot = Spot { rect: BACK, dpi: 96 };
    const AT_CARD: OverlayRect = OverlayRect {
        x: 2400,
        y: 90,
        width: 300,
        height: 460,
    };

    /// A painted window on visit 1 at `stage`, home where he left.
    fn visiting(stage: Stage, moved: bool) -> OverlayShared {
        let shared = with_window(Phase::Painted { instance: 1 });
        shared.core().visit = Some(Visit {
            gen: 1,
            card: "desk",
            spot: (AT_CARD.x, AT_CARD.y),
            side: Side::Right,
            back: BACK,
            stage,
            moved,
        });
        *shared.home() = Some(BACK_SPOT);
        shared
    }

    /// The move to the card: only while the visit is leaving and unmoved;
    /// home is the spot he left, and the window is marked away, before it
    /// moves; read back elsewhere, it says so.
    #[test]
    fn he_moves_to_the_card_only_while_leaving() {
        let shared = Rc::new(visiting(Stage::Leaving, false));
        *shared.home() = None;
        let seen = Rc::clone(&shared);
        let fake = Fake {
            bounds: at(BACK.x, BACK.y),
            dpi: BACK_SPOT.dpi,
            on_place: Some(Box::new(move || {
                let away = seen.window_away.load(Ordering::SeqCst);
                format!("away {away}, home {:?}", stood(&seen))
            })),
            ..Fake::default()
        };
        assert_eq!(arrive(&shared, 1, AT_CARD, &fake), Some(true));
        assert_eq!(fake.calls(), ["away true, home Some((100, 200))".to_owned(), placed(AT_CARD)]);
        assert!(shared.window_away.load(Ordering::SeqCst));
        assert_eq!(*shared.home(), Some(BACK_SPOT));
        // A move in flight when a trip home was stepped, or one for an
        // earlier visit: nothing to do.
        for (gen, stage, moved) in [
            (2, Stage::Leaving, false),
            (1, Stage::Leaving, true),
            (1, Stage::Granted, false),
            (1, Stage::AtCard, false),
            (1, Stage::Returning, false),
        ] {
            let shared = visiting(stage, moved);
            let fake = Fake::default();
            assert_eq!(arrive(&shared, gen, AT_CARD, &fake), None, "{gen} {stage:?} {moved}");
            assert!(fake.calls().is_empty());
            assert!(!shared.window_away.load(Ordering::SeqCst));
        }
        let over = visiting(Stage::Leaving, false);
        over.core().visit = None;
        assert_eq!(arrive(&over, 1, AT_CARD, &Fake::default()), None);
        // Rescaled on the way: read back another size.
        let shared = visiting(Stage::Leaving, false);
        let fake = Fake {
            lands: Some(Bounds {
                left: AT_CARD.x,
                top: AT_CARD.y,
                right: AT_CARD.x + 375,
                bottom: AT_CARD.y + 575,
            }),
            ..Fake::default()
        };
        assert_eq!(arrive(&shared, 1, AT_CARD, &fake), Some(false));
        // Parked ahead of it: not moved, and sent home.
        let shared = visiting(Stage::Leaving, false);
        shared.window_parked.store(true, Ordering::SeqCst);
        let fake = Fake::default();
        assert_eq!(arrive(&shared, 1, AT_CARD, &fake), Some(false));
        assert!(fake.calls().is_empty());
        assert!(!shared.window_away.load(Ordering::SeqCst));
    }

    /// Away at the card, whatever would take home from the window gets the
    /// spot he left: closing and a park (and the saver, through `standing`).
    /// The tray's Hide ahead of the move home: no move, the unpark takes him
    /// there.
    #[test]
    fn away_at_a_card_home_is_the_spot_he_left() {
        let at_card = || Fake {
            bounds: at(AT_CARD.x, AT_CARD.y),
            ..Fake::default()
        };
        let shared = visiting(Stage::AtCard, false);
        shared.window_away.store(true, Ordering::SeqCst);
        going(&shared, &at_card());
        assert_eq!(*shared.home(), Some(BACK_SPOT), "closing");
        park(&shared, true, &at_card());
        assert_eq!(*shared.home(), Some(BACK_SPOT), "a park");
        let fake = at_card();
        assert!(go_back(&shared, BACK, &fake), "parked counts");
        assert!(fake.calls().is_empty());
        assert!(!shared.window_away.load(Ordering::SeqCst));
        assert_eq!(*shared.home(), Some(BACK_SPOT), "as it was measured then, not as he is now");
        park(&shared, false, &fake);
        assert_eq!(fake.calls(), [placed(BACK)]);
    }

    /// The app's side over the fake: what it does goes in the fake's calls,
    /// and a step steps the core and runs its main-thread effects at once,
    /// as `step_effects` does on the main thread.
    struct Steps<'a>(&'a OverlayShared, &'a Fake);

    impl Shell for Steps<'_> {
        fn refresh_tray(&self) {
            self.1.log("tray".into());
        }
        fn emit_status(&self) {
            self.1.log("emit".into());
        }
        fn start_leave(&self, gen: u32, to: OverlayRect) {
            self.1.log(format!("leave {gen} {} {}", to.x, to.y));
        }
        fn step_now(&self, input: Input) {
            let effects = self.0.core().step(input);
            if let Ok(effects) = effects {
                run_on(self.0, &main_thread_effects(&effects), self.1, self);
            }
        }
    }

    /// A whole visit over the fake, from the machine's own lists: vanished,
    /// cloaked and moved there, shown; home the same way, its move said at
    /// once. A park at the card: home first, parked, then uncloaked, and
    /// the park reads him at home.
    #[test]
    fn a_visit_runs_as_the_machine_lists_it() {
        let shared = visiting(Stage::Granted, false);
        let fake = Fake {
            bounds: at(BACK.x, BACK.y),
            dpi: BACK_SPOT.dpi,
            ..Fake::default()
        };
        let app = Steps(&shared, &fake);
        app.step_now(Input::Presence { instance: 1, gen: 1, shown: false });
        // The worker's half, its flush done.
        assert_eq!(arrive(&shared, 1, AT_CARD, &fake), Some(true));
        app.step_now(Input::Moved { gen: 1, home: false, ok: true });
        app.step_now(Input::Presence { instance: 1, gen: 1, shown: true });
        assert_eq!(shared.core().visit.map(|v| v.stage), Some(Stage::AtCard));
        app.step_now(Input::VisitHome { instance: 1, gen: 1 });
        let returning = shared.core().visit.map(|v| (v.stage, v.moved));
        assert_eq!(returning, Some((Stage::Returning, true)), "home, and said so at once");
        app.step_now(Input::Presence { instance: 1, gen: 1, shown: true });
        assert_eq!(shared.core().visit, None);
        let (there, back) = (placed(AT_CARD), placed(BACK));
        assert_eq!(
            fake.calls(),
            [
                "cloak true", "leave 1 2400 90", "emit", // vanished
                &there, "emit", // moved there
                "cloak false", "emit", // shown there
                "cloak true", &back, "emit", "emit", // home: its Moved, then the list's
                "cloak false", "emit", // shown at home
            ]
            .map(str::to_owned)
        );
        assert_eq!(*shared.home(), Some(BACK_SPOT));
        assert!(!shared.window_away.load(Ordering::SeqCst));

        let shared = visiting(Stage::AtCard, false);
        shared.window_away.store(true, Ordering::SeqCst);
        let fake = Fake {
            bounds: at(AT_CARD.x, AT_CARD.y),
            dpi: BACK_SPOT.dpi,
            ..Fake::default()
        };
        Steps(&shared, &fake).step_now(Input::Park { on: true });
        let park = format!("move {} {}", PARK_AT.0, PARK_AT.1);
        assert_eq!(
            fake.calls(),
            ["cloak true", &back, &park, "cloak false", "emit"].map(str::to_owned)
        );
        assert_eq!(*shared.home(), Some(BACK_SPOT));
        assert_eq!(shared.core().visit, None);
        assert!(shared.window_parked.load(Ordering::SeqCst));
        assert!(!shared.window_away.load(Ordering::SeqCst));
    }

    /// A move home read back elsewhere says so, and home is the visit's all
    /// the same. One Windows refused keeps him away (readers keep home)
    /// until a park, which keeps home too.
    #[test]
    fn a_move_home_gone_wrong_keeps_home() {
        let shared = visiting(Stage::Returning, false);
        shared.window_away.store(true, Ordering::SeqCst);
        *shared.home() = None;
        let fake = Fake {
            lands: at(BACK.x + 7, BACK.y),
            dpi: BACK_SPOT.dpi,
            ..Fake::default()
        };
        assert!(!go_back(&shared, BACK, &fake));
        assert_eq!(*shared.home(), Some(BACK_SPOT));
        assert!(!shared.window_away.load(Ordering::SeqCst));

        let shared = visiting(Stage::Returning, false);
        shared.window_away.store(true, Ordering::SeqCst);
        *shared.home() = None;
        let refused = Fake {
            bounds: at(AT_CARD.x, AT_CARD.y),
            dpi: BACK_SPOT.dpi,
            place_fails: true,
            ..Fake::default()
        };
        assert!(!go_back(&shared, BACK, &refused));
        assert_eq!(*shared.home(), Some(BACK_SPOT));
        assert!(shared.window_away.load(Ordering::SeqCst));
        assert_eq!(spot_on(&shared, false, &refused), Some(BACK_SPOT));
        park(&shared, true, &refused);
        assert_eq!(*shared.home(), Some(BACK_SPOT));
        assert!(!shared.window_away.load(Ordering::SeqCst), "off screen, no longer away");
        park(&shared, false, &refused);
        assert_eq!(refused.calls().last(), Some(&placed(BACK)));
    }

    /// A cloak that fails is remembered (the move waits longer) until one
    /// is taken again; no window, no cloak.
    #[test]
    fn a_failed_cloak_is_remembered() {
        let shared = with_window(Phase::Painted { instance: 1 });
        let failing = Fake {
            cloak_fails: true,
            ..Fake::default()
        };
        assert_eq!(flushes(&shared), 1);
        window_effect(&shared, Effect::Cloak, &failing);
        assert_eq!(flushes(&shared), 2, "the fallback");
        window_effect(&shared, Effect::Uncloak, &failing);
        assert_eq!(flushes(&shared), 2, "an uncloak says nothing of it");
        window_effect(&shared, Effect::Uncloak, &Fake::default());
        assert_eq!(flushes(&shared), 2, "nor one that works");
        assert_eq!(failing.calls(), ["cloak true", "cloak false", "cloak false"], "an uncloak once more");

        window_effect(&shared, Effect::Cloak, &Fake::default());
        assert_eq!(flushes(&shared), 1);
        forget(&shared);
        let none = Fake::default();
        window_effect(&shared, Effect::Cloak, &none);
        window_effect(&shared, Effect::Uncloak, &none);
        assert!(none.calls().is_empty());
    }

    /// Told not to cloak (a dev build's diagnostics.render): none is asked
    /// for, and the move waits as the fallback's does; an uncloak all the
    /// same.
    #[test]
    fn a_cloak_turned_off_is_never_asked_for() {
        let shared = with_window(Phase::Painted { instance: 1 });
        shared.cloak_off.store(true, Ordering::SeqCst);
        let n = Fake::default();
        window_effect(&shared, Effect::Cloak, &n);
        assert_eq!(flushes(&shared), 2, "the fallback's way");
        window_effect(&shared, Effect::Uncloak, &n);
        assert_eq!(n.calls(), ["cloak false"]);
        shared.cloak_off.store(false, Ordering::SeqCst);
        window_effect(&shared, Effect::Cloak, &n);
        assert_eq!(flushes(&shared), 1);
        assert_eq!(n.calls(), ["cloak false", "cloak true"]);
    }

    /// His page is handed diagnostics.render as written, by a debug build
    /// alone, as his window is built; so is the cloak's switch.
    #[test]
    fn his_page_is_handed_the_render_block_in_a_dev_build() {
        assert_eq!(render_script(None), None);
        let r = serde_json::json!({"fps": 30, "loop": "hop"});
        assert_eq!(render_script(Some(&r)).unwrap(), r#"window.__FRITZ_RENDER__ = {"fps":30,"loop":"hop"};"#);
        let all = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let build = &src[src.find("let debug = cfg!(debug_assertions);").expect("read in a debug build")..];
        let build = &build[..build.find("adopt(&shared, 0);").unwrap()];
        assert!(build.contains("render_script(debug.then_some(diagnostics.render.as_ref()).flatten())"), "{build}");
        assert_eq!(render_script(Some(&serde_json::json!(true))).unwrap(), "window.__FRITZ_RENDER__ = true;");
        assert!(build.contains("shared.cloak_off.store(debug && diagnostics.cloak_off(), Ordering::SeqCst);"), "{build}");
        assert_eq!(src.matches("render_script(").count(), 2, "its one call");
        assert_eq!(src.matches("cloak_off.store(").count(), 1, "set in one place");
    }

    /// Away at a card, home is the spot he left and live is the window;
    /// parked, both are home, as is a window that can't be read.
    #[test]
    fn home_and_live_part_while_he_is_away() {
        let shared = visiting(Stage::AtCard, false);
        let fake = Fake {
            bounds: at(AT_CARD.x, AT_CARD.y),
            dpi: 144,
            ..Fake::default()
        };
        let there = Spot { rect: AT_CARD, dpi: 144 };
        let spots = |s: &OverlayShared| (spot_on(s, false, &fake), spot_on(s, true, &fake));
        assert_eq!(spots(&shared), (Some(there), Some(there)), "not marked away");
        shared.window_away.store(true, Ordering::SeqCst);
        assert_eq!(spots(&shared), (Some(BACK_SPOT), Some(there)));
        shared.core().parked = true;
        assert_eq!(spots(&shared), (Some(BACK_SPOT), Some(BACK_SPOT)));
        shared.core().parked = false;
        shared.window_parked.store(true, Ordering::SeqCst);
        assert_eq!(spots(&shared), (Some(BACK_SPOT), Some(BACK_SPOT)));
        shared.window_parked.store(false, Ordering::SeqCst);
        let unread = Fake::default();
        assert_eq!(spot_on(&shared, true, &unread), Some(BACK_SPOT));
    }

    fn body<'a>(src: &'a str, name: &str) -> &'a str {
        let at = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no fn {name}"));
        &src[at..at + src[at..].find("\n}\n").unwrap()]
    }

    /// The visit's inputs are stepped on the main thread: the page's two
    /// commands wait for it there, the move goes there once the cloak is
    /// on screen, the timers post to it, and a scale change sends him home.
    #[test]
    fn the_visit_is_stepped_on_the_main_thread() {
        let src = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        assert!(body(&src, "presence").contains("on_main(&app, Input::Presence { instance, gen, shown }).await"));
        assert!(body(&src, "visit_home").contains("on_main(&app, Input::VisitHome { instance, gen }).await"));
        assert!(body(&src, "on_main").contains("on_main_with(app, move |h| step(h, input).map(|_| status(h))"));
        let with = &src[src.find("async fn on_main_with<").unwrap()..];
        let with = &with[..with.find("\n}\n").unwrap()];
        assert!(with.contains("app.run_on_main_thread(move ||"));
        assert!(with.contains("crate::logs::guard(\"avatar visit\", || f(&h))"));
        // The ask: on the main thread too; read, then stepped, and only
        // then the ring.
        assert!(body(&src, "visit").contains("on_main_with(&app, move |h| ask_now(h, instance, card)).await"));
        let ask = body(&src, "ask_now");
        let order = ["ask_on(&shared, instance, &sight)", "step(app, Input::Visit {", "Ok(trip) => {", "let now = status(app);", "crate::wallpaper::portal(app, &trip.page, trip.monitor, trip.at)", "Ok(now)", "Err(no) => {"];
        assert!(order.map(|s| ask.find(s).expect(s)).is_sorted(), "{ask}");
        let leave = body(&src, "leave");
        let order = ["for _ in 0..flushes {", "windows_ext::dwm_flush()", "h.run_on_main_thread(", "arrive_now(&a, gen, to)"];
        assert!(order.map(|s| leave.find(s).expect(s)).is_sorted(), "{leave}");
        assert!(body(&src, "arm_visit").contains("post_step(&h, Input::VisitTimeout { gen, stage })"));
        assert!(body(&src, "run_effects").contains("run_on(&shared, effects, &Desktop::of(app), &Running(app, &shared));"));
        let running = &src[src.find("impl Shell for Running<'_> {").unwrap()..];
        assert!(body(running, "start_leave").contains("leave(self.0, self.1, gen, to);"));
        assert!(body(running, "step_now").contains("let _ = step(self.0, input);"));
        let events = body(&src, "on_window_event");
        let scale = &events[events.find("WindowEvent::ScaleFactorChanged").unwrap()..];
        assert!(scale[..scale.find("\n        }").unwrap()].contains("Input::VisitAbort { gen: v.gen }"));
    }

    /// What the ask reads is the screen's: his window and its scale, his
    /// shape, the primary's page and its card, the walk over the windows.
    #[test]
    fn the_ask_reads_the_real_screen() {
        let src = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        let seeing = &src[src.find("impl visit::Sight for Seeing {").unwrap()..];
        let seeing = &seeing[..=seeing.find("\n}\n").unwrap()];
        for (name, call) in [
            ("display_on", "crate::power::display_on()"),
            ("primary", "crate::workerw::monitors().into_iter().find(|m| m.primary)"),
            ("window", "windows_ext::window_bounds(self.hwnd)"),
            ("window_dpi", "windows_ext::window_dpi(self.hwnd)"),
            ("fullscreen_over", "windows_ext::fullscreen_over(monitor)"),
            ("card", "crate::widget_layout::card_now(&label, self.card, origin, primary).map(|card| (card, label))"),
            ("body", "crate::hit_shape::body(window, self.instance)"),
            ("cover", "windows_ext::card_cover(card, self.hwnd, work, scale)"),
        ] {
            let at = seeing.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no fn {name}"));
            let end = at + seeing[at..].find("\n    }\n").unwrap();
            assert!(seeing[at..end].contains(call), "{name}");
        }
        assert!(seeing.contains("crate::wallpaper::primary_scene().ok_or_else(crate::study::no_scene)?"));
        let ask = body(&src, "ask_now");
        assert!(ask.contains("Seeing { hwnd: shared.hwnd.load(Ordering::SeqCst), instance, card }"));
        assert!(ask.contains("let back = rect_of(trip.back);"));
        assert!(ask.contains("Input::Visit { instance, card, spot: trip.spot, side: trip.side, back }"));
    }

    /// A screen that mustn't be read.
    struct Unread;

    impl crate::visit::Sight for Unread {
        fn display_on(&self) -> bool {
            unreachable!()
        }
        fn primary(&self) -> Option<crate::workerw::Monitor> {
            unreachable!()
        }
        fn window(&self) -> Option<Bounds> {
            unreachable!()
        }
        fn window_dpi(&self) -> u32 {
            unreachable!()
        }
        fn fullscreen_over(&self, _: Bounds) -> bool {
            unreachable!()
        }
        fn card(&self, _: crate::workerw::Monitor) -> Result<(Bounds, String), &'static str> {
            unreachable!()
        }
        fn body(&self, _: Bounds) -> Option<Bounds> {
            unreachable!()
        }
        fn cover(&self, _: Bounds, _: Bounds, _: f64) -> Result<(), crate::visit::Cover> {
            unreachable!()
        }
    }

    /// A screen whose first read refuses, noting that it was read.
    struct DisplayOff(Cell<bool>);

    impl crate::visit::Sight for DisplayOff {
        fn display_on(&self) -> bool {
            self.0.set(true);
            false
        }
        fn primary(&self) -> Option<crate::workerw::Monitor> {
            unreachable!()
        }
        fn window(&self) -> Option<Bounds> {
            unreachable!()
        }
        fn window_dpi(&self) -> u32 {
            unreachable!()
        }
        fn fullscreen_over(&self, _: Bounds) -> bool {
            unreachable!()
        }
        fn card(&self, _: crate::workerw::Monitor) -> Result<(Bounds, String), &'static str> {
            unreachable!()
        }
        fn body(&self, _: Bounds) -> Option<Bounds> {
            unreachable!()
        }
        fn cover(&self, _: Bounds, _: Bounds, _: f64) -> Result<(), crate::visit::Cover> {
            unreachable!()
        }
    }

    /// The machine's refusals come first, before anything of the screen
    /// is read; then a window not home; then the plan.
    #[test]
    fn the_ask_asks_the_machine_first() {
        use crate::overlay_machine::{Mode, ARRANGING, NOT_OPEN, PARKED, STARTING, VISITING};
        let refused = |shared: &OverlayShared, instance: u32| ask_on(shared, instance, &Unread).unwrap_err().text;
        assert_eq!(refused(&with_window(Phase::Closed), 1), NOT_OPEN);
        assert_eq!(refused(&with_window(Phase::Starting { instance: 1 }), 1), STARTING);
        assert_eq!(refused(&with_window(Phase::Painted { instance: 1 }), 2), NOT_OPEN, "a page since closed");
        assert_eq!(refused(&visiting(Stage::AtCard, true), 1), VISITING);
        let parked = with_window(Phase::Painted { instance: 1 });
        parked.core().parked = true;
        assert_eq!(refused(&parked, 1), PARKED);
        let arranging = with_window(Phase::Painted { instance: 1 });
        arranging.core().mode = Mode::Arrange;
        assert_eq!(refused(&arranging, 1), ARRANGING);
        // Painted and Locked, but his window still at a card, or still
        // off screen with its unpark not yet run: not home.
        let away = with_window(Phase::Painted { instance: 1 });
        away.window_away.store(true, Ordering::SeqCst);
        assert_eq!(refused(&away, 1), NOT_HOME);
        let unparking = with_window(Phase::Painted { instance: 1 });
        unparking.window_parked.store(true, Ordering::SeqCst);
        assert_eq!(refused(&unparking, 1), NOT_HOME);
        // Otherwise the plan's answer, the screen read.
        let ready = with_window(Phase::Painted { instance: 1 });
        let off = DisplayOff(Cell::new(false));
        assert_eq!(ask_on(&ready, 1, &off).unwrap_err().text, crate::visit::DISPLAY_OFF);
        assert!(off.0.get());
    }

    /// Away at a card, the saver, a reopened window and the circle take his
    /// home; his gaze, the cover watch and the prompt take where he is.
    #[test]
    fn each_reader_takes_home_or_where_he_is() {
        for (name, src, home) in [
            ("avatar_state.rs", include_str!("avatar_state.rs"), true),
            ("lib.rs", include_str!("lib.rs"), true),
            ("wallpaper.rs", include_str!("wallpaper.rs"), true),
            ("cursor.rs", include_str!("cursor.rs"), false),
            ("cover.rs", include_str!("cover.rs"), false),
            ("prompt.rs", include_str!("prompt.rs"), false),
        ] {
            let code = &src[..src.find("#[cfg(test)]").unwrap_or(src.len())];
            assert_eq!(code.matches("overlay_windows::standing(").count(), usize::from(home), "{name}");
            assert_eq!(code.matches("overlay_windows::live(").count(), usize::from(!home), "{name}");
        }
        let src = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        assert!(body(&src, "standing").contains("spot(app, false)"));
        assert!(body(&src, "live").contains("spot(app, true).map"));
    }

    /// Destroying takes the mark off first; closing goes through the window's
    /// own close.
    #[test]
    fn destroy_unmarks_first_and_close_closes() {
        let shared = with_window(Phase::Starting { instance: 1 });
        let fake = Fake::default();
        window_effect(&shared, Effect::DestroyWindow, &fake);
        assert_eq!(fake.calls(), ["unmark 7", "destroy"]);

        let fake = Fake::default();
        window_effect(&shared, Effect::CloseWindow, &fake);
        assert_eq!(fake.calls(), ["close"]);
    }

    /// A new window starts with clean cells; a going one loses its mark; a
    /// destroyed one leaves nothing behind but where he stood.
    #[test]
    fn the_cells_follow_the_window() {
        let shared = OverlayShared::new();
        shared.return_to.store(GAME, Ordering::SeqCst);
        *shared.home() = Some(home_at(1, 2));
        adopt(&shared, OURS);
        assert_eq!(shared.hwnd.load(Ordering::SeqCst), OURS);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), 0);

        let fake = Fake::default();
        going(&shared, &fake);
        assert_eq!(fake.calls(), ["unmark 7"]);

        shared.return_to.store(GAME, Ordering::SeqCst);
        forget(&shared);
        assert_eq!(shared.hwnd.load(Ordering::SeqCst), 0);
        assert_eq!(shared.return_to.load(Ordering::SeqCst), 0);
        assert!(shared.home().is_some());
    }

    /// `open` waits for a closing window to finish, but not forever.
    #[test]
    fn open_waits_for_closed_but_not_forever() {
        let poll = Duration::from_millis(5);
        let shared = OverlayShared::new();
        assert!(wait_closed(&shared, Duration::ZERO, poll));

        shared.core().phase = Phase::Closing { instance: 1 };
        assert!(!wait_closed(&shared, Duration::from_millis(30), poll));

        let shared = std::sync::Arc::new(shared);
        let s = std::sync::Arc::clone(&shared);
        let closer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            s.core().phase = Phase::Closed;
        });
        assert!(wait_closed(&shared, Duration::from_secs(5), poll));
        closer.join().unwrap();
    }

    /// The page reads its instance from the query, and the debug switch sets
    /// the global the page checks.
    #[test]
    fn the_page_url_and_the_debug_switch() {
        assert_eq!(avatar_url(3), "avatar.html?instance=3");
        assert_eq!(no_ready_script(false), None);
        assert_eq!(
            no_ready_script(true).as_deref(),
            Some("window.__FRITZ_AVATAR_NO_READY__ = true;")
        );
    }

    /// The mouse hook's mirror holds each part of a status apart.
    #[test]
    fn the_mirror_round_trips() {
        let closed = crate::overlay_machine::OverlayCore::new().status();
        assert_eq!(
            super::unpack_mirror(super::pack_mirror(&closed), 0),
            super::Mirror { open: false, painted: false, arranging: false, parked: false, away: false, instance: 0, hwnd: 0 }
        );
        let visit = |stage| VisitStatus { gen: 3, card: "desk", side: Side::Left, stage, moved: false };
        for (open, painted, arranging, parked, stage, instance) in [
            (true, true, false, false, None, u32::MAX),
            (true, false, true, false, Some(Stage::Granted), 1),
            (false, false, false, true, Some(Stage::Leaving), 7),
            (true, true, true, true, Some(Stage::AtCard), 0x8000_0001),
            (true, true, false, false, Some(Stage::Returning), 2),
        ] {
            let mut s = closed.clone();
            s.open = open;
            s.phase = if painted { crate::overlay_machine::PhaseName::Painted } else { crate::overlay_machine::PhaseName::Shown };
            s.mode = if arranging { crate::overlay_machine::Mode::Arrange } else { crate::overlay_machine::Mode::Locked };
            s.parked = parked;
            s.visit = stage.map(visit);
            s.instance = instance;
            // Away once he has vanished, until home again.
            let away = stage.is_some_and(|s| s != Stage::Granted);
            let m = super::unpack_mirror(super::pack_mirror(&s), 42);
            assert_eq!(m, super::Mirror { open, painted, arranging, parked, away, instance, hwnd: 42 }, "{s:?}");
        }
    }

    /// Every step stores the mirror under `core`, and pokes the hook once
    /// `core` is let go, whichever thread it ran on.
    #[test]
    fn the_mirror_follows_every_step() {
        let src = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        let at = src.find("fn step_effects(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let stepped = body.find("core.step(input)?").unwrap();
        let stored = body.find("MIRROR.store(pack_mirror(&status)").unwrap();
        let first_drop = body.find("drop(core)").unwrap();
        let last_drop = body.rfind("drop(core)").unwrap();
        let poked = body.find("crate::hook::poke();").unwrap();
        assert!(stepped < stored && stored < first_drop, "stored under core, after the step");
        assert!(last_drop < poked, "poked once core is let go");
        // The HWND beside it, wherever the shell's own is stored.
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert_eq!(code.matches("shared.hwnd.store(").count(), 3);
        assert_eq!(code.matches("HWND_NOW.store(").count(), 3);
    }
}
