//! The study scene behind the icons (plan 14, PR 12): a wallpaper window on
//! each monitor, up to four, drawn in the desktop's wallpaper layer below
//! the icons, while `wallpaper.on` is (it is by default; Settings ›
//! Appearance turns it off and gives the owner's own wallpaper back).
//!
//! Plumbing from LorraineAtelier's `lib.rs` (the owner's own app) at
//! d62b7ec: its slots, `ensure_attached`, `reparent_controller` and the
//! 600 ms watchdog. Each slot's page lives in a hidden webview window of its
//! own, and its WebView2 controller is moved into a host window in the
//! layer (`host.rs`, `workerw.rs`). The watch puts right whatever goes
//! wrong, from what it sees rather than from flags: a host that died (an
//! Explorer restart) means its controller is dead too, so the window is
//! built anew; so does a monitor that moved, changed size or scale, a
//! homing that failed, a window someone else closed, and a resume from
//! sleep (Lorraine's lesson: a suspended controller can come back blank
//! under a live host). An unplugged monitor's slot is taken down.
//!
//! Changed on the way. The decision is one pure function ([`plan`]) of what
//! the watch sees. The watch is its own thread, and only window work runs on
//! the main thread: a webview window is asked for from the watch's thread
//! (`build` only posts its making to the event loop) and then its handle,
//! which waits until it is made or has failed; and asking Progman can wait a
//! second on a hung Explorer. Hosts are made, placed and destroyed on the
//! main thread (a window is its maker's), and a slot is left alone while its
//! homing is out there. A slot whose homing isn't heard from in about six
//! seconds is built anew. A host is where its monitor is, or it is put back
//! there: Lorraine placed one only when she made it, but the layer moves
//! when the desktop's top-left does (a monitor plugged in left of the
//! primary), and wry moves a controller's parent to the corner whenever its
//! own hidden window is resized. Windows are built only for the monitors
//! there are, when they are wanted, and labelled `wallpaper-<slot>-<n>`
//! (capabilities/wallpaper.json grants `wallpaper-*`), not declared in
//! tauri.conf.json: a declared window would be made at every start, wanted
//! or not. Lorraine's fullscreen pause, off by default there because hiding
//! the controller flashes, is a page pause here: a monitor covered by
//! another app's fullscreen window or, for 1.2 s and more, by a window over
//! all of its work area (a maximised one), or every monitor while the
//! session is locked, is told so (`wallpaper:covered`) and its page stops
//! drawing; nothing is hidden, so nothing flashes. The slots take the first four
//! monitors in Windows' order, as Lorraine's did, but for the primary,
//! which always has one ([`slotted`]): the widgets are drawn on it alone.
//! No gift, buddy, casting or hit-rect code.
//!
//! Fritz's place (the study circle's core, plan 14 PR 12's second commit):
//! each look, where he stands, as his window's middle at the height of his
//! body (below the bubble's room), goes to the page of the monitor it is on
//! (`wallpaper:fritz`, physical pixels from that monitor's corner, with his
//! height and whether he is shown), and `null` to every other; the newest
//! is kept for a page that starts later (`wallpaper_fritz`). A move or a
//! resize of his window pokes the watch, so the circle follows Arrange;
//! looks come no oftener than every 33 ms however fast the pokes do, and
//! what counts looks counts only the 600 ms ticks.
//!
//! His hop to a card (plan 18, M7): the hop finds the card through the
//! primary monitor's page ([`primary_scene`]), and as he sets off a ring
//! flares on that page where he will appear (`wallpaper:portal`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use tauri::webview::Color;
use tauri::{AppHandle, Emitter, Manager, WebviewUrl, WebviewWindowBuilder};
use windows::Win32::Foundation::RECT;

use crate::settings::Theme;
use crate::windows_ext::{apps_are_light, hwnd, Bounds};
use crate::workerw::{self, Found};

/// Every wallpaper window's label starts so (capabilities/wallpaper.json).
pub const LABEL_PREFIX: &str = "wallpaper-";
/// To one wallpaper window: `true` while its monitor is covered (another
/// app's fullscreen window, or the lock screen), `false` when it isn't.
pub const COVERED_EVENT: &str = "wallpaper:covered";
/// To one wallpaper window: where Fritz is on its monitor ([`Fritz`]), or
/// `null` when he isn't on it.
pub const FRITZ_EVENT: &str = "wallpaper:fritz";
/// To the primary monitor's wallpaper window: a ring flares where Fritz
/// will appear beside a card ([`Portal`]).
pub const PORTAL_EVENT: &str = "wallpaper:portal";
/// A card is rung (study.rs), by the tour (plan 20, T4) or for what he put
/// on it (plan 22, R28): the same ring, round the card.
/// Payload: [`Portal`], as [`spotlight_on`] has it.
pub const SPOTLIGHT_EVENT: &str = "wallpaper:spotlight";
/// The ring's radius as it begins, as a share of its size (portal.ts's
/// `OPEN[0]`).
const RING_OPENS: f64 = 0.22;
/// Its innermost line, a share of its radius (portal.ts's `drawPortal`:
/// the fainter ring inside it).
const RING_INNER: f64 = 0.86;
/// Between the card's corners and the ring at its smallest, at 100%.
const SPOT_GAP: f64 = 8.0;
/// To one wallpaper window: its monitor ([`Screen`]): whether it is the
/// primary (the widgets are drawn there, PR 13) and its work area.
pub const SCREEN_EVENT: &str = "wallpaper:screen";
/// The top of his window kept for his bubble (src/avatar/framing.ts).
pub const HEADROOM: f64 = 0.28;
const PAGE: &str = "wallpaper.html";
const TITLE: &str = "Mister Fritz study scene";
/// Monitors drawn on, at most: Lorraine's four.
pub const MAX_SLOTS: usize = 4;
/// The watch's pace: Lorraine's 600 ms. What counts looks (a homing
/// unheard, a failed build's wait, the layer's fallback) counts only these
/// ticks, never the looks pokes add.
const TICK: Duration = Duration::from_millis(600);
/// The least time between two looks: a drag in Arrange pokes at the
/// mouse's rate, and the circle needs a look no oftener than the scene's
/// fastest frames.
const MIN_GAP: Duration = Duration::from_millis(33);
/// Looks a homing may go unheard before the slot is built anew.
const UNHEARD: u32 = 10;
/// Looks a slot whose window couldn't be built waits before trying again,
/// doubled with each failure in a row, to at most [`MAX_COOLDOWN`]: each
/// failed window stays named in Tauri's own list for the app's life
/// (nothing can take out a window the event loop never made).
const COOLDOWN: u32 = 10;
/// About ten minutes.
const MAX_COOLDOWN: u32 = 1000;

/// How long to wait after `failures` failed builds in a row. Pure.
pub fn cooldown_after(failures: u32) -> u32 {
    COOLDOWN.saturating_mul(1u32 << failures.saturating_sub(1).min(16)).min(MAX_COOLDOWN)
}

/// A monitor as a slot is built for it: a change to either is a rebuild.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub bounds: Bounds,
    pub dpi: u32,
}

/// What became of a slot's host, as the watch sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostSeen {
    /// None was made, or it was taken down.
    None,
    /// It is there, a child of `parent`, covering `at` on the screen.
    Alive { parent: isize, at: Option<Bounds> },
    /// One was made and is gone: Explorer restarted.
    Dead,
}

/// A slot as [`plan`] reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    pub window: bool,
    /// The slot has a window label, but no such window any more: someone
    /// else closed it.
    pub gone: bool,
    pub built_for: Option<Geometry>,
    pub host: HostSeen,
    pub homed: bool,
    pub failed: bool,
    pub busy: bool,
}

/// Why a slot is built anew, for the log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    HostDied,
    WindowGone,
    HomingFailed,
    MonitorChanged,
    Resumed,
    LayerChanged,
}

/// What the watch does to a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Nothing,
    /// Not wanted (off, or its monitor is gone): close its window, destroy
    /// its host.
    TearDown,
    /// Wanted with no window yet: build one.
    Build,
    /// Its window can't be trusted any more: tear it down and build anew.
    Rebuild(Why),
    /// Its window is ready: make it a host, if it has none, and move the
    /// controller in.
    Home,
    /// Homed, but its host isn't over its monitor any more: put it back.
    Place,
    /// Wanted, built, and nowhere to go yet (Explorer isn't up).
    Wait,
}

/// The one decision. `want` is the slot's monitor while the scene is on
/// (`None`: off, or no such monitor); `layer` is the wallpaper layer now,
/// if there is one; `forced` is a resume. A slot whose homing is out there
/// is left alone. Pure.
pub fn plan(v: View, want: Option<Geometry>, layer: Option<isize>, forced: bool) -> Step {
    if v.busy {
        return Step::Nothing;
    }
    let Some(g) = want else {
        let anything = v.window || v.host != HostSeen::None;
        return if anything { Step::TearDown } else { Step::Nothing };
    };
    if !v.window {
        return Step::Build;
    }
    if v.gone {
        return Step::Rebuild(Why::WindowGone);
    }
    if v.host == HostSeen::Dead {
        return Step::Rebuild(Why::HostDied);
    }
    if v.failed {
        return Step::Rebuild(Why::HomingFailed);
    }
    if v.built_for != Some(g) {
        return Step::Rebuild(Why::MonitorChanged);
    }
    if forced && v.homed {
        return Step::Rebuild(Why::Resumed);
    }
    if let (HostSeen::Alive { parent, .. }, Some(layer)) = (v.host, layer) {
        if parent != layer {
            return Step::Rebuild(Why::LayerChanged);
        }
    }
    if let (true, HostSeen::Alive { at, .. }) = (v.homed, v.host) {
        return if at == Some(g.bounds) || layer.is_none() { Step::Nothing } else { Step::Place };
    }
    if layer.is_some() {
        Step::Home
    } else {
        Step::Wait
    }
}

/// Fritz on one monitor: his core (the middle of his window at the height
/// of his body's middle) in physical pixels from the monitor's corner, his
/// window's height, and whether he is shown (not hidden, by the owner or a
/// fullscreen app, and his window open).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Fritz {
    pub x: i32,
    pub y: i32,
    pub size: i32,
    pub shown: bool,
}

/// Where the ring flares: his core at the card and his window's height,
/// as [`Fritz`] has them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct Portal {
    pub x: i32,
    pub y: i32,
    pub size: i32,
}

/// A monitor as its page needs it: whether it is the primary, its work area
/// (the monitor less the taskbar) in physical pixels from the monitor's
/// corner, and how much of that, from its left, the desktop's icons take
/// (`desktop_icons`; none but on the primary, where the cards are).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Screen {
    pub primary: bool,
    pub work: Area,
    pub icons: i32,
}

/// A rectangle from a monitor's corner, in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Area {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// The page's view of monitor `m`, `icons` wide the desktop's icons if it is
/// the primary. Pure.
pub fn screen_of(m: &workerw::Monitor, icons: i32) -> Screen {
    Screen {
        primary: m.primary,
        work: Area {
            x: m.work.left - m.bounds.left,
            y: m.work.top - m.bounds.top,
            width: m.work.width(),
            height: m.work.height(),
        },
        icons: if m.primary { icons } else { 0 },
    }
}

/// His core on the screen, for his window at `at`: its middle, at the
/// height of the middle of what is below the bubble's room. Pure.
pub fn core_of(at: Bounds) -> (i32, i32) {
    let h = f64::from(at.height());
    #[allow(clippy::cast_possible_truncation)]
    let down = (h * (HEADROOM + (1.0 - HEADROOM) / 2.0)).round() as i32;
    (at.left + at.width() / 2, at.top + down)
}

/// Fritz on `monitor`, for his window at `at` (none when there is no
/// window): there only if his core is. Pure.
pub fn fritz_on(monitor: Bounds, at: Option<Bounds>, shown: bool) -> Option<Fritz> {
    let at = at?;
    let (x, y) = core_of(at);
    let inside = x >= monitor.left && x < monitor.right && y >= monitor.top && y < monitor.bottom;
    inside.then_some(Fritz { x: x - monitor.left, y: y - monitor.top, size: at.height(), shown })
}

/// The ring for his window at `at`, beside a card on `monitor`. Pure.
pub fn portal_on(monitor: Bounds, at: Bounds) -> Portal {
    let (x, y) = core_of(at);
    Portal { x: x - monitor.left, y: y - monitor.top, size: at.height() }
}

/// The ring round `card` on `monitor`, `scale` its pixels to a 100% one:
/// at its middle, and sized so all of the ring, its innermost line too,
/// clears its corners by [`SPOT_GAP`] at its smallest. Pure.
pub fn spotlight_on(monitor: Bounds, card: Bounds, scale: f64) -> Portal {
    let (w, h) = (f64::from(card.width()), f64::from(card.height()));
    let half = w.hypot(h) / 2.0;
    let size = ((half + SPOT_GAP * scale) / (RING_OPENS * RING_INNER)).ceil() as i32;
    Portal { x: (card.left + card.right) / 2 - monitor.left, y: (card.top + card.bottom) / 2 - monitor.top, size }
}

/// What the watch keeps of a slot.
#[derive(Debug, Clone)]
struct Slot {
    /// Counts builds, so a report from an older window is ignored.
    gen: u64,
    label: Option<String>,
    built_for: Option<Geometry>,
    host: isize,
    homed: bool,
    failed: bool,
    /// Looks since its homing went out; 0 when none is.
    busy: u32,
    /// Looks left before a failed build is tried again.
    cooldown: u32,
    /// Builds that failed in a row.
    failures: u32,
    /// What its page was last told.
    covered: bool,
    /// Ticks in a row that found its monitor behind a window ([`behind`]).
    behind: u32,
    /// Where its page was last told Fritz is.
    fritz: Option<Fritz>,
    /// What its page was last told of its monitor.
    screen: Option<Screen>,
    /// The layer is known to be missing, and that was said in the log.
    waiting_said: bool,
}

impl Slot {
    const EMPTY: Self = Self {
        gen: 0,
        label: None,
        built_for: None,
        host: 0,
        homed: false,
        failed: false,
        busy: 0,
        cooldown: 0,
        failures: 0,
        covered: false,
        behind: 0,
        fritz: None,
        screen: None,
        waiting_said: false,
    };

    /// Taken down: nothing of it is left but how its builds have gone, and
    /// its count moves on, so a homing still on its way for what was taken
    /// down is ignored.
    fn clear(&mut self) {
        *self = Self { gen: self.gen.wrapping_add(1), failures: self.failures, ..Self::EMPTY };
    }
}

static SLOTS: Mutex<[Slot; MAX_SLOTS]> = Mutex::new([const { Slot::EMPTY }; MAX_SLOTS]);
/// A resume asked for every homed slot to be built anew.
static FORCE: AtomicBool = AtomicBool::new(false);
/// Quit has begun: the watch does nothing more.
static STOPPING: AtomicBool = AtomicBool::new(false);
static POKE: OnceLock<Sender<()>> = OnceLock::new();
/// A poke is on its way: more are one look, not many (a drag in Arrange
/// moves his window many times a second).
static POKED: AtomicBool = AtomicBool::new(false);

fn slots() -> MutexGuard<'static, [Slot; MAX_SLOTS]> {
    SLOTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A slot's window label for build `gen`. Pure.
pub fn label(slot: usize, gen: u64) -> String {
    format!("{LABEL_PREFIX}{slot}-{gen}")
}

/// Whether `label` is a wallpaper window's. Pure.
pub fn is_wallpaper(label: &str) -> bool {
    label.strip_prefix(LABEL_PREFIX).is_some_and(|rest| {
        let mut parts = rest.split('-');
        let slot = parts.next().and_then(|p| p.parse::<usize>().ok());
        let gen = parts.next().and_then(|p| p.parse::<u64>().ok());
        slot.is_some_and(|s| s < MAX_SLOTS) && gen.is_some() && parts.next().is_none()
    })
}

/// The mood's `--bg` (src/divora/tokens.css), which the scene is drawn on
/// and its hosts and webviews show before the page paints: its dark one for
/// the study, a dim room on either theme, and for the orrery, a night sky
/// (study/room.ts `DARKS`).
/// `windows_light`: whether Windows has its apps light, asked only for a
/// theme left to it. Pure.
pub fn backdrop(theme: &Theme, scene: &str, windows_light: impl FnOnce() -> bool) -> (u8, u8, u8) {
    let worn = match theme.theme.as_str() {
        _ if scene != "quiet" => "dark",
        "system" if windows_light() => "light",
        "system" => "dark",
        chosen => chosen,
    };
    match (worn, theme.mood.as_str()) {
        ("light", "ink") => (0xef, 0xe9, 0xdf),
        ("light", "midnight") => (0xe1, 0xe4, 0xee),
        ("light", _) => (0xe6, 0xe2, 0xf1),
        (_, "ink") => (0x08, 0x07, 0x0b),
        (_, "midnight") => (0x04, 0x04, 0x06),
        _ => (0x07, 0x06, 0x0d),
    }
}

/// A monitor's size in the logical pixels a window is built with. Pure.
pub fn logical_size(g: Geometry) -> (f64, f64) {
    let scale = f64::from(g.dpi.max(48)) / 96.0;
    (
        (f64::from(g.bounds.width().max(1)) / scale).max(1.0),
        (f64::from(g.bounds.height().max(1)) / scale).max(1.0),
    )
}

/// What the watch sees of slot `s`; `gone`, whether its window was closed
/// by someone else (asked of the app outside the slots' lock).
fn view_of(s: &Slot, gone: bool) -> View {
    let host = if s.host == 0 {
        HostSeen::None
    } else if workerw::is_window(s.host) {
        HostSeen::Alive { parent: crate::host::parent_of(s.host), at: crate::windows_ext::window_bounds(s.host) }
    } else {
        HostSeen::Dead
    };
    View {
        window: s.label.is_some(),
        gone,
        built_for: s.built_for,
        host,
        homed: s.homed,
        failed: s.failed,
        busy: s.busy > 0,
    }
}

/// Start the watch: a look at once, then every 600 ms, or sooner when
/// poked (a setting changed, a resume).
pub fn start(app: AppHandle) {
    let (tx, rx) = mpsc::channel::<()>();
    if POKE.set(tx).is_err() {
        tracing::warn!("the study scene's watch is already running");
        return;
    }
    let spawned = thread::Builder::new()
        .name("fritz-wallpaper-watch".into())
        .spawn(move || {
            let mut last_tick: Option<Instant> = None;
            let mut last_look: Option<Instant> = None;
            loop {
                if STOPPING.load(Ordering::SeqCst) {
                    break;
                }
                if let Some(wait) = last_look.and_then(|at| MIN_GAP.checked_sub(at.elapsed())) {
                    thread::sleep(wait);
                }
                POKED.store(false, Ordering::SeqCst);
                let ticked = last_tick.is_none_or(|at| at.elapsed() >= TICK);
                let now = Instant::now();
                if ticked {
                    last_tick = Some(now);
                }
                last_look = Some(now);
                crate::logs::guard("wallpaper watch", || look(&app, ticked));
                match rx.recv_timeout(until_tick(last_tick.map_or(TICK, |at| at.elapsed()))) {
                    Ok(()) | Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't start the study scene's watch; no wallpaper this run");
    }
}

/// How long to wait for the next tick, `since` the last: the rest of its
/// 600 ms, however often the watch was poked meanwhile, or a poke just
/// before a tick would put it off by another. Pure.
fn until_tick(since: Duration) -> Duration {
    TICK.saturating_sub(since)
}

/// Look again now, not at the next tick; once for any number of pokes
/// before the look begins.
pub fn poke() {
    if !first_poke(&POKED) {
        return;
    }
    if let Some(tx) = POKE.get() {
        let _ = tx.send(());
    }
}

/// Whether a poke is the first since the last look began (`poked` is
/// cleared as each begins).
fn first_poke(poked: &AtomicBool) -> bool {
    !poked.swap(true, Ordering::SeqCst)
}

/// Whether Fritz is shown, for the circle: his window open and not parked
/// (by the owner's Hide or a fullscreen app), and not visiting a card (the
/// circle fades at home, where his spot stays, and comes back there). Pure.
pub fn shown(open: bool, parked: bool, visiting: bool) -> bool {
    open && !parked && !visiting
}

/// From the power watch: the PC woke, so every homed slot is built anew.
pub fn resumed() {
    FORCE.store(true, Ordering::SeqCst);
    poke();
}

/// One look: every slot planned and stepped; `ticked`, whether it is one
/// of the 600 ms ticks (what counts looks counts only those).
fn look(app: &AppHandle, ticked: bool) {
    let (on, scene, theme) = crate::settings::peek(|s| (s.wallpaper.on, s.wallpaper.scene.clone(), s.theme.clone()));
    let backdrop = backdrop(&theme, &scene, apps_are_light);
    crate::host::set_backdrop(backdrop);
    let monitors = if on { slotted(workerw::monitors()) } else { Vec::new() };
    // Progman is asked only while the scene is wanted.
    let layer = if on { workerw::layer(ticked) } else { None };
    let icons = monitors.iter().find(|m| m.primary).map_or(0, crate::desktop_icons::on);
    let forced = FORCE.swap(false, Ordering::SeqCst);
    let locked = crate::cover::locked() == Some(true);
    let status = crate::overlay_windows::status(app);
    let here = status.open && !status.parked;
    let shown = shown(status.open, status.parked, status.visit.is_some());
    let standing = crate::overlay_windows::standing(app).map(|s| s.rect).map(|r| Bounds {
        left: r.x,
        top: r.y,
        right: r.x.saturating_add(i32::try_from(r.width).unwrap_or(0)),
        bottom: r.y.saturating_add(i32::try_from(r.height).unwrap_or(0)),
    });
    // For Settings › Layout's copy, whether the scene is on or not; at the
    // ticks only, as he is dragged far oftener.
    if ticked {
        crate::widget_layout::he_stands(standing.filter(|_| here), |view| {
            let _ = app.emit_to(crate::CONTROL_LABEL, crate::widget_layout::SIZES_EVENT, view);
        });
    }
    for i in 0..MAX_SLOTS {
        let want = monitors.get(i).map(|m| Geometry { bounds: m.bounds, dpi: m.dpi });
        // Twice at most: a window built now is homed now, not a tick later.
        for _ in 0..2 {
            if STOPPING.load(Ordering::SeqCst) {
                return;
            }
            // Only this thread sets a slot's label, so it holds until the
            // lock is taken again below.
            let label = slots()[i].label.clone();
            let gone = label.as_deref().is_some_and(|l| app.get_webview_window(l).is_none());
            let step = {
                let mut all = slots();
                let s = &mut all[i];
                if s.busy > 0 && ticked {
                    s.busy += 1;
                    if s.busy > UNHEARD {
                        tracing::warn!(slot = i, "the study scene's homing went unheard");
                        s.busy = 0;
                        s.failed = true;
                    }
                }
                if s.cooldown > 0 {
                    if ticked {
                        s.cooldown -= 1;
                    }
                    Step::Nothing
                } else {
                    plan(view_of(s, gone), want, layer.map(Found::window), forced)
                }
            };
            let again = act(app, i, step, want, layer, backdrop);
            if !again {
                break;
            }
        }
        tell_covered(app, i, monitors.get(i), locked, ticked);
        tell_fritz(app, i, want.and_then(|g| fritz_on(g.bounds, standing, shown)));
        tell_screen(app, i, monitors.get(i).map(|m| screen_of(m, icons)));
    }
}

/// The monitors the slots are built for: Windows' order, which doesn't
/// promise the primary first, but with the primary among the first
/// MAX_SLOTS, since the widgets are drawn on it alone. Past them, it takes
/// the last slot's place. Pure.
fn slotted(mut monitors: Vec<workerw::Monitor>) -> Vec<workerw::Monitor> {
    if let Some(at) = monitors.iter().position(|m| m.primary) {
        if at >= MAX_SLOTS {
            let primary = monitors.remove(at);
            monitors.insert(MAX_SLOTS - 1, primary);
        }
    }
    monitors
}

/// Take `step` for slot `i`; whether to plan the slot again at once.
fn act(app: &AppHandle, i: usize, step: Step, want: Option<Geometry>, layer: Option<Found>, backdrop: (u8, u8, u8)) -> bool {
    match step {
        Step::Nothing => false,
        Step::Wait => {
            let mut all = slots();
            if !all[i].waiting_said {
                all[i].waiting_said = true;
                tracing::info!(slot = i, "the study scene waits for the desktop's wallpaper layer");
            }
            false
        }
        Step::TearDown => {
            tear_down(app, i);
            tracing::info!(slot = i, "the study scene is taken down");
            false
        }
        Step::Build => want.is_some_and(|g| build(app, i, g, backdrop)),
        Step::Rebuild(why) => {
            tracing::info!(slot = i, ?why, "the study scene is built anew");
            tear_down(app, i);
            want.is_some_and(|g| build(app, i, g, backdrop))
        }
        Step::Home => {
            if let (Some(g), Some(layer)) = (want, layer) {
                home(app, i, g, layer);
            }
            false
        }
        Step::Place => {
            if let (Some(g), Some(layer)) = (want, layer) {
                place(app, i, g, layer);
            }
            false
        }
    }
}

/// Close the slot's window and destroy its host. Both are done on the main
/// thread, the host's first as it happens (the window's own destruction
/// waits behind it in the event loop): the controller survives losing its
/// host, as it does an Explorer restart, until its window goes.
fn tear_down(app: &AppHandle, i: usize) {
    let (label, host) = {
        let mut all = slots();
        let s = &mut all[i];
        let taken = (s.label.take(), s.host);
        s.clear();
        taken
    };
    if let Some(w) = label.as_deref().and_then(|l| app.get_webview_window(l)) {
        let _ = w.destroy();
    }
    if host != 0 {
        let _ = app.run_on_main_thread(move || crate::host::destroy(host));
    }
}

/// Build the slot's window for `g`, hidden; whether it was built.
fn build(app: &AppHandle, i: usize, g: Geometry, (r, gr, b): (u8, u8, u8)) -> bool {
    let gen = {
        let mut all = slots();
        all[i].gen += 1;
        all[i].gen
    };
    let name = label(i, gen);
    let (w, h) = logical_size(g);
    let built = WebviewWindowBuilder::new(app, &name, WebviewUrl::App(PAGE.into()))
        .title(TITLE)
        .inner_size(w, h)
        .decorations(false)
        .shadow(false)
        .resizable(false)
        .maximizable(false)
        .minimizable(false)
        .skip_taskbar(true)
        // Never shown, never focused: only its controller is seen, in the
        // host.
        .visible(false)
        .focused(false)
        .focusable(false)
        .background_color(Color(r, gr, b, 255))
        .additional_browser_args(crate::overlay_windows::BROWSER_ARGS)
        .build()
        // Built from here, the window is only asked for: its handle waits
        // until the event loop has made it, and fails if it couldn't.
        .and_then(|w| w.hwnd().map(|_| w));
    let error = built.as_ref().err().map(ToString::to_string);
    let kept = {
        let mut all = slots();
        note_build(&mut all[i], gen, &name, g, error.is_none())
    };
    match (kept, built) {
        (Built::Kept, _) => true,
        (Built::Unwanted, Ok(w)) => {
            let _ = w.destroy();
            false
        }
        (_, _) => {
            tracing::warn!(slot = i, error = error.as_deref().unwrap_or("?"), "couldn't build the study scene's window");
            // Asked to go, in case the event loop made it after all; if it
            // never did, its name stays in Tauri's list (see COOLDOWN).
            if let Some(w) = app.get_webview_window(&name) {
                let _ = w.destroy();
            }
            false
        }
    }
}

/// What became of a build, for the slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Built {
    /// Made, and the slot's window now.
    Kept,
    /// Made, but the slot was taken down meanwhile: destroy it.
    Unwanted,
    /// Not made: the slot waits, longer each time in a row.
    Failed,
}

/// Note build `gen` of the window `name` for `g` in slot `s`, made or not
/// (`made`). Pure but for the slot.
fn note_build(s: &mut Slot, gen: u64, name: &str, g: Geometry, made: bool) -> Built {
    if !made {
        s.failures = s.failures.saturating_add(1);
        s.cooldown = cooldown_after(s.failures);
        return Built::Failed;
    }
    if s.gen != gen {
        return Built::Unwanted;
    }
    s.label = Some(name.to_owned());
    s.built_for = Some(g);
    s.failures = 0;
    Built::Kept
}

/// Move the slot's controller into a host in `layer` (made first if it has
/// none), on the main thread. The slot is busy until that is heard.
fn home(app: &AppHandle, i: usize, g: Geometry, layer: Found) {
    let Some(origin) = workerw::client_origin(layer.window()) else {
        return;
    };
    let (label, gen, host) = {
        let mut all = slots();
        let s = &mut all[i];
        let Some(label) = s.label.clone() else {
            return;
        };
        s.busy = 1;
        s.waiting_said = false;
        (label, s.gen, s.host)
    };
    if matches!(layer, Found::Progman(_)) {
        tracing::info!(slot = i, "no WorkerW: the study scene goes in Progman itself");
    }
    let handle = app.clone();
    let posted = app.run_on_main_thread(move || {
        let done = crate::logs::guard("wallpaper homing", || home_on_main(&handle, i, gen, &label, host, layer, g, origin));
        if done.is_none() {
            heard(i, gen, false);
        }
    });
    if posted.is_err() {
        heard(i, gen, false);
    }
}

/// Main thread.
#[allow(clippy::too_many_arguments)]
fn home_on_main(app: &AppHandle, i: usize, gen: u64, label: &str, host: isize, layer: Found, g: Geometry, origin: (i32, i32)) {
    // Posted before he was asked to quit: the owner's wallpaper is back.
    if STOPPING.load(Ordering::SeqCst) {
        heard(i, gen, false);
        return;
    }
    // The window first: no host is made over the owner's wallpaper for a
    // window that isn't there.
    let Some(window) = app.get_webview_window(label) else {
        heard(i, gen, false);
        return;
    };
    let host = if workerw::is_window(host) {
        // Kept, and put back where its monitor is.
        crate::host::place(host, g.bounds, origin);
        host
    } else {
        let Some(made) = crate::host::create(layer.window(), g.bounds, origin) else {
            tracing::warn!(slot = i, "couldn't make the study scene's host");
            heard(i, gen, false);
            return;
        };
        let (cw, ch) = crate::host::client_size(made);
        if (cw, ch) != (g.bounds.width(), g.bounds.height()) {
            tracing::warn!(slot = i, cw, ch, "the study scene's host isn't its monitor's size");
        }
        let mut all = slots();
        if all[i].gen != gen {
            drop(all);
            crate::host::destroy(made);
            return;
        }
        all[i].host = made;
        made
    };
    let (width, height) = (g.bounds.width(), g.bounds.height());
    let asked = window.with_webview(move |pw| {
        let controller = pw.controller();
        // SAFETY: the webview's own controller, on the main thread, moved
        // into a live window of this thread's; a host gone since only makes
        // the call fail.
        let moved = unsafe { controller.SetParentWindow(hwnd(host)) }.is_ok();
        if moved {
            // SAFETY: as above.
            unsafe {
                let _ = controller.SetBounds(RECT { left: 0, top: 0, right: width, bottom: height });
                let _ = controller.SetIsVisible(true);
            }
        }
        heard(i, gen, moved);
    });
    if asked.is_err() {
        heard(i, gen, false);
    }
}

/// Put slot `i`'s host back over its monitor, and its controller's bounds
/// with it (wry sets them to its hidden window's size), on the main thread.
fn place(app: &AppHandle, i: usize, g: Geometry, layer: Found) {
    let Some(origin) = workerw::client_origin(layer.window()) else {
        return;
    };
    let (label, host) = {
        let all = slots();
        match &all[i].label {
            Some(l) if all[i].host != 0 => (l.clone(), all[i].host),
            _ => return,
        }
    };
    tracing::info!(slot = i, "the study scene's host is put back over its monitor");
    let handle = app.clone();
    let _ = app.run_on_main_thread(move || {
        crate::logs::guard("wallpaper placing", || {
            crate::host::place(host, g.bounds, origin);
            if let Some(window) = handle.get_webview_window(&label) {
                let (width, height) = (g.bounds.width(), g.bounds.height());
                let _ = window.with_webview(move |pw| {
                    // SAFETY: the webview's own controller, on the main thread.
                    let _ = unsafe { pw.controller().SetBounds(RECT { left: 0, top: 0, right: width, bottom: height }) };
                });
            }
        });
    });
}

/// A homing's outcome, for build `gen` of slot `i`.
fn heard(i: usize, gen: u64, moved: bool) {
    let mut all = slots();
    let s = &mut all[i];
    if s.gen != gen {
        return;
    }
    s.busy = 0;
    if moved {
        s.homed = true;
        tracing::info!(slot = i, "the study scene is behind the icons");
    } else {
        s.failed = true;
        tracing::warn!(slot = i, "couldn't move the study scene behind the icons");
    }
}

/// Whether a monitor is covered: every one while the session is locked,
/// else when another app's fullscreen window is over it, or when all of its
/// work area is `behind` a window. Each is asked only when those before it
/// say no.
pub fn covered_now(locked: bool, fullscreen: impl FnOnce() -> bool, behind: impl FnOnce() -> bool) -> bool {
    locked || fullscreen() || behind()
}

/// Ticks in a row that must find a window over all of a monitor's work area
/// before its scene stops: 1.2 s, so one opened and closed again, or on its
/// way somewhere, stops nothing. One look that finds none is enough to draw
/// again.
const BEHIND: u32 = 2;

/// Whether a scene is behind a window, `ticks` in a row having found one
/// there and `now` being this look's word: none between two ticks, and where
/// the windows changed under it, which leaves things as they were. Pure but
/// for the count.
fn behind(ticks: &mut u32, now: Option<bool>) -> bool {
    match now {
        Some(true) => *ticks = ticks.saturating_add(1).min(BEHIND),
        Some(false) => *ticks = 0,
        None => {}
    }
    *ticks >= BEHIND
}

/// Whether a homed slot's monitor is covered now, told to its page when
/// that changes: every monitor while the session is locked, else one with
/// another app's fullscreen window at its centre, or a window over all of
/// its work area. That last stops only the scene, which nobody can see
/// there: Fritz himself steps aside for a fullscreen window and the lock
/// alone (cover.rs), so he may well stand on the window. It is looked for at
/// the ticks only: he may be dragged about over it meanwhile.
fn tell_covered(app: &AppHandle, i: usize, on: Option<&workerw::Monitor>, locked: bool, ticked: bool) {
    let (label, was) = {
        let all = slots();
        let s = &all[i];
        match (&s.label, s.homed) {
            (Some(l), true) => (l.clone(), s.covered),
            _ => return,
        }
    };
    let now = covered_now(
        locked,
        || on.is_some_and(|m| crate::windows_ext::fullscreen_over(m.bounds)),
        || {
            let found = on.filter(|_| ticked).and_then(|m| crate::windows_ext::work_hidden(m.work));
            behind(&mut slots()[i].behind, found)
        },
    );
    if now == was {
        return;
    }
    {
        let mut all = slots();
        if all[i].label.as_deref() != Some(label.as_str()) {
            return;
        }
        all[i].covered = now;
    }
    tracing::debug!(slot = i, covered = now, "the study scene's monitor");
    let _ = app.emit_to(label.as_str(), COVERED_EVENT, now);
}

/// Tell a homed slot's page where Fritz is on its monitor, when that
/// changed.
fn tell_fritz(app: &AppHandle, i: usize, now: Option<Fritz>) {
    let label = {
        let mut all = slots();
        match to_tell(&mut all[i], now) {
            Some(l) => l,
            None => return,
        }
    };
    let _ = app.emit_to(label.as_str(), FRITZ_EVENT, now);
}

/// The label to tell Fritz's place `now`, if slot `s`'s page is to be told:
/// it is homed and was told otherwise; noted as told. Pure but for the
/// slot.
fn to_tell(s: &mut Slot, now: Option<Fritz>) -> Option<String> {
    news(&s.label, s.homed, &mut s.fritz, now)
}

/// The label to tell `now` to, if a homed page with `label` was told
/// `kept` and `now` differs; noted as told. Pure.
fn news<T: PartialEq>(label: &Option<String>, homed: bool, kept: &mut Option<T>, now: Option<T>) -> Option<String> {
    match (label, homed) {
        (Some(l), true) if *kept != now => {
            *kept = now;
            Some(l.clone())
        }
        _ => None,
    }
}

/// Tell a homed slot's page about its monitor, when that changed (a
/// taskbar moved, a new primary).
fn tell_screen(app: &AppHandle, i: usize, now: Option<Screen>) {
    let label = {
        let mut all = slots();
        let s = &mut all[i];
        match news(&s.label, s.homed, &mut s.screen, now) {
            Some(l) => l,
            None => return,
        }
    };
    let _ = app.emit_to(label.as_str(), SCREEN_EVENT, now);
}

/// The slot whose window is `label`, if any. Pure.
fn slot_of<'a>(slots: &'a [Slot], label: &str) -> Option<&'a Slot> {
    slots.iter().find(|s| s.label.as_deref() == Some(label))
}

/// The primary monitor's slot: homed, and told its monitor is the
/// primary. Pure.
fn primary_homed(slots: &[Slot]) -> Option<&Slot> {
    slots.iter().find(|s| s.homed && s.screen.is_some_and(|m| m.primary))
}

/// For the hop: the primary monitor's page, its window's label and its
/// host's corner on the screen (none when no page is homed there).
pub fn primary_scene() -> Option<(String, (i32, i32))> {
    let (label, host) = primary_homed(&*slots()).and_then(|s| Some((s.label.clone()?, s.host)))?;
    let at = crate::windows_ext::window_bounds(host)?;
    Some((label, (at.left, at.top)))
}

/// A card on the page `label` has just been seen with no window over it: so
/// what covered its monitor at the watch's last look has gone since, and its
/// page is told now. At the next tick would be too late for the ring about to
/// be sent: a covered page passes one over, as nobody could see it.
fn in_sight(app: &AppHandle, label: &str) {
    let was = uncover(&mut *slots(), label);
    if was {
        let _ = app.emit_to(label, COVERED_EVENT, false);
    }
}

/// Note that the monitor of the window `label` isn't covered; whether its
/// page was told it is. Pure but for the slot.
fn uncover(slots: &mut [Slot], label: &str) -> bool {
    slots.iter_mut().find(|s| s.label.as_deref() == Some(label)).is_some_and(|s| {
        s.behind = 0;
        std::mem::take(&mut s.covered)
    })
}

/// Flare the ring on the page `label`, the one the card was found on, for
/// his window at `at` on `monitor`, the primary. A page since gone hears
/// nothing.
pub fn portal(app: &AppHandle, label: &str, monitor: Bounds, at: Bounds) {
    in_sight(app, label);
    let _ = app.emit_to(label, PORTAL_EVENT, portal_on(monitor, at));
}

/// Ring the card at `card` on the page `label`, the primary monitor's.
pub fn spotlight(app: &AppHandle, label: &str, primary: crate::workerw::Monitor, card: Bounds) {
    in_sight(app, label);
    let scale = f64::from(primary.dpi.max(1)) / 96.0;
    let _ = app.emit_to(label, SPOTLIGHT_EVENT, spotlight_on(primary.bounds, card, scale));
}

/// For `wallpaper_screen`: the window `label`'s monitor (none for a window
/// the watch doesn't know, or before it was told).
pub fn screen_for(label: &str) -> Option<Screen> {
    slot_of(&*slots(), label).and_then(|s| s.screen)
}

/// For `wallpaper_fritz`: where Fritz is on the window `label`'s monitor
/// (none for a window the watch doesn't know, or before it was told).
pub fn fritz_for(label: &str) -> Option<Fritz> {
    slot_of(&*slots(), label).and_then(|s| s.fritz)
}

/// Every study scene window's label now.
pub fn labels() -> Vec<String> {
    slots().iter().filter_map(|s| s.label.clone()).collect()
}

/// For `wallpaper_covered`: whether the window `label`'s monitor is covered
/// now (false for a window the watch doesn't know).
pub fn covered(label: &str) -> bool {
    slots().iter().any(|s| s.covered && s.label.as_deref() == Some(label))
}

/// From Quit, on the main thread: the watch stops and every host goes now,
/// so the owner's wallpaper is back before the app has gone.
pub fn before_exit() {
    STOPPING.store(true, Ordering::SeqCst);
    poke();
    let hosts: Vec<isize> = slots().iter_mut().map(|s| std::mem::take(&mut s.host)).collect();
    for h in hosts {
        crate::host::destroy(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: Geometry = Geometry { bounds: Bounds { left: 0, top: 0, right: 1920, bottom: 1200 }, dpi: 96 };
    const LAYER: isize = 0x100;

    fn homed() -> View {
        View {
            window: true,
            gone: false,
            built_for: Some(G),
            host: HostSeen::Alive { parent: LAYER, at: Some(G.bounds) },
            homed: true,
            failed: false,
            busy: false,
        }
    }

    fn empty() -> View {
        View { window: false, gone: false, built_for: None, host: HostSeen::None, homed: false, failed: false, busy: false }
    }

    #[test]
    fn a_healthy_slot_is_left_alone() {
        assert_eq!(plan(homed(), Some(G), Some(LAYER), false), Step::Nothing);
        // Explorer gone for a moment with the host still alive: nothing yet.
        assert_eq!(plan(homed(), Some(G), None, false), Step::Nothing);
    }

    #[test]
    fn a_wanted_slot_is_built_then_homed() {
        assert_eq!(plan(empty(), Some(G), Some(LAYER), false), Step::Build);
        assert_eq!(plan(empty(), Some(G), None, false), Step::Build, "built while Explorer is away");
        let built = View { window: true, built_for: Some(G), ..empty() };
        assert_eq!(plan(built, Some(G), Some(LAYER), false), Step::Home);
        assert_eq!(plan(built, Some(G), None, false), Step::Wait);
        // A host made, the controller not yet in it (the homing failed to
        // be asked): homed again, into the same host.
        let hosted = View { host: HostSeen::Alive { parent: LAYER, at: Some(G.bounds) }, ..built };
        assert_eq!(plan(hosted, Some(G), Some(LAYER), false), Step::Home);
        // Not homed and moved: homed again, which puts it back too.
        let moved = View { host: HostSeen::Alive { parent: LAYER, at: None }, ..built };
        assert_eq!(plan(moved, Some(G), Some(LAYER), false), Step::Home);
        // Homed once, its host since taken: given one again.
        let hostless = View { host: HostSeen::None, ..homed() };
        assert_eq!(plan(hostless, Some(G), Some(LAYER), false), Step::Home);
        assert_eq!(plan(hostless, Some(G), None, false), Step::Wait);
    }

    #[test]
    fn an_unwanted_slot_is_taken_down() {
        assert_eq!(plan(homed(), None, Some(LAYER), false), Step::TearDown);
        assert_eq!(plan(View { window: false, ..homed() }, None, None, false), Step::TearDown, "a host alone");
        assert_eq!(plan(View { host: HostSeen::None, ..homed() }, None, None, false), Step::TearDown, "a window alone");
        assert_eq!(plan(empty(), None, Some(LAYER), false), Step::Nothing);
    }

    #[test]
    fn a_dead_host_is_a_rebuild() {
        let dead = View { host: HostSeen::Dead, ..homed() };
        assert_eq!(plan(dead, Some(G), Some(LAYER), false), Step::Rebuild(Why::HostDied));
        assert_eq!(plan(dead, Some(G), None, false), Step::Rebuild(Why::HostDied), "even before Explorer is back");
        assert_eq!(plan(View { homed: false, ..dead }, Some(G), None, false), Step::Rebuild(Why::HostDied));
        assert_eq!(plan(dead, None, None, false), Step::TearDown, "unless it isn't wanted");
    }

    #[test]
    fn a_failed_homing_is_a_rebuild() {
        let failed = View { failed: true, homed: false, ..homed() };
        assert_eq!(plan(failed, Some(G), Some(LAYER), false), Step::Rebuild(Why::HomingFailed));
    }

    #[test]
    fn a_changed_monitor_is_a_rebuild() {
        let moved = Geometry { bounds: Bounds { left: 1920, right: 3840, ..G.bounds }, ..G };
        let scaled = Geometry { dpi: 144, ..G };
        let resized = Geometry { bounds: Bounds { right: 2560, bottom: 1440, ..G.bounds }, ..G };
        for g in [moved, scaled, resized] {
            assert_eq!(plan(homed(), Some(g), Some(LAYER), false), Step::Rebuild(Why::MonitorChanged), "{g:?}");
        }
        let unhomed = View { homed: false, host: HostSeen::None, ..homed() };
        assert_eq!(plan(unhomed, Some(scaled), None, false), Step::Rebuild(Why::MonitorChanged));
    }

    #[test]
    fn a_resume_rebuilds_homed_slots_only() {
        assert_eq!(plan(homed(), Some(G), Some(LAYER), true), Step::Rebuild(Why::Resumed));
        let built = View { window: true, built_for: Some(G), ..empty() };
        assert_eq!(plan(built, Some(G), Some(LAYER), true), Step::Home);
        assert_eq!(plan(empty(), Some(G), Some(LAYER), true), Step::Build);
    }

    #[test]
    fn a_new_layer_is_a_rebuild() {
        assert_eq!(plan(homed(), Some(G), Some(LAYER + 1), false), Step::Rebuild(Why::LayerChanged));
    }

    /// The layer moved with the desktop's top-left, or wry moved the host
    /// to the layer's corner: put back, not rebuilt (nothing reloads).
    #[test]
    fn a_host_off_its_monitor_is_put_back() {
        let shifted = Bounds { left: -1920, right: 0, ..G.bounds };
        let elsewhere = View { host: HostSeen::Alive { parent: LAYER, at: Some(shifted) }, ..homed() };
        assert_eq!(plan(elsewhere, Some(G), Some(LAYER), false), Step::Place);
        let unknown = View { host: HostSeen::Alive { parent: LAYER, at: None }, ..homed() };
        assert_eq!(plan(unknown, Some(G), Some(LAYER), false), Step::Place);
        assert_eq!(plan(elsewhere, Some(G), None, false), Step::Nothing, "not while the layer is away");
        // A monitor that moved itself is a rebuild, as before.
        assert_eq!(
            plan(elsewhere, Some(Geometry { bounds: shifted, ..G }), Some(LAYER), false),
            Step::Rebuild(Why::MonitorChanged)
        );
    }

    #[test]
    fn a_window_someone_else_closed_is_a_rebuild() {
        let gone = View { gone: true, ..homed() };
        assert_eq!(plan(gone, Some(G), Some(LAYER), false), Step::Rebuild(Why::WindowGone));
        assert_eq!(plan(gone, None, None, false), Step::TearDown);
    }

    #[test]
    fn a_busy_slot_is_left_alone_whatever_else() {
        let busy = View { busy: true, ..homed() };
        assert_eq!(plan(busy, None, None, true), Step::Nothing);
        assert_eq!(plan(View { host: HostSeen::Dead, ..busy }, Some(G), Some(LAYER), false), Step::Nothing);
    }

    #[test]
    fn his_core_is_his_bodys_middle() {
        let at = Bounds { left: 1000, top: 200, right: 1340, bottom: 840 };
        // 640 tall: 0.28 of it is the bubble's, his body's middle is 0.64 down.
        assert_eq!(core_of(at), (1170, 200 + 410));
        let fixture = include_str!("../../src/avatar/framing.ts");
        assert!(fixture.contains(&format!("export const HEADROOM = {HEADROOM};")), "the page's HEADROOM");
    }

    #[test]
    fn he_is_on_the_monitor_his_core_is_on() {
        let left = Bounds { left: -1920, top: 0, right: 0, bottom: 1080 };
        let right = Bounds { left: 0, top: 0, right: 2560, bottom: 1440 };
        let at = Bounds { left: -200, top: 300, right: 140, bottom: 940 };
        // His core is at x -30: on the left monitor, though he overlaps both.
        assert_eq!(fritz_on(left, Some(at), true), Some(Fritz { x: 1890, y: 710, size: 640, shown: true }));
        assert_eq!(fritz_on(right, Some(at), true), None);
        assert_eq!(fritz_on(left, Some(at), false).map(|f| f.shown), Some(false), "hidden, where he would stand");
        assert_eq!(fritz_on(left, None, true), None, "no window");
        // A core on the edge belongs to the monitor it starts.
        let edge = Bounds { left: -170, top: 0, right: 170, bottom: 640 };
        assert!(fritz_on(right, Some(edge), true).is_some());
        assert!(fritz_on(left, Some(edge), true).is_none());
        let wire = serde_json::to_value(Fritz { x: 1, y: 2, size: 3, shown: true }).unwrap();
        assert_eq!(wire, serde_json::json!({"x": 1, "y": 2, "size": 3, "shown": true}));
    }

    #[test]
    fn hidden_is_parked_or_closed() {
        assert!(shown(true, false, false));
        assert!(!shown(true, true, false), "the owner's Hide, or a fullscreen app's park");
        assert!(!shown(false, false, false), "no window");
        assert!(!shown(true, false, true), "a visit to a card");
    }

    #[test]
    fn a_page_is_told_his_place_once_homed_and_on_each_change() {
        let here = Fritz { x: 1, y: 2, size: 3, shown: true };
        let f = Some(here);
        let mut s = Slot { label: Some(label(0, 1)), ..Slot::EMPTY };
        assert_eq!(to_tell(&mut s, f), None, "not homed yet");
        assert_eq!(s.fritz, None);
        s.homed = true;
        assert_eq!(to_tell(&mut s, f), Some(label(0, 1)));
        assert_eq!(to_tell(&mut s, f), None, "the same place twice");
        let hidden = Some(Fritz { shown: false, ..here });
        assert_eq!(to_tell(&mut s, hidden), Some(label(0, 1)), "hidden is news");
        assert_eq!(to_tell(&mut s, None), Some(label(0, 1)), "gone to another monitor is news");
        assert_eq!(s.fritz, None);
    }

    #[test]
    fn a_page_knows_its_monitor_from_its_corner() {
        let m = workerw::Monitor {
            bounds: Bounds { left: -1920, top: 0, right: 0, bottom: 1080 },
            work: Bounds { left: -1920, top: 0, right: 0, bottom: 1032 },
            dpi: 96,
            primary: false,
        };
        let work = Area { x: 0, y: 0, width: 1920, height: 1032 };
        assert_eq!(screen_of(&m, 152), Screen { primary: false, work, icons: 0 }, "the icons are the primary's");
        let top_bar = workerw::Monitor {
            bounds: Bounds { left: 0, top: 0, right: 2560, bottom: 1440 },
            work: Bounds { left: 0, top: 48, right: 2560, bottom: 1440 },
            dpi: 144,
            primary: true,
        };
        assert_eq!(screen_of(&top_bar, 114).work, Area { x: 0, y: 48, width: 2560, height: 1392 });
        assert!(screen_of(&top_bar, 114).primary);
        let wire = serde_json::to_value(screen_of(&top_bar, 114)).unwrap();
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(wire, fixture["wallpaperScreenSample"]);
        // Told once homed and on each change, as his place is.
        let mut s = Slot { label: Some(label(0, 1)), homed: true, ..Slot::EMPTY };
        let now = Some(screen_of(&m, 0));
        assert_eq!(news(&s.label, s.homed, &mut s.screen, now), Some(label(0, 1)));
        assert_eq!(news(&s.label, s.homed, &mut s.screen, now), None);
        assert_eq!(screen_for(&label(9, 9)), None);
        // Each window is told its own monitor, not the first known.
        let other = Slot { label: Some(label(1, 1)), homed: true, screen: Some(screen_of(&top_bar, 114)), ..Slot::EMPTY };
        let unknown = Slot { label: Some(label(2, 1)), ..Slot::EMPTY };
        let all = [s, other, unknown];
        assert_eq!(slot_of(&all, &label(1, 1)).and_then(|s| s.screen), Some(screen_of(&top_bar, 114)));
        assert_eq!(slot_of(&all, &label(0, 1)).and_then(|s| s.screen), Some(screen_of(&m, 0)));
        assert!(slot_of(&all, &label(2, 1)).is_some_and(|s| s.screen.is_none()));
        assert!(slot_of(&all, &label(3, 1)).is_none());
    }

    /// The ring round a card (study.rs): at its middle, and all of it clear of
    /// its corners as it begins, by 8 px at 100%.
    #[test]
    fn the_ring_goes_round_a_card() {
        let monitor = Bounds { left: 1920, top: 100, right: 3840, bottom: 1180 };
        // 300 by 400: half its diagonal 250, and 8 more, over 0.22 of its
        // size for its radius, and 0.86 of that for its innermost line.
        let card = Bounds { left: 2020, top: 200, right: 2320, bottom: 600 };
        let ring = spotlight_on(monitor, card, 1.0);
        assert_eq!(ring, Portal { x: 250, y: 300, size: 1364 });
        assert!(f64::from(ring.size) * 0.22 * 0.86 >= 258.0);
        // At 150%, the gap is 12.
        assert_eq!(spotlight_on(monitor, card, 1.5).size, 1385);
        // Its radius as it begins, and its innermost line, are portal.ts's.
        let portal = include_str!("../../src/wallpaper/portal.ts").replace("\r\n", "\n");
        assert!(portal.contains("export const OPEN: readonly [number, number] = [0.22, 0.3];"), "RING_OPENS is OPEN[0]");
        assert!(portal.contains("c.arc(ring.x, ring.y, ring.r * 0.86, 0, Math.PI * 2);"), "RING_INNER is its inner ring");
        assert!(portal.contains("c.moveTo(ring.x + cos * ring.r * 0.9, ring.y + sin * ring.r * 0.9);"), "its ticks are outside the inner ring");
        assert_eq!((RING_OPENS, RING_INNER), (0.22, 0.86));
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(fixture["events"]["wallpaperSpotlight"], SPOTLIGHT_EVENT);
        // Sent at the primary's own scale.
        let src = include_str!("wallpaper.rs").replace("\r\n", "\n");
        let at = src.find("pub fn spotlight(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("let scale = f64::from(primary.dpi.max(1)) / 96.0;\n    let _ = app.emit_to(label, SPOTLIGHT_EVENT, spotlight_on(primary.bounds, card, scale));"), "{body}");
    }

    #[test]
    fn the_ring_flares_on_the_primary_where_he_will_be() {
        // His window 400 by 600 at (2000, 400), on a monitor at (1920,
        // 100): his core there, as the circle has it.
        let monitor = Bounds { left: 1920, top: 100, right: 3840, bottom: 1180 };
        let at = Bounds { left: 2000, top: 400, right: 2400, bottom: 1000 };
        assert_eq!(portal_on(monitor, at), Portal { x: 280, y: 684, size: 600 });
        let circle = fritz_on(monitor, Some(at), true).unwrap();
        assert_eq!((circle.x, circle.y, circle.size), (280, 684, 600));
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(serde_json::to_value(portal_on(monitor, at)).unwrap(), fixture["portalSample"]);
        // Only on a page homed and told it is the primary's.
        let told = |primary| Some(Screen { primary, work: Area { x: 0, y: 0, width: 1, height: 1 }, icons: 0 });
        let unhomed = Slot { label: Some(label(0, 1)), screen: told(true), ..Slot::EMPTY };
        let other = Slot { label: Some(label(1, 1)), homed: true, screen: told(false), ..Slot::EMPTY };
        let untold = Slot { label: Some(label(2, 1)), homed: true, ..Slot::EMPTY };
        let primary = Slot { label: Some(label(3, 1)), homed: true, screen: told(true), ..Slot::EMPTY };
        let some = [unhomed.clone(), other.clone(), untold.clone()];
        assert!(primary_homed(&some).is_none());
        let all = [unhomed, other, untold, primary];
        assert_eq!(primary_homed(&all).and_then(|s| s.label.clone()), Some(label(3, 1)));
    }

    #[test]
    fn the_primary_always_has_a_slot() {
        let at = |i: i32, primary: bool| workerw::Monitor {
            bounds: Bounds { left: i * 100, top: 0, right: i * 100 + 100, bottom: 100 },
            work: Bounds { left: i * 100, top: 0, right: i * 100 + 100, bottom: 90 },
            dpi: 96,
            primary,
        };
        let lefts = |ms: &[workerw::Monitor]| ms.iter().map(|m| m.bounds.left / 100).collect::<Vec<_>>();
        // Listed sixth, it takes the fourth slot; the rest keep Windows' order.
        let six: Vec<_> = (0..6).map(|i| at(i, i == 5)).collect();
        let got = slotted(six);
        assert_eq!(lefts(&got), [0, 1, 2, 5, 3, 4]);
        assert!(got[MAX_SLOTS - 1].primary);
        // Fifth, the same.
        assert_eq!(lefts(&slotted((0..5).map(|i| at(i, i == 4)).collect())), [0, 1, 2, 4, 3]);
        // Among the four already, or none primary: Windows' order.
        assert_eq!(lefts(&slotted((0..6).map(|i| at(i, i == 3)).collect())), [0, 1, 2, 3, 4, 5]);
        assert_eq!(lefts(&slotted((0..6).map(|i| at(i, false)).collect())), [0, 1, 2, 3, 4, 5]);
        assert!(slotted(Vec::new()).is_empty());
    }

    #[test]
    fn pokes_before_a_look_are_one() {
        let poked = AtomicBool::new(false);
        assert!(first_poke(&poked));
        assert!(!first_poke(&poked));
        assert!(!first_poke(&poked));
        poked.store(false, Ordering::SeqCst); // a look begins
        assert!(first_poke(&poked));
    }

    /// His window's moves and resizes poke the watch, so the circle
    /// follows Arrange (a scan, as the hook's pokes are pinned).
    #[test]
    fn his_window_moving_pokes_the_watch() {
        let src = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        let at = src.find("pub fn on_window_event(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("WindowEvent::Moved(_) | WindowEvent::Resized(_) => crate::wallpaper::poke(),"), "{body}");
        let watch = include_str!("wallpaper.rs").replace("\r\n", "\n");
        // Halves, so this test doesn't find itself.
        assert!(watch.contains(concat!("if s.busy > 0 && ", "ticked {")), "a poked look counts nothing");
        assert!(watch.contains(concat!("workerw::layer(", "ticked)")));
        assert!(watch.contains(concat!("if ticked {
                        s.cooldown -= ", "1;")));
    }

    #[test]
    fn the_lock_screen_covers_every_monitor() {
        assert!(covered_now(true, || panic!("not asked while locked"), || panic!("nor this")));
        assert!(covered_now(false, || true, || panic!("not asked under a fullscreen window")));
        assert!(covered_now(false, || false, || true));
        assert!(!covered_now(false, || false, || false));
    }

    #[test]
    fn a_window_over_the_work_area_stops_the_scene_at_the_second_tick_and_one_look_without_starts_it() {
        let mut n = 0;
        assert!(!behind(&mut n, None), "nothing said yet");
        assert!(!behind(&mut n, Some(true)));
        // Any number of looks between two ticks count for nothing.
        for _ in 0..20 {
            assert!(!behind(&mut n, None));
        }
        assert!(behind(&mut n, Some(true)));
        assert!(behind(&mut n, None), "and it stays so");
        for _ in 0..50 {
            assert!(behind(&mut n, Some(true)));
        }
        assert!(!behind(&mut n, Some(false)), "at once");
        assert!(!behind(&mut n, Some(true)), "and two again");
        assert!(!behind(&mut n, Some(false)));
        assert!(!behind(&mut n, Some(true)), "in a row");
        assert!(behind(&mut n, Some(true)));
    }

    /// The card's own test has just found no window over it, so the page
    /// is told before the ring is sent, not at the next tick.
    #[test]
    fn a_ring_finds_its_page_uncovered() {
        let page = |n: u64, covered| Slot { label: Some(label(0, n)), homed: true, covered, behind: BEHIND, ..Slot::EMPTY };
        let mut all = [page(1, true), page(2, true), page(3, false)];
        assert!(uncover(&mut all, &label(0, 2)), "it was told so");
        assert!(!all[1].covered && all[1].behind == 0, "and two ticks are needed again");
        assert!(all[0].covered && all[0].behind == BEHIND, "no other page's");
        assert!(!uncover(&mut all, &label(0, 2)), "told once");
        assert!(!uncover(&mut all, &label(0, 3)));
        assert!(!uncover(&mut all, "wallpaper-9-9"));
        let src = include_str!("wallpaper.rs").replace("\r\n", "\n");
        assert!(src.contains("    if was {\n        let _ = app.emit_to(label, COVERED_EVENT, false);\n    }\n}\n"), "and it is told");
        for (name, event) in [("pub fn portal(", "PORTAL_EVENT"), ("pub fn spotlight(", "SPOTLIGHT_EVENT")] {
            let at = src.find(name).unwrap();
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            assert!(body.find("in_sight(app, label);").unwrap() < body.find(event).unwrap(), "{body}");
        }
    }

    #[test]
    fn the_ticks_keep_their_time_however_often_the_watch_is_poked() {
        assert_eq!(until_tick(Duration::ZERO), TICK);
        assert_eq!(until_tick(Duration::from_millis(590)), Duration::from_millis(10));
        assert_eq!(until_tick(TICK), Duration::ZERO);
        assert_eq!(until_tick(Duration::from_secs(9)), Duration::ZERO);
        let all = include_str!("wallpaper.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        assert!(src.contains("rx.recv_timeout(until_tick(last_tick.map_or(TICK, |at| at.elapsed())))"));
    }

    #[test]
    fn a_window_over_the_work_area_is_looked_for_at_the_ticks_by_the_scene_alone() {
        let all = include_str!("wallpaper.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        let at = src.find("fn tell_covered(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("on.filter(|_| ticked).and_then(|m| crate::windows_ext::work_hidden(m.work))"), "{body}");
        assert!(body.contains("fullscreen_over(m.bounds)"));
        // Fritz never steps aside for one.
        for file in [include_str!("cover.rs"), include_str!("overlay_windows.rs")] {
            assert!(!file.contains("work_hidden"));
        }
    }

    #[test]
    fn labels_are_the_capabilitys() {
        assert_eq!(label(2, 7), "wallpaper-2-7");
        assert!(is_wallpaper(&label(0, 1)));
        assert!(is_wallpaper(&label(MAX_SLOTS - 1, u64::MAX)));
        for other in ["avatar", "control", "prompt", "tour", "wallpaper-", "wallpaper-0", "wallpaper-4-1", "wallpaper-0-1-2", "wallpaper-x-1", ""] {
            assert!(!is_wallpaper(other), "{other:?}");
        }
        let cap: serde_json::Value = serde_json::from_str(include_str!("../capabilities/wallpaper.json")).unwrap();
        assert_eq!(cap["windows"], serde_json::json!(["wallpaper-*"]));
        assert!(label(0, 1).starts_with(cap["windows"][0].as_str().unwrap().trim_end_matches('*')));
    }

    /// The hosts' and webviews' colour is the page's own `--bg`, block by
    /// block, so nothing shows a colour the scene isn't.
    #[test]
    fn the_backdrop_is_each_moods_bg() {
        let tokens = include_str!("../../src/divora/tokens.css");
        let bg_of = |selector: &str| -> (u8, u8, u8) {
            let at = tokens.find(&format!("{selector} {{")).unwrap_or_else(|| panic!("no {selector}"));
            let block = &tokens[at..at + tokens[at..].find('}').unwrap()];
            let hex = block.split("--bg:").nth(1).unwrap().trim_start();
            let hex = &hex[1..7];
            let n = |k: usize| u8::from_str_radix(&hex[k..k + 2], 16).unwrap();
            (n(0), n(2), n(4))
        };
        for (theme, mood, selector) in [
            ("dark", "dusk", ":root"),
            ("dark", "ink", ":root[data-mood=\"ink\"]"),
            ("dark", "midnight", ":root[data-mood=\"midnight\"]"),
            ("light", "dusk", ":root[data-theme=\"light\"]"),
            ("light", "ink", ":root[data-theme=\"light\"][data-mood=\"ink\"]"),
            ("light", "midnight", ":root[data-theme=\"light\"][data-mood=\"midnight\"]"),
        ] {
            let t = Theme { theme: theme.into(), mood: mood.into(), ..Theme::default() };
            assert_eq!(backdrop(&t, "quiet", || panic!("Windows isn't asked")), bg_of(selector), "{theme} {mood}");
            // Left to Windows: the same, by what it says.
            let t = Theme { theme: "system".into(), ..t };
            assert_eq!(backdrop(&t, "quiet", || theme == "light"), bg_of(selector), "{theme} {mood}, as Windows has it");
            // The study is dim on either, and the orrery a night sky.
            let dark = selector.replace("[data-theme=\"light\"]", "");
            for scene in ["study", "orrery"] {
                assert_eq!(backdrop(&t, scene, || theme == "light"), bg_of(&dark), "{theme} {mood}, the {scene}");
            }
        }
    }

    #[test]
    fn a_window_is_built_its_monitors_logical_size() {
        assert_eq!(logical_size(G), (1920.0, 1200.0));
        assert_eq!(logical_size(Geometry { dpi: 144, ..G }), (1280.0, 800.0));
        let nothing = Geometry { bounds: Bounds { left: 0, top: 0, right: 0, bottom: 0 }, dpi: 0 };
        let (w, h) = logical_size(nothing);
        assert!(w >= 1.0 && h >= 1.0);
    }

    #[test]
    fn a_slot_taken_down_moves_its_count_on() {
        let mut s =
            Slot { gen: 4, label: Some("x".into()), host: 9, homed: true, covered: true, behind: 2, failures: 2, ..Slot::EMPTY };
        s.fritz = Some(Fritz { x: 0, y: 0, size: 1, shown: true });
        s.screen = Some(Screen { primary: true, work: Area { x: 0, y: 0, width: 1, height: 1 }, icons: 0 });
        s.clear();
        assert_eq!(s.screen, None, "a new page is told its monitor afresh");
        assert_eq!(s.gen, 5, "a homing for what was taken down is ignored");
        assert_eq!(s.fritz, None, "a new page is told afresh");
        assert_eq!(s.failures, 2, "how its builds have gone is kept");
        assert!(s.label.is_none() && s.host == 0 && !s.homed && !s.covered && s.behind == 0);
    }

    #[test]
    fn a_build_is_noted_in_its_slot() {
        let mut s = Slot { gen: 3, ..Slot::EMPTY };
        assert_eq!(note_build(&mut s, 3, "wallpaper-0-3", G, false), Built::Failed);
        assert_eq!((s.failures, s.cooldown), (1, COOLDOWN));
        assert_eq!(note_build(&mut s, 3, "wallpaper-0-3", G, false), Built::Failed);
        assert_eq!((s.failures, s.cooldown), (2, 2 * COOLDOWN));
        assert!(s.label.is_none());
        assert_eq!(note_build(&mut s, 3, "wallpaper-0-3", G, true), Built::Kept);
        assert_eq!((s.label.as_deref(), s.built_for, s.failures), (Some("wallpaper-0-3"), Some(G), 0));
        let mut gone = Slot { gen: 5, ..Slot::EMPTY };
        assert_eq!(note_build(&mut gone, 4, "wallpaper-0-4", G, true), Built::Unwanted);
        assert!(gone.label.is_none() && gone.built_for.is_none());
    }

    #[test]
    fn failed_builds_are_tried_ever_more_slowly() {
        assert_eq!(cooldown_after(1), COOLDOWN);
        assert_eq!(cooldown_after(2), 2 * COOLDOWN);
        assert_eq!(cooldown_after(3), 4 * COOLDOWN);
        assert_eq!(cooldown_after(7), 64 * COOLDOWN);
        assert_eq!(cooldown_after(8), MAX_COOLDOWN);
        assert_eq!(cooldown_after(u32::MAX), MAX_COOLDOWN, "no overflow");
        assert_eq!(cooldown_after(0), COOLDOWN);
    }

    /// Reports from an older build are ignored; this build's are heard.
    #[test]
    fn only_this_builds_homing_is_heard() {
        // Slot 3, which no other test touches.
        {
            let mut all = slots();
            all[3] = Slot { gen: 5, label: Some(label(3, 5)), busy: 2, ..Slot::EMPTY };
        }
        heard(3, 4, true);
        assert!(!slots()[3].homed && slots()[3].busy == 2, "an old build's report");
        heard(3, 5, true);
        assert!(slots()[3].homed && slots()[3].busy == 0);
        slots()[3].busy = 1;
        heard(3, 5, false);
        assert!(slots()[3].failed && slots()[3].busy == 0);
        assert!(!covered(&label(3, 5)));
        slots()[3].covered = true;
        assert!(covered(&label(3, 5)));
        assert!(!covered(&label(3, 4)));
        assert_eq!(fritz_for(&label(3, 5)), None);
        slots()[3].fritz = Some(Fritz { x: 1, y: 2, size: 3, shown: true });
        assert_eq!(fritz_for(&label(3, 5)).map(|f| f.x), Some(1));
        assert_eq!(fritz_for(&label(3, 4)), None);
        assert!(labels().contains(&label(3, 5)));
        // Taken down, then a late report for the build it had: ignored.
        slots()[3].clear();
        heard(3, 5, true);
        assert!(!slots()[3].homed, "a cleared slot isn't homed by an old report");
        slots()[3].clear();
    }
}
