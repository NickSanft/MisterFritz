//! The tour carried out (plans/20-demo-tour.md, T2 and T3): `tour.rs`'s pure
//! [`TourCore`], on the real windows. One tour at a time, for the whole
//! app.
//!
//! - **Started** from Settings (a debug build's row until T5), only while
//!   his window is up, locked, not at a card, and not stood aside for a
//!   fullscreen app.
//! - **His page performs** each step (`src/avatar/tour.ts`), told by
//!   [`STEP_EVENT`] with the person's own keys for his line, and says when
//!   it is done (`avatar_tour_step_done`).
//! - **Shown for it** if he was hidden: unparked, his page having been told
//!   first so he comes into view through his vanish run backwards. The
//!   state file still keeps him hidden ([`showing_him`]), so a crash or a
//!   quit mid-tour leaves him as the person had him.
//! - **Hidden again** at its end the same way: his page vanishes him and
//!   says so (`avatar_tour_gone`), and he is parked as the person had him;
//!   [`GONE_WITHIN`] later he is parked anyway, so the tour never waits on a
//!   page that can't answer.
//! - **Stopped** by the person's own business, each at its source: his
//!   keys ([`stop_for_hotkey`]), Hide and Arrange from the tray or
//!   Settings, a fullscreen app (the cover watch), his window closed under
//!   it, quitting; and a turn
//!   asked at the desk or a reminder, which only his page hears of
//!   (`avatar_tour_stop`).
//! - **Its panel** (`tour_panel.rs`) opens as it starts, Settings put
//!   away if it was open, and closes as it ends, Settings brought back. The
//!   panel hears where it stands ([`PANEL_EVENT`], numbered so the newest
//!   wins), and its buttons and keys step it ([`press`]). Its sound toggle
//!   keeps `tour.spoken`, which each step's [`StepPayload`] carries; off,
//!   his page stops the line he is saying ([`SOUND_EVENT`]).
//! - **The study** (T4): each step is handed the cards it rings that are on
//!   show on the primary monitor's scene, by the hop's own test, so none
//!   another window covers (none with the scene off, so it falls back); his page says which it rings as it goes
//!   (`avatar_tour_shows`), and the scene rings each in turn
//!   (`wallpaper:spotlight`), the panel showing its caption.
//!
//! Nothing of his lines is logged: only that a step began, and why the
//! tour stopped.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::overlay_machine::{Mode, OverlayStatus, PhaseName, HOTKEY_ARRANGE, OVERLAY_LABEL};
use crate::tour::{self, Effect, Input, Phase, Stop, TourCore};

/// His page performs a step. Payload: [`StepPayload`].
pub const STEP_EVENT: &str = "tour:step";
/// His page holds the step, or goes on with it. No payload.
pub const PAUSE_EVENT: &str = "tour:pause";
pub const RESUME_EVENT: &str = "tour:resume";
/// His page leaves off the tour. Payload: `{ why }`, a [`Stop`].
pub const HALT_EVENT: &str = "tour:halt";
/// He is about to be shown for the tour: his page has him gone, to come
/// into view. No payload.
pub const APPEAR_EVENT: &str = "tour:appear";
/// His page vanishes him, and says so (`avatar_tour_gone`). No payload.
pub const LEAVE_EVENT: &str = "tour:leave";
/// His page stops vanishing him, and he is whole. No payload.
pub const STAY_EVENT: &str = "tour:stay";
/// To the panel: where the tour stands, after every change.
pub const PANEL_EVENT: &str = "tour:status";
/// To his page: the panel's sound toggle, on or off (off stops his line).
pub const SOUND_EVENT: &str = "tour:sound";

/// How long his page has to vanish him before he is parked anyway.
pub const GONE_WITHIN: Duration = Duration::from_secs(3);

/// What Start says when the tour can't be given now.
pub const NOT_OPEN: &str = "Fritz's window isn't up yet.";
pub const ARRANGING: &str = "Fritz is being arranged: lock him in place first.";
pub const VISITING: &str = "Fritz is at a card just now.";
pub const STOOD_ASIDE: &str = "Fritz has stepped aside for a fullscreen app.";
pub const ON_ALREADY: &str = "A tour is on already.";

/// The person's own keys, as Settings has them: none for a key not bound.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Keys {
    pub prompt: Option<String>,
    pub ptt: Option<String>,
}

/// A step, for his page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StepPayload {
    pub step: usize,
    pub turn: u32,
    pub paused: bool,
    /// Said aloud, where his voice is installed: `tour.spoken`, which the
    /// panel's sound toggle sets.
    pub spoken: bool,
    pub keys: Keys,
    /// The step's cards on show now, in the script's order, to ring in
    /// turn: none for a step with none, or with the study scene off.
    pub cards: Vec<String>,
}

/// Where the tour stands, for the panel: `seq` grows with every change,
/// so an answer or event older than one the panel has is told apart.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PanelStatus {
    pub seq: u64,
    /// "idle", "starting", "step" or "ending".
    pub phase: &'static str,
    pub step: Option<usize>,
    pub steps: usize,
    pub paused: bool,
    /// `tour.spoken`: the sound toggle.
    pub spoken: bool,
    /// The card rung now, and whether the step falls back (T4).
    pub card: Option<&'static str>,
    pub fallback: bool,
}

fn panel_of(s: tour::TourStatus, seq: u64, spoken: bool) -> PanelStatus {
    PanelStatus { seq, phase: s.phase, step: s.step, steps: s.steps, paused: s.paused, spoken, card: s.card, fallback: s.fallback }
}

/// `s` as a change: numbered after every status before it.
fn numbered(s: tour::TourStatus, spoken: bool) -> PanelStatus {
    panel_of(s, SEQ.fetch_add(1, Ordering::SeqCst) + 1, spoken)
}

/// The panel's buttons and keys, by the names its page gives them.
pub fn press_input(what: &str) -> Option<Input> {
    match what {
        "next" => Some(Input::Next),
        "back" => Some(Input::Back),
        "pause" => Some(Input::Pause),
        "resume" => Some(Input::Resume),
        "stop" => Some(Input::Stop(Stop::Panel)),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct HaltPayload {
    pub why: Stop,
}

/// A key as Settings keeps it: none when blank.
fn bound(key: &str) -> Option<String> {
    let k = key.trim();
    (!k.is_empty()).then(|| k.to_owned())
}

pub fn keys_of(h: &crate::settings::Hotkeys) -> Keys {
    Keys { prompt: bound(&h.prompt), ptt: bound(&h.ptt) }
}

/// The tour a key's press stops: his prompt, push-to-talk, the park key, or
/// Arrange's. Pure.
pub fn stop_for_hotkey(id: &str) -> Option<Stop> {
    match id {
        crate::hotkeys::PROMPT => Some(Stop::Summon),
        crate::hotkeys::PTT => Some(Stop::PushToTalk),
        crate::hotkeys::PARK => Some(Stop::Park),
        HOTKEY_ARRANGE => Some(Stop::Arrange),
        _ => None,
    }
}

/// Why a tour can't be given now, from his window's status; whether he is
/// hidden, if it can. `stood_aside`: the cover watch parked him. Pure.
pub fn may_start(s: &OverlayStatus, stood_aside: bool) -> Result<bool, &'static str> {
    if !s.open || !matches!(s.phase, PhaseName::Shown | PhaseName::Painted) {
        return Err(NOT_OPEN);
    }
    if s.mode == Mode::Arrange {
        return Err(ARRANGING);
    }
    if s.visit.is_some() {
        return Err(VISITING);
    }
    if stood_aside {
        return Err(STOOD_ASIDE);
    }
    Ok(s.parked)
}

fn core() -> &'static Mutex<TourCore> {
    static CORE: OnceLock<Mutex<TourCore>> = OnceLock::new();
    CORE.get_or_init(|| Mutex::new(TourCore::of(tour::steps())))
}

/// The tour shows him though the person has him hidden.
static SHOWING: AtomicBool = AtomicBool::new(false);
/// Which ending a deadline is for: each `HideHim` bumps it.
static ENDING: AtomicU64 = AtomicU64::new(0);
/// The panel's status count, grown under the tour's lock.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// Whether the state file should keep him hidden though he is shown: the
/// tour shows him, or is hiding him again.
pub fn showing_him() -> bool {
    SHOWING.load(Ordering::SeqCst)
}

/// Give a tour, from Settings.
pub fn start(app: &AppHandle) -> Result<(), String> {
    let s = crate::overlay_windows::status(app);
    let hidden = may_start(&s, crate::overlay_windows::stood_aside(app)).map_err(str::to_owned)?;
    let settings_open = app
        .get_webview_window(crate::CONTROL_LABEL)
        .is_some_and(|w| w.is_visible().unwrap_or(false) && !w.is_minimized().unwrap_or(true));
    if !step(app, Input::Start { hidden, settings_open }) {
        return Err(ON_ALREADY.to_owned());
    }
    Ok(())
}

/// The tour ends at once, for `why` (nothing, with no tour on).
pub fn stop(app: &AppHandle, why: Stop) {
    step(app, Input::Stop(why));
}

/// His page has vanished him at the tour's end (or `GONE_WITHIN` is up):
/// parked as the person had him, then the tour is over.
pub fn gone(app: &AppHandle) {
    if lock().phase() != Phase::Ending {
        return;
    }
    ENDING.fetch_add(1, Ordering::SeqCst);
    let was_parked = crate::overlay_windows::status(app).parked;
    crate::overlay_windows::set_parked(app, true);
    step(app, Input::Hidden);
    // Parked already (by the cover watch, say), no status follows to tell
    // his page he is hidden: it is told here, so he is whole when shown.
    if was_parked {
        emit(app, STAY_EVENT, ());
    }
}

fn lock() -> std::sync::MutexGuard<'static, TourCore> {
    core().lock().unwrap_or_else(PoisonError::into_inner)
}

/// Step the tour, and carry out what it says, the lock let go first (an
/// effect may step it again). Whether anything was to be done.
pub fn step(app: &AppHandle, input: Input) -> bool {
    let (effects, panel, queued) = {
        let mut core = lock();
        let before = core.status();
        let out = core.step(input);
        // Quitting keeps what it was: the state file is saved after it, and
        // his window closing as he quits is no tour's business.
        if !crate::quitting() {
            SHOWING.store(core.keeps_hidden(), Ordering::SeqCst);
        }
        // The panel's windows in the order the tour stepped, and its status
        // numbered as it stands, the sound as it is kept now (read under
        // the lock, so the newest status has the newest sound).
        let queued = crate::tour_panel::queue(&out);
        let changed = !out.is_empty() || core.status() != before;
        let panel = changed.then(|| numbered(core.status(), crate::settings::get().tour.spoken));
        (out, panel, queued)
    };
    if queued {
        crate::tour_panel::carry_later(app);
    }
    let any = !effects.is_empty();
    for e in effects {
        carry(app, e);
    }
    if let Some(p) = panel {
        tell_panel(app, &p);
    }
    any
}

/// Where the tour stands now, for the panel's page as it asks.
pub fn panel_status() -> PanelStatus {
    let core = lock();
    panel_of(core.status(), SEQ.load(Ordering::SeqCst), crate::settings::get().tour.spoken)
}

/// A press of the panel's: `what` is one of `press_input`'s names.
pub fn press(app: &AppHandle, what: &str) -> Result<(), String> {
    let input = press_input(what).ok_or_else(|| format!("the tour's panel has no {what:?}"))?;
    step(app, input);
    Ok(())
}

/// What his page says step turn `turn` shows now: the card it rings, by
/// its name, and whether it falls back.
pub fn shows(app: &AppHandle, turn: u32, card: Option<&str>, fallback: bool) -> Result<(), String> {
    let card = match card {
        None => None,
        Some(c) => Some(card_named(c).ok_or_else(|| format!("there is no card {c:?}"))?),
    };
    step(app, Input::Shows { turn, card, fallback });
    Ok(())
}

/// One of his cards, by its name.
fn card_named(name: &str) -> Option<&'static str> {
    crate::settings::WIDGETS.into_iter().find(|w| *w == name)
}

/// The study scene on the primary monitor, as the hop reads it: its page,
/// its host's corner, and the monitor.
struct Study {
    label: String,
    origin: (i32, i32),
    primary: crate::workerw::Monitor,
}

fn study() -> Option<Study> {
    let (label, origin) = crate::wallpaper::primary_scene()?;
    let primary = crate::workerw::monitors().into_iter().find(|m| m.primary)?;
    Some(Study { label, origin, primary })
}

/// Where `name` is drawn on the study, if it is on show: there, and no
/// window in front of it but his own (the hop's test, `card_cover`).
fn card_on(app: &AppHandle, s: &Study, name: &str) -> Option<crate::windows_ext::Bounds> {
    let at = crate::widget_layout::card_now(&s.label, name, s.origin, s.primary).ok()?;
    let scale = f64::from(s.primary.dpi.max(1)) / 96.0;
    let ours = crate::overlay_windows::avatar_hwnd(app);
    crate::windows_ext::card_cover(at, ours, s.primary.work, scale).ok().map(|()| at)
}

/// Of `cards`, the ones on show now, in their order: none without the
/// study, nor for a step with none (the scene isn't looked at then).
fn shown(app: &AppHandle, cards: &[String]) -> Vec<String> {
    if cards.is_empty() {
        return Vec::new();
    }
    let Some(s) = study() else {
        return Vec::new();
    };
    cards.iter().filter(|c| card_on(app, &s, c).is_some()).cloned().collect()
}

/// Ring `card` on the study, where it is now; nothing if it has gone or
/// been covered since.
fn ring(app: &AppHandle, card: &'static str) {
    if let Some(s) = study() {
        if let Some(at) = card_on(app, &s, card) {
            crate::wallpaper::spotlight(app, &s.label, s.primary, at);
        }
    }
}

/// The sound toggle was set (`tour.spoken` is saved): his page told, which
/// stops a line he is saying when it is off, and the panel, both with the
/// sound as it is kept now (two quick toggles end as the second left it).
pub fn sound_set(app: &AppHandle) {
    let p = {
        let core = lock();
        numbered(core.status(), crate::settings::get().tour.spoken)
    };
    emit(app, SOUND_EVENT, p.spoken);
    tell_panel(app, &p);
}

fn tell_panel(app: &AppHandle, p: &PanelStatus) {
    if let Err(e) = app.emit_to(crate::tour_panel::LABEL, PANEL_EVENT, p) {
        tracing::warn!(error = %e, "the tour couldn't tell its panel");
    }
}

fn carry(app: &AppHandle, effect: Effect) {
    match effect {
        Effect::ShowHim => {
            emit(app, APPEAR_EVENT, ());
            crate::overlay_windows::set_parked(app, false);
            step(app, Input::Shown);
        }
        Effect::HideHim => {
            emit(app, LEAVE_EVENT, ());
            let ending = ENDING.fetch_add(1, Ordering::SeqCst) + 1;
            let h = app.clone();
            let spawned = std::thread::Builder::new().name("tour-gone".into()).spawn(move || {
                std::thread::sleep(GONE_WITHIN);
                if ENDING.load(Ordering::SeqCst) == ending {
                    tracing::info!("the tour: his page didn't say he had gone, so he is hidden now");
                    gone(&h);
                }
            });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "the tour: no deadline, so he is hidden now");
                gone(app);
            }
        }
        Effect::StayShown => emit(app, STAY_EVENT, ()),
        Effect::Perform { step, turn, paused } => {
            let id = tour::steps().get(step).map_or("?", |s| s.id.as_str());
            tracing::info!(step, id, "the tour: a step begins");
            let s = crate::settings::get();
            let cards = tour::steps().get(step).map(|s| shown(app, &s.cards)).unwrap_or_default();
            emit(app, STEP_EVENT, StepPayload { step, turn, paused, spoken: s.tour.spoken, keys: keys_of(&s.hotkeys), cards });
        }
        Effect::Spotlight(card) => ring(app, card),
        Effect::Pause => emit(app, PAUSE_EVENT, ()),
        Effect::Resume => emit(app, RESUME_EVENT, ()),
        Effect::Halt(why) => {
            tracing::info!(why = ?why, "the tour stopped");
            emit(app, HALT_EVENT, HaltPayload { why });
        }
        // Queued for the panel as the tour stepped (`tour_panel::queue`).
        Effect::OpenPanel | Effect::ClosePanel | Effect::HideSettings | Effect::RestoreSettings => {}
    }
}

fn emit<P: Serialize + Clone>(app: &AppHandle, event: &str, payload: P) {
    if let Err(e) = app.emit_to(OVERLAY_LABEL, event, payload) {
        tracing::warn!(event, error = %e, "the tour couldn't tell his page");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay_machine::{VisitStatus, Stage, Side};
    use serde_json::{json, Value};

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap()
    }

    fn status() -> OverlayStatus {
        OverlayStatus {
            open: true,
            phase: PhaseName::Painted,
            instance: 3,
            mode: Mode::Locked,
            arrange_gen: 0,
            can_arrange: true,
            fit: true,
            parked: false,
            error: None,
            visit: None,
        }
    }

    #[test]
    fn the_names_are_his_pages() {
        let f = fixture();
        let e = &f["events"];
        for (key, name) in [
            ("tourStep", STEP_EVENT),
            ("tourPause", PAUSE_EVENT),
            ("tourResume", RESUME_EVENT),
            ("tourHalt", HALT_EVENT),
            ("tourAppear", APPEAR_EVENT),
            ("tourLeave", LEAVE_EVENT),
            ("tourStay", STAY_EVENT),
            ("tourStatus", PANEL_EVENT),
            ("tourSound", SOUND_EVENT),
        ] {
            assert_eq!(e[key], name, "{key}");
        }
        let status = TourCore::new(13).status();
        assert_eq!(serde_json::to_value(panel_of(status, 4, false)).unwrap(), f["tourPanelSample"]);
        let presses: Vec<&str> = f["tourPresses"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
        for p in &presses {
            assert!(press_input(p).is_some(), "{p}");
        }
        assert_eq!(presses, ["next", "back", "pause", "resume", "stop"]);
        let keys = Keys { prompt: Some("Ctrl+Alt+F".into()), ptt: None };
        let step = StepPayload { step: 7, turn: 5, paused: true, spoken: true, keys, cards: vec!["clock".into(), "desk".into()] };
        assert_eq!(serde_json::to_value(&step).unwrap(), f["tourStepSample"]);
        assert_eq!(serde_json::to_value(HaltPayload { why: Stop::PushToTalk }).unwrap(), json!({"why": "pushToTalk"}));
    }

    #[test]
    fn the_panels_presses_step_the_tour() {
        assert_eq!(press_input("next"), Some(Input::Next));
        assert_eq!(press_input("back"), Some(Input::Back));
        assert_eq!(press_input("pause"), Some(Input::Pause));
        assert_eq!(press_input("resume"), Some(Input::Resume));
        assert_eq!(press_input("stop"), Some(Input::Stop(Stop::Panel)));
        for other in ["", "Next", "finish", "start", " stop"] {
            assert_eq!(press_input(other), None, "{other:?}");
        }
        // Each change is numbered after the last, so the newest wins.
        let s = TourCore::new(13).status();
        let (a, b) = (numbered(s.clone(), true), numbered(s, false));
        assert!(b.seq > a.seq && a.seq > 0, "{a:?} {b:?}");
        assert!(!b.spoken && a.spoken);
    }

    /// What only the real windows show, read from the source: the panel's
    /// part queued under the tour's lock and carried after it, the step's
    /// sound from the setting, and Settings counted open only when shown.
    #[test]
    fn the_panel_and_its_sound_are_wired() {
        let src = include_str!("tour_host.rs").replace("\r\n", "\n");
        let src = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| -> &str {
            let at = src.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &src[at..at + src[at..].find("\n}\n").unwrap()]
        };
        let step = body("pub fn step(");
        let locked = &step[step.find("let mut core = lock();").unwrap()..step.find("(out, panel, queued)").unwrap()];
        assert!(locked.contains("let queued = crate::tour_panel::queue(&out);"), "{step}");
        // Told whenever it changed: a step, or what the step shows.
        assert!(locked.contains("let before = core.status();\n        let out = core.step(input);"), "{step}");
        assert!(locked.contains("let changed = !out.is_empty() || core.status() != before;\n        let panel = changed.then(|| numbered(core.status(), crate::settings::get().tour.spoken));"), "{step}");
        let after = &step[step.find("(out, panel, queued)").unwrap()..];
        assert!(after.contains("if queued {\n        crate::tour_panel::carry_later(app);\n    }"), "{step}");
        assert!(after.find("carry(app, e);").unwrap() < after.find("tell_panel(app, &p);").unwrap(), "told once carried");
        assert_eq!(step.matches("settings::get()").count(), 1, "the sound read once, under the lock: {step}");
        let asked = body("pub fn panel_status(");
        assert!(asked.contains("let core = lock();\n    panel_of(core.status(), SEQ.load(Ordering::SeqCst), crate::settings::get().tour.spoken)"), "{asked}");
        let carry = body("fn carry(");
        assert!(carry.contains("let cards = tour::steps().get(step).map(|s| shown(app, &s.cards)).unwrap_or_default();\n            emit(app, STEP_EVENT, StepPayload { step, turn, paused, spoken: s.tour.spoken, keys: keys_of(&s.hotkeys), cards });"), "{carry}");
        // Each card rung where it is now, on the primary's scene.
        assert!(carry.contains("Effect::Spotlight(card) => ring(app, card),"), "{carry}");
        assert!(body("fn ring(").contains("if let Some(at) = card_on(app, &s, card) {\n            crate::wallpaper::spotlight(app, &s.label, s.primary, at);"));
        assert!(body("fn study(").contains(".find(|m| m.primary)?;"));
        let sound = body("pub fn sound_set(");
        assert!(sound.contains("let core = lock();\n        numbered(core.status(), crate::settings::get().tour.spoken)\n    };\n    emit(app, SOUND_EVENT, p.spoken);\n    tell_panel(app, &p);"), "{sound}");
        let start = body("pub fn start(");
        assert!(start.contains(".is_some_and(|w| w.is_visible().unwrap_or(false) && !w.is_minimized().unwrap_or(true));\n    if !step(app, Input::Start { hidden, settings_open }) {"), "{start}");
        assert!(body("fn tell_panel(").contains("app.emit_to(crate::tour_panel::LABEL, PANEL_EVENT, p)"));
    }

    /// The panel hears the card rung and the fallback as the tour has them.
    #[test]
    fn the_panel_hears_what_the_step_shows() {
        let s = tour::TourStatus { phase: "step", step: Some(7), steps: 13, paused: false, card: Some("desk"), fallback: true };
        let p = panel_of(s, 9, true);
        assert_eq!((p.card, p.fallback, p.step, p.seq), (Some("desk"), true, Some(7), 9));
        let json = serde_json::to_value(&p).unwrap();
        assert_eq!((json["card"].clone(), json["fallback"].clone()), (json!("desk"), json!(true)));
    }

    /// The cards his page names are his cards, by their names.
    #[test]
    fn a_card_is_named_as_his_cards_are() {
        for w in crate::settings::WIDGETS {
            assert_eq!(card_named(w), Some(w));
        }
        for other in ["", "Clock", "clock ", "portal"] {
            assert_eq!(card_named(other), None, "{other:?}");
        }
        // A card on show is one the hop could go to: no window in front.
        let src = include_str!("tour_host.rs").replace("\r\n", "\n");
        let at = src.find("fn card_on(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("crate::windows_ext::card_cover(at, ours, s.primary.work, scale).ok().map(|()| at)"), "{body}");
        assert!(body.contains("let ours = crate::overlay_windows::avatar_hwnd(app);"), "{body}");
        let shown = &src[src.find("fn shown(").unwrap()..];
        assert!(shown.starts_with("fn shown(app: &AppHandle, cards: &[String]) -> Vec<String> {\n    if cards.is_empty() {\n        return Vec::new();\n    }"), "a step with no cards never looks");
    }

    #[test]
    fn his_keys_as_settings_has_them() {
        let mut h = crate::settings::Hotkeys::default();
        let k = keys_of(&h);
        assert_eq!(k.prompt.as_deref(), Some(h.prompt.as_str()));
        assert_eq!(k.ptt.as_deref(), Some(h.ptt.as_str()));
        h.prompt = "  ".into();
        h.ptt = " Ctrl+Alt+V ".into();
        assert_eq!(keys_of(&h), Keys { prompt: None, ptt: Some("Ctrl+Alt+V".into()) });
    }

    #[test]
    fn his_keys_stop_it() {
        assert_eq!(stop_for_hotkey(crate::hotkeys::PROMPT), Some(Stop::Summon));
        assert_eq!(stop_for_hotkey(crate::hotkeys::PTT), Some(Stop::PushToTalk));
        assert_eq!(stop_for_hotkey(crate::hotkeys::PARK), Some(Stop::Park));
        assert_eq!(stop_for_hotkey(HOTKEY_ARRANGE), Some(Stop::Arrange));
        assert_eq!(stop_for_hotkey("something:else"), None);
    }

    #[test]
    fn it_starts_only_when_he_can_be_shown() {
        assert_eq!(may_start(&status(), false), Ok(false));
        assert_eq!(may_start(&OverlayStatus { phase: PhaseName::Shown, ..status() }, false), Ok(false));
        assert_eq!(may_start(&OverlayStatus { parked: true, ..status() }, false), Ok(true));
        assert_eq!(may_start(&OverlayStatus { open: false, ..status() }, false), Err(NOT_OPEN));
        for phase in [PhaseName::Closed, PhaseName::Starting, PhaseName::Closing] {
            assert_eq!(may_start(&OverlayStatus { phase, ..status() }, false), Err(NOT_OPEN), "{phase:?}");
        }
        assert_eq!(may_start(&OverlayStatus { mode: Mode::Arrange, ..status() }, false), Err(ARRANGING));
        let visit = VisitStatus { gen: 1, card: "desk", side: Side::Left, stage: Stage::AtCard, moved: true };
        assert_eq!(may_start(&OverlayStatus { visit: Some(visit), ..status() }, false), Err(VISITING));
        assert_eq!(may_start(&OverlayStatus { parked: true, ..status() }, true), Err(STOOD_ASIDE));
    }

    /// Each stop at its source: a key's press, the tray's Hide and Arrange,
    /// Settings' Hide and Arrange, the cover watch's park, and quitting
    /// before the state is saved.
    #[test]
    fn every_stop_is_called_where_it_happens() {
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        let body = |src: &str, sig: &str| -> String {
            let at = src.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_owned()
        };
        let keys = body(&lib, "fn on_shortcut(");
        assert!(
            keys.contains("if let Some(why) = tour_host::stop_for_hotkey(id).filter(|_| pressed) {\n            tour_host::stop(app, why);"),
            "{keys}"
        );
        assert!(keys.find("tour_host::stop(").unwrap() < keys.find("if id == hotkeys::PROMPT").unwrap(), "before the key's own work");
        let leave = body(&lib, "fn leave(");
        assert!(leave.find("tour_host::stop(app, Stop::Quit);").unwrap() < leave.find("avatar_state::save_now(app);").unwrap(), "{leave}");
        let parked = body(&lib, "async fn set_parked(");
        assert!(parked.contains("if on {\n        tour_host::stop(&app, Stop::Hide);"), "{parked}");
        let mode = body(&lib, "async fn set_avatar_mode(");
        assert!(mode.contains("if req == ModeRequest::Arrange {\n        tour_host::stop(&app, Stop::Arrange);"), "{mode}");
        let tray = include_str!("tray.rs").replace("\r\n", "\n");
        assert!(tray.contains("        HIDE => {\n            crate::tour_host::stop(app, crate::tour::Stop::Hide);\n            overlay_windows::set_parked(app, true);"));
        assert!(tray.contains("        ARRANGE => {\n            crate::tour_host::stop(app, crate::tour::Stop::Arrange);\n"));
        let windows = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        assert!(windows.contains("let _ = step(app, Input::Destroyed);\n            // A tour on has no page to play it now (plan 20).\n            crate::tour_host::stop(app, crate::tour::Stop::Window);"));
        let own = include_str!("tour_host.rs").replace("\r\n", "\n");
        let gone = body(&own, "pub fn gone(");
        let order = ["let was_parked = crate::overlay_windows::status(app).parked;", "crate::overlay_windows::set_parked(app, true);", "step(app, Input::Hidden);", "if was_parked {\n        emit(app, STAY_EVENT, ());"];
        let at: Vec<usize> = order.iter().map(|s| gone.find(s).unwrap_or_else(|| panic!("{s}"))).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{gone}");
        assert!(body(&own, "pub fn step(").contains("if !crate::quitting() {\n            SHOWING.store(core.keeps_hidden(), Ordering::SeqCst);"));
        let cover = include_str!("cover.rs").replace("\r\n", "\n");
        assert!(cover.contains("Some(true) => {\n                        crate::tour_host::stop(&app, crate::tour::Stop::Fullscreen);"));
        let saved = include_str!("avatar_state.rs").replace("\r\n", "\n");
        assert!(saved.contains("let owner_parked = crate::overlay_windows::owner_parked(app) || crate::tour_host::showing_him();"));
    }
}
