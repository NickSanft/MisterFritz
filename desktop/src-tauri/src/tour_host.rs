//! The tour carried out (plans/20-demo-tour.md, T2 and T3): `tour.rs`'s pure
//! [`TourCore`], on the real windows. One tour at a time, for the whole
//! app.
//!
//! - **Started** from Settings › Fritz's *Give a tour*, or the first run's
//!   *Show me* (plan 20, T5), only while his window is up, locked, not at a
//!   card, and not stood aside for a fullscreen app.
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
//! - **Carried on** (plan 22, R30): where the last one stopped, and why, is
//!   told Settings alone ([`LEFT_EVENT`], numbered as the panel's status
//!   is), before it is brought back, so its row offers to carry on.
//! - **The study** (T4; study.rs): each step is handed the cards it rings
//!   that are on show on the primary monitor's scene, by the hop's own test,
//!   so none another window covers, or why none is; his page says which it
//!   rings as it goes (`avatar_tour_shows`), and the scene rings each in
//!   turn (`wallpaper:spotlight`), the panel showing its caption.
//! - **What it can't show** (plan 22, R30): why, for the panel to say
//!   ([`Why`]), and to be tried again from its start; and how long the step
//!   lasts, for the panel's line. Both by way of his page, which knows when
//!   his hop was refused.
//! - **Elsewhere** (T4): which of his other places are on, read as a tour
//!   starts from his brain's own settings, only when Fritz runs his brain
//!   (`brain.hosted`); a brain the person runs is theirs, and its places
//!   are named without a mark. Never a token, a password or an id: on or
//!   not, no more.
//!
//! Nothing of his lines is logged: only that a step began, and why the
//! tour stopped.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

use crate::overlay_machine::{Mode, OverlayStatus, PhaseName, HOTKEY_ARRANGE, OVERLAY_LABEL};
use crate::tour::{self, Effect, Input, Left, Phase, Stop, TourCore};
use crate::visit::Why;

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
/// To Settings: where the last tour stopped, as that changes and as each
/// ends. Payload: [`LeftStatus`].
pub const LEFT_EVENT: &str = "tour:left";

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
    /// turn: none for a step with none.
    pub cards: Vec<String>,
    /// Why none of a step's cards is on show, if none is.
    pub unseen: Option<Why>,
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
    /// The step's turn: the panel times each from its start.
    pub turn: u32,
    pub paused: bool,
    /// `tour.spoken`: the sound toggle.
    pub spoken: bool,
    /// The card rung now, and why the step falls back, if it does (T4).
    pub card: Option<&'static str>,
    pub fallback: Option<Why>,
    /// How long the step lasts, in milliseconds; 0 until that is known.
    pub lasts_ms: u32,
    /// Which of his other places are on, as the tour began; none when
    /// that isn't Fritz's to know.
    pub places_on: Option<Vec<&'static str>>,
}

/// Where the last tour stopped, and why, for Settings: none with nothing to
/// carry on. `seq` is the tour's count as it stood, so the newest wins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LeftStatus {
    pub seq: u64,
    pub left: Option<Left>,
}

/// As the tour `core` has it, its lock held.
fn left_of(core: &TourCore) -> LeftStatus {
    LeftStatus { seq: SEQ.load(Ordering::SeqCst), left: core.left() }
}

fn panel_of(s: tour::TourStatus, seq: u64, spoken: bool, places_on: Option<Vec<&'static str>>) -> PanelStatus {
    PanelStatus {
        seq,
        phase: s.phase,
        step: s.step,
        steps: s.steps,
        turn: s.turn,
        paused: s.paused,
        spoken,
        card: s.card,
        fallback: s.fallback,
        lasts_ms: s.lasts_ms,
        places_on,
    }
}

/// `s` as a change: numbered after every status before it.
fn numbered(s: tour::TourStatus, spoken: bool) -> PanelStatus {
    panel_of(s, SEQ.fetch_add(1, Ordering::SeqCst) + 1, spoken, places().clone())
}

/// His other places, by the script's names, in its order.
pub const PLACES: [&str; 4] = ["discord", "web", "gw2", "google"];

/// Which of his places are on, as the tour began.
static PLACES_ON: Mutex<Option<Vec<&'static str>>> = Mutex::new(None);

fn places() -> std::sync::MutexGuard<'static, Option<Vec<&'static str>>> {
    PLACES_ON.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A switch of his settings `env` that is on, as his brain reads it
/// (fritz_utils.py: `1`, `true` or `yes`, any case; an unquoted value's
/// spaces are dropped as it is read, a quoted one's kept).
fn switched_on(env: &str, name: &str) -> bool {
    crate::env_file::get(env, name).is_some_and(|v| ["1", "true", "yes"].contains(&v.to_lowercase().as_str()))
}

/// Which of his places his settings `env` have on, `discord` whether his
/// bot has a token: the web chat with a password for it, Guild Wars 2 and
/// Google with their switches. Pure.
fn places_on(env: &str, discord: bool) -> Vec<&'static str> {
    let web = crate::env_file::get(env, "CHAT_PASSWORD").is_some_and(|p| !p.is_empty());
    let on = [discord, web, switched_on(env, "GW2_ENABLED"), switched_on(env, "GOOGLE_MCP_ENABLED")];
    PLACES.into_iter().zip(on).filter_map(|(p, on)| on.then_some(p)).collect()
}

/// Which of his places are on now: his own brain's settings, read only
/// when he runs it.
fn places_now() -> Option<Vec<&'static str>> {
    if !crate::settings::get().brain.hosted {
        return None;
    }
    let home = crate::brain_host::home();
    let env = crate::env_file::read(&home).unwrap_or_default();
    let discord = matches!(crate::secrets::discord(&home), crate::secrets::Discord::Token(_));
    Some(places_on(&env, discord))
}

/// The panel's buttons and keys, by the names its page gives them: `go`,
/// its dots' and Try again's, with the step to go to, the others with none.
pub fn press_input(what: &str, step: Option<usize>) -> Option<Input> {
    match (what, step) {
        ("next", None) => Some(Input::Next),
        ("back", None) => Some(Input::Back),
        ("pause", None) => Some(Input::Pause),
        ("resume", None) => Some(Input::Resume),
        ("stop", None) => Some(Input::Stop(Stop::Panel)),
        ("go", Some(n)) => Some(Input::GoTo(n)),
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
/// Held while a tour is given, from reading whether he is hidden to its
/// first step, and while he is hidden after one: each finds the other done or
/// not begun, so a tour given as he goes never runs with him out of sight.
/// What is done under it posts to the main thread, and never waits for it.
static GIVING: Mutex<()> = Mutex::new(());
/// The panel's status count, grown under the tour's lock.
static SEQ: AtomicU64 = AtomicU64::new(0);

/// Whether the state file should keep him hidden though he is shown: the
/// tour shows him, or is hiding him again.
pub fn showing_him() -> bool {
    SHOWING.load(Ordering::SeqCst)
}

/// Give a tour, from Settings: from its start, or from where the last one
/// stopped.
pub fn start(app: &AppHandle, carry_on: bool) -> Result<(), String> {
    let settings_open = app
        .get_webview_window(crate::CONTROL_LABEL)
        .is_some_and(|w| w.is_visible().unwrap_or(false) && !w.is_minimized().unwrap_or(true));
    // Read only for a tour about to begin, never under the tour's lock.
    if matches!(lock().phase(), Phase::Idle | Phase::Ending) {
        *places() = places_now();
    }
    let _giving = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    let s = crate::overlay_windows::status(app);
    let hidden = may_start(&s, crate::overlay_windows::stood_aside(app)).map_err(str::to_owned)?;
    crate::tips::settled();
    let input = if carry_on { Input::CarryOn { hidden, settings_open } } else { Input::Start { hidden, settings_open } };
    if !step(app, input) {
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
    let _giving = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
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
    let (effects, panel, left, queued) = {
        let mut core = lock();
        let (before, was, was_on) = (core.status(), core.left(), core.is_on());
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
        // Numbered as the panel's is: it changes only as that does. Told as a
        // tour ends though there is nothing left of it, so Settings knows
        // none is on now.
        let left = (core.left() != was || (was_on && !core.is_on())).then(|| left_of(&core));
        (out, panel, left, queued)
    };
    // Before Settings is brought back: its row has it as it shows.
    if let Some(l) = left {
        if let Err(e) = app.emit_to(crate::CONTROL_LABEL, LEFT_EVENT, l) {
            tracing::warn!(error = %e, "the tour couldn't tell Settings where it stopped");
        }
    }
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
    panel_of(core.status(), SEQ.load(Ordering::SeqCst), crate::settings::get().tour.spoken, places().clone())
}

/// Where the last tour stopped, for Settings as it asks.
pub fn left_status() -> LeftStatus {
    left_of(&lock())
}

/// A press of the panel's: `what` is one of `press_input`'s names.
pub fn press(app: &AppHandle, what: &str, at: Option<usize>) -> Result<(), String> {
    let input = press_input(what, at).ok_or_else(|| format!("the tour's panel has no {what:?} to {at:?}"))?;
    step(app, input);
    Ok(())
}

/// What his page says step turn `turn` shows now: the card it rings, by
/// its name, why it falls back, if it does, and how long it lasts.
pub fn shows(app: &AppHandle, turn: u32, card: Option<&str>, fallback: Option<Why>, lasts_ms: u32) -> Result<(), String> {
    let card = match card {
        None => None,
        Some(c) => Some(crate::study::card_named(c).ok_or_else(|| format!("there is no card {c:?}"))?),
    };
    step(app, Input::Shows { turn, card, fallback, lasts_ms });
    Ok(())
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
            match tour::steps().get(step).filter(|s| !s.cards.is_empty()) {
                None => perform(app, step, turn, paused, Ok(Vec::new())),
                // Which of its cards are on show is looked at once the
                // panel's part is done: a tour carried on from here has only
                // just put Settings away, and it lies over them till then.
                // The tour may have moved on, or been held, meanwhile. (On
                // the main thread, so what it emits after goes out after.)
                Some(spec) => {
                    let h = app.clone();
                    crate::tour_panel::once_carried(app, move || {
                        let cards = crate::study::shown(&h, &spec.cards);
                        let held = lock().in_hand(turn);
                        if let Some(paused) = held {
                            perform(&h, step, turn, paused, cards);
                        }
                    });
                }
            }
        }
        Effect::Spotlight(card) => crate::study::ring(app, card),
        Effect::Pause => emit(app, PAUSE_EVENT, ()),
        Effect::Resume => emit(app, RESUME_EVENT, ()),
        Effect::Halt(why) => {
            tracing::info!(why = ?why, "the tour stopped");
            emit(app, HALT_EVENT, HaltPayload { why });
        }
        // Queued for the panel as the tour stepped (`tour_panel::queue`).
        Effect::OpenPanel | Effect::ClosePanel | Effect::HideSettings | Effect::RestoreSettings | Effect::GrowPanel(_) => {}
    }
}

/// Step `step` handed to his page, with the cards it is to ring, or why
/// none of them can be.
fn perform(app: &AppHandle, step: usize, turn: u32, paused: bool, seen: Result<Vec<String>, Why>) {
    let (cards, unseen) = seen.map_or_else(|why| (Vec::new(), Some(why)), |cards| (cards, None));
    let s = crate::settings::get();
    emit(app, STEP_EVENT, StepPayload { step, turn, paused, spoken: s.tour.spoken, keys: keys_of(&s.hotkeys), cards, unseen });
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
            ("tourLeft", LEFT_EVENT),
        ] {
            assert_eq!(e[key], name, "{key}");
        }
        let status = TourCore::new(13).status();
        assert_eq!(serde_json::to_value(panel_of(status, 4, false, None)).unwrap(), f["tourPanelSample"]);
        let presses: Vec<&str> = f["tourPresses"].as_array().unwrap().iter().map(|p| p.as_str().unwrap()).collect();
        for p in &presses {
            assert!(press_input(p, (*p == "go").then_some(3)).is_some(), "{p}");
        }
        assert_eq!(presses, ["next", "back", "pause", "resume", "stop", "go"]);
        let keys = Keys { prompt: Some("Ctrl+Alt+F".into()), ptt: None };
        let step = StepPayload { step: 7, turn: 5, paused: true, spoken: true, keys, cards: vec!["clock".into(), "desk".into()], unseen: None };
        assert_eq!(serde_json::to_value(&step).unwrap(), f["tourStepSample"]);
        let none = StepPayload { cards: Vec::new(), unseen: Some(Why::Covered), ..step };
        assert_eq!(serde_json::to_value(&none).unwrap()["unseen"], "covered");
        assert_eq!(serde_json::to_value(HaltPayload { why: Stop::PushToTalk }).unwrap(), json!({"why": "pushToTalk"}));
        let left = |left| serde_json::to_value(LeftStatus { seq: 9, left }).unwrap();
        assert_eq!(left(Some(Left { why: Stop::PushToTalk, step: 7 })), f["tourLeftSample"]);
        assert_eq!(left(None), json!({"seq": 9, "left": null}));
    }

    #[test]
    fn the_panels_presses_step_the_tour() {
        assert_eq!(press_input("next", None), Some(Input::Next));
        assert_eq!(press_input("back", None), Some(Input::Back));
        assert_eq!(press_input("pause", None), Some(Input::Pause));
        assert_eq!(press_input("resume", None), Some(Input::Resume));
        assert_eq!(press_input("stop", None), Some(Input::Stop(Stop::Panel)));
        assert_eq!(press_input("go", Some(0)), Some(Input::GoTo(0)));
        assert_eq!(press_input("go", Some(12)), Some(Input::GoTo(12)));
        assert_eq!(press_input("go", None), None, "nowhere to go");
        for other in ["", "Next", "finish", "start", " stop"] {
            assert_eq!(press_input(other, None), None, "{other:?}");
        }
        assert_eq!(press_input("next", Some(3)), None);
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
        let locked = &step[step.find("let mut core = lock();").unwrap()..step.find("(out, panel, left, queued)").unwrap()];
        assert!(locked.contains("let queued = crate::tour_panel::queue(&out);"), "{step}");
        // Told whenever it changed: a step, or what the step shows.
        assert!(locked.contains("let (before, was, was_on) = (core.status(), core.left(), core.is_on());\n        let out = core.step(input);"), "{step}");
        assert!(locked.contains("let changed = !out.is_empty() || core.status() != before;\n        let panel = changed.then(|| numbered(core.status(), crate::settings::get().tour.spoken));"), "{step}");
        // Where it stopped: numbered after the panel's, and told Settings
        // alone, before it is brought back.
        let numbered = locked.find("let panel = changed").unwrap();
        assert!(locked.find("let left = (core.left() != was || (was_on && !core.is_on())).then(|| left_of(&core));").unwrap() > numbered, "{step}");
        let after = &step[step.find("(out, panel, left, queued)").unwrap()..];
        let told = after.find("if let Err(e) = app.emit_to(crate::CONTROL_LABEL, LEFT_EVENT, l) {").unwrap();
        assert!(told < after.find("carry_later(app)").unwrap(), "{step}");
        assert!(after.contains("if queued {\n        crate::tour_panel::carry_later(app);\n    }"), "{step}");
        assert!(after.find("carry(app, e);").unwrap() < after.find("tell_panel(app, &p);").unwrap(), "told once carried");
        assert_eq!(step.matches("settings::get()").count(), 1, "the sound read once, under the lock: {step}");
        let asked = body("pub fn panel_status(");
        assert!(asked.contains("let core = lock();\n    panel_of(core.status(), SEQ.load(Ordering::SeqCst), crate::settings::get().tour.spoken, places().clone())"), "{asked}");
        assert!(body("fn numbered(").contains("panel_of(s, SEQ.fetch_add(1, Ordering::SeqCst) + 1, spoken, places().clone())"));
        let carry = body("fn carry(");
        // A step with cards looks at them once Settings is out of the way,
        // and is handed over only while it is still the one on.
        assert!(carry.contains("match tour::steps().get(step).filter(|s| !s.cards.is_empty()) {\n                None => perform(app, step, turn, paused, Ok(Vec::new())),"), "{carry}");
        assert!(carry.contains(concat!(
            "crate::tour_panel::once_carried(app, move || {\n",
            "                        let cards = crate::study::shown(&h, &spec.cards);\n",
            "                        let held = lock().in_hand(turn);\n",
            "                        if let Some(paused) = held {\n",
            "                            perform(&h, step, turn, paused, cards);",
        )), "{carry}");
        assert_eq!(src.matches("study::shown(").count(), 1, "looked at nowhere sooner");
        assert!(body("fn perform(").contains("let (cards, unseen) = seen.map_or_else(|why| (Vec::new(), Some(why)), |cards| (cards, None));\n    let s = crate::settings::get();\n    emit(app, STEP_EVENT, StepPayload { step, turn, paused, spoken: s.tour.spoken, keys: keys_of(&s.hotkeys), cards, unseen });"));
        // A tour given as he goes: whether he is hidden is read, and the
        // tour begun, with his going over or not begun. What waits for the
        // main thread or reads files comes before.
        let held = "    let _giving = GIVING.lock().unwrap_or_else(PoisonError::into_inner);\n    ";
        assert!(body("pub fn gone(").contains(&format!("{{\n{held}if lock().phase() != Phase::Ending {{")));
        let given = body("pub fn start(");
        let at = given.find(&format!("{held}let s = crate::overlay_windows::status(app);\n")).unwrap_or_else(|| panic!("{given}"));
        for before in ["is_visible()", "is_minimized()", "places_now()"] {
            assert!(given.find(before).unwrap() < at, "{before}: {given}");
        }
        assert!(given.find("if !step(app, input)").unwrap() > at, "{given}");
        // Where it stopped, numbered as the tour stands.
        assert!(body("fn left_of(").contains("LeftStatus { seq: SEQ.load(Ordering::SeqCst), left: core.left() }"));
        assert!(body("pub fn left_status(").contains("left_of(&lock())"));
        // Each card rung where it is now, on the primary's scene.
        assert!(carry.contains("Effect::Spotlight(card) => crate::study::ring(app, card),"), "{carry}");
        let sound = body("pub fn sound_set(");
        assert!(sound.contains("let core = lock();\n        numbered(core.status(), crate::settings::get().tour.spoken)\n    };\n    emit(app, SOUND_EVENT, p.spoken);\n    tell_panel(app, &p);"), "{sound}");
        let start = body("pub fn start(");
        assert!(start.contains(".is_some_and(|w| w.is_visible().unwrap_or(false) && !w.is_minimized().unwrap_or(true));\n    // Read only for a tour about to begin"), "{start}");
        assert!(body("fn tell_panel(").contains("app.emit_to(crate::tour_panel::LABEL, PANEL_EVENT, p)"));
    }

    /// Which of his places are on, from his settings as his brain reads
    /// them; nothing of their values goes further.
    #[test]
    fn his_places_are_on_as_his_settings_say() {
        assert_eq!(places_on("", false), Vec::<&str>::new());
        assert_eq!(places_on("", true), ["discord"]);
        let all = "CHAT_PASSWORD=x\nGW2_ENABLED=Yes\nGOOGLE_MCP_ENABLED=1\n";
        assert_eq!(places_on(all, true), PLACES);
        assert_eq!(places_on("GW2_ENABLED=true\n", false), ["gw2"]);
        assert_eq!(places_on("GOOGLE_MCP_ENABLED=TRUE\n", false), ["google"]);
        assert_eq!(places_on("CHAT_PASSWORD=secret\n", false), ["web"]);
        for off in ["CHAT_PASSWORD=\n", "CHAT_PASSWORD=  \n", "GW2_ENABLED=on\n", "GW2_ENABLED=0\n", "GOOGLE_MCP_ENABLED=false\n", "# GW2_ENABLED=1\n"] {
            assert_eq!(places_on(off, false), Vec::<&str>::new(), "{off:?}");
        }
        // As his brain reads them: an unquoted value's spaces dropped, a
        // quoted one's kept (a password of spaces is one).
        assert_eq!(places_on("GW2_ENABLED= yes \nCHAT_PASSWORD=\"  \"\n", false), ["web", "gw2"]);
        assert_eq!(places_on("GW2_ENABLED=\" yes\"\n", false), Vec::<&str>::new());
        // The last that counts, as his brain reads it.
        assert_eq!(places_on("GW2_ENABLED=1\nGW2_ENABLED=no\n", false), Vec::<&str>::new());
        // His places are the script's, in its order.
        let script: Vec<&str> = tour::steps().iter().flat_map(|s| s.places.iter().map(String::as_str)).collect();
        assert_eq!(script, PLACES);
        // Read only when he runs his brain, as a tour starts, and only while
        // none is on.
        let src = include_str!("tour_host.rs").replace("\r\n", "\n");
        let now = &src[src.find("fn places_now(").unwrap()..];
        assert!(now.contains("if !crate::settings::get().brain.hosted {\n        return None;\n    }"), "{now}");
        let start = &src[src.find("pub fn start(").unwrap()..];
        let start = &start[..start.find("\n}\n").unwrap()];
        assert!(start.contains("if matches!(lock().phase(), Phase::Idle | Phase::Ending) {\n        *places() = places_now();\n    }\n    let _giving = GIVING.lock().unwrap_or_else(PoisonError::into_inner);\n    let s = crate::overlay_windows::status(app);\n    let hidden = may_start(&s, crate::overlay_windows::stood_aside(app)).map_err(str::to_owned)?;\n    crate::tips::settled();\n    let input = if carry_on { Input::CarryOn { hidden, settings_open } } else { Input::Start { hidden, settings_open } };\n    if !step(app, input) {"), "{start}");
    }

    /// The panel hears the card rung, the fallback and the step's length as
    /// the tour has them.
    #[test]
    fn the_panel_hears_what_the_step_shows() {
        let s = tour::TourStatus { phase: "step", step: Some(7), steps: 13, turn: 4, paused: true, card: Some("desk"), fallback: Some(Why::Off), lasts_ms: 6400 };
        let json = serde_json::to_value(panel_of(s, 9, true, None)).unwrap();
        assert_eq!(
            json,
            json!({"seq": 9, "phase": "step", "step": 7, "steps": 13, "turn": 4, "paused": true, "spoken": true, "card": "desk", "fallback": "off", "lastsMs": 6400, "placesOn": null})
        );
        // And his places as the tour began.
        let p = panel_of(TourCore::new(13).status(), 1, false, Some(vec!["web", "gw2"]));
        assert_eq!(p.places_on, Some(vec!["web", "gw2"]));
        assert_eq!(serde_json::to_value(&p).unwrap()["placesOn"], json!(["web", "gw2"]));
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
        assert_eq!(stop_for_hotkey(crate::hotkeys::THROW), None, "push-to-talk has stopped it already");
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
        assert!(tray.contains("        HIDE => {\n            crate::tour_host::stop(app, crate::tour::Stop::Hide);\n            crate::tips::hide(app);"));
        assert!(tray.contains("        ARRANGE => {\n            crate::tour_host::stop(app, crate::tour::Stop::Arrange);\n"));
        // A double-click on him, and his menu's Ask Fritz….
        let prompt = include_str!("prompt.rs").replace("\r\n", "\n");
        assert!(body(&prompt, "pub fn toggle(").contains("crate::tour_host::stop(app, crate::tour::Stop::Summon);"));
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
        assert!(saved.contains("let owner_parked = crate::overlay_windows::owner_parked(app) || crate::tour_host::showing_him() || crate::tips::going();"));
    }
}
