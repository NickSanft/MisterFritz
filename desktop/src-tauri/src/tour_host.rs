//! The tour carried out (plans/20-demo-tour.md, T2): `tour.rs`'s pure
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
//! - The panel, and Settings out of the way and back, are T3's: their
//!   effects do nothing yet.
//!
//! Nothing of his lines is logged: only that a step began, and why the
//! tour stopped.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use serde::Serialize;
use tauri::{AppHandle, Emitter};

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
    /// Said aloud, where his voice is installed (T3's sound toggle sets it;
    /// on until then).
    pub spoken: bool,
    pub keys: Keys,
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
    CORE.get_or_init(|| Mutex::new(TourCore::new(tour::steps().len())))
}

/// The tour shows him though the person has him hidden.
static SHOWING: AtomicBool = AtomicBool::new(false);
/// Which ending a deadline is for: each `HideHim` bumps it.
static ENDING: AtomicU64 = AtomicU64::new(0);

/// Whether the state file should keep him hidden though he is shown: the
/// tour shows him, or is hiding him again.
pub fn showing_him() -> bool {
    SHOWING.load(Ordering::SeqCst)
}

/// Give a tour, from Settings.
pub fn start(app: &AppHandle) -> Result<(), String> {
    let s = crate::overlay_windows::status(app);
    let hidden = may_start(&s, crate::overlay_windows::stood_aside(app)).map_err(str::to_owned)?;
    if !step(app, Input::Start { hidden, settings_open: false }) {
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
    let effects = {
        let mut core = lock();
        let out = core.step(input);
        // Quitting keeps what it was: the state file is saved after it, and
        // his window closing as he quits is no tour's business.
        if !crate::quitting() {
            SHOWING.store(core.keeps_hidden(), Ordering::SeqCst);
        }
        out
    };
    let any = !effects.is_empty();
    for e in effects {
        carry(app, e);
    }
    any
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
            let keys = keys_of(&crate::settings::get().hotkeys);
            emit(app, STEP_EVENT, StepPayload { step, turn, paused, spoken: true, keys });
        }
        Effect::Pause => emit(app, PAUSE_EVENT, ()),
        Effect::Resume => emit(app, RESUME_EVENT, ()),
        Effect::Halt(why) => {
            tracing::info!(why = ?why, "the tour stopped");
            emit(app, HALT_EVENT, HaltPayload { why });
        }
        // T3's.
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
        ] {
            assert_eq!(e[key], name, "{key}");
        }
        let keys = Keys { prompt: Some("Ctrl+Alt+F".into()), ptt: None };
        let step = StepPayload { step: 2, turn: 5, paused: true, spoken: true, keys };
        assert_eq!(serde_json::to_value(&step).unwrap(), f["tourStepSample"]);
        assert_eq!(serde_json::to_value(HaltPayload { why: Stop::PushToTalk }).unwrap(), json!({"why": "pushToTalk"}));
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
