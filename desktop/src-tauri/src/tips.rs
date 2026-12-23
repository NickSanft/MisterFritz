//! What he tells once, in his bubble. The ways to reach him (plan 22, R7),
//! each for something the person did: a lone click on him, which does
//! nothing by the owner's own decision (PR 5), gets the ways that do; and
//! Hide Fritz from his menu gets the way to have him back, said before he
//! goes. And that he is a newer version than he was (R31), the one thing
//! here that comes by itself, a little after that version's first start.
//!
//! His page has the words, and says whether it showed them (tips.ts): not
//! over a reply, on the tour, or while he is to be quiet, when the tip waits
//! for the next time. Shown, or known already (a double-click on him, his key
//! to hide him), it is never told again (`tips` in the settings, and
//! `updates.told`).
//!
//! That first Hide takes a few seconds, for the words are in his window. A
//! second Hide, or his key, hides him at once; Arrange has him stay.

use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use serde::Serialize;
use tauri::{AppHandle, Emitter};

use crate::{hotkeys, overlay_windows, settings, updates, OVERLAY_LABEL};

/// Sent to the avatar's page with an [`Offer`]; it answers `avatar_tipped`.
pub const TIP_EVENT: &str = "avatar:tip";

/// How long his page is given to say whether it shows the goodbye.
const ANSWER: Duration = Duration::from_secs(1);
/// How long the goodbye stays before he goes: to read it, and no more.
const STAY: Duration = Duration::from_secs(6);
/// How long after his start he says that he is a newer version, and then
/// how long until he tries again, his page having had something else on or
/// he being hidden or quiet.
const SETTLED: Duration = Duration::from_secs(30);
const AGAIN: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tip {
    Click,
    Hide,
    Updated,
}

impl Tip {
    pub const ALL: [Self; 3] = [Self::Click, Self::Hide, Self::Updated];

    /// Its name to his page, and the setting's.
    pub fn name(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::Hide => "hide",
            Self::Updated => "updated",
        }
    }

    /// The action whose key it names (hotkeys.rs's `ACTIONS`), if any.
    pub fn action(self) -> Option<&'static str> {
        match self {
            Self::Click => Some("prompt"),
            Self::Hide => Some("park"),
            Self::Updated => None,
        }
    }

    fn known(self) -> bool {
        match self {
            Self::Click => settings::peek(|s| s.tips.click),
            Self::Hide => settings::peek(|s| s.tips.hide),
            // From the first offer on, he was here before.
            Self::Updated => !updates::to_tell(true),
        }
    }
}

/// A tip for his page to show, and the key it names, if that is bound.
#[derive(Debug, Clone, Serialize)]
pub struct Offer {
    pub tip: &'static str,
    pub key: Option<String>,
}

/// Offer it, if he is where it would be seen. Whether it was.
fn offer(app: &AppHandle, tip: Tip) -> bool {
    let s = overlay_windows::status(app);
    if !s.open || s.parked || overlay_windows::arranging(app) {
        return false;
    }
    let key = tip.action().and_then(|action| hotkeys::bound_now().remove(action)).flatten();
    match app.emit_to(OVERLAY_LABEL, TIP_EVENT, Offer { tip: tip.name(), key }) {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(error = %e, tip = tip.name(), "couldn't offer his page a tip");
            false
        }
    }
}

/// It was told, or is known: never again. Kept off this thread, as saving
/// writes to the disk.
pub fn learn(app: &AppHandle, tip: Tip) {
    if tip.known() {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || {
        if tip == Tip::Updated {
            return updates::told();
        }
        if let Err(e) = crate::change_setting(&app, &format!("tips.{}", tip.name()), serde_json::json!(true)) {
            tracing::warn!(error = %e, tip = tip.name(), "couldn't keep that a tip was told");
        }
    });
}

/// At start: if he is a newer version than he was, he says so once, when
/// his page can show it. `before` is whether he was here already; one only
/// just installed has nothing to tell.
pub fn updated(app: &AppHandle, before: bool) {
    let tells = updates::to_tell(before);
    let app = app.clone();
    let spawned = std::thread::Builder::new().name("updated".into()).spawn(move || {
        if !tells {
            return updates::told();
        }
        std::thread::sleep(SETTLED);
        while !Tip::Updated.known() {
            offer(&app, Tip::Updated);
            std::thread::sleep(AGAIN);
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't wait to say that he is a newer version");
    }
}

/// A click on him, and no second (hook.rs). With the prompt open, they have
/// found the way already.
pub fn clicked(app: &AppHandle) {
    if !Tip::Click.known() && !crate::prompt::is_open() {
        offer(app, Tip::Click);
    }
}

/// His page's answer to an offer: whether it showed the tip.
pub fn answered(app: &AppHandle, tip: &str, shown: bool) -> Result<(), String> {
    let tip = Tip::ALL.into_iter().find(|t| t.name() == tip).ok_or("there is no such tip")?;
    tracing::info!(tip = tip.name(), shown, "a tip was offered");
    if GOODBYE.told(tip, shown) {
        learn(app, tip);
    }
    Ok(())
}

/// The goodbye on now, if one is, and his page's answer to it.
#[derive(Default)]
struct Going {
    last: u64,
    on: Option<u64>,
    shown: Option<bool>,
}

struct Goodbye {
    going: Mutex<Going>,
    changed: Condvar,
}

static GOODBYE: Goodbye = Goodbye::new();

impl Goodbye {
    const fn new() -> Self {
        Self { going: Mutex::new(Going { last: 0, on: None, shown: None }), changed: Condvar::new() }
    }

    fn with<T>(&self, f: impl FnOnce(&mut Going) -> T) -> T {
        let out = f(&mut self.going.lock().unwrap_or_else(PoisonError::into_inner));
        self.changed.notify_all();
        out
    }

    /// Begin one: its number, or None while another is on.
    fn begin(&self) -> Option<u64> {
        self.with(|g| {
            if g.on.is_some() {
                return None;
            }
            g.last += 1;
            (g.on, g.shown) = (Some(g.last), None);
            g.on
        })
    }

    /// Whether there is one on for it to answer.
    fn answered(&self, shown: bool) -> bool {
        self.with(|g| {
            g.shown = Some(shown);
            g.on.is_some()
        })
    }

    /// His page's answer about `tip`: whether the owner was told it. A
    /// goodbye he went without, his page being slow, wasn't seen.
    fn told(&self, tip: Tip, shown: bool) -> bool {
        match tip {
            Tip::Click | Tip::Updated => shown,
            Tip::Hide => self.answered(shown) && shown,
        }
    }

    fn is_on(&self) -> bool {
        self.with(|g| g.on.is_some())
    }

    /// He was hidden, shown or arranged meanwhile: there is none on any more.
    fn over(&self) {
        self.with(|g| g.on = None);
    }

    /// Wait goodbye `n` out: until its words have had their time, or won't
    /// be shown. Whether he is to go now, which he isn't if it is over.
    fn wait(&self, n: u64, answer: Duration, stay: Duration) -> bool {
        let g = self.going.lock().unwrap_or_else(PoisonError::into_inner);
        let (mut g, _) = self
            .changed
            .wait_timeout_while(g, answer, |g| g.on == Some(n) && g.shown.is_none())
            .unwrap_or_else(PoisonError::into_inner);
        if g.on == Some(n) && g.shown == Some(true) {
            (g, _) = self
                .changed
                .wait_timeout_while(g, stay, |g| g.on == Some(n))
                .unwrap_or_else(PoisonError::into_inner);
        }
        let his = g.on == Some(n);
        if his {
            g.on = None;
        }
        his
    }
}

/// Hide Fritz, from his menu: at once, or after his goodbye the first time.
pub fn hide(app: &AppHandle) {
    let begun = if Tip::Hide.known() { None } else { GOODBYE.begin() };
    if let Some(n) = begun.filter(|_| offer(app, Tip::Hide)) {
        let h = app.clone();
        let spawned = std::thread::Builder::new().name("goodbye".into()).spawn(move || {
            if GOODBYE.wait(n, ANSWER, STAY) && !crate::quitting() && !overlay_windows::arranging(&h) {
                overlay_windows::set_parked(&h, true);
                crate::tray::refresh(&h);
            }
        });
        match spawned {
            Ok(_) => return,
            Err(e) => tracing::warn!(error = %e, "couldn't wait for his goodbye"),
        }
    }
    overlay_windows::set_parked(app, true);
}

/// He is hidden, shown or arranged as the owner asked, or gives a tour
/// (`overlay_windows::set_parked` and `set_mode`, `tour_host::start`): no
/// goodbye is on any more.
pub fn settled() {
    GOODBYE.over();
}

/// He is saying his goodbye: hidden, to the state file.
pub fn going() -> bool {
    GOODBYE.is_on()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    const LONG: Duration = Duration::from_secs(20);
    const SHORT: Duration = Duration::from_millis(50);

    /// The wait on goodbye `n`, on a thread of its own: whether he goes.
    fn waits(g: &Arc<Goodbye>, n: u64, answer: Duration, stay: Duration) -> thread::JoinHandle<bool> {
        let g = g.clone();
        thread::spawn(move || g.wait(n, answer, stay))
    }

    #[test]
    fn he_goes_once_his_goodbye_has_had_its_time() {
        let g = Arc::new(Goodbye::new());
        let n = g.begin().unwrap();
        let goes = waits(&g, n, LONG, Duration::from_millis(200));
        let began = Instant::now();
        assert!(g.answered(true), "it is on");
        assert!(goes.join().unwrap());
        assert!(began.elapsed() >= Duration::from_millis(190), "{:?}", began.elapsed());
        assert!(!g.answered(true), "an answer once he has gone: it wasn't seen");
        // It is over; and that it was shown is no answer to the next, whose
        // page never answers.
        let n = g.begin().expect("it is over");
        let began = Instant::now();
        assert!(g.wait(n, SHORT, LONG));
        assert!(began.elapsed() < LONG, "{:?}", began.elapsed());
    }

    #[test]
    fn he_goes_at_once_when_it_isnt_shown() {
        let g = Arc::new(Goodbye::new());
        let n = g.begin().unwrap();
        let goes = waits(&g, n, LONG, LONG);
        let began = Instant::now();
        g.answered(false);
        assert!(goes.join().unwrap());
        assert!(began.elapsed() < LONG);
        // Nor does he wait for a page that never answers; an answer to the
        // one before is none to this.
        let n = g.begin().unwrap();
        assert!(g.wait(n, SHORT, LONG));
    }

    /// Hidden or shown some other way meanwhile, that stands.
    #[test]
    fn what_the_owner_does_meanwhile_stands() {
        for answered in [false, true] {
            let g = Arc::new(Goodbye::new());
            let n = g.begin().unwrap();
            if answered {
                g.answered(true);
            }
            let goes = waits(&g, n, LONG, LONG);
            assert_eq!(g.begin(), None, "one at a time");
            g.over();
            assert!(!goes.join().unwrap());
            // And one begun since isn't taken for it.
            let next = g.begin().unwrap();
            assert!(!g.wait(n, LONG, LONG));
            assert_eq!(g.with(|g| g.on), Some(next));
        }
    }

    /// A click's tip is told whether or not a goodbye is on, and is no
    /// answer to one; his goodbye only while it is on.
    #[test]
    fn a_tip_is_told_when_it_was_seen() {
        let g = Goodbye::new();
        assert!(!g.is_on());
        assert!(g.told(Tip::Click, true) && g.told(Tip::Updated, true));
        assert!(!g.told(Tip::Click, false) && !g.told(Tip::Updated, false));
        assert!(!g.told(Tip::Hide, true), "he had gone");
        let n = g.begin().unwrap();
        assert!(g.is_on());
        assert!(g.told(Tip::Click, true));
        assert_eq!(g.with(|g| g.shown), None, "no answer about his goodbye");
        assert!(!g.told(Tip::Hide, false));
        assert!(g.told(Tip::Hide, true));
        assert!(g.wait(n, SHORT, SHORT));
        assert!(!g.is_on());
    }

    #[test]
    fn a_tip_names_a_key_and_a_setting_there_is() {
        for tip in [Tip::Click, Tip::Hide] {
            assert!(hotkeys::id_for(tip.action().unwrap()).is_some(), "{tip:?}");
            let told = settings::with_value(&settings::Settings::default(), &format!("tips.{}", tip.name()), true.into()).unwrap();
            assert_eq!((told.tips.click, told.tips.hide), (tip == Tip::Click, tip == Tip::Hide));
        }
        assert_eq!(Tip::Updated.action(), None);
        assert!(Tip::Updated.known(), "this copy has nothing to tell of itself");
        let names = Tip::ALL.map(Tip::name);
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(fixture["tips"], serde_json::json!(names));
        let sample = Offer { tip: Tip::Click.name(), key: Some("Ctrl+Alt+F".into()) };
        assert_eq!(fixture["tipSample"], serde_json::to_value(sample).unwrap());
    }

    /// Where each begins: the menu's Hide alone says goodbye, his key and a
    /// double-click show the tip is known, and any Hide or Show ends one.
    #[test]
    fn each_is_for_what_the_owner_did() {
        let of = |src: &str, sig: &str| {
            let src = src.replace("\r\n", "\n");
            let from = &src[src.find(sig).unwrap_or_else(|| panic!("no {sig}"))..];
            from[..from.find("\n}\n").unwrap()].to_owned()
        };
        let keys = of(include_str!("lib.rs"), "fn on_shortcut(");
        assert!(keys.contains("overlay_windows::set_parked(app, true);\n                    tips::learn(app, tips::Tip::Hide);"), "{keys}");
        let acts = of(include_str!("hook.rs"), "fn act(");
        assert!(acts.contains("ToPrompt::Open => {\n            crate::tips::learn(app, crate::tips::Tip::Click);\n"), "{acts}");
        let parks = of(include_str!("overlay_windows.rs"), "pub fn set_parked(");
        assert!(parks.contains("{\n    crate::tips::settled();\n"), "{parks}");
        let arranges = of(include_str!("overlay_windows.rs"), "pub fn set_mode(");
        assert!(arranges.contains("    crate::tips::settled();\n    step(app, Input::Mode(req))"), "{arranges}");
        let tours = of(include_str!("tour_host.rs"), "pub fn start(");
        assert!(tours.contains("    crate::tips::settled();\n    let input = if carry_on {"), "{tours}");
        let here = include_str!("tips.rs");
        assert!(of(here, "pub fn clicked(").contains("!Tip::Click.known() && !crate::prompt::is_open()"));
        assert!(of(here, "pub fn answered(").contains("if GOODBYE.told(tip, shown) {\n        learn(app, tip);"));
        assert!(of(here, "pub fn going(").ends_with("{\n    GOODBYE.is_on()"));
        let menu = of(include_str!("tray.rs"), "fn on_menu_item(");
        assert!(menu.contains("crate::tips::hide(app);"));
        // And that he is a newer version, at his start, unless this is the
        // first of him here.
        let start = of(include_str!("lib.rs"), "pub fn run(");
        assert!(start.contains("tips::updated(&handle, has_token && !halfway);"), "{start}");
        assert!(of(here, "pub fn updated(").contains("if !tells {\n            return updates::told();\n        }\n        std::thread::sleep(SETTLED);\n        while !Tip::Updated.known() {"));
        for (name, src) in crate::keyboard::tests::SOURCES {
            let code = src.split("#[cfg(test)]").next().unwrap();
            assert_eq!(code.contains("tips::hide("), name == "tray", "{name}");
            assert_eq!(code.contains("tips::clicked("), name == "hook", "{name}");
        }
    }
}
