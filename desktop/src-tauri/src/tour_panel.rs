//! The tour's panel (plans/20-demo-tour.md, T3): a small window of its own,
//! declared hidden in tauri.conf.json (`tour`, page `tour.html`), shown
//! while a tour is on and hidden as it ends.
//!
//! - **Where:** on his monitor, beside him and clear of every card where
//!   it can be (`visit::panel_spot`). The cards are the study scene's, on
//!   the primary monitor only, as the hop reads them.
//! - **The keyboard:** the person clicked *Give a tour*, so the panel takes
//!   the keyboard as it opens (`try_foreground`, never tauri's focus call:
//!   `keyboard::tests::the_shell_never_calls_set_focus`), having saved who
//!   had it (`keyboard::return_target`). Closing, it gives the keyboard back
//!   only while it still has it: to Settings, brought back, when Settings
//!   was put away for the tour; else to whoever had it
//!   (`keyboard::hand_back`). Someone gone elsewhere keeps it. His own
//!   window never takes it.
//! - **In order:** the tour's window effects are queued as the tour steps,
//!   under its lock, and carried out on the main thread in that order,
//!   posted (never inline: a stop may come inside a window procedure).
//! - **Up close** (T4): the panel grows to hold his figure
//!   (`UP_CLOSE_SIZE`, never bigger than the work area) and goes back to
//!   its own size after, placed again beside him each time it is shown.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Mutex, PoisonError};

use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, WebviewWindow, WindowEvent};

use crate::keyboard::{self, Keyboard};
use crate::text_size::Text;
use crate::tour::{Effect, Stop};
use crate::windows_ext::{self, Bounds};
use crate::{overlay_windows, settings, visit, wallpaper, widget_layout, workerw};

/// The panel's window, as tauri.conf.json declares it.
pub const LABEL: &str = "tour";
/// Its size in CSS pixels; tauri.conf.json declares the same.
pub const SIZE: (f64, f64) = (360.0, 220.0);
/// Its size for Up close, holding his figure.
pub const UP_CLOSE_SIZE: (f64, f64) = (360.0, 600.0);

/// Whether the panel carries out `e` (the rest is the tour host's).
pub fn is_its(e: &Effect) -> bool {
    matches!(e, Effect::OpenPanel | Effect::ClosePanel | Effect::HideSettings | Effect::RestoreSettings | Effect::GrowPanel(_))
}

/// The panel's size in physical pixels at `scale` (a monitor's DPI / 96,
/// times how much larger its text is: `Text::both`), `big` for Up close.
pub fn size_at(scale: f64, big: bool) -> (i32, i32) {
    #[allow(clippy::cast_possible_truncation)]
    let px = |v: f64| (v * scale).round() as i32;
    let (w, h) = if big { UP_CLOSE_SIZE } else { SIZE };
    (px(w), px(h))
}

/// `size` no wider or taller than `work`. Pure.
fn fitted(size: (i32, i32), work: Bounds) -> (i32, i32) {
    (size.0.min(work.width()).max(1), size.1.min(work.height()).max(1))
}

/// The windows the panel's effects move. A trait so the keyboard's rules
/// are tested without a window.
pub(crate) trait PanelDesk {
    /// The panel's window, or 0.
    fn panel(&self) -> isize;
    /// Place the panel beside him, and show it.
    fn show_panel(&self);
    fn hide_panel(&self);
    /// Settings, shown and not minimised; taking the keyboard is the
    /// caller's. `quietly`, it never takes the keyboard by being shown.
    fn show_settings(&self, quietly: bool);
    fn hide_settings(&self);
    /// The panel at its size for Up close, or its own: placed again where
    /// it is shown.
    fn grow_panel(&self, big: bool);
}

/// Carry out the panel's `effects` in order, `back_to` keeping who had the
/// keyboard as it opened. A close followed by Settings brought back is one:
/// Settings is shown, then given the keyboard if the panel had it, then the
/// panel hidden (the keyboard handed on before the window holding it goes,
/// as the prompt does). The panel without it, Settings comes back quietly:
/// whoever has the keyboard keeps it, his prompt among them (opened by the
/// key that stopped the tour, before this runs).
pub(crate) fn carry_on(effects: &[Effect], k: &impl Keyboard, d: &impl PanelDesk, back_to: &AtomicIsize) {
    let mut i = 0;
    while i < effects.len() {
        match effects[i] {
            Effect::OpenPanel => {
                let ours = d.panel();
                back_to.store(keyboard::return_target(k.foreground(), ours, k), Ordering::SeqCst);
                d.show_panel();
                if !k.try_foreground(ours) {
                    tracing::info!("the tour's panel opened without the keyboard: Windows kept it where it was");
                }
            }
            Effect::HideSettings => d.hide_settings(),
            Effect::ClosePanel => {
                let ours = d.panel();
                let had = ours != 0 && k.foreground() == ours;
                let saved = back_to.swap(0, Ordering::SeqCst);
                if effects.get(i + 1) == Some(&Effect::RestoreSettings) {
                    i += 1;
                    d.show_settings(!had);
                    if had {
                        k.try_foreground(k.settings_window());
                    }
                } else if had {
                    k.try_foreground(keyboard::hand_back(saved, ours, k));
                }
                d.hide_panel();
            }
            // Brought back with no panel closing before it (never, as the
            // tour steps): shown, the keyboard left where it is.
            Effect::RestoreSettings => d.show_settings(true),
            Effect::GrowPanel(big) => d.grow_panel(big),
            _ => {}
        }
        i += 1;
    }
}

/// Who had the keyboard as the panel opened.
static BACK_TO: AtomicIsize = AtomicIsize::new(0);
/// The panel is at its size for Up close.
static BIG: AtomicBool = AtomicBool::new(false);
/// The panel's effects not yet carried out, in the order the tour gave them.
static QUEUE: Mutex<VecDeque<Effect>> = Mutex::new(VecDeque::new());

/// Queue the panel's part of `effects` (under the tour's lock, so they keep
/// the order the tour stepped in). Whether any was its.
pub fn queue<'a>(effects: impl IntoIterator<Item = &'a Effect>) -> bool {
    let mut q = QUEUE.lock().unwrap_or_else(PoisonError::into_inner);
    let before = q.len();
    q.extend(effects.into_iter().filter(|e| is_its(e)).cloned());
    q.len() > before
}

/// Carry out what is queued, on the main thread, posted.
pub fn carry_later(app: &AppHandle) {
    once_carried(app, || {});
}

/// `then`, on the main thread, posted, once all that is queued by then has
/// been carried out: Settings, put away as a tour begins, is out of the way.
pub fn once_carried(app: &AppHandle, then: impl FnOnce() + Send + 'static) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        let h = app.clone();
        let _ = app.run_on_main_thread(move || {
            crate::logs::guard("tour panel", || {
                let effects: Vec<Effect> = QUEUE.lock().unwrap_or_else(PoisonError::into_inner).drain(..).collect();
                if !effects.is_empty() {
                    carry_on(&effects, &keyboard::Desk::of(&h), &Live { app: &h }, &BACK_TO);
                }
                then();
            });
        });
    });
}

/// The panel's window events (the caller checks the label). Main thread.
pub fn on_window_event(app: &AppHandle, event: &WindowEvent) {
    match event {
        // Alt+F4: the tour stops, as the panel's Stop does. A declared
        // window is hidden, never destroyed: it opens for the next tour.
        WindowEvent::CloseRequested { api, .. } => {
            api.prevent_close();
            crate::tour_host::stop(app, Stop::Panel);
        }
        WindowEvent::Destroyed => tracing::debug!("the tour's panel window is gone"),
        _ => {}
    }
}

fn window(app: &AppHandle) -> Option<WebviewWindow> {
    app.get_webview_window(LABEL)
}

/// Its text's size has changed (text_size.rs): placed again at its size
/// for that, if it is up.
pub fn fit(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        crate::logs::guard("tour panel text size", || Live { app: &h }.grow_panel(BIG.load(Ordering::SeqCst)));
    });
}

/// Where the panel goes now, in physical pixels: beside where he stands
/// (where he would, hidden), on his monitor, clear of the cards there.
fn where_to(app: &AppHandle) -> Option<Bounds> {
    let him = overlay_windows::live(app).or_else(crate::first_rect).map(overlay_windows::bounds_of)?;
    let (work, dpi) = windows_ext::work_area_at(him.left + him.width() / 2, him.top + him.height() / 2)
        .or_else(windows_ext::primary_work_area)?;
    let scale = f64::from(dpi.max(48)) / 96.0;
    let size = fitted(size_at(scale * Text::now().both(), BIG.load(Ordering::SeqCst)), work);
    let at = visit::panel_spot(size, him, &cards_on(work), work, scale);
    Some(Bounds { left: at.0, top: at.1, right: at.0 + size.0, bottom: at.1 + size.1 })
}

/// The study scene's cards on the monitor whose work area is `work`: none
/// off the primary, where the scene has no cards the shell can read.
fn cards_on(work: Bounds) -> Vec<Bounds> {
    let Some(primary) = workerw::monitors().into_iter().find(|m| m.primary && m.work == work) else {
        return Vec::new();
    };
    let Some((label, origin)) = wallpaper::primary_scene() else {
        return Vec::new();
    };
    settings::WIDGETS
        .iter()
        .filter_map(|name| widget_layout::card_now(&label, name, origin, primary).ok())
        .collect()
}

/// The panel's window and the control window, for real.
struct Live<'a> {
    app: &'a AppHandle,
}

impl Live<'_> {
    /// Beside him at the size it is to be. On the main thread, where tao's
    /// setters are synchronous. Up to three passes, as the prompt's: a move
    /// onto a monitor of another DPI can resize it as it lands.
    fn place(&self, w: &WebviewWindow) {
        let Some(at) = where_to(self.app) else {
            return;
        };
        let hwnd = self.panel();
        let size = PhysicalSize::new(u32::try_from(at.width()).unwrap_or(1), u32::try_from(at.height()).unwrap_or(1));
        let pos = PhysicalPosition::new(at.left, at.top);
        for _ in 0..3 {
            let _ = w.set_size(size);
            let _ = w.set_position(pos);
            if windows_ext::window_bounds(hwnd) == Some(at) {
                break;
            }
        }
    }
}

impl PanelDesk for Live<'_> {
    fn panel(&self) -> isize {
        window(self.app).and_then(|w| w.hwnd().ok()).map_or(0, |h| h.0 as isize)
    }

    fn show_panel(&self) {
        let Some(w) = window(self.app) else {
            tracing::warn!("there is no tour panel window");
            return;
        };
        self.place(&w);
        let _ = w.show();
    }

    fn hide_panel(&self) {
        if let Some(w) = window(self.app) {
            let _ = w.hide();
        }
    }

    /// Hidden, it is placed as it is next shown.
    fn grow_panel(&self, big: bool) {
        BIG.store(big, Ordering::SeqCst);
        if let Some(w) = window(self.app).filter(|w| w.is_visible().unwrap_or(false)) {
            self.place(&w);
        }
    }

    /// tao's show runs `ShowWindow(SW_MAXIMIZE)` again for a maximised
    /// window, which activates it: shown quietly, it can't be activated
    /// (`WS_EX_NOACTIVATE`, through tao, which keeps its flags in step) until
    /// it is shown.
    fn show_settings(&self, quietly: bool) {
        if let Some(w) = self.app.get_webview_window(crate::CONTROL_LABEL) {
            if quietly {
                let _ = w.set_focusable(false);
            }
            let _ = w.show();
            let _ = w.unminimize();
            if quietly {
                let _ = w.set_focusable(true);
            }
            let _ = self.app.emit_to(crate::CONTROL_LABEL, crate::CONTROL_SHOWN_EVENT, ());
        }
    }

    fn hide_settings(&self) {
        if let Some(w) = self.app.get_webview_window(crate::CONTROL_LABEL) {
            let _ = w.hide();
            crate::settings_away(self.app, true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::cell::RefCell;

    const PANEL: isize = 5;
    const SETTINGS: isize = 30;
    const GAME: isize = 42;
    /// The app beneath, which `next_app_window` answers.
    const BENEATH: isize = 77;

    /// The desktop as the panel's rules see it, every call it is made
    /// written down in order.
    struct Desk {
        fg: RefCell<isize>,
        panel: isize,
        takeable: Vec<isize>,
        /// Windows refuses to hand over the foreground.
        refuses: bool,
        log: RefCell<Vec<String>>,
    }

    fn desk(fg: isize) -> Desk {
        Desk { fg: RefCell::new(fg), panel: PANEL, takeable: vec![PANEL, SETTINGS, GAME, BENEATH], refuses: false, log: RefCell::new(Vec::new()) }
    }

    impl Desk {
        fn note(&self, s: impl Into<String>) {
            self.log.borrow_mut().push(s.into());
        }
        fn log(&self) -> Vec<String> {
            self.log.borrow().clone()
        }
    }

    impl Keyboard for Desk {
        fn foreground(&self) -> isize {
            *self.fg.borrow()
        }
        fn try_foreground(&self, hwnd: isize) -> bool {
            self.note(format!("keyboard to {hwnd}"));
            if self.refuses || hwnd == 0 {
                return false;
            }
            *self.fg.borrow_mut() = hwnd;
            true
        }
        fn can_take_foreground(&self, hwnd: isize) -> bool {
            self.takeable.contains(&hwnd)
        }
        fn owned_by_us(&self, hwnd: isize) -> bool {
            hwnd == PANEL || hwnd == SETTINGS
        }
        fn settings_window(&self) -> isize {
            SETTINGS
        }
        fn said_window(&self) -> isize {
            0
        }
        fn next_app_window(&self, _skip: isize, _also: isize) -> isize {
            BENEATH
        }
    }

    impl PanelDesk for Desk {
        fn panel(&self) -> isize {
            self.panel
        }
        fn show_panel(&self) {
            self.note("panel shown");
        }
        fn hide_panel(&self) {
            self.note("panel hidden");
            if *self.fg.borrow() == PANEL {
                *self.fg.borrow_mut() = BENEATH;
            }
        }
        fn show_settings(&self, quietly: bool) {
            self.note(if quietly { "settings shown quietly" } else { "settings shown" });
        }
        fn hide_settings(&self) {
            self.note("settings hidden");
        }
        fn grow_panel(&self, big: bool) {
            self.note(if big { "panel grown" } else { "panel at its own size" });
        }
    }

    fn run(effects: &[Effect], d: &Desk, back_to: &AtomicIsize) {
        carry_on(effects, d, d, back_to);
    }

    /// Grown and back as the tour says, in its order, the keyboard left
    /// where it is.
    #[test]
    fn it_grows_for_up_close_and_goes_back() {
        let d = desk(SETTINGS);
        let back = AtomicIsize::new(0);
        run(&[Effect::OpenPanel, Effect::GrowPanel(true)], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 5", "panel grown"]);
        d.log.borrow_mut().clear();
        run(&[Effect::GrowPanel(false)], &d, &back);
        assert_eq!(d.log(), ["panel at its own size"]);
        d.log.borrow_mut().clear();
        run(&[Effect::GrowPanel(true), Effect::ClosePanel, Effect::RestoreSettings, Effect::GrowPanel(false)], &d, &back);
        assert_eq!(d.log(), ["panel grown", "settings shown", "keyboard to 30", "panel hidden", "panel at its own size"]);
        assert!(is_its(&Effect::GrowPanel(true)) && is_its(&Effect::GrowPanel(false)));
    }

    #[test]
    fn it_takes_the_keyboard_from_settings_and_gives_it_back() {
        let d = desk(SETTINGS);
        let back = AtomicIsize::new(0);
        run(&[Effect::OpenPanel, Effect::HideSettings], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 5", "settings hidden"], "shown, then the keyboard, then Settings away");
        assert_eq!(back.load(Ordering::SeqCst), SETTINGS);
        assert_eq!(d.foreground(), PANEL);
        d.log.borrow_mut().clear();
        run(&[Effect::ClosePanel, Effect::RestoreSettings], &d, &back);
        assert_eq!(d.log(), ["settings shown", "keyboard to 30", "panel hidden"], "Settings has it before the panel goes");
        assert_eq!(d.foreground(), SETTINGS);
        assert_eq!(back.load(Ordering::SeqCst), 0, "forgotten once given back");
    }

    #[test]
    fn it_gives_the_keyboard_back_to_whoever_had_it() {
        // Opened over an app (Settings left open): the app has it back.
        let d = desk(GAME);
        let back = AtomicIsize::new(0);
        run(&[Effect::OpenPanel], &d, &back);
        assert_eq!(back.load(Ordering::SeqCst), GAME);
        run(&[Effect::ClosePanel], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 5", "keyboard to 42", "panel hidden"]);
        assert_eq!(d.foreground(), GAME);
        // Whoever had it gone since: the app beneath.
        let mut d = desk(GAME);
        run(&[Effect::OpenPanel], &d, &back);
        d.takeable.retain(|w| *w != GAME);
        run(&[Effect::ClosePanel], &d, &back);
        assert_eq!(d.foreground(), BENEATH);
        // Nobody to give it to (the tray's window had it): the app beneath.
        let d = desk(0);
        run(&[Effect::OpenPanel, Effect::ClosePanel], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 5", "keyboard to 77", "panel hidden"]);
    }

    #[test]
    fn someone_gone_elsewhere_keeps_the_keyboard() {
        let d = desk(SETTINGS);
        let back = AtomicIsize::new(0);
        run(&[Effect::OpenPanel, Effect::HideSettings], &d, &back);
        *d.fg.borrow_mut() = GAME;
        d.log.borrow_mut().clear();
        run(&[Effect::ClosePanel, Effect::RestoreSettings], &d, &back);
        assert_eq!(d.log(), ["settings shown quietly", "panel hidden"], "Settings back, the game keeps the keyboard");
        assert_eq!(d.foreground(), GAME);
        // No Settings to bring back: nothing handed.
        let d = desk(SETTINGS);
        run(&[Effect::OpenPanel], &d, &back);
        *d.fg.borrow_mut() = GAME;
        d.log.borrow_mut().clear();
        run(&[Effect::ClosePanel], &d, &back);
        assert_eq!(d.log(), ["panel hidden"]);
        assert_eq!(back.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_refusal_changes_nothing_else() {
        // Windows keeps the keyboard where it was: the panel still opens
        // and closes, and gives back nothing it never had.
        let mut d = desk(GAME);
        d.refuses = true;
        let back = AtomicIsize::new(0);
        run(&[Effect::OpenPanel, Effect::HideSettings, Effect::ClosePanel, Effect::RestoreSettings], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 5", "settings hidden", "settings shown quietly", "panel hidden"]);
        // No panel window: nothing is given to it, nor handed from it.
        let mut d = desk(SETTINGS);
        d.panel = 0;
        run(&[Effect::OpenPanel, Effect::ClosePanel], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 0", "panel hidden"]);
        // Nor when nothing has the keyboard either.
        let mut d = desk(0);
        d.panel = 0;
        run(&[Effect::OpenPanel, Effect::ClosePanel], &d, &back);
        assert_eq!(d.log(), ["panel shown", "keyboard to 0", "panel hidden"]);
        // Settings brought back alone: shown, the keyboard where it is.
        let d = desk(GAME);
        run(&[Effect::RestoreSettings], &d, &back);
        assert_eq!(d.log(), ["settings shown quietly"]);
        assert_eq!(d.foreground(), GAME);
    }

    #[test]
    fn a_quick_start_and_stop_are_carried_in_order() {
        // Queued together (the tour started and stopped before the main
        // thread got to either): opened, then closed, Settings back.
        let d = desk(SETTINGS);
        let back = AtomicIsize::new(0);
        let all = [Effect::OpenPanel, Effect::HideSettings, Effect::ClosePanel, Effect::RestoreSettings];
        run(&all, &d, &back);
        assert_eq!(
            d.log(),
            ["panel shown", "keyboard to 5", "settings hidden", "settings shown", "keyboard to 30", "panel hidden"]
        );
        assert_eq!(d.foreground(), SETTINGS);
    }

    /// Settings shown quietly is kept from taking the keyboard while it
    /// is shown, and can take it again after.
    #[test]
    fn settings_shown_quietly_never_takes_the_keyboard() {
        let src = include_str!("tour_panel.rs").replace("\r\n", "\n");
        let at = src.find("    fn show_settings(&self, quietly: bool) {\n        if let Some(w)").unwrap();
        let body = &src[at..at + src[at..].find("\n    }\n").unwrap()];
        assert!(
            body.contains("if quietly {\n                let _ = w.set_focusable(false);\n            }\n            let _ = w.show();\n            let _ = w.unminimize();\n            if quietly {\n                let _ = w.set_focusable(true);\n            }\n            let _ = self.app.emit_to(crate::CONTROL_LABEL, crate::CONTROL_SHOWN_EVENT, ());"),
            "{body}"
        );
    }

    /// Its window's close stops the tour, and is refused (a declared
    /// window opens again for the next tour).
    #[test]
    fn alt_f4_stops_the_tour() {
        let src = include_str!("tour_panel.rs").replace("\r\n", "\n");
        let at = src.find("pub fn on_window_event(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("WindowEvent::CloseRequested { api, .. } => {\n            api.prevent_close();\n            crate::tour_host::stop(app, Stop::Panel);"), "{body}");
        assert!(src.contains("pub fn carry_later(app: &AppHandle) {\n    once_carried(app, || {});\n}"));
        let at = src.find("pub fn once_carried(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(body.contains("tauri::async_runtime::spawn(async move {"), "posted, never inline: {body}");
        assert!(body.contains("carry_on(&effects, &keyboard::Desk::of(&h), &Live { app: &h }, &BACK_TO);\n                }\n                then();"), "{body}");
    }

    #[test]
    fn only_its_effects_are_queued() {
        let _ = QUEUE.lock().unwrap_or_else(PoisonError::into_inner).drain(..);
        for e in [Effect::OpenPanel, Effect::ClosePanel, Effect::HideSettings, Effect::RestoreSettings] {
            assert!(is_its(&e), "{e:?}");
        }
        for e in [Effect::ShowHim, Effect::HideHim, Effect::StayShown, Effect::Pause, Effect::Resume, Effect::Halt(Stop::Panel)] {
            assert!(!is_its(&e), "{e:?}");
        }
        assert!(!queue(&[Effect::ShowHim, Effect::Pause]));
        assert!(queue(&[Effect::Halt(Stop::Finished), Effect::ClosePanel, Effect::HideHim, Effect::RestoreSettings]));
        let q: Vec<Effect> = QUEUE.lock().unwrap_or_else(PoisonError::into_inner).drain(..).collect();
        assert_eq!(q, [Effect::ClosePanel, Effect::RestoreSettings]);
    }

    /// The window tauri.conf.json declares is the one the shell places.
    #[test]
    fn the_declared_window_is_the_panel() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let w = conf["app"]["windows"].as_array().unwrap().iter().find(|w| w["label"] == LABEL).expect("a tour window");
        assert_eq!(w["url"], "tour.html");
        assert_eq!((w["width"].as_f64().unwrap(), w["height"].as_f64().unwrap()), SIZE);
        for (key, want) in [("visible", false), ("focus", false), ("decorations", false), ("alwaysOnTop", true), ("skipTaskbar", true), ("resizable", false)] {
            assert_eq!(w[key], want, "{key}");
        }
        let cap: Value = serde_json::from_str(include_str!("../capabilities/tour.json")).unwrap();
        assert_eq!(cap["windows"], serde_json::json!([LABEL]));
        assert_eq!(cap["permissions"], serde_json::json!(["core:event:allow-listen", "core:event:allow-unlisten"]));
        assert_eq!(size_at(1.0, false), (360, 220));
        assert_eq!(size_at(1.5, false), (540, 330));
        assert_eq!(size_at(1.25, false), (450, 275));
        assert_eq!(size_at(1.15, false), (414, 253), "rounded, not cut");
        // Larger text, up or not: the size is asked for again as it changes.
        let fit = include_str!("tour_panel.rs").replace("\r\n", "\n");
        assert!(fit.contains("Live { app: &h }.grow_panel(BIG.load(Ordering::SeqCst))"));
        // Grown for Up close, and never past the work area.
        assert_eq!(size_at(1.0, true), (360, 600));
        assert_eq!(size_at(1.5, true), (540, 900));
        let work = |w: i32, h: i32| Bounds { left: -50, top: 10, right: w - 50, bottom: h + 10 };
        assert_eq!(fitted(size_at(1.0, true), work(1920, 1040)), (360, 600));
        assert_eq!(fitted(size_at(1.5, true), work(1920, 860)), (540, 860));
        assert_eq!(fitted((540, 900), work(500, 700)), (500, 700));
        assert_eq!(fitted((540, 900), work(0, 0)), (1, 1));
        // Placed at the size it is to be: the code, not this test, says so.
        let src = include_str!("tour_panel.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(code.contains("let size = fitted(size_at(scale * Text::now().both(), BIG.load(Ordering::SeqCst)), work);"));
    }
}
