//! Keeping him out of screen shares and recordings (plan 22, R16): Settings
//! › Fritz › *Keep him out of screen shares and recordings*
//! (`avatar.hiddenFromCapture`), off by default, so that a recorder sees
//! him unless the owner says otherwise.
//!
//! Windows does it, window by window (`WDA_EXCLUDEFROMCAPTURE`,
//! [`windows_ext::hide_from_capture`]): on the owner's screen nothing
//! changes, and in anything that captures it, a remote control app or the
//! owner's own screenshot among them, what is behind the window shows
//! instead. Said once, it lasts for the window's life, hidden and shown
//! again too.
//!
//! - It takes his windows ([`HIS`]): himself with his bubble, the *Ask
//!   Fritz* box, *What he said* and the tour's panel.
//! - It can't take the study scene, whose pages live in the desktop's own
//!   layer: Windows does it for top-level windows alone. Nor his menu, which
//!   is Windows' own; nor his voice, which isn't a window. Settings is left
//!   to show. The row says so.
//! - Windows refusing one as the owner changes it is told to them and the
//!   setting left as it was, never saved as if it held. Refusing one later
//!   (as the app starts, or his window is made again) is kept ([`refused`])
//!   for the row to say.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use tauri::{AppHandle, Manager};

use crate::settings::{self, Settings};
use crate::windows_ext;

/// The setting.
pub const PATH: &str = "avatar.hiddenFromCapture";

/// The windows it takes. All but his own are made once, at the start.
const HIS: [&str; 4] = [
    crate::overlay_machine::OVERLAY_LABEL,
    crate::prompt::LABEL,
    crate::said::LABEL,
    crate::tour_panel::LABEL,
];

/// A change, or his window's making, at a time: one made as the owner
/// changes it is either among those told, or reads the setting after. Never
/// taken on the main thread, which `windows` waits for.
static ONE: Mutex<()> = Mutex::new(());

/// Windows refused to keep one of his windows out since the owner's last
/// change that held.
static REFUSED: AtomicBool = AtomicBool::new(false);

/// Whether one of his windows shows in screen shares though the setting says
/// not, for Settings' row.
pub fn refused() -> bool {
    REFUSED.load(Ordering::SeqCst) && settings::peek(|s| s.avatar.hidden_from_capture)
}

/// Tell `window`, keeping a refusal to hide it. Windows' word on it.
fn tell(window: isize, on: bool) -> Result<(), String> {
    let done = windows_ext::hide_from_capture(window, on);
    if on && done.is_err() {
        REFUSED.store(true, Ordering::SeqCst);
    }
    done
}

fn hold() -> MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Those of his windows there are now. Asks the main thread for each.
fn windows(app: &AppHandle) -> Vec<isize> {
    HIS.iter()
        .filter_map(|label| app.get_webview_window(label)?.hwnd().ok())
        .map(|h| h.0 as isize)
        .collect()
}

/// Tell `his` windows `on`, then `save`; if either is refused, tell them
/// `was` again. Pure but for what it is given.
fn change<S>(
    his: &[isize],
    was: bool,
    on: bool,
    hide: impl Fn(isize, bool) -> Result<(), String>,
    save: impl FnOnce() -> Result<S, String>,
) -> Result<S, String> {
    let done = his.iter().try_for_each(|&w| hide(w, on)).and_then(|()| save());
    if done.is_err() {
        for &w in his {
            let _ = hide(w, was);
        }
    }
    done
}

/// Change the setting (`change_setting`), on a worker: his windows first, so
/// that it is never turned on while one of them shows.
pub fn set(app: &AppHandle, value: serde_json::Value, announce: impl FnOnce(&Settings)) -> Result<Settings, String> {
    let _one = hold();
    let was = settings::get();
    let on = settings::with_value(&was, PATH, value.clone())?.avatar.hidden_from_capture;
    let after = change(&windows(app), was.avatar.hidden_from_capture, on, tell, || settings::set(PATH, value, announce))?;
    REFUSED.store(false, Ordering::SeqCst);
    Ok(after)
}

/// His own window, just made and not yet shown, as the setting has it. On a
/// worker.
pub fn adopt(window: isize) {
    let _one = hold();
    keep(&[window]);
}

/// The others, as the app starts and before any can be shown. On the main
/// thread, so without the lock: nobody can have reached Settings yet.
pub fn at_start(app: &AppHandle) {
    keep(&windows(app));
}

/// Keep `his` windows out, if the setting says so.
fn keep(his: &[isize]) {
    if !settings::peek(|s| s.avatar.hidden_from_capture) {
        return;
    }
    for &w in his {
        if let Err(e) = tell(w, true) {
            tracing::warn!(error = %e, "a window of his shows in screen shares, though the setting says not");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// What each window was told, and one that refuses to be hidden.
    fn told(his: &[isize], refuses: Option<isize>, was: bool, on: bool, saves: bool) -> (Result<u8, String>, Vec<(isize, bool)>, bool) {
        let log = RefCell::new(Vec::new());
        let saved = RefCell::new(false);
        let r = change(
            his,
            was,
            on,
            |w, on| {
                if on && refuses == Some(w) {
                    return Err("no".to_owned());
                }
                log.borrow_mut().push((w, on));
                Ok(())
            },
            || {
                *saved.borrow_mut() = true;
                if saves { Ok(7) } else { Err("not saved".to_owned()) }
            },
        );
        (r, log.into_inner(), saved.into_inner())
    }

    #[test]
    fn his_windows_are_told_before_it_is_saved() {
        assert_eq!(told(&[1, 2], None, false, true, true), (Ok(7), vec![(1, true), (2, true)], true));
        assert_eq!(told(&[1, 2], None, true, false, true), (Ok(7), vec![(1, false), (2, false)], true));
        assert_eq!(told(&[], None, false, true, true), (Ok(7), vec![], true), "none yet: each is told as it is made");
    }

    #[test]
    fn refused_it_is_left_as_it_was_and_never_saved() {
        let (r, log, saved) = told(&[1, 2, 3], Some(2), false, true, true);
        assert_eq!(r, Err("no".to_owned()));
        assert_eq!(log, [(1, true), (1, false), (2, false), (3, false)]);
        assert!(!saved);
        let (r, log, _) = told(&[1], None, false, true, false);
        assert_eq!(r, Err("not saved".to_owned()));
        assert_eq!(log, [(1, true), (1, false)], "nor kept unsaved");
    }

    fn code(src: &str) -> String {
        let src = src.replace("\r\n", "\n");
        src[..src.find("#[cfg(test)]").unwrap()].to_owned()
    }

    fn body<'a>(code: &'a str, sig: &str) -> &'a str {
        let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
        &code[at..at + code[at..].find("\n}\n").unwrap()]
    }

    /// Every window the app makes is his, or is known to show: a new one
    /// fails here until it is one or the other.
    #[test]
    fn every_window_is_his_or_known_to_show() {
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let mut made: Vec<&str> = conf["app"]["windows"].as_array().unwrap().iter().map(|w| w["label"].as_str().unwrap()).collect();
        made.push(crate::overlay_machine::OVERLAY_LABEL);
        made.sort_unstable();
        let mut known: Vec<&str> = HIS.into_iter().chain([crate::CONTROL_LABEL]).collect();
        known.sort_unstable();
        assert_eq!(made, known, "Settings alone is left to show");
        // Each builder, once a file: a second in one of these is a new window.
        let builders: Vec<(&str, usize)> = crate::keyboard::tests::SOURCES
            .iter()
            .map(|(name, src)| (*name, src.matches(concat!("WindowBuilder", "::")).count()))
            .filter(|(_, n)| *n > 0)
            .collect();
        assert_eq!(builders, [("overlay_windows", 1), ("wallpaper", 1)], "his own, and the study scene's");
    }

    /// Told where each is made: his own as it is built, before his page can
    /// show it; the others at the start, before anything can open one.
    #[test]
    fn each_is_told_before_it_can_show() {
        let shell = code(include_str!("overlay_windows.rs"));
        let build = body(&shell, "async fn build_window(");
        let told = build.find("    crate::sharing::adopt(hwnd);\n").expect("told");
        assert!(build.find("let hwnd = window_id(&window);").unwrap() < told);
        assert!(told < build.find("Input::Built { instance }").unwrap());
        let lib = code(include_str!("lib.rs"));
        let setup = &lib[lib.find(".setup(move |app| {").unwrap()..];
        let told = setup.find("sharing::at_start(&handle);").expect("told");
        for after in ["tray::build(&handle)?;", "hotkeys::register(&handle,", "cover::start(", "open_avatar(&handle);"] {
            assert!(told < setup.find(after).unwrap(), "{after}");
        }
        let change = body(&lib, "pub(crate) fn change_setting(");
        assert!(change.contains("let after = if path == sharing::PATH { sharing::set(app, value, announce)? } else { settings::set(path, value, announce)? };"), "{change}");
        let me = code(include_str!("sharing.rs"));
        let set = body(&me, "pub fn set(");
        assert!(set.find("let _one = hold();").unwrap() < set.find("settings::get()").unwrap());
        let done = set.find("    let after = change(&windows(app), was.avatar.hidden_from_capture, on, tell, || settings::set(PATH, value, announce))?;\n");
        assert!(done.expect("told, then saved") < set.find("    REFUSED.store(false, Ordering::SeqCst);\n    Ok(after)").unwrap(), "a change that held");
        assert!(body(&me, "fn windows(").contains("    HIS.iter()\n        .filter_map(|label| app.get_webview_window(label)?.hwnd().ok())\n        .map(|h| h.0 as isize)\n        .collect()"), "all of them");
        assert!(body(&me, "pub fn at_start(").contains("    keep(&windows(app));"));
        let keep = body(&me, "fn keep(");
        assert!(keep.contains("    if !settings::peek(|s| s.avatar.hidden_from_capture) {\n        return;\n    }\n"));
        assert!(keep.contains("    for &w in his {\n        if let Err(e) = tell(w, true) {"));
        assert!(body(&me, "pub fn adopt(").contains("    let _one = hold();\n    keep(&[window]);"));
        assert!(!body(&me, "pub fn at_start(").contains("hold()"), "the main thread never waits on it");
    }

    /// The one test that sets `REFUSED`, which is the process's. The settings
    /// here have it off, and nothing is said while they do.
    #[test]
    fn a_window_refused_is_kept_for_the_row() {
        assert_eq!(tell(0, true), Ok(()));
        assert!(!REFUSED.load(Ordering::SeqCst));
        let outer = crate::windows_ext::tests::Hidden::new(Default::default());
        let inside = crate::windows_ext::tests::inside(&outer);
        assert!(tell(inside, false).is_err());
        assert!(!REFUSED.load(Ordering::SeqCst), "it shows, as it is asked to");
        assert!(tell(inside, true).is_err());
        assert!(REFUSED.load(Ordering::SeqCst));
        assert_eq!(refused(), settings::peek(|s| s.avatar.hidden_from_capture), "only while the setting says not");
        REFUSED.store(false, Ordering::SeqCst);
        assert!(!refused());
    }

    #[test]
    fn it_is_off_by_default_and_the_owners_to_set() {
        let s = Settings::default();
        assert!(!s.avatar.hidden_from_capture);
        let on = settings::with_value(&s, PATH, serde_json::json!(true)).unwrap();
        assert!(on.avatar.hidden_from_capture);
        assert!(settings::with_value(&s, PATH, serde_json::json!("yes")).is_err());
    }
}
