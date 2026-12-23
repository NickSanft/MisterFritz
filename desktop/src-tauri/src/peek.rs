//! Settings › Layout's *Peek* (plan 22, R27): the study scene is mostly
//! behind Settings while its cards are being moved, so Settings goes while
//! the button is held, for two seconds at the least (so a click, a tap or a
//! voice command has a look too) and thirty at the most.
//!
//! It is cloaked, as his own window is for a visit, not hidden as the tour
//! hides it: Windows still counts it as there, so the keyboard, its place
//! among the other windows and its taskbar button stay as they were, and
//! nothing has to be taken back. Other apps' windows stay where they are.
//!
//! Whether the button is held is asked of Windows (the mouse's buttons,
//! Space and Enter, only while it lasts), not of the page, which might not
//! hear of a press let go of while nothing of it shows. However it ends,
//! Settings is brought back; and asking for Settings meanwhile (the tray, a
//! second launch) brings it back at once.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use tauri::{AppHandle, Manager};

use crate::windows_ext;

/// The least and the most it lasts.
const LEAST: Duration = Duration::from_secs(2);
const MOST: Duration = Duration::from_secs(30);
/// How often it is asked whether the button is still held.
const EVERY: Duration = Duration::from_millis(30);
/// How often bringing Settings back is tried.
const TRIES: usize = 5;

/// One is on: another press joins it.
static ON: AtomicBool = AtomicBool::new(false);
/// Settings was asked for meanwhile.
static STOP: AtomicBool = AtomicBool::new(false);

/// Whether one that has `lasted` so long is over. Pure.
fn over(lasted: Duration, held: bool, stop: bool) -> bool {
    stop || lasted >= MOST || (!held && lasted >= LEAST)
}

/// Settings put away until it is over: `away` cloaks it or brings it back
/// and says whether it did, `held` is whether the button is, `lasted` how
/// long it has been, and `wait` passes the time between two looks.
fn run(away: &dyn Fn(bool) -> bool, held: &dyn Fn() -> bool, lasted: &dyn Fn() -> Duration, wait: &dyn Fn()) -> Result<(), String> {
    if !away(true) {
        return Err("Windows wouldn't put Settings out of sight".to_owned());
    }
    while !over(lasted(), held(), STOP.load(Ordering::SeqCst)) {
        wait();
    }
    for _ in 0..TRIES {
        if away(false) {
            return Ok(());
        }
        wait();
    }
    tracing::warn!("Settings couldn't be brought back into sight after a peek");
    Err("Windows wouldn't bring Settings back: open it from Fritz's icon by the clock".to_owned())
}

/// Clears [`ON`] however the peek ends.
struct Done;

impl Drop for Done {
    fn drop(&mut self) {
        ON.store(false, Ordering::SeqCst);
    }
}

/// Peek at the study scene, until it is over. A worker thread's: it waits.
pub fn study(app: &AppHandle) -> Result<(), String> {
    if ON.swap(true, Ordering::SeqCst) {
        return Ok(());
    }
    let _done = Done;
    STOP.store(false, Ordering::SeqCst);
    let window = app
        .get_webview_window(crate::CONTROL_LABEL)
        .and_then(|w| w.hwnd().ok())
        .map(|h| h.0 as isize)
        .ok_or("there is no Settings window")?;
    let began = Instant::now();
    run(
        &|on| cloak(app, window, on),
        &windows_ext::pressing,
        &|| began.elapsed(),
        &|| std::thread::sleep(EVERY),
    )
}

/// Cloak `window` on the main thread, as his own is; whether Windows did.
fn cloak(app: &AppHandle, window: isize, on: bool) -> bool {
    let (tx, rx) = mpsc::channel();
    let asked = app.run_on_main_thread(move || {
        let _ = tx.send(windows_ext::cloak(window, on));
    });
    asked.is_ok() && rx.recv().unwrap_or(false)
}

/// Settings is asked for: a peek under way is over, and `window`, Settings',
/// is in sight, even if one before couldn't bring it back (one that isn't
/// cloaked is left as it was). Main thread.
pub fn end(window: isize) {
    STOP.store(true, Ordering::SeqCst);
    windows_ext::cloak(window, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::sync::{Mutex, PoisonError};

    /// `STOP` is one per process: tests that run one take turns.
    static ONE: Mutex<()> = Mutex::new(());

    fn secs(s: f64) -> Duration {
        Duration::from_secs_f64(s)
    }

    #[test]
    fn it_lasts_while_held_two_seconds_at_least_and_thirty_at_most() {
        for (lasted, held, stop, done) in [
            (0.0, true, false, false),
            (0.0, false, false, false),
            (1.99, false, false, false),
            (2.0, false, false, true),
            (2.0, true, false, false),
            (29.9, true, false, false),
            (30.0, true, false, true),
            (0.1, true, true, true),
        ] {
            assert_eq!(over(secs(lasted), held, stop), done, "{lasted} {held} {stop}");
        }
    }

    /// Every look at the clock is a second later; what was done, and when.
    fn peek(took: impl Fn(bool, usize) -> bool, held_for: f64) -> (Result<(), String>, Vec<(bool, u64)>) {
        let at = Cell::new(0.0);
        let log = RefCell::new(Vec::new());
        let r = run(
            &|on| {
                log.borrow_mut().push((on, at.get() as u64));
                took(on, log.borrow().len())
            },
            &|| at.get() < held_for,
            &|| secs(at.get()),
            &|| at.set(at.get() + 1.0),
        );
        (r, log.into_inner())
    }

    #[test]
    fn settings_goes_and_comes_back() {
        let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
        STOP.store(false, Ordering::SeqCst);
        assert_eq!(peek(|_, _| true, 0.0), (Ok(()), vec![(true, 0), (false, 2)]), "a click");
        assert_eq!(peek(|_, _| true, 7.0), (Ok(()), vec![(true, 0), (false, 7)]), "held");
        assert_eq!(peek(|_, _| true, 99.0), (Ok(()), vec![(true, 0), (false, 30)]), "never let go of");
        // Refused: nothing was put away, so nothing is brought back.
        let (r, log) = peek(|_, _| false, 0.0);
        assert!(r.is_err());
        assert_eq!(log, [(true, 0)]);
        // Brought back at the second try; or never, and said.
        assert_eq!(peek(|_, n| n != 2, 0.0), (Ok(()), vec![(true, 0), (false, 2), (false, 3)]));
        let (r, log) = peek(|on, _| on, 0.0);
        assert!(r.unwrap_err().contains("Fritz's icon"));
        assert_eq!(log.len(), 1 + TRIES);
        // Settings asked for: over at once, held or not.
        STOP.store(true, Ordering::SeqCst);
        assert_eq!(peek(|_, _| true, 99.0), (Ok(()), vec![(true, 0), (false, 0)]));
        STOP.store(false, Ordering::SeqCst);
    }

    /// One at a time, over however it ends; what is asked for Settings ends
    /// it, and Windows is asked on the main thread.
    #[test]
    fn one_at_a_time_and_ended_by_asking_for_settings() {
        let src = include_str!("peek.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(code.contains(
            "    if ON.swap(true, Ordering::SeqCst) {\n        return Ok(());\n    }\n    let _done = Done;\n    STOP.store(false, Ordering::SeqCst);\n"
        ));
        assert!(code.contains("app.run_on_main_thread(move || {\n        let _ = tx.send(windows_ext::cloak(window, on));"));
        // Whether or not one is on: a window left cloaked is out of sight
        // until this.
        assert!(code.contains("pub fn end(window: isize) {\n    STOP.store(true, Ordering::SeqCst);\n    windows_ext::cloak(window, false);\n}\n"));
        ON.store(true, Ordering::SeqCst);
        drop(Done);
        assert!(!ON.load(Ordering::SeqCst));
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        let at = lib.find("pub(crate) fn show_control(app: &AppHandle) {").unwrap();
        let show = &lib[at..at + lib[at..].find("\n}\n").unwrap()];
        assert!(show.find("peek::end(h.0 as isize);").expect("in sight") < show.find("windows_ext::try_foreground(").unwrap());
    }
}
