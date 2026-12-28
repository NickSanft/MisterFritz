//! His quiet (plan 22, R16): while it lasts his reminders wait, he keeps
//! still when left alone and goes to no card, and a sign over his head and
//! the tray's tooltip say so. What the owner asks him is still answered.
//!
//! - The owner asks for it from the tray, or his menu: *Quiet for an hour*,
//!   or *Quiet until I say*. Kept in the settings, so neither a restart nor
//!   an update ends it; the hour goes by the clock, asleep or not.
//! - Windows asks for it while another app is fullscreen, the owner is
//!   presenting, or a focus session is on (Settings › Fritz › *Quiet when
//!   you're busy*, on by default). `SHQueryUserNotificationState` says the
//!   first two; it doesn't know of Windows 11's focus sessions, which
//!   `FocusSessionManager` does.
//!
//! Looked at once a second by the cover watch (cover.rs), and as the owner
//! chooses. What Windows asks for counts once two looks have found it, so
//! that a window passing through fullscreen, or out of it, does nothing; and
//! while the PC is locked it stays as it was, the lock screen being a
//! fullscreen window too, and the owner then away rather than busy. His page and the
//! study scene's are told only whether he is quiet (`avatar:quiet`).

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use tauri::{AppHandle, Emitter};

use crate::settings::{self, Quiet};

/// How long *Quiet for an hour* lasts, in milliseconds.
pub const HOUR_MS: u64 = 60 * 60 * 1000;
/// How much longer than an hour may be left of one: the PC's clock may be
/// set back a little (by a time server, say) just after it is chosen.
const SLACK_MS: u64 = 5 * 60 * 1000;

/// Why he is quiet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    /// For an hour, until this (Unix time, in milliseconds).
    Hour(u64),
    /// Until the owner says.
    Said,
    /// Another app is fullscreen.
    Fullscreen,
    /// Windows' presentation settings are on.
    Presenting,
    /// A focus session is on.
    Focus,
    /// Windows keeps notifications back itself (its first hour on a new
    /// account).
    Windows,
}

/// The tray's two choices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pick {
    Hour,
    Said,
}

/// Why he is quiet now, as last looked at.
static WHY: Mutex<Option<Why>> = Mutex::new(None);
/// What Windows last asked it for, as the cover watch heard.
static WINDOWS: Mutex<Option<Why>> = Mutex::new(None);
/// One look or choice at a time, so his page and the tray are told in order.
static ONE: Mutex<()> = Mutex::new(());

fn hold<T>(m: &'static Mutex<T>) -> MutexGuard<'static, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The Unix time now, in milliseconds.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// What the owner asked for, if it still holds at `now`. An hour ends when
/// its time comes by the PC's clock, and also once that clock is put back to
/// well before it began ([`SLACK_MS`]), so that it can't last for days. Pure.
pub fn asked(q: &Quiet, now: u64) -> Option<Why> {
    if !q.asked {
        return None;
    }
    match q.until {
        None => Some(Why::Said),
        Some(t) => (now < t && t - now <= HOUR_MS + SLACK_MS).then_some(Why::Hour(t)),
    }
}

/// Whether an hour the owner asked for is over, and still in the settings.
/// Pure.
fn over(q: &Quiet, now: u64) -> bool {
    q.asked && asked(q, now).is_none()
}

/// The tray's ticks for what the owner asked: *Quiet for an hour*, *Quiet
/// until I say*. Pure.
fn ticked(asked: Option<Why>) -> (bool, bool) {
    (matches!(asked, Some(Why::Hour(_))), asked == Some(Why::Said))
}

/// What Windows asks for: its notification state (2, a fullscreen app; 3, a
/// Direct3D one; 4, presentation settings; 6, its own quiet time), another
/// app's fullscreen window in front, and whether a focus session is on. More
/// than what refuses the prompt (`windows_ext::busy_state`), since a
/// reminder kept waiting is no loss. Pure.
pub fn by_windows(state: Option<i32>, fullscreen: bool, focus: bool) -> Option<Why> {
    match state {
        Some(4) => Some(Why::Presenting),
        Some(2 | 3) => Some(Why::Fullscreen),
        _ if fullscreen => Some(Why::Fullscreen),
        _ if focus => Some(Why::Focus),
        Some(6) => Some(Why::Windows),
        _ => None,
    }
}

/// Whether the owner is at the PC, for what Windows then says to count: not
/// while it is locked, or its notification state says nobody is there (1: the
/// lock screen, a screen saver, another user's turn). Pure.
pub fn there(locked: Option<bool>, state: Option<i32>) -> bool {
    locked != Some(true) && state != Some(1)
}

/// What Windows asks for, settled: a new answer counts at its second look in
/// a row, and none counts while the owner isn't there.
#[derive(Debug, Default)]
pub struct Settled {
    now: Option<Why>,
    seen: Option<Why>,
}

impl Settled {
    pub fn look(&mut self, there: bool, asks: Option<Why>) -> Option<Why> {
        if there {
            if asks == self.seen {
                self.now = asks;
            }
            self.seen = asks;
        } else {
            self.seen = self.now;
        }
        self.now
    }
}

/// Why he is quiet at `now`: the owner's word first, then Windows', unless
/// the owner has him pay it no heed. Pure.
fn why(q: &Quiet, now: u64, windows: Option<Why>) -> Option<Why> {
    asked(q, now).or_else(|| windows.filter(|_| q.with_windows))
}

/// The settings after the owner chooses `pick` at `now`: what was on goes
/// off, as its tick does; else it is on from now. Pure.
fn chosen(q: &Quiet, pick: Pick, now: u64) -> Quiet {
    let (hour, said) = ticked(asked(q, now));
    let on = match pick {
        Pick::Hour => hour,
        Pick::Said => said,
    };
    let until = match pick {
        Pick::Hour if !on => Some(now.saturating_add(HOUR_MS)),
        _ => None,
    };
    Quiet { asked: !on, until, ..q.clone() }
}

/// The tray's ticks now ([`ticked`]).
pub fn ticks() -> (bool, bool) {
    ticked(settings::peek(|s| asked(&s.quiet, now_ms())))
}

/// Whether he is quiet, for a page as it starts (`avatar_quiet`).
pub fn on() -> bool {
    hold(&WHY).is_some()
}

/// Why he is quiet, in the tooltip's words, `until` writing a time as the
/// owner's PC does. Pure but for it.
fn said(why: Why, until: impl FnOnce(u64) -> Option<String>) -> String {
    match why {
        Why::Hour(t) => until(t).map_or_else(|| "quiet for an hour".to_owned(), |at| format!("quiet until {at}")),
        Why::Said => "quiet until you say".to_owned(),
        Why::Fullscreen => "quiet while an app is fullscreen".to_owned(),
        Why::Presenting => "quiet while you present".to_owned(),
        Why::Focus => "quiet while you focus".to_owned(),
        Why::Windows => "quiet while Windows asks for it".to_owned(),
    }
}

/// The tooltip's words for it now; none while he isn't quiet.
pub fn words() -> Option<String> {
    let why = *hold(&WHY);
    why.map(|w| said(w, crate::region::time_of))
}

/// The cover watch's word, once a second: what Windows asks for, settled.
pub fn heard(app: &AppHandle, windows: Option<Why>) {
    let _one = hold(&ONE);
    *hold(&WINDOWS) = windows;
    look(app);
}

/// The owner's choice from the tray or his menu, on a worker, as it is saved.
pub fn choose(app: &AppHandle, pick: Pick) {
    let app = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _one = hold(&ONE);
        let now = now_ms();
        let ((), after) = settings::update(|s| s.quiet = chosen(&s.quiet, pick, now));
        tell_settings(&app, &after);
        look(&app);
        // The click moved its tick itself: put both where they belong, even
        // if nothing else changed.
        crate::tray::quieted(&app);
    });
}

/// Look at how it stands, and tell of a change. An hour that is over is
/// taken out of the settings. The caller holds `ONE`.
fn look(app: &AppHandle) {
    let now = now_ms();
    let windows = *hold(&WINDOWS);
    let (next, ended) = settings::peek(|s| (why(&s.quiet, now, windows), over(&s.quiet, now)));
    if ended {
        let ((), after) = settings::update(|s| (s.quiet.asked, s.quiet.until) = (false, None));
        tell_settings(app, &after);
    }
    let was = std::mem::replace(&mut *hold(&WHY), next);
    if was == next && !ended {
        return;
    }
    tracing::info!(?was, now = ?next, "his quiet");
    if was.is_some() != next.is_some() {
        crate::tell_quiet(app, next.is_some());
    }
    crate::tray::quieted(app);
}

fn tell_settings(app: &AppHandle, after: &settings::Settings) {
    if let Err(e) = app.emit(crate::SETTINGS_EVENT, after) {
        tracing::warn!(error = %e, "couldn't tell the windows his quiet changed");
    }
}

/// Every way the tooltip may put it, for its length (tray.rs): a time at its
/// longest, near enough.
#[cfg(test)]
pub(crate) fn every_word() -> Vec<String> {
    [Why::Hour(0), Why::Said, Why::Fullscreen, Why::Presenting, Why::Focus, Why::Windows]
        .map(|w| said(w, |_| Some("10:05:00 p. m.".to_owned())))
        .to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_700_000_000_000;

    fn quiet(asked: bool, until: Option<u64>) -> Quiet {
        Quiet { asked, until, with_windows: true }
    }

    #[test]
    fn the_owners_word_holds_until_it_is_over() {
        assert_eq!(asked(&Quiet::default(), NOW), None);
        assert_eq!(asked(&quiet(true, None), NOW), Some(Why::Said));
        let t = NOW + HOUR_MS;
        assert_eq!(asked(&quiet(true, Some(t)), NOW), Some(Why::Hour(t)), "as it is chosen");
        assert_eq!(asked(&quiet(true, Some(t)), t - 1), Some(Why::Hour(t)));
        assert_eq!(asked(&quiet(true, Some(t)), t), None, "the hour is over");
        assert_eq!(asked(&quiet(true, Some(t)), NOW - SLACK_MS), Some(Why::Hour(t)), "the clock set right by a little");
        assert_eq!(asked(&quiet(true, Some(t)), NOW - SLACK_MS - 1), None, "put back to well before it began");
        assert_eq!(asked(&quiet(false, Some(t)), NOW), None, "a time alone asks nothing");
        for (q, now, want) in [(quiet(true, Some(t)), t - 1, false), (quiet(true, Some(t)), t, true), (quiet(true, None), t, false), (quiet(false, Some(t)), t, false)] {
            assert_eq!(over(&q, now), want, "{q:?}");
        }
        assert_eq!(ticked(None), (false, false));
        assert_eq!(ticked(Some(Why::Hour(t))), (true, false));
        assert_eq!(ticked(Some(Why::Said)), (false, true));
    }

    #[test]
    fn windows_asks_for_it_while_the_owner_is_busy() {
        for (state, fullscreen, focus, want) in [
            (Some(5), false, false, None),
            (Some(1), false, false, None),
            (Some(7), false, false, None),
            (None, false, false, None),
            (Some(2), false, false, Some(Why::Fullscreen)),
            (Some(3), false, false, Some(Why::Fullscreen)),
            (Some(4), true, true, Some(Why::Presenting)),
            (Some(5), true, true, Some(Why::Fullscreen)),
            (None, true, false, Some(Why::Fullscreen)),
            (Some(5), false, true, Some(Why::Focus)),
            (None, false, true, Some(Why::Focus)),
            (Some(6), false, false, Some(Why::Windows)),
        ] {
            assert_eq!(by_windows(state, fullscreen, focus), want, "{state:?} {fullscreen} {focus}");
        }
    }

    #[test]
    fn what_windows_asks_counts_at_its_second_look() {
        let mut s = Settled::default();
        let full = Some(Why::Fullscreen);
        assert_eq!(s.look(true, None), None);
        assert_eq!(s.look(true, full), None, "passing through");
        assert_eq!(s.look(true, None), None);
        assert_eq!(s.look(true, full), None);
        assert_eq!(s.look(true, full), full);
        assert_eq!(s.look(true, None), full, "out of it a moment");
        assert_eq!(s.look(true, full), full);
        assert_eq!(s.look(true, Some(Why::Focus)), full);
        assert_eq!(s.look(true, Some(Why::Focus)), Some(Why::Focus), "another reason settles too");
        assert_eq!(s.look(true, None), Some(Why::Focus));
        assert_eq!(s.look(true, None), None);
    }

    /// The lock screen is a fullscreen window: a reminder that comes while the
    /// PC is locked came while the owner was away, not while he kept quiet.
    #[test]
    fn a_locked_pc_leaves_it_as_it_was() {
        let full = Some(Why::Fullscreen);
        let mut s = Settled::default();
        // The lock screen seen a moment before the lock is.
        assert_eq!(s.look(true, full), None);
        for _ in 0..5 {
            assert_eq!(s.look(false, full), None);
        }
        assert_eq!(s.look(true, full), None, "and a moment after");
        assert_eq!(s.look(true, None), None);
        // A focus session goes on behind it.
        let mut s = Settled { now: Some(Why::Focus), seen: Some(Why::Focus) };
        assert_eq!(s.look(true, full), Some(Why::Focus));
        for asks in [full, None, None] {
            assert_eq!(s.look(false, asks), Some(Why::Focus));
        }
        assert_eq!(s.look(true, None), Some(Why::Focus));
        assert_eq!(s.look(true, None), None, "over once the owner is back");
        for (locked, state, want) in [
            (Some(true), Some(5), false),
            (Some(false), Some(5), true),
            (None, Some(5), true),
            (None, None, true),
            (Some(false), Some(1), false),
            (None, Some(1), false),
        ] {
            assert_eq!(there(locked, state), want, "{locked:?} {state:?}");
        }
    }

    #[test]
    fn the_owners_word_comes_first_and_windows_can_be_ignored() {
        let q = quiet(true, None);
        assert_eq!(why(&q, NOW, Some(Why::Focus)), Some(Why::Said));
        assert_eq!(why(&quiet(false, None), NOW, Some(Why::Focus)), Some(Why::Focus));
        assert_eq!(why(&quiet(true, Some(NOW)), NOW, Some(Why::Focus)), Some(Why::Focus), "his hour over, Windows' goes on");
        let deaf = Quiet { with_windows: false, ..Quiet::default() };
        assert_eq!(why(&deaf, NOW, Some(Why::Focus)), None);
        assert_eq!(why(&Quiet { asked: true, ..deaf }, NOW, None), Some(Why::Said), "the owner's own is still heard");
        assert!(Quiet::default().with_windows && !Quiet::default().asked, "heeded by default, and not quiet");
    }

    #[test]
    fn a_choice_turns_on_what_it_says_and_off_what_was_on() {
        let off = quiet(false, None);
        let hour = chosen(&off, Pick::Hour, NOW);
        assert_eq!(hour, quiet(true, Some(NOW + HOUR_MS)));
        let said = chosen(&off, Pick::Said, NOW);
        assert_eq!(said, quiet(true, None));
        assert_eq!(chosen(&hour, Pick::Hour, NOW + 5), off, "ticked: off");
        assert_eq!(chosen(&said, Pick::Said, NOW), off);
        assert_eq!(chosen(&hour, Pick::Said, NOW), said, "the other instead");
        assert_eq!(chosen(&said, Pick::Hour, NOW), hour);
        assert_eq!(chosen(&hour, Pick::Hour, NOW + HOUR_MS), quiet(true, Some(NOW + 2 * HOUR_MS)), "over, so its tick was off: another");
        let deaf = Quiet { with_windows: false, ..off };
        assert!(!chosen(&deaf, Pick::Said, NOW).with_windows, "the setting is the owner's");
    }

    #[test]
    fn the_tooltip_says_why() {
        let at = |t: u64| Some(format!("t{t}"));
        assert_eq!(said(Why::Hour(7), at), "quiet until t7");
        assert_eq!(said(Why::Hour(7), |_| None), "quiet for an hour");
        for (why, words) in [
            (Why::Said, "quiet until you say"),
            (Why::Fullscreen, "quiet while an app is fullscreen"),
            (Why::Presenting, "quiet while you present"),
            (Why::Focus, "quiet while you focus"),
            (Why::Windows, "quiet while Windows asks for it"),
        ] {
            assert_eq!(said(why, at), words);
        }
    }

    /// Looked at in one hold, told only when it changes, and a choice's
    /// ticks always put back: muda moves a clicked one itself.
    #[test]
    fn a_change_is_told_once_and_a_choice_always_reticks() {
        let src = include_str!("quiet.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        let heard = body("pub fn heard(");
        assert!(heard.contains("    let _one = hold(&ONE);\n    *hold(&WINDOWS) = windows;\n    look(app);"));
        assert!(body("pub fn on(").contains("    hold(&WHY).is_some()"));
        assert!(body("pub fn ticks(").contains("    ticked(settings::peek(|s| asked(&s.quiet, now_ms())))"));
        let choose = body("pub fn choose(");
        let order = ["hold(&ONE)", "settings::update(", "tell_settings(&app, &after);", "look(&app);", "crate::tray::quieted(&app);"];
        let at: Vec<usize> = order.iter().map(|s| choose.find(s).unwrap_or_else(|| panic!("no {s}"))).collect();
        assert!(at.is_sorted(), "{choose}");
        let look = body("\nfn look(");
        assert!(look.contains("(why(&s.quiet, now, windows), over(&s.quiet, now))"));
        assert!(look.contains("    if ended {\n        let ((), after) = settings::update(|s| (s.quiet.asked, s.quiet.until) = (false, None));\n        tell_settings(app, &after);\n    }\n"));
        assert!(look.contains("if was == next && !ended {\n        return;\n    }"));
        assert!(look.contains("if was.is_some() != next.is_some() {\n        crate::tell_quiet(app, next.is_some());\n    }\n    crate::tray::quieted(app);"));
        assert!(!look.contains("hold(&ONE)"), "its callers hold it");
        let watch = include_str!("cover.rs").replace("\r\n", "\n");
        let watch = &watch[..watch.find("#[cfg(test)]").unwrap()];
        let look = "            crate::quiet::heard(&app, settled.look(crate::quiet::there(locked, state), asks_quiet(state, front)));\n";
        assert_eq!(watch.matches(look).count(), 2, "as it starts, and at every look");
        let every = watch.rfind(look).unwrap();
        assert!(watch.contains("crate::quiet::by_windows(state, front, heeds && windows_ext::focus_session())"), "a focus session, only if heeded");
        assert!(watch.find("thread::sleep(EVERY);").unwrap() < every && every < watch.find("if !status.open {").unwrap(), "hidden or not");
    }
}
