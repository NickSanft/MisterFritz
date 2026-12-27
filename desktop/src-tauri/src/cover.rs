//! Fritz steps aside for a fullscreen app and for the lock screen: once a
//! second, if the session is locked, or another app's window covers a monitor
//! he stands on (a borderless-fullscreen game, a fullscreen video), he is
//! parked; when it goes, he comes back — but only if it was this watch that
//! parked him. A Hide from the tray or hotkey is the owner's: the watch never
//! undoes it, and only the owner's is saved (`overlay_windows::owner_parked`).
//!
//! It also tells his page whether the owner is away (plan 22, R13): no key
//! or mouse for [`AWAY_AFTER`], read from the session's last input as it
//! changes. Only that is told, to his window alone, and nothing is logged.
//! After five minutes of it nobody is there, and he goes easy on the PC
//! (easy.rs; plan 26, E6): the study's pages are told that too, but not why.
//!
//! And whether Windows says the owner is busy, for his quiet (quiet.rs, plan
//! 22, R16).

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use tauri::AppHandle;

use crate::windows_ext::{self, Bounds};

const EVERY: Duration = Duration::from_secs(1);

/// What the watch last heard of the lock, for a hotkey's gate, which runs
/// inside `WM_HOTKEY` and must never wait on Windows' session service:
/// 0 unknown, 1 unlocked, 2 locked.
static LOCKED: AtomicU8 = AtomicU8::new(0);
/// The shell's notification state as the watch last heard it; -1 unknown.
static NOTIFICATION: AtomicI32 = AtomicI32::new(-1);
/// Another app's fullscreen window was in front at the watch's last look.
static FULLSCREEN: AtomicBool = AtomicBool::new(false);

/// How long with no key or mouse before the owner counts as away.
pub const AWAY_AFTER: Duration = Duration::from_secs(60);
/// The owner was away at the watch's last look.
static AWAY: AtomicBool = AtomicBool::new(false);

/// When the owner last pressed a key or moved the mouse, as the session's
/// last-input stamp changes: never its value, which wraps every 49 days,
/// and needs no clock of Windows' to compare with.
pub(crate) struct Idle {
    stamp: Option<u32>,
    since: Instant,
    /// Looks in a row Windows wouldn't say.
    unsaid: u32,
}

/// Looks in a row with no stamp before the owner counts as there: Windows
/// not saying can't leave them away for good.
const UNSAID_LIMIT: u32 = 3;

impl Idle {
    /// Begun at `now`, as if the owner had just been there.
    pub(crate) fn new(now: Instant) -> Self {
        Self { stamp: None, since: now, unsaid: 0 }
    }

    /// The stamp read at `now`: how long nobody has touched the PC. A new
    /// stamp is the owner there now. One look Windows won't give counts as no
    /// change; [`UNSAID_LIMIT`] in a row, as the owner there, as his page
    /// counts them when it can't ask.
    pub(crate) fn untouched(&mut self, stamp: Option<u32>, now: Instant) -> Duration {
        if stamp.is_none() {
            self.unsaid = self.unsaid.saturating_add(1);
            if self.unsaid >= UNSAID_LIMIT {
                return Duration::ZERO;
            }
        } else {
            self.unsaid = 0;
            if stamp != self.stamp {
                self.stamp = stamp;
                self.since = now;
            }
        }
        now.saturating_duration_since(self.since)
    }
}

/// Whether the owner was away at the watch's last look, for his page as it
/// starts (`avatar_away`).
pub fn away() -> bool {
    AWAY.load(Ordering::SeqCst)
}

/// Keep whether the owner is away; whether that changed.
fn remember_away(away: bool) -> bool {
    AWAY.swap(away, Ordering::SeqCst) != away
}

/// Keep what the watch heard, for [`locked`], [`busy`] and [`fullscreen`];
/// whether any of it changed.
fn remember(locked: Option<bool>, notification: Option<i32>, fullscreen: bool) -> bool {
    let lock = locked.map_or(0, |l| if l { 2 } else { 1 });
    let note = notification.unwrap_or(-1);
    // Each swapped whatever the others say.
    let lock_changed = LOCKED.swap(lock, Ordering::SeqCst) != lock;
    let note_changed = NOTIFICATION.swap(note, Ordering::SeqCst) != note;
    let front_changed = FULLSCREEN.swap(fullscreen, Ordering::SeqCst) != fullscreen;
    lock_changed || note_changed || front_changed
}

/// Whether another app's fullscreen window was in front, on any monitor,
/// at the watch's last look (the prompt's gate asks Windows itself; the
/// mouse hook, which may not wait, asks this).
pub fn fullscreen() -> bool {
    FULLSCREEN.load(Ordering::SeqCst)
}

/// Whether the session was locked at the watch's last look (about a second
/// ago, longer just after a wake); `None` if Windows won't say, or before
/// its first look.
pub fn locked() -> Option<bool> {
    match LOCKED.load(Ordering::SeqCst) {
        2 => Some(true),
        1 => Some(false),
        _ => None,
    }
}

/// The lock for a hotkey's gate: the watch's `cached` answer, unless it
/// says locked. Then Windows is asked (`ask`), since the cache can still say
/// so just after the owner signed back in; a key can't be pressed while the
/// session really is locked, so this is rare, and never slows a press.
pub fn lock_now(cached: Option<bool>, ask: impl FnOnce() -> Option<bool>) -> Option<bool> {
    if cached == Some(true) {
        ask()
    } else {
        cached
    }
}

/// What the owner is busy with, for a hotkey's gate: the watch's `cached`
/// answer, unless it says busy. Then the shell is asked again (`ask`), since
/// a game quit or presentation mode turned off a moment ago can still be in
/// the cache; that costs a call only while it says busy.
pub fn busy_now(cached: Option<&'static str>, ask: impl FnOnce() -> Option<&'static str>) -> Option<&'static str> {
    if cached.is_some() {
        ask()
    } else {
        None
    }
}

/// What the shell said the owner was busy with at the watch's last look
/// (a Direct3D fullscreen app, presentation mode), if anything.
pub fn busy() -> Option<&'static str> {
    windows_ext::busy_state(NOTIFICATION.load(Ordering::SeqCst))
}

/// What the log names as covering him while the session is locked.
const LOCK_SCREEN: &str = "the lock screen";

/// What covers Fritz, for the log, or `None`. While the session is locked it
/// is the lock screen, whatever window `app` would find (and `app` isn't
/// asked); otherwise it is `app`'s answer, another app's fullscreen window.
pub fn covered_by(locked: Option<bool>, app: impl FnOnce() -> Option<String>) -> Option<String> {
    if locked == Some(true) {
        Some(LOCK_SCREEN.to_owned())
    } else {
        app()
    }
}

/// The watch's one decision: `Some(on)` to park or unpark him, `None` to
/// leave him be. `cover_parked` says the current park is the watch's own.
/// Never while he is being arranged: the window is the owner's then, and a
/// park mid-drag would be dragged straight back on screen by the move loop.
pub fn decide(covered: bool, parked: bool, cover_parked: bool, arranging: bool) -> Option<bool> {
    if arranging {
        return None;
    }
    match (covered, parked) {
        (true, false) => Some(true),
        (false, true) if cover_parked => Some(false),
        _ => None,
    }
}

/// The watch's looks at whether he is covered, one after another: covered at
/// once, clear only at the second clear look running. A menu that no window
/// owns, or one just closing, uncovers an app's middle for a moment, and he
/// would come up over the film.
#[derive(Default)]
pub struct Looks {
    covered: bool,
}

impl Looks {
    /// What this look is to be acted on as, or `None` for not at all: not
    /// even as covered, or a Show of the owner's since would be undone.
    pub fn look(&mut self, covered: bool) -> Option<bool> {
        let before = std::mem::replace(&mut self.covered, covered);
        (covered || !before).then_some(covered)
    }
}

/// What Windows asks his quiet for at this look, `state` and `front` being
/// what the watch has just heard. A focus session is asked for only while the
/// owner has him heed Windows.
fn asks_quiet(state: Option<i32>, front: bool) -> Option<crate::quiet::Why> {
    let heeds = crate::settings::peek(|s| s.quiet.with_windows);
    crate::quiet::by_windows(state, front, heeds && windows_ext::focus_session())
}

pub fn start(app: AppHandle) {
    let spawned = thread::Builder::new()
        .name("fritz-cover-watch".into())
        .spawn(move || {
            // Whether Windows answers here at all: `None` means the lock screen
            // can only be seen as a fullscreen window, as before.
            let locked = windows_ext::session_locked();
            tracing::info!(?locked, "cover watch started");
            let (state, front) = (windows_ext::notification_state(), windows_ext::fullscreen_foreground().is_some());
            remember(locked, state, front);
            crate::hook::poke();
            let mut settled = crate::quiet::Settled::default();
            crate::quiet::heard(&app, settled.look(crate::quiet::there(locked, state), asks_quiet(state, front)));
            let mut idle = Idle::new(Instant::now());
            let mut looks = Looks::default();
            loop {
                thread::sleep(EVERY);
                // Each tick, whatever Fritz is doing, for the prompt's gate
                // and the mouse hook's, which looks again when it changed.
                let locked = windows_ext::session_locked();
                let front = windows_ext::fullscreen_foreground().is_some();
                let state = windows_ext::notification_state();
                if remember(locked, state, front) {
                    crate::hook::poke();
                }
                crate::quiet::heard(&app, settled.look(crate::quiet::there(locked, state), asks_quiet(state, front)));
                crate::tray::resized(&app);
                // Away or back: his page holds a reminder up meanwhile.
                let untouched = idle.untouched(windows_ext::last_input(), Instant::now());
                if remember_away(untouched >= AWAY_AFTER) {
                    crate::tell_away(&app, away());
                }
                // Nobody there at all: he goes easy.
                crate::easy::nobody(&app, untouched >= crate::easy::NOBODY_AFTER);
                let status = crate::overlay_windows::status(&app);
                if !status.open {
                    continue;
                }
                let Some(r) = crate::overlay_windows::live(&app) else {
                    continue;
                };
                let at = Bounds {
                    left: r.x,
                    top: r.y,
                    right: r.x.saturating_add(i32::try_from(r.width).unwrap_or(0)),
                    bottom: r.y.saturating_add(i32::try_from(r.height).unwrap_or(0)),
                };
                let covering = covered_by(locked, || windows_ext::covering_app(at));
                let Some(covered) = looks.look(covering.is_some()) else {
                    continue;
                };
                // Decided under the shell's park lock, against the state as it
                // is then, not as it was when this tick began.
                match crate::overlay_windows::set_covered(&app, covered) {
                    Some(true) => {
                        crate::tour_host::stop(&app, crate::tour::Stop::Fullscreen);
                        let by = covering.as_deref().unwrap_or("?");
                        tracing::info!(by, "Fritz's monitor is covered: parking him");
                    }
                    Some(false) => {
                        tracing::info!("Fritz's monitor is clear again: bringing him back");
                    }
                    None => {}
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "couldn't start the cover watch");
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{away, busy, busy_now, covered_by, decide, fullscreen, lock_now, locked, remember, remember_away, Idle, Looks, AWAY_AFTER};

    /// Covered is acted on at once, clear at the second look running, and the
    /// first clear one not at all.
    #[test]
    fn he_is_clear_only_at_the_second_clear_look() {
        let mut looks = Looks::default();
        assert_eq!(looks.look(false), Some(false), "never covered: clear");
        assert_eq!(looks.look(true), Some(true));
        assert_eq!(looks.look(true), Some(true));
        assert_eq!(looks.look(false), None, "a menu over its middle, perhaps");
        assert_eq!(looks.look(true), Some(true));
        assert_eq!(looks.look(false), None);
        assert_eq!(looks.look(false), Some(false));
        assert_eq!(looks.look(false), Some(false));
        let src = include_str!("cover.rs").replace("\r\n", "\n");
        let watch = &src[src.find("pub fn start(").unwrap()..src.find("#[cfg(test)]").unwrap()];
        assert!(watch.contains("let Some(covered) = looks.look(covering.is_some()) else {\n                    continue;"));
        assert!(watch.contains("set_covered(&app, covered)"));
    }

    /// Away once the last-input stamp has stood still a minute; back at its
    /// next change. A stamp Windows won't give changes nothing, and its
    /// value is never compared, so its wrap is nothing.
    #[test]
    fn the_owner_is_away_once_no_input_has_come_for_a_minute() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let away_at = |idle: &mut Idle, stamp, now| idle.untouched(stamp, now) >= AWAY_AFTER;
        let mut idle = Idle::new(t0);
        assert!(!away_at(&mut idle, Some(500), at(0)));
        assert!(!away_at(&mut idle, Some(500), at(59)));
        assert!(away_at(&mut idle, Some(500), at(60)), "a minute with no input");
        assert!(away_at(&mut idle, None, at(61)), "Windows not saying once is no input");
        assert!(away_at(&mut idle, None, at(62)));
        assert!(!away_at(&mut idle, None, at(63)), "three looks in a row: counted there");
        assert!(!away_at(&mut idle, None, at(64)));
        assert!(away_at(&mut idle, Some(500), at(65)), "the same stamp again: away still");
        assert!(!away_at(&mut idle, Some(3), at(66)), "a new stamp, even a smaller one: back");
        assert!(!away_at(&mut idle, None, at(100)));
        assert!(away_at(&mut idle, None, at(126)), "a run of no answers starts again after a stamp");
        // Begun with no stamp: the owner counts as there at the start.
        let mut idle = Idle::new(t0);
        assert!(!away_at(&mut idle, Some(9), at(30)), "the first stamp: there now");
        assert!(!away_at(&mut idle, Some(9), at(60)));
        assert!(away_at(&mut idle, Some(9), at(90)));
        let mut idle = Idle::new(t0);
        assert!(!away_at(&mut idle, None, at(30)));
        assert!(!away_at(&mut idle, None, at(31)));
        assert!(!away_at(&mut idle, None, at(600)), "Windows never saying: never away");
        assert_eq!(AWAY_AFTER, Duration::from_secs(60));
        // Told only when it changes.
        remember_away(false);
        assert!(remember_away(true) && away());
        assert!(!remember_away(true));
        assert!(remember_away(false) && !away());
    }

    /// Nobody there: told by the same look, at five minutes, and no longer at
    /// the first key.
    #[test]
    fn nobody_is_there_once_no_input_has_come_for_five_minutes() {
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_secs(s);
        let mut idle = Idle::new(t0);
        let nobody = |idle: &mut Idle, stamp, now| idle.untouched(stamp, now) >= crate::easy::NOBODY_AFTER;
        assert!(!nobody(&mut idle, Some(500), at(0)));
        assert!(!nobody(&mut idle, Some(500), at(299)));
        assert!(nobody(&mut idle, Some(500), at(300)));
        assert!(!nobody(&mut idle, Some(501), at(301)), "a key");
        assert_eq!(idle.untouched(Some(501), at(311)), Duration::from_secs(10));
        for s in 700..702 {
            assert!(nobody(&mut idle, None, at(s)), "Windows not saying, once or twice, is no key");
        }
        assert_eq!(idle.untouched(None, at(702)), Duration::ZERO, "never saying: the owner counts as there");
        let src = include_str!("cover.rs").replace("\r\n", "\n");
        let look = "let untouched = idle.untouched(windows_ext::last_input(), Instant::now());";
        let at = src.find(look).unwrap();
        let rest = &src[at..at + src[at..].find("let status =").unwrap()];
        assert!(rest.contains("if remember_away(untouched >= AWAY_AFTER) {\n                    crate::tell_away(&app, away());"));
        assert!(rest.contains("crate::easy::nobody(&app, untouched >= crate::easy::NOBODY_AFTER);"));
    }

    /// Not busy in the cache is trusted; busy is checked with the shell, and
    /// a game quit a moment ago no longer refuses the press.
    #[test]
    fn a_cached_busy_state_is_checked_with_the_shell() {
        assert_eq!(busy_now(Some("a Direct3D fullscreen app"), || None), None, "just quit");
        assert_eq!(busy_now(Some("presentation mode"), || Some("presentation mode")), Some("presentation mode"));
        assert_eq!(busy_now(None, || panic!("asked the shell")), None);
    }

    /// The cache is trusted unless it says locked; then Windows is asked,
    /// and a lock lifted a moment ago no longer refuses the press.
    #[test]
    fn a_cached_lock_is_checked_with_windows() {
        assert_eq!(lock_now(Some(true), || Some(false)), Some(false), "just signed in");
        assert_eq!(lock_now(Some(true), || Some(true)), Some(true));
        assert_eq!(lock_now(Some(true), || None), None);
        for cached in [Some(false), None] {
            assert_eq!(lock_now(cached, || panic!("asked Windows")), cached);
        }
    }

    /// The prompt's gate and the mouse hook's read what the watch last
    /// heard, never Windows: the lock as it was, the shell's busy states
    /// only, and a fullscreen app in front. The hook is poked only when
    /// something changed. One test, as the cells are the process's.
    #[test]
    fn the_watch_remembers_for_the_gates() {
        remember(None, None, false);
        assert!(remember(Some(true), Some(3), false));
        assert_eq!((locked(), busy(), fullscreen()), (Some(true), Some("a Direct3D fullscreen app"), false));
        assert!(!remember(Some(true), Some(3), false), "nothing changed");
        assert!(remember(Some(false), Some(2), false));
        assert_eq!((locked(), busy()), (Some(false), None));
        assert!(remember(Some(false), Some(2), true), "a fullscreen app came to the front");
        assert!(fullscreen());
        assert!(remember(Some(false), Some(2), false));
        assert!(remember(Some(false), Some(4), false), "the notification state alone");
        assert!(remember(None, Some(4), false), "the lock alone");
        assert!(remember(None, None, false));
        assert_eq!((locked(), busy(), fullscreen()), (None, None, false));
    }

    /// Locked, he is covered by the lock screen whatever is at a monitor's
    /// centre, and the window walk isn't made.
    #[test]
    fn the_lock_screen_covers_him() {
        let covering = covered_by(Some(true), || {
            panic!("the fullscreen test was asked while locked")
        });
        assert_eq!(covering.as_deref(), Some("the lock screen"));
    }

    /// Unlocked, or when Windows won't say, it is the fullscreen test alone.
    #[test]
    fn unlocked_it_is_the_fullscreen_test() {
        for locked in [Some(false), None] {
            assert_eq!(covered_by(locked, || None), None, "{locked:?}");
            assert_eq!(
                covered_by(locked, || Some("Game (pid 1)".to_owned())).as_deref(),
                Some("Game (pid 1)"),
                "{locked:?}"
            );
        }
    }

    #[test]
    fn steps_aside_for_fullscreen_and_comes_back() {
        assert_eq!(decide(false, false, false, false), None);
        assert_eq!(decide(true, false, false, false), Some(true));
        assert_eq!(
            decide(true, true, true, false),
            None,
            "still covered: stays parked"
        );
        assert_eq!(decide(false, true, true, false), Some(false));
    }

    #[test]
    fn never_undoes_the_owners_hide() {
        assert_eq!(
            decide(false, true, false, false),
            None,
            "hidden from the tray"
        );
        assert_eq!(decide(true, true, false, false), None);
    }

    /// Shown by the owner while the game is still up: the watch parks him
    /// again, as the fullscreen app still covers him.
    #[test]
    fn shown_over_a_game_steps_aside_again() {
        assert_eq!(decide(true, false, false, false), Some(true));
    }

    /// While the owner is arranging him, the watch keeps its hands off,
    /// whatever covers what; it acts on the first tick after Lock.
    #[test]
    fn never_while_arranging() {
        for (covered, parked, cover_parked) in [(true, false, false), (false, true, true)] {
            assert_eq!(decide(covered, parked, cover_parked, true), None);
        }
    }
}
