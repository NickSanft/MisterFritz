//! How much of the primary monitor's left the desktop's icons take, so a
//! widget the owner hasn't placed starts clear of them (plan 22, R6): the
//! icons draw over the study scene, and a card under them is read through
//! their names.
//!
//! Explorer is asked three things of its list of icons, each a message whose
//! answer is a number: how far apart they are, how many there are, and, as a
//! window, whether it is shown. Not where each one is: that needs memory of
//! ours inside Explorer. So this is where they usually are, from the left,
//! a column at a time, as Windows puts them until they are dragged.
//!
//! And, after a click on the desktop, a fourth: how many are picked, which
//! says whether the click was an icon's ([`picked`]).

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::HiDpi::GetSystemMetricsForDpi;
use windows::Win32::UI::WindowsAndMessaging::{
    FindWindowExW, FindWindowW, IsWindowVisible, SendMessageTimeoutW, SMTO_ABORTIFHUNG,
    SM_CXICONSPACING,
};

use crate::windows_ext::Bounds;
use crate::workerw::Monitor;

/// `LVM_GETITEMCOUNT` and `LVM_GETITEMSPACING` (commctrl.h). The second's
/// answer is the grid's two steps, across in its low half.
const COUNT: u32 = 0x1004;
const SPACING: u32 = 0x1033;
/// `LVM_GETSELECTEDCOUNT`.
const PICKED: u32 = 0x1032;
/// How long Explorer may take over each, in milliseconds.
const WAIT_MS: u32 = 200;
/// How long an answer is good for: the study scene looks every 600 ms.
const FRESH: Duration = Duration::from_secs(30);
/// How long one is that the last doesn't bear out: Explorer may not have
/// laid its icons out anew yet, for a screen or a scale just changed.
const SOON: Duration = Duration::from_secs(2);
/// More than any icon's step, in physical pixels.
const STEP_MAX: i32 = 1000;

/// The desktop's icons as Explorer has them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// From one icon to the next, in physical pixels.
    pub across: i32,
    pub down: i32,
    pub count: i32,
    /// Not hidden by Show desktop icons.
    pub shown: bool,
}

/// The width the icons take from the work area's left, in physical pixels:
/// their columns, each filled down `work` before the next is begun; one of
/// them if there are none yet (Explorer lists them a while after sign-in),
/// or if it doesn't say (`usual`: Windows' own step); nothing while they are
/// hidden. At most the work area. Pure.
pub fn band(grid: Option<Grid>, usual: i32, work: Bounds) -> i32 {
    let step = |v: i32| (1..=STEP_MAX).contains(&v);
    let wide = match grid {
        Some(g) if !g.shown => 0,
        Some(g) if step(g.across) && step(g.down) => {
            let rows = (work.height() / g.down).max(1);
            let columns = g.count.max(1).saturating_add(rows - 1) / rows;
            columns.saturating_mul(g.across)
        }
        _ => usual.max(0),
    };
    wide.min(work.width().max(0))
}

/// What was read last, of which screen, and when.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Kept {
    on: (Bounds, u32),
    /// The grid's steps, once Explorer has said them.
    steps: Option<(i32, i32)>,
    band: i32,
    at: Instant,
    /// The reading before it had the same steps, on the same screen.
    steady: bool,
}

static KEPT: Mutex<Option<Kept>> = Mutex::new(None);

/// What is kept once Explorer said `grid` of the screen `on`: the widest
/// band of that grid since he started, so a card moves off a new column of
/// icons, and doesn't move back as one of them is deleted. Another grid
/// (the icons made larger, another scale) and icons hidden begin anew; when
/// Explorer doesn't say, what it said last holds. Pure.
fn settled(kept: Option<Kept>, on: (Bounds, u32), grid: Option<Grid>, usual: i32, at: Instant) -> Kept {
    let last = kept.filter(|k| k.on == on);
    let read = band(grid, usual, on.0);
    let Some(g) = grid else {
        return Kept { on, steps: last.and_then(|k| k.steps), band: last.map_or(read, |k| k.band), at, steady: false };
    };
    let steps = Some((g.across, g.down));
    let same = last.filter(|k| k.steps == steps);
    let widest = same.filter(|_| g.shown).map_or(read, |k| read.max(k.band));
    Kept { on, steps, band: widest, at, steady: same.is_some() }
}

/// Whether what is kept will do for `on` at `now`, or Explorer is asked
/// again. Pure.
fn holds(kept: Option<Kept>, on: (Bounds, u32), now: Instant) -> Option<i32> {
    let good = |k: &Kept| if k.steady { FRESH } else { SOON };
    kept.filter(|k| k.on == on && now.saturating_duration_since(k.at) < good(k)).map(|k| k.band)
}

/// The width the icons take of `primary`, in physical pixels from its work
/// area's left. Can wait on a busy Explorer: never on the main thread.
pub fn on(primary: &Monitor) -> i32 {
    let screen = (primary.work, primary.dpi);
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(band) = holds(*kept, screen, Instant::now()) {
        return band;
    }
    // SAFETY: a plain metric query.
    let usual = unsafe { GetSystemMetricsForDpi(SM_CXICONSPACING, primary.dpi) };
    let now = settled(*kept, screen, read(), usual, Instant::now());
    if kept.is_none_or(|k| k.band != now.band) {
        tracing::debug!(band = now.band, "the desktop's icons");
    }
    *kept = Some(now);
    now.band
}

/// The window `class` in `parent` (after `after`), if any.
fn child(parent: Option<HWND>, after: Option<HWND>, class: PCWSTR) -> Option<HWND> {
    // SAFETY: handles that may be stale (the call then fails), a class name,
    // and no title.
    unsafe { FindWindowExW(parent, after, class, PCWSTR::null()) }.ok().filter(|h| !h.0.is_null())
}

/// The list of icons: in Progman, or in a top-level WorkerW (Windows moves
/// it there as the wallpaper's layer is made, before Windows 11's 24H2).
fn list() -> Option<HWND> {
    // SAFETY: a class name and no title.
    let progman = unsafe { FindWindowW(w!("Progman"), PCWSTR::null()) }.ok().filter(|h| !h.0.is_null());
    let mut view = progman.and_then(|p| child(Some(p), None, w!("SHELLDLL_DefView")));
    let mut worker = None;
    while view.is_none() {
        worker = Some(child(None, worker, w!("WorkerW"))?);
        view = child(worker, None, w!("SHELLDLL_DefView"));
    }
    child(view, None, w!("SysListView32"))
}

/// Explorer's answer to a message with nothing in it but itself.
fn ask(list: HWND, message: u32) -> Option<usize> {
    let mut answer = 0usize;
    // SAFETY: a handle that may be stale (the call then fails), a message
    // that takes no pointer, and an out-pointer of ours.
    let sent = unsafe {
        SendMessageTimeoutW(list, message, WPARAM(0), LPARAM(0), SMTO_ABORTIFHUNG, WAIT_MS, Some(&raw mut answer))
    };
    (sent.0 != 0).then_some(answer)
}

/// Whether any icon is picked: a click on one picks it, and one beside them
/// all lets go of them. None are while they are hidden. None if Explorer
/// doesn't say. Can wait on a busy Explorer: never on the main thread.
pub fn picked() -> Option<bool> {
    let list = list()?;
    // SAFETY: a plain query on a handle that may be stale.
    if !unsafe { IsWindowVisible(list) }.as_bool() {
        return Some(false);
    }
    ask(list, PICKED).map(|n| n > 0)
}

fn read() -> Option<Grid> {
    let list = list()?;
    let steps = ask(list, SPACING)?;
    let count = ask(list, COUNT)?;
    // SAFETY: a plain query on a handle that may be stale.
    let shown = unsafe { IsWindowVisible(list) }.as_bool();
    let half = |v: usize| i32::from(u16::try_from(v & 0xffff).unwrap_or(0));
    Some(Grid { across: half(steps), down: half(steps >> 16), count: i32::try_from(count).unwrap_or(i32::MAX), shown })
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORK: Bounds = Bounds { left: 0, top: 0, right: 3840, bottom: 2400 };
    const OWNERS: Grid = Grid { across: 152, down: 196, count: 8, shown: true };

    #[test]
    fn the_icons_fill_columns_from_the_left() {
        // The owner's own: 3840x2400 at 200%, 12 to a column.
        assert_eq!(band(Some(OWNERS), 150, WORK), 152);
        assert_eq!(band(Some(Grid { count: 12, ..OWNERS }), 150, WORK), 152);
        assert_eq!(band(Some(Grid { count: 13, ..OWNERS }), 150, WORK), 2 * 152);
        assert_eq!(band(Some(Grid { count: 25, ..OWNERS }), 150, WORK), 3 * 152);
        // More than the screen holds, and a screen shorter than an icon.
        for count in [i32::MAX, 1 << 28] {
            assert_eq!(band(Some(Grid { count, ..OWNERS }), 150, WORK), 3840, "{count}");
        }
        let slit = Bounds { bottom: 100, ..WORK };
        assert_eq!(band(Some(Grid { count: 3, ..OWNERS }), 150, slit), 3 * 152);
    }

    #[test]
    fn one_column_is_kept_for_them_until_they_are_known() {
        assert_eq!(band(Some(Grid { count: 0, ..OWNERS }), 150, WORK), 152, "not listed yet");
        assert_eq!(band(None, 150, WORK), 150, "no Explorer");
        for (across, down) in [(0, 196), (152, 0), (1001, 196), (152, 1001)] {
            assert_eq!(band(Some(Grid { across, down, ..OWNERS }), 150, WORK), 150, "{across} by {down}");
        }
        assert_eq!(band(None, -1, WORK), 0);
    }

    #[test]
    fn hidden_they_take_none() {
        assert_eq!(band(Some(Grid { shown: false, ..OWNERS }), 150, WORK), 0);
    }

    #[test]
    fn a_card_moves_off_a_new_column_and_not_back() {
        let t = Instant::now();
        let on = (WORK, 192);
        let more = Some(Grid { count: 13, ..OWNERS });
        let one = settled(None, on, Some(OWNERS), 150, t);
        assert_eq!(one, Kept { on, steps: Some((152, 196)), band: 152, at: t, steady: false });
        let two = settled(Some(one), on, more, 150, t + FRESH);
        assert_eq!((two.band, two.at, two.steady), (304, t + FRESH, true));
        assert_eq!(settled(Some(two), on, Some(OWNERS), 150, t).band, 304);
        // Another screen or scale is another grid.
        assert_eq!(settled(Some(two), (WORK, 96), Some(OWNERS), 75, t).band, 152);
        assert_eq!(settled(Some(two), (Bounds { top: 48, ..WORK }, 192), Some(OWNERS), 150, t).band, 152);
    }

    #[test]
    fn what_passes_isnt_kept() {
        let t = Instant::now();
        let on = (WORK, 192);
        let two = settled(None, on, Some(Grid { count: 13, ..OWNERS }), 150, t);
        // Laid out anew, for a scale Explorer was slow to take or by the
        // owner: from what it is now.
        let small = Grid { across: 76, down: 98, ..OWNERS };
        let new = settled(Some(two), on, Some(small), 150, t);
        assert_eq!((new.band, new.steady), (76, false));
        // Hidden, they take none, and are there again when shown.
        let none = settled(Some(two), on, Some(Grid { shown: false, ..OWNERS }), 150, t);
        assert_eq!((none.band, none.steady), (0, true));
        assert_eq!(settled(Some(none), on, Some(OWNERS), 150, t).band, 152);
        // Explorer away: as it was, or a guess that gives way to its word.
        let away = settled(Some(two), on, None, 150, t);
        assert_eq!(away, Kept { steady: false, ..two });
        assert_eq!(settled(Some(away), on, Some(OWNERS), 150, t).band, 304);
        let guess = settled(None, on, None, 160, t);
        assert_eq!((guess.band, guess.steps, guess.steady), (160, None, false));
        assert_eq!(settled(Some(guess), on, Some(OWNERS), 160, t).band, 152);
        assert_eq!(settled(Some(two), (WORK, 96), None, 75, t).band, 75, "another scale's isn't this one's");
    }

    #[test]
    fn explorer_is_asked_now_and_then() {
        let t = Instant::now();
        let on = (WORK, 192);
        let first = settled(None, on, Some(OWNERS), 150, t);
        assert_eq!(holds(Some(first), on, t + SOON - Duration::from_millis(1)), Some(152));
        assert_eq!(holds(Some(first), on, t + SOON), None, "not borne out yet");
        let kept = Some(settled(Some(first), on, Some(OWNERS), 150, t));
        assert_eq!(holds(None, on, t), None);
        assert_eq!(holds(kept, on, t + FRESH - Duration::from_millis(1)), Some(152));
        assert_eq!(holds(kept, on, t + FRESH), None);
        assert_eq!(holds(kept, (WORK, 96), t), None, "another scale");
    }

    /// As it is on whatever PC runs this, Explorer or none.
    #[test]
    fn it_answers_here() {
        let all = crate::workerw::monitors();
        let m = all.iter().find(|m| m.primary).unwrap_or(&all[0]);
        assert!((0..=m.work.width()).contains(&on(m)));
        if let Some(g) = read() {
            assert!(g.count >= 0 && (0..=0xffff).contains(&g.across) && (0..=0xffff).contains(&g.down), "{g:?}");
        }
    }
}
