//! Fritz's hop to a card (plan 18, M7): where he stands beside it, and
//! whether a window covers it, as pure functions over what Windows says.
//! The shell asks them before he goes (`avatar_visit`); the walk over the
//! real windows is `windows_ext::card_cover`.

use crate::windows_ext::{intersects, passes_clicks, Bounds};

/// How far he stands from the card, in pixels at 100%.
#[allow(dead_code)] // the hop's (plan 18, M7), which asks for it next
pub const GAP: f64 = 12.0;

/// How far in from its edges a window must reach over the card to cover
/// it, in pixels at 100%: a shadow or a border touching it doesn't.
pub const INSET: f64 = 4.0;

/// The most windows the cover walk reads before it gives up and counts the
/// card covered.
pub const WALK_CAP: usize = 2048;

/// Pixels at `scale`, rounded: `px` at 100%.
fn scaled(px: f64, scale: f64) -> i32 {
    let s = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    #[allow(clippy::cast_possible_truncation)]
    let v = (px * s).round() as i32;
    v
}

/// Where his window goes so he stands beside `card`: its top-left corner,
/// in physical pixels; none when there is no room. `window` and `body` are
/// where his window and his body (his hit boxes, all of them) are now, so
/// his body keeps its place in his window; `work` is the work area he must
/// stay wholly in, and `scale` its pixels to a CSS pixel.
///
/// He stands on the side of the card that faces the middle of the work
/// area, `GAP` off it, his feet level with its foot, his window moved into
/// the work area if it is off it. If his body would then still overlap the
/// card, he tries the other side; with no room there either, none. Pure.
#[allow(dead_code)] // the hop's (plan 18, M7), which asks for it next
pub fn spot_beside(card: Bounds, window: Bounds, body: Bounds, work: Bounds, scale: f64) -> Option<(i32, i32)> {
    let (w, h) = (window.width(), window.height());
    let inside = body.left >= window.left && body.top >= window.top && body.right <= window.right && body.bottom <= window.bottom;
    if w <= 0 || h <= 0 || w > work.width() || h > work.height() || body.width() <= 0 || body.height() <= 0 || !inside {
        return None;
    }
    // His body within his window.
    let (left, top, right, bottom) = (body.left - window.left, body.top - window.top, body.right - window.left, body.bottom - window.top);
    let gap = scaled(GAP, scale);
    // His feet at the card's foot.
    let y = (card.bottom - bottom).clamp(work.top, work.bottom - h);
    // The card's middle left of the work area's: he stands on its right.
    let to_right = i64::from(card.left) + i64::from(card.right) < i64::from(work.left) + i64::from(work.right);
    let right_of = card.right.saturating_add(gap) - left;
    let left_of = card.left.saturating_sub(gap) - right;
    let sides = if to_right { [right_of, left_of] } else { [left_of, right_of] };
    sides.into_iter().find_map(|x| {
        let x = x.clamp(work.left, work.right - w);
        let at = Bounds { left: x + left, top: y + top, right: x + right, bottom: y + bottom };
        (!intersects(at, card)).then_some((x, y))
    })
}

/// A top-level window, as the cover walk reads it: each read made only when
/// the ones before it didn't settle whether it counts.
pub trait Laid {
    fn id(&self) -> isize;
    fn class(&self) -> String;
    fn visible(&self) -> bool;
    fn minimised(&self) -> bool;
    fn cloaked(&self) -> bool;
    fn ex(&self) -> u32;
    /// Its alpha, for a layered window with one set; none for any other.
    fn alpha(&self) -> Option<u8>;
    /// Its frame as drawn (DWM's extended frame bounds, without the
    /// invisible border `GetWindowRect` adds), in physical pixels.
    fn frame(&self) -> Option<Bounds>;
    fn pid(&self) -> u32;
    /// Whether the desktop's icons are in it (a `SHELLDLL_DefView` child).
    fn holds_icons(&self) -> bool;
}

/// What keeps him from a card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cover {
    /// A window over it: its class and process, never its title.
    Window { class: String, pid: u32 },
    /// The walk lost its place (a window went mid-walk, or the walk ended
    /// before the desktop).
    Lost,
    /// More windows than the walk reads.
    TooMany,
}

impl std::fmt::Display for Cover {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Window { class, pid } => write!(f, "a window covers the card (class {class}, pid {pid})"),
            Self::Lost => f.write_str("the windows changed while they were looked at"),
            Self::TooMany => write!(f, "more than {WALK_CAP} windows to look at"),
        }
    }
}

/// The desktop's own layers: the icons and the wallpaper's hosts. Nothing
/// of an app.
fn desktop_layer(class: &str) -> bool {
    matches!(class, "WorkerW" | "SHELLDLL_DefView")
}

/// Layered with no alpha: drawn, but nothing of it shows.
const LAYERED: u32 = 0x0008_0000;

/// Whether a window over `card` keeps him from it: `from_top` is the
/// top-level windows from the top of the z-order down (`None` where the
/// walk lost its place), `ours` his own window, `work` the work area the
/// card is clipped to, `scale` its pixels to a CSS pixel.
///
/// The walk ends at the desktop: `Progman`, or the window that holds the
/// desktop's icons (on Windows 10 that is a `WorkerW` above `Progman`, and
/// Show desktop raises it over every window). All below it is wallpaper,
/// or hidden behind the desktop. It passes over his own window; those not
/// visible, minimised or cloaked (on another desktop, a suspended app, the
/// Start menu closed); those that pass clicks through; layered ones with an
/// alpha of 0; the desktop's other layers; and those with no area. Every
/// other window counts, other apps' topmost ones, menus, tooltips and
/// toasts, the Start menu while it is open, a taskbar shown over the card
/// (one docked is off the work area, which the card is clipped to), and
/// Fritz's own Settings and prompt among them: it covers the card if its
/// frame meets the card drawn `INSET` in from its edges. A walk that loses
/// its place, passes `cap`, or ends before the desktop counts as covered.
/// Pure.
pub fn card_covered<W: Laid>(
    from_top: impl Iterator<Item = Option<W>>,
    card: Bounds,
    ours: isize,
    work: Bounds,
    scale: f64,
    cap: usize,
) -> Result<(), Cover> {
    let inset = scaled(INSET, scale);
    let clipped = Bounds {
        left: card.left.max(work.left),
        top: card.top.max(work.top),
        right: card.right.min(work.right),
        bottom: card.bottom.min(work.bottom),
    };
    let inner = Bounds {
        left: clipped.left.saturating_add(inset),
        top: clipped.top.saturating_add(inset),
        right: clipped.right.saturating_sub(inset),
        bottom: clipped.bottom.saturating_sub(inset),
    };
    // A card too small to draw in by that much is looked at whole.
    let inner = if inner.width() > 0 && inner.height() > 0 { inner } else { clipped };
    for (seen, w) in from_top.enumerate() {
        if seen >= cap {
            return Err(Cover::TooMany);
        }
        let Some(w) = w else {
            return Err(Cover::Lost);
        };
        if w.id() == ours {
            continue;
        }
        let class = w.class();
        if class == "Progman" || (class == "WorkerW" && w.holds_icons()) {
            return Ok(());
        }
        if desktop_layer(&class) || !w.visible() || w.minimised() || w.cloaked() {
            continue;
        }
        let ex = w.ex();
        if passes_clicks(ex) || (ex & LAYERED != 0 && w.alpha() == Some(0)) {
            continue;
        }
        let Some(frame) = w.frame() else {
            continue;
        };
        if frame.width() > 0 && frame.height() > 0 && intersects(frame, inner) {
            return Err(Cover::Window { class, pid: w.pid() });
        }
    }
    Err(Cover::Lost)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn b(left: i32, top: i32, right: i32, bottom: i32) -> Bounds {
        Bounds { left, top, right, bottom }
    }

    const WORK: Bounds = Bounds { left: 0, top: 0, right: 1920, bottom: 1032 };

    /// His window, 400 by 600 at (1500, 400), his body 120 to 280 across and
    /// 100 to 580 down in it.
    const WINDOW: Bounds = Bounds { left: 1500, top: 400, right: 1900, bottom: 1000 };
    const BODY: Bounds = Bounds { left: 1620, top: 500, right: 1780, bottom: 980 };

    /// Where his body would be with his window at `at`.
    fn body_at(at: (i32, i32)) -> Bounds {
        b(at.0 + 120, at.1 + 100, at.0 + 280, at.1 + 580)
    }

    #[test]
    fn he_stands_beside_the_card_on_the_side_facing_the_middle() {
        // A card on the left half: he stands on its right, 12 px off, his
        // feet level with its foot.
        let card = b(100, 600, 400, 800);
        let at = spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap();
        assert_eq!(at, (400 + 12 - 120, 800 - 580));
        assert_eq!(body_at(at).left, card.right + 12);
        assert_eq!(body_at(at).bottom, card.bottom);
        // On the right half: on its left.
        let card = b(1300, 300, 1600, 600);
        let at = spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap();
        assert_eq!(body_at(at).right, card.left - 12);
        assert_eq!(body_at(at).bottom, card.bottom);
        // Its middle on the work area's: the left first.
        let card = b(860, 300, 1060, 600);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap()).right, 848);
        // The gap grows with the scale: 18 at 150%, 27 at 225%.
        let card = b(100, 300, 400, 600);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 1.5).unwrap()).left, 418);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 2.25).unwrap()).left, 427);
        // Rounded, at a scale of your own: 15.6 is 16.
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 1.3).unwrap()).left, 416);
        // A bad scale is 100%.
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, f64::NAN).unwrap()).left, 412);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 0.0).unwrap()).left, 412);
        // On a work area not at the screen's corner (a taskbar on the left,
        // or another monitor in a test): its middle, not the screen's.
        let work = b(1920, 0, 3840, 1032);
        let card = b(2000, 300, 2300, 600);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, work, 1.0).unwrap()).left, 2312);
    }

    #[test]
    fn he_stays_on_the_work_area_and_off_the_card() {
        // His feet would be below the work area's foot: his window comes up
        // into it, his feet higher than the card's.
        let card = b(100, 800, 400, 1032);
        let at = spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap();
        assert_eq!(at.1, 1032 - 600);
        // Above its top, likewise down.
        let card = b(100, 0, 400, 100);
        assert_eq!(spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap().1, 0);
        // A card at the left edge, wider than the room on its left: he goes
        // on its right, as it faces the middle.
        let card = b(0, 300, 300, 600);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap()).left, 312);
        // On the right half: on its left, as it faces the middle.
        let card = b(1500, 300, 1700, 600);
        assert_eq!(body_at(spot_beside(card, WINDOW, BODY, WORK, 1.0).unwrap()).right, 1500 - 12);
        // His body to one side of his window: on the card's right his
        // window would run off the work area, and brought back onto it, his
        // body would be on the card; so he goes to its left.
        let window = b(0, 0, 400, 600);
        let body = b(20, 0, 180, 580);
        let narrow = b(0, 0, 1000, 1032);
        let card = b(240, 300, 700, 600);
        let at = spot_beside(card, window, body, narrow, 1.0).unwrap();
        assert_eq!(at.0 + 180, 240 - 12);
        // With room on its right, the right.
        let card = b(240, 300, 500, 600);
        assert_eq!(spot_beside(card, window, body, narrow, 1.0).unwrap().0 + 20, 512);
        // Likewise the other way: his body to the right of his window, a
        // card on the right half with no room on its left, so its right.
        let body = b(220, 0, 380, 580);
        let card = b(300, 300, 760, 600);
        assert_eq!(spot_beside(card, window, body, narrow, 1.0).unwrap().0 + 220, 772);
        // No room either side: none, and he does it where he stands.
        let card = b(150, 300, 850, 600);
        assert_eq!(spot_beside(card, WINDOW, BODY, narrow, 1.0), None);
    }

    #[test]
    fn he_never_goes_where_he_cant_be_whole() {
        let card = b(100, 300, 400, 600);
        // His window bigger than the work area.
        assert_eq!(spot_beside(card, WINDOW, BODY, b(0, 0, 399, 1032), 1.0), None);
        assert_eq!(spot_beside(card, WINDOW, BODY, b(0, 0, 1920, 599), 1.0), None);
        // A window or body with no area, or a body not in his window.
        assert_eq!(spot_beside(card, b(1500, 400, 1500, 1000), BODY, WORK, 1.0), None);
        assert_eq!(spot_beside(card, WINDOW, b(1620, 500, 1620, 980), WORK, 1.0), None);
        assert_eq!(spot_beside(card, WINDOW, b(1620, 500, 1780, 500), WORK, 1.0), None);
        assert_eq!(spot_beside(card, WINDOW, b(1499, 500, 1780, 980), WORK, 1.0), None);
        assert_eq!(spot_beside(card, WINDOW, b(1620, 500, 1780, 1001), WORK, 1.0), None);
        // Exactly the work area's size fits.
        let tight = b(0, 0, 400, 600);
        assert!(spot_beside(b(0, 0, 10, 10), WINDOW, BODY, tight, 1.0).is_some());
        // No overflow at the far edges of the screen.
        let far = b(i32::MIN / 2, i32::MIN / 2, i32::MAX / 2, i32::MAX / 2);
        assert!(spot_beside(b(i32::MAX / 2 - 10, 0, i32::MAX / 2, 10), WINDOW, BODY, far, 1.0).is_some());
    }

    /// A window the test lays out, counting what is read of it.
    #[derive(Clone)]
    struct Fake {
        id: isize,
        class: &'static str,
        visible: bool,
        minimised: bool,
        cloaked: bool,
        ex: u32,
        alpha: Option<u8>,
        frame: Option<Bounds>,
        pid: u32,
        icons: bool,
        reads: std::rc::Rc<Cell<u32>>,
    }

    impl Fake {
        fn new(class: &'static str, frame: Bounds) -> Self {
            Self {
                id: 7,
                class,
                visible: true,
                minimised: false,
                cloaked: false,
                ex: 0,
                alpha: None,
                frame: Some(frame),
                pid: 4242,
                icons: false,
                reads: std::rc::Rc::default(),
            }
        }
    }

    impl Laid for Fake {
        fn id(&self) -> isize {
            self.id
        }
        fn class(&self) -> String {
            self.class.to_owned()
        }
        fn visible(&self) -> bool {
            self.visible
        }
        fn minimised(&self) -> bool {
            self.minimised
        }
        fn cloaked(&self) -> bool {
            self.cloaked
        }
        fn ex(&self) -> u32 {
            self.ex
        }
        fn alpha(&self) -> Option<u8> {
            self.alpha
        }
        fn frame(&self) -> Option<Bounds> {
            self.reads.set(self.reads.get() + 1);
            self.frame
        }
        fn pid(&self) -> u32 {
            self.pid
        }
        fn holds_icons(&self) -> bool {
            self.icons
        }
    }

    const CARD: Bounds = Bounds { left: 100, top: 100, right: 400, bottom: 300 };
    const OURS: isize = 99;

    /// The desktop, where every walk that gets there ends.
    fn desktop() -> Fake {
        Fake::new("Progman", b(0, 0, 1920, 1080))
    }

    /// `windows` from the top, then the desktop.
    fn walk(windows: &[Fake], card: Bounds, work: Bounds, scale: f64, cap: usize) -> Result<(), Cover> {
        card_covered(windows.iter().cloned().chain([desktop()]).map(Some), card, OURS, work, scale, cap)
    }

    fn covered(windows: &[Fake]) -> Result<(), Cover> {
        walk(windows, CARD, WORK, 1.0, WALK_CAP)
    }

    fn over() -> Fake {
        Fake::new("Notepad", b(200, 150, 600, 500))
    }

    #[test]
    fn a_window_over_the_card_keeps_him_from_it() {
        assert_eq!(covered(&[]), Ok(()), "no windows but the desktop");
        assert_eq!(covered(&[over()]), Err(Cover::Window { class: "Notepad".to_owned(), pid: 4242 }));
        // Named by its class and process, never its title.
        assert_eq!(
            Cover::Window { class: "Notepad".to_owned(), pid: 4242 }.to_string(),
            "a window covers the card (class Notepad, pid 4242)"
        );
        // Below Progman, all is wallpaper.
        assert_eq!(covered(&[desktop(), over()]), Ok(()));
        // The icons' WorkerW (Windows 10) is the desktop too: Show desktop
        // raises it over every window, which it then hides. Another WorkerW
        // is passed over.
        let icons = Fake { icons: true, ..Fake::new("WorkerW", b(0, 0, 1920, 1080)) };
        assert_eq!(covered(&[icons.clone(), over()]), Ok(()));
        assert!(covered(&[Fake::new("WorkerW", b(0, 0, 1920, 1080)), over()]).is_err());
        // Only a WorkerW holding them: the icons don't make any window the desktop.
        assert!(covered(&[Fake { icons: true, ..over() }]).is_err());
        // Beside the card, or touching it only within its 4 px edge.
        assert_eq!(covered(&[Fake::new("Notepad", b(400, 100, 600, 300))]), Ok(()), "beside it");
        assert_eq!(covered(&[Fake::new("Notepad", b(0, 0, 104, 1032))]), Ok(()), "within its left edge");
        assert!(covered(&[Fake::new("Notepad", b(0, 0, 105, 1032))]).is_err(), "a pixel past");
        assert_eq!(covered(&[Fake::new("Notepad", b(0, 296, 1920, 1032))]), Ok(()), "within its foot");
        assert!(covered(&[Fake::new("Notepad", b(0, 295, 1920, 1032))]).is_err());
        // The edge grows with the scale: 6 px at 150%.
        let at = |scale| walk(&[Fake::new("Notepad", b(0, 0, 106, 1032))], CARD, WORK, scale, WALK_CAP);
        assert_eq!(at(1.5), Ok(()));
        assert!(at(1.0).is_err());
        // Rounded, at a scale of your own: 5.2 is 5.
        let at = |right| walk(&[Fake::new("Notepad", b(0, 0, right, 1032))], CARD, WORK, 1.3, WALK_CAP);
        assert_eq!(at(105), Ok(()));
        assert!(at(106).is_err());
        // A card too small to draw in is looked at whole.
        let tiny = b(100, 100, 106, 106);
        let at = |f: Fake| walk(&[f], tiny, WORK, 1.0, WALK_CAP);
        assert!(at(Fake::new("Notepad", b(105, 105, 200, 200))).is_err());
        assert_eq!(at(Fake::new("Notepad", b(106, 106, 200, 200))), Ok(()));
    }

    #[test]
    fn only_windows_that_show_count() {
        let skipped = [
            Fake { id: OURS, ..over() },
            Fake { visible: false, ..over() },
            Fake { minimised: true, ..over() },
            Fake { cloaked: true, ..over() },
            Fake { ex: 0x20 | LAYERED, ..over() },
            Fake { ex: LAYERED, alpha: Some(0), ..over() },
            Fake::new("WorkerW", b(0, 0, 1920, 1080)),
            Fake::new("SHELLDLL_DefView", b(0, 0, 1920, 1080)),
            Fake { frame: Some(b(200, 150, 200, 500)), ..over() },
            Fake { frame: Some(b(200, 150, 600, 150)), ..over() },
            Fake { frame: None, ..over() },
        ];
        for s in &skipped {
            assert_eq!(covered(&[s.clone()]), Ok(()), "{} {:?}", s.class, s.frame);
            // Nor does one keep the walk from the window under it.
            assert!(covered(&[s.clone(), over()]).is_err(), "{} {:?}", s.class, s.frame);
        }
        let counted = [
            Fake { ex: 0x20, ..over() },
            Fake { ex: LAYERED, ..over() },
            Fake { ex: LAYERED, alpha: Some(1), ..over() },
            Fake { ex: LAYERED, alpha: None, ..over() },
            // An alpha is a layered window's only.
            Fake { ex: 0, alpha: Some(0), ..over() },
            Fake { ex: 0x8, ..over() },
            Fake::new("Windows.UI.Core.CoreWindow", b(0, 0, 1920, 1032)),
            Fake::new("#32768", b(150, 150, 300, 250)),
            Fake::new("tooltips_class32", b(150, 150, 300, 250)),
            Fake::new("Shell_TrayWnd", b(0, 250, 1920, 1032)),
        ];
        for c in &counted {
            assert!(covered(&[c.clone()]).is_err(), "{} {:x}", c.class, c.ex);
        }
    }

    #[test]
    fn only_the_card_on_the_work_area_counts_and_reads_are_made_only_when_needed() {
        // The card runs under the taskbar: what covers only that part
        // doesn't count, the taskbar docked there among them.
        let low = b(100, 900, 400, 1080);
        let at = |f: Fake, work| walk(&[f], low, work, 1.0, WALK_CAP);
        assert_eq!(at(Fake::new("Notepad", b(0, 1029, 1920, 1080)), WORK), Ok(()));
        assert!(at(Fake::new("Notepad", b(0, 1027, 1920, 1080)), WORK).is_err());
        assert_eq!(at(Fake::new("Shell_TrayWnd", b(0, 1032, 1920, 1080)), WORK), Ok(()));
        // A taskbar that hides itself leaves the whole screen the work area:
        // hidden, a sliver of it at the foot doesn't count; shown, it does.
        let whole = b(0, 0, 1920, 1080);
        assert_eq!(at(Fake::new("Shell_TrayWnd", b(0, 1078, 1920, 1126)), whole), Ok(()));
        assert!(at(Fake::new("Shell_TrayWnd", b(0, 1032, 1920, 1080)), whole).is_err());
        // Off the work area's left (a taskbar there): likewise.
        let right_of_bar = b(60, 0, 1920, 1032);
        let card = b(0, 100, 300, 300);
        assert_eq!(walk(&[Fake::new("Notepad", b(0, 100, 62, 300))], card, right_of_bar, 1.0, WALK_CAP), Ok(()));
        assert!(walk(&[Fake::new("Notepad", b(0, 100, 65, 300))], card, right_of_bar, 1.0, WALK_CAP).is_err());
        // A window passed over by its class, its flags or its style is never
        // asked for its frame.
        let hidden = Fake { visible: false, ..over() };
        let reads = hidden.reads.clone();
        assert_eq!(covered(&[hidden, Fake::new("WorkerW", b(0, 0, 1, 1)), Fake { cloaked: true, ..over() }]), Ok(()));
        assert_eq!(reads.get(), 0);
    }

    #[test]
    fn a_walk_that_loses_its_place_runs_long_or_misses_the_desktop_counts_as_covered() {
        let lost = card_covered([Some(Fake::new("Notepad", b(0, 0, 1, 1))), None].into_iter(), CARD, OURS, WORK, 1.0, WALK_CAP);
        assert_eq!(lost, Err(Cover::Lost));
        let many = std::iter::repeat_with(|| Some(Fake::new("Notepad", b(0, 0, 1, 1))));
        assert_eq!(card_covered(many, CARD, OURS, WORK, 1.0, 5), Err(Cover::TooMany));
        // The cap counts the desktop: four and it are five; five and it, six.
        let small = |n| vec![Fake::new("Notepad", b(0, 0, 1, 1)); n];
        assert_eq!(walk(&small(4), CARD, WORK, 1.0, 5), Ok(()));
        assert_eq!(walk(&small(5), CARD, WORK, 1.0, 5), Err(Cover::TooMany));
        // Ended before the desktop (a window moved to the bottom mid-walk,
        // or no top window at all): it can't say, so covered.
        let ended = card_covered(small(3).into_iter().map(Some), CARD, OURS, WORK, 1.0, WALK_CAP);
        assert_eq!(ended, Err(Cover::Lost));
        assert_eq!(card_covered(std::iter::empty::<Option<Fake>>(), CARD, OURS, WORK, 1.0, WALK_CAP), Err(Cover::Lost));
        assert_eq!(Cover::Lost.to_string(), "the windows changed while they were looked at");
        assert_eq!(Cover::Window { class: "X".to_owned(), pid: 1 }.to_string(), "a window covers the card (class X, pid 1)");
        assert_eq!(Cover::TooMany.to_string(), "more than 2048 windows to look at");
    }
}
