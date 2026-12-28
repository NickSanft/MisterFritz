//! Fritz's hop to a card (plan 18, M7): where he stands beside it, and
//! whether a window covers it, as pure functions over what Windows says,
//! and `plan`, which asks them in turn. The shell plans before it steps
//! the ask (`avatar_visit`); the walk over the real windows is
//! `windows_ext::card_cover`. The tour's panel is placed clear of him and
//! of the cards by `panel_spot` (plan 20, T3). The same walk says whether a
//! window hides a monitor's desktop, for the study scene (`work_hidden`).

use serde::{Deserialize, Serialize};

use crate::overlay_machine::Side;
use crate::windows_ext::{covers, intersects, is_shell_class, passes_clicks, Bounds};
use crate::workerw::Monitor;

/// How far he stands from the card, in pixels at 100%.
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

/// Where the tour's panel goes (plan 20, T3): its top-left corner, in
/// physical pixels, wholly on `work` (the work area of his monitor) where it
/// fits, and clear of his window `him` and of every card in `cards` where it
/// can be. `size` is the panel's, in physical pixels; `scale` the work
/// area's pixels to a CSS pixel. One window over a card refuses every visit
/// to it, so the panel never lies over one if any place is clear.
///
/// Tried in turn: beside him on the side facing the middle of the work
/// area, its foot level with his; the other side; above him, centred on
/// him; the work area's corners, top first; the middles of its top and
/// bottom. Each is `GAP` off him and in from the work area's edges where
/// there is room. The first clear of him and of the cards is taken; with
/// none clear, the one that overlaps them least, the earlier on a tie.
/// Pure.
pub fn panel_spot(size: (i32, i32), him: Bounds, cards: &[Bounds], work: Bounds, scale: f64) -> (i32, i32) {
    let (w, h) = (size.0.max(0), size.1.max(0));
    let gap = scaled(GAP, scale);
    // Into the work area, `gap` in from its edges where there is room;
    // flush with its start where it doesn't fit.
    let fit = |v: i32, len: i32, lo: i32, hi: i32| -> i32 {
        let room = if hi - lo - len >= 2 * gap { gap } else { 0 };
        v.clamp(lo + room, (hi - room - len).max(lo + room))
    };
    let middle = |a: i32, b: i32, len: i32| -> i32 {
        let twice = i64::from(a) + i64::from(b) - i64::from(len);
        i32::try_from(twice.div_euclid(2)).unwrap_or(a)
    };
    let to_right = i64::from(him.left) + i64::from(him.right) < i64::from(work.left) + i64::from(work.right);
    let right_of = (him.right.saturating_add(gap), him.bottom - h);
    let left_of = (him.left.saturating_sub(gap).saturating_sub(w), him.bottom - h);
    let (first, second) = if to_right { (right_of, left_of) } else { (left_of, right_of) };
    let tries = [
        first,
        second,
        (middle(him.left, him.right, w), him.top.saturating_sub(gap).saturating_sub(h)),
        (work.left, work.top),
        (work.right - w, work.top),
        (work.left, work.bottom - h),
        (work.right - w, work.bottom - h),
        (middle(work.left, work.right, w), work.top),
        (middle(work.left, work.right, w), work.bottom - h),
    ];
    let area = |a: Bounds, b: Bounds| -> i64 {
        let x = i64::from(a.right.min(b.right)) - i64::from(a.left.max(b.left));
        let y = i64::from(a.bottom.min(b.bottom)) - i64::from(a.top.max(b.top));
        if x > 0 && y > 0 { x * y } else { 0 }
    };
    // The first of the least overlap: the first clear one, where one is.
    tries
        .into_iter()
        .map(|(x, y)| {
            let at = (fit(x, w, work.left, work.right), fit(y, h, work.top, work.bottom));
            let panel = Bounds { left: at.0, top: at.1, right: at.0 + w, bottom: at.1 + h };
            (at, area(panel, him) + cards.iter().map(|&c| area(panel, c)).sum::<i64>())
        })
        .min_by_key(|&(_, over)| over)
        .map_or((work.left, work.top), |(at, _)| at)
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
    /// Whether one of its colours is see-through (a layered window's key).
    fn keyed(&self) -> bool;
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

impl Cover {
    /// What the tour says of it: only a window is the person's to move.
    pub fn why(&self) -> Why {
        match self {
            Self::Window { .. } => Why::Covered,
            Self::Lost | Self::TooMany => Why::Other,
        }
    }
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

/// What one window says of the card, by the cover walk's rules.
enum Seen {
    /// The desktop: all below it is wallpaper, or hidden behind it.
    Desktop,
    /// Nothing of it over the card.
    Passes,
    /// Over the card.
    Covers(Cover),
}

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
/// toasts, a taskbar shown over the card (one docked is off the work area,
/// which the card is clipped to), and Fritz's own Settings and prompt among
/// them: it covers the card if its frame meets the card drawn `INSET` in
/// from its edges. A walk that loses its place, passes `cap`, or ends
/// before the desktop counts as covered. The Start menu open is out of the
/// walk's reach on Windows 11 (`front_covers` looks at it). Pure.
pub fn card_covered<W: Laid>(
    from_top: impl Iterator<Item = Option<W>>,
    card: Bounds,
    ours: isize,
    work: Bounds,
    scale: f64,
    cap: usize,
) -> Result<(), Cover> {
    let inner = inner(card, work, scale);
    for (seen, w) in from_top.enumerate() {
        if seen >= cap {
            return Err(Cover::TooMany);
        }
        let Some(w) = w else {
            return Err(Cover::Lost);
        };
        match look(&w, inner, ours) {
            Seen::Desktop => return Ok(()),
            Seen::Passes => {}
            Seen::Covers(cover) => return Err(cover),
        }
    }
    Err(Cover::Lost)
}

/// Whether the window in front covers `card`, by the walk's rules
/// (`card_covered`), for the windows the walk can't reach: on Windows 11
/// the Start menu and Search (SearchHost's `Windows.UI.Core.CoreWindow`)
/// are in a band of their own over the desktop's windows, out of the
/// z-order `GetTopWindow` walks and out of `EnumWindows`. They close as
/// they lose the foreground, so while one is open it is in front. The
/// desktop in front covers nothing, nor does no window in front. Pure.
pub fn front_covers<W: Laid>(front: Option<W>, card: Bounds, ours: isize, work: Bounds, scale: f64) -> Result<(), Cover> {
    match front.map(|w| look(&w, inner(card, work, scale), ours)) {
        Some(Seen::Covers(cover)) => Err(cover),
        _ => Ok(()),
    }
}

/// Click-through to a layered window's owner, a tool's window, and one that
/// never takes the keyboard: the marks of an overlay.
const OVERLAY: u32 = 0x0000_0020 | 0x0000_0080 | 0x0800_0000;

/// Whether one window hides all of `work`, a monitor's work area, from
/// whoever looks: the study scene behind it needn't move then (plan 26, E3).
/// `from_top` is the top-level windows from the top of the z-order down, as
/// for `card_covered`, and `ours` this app's process.
///
/// The walk ends at the desktop, as his hop's does. Passed over are this
/// app's own windows, those not visible, minimised or cloaked, the shell's,
/// an overlay's, and a layered one unless it says it is solid all over; what
/// else can be seen through can't be told from here, and the scene behind
/// one stands still, no more. Two windows side by side hide it as well and
/// don't count. None where the walk lost its place: no news. Pure.
pub fn work_hidden<W: Laid>(from_top: impl Iterator<Item = Option<W>>, work: Bounds, ours: u32, cap: usize) -> Option<bool> {
    if work.width() <= 0 || work.height() <= 0 {
        return Some(false);
    }
    for w in from_top.take(cap) {
        let w = w?;
        // Most windows there are aren't shown: asked first.
        if !w.visible() || w.minimised() {
            continue;
        }
        let class = w.class();
        if is_desktop(&w, &class) {
            return Some(false);
        }
        let ex = w.ex();
        let solid = ex & OVERLAY == 0 && (ex & LAYERED == 0 || (w.alpha() == Some(u8::MAX) && !w.keyed()));
        if solid
            && !is_shell_class(&class)
            && w.pid() != ours
            && !w.cloaked()
            && w.frame().is_some_and(|f| covers(f, work))
        {
            return Some(true);
        }
    }
    Some(false)
}

/// Whether `w`, of `class`, is the desktop: all below it is wallpaper, or
/// hidden behind it.
fn is_desktop<W: Laid>(w: &W, class: &str) -> bool {
    class == "Progman" || (class == "WorkerW" && w.holds_icons())
}

/// The card clipped to `work` and drawn `INSET` in from its edges: what a
/// window's frame must meet to cover it.
fn inner(card: Bounds, work: Bounds, scale: f64) -> Bounds {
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
    if inner.width() > 0 && inner.height() > 0 {
        inner
    } else {
        clipped
    }
}

/// What `w` says of a card whose `inner` is that: each read made only when
/// those before it didn't settle it.
fn look<W: Laid>(w: &W, inner: Bounds, ours: isize) -> Seen {
    if w.id() == ours {
        return Seen::Passes;
    }
    let class = w.class();
    if is_desktop(w, &class) {
        return Seen::Desktop;
    }
    if desktop_layer(&class) || !w.visible() || w.minimised() || w.cloaked() {
        return Seen::Passes;
    }
    let ex = w.ex();
    if passes_clicks(ex) || (ex & LAYERED != 0 && w.alpha() == Some(0)) {
        return Seen::Passes;
    }
    match w.frame() {
        Some(frame) if frame.width() > 0 && frame.height() > 0 && intersects(frame, inner) => {
            Seen::Covers(Cover::Window { class, pid: w.pid() })
        }
        _ => Seen::Passes,
    }
}

/// Why something of the tour's can't be shown just now, as its panel says it
/// (plan 22, R30): the names `tour.json` has a caption for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Why {
    /// A window is in front of it.
    Covered,
    /// The study scene is turned off.
    Off,
    /// The scene draws no such card: his brain hasn't sent it since Fritz
    /// started.
    Undrawn,
    /// The owner has it hidden.
    Hidden,
    /// He isn't on the primary monitor, where the cards are.
    Away,
    /// He can't stand beside the card where it is.
    Room,
    /// His model can't vanish: his page's to say, never the shell's.
    Model,
    /// Anything else: soon over, or not the person's to mend.
    Other,
}

/// Why he can't go to a card: for the tour, and in words, for the log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Refused {
    pub why: Why,
    pub text: String,
}

impl From<&str> for Refused {
    fn from(text: &str) -> Self {
        let why = match text {
            FULLSCREEN => Why::Covered,
            SCENE_OFF => Why::Off,
            crate::widget_layout::NOT_DRAWN => Why::Undrawn,
            crate::widget_layout::HIDDEN => Why::Hidden,
            OFF_PRIMARY | OTHER_SCALE => Why::Away,
            NO_ROOM | crate::widget_layout::OFF_WORK => Why::Room,
            _ => Why::Other,
        };
        Self { why, text: text.to_owned() }
    }
}

impl From<String> for Refused {
    fn from(text: String) -> Self {
        Self::from(text.as_str())
    }
}

impl From<Cover> for Refused {
    fn from(c: Cover) -> Self {
        Self { why: c.why(), text: c.to_string() }
    }
}

/// Why he can't go, for the page and the log (the card's own reasons are
/// `widget_layout`'s, and a cover's its `Display`).
pub const DISPLAY_OFF: &str = "the display is off";
pub const NO_PRIMARY: &str = "Windows names no primary monitor";
pub const NO_WINDOW: &str = "his window isn't on the screen";
pub const OFF_PRIMARY: &str = "he isn't on the primary monitor";
pub const OTHER_SCALE: &str = "his window's scale isn't the primary monitor's";
pub const FULLSCREEN: &str = "a fullscreen app covers the primary monitor";
pub const NO_SCENE: &str = "the study scene isn't on the primary monitor";
pub const SCENE_OFF: &str = "the study scene is turned off";
pub const NO_SHAPE: &str = "his shape isn't known yet";
pub const NO_ROOM: &str = "there's no room beside that card";

/// What `plan` reads of the screen. Each is read only when those before
/// it didn't refuse, so the walk over the windows, the dearest, is read
/// only for a visit that may otherwise be made.
pub trait Sight {
    fn display_on(&self) -> bool;
    /// The primary monitor now.
    fn primary(&self) -> Option<Monitor>;
    /// Where his window is now.
    fn window(&self) -> Option<Bounds>;
    /// His window's DPI (0 when Windows can't say).
    fn window_dpi(&self) -> u32;
    /// Whether another app's fullscreen window covers `monitor`.
    fn fullscreen_over(&self, monitor: Bounds) -> bool;
    /// The card on the screen as the page that draws it on `primary`
    /// reported it, and that page's label; or why it can't say where.
    fn card(&self, primary: Monitor) -> Result<(Bounds, String), &'static str>;
    /// His body on the screen, his window at `window`: all his hit boxes.
    fn body(&self, window: Bounds) -> Option<Bounds>;
    /// `card_covered`, over the windows now.
    fn cover(&self, card: Bounds, work: Bounds, scale: f64) -> Result<(), Cover>;
}

/// A visit he may make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trip {
    /// His window's corner beside the card.
    pub spot: (i32, i32),
    /// Which way the card is from him there.
    pub side: Side,
    /// Where his window stands now: his home while he is away.
    pub back: Bounds,
    /// His window at the card, its size unchanged.
    pub at: Bounds,
    /// The primary monitor, which the scene draws.
    pub monitor: Bounds,
    /// The label of the page the card was found on, where the ring flares.
    pub page: String,
}

/// Whether he may go to the card, and where: only with the display on,
/// his window on the primary monitor (its middle on it) at the primary's
/// DPI, no fullscreen app over the primary, the card drawn there, his
/// shape known, room beside the card, and no window over it. A move that
/// keeps his size within one monitor can't change his scale, and
/// `spot_beside` keeps him wholly on the primary's work area. Pure but for
/// what `s` reads.
pub fn plan(s: &impl Sight) -> Result<Trip, Refused> {
    if !s.display_on() {
        return Err(DISPLAY_OFF.into());
    }
    let m = s.primary().ok_or(NO_PRIMARY)?;
    let window = s.window().ok_or(NO_WINDOW)?;
    let middle = (
        i64::from(window.left) + i64::from(window.right),
        i64::from(window.top) + i64::from(window.bottom),
    );
    let on = |near: i32, far: i32, twice: i64| twice >= 2 * i64::from(near) && twice < 2 * i64::from(far);
    if !(on(m.bounds.left, m.bounds.right, middle.0) && on(m.bounds.top, m.bounds.bottom, middle.1)) {
        return Err(OFF_PRIMARY.into());
    }
    if s.window_dpi() != m.dpi {
        return Err(OTHER_SCALE.into());
    }
    if s.fullscreen_over(m.bounds) {
        return Err(FULLSCREEN.into());
    }
    let (card, page) = s.card(m)?;
    let body = s.body(window).ok_or(NO_SHAPE)?;
    let scale = f64::from(m.dpi) / 96.0;
    let spot = spot_beside(card, window, body, m.work, scale).ok_or(NO_ROOM)?;
    s.cover(card, m.work, scale)?;
    let at = Bounds {
        left: spot.0,
        top: spot.1,
        right: spot.0 + window.width(),
        bottom: spot.1 + window.height(),
    };
    // His body's middle there, against the card's, both doubled.
    let shift = 2 * (i64::from(spot.0) - i64::from(window.left));
    let his = i64::from(body.left) + i64::from(body.right) + shift;
    let its = i64::from(card.left) + i64::from(card.right);
    let side = if its < his { Side::Left } else { Side::Right };
    Ok(Trip { spot, side, back: window, at, monitor: m.bounds, page })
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

    /// The tour's panel, 360 by 220 at 100%.
    const PANEL: (i32, i32) = (360, 220);

    fn panel_at(at: (i32, i32)) -> Bounds {
        b(at.0, at.1, at.0 + PANEL.0, at.1 + PANEL.1)
    }

    #[test]
    fn the_panel_stands_beside_him_clear_of_every_card() {
        // Him on the right: the panel on his left, 12 px off, its foot level
        // with his.
        let at = panel_spot(PANEL, WINDOW, &[], WORK, 1.0);
        assert_eq!(at, (1500 - 12 - 360, 1000 - 220));
        // Him on the left: on his right.
        let left = b(100, 400, 500, 1000);
        assert_eq!(panel_spot(PANEL, left, &[], WORK, 1.0), (512, 780));
        // A card there, and his other side off the work area (kept 12 px
        // in, it would lie over him): above him, centred on him.
        let near = b(1000, 700, 1300, 900);
        let at = panel_spot(PANEL, left, &[b(520, 700, 700, 900)], WORK, 1.0);
        assert_eq!(at, (120, 400 - 12 - 220));
        // Room on both sides: the one facing the work area's middle, the
        // left when he is on it.
        assert_eq!(panel_spot(PANEL, b(800, 400, 1200, 1000), &[], WORK, 1.0), (428, 780));
        assert_eq!(panel_spot(PANEL, b(700, 400, 1100, 1000), &[], WORK, 1.0), (1112, 780));
        assert_eq!(panel_spot(PANEL, b(760, 400, 1160, 1000), &[], WORK, 1.0), (388, 780));
        // A card on the side facing the middle, room on the other: there.
        assert_eq!(panel_spot(PANEL, b(800, 400, 1200, 1000), &[b(500, 800, 700, 900)], WORK, 1.0), (1212, 780));
        // Both sides taken: above him, centred on him.
        let at = panel_spot(PANEL, WINDOW, &[near, b(1910, 0, 1920, 10)], WORK, 1.0);
        assert_eq!(at, (1520, 400 - 12 - 220));
        // Above him taken too: the work area's top-left corner, then its
        // top-right.
        let at = panel_spot(PANEL, WINDOW, &[near, b(1500, 240, 1900, 300)], WORK, 1.0);
        assert_eq!(at, (12, 12));
        let at = panel_spot(PANEL, WINDOW, &[near, b(1500, 240, 1900, 300), b(0, 0, 400, 260)], WORK, 1.0);
        assert_eq!(at, (1548, 12));
        // Him high in the middle, his sides and the top corners taken: the
        // bottom-left corner, then the bottom-right.
        let high = b(800, 100, 1100, 500);
        let mut taken = vec![b(0, 0, 400, 260), b(1500, 0, 1920, 300), b(1200, 300, 1300, 400), b(500, 300, 600, 400)];
        assert_eq!(panel_spot(PANEL, high, &taken, WORK, 1.0), (12, 800));
        taken.push(b(0, 900, 100, 1000));
        assert_eq!(panel_spot(PANEL, high, &taken, WORK, 1.0), (1548, 800));
        // The corners as well: the top's middle, then the bottom's.
        let low = b(1300, 900, 1400, 950);
        let corners = [b(0, 0, 400, 260), b(1500, 0, 1920, 300), b(0, 800, 400, 1032), low, b(1500, 100, 1900, 300)];
        assert_eq!(panel_spot(PANEL, WINDOW, &corners, WORK, 1.0), (780, 12));
        let mut more = corners.to_vec();
        more.push(b(700, 0, 1200, 250));
        assert_eq!(panel_spot(PANEL, WINDOW, &more, WORK, 1.0), (780, 1032 - 12 - 220));
        // Never clear: the place that overlaps least.
        let everywhere = b(0, 0, 1920, 1032);
        let at = panel_spot(PANEL, WINDOW, &[everywhere], WORK, 1.0);
        assert_eq!(at, (1500 - 12 - 360, 780), "all overlap the card alike: the first, clear of him");
        // Clear of him always beats lying over him.
        for (cards, at) in [(vec![], at), (vec![near], panel_spot(PANEL, WINDOW, &[near], WORK, 1.0))] {
            let panel = panel_at(at);
            assert!(!intersects(panel, WINDOW), "{at:?}");
            assert!(cards.iter().all(|&c| !intersects(panel, c)), "{at:?}");
        }
    }

    #[test]
    fn the_panel_stays_on_the_work_area() {
        // Him low and to the right, on a work area not at the origin: the
        // panel's foot is kept 12 px up from the work area's.
        let work = b(-1920, 40, 0, 1080);
        let him = b(-500, 600, -100, 1200);
        let at = panel_spot(PANEL, him, &[], work, 1.0);
        assert_eq!(at, (-500 - 12 - 360, 1080 - 12 - 220));
        // The gap grows with the scale: 18 at 150%.
        let at = panel_spot(PANEL, WINDOW, &[], WORK, 1.5);
        assert_eq!(at, (1500 - 18 - 360, 780));
        // No room for the gap: flush with the edges nearest where it would be.
        let tight = b(0, 0, 370, 230);
        assert_eq!(panel_spot(PANEL, b(1000, 0, 1100, 100), &[], tight, 1.0), (10, 0));
        // Room for the gap exactly: kept 12 px in.
        let snug = b(0, 0, 384, 244);
        assert_eq!(panel_spot(PANEL, b(1000, 0, 1100, 100), &[], snug, 1.0), (12, 12));
        // Bigger than the work area: its top-left corner.
        assert_eq!(panel_spot((4000, 3000), WINDOW, &[], WORK, 1.0), (0, 0));
        // Every place it picks is on the work area when it fits.
        for him in [WINDOW, b(0, 0, 400, 600), b(800, 200, 1200, 800), b(1500, -300, 1900, 300), b(-200, 500, 200, 1100)] {
            let p = panel_at(panel_spot(PANEL, him, &[], WORK, 1.0));
            assert!(p.left >= WORK.left && p.top >= WORK.top && p.right <= WORK.right && p.bottom <= WORK.bottom, "{him:?} -> {p:?}");
        }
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
        keyed: bool,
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
                keyed: false,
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
        fn keyed(&self) -> bool {
            self.keyed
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

    const US: u32 = 77;

    /// `windows` from the top, then the desktop, over WORK.
    fn hidden(windows: &[Fake]) -> Option<bool> {
        work_hidden(windows.iter().cloned().chain([desktop()]).map(Some), WORK, US, WALK_CAP)
    }

    fn maximised() -> Fake {
        Fake::new("Notepad", WORK)
    }

    #[test]
    fn one_solid_window_over_the_work_area_hides_the_desktop() {
        assert_eq!(hidden(&[]), Some(false), "no windows but the desktop");
        assert_eq!(hidden(&[maximised()]), Some(true));
        // Past its edges too, as a maximised window's own rectangle is.
        assert_eq!(hidden(&[Fake::new("Notepad", b(-8, -8, 1928, 1040))]), Some(true));
        // A pixel short at any side, it can be seen past.
        for short in [b(1, 0, 1920, 1032), b(0, 1, 1920, 1032), b(0, 0, 1919, 1032), b(0, 0, 1920, 1031)] {
            assert_eq!(hidden(&[Fake::new("Notepad", short)]), Some(false), "{short:?}");
        }
        // Side by side they hide it as well, and don't count.
        let halves = [Fake::new("Notepad", b(0, 0, 960, 1032)), Fake::new("Notepad", b(960, 0, 1920, 1032))];
        assert_eq!(hidden(&halves), Some(false));
        // Smaller ones over it change nothing, nor do any that don't count.
        assert_eq!(hidden(&[over(), Fake { visible: false, ..maximised() }, maximised()]), Some(true));
        // Under the desktop (Show desktop raises it), it hides nothing.
        assert_eq!(hidden(&[desktop(), maximised()]), Some(false));
        let icons = Fake { icons: true, ..Fake::new("WorkerW", b(0, 0, 1920, 1080)) };
        assert_eq!(hidden(&[icons, maximised()]), Some(false));
        assert_eq!(hidden(&[Fake::new("WorkerW", b(0, 0, 1920, 1080)), maximised()]), Some(true), "not the icons'");
        // A layered one that is solid all the same.
        assert_eq!(hidden(&[Fake { ex: LAYERED, alpha: Some(255), ..maximised() }]), Some(true));
        assert_eq!(hidden(&[Fake { ex: 0x8, ..maximised() }]), Some(true), "one kept on top");
    }

    #[test]
    fn nothing_that_can_be_seen_through_hides_the_desktop() {
        for w in [
            Fake { pid: US, ..maximised() },
            Fake { visible: false, ..maximised() },
            Fake { minimised: true, ..maximised() },
            Fake { cloaked: true, ..maximised() },
            Fake { ex: 0x20 | LAYERED, alpha: Some(255), ..maximised() },
            Fake { ex: 0x20, ..maximised() },
            Fake { ex: 0x80, ..maximised() },
            Fake { ex: 0x0800_0000, ..maximised() },
            Fake { ex: LAYERED, alpha: Some(254), ..maximised() },
            Fake { ex: LAYERED, alpha: Some(0), ..maximised() },
            Fake { ex: LAYERED, alpha: None, ..maximised() },
            Fake { ex: LAYERED, alpha: Some(255), keyed: true, ..maximised() },
            Fake { frame: None, ..maximised() },
            Fake::new("SHELLDLL_DefView", b(0, 0, 1920, 1080)),
            Fake::new("Shell_TrayWnd", b(0, 0, 1920, 1080)),
            Fake::new("Windows.UI.Core.CoreWindow", b(0, 0, 1920, 1080)),
        ] {
            assert_eq!(hidden(std::slice::from_ref(&w)), Some(false), "{} {:x} {:?}", w.class, w.ex, w.alpha);
            // Nor does it keep the walk from a solid one under it.
            assert_eq!(hidden(&[w.clone(), maximised()]), Some(true), "{} {:x} {:?}", w.class, w.ex, w.alpha);
        }
    }

    #[test]
    fn a_walk_that_loses_its_place_says_nothing_of_the_desktop() {
        let at = |w: Vec<Option<Fake>>, cap| work_hidden(w.into_iter(), WORK, US, cap);
        assert_eq!(at(vec![Some(over()), None], WALK_CAP), None);
        // Found before that, it is news.
        assert_eq!(at(vec![Some(maximised()), None], WALK_CAP), Some(true));
        // More windows than it reads, or no desktop at the end: drawn.
        assert_eq!(at(vec![Some(over()), Some(maximised())], 1), Some(false));
        assert_eq!(at(vec![Some(over())], WALK_CAP), Some(false));
        // No work area to speak of.
        let none = work_hidden([Some(maximised())].into_iter(), b(5, 5, 5, 5), US, WALK_CAP);
        assert_eq!(none, Some(false));
    }

    #[test]
    fn windows_not_shown_are_asked_nothing_more() {
        let w = Fake { visible: false, ..maximised() };
        let reads = w.reads.clone();
        assert_eq!(hidden(&[w, Fake { ex: 0x80, reads: reads.clone(), ..maximised() }]), Some(false));
        assert_eq!(reads.get(), 0, "its frame is DWM's to say");
    }

    /// The screen as a test lays it out, noting what `plan` reads of it.
    struct Seen {
        display: bool,
        primary: Option<Monitor>,
        window: Option<Bounds>,
        dpi: u32,
        fullscreen: bool,
        card: Result<Bounds, &'static str>,
        body: Option<Bounds>,
        cover: Result<(), Cover>,
        read: std::cell::RefCell<Vec<String>>,
    }

    /// The primary at 1920 by 1080, 150%, its taskbar 48 px: him at
    /// `WINDOW`, his body `BODY`, the card on the left half, nothing over
    /// it.
    fn seen() -> Seen {
        Seen {
            display: true,
            primary: Some(Monitor { bounds: b(0, 0, 1920, 1080), work: WORK, dpi: 144, primary: true }),
            window: Some(WINDOW),
            dpi: 144,
            fullscreen: false,
            card: Ok(b(100, 600, 400, 800)),
            body: Some(BODY),
            cover: Ok(()),
            read: std::cell::RefCell::new(Vec::new()),
        }
    }

    impl Seen {
        fn note(&self, what: String) {
            self.read.borrow_mut().push(what);
        }

        fn read(&self) -> Vec<String> {
            self.read.borrow().clone()
        }
    }

    impl Sight for Seen {
        fn display_on(&self) -> bool {
            self.note("display".into());
            self.display
        }
        fn primary(&self) -> Option<Monitor> {
            self.note("primary".into());
            self.primary
        }
        fn window(&self) -> Option<Bounds> {
            self.note("window".into());
            self.window
        }
        fn window_dpi(&self) -> u32 {
            self.note("dpi".into());
            self.dpi
        }
        fn fullscreen_over(&self, monitor: Bounds) -> bool {
            self.note(format!("fullscreen {monitor:?}"));
            self.fullscreen
        }
        fn card(&self, primary: Monitor) -> Result<(Bounds, String), &'static str> {
            self.note(format!("card {:?}", primary.bounds));
            self.card.map(|c| (c, "wallpaper-0-3".to_owned()))
        }
        fn body(&self, window: Bounds) -> Option<Bounds> {
            self.note(format!("body {window:?}"));
            self.body
        }
        fn cover(&self, card: Bounds, work: Bounds, scale: f64) -> Result<(), Cover> {
            self.note(format!("cover {card:?} {work:?} {scale}"));
            self.cover.clone()
        }
    }

    #[test]
    fn he_may_go_beside_a_card_with_nothing_over_it() {
        let s = seen();
        let trip = plan(&s).unwrap();
        // On the card's right, 18 px off at 150%, his feet at its foot.
        let card = b(100, 600, 400, 800);
        assert_eq!(trip.spot, spot_beside(card, WINDOW, BODY, WORK, 1.5).unwrap());
        assert_eq!(body_at(trip.spot).left, 418);
        assert_eq!(body_at(trip.spot).bottom, 800);
        assert_eq!(trip.side, Side::Left, "the card is on his left");
        assert_eq!(trip.back, WINDOW);
        assert_eq!(trip.at, b(trip.spot.0, trip.spot.1, trip.spot.0 + 400, trip.spot.1 + 600));
        assert_eq!(trip.monitor, b(0, 0, 1920, 1080));
        assert_eq!(trip.page, "wallpaper-0-3", "the page the card is on");
        // Each read once, in turn, the walk last, at the primary's scale
        // and over its work area; the card on the primary read before.
        let monitor = b(0, 0, 1920, 1080);
        assert_eq!(
            s.read(),
            [
                "display".to_owned(),
                "primary".to_owned(),
                "window".to_owned(),
                "dpi".to_owned(),
                format!("fullscreen {monitor:?}"),
                format!("card {monitor:?}"),
                format!("body {WINDOW:?}"),
                format!("cover {card:?} {WORK:?} 1.5"),
            ]
        );
        // A card on the right half: on its left, and it on his right.
        let s = Seen { card: Ok(b(1300, 300, 1600, 600)), ..seen() };
        let trip = plan(&s).unwrap();
        assert_eq!(body_at(trip.spot).right, 1300 - 18);
        assert_eq!(trip.side, Side::Right);
        // Wholly on the work area, wherever the card is.
        for card in [b(0, 0, 300, 200), b(1620, 832, 1920, 1032), b(0, 832, 200, 1032), b(1700, 0, 1920, 100)] {
            let at = plan(&Seen { card: Ok(card), ..seen() }).unwrap().at;
            assert!(at.left >= 0 && at.top >= 0 && at.right <= 1920 && at.bottom <= 1032, "{card:?}: {at:?}");
        }
    }

    #[test]
    fn which_way_the_card_is_goes_by_his_body_not_his_window() {
        // His body far to one side of his window: a card on the left half,
        // no room on its right with his window brought back onto the work
        // area, so he stands on its left, and it is on his right.
        let narrow = Monitor { bounds: b(0, 0, 1000, 1080), work: b(0, 0, 1000, 1032), dpi: 96, primary: true };
        let window = b(0, 0, 400, 600);
        let body = b(20, 0, 180, 580);
        let s = Seen { primary: Some(narrow), window: Some(window), dpi: 96, card: Ok(b(240, 300, 700, 600)), body: Some(body), ..seen() };
        let trip = plan(&s).unwrap();
        assert_eq!(trip.spot.0 + 180, 240 - 12);
        assert_eq!(trip.side, Side::Right);
        // His body at his window's right: on a narrow card's right his
        // window's middle (618) is left of the card's (650), his body's
        // (758) right of it. The card is on his left.
        let s = Seen { window: Some(b(1000, 400, 1400, 1000)), body: Some(b(1300, 500, 1380, 980)), card: Ok(b(600, 600, 700, 800)), ..seen() };
        let trip = plan(&s).unwrap();
        assert_eq!(trip.spot, (418, 220));
        assert_eq!(trip.side, Side::Left);
    }

    #[test]
    fn he_stays_unless_all_of_it_holds() {
        use crate::widget_layout::{HIDDEN, NOT_AT_CORNER, NOT_DRAWN, NOT_MEASURED, OFF_WORK};
        let off = |why: Why, what: &str| -> Result<Trip, Refused> { Err(Refused { why, text: what.to_owned() }) };
        // Each refusal, in turn, and nothing read after it; and what the
        // tour says of it.
        let cases: Vec<(Seen, &str, usize, Why)> = vec![
            (Seen { display: false, ..seen() }, DISPLAY_OFF, 1, Why::Other),
            (Seen { primary: None, ..seen() }, NO_PRIMARY, 2, Why::Other),
            (Seen { window: None, ..seen() }, NO_WINDOW, 3, Why::Other),
            (Seen { window: Some(b(1800, 400, 2200, 1000)), ..seen() }, OFF_PRIMARY, 3, Why::Away),
            (Seen { dpi: 96, ..seen() }, OTHER_SCALE, 4, Why::Away),
            (Seen { dpi: 0, ..seen() }, OTHER_SCALE, 4, Why::Away),
            (Seen { fullscreen: true, ..seen() }, FULLSCREEN, 5, Why::Covered),
            (Seen { card: Err(NO_SCENE), ..seen() }, NO_SCENE, 6, Why::Other),
            (Seen { card: Err(SCENE_OFF), ..seen() }, SCENE_OFF, 6, Why::Off),
            (Seen { card: Err(NOT_MEASURED), ..seen() }, NOT_MEASURED, 6, Why::Other),
            (Seen { card: Err(NOT_AT_CORNER), ..seen() }, NOT_AT_CORNER, 6, Why::Other),
            (Seen { card: Err(NOT_DRAWN), ..seen() }, NOT_DRAWN, 6, Why::Undrawn),
            (Seen { card: Err(HIDDEN), ..seen() }, HIDDEN, 6, Why::Hidden),
            (Seen { card: Err(OFF_WORK), ..seen() }, OFF_WORK, 6, Why::Room),
            (Seen { body: None, ..seen() }, NO_SHAPE, 7, Why::Other),
            (Seen { card: Ok(b(0, 300, 1920, 600)), ..seen() }, NO_ROOM, 7, Why::Room),
        ];
        for (s, text, reads, why) in cases {
            assert_eq!(plan(&s), off(why, text), "{text}");
            assert_eq!(s.read().len(), reads, "{text}: {:?}", s.read());
        }
        let s = Seen { cover: Err(Cover::Window { class: "Notepad".into(), pid: 4 }), ..seen() };
        assert_eq!(plan(&s), off(Why::Covered, "a window covers the card (class Notepad, pid 4)"));
        for not in [Cover::Lost, Cover::TooMany] {
            let text = not.to_string();
            assert_eq!(plan(&Seen { cover: Err(not), ..seen() }), off(Why::Other, &text));
        }
    }

    /// As his page reads them: the names the script has captions for.
    #[test]
    fn a_refusal_is_as_his_page_reads_it() {
        let f: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let all = [Why::Covered, Why::Off, Why::Undrawn, Why::Hidden, Why::Away, Why::Room, Why::Model, Why::Other];
        assert_eq!(serde_json::to_value(all).unwrap(), f["tourWhys"]);
        assert_eq!(serde_json::to_value(Refused::from(OFF_PRIMARY)).unwrap(), f["visitRefusedSample"]);
        // From a command's own check, in its words.
        assert_eq!(Refused::from("not his window".to_owned()), Refused { why: Why::Other, text: "not his window".into() });
    }

    #[test]
    fn on_the_primary_means_his_middle_is() {
        // His window's middle at (1700, 700); moved so it is just on, or
        // just off, each edge of the primary.
        let at = |dx: i32, dy: i32| b(1500 + dx, 400 + dy, 1900 + dx, 1000 + dy);
        let goes = |w: Bounds| plan(&Seen { window: Some(w), ..seen() });
        let refused = |w: Bounds| goes(w) == Err(OFF_PRIMARY.into());
        // Its right edge is off it: a middle at x 1920 is not on.
        assert!(!refused(at(219, 0)));
        assert!(refused(at(220, 0)));
        // An odd width: the middle 1919.5 is on.
        assert!(!refused(b(1719, 400, 2120, 1000)));
        assert!(refused(b(1720, 400, 2121, 1000)));
        // The left edge: a middle at 0 is on, at -0.5 not.
        assert!(!refused(b(-200, 400, 200, 1000)));
        assert!(refused(b(-201, 400, 200, 1000)));
        // Top and bottom likewise.
        assert!(!refused(b(1500, -300, 1900, 300)));
        assert!(refused(b(1500, -301, 1900, 300)));
        assert!(!refused(at(0, 379)));
        assert!(refused(at(0, 380)));
        // Far off, no overflow.
        assert!(refused(b(i32::MAX - 10, i32::MAX - 10, i32::MAX, i32::MAX)));
        assert!(refused(b(i32::MIN, i32::MIN, i32::MIN + 10, i32::MIN + 10)));
    }

    /// The window in front counts by the walk's own rules, for the shell's
    /// flyouts the walk can't reach: the Start menu open over the card keeps
    /// him from it; closed, beside it, or the desktop in front, it doesn't.
    #[test]
    fn the_window_in_front_counts_as_one_in_the_walk_would() {
        let core = "Windows.UI.Core.CoreWindow";
        let start = Fake { pid: 10932, ..Fake::new(core, b(0, 50, 250, 400)) };
        let front = |w: Fake| front_covers(Some(w), CARD, OURS, WORK, 1.0);
        assert_eq!(front(start.clone()), Err(Cover::Window { class: core.to_owned(), pid: 10932 }));
        assert_eq!(front_covers(None::<Fake>, CARD, OURS, WORK, 1.0), Ok(()), "none in front");
        let icons = Fake { icons: true, ..Fake::new("WorkerW", WORK) };
        let others = [
            Fake { cloaked: true, ..start.clone() },
            Fake { visible: false, ..start.clone() },
            Fake { minimised: true, ..start.clone() },
            Fake { id: OURS, ..start.clone() },
            Fake { ex: 0x20, ..start.clone() },
            Fake { ex: LAYERED, alpha: Some(0), ..start.clone() },
            Fake { ex: LAYERED, alpha: Some(1), ..start.clone() },
            Fake { frame: None, ..start.clone() },
            Fake::new("Notepad", b(500, 100, 900, 300)),
            Fake::new("Notepad", b(0, 0, 104, 1000)),
            Fake::new("Notepad", b(0, 0, 105, 1000)),
            Fake::new("Notepad", b(150, 150, 150, 200)),
            Fake::new("SHELLDLL_DefView", WORK),
            Fake::new("Progman", WORK),
            icons,
        ];
        let mut both = (0, 0);
        for (i, w) in others.into_iter().enumerate() {
            for scale in [1.0, 2.0] {
                let walked = walk(std::slice::from_ref(&w), CARD, WORK, scale, WALK_CAP);
                assert_eq!(front_covers(Some(w.clone()), CARD, OURS, WORK, scale), walked, "{i} at {scale}");
                if walked.is_err() { both.0 += 1 } else { both.1 += 1 }
            }
        }
        assert!(both.0 >= 3 && both.1 >= 20, "some of each: {both:?}");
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
