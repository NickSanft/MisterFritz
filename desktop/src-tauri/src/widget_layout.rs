//! Settings › Layout's view of the primary monitor (plan 14, PR 13): the
//! shape of its work area, which the editor's small copy of the screen
//! takes, the study scene's page there (its height in CSS pixels and its
//! scale), from which a card not drawn yet is given its usual size, and how
//! big the scene draws each widget's card, as the primary's page measured
//! them, so each card's chip is its card's size. The places themselves are
//! settings (`settings::place_widget`).
//!
//! The plumbing of LorraineAtelier's `get_widget_sizes` and `widget:sizes`
//! (the owner's own app, at d62b7ec; in docs/LIFTED.md): the wallpaper's
//! page reports each widget's size as a share of the work area, the shell
//! keeps the newest and passes it on to the control window, which asks for
//! it as it opens. Changed: only the primary monitor's page is heard (the
//! widgets are drawn there alone), a size is a card's at its own scale 1,
//! the work area's shape and the page's scale come from Windows rather than
//! the page, a report is checked before it is kept, each page's newest is
//! kept with the screen its page measured it on and shown only while that
//! is the primary monitor's, and Settings is told when a report finds what
//! it shows changed (it asks for itself as it opens and comes forward).
//!
//! The same report says where each card is (plan 18, M7): in physical
//! pixels from the monitor's corner, rounded outward, its scale in it, so
//! Fritz can hop to it without the shell working out the layout again. A
//! card's place changes no size, so Settings isn't told of it. And whether it
//! has more to say than it does shut, which only its page knows: a click opens
//! such a one (`opening_now`; hook.rs).
//!
//! Where Fritz himself stands there is in the view too (plan 22, R27), so
//! the copy shows the cards beside him and his circle: his window, and his
//! core, as the study scene's watch finds them (`he_stands`).

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use crate::settings::WIDGETS;
use crate::text_size::Text;
use crate::windows_ext::{intersects, Bounds};
use crate::workerw;

/// To the control window, when what it shows changes: the view.
pub const SIZES_EVENT: &str = "widget:sizes";

/// A card's size at its own scale 1, in percent of the work area's width
/// and height, the monitor's own scale in it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Size {
    pub w: f64,
    pub h: f64,
}

/// Each drawn card's size, by its widget's name.
pub type Sizes = BTreeMap<String, Size>;

/// Where a drawn card is on its page, in physical pixels from its monitor's
/// corner: the page's CSS pixels by its uncapped `devicePixelRatio`, rounded
/// outward, the card's scale in it; and whether it `opens`, or is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
    pub opens: bool,
}

/// Each drawn card's place, by its widget's name.
pub type Rects = BTreeMap<String, Rect>;

/// The farthest a card's edge may be from its monitor's corner, in
/// physical pixels: more than any screen.
const FAR: i32 = 1 << 16;

/// The primary monitor's work area, in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Work {
    pub width: i32,
    pub height: i32,
}

/// The primary monitor's study scene page as it is laid out: its height in
/// CSS pixels (the whole monitor's), the monitor's pixels to a CSS pixel
/// (its DPI over 96, times Windows' own Text size), and how many times
/// larger Settings › Appearance › Text size has the cards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Page {
    pub height: f64,
    pub dpr: f64,
    pub text: f64,
}

/// Fritz on the primary monitor, in physical pixels from its work area's
/// corner: his window, and his core, the middle of his circle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Him {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
    pub x: i32,
    pub y: i32,
}

/// Fritz on `monitor`, for his window at `at`: there only if his core is, as
/// the study scene has it. Pure.
fn him_on(monitor: &workerw::Monitor, at: Option<Bounds>) -> Option<Him> {
    let at = at?;
    crate::wallpaper::fritz_on(monitor.bounds, Some(at), true)?;
    let (x, y) = crate::wallpaper::core_of(at);
    let (left, top) = (monitor.work.left, monitor.work.top);
    Some(Him { left: at.left - left, top: at.top - top, width: at.width(), height: at.height(), x: x - left, y: y - top })
}

/// What Settings › Layout shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct View {
    /// The copy's shape; null only if Windows lists no monitor with an area.
    pub work: Option<Work>,
    /// Null when `work` is.
    pub page: Option<Page>,
    /// How much of the work area, from its left, the desktop's icons take,
    /// in physical pixels (`desktop_icons`): a card that hasn't been placed
    /// starts after them.
    pub icons: i32,
    /// The cards the scene draws, as it last measured them; none before it
    /// has (a card not drawn yet has none either).
    pub sizes: Sizes,
    /// Fritz, where he stands; null while he is hidden, or elsewhere.
    pub him: Option<Him>,
}

/// The screen a report's sizes were measured on, as its page had it: the
/// work area in physical pixels, the page's height in CSS pixels, its
/// scale, and how much larger its cards are for Text size.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Measured {
    pub width: i32,
    pub height: i32,
    pub page_height: f64,
    pub dpr: f64,
    pub text: f64,
}

/// A page's newest report: the sizes, the places, the screen they were
/// measured on, and when it came (in the order kept).
struct Report {
    sizes: Sizes,
    rects: Rects,
    on: (Work, Page),
    n: u64,
}

/// The pages kept at most: their windows come and go as monitors do, four
/// at a time.
const PAGES_KEPT: usize = 8;

/// Each study scene page's newest report, by its window's label, and the
/// last view Settings was told or asked for.
struct Kept {
    reports: BTreeMap<String, Report>,
    n: u64,
    told: Option<View>,
    /// His window on the screen while he is shown.
    him: Option<Bounds>,
}

impl Kept {
    const NONE: Kept = Kept { reports: BTreeMap::new(), n: 0, told: None, him: None };

    /// The view on `screens`; `tell` hears it if Settings doesn't have it.
    fn say(&mut self, screens: Screens, tell: impl FnOnce(&View)) {
        let now = view_of(&self.reports, screens, self.him);
        if self.told.as_ref() != Some(&now) {
            tell(&now);
            self.told = Some(now);
        }
    }
}

/// Windows' monitors, how much of the primary the icons take, and the size
/// of text.
type Screens<'a> = (&'a [workerw::Monitor], i32, Text);

static KEPT: Mutex<Kept> = Mutex::new(Kept::NONE);

fn kept() -> MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What is wrong with a report of the cards' sizes, if anything: each must
/// be a widget's, and its width and height more than 0 and at most 100
/// percent. Pure.
pub fn sizes_problem(sizes: &Sizes) -> Option<String> {
    for (name, s) in sizes {
        if !WIDGETS.contains(&name.as_str()) {
            return Some("a size for something that isn't a widget".to_owned());
        }
        let within = |v: f64| v > 0.0 && v <= 100.0;
        if !within(s.w) || !within(s.h) {
            return Some(format!("the {name}'s size, {} by {} percent, isn't on the screen", s.w, s.h));
        }
    }
    None
}

/// What is wrong with a report of the cards' places, if anything: each must
/// have a size in the same report (so be a widget's, `sizes_problem`), an
/// area, and be on a screen. Pure.
pub fn rects_problem(rects: &Rects, sizes: &Sizes) -> Option<String> {
    for (name, r) in rects {
        if !sizes.contains_key(name) {
            return Some(format!("a place for the {name}, with no size"));
        }
        let near = |v: i32| (-FAR..=FAR).contains(&v);
        if r.right <= r.left || r.bottom <= r.top || ![r.left, r.top, r.right, r.bottom].into_iter().all(near) {
            return Some(format!("the {name}'s place isn't on a screen"));
        }
    }
    None
}

/// The primary monitor among `monitors`: Windows' own primary, else the
/// first. Pure.
fn primary_monitor(monitors: &[workerw::Monitor]) -> Option<&workerw::Monitor> {
    monitors.iter().find(|m| m.primary).or_else(|| monitors.first())
}

/// The primary monitor among `monitors` (the first, if Windows names none
/// primary): its work area and its page, with text as `text` has it; none
/// when it has no area. Pure.
pub fn primary_of(monitors: &[workerw::Monitor], text: Text) -> Option<(Work, Page)> {
    let m = primary_monitor(monitors)?;
    let work = Work { width: m.work.width(), height: m.work.height() };
    if work.width <= 0 || work.height <= 0 || m.bounds.height() <= 0 {
        return None;
    }
    let dpr = f64::from(m.dpi) / 96.0 * text.windows;
    Some((work, Page { height: f64::from(m.bounds.height()) / dpr, dpr, text: text.ours }))
}

/// What is wrong with the screen a report says it was measured on, if
/// anything; else that screen. Pure.
pub fn measured_on(m: Measured) -> Result<(Work, Page), String> {
    let above = |v: f64| v.is_finite() && v > 0.0;
    if m.width <= 0 || m.height <= 0 || !above(m.page_height) || !above(m.dpr) || !above(m.text) {
        return Err("a report measured on no screen".to_owned());
    }
    Ok((Work { width: m.width, height: m.height }, Page { height: m.page_height, dpr: m.dpr, text: m.text }))
}

/// Whether sizes measured on `on` fit the primary monitor `now`: the same
/// work area, and the same page (its height to within a CSS pixel, as a
/// page rounds it, and its scale and its text's to within a hundredth).
/// Pure.
pub fn fits(on: (Work, Page), now: (Work, Page)) -> bool {
    let near = |a: f64, b: f64| (a - b).abs() <= 0.01;
    on.0 == now.0 && (on.1.height - now.1.height).abs() <= 1.0 && near(on.1.dpr, now.1.dpr) && near(on.1.text, now.1.text)
}

/// The view on `monitors` as they are: the newest report measured on the
/// primary monitor now; a report measured on another (made while the
/// screen changed, or before the study scene was turned off and the
/// primary changed) is none of its, since a size is a share of the screen
/// it was measured on. `icons` wide, the desktop's icons there; text as
/// `text` has it; his window at `him`. Pure.
fn view_of(reports: &BTreeMap<String, Report>, (monitors, icons, text): Screens, him: Option<Bounds>) -> View {
    let primary = primary_of(monitors, text);
    let sizes = primary
        .and_then(|now| reports.values().filter(|r| fits(r.on, now)).max_by_key(|r| r.n))
        .map(|r| r.sizes.clone())
        .unwrap_or_default();
    View {
        work: primary.map(|p| p.0),
        page: primary.map(|p| p.1),
        icons: if primary.is_some() { icons } else { 0 },
        sizes,
        him: primary.and(primary_monitor(monitors)).and_then(|m| him_on(m, him)),
    }
}

/// Keep page `label`'s newest report, checked, measured on `on`; if what
/// Settings shows, with the monitors as they are now, is not what it was
/// last told or asked for, `tell` hears it, before the next report may be
/// kept (so Settings hears them in the order they were kept). Whether that
/// page's text is another size than it last said: its cards are too.
pub fn keep_on(
    label: &str,
    sizes: Sizes,
    rects: Rects,
    on: Measured,
    screens: Screens,
    tell: impl FnOnce(&View),
) -> Result<bool, String> {
    if let Some(why) = sizes_problem(&sizes).or_else(|| rects_problem(&rects, &sizes)) {
        return Err(why);
    }
    let on = measured_on(on)?;
    let mut k = kept();
    k.n += 1;
    let n = k.n;
    let was = k.reports.insert(label.to_owned(), Report { sizes, rects, on, n });
    let resized = was.is_some_and(|r| (r.on.1.text - on.1.text).abs() > 0.01);
    while k.reports.len() > PAGES_KEPT {
        let oldest = k.reports.iter().min_by_key(|(_, r)| r.n).map(|(l, _)| l.clone());
        if let Some(l) = oldest {
            k.reports.remove(&l);
        }
    }
    k.say(screens, tell);
    Ok(resized)
}

/// Where his window is on the screen, or none while he isn't shown, at each
/// of the study scene's ticks; `tell` hears the view if that changed what
/// Settings shows. Before Settings has asked for one, its own look will
/// have him.
pub fn he_stands(at: Option<Bounds>, tell: impl FnOnce(&View)) {
    if kept().him == at {
        return;
    }
    let (monitors, icons, text) = screens();
    he_stands_on(at, (&monitors, icons, text), tell);
}

fn he_stands_on(at: Option<Bounds>, screens: Screens, tell: impl FnOnce(&View)) {
    let mut k = kept();
    k.him = at;
    if k.told.is_some() {
        k.say(screens, tell);
    }
}

/// Windows' monitors now, how much of the primary the icons take, and the
/// size of text.
fn screens() -> (Vec<workerw::Monitor>, i32, Text) {
    let monitors = workerw::monitors();
    let icons = primary_monitor(&monitors).map_or(0, crate::desktop_icons::on);
    (monitors, icons, Text::now())
}

/// `keep_on` with Windows' monitors now.
pub fn keep(label: &str, sizes: Sizes, rects: Rects, on: Measured, tell: impl FnOnce(&View)) -> Result<bool, String> {
    let (monitors, icons, text) = screens();
    keep_on(label, sizes, rects, on, (&monitors, icons, text), tell)
}

/// Why Fritz can't go to a card, for the log.
pub const NOT_MEASURED: &str = "the study scene hasn't measured its cards on the primary monitor as it is now";
pub const NOT_AT_CORNER: &str = "the primary monitor's study scene isn't at its corner";
pub const NOT_DRAWN: &str = "the study scene doesn't draw that card";
pub const HIDDEN: &str = "the owner has that card hidden";
pub const OFF_WORK: &str = "less than half of that card is on the primary monitor's work area";

/// Whether at least half of `card` is on `work`. Pure.
pub fn half_on(card: Bounds, work: Bounds) -> bool {
    let area = |b: Bounds| i64::from(b.width().max(0)) * i64::from(b.height().max(0));
    let both = Bounds {
        left: card.left.max(work.left),
        top: card.top.max(work.top),
        right: card.right.min(work.right),
        bottom: card.bottom.min(work.bottom),
    };
    area(card) > 0 && intersects(card, work) && 2 * area(both) >= area(card)
}

/// Where widget `name`'s card is on the screen, in physical pixels, and the
/// work area there: as the
/// primary monitor's page, `label`, last reported it, measured on the
/// primary as it is now (another page's report, left by one closed, is
/// none of its), moved by `origin`, that page's corner on the screen, which
/// must be the monitor's. Pure.
fn place_of(
    reports: &BTreeMap<String, Report>,
    monitors: &[workerw::Monitor],
    label: &str,
    name: &str,
    origin: (i32, i32),
    text: Text,
) -> Result<(Bounds, Bounds), &'static str> {
    let (Some(m), Some(now)) = (primary_monitor(monitors), primary_of(monitors, text)) else {
        return Err(NOT_MEASURED);
    };
    let report = reports.get(label).filter(|r| fits(r.on, now)).ok_or(NOT_MEASURED)?;
    if origin != (m.bounds.left, m.bounds.top) {
        return Err(NOT_AT_CORNER);
    }
    let r = report.rects.get(name).ok_or(NOT_DRAWN)?;
    let card = Bounds {
        left: r.left.saturating_add(origin.0),
        top: r.top.saturating_add(origin.1),
        right: r.right.saturating_add(origin.0),
        bottom: r.bottom.saturating_add(origin.1),
    };
    Ok((card, m.work))
}

/// `place_of`, of a card at least half on the monitor's work area. Pure.
fn card_of(
    reports: &BTreeMap<String, Report>,
    monitors: &[workerw::Monitor],
    label: &str,
    name: &str,
    origin: (i32, i32),
    text: Text,
) -> Result<Bounds, &'static str> {
    let (card, work) = place_of(reports, monitors, label, name, origin, text)?;
    if !half_on(card, work) {
        return Err(OFF_WORK);
    }
    Ok(card)
}

/// `card_of` with the kept reports, on the primary monitor `primary` as
/// the hop read it (once, for all it asks).
pub fn card_now(label: &str, name: &str, origin: (i32, i32), primary: workerw::Monitor) -> Result<Bounds, &'static str> {
    if !crate::settings::get().cards.shows(name) {
        return Err(HIDDEN);
    }
    let text = Text::now();
    card_of(&kept().reports, &[primary], label, name, origin, text)
}

/// The cards that open at a click, and where each is, however much of it is
/// off the screen: one too tall for it when open is still to be shut. Pure.
fn opening_of(reports: &BTreeMap<String, Report>, primary: workerw::Monitor, label: &str, origin: (i32, i32), text: Text) -> Vec<(&'static str, Bounds)> {
    let opens = |name: &str| reports.get(label).and_then(|r| r.rects.get(name)).is_some_and(|r| r.opens);
    WIDGETS
        .into_iter()
        .filter(|name| opens(name))
        .filter_map(|name| Some((name, place_of(reports, &[primary], label, name, origin, text).ok()?.0)))
        .collect()
}

/// `opening_of` with the kept reports, of the cards the owner has there.
pub fn opening_now(label: &str, origin: (i32, i32), primary: workerw::Monitor) -> Vec<(&'static str, Bounds)> {
    let text = Text::now();
    let mut cards = opening_of(&kept().reports, primary, label, origin, text);
    crate::settings::peek(|s| cards.retain(|(name, _)| s.cards.shows(name)));
    cards
}

/// What Settings › Layout shows now, for Settings, which then has it (so a
/// report is told it only when it is something else).
pub fn look() -> View {
    let (monitors, icons, text) = screens();
    let mut k = kept();
    let now = view_of(&k.reports, (&monitors, icons, text), k.him);
    k.told = Some(now.clone());
    now
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows_ext::Bounds;
    use serde_json::{json, Value};

    /// Text at its first size, Windows' own too.
    const PLAIN: Text = Text { windows: 1.0, ours: 1.0 };

    /// The kept reports are one per process: tests that keep take turns.
    fn serial() -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn sizes(pairs: &[(&str, f64, f64)]) -> Sizes {
        pairs.iter().map(|&(n, w, h)| (n.to_owned(), Size { w, h })).collect()
    }

    #[test]
    fn a_report_is_the_widgets_on_the_screen() {
        assert_eq!(sizes_problem(&sizes(&[])), None, "nothing drawn yet");
        assert_eq!(sizes_problem(&sizes(&[("clock", 4.2, 7.9), ("weather", 100.0, 0.01), ("desk", 9.0, 12.0)])), None);
        for bad in [
            sizes(&[("dock", 1.0, 1.0)]),
            sizes(&[("Clock", 1.0, 1.0)]),
            sizes(&[("clock", 0.0, 1.0)]),
            sizes(&[("clock", 1.0, 0.0)]),
            sizes(&[("clock", -1.0, 1.0)]),
            sizes(&[("clock", 100.1, 1.0)]),
            sizes(&[("clock", 1.0, 100.1)]),
            sizes(&[("clock", f64::NAN, 1.0)]),
            sizes(&[("clock", 1.0, f64::INFINITY)]),
            sizes(&[("clock", 1.0, 1.0), ("desk", 1.0, f64::NAN)]),
        ] {
            assert!(sizes_problem(&bad).is_some(), "{bad:?}");
        }
        // Only the two numbers, by name.
        assert!(serde_json::from_value::<Size>(json!({"w": 1.0, "h": 2.0, "x": 3.0})).is_err());
        assert!(serde_json::from_value::<Size>(json!({"w": 1.0})).is_err());
    }

    fn monitor(left: i32, work_bottom: i32, dpi: u32, primary: bool) -> workerw::Monitor {
        workerw::Monitor {
            bounds: Bounds { left, top: 0, right: left + 1920, bottom: 1080 },
            work: Bounds { left, top: 0, right: left + 1920, bottom: work_bottom },
            dpi,
            primary,
        }
    }

    /// A page's screen as it would measure on `m`.
    fn on(m: &workerw::Monitor) -> Measured {
        let dpr = f64::from(m.dpi) / 96.0;
        Measured { width: m.work.width(), height: m.work.height(), page_height: (f64::from(m.bounds.height()) / dpr).round(), dpr, text: 1.0 }
    }

    fn reports(list: &[(&str, &Sizes, Measured, u64)]) -> BTreeMap<String, Report> {
        list.iter()
            .map(|&(l, s, m, n)| (l.to_owned(), Report { sizes: s.clone(), rects: Rects::new(), on: measured_on(m).unwrap(), n }))
            .collect()
    }

    /// The newest report is kept, and Settings told only when what it
    /// shows changed: the sizes, or the primary monitor; a refused one
    /// keeps what was and tells nothing; Settings' own look is what it was
    /// told.
    #[test]
    fn the_newest_report_is_kept_and_told_when_it_changes() {
        let _one = serial();
        *kept() = Kept::NONE;
        let one = [monitor(0, 1032, 96, true)];
        let two = [monitor(0, 1032, 96, false), monitor(1920, 1040, 144, true)];
        let mut heard: Vec<View> = Vec::new();
        let a = sizes(&[("clock", 4.0, 7.0)]);
        keep_on("wallpaper-0-1", a.clone(), Rects::new(), on(&one[0]), (&one, 0, PLAIN), |v| heard.push(v.clone())).unwrap();
        assert_eq!(heard.len(), 1);
        assert_eq!((heard[0].work, heard[0].sizes.clone()), (Some(Work { width: 1920, height: 1032 }), a.clone()));
        keep_on("wallpaper-0-1", a.clone(), Rects::new(), on(&one[0]), (&one, 0, PLAIN), |_| panic!("the same again, told")).unwrap();
        assert!(keep_on("wallpaper-0-1", sizes(&[("clock", 4.0, 0.0)]), Rects::new(), on(&one[0]), (&one, 0, PLAIN), |_| panic!("a refusal told")).is_err());
        let bad = Measured { width: 0, ..on(&one[0]) };
        assert!(keep_on("wallpaper-0-1", a.clone(), Rects::new(), bad, (&one, 0, PLAIN), |_| panic!("a refusal told")).is_err());
        assert!(keep_on("wallpaper-0-2", a.clone(), Rects::new(), bad, (&one, 0, PLAIN), |_| panic!("a refusal told")).is_err());
        {
            let k = kept();
            assert_eq!(k.reports["wallpaper-0-1"].sizes, a, "a refusal keeps what was");
            assert_eq!(k.reports.len(), 1, "and keeps nothing of its own");
        }
        // The primary changes: the first page's report was measured on the
        // old one, so on the new it shows nothing, and that is told.
        keep_on("wallpaper-0-1", a.clone(), Rects::new(), on(&one[0]), (&two, 0, PLAIN), |v| heard.push(v.clone())).unwrap();
        assert_eq!(heard.last().unwrap().work, Some(Work { width: 1920, height: 1040 }));
        assert!(heard.last().unwrap().sizes.is_empty());
        // The new primary's page reports: its sizes are shown.
        let b = sizes(&[("clock", 4.0, 7.0), ("desk", 9.0, 12.0)]);
        keep_on("wallpaper-1-1", b.clone(), Rects::new(), on(&two[1]), (&two, 0, PLAIN), |v| heard.push(v.clone())).unwrap();
        assert_eq!(heard.last().unwrap().sizes, b);
        // The old page's late report, measured on the old primary, changes nothing.
        keep_on("wallpaper-0-1", sizes(&[("clock", 9.0, 9.0)]), Rects::new(), on(&one[0]), (&two, 0, PLAIN), |_| panic!("an old screen's report told")).unwrap();
        keep_on("wallpaper-1-1", sizes(&[]), Rects::new(), on(&two[1]), (&two, 0, PLAIN), |v| heard.push(v.clone())).unwrap();
        assert!(heard.last().unwrap().sizes.is_empty(), "a card no longer drawn has none");
        assert_eq!(heard.len(), 4);
        // The same report, with another column of icons there.
        keep_on("wallpaper-1-1", sizes(&[]), Rects::new(), on(&two[1]), (&two, 114, PLAIN), |v| heard.push(v.clone())).unwrap();
        assert_eq!((heard.len(), heard.last().unwrap().icons), (5, 114));
        // What Settings asked for is what it has: on these monitors, the
        // first page's report is shown, and a report saying so isn't told.
        let looked = view_of(&kept().reports, (&one, 0, PLAIN), None);
        kept().told = Some(looked.clone());
        assert_eq!(looked.sizes, sizes(&[("clock", 9.0, 9.0)]));
        keep_on("wallpaper-0-1", sizes(&[("clock", 9.0, 9.0)]), Rects::new(), on(&one[0]), (&one, 0, PLAIN), |_| panic!("what Settings has, told")).unwrap();
        // Its text at another size: said once, as its first report there is
        // kept, whatever Windows' is.
        let say = |label: &str, text: f64| {
            let now = Text { windows: 1.0, ours: text };
            keep_on(label, a.clone(), Rects::new(), Measured { text, ..on(&one[0]) }, (&one, 0, now), |_| {})
        };
        assert_eq!(say("wallpaper-0-1", 1.3), Ok(true));
        assert_eq!(say("wallpaper-0-1", 1.3), Ok(false));
        assert_eq!(say("wallpaper-0-7", 1.15), Ok(false), "a page's first");
        assert_eq!(say("wallpaper-0-1", 1.0), Ok(true));
        kept().reports.remove("wallpaper-0-7");
        // No more than PAGES_KEPT pages are kept, the oldest going first:
        // wallpaper-1-1 is now the oldest, though wallpaper-0-1 comes first
        // by its label.
        // (One lock at a time: a second in the same statement would wait on the first.)
        let newer = kept().reports["wallpaper-0-1"].n;
        let older = kept().reports["wallpaper-1-1"].n;
        assert!(newer > older);
        for i in 0..PAGES_KEPT - 1 {
            keep_on(&format!("wallpaper-9-{i}"), a.clone(), Rects::new(), on(&one[0]), (&one, 0, PLAIN), |_| {}).unwrap();
        }
        let k = kept();
        assert_eq!(k.reports.len(), PAGES_KEPT);
        assert!(!k.reports.contains_key("wallpaper-1-1"), "the oldest gone");
        assert!(k.reports.contains_key("wallpaper-0-1"), "not the first by its label");
        assert!(k.reports.contains_key(&format!("wallpaper-9-{}", PAGES_KEPT - 2)));
    }

    fn rect(left: i32, top: i32, right: i32, bottom: i32) -> Rect {
        Rect { left, top, right, bottom, opens: false }
    }

    fn rects(pairs: &[(&str, Rect)]) -> Rects {
        pairs.iter().map(|&(n, r)| (n.to_owned(), r)).collect()
    }

    #[test]
    fn a_place_is_a_drawn_widgets_on_a_screen() {
        let drawn = sizes(&[("clock", 4.2, 7.9), ("desk", 9.0, 12.0)]);
        assert_eq!(rects_problem(&rects(&[]), &drawn), None, "none drawn with an area yet");
        assert_eq!(
            rects_problem(&rects(&[("clock", rect(10, 20, 160, 100)), ("desk", rect(-40, -3, 20, 7))]), &drawn),
            None,
            "half off the screen is still on one"
        );
        assert_eq!(rects_problem(&rects(&[("clock", rect(-FAR, -FAR, FAR, FAR))]), &drawn), None, "as far as can be");
        for bad in [
            rects(&[("dock", rect(0, 0, 1, 1))]),
            rects(&[("weather", rect(0, 0, 1, 1))]),
            rects(&[("clock", rect(10, 20, 10, 100))]),
            rects(&[("clock", rect(10, 20, 160, 20))]),
            rects(&[("clock", rect(10, 20, 5, 100))]),
            rects(&[("clock", rect(-FAR - 1, 0, 1, 1))]),
            rects(&[("clock", rect(0, -FAR - 1, 1, 1))]),
            rects(&[("clock", rect(0, 0, FAR + 1, 1))]),
            rects(&[("clock", rect(0, 0, 1, FAR + 1))]),
        ] {
            assert!(rects_problem(&bad, &drawn).is_some(), "{bad:?}");
        }
        // Only the four numbers, by name; the fixture's sample is one.
        assert!(serde_json::from_value::<Rect>(json!({"left": 1, "top": 2, "right": 3, "bottom": 4, "opens": true, "x": 5})).is_err());
        assert!(serde_json::from_value::<Rect>(json!({"left": 1, "top": 2, "right": 3, "opens": true})).is_err());
        assert!(serde_json::from_value::<Rect>(json!({"left": 1, "top": 2, "right": 3, "bottom": 4})).is_err());
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(serde_json::from_value::<Rect>(fixture["rectSample"].clone()).unwrap(), Rect { opens: true, ..rect(2856, 141, 3729, 648) });
    }

    /// A card's place is kept with its report, checked; a new place alone
    /// tells Settings nothing, since it shows sizes.
    #[test]
    fn a_place_is_kept_and_tells_settings_nothing() {
        let _one = serial();
        *kept() = Kept::NONE;
        let one = [monitor(0, 1032, 96, true)];
        let a = sizes(&[("clock", 4.0, 7.0)]);
        let mut heard = 0;
        let first = rects(&[("clock", rect(10, 20, 160, 100))]);
        let moved = rects(&[("clock", rect(600, 450, 826, 570))]);
        keep_on("wallpaper-0-1", a.clone(), first, on(&one[0]), (&one, 0, PLAIN), |_| heard += 1).unwrap();
        keep_on("wallpaper-0-1", a.clone(), moved.clone(), on(&one[0]), (&one, 0, PLAIN), |_| heard += 1).unwrap();
        assert_eq!(heard, 1, "moved: kept, not told");
        assert_eq!(kept().reports["wallpaper-0-1"].rects, moved);
        let refused =
            keep_on("wallpaper-0-1", a.clone(), rects(&[("desk", rect(0, 0, 1, 1))]), on(&one[0]), (&one, 0, PLAIN), |_| panic!("a refusal told"));
        assert_eq!(refused, Err("a place for the desk, with no size".to_owned()));
        assert_eq!(kept().reports["wallpaper-0-1"].rects, moved, "a refusal keeps what was");
        // A bad size is refused before its places are looked at.
        let refused =
            keep_on("wallpaper-0-1", sizes(&[("dock", 1.0, 1.0)]), rects(&[("dock", rect(0, 0, 1, 1))]), on(&one[0]), (&one, 0, PLAIN), |_| {});
        assert_eq!(refused, Err("a size for something that isn't a widget".to_owned()));
    }

    #[test]
    fn half_a_card_on_the_work_area_is_enough() {
        let work = Bounds { left: 0, top: 0, right: 1920, bottom: 1032 };
        let card = |left, top, w, h| Bounds { left, top, right: left + w, bottom: top + h };
        assert!(half_on(card(100, 100, 200, 100), work));
        assert!(half_on(card(1820, 100, 200, 100), work), "exactly half, off the right");
        assert!(!half_on(card(1821, 100, 200, 100), work), "a pixel less");
        assert!(half_on(card(100, 982, 200, 100), work), "half under the taskbar");
        assert!(!half_on(card(100, 983, 200, 100), work));
        assert!(!half_on(card(-150, -50, 200, 100), work), "a quarter in the corner");
        assert!(!half_on(card(2000, 100, 200, 100), work), "on another monitor");
        assert!(!half_on(card(100, 100, 0, 100), work), "no area");
        assert!(!half_on(card(100, 100, 200, -5), work), "less than none");
        let far = Bounds { left: -FAR, top: -FAR, right: FAR, bottom: FAR };
        assert!(half_on(far, far), "no overflow at the farthest");
    }

    /// The card is where the primary's page last said, measured on the
    /// primary as it is, moved by the page's corner, which must be the
    /// monitor's. (Windows puts the primary's corner at (0, 0); the tests
    /// put it elsewhere too, so the sum is seen.)
    #[test]
    fn a_card_is_on_the_screen_where_the_primarys_page_drew_it() {
        let main = monitor(0, 1032, 96, true);
        let side = monitor(1920, 1040, 144, false);
        let both = [main, side];
        let a = sizes(&[("clock", 4.0, 7.0), ("desk", 9.0, 12.0)]);
        let report = |r: Rects, m: &workerw::Monitor, n| Report { sizes: a.clone(), rects: r, on: measured_on(on(m)).unwrap(), n };
        let mut reports = BTreeMap::new();
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "clock", (0, 0), PLAIN), Err(NOT_MEASURED), "nothing measured");
        let mine = rects(&[("clock", rect(10, 20, 160, 100)), ("desk", rect(1800, 900, 2200, 1100))]);
        reports.insert("wallpaper-0-1".to_owned(), report(mine, &main, 1));
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "clock", (0, 0), PLAIN), Ok(Bounds { left: 10, top: 20, right: 160, bottom: 100 }));
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "clock", (1, 0), PLAIN), Err(NOT_AT_CORNER), "a page not at its corner");
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "clock", (0, -1), PLAIN), Err(NOT_AT_CORNER));
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "weather", (0, 0), PLAIN), Err(NOT_DRAWN));
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "desk", (0, 0), PLAIN), Err(OFF_WORK), "mostly off the primary's work area");
        // Only that page's: one closed left its report, and the page now
        // there hasn't said yet; nor is it heard for another page's label.
        assert_eq!(card_of(&reports, &both, "wallpaper-0-2", "clock", (0, 0), PLAIN), Err(NOT_MEASURED));
        reports.insert("wallpaper-1-1".to_owned(), report(rects(&[("clock", rect(0, 0, 100, 50))]), &side, 2));
        assert_eq!(card_of(&reports, &both, "wallpaper-0-1", "clock", (0, 0), PLAIN), Ok(Bounds { left: 10, top: 20, right: 160, bottom: 100 }), "not the newest of any page's");
        // Measured on the primary as it was: the screen changed since.
        let changed = [monitor(0, 1000, 96, true), side];
        assert_eq!(card_of(&reports, &changed, "wallpaper-0-1", "clock", (0, 0), PLAIN), Err(NOT_MEASURED));
        assert_eq!(card_of(&reports, &[], "wallpaper-0-1", "clock", (0, 0), PLAIN), Err(NOT_MEASURED), "no monitors");
        // Moved by the corner, across and down.
        let elsewhere = workerw::Monitor {
            bounds: Bounds { left: -200, top: -1080, right: 1720, bottom: 0 },
            work: Bounds { left: -200, top: -1080, right: 1720, bottom: -40 },
            dpi: 96,
            primary: true,
        };
        let mut there = BTreeMap::new();
        there.insert("wallpaper-2-1".to_owned(), report(rects(&[("clock", rect(10, 20, 160, 100))]), &elsewhere, 1));
        assert_eq!(
            card_of(&there, &[elsewhere], "wallpaper-2-1", "clock", (-200, -1080), PLAIN),
            Ok(Bounds { left: -190, top: -1060, right: -40, bottom: -980 })
        );
    }

    /// Those that open are the ones whose page says so, where each is, most
    /// of one off the screen too; and none by another page's report.
    #[test]
    fn the_cards_that_open_are_those_their_page_says() {
        let main = monitor(0, 1032, 96, true);
        let a = sizes(&[("clock", 4.0, 7.0), ("weather", 4.0, 7.0), ("desk", 9.0, 12.0), ("tyria", 4.0, 7.0)]);
        let opens = |r: Rect| Rect { opens: true, ..r };
        let r = rects(&[
            ("tyria", opens(rect(500, 20, 700, 100))),
            ("clock", opens(rect(10, 20, 160, 100))),
            ("weather", rect(200, 20, 400, 100)),
            ("desk", opens(rect(1800, 900, 2200, 1100))),
        ]);
        let mut reports = BTreeMap::new();
        reports.insert("wallpaper-0-1".to_owned(), Report { sizes: a, rects: r, on: measured_on(on(&main)).unwrap(), n: 1 });
        let at = |left, right| Bounds { left, top: 20, right, bottom: 100 };
        let low = Bounds { left: 1800, top: 900, right: 2200, bottom: 1100 };
        assert_eq!(card_of(&reports, &[main], "wallpaper-0-1", "desk", (0, 0), PLAIN), Err(OFF_WORK));
        assert_eq!(opening_of(&reports, main, "wallpaper-0-1", (0, 0), PLAIN), [("clock", at(10, 160)), ("desk", low), ("tyria", at(500, 700))]);
        for (label, origin, primary) in [("wallpaper-0-2", (0, 0), main), ("wallpaper-0-1", (1, 0), main), ("wallpaper-0-1", (0, 0), monitor(0, 1000, 96, true))] {
            assert!(opening_of(&reports, primary, label, origin, PLAIN).is_empty(), "{label} {origin:?}");
        }
        let src = include_str!("widget_layout.rs").replace("\r\n", "\n");
        assert!(src.contains("crate::settings::peek(|s| cards.retain(|(name, _)| s.cards.shows(name)));"), "of those the owner has there");
    }

    /// Settings' own look is what it then has.
    #[test]
    fn a_look_is_what_settings_has() {
        let _one = serial();
        let now = look();
        assert_eq!(kept().told.as_ref(), Some(&now));
    }

    /// A report shows only on the screen it was measured on: a share of
    /// one monitor's work area is no share of another's. Its page's height
    /// may be a CSS pixel off, as a page rounds it.
    #[test]
    fn sizes_go_with_the_screen_they_were_measured_on() {
        let one = [monitor(0, 1032, 96, true)];
        let other_dpi = [monitor(0, 1032, 144, true)];
        let other_area = [monitor(0, 1040, 96, true)];
        let a = sizes(&[("clock", 4.0, 7.0)]);
        let kept_one = reports(&[("p", &a, on(&one[0]), 1)]);
        assert_eq!(view_of(&kept_one, (&one, 0, PLAIN), None).sizes, a);
        assert!(view_of(&kept_one, (&other_dpi, 0, PLAIN), None).sizes.is_empty());
        assert!(view_of(&kept_one, (&other_area, 0, PLAIN), None).sizes.is_empty());
        assert!(view_of(&kept_one, (&[], 0, PLAIN), None).sizes.is_empty(), "no monitor");
        // Measured before the text changed: a card's size no more.
        for text in [Text { windows: 1.0, ours: 1.15 }, Text { windows: 1.5, ours: 1.0 }] {
            assert!(view_of(&kept_one, (&one, 0, text), None).sizes.is_empty(), "{text:?}");
        }
        assert_eq!((view_of(&kept_one, (&one, 76, PLAIN), None).icons, view_of(&kept_one, (&[], 76, PLAIN), None).icons), (76, 0));
        // 1366x768 at 125%: the page is 614 CSS pixels tall, not 614.4.
        let small = workerw::Monitor {
            bounds: Bounds { left: 0, top: 0, right: 1366, bottom: 768 },
            work: Bounds { left: 0, top: 0, right: 1366, bottom: 728 },
            dpi: 120,
            primary: true,
        };
        let rounded = Measured { width: 1366, height: 728, page_height: 614.0, dpr: 1.25, text: 1.0 };
        assert_eq!(view_of(&reports(&[("p", &a, rounded, 1)]), (&[small], 0, PLAIN), None).sizes, a);
        let far = Measured { page_height: 612.0, ..rounded };
        assert!(view_of(&reports(&[("p", &a, far, 1)]), (&[small], 0, PLAIN), None).sizes.is_empty());
        let scaled = Measured { dpr: 1.5, ..rounded };
        assert!(view_of(&reports(&[("p", &a, scaled, 1)]), (&[small], 0, PLAIN), None).sizes.is_empty());
        // Of two reports measured on the primary, the newer.
        let b = sizes(&[("desk", 9.0, 9.0)]);
        let two = reports(&[("p", &a, on(&one[0]), 1), ("q", &b, on(&one[0]), 2)]);
        assert_eq!(view_of(&two, (&one, 0, PLAIN), None).sizes, b);
        let two = reports(&[("p", &a, on(&one[0]), 2), ("q", &b, on(&one[0]), 1)]);
        assert_eq!(view_of(&two, (&one, 0, PLAIN), None).sizes, a);
    }

    #[test]
    fn a_screen_measured_on_is_a_screen() {
        let good = Measured { width: 1920, height: 1032, page_height: 1080.0, dpr: 1.0, text: 1.0 };
        assert!(measured_on(good).is_ok());
        for bad in [
            Measured { width: 0, ..good },
            Measured { height: -1, ..good },
            Measured { page_height: 0.0, ..good },
            Measured { page_height: f64::NAN, ..good },
            Measured { dpr: 0.0, ..good },
            Measured { dpr: f64::INFINITY, ..good },
            Measured { text: 0.0, ..good },
        ] {
            assert!(measured_on(bad).is_err(), "{bad:?}");
        }
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let m: Measured = serde_json::from_value(fixture["measuredSample"].clone()).unwrap();
        assert_eq!(m, Measured { width: 3840, height: 2352, page_height: 1200.0, dpr: 2.0, text: 1.0 });
        assert!(serde_json::from_value::<Measured>(json!({"width": 1, "height": 1, "pageHeight": 1.0, "dpr": 1.0, "text": 1.0, "x": 0})).is_err());
    }

    #[test]
    fn the_copy_is_the_primarys_work_area_and_page() {
        let primary = monitor(1920, 1032, 144, true);
        let (work, page) = primary_of(&[monitor(0, 1080, 96, false), primary], PLAIN).unwrap();
        assert_eq!(work, Work { width: 1920, height: 1032 });
        assert_eq!(page, Page { height: 720.0, dpr: 1.5, text: 1.0 }, "1080 pixels at 150%");
        let (work, page) = primary_of(&[monitor(0, 1040, 96, false)], PLAIN).unwrap();
        assert_eq!((work, page), (Work { width: 1920, height: 1040 }, Page { height: 1080.0, dpr: 1.0, text: 1.0 }), "none primary");
        assert_eq!(primary_of(&[], PLAIN), None);
        assert_eq!(primary_of(&[monitor(0, 0, 96, true)], PLAIN), None, "no area");
        // Windows' own Text size makes the page's pixels larger, and so
        // fewer; the setting's is the page's own to draw its cards by.
        let (_, page) = primary_of(&[monitor(0, 1040, 96, true)], Text { windows: 2.25, ours: 1.3 }).unwrap();
        assert_eq!(page, Page { height: 480.0, dpr: 2.25, text: 1.3 });
        let none = view_of(&BTreeMap::new(), (&[], 0, PLAIN), None);
        assert_eq!((none.work, none.page), (None, None));
    }

    /// Fritz is where he stands on the primary's work area, wherever that
    /// begins; nowhere while his core is on another monitor, or he is
    /// hidden.
    #[test]
    fn he_is_on_the_copy_where_he_stands() {
        let m = workerw::Monitor { work: Bounds { left: 1980, top: 40, right: 3840, bottom: 1080 }, ..monitor(1920, 1080, 96, true) };
        let at = Bounds { left: 3000, top: 300, right: 3480, bottom: 940 };
        let (x, y) = crate::wallpaper::core_of(at);
        let him = him_on(&m, Some(at)).unwrap();
        assert_eq!(him, Him { left: 1020, top: 260, width: 480, height: 640, x: x - 1980, y: y - 40 });
        assert_eq!((him.x, him.y > him.height / 2), (1260, true), "his middle, below his window's");
        // Part of him is past its left edge, and the taskbar's: still there.
        assert_eq!(him_on(&m, Some(Bounds { left: 1700, right: 2180, ..at })).map(|h| h.left), Some(-280));
        assert_eq!(him_on(&m, Some(Bounds { left: 1600, right: 2080, ..at })), None, "his core on the one beside it");
        assert_eq!(him_on(&m, None), None);
        let two = [monitor(0, 1032, 96, false), m];
        assert_eq!(view_of(&BTreeMap::new(), (&two, 0, PLAIN), Some(at)).him, Some(him));
        assert_eq!(view_of(&BTreeMap::new(), (&[], 0, PLAIN), Some(at)).him, None, "no monitor");
    }

    /// Settings hears of him as he comes, goes or moves, once it has asked;
    /// not of a move that leaves what it shows as it was.
    #[test]
    fn settings_hears_where_he_stands() {
        let _one = serial();
        *kept() = Kept::NONE;
        let m = [monitor(0, 1032, 96, true)];
        let at = Bounds { left: 1000, top: 300, right: 1480, bottom: 940 };
        let heard = std::cell::RefCell::new(Vec::new());
        let stands = |at| he_stands_on(at, (&m, 0, PLAIN), |v| heard.borrow_mut().push(v.him.map(|h| h.left)));
        stands(Some(at));
        assert!(heard.borrow().is_empty(), "nothing asked yet");
        assert_eq!(kept().him, Some(at));
        kept().told = Some(view_of(&BTreeMap::new(), (&m, 0, PLAIN), Some(at)));
        stands(Some(at));
        stands(Some(Bounds { left: 1100, right: 1580, ..at }));
        stands(Some(Bounds { left: 2100, right: 2580, ..at }));
        stands(Some(Bounds { left: 2200, right: 2680, ..at }));
        stands(None);
        stands(Some(at));
        assert_eq!(*heard.borrow(), [Some(1100), None, Some(1000)], "off the primary is as good as gone");
        // Asked at its ticks, where he is shown, by the scene's watch alone;
        // told to Settings alone.
        let watch = include_str!("wallpaper.rs").replace("\r\n", "\n");
        assert!(watch.contains("    let here = status.open && !status.parked;\n"));
        assert!(watch.contains(
            "    if ticked {\n        crate::widget_layout::he_stands(standing.filter(|_| here), |view| {\n            let _ = app.emit_to(crate::CONTROL_LABEL, crate::widget_layout::SIZES_EVENT, view);"
        ));
        *kept() = Kept::NONE;
    }

    /// The view's keys are the page's (src/control/api.ts reads the
    /// fixture's sample).
    #[test]
    fn the_view_is_the_wire_contract() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(fixture["events"]["widgetSizes"], SIZES_EVENT);
        let sample = &fixture["layoutViewSample"];
        let view = View {
            work: Some(Work { width: 3840, height: 2352 }),
            page: Some(Page { height: 1200.0, dpr: 2.0, text: 1.0 }),
            icons: 152,
            sizes: sizes(&[("clock", 4.5, 8.25), ("desk", 9.75, 13.5)]),
            him: Some(Him { left: 2600, top: 1000, width: 960, height: 1280, x: 3080, y: 1736 }),
        };
        assert_eq!(&serde_json::to_value(&view).unwrap(), sample);
        assert_eq!(
            serde_json::to_value(View { work: None, page: None, icons: 0, sizes: BTreeMap::new(), him: None }).unwrap(),
            json!({"work": null, "page": null, "icons": 0, "sizes": {}, "him": null})
        );
    }
}
