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

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use crate::settings::WIDGETS;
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

/// The primary monitor's work area, in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Work {
    pub width: i32,
    pub height: i32,
}

/// The primary monitor's study scene page as it is laid out: its height in
/// CSS pixels (the whole monitor's), and the monitor's pixels to a CSS
/// pixel (its DPI over 96).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Page {
    pub height: f64,
    pub dpr: f64,
}

/// What Settings › Layout shows.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct View {
    /// The copy's shape; null only if Windows lists no monitor with an area.
    pub work: Option<Work>,
    /// Null when `work` is.
    pub page: Option<Page>,
    /// The cards the scene draws, as it last measured them; none before it
    /// has (a card not drawn yet has none either).
    pub sizes: Sizes,
}

/// The screen a report's sizes were measured on, as its page had it: the
/// work area in physical pixels, the page's height in CSS pixels, and its
/// scale.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Measured {
    pub width: i32,
    pub height: i32,
    pub page_height: f64,
    pub dpr: f64,
}

/// A page's newest report: the sizes, the screen they were measured on, and
/// when it came (in the order kept).
struct Report {
    sizes: Sizes,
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
}

static KEPT: Mutex<Kept> = Mutex::new(Kept { reports: BTreeMap::new(), n: 0, told: None });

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

/// The primary monitor among `monitors` (the first, if Windows names none
/// primary): its work area and its page; none when it has no area. Pure.
pub fn primary_of(monitors: &[workerw::Monitor]) -> Option<(Work, Page)> {
    let m = monitors.iter().find(|m| m.primary).or_else(|| monitors.first())?;
    let work = Work { width: m.work.width(), height: m.work.height() };
    if work.width <= 0 || work.height <= 0 || m.bounds.height() <= 0 {
        return None;
    }
    let dpr = f64::from(m.dpi) / 96.0;
    Some((work, Page { height: f64::from(m.bounds.height()) / dpr, dpr }))
}

/// What is wrong with the screen a report says it was measured on, if
/// anything; else that screen. Pure.
pub fn measured_on(m: Measured) -> Result<(Work, Page), String> {
    let above = |v: f64| v.is_finite() && v > 0.0;
    if m.width <= 0 || m.height <= 0 || !above(m.page_height) || !above(m.dpr) {
        return Err("a report measured on no screen".to_owned());
    }
    Ok((Work { width: m.width, height: m.height }, Page { height: m.page_height, dpr: m.dpr }))
}

/// Whether sizes measured on `on` fit the primary monitor `now`: the same
/// work area, and the same page (its height to within a CSS pixel, as a
/// page rounds it, and its scale to within a hundredth). Pure.
pub fn fits(on: (Work, Page), now: (Work, Page)) -> bool {
    on.0 == now.0 && (on.1.height - now.1.height).abs() <= 1.0 && (on.1.dpr - now.1.dpr).abs() <= 0.01
}

/// The view on `monitors` as they are: the newest report measured on the
/// primary monitor now; a report measured on another (made while the
/// screen changed, or before the study scene was turned off and the
/// primary changed) is none of its, since a size is a share of the screen
/// it was measured on. Pure.
fn view_of(reports: &BTreeMap<String, Report>, monitors: &[workerw::Monitor]) -> View {
    let primary = primary_of(monitors);
    let sizes = primary
        .and_then(|now| reports.values().filter(|r| fits(r.on, now)).max_by_key(|r| r.n))
        .map(|r| r.sizes.clone())
        .unwrap_or_default();
    View { work: primary.map(|p| p.0), page: primary.map(|p| p.1), sizes }
}

/// Keep page `label`'s newest report, checked, measured on `on`; if what
/// Settings shows, with the monitors as they are now, is not what it was
/// last told or asked for, `tell` hears it, before the next report may be
/// kept (so Settings hears them in the order they were kept).
pub fn keep_on(
    label: &str,
    sizes: Sizes,
    on: Measured,
    monitors: &[workerw::Monitor],
    tell: impl FnOnce(&View),
) -> Result<(), String> {
    if let Some(why) = sizes_problem(&sizes) {
        return Err(why);
    }
    let on = measured_on(on)?;
    let mut k = kept();
    k.n += 1;
    let n = k.n;
    k.reports.insert(label.to_owned(), Report { sizes, on, n });
    while k.reports.len() > PAGES_KEPT {
        let oldest = k.reports.iter().min_by_key(|(_, r)| r.n).map(|(l, _)| l.clone());
        if let Some(l) = oldest {
            k.reports.remove(&l);
        }
    }
    let now = view_of(&k.reports, monitors);
    if k.told.as_ref() != Some(&now) {
        tell(&now);
        k.told = Some(now);
    }
    Ok(())
}

/// `keep_on` with Windows' monitors now.
pub fn keep(label: &str, sizes: Sizes, on: Measured, tell: impl FnOnce(&View)) -> Result<(), String> {
    keep_on(label, sizes, on, &workerw::monitors(), tell)
}

/// What Settings › Layout shows now, for Settings, which then has it (so a
/// report is told it only when it is something else).
pub fn look() -> View {
    let monitors = workerw::monitors();
    let mut k = kept();
    let now = view_of(&k.reports, &monitors);
    k.told = Some(now.clone());
    now
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::windows_ext::Bounds;
    use serde_json::{json, Value};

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
        Measured { width: m.work.width(), height: m.work.height(), page_height: (f64::from(m.bounds.height()) / dpr).round(), dpr }
    }

    fn reports(list: &[(&str, &Sizes, Measured, u64)]) -> BTreeMap<String, Report> {
        list.iter()
            .map(|&(l, s, m, n)| (l.to_owned(), Report { sizes: s.clone(), on: measured_on(m).unwrap(), n }))
            .collect()
    }

    /// The newest report is kept, and Settings told only when what it
    /// shows changed: the sizes, or the primary monitor; a refused one
    /// keeps what was and tells nothing; Settings' own look is what it was
    /// told.
    #[test]
    fn the_newest_report_is_kept_and_told_when_it_changes() {
        let _one = serial();
        *kept() = Kept { reports: BTreeMap::new(), n: 0, told: None };
        let one = [monitor(0, 1032, 96, true)];
        let two = [monitor(0, 1032, 96, false), monitor(1920, 1040, 144, true)];
        let mut heard: Vec<View> = Vec::new();
        let a = sizes(&[("clock", 4.0, 7.0)]);
        keep_on("wallpaper-0-1", a.clone(), on(&one[0]), &one, |v| heard.push(v.clone())).unwrap();
        assert_eq!(heard.len(), 1);
        assert_eq!((heard[0].work, heard[0].sizes.clone()), (Some(Work { width: 1920, height: 1032 }), a.clone()));
        keep_on("wallpaper-0-1", a.clone(), on(&one[0]), &one, |_| panic!("the same again, told")).unwrap();
        assert!(keep_on("wallpaper-0-1", sizes(&[("clock", 4.0, 0.0)]), on(&one[0]), &one, |_| panic!("a refusal told")).is_err());
        let bad = Measured { width: 0, ..on(&one[0]) };
        assert!(keep_on("wallpaper-0-1", a.clone(), bad, &one, |_| panic!("a refusal told")).is_err());
        assert!(keep_on("wallpaper-0-2", a.clone(), bad, &one, |_| panic!("a refusal told")).is_err());
        {
            let k = kept();
            assert_eq!(k.reports["wallpaper-0-1"].sizes, a, "a refusal keeps what was");
            assert_eq!(k.reports.len(), 1, "and keeps nothing of its own");
        }
        // The primary changes: the first page's report was measured on the
        // old one, so on the new it shows nothing, and that is told.
        keep_on("wallpaper-0-1", a.clone(), on(&one[0]), &two, |v| heard.push(v.clone())).unwrap();
        assert_eq!(heard.last().unwrap().work, Some(Work { width: 1920, height: 1040 }));
        assert!(heard.last().unwrap().sizes.is_empty());
        // The new primary's page reports: its sizes are shown.
        let b = sizes(&[("clock", 4.0, 7.0), ("desk", 9.0, 12.0)]);
        keep_on("wallpaper-1-1", b.clone(), on(&two[1]), &two, |v| heard.push(v.clone())).unwrap();
        assert_eq!(heard.last().unwrap().sizes, b);
        // The old page's late report, measured on the old primary, changes nothing.
        keep_on("wallpaper-0-1", sizes(&[("clock", 9.0, 9.0)]), on(&one[0]), &two, |_| panic!("an old screen's report told")).unwrap();
        keep_on("wallpaper-1-1", sizes(&[]), on(&two[1]), &two, |v| heard.push(v.clone())).unwrap();
        assert!(heard.last().unwrap().sizes.is_empty(), "a card no longer drawn has none");
        assert_eq!(heard.len(), 4);
        // What Settings asked for is what it has: on these monitors, the
        // first page's report is shown, and a report saying so isn't told.
        let looked = view_of(&kept().reports, &one);
        kept().told = Some(looked.clone());
        assert_eq!(looked.sizes, sizes(&[("clock", 9.0, 9.0)]));
        keep_on("wallpaper-0-1", sizes(&[("clock", 9.0, 9.0)]), on(&one[0]), &one, |_| panic!("what Settings has, told")).unwrap();
        // No more than PAGES_KEPT pages are kept, the oldest going first:
        // wallpaper-1-1 is now the oldest, though wallpaper-0-1 comes first
        // by its label.
        // (One lock at a time: a second in the same statement would wait on the first.)
        let newer = kept().reports["wallpaper-0-1"].n;
        let older = kept().reports["wallpaper-1-1"].n;
        assert!(newer > older);
        for i in 0..PAGES_KEPT - 1 {
            keep_on(&format!("wallpaper-9-{i}"), a.clone(), on(&one[0]), &one, |_| {}).unwrap();
        }
        let k = kept();
        assert_eq!(k.reports.len(), PAGES_KEPT);
        assert!(!k.reports.contains_key("wallpaper-1-1"), "the oldest gone");
        assert!(k.reports.contains_key("wallpaper-0-1"), "not the first by its label");
        assert!(k.reports.contains_key(&format!("wallpaper-9-{}", PAGES_KEPT - 2)));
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
        assert_eq!(view_of(&kept_one, &one).sizes, a);
        assert!(view_of(&kept_one, &other_dpi).sizes.is_empty());
        assert!(view_of(&kept_one, &other_area).sizes.is_empty());
        assert!(view_of(&kept_one, &[]).sizes.is_empty(), "no monitor");
        // 1366x768 at 125%: the page is 614 CSS pixels tall, not 614.4.
        let small = workerw::Monitor {
            bounds: Bounds { left: 0, top: 0, right: 1366, bottom: 768 },
            work: Bounds { left: 0, top: 0, right: 1366, bottom: 728 },
            dpi: 120,
            primary: true,
        };
        let rounded = Measured { width: 1366, height: 728, page_height: 614.0, dpr: 1.25 };
        assert_eq!(view_of(&reports(&[("p", &a, rounded, 1)]), &[small]).sizes, a);
        let far = Measured { page_height: 612.0, ..rounded };
        assert!(view_of(&reports(&[("p", &a, far, 1)]), &[small]).sizes.is_empty());
        let scaled = Measured { dpr: 1.5, ..rounded };
        assert!(view_of(&reports(&[("p", &a, scaled, 1)]), &[small]).sizes.is_empty());
        // Of two reports measured on the primary, the newer.
        let b = sizes(&[("desk", 9.0, 9.0)]);
        let two = reports(&[("p", &a, on(&one[0]), 1), ("q", &b, on(&one[0]), 2)]);
        assert_eq!(view_of(&two, &one).sizes, b);
        let two = reports(&[("p", &a, on(&one[0]), 2), ("q", &b, on(&one[0]), 1)]);
        assert_eq!(view_of(&two, &one).sizes, a);
    }

    #[test]
    fn a_screen_measured_on_is_a_screen() {
        let good = Measured { width: 1920, height: 1032, page_height: 1080.0, dpr: 1.0 };
        assert!(measured_on(good).is_ok());
        for bad in [
            Measured { width: 0, ..good },
            Measured { height: -1, ..good },
            Measured { page_height: 0.0, ..good },
            Measured { page_height: f64::NAN, ..good },
            Measured { dpr: 0.0, ..good },
            Measured { dpr: f64::INFINITY, ..good },
        ] {
            assert!(measured_on(bad).is_err(), "{bad:?}");
        }
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let m: Measured = serde_json::from_value(fixture["measuredSample"].clone()).unwrap();
        assert_eq!(m, Measured { width: 3840, height: 2352, page_height: 1200.0, dpr: 2.0 });
        assert!(serde_json::from_value::<Measured>(json!({"width": 1, "height": 1, "pageHeight": 1.0, "dpr": 1.0, "x": 0})).is_err());
    }

    #[test]
    fn the_copy_is_the_primarys_work_area_and_page() {
        let primary = monitor(1920, 1032, 144, true);
        let (work, page) = primary_of(&[monitor(0, 1080, 96, false), primary]).unwrap();
        assert_eq!(work, Work { width: 1920, height: 1032 });
        assert_eq!(page, Page { height: 720.0, dpr: 1.5 }, "1080 pixels at 150%");
        let (work, page) = primary_of(&[monitor(0, 1040, 96, false)]).unwrap();
        assert_eq!((work, page), (Work { width: 1920, height: 1040 }, Page { height: 1080.0, dpr: 1.0 }), "none primary");
        assert_eq!(primary_of(&[]), None);
        assert_eq!(primary_of(&[monitor(0, 0, 96, true)]), None, "no area");
        let none = view_of(&BTreeMap::new(), &[]);
        assert_eq!((none.work, none.page), (None, None));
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
            page: Some(Page { height: 1200.0, dpr: 2.0 }),
            sizes: sizes(&[("clock", 4.5, 8.25), ("desk", 9.75, 13.5)]),
        };
        assert_eq!(&serde_json::to_value(&view).unwrap(), sample);
        assert_eq!(
            serde_json::to_value(View { work: None, page: None, sizes: BTreeMap::new() }).unwrap(),
            json!({"work": null, "page": null, "sizes": {}})
        );
    }
}
