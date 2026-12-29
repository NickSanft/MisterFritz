//! The study scene's cards as they stand on the primary monitor now: which
//! are on show, and the ring round one.
//!
//! The tour rings each card it speaks of (plan 20, T4; tour_host.rs), and
//! his page the one he has put something on ([`placed`], plan 22, R28): as
//! he lays it there, or once it shows if he isn't going. A card is on show
//! while the primary monitor's scene draws it and no window but his own is
//! in front of it, by the hop's own test (`card_cover`); one that isn't is
//! never rung, and his page hears when a window hides it, so that he says
//! where he left it. A scene drawn still (no motion) draws no ring.
//!
//! A card that has more to say opens at a click on it ([`opens`]), which the
//! mouse hook sees: the scene takes no input of its own.

use tauri::AppHandle;

use crate::visit::{self, Cover, Why};
use crate::windows_ext::Bounds;

/// The scene on the primary monitor: its page, its host's corner, and the
/// monitor.
struct Study {
    label: String,
    origin: (i32, i32),
    primary: crate::workerw::Monitor,
}

fn study() -> Option<Study> {
    let (label, origin) = crate::wallpaper::primary_scene()?;
    let primary = crate::workerw::monitors().into_iter().find(|m| m.primary)?;
    Some(Study { label, origin, primary })
}

/// Why a card isn't on show.
#[derive(Debug, PartialEq, Eq)]
enum Unseen {
    /// The scene doesn't draw it: its own reason.
    Undrawn(&'static str),
    Covered(Cover),
}

/// Where the card `name` is on the screen, if it is on show.
fn card_on(app: &AppHandle, s: &Study, name: &str) -> Result<Bounds, Unseen> {
    let at = crate::widget_layout::card_now(&s.label, name, s.origin, s.primary).map_err(Unseen::Undrawn)?;
    let scale = f64::from(s.primary.dpi.max(1)) / 96.0;
    let ours = crate::overlay_windows::avatar_hwnd(app);
    crate::windows_ext::card_cover(at, ours, s.primary.work, scale).map_err(Unseen::Covered)?;
    Ok(at)
}

/// One of his cards, by its name.
pub fn card_named(name: &str) -> Option<&'static str> {
    crate::settings::WIDGETS.into_iter().find(|w| *w == name)
}

/// The cards a click opens, or shuts (hook.rs), and where each is on the
/// screen, as they lie over one another: the topmost first. None while the
/// scene doesn't draw them, or they have no more to say. A window may be over
/// one: the press itself asks Windows whose it is there.
pub fn opens() -> Vec<(&'static str, Bounds)> {
    let (on, open) = crate::settings::peek(|s| (s.wallpaper.on, s.cards.open.clone()));
    let Some(s) = on.then(study).flatten() else {
        return Vec::new();
    };
    topmost_first(crate::widget_layout::opening_now(&s.label, s.origin, s.primary), &open)
}

/// `cards`, which come in the page's order, as they lie on it: those `open`
/// over the rest, the last opened over the others; and of the rest a later
/// one over an earlier. Pure.
fn topmost_first(mut cards: Vec<(&'static str, Bounds)>, open: &[String]) -> Vec<(&'static str, Bounds)> {
    cards.reverse();
    cards.sort_by_key(|(name, _)| std::cmp::Reverse(open.iter().position(|n| n == name)));
    cards
}

/// Why there is no scene on the primary monitor: turned off, or not there
/// for now (its page is starting, or Windows gave it no place).
pub fn no_scene() -> &'static str {
    if crate::settings::get().wallpaper.on {
        visit::NO_SCENE
    } else {
        visit::SCENE_OFF
    }
}

/// Of `cards`, the ones on show now, in their order; or, with none of them
/// on show, why. None when none are asked for (the scene isn't looked at
/// then).
pub fn shown(app: &AppHandle, cards: &[String]) -> Result<Vec<String>, Why> {
    if cards.is_empty() {
        return Ok(Vec::new());
    }
    let Some(s) = study() else {
        return Err(visit::Refused::from(no_scene()).why);
    };
    sorted(cards.iter().map(|c| (c, card_on(app, &s, c).map(|_| ()))))
}

/// The cards on show of `each`, looked at in turn, or why none is: a window
/// in front of one of them before anything else, as it is the person's to
/// move; and that none is drawn only when none is, for want of his brain's
/// word before being hidden. Pure.
fn sorted<'a>(each: impl Iterator<Item = (&'a String, Result<(), Unseen>)>) -> Result<Vec<String>, Why> {
    let mut on = Vec::new();
    let mut whys = Vec::new();
    for (card, seen) in each {
        match seen {
            Ok(()) => on.push(card.clone()),
            Err(Unseen::Undrawn(text)) => whys.push(visit::Refused::from(text).why),
            Err(Unseen::Covered(c)) => whys.push(c.why()),
        }
    }
    if !on.is_empty() {
        return Ok(on);
    }
    Err(if whys.contains(&Why::Covered) {
        Why::Covered
    } else if whys.iter().all(|w| *w == Why::Hidden) {
        Why::Hidden
    } else if whys.iter().all(|w| matches!(w, Why::Undrawn | Why::Hidden)) {
        Why::Undrawn
    } else {
        Why::Other
    })
}

/// Ring `card` where it is now, if it is on show; if not, why. None without
/// the study.
fn rung(app: &AppHandle, card: &'static str) -> Option<Result<(), Unseen>> {
    let s = study()?;
    Some(card_on(app, &s, card).map(|at| crate::wallpaper::spotlight(app, &s.label, s.primary, at)))
}

/// Ring `card` on the study, where it is now; nothing if it has gone or
/// been covered since.
pub fn ring(app: &AppHandle, card: &'static str) {
    let _ = rung(app, card);
}

/// What he put on `card` shows there now: the card is rung, or, when a
/// window is in front of it, that is the answer (true).
pub fn placed(app: &AppHandle, card: &'static str) -> bool {
    let how = rung(app, card);
    match &how {
        Some(Ok(())) => tracing::info!(card, "avatar: the scene is to ring the card he put something on"),
        Some(Err(why)) => tracing::info!(card, ?why, "avatar: the card he put something on isn't on show"),
        None => {}
    }
    hidden(how.as_ref())
}

/// Whether a window hides the card: never for a card not drawn, nor for one
/// whose windows couldn't be read, as nobody knows then. Pure.
fn hidden(rung: Option<&Result<(), Unseen>>) -> bool {
    matches!(rung, Some(Err(Unseen::Covered(Cover::Window { .. }))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> String {
        let src = include_str!("study.rs").replace("\r\n", "\n");
        src[..src.find("#[cfg(test)]").unwrap()].to_owned()
    }

    fn body<'a>(src: &'a str, sig: &str) -> &'a str {
        let at = src.find(sig).unwrap_or_else(|| panic!("no {sig}"));
        &src[at..at + src[at..].find("\n}\n").unwrap()]
    }

    /// Where two that open lie over one another, a click is the upper one's,
    /// as the page draws them (Widgets.tsx's `z-index`).
    #[test]
    fn the_cards_that_open_are_told_the_topmost_first() {
        let at = |left| Bounds { left, top: 0, right: left + 10, bottom: 10 };
        let cards = vec![("clock", at(0)), ("weather", at(1)), ("desk", at(2)), ("tyria", at(3))];
        let order = |open: &[&str]| {
            let open: Vec<String> = open.iter().map(|n| (*n).to_owned()).collect();
            let all = topmost_first(cards.clone(), &open);
            assert!(all.iter().all(|c| cards.contains(c)), "each at its own place");
            all.into_iter().map(|(name, _)| name).collect::<Vec<_>>()
        };
        assert_eq!(order(&[]), ["tyria", "desk", "weather", "clock"]);
        assert_eq!(order(&["clock"]), ["clock", "tyria", "desk", "weather"]);
        assert_eq!(order(&["tyria", "omen", "clock"]), ["clock", "tyria", "desk", "weather"]);
        let src = source();
        let opens = body(&src, "pub fn opens(");
        assert!(opens.contains("(s.wallpaper.on, s.cards.open.clone())") && opens.contains("let Some(s) = on.then(study).flatten() else {"), "{opens}");
    }

    /// The cards his page names are his cards, by their names.
    #[test]
    fn a_card_is_named_as_his_cards_are() {
        for w in crate::settings::WIDGETS {
            assert_eq!(card_named(w), Some(w));
        }
        for other in ["", "Clock", "clock ", "portal"] {
            assert_eq!(card_named(other), None, "{other:?}");
        }
    }

    /// He says a window is in front only when one is.
    #[test]
    fn only_a_window_hides_a_card() {
        let window = Cover::Window { class: "Notepad".into(), pid: 7 };
        assert!(hidden(Some(&Err(Unseen::Covered(window)))));
        for not in [Cover::Lost, Cover::TooMany] {
            assert!(!hidden(Some(&Err(Unseen::Covered(not)))));
        }
        assert!(!hidden(Some(&Err(Unseen::Undrawn("that card isn't drawn")))));
        assert!(!hidden(Some(&Ok(()))), "it is rung");
        assert!(!hidden(None), "no study");
    }

    /// A card on show is one the hop could go to: drawn on the primary's
    /// scene, and no window in front; and it is rung where it is now.
    #[test]
    fn a_card_is_rung_only_where_it_is_on_show() {
        let src = source();
        assert!(body(&src, "fn study(").contains(".find(|m| m.primary)?;"));
        let on = body(&src, "fn card_on(");
        assert!(on.contains("card_now(&s.label, name, s.origin, s.primary).map_err(Unseen::Undrawn)?;"), "{on}");
        assert!(on.contains("let ours = crate::overlay_windows::avatar_hwnd(app);"), "{on}");
        assert!(on.contains("crate::windows_ext::card_cover(at, ours, s.primary.work, scale).map_err(Unseen::Covered)?;\n    Ok(at)"), "{on}");
        assert_eq!(src.matches("wallpaper::spotlight(").count(), 1, "rung in one place");
        assert!(body(&src, "fn rung(").contains("card_on(app, &s, card).map(|at| crate::wallpaper::spotlight(app, &s.label, s.primary, at))"));
        for name in ["pub fn ring(", "pub fn placed("] {
            assert!(body(&src, name).contains("rung(app, card)"), "{name}");
        }
        assert!(body(&src, "pub fn placed(").ends_with("\n    }\n    hidden(how.as_ref())"));
        let shown = body(&src, "pub fn shown(");
        assert!(shown.contains("{\n    if cards.is_empty() {\n        return Ok(Vec::new());\n    }"), "asked for none, it never looks");
        assert!(shown.contains("let Some(s) = study() else {\n        return Err(visit::Refused::from(no_scene()).why);\n    };"), "{shown}");
        assert!(shown.ends_with("sorted(cards.iter().map(|c| (c, card_on(app, &s, c).map(|_| ()))))"), "{shown}");
        assert!(body(&src, "pub fn no_scene(").contains("if crate::settings::get().wallpaper.on {\n        visit::NO_SCENE\n    } else {\n        visit::SCENE_OFF"));
    }

    /// The tour rings those on show, and says why when none is.
    #[test]
    fn a_window_over_a_card_is_why_before_anything_else() {
        let cards = ["clock".to_owned(), "weather".to_owned(), "desk".to_owned()];
        let window = || Err(Unseen::Covered(Cover::Window { class: "Notepad".into(), pid: 7 }));
        let undrawn = || Err(Unseen::Undrawn(crate::widget_layout::NOT_DRAWN));
        let lost = || Err(Unseen::Covered(Cover::Lost));
        let look = |each: [Result<(), Unseen>; 3]| sorted(cards.iter().zip(each));
        assert_eq!(look([Ok(()), Ok(()), Ok(())]).unwrap(), cards);
        assert_eq!(look([window(), Ok(()), undrawn()]).unwrap(), ["weather"], "one is enough");
        for each in [[window(), window(), window()], [window(), undrawn(), lost()], [undrawn(), lost(), window()]] {
            assert_eq!(look(each), Err(Why::Covered));
        }
        // No card heard of yet; but one that is only lost may be back.
        assert_eq!(look([undrawn(), undrawn(), undrawn()]), Err(Why::Undrawn));
        assert_eq!(look([undrawn(), lost(), undrawn()]), Err(Why::Other));
        // Hidden by the owner, all of them, or all that he could have shown.
        let hid = || Err(Unseen::Undrawn(crate::widget_layout::HIDDEN));
        assert_eq!(look([hid(), hid(), hid()]), Err(Why::Hidden));
        assert_eq!(look([hid(), undrawn(), hid()]), Err(Why::Undrawn));
        assert_eq!(look([hid(), lost(), hid()]), Err(Why::Other));
        assert_eq!(look([hid(), Ok(()), hid()]).unwrap(), ["weather"]);
        let unmeasured = || Err(Unseen::Undrawn(crate::widget_layout::NOT_MEASURED));
        assert_eq!(look([unmeasured(), unmeasured(), unmeasured()]), Err(Why::Other));
    }
}
