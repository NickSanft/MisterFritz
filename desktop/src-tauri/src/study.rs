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

use tauri::AppHandle;

use crate::visit::Cover;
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

/// Of `cards`, the ones on show now, in their order: none without the
/// study, nor when none are asked for (the scene isn't looked at then).
pub fn shown(app: &AppHandle, cards: &[String]) -> Vec<String> {
    if cards.is_empty() {
        return Vec::new();
    }
    let Some(s) = study() else {
        return Vec::new();
    };
    cards.iter().filter(|c| card_on(app, &s, c).is_ok()).cloned().collect()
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
        assert!(shown.contains("{\n    if cards.is_empty() {\n        return Vec::new();\n    }"), "asked for none, it never looks");
        assert!(shown.ends_with("cards.iter().filter(|c| card_on(app, &s, c).is_ok()).cloned().collect()"), "{shown}");
    }
}
