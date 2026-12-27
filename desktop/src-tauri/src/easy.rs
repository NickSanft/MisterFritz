//! Whether he and his study are to go easy on this PC (plan 26, E6): Windows'
//! energy saver is on (power.rs), or nobody has touched the PC for five
//! minutes (cover.rs). Meanwhile the study holds still, and he is drawn half
//! as often while he has nothing to do. On battery alone the study holds
//! still too (plan 28, F1): it is there to be looked at, and moves for no
//! other reason. He changes nothing for that: energy saver is Windows asking
//! for less, a battery isn't.
//!
//! His page and the study's are told, each what is its own, and those alone;
//! and only whether, not why, as one of the reasons is that the owner isn't
//! there.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tauri::{AppHandle, Emitter};

/// Sent to his page, and to each study scene's, as it is to go easy, or no
/// longer: `true` while it is.
pub const EASY_EVENT: &str = "power:easy";

/// How long with no key or mouse before nobody counts as there. Longer than
/// his reminders wait for (`cover::AWAY_AFTER`): someone watching a film
/// touches nothing for a while.
pub const NOBODY_AFTER: Duration = Duration::from_secs(5 * 60);

/// The reasons for it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Why {
    /// Windows' energy saver is on.
    saver: bool,
    /// Nobody is there.
    nobody: bool,
    /// The PC is on battery: the study's reason alone.
    battery: bool,
}

/// Whether each of the two is to go easy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Easy {
    he: bool,
    study: bool,
}

impl Why {
    const NONE: Self = Self { saver: false, nobody: false, battery: false };

    fn easy(self) -> Easy {
        let he = self.saver || self.nobody;
        Easy { he, study: he || self.battery }
    }

    /// Take in `change`: what is news to him, and what is to his study.
    fn news(&mut self, change: impl FnOnce(&mut Self)) -> (Option<bool>, Option<bool>) {
        let was = self.easy();
        change(self);
        let now = self.easy();
        ((now.he != was.he).then_some(now.he), (now.study != was.study).then_some(now.study))
    }
}

/// Why, now. Held while the pages are told: the reasons come from two
/// threads, and the last word they hear must be the true one.
static WHY: Mutex<Why> = Mutex::new(Why::NONE);

fn why() -> MutexGuard<'static, Why> {
    WHY.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether the page of window `label` is to go easy, as it starts
/// (`power_easy`).
pub fn on(label: &str) -> bool {
    let easy = why().easy();
    if label == crate::OVERLAY_LABEL { easy.he } else { easy.study }
}

/// The power watch's word: Windows' energy saver is on, or off.
pub fn saver(app: &AppHandle, on: bool) {
    tell(app, |w| w.saver = on);
}

/// The power watch's word: the PC is on battery, or on the mains.
pub fn battery(app: &AppHandle, on: bool) {
    tell(app, |w| w.battery = on);
}

/// The cover watch's word, once a second: whether nobody has touched the PC
/// for [`NOBODY_AFTER`]. Never logged, as the owner's being away isn't.
pub fn nobody(app: &AppHandle, on: bool) {
    tell(app, |w| w.nobody = on);
}

fn tell(app: &AppHandle, change: impl FnOnce(&mut Why)) {
    let mut why = why();
    let (he, study) = why.news(change);
    let him = he.map(|easy| (crate::OVERLAY_LABEL.to_owned(), easy));
    let scenes = study.into_iter().flat_map(|easy| crate::wallpaper::labels().into_iter().map(move |label| (label, easy)));
    for (label, easy) in him.into_iter().chain(scenes) {
        if let Err(e) = app.emit_to(label.as_str(), EASY_EVENT, easy) {
            tracing::warn!(error = %e, "couldn't tell a page whether to go easy");
        }
    }
}

/// Whether the window `label` may ask: his, or a study scene's.
pub fn may_ask(label: &str) -> bool {
    label == crate::OVERLAY_LABEL || crate::wallpaper::is_wallpaper(label)
}

#[cfg(test)]
mod tests {
    use super::{may_ask, Easy, Why, NOBODY_AFTER};

    /// Told as the first reason comes and as the last one goes, and at
    /// nothing between.
    #[test]
    fn he_and_his_study_go_easy_while_there_is_a_reason() {
        let both = |easy| (Some(easy), Some(easy));
        let none = (None, None);
        let mut why = Why::NONE;
        assert_eq!(why.easy(), Easy { he: false, study: false });
        assert_eq!(why.news(|w| w.nobody = false), none, "as it starts");
        assert_eq!(why.news(|w| w.saver = true), both(true));
        assert_eq!(why.news(|w| w.saver = true), none, "said again");
        assert_eq!(why.news(|w| w.nobody = true), none, "a second reason");
        assert_eq!(why.news(|w| w.saver = false), none, "one is left");
        assert_eq!(why.easy(), Easy { he: true, study: true });
        assert_eq!(why.news(|w| w.nobody = false), both(false));
        assert_eq!(why.news(|w| w.nobody = true), both(true), "nobody there, by itself");
        assert_eq!(why.news(|w| w.nobody = false), both(false));
    }

    /// On battery the study holds still, and he does as he did.
    #[test]
    fn on_battery_the_study_alone_goes_easy() {
        let mut why = Why::NONE;
        assert_eq!(why.news(|w| w.battery = true), (None, Some(true)));
        assert_eq!(why.easy(), Easy { he: false, study: true });
        // Nobody there as well: news to him, and none to the study.
        assert_eq!(why.news(|w| w.nobody = true), (Some(true), None));
        assert_eq!(why.news(|w| w.battery = false), (None, None), "plugged in, with nobody there");
        assert_eq!(why.news(|w| w.battery = true), (None, None));
        assert_eq!(why.news(|w| w.nobody = false), (Some(false), None), "back, and still on battery");
        assert_eq!(why.news(|w| w.battery = false), (None, Some(false)));
    }

    /// Longer than a reminder waits: a film is watched with no key or mouse.
    #[test]
    fn nobody_is_there_after_five_minutes() {
        assert_eq!(NOBODY_AFTER.as_secs(), 300);
        assert!(NOBODY_AFTER > crate::cover::AWAY_AFTER);
    }

    /// That nobody is there is for his page and the study's alone.
    #[test]
    fn his_page_and_the_studys_are_told_and_no_other() {
        assert!(may_ask(crate::OVERLAY_LABEL));
        assert!(may_ask(&crate::wallpaper::label(0, 1)));
        for other in [crate::CONTROL_LABEL, "prompt", "said", "tour", "wallpaper", ""] {
            assert!(!may_ask(other), "{other}");
        }
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        assert!(lib.contains("async fn power_easy(webview: tauri::Webview) -> Result<bool, String> {\n    if !easy::may_ask(webview.label()) {\n        return Err("));
        let src = include_str!("easy.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert_eq!(code.matches(".emit").count(), 1);
        assert!(code.contains("let him = he.map(|easy| (crate::OVERLAY_LABEL.to_owned(), easy));"));
        assert!(code.contains("study.into_iter().flat_map(|easy| crate::wallpaper::labels().into_iter().map(move |label| (label, easy)));"));
        // Each asks for its own.
        assert!(code.contains("if label == crate::OVERLAY_LABEL { easy.he } else { easy.study }"));
        assert!(lib.contains("    Ok(easy::on(webview.label()))\n"));
        // Told under the lock, so the last word is the true one; and whether,
        // never why. Nothing of it is in the log.
        let tell = &code[code.find("fn tell(").unwrap()..];
        assert!(tell.find("let mut why = why();").unwrap() < tell.find("app.emit_to(").unwrap());
        assert!(!code.contains("tracing::info") && !code.contains("tracing::debug"));
    }
}
