//! Whether he is to go easy on this PC (plan 26, E6): Windows' energy saver
//! is on (power.rs), or nobody has touched the PC for five minutes
//! (cover.rs). Meanwhile the study holds still, and he is drawn half as often
//! while he has nothing to do. On battery alone nothing changes: energy saver
//! is Windows asking for less, a battery isn't.
//!
//! His page and the study's are told, and those alone; and only whether, not
//! why, as one of the reasons is that the owner isn't there.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tauri::{AppHandle, Emitter};

/// Sent to his page and to each study scene's as he is to go easy, or no
/// longer: `true` while he is.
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
}

impl Why {
    const NONE: Self = Self { saver: false, nobody: false };

    fn easy(self) -> bool {
        self.saver || self.nobody
    }

    /// Take in `change`: whether he is to go easy now, if that is news.
    fn news(&mut self, change: impl FnOnce(&mut Self)) -> Option<bool> {
        let was = self.easy();
        change(self);
        (self.easy() != was).then_some(!was)
    }
}

/// Why he is to, now. Held while the pages are told: the two reasons come
/// from two threads, and the last word they hear must be the true one.
static WHY: Mutex<Why> = Mutex::new(Why::NONE);

fn why() -> MutexGuard<'static, Why> {
    WHY.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether he is to go easy, for a page as it starts (`power_easy`).
pub fn on() -> bool {
    why().easy()
}

/// The power watch's word: Windows' energy saver is on, or off.
pub fn saver(app: &AppHandle, on: bool) {
    tell(app, |w| w.saver = on);
}

/// The cover watch's word, once a second: whether nobody has touched the PC
/// for [`NOBODY_AFTER`]. Never logged, as the owner's being away isn't.
pub fn nobody(app: &AppHandle, on: bool) {
    tell(app, |w| w.nobody = on);
}

fn tell(app: &AppHandle, change: impl FnOnce(&mut Why)) {
    let mut why = why();
    let Some(easy) = why.news(change) else {
        return;
    };
    for label in std::iter::once(crate::OVERLAY_LABEL.to_owned()).chain(crate::wallpaper::labels()) {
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
    use super::{may_ask, Why, NOBODY_AFTER};

    /// Told as the first reason comes and as the last one goes, and at
    /// nothing between.
    #[test]
    fn he_goes_easy_while_there_is_a_reason() {
        let mut why = Why::NONE;
        assert!(!why.easy());
        assert_eq!(why.news(|w| w.nobody = false), None, "as it starts");
        assert_eq!(why.news(|w| w.saver = true), Some(true));
        assert_eq!(why.news(|w| w.saver = true), None, "said again");
        assert_eq!(why.news(|w| w.nobody = true), None, "a second reason");
        assert_eq!(why.news(|w| w.saver = false), None, "one is left");
        assert!(why.easy());
        assert_eq!(why.news(|w| w.nobody = false), Some(false));
        assert_eq!(why.news(|w| w.nobody = true), Some(true), "nobody there, by itself");
        assert_eq!(why.news(|w| w.nobody = false), Some(false));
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
        assert!(code.contains("std::iter::once(crate::OVERLAY_LABEL.to_owned()).chain(crate::wallpaper::labels())"));
        // Told under the lock, so the last word is the true one; and whether,
        // never why. Nothing of it is in the log.
        let tell = &code[code.find("fn tell(").unwrap()..];
        assert!(tell.find("let mut why = why();").unwrap() < tell.find("app.emit_to(").unwrap());
        assert!(!code.contains("tracing::info") && !code.contains("tracing::debug"));
    }
}
