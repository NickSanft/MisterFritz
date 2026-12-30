//! Settings' button on the taskbar fills while something of his downloads: a
//! newer version, his models, his voice, his hearing, what he reads Google
//! with, Plex's server (plan 28, F15). So a download of gigabytes can be left behind another
//! window and still be seen getting on.

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use tauri::window::{ProgressBarState, ProgressBarStatus};
use tauri::{AppHandle, Manager};

/// What downloads, each with a place in [`Fill`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum What {
    Update,
    Models,
    Voice,
    Hearing,
    Google,
    Plex,
    Converter,
    WebServer,
}

/// How far each download is, 0 to 100, and what the button was last told.
#[derive(Debug, Default)]
struct Fill {
    each: [Option<u64>; 8],
    told: Option<(Option<u64>, Instant)>,
}

static FILL: Mutex<Fill> = Mutex::new(Fill { each: [None; 8], told: None });
/// The same figure is told again after this long: Windows forgets it with
/// the button, which is gone while Settings is closed.
const AGAIN: Duration = Duration::from_secs(1);

impl Fill {
    /// `what` is `at` (bytes here, of how many), or isn't downloading: what
    /// to tell the button, if anything. With two at once it shows the one
    /// that is further behind, so it is full only when all of it is here.
    fn heard(&mut self, what: What, at: Option<(u64, u64)>, now: Instant) -> Option<Option<u64>> {
        self.each[what as usize] = at.map(|(got, of)| (got.min(of) * 100).checked_div(of).unwrap_or(0));
        let next = self.each.iter().flatten().min().copied();
        let due = match self.told {
            None => next.is_some(),
            Some((told, when)) => told != next || (next.is_some() && now.duration_since(when) >= AGAIN),
        };
        due.then(|| {
            self.told = Some((next, now));
            next
        })
    }
}

/// How far `what` is, as its own status has it: bytes here, of how many;
/// `None` when it isn't downloading.
pub(crate) fn fill(app: &AppHandle, what: What, at: Option<(u64, u64)>) {
    let mut fill = FILL.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(next) = fill.heard(what, at, Instant::now()) else {
        return;
    };
    let Some(settings) = app.get_webview_window(crate::CONTROL_LABEL) else {
        return;
    };
    let status = if next.is_some() { ProgressBarStatus::Normal } else { ProgressBarStatus::None };
    if let Err(e) = settings.set_progress_bar(ProgressBarState { status: Some(status), progress: next }) {
        tracing::debug!(error = %e, "couldn't fill the taskbar's button");
    }
}

#[cfg(test)]
mod tests {
    use super::{Fill, What, AGAIN};
    use std::time::Instant;

    #[test]
    fn the_button_shows_the_one_furthest_behind_and_empties_at_the_end() {
        let (mut fill, t) = (Fill::default(), Instant::now());
        assert_eq!(fill.heard(What::Update, None, t), None, "nothing to say yet");
        assert_eq!(fill.heard(What::Models, Some((0, 0)), t), Some(Some(0)), "its size not known yet");
        assert_eq!(fill.heard(What::Models, Some((50, 200)), t), Some(Some(25)));
        assert_eq!(fill.heard(What::Models, Some((51, 200)), t), None, "the same whole per cent");
        assert_eq!(fill.heard(What::Voice, Some((1, 2)), t), None, "further on than his models");
        assert_eq!(fill.heard(What::Models, Some((180, 200)), t), Some(Some(50)), "his voice is behind now");
        assert_eq!(fill.heard(What::Voice, None, t), Some(Some(90)));
        assert_eq!(fill.heard(What::Models, Some((300, 200)), t), Some(Some(100)), "never past the end");
        assert_eq!(fill.heard(What::Models, None, t), Some(None), "emptied");
        assert_eq!(fill.heard(What::Models, None, t + AGAIN * 9), None, "and once is enough");
    }

    #[test]
    fn a_button_that_is_back_hears_it_again() {
        let (mut fill, t) = (Fill::default(), Instant::now());
        assert_eq!(fill.heard(What::Update, Some((1, 4)), t), Some(Some(25)));
        assert_eq!(fill.heard(What::Update, Some((1, 4)), t + AGAIN / 2), None);
        assert_eq!(fill.heard(What::Update, Some((1, 4)), t + AGAIN), Some(Some(25)));
        assert_eq!(fill.heard(What::Update, Some((1, 4)), t + AGAIN * 3 / 2), None);
    }

    /// Everything that downloads for him says so, beside what it tells
    /// Settings.
    #[test]
    fn every_download_of_his_fills_it() {
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        let code = &lib[..lib.find("\nmod tests {").unwrap()];
        for its in [
            "updates::STATUS_EVENT, s);\n                taskbar::fill(&h, taskbar::What::Update, (s.stage == updates::Stage::Fetching && !s.stopping).then_some((s.got, s.size)));",
            "setup::MODELS_EVENT, m);\n            taskbar::fill(&app, taskbar::What::Models, m.fetching());",
            "voice_fetch::STATUS_EVENT, s);\n            taskbar::fill(&tell, taskbar::What::Voice, s.fetching.as_ref().map(voice_fetch::Progress::at));",
            "hearing::STATUS_EVENT, s);\n            taskbar::fill(&app, taskbar::What::Hearing, s.fetching.as_ref().map(voice_fetch::Progress::at));",
            "google_parts::STATUS_EVENT, s);\n        taskbar::fill(&app, taskbar::What::Google, s.fetching.as_ref().map(voice_fetch::Progress::at));",
            "converter::STATUS_EVENT, s);\n        taskbar::fill(&app, taskbar::What::Converter, s.fetching.as_ref().map(voice_fetch::Progress::at));",
            "web_server::STATUS_EVENT, s);\n        taskbar::fill(&app, taskbar::What::WebServer, s.fetching.as_ref().map(voice_fetch::Progress::at));",
        ] {
            assert!(code.contains(its), "{its}");
        }
    }
}
