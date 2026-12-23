//! Text size (plan 22, R34): Settings › Appearance › *Text size* makes his
//! words larger in every window, on top of Windows' own Text size (under
//! Accessibility there), which WebView2 gives every page itself.
//!
//! - **The flat windows** (Settings, the prompt, the tour's panel, What he
//!   said) are zoomed, as a browser zooms a page: their boxes grow with
//!   their words, and a page with less room lays itself out for that. A
//!   zoom is one window's own, and lasts through a reload.
//! - **His window and the study** aren't zoomed: they draw him, and the
//!   scene, to the window's own size. His bubble's text and the study's
//!   cards take the size from the theme they are sent (BubbleView.ts,
//!   widgets/layout.ts).
//! - **The prompt and the tour's panel** can't be resized by hand, so they
//!   are as many times larger as the text in them ([`Text::both`]): what
//!   fits at 100% fits at any size. Settings and What he said open larger
//!   too, as far as the screen has room.

use tauri::{AppHandle, Manager, PhysicalSize};
use windows::UI::ViewManagement::UISettings;

use crate::windows_ext::{self, Bounds};
use crate::{prompt, said, settings, tour_panel, CONTROL_LABEL};

/// The setting's path.
pub const PATH: &str = "theme.textSize";
/// The windows that are zoomed.
const ZOOMED: [&str; 4] = [CONTROL_LABEL, prompt::LABEL, tour_panel::LABEL, said::LABEL];
/// Those that open larger, and can be resized by hand after.
const OPENED_LARGER: [&str; 2] = [CONTROL_LABEL, said::LABEL];
/// The largest Windows' own Text size goes, 225%.
const WINDOWS_MAX: f64 = 2.25;

/// How many times larger text is than at first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Text {
    /// Windows' own Text size, 1 to 2.25: in a page's devicePixelRatio.
    pub windows: f64,
    /// Settings › Appearance › Text size.
    pub ours: f64,
}

impl Text {
    pub fn now() -> Self {
        Self { windows: windows_now(), ours: ours_of(&settings::get().theme.text_size) }
    }

    /// The two together: how large the zoomed windows' text is.
    pub fn both(self) -> f64 {
        self.windows * self.ours
    }
}

/// `theme.textSize` as a factor: a percentage, "115" being 1.15; anything
/// else 1.
fn ours_of(size: &str) -> f64 {
    if settings::TEXT_SIZES.contains(&size) {
        size.parse::<f64>().map_or(1.0, |v| v / 100.0)
    } else {
        1.0
    }
}

/// Windows' own Text size now; 1 when it won't say.
fn windows_now() -> f64 {
    let said = UISettings::new().and_then(|s| s.TextScaleFactor());
    sane(said.unwrap_or(1.0))
}

fn sane(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(1.0, WINDOWS_MAX)
    } else {
        1.0
    }
}

/// The size a window made `size` opens at, `by` times larger, no larger
/// than the work area `work` and never smaller than it was made. Pure.
fn opened(size: (u32, u32), by: f64, work: Bounds) -> (u32, u32) {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let one = |v: u32, room: i32| ((f64::from(v) * by).round() as u32).min(u32::try_from(room).unwrap_or(0)).max(v);
    (one(size.0, work.width()), one(size.1, work.height()))
}

/// Zoom the flat windows to `ours`.
fn zoom(app: &AppHandle, ours: f64) {
    for label in ZOOMED {
        let Some(w) = app.get_webview_window(label) else {
            continue;
        };
        if let Err(e) = w.set_zoom(ours) {
            tracing::warn!(window = label, error = %e, "couldn't set the size of its text");
        }
    }
}

/// As the app starts, before any of them is shown.
pub fn at_start(app: &AppHandle) {
    let text = Text::now();
    if text.both() <= 1.0 {
        return;
    }
    tracing::info!(windows = text.windows, ours = text.ours, "larger text");
    if text.ours > 1.0 {
        zoom(app, text.ours);
    }
    let Some((work, _)) = windows_ext::primary_work_area() else {
        return;
    };
    for label in OPENED_LARGER {
        let Some(w) = app.get_webview_window(label) else {
            continue;
        };
        let Ok(size) = w.inner_size() else {
            continue;
        };
        let (width, height) = opened((size.width, size.height), text.both(), work);
        let _ = w.set_size(PhysicalSize::new(width, height));
        let _ = w.center();
    }
}

/// The setting has changed: the windows are zoomed to it, and the tour's
/// panel, if it is up, sized for it. The prompt is sized as it opens.
pub fn changed(app: &AppHandle) {
    zoom(app, Text::now().ours);
    tour_panel::fit(app);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_settings_sizes_are_what_they_say() {
        assert_eq!(settings::TEXT_SIZES.map(ours_of), [1.0, 1.15, 1.3]);
        for odd in ["", "225", "nan", "1e9", "-115", " 115"] {
            assert_eq!(ours_of(odd), 1.0, "{odd}");
        }
        assert_eq!(Text { windows: 2.0, ours: 1.15 }.both(), 2.3);
    }

    #[test]
    fn windows_own_is_kept_to_what_it_can_be() {
        for (said, is) in [(1.0, 1.0), (1.5, 1.5), (2.25, 2.25), (9.0, 2.25), (0.0, 1.0), (-1.0, 1.0), (f64::NAN, 1.0), (f64::INFINITY, 1.0)] {
            assert_eq!(sane(said), is, "{said}");
        }
        // Read for real, whatever this PC's is.
        let now = windows_now();
        assert!((1.0..=WINDOWS_MAX).contains(&now), "{now}");
        assert!(UISettings::new().and_then(|s| s.TextScaleFactor()).is_ok(), "Windows says what it is");
    }

    #[test]
    fn a_window_opens_larger_as_far_as_the_screen_has_room() {
        let work = |w: i32, h: i32| Bounds { left: 100, top: -50, right: w + 100, bottom: h - 50 };
        assert_eq!(opened((1000, 640), 1.0, work(1920, 1040)), (1000, 640));
        assert_eq!(opened((1000, 640), 1.3, work(1920, 1040)), (1300, 832));
        assert_eq!(opened((1000, 640), 2.25, work(1920, 1040)), (1920, 1040));
        assert_eq!(opened((1000, 640), 2.25, work(1366, 1500)), (1366, 1440));
        assert_eq!(opened((1000, 640), 1.3, work(800, 0)), (1000, 640), "never smaller than it was made");
    }

    /// As the app starts, before any window is shown, and as the setting
    /// changes: the code, without a window, can only be read.
    #[test]
    fn it_is_set_at_the_start_and_as_it_changes() {
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        assert!(lib.contains("    if path == text_size::PATH {\n        text_size::changed(app);\n    }\n"));
        let start = lib.find("            text_size::at_start(&handle);\n").expect("at the start");
        assert!(start < lib.find("                show_control_when_clear(handle.clone());").unwrap());
        let src = include_str!("text_size.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |name: &str| {
            let at = code.find(name).unwrap_or_else(|| panic!("{name}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        assert!(body("fn zoom(").contains("w.set_zoom(ours)"));
        let changed = body("pub fn changed(");
        assert!(changed.contains("zoom(app, Text::now().ours);") && changed.contains("tour_panel::fit(app);"), "{changed}");
        let at_start = body("pub fn at_start(");
        assert!(at_start.contains("zoom(app, text.ours);"), "{at_start}");
        assert!(at_start.contains("opened((size.width, size.height), text.both(), work)"), "{at_start}");
        // The path is one the settings have.
        let theme = serde_json::to_value(settings::Theme::default()).unwrap();
        assert!(theme.get(PATH.strip_prefix("theme.").unwrap()).is_some());
    }

    /// His window and the study draw to their own size, so are never zoomed.
    #[test]
    fn only_the_flat_windows_are_zoomed() {
        assert_eq!(ZOOMED, ["control", "prompt", "tour", "said"]);
        assert!(OPENED_LARGER.iter().all(|l| ZOOMED.contains(l)));
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let declared: Vec<&str> = conf["app"]["windows"].as_array().unwrap().iter().map(|w| w["label"].as_str().unwrap()).collect();
        assert_eq!(ZOOMED.to_vec(), declared, "every window tauri.conf.json declares, and none made later");
    }
}
