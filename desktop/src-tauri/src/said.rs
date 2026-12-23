//! What he said (plan 22, R3): this session's last exchanges, kept by the
//! shell for the window that reads them, declared hidden in
//! tauri.conf.json (`said`, page `said.html`).
//!
//! - **In memory only:** his page reports each turn as it ends, each note
//!   in his voice and each reminder as it comes (`avatar_said`); the shell
//!   keeps the last [`KEEP`], numbered and timed. Nothing of them is written
//!   down or logged. His page can be made again; this list outlives it, and
//!   goes with the app.
//! - **Told to its window only:** each entry kept is sent to the window
//!   (`emit_to`), never to every window, and the window asks for the list as
//!   it loads.
//! - **Links:** the window opens one in the owner's browser through the
//!   shell (`said_open`), and only an http or https address with a host, no
//!   name or password in it, that an entry kept holds ([`link`]): the window
//!   shows no other.
//! - **The keyboard:** the person asked for it (his menu, the tray, the
//!   prompt's *Earlier ›*), so the window takes the keyboard as it opens
//!   (`try_foreground`, never tauri's focus call), having saved who had it
//!   (`keyboard::return_target`), or, asked from the prompt, who the prompt
//!   took it from.
//!   Closing, it gives the keyboard back only while it still has it
//!   (`keyboard::hand_back`); someone gone elsewhere keeps it. His own
//!   window never takes it. Opened and closed on the main thread, posted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, WebviewWindow, WindowEvent};

use crate::keyboard::{self, Keyboard};

/// The window, as tauri.conf.json declares it.
pub const LABEL: &str = "said";
/// Each entry kept, sent to the window alone.
pub const KEPT_EVENT: &str = "said:kept";
/// How many entries are kept: the oldest goes as one more comes.
pub const KEEP: usize = 20;

/// The most of each part kept, in characters: a longer one is cut, marked.
const REPLY_MAX: usize = 20_000;
const ASKED_MAX: usize = 4_000;
const APOLOGY_MAX: usize = 2_000;
const NOTICE_MAX: usize = 300;
/// The most tool notices kept for one turn: the first ones.
const NOTICES_MAX: usize = 8;
/// More pictures than this are counted as this many.
const PICTURES_MAX: u32 = 99;

/// What an entry is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// A turn of the brain's: what was asked, and his answer or apology.
    Turn,
    /// A note in his voice, the shell's or the page's (a refused box).
    Note,
    /// A reminder, as it came.
    Reminder,
}

/// His page's word on one entry, read strictly.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub kind: Kind,
    /// What was asked: typed, or what the brain heard.
    #[serde(default)]
    pub asked: Option<String>,
    /// His answer, as the brain wrote it (Markdown and all).
    #[serde(default)]
    pub reply: String,
    #[serde(default)]
    pub apology: Option<String>,
    /// What his tools said they were doing, in order.
    #[serde(default)]
    pub notices: Vec<String>,
    /// Cut off before it ended: by a new question, Never mind, or a link
    /// lost.
    #[serde(default)]
    pub cut: bool,
    /// The pictures he made for it, which the window can't show yet.
    #[serde(default)]
    pub pictures: u32,
}

/// An entry kept: the report, cleaned, with its number and time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Kept {
    /// Counts up from 1 for the app's life; never used twice.
    pub n: u64,
    /// When the shell kept it, in milliseconds since 1970 (UTC).
    pub at: u64,
    pub kind: Kind,
    pub asked: Option<String>,
    pub reply: String,
    pub apology: Option<String>,
    pub notices: Vec<String>,
    pub cut: bool,
    pub pictures: u32,
}

/// `text` with no control characters but line breaks and tabs, its ends
/// trimmed, and cut to `max` characters, marked with an ellipsis.
pub(crate) fn clean(text: &str, max: usize) -> String {
    let kept: String = text
        .replace("\r\n", "\n")
        .chars()
        .filter(|c| !c.is_control() || matches!(c, '\n' | '\t'))
        .collect();
    let kept = kept.trim();
    if kept.chars().count() <= max {
        return kept.to_owned();
    }
    let mut cut: String = kept.chars().take(max.saturating_sub(1)).collect();
    cut.truncate(cut.trim_end().len());
    cut.push('…');
    cut
}

/// `text` cleaned, or none when nothing is left.
fn cleaned(text: Option<&str>, max: usize) -> Option<String> {
    text.map(|t| clean(t, max)).filter(|t| !t.is_empty())
}

/// The report cleaned: its words fit to keep, the notices the first ones
/// once each. Refused when it has nothing to read: a turn with no question,
/// answer or apology, a note with no words, a reminder with no text.
fn checked(r: &Report) -> Result<Report, String> {
    let mut notices: Vec<String> = Vec::new();
    for notice in r.notices.iter().filter_map(|n| cleaned(Some(n), NOTICE_MAX)) {
        if notices.len() < NOTICES_MAX && !notices.contains(&notice) {
            notices.push(notice);
        }
    }
    let out = Report {
        kind: r.kind,
        asked: cleaned(r.asked.as_deref(), ASKED_MAX),
        reply: clean(&r.reply, REPLY_MAX),
        apology: cleaned(r.apology.as_deref(), APOLOGY_MAX),
        notices,
        cut: r.cut,
        pictures: r.pictures.min(PICTURES_MAX),
    };
    let words = !out.reply.is_empty() || out.apology.is_some();
    let readable = match out.kind {
        Kind::Turn => words || out.asked.is_some(),
        Kind::Note => words,
        Kind::Reminder => !out.reply.is_empty(),
    };
    if readable {
        Ok(out)
    } else {
        Err("there was nothing in it to keep".into())
    }
}

/// The entries kept, oldest first, and the next one's number.
struct Said {
    next: u64,
    kept: VecDeque<Kept>,
}

impl Said {
    const fn new() -> Self {
        Self { next: 1, kept: VecDeque::new() }
    }

    /// Keep `r`, at `at`: what was kept, or why not.
    fn keep(&mut self, r: &Report, at: u64) -> Result<Kept, String> {
        let r = checked(r)?;
        let kept = Kept {
            n: self.next,
            at,
            kind: r.kind,
            asked: r.asked,
            reply: r.reply,
            apology: r.apology,
            notices: r.notices,
            cut: r.cut,
            pictures: r.pictures,
        };
        self.next += 1;
        self.kept.push_back(kept.clone());
        while self.kept.len() > KEEP {
            self.kept.pop_front();
        }
        Ok(kept)
    }
}

static SAID: Mutex<Said> = Mutex::new(Said::new());
/// Who had the keyboard as the window opened.
static BACK_TO: AtomicIsize = AtomicIsize::new(0);

/// Now, in milliseconds since 1970.
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Keep his page's report: what was kept, or why not.
pub fn keep(r: &Report) -> Result<Kept, String> {
    SAID.lock().unwrap_or_else(PoisonError::into_inner).keep(r, now_ms())
}

/// The longest address a link may have.
const LINK_MAX: usize = 2048;

/// `url`, read, if What he said may open it: an http or https address with
/// a host and no name or password in it, held by an entry in `kept` (the
/// window shows no other link). Why not, otherwise.
fn link_in<'a>(url: &str, mut kept: impl Iterator<Item = &'a Kept>) -> Result<tauri::Url, String> {
    // A backslash is a "/" to a browser, so the host it shows isn't the
    // one opened ("evil.example\@weather.gov").
    if url.is_empty() || url.len() > LINK_MAX || url.contains('\\') {
        return Err("that is no link of his".into());
    }
    let read = tauri::Url::parse(url).map_err(|_| "that is no link of his".to_owned())?;
    // An http or https address is read only with a host.
    if !matches!(read.scheme(), "http" | "https") {
        return Err("only a web page's link opens".into());
    }
    if !read.username().is_empty() || read.password().is_some() {
        return Err("a link with a name or password in it doesn't open".into());
    }
    let holds = |k: &Kept| {
        k.reply.contains(url)
            || k.asked.as_deref().is_some_and(|a| a.contains(url))
            || k.apology.as_deref().is_some_and(|a| a.contains(url))
            || k.notices.iter().any(|n| n.contains(url))
    };
    if kept.any(holds) {
        Ok(read)
    } else {
        Err("he said no such link".into())
    }
}

/// `url`, read, if What he said may open it ([`link_in`], over what is kept
/// now).
pub fn link(url: &str) -> Result<tauri::Url, String> {
    link_in(url, SAID.lock().unwrap_or_else(PoisonError::into_inner).kept.iter())
}

/// Every entry kept, oldest first.
pub fn all() -> Vec<Kept> {
    SAID.lock().unwrap_or_else(PoisonError::into_inner).kept.iter().cloned().collect()
}

/// Send `kept` to the window, and to no other.
pub fn tell(app: &AppHandle, kept: &Kept) {
    if let Err(e) = app.emit_to(LABEL, KEPT_EVENT, kept) {
        tracing::debug!(error = %e, "couldn't tell What he said of an entry");
    }
}

/// The window, as the rules about the keyboard see it. A trait so they
/// are tested without a window.
pub(crate) trait SaidDesk {
    /// The window, or 0.
    fn said(&self) -> isize;
    fn show(&self);
    fn hide(&self);
}

/// Open the window and give it the keyboard, keeping who had it: from his
/// menu or the tray (`from` 0), whoever is in front; from the prompt's
/// *Earlier ›*, `from`, who the prompt took the keyboard from, not the
/// prompt, which closes. Open and in front already, nothing changes; asked
/// from a prompt opened over it (`from` is the window), who it saved
/// stays.
pub(crate) fn open_with(k: &impl Keyboard, d: &impl SaidDesk, back_to: &AtomicIsize, from: isize) {
    let ours = d.said();
    if ours == 0 {
        tracing::warn!("there is no What he said window");
        return;
    }
    let fg = k.foreground();
    if fg != ours && from != ours {
        let who = if from == 0 { keyboard::return_target(fg, ours, k) } else { from };
        back_to.store(who, Ordering::SeqCst);
    }
    d.show();
    if !k.try_foreground(ours) {
        tracing::info!("What he said opened without the keyboard: Windows kept it where it was");
    }
}

/// Close the window: the keyboard handed back first, only while the window
/// still has it.
pub(crate) fn close_with(k: &impl Keyboard, d: &impl SaidDesk, back_to: &AtomicIsize) {
    let ours = d.said();
    let had = ours != 0 && k.foreground() == ours;
    let saved = back_to.swap(0, Ordering::SeqCst);
    if had {
        k.try_foreground(keyboard::hand_back(saved, ours, k));
    }
    d.hide();
}

/// The window is in front, so a screen reader reads what comes to it.
pub fn in_front(app: &AppHandle) -> bool {
    let ours = Live { app }.said();
    ours != 0 && crate::windows_ext::foreground_window() == ours
}

/// Open the window: his menu's and the tray's *What he said…*.
pub fn open(app: &AppHandle) {
    on_main(app, |app| open_now(app, 0));
}

/// Open the window now, the keyboard to go back to `from` (as
/// [`open_with`] takes it): the prompt's *Earlier ›*. Main thread.
pub fn open_now(app: &AppHandle, from: isize) {
    open_with(&keyboard::Desk::of(app), &Live { app }, &BACK_TO, from);
}

/// Close the window: its Close and Esc, and Alt+F4.
pub fn close(app: &AppHandle) {
    on_main(app, |app| close_with(&keyboard::Desk::of(app), &Live { app }, &BACK_TO));
}

/// `f` on the main thread, posted: never inline, as a window procedure may
/// be what asks.
fn on_main(app: &AppHandle, f: fn(&AppHandle)) {
    let app = app.clone();
    tauri::async_runtime::spawn(async move {
        let h = app.clone();
        let _ = app.run_on_main_thread(move || {
            crate::logs::guard("what he said", || f(&h));
        });
    });
}

/// The window's events (the caller checks the label). Main thread.
pub fn on_window_event(app: &AppHandle, event: &WindowEvent) {
    // Alt+F4 closes it as its own Close does. A declared window is hidden,
    // never destroyed: it opens again with the list.
    if let WindowEvent::CloseRequested { api, .. } = event {
        api.prevent_close();
        close(app);
    }
}

fn window(app: &AppHandle) -> Option<WebviewWindow> {
    app.get_webview_window(LABEL)
}

/// The window, for real.
struct Live<'a> {
    app: &'a AppHandle,
}

impl SaidDesk for Live<'_> {
    fn said(&self) -> isize {
        window(self.app).and_then(|w| w.hwnd().ok()).map_or(0, |h| h.0 as isize)
    }

    fn show(&self) {
        if let Some(w) = window(self.app) {
            let _ = w.show();
            let _ = w.unminimize();
        }
    }

    fn hide(&self) {
        if let Some(w) = window(self.app) {
            let _ = w.hide();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::cell::RefCell;

    /// Its size in CSS pixels, as tauri.conf.json declares it: the window
    /// is never resized from here.
    const SIZE: (f64, f64) = (420.0, 560.0);

    const SAID_WINDOW: isize = 7;
    const SETTINGS: isize = 30;
    const GAME: isize = 42;
    /// The app beneath, which `next_app_window` answers.
    const BENEATH: isize = 77;
    /// His own window: ours, and never handed the keyboard.
    const HIM: isize = 3;
    /// The prompt: ours, and closing as What he said opens from it.
    const PROMPT: isize = 5;

    fn turn(reply: &str) -> Report {
        Report { kind: Kind::Turn, asked: Some("what's on today?".into()), reply: reply.into(), apology: None, notices: vec![], cut: false, pictures: 0 }
    }

    #[test]
    fn his_pages_word_is_read_strictly() {
        let r: Report = serde_json::from_value(json!({
            "kind": "turn", "asked": "hi", "reply": "**Hello**, sir.", "apology": null,
            "notices": ["Looking at your calendar"], "cut": false, "pictures": 1
        }))
        .unwrap();
        assert_eq!(r.kind, Kind::Turn);
        assert_eq!(r.notices, ["Looking at your calendar"]);
        // A bare reminder: the rest has its defaults.
        let r: Report = serde_json::from_value(json!({"kind": "reminder", "reply": "Stretch."})).unwrap();
        assert_eq!((r.asked, r.cut, r.pictures), (None, false, 0));
        for bad in [
            json!({"kind": "turn", "reply": "x", "extra": 1}),
            json!({"kind": "tour", "reply": "x"}),
            json!({"reply": "x"}),
            json!({"kind": "turn", "reply": 5}),
            json!({"kind": "turn", "pictures": -1}),
        ] {
            assert!(serde_json::from_value::<Report>(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn what_is_kept_is_clean_and_fits() {
        let mut r = turn("Line one\r\nline two\tand a tab\u{7}\u{1b}[31m  ");
        r.asked = Some("  \u{0}  ".into());
        r.apology = Some(String::new());
        r.notices = vec!["a".into(), "  ".into(), "a".into(), "b".into()];
        let c = checked(&r).unwrap();
        assert_eq!(c.reply, "Line one\nline two\tand a tab[31m");
        assert_eq!((c.asked, c.apology), (None, None), "blank parts are none");
        assert_eq!(c.notices, ["a", "b"], "once each, blanks gone");
        // Cut to the most kept, marked, never mid-way through a character.
        let long = "é".repeat(REPLY_MAX + 5);
        let c = checked(&turn(&long)).unwrap();
        assert_eq!(c.reply.chars().count(), REPLY_MAX);
        assert!(c.reply.ends_with("é…"));
        assert_eq!(clean("ab cd", 4), "ab…", "no space before the mark");
        r.notices = (0..20).map(|i| format!("notice {i}")).collect();
        r.pictures = 1000;
        let c = checked(&r).unwrap();
        assert_eq!(c.notices.len(), NOTICES_MAX);
        assert_eq!(c.notices[0], "notice 0", "the first ones");
        assert_eq!(c.pictures, PICTURES_MAX);
    }

    #[test]
    fn an_entry_with_nothing_to_read_is_refused() {
        let bare = |kind: Kind| Report { kind, asked: None, reply: " ".into(), apology: None, notices: vec!["only a notice".into()], cut: true, pictures: 2 };
        for kind in [Kind::Turn, Kind::Note, Kind::Reminder] {
            assert!(checked(&bare(kind)).is_err(), "{kind:?}");
        }
        // A question cut off before any answer is still a turn to read.
        assert!(checked(&Report { asked: Some("hi".into()), ..bare(Kind::Turn) }).is_ok());
        assert!(checked(&Report { asked: Some("hi".into()), ..bare(Kind::Note) }).is_err());
        assert!(checked(&Report { apology: Some("I can't, sir.".into()), ..bare(Kind::Note) }).is_ok());
        assert!(checked(&Report { apology: Some("late".into()), ..bare(Kind::Reminder) }).is_err());
        assert!(checked(&Report { reply: "Stretch.".into(), ..bare(Kind::Reminder) }).is_ok());
    }

    #[test]
    fn the_last_twenty_are_kept_numbered_and_timed() {
        let mut s = Said::new();
        assert!(s.keep(&turn(""), 5).is_ok(), "a question alone");
        assert!(s.keep(&Report { asked: None, ..turn("") }, 6).is_err());
        for i in 0..30 {
            let kept = s.keep(&turn(&format!("reply {i}")), 1000 + i).unwrap();
            assert_eq!((kept.n, kept.at), (i + 2, 1000 + i), "a refused one takes no number");
        }
        assert_eq!(s.kept.len(), KEEP);
        assert_eq!(s.kept.front().unwrap().reply, "reply 10", "the oldest go");
        assert_eq!(s.kept.back().unwrap().n, 31);
        let numbers: Vec<u64> = s.kept.iter().map(|k| k.n).collect();
        assert!(numbers.windows(2).all(|w| w[1] == w[0] + 1));
        // As the window reads it: the names its page knows.
        let v = serde_json::to_value(s.kept.back().unwrap()).unwrap();
        let mut keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["apology", "asked", "at", "cut", "kind", "n", "notices", "pictures", "reply"]);
        assert_eq!(v["kind"], "turn");
        assert!(now_ms() > 1_700_000_000_000);
    }

    /// A link opens only as an http or https address with a host, no name
    /// or password in it, that an entry kept holds: in his reply, what was
    /// asked, his apology or a notice.
    #[test]
    fn only_his_web_links_open() {
        let mut s = Said::new();
        let words = "See [the forecast](https://example.com/rain?d=1#now), http://localhost:8001/x, https://evil.example\\@weather.gov/, \
                     https://user:pw@evil.example/, javascript:alert(1), file:///C:/x, mailto:a@b.example, ftp://f.example/";
        s.keep(&turn(words), 1).unwrap();
        s.keep(&Report { asked: Some("open https://asked.example/a".into()), apology: Some("see https://sorry.example".into()), notices: vec!["Reading https://notice.example/n".into()], ..turn("ok") }, 2)
            .unwrap();
        let open = |url: &str| link_in(url, s.kept.iter());
        for good in [
            "https://example.com/rain?d=1#now",
            "https://example.com/rain",
            "http://localhost:8001/x",
            "https://asked.example/a",
            "https://sorry.example",
            "https://notice.example/n",
        ] {
            let read = open(good).unwrap_or_else(|e| panic!("{good}: {e}"));
            assert!(matches!(read.scheme(), "http" | "https") && read.host_str().is_some(), "{good}");
        }
        assert_eq!(open("https://sorry.example").unwrap().as_str(), "https://sorry.example/", "opened as read");
        for (bad, why) in [
            ("https://user:pw@evil.example/", "name or password"),
            ("javascript:alert(1)", "web page"),
            ("file:///C:/x", "web page"),
            ("mailto:a@b.example", "web page"),
            ("ftp://f.example/", "web page"),
            ("https://elsewhere.example/", "no such link"),
            ("", "no link"),
            ("not a link", "no link"),
            ("https://evil.example\\@weather.gov/", "no link"),
        ] {
            let e = open(bad).expect_err(bad);
            assert!(e.contains(why), "{bad}: {e}");
        }
        let long = format!("https://example.com/{}", "a".repeat(LINK_MAX));
        s.keep(&turn(&long), 3).unwrap();
        assert!(link_in(&long, s.kept.iter()).unwrap_err().contains("no link"), "too long");
        assert!(link_in("https://example.com/rain", std::iter::empty()).is_err(), "nothing kept, nothing opens");
    }

    /// Both sides read the same words: his page's report and the entry the
    /// window gets, as the wire fixture has them.
    #[test]
    fn the_wire_is_the_fixtures() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let r: Report = serde_json::from_value(fixture["saidReportSample"].clone()).expect("the page's report reads");
        let mut s = Said::new();
        s.next = 7;
        let kept = s.keep(&r, 1_766_361_600_000).unwrap();
        assert_eq!(serde_json::to_value(&kept).unwrap(), fixture["saidSample"]);
        let kinds: Vec<Value> = [Kind::Turn, Kind::Note, Kind::Reminder].iter().map(|k| serde_json::to_value(k).unwrap()).collect();
        assert_eq!(Value::Array(kinds), fixture["saidKinds"]);
        assert_eq!(fixture["events"]["saidKept"], KEPT_EVENT);
    }

    /// The desktop as the window's rules see it, every call written down.
    struct Desk {
        fg: RefCell<isize>,
        said: isize,
        refuses: bool,
        log: RefCell<Vec<String>>,
    }

    fn desk(fg: isize) -> Desk {
        Desk { fg: RefCell::new(fg), said: SAID_WINDOW, refuses: false, log: RefCell::new(Vec::new()) }
    }

    impl Desk {
        fn note(&self, s: impl Into<String>) {
            self.log.borrow_mut().push(s.into());
        }
        fn log(&self) -> Vec<String> {
            self.log.borrow().clone()
        }
    }

    impl Keyboard for Desk {
        fn foreground(&self) -> isize {
            *self.fg.borrow()
        }
        fn try_foreground(&self, hwnd: isize) -> bool {
            self.note(format!("keyboard to {hwnd}"));
            if self.refuses || hwnd == 0 {
                return false;
            }
            *self.fg.borrow_mut() = hwnd;
            true
        }
        fn can_take_foreground(&self, hwnd: isize) -> bool {
            [SAID_WINDOW, SETTINGS, GAME, BENEATH].contains(&hwnd)
        }
        fn owned_by_us(&self, hwnd: isize) -> bool {
            [SAID_WINDOW, SETTINGS, HIM, PROMPT].contains(&hwnd)
        }
        fn settings_window(&self) -> isize {
            SETTINGS
        }
        fn said_window(&self) -> isize {
            0
        }
        fn next_app_window(&self, _skip: isize, _also: isize) -> isize {
            BENEATH
        }
    }

    impl SaidDesk for Desk {
        fn said(&self) -> isize {
            self.said
        }
        fn show(&self) {
            self.note("show");
        }
        fn hide(&self) {
            self.note("hide");
        }
    }

    #[test]
    fn it_takes_the_keyboard_as_it_opens_and_gives_it_back_as_it_closes() {
        let back = AtomicIsize::new(0);
        let d = desk(GAME);
        open_with(&d, &d, &back, 0);
        assert_eq!(d.log(), ["show", "keyboard to 7"], "shown first, then given it");
        assert_eq!(back.load(Ordering::SeqCst), GAME);
        // Opened again while in front: who had it before stays saved.
        open_with(&d, &d, &back, 0);
        assert_eq!(back.load(Ordering::SeqCst), GAME);
        d.log.borrow_mut().clear();
        close_with(&d, &d, &back);
        assert_eq!(d.log(), ["keyboard to 42", "hide"], "handed back before it hides");
        assert_eq!(back.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn closing_without_the_keyboard_leaves_it_where_it_went() {
        let back = AtomicIsize::new(0);
        let d = desk(GAME);
        open_with(&d, &d, &back, 0);
        *d.fg.borrow_mut() = SETTINGS;
        d.log.borrow_mut().clear();
        close_with(&d, &d, &back);
        assert_eq!(d.log(), ["hide"]);
        assert_eq!(*d.fg.borrow(), SETTINGS);
    }

    #[test]
    fn his_window_is_never_handed_the_keyboard() {
        // Opened from his menu, his own window in front: the app beneath
        // gets it back, never him.
        let back = AtomicIsize::new(0);
        let d = desk(HIM);
        open_with(&d, &d, &back, 0);
        assert_eq!(back.load(Ordering::SeqCst), BENEATH);
        close_with(&d, &d, &back);
        assert_eq!(*d.fg.borrow(), BENEATH);
        // From Settings, back to Settings.
        let d = desk(SETTINGS);
        open_with(&d, &d, &back, 0);
        close_with(&d, &d, &back);
        assert_eq!(*d.fg.borrow(), SETTINGS);
        // Windows refusing, or no window: nothing breaks.
        let d = Desk { refuses: true, ..desk(GAME) };
        open_with(&d, &d, &back, 0);
        assert_eq!(d.log(), ["show", "keyboard to 7"]);
        let d = Desk { said: 0, ..desk(GAME) };
        open_with(&d, &d, &back, 0);
        assert!(d.log().is_empty());
    }

    /// From the prompt's Earlier ›, the prompt in front: the keyboard goes
    /// back to who the prompt took it from, never the prompt, which closes.
    #[test]
    fn from_the_prompt_it_keeps_who_the_prompt_took_the_keyboard_from() {
        let back = AtomicIsize::new(0);
        let d = desk(PROMPT);
        open_with(&d, &d, &back, GAME);
        assert_eq!(d.log(), ["show", "keyboard to 7"]);
        assert_eq!(back.load(Ordering::SeqCst), GAME);
        close_with(&d, &d, &back);
        assert_eq!(*d.fg.borrow(), GAME);
        // The prompt opened over it: who it saved as it opened stays.
        let d = desk(GAME);
        open_with(&d, &d, &back, 0);
        *d.fg.borrow_mut() = PROMPT;
        open_with(&d, &d, &back, SAID_WINDOW);
        assert_eq!(back.load(Ordering::SeqCst), GAME);
        assert_eq!(*d.fg.borrow(), SAID_WINDOW);
        // In front already, nothing it is given changes who it saved.
        open_with(&d, &d, &back, SETTINGS);
        assert_eq!(back.load(Ordering::SeqCst), GAME);
    }

    /// His menu's and the tray's open save whoever is in front (`from` 0);
    /// only the prompt's Earlier › names someone.
    #[test]
    fn the_menus_open_saves_whoever_is_in_front() {
        let src = include_str!("said.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(code.contains("pub fn open(app: &AppHandle) {\n    on_main(app, |app| open_now(app, 0));\n}"));
        assert_eq!(code.matches("open_now(").count(), 2, "the menu's, and its own definition");
    }

    /// The window tauri.conf.json declares, and what it may do.
    #[test]
    fn the_declared_window_is_what_he_said() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let w = conf["app"]["windows"].as_array().unwrap().iter().find(|w| w["label"] == LABEL).expect("a said window");
        assert_eq!(w["url"], "said.html");
        assert_eq!((w["width"].as_f64().unwrap(), w["height"].as_f64().unwrap()), SIZE);
        for (key, want) in [("visible", false), ("focus", false), ("decorations", false), ("alwaysOnTop", false), ("skipTaskbar", false), ("resizable", true), ("center", true)] {
            assert_eq!(w[key], want, "{key}");
        }
        let cap: Value = serde_json::from_str(include_str!("../capabilities/said.json")).unwrap();
        assert_eq!(cap["windows"], json!([LABEL]));
        assert_eq!(cap["permissions"], json!(["core:event:allow-listen", "core:event:allow-unlisten", "core:window:allow-start-dragging"]));
    }

    /// His words stay in memory: nothing here writes a file, and no log
    /// line carries them.
    #[test]
    fn his_words_are_never_written_down() {
        let src = include_str!("said.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        for never in ["std::fs", "fs::", "File::", "OpenOptions", "emit(", "emit_all", "emit_to(crate::", "tracing::info!(reply", "?kept", "%kept"] {
            assert!(!code.contains(never), "said.rs uses {never}");
        }
        assert_eq!(code.matches("emit_to(LABEL, KEPT_EVENT, kept)").count(), 1);
        for line in code.lines().filter(|l| l.contains("tracing::")) {
            assert!(!["reply", "asked", "apology", "notices"].iter().any(|w| line.contains(w)), "{line}");
        }
    }
}
