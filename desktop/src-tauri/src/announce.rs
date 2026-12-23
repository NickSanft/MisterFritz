//! His words for a screen reader (plan 22, R34): what his bubble says, told
//! once as a turn ends and never as it comes in, to Narrator, NVDA and the
//! like. His own window never takes the keyboard, so nothing on it is ever
//! read to anyone by itself.
//!
//! - **A live region of Windows' own:** his window is given the words as its
//!   accessible name and marked a polite live region (`IAccPropServices`),
//!   and says it has changed (`EVENT_OBJECT_LIVEREGIONCHANGED`), as
//!   Microsoft shows for a Win32 window. NVDA takes that from a window that
//!   stays on top whoever is in front. It doesn't take a live region of the
//!   page's, nor a UI Automation notification, from an app that isn't.
//! - **On the main thread,** which his window is of: Windows has another
//!   program fetch the words from the thread that gave them, so one that has
//!   ended leaves only the window's title to read.
//! - **Gone again soon** ([`STAYS`]): the words are not left as his window's
//!   name for someone to come upon later, out of date.
//! - **Told whether or not a screen reader runs:** Narrator doesn't set
//!   Windows' flag for one. Nobody listening, nothing comes of it.
//! - Nothing of the words is written down or logged.
//!
//! What is told, and when it isn't (he said it aloud, Never mind), is his
//! page's to say (announce.ts); *What he said* in front reads what comes to
//! it by itself (`said::in_front`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use tauri::AppHandle;
use windows::core::{GUID, HSTRING, PCWSTR};
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::Accessibility::{
    CAccPropServices, IAccPropServices, LiveSetting_Property_GUID, NotifyWinEvent, Polite, PROPID_ACC_NAME,
};
use windows::Win32::UI::WindowsAndMessaging::{CHILDID_SELF, EVENT_OBJECT_LIVEREGIONCHANGED, OBJID_CLIENT};

use crate::windows_ext::hwnd;

/// The most told at once, in characters: his page tells no more
/// (announce.ts, `TOLD_MAX`, and the words that say where the rest is).
const WORDS_MAX: usize = 2_200;
/// How long the words stay his window's name, for a screen reader to fetch.
const STAYS: Duration = Duration::from_secs(10);
/// The least time between two, so the first is fetched before the next takes
/// its place.
const APART: Duration = Duration::from_millis(500);

/// When the last one was told. Held while one waits its turn.
static LAST: Mutex<Option<Instant>> = Mutex::new(None);
/// The last one's number.
static TOLD: AtomicU64 = AtomicU64::new(0);

/// What his window is given, and has taken away.
const PROPS: [GUID; 2] = [PROPID_ACC_NAME, LiveSetting_Property_GUID];
/// The window's own place in the tree, for the calls that take it unsigned.
const CLIENT: u32 = OBJID_CLIENT.0.cast_unsigned();

/// Tell whoever reads the screen `words`, from his window; none, or no
/// words, needs nothing. Waits its turn: never on the main thread.
pub fn say(app: &AppHandle, words: &str) -> Result<(), String> {
    let window = crate::overlay_windows::avatar_hwnd(app);
    let words = crate::said::clean(words, WORDS_MAX);
    if window == 0 || words.is_empty() {
        return Ok(());
    }
    let n = {
        let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = *last {
            std::thread::sleep(APART.saturating_sub(at.elapsed()));
        }
        *last = Some(Instant::now());
        let n = TOLD.fetch_add(1, Ordering::SeqCst) + 1;
        app.run_on_main_thread(move || {
            if let Err(e) = tell(window, &words) {
                tracing::warn!(error = %e.message(), "couldn't tell a screen reader what he said");
            }
        })
        .map_err(|e| format!("couldn't reach his window: {e}"))?;
        n
    };
    let app = app.clone();
    std::thread::Builder::new()
        .name("announced".into())
        .spawn(move || {
            std::thread::sleep(STAYS);
            let _ = app.run_on_main_thread(move || take_back(window, n));
        })
        .map(drop)
        .map_err(|e| format!("couldn't start a thread to take his words back: {e}"))
}

/// Windows' own accessibility properties, on a thread with COM.
fn props() -> windows::core::Result<IAccPropServices> {
    // SAFETY: COM is started on the main thread, which has his window.
    unsafe { CoCreateInstance(&CAccPropServices, None, CLSCTX_INPROC_SERVER) }
}

/// `words` as `window`'s name, a polite live region, changed. The window's
/// own thread, which goes on to answer for them.
fn tell(window: isize, words: &str) -> windows::core::Result<()> {
    let (h, words, props) = (hwnd(window), HSTRING::from(words), props()?);
    // SAFETY: a window handle, a stale one only making the calls fail; the
    // string and the value outlive the calls they are passed to.
    unsafe {
        props.SetHwndPropStr(h, CLIENT, CHILDID_SELF, PROPID_ACC_NAME, PCWSTR(words.as_ptr()))?;
        props.SetHwndProp(h, CLIENT, CHILDID_SELF, LiveSetting_Property_GUID, &VARIANT::from(Polite.0))?;
        NotifyWinEvent(EVENT_OBJECT_LIVEREGIONCHANGED, h, OBJID_CLIENT.0, CHILDID_SELF.cast_signed());
    }
    Ok(())
}

/// The `n`th's words taken back, unless another's have taken their place.
/// The window's own thread.
fn take_back(window: isize, n: u64) {
    if TOLD.load(Ordering::SeqCst) != n {
        return;
    }
    // SAFETY: as in `tell`.
    if let Err(e) = props().and_then(|p| unsafe { p.ClearHwndProps(hwnd(window), CLIENT, CHILDID_SELF, &PROPS) }) {
        tracing::debug!(error = %e.message(), "couldn't take his words back from his window");
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{channel, Receiver, TryRecvError};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use windows::core::Interface;
    use windows::Win32::Foundation::{COLORREF, HWND};
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationElement, IUIAutomationElement2, Off, Polite, SetWinEventHook, HWINEVENTHOOK,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        DispatchMessageW, PeekMessageW, SetLayeredWindowAttributes, ShowWindow, CHILDID_SELF, EVENT_OBJECT_LIVEREGIONCHANGED,
        LWA_ALPHA, MSG, OBJID_CLIENT, PM_REMOVE, SW_SHOWNOACTIVATE, WINEVENT_OUTOFCONTEXT, WS_EX_LAYERED, WS_EX_NOACTIVATE,
        WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT,
    };

    use super::{hwnd, take_back, tell, TOLD, WORDS_MAX};
    use crate::windows_ext::tests::Hidden;

    /// The window the reader below is to listen to.
    const WINDOW: &str = "FRITZ_TEST_WINDOW";

    /// `f` with this thread's messages handled, as his window's thread does,
    /// until it has something; twenty seconds at the most.
    fn pump_for<T>(what: &str, f: impl Fn() -> Option<T>) -> T {
        let from = Instant::now();
        loop {
            if let Some(t) = f() {
                return t;
            }
            assert!(from.elapsed() < Duration::from_secs(20), "{what}: nothing came of it");
            let mut m = MSG::default();
            // SAFETY: this thread's own queue, and a message of ours.
            while unsafe { PeekMessageW(&raw mut m, None, 0, 0, PM_REMOVE) }.as_bool() {
                // SAFETY: the message just taken.
                unsafe { DispatchMessageW(&raw const m) };
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A window as his is, there but never in front, and not to be seen;
    /// its thread with COM, as the app's main one.
    fn like_his() -> Hidden {
        // SAFETY: this test's own thread, which ends with it.
        let _ = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        let win = Hidden::new(WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW | WS_EX_TOPMOST);
        // SAFETY: our own layered window.
        unsafe {
            SetLayeredWindowAttributes(win.0, COLORREF(0), 0, LWA_ALPHA).unwrap();
            let _ = ShowWindow(win.0, SW_SHOWNOACTIVATE);
        }
        win
    }

    /// What a screen reader finds at `e`: whether it is a live region, and
    /// its name, on one line.
    fn found(e: &IUIAutomationElement) -> windows::core::Result<String> {
        // SAFETY: COM is started on this thread.
        unsafe { Ok(format!("{} {:?}", e.cast::<IUIAutomationElement2>()?.CurrentLiveSetting()?.0, e.CurrentName()?.to_string())) }
    }

    /// The live region that changed, told as Windows tells NVDA.
    unsafe extern "system" fn heard(_: HWINEVENTHOOK, _: u32, h: HWND, object: i32, child: i32, _: u32, _: u32) {
        if object == OBJID_CLIENT.0 && child == CHILDID_SELF.cast_signed() {
            CHANGED.lock().unwrap().push(h.0 as isize);
        }
    }
    static CHANGED: Mutex<Vec<isize>> = Mutex::new(Vec::new());

    /// The screen reader, a program of its own: run by the test below, it
    /// says what it finds at the window as it hears it change, and when it
    /// is asked by a line on its standard input.
    #[test]
    #[ignore = "the other half of a_screen_reader_hears_his_words_and_they_are_taken_back"]
    fn the_reader() {
        let Some(window) = std::env::var(WINDOW).ok().and_then(|w| w.parse::<isize>().ok()) else { return };
        let (tx, asked) = channel();
        std::thread::spawn(move || std::io::stdin().lines().for_each(|_| tx.send(()).unwrap_or_default()));
        // SAFETY: this process' own COM, and a live window of its parent's;
        // the hook ends with the process.
        let his = unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).unwrap();
            let (first, last, out) = (EVENT_OBJECT_LIVEREGIONCHANGED, EVENT_OBJECT_LIVEREGIONCHANGED, WINEVENT_OUTOFCONTEXT);
            assert!(!SetWinEventHook(first, last, None, Some(heard), 0, 0, out).is_invalid());
            let ui: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).unwrap();
            ui.ElementFromHandle(hwnd(window)).unwrap()
        };
        println!("reader: listens");
        loop {
            let (changed, end) = pump_for("listening", || match asked.try_recv() {
                Ok(()) => Some((false, false)),
                Err(TryRecvError::Disconnected) => Some((false, true)),
                Err(TryRecvError::Empty) => CHANGED.lock().unwrap().pop().filter(|&h| h == window).map(|_| (true, false)),
            });
            if end {
                return;
            }
            println!("reader: {} {}", if changed { "heard" } else { "finds" }, found(&his).unwrap());
        }
    }

    /// The reader started for `window`: what it says, line by line, and its
    /// standard input. Killed as it is let go.
    struct Reader(std::process::Child, Receiver<String>);
    impl Reader {
        fn of(window: isize) -> Self {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "announce::tests::the_reader", "--nocapture"])
                .env(WINDOW, window.to_string())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let (tx, rx) = channel();
            let out = child.stdout.take().unwrap();
            std::thread::spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    if let Some((_, said)) = line.split_once("reader: ") {
                        let _ = tx.send(said.to_owned());
                    }
                }
            });
            Self(child, rx)
        }

        fn next(&self, what: &str) -> String {
            pump_for(what, || self.1.try_recv().ok())
        }

        fn finds(&mut self) -> String {
            use std::io::Write;
            writeln!(self.0.stdin.as_mut().unwrap()).unwrap();
            self.next("finding")
        }
    }
    impl Drop for Reader {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    /// A window like his, in front of nobody: another program hears that it
    /// changed, once each time, and finds the words there, whole; and they
    /// are taken back, unless newer ones have their place.
    #[test]
    fn a_screen_reader_hears_his_words_and_they_are_taken_back() {
        let win = like_his();
        let id = win.id();
        let mut reader = Reader::of(id);
        assert_eq!(reader.next("starting"), "listens");
        let own = reader.finds();
        assert_eq!(own, format!("finds {} {:?}", Off.0, "fritz window test"), "no live region of itself");

        let long = format!("Fritz: “Très bien,” sir. {}", "x".repeat(1_900));
        for words in ["Fritz: Paris, sir.\nOn the Seine.", &long] {
            TOLD.fetch_add(1, Ordering::SeqCst);
            tell(id, words).unwrap();
            assert_eq!(reader.next("telling"), format!("heard {} {words:?}", Polite.0));
        }
        let n = TOLD.load(Ordering::SeqCst);
        take_back(id, n - 1);
        assert_eq!(reader.finds(), format!("finds {} {long:?}", Polite.0), "the first's time is up: the second's stay");
        take_back(id, n);
        assert_eq!(reader.finds(), own, "nothing of them left, and nothing more heard");
    }

    /// To be heard by ear, with Narrator or NVDA running and any app in
    /// front: three lines, four seconds apart.
    /// `cargo test --lib -- --ignored a_screen_reader_to_try_it_with`
    #[test]
    #[ignore = "says three lines to whatever screen reader runs"]
    fn a_screen_reader_to_try_it_with() {
        let win = like_his();
        let wait = || {
            let from = Instant::now();
            pump_for("waiting", || (from.elapsed() > Duration::from_secs(4)).then_some(()));
        };
        // One made that moment may not be listened to yet.
        wait();
        for n in 1..=3 {
            tell(win.id(), &format!("Fritz: This is line {n} of three, sir.")).unwrap();
            wait();
        }
    }

    /// The words are his window's own thread's to give and to take back, one
    /// after another; and one that *What he said* reads isn't told.
    #[test]
    fn they_are_told_on_the_main_thread_and_not_beside_what_he_said() {
        let src = include_str!("announce.rs").replace("\r\n", "\n");
        let at = src.find("pub fn say(").unwrap();
        let say = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let mut from = 0;
        for step in [
            "crate::said::clean(words, WORDS_MAX)",
            "if window == 0 || words.is_empty()",
            "LAST.lock()",
            "std::thread::sleep(APART.saturating_sub(at.elapsed()));",
            "*last = Some(Instant::now());",
            "TOLD.fetch_add(1, Ordering::SeqCst) + 1;",
            "app.run_on_main_thread(move || {\n            if let Err(e) = tell(window, &words)",
            "std::thread::sleep(STAYS);",
            "app.run_on_main_thread(move || take_back(window, n))",
        ] {
            from += say[from..].find(step).unwrap_or_else(|| panic!("{step}, in its place")) + step.len();
        }
        let whole = &src[..src.find("#[cfg(test)]").unwrap()];
        assert_eq!((whole.matches("tell(").count(), whole.matches("take_back(").count()), (2, 2), "nowhere else");
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        assert!(lib.contains("    if logged && said::in_front(&app) {\n        return Ok(());\n    }\n    waiting(move || announce::say(&app, &words)).await\n"));
    }

    /// More than his page ever tells is cut, not refused.
    #[test]
    fn the_shell_has_room_for_all_his_page_tells() {
        let page = include_str!("../../src/avatar/announce.ts");
        let told: usize = page.split("TOLD_MAX = ").nth(1).unwrap().split(';').next().unwrap().replace('_', "").parse().unwrap();
        assert!(told + 150 <= WORDS_MAX, "room for who speaks, a note, and where the rest is");
    }
}
