//! A page whose process has gone. Each window's page is drawn by a process
//! of WebView2's, and all of them are looked after by one more, its browser
//! process. One can crash, or be ended as the PC runs out of memory, which
//! beside models that fill it isn't rare. WebView2 leaves what comes then to
//! the app: a page's window shows Edge's error page, always on top where
//! Fritz stood, and without the browser process no window of his shows
//! anything. Nothing else notices: his window is still there and still
//! counts as open, so *Show him* did nothing, and only Quit and a new start
//! brought him back.
//!
//! So each webview is listened to from when it is made ([`watch`]). A page
//! that is lost is loaded again; his own window is closed at once, for what
//! it shows, and opened again where he stood. Without the browser process
//! he is started again as a whole. Neither goes on for ever: a page is
//! brought back [`TIMES`] times an hour, and a start that was made for this
//! is given [`RAN`] before the next.
//!
//! The process that draws for them all on the graphics card is WebView2's
//! own to start again, and is only logged; so is a page that doesn't answer
//! for a while, as it may yet.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use tauri::{AppHandle, Manager, Webview};
use webview2_com::Microsoft::Web::WebView2::Win32::{
    ICoreWebView2Controller, ICoreWebView2ProcessFailedEventArgs, ICoreWebView2ProcessFailedEventArgs2,
    COREWEBVIEW2_PROCESS_FAILED_KIND, COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED,
    COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED, COREWEBVIEW2_PROCESS_FAILED_KIND_UNKNOWN_PROCESS_EXITED,
    COREWEBVIEW2_PROCESS_FAILED_REASON,
};
use webview2_com::ProcessFailedEventHandler;
use windows::core::Interface;

use crate::{logs, overlay_windows, OVERLAY_LABEL};

/// How long after it is lost a page is loaded again: what took it may be
/// taking others with it.
const AFTER: Duration = Duration::from_secs(2);
/// How often one window's page is brought back in [`WITHIN`].
const TIMES: usize = 3;
const WITHIN: Duration = Duration::from_secs(60 * 60);
/// How long a copy started again for this has to run before it may be
/// again: one whose browser process goes at every start would go round.
const RAN: Duration = Duration::from_secs(10 * 60);
/// What such a copy is told it is by.
const AGAIN_ENV: &str = "FRITZ_STARTED_AGAIN";

/// What WebView2 says of a process of its own that has gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Gone {
    kind: COREWEBVIEW2_PROCESS_FAILED_KIND,
    /// Neither is known of by an older WebView2.
    reason: Option<i32>,
    exit_code: Option<i32>,
}

/// What that leaves without anything to show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lost {
    /// The page of the window that heard it.
    Page,
    /// Every window's: each of them hears it.
    All,
    /// None: WebView2 sees to it, or it may yet answer.
    Nothing,
}

fn lost(kind: COREWEBVIEW2_PROCESS_FAILED_KIND) -> Lost {
    match kind {
        COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED => Lost::Page,
        COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED => Lost::All,
        _ => Lost::Nothing,
    }
}

/// When each window's page was last brought back, by its label.
#[derive(Default)]
struct Brought(HashMap<String, Vec<Instant>>);

impl Brought {
    /// Whether `label`'s may be once more at `now`, which is then counted.
    fn again(&mut self, label: &str, now: Instant) -> bool {
        let times = self.0.entry(label.to_owned()).or_default();
        times.retain(|t| now.saturating_duration_since(*t) < WITHIN);
        let may = times.len() < TIMES;
        if may {
            times.push(now);
        }
        may
    }
}

static BROUGHT: Mutex<Option<Brought>> = Mutex::new(None);
/// Every window hears of the browser process; he is started again once.
static STARTING_AGAIN: AtomicBool = AtomicBool::new(false);
/// And that he isn't, is written down once.
static LEFT: AtomicBool = AtomicBool::new(false);
/// When he was started, for [`may_start_again`].
static SINCE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Whether to start him again: always but for a copy that was itself, until
/// it has `ran` for long enough. Pure.
fn may_start_again(was_itself: bool, ran: Duration) -> bool {
    !was_itself || ran >= RAN
}

/// Whether it is for this one of those who heard to start him again. Where he
/// `may` not be yet, a later one still can. Pure, but for the `latch`.
fn takes_it_up(may: bool, latch: &AtomicBool) -> bool {
    may && !latch.swap(true, Ordering::SeqCst)
}

/// He is starting.
pub fn begin() {
    let _ = SINCE.set(Instant::now());
}

/// Listen to a webview that has just been made, for as long as it is there.
pub fn watch(webview: Webview) {
    let (app, label) = (webview.app_handle().clone(), webview.label().to_owned());
    let of = label.clone();
    let asked = webview.with_webview(move |pw| {
        // SAFETY: the webview's own controller, on the main thread.
        if let Err(e) = unsafe { listen(&pw.controller(), move |gone| heard(&app, &label, gone)) } {
            tracing::warn!(window = %of, error = %e, "if its page is lost, nothing will bring it back");
        }
    });
    if let Err(e) = asked {
        tracing::warn!(error = %e, "a window whose page won't be brought back if it is lost");
    }
}

/// Have `heard` told of each process of WebView2's that goes, on the thread
/// the controller is of.
///
/// # Safety
/// `controller` is a live one of this thread's.
unsafe fn listen(controller: &ICoreWebView2Controller, heard: impl Fn(Gone) + 'static) -> windows::core::Result<()> {
    let handler = ProcessFailedEventHandler::create(Box::new(move |_, args| {
        if let Some(args) = args {
            // A panic may not go through WebView2's own code.
            let _ = logs::guard("a lost page", || heard(read(&args)));
        }
        Ok(())
    }));
    // Listened to until the webview is closed, so its number isn't kept.
    let mut token = 0;
    // SAFETY: the caller's; WebView2 holds on to the handler.
    unsafe { controller.CoreWebView2()?.add_ProcessFailed(&handler, &mut token) }
}

fn read(args: &ICoreWebView2ProcessFailedEventArgs) -> Gone {
    let mut kind = COREWEBVIEW2_PROCESS_FAILED_KIND_UNKNOWN_PROCESS_EXITED;
    let (mut reason, mut exit_code) = (COREWEBVIEW2_PROCESS_FAILED_REASON::default(), 0);
    // SAFETY: the event's own arguments while it is told, and places of ours
    // for what it says.
    unsafe {
        let _ = args.ProcessFailedKind(&mut kind);
        let more = args.cast::<ICoreWebView2ProcessFailedEventArgs2>().ok();
        Gone {
            kind,
            reason: more.as_ref().and_then(|a| a.Reason(&mut reason).ok()).map(|()| reason.0),
            exit_code: more.as_ref().and_then(|a| a.ExitCode(&mut exit_code).ok()).map(|()| exit_code),
        }
    }
}

/// Main thread, inside the webview's own event, in which nothing may be done
/// to it: that is a thread's, after it.
fn heard(app: &AppHandle, label: &str, gone: Gone) {
    let what = lost(gone.kind);
    tracing::warn!(window = label, kind = gone.kind.0, reason = gone.reason, exit_code = gone.exit_code, ?what,
        "a process that draws his windows has gone");
    if crate::quitting() {
        return;
    }
    let (h, of) = (app.clone(), label.to_owned());
    let then: Box<dyn FnOnce() + Send> = match what {
        Lost::Nothing => return,
        Lost::Page => {
            let again = BROUGHT.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert_default().again(label, Instant::now());
            logs::startup(&format!("the page of the window '{label}' was lost{}", if again { "" } else { ", as before: it is left" }));
            Box::new(move || bring_back(&h, &of, again))
        }
        Lost::All => {
            let ran = SINCE.get().map_or(Duration::MAX, Instant::elapsed);
            let may = may_start_again(std::env::var_os(AGAIN_ENV).is_some(), ran);
            if !may && !LEFT.swap(true, Ordering::SeqCst) {
                logs::startup("every window's page was lost, soon after he was started again for that: left as it is");
            }
            if !takes_it_up(may, &STARTING_AGAIN) {
                return;
            }
            Box::new(move || {
                let app = h.clone();
                let _ = h.run_on_main_thread(move || crate::start_again(&app));
            })
        }
    };
    if let Err(e) = std::thread::Builder::new().name("lost-page".into()).spawn(then) {
        tracing::warn!(error = %e, "a lost page isn't brought back");
    }
}

/// Load a window's page again, or for his own, open him again; if not
/// `again`, only close his, whose error page would stay over everything. On
/// a thread of its own: it waits.
fn bring_back(app: &AppHandle, label: &str, again: bool) {
    let his = label == OVERLAY_LABEL;
    if his && !overlay_windows::page_lost(app) {
        return;
    }
    if label == crate::prompt::LABEL {
        // It takes nothing that is typed until a page is there again.
        crate::prompt::on_page_started(app);
    }
    if !again {
        return;
    }
    std::thread::sleep(AFTER);
    if crate::quitting() {
        return;
    }
    if his {
        crate::open_avatar(app);
        return;
    }
    let Some(window) = app.get_webview_window(label) else {
        return;
    };
    let _ = window.with_webview(|pw| {
        // SAFETY: the webview's own controller, on the main thread.
        if let Err(e) = unsafe { pw.controller().CoreWebView2().and_then(|page| page.Reload()) } {
            tracing::warn!(error = %e, "a lost page couldn't be loaded again");
        }
    });
}

/// Start another copy of him, which waits for this one to be gone
/// (single.rs). The last thing he does.
pub fn start_another() {
    let started = std::env::current_exe().and_then(|exe| crate::brain_host::start_program(std::process::Command::new(exe).env(AGAIN_ENV, "1")));
    match started {
        Ok(_) => logs::startup("started again, as his windows had nothing left to show"),
        Err(e) => logs::startup(&format!("couldn't be started again: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;
    use std::sync::mpsc;

    use webview2_com::Microsoft::Web::WebView2::Win32::*;
    use webview2_com::{
        CreateCoreWebView2ControllerCompletedHandler, CreateCoreWebView2EnvironmentCompletedHandler, NavigationCompletedEventHandler,
    };
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};
    use windows::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, DispatchMessageW, PeekMessageW, MSG, PM_REMOVE, WINDOW_EX_STYLE, WS_OVERLAPPEDWINDOW,
    };

    #[test]
    fn only_a_page_or_all_of_them_are_lost() {
        assert_eq!(lost(COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED), Lost::Page);
        assert_eq!(lost(COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED), Lost::All);
        // The graphics card's is the commonest, and comes back by itself; a
        // page that doesn't answer may be waiting for a busy PC.
        for kind in (2..=9).map(COREWEBVIEW2_PROCESS_FAILED_KIND) {
            assert_eq!(lost(kind), Lost::Nothing, "{kind:?}");
        }
    }

    #[test]
    fn a_page_comes_back_so_often_in_an_hour_and_each_window_for_itself() {
        let (mut brought, now) = (Brought::default(), Instant::now());
        let minute = Duration::from_secs(60);
        for n in 0..3 {
            assert!(brought.again("overlay", now + n * minute));
        }
        assert!(!brought.again("overlay", now + 3 * minute));
        assert!(brought.again("wallpaper-0-1", now + 3 * minute), "another window's");
        assert!(!brought.again("overlay", now + 59 * minute), "nor is one that was left counted");
        assert!(brought.again("overlay", now + 60 * minute), "the first was an hour ago");
        assert!(!brought.again("overlay", now + 60 * minute));
    }

    #[test]
    fn he_isnt_started_again_and_again() {
        let soon = Duration::from_secs(20);
        assert!(may_start_again(false, soon), "the person's own start");
        assert!(!may_start_again(true, soon));
        assert!(may_start_again(true, RAN));
        // One that was refused doesn't stand in a later one's way.
        let latch = AtomicBool::new(false);
        assert_eq!([false, true, true].map(|may| takes_it_up(may, &latch)), [false, true, false]);
    }

    /// His own is closed through its machine, whatever it was doing, and
    /// opened again only if nobody had closed him; the prompt opens nothing
    /// over a page that is lost.
    #[test]
    fn what_is_done_for_each_window() {
        let src = include_str!("lost_page.rs").replace("\r\n", "\n");
        let f = &src[src.find("fn bring_back(").unwrap()..];
        let f = &f[..f.find("\n}\n").unwrap()];
        let at = |what: &str| f.find(what).unwrap_or_else(|| panic!("no {what}: {f}"));
        assert!(at("if his && !overlay_windows::page_lost(app) {\n        return;") < at("if !again {\n        return;"), "closed even if it is left");
        assert!(at("crate::prompt::on_page_started(app);") < at("if !again {"));
        assert!(at("std::thread::sleep(AFTER);") < at("if crate::quitting() {"));
        assert!(at("if crate::quitting() {") < at("crate::open_avatar(app);"));
        let windows = include_str!("overlay_windows.rs").replace("\r\n", "\n");
        let g = &windows[windows.find("pub fn page_lost(").unwrap()..];
        let g = &g[..g.find("\n}\n").unwrap()];
        let at = |what: &str| g.find(what).unwrap_or_else(|| panic!("no {what}: {g}"));
        assert!(at("Phase::Closed | Phase::Closing { .. }) {\n        return false;") < at("step(app, Input::PageLost);"));
        assert!(at("step(app, Input::PageLost);") < at("wait_closed(&shared, LOST_WAIT, CLOSE_POLL)"));
    }

    /// Run this thread's messages until `done`, or not within `most`.
    fn pump(most: Duration, done: impl Fn() -> bool) -> bool {
        let until = Instant::now() + most;
        let mut m = MSG::default();
        while !done() {
            if Instant::now() > until {
                return false;
            }
            // SAFETY: this thread's own queue, and a place of ours.
            unsafe {
                while PeekMessageW(&mut m, None, 0, 0, PM_REMOVE).as_bool() {
                    DispatchMessageW(&m);
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }

    fn end(pid: u32) {
        // SAFETY: a process this test's own environment started.
        unsafe {
            let it = OpenProcess(PROCESS_TERMINATE, false, pid).unwrap();
            TerminateProcess(it, 7).unwrap();
            let _ = CloseHandle(it);
        }
    }

    /// With the real WebView2, in a folder and a browser process of its own:
    /// what is heard as a page's process goes, that the page then loads
    /// again and is listened to still, and what is heard as the browser
    /// process goes.
    #[test]
    #[ignore = "starts a WebView2: cargo test -- --ignored a_page_that_is_lost"]
    fn a_page_that_is_lost_loads_again() {
        let folder = std::env::temp_dir().join(format!("fritz-lost-page-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let page = folder.join("page.html");
        std::fs::write(&page, "<title>there</title>").unwrap();
        let most = Duration::from_secs(20);
        // SAFETY: this thread's own window, environment and controller, all
        // used and closed on it.
        unsafe {
            CoInitializeEx(None, COINIT_APARTMENTTHREADED).unwrap();
            let window = CreateWindowExW(
                WINDOW_EX_STYLE::default(), w!("Static"), w!(""), WS_OVERLAPPEDWINDOW, 0, 0, 200, 200, None, None, None, None,
            )
            .unwrap();
            let (tell, told) = mpsc::channel();
            let data = HSTRING::from(folder.as_os_str());
            CreateCoreWebView2EnvironmentCompletedHandler::wait_for_async_operation(
                Box::new(move |h| {
                    CreateCoreWebView2EnvironmentWithOptions(PCWSTR::null(), &data, None, &h).map_err(webview2_com::Error::WindowsError)
                }),
                Box::new(move |e, made| {
                    e?;
                    let _ = tell.send(made.unwrap());
                    Ok(())
                }),
            )
            .unwrap();
            let environment = told.recv().unwrap();
            let (tell, told) = mpsc::channel();
            let of = environment.clone();
            CreateCoreWebView2ControllerCompletedHandler::wait_for_async_operation(
                Box::new(move |h| of.CreateCoreWebView2Controller(window, &h).map_err(webview2_com::Error::WindowsError)),
                Box::new(move |e, made| {
                    e?;
                    let _ = tell.send(made.unwrap());
                    Ok(())
                }),
            )
            .unwrap();
            let controller = told.recv().unwrap();
            let core = controller.CoreWebView2().unwrap();

            let heard = Rc::new(RefCell::new(Vec::new()));
            let h = heard.clone();
            listen(&controller, move |gone| h.borrow_mut().push(gone)).unwrap();
            let loads = Rc::new(Cell::new(0));
            let l = loads.clone();
            let mut token = 0;
            core.add_NavigationCompleted(
                &NavigationCompletedEventHandler::create(Box::new(move |_, args| {
                    let mut ok = false.into();
                    args.unwrap().IsSuccess(&mut ok)?;
                    l.set(l.get() + i32::from(ok.as_bool()));
                    Ok(())
                })),
                &mut token,
            )
            .unwrap();
            core.Navigate(&HSTRING::from(format!("file:///{}", page.display()).replace('\\', "/"))).unwrap();
            assert!(pump(most, || loads.get() == 1), "it never loaded");

            let renderer = || {
                let all = environment.cast::<ICoreWebView2Environment8>().unwrap().GetProcessInfos().unwrap();
                let mut count = 0;
                all.Count(&mut count).unwrap();
                (0..count).map(|i| all.GetValueAtIndex(i).unwrap()).find_map(|p| {
                    let (mut kind, mut pid) = (COREWEBVIEW2_PROCESS_KIND::default(), 0);
                    p.Kind(&mut kind).unwrap();
                    p.ProcessId(&mut pid).unwrap();
                    (kind == COREWEBVIEW2_PROCESS_KIND_RENDERER).then_some(pid as u32)
                })
            };
            for n in 1..=2 {
                end(renderer().expect("a page's process"));
                assert!(pump(most, || heard.borrow().len() == n), "it isn't heard: {:?}", heard.borrow());
                let gone = heard.borrow()[n - 1];
                assert_eq!((lost(gone.kind), gone.exit_code), (Lost::Page, Some(7)), "{gone:?}");
                core.Reload().unwrap();
                assert!(pump(most, || loads.get() == n as i32 + 1), "it doesn't load again");
            }

            let mut browser = 0;
            core.BrowserProcessId(&mut browser).unwrap();
            end(browser);
            assert!(pump(most, || heard.borrow().iter().any(|g| lost(g.kind) == Lost::All)), "{:?}", heard.borrow());
            let _ = controller.Close();
            let _ = DestroyWindow(window);
        }
        let _ = std::fs::remove_dir_all(&folder);
    }
}
