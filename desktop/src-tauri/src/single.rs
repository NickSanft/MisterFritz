//! One Fritz to a data folder (plan 22, U5). Started again while he runs,
//! from the Start menu say, he was there twice: two bodies, two copies
//! saving the same settings, and the hotkeys refused to the second. Now the
//! copy started second asks the first to open Settings, as an app in the
//! tray does, and goes.
//!
//! They meet by three of Windows' own objects, named for the folder in the
//! person's session: a mutex the first holds for as long as it runs, which
//! Windows lets go of however it ends; an event the second sets to ask; and
//! one the first sets once Settings is open. While he starts, the second
//! waits for that; while he quits (the brain he runs takes a few seconds to
//! go), nothing is answered, so it waits for him to be gone, and is then the
//! first.

use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use windows::core::{Error, HSTRING};
use windows::Win32::Foundation::{
    CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, WAIT_ABANDONED_0, WAIT_EVENT, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows::Win32::System::Threading::{
    CreateEventW, CreateMutexW, ResetEvent, SetEvent, WaitForMultipleObjects, WaitForSingleObject, INFINITE,
};
use windows::Win32::UI::WindowsAndMessaging::{AllowSetForegroundWindow, ASFW_ANY};

use crate::{logs, settings};

/// How long a second copy waits for the first to answer, or to be gone:
/// twice what the brain he runs may take to stop (brain_host's `see_out`).
const WAIT: Duration = Duration::from_secs(30);

/// A handle of ours, closed with it.
struct Handle(HANDLE);

// SAFETY: a kernel object's handle is the process's, good on any thread.
unsafe impl Send for Handle {}
// SAFETY: as above; the calls made with it may be made at once.
unsafe impl Sync for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: the handle its call gave, closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// What the first copy holds. The mutex is the thread's that took it: one
/// that lasts as long as the app does.
struct Door {
    _first: Handle,
    /// Set by each copy that comes after; one waiting takes it down.
    asked: Handle,
    /// Set when one is answered, and taken down by the next to ask.
    answered: Handle,
}

/// How a copy came in.
enum Came {
    First(Door),
    /// The one before it was asked, and has answered.
    Told,
    /// The one before it was asked, and neither answered nor went.
    Unheard,
}

/// What the folder's three are named: `Local\` is the person's session, and
/// a name has no other backslash. Pure.
fn name(folder: &Path) -> String {
    format!(r"Local\Mister Fritz in {}", folder.to_string_lossy().to_lowercase().replace('\\', "/"))
}

/// Come in by `name`: the first there, or, after `may_open`, asking the one
/// that is, for `wait` at most.
fn come(name: &str, wait: Duration, may_open: impl FnOnce()) -> Result<Came, Error> {
    let [asked, answered, first] = ["asked", "answered", "first"].map(|what| HSTRING::from(format!("{name}: {what}")));
    // SAFETY: names of ours, and no security attributes. Each handle is
    // closed with its `Handle`.
    let (asked, answered, first, after) = unsafe {
        let asked = Handle(CreateEventW(None, false, false, &asked)?);
        let answered = Handle(CreateEventW(None, true, false, &answered)?);
        let first = Handle(CreateMutexW(None, true, &first)?);
        // Right after the call whose word it is.
        let after = GetLastError() == ERROR_ALREADY_EXISTS;
        (asked, answered, first, after)
    };
    if after {
        may_open();
        let ms = u32::try_from(wait.as_millis()).unwrap_or(INFINITE - 1);
        // SAFETY: the handles above, open for as long as this waits.
        let woke = unsafe {
            // An answer to one before isn't this one's. Another waiting for
            // its own has the one to what is asked here.
            ResetEvent(answered.0)?;
            SetEvent(asked.0)?;
            WaitForMultipleObjects(&[first.0, answered.0], false, ms)
        };
        const ANSWERED: WAIT_EVENT = WAIT_EVENT(WAIT_OBJECT_0.0 + 1);
        match woke {
            // It has gone, and this is the first now.
            WAIT_OBJECT_0 | WAIT_ABANDONED_0 => {}
            ANSWERED => return Ok(Came::Told),
            WAIT_TIMEOUT => return Ok(Came::Unheard),
            _ => return Err(Error::from_win32()),
        }
        // What this copy asked is not for it to answer.
        // SAFETY: as above.
        unsafe { ResetEvent(asked.0) }?;
    }
    Ok(Came::First(Door { _first: first, asked, answered }))
}

impl Door {
    /// Listen, for as long as the app runs: `open` for each asking, one for
    /// any that come together. Whoever waited out a quit beside this copy is
    /// let go first, as what it asked was taken down.
    fn listen(&self, open: impl Fn()) -> Error {
        self.answered();
        // SAFETY: the door's own handle, open for as long as it is.
        while unsafe { WaitForSingleObject(self.asked.0, INFINITE) } == WAIT_OBJECT_0 {
            open();
        }
        Error::from_win32()
    }

    /// Whoever asked has what it asked for, and goes.
    fn answered(&self) {
        // SAFETY: as above.
        let _ = unsafe { SetEvent(self.answered.0) };
    }
}

static DOOR: OnceLock<Door> = OnceLock::new();

/// Whether this copy is the one to run; one that isn't has asked the first
/// for Settings. The app's first step, on its main thread. When Windows
/// won't say, he starts.
pub fn first() -> bool {
    // A copy just started by the person may put its window in front, and may
    // let another: the first, whose window it will be.
    // SAFETY: a plain call; refused, the window waits behind.
    let may_open = || {
        let _ = unsafe { AllowSetForegroundWindow(ASFW_ANY) };
    };
    match come(&name(&settings::app_dir()), WAIT, may_open) {
        Ok(Came::First(door)) => {
            let _ = DOOR.set(door);
            true
        }
        Ok(Came::Told) => {
            logs::startup("he is running already: asked for Settings, and gone");
            false
        }
        Ok(Came::Unheard) => {
            logs::startup("he is running already, but hasn't answered: gone");
            false
        }
        Err(e) => {
            logs::startup(&format!("couldn't tell whether he is running already ({e}): started"));
            true
        }
    }
}

/// From here on, `open` whenever a copy is started after this one, on a
/// thread of its own; that copy waits until it is [`answered`].
pub fn listen(open: impl Fn() + Send + 'static) {
    let Some(door) = DOOR.get() else { return };
    let spawned = std::thread::Builder::new().name("started-again".into()).spawn(move || {
        let e = door.listen(open);
        tracing::warn!(error = %e, "a copy started after this one is no longer answered");
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "a copy started after this one won't be answered");
    }
}

/// Settings is open for the copy that asked. One that is never told so, as he
/// quits or hangs, waits for him to be gone, or gives up.
pub fn answered() {
    if let Some(door) = DOOR.get() {
        door.answered();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    const LONG: Duration = Duration::from_secs(20);
    const SHORT: Duration = Duration::from_millis(50);

    /// A name no other test's, or other run's, copies meet by.
    fn door_of(test: &str) -> String {
        name(&crate::scratch::run().join("single").join(test))
    }

    /// A copy, on a thread of its own as a mutex is a thread's: the first
    /// there, which does what it is told until it is dropped.
    struct Copy {
        door: Arc<Door>,
        end: Option<Sender<()>>,
        thread: Option<thread::JoinHandle<()>>,
    }

    impl Copy {
        fn first(name: &str) -> Self {
            let (out, door) = channel();
            let (end, ended) = channel::<()>();
            let name = name.to_owned();
            let thread = thread::spawn(move || {
                let Ok(Came::First(door)) = come(&name, SHORT, || panic!("it asks nobody")) else { panic!("not the first") };
                let door = Arc::new(door);
                out.send(door.clone()).unwrap();
                drop(door);
                let _ = ended.recv();
            });
            Self { door: door.recv_timeout(LONG).unwrap(), end: Some(end), thread: Some(thread) }
        }

        /// Listen from now on, saying each time that one asks, and answer it
        /// unless `quitting`.
        fn listens(&self, quitting: &Arc<AtomicBool>) -> Receiver<()> {
            let (told, tells) = channel();
            let (door, quitting) = (self.door.clone(), quitting.clone());
            thread::spawn(move || {
                door.listen(|| {
                    let _ = told.send(());
                    if !quitting.load(Ordering::SeqCst) {
                        door.answered();
                    }
                })
            });
            tells
        }

        fn answers(&self) -> Receiver<()> {
            self.listens(&Arc::default())
        }

        /// Its thread ends, as Windows ends a process: the mutex with it.
        fn ends(mut self) {
            drop(self.end.take());
            self.thread.take().unwrap().join().unwrap();
        }
    }

    fn after(name: &str, wait: Duration) -> thread::JoinHandle<(&'static str, bool)> {
        let name = name.to_owned();
        thread::spawn(move || {
            let mut may = false;
            let came = match come(&name, wait, || may = true).unwrap() {
                Came::First(_) => "first",
                Came::Told => "told",
                Came::Unheard => "unheard",
            };
            (came, may)
        })
    }

    #[test]
    fn a_copy_started_after_him_asks_for_settings_and_goes() {
        let name = door_of("after");
        let first = Copy::first(&name);
        let opens = first.answers();
        for _ in 0..2 {
            assert_eq!(after(&name, LONG).join().unwrap(), ("told", true));
            opens.recv_timeout(LONG).expect("Settings opens");
        }
        assert!(opens.try_recv().is_err(), "once each");
        // Another folder's is another Fritz.
        assert_eq!(after(&door_of("elsewhere"), SHORT).join().unwrap(), ("first", false));
    }

    #[test]
    fn one_started_while_he_starts_waits_for_him_to_answer() {
        let name = door_of("starting");
        let first = Copy::first(&name);
        assert_eq!(after(&name, SHORT).join().unwrap(), ("unheard", true), "he never did");
        let late = after(&name, LONG);
        thread::sleep(SHORT);
        assert!(!late.is_finished());
        let opens = first.answers();
        assert_eq!(late.join().unwrap(), ("told", true));
        opens.recv_timeout(LONG).expect("what was asked before he listened is heard");
    }

    #[test]
    fn one_started_while_he_quits_waits_for_him_to_be_gone_and_starts() {
        let name = door_of("quitting");
        let first = Copy::first(&name);
        let quitting = Arc::new(AtomicBool::new(false));
        let asks = first.listens(&quitting);
        assert_eq!(after(&name, LONG).join().unwrap().0, "told");
        asks.recv_timeout(LONG).unwrap();
        quitting.store(true, Ordering::SeqCst);
        let late = after(&name, LONG);
        asks.recv_timeout(LONG).expect("it asks");
        thread::sleep(SHORT);
        assert!(!late.is_finished(), "he is still there, and doesn't answer");
        let began = Instant::now();
        first.ends();
        assert_eq!(late.join().unwrap(), ("first", true));
        assert!(began.elapsed() < LONG);
    }

    /// He listens on, but his windows' thread is stuck: what he answered
    /// before is no answer now.
    #[test]
    fn one_that_hangs_is_not_taken_for_an_answer() {
        let name = door_of("hung");
        let first = Copy::first(&name);
        let hung = Arc::new(AtomicBool::new(false));
        let asks = first.listens(&hung);
        assert_eq!(after(&name, LONG).join().unwrap().0, "told");
        asks.recv_timeout(LONG).unwrap();
        hung.store(true, Ordering::SeqCst);
        assert_eq!(after(&name, SHORT).join().unwrap(), ("unheard", true));
    }

    /// What it asked of the one before is not asked of itself, or he'd open
    /// Settings each time he is quit and started.
    #[test]
    fn who_comes_after_is_asked_by_nobody() {
        let name = door_of("nobody");
        let first = Copy::first(&name);
        let its = name.clone();
        let late = thread::spawn(move || {
            let mut asked = false;
            let Came::First(door) = come(&its, LONG, || asked = true).unwrap() else { panic!("not the first") };
            // SAFETY: the door's own event, open.
            (asked, unsafe { WaitForSingleObject(door.asked.0, 0) })
        });
        thread::sleep(SHORT);
        first.ends();
        assert_eq!(late.join().unwrap(), (true, WAIT_TIMEOUT));
    }

    /// What `listen` does first: lets go of all whose asking was taken down.
    #[test]
    fn who_listens_lets_go_of_who_waited() {
        let name = door_of("waited");
        let first = Copy::first(&name);
        let others = [after(&name, LONG), after(&name, LONG)];
        thread::sleep(SHORT);
        // SAFETY: the door's own event, open.
        unsafe { ResetEvent(first.door.asked.0) }.unwrap();
        assert!(others.iter().all(|o| !o.is_finished()));
        let _opens = first.answers();
        assert_eq!(others.map(|o| o.join().unwrap().0), ["told"; 2]);
    }

    const ROLE: &str = "FRITZ_TEST_SECOND_COPY";

    /// Not a test of its own: `another_process_is_another_copy`'s other one.
    #[test]
    fn a_second_copy() {
        let Ok(name) = std::env::var(ROLE) else { return };
        std::process::exit(match come(&name, LONG, || ()) {
            Ok(Came::Told) => 42,
            Ok(Came::First(_)) => 43,
            _ => 44,
        });
    }

    #[test]
    fn another_process_is_another_copy() {
        let name = door_of("process");
        let other = || {
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "single::tests::a_second_copy"]).env(ROLE, &name);
            c.stdout(std::process::Stdio::null()).status().unwrap().code()
        };
        let first = Copy::first(&name);
        let opens = first.answers();
        assert_eq!(other(), Some(42));
        opens.recv_timeout(LONG).expect("asked across processes");
        let gone = door_of("process-gone");
        assert!(std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "single::tests::a_second_copy"])
            .env(ROLE, &gone)
            .stdout(std::process::Stdio::null())
            .status()
            .unwrap()
            .code()
            == Some(43));
        assert_eq!(after(&gone, SHORT).join().unwrap(), ("first", false), "it went, and all it held with it");
    }

    #[test]
    fn a_folder_has_one_name_however_it_is_written() {
        let named = name(Path::new(r"C:\Users\Me\AppData\Roaming\com.divora.fritz"));
        assert_eq!(named, r"Local\Mister Fritz in c:/users/me/appdata/roaming/com.divora.fritz");
        assert_eq!(name(Path::new(r"c:\users\me\appdata\roaming\COM.divora.fritz")), named);
        assert_ne!(name(Path::new(r"C:\Users\Me\elsewhere")), named);
    }

    /// The first thing after the start is noted, before the settings are
    /// read (and mended, which writes); he listens once he is up; and it is
    /// answered where Settings is shown, on the main thread, so never by one
    /// that hangs or quits.
    #[test]
    fn he_looks_before_he_reads_anything() {
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        let run = &lib[lib.find("pub fn run() {").unwrap()..];
        let at = |what: &str| run.find(what).unwrap_or_else(|| panic!("no {what}"));
        assert!(at("=== start {} pid {} exe {}") < at("    if !single::first() {\n        return;\n    }\n"));
        assert!(at("if !single::first() {") < at("settings::load()"));
        assert!(at("open_avatar(&handle);") < at("single::listen(move || started_again(&h));"));
        let again = &lib[lib.find("fn started_again(").unwrap()..];
        let again = &again[..again.find("\n}\n").unwrap()];
        let shown = "run_on_main_thread(move || {\n        if !quitting() {\n            show_control(&h);\n            single::answered();\n";
        assert!(again.contains(shown), "{again}");
        assert_eq!(lib.matches("single::answered()").count(), 1);
    }
}
