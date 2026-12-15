//! His brain, run by the desk (plan 19, I3): an installed Fritz carries the
//! brain beside his exe (`brain\`, made by scripts/build_brain_pack.py), and
//! when Settings › Brain says *run by Fritz* he starts it hidden, keeps it
//! up, and stops it as he quits. A brain the owner runs himself needs none
//! of this, and stays the default.
//!
//! - **What to do when** is `Machine`: no clock, process or file in it.
//! - **The child** is in a Windows job that dies with its last handle, so
//!   nothing he started outlives Fritz, however Fritz ends. Asked to stop,
//!   his standard input is closed, which he takes as Ctrl+C (lifeline.py);
//!   the job ends him if he hasn't gone by then.
//! - **He is paired with nothing to paste**: the token, the panel's password
//!   and the ports are made here, handed over in his environment, and kept
//!   only in memory. They are in no file, no log and no command line.
//! - **His environment is made for him** (`environment`): a few of Windows'
//!   own names and the network's, never whatever else this PC has set. A
//!   `PYTHON*` name still reaches a bundled Python, and another tool's
//!   `LANGSMITH_*` would send his conversations away.
//! - **His things** are in `%LOCALAPPDATA%\com.divora.fritz\brain`: what he
//!   prints in `logs\brain.log`, and his database as it was before each new
//!   version in `backups\`.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;

/// Settings › Brain hears how his brain stands: a [`Status`], to the control
/// window alone.
pub const STATUS_EVENT: &str = "brain:host";
/// A debug build only: the pack to run, as there is none beside its exe.
pub const PACK_ENV: &str = "FRITZ_BRAIN_PACK";

// ── What to do when ───────────────────────────────────────────────────────

/// How long each thing is waited for.
#[derive(Debug, Clone, Copy)]
struct Waits {
    /// For him to stop by himself, before the job ends him.
    stop: Duration,
    /// For his port to answer after a start: 3 s here, but a slow disk with
    /// a virus scanner has thousands of files to read first. Short enough
    /// that a brain which never answers is given up within `window`.
    start: Duration,
    /// Between a failure and the next start, longer each time. One more
    /// failure than there are waits, within `window`, and he is left alone.
    again: [Duration; 4],
    window: Duration,
}

const WAITS: Waits = Waits {
    stop: Duration::from_secs(10),
    start: Duration::from_secs(120),
    again: [Duration::from_secs(2), Duration::from_secs(5), Duration::from_secs(15), Duration::from_secs(30)],
    window: Duration::from_secs(600),
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Off,
    /// Started, and not answering yet. `until` is None once he has been
    /// ended for never answering.
    Starting { until: Option<Instant> },
    Running,
    /// Asked to stop; `again` starts him anew after. `until` is None once
    /// he has been ended for not stopping.
    Stopping { until: Option<Instant>, again: bool },
    /// He failed, and is started again then.
    Waiting { until: Instant },
    /// He isn't started again until the owner asks.
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Event {
    /// The owner wants him run here, or no longer.
    Want(bool),
    Restart,
    /// His port answered.
    Answered,
    /// His process ended, with this status.
    Exited(Option<i32>),
    /// He couldn't be started at all.
    Unstartable(String),
    /// Nothing came before `deadline`.
    Tick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Do {
    Start,
    CloseInput,
    Kill,
}

/// main_discord.py's own exit statuses: a setting to change, which starting
/// him again can't mend.
const EXIT_TOKEN_REFUSED: i32 = 3;
const EXIT_INTENT_OFF: i32 = 4;

const NEVER_ANSWERED: &str = "It started, but never answered.";

/// Why he ended, for the owner, and whether another start may help.
fn ended(status: Option<i32>) -> (String, bool) {
    match status {
        Some(EXIT_TOKEN_REFUSED) => ("Discord refused his bot's token.".to_owned(), false),
        Some(EXIT_INTENT_OFF) => ("Discord says his bot's Message Content Intent is off.".to_owned(), false),
        Some(n) => (format!("It stopped by itself (status {n})."), true),
        None => ("It stopped by itself.".to_owned(), true),
    }
}

struct Machine {
    state: State,
    waits: Waits,
    /// When he failed lately, within `waits.window`.
    failures: VecDeque<Instant>,
    /// Why he last failed, while that matters.
    why: Option<String>,
}

impl Machine {
    fn new(waits: Waits) -> Self {
        Self { state: State::Off, waits, failures: VecDeque::new(), why: None }
    }

    /// What `event` at `now` changes, and what is to be done about it.
    fn on(&mut self, event: Event, now: Instant) -> Option<Do> {
        use State::{Failed, Off, Running, Starting, Stopping, Waiting};
        match (event, self.state) {
            (Event::Want(true), Off | Failed) | (Event::Restart, Waiting { .. } | Failed) => self.afresh(now),
            (Event::Want(false), Starting { .. } | Running) => self.stop(false, now),
            (Event::Restart, Starting { .. } | Running) => self.stop(true, now),
            (Event::Want(again), Stopping { until, .. }) => {
                self.state = Stopping { until, again };
                None
            }
            (Event::Want(false), Waiting { .. } | Failed) => {
                self.state = Off;
                self.why = None;
                None
            }
            (Event::Answered, Starting { until: Some(_) }) => {
                self.state = Running;
                self.why = None;
                None
            }
            (Event::Exited(_), Stopping { again: true, .. }) => self.afresh(now),
            (Event::Exited(_), Stopping { again: false, .. }) => {
                self.state = Off;
                None
            }
            (Event::Exited(_), Starting { until: None }) => self.fail(NEVER_ANSWERED.to_owned(), true, now),
            (Event::Exited(status), Starting { .. } | Running) => {
                let (why, may_help) = ended(status);
                self.fail(why, may_help, now)
            }
            (Event::Unstartable(why), Starting { .. }) => self.fail(why, true, now),
            (Event::Tick, Starting { until: Some(t) }) if now >= t => {
                self.state = Starting { until: None };
                Some(Do::Kill)
            }
            (Event::Tick, Stopping { until: Some(t), again }) if now >= t => {
                self.state = Stopping { until: None, again };
                Some(Do::Kill)
            }
            (Event::Tick, Waiting { until }) if now >= until => self.start(now),
            _ => None,
        }
    }

    /// When to look again if nothing happens, if ever.
    fn deadline(&self) -> Option<Instant> {
        match self.state {
            State::Starting { until } | State::Stopping { until, .. } => until,
            State::Waiting { until } => Some(until),
            State::Off | State::Running | State::Failed => None,
        }
    }

    fn start(&mut self, now: Instant) -> Option<Do> {
        self.state = State::Starting { until: Some(now + self.waits.start) };
        Some(Do::Start)
    }

    /// Started because the owner asked: what went before counts no more.
    fn afresh(&mut self, now: Instant) -> Option<Do> {
        self.failures.clear();
        self.why = None;
        self.start(now)
    }

    fn stop(&mut self, again: bool, now: Instant) -> Option<Do> {
        self.state = State::Stopping { until: Some(now + self.waits.stop), again };
        self.why = None;
        Some(Do::CloseInput)
    }

    fn fail(&mut self, why: String, may_help: bool, now: Instant) -> Option<Do> {
        while self.failures.front().is_some_and(|t| now.duration_since(*t) >= self.waits.window) {
            self.failures.pop_front();
        }
        self.failures.push_back(now);
        let again = self.waits.again.get(self.failures.len() - 1).filter(|_| may_help);
        self.state = again.map_or(State::Failed, |wait| State::Waiting { until: now + *wait });
        self.why = Some(if again.is_none() && may_help {
            format!("{why} It has failed {} times in a few minutes, so it isn't started again until you ask.", self.failures.len())
        } else {
            why
        });
        None
    }
}

// ── What he is run from, and where his things are ─────────────────────────

/// The brain an installed Fritz carries: scripts/build_brain_pack.py's
/// folder.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Pack(PathBuf);

impl Pack {
    fn python(&self) -> PathBuf {
        self.0.join("python").join("python.exe")
    }

    /// What runs him without Discord: main_discord.py once there is a token
    /// for it (I4).
    fn entry(&self) -> PathBuf {
        self.0.join("app").join("main_local.py")
    }

    /// The one in `folder`, if there is one there.
    fn at(folder: PathBuf) -> Option<Self> {
        let pack = Self(folder);
        (pack.python().is_file() && pack.entry().is_file()).then_some(pack)
    }

    /// The one beside `exe`; a debug build's may be anywhere (`PACK_ENV`),
    /// which a release build never reads.
    fn find(exe: Option<&Path>, debug: bool, env: Option<OsString>) -> Option<Self> {
        env.filter(|_| debug)
            .map(PathBuf::from)
            .or_else(|| Some(exe?.parent()?.join("brain")))
            .and_then(Self::at)
    }
}

/// His data folder: `%LOCALAPPDATA%\com.divora.fritz\brain`. A test build
/// uses a folder of its own.
pub fn home() -> PathBuf {
    if cfg!(test) {
        return crate::settings::app_dir().join("local").join("brain");
    }
    std::env::var_os("LOCALAPPDATA")
        .map_or_else(crate::settings::app_dir, |local| PathBuf::from(local).join(crate::settings::APP_DIR))
        .join("brain")
}

/// Make his data folder, with the settings file he can't start without. One
/// that is there is the owner's, and is never written over.
fn furnish(home: &Path, client_id: &str) -> io::Result<()> {
    fs::create_dir_all(home)?;
    let env = home.join(".env");
    if env.try_exists()? {
        return Ok(());
    }
    let first = format!(
        "# Mister Fritz's settings, by the names in the README's table.\r\n\
         # He reads them as he starts: Settings > Brain > Restart, after a change.\r\n\
         \r\n\
         # Whose he is: this desk's, until he is on Discord.\r\n\
         ROOT_USER=desktop-{client_id}\r\n"
    );
    crate::settings::write_atomic(&env, first.as_bytes())
}

const DATABASE: &str = "fritz.db";
/// The version that last ran him, so the next one knows it is new.
const VERSION_FILE: &str = "version.txt";
const BACKUPS_KEPT: usize = 3;

/// The write-ahead log beside the database `db`, as SQLite names it.
fn log_of(db: &Path) -> PathBuf {
    db.with_extension("db-wal")
}

/// Copy `from` to the file `to`, and have it on the disk.
fn copy(mut from: &fs::File, to: &Path) -> io::Result<()> {
    let mut to = fs::File::create(to)?;
    io::copy(&mut from, &mut to)?;
    to.sync_all()
}

/// Keep his database as it is, before `version` first opens it. He isn't
/// running, so a copy of the file and of its write-ahead log is whole; a
/// brain someone else runs on the same folder is found by asking Windows
/// for the database alone, which it then refuses.
fn back_up(home: &Path, version: &str) -> io::Result<()> {
    let marker = home.join(VERSION_FILE);
    let last = fs::read_to_string(&marker).unwrap_or_default();
    let last = last.trim();
    if last == version {
        return Ok(());
    }
    let database = home.join(DATABASE);
    if database.is_file() {
        let folder = home.join("backups");
        fs::create_dir_all(&folder)?;
        // The name comes from a file: only what a version is made of.
        let from: String = last.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-')).take(40).collect();
        let kept = folder.join(format!("fritz-{}.db", if from.is_empty() { "before" } else { &from }));
        let alone = fs::File::options().read(true).share_mode(0).open(&database)?;
        // Both are copied before either takes its name, so no copy is half
        // one; and an older copy's log is never left beside this one.
        let (part, part_log) = (folder.join("part"), folder.join("part-wal"));
        copy(&alone, &part)?;
        let logged = log_of(&database).is_file();
        if logged {
            copy(&fs::File::open(log_of(&database))?, &part_log)?;
        }
        match fs::remove_file(log_of(&kept)) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => {}
        }
        fs::rename(&part, &kept)?;
        if logged {
            fs::rename(&part_log, log_of(&kept))?;
        }
        prune(&folder)?;
    }
    crate::settings::write_atomic(&marker, version.as_bytes())
}

/// Leave the newest `BACKUPS_KEPT` copies.
fn prune(folder: &Path) -> io::Result<()> {
    let mut kept: Vec<_> = fs::read_dir(folder)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "db"))
        .filter_map(|p| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    kept.sort();
    let old = kept.len().saturating_sub(BACKUPS_KEPT);
    for (_, db) in &kept[..old] {
        let _ = fs::remove_file(log_of(db));
        fs::remove_file(db)?;
    }
    Ok(())
}

// ── How he is paired and started ──────────────────────────────────────────

/// What the desk and its brain know each other by, made at each start of
/// Fritz and never written down.
#[derive(Clone)]
struct Pairing {
    token: String,
    panel_password: String,
}

impl Pairing {
    fn new() -> Result<Self, String> {
        Ok(Self { token: secret()?, panel_password: secret()? })
    }
}

/// 32 bytes from Windows' own generator, in hex.
fn secret() -> Result<String, String> {
    use windows::Win32::Security::Cryptography::{BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG};
    let mut bytes = [0u8; 32];
    // SAFETY: `bytes` is a live buffer whose length the slice carries.
    let status = unsafe { BCryptGenRandom(None, &mut bytes, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
    if status.is_err() {
        return Err(format!("Windows gave no random numbers ({:#010x}).", status.0));
    }
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ports {
    /// The panel's server, which serves `/companion` too.
    panel: u16,
    metrics: u16,
}

/// Two ports nothing has now. Another program may take one before he does:
/// he then fails to start, and the next start picks two more.
fn free_ports() -> io::Result<Ports> {
    let (a, b) = (TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?, TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?);
    Ok(Ports { panel: a.local_addr()?.port(), metrics: b.local_addr()?.port() })
}

/// What he is let see of this PC's environment: Windows' own names, which
/// the commands he runs for the owner need too; how the network is reached;
/// and where Ollama is, as setup reads it.
const PASSED_ON: [&str; 34] = [
    "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "SYSTEMDRIVE", "TEMP", "TMP", "USERPROFILE", "USERNAME",
    "USERDOMAIN", "COMPUTERNAME", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
    "ALLUSERSPROFILE", "PUBLIC", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE",
    "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "OLLAMA_HOST",
];

/// His environment: what `PASSED_ON` names of `pc`'s, and what is set for
/// him, which wins over the same name in his .env.
fn environment(
    pc: impl IntoIterator<Item = (OsString, OsString)>,
    pack: &Pack,
    home: &Path,
    pairing: &Pairing,
    ports: Ports,
) -> Vec<(OsString, OsString)> {
    let mut his: Vec<(OsString, OsString)> = pc
        .into_iter()
        .filter(|(name, _)| PASSED_ON.iter().any(|p| name.eq_ignore_ascii_case(p)))
        .collect();
    let on = || OsString::from("true");
    for (name, value) in [
        ("FRITZ_HOME", home.into()),
        ("FRITZ_STOP_WITH_STDIN", on()),
        ("NLTK_DATA", pack.0.join("nltk_data").into()),
        ("AUTO_DOWNLOAD_NLTK", "false".into()),
        ("COMPANION_ENABLED", on()),
        ("COMPANION_TOKEN", OsString::from(&pairing.token)),
        ("ADMIN_PANEL_PASSWORD", OsString::from(&pairing.panel_password)),
        ("ADMIN_PANEL_PORT", ports.panel.to_string().into()),
        ("METRICS_PORT", ports.metrics.to_string().into()),
    ] {
        his.push((name.into(), value));
    }
    his
}

/// The command that runs him. `python.exe` and not `pythonw.exe`: without a
/// console he couldn't start a program of his own (lifeline.py).
fn command(pack: &Pack, home: &Path, env: Vec<(OsString, OsString)>) -> Command {
    let mut c = Command::new(pack.python());
    c.args(["-X", "utf8"]).arg(pack.entry()).current_dir(home).env_clear().envs(env);
    c
}

// ── What he prints ────────────────────────────────────────────────────────

/// Past this size his log is moved to `brain.log.old` and started afresh.
const LOG_CAP: u64 = 2 * 1024 * 1024;
/// His last lines, shown in Settings when he fails.
const LINES_KEPT: usize = 12;
const LINE_MAX_BYTES: usize = 400;

/// His last lines, put together from whatever pieces they come in.
#[derive(Default)]
struct LastLines {
    lines: VecDeque<String>,
    part: Vec<u8>,
}

impl LastLines {
    fn take(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if b == b'\n' {
                let line = String::from_utf8_lossy(&std::mem::take(&mut self.part)).trim_end().to_owned();
                self.keep(line);
            } else if self.part.len() < LINE_MAX_BYTES {
                self.part.push(b);
            }
        }
    }

    fn keep(&mut self, line: String) {
        if !line.is_empty() {
            self.lines.push_back(line);
            if self.lines.len() > LINES_KEPT {
                self.lines.pop_front();
            }
        }
    }

    /// Them all, with one he never ended.
    fn all(&self) -> Vec<String> {
        let part = String::from_utf8_lossy(&self.part).trim_end().to_owned();
        self.lines.iter().cloned().chain((!part.is_empty()).then_some(part)).collect()
    }
}

/// `logs\brain.log`, kept to a size. A log that can't be written is never
/// why he stops.
struct Log {
    path: PathBuf,
    file: Option<fs::File>,
    size: u64,
    cap: u64,
}

impl Log {
    fn open(home: &Path, cap: u64) -> Self {
        let folder = home.join("logs");
        let _ = fs::create_dir_all(&folder);
        let mut log = Self { path: folder.join("brain.log"), file: None, size: 0, cap };
        log.reopen();
        log
    }

    fn reopen(&mut self) {
        self.file = fs::OpenOptions::new().create(true).append(true).open(&self.path).ok();
        self.size = self.file.as_ref().and_then(|f| f.metadata().ok()).map_or(0, |m| m.len());
    }

    fn write(&mut self, bytes: &[u8]) {
        if self.size > self.cap {
            let _ = fs::rename(&self.path, self.path.with_extension("log.old"));
            self.reopen();
        }
        if let Some(f) = &mut self.file {
            if f.write_all(bytes).is_ok() {
                self.size += bytes.len() as u64;
            }
        }
    }
}

// ── His process ───────────────────────────────────────────────────────────

/// A Windows job that ends every process in it when its last handle closes:
/// this one, which no child is given.
struct Job(OwnedHandle);

impl Job {
    fn new() -> windows::core::Result<Self> {
        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        // SAFETY: an unnamed job with default security; the handle returned
        // is ours alone, and OwnedHandle closes it once.
        let job = unsafe { Self(OwnedHandle::from_raw_handle(CreateJobObjectW(None, None)?.0)) };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `limits` is the structure this class is set from, live for
        // the call, and its size is the one given.
        unsafe {
            SetInformationJobObject(
                job.handle(),
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )?;
        }
        Ok(job)
    }

    fn handle(&self) -> windows::Win32::Foundation::HANDLE {
        windows::Win32::Foundation::HANDLE(self.0.as_raw_handle())
    }

    /// Put `child` in, and with it every process it starts from now on.
    fn hold(&self, child: &std::process::Child) -> windows::core::Result<()> {
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;
        // SAFETY: both handles are open for the call.
        unsafe { AssignProcessToJobObject(self.handle(), windows::Win32::Foundation::HANDLE(child.as_raw_handle())) }
    }

    /// End every process in it, now.
    fn end(&self) {
        use windows::Win32::System::JobObjects::TerminateJobObject;
        // SAFETY: the handle is open for the call.
        if let Err(e) = unsafe { TerminateJobObject(self.handle(), 1) } {
            tracing::warn!(error = %e, "his brain couldn't be ended");
        }
    }
}

/// How often his port is tried while he starts, and how long each try has.
const KNOCK: Duration = Duration::from_millis(250);
/// How long the last of what he printed is waited for once he has ended.
const LAST_WORDS: Duration = Duration::from_secs(2);

/// A brain that was started. Dropped, its job ends whatever is left of it.
struct Running {
    input: Option<ChildStdin>,
    job: Job,
    /// Hears nothing, but closes once all he printed has been read.
    read: Receiver<()>,
}

/// What the supervisor is told; `From` names which start it is about.
enum Message {
    Owner(Event),
    From(u64, Event),
    /// No one asks any more: end, and his brain with it.
    Over,
}

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Start `command` hidden, in a job of its own, with its output into `log`
/// and `last`; say over `tell` when `port` answers and when it ends.
fn start(
    mut command: Command,
    port: u16,
    mut log: Log,
    last: Arc<Mutex<LastLines>>,
    run: u64,
    tell: &Sender<Message>,
) -> Result<Running, String> {
    let job = Job::new().map_err(|e| format!("Windows gave no job for it: {e}"))?;
    let no_pipe = |e| format!("Windows gave no pipe for it: {e}");
    let (mut output, his) = io::pipe().map_err(no_pipe)?;
    let also_his = his.try_clone().map_err(no_pipe)?;
    command.stdin(Stdio::piped()).stdout(his).stderr(also_his).creation_flags(CREATE_NO_WINDOW);
    let mut child = command.spawn().map_err(|e| format!("It couldn't be started: {e}"))?;
    // It holds the pipe's other end, which must close when he does.
    drop(command);
    if let Err(e) = job.hold(&child) {
        let _ = child.kill();
        return Err(format!("It couldn't be put in its job: {e}"));
    }
    let input = child.stdin.take();
    // Once he has gone his port isn't tried any more.
    let gone = Arc::new(AtomicBool::new(false));
    let (reading, read) = mpsc::channel();
    let threads = [
        thread::Builder::new().name("brain-log".into()).spawn(move || {
            let _reading: Sender<()> = reading;
            let mut block = [0u8; 8192];
            while let Ok(n @ 1..) = output.read(&mut block) {
                log.write(&block[..n]);
                lock(&last).take(&block[..n]);
            }
        }),
        thread::Builder::new().name("brain-knock".into()).spawn({
            let (gone, tell) = (gone.clone(), tell.clone());
            move || {
                let at = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
                while !gone.load(Ordering::SeqCst) {
                    if TcpStream::connect_timeout(&at, KNOCK).is_ok() {
                        let _ = tell.send(Message::From(run, Event::Answered));
                        return;
                    }
                    thread::sleep(KNOCK);
                }
            }
        }),
        thread::Builder::new().name("brain-wait".into()).spawn({
            let (gone, tell) = (gone.clone(), tell.clone());
            move || {
                let status = child.wait().ok().and_then(|s| s.code());
                gone.store(true, Ordering::SeqCst);
                let _ = tell.send(Message::From(run, Event::Exited(status)));
            }
        }),
    ];
    if let Some(e) = threads.into_iter().find_map(Result::err) {
        gone.store(true, Ordering::SeqCst);
        return Err(format!("It couldn't be watched: {e}"));
    }
    Ok(Running { input, job, read })
}

// ── The supervisor ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Standing {
    Off,
    Starting,
    Running,
    Waiting,
    Stopping,
    Failed,
}

/// How his brain stands, for Settings › Brain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    /// This Fritz carries a brain to run.
    pub available: bool,
    /// The owner has him run it.
    pub hosted: bool,
    pub state: Standing,
    /// Why he failed, while he waits to be started again or isn't to be.
    pub why: Option<String>,
    /// Seconds until he is started again, as this was said.
    pub retry_in: Option<u64>,
    /// The last he printed, when he has failed for good.
    pub lines: Vec<String>,
    /// Where he answers, while `hosted`.
    pub url: Option<String>,
}

impl Status {
    fn of(machine: &Machine, available: bool, hosted: bool, lines: Vec<String>, url: Option<String>, now: Instant) -> Self {
        let (state, retry_in) = match machine.state {
            State::Off => (Standing::Off, None),
            State::Starting { .. } => (Standing::Starting, None),
            State::Running => (Standing::Running, None),
            State::Stopping { .. } => (Standing::Stopping, None),
            State::Waiting { until } => (Standing::Waiting, Some(until.saturating_duration_since(now).as_secs().max(1))),
            State::Failed => (Standing::Failed, None),
        };
        Self { available, hosted, state, why: machine.why.clone(), retry_in, lines, url }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a start needs: the command, the port it will answer at, and where
/// its output goes. Made anew each time.
type Prepare = Box<dyn FnMut() -> Result<(Command, u16, Log), String> + Send>;

struct Shared {
    status: Mutex<Status>,
    changed: Condvar,
}

/// The one way to the supervisor.
struct Host {
    tell: Sender<Message>,
    shared: Arc<Shared>,
}

/// Only a test drops one: the desk's is his for as long as he runs.
impl Drop for Host {
    fn drop(&mut self) {
        let _ = self.tell.send(Message::Over);
    }
}

impl Host {
    /// Start the supervisor, with his brain off. `heard` hears each change
    /// of how he stands, on the supervisor's thread.
    fn new(
        available: bool,
        waits: Waits,
        mut prepare: Prepare,
        url: impl Fn() -> Option<String> + Send + 'static,
        heard: impl Fn(&Status) + Send + 'static,
    ) -> io::Result<Self> {
        let mut machine = Machine::new(waits);
        let first = Status::of(&machine, available, false, Vec::new(), None, Instant::now());
        let shared = Arc::new(Shared { status: Mutex::new(first), changed: Condvar::new() });
        let (tell, messages) = mpsc::channel();
        let (theirs, tell_me) = (shared.clone(), tell.clone());
        thread::Builder::new().name("brain-host".into()).spawn(move || {
            let mut running: Option<Running> = None;
            let last = Arc::new(Mutex::new(LastLines::default()));
            let (mut run, mut hosted) = (0u64, false);
            loop {
                let message = match machine.deadline() {
                    None => messages.recv().unwrap_or(Message::Over),
                    Some(t) => match messages.recv_timeout(t.saturating_duration_since(Instant::now())) {
                        Ok(m) => m,
                        Err(RecvTimeoutError::Timeout) => Message::Owner(Event::Tick),
                        Err(RecvTimeoutError::Disconnected) => Message::Over,
                    },
                };
                let mut next = match message {
                    Message::Over => return,
                    // About a start that is over and done with.
                    Message::From(of, _) if of != run => continue,
                    Message::Owner(e) | Message::From(_, e) => Some(e),
                };
                while let Some(event) = next.take() {
                    match &event {
                        Event::Want(on) => hosted = *on,
                        Event::Exited(_) => {
                            // Whatever he left running goes first: all he
                            // printed is there to read only then.
                            if let Some(Running { job, read, .. }) = running.take() {
                                drop(job);
                                let _ = read.recv_timeout(LAST_WORDS);
                            }
                        }
                        _ => {}
                    }
                    let act = machine.on(event, Instant::now());
                    let lines = if machine.state == State::Failed { lock(&last).all() } else { Vec::new() };
                    let now = Status::of(&machine, available, hosted, lines, url().filter(|_| hosted), Instant::now());
                    let news = *lock(&theirs.status) != now;
                    if news {
                        *lock(&theirs.status) = now.clone();
                        theirs.changed.notify_all();
                        heard(&now);
                    }
                    match act {
                        Some(Do::Start) => {
                            run += 1;
                            *lock(&last) = LastLines::default();
                            match prepare().and_then(|(c, port, log)| start(c, port, log, last.clone(), run, &tell_me)) {
                                Ok(r) => running = Some(r),
                                Err(why) => next = Some(Event::Unstartable(why)),
                            }
                        }
                        Some(Do::CloseInput) => {
                            if let Some(r) = &mut running {
                                r.input = None;
                            }
                        }
                        Some(Do::Kill) => {
                            if let Some(r) = &running {
                                r.job.end();
                            }
                        }
                        None => {}
                    }
                }
            }
        })?;
        Ok(Self { tell, shared })
    }

    fn ask(&self, event: Event) {
        let _ = self.tell.send(Message::Owner(event));
    }

    fn status(&self) -> Status {
        lock(&self.shared.status).clone()
    }

    /// Wait until he stands as `is` has it, for at most `most`; whether he
    /// came to.
    fn wait_until(&self, most: Duration, is: impl Fn(&Status) -> bool) -> bool {
        let status = lock(&self.shared.status);
        let waited = self.shared.changed.wait_timeout_while(status, most, |s| !is(s));
        !waited.unwrap_or_else(PoisonError::into_inner).1.timed_out()
    }
}

// ── The desk's own ────────────────────────────────────────────────────────

/// Why there is nothing to run, for a window that asks for it.
const NO_PACK: &str = "This Fritz came without a brain to run: connect him to one you run yourself.";

/// The brain this desk can run.
struct Desk {
    host: Host,
    token: String,
    ports: Arc<Mutex<Ports>>,
}

fn url(ports: Ports) -> String {
    format!("ws://127.0.0.1:{}/companion", ports.panel)
}

impl Desk {
    fn new(pack: Pack, home: PathBuf, version: String, heard: impl Fn(&Status) + Send + 'static) -> Result<Self, String> {
        let pairing = Pairing::new()?;
        let no_ports = |e| format!("Windows gave no port for it: {e}");
        let ports = Arc::new(Mutex::new(free_ports().map_err(no_ports)?));
        let token = pairing.token.clone();
        let (his, shown) = (ports.clone(), ports.clone());
        let prepare: Prepare = Box::new(move || {
            let client_id = crate::settings::peek(|s| s.brain.client_id.clone());
            furnish(&home, &client_id).map_err(|e| format!("Its folder couldn't be made: {e}"))?;
            back_up(&home, &version).map_err(|e| format!("Its database couldn't be backed up for this version: {e}"))?;
            let now = free_ports().map_err(no_ports)?;
            *lock(&his) = now;
            let env = environment(std::env::vars_os(), &pack, &home, &pairing, now);
            Ok((command(&pack, &home, env), now.panel, Log::open(&home, LOG_CAP)))
        });
        let host = Host::new(true, WAITS, prepare, move || Some(url(*lock(&shown))), heard).map_err(|e| e.to_string())?;
        Ok(Self { host, token, ports })
    }
}

static DESK: OnceLock<Desk> = OnceLock::new();

/// At start, before a window can ask what to connect with: find the brain
/// beside him, and run it if the owner has him do so. `heard` hears each
/// change of how it stands, on a thread of its own.
pub fn init(version: String, heard: impl Fn(&Status) + Send + 'static) {
    let exe = std::env::current_exe().ok();
    let Some(pack) = Pack::find(exe.as_deref(), cfg!(debug_assertions), std::env::var_os(PACK_ENV)) else {
        tracing::info!("his brain: none beside him to run");
        return;
    };
    let told = move |s: &Status| {
        match &s.why {
            Some(why) => tracing::warn!(state = ?s.state, "his brain: {why}"),
            None => tracing::info!(state = ?s.state, "his brain"),
        }
        heard(s);
    };
    match Desk::new(pack, home(), version, told) {
        Ok(desk) => {
            let desk = DESK.get_or_init(|| desk);
            if wanted() {
                desk.host.ask(Event::Want(true));
            }
        }
        Err(e) => tracing::warn!("his brain can't be run here: {e}"),
    }
}

fn wanted() -> bool {
    crate::settings::peek(|s| s.brain.hosted)
}

/// The brain the desk runs, when the owner has it do so and there is one.
fn hosted() -> Option<&'static Desk> {
    DESK.get().filter(|_| wanted())
}

/// Whether the desk runs his brain, and so knows how to reach it.
pub fn hosting() -> bool {
    hosted().is_some()
}

/// Where his brain answers and the token it takes, when the desk runs it.
/// For the avatar's page alone.
pub fn connection() -> Option<(String, String)> {
    hosted().map(|d| (url(*lock(&d.ports)), d.token.clone()))
}

/// How his brain stands, for Settings › Brain.
pub fn status() -> Status {
    DESK.get().map_or_else(
        || Status::of(&Machine::new(WAITS), false, false, Vec::new(), None, Instant::now()),
        |d| d.host.status(),
    )
}

/// Have the desk run his brain, or leave it to the owner. What comes of it
/// is heard as `init` was told.
pub fn set_hosted(on: bool) -> Result<(), String> {
    let desk = DESK.get().ok_or(NO_PACK)?;
    // Asked while the settings are held, so what he is asked last is what
    // is saved last.
    crate::settings::update(|s| {
        s.brain.hosted = on;
        desk.host.ask(Event::Want(on));
    });
    Ok(())
}

/// The owner's Restart: he reads his settings again, and what failed before
/// counts no more.
pub fn restart() -> Result<(), String> {
    hosted().ok_or(NO_PACK)?.host.ask(Event::Restart);
    Ok(())
}

/// Where what he prints is kept.
pub fn log_dir() -> PathBuf {
    home().join("logs")
}

/// Whether there is a brain to see out before Fritz goes.
pub fn is_up() -> bool {
    DESK.get().is_some_and(|d| d.host.status().state != Standing::Off)
}

/// As Fritz quits, off the main thread: stop his brain, and wait until it
/// has gone. The setting stays as it is.
pub fn see_out() {
    if let Some(d) = DESK.get() {
        d.host.ask(Event::Want(false));
        if !d.host.wait_until(WAITS.stop + Duration::from_secs(5), |s| s.state == Standing::Off) {
            tracing::warn!("his brain hadn't stopped as Fritz quit: the job ends it");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    const S: Duration = Duration::from_secs(1);

    /// A machine and the clock it is moved along by.
    struct Told {
        m: Machine,
        now: Instant,
    }

    impl Told {
        fn new() -> Self {
            Self { m: Machine::new(WAITS), now: Instant::now() }
        }

        fn on(&mut self, event: Event) -> Option<Do> {
            self.m.on(event, self.now)
        }

        fn after(&mut self, wait: Duration, event: Event) -> Option<Do> {
            self.now += wait;
            self.on(event)
        }

        fn up() -> Self {
            let mut t = Self::new();
            assert_eq!(t.on(Event::Want(true)), Some(Do::Start));
            assert_eq!(t.after(3 * S, Event::Answered), None);
            assert_eq!(t.m.state, State::Running);
            t
        }
    }

    #[test]
    fn he_is_started_and_stopped_as_the_owner_has_it() {
        let mut t = Told::new();
        assert_eq!(t.m.deadline(), None, "nothing to wake for");
        assert_eq!(t.on(Event::Want(false)), None);
        assert_eq!(t.on(Event::Restart), None, "nothing to restart");
        assert_eq!(t.m.state, State::Off);
        let mut t = Told::up();
        assert_eq!(t.m.deadline(), None);
        assert_eq!(t.on(Event::Want(true)), None, "he runs already");
        assert_eq!(t.on(Event::Want(false)), Some(Do::CloseInput));
        assert_eq!(t.after(S, Event::Exited(Some(0))), None);
        assert_eq!((t.m.state, &t.m.why), (State::Off, &None), "asked to stop, he didn't fail");
    }

    #[test]
    fn one_that_doesnt_stop_is_ended_after_ten_seconds() {
        let mut t = Told::up();
        t.on(Event::Want(false));
        assert_eq!(t.m.deadline(), Some(t.now + 10 * S));
        assert_eq!(t.after(9 * S, Event::Tick), None);
        assert_eq!(t.after(S, Event::Tick), Some(Do::Kill));
        assert_eq!(t.m.deadline(), None, "ended once");
        assert_eq!(t.on(Event::Tick), None);
        t.on(Event::Exited(Some(1)));
        assert_eq!(t.m.state, State::Off);
    }

    /// The owner changes his mind while he stops: the last word counts.
    #[test]
    fn asked_for_again_while_he_stops_he_starts_after() {
        let mut t = Told::up();
        t.on(Event::Want(false));
        assert_eq!(t.on(Event::Want(true)), None, "not two at once");
        assert_eq!(t.m.deadline(), Some(t.now + 10 * S), "still ended if he doesn't stop");
        assert_eq!(t.on(Event::Exited(Some(0))), Some(Do::Start));
        let mut t = Told::up();
        assert_eq!(t.on(Event::Restart), Some(Do::CloseInput));
        assert_eq!(t.on(Event::Want(false)), None);
        assert_eq!(t.on(Event::Exited(Some(0))), None);
        assert_eq!(t.m.state, State::Off);
        let mut t = Told::up();
        t.on(Event::Restart);
        assert_eq!(t.after(10 * S, Event::Tick), Some(Do::Kill));
        assert_eq!(t.on(Event::Exited(Some(1))), Some(Do::Start), "ended, he starts anew all the same");
    }

    /// Each wait is longer, and the fifth failure in ten minutes is the
    /// last.
    #[test]
    fn he_is_started_again_until_five_failures() {
        let mut t = Told::up();
        for wait in [2, 5, 15, 30] {
            assert_eq!(t.after(S, Event::Exited(Some(9))), None);
            assert_eq!(t.m.state, State::Waiting { until: t.now + wait * S });
            assert_eq!(t.m.why.as_deref(), Some("It stopped by itself (status 9)."));
            assert_eq!(t.m.deadline(), Some(t.now + wait * S));
            assert_eq!(t.after((wait - 1) * S, Event::Tick), None);
            assert_eq!(t.after(S, Event::Tick), Some(Do::Start));
            assert!(t.m.why.is_some(), "said until he answers");
            t.after(S, Event::Answered);
            assert_eq!(t.m.why, None);
        }
        assert_eq!(t.after(S, Event::Exited(None)), None);
        assert_eq!((t.m.state, t.m.deadline()), (State::Failed, None));
        let why = t.m.why.clone().unwrap();
        assert!(why.starts_with("It stopped by itself. It has failed 5 times"), "{why}");
        // The owner's Restart, and his asking for him again, start afresh.
        for ask in [Event::Restart, Event::Want(true)] {
            let m = Machine {
                state: State::Failed,
                waits: WAITS,
                failures: t.m.failures.clone(),
                why: Some(why.clone()),
            };
            let mut again = Told { m, now: t.now };
            assert_eq!(again.on(ask), Some(Do::Start));
            assert_eq!(again.m.why, None);
            again.on(Event::Exited(Some(9)));
            assert_eq!(again.m.state, State::Waiting { until: again.now + 2 * S }, "the count starts over");
        }
        assert_eq!(t.on(Event::Want(false)), None);
        assert_eq!((t.m.state, &t.m.why), (State::Off, &None));
    }

    #[test]
    fn failures_long_ago_dont_count() {
        let mut t = Told::up();
        for _ in 0..20 {
            assert_eq!(t.after(200 * S, Event::Exited(Some(9))), None);
            assert!(matches!(t.m.state, State::Waiting { .. }));
            t.after(30 * S, Event::Tick);
            t.on(Event::Answered);
        }
        assert!(t.m.failures.len() <= 3);
    }

    /// A port that never answers is a failure too, ended by the desk, and
    /// five of them fit in the window: he isn't started for ever.
    #[test]
    fn one_that_never_answers_is_given_up_too() {
        let mut t = Told::new();
        t.on(Event::Want(true));
        for n in 1..=5 {
            assert_eq!(t.m.deadline(), Some(t.now + WAITS.start));
            assert_eq!(t.after(119 * S, Event::Tick), None);
            assert_eq!(t.after(S, Event::Tick), Some(Do::Kill));
            assert_eq!(t.on(Event::Answered), None);
            assert!(matches!(t.m.state, State::Starting { until: None }), "too late");
            t.on(Event::Exited(Some(1)));
            assert!(t.m.why.as_deref().unwrap().starts_with(NEVER_ANSWERED));
            if n < 5 {
                t.now = t.m.deadline().unwrap();
                assert_eq!(t.on(Event::Tick), Some(Do::Start));
            }
        }
        assert_eq!(t.m.state, State::Failed);
    }

    /// Discord's refusals are a setting to change (main_discord.py's own
    /// exit statuses): starting him again can't mend them.
    #[test]
    fn a_refusal_of_discords_isnt_tried_again() {
        for (status, says) in [
            (EXIT_TOKEN_REFUSED, "Discord refused his bot's token."),
            (EXIT_INTENT_OFF, "Discord says his bot's Message Content Intent is off."),
        ] {
            let mut t = Told::up();
            t.on(Event::Exited(Some(status)));
            assert_eq!(t.m.state, State::Failed);
            assert_eq!(t.m.why.as_deref(), Some(says));
        }
        let main = include_str!("../../../main_discord.py");
        for said in ["EXIT_TOKEN_REFUSED = 3", "EXIT_INTENT_OFF = 4"] {
            assert!(main.lines().any(|l| l == said), "{said}");
        }
        assert_eq!((EXIT_TOKEN_REFUSED, EXIT_INTENT_OFF), (3, 4));
    }

    #[test]
    fn one_that_cant_be_started_is_a_failure() {
        let mut t = Told::new();
        t.on(Event::Want(true));
        assert_eq!(t.on(Event::Unstartable("No such file.".into())), None);
        assert_eq!(t.m.state, State::Waiting { until: t.now + 2 * S });
        assert_eq!(t.m.why.as_deref(), Some("No such file."));
        assert_eq!(t.on(Event::Restart), Some(Do::Start), "the owner needn't wait");
        assert!(t.m.failures.is_empty());
        t.on(Event::Unstartable("No such file.".into()));
        t.on(Event::Want(false));
        assert_eq!(t.m.state, State::Off);
        assert_eq!(t.after(60 * S, Event::Tick), None, "and stays so");
    }

    // ── Files ─────────────────────────────────────────────────────────────

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fritz-brain-host-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn put(path: &Path, text: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    #[test]
    fn the_pack_is_beside_the_exe_or_where_a_debug_build_is_told() {
        let d = folder("pack");
        let exe = d.join("mister-fritz-desktop.exe");
        assert_eq!(Pack::find(Some(&exe), true, None), None, "none there");
        put(&d.join(r"brain\python\python.exe"), "");
        assert_eq!(Pack::find(Some(&exe), true, None), None, "half a pack is none");
        put(&d.join(r"brain\app\main_local.py"), "");
        let beside = Some(Pack(d.join("brain")));
        assert_eq!(Pack::find(Some(&exe), false, None), beside);
        let other = d.join("other");
        put(&other.join(r"python\python.exe"), "");
        put(&other.join(r"app\main_local.py"), "");
        let named = || Some(other.clone().into_os_string());
        assert_eq!(Pack::find(Some(&exe), true, named()), Some(Pack(other.clone())));
        assert_eq!(Pack::find(Some(&exe), false, named()), beside, "a release build isn't told");
        assert_eq!(Pack::find(None, false, None), None);
    }

    #[test]
    fn his_folder_is_made_with_settings_he_can_start_with() {
        let home = folder("home").join("a").join("brain");
        furnish(&home, "nick-pc").unwrap();
        let env = home.join(".env");
        let text = fs::read_to_string(&env).unwrap();
        let set: Vec<&str> = text.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).collect();
        assert_eq!(set, ["ROOT_USER=desktop-nick-pc"]);
        // The owner's own from then on.
        fs::write(&env, "ROOT_USER=me\n").unwrap();
        furnish(&home, "nick-pc").unwrap();
        assert_eq!(fs::read_to_string(&env).unwrap(), "ROOT_USER=me\n");
    }

    fn backups(home: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(home.join("backups"))
            .map(|d| d.map(|e| e.unwrap().file_name().into_string().unwrap()).collect())
            .unwrap_or_default();
        names.sort();
        names
    }

    #[test]
    fn his_database_is_kept_before_each_new_version() {
        let home = folder("backups");
        let (db, wal) = (home.join(DATABASE), home.join("fritz.db-wal"));
        let kept = |name: &str| fs::read_to_string(home.join("backups").join(name)).unwrap();
        back_up(&home, "0.1.0").unwrap();
        assert!(backups(&home).is_empty(), "nothing to keep yet");
        put(&db, "one");
        put(&wal, "one, going on");
        back_up(&home, "0.1.0").unwrap();
        assert!(backups(&home).is_empty(), "the same version");
        back_up(&home, "0.2.0").unwrap();
        assert_eq!(backups(&home), ["fritz-0.1.0.db", "fritz-0.1.0.db-wal"]);
        assert_eq!((kept("fritz-0.1.0.db"), kept("fritz-0.1.0.db-wal")), ("one".into(), "one, going on".into()));
        back_up(&home, "0.2.0").unwrap();
        assert_eq!(backups(&home).len(), 2, "once for each version");
        // Back to the old version and on again: that copy is replaced, and
        // the log that went with it goes.
        back_up(&home, "0.1.0").unwrap();
        put(&db, "two");
        fs::remove_file(&wal).unwrap();
        back_up(&home, "0.2.0").unwrap();
        assert_eq!(backups(&home), ["fritz-0.1.0.db", "fritz-0.2.0.db", "fritz-0.2.0.db-wal"]);
        assert_eq!(kept("fritz-0.1.0.db"), "two");
        // The last three, whatever order their names come in; a log goes
        // with its copy.
        put(&home.join(r"backups\fritz-0.1.0.db-wal"), "its log");
        for next in ["0.10.0", "0.9.0", "1.0.0"] {
            thread::sleep(Duration::from_millis(20));
            back_up(&home, next).unwrap();
        }
        assert_eq!(backups(&home), ["fritz-0.10.0.db", "fritz-0.2.0.db", "fritz-0.9.0.db"]);
        // What the marker holds can't name a file elsewhere.
        put(&home.join(VERSION_FILE), r"..\..\evil");
        back_up(&home, "1.1.0").unwrap();
        assert!(backups(&home).contains(&"fritz-....evil.db".to_owned()), "{:?}", backups(&home));
        put(&home.join(VERSION_FILE), "\n");
        back_up(&home, "1.2.0").unwrap();
        assert!(backups(&home).contains(&"fritz-before.db".to_owned()));
    }

    /// A copy that couldn't be made isn't taken for one: the next start
    /// tries again.
    #[test]
    fn a_backup_that_fails_is_tried_again() {
        let home = folder("nobackup");
        put(&home.join(DATABASE), "one");
        put(&home.join("backups"), "a file where the folder goes");
        assert!(back_up(&home, "0.1.0").is_err());
        assert!(!home.join(VERSION_FILE).exists());
    }

    /// Nor is one made while another brain has the database open: it could
    /// be torn. That one isn't disturbed, and nothing is kept or marked.
    #[test]
    fn a_database_in_use_isnt_copied() {
        let home = folder("inuse");
        put(&home.join(DATABASE), "one");
        let theirs = fs::File::options().read(true).write(true).open(home.join(DATABASE)).unwrap();
        assert!(back_up(&home, "0.1.0").is_err());
        assert!(backups(&home).is_empty() && !home.join(VERSION_FILE).exists());
        drop(theirs);
        back_up(&home, "0.1.0").unwrap();
        assert_eq!(backups(&home), ["fritz-before.db"]);
    }

    #[test]
    fn his_log_is_kept_to_a_size() {
        let home = folder("log");
        let (now, old) = (home.join(r"logs\brain.log"), home.join(r"logs\brain.log.old"));
        let mut log = Log::open(&home, 10);
        log.write(b"0123456789");
        log.write(b"a");
        assert!(!old.exists(), "at its size, not past it");
        log.write(b"b");
        assert_eq!((fs::read(&old).unwrap(), fs::read(&now).unwrap()), (b"0123456789a".to_vec(), b"b".to_vec()));
        drop(log);
        // The next start goes on where this one stopped.
        let mut log = Log::open(&home, 10);
        log.write(b"cccccccccc");
        log.write(b"d");
        assert_eq!((fs::read(&old).unwrap(), fs::read(&now).unwrap()), (b"bcccccccccc".to_vec(), b"d".to_vec()));
    }

    #[test]
    fn his_last_lines_are_put_together() {
        let mut last = LastLines::default();
        for piece in [&b"one\r\ntw"[..], b"o\r\n\r\n", "thr\u{e9}".as_bytes(), b"e"] {
            last.take(piece);
        }
        assert_eq!(last.all(), ["one", "two", "thr\u{e9}e"]);
        last.take(b"\n");
        assert_eq!(last.all().len(), 3);
        for n in 0..LINES_KEPT {
            last.take(format!("{n}{}\n", "x".repeat(1000)).as_bytes());
        }
        let all = last.all();
        assert_eq!(all.len(), LINES_KEPT);
        assert!(all[0].starts_with("0x") && all.iter().all(|l| l.len() == LINE_MAX_BYTES));
    }

    // ── How he is started ─────────────────────────────────────────────────

    fn pairing() -> Pairing {
        Pairing { token: "the-token".into(), panel_password: "the-password".into() }
    }

    #[test]
    fn he_sees_only_what_is_meant_for_him() {
        let pc = [
            ("Path", r"C:\Windows"),
            ("SystemRoot", r"C:\Windows"),
            ("https_proxy", "http://proxy:8080"),
            ("OLLAMA_HOST", "127.0.0.1:11500"),
            ("PYTHONPATH", r"C:\theirs"),
            ("PYTHONSTARTUP", "x.py"),
            ("LANGSMITH_TRACING", "true"),
            ("LANGCHAIN_API_KEY", "k"),
            ("CHROMA_SERVER_HOST", "elsewhere"),
            ("GW_API_KEY", "k"),
            ("DISCORD_BOT_TOKEN", "another bot's"),
            ("FRITZ_HOME", r"C:\elsewhere"),
            ("COMPANION_TOKEN", "another"),
        ];
        let env = environment(
            pc.map(|(a, b)| (a.into(), b.into())),
            &Pack(r"C:\p".into()),
            Path::new(r"C:\h"),
            &pairing(),
            Ports { panel: 5001, metrics: 5002 },
        );
        let env: Vec<(&str, &str)> = env.iter().map(|(a, b)| (a.to_str().unwrap(), b.to_str().unwrap())).collect();
        let want = [
            ("Path", r"C:\Windows"),
            ("SystemRoot", r"C:\Windows"),
            ("https_proxy", "http://proxy:8080"),
            ("OLLAMA_HOST", "127.0.0.1:11500"),
            ("FRITZ_HOME", r"C:\h"),
            ("FRITZ_STOP_WITH_STDIN", "true"),
            ("NLTK_DATA", r"C:\p\nltk_data"),
            ("AUTO_DOWNLOAD_NLTK", "false"),
            ("COMPANION_ENABLED", "true"),
            ("COMPANION_TOKEN", "the-token"),
            ("ADMIN_PANEL_PASSWORD", "the-password"),
            ("ADMIN_PANEL_PORT", "5001"),
            ("METRICS_PORT", "5002"),
        ];
        assert_eq!(env, want);
    }

    /// The commands he runs for the owner are given these names of his
    /// (fritz_utils.py's list for Windows): each must reach him first.
    #[test]
    fn what_his_commands_need_reaches_him() {
        let utils = include_str!("../../../fritz_utils.py");
        let at = utils.find("_DEFAULT_EXEC_ENV_PASSTHROUGH_NT = (").expect("the list");
        let list = &utils[at..];
        let list = &list[list.find('(').unwrap()..list.find(')').unwrap()];
        let names: Vec<&str> = list.split('"').skip(1).step_by(2).flat_map(|n| n.split(',')).filter(|n| !n.is_empty()).collect();
        assert!(names.len() > 10, "{names:?}");
        for name in names {
            assert!(PASSED_ON.contains(&name), "{name}");
        }
    }

    /// What he is paired with is in no file and on no command line.
    #[test]
    fn his_command_says_nothing_secret() {
        let (pack, home) = (Pack(r"C:\p".into()), Path::new(r"C:\h"));
        let env = environment([("PATH".into(), "x".into())], &pack, home, &pairing(), Ports { panel: 1, metrics: 2 });
        let c = command(&pack, home, env);
        assert_eq!(c.get_program(), OsStr::new(r"C:\p\python\python.exe"));
        assert_eq!(c.get_args().collect::<Vec<_>>(), ["-X", "utf8", r"C:\p\app\main_local.py"]);
        assert_eq!(c.get_current_dir(), Some(home));
    }

    #[test]
    fn each_pairing_is_its_own() {
        let (a, b) = (Pairing::new().unwrap(), Pairing::new().unwrap());
        let all = [&a.token, &a.panel_password, &b.token, &b.panel_password];
        for s in all {
            assert!(s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
            assert_eq!(all.iter().filter(|t| **t == s).count(), 1);
            assert_eq!(crate::companion::token_from(s).as_deref(), Ok(s.as_str()), "a token as any is");
        }
        let p = free_ports().unwrap();
        assert!(p.panel != p.metrics && p.panel > 1023 && p.metrics > 1023);
        assert_eq!(crate::settings::brain_url_problem(&url(p)), None);
    }

    // ── A real child ──────────────────────────────────────────────────────

    const ROLE: &str = "FRITZ_TEST_BRAIN_ROLE";
    const PORT: &str = "FRITZ_TEST_BRAIN_PORT";
    const CHILD: [&str; 3] = ["brain_host::tests::a_childs_part", "--exact", "--nocapture"];

    /// Not a test: what this test program does when it is started as his
    /// brain. Run as a test, it has no role and does nothing.
    #[test]
    fn a_childs_part() {
        let Ok(role) = std::env::var(ROLE) else { return };
        println!("I am {role}");
        // Answered for as long as it lives: one that takes no one in stops
        // answering by itself once enough have knocked.
        let answer = || {
            let port: u16 = std::env::var(PORT).unwrap().parse().unwrap();
            let port = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap();
            thread::spawn(move || port.incoming().for_each(drop));
        };
        let until_asked = || io::copy(&mut io::stdin(), &mut io::sink()).unwrap();
        let sleep = || thread::sleep(Duration::from_secs(60));
        match role.as_str() {
            "good" => {
                answer();
                until_asked();
                eprintln!("he said goodbye");
            }
            "deaf" => {
                answer();
                sleep();
            }
            "silent" => sleep(),
            // Its child has the port, and outlives it if it may.
            "parent" => {
                let _child = Command::new(std::env::current_exe().unwrap())
                    .args(CHILD)
                    .env(ROLE, "deaf")
                    .creation_flags(CREATE_NO_WINDOW)
                    .spawn()
                    .unwrap();
                until_asked();
            }
            _ => {
                eprintln!("no good at all");
                std::process::exit(9);
            }
        }
        std::process::exit(0);
    }

    const LONG: Duration = Duration::from_secs(60);
    const QUICK: Waits = Waits { stop: LONG, start: LONG, again: [Duration::from_millis(20); 4], window: WAITS.window };

    /// A host whose brain is this test program, in `role`.
    struct Played {
        host: Host,
        home: PathBuf,
        port: Arc<Mutex<u16>>,
        /// How he stood, each time that changed.
        seen: Arc<Mutex<Vec<Standing>>>,
    }

    impl Played {
        fn new(role: &'static str, test: &str, waits: Waits) -> Self {
            let home = folder(test);
            let (port, seen) = (Arc::new(Mutex::new(0)), Arc::new(Mutex::new(Vec::new())));
            let (logs, its) = (home.clone(), port.clone());
            let prepare: Prepare = Box::new(move || {
                let free = free_ports().unwrap().panel;
                *lock(&its) = free;
                let mut c = Command::new(std::env::current_exe().unwrap());
                c.args(CHILD).env(ROLE, role).env(PORT, free.to_string());
                Ok((c, free, Log::open(&logs, LOG_CAP)))
            });
            let (shown, saw) = (port.clone(), seen.clone());
            let url = move || Some(format!("port {}", lock(&shown)));
            let host = Host::new(true, waits, prepare, url, move |s| lock(&saw).push(s.state)).unwrap();
            Self { host, home, port, seen }
        }

        fn comes_to(&self, state: Standing) {
            assert!(self.host.wait_until(LONG, |s| s.state == state), "{state:?}: {:?}", self.host.status());
        }

        fn answers(&self) -> bool {
            answers(*lock(&self.port))
        }

        /// How he stood, all told: the last is told just after it is so.
        fn stood<const N: usize>(&self, want: [Standing; N]) {
            let until = Instant::now() + LONG;
            while lock(&self.seen).len() < N && Instant::now() < until {
                thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(*lock(&self.seen), want);
        }
    }

    fn answers(port: u16) -> bool {
        TcpStream::connect_timeout(&SocketAddr::from((Ipv4Addr::LOCALHOST, port)), KNOCK).is_ok()
    }

    /// Whether `port` comes to answer no more: Windows ends what was in a
    /// job in its own time.
    fn gone(port: u16) -> bool {
        let until = Instant::now() + LONG / 2;
        while answers(port) && Instant::now() < until {
            thread::sleep(Duration::from_millis(50));
        }
        !answers(port)
    }

    #[test]
    fn he_runs_until_he_is_asked_to_stop() {
        let p = Played::new("good", "good", QUICK);
        let stands = || (p.host.status().state, p.host.status().hosted, p.host.status().url);
        assert_eq!(stands(), (Standing::Off, false, None));
        p.host.ask(Event::Want(true));
        p.comes_to(Standing::Running);
        assert_eq!(stands(), (Standing::Running, true, Some(format!("port {}", lock(&p.port)))));
        assert!(p.answers());
        // Word of a start before this one is no news of this one.
        p.host.tell.send(Message::From(0, Event::Exited(Some(1)))).unwrap();
        p.host.ask(Event::Want(false));
        p.comes_to(Standing::Off);
        assert!(!p.answers());
        assert_eq!(stands(), (Standing::Off, false, None));
        p.stood([Standing::Starting, Standing::Running, Standing::Stopping, Standing::Off]);
        // Both of what he prints to, and all of it: he stopped by himself.
        let log = fs::read_to_string(p.home.join(r"logs\brain.log")).unwrap();
        assert!(log.contains("I am good") && log.contains("he said goodbye"), "{log}");
    }

    #[test]
    fn one_who_wont_stop_is_ended() {
        let p = Played::new("deaf", "deaf", Waits { stop: Duration::from_millis(300), ..QUICK });
        p.host.ask(Event::Want(true));
        p.comes_to(Standing::Running);
        let first = p.host.status().url;
        p.host.ask(Event::Restart);
        let anew = |s: &Status| s.state == Standing::Running && s.url != first;
        assert!(p.host.wait_until(LONG, anew), "{:?}", p.host.status());
        assert!(p.answers(), "started anew, at a port of its own");
        p.host.ask(Event::Want(false));
        p.comes_to(Standing::Off);
        assert!(!p.answers());
    }

    #[test]
    fn one_who_never_answers_is_ended() {
        let p = Played::new("silent", "silent", Waits { start: Duration::from_millis(300), ..QUICK });
        p.host.ask(Event::Want(true));
        p.comes_to(Standing::Failed);
        assert!(p.host.status().why.unwrap().starts_with(NEVER_ANSWERED));
    }

    #[test]
    fn one_who_keeps_failing_is_left_alone_and_says_why() {
        let p = Played::new("bad", "bad", QUICK);
        p.host.ask(Event::Want(true));
        p.comes_to(Standing::Failed);
        let s = p.host.status();
        let why = s.why.unwrap();
        assert!(why.starts_with("It stopped by itself (status 9). It has failed 5 times"), "{why}");
        assert_eq!(s.lines.iter().filter(|l| *l == "no good at all").count(), 1, "this start's alone: {:?}", s.lines);
        let times = |state| lock(&p.seen).iter().filter(|s| **s == state).count();
        assert_eq!((times(Standing::Starting), times(Standing::Waiting)), (5, 4));
        p.host.ask(Event::Want(false));
        p.comes_to(Standing::Off);
        assert_eq!((p.host.status().why, p.host.status().lines), (None, Vec::new()));
    }

    /// Nothing he started outlives him, nor does he outlive the desk.
    #[test]
    fn what_he_started_goes_with_him_and_he_with_the_desk() {
        let p = Played::new("parent", "parent", QUICK);
        p.host.ask(Event::Want(true));
        p.comes_to(Standing::Running);
        assert!(p.answers(), "his child does");
        p.host.ask(Event::Want(false));
        p.comes_to(Standing::Off);
        assert!(gone(*lock(&p.port)), "his child went too");
        let Played { host, port, .. } = {
            let p = Played::new("deaf", "left", QUICK);
            p.host.ask(Event::Want(true));
            p.comes_to(Standing::Running);
            p
        };
        let port = *lock(&port);
        assert!(answers(port));
        drop(host);
        assert!(gone(port), "the job's last handle closed");
    }

    #[test]
    fn what_cant_be_started_is_told() {
        let home = folder("none");
        let prepare: Prepare =
            Box::new(move || Ok((Command::new(r"C:\no\such\python.exe"), 1, Log::open(&home, LOG_CAP))));
        let host = Host::new(true, QUICK, prepare, || None, |_| {}).unwrap();
        host.ask(Event::Want(true));
        assert!(host.wait_until(LONG, |s| s.state == Standing::Failed), "{:?}", host.status());
        assert!(host.status().why.unwrap().starts_with("It couldn't be started: "));
    }

    // ── What the app is told ──────────────────────────────────────────────

    /// What Settings is sent is the fixture's, and a test build has no
    /// brain to run.
    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["brainHostSamples"];
        assert_eq!(serde_json::to_value(status()).unwrap(), samples["none"]);
        let now = Instant::now();
        let mut machine = Machine::new(WAITS);
        let of = |m: &Machine, lines: &[&str]| {
            let lines = lines.iter().map(|l| (*l).to_owned()).collect();
            let url = Some("ws://127.0.0.1:50123/companion".to_owned());
            serde_json::to_value(Status::of(m, true, true, lines, url, now)).unwrap()
        };
        machine.on(Event::Want(true), now);
        machine.on(Event::Answered, now);
        assert_eq!(of(&machine, &[]), samples["running"]);
        machine.on(Event::Exited(Some(1)), now);
        assert_eq!(of(&machine, &[]), samples["waiting"]);
        machine.state = State::Failed;
        machine.why = Some("Discord refused his bot's token.".into());
        assert_eq!(of(&machine, &["Improper token"]), samples["failed"]);
        use Standing::{Failed, Off, Running, Starting, Stopping, Waiting};
        let states = [Off, Starting, Running, Waiting, Stopping, Failed].map(|s| serde_json::to_value(s).unwrap());
        assert_eq!(serde_json::Value::from(states.to_vec()), fixture["brainHostStates"]);
        assert!(!hosting() && !is_up() && connection().is_none());
        assert_eq!(set_hosted(true), Err(NO_PACK.to_owned()));
        assert_eq!(restart(), Err(NO_PACK.to_owned()));
        assert!(!wanted(), "a refusal changes nothing");
    }

    /// A live check, by hand, with a real pack:
    /// `cargo test -- --ignored --nocapture the_real_brain`, with
    /// OLLAMA_HOST at a dead port so no model is asked anything.
    #[test]
    #[ignore = "needs a brain pack, named by FRITZ_BRAIN_PACK"]
    fn the_real_brain() {
        let pack = Pack::find(None, true, std::env::var_os(PACK_ENV)).expect("FRITZ_BRAIN_PACK names no pack");
        let home = folder("real");
        let began = Instant::now();
        let tell = move |s: &Status| println!("{:?} {s:?}", began.elapsed());
        let desk = Desk::new(pack, home.clone(), "0.0.1".into(), tell).unwrap();
        desk.host.ask(Event::Want(true));
        assert!(desk.host.wait_until(2 * LONG, |s| matches!(s.state, Standing::Running | Standing::Failed)));
        assert_eq!(desk.host.status().state, Standing::Running);
        let port = lock(&desk.ports).panel;
        // His own page client's hello is the live desk's to check; that it
        // is his server which answers is enough here.
        let mut page = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap();
        write!(page, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").unwrap();
        let mut said = String::new();
        let _ = page.read_to_string(&mut said);
        println!("the panel: {}", said.lines().next().unwrap_or_default());
        desk.host.ask(Event::Want(false));
        assert!(desk.host.wait_until(LONG, |s| s.state == Standing::Off));
        let log = fs::read_to_string(home.join(r"logs\brain.log")).unwrap();
        println!("{log}");
        assert!(!log.contains(&desk.token), "his token isn't in his log");
        let mut files: Vec<_> = fs::read_dir(&home).unwrap().map(|e| e.unwrap().file_name()).collect();
        files.sort();
        println!("{files:?}");
    }
}
