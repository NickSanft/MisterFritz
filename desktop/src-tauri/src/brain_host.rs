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
//! - **With a Discord token he is on Discord** (main_discord.py), without
//!   one at this desk alone (main_local.py). The token is sealed in his
//!   folder (secrets.rs), and goes the same way as the others.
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
use std::io::{self, PipeReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use serde::Serialize;

use crate::google;
use crate::hearing;
use crate::secrets::{self, Discord};

/// Settings › Brain hears how his brain stands: a [`Status`], to the control
/// window alone.
pub const STATUS_EVENT: &str = "brain:host";
/// A debug build only: the pack to run, as there is none beside its exe.
pub const PACK_ENV: &str = "FRITZ_BRAIN_PACK";

// ── What to do when ───────────────────────────────────────────────────────

/// How long each thing is waited for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Waits {
    /// For him to stop by himself, before the job ends him.
    pub(crate) stop: Duration,
    /// For his port to answer after a start: 3 s here, but a slow disk with
    /// a virus scanner has thousands of files to read first. Short enough
    /// that a brain which never answers is given up within `window`.
    pub(crate) start: Duration,
    /// Between a failure and the next start, longer each time. One more
    /// failure than there are waits, within `window`, and he is left alone.
    pub(crate) again: [Duration; 4],
    pub(crate) window: Duration,
}

pub(crate) const WAITS: Waits = Waits {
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

/// main_discord.py's own exit status: a setting to change, which starting
/// him again can't mend.
const EXIT_TOKEN_REFUSED: i32 = 3;

const NEVER_ANSWERED: &str = "It started, but never answered.";

/// Why he ended, for the owner, and whether another start may help.
fn ended(status: Option<i32>) -> (String, bool) {
    match status {
        Some(EXIT_TOKEN_REFUSED) => ("Discord refused his bot's token.".to_owned(), false),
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

    /// He was started just now, whatever was done for him first
    /// (`bring_along`): he has the whole of the time he is given to answer.
    fn begun(&mut self, now: Instant) {
        if let State::Starting { until: Some(_) } = self.state {
            self.state = State::Starting { until: Some(now + self.waits.start) };
        }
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

/// What runs him at this desk alone, and what runs him on Discord as well.
const ALONE: &str = "main_local.py";
const ON_DISCORD: &str = "main_discord.py";
/// What moves what he keeps under one identity to another.
const MOVER: &str = "merge_identity.py";

/// The brain an installed Fritz carries: scripts/build_brain_pack.py's
/// folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Pack(PathBuf);

impl Pack {
    pub(crate) fn python(&self) -> PathBuf {
        self.python_folder().join("python.exe")
    }

    /// Where his Python is, and beside it what a PC may not have of
    /// Microsoft's (build_brain_pack.py's `complete`).
    pub(crate) fn python_folder(&self) -> PathBuf {
        self.0.join("python")
    }

    /// One of his own programs.
    pub(crate) fn app(&self, program: &str) -> PathBuf {
        self.0.join("app").join(program)
    }

    /// A command that runs `program` with his Python and `env`, and nothing
    /// else of this PC's. `python.exe` and not `pythonw.exe`: without a
    /// console he couldn't start a program of his own (lifeline.py).
    pub(crate) fn command(&self, program: &str, env: Vec<(OsString, OsString)>) -> Command {
        let mut c = Command::new(self.python());
        c.args(["-X", "utf8"]).arg(self.app(program)).env_clear().envs(env);
        c
    }

    /// The one in `folder`, if there is one there.
    fn at(folder: PathBuf) -> Option<Self> {
        let pack = Self(folder);
        let whole = pack.python().is_file() && [ALONE, ON_DISCORD].iter().all(|p| pack.app(p).is_file());
        whole.then_some(pack)
    }

    /// The one beside `exe`; a debug build's may be anywhere (`PACK_ENV`),
    /// which a release build never reads.
    pub(crate) fn find(exe: Option<&Path>, debug: bool, env: Option<OsString>) -> Option<Self> {
        env.filter(|_| debug)
            .map(PathBuf::from)
            .or_else(|| Some(exe?.parent()?.join("brain")))
            .and_then(Self::at)
    }

    /// The one in `folder` that has `program`: the cinema's may have nothing
    /// else in it (cinema_host.rs).
    pub(crate) fn with(folder: PathBuf, program: &str) -> Option<Self> {
        let pack = Self(folder);
        (pack.python().is_file() && pack.app(program).is_file()).then_some(pack)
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

/// Who this desk is to him, until it is linked to somebody.
pub(crate) fn desk_identity(client_id: &str) -> String {
    format!("desktop-{client_id}")
}

/// Make his data folder, with the settings file he can't start without. One
/// that is there is the owner's, and is never written over.
pub(crate) fn furnish(home: &Path, client_id: &str) -> io::Result<()> {
    fs::create_dir_all(home)?;
    let env = home.join(crate::env_file::FILE);
    if env.try_exists()? {
        return Ok(());
    }
    let first = format!(
        "# Mister Fritz's settings, by the names in the README's table.\r\n\
         # He reads them as he starts: Settings > Brain > Restart, after a change.\r\n\
         \r\n\
         # Whose he is: this desk's, until he is on Discord.\r\n\
         ROOT_USER={}\r\n\
         \r\n\
         # Where his weather is for, in degrees: nowhere until it is chosen.\r\n\
         WEATHER_LATITUDE=\r\n\
         WEATHER_LONGITUDE=\r\n\
         WEATHER_UNIT={}\r\n",
        desk_identity(client_id),
        crate::setup::Unit::here().name()
    );
    crate::settings::write_atomic(&env, first.as_bytes())
}

pub(crate) const DATABASE: &str = "fritz.db";
/// The version that last ran him, so the next one knows it is new.
const VERSION_FILE: &str = "version.txt";
/// Enough that the one from before a version that went wrong outlasts going
/// back from it, and the update or two that mend it. (0.11.0 and older keep
/// three, so going back to one of those twice can still cost it.)
const BACKUPS_KEPT: usize = 5;
/// And for how long, which people are told (COPIES_DAYS in traces.py).
const BACKUPS_MOST: Duration = Duration::from_secs(30 * 24 * 60 * 60);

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

/// Whether both files are there, and hold the same.
fn same(a: &Path, b: &Path) -> bool {
    let compared = || -> io::Result<bool> {
        let (mut a, mut b) = (fs::File::open(a)?, fs::File::open(b)?);
        if a.metadata()?.len() != b.metadata()?.len() {
            return Ok(false);
        }
        let (mut x, mut y) = (vec![0; 1 << 16], vec![0; 1 << 16]);
        loop {
            let n = a.read(&mut x)?;
            if n == 0 {
                return Ok(true);
            }
            b.read_exact(&mut y[..n])?;
            if x[..n] != y[..n] {
                return Ok(false);
            }
        }
    };
    compared().unwrap_or(false)
}

/// Keep his database as it is, before `version` first opens it. He isn't
/// running, so a copy of the file and of its write-ahead log is whole; a
/// brain someone else runs on the same folder is found by asking Windows
/// for the database alone, which it then refuses.
///
/// A copy is named by the version that ran last, and that one may have run
/// before: after a version that went wrong, the old one is put back, and
/// then the mended one runs. The copy that has the name then is the only one
/// from before it went wrong. So none is written over: the next gets a
/// number.
fn back_up(home: &Path, version: &str) -> io::Result<()> {
    let marker = home.join(VERSION_FILE);
    let last = fs::read_to_string(&marker).unwrap_or_default();
    let last = last.trim();
    let folder = home.join("backups");
    if last == version {
        // At every start: the last of them would stay for as long as there
        // is no newer version.
        prune(&folder, SystemTime::now());
        return Ok(());
    }
    let database = home.join(DATABASE);
    if database.is_file() {
        fs::create_dir_all(&folder)?;
        // The name comes from a file: only what a version is made of.
        let from: String = last.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-')).take(40).collect();
        let from = if from.is_empty() { "before" } else { &from };
        let alone = fs::File::options().read(true).share_mode(0).open(&database)?;
        // Both are copied before either takes its name, so no copy is half
        // one; and an older copy's log is never left beside this one.
        let (part, part_log) = (folder.join("part"), folder.join("part-wal"));
        copy(&alone, &part)?;
        let logged = log_of(&database).is_file();
        if logged {
            copy(&fs::File::open(log_of(&database))?, &part_log)?;
        }
        // One that holds just this is from a start that got no further than
        // here, and is tried again: not another each time.
        let is_this = |kept: &Path| {
            let log = log_of(kept);
            same(&part, kept) && if logged { same(&part_log, &log) } else { !log.exists() }
        };
        let mut kept = folder.join(format!("fritz-{from}.db"));
        let mut n = 1;
        while kept.exists() && !is_this(&kept) {
            n += 1;
            kept = folder.join(format!("fritz-{from}-{n}.db"));
        }
        if kept.exists() {
            let _ = fs::remove_file(&part);
            let _ = fs::remove_file(&part_log);
        } else {
            match fs::remove_file(log_of(&kept)) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => {}
            }
            // The log first: a database there is one that is whole.
            if logged {
                fs::rename(&part_log, log_of(&kept))?;
            }
            fs::rename(&part, &kept)?;
        }
        prune(&folder, SystemTime::now());
    }
    crate::settings::write_atomic(&marker, version.as_bytes())
}

/// Leave the newest `BACKUPS_KEPT` copies, and none older than `BACKUPS_MOST`:
/// what somebody has had him forget since is still in them. One that can't be
/// deleted (another program has it open) is tried again at his next start,
/// and keeps him from nothing.
fn prune(folder: &Path, now: SystemTime) {
    let Ok(files) = fs::read_dir(folder) else { return };
    let mut kept: Vec<_> = files
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "db"))
        .filter_map(|p| Some((fs::metadata(&p).ok()?.modified().ok()?, p)))
        .collect();
    kept.sort();
    let over = kept.len().saturating_sub(BACKUPS_KEPT);
    for (n, (made, db)) in kept.iter().enumerate() {
        // A clock put back since makes one of the future: that isn't old.
        if n < over || now.duration_since(*made).is_ok_and(|age| age > BACKUPS_MOST) {
            let _ = fs::remove_file(log_of(db));
            if let Err(e) = fs::remove_file(db) {
                tracing::warn!(error = %e, "an old copy of his database isn't deleted yet");
            }
        }
    }
}

/// Says that what he kept of this desk is to be moved to who it is linked to
/// now, before he next starts: the desk's identity, and how often it has been
/// tried.
const MOVE_FILE: &str = "move-from.txt";
const MOVE_TRIES: u32 = 3;
/// A copy of his database and his memories is made first, which takes as
/// long as there is of them.
const MOVE_MOST: Duration = Duration::from_secs(600);

/// Have `bring_along` move what is kept under `identity` at the next start.
pub(crate) fn to_move(home: &Path, identity: &str) -> io::Result<()> {
    crate::settings::write_atomic(&home.join(MOVE_FILE), format!("{identity} 0\n").as_bytes())
}

/// Once this desk is linked to its owner on Discord, he looks there for what
/// he knows of them: what he kept for the desk until then is moved, once
/// (merge_identity.py, which copies it all first, and can be gone on with
/// where it stopped). He isn't kept from starting by it: one that fails is
/// tried again at his next start, `MOVE_TRIES` times in all, and then left
/// where it is, with its copy. `mv` moves what is kept under an identity,
/// after copying it all into a new folder: its exit status. One `cut_short`
/// as Fritz quits isn't a try of his.
fn bring_along(home: &Path, mv: impl FnOnce(&str, &Path) -> Result<Option<i32>, String>, cut_short: impl FnOnce() -> bool) {
    let marker = home.join(MOVE_FILE);
    let Ok(text) = fs::read_to_string(&marker) else { return };
    let (identity, tries) = text.trim().split_once(' ').unwrap_or((text.trim(), "0"));
    let tries: u32 = tries.parse().unwrap_or(0);
    if !identity.starts_with("desktop-") || tries >= MOVE_TRIES {
        tracing::warn!("what he kept for this desk before it was linked stays where it was");
        let _ = fs::remove_file(&marker);
        return;
    }
    let count = |tries: u32| crate::settings::write_atomic(&marker, format!("{identity} {tries}\n").as_bytes());
    // Counted first: one that takes Fritz down with it isn't tried for ever.
    if let Err(e) = count(tries + 1) {
        tracing::warn!(error = %e, "what he kept for this desk isn't moved yet");
        return;
    }
    // Outside his folder, as merge_identity.py will have it.
    let beside = home.parent().unwrap_or(home);
    let Some(copy) = (1..100).map(|n| beside.join(format!("before-link-{n}"))).find(|p| !p.exists()) else { return };
    match mv(identity, &copy) {
        Ok(Some(0)) => {
            tracing::info!("what he kept for this desk is its owner's on Discord too");
            let _ = fs::remove_file(&marker);
        }
        Ok(_) if cut_short() => {
            tracing::info!("what he kept for this desk is moved at his next start: Fritz is quitting");
            let _ = count(tries);
        }
        Ok(status) => tracing::warn!(?status, "what he kept for this desk couldn't all be moved: his log says why"),
        Err(e) => tracing::warn!("what he kept for this desk couldn't be moved: {e}"),
    }
}

/// The command that moves it. Where both have a Guild Wars 2 key, the one
/// its owner has already stays.
fn mover(pack: &Pack, home: &Path, env: Vec<(OsString, OsString)>, identity: &str, copy: &Path) -> Command {
    let mut c = pack.command(MOVER, env);
    c.arg(identity).arg("--apply").arg("--backup").arg(copy).args(["--gw2-keep", "primary"]).current_dir(home);
    c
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
pub(crate) fn secret() -> Result<String, String> {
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

pub(crate) const OLLAMA_HOST: &str = "OLLAMA_HOST";

/// What `PASSED_ON` names of `pc`'s.
pub(crate) fn passed_on(pc: impl IntoIterator<Item = (OsString, OsString)>) -> Vec<(OsString, OsString)> {
    pc.into_iter()
        .filter(|(name, _)| PASSED_ON.iter().any(|p| name.eq_ignore_ascii_case(p)))
        .map(|(name, value)| match value.to_str() {
            Some(host) if name.eq_ignore_ascii_case(OLLAMA_HOST) => (name, callable(host).into()),
            _ => (name, value),
        })
        .collect()
}

/// `OLLAMA_HOST` says where Ollama listens as well as where it is called.
/// Set to every address of this PC, so that others can reach it, it is no
/// address to call: this PC's own is.
fn callable(host: &str) -> String {
    let (scheme, rest) = host.split_once("://").map_or(("", host), |(s, rest)| (&host[..s.len() + 3], rest));
    ["0.0.0.0", "[::]"]
        .iter()
        .find_map(|every| rest.strip_prefix(every))
        .filter(|after| after.is_empty() || after.starts_with([':', '/']))
        .map_or_else(|| host.to_owned(), |after| format!("{scheme}127.0.0.1{after}"))
}

/// His environment: what is passed on of `pc`'s, and what is set for him,
/// which wins over the same name in his .env. `discord` is his bot's token,
/// `hearing` the folder of what he hears with, if he has it whole, and
/// `told` what he is told of Google (`google::told`).
#[allow(clippy::too_many_arguments)]
fn environment(
    pc: impl IntoIterator<Item = (OsString, OsString)>,
    pack: &Pack,
    home: &Path,
    pairing: &Pairing,
    ports: Ports,
    discord: Option<&str>,
    hearing: Option<PathBuf>,
    told: Vec<(OsString, OsString)>,
) -> Vec<(OsString, OsString)> {
    let mut his = passed_on(pc);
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
    his.extend(discord.map(|token| ("DISCORD_BOT_TOKEN".into(), token.into())));
    his.extend(hearing.map(|folder| ("FRITZ_HEARING".into(), folder.into())));
    his.extend(told);
    his
}

/// The command that runs him, on Discord or not.
fn command(pack: &Pack, home: &Path, env: Vec<(OsString, OsString)>, discord: bool) -> Command {
    let mut c = pack.command(if discord { ON_DISCORD } else { ALONE }, env);
    c.current_dir(home);
    c
}

// ── What he prints ────────────────────────────────────────────────────────

/// Past this size his log is moved to `brain.log.old` and started afresh.
pub(crate) const LOG_CAP: u64 = 2 * 1024 * 1024;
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

/// Whole lines, out of whatever pieces they come in, with their ends.
#[derive(Default)]
struct Lines(Vec<u8>);

impl Lines {
    /// Past this one is taken for whole: nothing is waited for without end.
    const MOST: usize = 64 * 1024;

    fn take(&mut self, bytes: &[u8]) -> Vec<Vec<u8>> {
        let mut whole = Vec::new();
        for piece in bytes.split_inclusive(|b| *b == b'\n') {
            self.0.extend_from_slice(piece);
            if piece.ends_with(b"\n") || self.0.len() >= Self::MOST {
                whole.push(std::mem::take(&mut self.0));
            }
        }
        whole
    }
}

/// `logs\brain.log`, kept to a size. A log that can't be written is never
/// why he stops.
pub(crate) struct Log {
    path: PathBuf,
    file: Option<fs::File>,
    size: u64,
    cap: u64,
}

impl Log {
    fn open(home: &Path, cap: u64) -> Self {
        Self::called("brain.log", home, cap)
    }

    /// The one of another program the desk runs, beside his.
    pub(crate) fn called(name: &str, home: &Path, cap: u64) -> Self {
        let folder = home.join("logs");
        let _ = fs::create_dir_all(&folder);
        let mut log = Self { path: folder.join(name), file: None, size: 0, cap };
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
pub(crate) struct Job(OwnedHandle);

impl Job {
    fn new() -> windows::core::Result<Self> {
        Self::of(None, None, None)
    }

    /// One in which no more than `most` processes run at once, and all of
    /// them have no more than `memory`, in bytes: where that is said.
    pub(crate) fn of(most: Option<u32>, memory: Option<usize>, each: Option<usize>) -> windows::core::Result<Self> {
        use windows::Win32::System::JobObjects::{
            CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_ACTIVE_PROCESS, JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        };
        // SAFETY: an unnamed job with default security; the handle returned
        // is ours alone, and OwnedHandle closes it once.
        let job = unsafe { Self(OwnedHandle::from_raw_handle(CreateJobObjectW(None, None)?.0)) };
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if let Some(most) = most {
            limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
            limits.BasicLimitInformation.ActiveProcessLimit = most;
        }
        if let Some(memory) = memory {
            limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
            limits.JobMemoryLimit = memory;
        }
        if let Some(each) = each {
            limits.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            limits.ProcessMemoryLimit = each;
        }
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

    pub(crate) fn handle(&self) -> windows::Win32::Foundation::HANDLE {
        windows::Win32::Foundation::HANDLE(self.0.as_raw_handle())
    }

    /// Put `child` in, and with it every process it starts from now on.
    fn hold(&self, child: &std::process::Child) -> windows::core::Result<()> {
        use windows::Win32::System::JobObjects::AssignProcessToJobObject;
        // SAFETY: both handles are open for the call.
        unsafe { AssignProcessToJobObject(self.handle(), windows::Win32::Foundation::HANDLE(child.as_raw_handle())) }
    }

    /// End every process in it, now.
    pub(crate) fn end(&self) {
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

/// Held for as long as a program's own ends of its pipes are open to
/// inherit: Windows gives them to whatever else is started just then, and
/// one kept there never ends.
pub(crate) static STARTING: Mutex<()> = Mutex::new(());

/// Start `command` while nothing that is another's is open to inherit: a pipe,
/// or the port of the cinema's door (cinema_box.rs). Whatever the desk starts
/// is started here. What Windows' own shell starts for it (ShellExecuteExW) is
/// given nothing that is open: tried.
pub(crate) fn start_program(command: &mut Command) -> io::Result<Child> {
    let _alone = lock(&STARTING);
    command.spawn()
}

/// What was just started, however that was done.
pub(crate) struct Begun {
    /// Waits for it to end; its exit status.
    pub(crate) wait: Box<dyn FnOnce() -> Option<i32> + Send>,
    /// Closed, it is asked to stop.
    pub(crate) input: Option<OwnedHandle>,
    pub(crate) job: Job,
    /// All it prints.
    pub(crate) output: PipeReader,
    /// What goes once nothing of it runs any longer.
    pub(crate) after: Option<Box<dyn Send>>,
}

/// How it is known that it answers.
pub(crate) enum Answers {
    /// Something takes a connection at this port of this PC's.
    At(u16),
    /// It says so: its port may take one before it does. This hears every
    /// line it prints.
    Heard(Hears),
}

/// What a line it printed is to the desk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Heard {
    /// One for its log.
    Kept,
    /// The same, and it answers from now on.
    Ready,
    /// For the desk alone: no log has it.
    Aside,
}

pub(crate) type Hears = Box<dyn FnMut(&str) -> Heard + Send>;

/// One start: what begins it, how it is known to answer, and where what it
/// prints is kept.
pub(crate) struct Start {
    pub(crate) begin: Box<dyn FnOnce() -> Result<Begun, String>>,
    pub(crate) answers: Answers,
    pub(crate) log: Log,
}

/// A brain that was started. Dropped, its job ends whatever is left of it,
/// and then `after` goes: in this order.
struct Running {
    input: Option<OwnedHandle>,
    job: Job,
    /// Hears nothing, but closes once all he printed has been read.
    read: Receiver<()>,
    after: Option<Box<dyn Send>>,
}

/// What the supervisor is told; `From` names which start it is about.
enum Message {
    Owner(Event),
    From(u64, Event),
    /// No one asks any more: end, and his brain with it.
    Over,
}

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Start `command` hidden, in a job of its own: what it prints, to either
/// of its outputs, comes out of the one pipe.
fn spawn(mut command: Command) -> Result<(Child, Job, PipeReader), String> {
    let job = Job::new().map_err(|e| format!("Windows gave no job for it: {e}"))?;
    let no_pipe = |e| format!("Windows gave no pipe for it: {e}");
    let (output, his) = io::pipe().map_err(no_pipe)?;
    let also_his = his.try_clone().map_err(no_pipe)?;
    command.stdin(Stdio::piped()).stdout(his).stderr(also_his).creation_flags(CREATE_NO_WINDOW);
    let mut child = start_program(&mut command).map_err(|e| format!("It couldn't be started: {e}"))?;
    // `command` holds the pipe's other end, which must close when it does:
    // it goes with this function.
    if let Err(e) = job.hold(&child) {
        let _ = child.kill();
        return Err(format!("It couldn't be put in its job: {e}"));
    }
    Ok((child, job, output))
}

/// Start `command` hidden, as a brain is.
fn begin(command: Command) -> Result<Begun, String> {
    let (mut child, job, output) = spawn(command)?;
    let input = child.stdin.take().map(OwnedHandle::from);
    Ok(Begun { wait: Box::new(move || child.wait().ok().and_then(|s| s.code())), input, job, output, after: None })
}

/// Run `command` to its end, or for `most`, with `input` all it is told; its
/// exit status. `began` is given its job, so that another thread can end it,
/// and `said` each piece it prints.
pub(crate) fn run(
    command: Command,
    input: &[u8],
    most: Option<Duration>,
    began: impl FnOnce(Arc<Job>),
    mut said: impl FnMut(&[u8]),
) -> Result<Option<i32>, String> {
    let (mut child, job, mut output) = spawn(command)?;
    let job = Arc::new(job);
    began(job.clone());
    // One that has ended already reads nothing: its status says more.
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input);
    }
    let (_over, ended) = mpsc::channel::<()>();
    if let Some(most) = most {
        let job = job.clone();
        thread::Builder::new()
            .name("brain-limit".into())
            .spawn(move || {
                if ended.recv_timeout(most) == Err(RecvTimeoutError::Timeout) {
                    job.end();
                }
            })
            .map_err(|e| {
                // Nothing would end it.
                let _ = child.kill();
                format!("It couldn't be watched: {e}")
            })?;
    }
    let mut block = [0u8; 8192];
    while let Ok(n @ 1..) = output.read(&mut block) {
        said(&block[..n]);
    }
    child.wait().map(|s| s.code()).map_err(|e| format!("It couldn't be waited for: {e}"))
}

/// Begin `start`, with its output into its log and `last`; say over `tell`
/// when it answers and when it ends. `name` is what its threads are called by.
fn start(name: &str, start: Start, last: Arc<Mutex<LastLines>>, run: u64, tell: &Sender<Message>) -> Result<Running, String> {
    let Start { begin, answers, mut log } = start;
    let Begun { wait, input, job, mut output, after } = begin()?;
    // Once he has gone his port isn't tried any more.
    let gone = Arc::new(AtomicBool::new(false));
    let (reading, read) = mpsc::channel();
    let (port, mut hears) = match answers {
        Answers::At(port) => (Some(port), None),
        Answers::Heard(hears) => (None, Some(hears)),
    };
    let threads = [
        thread::Builder::new().name(format!("{name}-log")).spawn({
            let tell = tell.clone();
            move || {
                let _reading: Sender<()> = reading;
                let (mut block, mut lines) = ([0u8; 8192], Lines::default());
                let mut keep = |bytes: &[u8]| {
                    log.write(bytes);
                    lock(&last).take(bytes);
                };
                while let Ok(n @ 1..) = output.read(&mut block) {
                    let Some(hears) = &mut hears else {
                        keep(&block[..n]);
                        continue;
                    };
                    for line in lines.take(&block[..n]) {
                        let heard = hears(String::from_utf8_lossy(&line).trim_end());
                        if heard != Heard::Aside {
                            keep(&line);
                        }
                        if heard == Heard::Ready {
                            let _ = tell.send(Message::From(run, Event::Answered));
                        }
                    }
                }
                // One it never ended.
                let rest = String::from_utf8_lossy(&lines.0);
                if !rest.is_empty() && hears.is_some_and(|mut hears| hears(rest.trim_end()) != Heard::Aside) {
                    keep(&lines.0);
                }
            }
        }),
        thread::Builder::new().name(format!("{name}-knock")).spawn({
            let (gone, tell) = (gone.clone(), tell.clone());
            move || {
                let Some(port) = port else { return };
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
        thread::Builder::new().name(format!("{name}-wait")).spawn({
            let (gone, tell) = (gone.clone(), tell.clone());
            move || {
                let status = wait();
                gone.store(true, Ordering::SeqCst);
                let _ = tell.send(Message::From(run, Event::Exited(status)));
            }
        }),
    ];
    if let Some(e) = threads.into_iter().find_map(Result::err) {
        gone.store(true, Ordering::SeqCst);
        return Err(format!("It couldn't be watched: {e}"));
    }
    Ok(Running { input, job, read, after })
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
    /// Of one that hasn't been asked for.
    pub(crate) fn none() -> Self {
        Self::of(&Machine::new(WAITS), false, false, Vec::new(), None, Instant::now())
    }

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

/// All there is to do before a start, and the start. Made anew each time.
pub(crate) type Prepare = Box<dyn FnMut() -> Result<Start, String> + Send>;

struct Shared {
    status: Mutex<Status>,
    changed: Condvar,
}

/// The one way to the supervisor. The cinema has one of its own
/// (cinema_host.rs).
pub(crate) struct Host {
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
    /// of how he stands, on the supervisor's thread; `name` is what its own
    /// threads are called by.
    pub(crate) fn new(
        name: &'static str,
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
        thread::Builder::new().name(format!("{name}-host")).spawn(move || {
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
                            if let Some(Running { job, read, after, .. }) = running.take() {
                                drop(job);
                                let _ = read.recv_timeout(LAST_WORDS);
                                drop(after);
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
                            match prepare().and_then(|s| start(name, s, last.clone(), run, &tell_me)) {
                                Ok(r) => {
                                    machine.begun(Instant::now());
                                    running = Some(r);
                                }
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

    /// Have it run, or no longer.
    pub(crate) fn want(&self, on: bool) {
        self.ask(Event::Want(on));
    }

    /// Have it started anew, as when what it was told has changed.
    pub(crate) fn again(&self) {
        self.ask(Event::Restart);
    }

    pub(crate) fn status(&self) -> Status {
        lock(&self.shared.status).clone()
    }

    /// Wait until he stands as `is` has it, for at most `most`; whether he
    /// came to.
    pub(crate) fn wait_until(&self, most: Duration, is: impl Fn(&Status) -> bool) -> bool {
        let status = lock(&self.shared.status);
        let waited = self.shared.changed.wait_timeout_while(status, most, |s| !is(s));
        !waited.unwrap_or_else(PoisonError::into_inner).1.timed_out()
    }
}

// ── The desk's own ────────────────────────────────────────────────────────

/// Why there is nothing to run, for a window that asks for it.
pub(crate) const NO_PACK: &str = "This Fritz came without a brain to run: connect him to one you run yourself.";

/// The brain this desk can run.
struct Desk {
    pack: Pack,
    host: Host,
    token: String,
    panel_password: String,
    ports: Arc<Mutex<Ports>>,
    /// Ended as Fritz quits: it can take minutes, and goes on where it
    /// stopped.
    moving: Moving,
}

fn url(ports: Ports) -> String {
    format!("ws://127.0.0.1:{}/companion", ports.panel)
}

/// What ends the program that moves what he kept for this desk, while there
/// is one.
type Moving = Arc<Mutex<Option<Arc<Job>>>>;

/// Have all there is to do before he starts done, in his folder: the command
/// that starts him, on Discord if he has a token for it, and his log.
fn made_ready(
    pack: &Pack,
    home: &Path,
    client_id: &str,
    version: &str,
    pairing: &Pairing,
    ports: Ports,
    moving: &Moving,
) -> Result<(Command, Log), String> {
    crate::bring::take_in(home).map_err(|e| format!("What was brought over couldn't be put in its place: {e}"))?;
    furnish(home, client_id).map_err(|e| format!("Its folder couldn't be made: {e}"))?;
    back_up(home, version).map_err(|e| format!("Its database couldn't be backed up for this version: {e}"))?;
    let discord = match secrets::discord(home) {
        Discord::Token(token) => Some(token),
        Discord::No => None,
        Discord::Unreadable => {
            tracing::warn!("his Discord token can't be read back on this PC: he starts without Discord");
            None
        }
    };
    let env = |discord: Option<&str>| {
        environment(std::env::vars_os(), pack, home, pairing, ports, discord, hearing::his(home), google::told(home))
    };
    let mut log = Log::open(home, LOG_CAP);
    let mv = |identity: &str, copy: &Path| {
        let began = |job: Arc<Job>| {
            let mut its = lock(moving);
            if crate::quitting() {
                job.end();
            }
            *its = Some(job);
        };
        let status = run(mover(pack, home, env(None), identity, copy), b"", Some(MOVE_MOST), began, |said| log.write(said));
        *lock(moving) = None;
        status
    };
    bring_along(home, mv, crate::quitting);
    Ok((command(pack, home, env(discord.as_deref()), discord.is_some()), log))
}

impl Desk {
    fn new(pack: Pack, home: PathBuf, version: String, heard: impl Fn(&Status) + Send + 'static) -> Result<Self, String> {
        let pairing = Pairing::new()?;
        let no_ports = |e| format!("Windows gave no port for it: {e}");
        let ports = Arc::new(Mutex::new(free_ports().map_err(no_ports)?));
        let (token, panel_password) = (pairing.token.clone(), pairing.panel_password.clone());
        let (his, shown) = (ports.clone(), ports.clone());
        let kept = pack.clone();
        let moving = Moving::default();
        let mover_is = moving.clone();
        let prepare: Prepare = Box::new(move || {
            let client_id = crate::settings::peek(|s| s.brain.client_id.clone());
            let now = free_ports().map_err(no_ports)?;
            *lock(&his) = now;
            let (command, log) = made_ready(&pack, &home, &client_id, &version, &pairing, now, &mover_is)?;
            Ok(Start { begin: Box::new(move || begin(command)), answers: Answers::At(now.panel), log })
        });
        let host = Host::new("brain", true, WAITS, prepare, move || Some(url(*lock(&shown))), heard).map_err(|e| e.to_string())?;
        Ok(Self { pack: kept, host, token, panel_password, ports, moving })
    }
}

static DESK: OnceLock<Desk> = OnceLock::new();

/// Opened once, for whoever waits at it and whoever comes after.
struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    const fn new() -> Self {
        Self { open: Mutex::new(false), opened: Condvar::new() }
    }

    fn pass(&self) {
        drop(self.opened.wait_while(lock(&self.open), |open| !*open));
    }
}

/// Opens it when dropped, whichever way that comes about.
struct Opens<'a>(&'a Gate);

impl Drop for Opens<'_> {
    fn drop(&mut self) {
        *lock(&self.0.open) = true;
        self.0.opened.notify_all();
    }
}

/// Open once [`init`] is over, whatever it found.
static LOOKED: Gate = Gate::new();

/// Waits until it is known whether there is a brain beside him to run.
/// Tauri makes his windows before it has the app set up, so their pages may
/// ask what turns on that (`hosting`) before `init` has run. Never on the
/// main thread, which runs it.
pub fn once_looked_for() {
    LOOKED.pass();
}

/// At start: find the brain beside him, and run it if the owner has him do
/// so. `heard` hears each change of how it stands, on a thread of its own.
pub fn init(version: String, heard: impl Fn(&Status) + Send + 'static) {
    let _looked = Opens(&LOOKED);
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

/// The brain beside him, if there is one.
pub(crate) fn pack() -> Option<&'static Pack> {
    DESK.get().map(|d| &d.pack)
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

/// How the brain the desk runs stands while it isn't running (plan 22,
/// R4), for every window and the tray to say rather than that it can't be
/// reached. None while it runs, or the desk doesn't run it.
pub fn word() -> Option<crate::companion::Host> {
    word_of(&hosted()?.host.status())
}

/// [`word`] of how he stands, as Settings › Brain heads it: off while he
/// is to be run is about to start. His own word on being run counts, not
/// the setting's, which stays on through the last stop at quit.
fn word_of(s: &Status) -> Option<crate::companion::Host> {
    use crate::companion::Host;
    if !s.hosted {
        return None;
    }
    match s.state {
        Standing::Off | Standing::Starting => Some(Host::Starting),
        Standing::Stopping => Some(Host::Stopping),
        Standing::Waiting => Some(Host::Waiting),
        Standing::Failed => Some(Host::Failed),
        Standing::Running => None,
    }
}

/// Where his brain answers and the token it takes, when the desk runs it.
/// For the avatar's page alone.
pub fn connection() -> Option<(String, String)> {
    hosted().map(|d| (url(*lock(&d.ports)), d.token.clone()))
}

/// Where his panel is and the password it asks for, while he is up and the
/// desk runs him. For the owner's browser and clipboard alone.
pub fn panel() -> Option<(String, String)> {
    hosted()
        .filter(|d| d.host.status().state == Standing::Running)
        .map(|d| (format!("http://127.0.0.1:{}/", lock(&d.ports).panel), d.panel_password.clone()))
}

/// How his brain stands, for Settings › Brain.
pub fn status() -> Status {
    DESK.get().map_or_else(
        Status::none,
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

/// How long he waits for his brain as he quits: for as long as it may take
/// to stop, and to be ended after that.
pub const SEE_OUT: Duration = Duration::from_secs(15);

/// As Fritz quits, off the main thread, or as Windows ends the session, on
/// it: stop his brain, and wait until it has gone, `most` at most. The
/// setting stays as it is.
pub fn see_out(most: Duration) {
    if let Some(d) = DESK.get() {
        d.host.ask(Event::Want(false));
        if let Some(job) = &*lock(&d.moving) {
            job.end();
        }
        if !d.host.wait_until(most, |s| s.state == Standing::Off) {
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

    /// What was done for him before his start is none of his time to answer.
    #[test]
    fn he_has_all_his_time_from_when_he_is_started() {
        let mut t = Told::new();
        t.on(Event::Want(true));
        t.now += 300 * S;
        t.m.begun(t.now);
        assert_eq!(t.m.deadline(), Some(t.now + WAITS.start));
        assert_eq!(t.on(Event::Tick), None);
        t.after(WAITS.start, Event::Tick);
        t.m.begun(t.now);
        assert_eq!(t.m.state, State::Starting { until: None }, "one that was ended stays so");
    }

    /// Discord's refusal of his token is a setting to change (main_discord.py's
    /// own exit status): starting him again can't mend it.
    #[test]
    fn a_refusal_of_discords_isnt_tried_again() {
        let mut t = Told::up();
        t.on(Event::Exited(Some(EXIT_TOKEN_REFUSED)));
        assert_eq!(t.m.state, State::Failed);
        assert_eq!(t.m.why.as_deref(), Some("Discord refused his bot's token."));
        let main = include_str!("../../../main_discord.py");
        assert!(main.lines().any(|l| l == format!("EXIT_TOKEN_REFUSED = {EXIT_TOKEN_REFUSED}")));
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
        let d = crate::scratch::run().join(format!("brain-host-{name}"));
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
        assert_eq!(Pack::find(Some(&exe), true, None), None, "nor without Discord's");
        put(&d.join(r"brain\app\main_discord.py"), "");
        let beside = Some(Pack(d.join("brain")));
        assert_eq!(Pack::find(Some(&exe), false, None), beside);
        let other = d.join("other");
        put(&other.join(r"python\python.exe"), "");
        put(&other.join(r"app\main_local.py"), "");
        put(&other.join(r"app\main_discord.py"), "");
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
        let unit = format!("WEATHER_UNIT={}", crate::setup::Unit::here().name());
        assert_eq!(set, ["ROOT_USER=desktop-nick-pc", "WEATHER_LATITUDE=", "WEATHER_LONGITUDE=", &unit]);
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
        // Back to the old version, and on again: the copy from before 0.2.0
        // ever ran is still what it was, its log with it.
        back_up(&home, "0.1.0").unwrap();
        put(&db, "two");
        fs::remove_file(&wal).unwrap();
        back_up(&home, "0.2.0").unwrap();
        let both = ["fritz-0.1.0-2.db", "fritz-0.1.0.db", "fritz-0.1.0.db-wal", "fritz-0.2.0.db", "fritz-0.2.0.db-wal"];
        assert_eq!(backups(&home), both);
        assert_eq!((kept("fritz-0.1.0.db"), kept("fritz-0.1.0.db-wal")), ("one".into(), "one, going on".into()));
        assert_eq!(kept("fritz-0.1.0-2.db"), "two");
        // And once more.
        thread::sleep(Duration::from_millis(20));
        back_up(&home, "0.1.0").unwrap();
        put(&db, "three");
        back_up(&home, "0.2.1").unwrap();
        assert_eq!((kept("fritz-0.1.0.db"), kept("fritz-0.1.0-2.db")), ("one".into(), "two".into()));
        assert_eq!((kept("fritz-0.1.0-3.db"), kept("fritz-0.2.0-2.db")), ("three".into(), "two".into()));
        // The last five, whatever order their names come in; a log goes
        // with its copy.
        for next in ["0.10.0", "0.9.0", "1.0.0"] {
            thread::sleep(Duration::from_millis(20));
            back_up(&home, next).unwrap();
        }
        let last = ["fritz-0.1.0-3.db", "fritz-0.10.0.db", "fritz-0.2.0-2.db", "fritz-0.2.1.db", "fritz-0.9.0.db"];
        assert_eq!(backups(&home), last);
        // What the marker holds can't name a file elsewhere.
        put(&home.join(VERSION_FILE), r"..\..\evil");
        back_up(&home, "1.1.0").unwrap();
        assert!(backups(&home).contains(&"fritz-....evil.db".to_owned()), "{:?}", backups(&home));
        put(&home.join(VERSION_FILE), "\n");
        back_up(&home, "1.2.0").unwrap();
        assert!(backups(&home).contains(&"fritz-before.db".to_owned()));
    }

    /// Nor is one kept for ever because no newer version came: what somebody
    /// has had him forget since is still in it.
    #[test]
    fn a_copy_goes_after_a_month_at_any_start() {
        let home = folder("oldbackups");
        put(&home.join(DATABASE), "now");
        back_up(&home, "0.2.0").unwrap();
        let dated = |name: &str, days: u64| {
            let path = home.join("backups").join(name);
            put(&path, "then");
            let made = SystemTime::now() - Duration::from_secs(days * 24 * 60 * 60);
            fs::File::options().write(true).open(&path).unwrap().set_modified(made).unwrap();
        };
        dated("fritz-0.1.0.db", 31);
        dated("fritz-0.1.0.db-wal", 31);
        dated("fritz-0.1.1.db", 29);
        // Another's, set aside before his was brought over: its owner's.
        put(&home.join(r"backups\before-bringing-1\fritz.db"), "another's");
        back_up(&home, "0.2.0").unwrap();
        assert_eq!(backups(&home), ["before-bringing-1", "fritz-0.1.1.db", "fritz-before.db"]);
        // And at a new version, with the one it makes.
        dated("fritz-0.1.1.db", 31);
        back_up(&home, "0.3.0").unwrap();
        assert_eq!(backups(&home), ["before-bringing-1", "fritz-0.2.0.db", "fritz-before.db"]);
        // One that can't go yet keeps him from nothing, a new version included.
        dated("fritz-0.1.1.db", 31);
        let held = fs::File::options().read(true).share_mode(0).open(home.join(r"backups\fritz-0.1.1.db")).unwrap();
        back_up(&home, "0.3.0").unwrap();
        back_up(&home, "0.4.0").unwrap();
        assert_eq!(fs::read_to_string(home.join(VERSION_FILE)).unwrap(), "0.4.0");
        drop(held);
        back_up(&home, "0.4.0").unwrap();
        assert!(!backups(&home).contains(&"fritz-0.1.1.db".to_owned()));
        // Nor does a folder that isn't there.
        let new = folder("nobackups");
        put(&new.join(VERSION_FILE), "0.3.0");
        back_up(&new, "0.3.0").unwrap();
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

    /// A start that got as far as the copy, and no further, is tried again:
    /// the same copy does for it, and doesn't push the others out.
    #[test]
    fn a_start_tried_again_keeps_no_second_copy() {
        let home = folder("again");
        put(&home.join(DATABASE), "one");
        put(&home.join("fritz.db-wal"), "its log");
        // Nothing can be written where the marker goes.
        fs::create_dir_all(home.join(VERSION_FILE)).unwrap();
        for _ in 0..2 {
            assert!(back_up(&home, "0.2.0").is_err());
            assert_eq!(backups(&home), ["fritz-before.db", "fritz-before.db-wal"]);
        }
        // A copy without the log that goes with it isn't the same, nor is
        // one with another; nor one of the same length.
        fs::remove_file(home.join(r"backups\fritz-before.db-wal")).unwrap();
        put(&home.join(r"backups\fritz-before-2.db"), "one");
        put(&home.join(r"backups\fritz-before-2.db-wal"), "not its");
        put(&home.join(r"backups\fritz-before-3.db"), "two");
        put(&home.join(r"backups\fritz-before-3.db-wal"), "its log");
        // One that can't be looked into keeps him from nothing.
        put(&home.join(r"backups\fritz-before-4.db"), "one");
        let held = fs::File::options().read(true).share_mode(0).open(home.join(r"backups\fritz-before-4.db")).unwrap();
        fs::remove_dir(home.join(VERSION_FILE)).unwrap();
        back_up(&home, "0.2.0").unwrap();
        drop(held);
        let kept = |name: &str| fs::read_to_string(home.join("backups").join(name)).unwrap();
        assert_eq!((kept("fritz-before-5.db"), kept("fritz-before-5.db-wal")), ("one".into(), "its log".into()));
        assert!(!home.join(r"backups\part").exists() && !home.join(r"backups\part-wal").exists());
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
        last = LastLines::default();
        for n in 0..LINES_KEPT {
            last.take(format!("{n}{}\n", "x".repeat(1000)).as_bytes());
        }
        let all = last.all();
        assert_eq!(all.len(), LINES_KEPT);
        assert!(all[0].starts_with("0x") && all.iter().all(|l| l.len() == LINE_MAX_BYTES));
    }

    #[test]
    fn a_line_is_heard_whole_whatever_it_comes_in() {
        let mut lines = Lines::default();
        assert!(lines.take(b"one mo").is_empty());
        assert_eq!(lines.take(b"re\r\n\nand"), [&b"one more\r\n"[..], b"\n"]);
        // One without an end isn't kept back for good.
        assert_eq!(lines.take(&[b'x'; Lines::MOST]).len(), 1);
        assert_eq!(lines.take(b" on\n"), [b" on\n"]);
    }

    /// What it prints for the desk alone is in no log, nor among its last
    /// lines, and it answers from the line that says so.
    #[test]
    fn a_line_for_the_desk_alone_is_kept_nowhere() {
        let home = folder("aside");
        let logs = home.clone();
        let heard = Arc::<Mutex<Vec<String>>>::default();
        let hears = heard.clone();
        let prepare: Prepare = Box::new(move || {
            let mut c = Command::new("cmd.exe");
            c.args(["/d", "/c", "echo first& echo secret 1& echo up& echo secret 2& ping -n 3 127.0.0.1 >nul& exit 3"]);
            let hears = hears.clone();
            let hear: Hears = Box::new(move |line| {
                lock(&hears).push(line.to_owned());
                match line {
                    "up" => Heard::Ready,
                    _ if line.starts_with("secret") => Heard::Aside,
                    _ => Heard::Kept,
                }
            });
            Ok(Start { begin: Box::new(move || begin(c)), answers: Answers::Heard(hear), log: Log::open(&logs, LOG_CAP) })
        });
        let stood = Arc::<Mutex<Vec<Standing>>>::default();
        let stands = stood.clone();
        let waits = Waits { again: [Duration::ZERO; 4], ..WAITS };
        let host = Host::new("aside", true, waits, prepare, || None, move |s| lock(&stands).push(s.state)).unwrap();
        host.want(true);
        // It stays a while: a busy PC may see nothing of one that is up and gone.
        assert!(host.wait_until(Duration::from_secs(60), |s| s.state == Standing::Failed));
        assert_eq!(lock(&heard)[..4], ["first", "secret 1", "up", "secret 2"]);
        assert!(lock(&stood).contains(&Standing::Running));
        assert_eq!(host.status().lines, ["first", "up"]);
        let log = fs::read_to_string(home.join(r"logs\brain.log")).unwrap();
        assert!(log.contains("first") && log.contains("up") && !log.contains("secret"), "{log}");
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
            ("OLLAMA_HOST", "0.0.0.0:11500"),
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
            Some("his-bots-token"),
            Some(r"C:\h\hearing".into()),
            vec![("FRITZ_GOOGLE".into(), r"C:\h\google".into()), (google::OWN.into(), r"C:\h\google-tokens".into())],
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
            ("DISCORD_BOT_TOKEN", "his-bots-token"),
            ("FRITZ_HEARING", r"C:\h\hearing"),
            ("FRITZ_GOOGLE", r"C:\h\google"),
            ("FRITZ_GOOGLE_TOKENS", r"C:\h\google-tokens"),
        ];
        assert_eq!(env, want);
    }

    /// OLLAMA_HOST at every address of this PC, as many set it to share
    /// Ollama, can't be called by Windows.
    #[test]
    fn ollama_is_called_where_it_can_be() {
        for (host, want) in [
            ("0.0.0.0", "127.0.0.1"),
            ("0.0.0.0:11500", "127.0.0.1:11500"),
            ("http://0.0.0.0:11500/", "http://127.0.0.1:11500/"),
            ("[::]:11434", "127.0.0.1:11434"),
            ("0.0.0.0.example.com", "0.0.0.0.example.com"),
            ("192.168.1.5:11434", "192.168.1.5:11434"),
            ("https://ollama.example", "https://ollama.example"),
            ("", ""),
        ] {
            assert_eq!(callable(host), want, "{host}");
        }
    }

    // ── What he kept for the desk ─────────────────────────────────────────

    #[test]
    fn what_he_kept_for_the_desk_is_moved_once() {
        let home = folder("along").join("brain");
        fs::create_dir_all(&home).unwrap();
        let marker = || fs::read_to_string(home.join(MOVE_FILE)).ok();
        let never = |_: &str, _: &Path| -> Result<Option<i32>, String> { panic!("nothing to move") };
        bring_along(&home, never, || false);
        to_move(&home, "desktop-nick-pc").unwrap();
        let beside = home.parent().unwrap().to_owned();
        let moved = |identity: &str, copy: &Path| {
            assert_eq!((identity, copy), ("desktop-nick-pc", beside.join("before-link-1").as_path()));
            assert_eq!(marker().as_deref(), Some("desktop-nick-pc 1\n"), "counted first");
            fs::create_dir(copy).unwrap();
            Ok(Some(0))
        };
        // Done is done, though Fritz is quitting by then.
        bring_along(&home, moved, || true);
        assert_eq!(marker(), None);
        bring_along(&home, never, || false);
        // One that fails is tried three times, each with a copy of its own.
        to_move(&home, "desktop-nick-pc").unwrap();
        for (n, came_to) in [Ok(Some(1)), Ok(None), Err("no Python".to_owned())].into_iter().enumerate() {
            bring_along(&home, |_, _| Ok(Some(1)), || true);
            assert_eq!(marker(), Some(format!("desktop-nick-pc {n}\n")), "cut short as Fritz quit, it is no try");
            let mv = |_: &str, copy: &Path| {
                assert_eq!(copy, beside.join(format!("before-link-{}", n + 2)));
                fs::create_dir(copy).unwrap();
                came_to
            };
            bring_along(&home, mv, || false);
            assert_eq!(marker(), Some(format!("desktop-nick-pc {}\n", n + 1)));
        }
        bring_along(&home, never, || false);
        assert_eq!(marker(), None, "and then left where it is");
        // Nothing but this desk's own is ever named to it.
        for other in ["discord-1 0", "--help 0", ""] {
            put(&home.join(MOVE_FILE), other);
            bring_along(&home, never, || false);
            assert_eq!(marker(), None, "{other:?}");
        }
    }

    /// It is told what merge_identity.py takes.
    #[test]
    fn the_mover_is_asked_as_it_wants_to_be() {
        let c = mover(&Pack(r"C:\p".into()), Path::new(r"C:\h"), Vec::new(), "desktop-a", Path::new(r"C:\copy"));
        let args: Vec<_> = c.get_args().map(|a| a.to_str().unwrap()).collect();
        let want =
            ["-X", "utf8", r"C:\p\app\merge_identity.py", "desktop-a", "--apply", "--backup", r"C:\copy", "--gw2-keep", "primary"];
        assert_eq!(args, want);
        let py = include_str!("../../../merge_identity.py");
        for flag in ["\"--apply\"", "\"--backup\"", "\"--gw2-keep\", choices=(\"primary\", "] {
            assert!(py.contains(&format!("add_argument({flag}")), "{flag}");
        }
        assert_eq!(c.get_current_dir(), Some(Path::new(r"C:\h")));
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
        for (discord, program) in [(None, r"C:\p\app\main_local.py"), (Some("his-bots-token"), r"C:\p\app\main_discord.py")] {
            let ports = Ports { panel: 1, metrics: 2 };
            let env = environment([("PATH".into(), "x".into())], &pack, home, &pairing(), ports, discord, None, Vec::new());
            let c = command(&pack, home, env, discord.is_some());
            assert_eq!(c.get_program(), OsStr::new(r"C:\p\python\python.exe"));
            assert_eq!(c.get_args().collect::<Vec<_>>(), ["-X", "utf8", program]);
            assert_eq!(c.get_current_dir(), Some(home));
        }
    }

    /// All that is done before he starts, in his own folder.
    #[test]
    fn he_is_made_ready_with_his_token_and_what_he_knew() {
        let home = folder("ready").join("brain");
        // No Python there: what would be run can only be tried.
        let pack = Pack(home.join("no pack"));
        let ready = || {
            let ports = Ports { panel: 1, metrics: 2 };
            made_ready(&pack, &home, "nick-pc", "1", &pairing(), ports, &Moving::default()).unwrap().0
        };
        let entry = |c: &Command| c.get_args().last().unwrap().to_owned();
        let token = |c: &Command| {
            c.get_envs().find(|(name, _)| *name == "DISCORD_BOT_TOKEN").and_then(|(_, t)| t.map(OsStr::to_owned))
        };
        let c = ready();
        assert_eq!((entry(&c), token(&c)), (pack.app(ALONE).into(), None));
        assert!(home.join(crate::env_file::FILE).is_file() && home.join(VERSION_FILE).is_file());
        secrets::keep_discord(&home, "his-bots-token").unwrap();
        to_move(&home, "desktop-nick-pc").unwrap();
        let c = ready();
        assert_eq!((entry(&c), token(&c)), (pack.app(ON_DISCORD).into(), Some("his-bots-token".into())));
        assert_eq!(fs::read_to_string(home.join(MOVE_FILE)).unwrap(), "desktop-nick-pc 1\n", "tried, and he starts all the same");
        // What he hears with, only once the whole of it is there.
        let hears = |c: &Command| {
            c.get_envs().find(|(name, _)| *name == "FRITZ_HEARING").and_then(|(_, at)| at.map(OsStr::to_owned))
        };
        assert_eq!(hears(&c), None);
        hearing::tests::pretend(&home);
        assert_eq!(hears(&ready()), Some(home.join("hearing").into()));
        // And what he reads Google with, the same.
        let reads = |c: &Command| {
            c.get_envs().find(|(name, _)| *name == "FRITZ_GOOGLE").and_then(|(_, at)| at.map(OsStr::to_owned))
        };
        assert_eq!(reads(&c), None);
        crate::google_parts::tests::pretend(&home);
        assert_eq!(reads(&ready()), Some(home.join("google").into()));
        // And keeps Google's tokens in his own folder.
        let tokens = ready().get_envs().find(|(name, _)| *name == google::OWN).and_then(|(_, at)| at.map(OsStr::to_owned));
        assert_eq!(tokens, Some(home.join("google-tokens").into()));
        // One only another PC could open is no reason not to start.
        put(&home.join(secrets::FILE), "sealed elsewhere");
        let c = ready();
        assert_eq!((entry(&c), token(&c)), (pack.app(ALONE).into(), None));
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
            Self::after(Duration::ZERO, role, test, waits)
        }

        /// One for whom `first` is done before he is started, each time.
        fn after(first: Duration, role: &'static str, test: &str, waits: Waits) -> Self {
            let home = folder(test);
            let (port, seen) = (Arc::new(Mutex::new(0)), Arc::new(Mutex::new(Vec::new())));
            let (logs, its) = (home.clone(), port.clone());
            let prepare: Prepare = Box::new(move || {
                thread::sleep(first);
                let free = free_ports().unwrap().panel;
                *lock(&its) = free;
                let mut c = Command::new(std::env::current_exe().unwrap());
                c.args(CHILD).env(ROLE, role).env(PORT, free.to_string());
                Ok(Start { begin: Box::new(move || begin(c)), answers: Answers::At(free), log: Log::open(&logs, LOG_CAP) })
            });
            let (shown, saw) = (port.clone(), seen.clone());
            let url = move || Some(format!("port {}", lock(&shown)));
            let host = Host::new("brain", true, waits, prepare, url, move |s| lock(&saw).push(s.state)).unwrap();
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

    /// What is done for him first (`bring_along`) may take longer than he
    /// is given to answer.
    #[test]
    fn his_time_to_answer_begins_when_he_is_started() {
        let start = Duration::from_secs(4);
        let p = Played::after(start + Duration::from_millis(100), "good", "after", Waits { start, ..QUICK });
        p.host.ask(Event::Want(true));
        p.comes_to(Standing::Running);
        p.stood([Standing::Starting, Standing::Running]);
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
        let prepare: Prepare = Box::new(move || {
            let begin = Box::new(|| begin(Command::new(r"C:\no\such\python.exe")));
            Ok(Start { begin, answers: Answers::At(1), log: Log::open(&home, LOG_CAP) })
        });
        let host = Host::new("brain", true, QUICK, prepare, || None, |_| {}).unwrap();
        host.ask(Event::Want(true));
        assert!(host.wait_until(LONG, |s| s.state == Standing::Failed), "{:?}", host.status());
        assert!(host.status().why.unwrap().starts_with("It couldn't be started: "));
    }

    // ── What the app is told ──────────────────────────────────────────────

    /// Every window's word for how he stands (plan 22, R4) is Settings ›
    /// Brain's: off while he is to be run is about to start, and nothing
    /// once he runs or isn't his to run (at quit too, while he stops).
    #[test]
    fn his_word_is_settings_brain_s() {
        use crate::companion::Host;
        let at = |state: Standing, hosted: bool| {
            super::word_of(&Status { available: true, hosted, state, why: None, retry_in: None, lines: Vec::new(), url: None })
        };
        assert_eq!(at(Standing::Off, true), Some(Host::Starting));
        assert_eq!(at(Standing::Starting, true), Some(Host::Starting));
        assert_eq!(at(Standing::Stopping, true), Some(Host::Stopping));
        assert_eq!(at(Standing::Waiting, true), Some(Host::Waiting));
        assert_eq!(at(Standing::Failed, true), Some(Host::Failed));
        assert_eq!(at(Standing::Running, true), None);
        for s in [Standing::Off, Standing::Starting, Standing::Stopping, Standing::Waiting, Standing::Failed, Standing::Running] {
            assert_eq!(at(s, false), None, "{s:?}");
        }
        // A test build runs none.
        assert_eq!(super::word(), None);
    }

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

    /// Somebody there before it opens waits, and nobody after; a start that
    /// goes wrong opens it too, or Settings would never show anything.
    #[test]
    fn a_page_that_asks_too_soon_waits_until_he_was_looked_for() {
        let gate = Gate::new();
        let passed = std::sync::atomic::AtomicUsize::new(0);
        let count = || passed.load(std::sync::atomic::Ordering::SeqCst);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    gate.pass();
                    passed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
            std::thread::sleep(Duration::from_millis(50));
            assert_eq!(count(), 0);
            let went_wrong = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _looked = Opens(&gate);
                assert_eq!(count(), 0, "not before it is over");
                std::panic::resume_unwind(Box::new(()));
            }));
            assert!(went_wrong.is_err());
        });
        assert_eq!(count(), 2);
        gate.pass();
        // Before the first way out of it.
        let all = include_str!("brain_host.rs").replace("\r\n", "\n");
        let init = &all[all.find("\npub fn init(").unwrap()..];
        assert_eq!(init.lines().nth(2).unwrap().trim(), "let _looked = Opens(&LOOKED);");
    }

    /// Whatever is started elsewhere could take along what is open to inherit
    /// just then: the end of a pipe, or the port of the cinema's door.
    /// One that runs away with this PC's memory is held to its share, and
    /// what stands beside it keeps its own.
    #[test]
    fn a_job_has_so_much_memory_and_each_in_it() {
        use windows::Win32::System::JobObjects::{
            JobObjectExtendedLimitInformation, QueryInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
            JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOB_OBJECT_LIMIT_PROCESS_MEMORY,
        };
        let of = |job: Job| {
            let mut is = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            // SAFETY: `is` is what this class is written to, and its size is
            // the one given.
            unsafe {
                QueryInformationJobObject(
                    Some(job.handle()),
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_mut(&mut is).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    None,
                )
            }
            .unwrap();
            (is.BasicLimitInformation.LimitFlags, is.JobMemoryLimit, is.ProcessMemoryLimit)
        };
        let all = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
        assert_eq!(of(Job::of(Some(3), Some(1 << 30), Some(1 << 28)).unwrap()), (all, 1 << 30, 1 << 28));
        assert_eq!(of(Job::new().unwrap()).0, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE);
    }

    #[test]
    fn every_program_is_started_in_one_place() {
        for (name, src) in crate::keyboard::tests::SOURCES {
            let src = src.replace("\r\n", "\n");
            let its = src.split("#[cfg(test)]\nmod ").next().unwrap().split("#[cfg(test)]\npub(crate) mod ").next().unwrap();
            assert_eq!(its.matches(".spawn()").count(), usize::from(name == "brain_host"), "{name}.rs: brain_host::start_program starts it");
        }
    }

    /// A live check, by hand, with a real pack:
    /// `cargo test -- --ignored --nocapture the_real_brain`, with
    /// OLLAMA_HOST at a dead port so no model is asked anything.
    #[test]
    #[ignore = "needs a brain pack, named by FRITZ_BRAIN_PACK"]
    fn the_real_brain() {
        let pack = Pack::find(None, true, std::env::var_os(PACK_ENV)).expect("FRITZ_BRAIN_PACK names no pack");
        let beside = folder("real");
        let home = beside.join("brain");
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
        // Linked to somebody on Discord since, what he kept for this desk is
        // moved before he starts again.
        let desk_is = desk_identity(&crate::settings::peek(|s| s.brain.client_id.clone()));
        crate::env_file::update(&home, |_| {
            Ok(vec![("ROOT_USER", "discord-223456789012345678".into()), ("IDENTITY_LINKS", format!("{desk_is}=discord-223456789012345678"))])
        })
        .unwrap();
        to_move(&home, &desk_is).unwrap();
        desk.host.ask(Event::Want(true));
        assert!(desk.host.wait_until(2 * LONG, |s| matches!(s.state, Standing::Running | Standing::Failed)));
        assert_eq!(desk.host.status().state, Standing::Running);
        desk.host.ask(Event::Want(false));
        assert!(desk.host.wait_until(LONG, |s| s.state == Standing::Off));
        println!("{}", &fs::read_to_string(home.join(r"logs\brain.log")).unwrap()[log.len()..]);
        assert!(!home.join(MOVE_FILE).exists(), "it was moved");
        assert!(beside.join(r"before-link-1\fritz.db").is_file(), "and copied first");
        // Everything of his in another folder, as if he had been run from
        // there, is brought over, and he starts with it.
        struct Real(Pack);
        impl crate::setup::Steps for Real {
            fn take(
                &self,
                step: &str,
                asked: &serde_json::Value,
                most: Option<Duration>,
                began: &dyn Fn(Arc<Job>),
                progress: &mut dyn FnMut(&serde_json::Value),
            ) -> Result<serde_json::Value, crate::setup::Failed> {
                let mut c = self.0.command("bring_over.py", passed_on(std::env::vars_os()));
                c.arg(step);
                crate::setup::heard(c, asked, most, began, progress)
            }
        }
        let older = beside.join("older");
        fs::create_dir(&older).unwrap();
        for name in [".env", "fritz.db", "chroma_store"] {
            fs::rename(home.join(name), older.join(name)).unwrap();
        }
        put(&older.join(r"input\letter.txt"), "Dear Fritz,");
        put(&home.join("fritz.db"), "");
        let (again, restarted) = mpsc::channel();
        let again = Mutex::new(again);
        let client_id = || crate::settings::peek(|s| s.brain.client_id.clone());
        let restart = Arc::new(move || lock(&again).send(()).unwrap());
        let bring = crate::bring::Bring::new(home.clone(), client_id, Arc::new(Real(desk.pack.clone())), restart);
        println!("{:?}", bring.look(&older));
        bring.bring(|s| println!("{s:?}")).unwrap();
        restarted.recv_timeout(LONG).expect("he is brought over");
        desk.host.ask(Event::Want(true));
        assert!(desk.host.wait_until(2 * LONG, |s| matches!(s.state, Standing::Running | Standing::Failed)));
        assert_eq!(desk.host.status().state, Standing::Running);
        desk.host.ask(Event::Want(false));
        assert!(desk.host.wait_until(LONG, |s| s.state == Standing::Off));
        println!("{}", fs::read_to_string(home.join(".env")).unwrap());
        assert!(home.join(r"input\letter.txt").is_file() && home.join(r"backups\before-bringing-1\fritz.db").is_file());
        fs::remove_dir_all(&beside).unwrap();
    }
}
