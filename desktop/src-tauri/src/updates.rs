//! A newer version of him: looked for, fetched, and put in (plan 19, I8).
//!
//! - **Looking.** Once a day, unless Settings › About has that off, and on
//!   a click there: the newest release's `update.json` is read from GitHub
//!   (`.github/workflows/installer.yml` writes it). It says which version,
//!   how long its installer is, and its SHA-256. Nothing about this PC or
//!   its owner is sent.
//! - **Updating**, on a click there: the installer is fetched from that
//!   version's own release, and kept only if its length and hash are those.
//!   Once he has finished what he is saying, Fritz quits as from the tray,
//!   and the installer takes his place with Tauri's own switches for it
//!   ([`SWITCHES`]). It asks nothing, leaves what he keeps and his
//!   shortcuts alone, and starts him again. It is started, but held, before
//!   he goes: where Windows won't have it (Smart App Control, a virus
//!   scanner), he stays, and says why.
//!
//! Nothing is signed (plan 19), so what vouches for a new version is what
//! does for a first one: that it comes from this repository's releases, over
//! https. Windows doesn't ask about it, as he fetched it, not a browser: so
//! he never puts one in unasked.
//!
//! Only a copy his installer put here can: one built from the repository
//! has no uninstaller beside it, and never looks.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::voice_fetch::{answered, download, follow, is_right, Transport};

/// What Settings › About hears whenever it goes on: a [`Status`], to the
/// control window alone.
pub const STATUS_EVENT: &str = "update:status";
/// Generic: which version asks isn't GitHub's to know.
pub const USER_AGENT: &str = "fritz-update/1";
/// Where the newest release's word on itself is. GitHub sends on from
/// `latest` to the release it marks so, never a draft or a pre-release.
const LATEST: &str = "https://github.com/NickSanft/MisterFritz/releases/latest/download/update.json";
const RELEASES: &str = "https://github.com/NickSanft/MisterFritz/releases/download";
/// The most `update.json` may be; it is about 110 bytes.
const NEWS_MAX: usize = 4096;
/// The most an installer may be; 0.6.0's is 128 MB.
const SIZE_MAX: u64 = 1_000_000_000;
/// What must be free where he is installed, and where the installer unpacks
/// itself first, the temporary folder: he is about 700 MB.
const ROOM: u64 = 1_000_000_000;
/// What the installer is told, before where he is: passive (its progress
/// shows, and it asks nothing), an update (nothing is uninstalled first,
/// and his shortcuts stay), and to start him after. GitHub's machine tries
/// it with the same (`scripts/try_installer.py`).
const SWITCHES: &str = "/P /UPDATE /R";

/// A version, as `tauri.conf.json` writes one: three numbers.
type Version = [u32; 3];

fn version(text: &str) -> Option<Version> {
    let number = |part: &str| {
        let plain = !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()) && (part == "0" || !part.starts_with('0'));
        plain.then(|| part.parse().ok()).flatten()
    };
    let parts: Vec<Option<u32>> = text.split('.').map(number).collect();
    match parts[..] {
        [Some(a), Some(b), Some(c)] => Some([a, b, c]),
        _ => None,
    }
}

/// `update.json`: what the newest release says of itself.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct News {
    version: String,
    size: u64,
    sha256: String,
}

impl News {
    /// One he can use: the address and the file's name are made of the
    /// version, so it is three numbers and nothing else.
    fn read(bytes: &[u8]) -> Result<Self, String> {
        let news: Self = serde_json::from_slice(bytes).map_err(|_| "the release's word on itself can't be read".to_owned())?;
        let hash = news.sha256.len() == 64 && news.sha256.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        if version(&news.version).is_none() || !hash || !(1..=SIZE_MAX).contains(&news.size) {
            return Err("the release's word on itself makes no sense".to_owned());
        }
        Ok(news)
    }

    fn is_newer_than(&self, mine: Version) -> bool {
        version(&self.version).is_some_and(|v| v > mine)
    }

    fn file(&self) -> String {
        format!("{NAME_BEFORE}{}{NAME_AFTER}", self.version)
    }

    fn url(&self) -> String {
        format!("{RELEASES}/desktop-v{}/{}", self.version, self.file())
    }
}

/// An installer's name, around its version: the workflow's.
const NAME_BEFORE: &str = "Mister-Fritz_";
const NAME_AFTER: &str = "_x64-setup.exe";

/// The version an installer is of, by its name.
fn version_of(file: &str) -> Option<Version> {
    version(file.strip_prefix(NAME_BEFORE)?.strip_suffix(NAME_AFTER)?)
}

/// What the newest release says of itself. One from before he could look
/// says nothing, and is no newer.
fn newest(net: &mut dyn Transport) -> Result<Option<News>, String> {
    let mut said = Vec::new();
    let read = follow(net, LATEST, &mut |block| {
        said.extend_from_slice(block);
        if said.len() > NEWS_MAX { Err("the release says too much of itself".to_owned()) } else { Ok(()) }
    });
    match read {
        Ok(()) => News::read(&said).map(Some),
        Err(e) if e == answered(404) => Ok(None),
        Err(e) => Err(e),
    }
}

/// How it stands with a newer version.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Stage {
    /// He hasn't looked since he started.
    #[default]
    Idle,
    Looking,
    /// There is none.
    Newest,
    /// There is one.
    Found,
    Fetching,
    /// It is here, and he is in the middle of something.
    Waiting,
    /// He is on his way out, for it to be put in.
    Updating,
}

impl Stage {
    /// Whether something is being done, so nothing else may begin.
    fn busy(self) -> bool {
        matches!(self, Self::Looking | Self::Fetching | Self::Waiting | Self::Updating)
    }
}

/// What `update_status` answers and [`STATUS_EVENT`] says.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    /// His installer put this copy here, so it can put in another.
    pub available: bool,
    pub stage: Stage,
    /// The newer one, if one was found.
    pub version: Option<String>,
    /// How long its installer is, in bytes, and how much of it is here
    /// while it is fetched.
    pub size: u64,
    pub got: u64,
    /// When he last heard what the newest is, in milliseconds since 1970.
    pub looked: Option<u64>,
    /// Why the last thing asked of him came to nothing.
    pub failed: Option<String>,
}

#[derive(Debug, Default)]
struct State {
    stage: Stage,
    news: Option<News>,
    got: u64,
    looked: Option<SystemTime>,
    failed: Option<String>,
}

/// A new network for each look and fetch, made on the thread that uses it.
type Net = Box<dyn Fn() -> Result<Box<dyn Transport>, String> + Send + Sync>;

/// The updates of one installed copy.
pub struct Updates {
    mine: Version,
    /// Where he is installed.
    home: PathBuf,
    /// Where an installer is kept once fetched.
    folder: PathBuf,
    net: Net,
    tell: Box<dyn Fn(&Status) + Send + Sync>,
    /// The bytes free where a folder is.
    room: fn(&Path) -> Option<u64>,
    pause: Box<dyn Fn(Duration) + Send + Sync>,
    state: Mutex<State>,
}

impl Updates {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn status(&self) -> Status {
        let s = self.state();
        Status {
            available: true,
            stage: s.stage,
            version: s.news.as_ref().map(|n| n.version.clone()),
            size: s.news.as_ref().map_or(0, |n| n.size),
            got: s.got,
            looked: s.looked.and_then(|at| at.duration_since(UNIX_EPOCH).ok()).and_then(|d| u64::try_from(d.as_millis()).ok()),
            failed: s.failed.clone(),
        }
    }

    /// Change how it stands, and say so.
    fn now(&self, change: impl FnOnce(&mut State)) {
        change(&mut self.state());
        (self.tell)(&self.status());
    }

    /// Delete the installers here that `keep` doesn't want, by their names.
    /// The folder is his alone, so whatever else is in it goes too.
    fn clear(&self, keep: impl Fn(&str) -> bool) {
        for entry in fs::read_dir(&self.folder).into_iter().flatten().flatten() {
            if !entry.file_name().to_str().is_some_and(&keep) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    /// Ask GitHub what the newest version is, on this thread. One that
    /// wasn't asked for (`asked`) and comes to nothing is only logged: this
    /// PC may be offline.
    pub fn look(&self, asked: bool) -> Result<(), String> {
        let before = {
            let mut s = self.state();
            if s.stage.busy() {
                return Err("he is busy with that already".to_owned());
            }
            s.failed = None;
            std::mem::replace(&mut s.stage, Stage::Looking)
        };
        (self.tell)(&self.status());
        let heard = unwinding(|| newest((self.net)()?.as_mut()));
        match heard {
            Ok(news) => {
                let news = news.filter(|n| n.is_newer_than(self.mine));
                let stage = if news.is_some() { Stage::Found } else { Stage::Newest };
                tracing::info!(?stage, version = news.as_ref().map(|n| n.version.as_str()), "a newer version: looked");
                self.now(|s| {
                    (s.stage, s.news, s.looked) = (stage, news, Some(SystemTime::now()));
                });
                Ok(())
            }
            Err(why) => {
                tracing::warn!("a newer version: couldn't look: {why}");
                self.now(|s| {
                    s.stage = before;
                    s.failed = asked.then(|| format!("Couldn't look for one: {why}."));
                });
                Err(why)
            }
        }
    }

    /// Update him to the one that was found, on a thread of its own: its
    /// installer fetched, if it isn't here already, and once he is `quiet`
    /// started, held, and given to `leave`, which sees him out and lets it
    /// go on ([`Held::go`]).
    pub fn begin(
        &'static self,
        quiet: impl Fn() -> bool + Send + 'static,
        leave: impl FnOnce(Held) -> Result<(), String> + Send + 'static,
    ) -> Result<Status, String> {
        let news = {
            let mut s = self.state();
            let news = s.news.clone().filter(|_| s.stage == Stage::Found).ok_or("There is nothing to update to just now.")?;
            (s.stage, s.got, s.failed) = (Stage::Fetching, 0, None);
            news
        };
        (self.tell)(&self.status());
        let spawned = std::thread::Builder::new().name("update".into()).spawn(move || {
            if let Err(why) = unwinding(|| self.put_in(&news, quiet, leave)) {
                tracing::warn!(version = news.version, "a newer version: couldn't update to it: {why}");
                self.now(|s| (s.stage, s.failed) = (Stage::Found, Some(format!("Couldn't update him: {why}."))));
            }
        });
        if let Err(e) = spawned {
            let why = format!("Couldn't update him: {e}.");
            self.now(|s| (s.stage, s.failed) = (Stage::Found, Some(why)));
        }
        Ok(self.status())
    }

    fn put_in(
        &self,
        news: &News,
        quiet: impl Fn() -> bool,
        leave: impl FnOnce(Held) -> Result<(), String>,
    ) -> Result<(), String> {
        let file = self.folder.join(news.file());
        if !is_right(&file, news.size, &news.sha256) {
            self.room_for(news.size)?;
            self.fetch(news, &file)?;
            tracing::info!(version = news.version, "a newer version: fetched");
        }
        self.now(|s| s.stage = Stage::Waiting);
        for _ in 0..PATIENCE {
            if quiet() {
                break;
            }
            (self.pause)(MOMENT);
        }
        self.now(|s| s.stage = Stage::Updating);
        self.room_for(0)?;
        let kept = kept_as_it_is(&file, news)?;
        let held = Held::start(&file, &self.home, kept).map_err(|e| format!("Windows wouldn't start its installer: {e}"))?;
        tracing::info!(version = news.version, "a newer version: its installer is ready, so he goes");
        leave(held)
    }

    /// Whether there is room to put it in, and for `more`. Asked again just
    /// before it starts: his old brain is out before the installer unpacks
    /// the new one, so running out then would leave him with neither.
    fn room_for(&self, more: u64) -> Result<(), String> {
        let needs = ROOM + more;
        for at in [&self.home, &std::env::temp_dir()] {
            if let Some(free) = (self.room)(at).filter(|free| *free < needs) {
                let drive = at.components().next().map_or(at.as_os_str(), |c| c.as_os_str()).to_string_lossy();
                // Rounded apart, so the two never read the same.
                let (needs, free) = ((needs as f64 / 1e8).ceil() / 10.0, (free as f64 / 1e8).floor() / 10.0);
                return Err(format!("it needs {needs:.1} GB free on {drive}, which has {free:.1} GB"));
            }
        }
        Ok(())
    }

    fn fetch(&self, news: &News, file: &Path) -> Result<(), String> {
        fs::create_dir_all(&self.folder).map_err(|e| format!("his folder can't be made: {e}"))?;
        self.clear(|_| false);
        let mut said = 0;
        download((self.net)()?.as_mut(), &news.url(), file, news.size, &news.sha256, &mut |got| {
            self.state().got = got;
            if got >> 20 != said {
                said = got >> 20;
                (self.tell)(&self.status());
            }
        })
    }

    /// The version there is to update to, for the tray.
    fn offered(&self) -> Option<String> {
        let s = self.state();
        s.news.as_ref().map(|n| n.version.clone())
    }

    /// Look by himself, for as long as he runs: a minute after he starts,
    /// then once a day while `wanted`. What an update left here goes too.
    fn watch(&self, wanted: impl Fn() -> bool) -> ! {
        (self.pause)(FIRST);
        let mut last = None;
        loop {
            {
                // Held, so nothing begins to fetch one meanwhile.
                let s = self.state();
                if !s.stage.busy() {
                    self.clear(|name| version_of(name).is_some_and(|v| v > self.mine));
                }
            }
            if wanted() && due(last, Instant::now()) {
                last = Some((Instant::now(), self.look(false).is_ok()));
            }
            (self.pause)(ROUND);
        }
    }
}

const FIRST: Duration = Duration::from_secs(60);
const ROUND: Duration = Duration::from_secs(10 * 60);
const DAY: Duration = Duration::from_secs(24 * 3600);
const HOUR: Duration = Duration::from_secs(3600);
/// How often he is asked whether he has finished, and how many times before
/// he goes anyway: five minutes, far past his longest answer.
const MOMENT: Duration = Duration::from_millis(250);
const PATIENCE: u32 = 5 * 60 * 4;

/// Whether it is time to look again: a day after a look, an hour after one
/// that came to nothing.
fn due(last: Option<(Instant, bool)>, now: Instant) -> bool {
    last.is_none_or(|(at, heard)| now.saturating_duration_since(at) >= if heard { DAY } else { HOUR })
}

/// A panic in `work` is a failure like any other, so what it was doing ends.
fn unwinding<T>(work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| Err("it stopped unexpectedly".to_owned()))
}

/// `file`, if it is what `news` says, open so that nobody can write to it,
/// rename it or delete it until this is dropped.
fn kept_as_it_is(file: &Path, news: &News) -> Result<fs::File, String> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows::Win32::Storage::FileSystem::FILE_SHARE_READ;
    let mut open = fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ.0)
        .open(file)
        .map_err(|e| format!("its installer can't be opened: {e}"))?;
    // By its name, while nobody can put another there.
    let right = open.metadata().is_ok_and(|m| m.len() == news.size) && is_right(file, news.size, &news.sha256);
    // It can be read through this too.
    let mut first = [0u8; 2];
    if !right || open.read_exact(&mut first).is_err() {
        drop(open);
        let _ = fs::remove_file(file);
        return Err("its installer was changed after it was fetched".to_owned());
    }
    Ok(open)
}

/// An installer that has been started, and waits to go on. Dropped before
/// it does, it is ended. (Should Fritz himself be ended meanwhile, it waits,
/// doing nothing, until the owner signs out.)
pub struct Held {
    /// Its file, which nobody can change or rename until it goes on: it
    /// reads what it puts in from there only then.
    _kept: fs::File,
    process: windows::Win32::Foundation::HANDLE,
    thread: windows::Win32::Foundation::HANDLE,
    gone: bool,
}

// SAFETY: the handles are this one's alone, and Windows lets any thread use
// them.
unsafe impl Send for Held {}

impl Held {
    /// Start `installer` for the copy in `home`, held.
    fn start(installer: &Path, home: &Path, kept: fs::File) -> Result<Self, String> {
        // Where he is comes last and bare, spaces and all: NSIS's rule.
        Self::start_with(installer, &format!("{SWITCHES} /D={}", home.display()), kept)
    }

    fn start_with(exe: &Path, arguments: &str, kept: fs::File) -> Result<Self, String> {
        use windows::core::{HSTRING, PWSTR};
        use windows::Win32::System::Threading::{CreateProcessW, CREATE_SUSPENDED, PROCESS_INFORMATION, STARTUPINFOW};
        let mut line: Vec<u16> = format!("\"{}\" {arguments}", exe.display()).encode_utf16().chain([0]).collect();
        let startup = STARTUPINFOW { cb: size_of::<STARTUPINFOW>() as u32, ..Default::default() };
        let mut started = PROCESS_INFORMATION::default();
        // In the system's temporary folder: not in his, which it replaces.
        let cwd = std::env::temp_dir();
        // SAFETY: the strings and structures are this function's own and
        // outlive the call; the line is writable, as Windows asks.
        unsafe {
            CreateProcessW(
                &HSTRING::from(exe),
                Some(PWSTR(line.as_mut_ptr())),
                None,
                None,
                false,
                CREATE_SUSPENDED,
                None,
                &HSTRING::from(cwd.as_path()),
                &startup,
                &mut started,
            )
        }
        .map_err(|e| e.message().trim_end_matches(['.', ' ', '\r', '\n']).to_owned())?;
        Ok(Self { _kept: kept, process: started.hProcess, thread: started.hThread, gone: false })
    }

    /// Let it go on: the last thing he does.
    pub fn go(mut self) {
        // SAFETY: a thread of the process this started.
        self.gone = unsafe { windows::Win32::System::Threading::ResumeThread(self.thread) } != u32::MAX;
        tracing::info!(gone = self.gone, "a newer version: its installer goes on");
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: the handles came from CreateProcessW, and are closed once.
        unsafe {
            if !self.gone {
                let _ = windows::Win32::System::Threading::TerminateProcess(self.process, 1);
            }
            let _ = windows::Win32::Foundation::CloseHandle(self.thread);
            let _ = windows::Win32::Foundation::CloseHandle(self.process);
        }
    }
}

/// The bytes the owner may still write where `at` is.
pub(crate) fn free(at: &Path) -> Option<u64> {
    use windows::{core::HSTRING, Win32::Storage::FileSystem::GetDiskFreeSpaceExW};
    let mut bytes = 0;
    // SAFETY: the string and the number outlive the call.
    unsafe { GetDiskFreeSpaceExW(&HSTRING::from(at), Some(&mut bytes), None, None) }.ok()?;
    Some(bytes)
}

/// Where `exe` is installed, if his installer put it there: the
/// uninstaller it leaves is beside it. Never a debug build's.
fn installed(exe: &Path, debug: bool) -> Option<PathBuf> {
    let home = exe.parent()?;
    (!debug && home.join("uninstall.exe").is_file()).then(|| home.to_path_buf())
}

static UPDATES: OnceLock<Updates> = OnceLock::new();

/// At start: whether this copy can be updated, and if so the daily look,
/// on a thread of its own. `tell` hears each change of how it stands.
pub fn init(mine: &str, tell: impl Fn(&Status) + Send + Sync + 'static) {
    let home = std::env::current_exe().ok().and_then(|exe| installed(&exe, cfg!(debug_assertions)));
    let (Some(home), Some(mine)) = (home, version(mine)) else {
        tracing::info!("a newer version: this copy isn't one his installer put here, so he never looks");
        return;
    };
    let updates = UPDATES.get_or_init(|| Updates {
        mine,
        home,
        folder: crate::brain_host::home().with_file_name("update"),
        net: Box::new(|| crate::voice_fetch::winhttp(USER_AGENT)()),
        tell: Box::new(tell),
        room: free,
        pause: Box::new(std::thread::sleep),
        state: Mutex::default(),
    });
    let wanted = || crate::settings::peek(|s| s.updates.look);
    if let Err(e) = std::thread::Builder::new().name("updates".into()).spawn(move || updates.watch(wanted)) {
        tracing::warn!(error = %e, "couldn't start the daily look for a newer version");
    }
}

/// The updates of this copy.
pub fn get() -> Result<&'static Updates, String> {
    UPDATES.get().ok_or_else(|| "This copy of him wasn't put here by his installer, so he can't update it.".to_owned())
}

pub fn status() -> Status {
    UPDATES.get().map(Updates::status).unwrap_or_default()
}

/// The version there is to update to, if one was found.
pub fn offered() -> Option<String> {
    UPDATES.get().and_then(Updates::offered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{mpsc, Arc};

    use sha2::{Digest, Sha256};

    use crate::voice_fetch::Hop;

    const MINE: Version = [0, 7, 0];

    fn hash(bytes: &[u8]) -> String {
        Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
    }

    fn word(version: &str, installer: &[u8]) -> Vec<u8> {
        format!(r#"{{"version": "{version}", "size": {}, "sha256": "{}"}}"#, installer.len(), hash(installer)).into_bytes()
    }

    /// GitHub, faked: what it serves, by address, and what it was asked.
    #[derive(Clone, Default)]
    struct GitHub(Arc<Mutex<(Vec<(String, Served)>, Vec<String>)>>);

    #[derive(Clone)]
    enum Served {
        Body(Vec<u8>),
        Moved(&'static str),
        Fails(&'static str),
        Panics,
    }

    impl GitHub {
        fn serve(&self, url: &str, what: Served) {
            let mut all = self.0.lock().unwrap();
            all.0.retain(|(at, _)| at != url);
            all.0.push((url.to_owned(), what));
        }
        fn has(&self, version: &str, installer: &[u8]) {
            self.serve(LATEST, Served::Body(word(version, installer)));
            self.serve(&address(version), Served::Body(installer.to_vec()));
        }
        fn asked(&self) -> Vec<String> {
            std::mem::take(&mut self.0.lock().unwrap().1)
        }
    }

    impl Transport for GitHub {
        fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
            let served = {
                let mut all = self.0.lock().unwrap();
                all.1.push(url.to_owned());
                all.0.iter().find(|(at, _)| at == url).map(|(_, what)| what.clone())
            };
            match served {
                Some(Served::Body(bytes)) => bytes.chunks(700_000).try_for_each(body).map(|()| Hop::Body),
                Some(Served::Moved(to)) => Ok(Hop::Redirect(to.to_owned())),
                Some(Served::Fails(why)) => Err(why.to_owned()),
                Some(Served::Panics) => panic!("a fault of the network's"),
                None => Err(answered(404)),
            }
        }
    }

    fn address(version: &str) -> String {
        format!("https://github.com/NickSanft/MisterFritz/releases/download/desktop-v{version}/Mister-Fritz_{version}_x64-setup.exe")
    }

    /// An installed copy in a folder of its own, and what its page hears.
    struct Copy {
        updates: &'static Updates,
        github: GitHub,
        heard: mpsc::Receiver<Status>,
        folder: PathBuf,
    }

    impl Copy {
        fn new(name: &str) -> Self {
            Self::with(name, |_| Some(u64::MAX), |_| {})
        }

        fn with(name: &str, room: fn(&Path) -> Option<u64>, pause: impl Fn(Duration) + Send + Sync + 'static) -> Self {
            let at = std::env::temp_dir().join(format!("fritz-updates-{}-{name}", std::process::id()));
            let _ = fs::remove_dir_all(&at);
            let (github, (said, heard)) = (GitHub::default(), mpsc::channel());
            let net = github.clone();
            let said = Mutex::new(said);
            let updates = Box::leak(Box::new(Updates {
                mine: MINE,
                home: at.join("Mister Fritz"),
                folder: at.join("update"),
                net: Box::new(move || Ok(Box::new(net.clone()))),
                tell: Box::new(move |s| drop(said.lock().unwrap().send(s.clone()))),
                room,
                pause: Box::new(pause),
                state: Mutex::default(),
            }));
            Self { updates, github, heard, folder: at.join("update") }
        }

        /// What it is told until `last`, as stage and bytes.
        fn until(&self, last: Stage) -> Vec<(Stage, u64)> {
            let mut all = Vec::new();
            while all.last().is_none_or(|(stage, _)| *stage != last) {
                let s = self.heard.recv_timeout(Duration::from_secs(30)).unwrap_or_else(|_| panic!("never {last:?}: {all:?}"));
                all.push((s.stage, s.got));
            }
            all
        }

        fn files(&self) -> Vec<String> {
            let mut names: Vec<String> =
                fs::read_dir(&self.folder).into_iter().flatten().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
            names.sort();
            names
        }
    }

    /// A program of Windows' own, which does nothing, to stand for his
    /// installer: what is started is never let go on.
    fn a_program() -> Vec<u8> {
        fs::read(Path::new(&std::env::var_os("SystemRoot").unwrap()).join("System32").join("where.exe")).unwrap()
    }

    fn refused(_: Held) -> Result<(), String> {
        panic!("he went")
    }

    /// Whether the program in `held` is there, asked by its number.
    fn runs(pid: u32) -> bool {
        use windows::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
        use windows::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};
        // SAFETY: a handle of this function's own, closed once.
        unsafe {
            let Ok(h) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid) else { return false };
            let there = WaitForSingleObject(h, 2000) == WAIT_TIMEOUT;
            let _ = CloseHandle(h);
            there
        }
    }

    fn number(held: &Held) -> u32 {
        // SAFETY: the process' handle is open while it is held.
        unsafe { windows::Win32::System::Threading::GetProcessId(held.process) }
    }

    // ── Looking ───────────────────────────────────────────────────────────

    #[test]
    fn a_version_is_three_plain_numbers() {
        assert_eq!(version("0.7.0"), Some([0, 7, 0]));
        assert_eq!(version("10.20.4294967295"), Some([10, 20, u32::MAX]));
        for bad in ["", "1", "1.2", "1.2.3.4", "1.2.", ".1.2", "v1.2.3", "1.2.3-rc1", "01.2.3", "1.+2.3", "1. 2.3", "1.2.4294967296", "1.2.3/..", "١.2.3"] {
            assert_eq!(version(bad), None, "{bad}");
        }
        // As numbers, not as words.
        let news = |v: &str| News { version: v.into(), size: 1, sha256: String::new() };
        for newer in ["0.7.1", "0.10.0", "1.0.0"] {
            assert!(news(newer).is_newer_than(MINE), "{newer}");
        }
        for older in ["0.7.0", "0.6.9", "0.0.99"] {
            assert!(!news(older).is_newer_than(MINE), "{older}");
        }
    }

    /// Only a version, a length and a hash of the right shapes are used:
    /// the address and the file's name are made of the first.
    #[test]
    fn a_release_says_three_things_of_itself_and_is_refused_otherwise() {
        let read = |text: &str| News::read(text.as_bytes());
        let good = format!(r#"{{"version": "0.8.0", "size": 127624618, "sha256": "{}"}}"#, "0a".repeat(32));
        let news = read(&good).unwrap();
        assert_eq!((news.version.as_str(), news.size), ("0.8.0", 127_624_618));
        assert_eq!(news.url(), address("0.8.0"));
        // A later workflow may say more.
        assert!(read(&good.replace('{', r#"{"notes": "new", "#)).is_ok());
        for (from, to) in [
            ("0.8.0", "../0.8.0"),
            ("0.8.0", "latest"),
            ("127624618", "0"),
            ("127624618", "1000000001"),
            ("127624618", "-1"),
            ("127624618", "\"127624618\""),
            ("0a0a", "0a"),
            ("0a0a", "0A0a"),
            ("0a0a", "0g0a"),
            ("size", "length"),
            ("}", ""),
        ] {
            assert!(read(&good.replacen(from, to, 1)).is_err(), "{from} -> {to}");
        }
    }

    #[test]
    fn he_says_whether_there_is_a_newer_one_and_sends_nothing_but_the_question() {
        let copy = Copy::new("looks");
        assert_eq!(copy.updates.status(), Status { available: true, ..Status::default() });
        for (there, stage, version) in
            [("0.6.0", Stage::Newest, None), ("0.7.0", Stage::Newest, None), ("0.7.1", Stage::Found, Some("0.7.1"))]
        {
            copy.github.has(there, b"its installer");
            copy.updates.look(true).unwrap();
            let s = copy.updates.status();
            assert_eq!((s.stage, s.version.as_deref(), s.failed), (stage, version, None));
            assert_eq!(s.size, if version.is_some() { 13 } else { 0 });
            let ago = SystemTime::now().duration_since(UNIX_EPOCH + Duration::from_millis(s.looked.unwrap())).unwrap();
            assert!(ago < Duration::from_secs(60), "{ago:?}");
            assert_eq!(copy.updates.offered().as_deref(), version);
            assert_eq!(copy.github.asked(), [LATEST], "looking fetches nothing");
            assert_eq!(copy.until(stage).first(), Some(&(Stage::Looking, 0)));
        }
        assert!(copy.files().is_empty());
        // A release from before he could look has no word on itself.
        let copy = Copy::new("looks-at-an-old-one");
        copy.updates.look(true).unwrap();
        assert_eq!(copy.updates.status().stage, Stage::Newest);
        // GitHub sends on to where its files are; never anywhere unsealed.
        let moved = "https://files.example.test/update.json?signed";
        copy.github.serve(LATEST, Served::Moved(moved));
        copy.github.serve(moved, Served::Body(word("0.9.0", b"x")));
        copy.updates.look(true).unwrap();
        assert_eq!(copy.updates.offered().as_deref(), Some("0.9.0"));
        copy.github.serve(LATEST, Served::Moved("http://files.example.test/update.json"));
        assert!(copy.updates.look(true).is_err());
    }

    /// One that was asked for says why it came to nothing; the daily one is
    /// quiet, as this PC may only be offline. What was known stays known.
    #[test]
    fn a_look_that_fails_changes_nothing_he_knew() {
        let copy = Copy::new("fails");
        let long = Served::Body([word("0.8.0", b"x"), vec![b' '; NEWS_MAX]].concat());
        let wrong = [
            (Served::Fails("the server answered 500"), "the server answered 500"),
            (Served::Body(b"<html>".to_vec()), "the release's word on itself can't be read"),
            (long, "the release says too much of itself"),
            (Served::Panics, "it stopped unexpectedly"),
        ];
        for known in [false, true] {
            if known {
                copy.github.has("0.8.0", b"x");
                copy.updates.look(true).unwrap();
            }
            let before = copy.updates.status();
            for (answer, why) in wrong.clone() {
                copy.github.serve(LATEST, answer);
                assert_eq!(copy.updates.look(false), Err(why.to_owned()));
                assert_eq!(copy.updates.status(), before, "{why}");
                assert!(copy.updates.look(true).is_err());
                let failed = Some(format!("Couldn't look for one: {why}."));
                assert_eq!(copy.updates.status(), Status { failed, ..before.clone() });
                let _ = copy.updates.look(false);
                assert_eq!(copy.updates.status().failed, None, "the next one says it anew");
            }
        }
        assert!(copy.updates.look(true).is_err());
        copy.github.has("0.8.0", b"x");
        copy.updates.look(false).unwrap();
        assert_eq!(copy.updates.status().failed, None, "and one that works has nothing to say of it");
    }

    /// Once a day, an hour after one that failed, and never while the owner
    /// has it off; what an update left behind goes at each round.
    #[test]
    fn he_looks_once_a_day_while_the_owner_wants_it() {
        let now = Instant::now();
        let (hour, day) = (Duration::from_secs(3600), Duration::from_secs(86_400));
        assert!(due(None, now));
        for (heard, after) in [(true, day), (false, hour)] {
            assert!(!due(Some((now, heard)), now + after - Duration::from_secs(1)));
            assert!(due(Some((now, heard)), now + after));
        }

        let off = Copy::with("off", |_| None, |d| assert_ne!(d, ROUND, "enough"));
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| off.updates.watch(|| false))).is_err());
        assert!(off.github.asked().is_empty());

        // Three rounds: not wanted, wanted, and the same day again.
        let pauses = Arc::new(Mutex::new(Vec::new()));
        let kept = pauses.clone();
        let copy = Copy::with("watches", |_| None, move |d| {
            kept.lock().unwrap().push(d);
            assert!(kept.lock().unwrap().len() < 4, "enough");
        });
        copy.github.has("0.8.0", b"x");
        fs::create_dir_all(&copy.folder).unwrap();
        let newer = News { version: "0.8.0".into(), size: 1, sha256: String::new() }.file();
        for name in ["Mister-Fritz_0.7.0_x64-setup.exe", "Mister-Fritz_0.6.0_x64-setup.exe", "Mister-Fritz_0.8.0_x64-setup.exe.part", "x", &newer] {
            fs::write(copy.folder.join(name), "left").unwrap();
        }
        let rounds = AtomicU32::new(0);
        let wanted = || rounds.fetch_add(1, Ordering::SeqCst) > 0;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| copy.updates.watch(wanted))).is_err());
        assert_eq!(*pauses.lock().unwrap(), [Duration::from_secs(60), Duration::from_secs(600), Duration::from_secs(600), Duration::from_secs(600)]);
        assert_eq!(copy.github.asked(), [LATEST], "once in the two rounds he might");
        assert_eq!(copy.files(), [newer], "one that isn't in yet is kept");
    }

    // ── Updating ──────────────────────────────────────────────────────────

    /// The whole of it: fetched, checked, waited for, started, and held
    /// until he has gone.
    #[test]
    fn an_update_is_fetched_waits_for_him_and_is_held_until_he_goes() {
        let pauses = Arc::new(AtomicU32::new(0));
        let counted = pauses.clone();
        let copy = Copy::with("whole", |_| Some(u64::MAX), move |d| {
            assert_eq!(d, MOMENT);
            counted.fetch_add(1, Ordering::SeqCst);
        });
        assert!(copy.updates.begin(|| true, refused).is_err(), "nothing was found yet");
        let mut installer = a_program();
        installer.resize(2_500_000, 0);
        // What is beside a program is what it may load.
        fs::create_dir_all(&copy.folder).unwrap();
        fs::write(copy.folder.join("version.dll"), "left").unwrap();
        copy.github.has("0.8.0", &installer);
        copy.updates.look(true).unwrap();
        copy.until(Stage::Found);
        copy.github.asked();

        let (asked, (gone, went)) = (AtomicU32::new(0), mpsc::channel());
        let begun = copy.updates.begin(
            move || asked.fetch_add(1, Ordering::SeqCst) == 3,
            move |held| gone.send(held).map_err(|e| e.to_string()),
        );
        assert!(begun.is_ok());
        let heard = copy.until(Stage::Updating);
        let size = installer.len() as u64;
        assert_eq!(
            heard,
            [
                (Stage::Fetching, 0),
                (Stage::Fetching, 1_400_000),
                (Stage::Fetching, 2_100_000),
                (Stage::Waiting, size),
                (Stage::Updating, size),
            ],
        );
        let held = went.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(pauses.load(Ordering::SeqCst), 3, "until he had finished");
        assert_eq!(copy.github.asked(), [address("0.8.0")]);
        assert_eq!(copy.files(), ["Mister-Fritz_0.8.0_x64-setup.exe"]);
        let status = copy.updates.status();
        assert_eq!((status.stage, status.failed), (Stage::Updating, None));
        // Nothing else begins while he goes.
        assert!(copy.updates.begin(|| true, refused).is_err());
        assert!(copy.updates.look(true).is_err());
        assert_eq!(copy.updates.status().stage, Stage::Updating);
        // Nor can another be put where it reads what it puts in.
        let file = copy.folder.join("Mister-Fritz_0.8.0_x64-setup.exe");
        assert!(fs::rename(&file, copy.folder.join("x")).is_err());
        // Dropped, as when he is quitting already, it never goes on.
        let pid = number(&held);
        assert!(runs(pid));
        drop(held);
        assert!(!runs(pid));
    }

    /// Fetched before, but not put in: it isn't fetched again, unless it has
    /// changed. And he is waited for no longer than five minutes.
    #[test]
    fn one_that_is_here_is_used_and_he_is_waited_for_so_long() {
        let pauses = Arc::new(AtomicU32::new(0));
        let counted = pauses.clone();
        let copy = Copy::with("again", |_| None, move |_| {
            counted.fetch_add(1, Ordering::SeqCst);
        });
        let installer = a_program();
        copy.github.has("0.8.0", &installer);
        copy.updates.look(true).unwrap();
        for (change, asks) in [(None, 1), (None, 0), (Some("changed"), 1)] {
            if let Some(to) = change {
                // Windows lets go of it once what it had started is gone.
                let file = copy.folder.join("Mister-Fritz_0.8.0_x64-setup.exe");
                let until = Instant::now() + Duration::from_secs(30);
                while let Err(e) = fs::write(&file, to) {
                    assert!(Instant::now() < until, "{e}");
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
            copy.github.asked();
            copy.updates.begin(|| false, |_| Err("he can't".to_owned())).unwrap();
            copy.until(Stage::Found);
            while copy.updates.status().failed.is_none() {
                copy.until(Stage::Found);
            }
            assert_eq!(copy.updates.status().failed.as_deref(), Some("Couldn't update him: he can't."));
            assert_eq!(copy.github.asked().len(), asks, "{change:?}");
            assert_eq!(pauses.swap(0, Ordering::SeqCst), 5 * 60 * 4);
        }
    }

    /// Whatever goes wrong, he stays, says why, and may be asked again.
    #[test]
    fn an_update_that_fails_leaves_him_as_he_was() {
        let fails = |copy: &Copy, why: &str| {
            copy.updates.look(true).unwrap();
            copy.until(Stage::Found);
            copy.updates.begin(|| true, refused).unwrap();
            copy.until(Stage::Found);
            let s = copy.updates.status();
            let failed = s.failed.unwrap_or_default();
            assert!(failed.starts_with("Couldn't update him: ") && failed.contains(why), "{failed}");
            assert_eq!((s.stage, s.version.as_deref()), (Stage::Found, Some("0.8.0")));
        };
        let copy = Copy::new("wrong");
        copy.github.has("0.8.0", b"his installer");
        copy.github.serve(&address("0.8.0"), Served::Body(b"not installer".to_vec()));
        fails(&copy, "its SHA-256 isn't the one");
        copy.github.serve(&address("0.8.0"), Served::Fails("the download stopped"));
        fails(&copy, "the download stopped");
        assert!(copy.files().is_empty(), "nothing of it is kept");
        copy.github.serve(&address("0.8.0"), Served::Panics);
        fails(&copy, "it stopped unexpectedly");
        // Right, but nothing Windows will run.
        copy.github.has("0.8.0", b"his installer");
        fails(&copy, "Windows wouldn't start its installer: ");
        assert_eq!(copy.files().len(), 1);

        // Where he is, and where the installer unpacks itself, there must be
        // room for him, and for the installer before it is fetched.
        let here: fn(&Path) -> Option<u64> = |at| Some(if at.ends_with("Mister Fritz") { 1_000_000_012 } else { u64::MAX });
        let temp: fn(&Path) -> Option<u64> = |at| Some(if at == std::env::temp_dir() { 1_000_000_012 } else { u64::MAX });
        for (name, room) in [("full", here), ("full-temp", temp)] {
            let full = Copy::with(name, room, |_| {});
            full.github.has("0.8.0", b"his installer");
            let drive = std::env::temp_dir().components().next().unwrap().as_os_str().to_str().unwrap().to_owned();
            fails(&full, &format!("it needs 1.1 GB free on {drive}, which has 1.0 GB"));
            assert_eq!(full.github.asked(), [LATEST]);
            // Once it is here, only he needs room; and that is asked again.
            fs::create_dir_all(&full.folder).unwrap();
            fs::write(full.folder.join("Mister-Fritz_0.8.0_x64-setup.exe"), b"his installer").unwrap();
            fails(&full, "Windows wouldn't start its installer: ");
        }
        let enough = Copy::with("room", |_| Some(1_000_000_013), |_| {});
        enough.github.has("0.8.0", b"his installer");
        fails(&enough, "Windows wouldn't start its installer: ");
        let since = Copy::with("since", |_| Some(999_999_999), |_| {});
        fs::create_dir_all(&since.folder).unwrap();
        fs::write(since.folder.join("Mister-Fritz_0.8.0_x64-setup.exe"), b"his installer").unwrap();
        since.github.has("0.8.0", b"his installer");
        fails(&since, "it needs 1.0 GB free on ");
        assert!(since.updates.status().failed.unwrap().ends_with("which has 0.9 GB."));
    }

    /// From the look at it until it is started, nobody can put another in
    /// its place.
    #[test]
    fn the_installer_cant_be_changed_between_the_look_and_the_start() {
        let at = std::env::temp_dir().join(format!("fritz-updates-{}-kept", std::process::id()));
        let _ = fs::remove_dir_all(&at);
        fs::create_dir_all(&at).unwrap();
        let file = at.join("setup.exe");
        fs::write(&file, b"right").unwrap();
        let news = News { version: "0.8.0".into(), size: 5, sha256: hash(b"right") };
        let kept = kept_as_it_is(&file, &news).unwrap();
        assert!(fs::write(&file, b"wrong").is_err());
        assert!(fs::rename(&file, at.join("x")).is_err());
        assert!(fs::remove_file(&file).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"right", "Windows may still read it");
        drop(kept);
        for wrong in [&b"wrong"[..], b"righ", b""] {
            fs::write(&file, wrong).unwrap();
            assert_eq!(kept_as_it_is(&file, &news).unwrap_err(), "its installer was changed after it was fetched");
            assert!(!file.exists(), "so it is fetched anew");
        }
        assert!(kept_as_it_is(&file, &news).unwrap_err().starts_with("its installer can't be opened: "));
    }

    /// Started, it waits; let go on, it does what it was told to.
    #[test]
    fn what_is_held_goes_on_only_when_told() {
        let at = std::env::temp_dir().join(format!("fritz-updates-{}-held", std::process::id()));
        let _ = fs::remove_dir_all(&at);
        fs::create_dir_all(&at).unwrap();
        let cmd = Path::new(&std::env::var_os("SystemRoot").unwrap()).join("System32").join("cmd.exe");
        let done = at.join("done");
        let held = Held::start_with(&cmd, &format!("/D /C mkdir \"{}\"", done.display()), fs::File::open(&cmd).unwrap()).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert!(!done.exists() && runs(number(&held)));
        held.go();
        let until = Instant::now() + Duration::from_secs(30);
        while !done.exists() {
            assert!(Instant::now() < until, "it never went on");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(Held::start_with(&at.join("nothing.exe"), "", fs::File::open(&cmd).unwrap()).is_err());
    }

    /// The switches are the ones GitHub's machine tries, where he is comes
    /// last and unquoted, as NSIS reads it, and the workflow gives its file
    /// the name he looks for.
    #[test]
    fn the_installer_is_told_what_was_tried_and_the_workflow_says_what_he_reads() {
        let src = include_str!("updates.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]\nmod tests").unwrap()];
        assert!(code.contains(r#"Self::start_with(installer, &format!("{SWITCHES} /D={}", home.display()), kept)"#));
        let tried = include_str!("../../../scripts/try_installer.py");
        assert!(tried.contains(&format!("AS_HE_UPDATES = \"{SWITCHES}\"")));
        assert!(tried.contains("f\"{AS_HE_UPDATES} /D={at.program}\""));
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        assert_eq!(format!("{}_", conf["productName"].as_str().unwrap()).replace(' ', "-"), NAME_BEFORE);
        assert!(version(conf["version"].as_str().unwrap()).is_some(), "he can tell how old he is");
        let flow = include_str!("../../../.github/workflows/installer.yml");
        assert!(flow.contains(r#"printf '{"version": "%s", "size": %s, "sha256": "%s"}\n'"#));
        assert!(flow.contains(r#"for file in *; do mv "$file" "${file// /-}"; done"#));
    }

    /// A build from the repository has no uninstaller beside it, and a debug
    /// build never counts as installed. Nor does this one.
    #[test]
    fn only_a_copy_his_installer_put_there_can_be_updated() {
        let at = std::env::temp_dir().join(format!("fritz-updates-{}-copy", std::process::id()));
        let _ = fs::remove_dir_all(&at);
        fs::create_dir_all(&at).unwrap();
        let exe = at.join("mister-fritz-desktop.exe");
        assert_eq!(installed(&exe, false), None);
        fs::write(at.join("uninstall.exe"), "").unwrap();
        assert_eq!(installed(&exe, false), Some(at));
        assert_eq!(installed(&exe, true), None);
        assert_eq!(status(), Status::default());
        assert_eq!(offered(), None);
        assert!(get().is_err());
        assert!(free(&std::env::temp_dir()).is_some_and(|bytes| bytes > 0));
    }

    /// What Settings is sent is the fixture's.
    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["updateSamples"];
        let is = |s: &Status, name: &str| assert_eq!(serde_json::to_value(s).unwrap(), samples[name], "{name}");
        is(&Status::default(), "none");
        let copy = Copy::new("wire");
        let mut s = State { stage: Stage::Newest, looked: Some(UNIX_EPOCH + Duration::from_millis(1_797_350_700_000)), ..State::default() };
        let now = |s: &State| {
            *copy.updates.state() = State { stage: s.stage, news: s.news.clone(), got: s.got, looked: s.looked, failed: s.failed.clone() };
            copy.updates.status()
        };
        is(&now(&s), "newest");
        (s.stage, s.news) = (Stage::Found, Some(News { version: "0.8.0".into(), size: 127_624_618, sha256: String::new() }));
        is(&now(&s), "found");
        (s.stage, s.got) = (Stage::Fetching, 34_603_008);
        is(&now(&s), "fetching");
        use Stage::{Fetching, Found, Idle, Looking, Newest, Updating, Waiting};
        let stages = [Idle, Looking, Newest, Found, Fetching, Waiting, Updating].map(|s| serde_json::to_value(s).unwrap());
        assert_eq!(serde_json::Value::from(stages.to_vec()), fixture["updateStages"]);
    }
}
