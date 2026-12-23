//! A newer version of him: looked for, fetched, and put in (plan 19, I8;
//! plan 22, R31).
//!
//! - **Looking.** Once a day, unless Settings › About has that off, and on
//!   a click there: the newest release's `update.json` is read from GitHub
//!   (`.github/workflows/installer.yml` writes it). It says which version,
//!   what is new in it, how long its installer is, and its SHA-256. Nothing
//!   about this PC or its owner is sent.
//! - **Fetching**, on a click there: the installer, from that version's own
//!   release, kept only if its length and hash are those. He carries on
//!   meanwhile, and it can be stopped. It then waits here, found again by
//!   the next look if he is started anew.
//! - **Putting it in**, as the owner chooses. *Restart now*: once he has
//!   finished what he is saying, Fritz quits as from the tray, and the
//!   installer takes his place with Tauri's own switches for it
//!   ([`SWITCHES`]), and starts him again. It is started, but held, before
//!   he goes: where Windows won't have it (Smart App Control, a virus
//!   scanner), he stays, and says why. Or as he is quit from the tray
//!   (`updates.onQuit`, on unless they turn it off): the last thing he does,
//!   and he stays closed after. Never as Windows shuts down, which would end
//!   the installer half way. Either way it asks nothing, and leaves what he
//!   keeps and his shortcuts alone.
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

use crate::voice_fetch::{answered, download, follow, is_right, Hop, Transport};

/// Whether one that is here goes in as he is quit, among the settings.
pub const ON_QUIT: &str = "updates.onQuit";
/// What Settings › About hears whenever it goes on: a [`Status`], to the
/// control window alone.
pub const STATUS_EVENT: &str = "update:status";
/// Generic: which version asks isn't GitHub's to know.
pub const USER_AGENT: &str = "fritz-update/1";
/// Where the newest release's word on itself is. GitHub sends on from
/// `latest` to the release it marks so, never a draft or a pre-release.
const LATEST: &str = "https://github.com/NickSanft/MisterFritz/releases/latest/download/update.json";
const RELEASES: &str = "https://github.com/NickSanft/MisterFritz/releases/download";
/// The most `update.json` may be: what is new in it is most of it. Copies
/// of him out there have had this limit since 0.7.0.
const NEWS_MAX: usize = 4096;
/// The most an installer may be; 0.6.0's is 128 MB.
const SIZE_MAX: u64 = 1_000_000_000;
/// What must be free where he is installed, and where the installer unpacks
/// itself first, the temporary folder: he is about 700 MB.
const ROOM: u64 = 1_000_000_000;
/// What the installer is told, before where he is: passive (its progress
/// shows, and it asks nothing) and an update (nothing is uninstalled first,
/// and his shortcuts stay). GitHub's machine tries it with the same, and
/// with [`AND_BACK`] (`scripts/try_installer.py`).
const SWITCHES: &str = "/P /UPDATE";
/// And to start him after.
const AND_BACK: &str = " /R";
/// The most he says is new in a version, and the longest each may be: more
/// than src/shared/whats-new.json is held to.
const NOTES_MOST: usize = 8;
const NOTE_LONGEST: usize = 300;
/// What is kept beside an installer that was fetched: its release's word on
/// itself, by which he knows it when he is started again.
const WORD: &str = "update.json";
/// Why something ended, when the owner stopped it.
const STOPPED: &str = "it was stopped";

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
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
struct News {
    version: String,
    size: u64,
    sha256: String,
    /// What is new in it, a line each, from src/shared/whats-new.json as
    /// that version was built. Only shown: anything else there is left out,
    /// and is no reason not to update.
    #[serde(default, rename = "new", deserialize_with = "lines")]
    notes: Vec<String>,
}

/// The lines of a whats-new.json, as they may be shown.
fn lines<'de, D: serde::Deserializer<'de>>(from: D) -> Result<Vec<String>, D::Error> {
    let new = serde_json::Value::deserialize(from)?;
    let line = |v: &serde_json::Value| {
        let one: String = v.as_str()?.chars().map(|c| if c.is_control() { ' ' } else { c }).take(NOTE_LONGEST).collect();
        Some(one.trim().to_owned()).filter(|s| !s.is_empty())
    };
    Ok(new["notes"].as_array().into_iter().flatten().filter_map(line).take(NOTES_MOST).collect())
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

    /// And as it is read.
    fn word(&self) -> Vec<u8> {
        let word = serde_json::json!({
            "version": self.version, "size": self.size, "sha256": self.sha256, "new": { "notes": self.notes },
        });
        word.to_string().into_bytes()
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
    /// It is here, for *Restart now* or for when he is quit.
    Ready,
    /// He is to restart, and is in the middle of something.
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
    /// The newer one, if one was found, and what is new in it.
    pub version: Option<String>,
    pub notes: Vec<String>,
    /// How long its installer is, in bytes, and how much of it is here
    /// while it is fetched.
    pub size: u64,
    pub got: u64,
    /// Told to stop, which he is about to.
    pub stopping: bool,
    /// When he last heard what the newest is, in milliseconds since 1970.
    pub looked: Option<u64>,
    /// Why the last thing asked of him came to nothing.
    pub failed: Option<String>,
}

#[derive(Debug, Default)]
struct State {
    stage: Stage,
    news: Option<News>,
    /// `news`' installer is here, and right.
    here: bool,
    got: u64,
    stopping: bool,
    looked: Option<SystemTime>,
    failed: Option<String>,
}

/// The network, until the owner stops it: a block that comes after is
/// refused, so what was fetched of it goes. One that has gone silent is
/// heard of again within a minute, when the network gives up on it.
struct Until<'a> {
    net: Box<dyn Transport>,
    updates: &'a Updates,
}

impl Transport for Until<'_> {
    fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
        self.net.get(url, &mut |block| if self.updates.state().stopping { Err(STOPPED.to_owned()) } else { body(block) })
    }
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
    /// Held while an installer is started: one at a time.
    starting: Mutex<()>,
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
            notes: s.news.as_ref().map(|n| n.notes.clone()).unwrap_or_default(),
            size: s.news.as_ref().map_or(0, |n| n.size),
            got: s.got,
            stopping: s.stopping,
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
                // Fetched before he was last started, it may be here.
                let here = news.as_ref().is_some_and(|n| self.has(n));
                let stage = if news.is_some() { at_rest(here) } else { Stage::Newest };
                if !here {
                    // One before it, or one that was taken back: he mustn't
                    // take it up again.
                    self.clear(|_| false);
                }
                tracing::info!(?stage, version = news.as_ref().map(|n| n.version.as_str()), "a newer version: looked");
                self.now(|s| {
                    (s.stage, s.news, s.here, s.looked) = (stage, news, here, Some(SystemTime::now()));
                });
                Ok(())
            }
            Err(why) => {
                tracing::warn!("a newer version: couldn't look: {why}");
                self.now(|s| {
                    s.stage = if s.here { Stage::Ready } else { before };
                    s.failed = asked.then(|| said("Couldn't look for one", &why));
                });
                Err(why)
            }
        }
    }

    /// Where `news`' installer is kept, and whether it is there.
    fn file(&self, news: &News) -> PathBuf {
        self.folder.join(news.file())
    }

    /// Take up the one that was fetched before he was last started, by the
    /// word kept beside it: GitHub isn't asked.
    fn take_up(&self) {
        let word = fs::read(self.folder.join(WORD)).ok();
        let Some(news) = word.and_then(|w| News::read(&w).ok()).filter(|n| n.is_newer_than(self.mine) && self.has(n)) else {
            return;
        };
        tracing::info!(version = news.version, "a newer version: here already");
        self.now(|s| {
            // Asked to look meanwhile, he finds it so too, or comes to
            // nothing, and then it is this one he has.
            if matches!(s.stage, Stage::Idle | Stage::Looking) {
                (s.news, s.here) = (Some(news), true);
            }
            if s.stage == Stage::Idle {
                s.stage = Stage::Ready;
            }
        });
    }

    fn has(&self, news: &News) -> bool {
        is_right(&self.file(news), news.size, &news.sha256)
    }

    /// On from `at` to `to`, if that is where it stands: the version it is
    /// of.
    fn on(&self, at: Stage, to: Stage) -> Option<News> {
        let mut s = self.state();
        let news = s.news.clone().filter(|_| s.stage == at)?;
        (s.stage, s.got, s.failed) = (to, 0, None);
        Some(news)
    }

    /// `work`, on a thread of its own. If it comes to nothing he is as he
    /// was, with what is here, and says why (`what`), unless he was told to
    /// stop.
    fn begin(&'static self, what: &'static str, work: impl FnOnce() -> Result<(), String> + Send + 'static) -> Status {
        (self.tell)(&self.status());
        let spawned = std::thread::Builder::new().name("update".into()).spawn(move || {
            if let Err(why) = unwinding(work) {
                self.came_to_nothing(what, &why);
            }
        });
        if let Err(e) = spawned {
            self.came_to_nothing(what, &e.to_string());
        }
        self.status()
    }

    fn came_to_nothing(&self, what: &str, why: &str) {
        let news = self.state().news.clone();
        let here = news.is_some_and(|n| self.has(&n));
        tracing::warn!(here, "a newer version: {what}: {why}");
        self.now(|s| {
            let stopped = std::mem::take(&mut s.stopping);
            (s.stage, s.here) = (at_rest(here), here);
            s.failed = (!stopped).then(|| said(what, why));
        });
    }

    /// *Update*: fetch the one that was found.
    pub fn fetch(&'static self) -> Result<Status, String> {
        let news = self.on(Stage::Found, Stage::Fetching).ok_or("There is nothing to update to just now.")?;
        Ok(self.begin("Couldn't fetch it", move || self.bring(&news)))
    }

    fn bring(&self, news: &News) -> Result<(), String> {
        self.room_for(news.size)?;
        self.download(news)?;
        if let Err(e) = fs::write(self.folder.join(WORD), news.word()) {
            tracing::warn!(error = %e, "a newer version: once he is started again, he won't know it is here");
        }
        let mut s = self.state();
        if s.stopping {
            drop(s);
            // At the very end: what they stopped mustn't go in later.
            self.clear(|_| false);
            return Err(STOPPED.to_owned());
        }
        (s.stage, s.here) = (Stage::Ready, true);
        drop(s);
        tracing::info!(version = news.version, "a newer version: fetched");
        (self.tell)(&self.status());
        Ok(())
    }

    /// *Cancel*: stop fetching it, or waiting to restart for it.
    pub fn stop(&self) -> Result<Status, String> {
        {
            let mut s = self.state();
            if !matches!(s.stage, Stage::Fetching | Stage::Waiting) {
                return Err("There is nothing to stop.".to_owned());
            }
            s.stopping = true;
        }
        (self.tell)(&self.status());
        Ok(self.status())
    }

    /// *Restart now*, on a thread of its own: once he is `quiet` its
    /// installer is started, held, and given to `leave`, which sees him out
    /// and lets it go on ([`Held::go`]).
    pub fn restart(
        &'static self,
        quiet: impl Fn() -> bool + Send + 'static,
        leave: impl FnOnce(Held) -> Result<(), String> + Send + 'static,
    ) -> Result<Status, String> {
        let news = self.on(Stage::Ready, Stage::Waiting).ok_or("There is nothing here to put in just now.")?;
        Ok(self.begin("Couldn't update him", move || self.put_in(&news, quiet, leave)))
    }

    fn put_in(
        &self,
        news: &News,
        quiet: impl Fn() -> bool,
        leave: impl FnOnce(Held) -> Result<(), String>,
    ) -> Result<(), String> {
        for _ in 0..PATIENCE {
            if quiet() || self.state().stopping {
                break;
            }
            (self.pause)(MOMENT);
        }
        // Until `leave` has what is started here, or it is over.
        let _one = self.starting.lock().unwrap_or_else(PoisonError::into_inner);
        {
            let mut s = self.state();
            if s.stopping {
                return Err(STOPPED.to_owned());
            }
            if s.stage != Stage::Waiting {
                // He was quit meanwhile, which has seen to it.
                return Ok(());
            }
            s.stage = Stage::Updating;
        }
        (self.tell)(&self.status());
        let held = self.held(news, AND_BACK)?;
        tracing::info!(version = news.version, "a newer version: its installer is ready, so he goes");
        leave(held)
    }

    /// Its installer started, and held; told to do `then` after.
    fn held(&self, news: &News, then: &str) -> Result<Held, String> {
        self.room_for(0)?;
        let file = self.file(news);
        let kept = kept_as_it_is(&file, news)?;
        Held::start(&file, &self.home, then, kept).map_err(|e| format!("Windows wouldn't start its installer: {e}"))
    }

    /// He is quitting, and nothing else can have him leave: the installer of
    /// the one that is here, held, for the last thing he does; he stays
    /// closed after. If it was being started to restart him, that one is
    /// waited for, as `leave` ends it: ended with him, it would be left held.
    fn at_quit(&self) -> Option<Held> {
        let _one = self.starting.lock().unwrap_or_else(PoisonError::into_inner);
        let news = {
            let mut s = self.state();
            if !s.here {
                return None;
            }
            s.stage = Stage::Updating;
            s.news.clone()?
        };
        match self.held(&news, "") {
            Ok(held) => {
                tracing::info!(version = news.version, "a newer version: put in as he quits");
                Some(held)
            }
            Err(why) => {
                tracing::warn!(version = news.version, "a newer version: couldn't put it in as he quit: {why}");
                None
            }
        }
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

    fn download(&self, news: &News) -> Result<(), String> {
        fs::create_dir_all(&self.folder).map_err(|e| format!("his folder can't be made: {e}"))?;
        self.clear(|_| false);
        let mut said = 0;
        let mut net = Until { net: (self.net)()?, updates: self };
        download(&mut net, &news.url(), &self.file(news), news.size, &news.sha256, &mut |got| {
            self.state().got = got;
            if got >> 20 != said {
                said = got >> 20;
                (self.tell)(&self.status());
            }
        })
    }

    /// He is about to restart, or is starting the installer that will have
    /// him do so.
    fn restarting(&self) -> bool {
        matches!(self.state().stage, Stage::Waiting | Stage::Updating)
    }

    /// He is quitting instead, and nothing goes in: one that is being
    /// started is waited for, as [`Updates::at_quit`] does.
    fn stand_down(&self) {
        let _one = self.starting.lock().unwrap_or_else(PoisonError::into_inner);
        let mut s = self.state();
        s.stage = at_rest(s.here);
    }

    /// The version there is to update to, for the tray, and whether it is
    /// here.
    fn offered(&self) -> Option<(String, bool)> {
        let s = self.state();
        s.news.as_ref().map(|n| (n.version.clone(), s.here))
    }

    /// Look by himself, for as long as he runs: a minute after he starts,
    /// then once a day while `wanted`. What an update left here goes too.
    fn watch(&self, wanted: impl Fn() -> bool) -> ! {
        self.take_up();
        (self.pause)(FIRST);
        let mut last = None;
        loop {
            {
                // Held, so nothing begins to fetch one meanwhile.
                let s = self.state();
                if !s.stage.busy() {
                    let his = s.news.as_ref().filter(|_| s.here).map(News::file);
                    self.clear(|name| his.as_deref().is_some_and(|his| name == his || name == WORD));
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

/// How it stands with nothing being done: there is a newer one, and it is
/// `here` or not.
fn at_rest(here: bool) -> Stage {
    if here { Stage::Ready } else { Stage::Found }
}

/// `what` came to nothing, and `why`, in a sentence.
fn said(what: &str, why: &str) -> String {
    let why = plainly(why);
    let end = if why.ends_with(['.', '?', '!']) { "" } else { "." };
    format!("{what}: {why}{end}")
}

/// `why`, as the owner is told it. The network's and the file's own words
/// are for the log; what they can do something about is said as it is.
fn plainly(why: &str) -> String {
    let has = |any: &[&str]| any.iter().any(|w| why.contains(w));
    let plain = if has(&["is this PC online?"]) {
        "GitHub can't be reached. Is this PC online?"
    } else if why == answered(404) {
        "it isn't on GitHub any more"
    } else if has(&["it timed out", "the connection was dropped", "the download stopped", "the secure connection failed"]) {
        "the connection to GitHub broke off"
    } else if has(&["the server", "redirect", "the release"]) {
        "GitHub gave no answer he could use. It may be having trouble"
    } else if has(&["SHA-256", " bytes, not ", " bytes it should be"]) {
        "what came isn't what its release says it is, so he didn't keep it"
    } else if has(&["couldn't write it", "couldn't put it in place", "his folder can't be made"]) {
        "it couldn't be saved on this PC"
    } else if why.starts_with("Windows wouldn't start its installer") {
        return format!("{}. His releases page has it, to run by hand", why.trim_end_matches('.'));
    } else {
        return why.to_owned();
    };
    plain.to_owned()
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
    /// Start `installer` for the copy in `home`, held; `then` is what else
    /// it is told.
    fn start(installer: &Path, home: &Path, then: &str, kept: fs::File) -> Result<Self, String> {
        // Where he is comes last and bare, spaces and all: NSIS's rule.
        Self::start_with(installer, &format!("{SWITCHES}{then} /D={}", home.display()), kept)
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
        starting: Mutex::default(),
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

/// The version there is to update to, if one was found, and whether it is
/// here.
pub fn offered() -> Option<(String, bool)> {
    UPDATES.get().and_then(Updates::offered)
}

/// The version that goes in as he is quit, if one does.
pub fn at_quit() -> Option<String> {
    offered().filter(|(_, here)| *here && crate::settings::peek(|s| s.updates.on_quit)).map(|(version, _)| version)
}

/// The tray's *Quit Mister Fritz* as he is about to restart: what there is
/// to do first.
pub fn standing_down() -> Option<impl FnOnce() + Send> {
    let updates = UPDATES.get().filter(|u| u.restarting())?;
    Some(|| updates.stand_down())
}

/// *Quit, and update to …*, the last thing he does: the one that is here put
/// in.
pub fn quitting() {
    match UPDATES.get().and_then(Updates::at_quit) {
        Some(held) => held.go(),
        None => tracing::warn!("a newer version: he quits without putting it in"),
    }
}

/// The version of this copy, if his installer put it here.
fn mine() -> Option<Version> {
    UPDATES.get().map(|u| u.mine)
}

/// Whether he is a newer version than the last he `told` them of. Older
/// copies kept no such thing, so from one of those it is whether he was here
/// `before`: one only just installed has nothing to tell.
fn came_to(mine: Version, told: Option<&str>, before: bool) -> bool {
    match told {
        None => before,
        Some(told) => version(told).is_none_or(|told| told < mine),
    }
}

/// Whether he has yet to say that he is a newer version than he was; at
/// start, `before` being whether he was here already.
pub fn to_tell(before: bool) -> bool {
    mine().is_some_and(|mine| crate::settings::peek(|s| came_to(mine, s.updates.told.as_deref(), before)))
}

/// He has told them of the version he is, or there is nothing to tell.
pub fn told() {
    let Some(mine) = mine().map(|v| v.map(|n| n.to_string()).join(".")) else { return };
    crate::settings::update(|s| s.updates.told = Some(mine));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{mpsc, Arc};

    use sha2::{Digest, Sha256};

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
        /// The first block, and the rest, if any, once it is let.
        Stalls(Vec<u8>, Arc<Mutex<mpsc::Receiver<()>>>),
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
                Some(Served::Stalls(bytes, let_on)) => {
                    let (first, rest) = bytes.split_at(bytes.len().min(1_500_000));
                    body(first)?;
                    let _ = let_on.lock().unwrap().recv_timeout(Duration::from_secs(30));
                    rest.chunks(700_000).try_for_each(body).map(|()| Hop::Body)
                }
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
            let at = crate::scratch::run().join(format!("updates-{name}"));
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
                starting: Mutex::default(),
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
        let news = |v: &str| News { version: v.into(), size: 1, ..News::default() };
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
        assert!(read(&good.replace('{', r#"{"more": "new", "#)).is_ok());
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

    /// What is new in it is only shown: as plain lines, so many and so long,
    /// and none at all rather than no update.
    #[test]
    fn what_is_new_is_a_few_plain_lines_or_none() {
        let notes = |new: &str| {
            let word = format!(r#"{{"version": "0.8.0", "size": 1, "sha256": "{}"{new}}}"#, "0a".repeat(32));
            News::read(word.as_bytes()).unwrap().notes
        };
        assert_eq!(notes(r#", "new": {"version": "0.8.0", "notes": ["One.", "Two › three."]}"#), ["One.", "Two › three."]);
        for none in ["", r#", "new": null"#, r#", "new": "x""#, r#", "new": ["x"]"#, r#", "new": {"notes": "x"}"#, r#", "new": {"notes": [1, null, "", " ", {}]}"#] {
            assert!(notes(none).is_empty(), "{none}");
        }
        assert_eq!(notes(r#", "new": {"notes": [7, " a\nb\u0007 ", "c"]}"#), ["a b", "c"]);
        let many = serde_json::json!({ "notes": vec!["é".repeat(400); 9] });
        assert_eq!(notes(&format!(r#", "new": {many}"#)), vec!["é".repeat(300); 8]);
    }

    /// What is new in this version, which its release says and Settings and
    /// he show: of this version, and short enough for copies already out
    /// there, which refuse a longer word than [`NEWS_MAX`].
    #[test]
    fn what_is_new_in_this_one_is_said_of_this_one_and_isnt_too_long() {
        let new = include_str!("../../src/shared/whats-new.json");
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        let said: serde_json::Value = serde_json::from_str(new).unwrap();
        assert_eq!(said["version"], conf["version"], "src/shared/whats-new.json is of another version");
        let word = format!(r#"{{"version": "10.10.10", "size": 1000000000, "sha256": "{}", "new": {}}}"#, "0a".repeat(32), new.replace(['\r', '\n'], ""));
        assert!(word.len() < NEWS_MAX * 3 / 4, "{} bytes", word.len());
        let notes = News::read(word.as_bytes()).unwrap().notes;
        assert_eq!(serde_json::json!(notes), said["notes"], "each is said whole");
        assert!((1..=5).contains(&notes.len()), "{notes:?}");
        for note in &notes {
            assert!(note.chars().count() <= 160 && note.ends_with('.'), "{note}");
        }
    }

    /// Told once: when he is newer than the last he told of, and not to
    /// somebody who has only just installed him.
    #[test]
    fn he_tells_of_himself_when_he_is_newer_than_he_was() {
        for (told, before, tells) in [
            (None, true, true),
            (None, false, false),
            (Some("0.6.9"), true, true),
            (Some("0.6.9"), false, true),
            (Some("0.7.0"), true, false),
            // An older one put back over a newer.
            (Some("0.10.0"), true, false),
            (Some("what"), true, true),
        ] {
            assert_eq!(came_to(MINE, told, before), tells, "{told:?} {before}");
        }
        assert!(!to_tell(true), "this copy isn't one his installer put here");
    }

    /// What went wrong, as it is told: what to do about it, and none of the
    /// network's own words, which the log has.
    #[test]
    fn what_went_wrong_is_said_plainly() {
        for (why, says) in [
            ("couldn't ask the server: its name can't be found (is this PC online?)", "GitHub can't be reached. Is this PC online?"),
            ("no answer from the server: it timed out", "the connection to GitHub broke off."),
            ("the download stopped: the connection was dropped", "the connection to GitHub broke off."),
            ("the server answered 404", "it isn't on GitHub any more."),
            ("the server answered 503", "GitHub gave no answer he could use. It may be having trouble."),
            ("the release's word on itself can't be read", "GitHub gave no answer he could use. It may be having trouble."),
            ("its SHA-256 isn't the one pinned", "what came isn't what its release says it is, so he didn't keep it."),
            ("12 bytes, not 13", "what came isn't what its release says it is, so he didn't keep it."),
            ("couldn't write it: Access is denied.", "it couldn't be saved on this PC."),
            ("it needs 1.1 GB free on C:, which has 1.0 GB", "it needs 1.1 GB free on C:, which has 1.0 GB."),
            (
                "Windows wouldn't start its installer: This program is blocked by group policy",
                "Windows wouldn't start its installer: This program is blocked by group policy. His releases page has it, to run by hand.",
            ),
            ("its installer was changed after it was fetched", "its installer was changed after it was fetched."),
        ] {
            assert_eq!(said("Couldn't fetch it", why), format!("Couldn't fetch it: {says}"), "{why}");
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
            assert_eq!(copy.updates.offered(), version.map(|v| (v.to_owned(), false)));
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
        assert_eq!(copy.updates.offered(), Some(("0.9.0".to_owned(), false)));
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
            (Served::Fails("the server answered 500"), "the server answered 500", "GitHub gave no answer he could use"),
            (Served::Body(b"<html>".to_vec()), "the release's word on itself can't be read", "GitHub gave no answer he could use"),
            (long, "the release says too much of itself", "GitHub gave no answer he could use"),
            (Served::Panics, "it stopped unexpectedly", "it stopped unexpectedly"),
        ];
        for known in [false, true] {
            if known {
                copy.github.has("0.8.0", b"x");
                copy.updates.look(true).unwrap();
            }
            let before = copy.updates.status();
            for (answer, why, says) in wrong.clone() {
                copy.github.serve(LATEST, answer);
                assert_eq!(copy.updates.look(false), Err(why.to_owned()));
                assert_eq!(copy.updates.status(), before, "{why}");
                assert!(copy.updates.look(true).is_err());
                let failed = copy.updates.status().failed;
                assert!(failed.as_deref().is_some_and(|f| f.starts_with(&format!("Couldn't look for one: {says}"))), "{failed:?}");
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
        for name in ["Mister-Fritz_0.7.0_x64-setup.exe", "Mister-Fritz_0.8.0_x64-setup.exe.part", "Mister-Fritz_0.8.0_x64-setup.exe", "x", WORD] {
            fs::write(copy.folder.join(name), "left").unwrap();
        }
        let rounds = AtomicU32::new(0);
        let wanted = || rounds.fetch_add(1, Ordering::SeqCst) > 0;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| copy.updates.watch(wanted))).is_err());
        assert_eq!(*pauses.lock().unwrap(), [Duration::from_secs(60), Duration::from_secs(600), Duration::from_secs(600), Duration::from_secs(600)]);
        assert_eq!(copy.github.asked(), [LATEST], "once in the two rounds he might");
        assert!(copy.files().is_empty(), "nothing he holds is among them");
    }

    // ── Updating ──────────────────────────────────────────────────────────

    /// The whole of it: fetched and checked, and he carries on; then he is
    /// waited for, and it is started, and held until he has gone.
    #[test]
    fn an_update_is_fetched_waits_for_him_and_is_held_until_he_goes() {
        let pauses = Arc::new(AtomicU32::new(0));
        let counted = pauses.clone();
        let copy = Copy::with("whole", |_| Some(u64::MAX), move |d| {
            assert_eq!(d, MOMENT);
            counted.fetch_add(1, Ordering::SeqCst);
        });
        assert!(copy.updates.fetch().is_err(), "nothing was found yet");
        let mut installer = a_program();
        installer.resize(2_500_000, 0);
        // What is beside a program is what it may load.
        fs::create_dir_all(&copy.folder).unwrap();
        fs::write(copy.folder.join("version.dll"), "left").unwrap();
        copy.github.has("0.8.0", &installer);
        copy.updates.look(true).unwrap();
        copy.until(Stage::Found);
        copy.github.asked();

        assert!(copy.updates.restart(|| true, refused).is_err(), "it isn't here yet");
        assert!(copy.updates.stop().is_err(), "nothing is going on");
        assert!(copy.updates.at_quit().is_none());
        assert_eq!(copy.updates.fetch().unwrap().stage, Stage::Fetching);
        let size = installer.len() as u64;
        assert_eq!(
            copy.until(Stage::Ready),
            [(Stage::Fetching, 0), (Stage::Fetching, 1_400_000), (Stage::Fetching, 2_100_000), (Stage::Ready, size)],
        );
        assert_eq!(copy.updates.offered(), Some(("0.8.0".to_owned(), true)));
        assert!(copy.updates.fetch().is_err(), "it is here");

        let (asked, (gone, went)) = (AtomicU32::new(0), mpsc::channel());
        let begun = copy.updates.restart(
            move || asked.fetch_add(1, Ordering::SeqCst) == 3,
            move |held| gone.send(held).map_err(|e| e.to_string()),
        );
        assert!(begun.is_ok());
        assert_eq!(copy.until(Stage::Updating), [(Stage::Waiting, 0), (Stage::Updating, 0)]);
        let held = went.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(pauses.load(Ordering::SeqCst), 3, "until he had finished");
        assert_eq!(copy.github.asked(), [address("0.8.0")]);
        assert_eq!(copy.files(), ["Mister-Fritz_0.8.0_x64-setup.exe", WORD]);
        let status = copy.updates.status();
        assert_eq!((status.stage, status.failed), (Stage::Updating, None));
        // Nothing else begins while he goes, and it isn't put in twice.
        assert!(copy.updates.fetch().is_err() && copy.updates.restart(|| true, refused).is_err());
        assert!(copy.updates.look(true).is_err() && copy.updates.stop().is_err());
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

    /// Here, but not put in: he still offers it, and so he does after he is
    /// started anew, without fetching it again; unless it has changed, or
    /// there is a newer one yet. And he is waited for no longer than five
    /// minutes.
    #[test]
    fn one_that_is_here_waits_and_he_is_waited_for_so_long() {
        let pauses = Arc::new(AtomicU32::new(0));
        let counted = pauses.clone();
        let copy = Copy::with("again", |_| None, move |_| {
            counted.fetch_add(1, Ordering::SeqCst);
        });
        let installer = a_program();
        copy.github.has("0.8.0", &installer);
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        for _ in 0..2 {
            let s = copy.updates.restart(|| false, |_| Err("he can't".to_owned())).unwrap();
            assert_eq!(s.failed, None, "the last one's failure is over");
            copy.until(Stage::Updating);
            copy.until(Stage::Ready);
            assert_eq!(copy.updates.status().failed.as_deref(), Some("Couldn't update him: he can't."));
            assert_eq!(pauses.swap(0, Ordering::SeqCst), 5 * 60 * 4);
        }
        copy.github.asked();
        // As when he is started anew.
        *copy.updates.state() = State::default();
        copy.updates.look(false).unwrap();
        assert_eq!((copy.updates.status().stage, copy.updates.offered()), (Stage::Ready, Some(("0.8.0".to_owned(), true))));
        assert_eq!(copy.github.asked(), [LATEST]);
        // Windows lets go of it once what it had started is gone.
        let file = copy.folder.join("Mister-Fritz_0.8.0_x64-setup.exe");
        let until = Instant::now() + Duration::from_secs(30);
        while let Err(e) = fs::write(&file, "changed") {
            assert!(Instant::now() < until, "{e}");
            std::thread::sleep(Duration::from_millis(20));
        }
        // It is found out as it is put in, and has to be fetched again.
        copy.updates.restart(|| true, refused).unwrap();
        copy.until(Stage::Found);
        assert_eq!(copy.updates.status().failed.as_deref(), Some("Couldn't update him: its installer was changed after it was fetched."));
        assert!(copy.files() == [WORD] && !copy.updates.offered().unwrap().1);
        // And of a newer one yet, nothing is here.
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        copy.github.has("0.9.0", b"newer");
        copy.updates.look(false).unwrap();
        assert_eq!((copy.updates.status().stage, copy.updates.offered()), (Stage::Found, Some(("0.9.0".to_owned(), false))));
        assert!(copy.updates.at_quit().is_none());
    }

    /// *Cancel*: what was fetched goes, nothing is said to have gone wrong,
    /// and it may be asked for again. Waiting to restart, it stays.
    #[test]
    fn it_can_be_stopped_while_it_is_fetched_and_while_he_is_waited_for() {
        let copy = Copy::with("stopped", |_| Some(u64::MAX), |_| std::thread::sleep(Duration::from_millis(20)));
        let installer = vec![7; 3_000_000];
        copy.github.has("0.8.0", &installer);
        copy.updates.look(true).unwrap();
        copy.until(Stage::Found);
        // GitHub says nothing more, until they have stopped it.
        let (said, waits) = mpsc::channel::<()>();
        copy.github.serve(&address("0.8.0"), Served::Stalls(installer.clone(), Arc::new(Mutex::new(waits))));
        copy.updates.fetch().unwrap();
        while copy.updates.status().got == 0 {
            copy.heard.recv_timeout(Duration::from_secs(30)).unwrap();
        }
        let s = copy.updates.stop().unwrap();
        assert!(s.stopping && s.stage == Stage::Fetching);
        copy.updates.stop().expect("again, while it is stopping");
        said.send(()).unwrap();
        assert!(copy.until(Stage::Found).iter().all(|(_, got)| *got <= 1_500_000), "the rest of it isn't read");
        let s = copy.updates.status();
        assert_eq!((s.stage, s.stopping, s.failed), (Stage::Found, false, None));
        assert!(copy.files().is_empty(), "{:?}", copy.files());
        assert!(copy.updates.stop().is_err());

        // Stopped once the last of it had come: it isn't kept to go in later.
        let small = vec![7; 1_400_000];
        copy.github.has("0.8.0", &small);
        copy.updates.look(true).unwrap();
        copy.until(Stage::Found);
        let (said, waits) = mpsc::channel::<()>();
        copy.github.serve(&address("0.8.0"), Served::Stalls(small, Arc::new(Mutex::new(waits))));
        copy.updates.fetch().unwrap();
        while copy.updates.status().got == 0 {
            copy.heard.recv_timeout(Duration::from_secs(30)).unwrap();
        }
        copy.updates.stop().unwrap();
        said.send(()).unwrap();
        copy.until(Stage::Found);
        assert_eq!((copy.files().len(), copy.updates.status().failed), (0, None));

        copy.github.has("0.8.0", &installer);
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        assert!(copy.updates.stop().is_err(), "it is here, and nothing goes on");
        copy.updates.restart(|| false, refused).unwrap();
        copy.until(Stage::Waiting);
        let stopped = Instant::now();
        assert!(copy.updates.stop().unwrap().stopping);
        assert!(!copy.until(Stage::Ready).iter().any(|(stage, _)| *stage == Stage::Updating));
        assert!(stopped.elapsed() < Duration::from_secs(10), "at once, and not when he would have gone");
        let s = copy.updates.status();
        assert_eq!((s.stopping, s.failed), (false, None));
        assert_eq!(copy.files().len(), 2, "it and its word");
    }

    /// Quit from the tray, it goes in, and doesn't start him again; also
    /// where he was waited for to restart, which then comes to nothing.
    #[test]
    fn one_that_is_here_goes_in_as_he_is_quit() {
        let copy = Copy::with("quits", |_| Some(u64::MAX), |_| std::thread::sleep(Duration::from_millis(20)));
        copy.github.has("0.8.0", &a_program());
        copy.updates.look(true).unwrap();
        assert!(copy.updates.at_quit().is_none(), "it isn't here");
        copy.updates.fetch().expect("and nothing has changed");
        copy.until(Stage::Ready);
        let (quiet, (gone, went)) = (Arc::new(AtomicU32::new(0)), mpsc::channel());
        let finished = quiet.clone();
        copy.updates.restart(move || finished.load(Ordering::SeqCst) > 0, move |held| gone.send(held).map_err(|e| e.to_string())).unwrap();
        copy.until(Stage::Waiting);
        let held = copy.updates.at_quit().expect("it is here");
        assert!(runs(number(&held)));
        quiet.store(1, Ordering::SeqCst);
        // The wait ends, and starts nothing.
        assert!(matches!(went.recv_timeout(Duration::from_secs(30)), Err(mpsc::RecvTimeoutError::Disconnected)));
        assert_eq!(copy.updates.status().stage, Stage::Updating);
        // One Windows won't have is only logged: he is gone.
        let copy = Copy::new("quits-not");
        copy.github.has("0.8.0", b"his installer");
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        assert!(copy.updates.at_quit().is_none());
        // The menu says so where the owner would have it so, and it is told
        // nothing of coming back.
        let src = include_str!("updates.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]\nmod tests").unwrap()];
        assert!(code.contains("filter(|(_, here)| *here && crate::settings::peek(|s| s.updates.on_quit))"));
        assert!(code.contains("match self.held(&news, \"\") {"));
        assert!(code.contains("let held = self.held(news, AND_BACK)?;"));
    }

    /// Quit while the installer that was to restart him is being started:
    /// his leaving won't have that one, and it is ended first; then it goes
    /// in as he quits all the same.
    #[test]
    fn a_quit_as_he_restarts_puts_it_in_too() {
        let copy = Copy::new("quits-as-he-restarts");
        copy.github.has("0.8.0", &a_program());
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        let ((given, held), (let_on, waits)) = (mpsc::channel(), mpsc::channel::<()>());
        let leave = move |held: Held| {
            given.send(number(&held)).unwrap();
            let _ = waits.recv_timeout(Duration::from_secs(30));
            drop(held);
            Ok(())
        };
        copy.updates.restart(|| true, leave).unwrap();
        let pid = held.recv_timeout(Duration::from_secs(30)).unwrap();
        let updates = copy.updates;
        let (done, over) = mpsc::channel();
        let quits = std::thread::spawn(move || {
            let held = updates.at_quit();
            done.send(()).unwrap();
            held.map(|held| (runs(pid), runs(number(&held))))
        });
        assert!(over.recv_timeout(Duration::from_millis(300)).is_err(), "the first is still held");
        let_on.send(()).unwrap();
        assert_eq!(quits.join().unwrap(), Some((false, true)));
    }

    /// The same with nothing to go in: the first is ended before he is, and
    /// if he was still waited for, it isn't started.
    #[test]
    fn a_plain_quit_as_he_restarts_leaves_nothing_held() {
        let copy = Copy::with("quits-plainly", |_| Some(u64::MAX), |_| std::thread::sleep(Duration::from_millis(20)));
        copy.github.has("0.8.0", &a_program());
        assert!(!copy.updates.restarting());
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        assert!(!copy.updates.restarting());
        let ((given, held), (let_on, waits)) = (mpsc::channel(), mpsc::channel::<()>());
        let leave = move |held: Held| {
            given.send(()).unwrap();
            let _ = waits.recv_timeout(Duration::from_secs(30));
            drop(held);
            Ok(())
        };
        copy.updates.restart(|| true, leave).unwrap();
        held.recv_timeout(Duration::from_secs(30)).unwrap();
        assert!(copy.updates.restarting());
        let updates = copy.updates;
        let (done, over) = mpsc::channel();
        let quits = std::thread::spawn(move || {
            updates.stand_down();
            done.send(()).unwrap();
        });
        assert!(over.recv_timeout(Duration::from_millis(300)).is_err(), "it is still held");
        let_on.send(()).unwrap();
        quits.join().unwrap();
        assert_eq!(copy.updates.status().stage, Stage::Ready);

        let quiet = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (went, goes) = mpsc::channel();
        let asked = quiet.clone();
        copy.updates.restart(move || asked.load(Ordering::SeqCst), move |_| went.send(()).map_err(|e| e.to_string())).unwrap();
        assert!(copy.updates.restarting());
        copy.updates.stand_down();
        quiet.store(true, Ordering::SeqCst);
        // It lets go of what it was to do, undone.
        assert_eq!(goes.recv_timeout(Duration::from_secs(30)), Err(mpsc::RecvTimeoutError::Disconnected));
    }

    /// Fetched, and he is started again before it went in: he knows it at
    /// once, with nobody asked and the daily look off. Not if it isn't right
    /// any more, or not newer; and one that was taken back since, or that
    /// there is a newer one than, goes.
    #[test]
    fn one_fetched_before_he_was_started_again_is_taken_up() {
        let copy = Copy::with("taken-up", |_| Some(u64::MAX), |d| assert_ne!(d, ROUND, "enough"));
        let mut word = word("0.8.0", b"his installer");
        word.truncate(word.len() - 1);
        word.extend_from_slice(br#", "new": {"version": "0.8.0", "notes": ["One."]}}"#);
        copy.github.has("0.8.0", b"his installer");
        copy.github.serve(LATEST, Served::Body(word));
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        copy.github.asked();
        let (file, kept) = ("Mister-Fritz_0.8.0_x64-setup.exe", copy.folder.join(WORD));
        let anew = || *copy.updates.state() = State::default();
        anew();
        fs::write(copy.folder.join("Mister-Fritz_0.7.0_x64-setup.exe"), "left").unwrap();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| copy.updates.watch(|| false))).is_err());
        let s = copy.updates.status();
        assert_eq!((s.stage, s.version.as_deref(), s.notes, s.size, s.looked), (Stage::Ready, Some("0.8.0"), vec!["One.".to_owned()], 13, None));
        assert_eq!(copy.updates.offered(), Some(("0.8.0".to_owned(), true)));
        assert!(copy.github.asked().is_empty());
        assert_eq!(copy.files(), [file, WORD], "and what else was there went");

        let good = fs::read(&kept).unwrap();
        fs::write(copy.folder.join("Mister-Fritz_0.7.0_x64-setup.exe"), "his installer").unwrap();
        for bad in [b"{}".to_vec(), self::word("0.7.0", b"his installer"), self::word("0.8.0", b"another"), Vec::new()] {
            anew();
            fs::write(&kept, bad).unwrap();
            copy.updates.take_up();
            assert_eq!(copy.updates.status().stage, Stage::Idle);
        }
        // A look that has begun meanwhile goes on, and if it comes to
        // nothing he has this one all the same.
        fs::write(&kept, good).unwrap();
        for stage in [Stage::Looking, Stage::Newest] {
            anew();
            copy.updates.state().stage = stage;
            copy.updates.take_up();
            let has = copy.updates.offered().is_some();
            assert_eq!((copy.updates.status().stage, has), (stage, stage == Stage::Looking));
        }
        anew();
        copy.github.serve(LATEST, Served::Fails("it broke"));
        copy.updates.state().here = true;
        assert!(copy.updates.look(true).is_err());
        assert_eq!(copy.updates.status().stage, Stage::Ready);
        anew();
        copy.updates.take_up();
        assert_eq!(copy.updates.status().stage, Stage::Ready);
        copy.github.has("0.7.0", b"the one before");
        copy.updates.look(false).unwrap();
        assert_eq!((copy.updates.status().stage, copy.files().len()), (Stage::Newest, 0));
    }

    /// Whatever goes wrong, he stays, says why, and may be asked again.
    #[test]
    fn an_update_that_fails_leaves_him_as_he_was() {
        let fails = |copy: &Copy, why: &str| {
            copy.updates.look(true).unwrap();
            copy.until(Stage::Found);
            copy.updates.fetch().unwrap();
            copy.until(Stage::Found);
            let s = copy.updates.status();
            let failed = s.failed.unwrap_or_default();
            assert!(failed.starts_with("Couldn't fetch it: ") && failed.contains(why), "{failed}");
            assert_eq!((s.stage, s.version.as_deref()), (Stage::Found, Some("0.8.0")));
        };
        // Here and right, but not to be put in.
        let stays = |copy: &Copy, why: &str| {
            copy.updates.look(true).unwrap();
            copy.until(Stage::Ready);
            copy.updates.restart(|| true, refused).unwrap();
            copy.until(Stage::Ready);
            let failed = copy.updates.status().failed.unwrap_or_default();
            assert!(failed.starts_with("Couldn't update him: ") && failed.contains(why), "{failed}");
        };
        let copy = Copy::new("wrong");
        copy.github.has("0.8.0", b"his installer");
        copy.github.serve(&address("0.8.0"), Served::Body(b"not installer".to_vec()));
        fails(&copy, "what came isn't what its release says it is");
        copy.github.serve(&address("0.8.0"), Served::Fails("the download stopped: it timed out"));
        fails(&copy, "the connection to GitHub broke off");
        assert!(copy.files().is_empty(), "nothing of it is kept");
        copy.github.serve(&address("0.8.0"), Served::Panics);
        fails(&copy, "it stopped unexpectedly");
        // Right, but nothing Windows will run.
        copy.github.has("0.8.0", b"his installer");
        copy.updates.look(true).unwrap();
        copy.updates.fetch().unwrap();
        copy.until(Stage::Ready);
        stays(&copy, "Windows wouldn't start its installer: ");
        assert_eq!(copy.files().len(), 2, "it and its word");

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
            stays(&full, "Windows wouldn't start its installer: ");
        }
        let enough = Copy::with("room", |_| Some(1_000_000_013), |_| {});
        enough.github.has("0.8.0", b"his installer");
        enough.updates.look(true).unwrap();
        enough.updates.fetch().unwrap();
        enough.until(Stage::Ready);
        let since = Copy::with("since", |_| Some(999_999_999), |_| {});
        fs::create_dir_all(&since.folder).unwrap();
        fs::write(since.folder.join("Mister-Fritz_0.8.0_x64-setup.exe"), b"his installer").unwrap();
        since.github.has("0.8.0", b"his installer");
        stays(&since, "it needs 1.0 GB free on ");
        assert!(since.updates.status().failed.unwrap().ends_with("which has 0.9 GB."));
    }

    /// From the look at it until it is started, nobody can put another in
    /// its place.
    #[test]
    fn the_installer_cant_be_changed_between_the_look_and_the_start() {
        let at = crate::scratch::run().join("updates-kept");
        let _ = fs::remove_dir_all(&at);
        fs::create_dir_all(&at).unwrap();
        let file = at.join("setup.exe");
        fs::write(&file, b"right").unwrap();
        let news = News { version: "0.8.0".into(), size: 5, sha256: hash(b"right"), notes: Vec::new() };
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
        let at = crate::scratch::run().join("updates-held");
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
        assert!(code.contains(r#"Self::start_with(installer, &format!("{SWITCHES}{then} /D={}", home.display()), kept)"#));
        let tried = include_str!("../../../scripts/try_installer.py");
        assert!(tried.contains(&format!("AS_HE_UPDATES = \"{SWITCHES}{AND_BACK}\"")));
        assert!(tried.contains("f\"{AS_HE_UPDATES} /D={at.program}\""));
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        assert_eq!(format!("{}_", conf["productName"].as_str().unwrap()).replace(' ', "-"), NAME_BEFORE);
        assert!(version(conf["version"].as_str().unwrap()).is_some(), "he can tell how old he is");
        let flow = include_str!("../../../.github/workflows/installer.yml");
        assert!(flow.contains(r#"printf '{"version": "%s", "size": %s, "sha256": "%s", "new": %s}\n'"#));
        assert!(flow.contains(r#"for file in *; do mv "$file" "${file// /-}"; done"#));
    }

    /// A build from the repository has no uninstaller beside it, and a debug
    /// build never counts as installed. Nor does this one.
    #[test]
    fn only_a_copy_his_installer_put_there_can_be_updated() {
        let at = crate::scratch::run().join("updates-copy");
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
            *copy.updates.state() = State { news: s.news.clone(), failed: s.failed.clone(), ..*s };
            copy.updates.status()
        };
        is(&now(&s), "newest");
        let notes = vec!["He updates himself.".to_owned(), "His cards line up.".to_owned()];
        (s.stage, s.news) = (Stage::Found, Some(News { version: "0.8.0".into(), size: 127_624_618, sha256: String::new(), notes }));
        is(&now(&s), "found");
        (s.stage, s.got) = (Stage::Fetching, 34_603_008);
        is(&now(&s), "fetching");
        (s.stage, s.got, s.here) = (Stage::Ready, 0, true);
        is(&now(&s), "ready");
        use Stage::{Fetching, Found, Idle, Looking, Newest, Ready, Updating, Waiting};
        let stages = [Idle, Looking, Newest, Found, Fetching, Ready, Waiting, Updating].map(|s| serde_json::to_value(s).unwrap());
        assert_eq!(serde_json::Value::from(stages.to_vec()), fixture["updateStages"]);
    }
}
