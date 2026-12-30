//! The web server at the cinema's door, Caddy (plan 29, C21): it reads what
//! comes to the forwarded port, and passes on what carries an evening's word
//! (cinema_door.rs). Fetched by the desk on a click in Settings › Plex, from
//! its makers' own release, and never in Fritz's installer.
//!
//! A stranger's knock is read by it before anything else is, so it is kept
//! current. The version this Fritz was tried with is written here, and its
//! makers' page is asked for the newest: at a fetch, which takes that one, and
//! about once a day while there is a cinema, for Settings to say so. A newer
//! one is only taken if it is the same Caddy, 2, whose settings these are.
//! What comes is kept only if it has the SHA-256 its makers' page gives, over
//! https: the page vouches for it, as nobody signs its programs for Windows.
//! It runs in a box all the same.
//!
//! In `door\server` in his folder it is one file with its version in its name,
//! so that a newer one can be put beside one that runs. voice_fetch.rs's
//! network and checks do the fetching.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::updates;
use crate::voice_fetch::{failed, follow, is_right, rename, room_for, unpack, FetchError, Fetches, Files, MakeTransport, Progress, Transport};

/// What Settings › Plex hears while a fetch runs, at its end, and when a newer
/// one is found: a [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "door:server";
/// Names nobody: not the PC, its owner, nor Fritz.
pub const USER_AGENT: &str = "zip-fetch/1";
const WHAT: &str = "the web server";
const LATEST: &str = "https://api.github.com/repos/caddyserver/caddy/releases/latest";
const RELEASES: &str = "https://github.com/caddyserver/caddy/releases/download";
const NEWS_MOST: usize = 2_000_000;
/// The one entry of its zip that is kept.
const ENTRY: &str = "caddy.exe";
/// What it is unpacked, about; and more than its zip will ever be.
const UNPACKED: u64 = 60_000_000;
const ZIP_MOST: u64 = 200_000_000;
/// How long what was found is good for.
const FRESH: Duration = Duration::from_secs(20 * 60 * 60);
/// And how long it is before they are asked again, who couldn't be.
const SOON: Duration = Duration::from_secs(10 * 60);

/// One there is to fetch.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Offer {
    version: String,
    size: u64,
    sha256: String,
}

impl Offer {
    /// The version this Fritz was tried with.
    fn tried() -> Self {
        Self {
            version: "2.11.9".to_owned(),
            size: 18_384_117,
            sha256: "ad93112d335ee687100c4c9f11bced16ca590377976b7fe7883882b9e797e472".to_owned(),
        }
    }

    fn zip(&self) -> String {
        format!("caddy_{}_windows_amd64.zip", self.version)
    }

    fn url(&self) -> String {
        format!("{RELEASES}/v{}/{}", self.version, self.zip())
    }
}

/// "2.11.9" as numbers, if it is a version of Caddy 2 as its makers write one
/// that is finished.
fn numbers(version: &str) -> Option<[u32; 3]> {
    let parts: Vec<u32> = version.split('.').map(|p| p.parse().ok().filter(|n: &u32| n.to_string() == p)).collect::<Option<_>>()?;
    <[u32; 3]>::try_from(parts).ok().filter(|n| n[0] == 2)
}

/// Where it is kept: in his folder, `home`.
#[must_use]
pub fn dir(home: &Path) -> PathBuf {
    home.join("door").join("server")
}

fn program_of(version: &str) -> String {
    format!("caddy-{version}.exe")
}

fn version_of(name: &str) -> Option<&str> {
    name.strip_prefix("caddy-")?.strip_suffix(".exe").filter(|v| numbers(v).is_some())
}

/// The newest that is there. It was checked as it was put there, whole.
fn newest_in(dir: &Path) -> Option<(String, PathBuf)> {
    let there = left_in(dir).filter_map(|(name, path)| Some((version_of(&name)?.to_owned(), path)));
    there.max_by_key(|(version, _)| numbers(version))
}

/// Its program, if it is there.
#[must_use]
pub fn program(home: &Path) -> Option<PathBuf> {
    newest_in(&dir(home)).map(|(_, path)| path)
}

/// What fetches leave in his folder, by name: what Remove takes away.
fn removable(name: &str) -> bool {
    name.starts_with("caddy") && [".exe", ".zip", ".part"].iter().any(|end| name.ends_with(end))
}

fn left_in(dir: &Path) -> impl Iterator<Item = (String, PathBuf)> {
    let there = fs::read_dir(dir).into_iter().flatten().flatten();
    there.map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).filter(|(name, _)| removable(name))
}

/// What a fetch was in the middle of when Fritz last stopped, and any version
/// but the newest, removed: for his start, before anything runs.
pub fn clear_unfinished(home: &Path) {
    let dir = dir(home);
    let newest = newest_in(&dir).map(|(_, path)| path);
    for (name, path) in left_in(&dir) {
        if name.ends_with(".part") || (version_of(&name).is_some() && Some(&path) != newest.as_ref()) {
            let _ = fs::remove_file(path);
        }
    }
}

// ── Which is the newest ───────────────────────────────────────────────────

/// Its makers' word on their newest, as much of it as counts.
#[derive(Deserialize)]
struct Release {
    tag_name: String,
    assets: Vec<Asset>,
}

#[derive(Deserialize)]
struct Asset {
    name: String,
    size: u64,
    #[serde(default)]
    digest: Option<String>,
}

fn offer_of(said: &[u8]) -> Option<Offer> {
    let release: Release = serde_json::from_slice(said).ok()?;
    let version = release.tag_name.strip_prefix('v').filter(|v| numbers(v).is_some())?.to_owned();
    let mut offer = Offer { version, size: 0, sha256: String::new() };
    let zip = release.assets.into_iter().find(|a| a.name == offer.zip())?;
    offer.size = zip.size;
    offer.sha256 = zip.digest?.strip_prefix("sha256:")?.to_ascii_lowercase();
    let whole = offer.sha256.len() == 64 && offer.sha256.bytes().all(|b| b.is_ascii_hexdigit());
    (whole && (1..=ZIP_MOST).contains(&offer.size)).then_some(offer)
}

fn ask(net: &mut dyn Transport) -> Result<Offer, String> {
    let mut said = Vec::new();
    follow(net, LATEST, &mut |piece| {
        said.extend_from_slice(piece);
        if said.len() > NEWS_MOST { Err("its answer is too long".to_owned()) } else { Ok(()) }
    })?;
    offer_of(&said).ok_or_else(|| "its answer names none for this PC".to_owned())
}

/// The newer of the two.
fn best(found: Option<Offer>) -> Offer {
    let tried = Offer::tried();
    found.filter(|f| numbers(&f.version) > numbers(&tried.version)).unwrap_or(tried)
}

#[derive(Default)]
struct Found {
    /// When they are asked again.
    again: Option<Instant>,
    newest: Option<Offer>,
}

impl Found {
    /// What came of asking them.
    fn heard(&mut self, went: Result<Offer, String>, now: Instant) {
        match went {
            Ok(offer) => (self.again, self.newest) = (Some(now + FRESH), Some(offer)),
            // The one this Fritz knows does as well.
            Err(why) => {
                self.again = Some(now + SOON);
                tracing::info!("the web server's makers couldn't be asked for their newest: {why}");
            }
        }
    }
}

fn found() -> MutexGuard<'static, Found> {
    static FOUND: Mutex<Found> = Mutex::new(Found { again: None, newest: None });
    FOUND.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ask its makers which is the newest, on a thread of its own, unless that was
/// done lately. `tell` hears when there is something to say.
pub fn look(home: &Path, net: MakeTransport, tell: impl Fn(&Status) + Send + 'static) {
    {
        let mut found = found();
        if newest_in(&dir(home)).is_none() || found.again.is_some_and(|at| Instant::now() < at) {
            return;
        }
        found.again = Some(Instant::now() + FRESH);
    }
    let home = home.to_owned();
    let looks = std::thread::Builder::new().name("door-news".into()).spawn(move || {
        let went = net().and_then(|mut net| ask(net.as_mut()));
        found().heard(went, Instant::now());
        let now = status(&home, true);
        if now.newer.is_some() {
            tell(&now);
        }
    });
    if let Err(e) = looks {
        tracing::warn!(error = %e, "nobody looks for a newer web server");
    }
}

// ── Fetching it ───────────────────────────────────────────────────────────

fn fetch(
    offer: &Offer,
    dir: &Path,
    free: fn(&Path) -> Option<u64>,
    net: &mut dyn Transport,
    tell: &mut dyn FnMut(&Progress),
) -> Result<Vec<String>, FetchError> {
    fs::create_dir_all(dir).map_err(|e| failed("his folder")(e.to_string()))?;
    if newest_in(dir).is_some_and(|(mine, _)| numbers(&mine) >= numbers(&offer.version)) {
        return Ok(Vec::new());
    }
    let (name, zip) = (offer.zip(), dir.join(offer.zip()));
    if !is_right(&zip, offer.size, &offer.sha256) {
        room_for(dir, offer.size + UNPACKED, free).map_err(failed("his folder"))?;
        Files { net, tell, got: 0, of: offer.size }.fetch(&name, &offer.url(), &zip, offer.size, &offer.sha256)?;
    }
    let program = program_of(&offer.version);
    let part = format!("{program}.part");
    let into = dir.join(&part);
    let put = unpack(&zip, dir, |entry| Ok((entry == ENTRY).then(|| vec![part.clone()])))
        .and_then(|()| if into.is_file() { Ok(()) } else { Err(format!("it has no {ENTRY}")) })
        .and_then(|()| rename(&into, &dir.join(&program)).map_err(|e| format!("couldn't put it in place: {e}")));
    if put.is_err() {
        let _ = fs::remove_file(&into);
    }
    put.map_err(failed(&name))?;
    // One that runs just now stays until his next start.
    for (left, path) in left_in(dir) {
        if left != program {
            let _ = fs::remove_file(path);
        }
    }
    Ok(vec![name])
}

/// Whether the door has its web server, and any fetch: what
/// `web_server_status` answers and [`STATUS_EVENT`] says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// The cinema is switched on (cinema_door::wanted): else Settings has no row
    /// for it.
    pub wanted: bool,
    pub here: bool,
    /// Which one is.
    pub version: Option<String>,
    /// And which its makers have now, if that is newer.
    pub newer: Option<String>,
    /// Anything of it is there: what Remove takes away.
    pub anything: bool,
    /// A fetch under way: how far.
    pub fetching: Option<Progress>,
    /// Why the last fetch failed: the file, and why.
    pub failed: Option<String>,
    /// What a fetch fetches, in bytes.
    pub size: u64,
}

fn status_of(fetches: &Fetches, dir: &Path, wanted: bool, newest: Option<Offer>) -> Status {
    // The fetch first: see voice_fetch.rs.
    let (fetching, failed) = fetches.standing();
    let version = newest_in(dir).map(|(version, _)| version);
    let offer = best(newest);
    let old = version.as_ref().is_some_and(|mine| numbers(mine) < numbers(&offer.version));
    let size = if version.is_some() && !old { 0 } else { offer.size };
    Status {
        wanted,
        here: version.is_some(),
        version,
        newer: old.then_some(offer.version),
        anything: left_in(dir).next().is_some(),
        fetching,
        failed,
        size,
    }
}

fn fetches() -> &'static Fetches {
    static FETCHES: OnceLock<Fetches> = OnceLock::new();
    FETCHES.get_or_init(Fetches::default)
}

/// Whether the door of the brain in `home` has its web server, and how any
/// fetch stands. `wanted` is whether the cinema is switched on.
#[must_use]
pub fn status(home: &Path, wanted: bool) -> Status {
    status_of(fetches(), &dir(home), wanted, found().newest.clone())
}

/// Fetch the newest for the brain in `home`, on a thread of its own, unless a
/// fetch is already under way. `tell` hears how it goes. What it answers is
/// the status as the fetch starts.
pub fn start(home: &Path, net: MakeTransport, tell: impl Fn(&Status) + Send + 'static) -> Result<Status, String> {
    let (into, at) = (dir(home), home.to_owned());
    fetches().run(
        WHAT,
        net,
        move |net, tell| {
            tell(&Progress::default());
            let went = ask(net);
            found().heard(went, Instant::now());
            let offer = best(found().newest.clone());
            fetch(&offer, &into, updates::free, net, tell)
        },
        move || tell(&status(&at, true)),
        |_| {},
    )?;
    Ok(status(home, true))
}

/// Stop the fetch under way, if there is one. Its end is told as any
/// fetch's is.
pub fn stop(home: &Path, wanted: bool) -> Status {
    fetches().stop();
    status(home, wanted)
}

/// The program and what fetches leave beside it taken away. The folder
/// stays: the door's box has been let into it.
fn remove_with(fetches: &Fetches, dir: &Path) -> Result<(), String> {
    fetches.idle(WHAT, || {
        left_in(dir).try_for_each(|(_, path)| {
            fs::remove_file(path).map_err(|e| format!("it couldn't be deleted, as the door may be open ({e}): try again once the evening is over"))
        })
    })??;
    tracing::info!("the web server: removed");
    Ok(())
}

/// Remove it from the brain in `home`, unless a fetch is under way.
pub fn remove(home: &Path, wanted: bool) -> Result<Status, String> {
    remove_with(fetches(), &dir(home))?;
    Ok(status(home, wanted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::windows::process::CommandExt;
    use crate::voice_fetch::tests::{scratch, sha, zipped, Fake};

    fn plenty(_: &Path) -> Option<u64> {
        Some(1 << 40)
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    /// Its makers' page, with `version` as their newest, and that to fetch.
    fn makers(version: &str, program: &[u8]) -> (Offer, Fake) {
        let zip = zipped(&[("LICENSE", b"free"), (ENTRY, program), ("README.md", b"read")], true);
        let offer = Offer { version: version.to_owned(), size: zip.len() as u64, sha256: sha(&zip) };
        let said = serde_json::json!({
            "tag_name": format!("v{version}"),
            "assets": [
                { "name": format!("caddy_{version}_linux_amd64.tar.gz"), "size": 5, "digest": null },
                { "name": offer.zip(), "size": offer.size, "digest": format!("sha256:{}", offer.sha256), "uploader": {} },
            ],
        });
        let mut net = Fake::default();
        net.served.insert(LATEST.to_owned(), said.to_string().into_bytes());
        net.served.insert(offer.url(), zip);
        (offer, net)
    }

    #[test]
    fn a_version_is_one_of_caddy_2_that_is_finished() {
        assert_eq!(numbers("2.11.9"), Some([2, 11, 9]));
        for not in ["2.11", "2.11.9.1", "2.12.0-beta.1", "3.0.0", "2.011.9", "2.+1.9", "", "2..9", "2.11.9/../x"] {
            assert_eq!(numbers(not), None, "{not}");
        }
        assert_eq!(version_of("caddy-2.11.9.exe"), Some("2.11.9"));
        assert!(version_of("caddy.exe").is_none() && version_of("caddy-3.0.0.exe").is_none());
    }

    #[test]
    fn its_makers_are_asked_for_the_newest() {
        let (offer, mut net) = makers("2.12.0", b"serves");
        assert_eq!(ask(&mut net), Ok(offer.clone()));
        assert_eq!(best(Some(offer.clone())), offer);
        assert_eq!(best(Some(Offer { version: "2.9.0".into(), ..offer })), Offer::tried(), "never one older than was tried");
        assert_eq!(best(None), Offer::tried());
        // What isn't an answer to that is no offer.
        for (from, to) in [("sha256:", "md5:"), ("v2.12.0", "v3.0.0"), ("windows", "wndows"), ("tag_name", "name")] {
            let (_, mut net) = makers("2.12.0", b"serves");
            let said = net.served.get_mut(LATEST).unwrap();
            *said = String::from_utf8(said.clone()).unwrap().replace(from, to).into_bytes();
            assert!(ask(&mut net).is_err(), "{from}");
        }
        net.served.insert(LATEST.to_owned(), vec![b' '; NEWS_MOST + 1]);
        assert_eq!(ask(&mut net), Err("its answer is too long".to_owned()));
        // They are left alone for a day, but not after a line that was down.
        let (mut found, now) = (Found { again: None, newest: None }, Instant::now());
        found.heard(Ok(Offer::tried()), now);
        assert_eq!((found.again, found.newest.is_some()), (Some(now + FRESH), true));
        found.heard(Err("no line".to_owned()), now);
        assert_eq!((found.again, found.newest.is_some()), (Some(now + SOON), true));
    }

    #[test]
    fn it_is_fetched_checked_and_all_that_is_kept() {
        let (dir, (offer, mut net)) = (scratch("server-all"), makers("2.11.9", b"serves"));
        let mut told = Vec::new();
        assert_eq!(fetch(&offer, &dir, plenty, &mut net, &mut |p| told.push(p.got)).unwrap(), ["caddy_2.11.9_windows_amd64.zip"]);
        assert_eq!(told.last(), Some(&offer.size));
        assert_eq!(names(&dir), ["caddy-2.11.9.exe"]);
        assert_eq!(fs::read(dir.join("caddy-2.11.9.exe")).unwrap(), b"serves");
        assert!(fetch(&offer, &dir, plenty, &mut net, &mut |_| {}).unwrap().is_empty());
        assert_eq!(net.asked.len(), 1, "it is fetched once");
        // A newer one, beside one that runs: Windows deletes no such program.
        let held = std::os::windows::fs::OpenOptionsExt::share_mode(fs::OpenOptions::new().read(true), 1).open(dir.join("caddy-2.11.9.exe")).unwrap();
        let (newer, mut net) = makers("2.12.0", b"serves better");
        fetch(&newer, &dir, plenty, &mut net, &mut |_| {}).unwrap();
        assert_eq!(names(&dir), ["caddy-2.11.9.exe", "caddy-2.12.0.exe"]);
        assert_eq!(newest_in(&dir).unwrap().1, dir.join("caddy-2.12.0.exe"));
        assert!(fetch(&offer, &dir, plenty, &mut net, &mut |_| {}).unwrap().is_empty(), "never an older one again");
        drop(held);
    }

    #[test]
    fn what_isnt_what_its_makers_say_isnt_kept() {
        let (dir, (offer, mut net)) = (scratch("server-wrong"), makers("2.11.9", b"serves"));
        let other = Offer { sha256: sha(b"another"), ..offer.clone() };
        assert!(fetch(&other, &dir, plenty, &mut net, &mut |_| {}).unwrap_err().to_string().contains("SHA-256"));
        assert!(names(&dir).is_empty());
        let zip = zipped(&[("README.md", b"read")], true);
        let empty = Offer { size: zip.len() as u64, sha256: sha(&zip), ..offer.clone() };
        net.served.insert(offer.url(), zip);
        assert!(fetch(&empty, &dir, plenty, &mut net, &mut |_| {}).unwrap_err().to_string().contains("it has no caddy.exe"));
        assert!(!names(&dir).iter().any(|n| n.ends_with(".exe") || n.ends_with(".part")));
        assert!(fetch(&offer, &dir, |_| Some(3), &mut net, &mut |_| {}).unwrap_err().to_string().contains("GB free"));
    }

    #[test]
    fn a_start_keeps_the_newest_and_remove_takes_all() {
        let home = scratch("server-clear");
        let its = dir(&home);
        fs::create_dir_all(&its).unwrap();
        for name in ["caddy-2.9.1.exe", "caddy-2.11.9.exe", "caddy-2.12.0.exe.part", "caddy_2.12.0_windows_amd64.zip", "the owner's.txt"] {
            fs::write(its.join(name), "x").unwrap();
        }
        clear_unfinished(&home);
        assert_eq!(names(&its), ["caddy-2.11.9.exe", "caddy_2.12.0_windows_amd64.zip", "the owner's.txt"]);
        assert_eq!(program(&home), Some(its.join("caddy-2.11.9.exe")));
        remove_with(&Fetches::default(), &its).unwrap();
        assert_eq!(names(&its), ["the owner's.txt"]);
        assert_eq!(program(&home), None);
    }

    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let (dir, fetches) = (scratch("server-status"), Fetches::default());
        let tried = Offer::tried();
        let none = status_of(&fetches, &dir, true, None);
        fs::write(dir.join("caddy-2.11.9.exe"), "x").unwrap();
        let here = status_of(&fetches, &dir, true, None);
        let newer = status_of(&fetches, &dir, true, Some(Offer { version: "2.12.0".into(), size: 18_500_000, ..tried.clone() }));
        let part = Status { anything: true, ..none.clone() };
        let far = Progress { file: tried.zip(), got: 5_242_880, of: tried.size };
        for (name, status) in [
            ("unwanted", Status { wanted: false, ..none.clone() }),
            ("fetching", Status { fetching: Some(far), ..part.clone() }),
            ("failed", Status { failed: Some(format!("{}: the connection was dropped", tried.zip())), ..part }),
            ("here", here),
            ("newer", newer),
            ("none", none),
        ] {
            assert_eq!(serde_json::to_value(status).unwrap(), fixture["webServerSamples"][name], "{name}");
        }
    }

    /// A live check, by hand: its makers' page, and about 18 MB from it.
    /// `cargo test -- --ignored --nocapture the_real_web_server`
    #[test]
    #[ignore = "fetches about 18 MB"]
    fn the_real_web_server() {
        let dir = scratch("server-real");
        let mut net = crate::voice_fetch::winhttp(USER_AGENT)().unwrap();
        let newest = ask(net.as_mut()).unwrap();
        println!("{newest:?}");
        let offer = best(Some(newest));
        fetch(&offer, &dir, updates::free, net.as_mut(), &mut |_| {}).unwrap();
        let said = std::process::Command::new(newest_in(&dir).unwrap().1).arg("version").creation_flags(0x0800_0000).output().unwrap().stdout;
        assert!(String::from_utf8_lossy(&said).starts_with(&format!("v{}", offer.version)));
        let _ = fs::remove_dir_all(dir);
    }
}
