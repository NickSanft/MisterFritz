//! The cinema's converter, ffmpeg: it cuts a film into the pieces a browser
//! is sent (plan 29, C19). Fetched by the desk on a click in Settings › Plex,
//! from its maker's own release, and never in Fritz's installer.
//!
//! In `converter` in his folder it is one file, `ffmpeg.exe`, checked before
//! it is put there. The cinema's box may read that folder, and nothing but
//! the cinema runs what is in it: in the same box, on a film Fritz hands in.
//!
//! voice_fetch.rs's network and checks do the fetching.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Serialize;

use crate::updates;
use crate::voice_fetch::{
    failed, is_right, rename, room_for, unpack, FetchError, Fetches, Files, MakeTransport, Progress, Transport,
};

/// What Settings › Plex hears while a fetch runs, and at its end: a
/// [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "converter:status";
/// Names nobody: not the PC, its owner, nor Fritz.
pub const USER_AGENT: &str = "zip-fetch/1";
/// What a fetch calls it when it fails.
const WHAT: &str = "the converter";
const PROGRAM: &str = "ffmpeg.exe";

/// The version this one of Fritz's was tried with, as its maker packs it.
struct Pin {
    zip: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
    /// The one entry of it that is kept.
    entry: &'static str,
    unpacked: u64,
    unpacked_sha256: &'static str,
}

const FFMPEG: Pin = Pin {
    zip: "ffmpeg-9.1-essentials_build.zip",
    url: "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip",
    size: 119_467_219,
    sha256: "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd",
    entry: "ffmpeg-9.1-essentials_build/bin/ffmpeg.exe",
    unpacked: 110_590_976,
    unpacked_sha256: "ed8f66cb877087a96f5bbb40a2944f0e764f2ad8870d5cb647360d912e62bc07",
};

/// Where it is kept: in his folder, `home`.
#[must_use]
pub fn dir(home: &Path) -> PathBuf {
    home.join("converter")
}

/// Where the program is, or would be.
#[must_use]
pub fn program(home: &Path) -> PathBuf {
    dir(home).join(PROGRAM)
}

/// Whether it is there, by its size: it was checked as it was put there.
fn here(dir: &Path, pin: &Pin) -> bool {
    fs::metadata(dir.join(PROGRAM)).is_ok_and(|m| m.is_file() && m.len() == pin.unpacked)
}

/// What fetches leave in his folder, by name: what Remove takes away.
fn removable(name: &str) -> bool {
    name == PROGRAM || name.ends_with(".zip") || name.ends_with(".part")
}

fn left_in(dir: &Path) -> impl Iterator<Item = (String, PathBuf)> {
    let there = fs::read_dir(dir).into_iter().flatten().flatten();
    there.map(|e| (e.file_name().to_string_lossy().into_owned(), e.path())).filter(|(name, _)| removable(name))
}

/// What a fetch was in the middle of when Fritz last stopped, removed: for
/// his start, before another can begin.
pub fn clear_unfinished(home: &Path) {
    for (name, path) in left_in(&dir(home)) {
        if name.ends_with(".part") {
            let _ = fs::remove_file(path);
        }
    }
}

fn fetch(
    pin: &Pin,
    dir: &Path,
    free: fn(&Path) -> Option<u64>,
    net: &mut dyn Transport,
    tell: &mut dyn FnMut(&Progress),
) -> Result<Vec<String>, FetchError> {
    fs::create_dir_all(dir).map_err(|e| failed("his folder")(e.to_string()))?;
    tell(&Progress::default());
    if here(dir, pin) {
        return Ok(Vec::new());
    }
    let zip = dir.join(pin.zip);
    if !is_right(&zip, pin.size, pin.sha256) {
        room_for(dir, pin.size + pin.unpacked, free).map_err(failed("his folder"))?;
        Files { net, tell, got: 0, of: pin.size }.fetch(pin.zip, pin.url, &zip, pin.size, pin.sha256)?;
    }
    put_in(pin, dir, &zip).map_err(failed(pin.zip))?;
    // What an older version came in, too.
    for (name, path) in left_in(dir) {
        if name != PROGRAM {
            let _ = fs::remove_file(path);
        }
    }
    Ok(vec![pin.zip.to_owned()])
}

/// The program out of its zip, kept only if it is the one pinned.
fn put_in(pin: &Pin, dir: &Path, zip: &Path) -> Result<(), String> {
    let part = format!("{PROGRAM}.part");
    let fresh = dir.join(&part);
    unpack(zip, dir, |name| Ok((name == pin.entry).then(|| vec![part.clone()])))?;
    let result = if is_right(&fresh, pin.unpacked, pin.unpacked_sha256) {
        rename(&fresh, &dir.join(PROGRAM)).map_err(|e| format!("couldn't put it in place: {e}"))
    } else {
        Err(format!("what is in it isn't the {PROGRAM} pinned"))
    };
    if result.is_err() {
        let _ = fs::remove_file(&fresh);
    }
    result
}

/// Whether the cinema has its converter, and any fetch: what
/// `converter_status` answers and [`STATUS_EVENT`] says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// There is a cinema for it, and that is on: else Settings has no row
    /// for it.
    pub wanted: bool,
    pub here: bool,
    /// Anything of it is there: what Remove takes away.
    pub anything: bool,
    /// A fetch under way: how far.
    pub fetching: Option<Progress>,
    /// Why the last fetch failed: the file, and why.
    pub failed: Option<String>,
    /// What a fetch fetches, in bytes.
    pub size: u64,
}

fn status_of(fetches: &Fetches, dir: &Path, pin: &Pin, wanted: bool) -> Status {
    // The fetch first: see voice_fetch.rs.
    let (fetching, failed) = fetches.standing();
    let here = here(dir, pin);
    let fetched = fs::metadata(dir.join(pin.zip)).is_ok_and(|m| m.len() == pin.size);
    Status { wanted, here, anything: left_in(dir).next().is_some(), fetching, failed, size: if here || fetched { 0 } else { pin.size } }
}

fn fetches() -> &'static Fetches {
    static FETCHES: OnceLock<Fetches> = OnceLock::new();
    FETCHES.get_or_init(Fetches::default)
}

/// Whether the cinema of the brain in `home` has its converter, and how any
/// fetch stands. `wanted` is whether there is one that is on.
#[must_use]
pub fn status(home: &Path, wanted: bool) -> Status {
    status_of(fetches(), &dir(home), &FFMPEG, wanted)
}

fn start_with(
    fetches: &Fetches,
    dir: &Path,
    pin: &'static Pin,
    net: MakeTransport,
    tell: impl Fn(&Status) + Send + 'static,
) -> Result<Status, String> {
    let (me, at, into) = (fetches.clone(), dir.to_path_buf(), dir.to_path_buf());
    fetches.run(
        WHAT,
        net,
        move |net, tell| fetch(pin, &into, updates::free, net, tell),
        move || tell(&status_of(&me, &at, pin, true)),
        |_| {},
    )?;
    Ok(status_of(fetches, dir, pin, true))
}

/// Fetch it for the brain in `home`, on a thread of its own, unless a fetch
/// is already under way. `tell` hears how it goes. What it answers is the
/// status as the fetch starts.
pub fn start(home: &Path, net: MakeTransport, tell: impl Fn(&Status) + Send + 'static) -> Result<Status, String> {
    start_with(fetches(), &dir(home), &FFMPEG, net, tell)
}

/// Stop the fetch under way, if there is one. Its end is told as any
/// fetch's is.
pub fn stop(home: &Path, wanted: bool) -> Status {
    fetches().stop();
    status(home, wanted)
}

/// The program and what fetches leave beside it taken away. The folder
/// stays: the cinema's box has been let into it.
fn remove_with(fetches: &Fetches, dir: &Path) -> Result<(), String> {
    fetches.idle(WHAT, || {
        left_in(dir).try_for_each(|(_, path)| {
            fs::remove_file(path).map_err(|e| format!("it couldn't be deleted, as a film may be being cut with it ({e}): try again in a moment"))
        })
    })??;
    tracing::info!("the converter: removed");
    Ok(())
}

/// Remove it from the brain in `home`, unless a fetch is under way.
pub fn remove(home: &Path, wanted: bool) -> Result<Status, String> {
    remove_with(fetches(), &dir(home))?;
    Ok(status(home, wanted))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;
    use crate::voice_fetch::tests::{scratch, sha, zipped, Fake};

    const URL: &str = "https://example.test/converter.zip";
    const ENTRY: &str = "build/bin/ffmpeg.exe";
    const LONG: Duration = Duration::from_secs(60);

    fn plenty(_: &Path) -> Option<u64> {
        Some(1 << 40)
    }

    /// Its maker's zip, with `program` in it, and it pinned.
    fn fakes(program: &[u8]) -> (&'static Pin, Fake) {
        let zip = zipped(&[("build/", b""), ("build/LICENSE", b"free"), (ENTRY, program), ("build/bin/ffprobe.exe", b"another")], true);
        let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let pin = Pin {
            zip: "converter.zip",
            url: URL,
            size: zip.len() as u64,
            sha256: leak(sha(&zip)),
            entry: ENTRY,
            unpacked: program.len() as u64,
            unpacked_sha256: leak(sha(program)),
        };
        let mut net = Fake::default();
        net.served.insert(URL.to_owned(), zip);
        (Box::leak(Box::new(pin)), net)
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        names
    }

    #[test]
    fn it_is_fetched_checked_and_all_that_is_kept() {
        let (dir, (pin, mut net)) = (scratch("converter-all"), fakes(b"cuts films"));
        fs::write(dir.join("older.zip"), "x").unwrap();
        let mut told = Vec::new();
        let got = fetch(pin, &dir, plenty, &mut net, &mut |p| told.push(p.got)).unwrap();
        assert_eq!(got, ["converter.zip"]);
        assert_eq!(told.last(), Some(&pin.size));
        assert_eq!(names(&dir), [PROGRAM], "not the rest of its zip, nor an older one");
        assert_eq!(fs::read(dir.join(PROGRAM)).unwrap(), b"cuts films");
        assert!(fetch(pin, &dir, plenty, &mut net, &mut |_| {}).unwrap().is_empty());
        assert_eq!(net.asked, [URL], "it is fetched once");
        // Another version takes its place.
        let (pin, mut net) = fakes(b"cuts films, and better");
        assert!(!here(&dir, pin));
        fetch(pin, &dir, plenty, &mut net, &mut |_| {}).unwrap();
        assert!(here(&dir, pin));
    }

    #[test]
    fn what_isnt_the_one_pinned_isnt_kept() {
        let dir = scratch("converter-wrong");
        let (pin, mut net) = fakes(b"cuts films");
        let other = Pin { unpacked_sha256: pin.sha256, ..*pin };
        let why = fetch(&other, &dir, plenty, &mut net, &mut |_| {}).unwrap_err().to_string();
        assert!(why.contains("isn't the ffmpeg.exe pinned"), "{why}");
        let missing = Pin { entry: "build/bin/none.exe", ..*pin };
        assert!(fetch(&missing, &dir, plenty, &mut net, &mut |_| {}).is_err());
        assert_eq!((names(&dir), net.asked.len()), (vec!["converter.zip".to_owned()], 1), "the zip was right");
        net.served.insert(URL.to_owned(), vec![0; pin.size as usize]);
        fs::remove_file(dir.join(pin.zip)).unwrap();
        assert!(fetch(pin, &dir, plenty, &mut net, &mut |_| {}).unwrap_err().to_string().contains("SHA-256"));
        assert!(names(&dir).is_empty());
        let why = fetch(pin, &dir, |_| Some(3), &mut net, &mut |_| {}).unwrap_err().to_string();
        assert!(why.contains("GB free"), "{why}");
    }

    #[test]
    fn a_fetch_says_how_it_goes_and_what_it_left_can_be_removed() {
        let (dir, (pin, net), fetches) = (scratch("converter-run"), fakes(b"cuts films"), Fetches::default());
        assert_eq!(
            status_of(&fetches, &dir, pin, false),
            Status { wanted: false, here: false, anything: false, fetching: None, failed: None, size: pin.size }
        );
        let (tx, heard) = mpsc::channel();
        let begun = start_with(&fetches, &dir, pin, Box::new(move || Ok(Box::new(net))), move |s| drop(tx.send(s.clone())));
        assert!(begun.unwrap().wanted);
        let end = std::iter::from_fn(|| heard.recv_timeout(LONG).ok()).find(|s| s.fetching.is_none()).unwrap();
        assert_eq!(end, Status { wanted: true, here: true, anything: true, fetching: None, failed: None, size: 0 });
        fs::write(dir.join("the owner's.txt"), "x").unwrap();
        fs::write(dir.join("ffmpeg.exe.part"), "x").unwrap();
        // It is started from there while a film is cut.
        let held = fs::OpenOptions::new().read(true).open(dir.join(PROGRAM)).unwrap();
        drop(held);
        remove_with(&fetches, &dir).unwrap();
        assert_eq!(names(&dir), ["the owner's.txt"]);
    }

    #[test]
    fn a_start_clears_what_was_under_way() {
        let home = scratch("converter-clear");
        fs::create_dir_all(dir(&home)).unwrap();
        for name in ["converter.zip", "converter.zip.part", "ffmpeg.exe.part"] {
            fs::write(dir(&home).join(name), "x").unwrap();
        }
        clear_unfinished(&home);
        assert_eq!(names(&dir(&home)), ["converter.zip"], "one that is whole is gone on from");
        assert_eq!(program(&home), home.join(r"converter\ffmpeg.exe"));
    }

    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["converterSamples"];
        let none = status_of(&Fetches::default(), Path::new("Z:\\nowhere"), &FFMPEG, true);
        let part = Status { anything: true, ..none.clone() };
        let far = Progress { file: FFMPEG.zip.to_owned(), got: 34_603_008, of: FFMPEG.size };
        for (name, status) in [
            ("unwanted", Status { wanted: false, ..none.clone() }),
            ("fetching", Status { fetching: Some(far), ..part.clone() }),
            ("failed", Status { failed: Some(format!("{}: the connection was dropped", FFMPEG.zip)), ..part.clone() }),
            ("here", Status { here: true, size: 0, ..part }),
            ("none", none),
        ] {
            assert_eq!(serde_json::to_value(status).unwrap(), samples[name], "{name}");
        }
    }

    #[test]
    fn the_real_one_is_its_makers() {
        assert!(FFMPEG.url.starts_with("https://github.com/GyanD/codexffmpeg/releases/download/"));
        assert!(FFMPEG.url.ends_with(FFMPEG.zip) && FFMPEG.entry.ends_with("/bin/ffmpeg.exe"));
        for sha in [FFMPEG.sha256, FFMPEG.unpacked_sha256] {
            assert!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        }
    }

    /// A live check, by hand: about 120 MB from its maker, or its zip that is
    /// here already, named by FRITZ_TRY_CONVERTER.
    /// `cargo test -- --ignored --nocapture the_real_converter`
    #[test]
    #[ignore = "fetches about 120 MB"]
    fn the_real_converter() {
        let dir = scratch("converter-real");
        if let Some(zip) = std::env::var_os("FRITZ_TRY_CONVERTER") {
            fs::copy(zip, dir.join(FFMPEG.zip)).unwrap();
        }
        let mut net = crate::voice_fetch::winhttp(USER_AGENT)().unwrap();
        fetch(&FFMPEG, &dir, updates::free, net.as_mut(), &mut |_| {}).unwrap();
        assert_eq!(names(&dir), [PROGRAM]);
        let said = std::process::Command::new(dir.join(PROGRAM)).arg("-version").output().unwrap().stdout;
        assert!(String::from_utf8_lossy(&said).starts_with("ffmpeg version 9.1"));
        let _ = fs::remove_dir_all(dir);
    }
}
