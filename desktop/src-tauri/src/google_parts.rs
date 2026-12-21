//! What the brain Fritz runs reads Google with: workspace-mcp and all it
//! needs, fetched by the desk on a click in Settings › Google (plan 25,
//! W3). It isn't in the installer: most never turn Google on, and the
//! pack's packages stay its own.
//!
//! `desktop/google-assets.json` pins every wheel (`scripts/pin_google_parts.py`
//! writes it), and voice_fetch.rs's network and checks do the fetching. In
//! `google` in his folder, `lib\` holds them: unpacked together, without the
//! folders each leaves out, and swapped in whole once they all are, with a
//! mark of what they came from and how much they are.
//!
//! The fetch runs nothing, and doesn't start him again. He is told of the
//! folder as he starts (`FRITZ_GOOGLE`), with the rest of Google's
//! settings, and only of one that is whole and has this version's packages:
//! after an update with others he goes without Google until they are
//! fetched.
//!
//! A fetch can be stopped (W4), keeping the packages it has whole for the
//! next to go on from; and what fetches leave can be removed, though not
//! while one is under way.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::updates;
use crate::voice_fetch::{
    failed, held, is_right, parts_of, plain_name, rename, room_for, swap_in, unpack, FetchError, Fetches, Files,
    MakeTransport, Progress, Transport,
};

/// What Settings › Google hears while a fetch runs, and at its end: a
/// [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "google:parts";
/// Names nobody: not the PC, its owner, nor Fritz.
pub const USER_AGENT: &str = "wheel-fetch/1";
/// In `lib`, the packages it was unpacked from, and how much that is.
const MARK: &str = ".from";
/// What a fetch calls itself, and its unpacking, when it fails.
const WHAT: &str = "his Google folder";

/// A wheel, as PyPI has it: a zip of what goes into `lib`.
#[derive(Debug, Clone, Deserialize)]
pub struct Package {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
    /// Its top folders that aren't unpacked: pywin32's adodbapi, which is
    /// under the LGPL.
    pub leave_out: Vec<String>,
    /// Its bytes unpacked, without those.
    pub unpacked: u64,
}

/// `desktop/google-assets.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Pins {
    /// All of them unpacked, in bytes.
    pub unpacked: u64,
    pub packages: Vec<Package>,
}

impl Pins {
    /// What `lib` says when it is these packages, and holds `files` files
    /// of `bytes` bytes.
    fn mark(&self, files: u64, bytes: u64) -> String {
        let packages: String = self.packages.iter().map(|p| format!("{} {}\n", p.sha256, p.name)).collect();
        format!("{packages}{files} files, {bytes} bytes\n")
    }
}

const PINS_JSON: &str = include_str!("../../google-assets.json");

/// The pins built into the shell (a test reads them, so they always parse).
pub fn pins() -> Result<&'static Pins, String> {
    static PINS: OnceLock<Result<Pins, String>> = OnceLock::new();
    PINS.get_or_init(|| checked(serde_json::from_str(PINS_JSON).map_err(|e| format!("google-assets.json: {e}"))?))
        .as_ref()
        .map_err(Clone::clone)
}

/// The pins, refused unless every name is a plain file name, every place is
/// https, and the packages come to the size they say unpacked.
fn checked(pins: Pins) -> Result<Pins, String> {
    for name in pins.packages.iter().flat_map(|p| std::iter::once(&p.name).chain(&p.leave_out)) {
        if !plain_name(name) {
            return Err(format!("google-assets.json: {name:?} isn't a plain file name"));
        }
    }
    if let Some(p) = pins.packages.iter().find(|p| !p.url.starts_with("https://")) {
        return Err(format!("google-assets.json: {} isn't https", p.url));
    }
    let sum: u64 = pins.packages.iter().map(|p| p.unpacked).sum();
    if sum != pins.unpacked {
        return Err(format!("google-assets.json: its packages come to {sum} bytes unpacked, not {}", pins.unpacked));
    }
    Ok(pins)
}

/// Where it is kept: in his folder, `home`.
#[must_use]
pub fn dir(home: &Path) -> PathBuf {
    home.join("google")
}

/// Whether `lib` is these packages, all of what was pinned of them, with
/// nothing gone from it since, as a virus scanner may take a file away.
fn whole(dir: &Path, pins: &Pins) -> bool {
    let lib = dir.join("lib");
    let Ok(from) = fs::read_to_string(lib.join(MARK)) else { return false };
    let (files, bytes) = held(&lib, MARK);
    bytes == pins.unpacked && from == pins.mark(files, bytes)
}

/// What fetches leave in his folder, by name: what Remove takes away.
fn removable(name: &str) -> bool {
    matches!(name, "lib" | "lib.new" | "lib.old") || name.ends_with(".whl") || name.ends_with(".part")
}

/// Whether anything of them is in `dir`, whole or not.
fn anything(dir: &Path) -> bool {
    fs::read_dir(dir).into_iter().flatten().flatten().any(|e| removable(&e.file_name().to_string_lossy()))
}

/// What a fetch was in the middle of when Fritz last stopped, removed: for
/// his start, before another can begin.
pub fn clear_unfinished(home: &Path) {
    for file in fs::read_dir(dir(home)).into_iter().flatten().flatten() {
        if file.file_name().to_string_lossy().ends_with(".part") {
            let _ = fs::remove_file(file.path());
        }
    }
}

/// The bytes still to be fetched into `dir`, by a look at what is there:
/// nothing is hashed.
fn wanting(dir: &Path, pins: &Pins) -> u64 {
    if whole(dir, pins) {
        return 0;
    }
    let there = |p: &Package| fs::metadata(dir.join(&p.name)).is_ok_and(|m| m.is_file() && m.len() == p.size);
    pins.packages.iter().filter(|p| !there(p)).map(|p| p.size).sum()
}

/// The folder to tell him of, as he starts from `home`: None for one he
/// can't read Google from.
#[must_use]
pub fn his(home: &Path) -> Option<PathBuf> {
    let dir = dir(home);
    pins().is_ok_and(|p| whole(&dir, p)).then_some(dir)
}

/// Every package into `dir`, each fetched only if it isn't already there and
/// right, then all of them unpacked into `lib`; what was fetched, by name.
fn fetch(
    pins: &Pins,
    dir: &Path,
    free: fn(&Path) -> Option<u64>,
    net: &mut dyn Transport,
    tell: &mut dyn FnMut(&Progress),
) -> Result<Vec<String>, FetchError> {
    fs::create_dir_all(dir).map_err(|e| failed("his folder")(e.to_string()))?;
    tell(&Progress::default());
    if whole(dir, pins) {
        return Ok(Vec::new());
    }
    let packages: Vec<&Package> = pins.packages.iter().filter(|p| !is_right(&dir.join(&p.name), p.size, &p.sha256)).collect();
    let of = packages.iter().map(|p| p.size).sum();
    // Unpacked, they come to far more than hearing's three times: the
    // discovery documents among them are text that zips small.
    room_for(dir, of + pins.unpacked, free).map_err(failed("his folder"))?;
    let mut each = Files { net, tell, got: 0, of };
    let mut fetched = Vec::new();
    for p in packages {
        each.fetch(&p.name, &p.url, &dir.join(&p.name), p.size, &p.sha256)?;
        fetched.push(p.name.clone());
    }
    put_together(pins, dir).map_err(failed(WHAT))?;
    Ok(fetched)
}

/// Where an entry of a package goes in `lib`: None for one in a folder it
/// leaves out, and refused if it goes outside.
fn place(name: &str, leave_out: &[String]) -> Result<Option<Vec<String>>, String> {
    let parts = parts_of(name).ok_or_else(|| format!("an entry goes outside its folder: {name:?}"))?;
    // Windows would put any spelling of it in the same folder, and drops a
    // name's trailing dots and spaces.
    let left = parts.first().is_some_and(|top| {
        let top = top.trim_end_matches(['.', ' ']);
        leave_out.iter().any(|l| l.eq_ignore_ascii_case(top))
    });
    Ok((!left).then_some(parts))
}

/// `lib` from the packages, which are kept until it is whole, so a try that
/// fails here has nothing to fetch again.
fn put_together(pins: &Pins, dir: &Path) -> Result<(), String> {
    let (lib, fresh, old) = (dir.join("lib"), dir.join("lib.new"), dir.join("lib.old"));
    let _ = fs::remove_dir_all(&fresh);
    let _ = fs::remove_dir_all(&old);
    let made = pins
        .packages
        .iter()
        .try_for_each(|p| {
            unpack(&dir.join(&p.name), &fresh, |name| place(name, &p.leave_out)).map_err(|e| format!("{}: {e}", p.name))
        })
        .and_then(|()| {
            let (files, bytes) = held(&fresh, MARK);
            // Less: two packages with a file of the same name, say.
            if bytes != pins.unpacked {
                return Err(format!("they came to {bytes} bytes unpacked, not the {} pinned", pins.unpacked));
            }
            fs::write(fresh.join(MARK), pins.mark(files, bytes)).map_err(|e| format!("couldn't unpack them: {e}"))
        })
        .and_then(|()| swap_in(&fresh, &lib, &old));
    if made.is_err() {
        let _ = fs::remove_dir_all(&fresh);
        return made;
    }
    // An older version's among them, whose fetch never ended.
    for file in fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = file.file_name().to_string_lossy().into_owned();
        if name.ends_with(".whl") || name.ends_with(".whl.part") {
            let _ = fs::remove_file(file.path());
        }
    }
    Ok(())
}

/// Whether he has what he reads Google with, and any fetch: what
/// `google_parts_status` answers and [`STATUS_EVENT`] says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// All of it is there, by how much there is: nothing is hashed.
    pub here: bool,
    /// Anything of them is there, whole or not: what Remove takes away (a
    /// fetch stopped, or older packages after an update).
    pub anything: bool,
    /// A fetch under way: how far.
    pub fetching: Option<Progress>,
    /// Why the last fetch failed: the file, and why.
    pub failed: Option<String>,
    /// What a fetch fetches of what isn't there, in bytes.
    pub size: u64,
}

fn status_of(fetches: &Fetches, dir: &Path, pins: &Pins) -> Status {
    // The fetch first: see voice_fetch.rs.
    let (fetching, failed) = fetches.standing();
    Status { here: whole(dir, pins), anything: anything(dir), fetching, failed, size: wanting(dir, pins) }
}

fn start_with(
    fetches: &Fetches,
    dir: &Path,
    pins: &'static Pins,
    net: MakeTransport,
    tell: impl Fn(&Status) + Send + 'static,
) -> Result<Status, String> {
    let (me, at, into) = (fetches.clone(), dir.to_path_buf(), dir.to_path_buf());
    fetches.run(
        WHAT,
        net,
        move |net, tell| fetch(pins, &into, updates::free, net, tell),
        move || tell(&status_of(&me, &at, pins)),
        |_| {},
    )?;
    Ok(status_of(fetches, dir, pins))
}

fn fetches() -> &'static Fetches {
    static FETCHES: OnceLock<Fetches> = OnceLock::new();
    FETCHES.get_or_init(Fetches::default)
}

/// Whether the brain in `home` has what he reads Google with, and how any
/// fetch stands.
pub fn status(home: &Path) -> Result<Status, String> {
    Ok(status_of(fetches(), &dir(home), pins()?))
}

/// Fetch what the brain in `home` reads Google with, on a thread of its own,
/// unless a fetch is already under way. `tell` hears how it goes. What it
/// answers is the status as the fetch starts.
pub fn start(home: &Path, net: MakeTransport, tell: impl Fn(&Status) + Send + 'static) -> Result<Status, String> {
    start_with(fetches(), &dir(home), pins()?, net, tell)
}

fn stop_with(fetches: &Fetches, dir: &Path, pins: &Pins) -> Status {
    fetches.stop();
    status_of(fetches, dir, pins)
}

/// Stop the fetch under way, if there is one, at its next piece of a
/// package: the packages it has whole are kept, for the next to go on
/// from. Its end is told as any fetch's is.
pub fn stop(home: &Path) -> Result<Status, String> {
    Ok(stop_with(fetches(), &dir(home), pins()?))
}

/// What fetches leave in `dir` taken away, `lib` first, which Windows won't
/// move while the brain is reading Google with it, so it is all there or
/// none of it is. Refused while a fetch is under way. Anything else in the
/// folder stays, and so does the folder then.
fn remove_with(fetches: &Fetches, dir: &Path, pins: &Pins) -> Result<Status, String> {
    fetches.idle(WHAT, || {
        let (lib, old) = (dir.join("lib"), dir.join("lib.old"));
        // What a swap, or a removal, may have left before.
        match fs::remove_dir_all(&old) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(format!("what an earlier fetch left couldn't be deleted ({e}): try again in a moment"));
            }
            _ => {}
        }
        if lib.exists() {
            rename(&lib, &old).map_err(|e| {
                format!("they couldn't be moved aside, as his brain may be reading Google with them ({e}): try again in a moment")
            })?;
        }
        let mut left = None;
        for folder in [old, dir.join("lib.new")] {
            match fs::remove_dir_all(folder) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => left = left.or(Some(e)),
                _ => {}
            }
        }
        for file in fs::read_dir(dir).into_iter().flatten().flatten() {
            let name = file.file_name().to_string_lossy().into_owned();
            if removable(&name) && file.file_type().is_ok_and(|t| t.is_file()) {
                if let Err(e) = fs::remove_file(file.path()) {
                    left = left.or(Some(e));
                }
            }
        }
        let _ = fs::remove_dir(dir);
        left.map_or(Ok(()), |e| {
            Err(format!("he can't read Google with them now, but not all of them could be deleted ({e}): the next fetch clears what is left"))
        })
    })??;
    tracing::info!("his Google parts: removed");
    Ok(status_of(fetches, dir, pins))
}

/// Remove what the brain in `home` reads Google with, unless a fetch is
/// under way. He goes without Google from then on, until it is fetched
/// again.
pub fn remove(home: &Path) -> Result<Status, String> {
    remove_with(fetches(), &dir(home), pins()?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::voice_fetch::tests::{listing, scratch, sha, zipped, Fake};
    use std::sync::{Arc, Mutex};

    /// Have the brain in `home` look as if it had them: a `lib` marked as
    /// these packages', with one file of all their size, and nothing in it.
    pub(crate) fn pretend(home: &Path) {
        let (lib, pins) = (dir(home).join("lib"), pins().unwrap());
        fs::create_dir_all(&lib).unwrap();
        fs::File::create(lib.join("all")).unwrap().set_len(pins.unpacked).unwrap();
        fs::write(lib.join(MARK), pins.mark(1, pins.unpacked)).unwrap();
    }

    const PYPI: &str = "https://pypi.example.test/";

    /// Two wheels, pinned in place of the real ones, and served. `version`
    /// is in their names and files. The second leaves a folder out, which it
    /// has in two spellings.
    fn fakes(version: &str) -> (Pins, Fake) {
        let mut net = Fake::default();
        let inside = format!("version {version}");
        let wheels: [(&str, Vec<(&str, &[u8])>, &[&str]); 2] = [
            (
                "mcp",
                vec![("mcp/", &b""[..]), ("mcp/__init__.py", inside.as_bytes()), ("mcp/py.typed", b""), ("mcp.dist-info/RECORD", b"mcp/__init__.py")],
                &[][..],
            ),
            (
                "win",
                vec![
                    ("win32/api.pyd", &b"MZ"[..]),
                    ("adodbapi/__init__.py", b"under the LGPL"),
                    ("ADODBAPI/more.py", b"and more"),
                    ("win.data/scripts/post.py", b"print()"),
                ],
                &["adodbapi"][..],
            ),
        ];
        let packages = wheels.map(|(name, holds, leave_out)| {
            let zip = zipped(&holds, true);
            let file = format!("{name}-{version}-py3-none-any.whl");
            net.served.insert(format!("{PYPI}{file}"), zip.clone());
            let kept = holds.iter().filter(|(n, _)| !n.to_ascii_lowercase().starts_with("adodbapi/"));
            Package {
                url: format!("{PYPI}{file}"),
                name: file,
                size: zip.len() as u64,
                sha256: sha(&zip),
                leave_out: leave_out.iter().map(|l| (*l).to_owned()).collect(),
                unpacked: kept.map(|(_, data)| data.len() as u64).sum(),
            }
        });
        let unpacked = packages.iter().map(|p| p.unpacked).sum();
        (Pins { unpacked, packages: packages.into() }, net)
    }

    const WHOLE: [&str; 12] = [
        "lib", "lib/.from", "lib/mcp", "lib/mcp.dist-info", "lib/mcp.dist-info/RECORD", "lib/mcp/__init__.py", "lib/mcp/py.typed",
        "lib/win.data", "lib/win.data/scripts", "lib/win.data/scripts/post.py", "lib/win32", "lib/win32/api.pyd",
    ];

    fn run(pins: &Pins, net: &mut Fake, dir: &Path) -> Result<Vec<String>, String> {
        fetch(pins, dir, |_| None, net, &mut |_| {}).map_err(|e| e.to_string())
    }

    fn sizes(pins: &Pins) -> u64 {
        pins.packages.iter().map(|p| p.size).sum()
    }

    /// From nothing, every wheel is fetched and they are unpacked together,
    /// without the folder left out, and nothing else is left.
    #[test]
    fn every_part_is_fetched_and_put_together_without_what_is_left_out() {
        let d = scratch("google");
        let (pins, mut net) = fakes("1");
        let all = sizes(&pins);
        assert!(!whole(&d, &pins));
        assert_eq!(wanting(&d, &pins), all);
        let mut heard = Vec::new();
        let names = fetch(&pins, &d, |_| None, &mut net, &mut |p| heard.push(p.clone())).unwrap();
        assert_eq!(names, ["mcp-1-py3-none-any.whl", "win-1-py3-none-any.whl"]);
        assert_eq!(listing(&d), WHOLE, "the wheels gone, and adodbapi never there");
        assert_eq!(fs::read(d.join("lib/mcp/__init__.py")).unwrap(), b"version 1");
        assert!(whole(&d, &pins));
        assert_eq!(wanting(&d, &pins), 0);
        // How far it is: a look first, then up to all of it, never back.
        assert_eq!(heard[0], Progress::default());
        assert!(heard[1..].windows(2).all(|w| w[0].got <= w[1].got));
        assert!(heard[1..].iter().all(|p| p.of == all));
        assert!(heard.contains(&Progress { file: names[1].clone(), got: pins.packages[0].size, of: all }));
        assert_eq!(heard.last().unwrap(), &Progress { file: names[1].clone(), got: all, of: all });
        // Again, nothing is asked for.
        net.asked.clear();
        assert_eq!(run(&pins, &mut net, &d).unwrap(), Vec::<String>::new());
        assert!(net.asked.is_empty());
        // What Python keeps of them changes nothing.
        fs::create_dir_all(d.join("lib/mcp/__pycache__")).unwrap();
        fs::write(d.join("lib/mcp/__pycache__/__init__.cpython-312.pyc"), b"kept").unwrap();
        assert!(whole(&d, &pins));
        // A mark that counts what is there isn't believed when that isn't
        // all that was pinned.
        let marked = |d: &Path| {
            let (files, bytes) = held(&d.join("lib"), MARK);
            fs::write(d.join("lib/.from"), pins.mark(files, bytes)).unwrap();
        };
        fs::write(d.join("lib/mcp/more.py"), b"x").unwrap();
        marked(&d);
        assert!(!whole(&d, &pins));
        fs::remove_file(d.join("lib/mcp/more.py")).unwrap();
        marked(&d);
        assert!(whole(&d, &pins));
        // Any file changed or gone, and he hasn't them: an empty one too,
        // which only the mark's count of files misses.
        for gone in ["lib/.from", "lib/mcp/__init__.py", "lib/mcp/py.typed", "lib/win.data/scripts/post.py", "lib/win32/api.pyd"] {
            let kept = fs::read(d.join(gone)).unwrap();
            fs::write(d.join(gone), b"x").unwrap();
            assert!(!whole(&d, &pins), "{gone} changed");
            fs::remove_file(d.join(gone)).unwrap();
            assert!(!whole(&d, &pins), "no {gone}");
            fs::write(d.join(gone), kept).unwrap();
            assert!(whole(&d, &pins));
        }
        // One gone: every wheel is fetched again.
        fs::remove_file(d.join("lib/win32/api.pyd")).unwrap();
        assert_eq!(wanting(&d, &pins), all);
        assert_eq!(run(&pins, &mut net, &d).unwrap(), names);
        assert_eq!(listing(&d), WHOLE);
        // All fetched and not unpacked yet: nothing is wanting, he hasn't
        // them, and they are unpacked with nothing asked for.
        fs::remove_dir_all(d.join("lib")).unwrap();
        for p in &pins.packages {
            fs::write(d.join(&p.name), &net.served[&p.url]).unwrap();
        }
        assert!(wanting(&d, &pins) == 0 && !whole(&d, &pins));
        net.asked.clear();
        assert_eq!(run(&pins, &mut net, &d).unwrap(), Vec::<String>::new());
        assert!(net.asked.is_empty());
        assert_eq!(listing(&d), WHOLE);
        // One there at its size but not right is fetched again.
        fs::remove_dir_all(d.join("lib")).unwrap();
        fs::write(d.join(&names[0]), &net.served[&pins.packages[0].url]).unwrap();
        fs::write(d.join(&names[1]), b"short").unwrap();
        assert_eq!(wanting(&d, &pins), pins.packages[1].size, "one cut short is still to come");
        fs::write(d.join(&names[1]), vec![0; pins.packages[1].size as usize]).unwrap();
        assert_eq!(wanting(&d, &pins), 0);
        assert_eq!(run(&pins, &mut net, &d).unwrap(), names[1..]);
        assert_eq!(listing(&d), WHOLE);
        let _ = fs::remove_dir_all(&d);
    }

    /// Nothing is fetched without room for the wheels and for all of them
    /// unpacked; what a fetch that was cut off left is gone at his next
    /// start, and what it had finished stays.
    #[test]
    fn a_fetch_needs_room_for_them_unpacked_and_leaves_no_halves() {
        let d = scratch("google-room");
        let (mut pins, mut net) = fakes("1");
        // All of them unpacked, where hearing counts three times the wheels:
        // here, far more.
        pins.unpacked = 299_000_000;
        let none = fetch(&pins, &d, |_| Some(299_000_000), &mut net, &mut |_| {}).unwrap_err();
        assert_eq!(none.to_string(), "his folder: it needs 0.3 GB free, and there is 0.2 GB");
        assert!(net.asked.is_empty());
        // Room enough: fetched, and the unpacking finds the size wrong.
        let wrong = fetch(&pins, &d, |_| Some(300_000_000), &mut net, &mut |_| {}).unwrap_err().to_string();
        assert!(wrong.starts_with("his Google folder: they came to "), "{wrong}");
        assert_eq!(net.asked.len(), 2);
        // With the wheels there, only room for them unpacked.
        net.asked.clear();
        let again = fetch(&pins, &d, |_| Some(299_000_000), &mut net, &mut |_| {}).unwrap_err();
        assert!(again.to_string().starts_with("his Google folder: "), "{again}");
        let short = fetch(&pins, &d, |_| Some(298_999_999), &mut net, &mut |_| {}).unwrap_err();
        assert!(short.to_string().starts_with("his folder: "), "{short}");
        assert!(net.asked.is_empty());
        let home = d.join("home");
        clear_unfinished(&home);
        let google = dir(&home);
        fs::create_dir_all(&google).unwrap();
        for file in ["mcp-1-py3-none-any.whl", "win-1-py3-none-any.whl.part", "lib.part"] {
            fs::write(google.join(file), b"half").unwrap();
        }
        clear_unfinished(&home);
        assert_eq!(listing(&google), ["mcp-1-py3-none-any.whl"]);
        let _ = fs::remove_dir_all(&d);
    }

    /// What was fetched before a failure isn't fetched again, and nothing
    /// half there is taken for the whole.
    #[test]
    fn a_fetch_goes_on_from_where_the_last_one_failed() {
        let d = scratch("google-again");
        let (pins, mut net) = fakes("1");
        let win = pins.packages[1].url.clone();
        let whl = net.served.remove(&win).unwrap();
        assert_eq!(run(&pins, &mut net, &d).unwrap_err(), "win-1-py3-none-any.whl: the server answered 404");
        assert_eq!(listing(&d), ["mcp-1-py3-none-any.whl"], "kept for the next try, and nothing unpacked");
        assert_eq!(wanting(&d, &pins), pins.packages[1].size);
        // Not the one pinned: never kept.
        net.served.insert(win.clone(), b"a page that says no".to_vec());
        assert!(run(&pins, &mut net, &d).unwrap_err().starts_with("win-1-py3-none-any.whl: "));
        assert_eq!(listing(&d), ["mcp-1-py3-none-any.whl"]);
        net.served.insert(win.clone(), whl);
        net.asked.clear();
        assert_eq!(run(&pins, &mut net, &d).unwrap(), ["win-1-py3-none-any.whl"]);
        assert_eq!(net.asked, [win]);
        assert_eq!(listing(&d), WHOLE);
        assert!(whole(&d, &pins));
        let _ = fs::remove_dir_all(&d);
    }

    /// After an update with other packages he isn't told of the old ones,
    /// and the new take their place whole.
    #[test]
    fn other_packages_take_the_olds_place() {
        let d = scratch("google-newer");
        let (old, mut net) = fakes("1");
        run(&old, &mut net, &d).unwrap();
        fs::write(d.join("lib/mcp/only_in_1.py"), b"x").unwrap();
        fs::write(d.join("mcp-0-py3-none-any.whl"), b"left by a fetch that never ended").unwrap();
        fs::write(d.join("win-0-py3-none-any.whl.part"), b"and the half it was at").unwrap();
        // And Fritz ended as one put them together.
        for folder in ["lib.new", "lib.old"] {
            fs::create_dir_all(d.join(folder)).unwrap();
            fs::write(d.join(folder).join("half.py"), b"x").unwrap();
        }
        let (new, mut net) = fakes("2");
        assert!(!whole(&d, &new));
        assert_eq!(wanting(&d, &new), sizes(&new));
        assert_eq!(run(&new, &mut net, &d).unwrap(), ["mcp-2-py3-none-any.whl", "win-2-py3-none-any.whl"]);
        assert_eq!(listing(&d), WHOLE);
        assert_eq!(fs::read(d.join("lib/mcp/__init__.py")).unwrap(), b"version 2");
        assert!(whole(&d, &new) && !whole(&d, &old));
        let _ = fs::remove_dir_all(&d);
    }

    /// Packages that can't be unpacked, or don't come to the size pinned,
    /// leave what was there, and say why. (The pins make them ours, so this
    /// is the last resort.)
    #[test]
    fn packages_that_cant_be_unpacked_change_nothing() {
        let d = scratch("google-broken");
        let (old, mut net) = fakes("1");
        run(&old, &mut net, &d).unwrap();
        let unchanged = |d: &Path| {
            assert_eq!(fs::read(d.join("lib/mcp/__init__.py")).unwrap(), b"version 1");
            assert!(whole(d, &old) && !d.join("lib.new").exists());
        };
        for (name, why) in [
            ("../out.txt", r#"an entry goes outside its folder: "../out.txt""#),
            ("/out.txt", r#"an entry goes outside its folder: "/out.txt""#),
            ("C:out.txt", r#"an entry goes outside its folder: "C:out.txt""#),
            // Even in a folder left out.
            ("adodbapi/../../out.txt", r#"an entry goes outside its folder: "adodbapi/../../out.txt""#),
        ] {
            let (mut new, mut net) = fakes("2");
            let bad = zipped(&[("win32/a", b"a"), (name, b"out")], true);
            let p = &mut new.packages[1];
            (p.size, p.sha256) = (bad.len() as u64, sha(&bad));
            net.served.insert(p.url.clone(), bad);
            assert_eq!(run(&new, &mut net, &d).unwrap_err(), format!("his Google folder: win-2-py3-none-any.whl: {why}"));
            unchanged(&d);
            assert!(!d.parent().unwrap().join("out.txt").exists() && !d.join("out.txt").exists());
        }
        // Two with a file of the same name come to less than pinned.
        let (mut new, mut net) = fakes("2");
        let twin = zipped(&[("mcp/__init__.py", b"version 2")], true);
        let p = &mut new.packages[1];
        (p.size, p.sha256, p.unpacked) = (twin.len() as u64, sha(&twin), 9);
        net.served.insert(p.url.clone(), twin);
        new.unpacked = new.packages.iter().map(|p| p.unpacked).sum();
        let said = run(&new, &mut net, &d).unwrap_err();
        assert_eq!(said, format!("his Google folder: they came to {} bytes unpacked, not the {} pinned", new.unpacked - 9, new.unpacked));
        unchanged(&d);
        assert_eq!(listing(&d).len(), WHOLE.len() + 2, "the wheels are kept for the next try");
        let _ = fs::remove_dir_all(&d);
    }

    /// Where an entry goes: only a folder left out at the top is passed over.
    #[test]
    fn only_the_folders_left_out_are_passed_over() {
        let out = ["adodbapi".to_owned()];
        for (name, want) in [
            ("adodbapi/__init__.py", None),
            ("Adodbapi\\x.py", None),
            ("adodbapi/", None),
            ("./adodbapi/x.py", None),
            ("adodbapi./x.py", None),
            ("ADODBAPI. ./x.py", None),
            ("adodbapi /x.py", None),
            ("adodbapi.x/y.py", Some(&["adodbapi.x", "y.py"][..])),
            ("win32/adodbapi/x.py", Some(&["win32", "adodbapi", "x.py"][..])),
            ("adodbapi.py", Some(&["adodbapi.py"][..])),
            ("adodbapi-2.6.dist-info/RECORD", Some(&["adodbapi-2.6.dist-info", "RECORD"][..])),
            ("win32/api.pyd", Some(&["win32", "api.pyd"][..])),
        ] {
            let want = want.map(|w| w.iter().map(|p| (*p).to_owned()).collect::<Vec<_>>());
            assert_eq!(place(name, &out).unwrap(), want, "{name}");
        }
        assert_eq!(place("adodbapi/x.py", &[]).unwrap(), Some(vec!["adodbapi".to_owned(), "x.py".to_owned()]));
        assert!(place("../x", &out).is_err());
    }

    /// The button's fetch: on its own thread, its end told, one at a time.
    #[test]
    fn a_fetch_runs_on_its_own_and_says_how_it_went() {
        let d = scratch("google-start");
        let fetches = Fetches::default();
        let told = Arc::new(Mutex::new(Vec::new()));
        let wait_for = |done: &dyn Fn() -> bool| {
            for _ in 0..500 {
                if done() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("never ended");
        };
        let start = |gone: bool| {
            told.lock().unwrap().clear();
            let (pins, mut net) = fakes("1");
            if gone {
                net.served.remove(&pins.packages[1].url).unwrap();
            }
            let pins: &'static Pins = Box::leak(Box::new(pins));
            let t = told.clone();
            let net: MakeTransport = Box::new(move || Ok(Box::new(net) as Box<dyn Transport>));
            let first = start_with(&fetches, &d, pins, net, move |s: &Status| t.lock().unwrap().push(s.clone())).unwrap();
            // Its end is the one it tells with no fetch under way.
            wait_for(&|| told.lock().unwrap().last().is_some_and(|s| s.fetching.is_none()));
            (first, told.lock().unwrap().last().unwrap().clone(), pins)
        };
        let (first, end, pins) = start(true);
        assert!(!first.here, "{first:?}");
        let failed = Some("win-1-py3-none-any.whl: the server answered 404".to_owned());
        assert_eq!(end, Status { here: false, anything: true, fetching: None, failed, size: pins.packages[1].size });
        let (_, end, _) = start(false);
        assert_eq!(end, Status { here: true, anything: true, fetching: None, failed: None, size: 0 });
        // One at a time.
        let (gate, wait) = std::sync::mpsc::channel::<()>();
        let blocked: MakeTransport = Box::new(move || Err(wait.recv().map_or_else(|e| e.to_string(), |()| "no network".into())));
        let pins: &'static Pins = Box::leak(Box::new(fakes("2").0));
        start_with(&fetches, &d, pins, blocked, |_| {}).unwrap();
        let second = start_with(&fetches, &d, pins, Box::new(|| unreachable!()), |_| {});
        assert_eq!(second.unwrap_err(), "his Google folder is already being fetched");
        gate.send(()).unwrap();
        wait_for(&|| fetches.standing().0.is_none());
        assert_eq!(fetches.standing().1.as_deref(), Some("the network: no network"));
        let _ = fs::remove_dir_all(&d);
    }

    /// A network that gives the first byte of one package, says so, then
    /// waits to be let go on before it gives the rest.
    struct Held {
        net: Fake,
        at: String,
        waiting: std::sync::mpsc::Sender<()>,
        go: std::sync::mpsc::Receiver<()>,
    }

    impl Transport for Held {
        fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<crate::voice_fetch::Hop, String> {
            if url != self.at {
                return self.net.get(url, body);
            }
            let data = self.net.served[url].clone();
            body(&data[..1])?;
            self.waiting.send(()).unwrap();
            self.go.recv().unwrap();
            body(&data[1..])?;
            Ok(crate::voice_fetch::Hop::Body)
        }
    }

    fn ended(fetches: &Fetches, dir: &Path, pins: &Pins) -> Status {
        for _ in 0..500 {
            let s = status_of(fetches, dir, pins);
            if s.fetching.is_none() {
                return s;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("never ended");
    }

    /// A fetch that is stopped keeps the packages it has whole, says
    /// nothing failed, and the next fetches only the rest.
    #[test]
    fn a_fetch_stopped_is_gone_on_with_from_where_it_was() {
        let d = scratch("google-stop");
        let fetches = Fetches::default();
        let (pins, net) = fakes("1");
        let pins: &'static Pins = Box::leak(Box::new(pins));
        assert_eq!(stop_with(&fetches, &d, pins), status_of(&fetches, &d, pins), "none under way: nothing changes");
        let (waiting, at_gate) = std::sync::mpsc::channel();
        let (go, gate) = std::sync::mpsc::channel();
        let second = pins.packages[1].clone();
        let held = Held { net: net.clone(), at: second.url.clone(), waiting, go: gate };
        let made: MakeTransport = Box::new(move || Ok(Box::new(held) as Box<dyn Transport>));
        start_with(&fetches, &d, pins, made, |_| {}).unwrap();
        at_gate.recv().unwrap();
        assert!(stop_with(&fetches, &d, pins).fetching.is_some(), "it ends a moment later, and says so then");
        go.send(()).unwrap();
        assert_eq!(ended(&fetches, &d, pins), Status { here: false, anything: true, fetching: None, failed: None, size: second.size });
        assert!(d.join(&pins.packages[0].name).is_file(), "the first is kept");
        assert!(!d.join(&second.name).exists() && !d.join(format!("{}.part", second.name)).exists(), "no half of the second");
        let mut again = net;
        again.asked.clear();
        run(pins, &mut again, &d).unwrap();
        assert_eq!(again.asked, [second.url], "only the rest");
        assert!(whole(&d, pins));
        let _ = fs::remove_dir_all(&d);
    }

    /// Removing takes away what fetches leave, and nothing else; never
    /// while one is under way, nor half of a lib in use.
    #[test]
    fn what_was_fetched_can_be_removed() {
        let d = scratch("google-remove");
        let fetches = Fetches::default();
        let (pins, mut net) = fakes("1");
        let pins: &'static Pins = Box::leak(Box::new(pins));
        let gone = Status { here: false, anything: false, fetching: None, failed: None, size: sizes(pins) };
        assert_eq!(status_of(&fetches, &d, pins), gone, "nothing there");
        run(pins, &mut net, &d).unwrap();
        assert!(status_of(&fetches, &d, pins).anything);
        // What a fetch leaves besides: a package, a half, and the folders of
        // a swap.
        fs::write(d.join("older-1-py3-none-any.whl"), b"w").unwrap();
        fs::write(d.join("mcp-2-py3-none-any.whl.part"), b"p").unwrap();
        fs::create_dir_all(d.join("lib.old/x")).unwrap();
        fs::create_dir_all(d.join("lib.new/y")).unwrap();
        assert_eq!(remove_with(&fetches, &d, pins), Ok(gone.clone()));
        assert!(!d.exists(), "nothing left, nor the folder");
        assert_eq!(remove_with(&fetches, &d, pins), Ok(gone.clone()), "nothing there: nothing to do");
        // Each thing a fetch leaves is something there, and nothing else is.
        fs::create_dir_all(&d).unwrap();
        for (name, folder) in [("lib", true), ("lib.new", true), ("lib.old", true), ("a-1-py3-none-any.whl", false), ("a.whl.part", false)] {
            let at = d.join(name);
            if folder { fs::create_dir(&at).unwrap() } else { fs::write(&at, b"x").unwrap() }
            assert!(status_of(&fetches, &d, pins).anything, "{name}");
            if folder { fs::remove_dir(&at).unwrap() } else { fs::remove_file(&at).unwrap() }
        }
        fs::write(d.join("notes.txt"), b"mine").unwrap();
        fs::create_dir(d.join("library")).unwrap();
        assert!(!status_of(&fetches, &d, pins).anything, "not the owner's");
        fs::remove_dir_all(&d).unwrap();
        // Something else there stays, with its folder.
        run(pins, &mut net, &d).unwrap();
        fs::write(d.join("notes.txt"), b"mine").unwrap();
        assert_eq!(remove_with(&fetches, &d, pins), Ok(gone.clone()));
        assert_eq!(listing(&d), ["notes.txt"]);
        // A lib in use: all of it stays.
        run(pins, &mut net, &d).unwrap();
        {
            use std::os::windows::fs::OpenOptionsExt;
            let _open = fs::OpenOptions::new().read(true).share_mode(0).open(d.join("lib/win32/api.pyd")).unwrap();
            let refused = remove_with(&fetches, &d, pins).unwrap_err();
            assert!(refused.starts_with("they couldn't be moved aside, as his brain may be reading Google with them ("), "{refused}");
            assert!(refused.ends_with("): try again in a moment"), "{refused}");
        }
        assert!(whole(&d, pins), "all of it");
        // An earlier one that can't be deleted is said to be, and all of
        // this stays.
        fs::create_dir_all(d.join("lib.old")).unwrap();
        {
            use std::os::windows::fs::OpenOptionsExt;
            let _open = fs::OpenOptions::new().write(true).create(true).share_mode(0).open(d.join("lib.old/held")).unwrap();
            let said = remove_with(&fetches, &d, pins).unwrap_err();
            assert!(said.starts_with("what an earlier fetch left couldn't be deleted ("), "{said}");
            assert!(said.ends_with("): try again in a moment"), "{said}");
        }
        assert!(whole(&d, pins), "all of it still");
        fs::remove_dir_all(d.join("lib.old")).unwrap();
        // What can't be deleted is said, though he can't read Google with
        // them now.
        fs::create_dir_all(d.join("lib.new")).unwrap();
        {
            use std::os::windows::fs::OpenOptionsExt;
            let _open = fs::OpenOptions::new().write(true).create(true).share_mode(0).open(d.join("lib.new/held")).unwrap();
            let said = remove_with(&fetches, &d, pins).unwrap_err();
            assert!(said.starts_with("he can't read Google with them now, but not all of them could be deleted ("), "{said}");
            assert!(said.ends_with("): the next fetch clears what is left"), "{said}");
        }
        assert!(!whole(&d, pins));
        assert_eq!(listing(&d), ["lib.new", "lib.new/held", "notes.txt"]);
        run(pins, &mut net, &d).unwrap();
        assert!(whole(&d, pins), "the next fetch cleared it");
        assert!(!d.join("lib.new").exists());
        // Not while a fetch is under way.
        let (gate, wait) = std::sync::mpsc::channel::<()>();
        let blocked: MakeTransport = Box::new(move || Err(wait.recv().map_or_else(|e| e.to_string(), |()| "no network".into())));
        start_with(&fetches, &d, pins, blocked, |_| {}).unwrap();
        assert_eq!(remove_with(&fetches, &d, pins).unwrap_err(), "his Google folder is being fetched: stop that first");
        gate.send(()).unwrap();
        ended(&fetches, &d, pins);
        assert!(whole(&d, pins), "still");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["googlePartsSamples"];
        let says = |here, size| Status { here, anything: here, fetching: None, failed: None, size };
        let all = wanting(Path::new("Z:\\nowhere"), pins().unwrap());
        let last = pins().unwrap().packages.last().unwrap();
        for (name, status) in [
            ("none", says(false, all)),
            ("fetching", Status { anything: true, fetching: Some(Progress { file: last.name.clone(), got: all - last.size, of: all }), ..says(false, last.size) }),
            ("failed", Status { anything: true, failed: Some(format!("{}: the connection was dropped", last.name)), ..says(false, last.size) }),
            ("here", says(true, 0)),
        ] {
            assert_eq!(serde_json::to_value(status).unwrap(), samples[name], "{name}");
        }
    }

    /// The pins it is built with: wheels from PyPI.
    /// tests/test_google_assets.py holds them to the brain's.
    #[test]
    fn the_pins_are_wheels_over_https() {
        let p = pins().unwrap();
        assert!(p.packages.iter().all(|p| p.url.starts_with("https://files.pythonhosted.org/packages/") && p.url.ends_with(&p.name)));
        assert!(p.packages.iter().all(|p| p.name.ends_with(".whl")));
        assert!(p.packages.iter().all(|p| p.sha256.len() == 64 && p.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())));
        assert_eq!(wanting(Path::new("Z:\\nowhere"), p), 44_652_430, "what plan 25 says");
        assert_eq!(p.unpacked, 196_096_457);
        let left: Vec<(&str, &[String])> = p.packages.iter().filter(|p| !p.leave_out.is_empty()).map(|p| (p.name.as_str(), &p.leave_out[..])).collect();
        assert_eq!(left, [("pywin32-312-cp312-cp312-win_amd64.whl", &["adodbapi".to_owned()][..])]);
        assert!(!USER_AGENT.to_ascii_lowercase().contains("fritz"), "it names nobody");
        for bad in ["../a", "a/b", "", "C:a"] {
            let (mut p, _) = fakes("1");
            p.packages[0].name = bad.to_owned();
            assert_eq!(checked(p).unwrap_err(), format!("google-assets.json: {bad:?} isn't a plain file name"));
            let (mut p, _) = fakes("1");
            p.packages[1].leave_out[0] = bad.to_owned();
            assert!(checked(p).is_err(), "{bad}");
        }
        let (mut p, _) = fakes("1");
        p.packages[1].url = "http://pypi.example.test/a".to_owned();
        assert_eq!(checked(p).unwrap_err(), "google-assets.json: http://pypi.example.test/a isn't https");
        let (mut p, _) = fakes("1");
        p.unpacked += 1;
        let said = checked(p.clone()).unwrap_err();
        assert_eq!(said, format!("google-assets.json: its packages come to {} bytes unpacked, not {}", p.unpacked - 1, p.unpacked));
        assert!(checked(fakes("1").0).is_ok());
    }

    /// The real packages, put together as a fetch does: run with
    /// `FRITZ_TEST_WHEELS` naming a folder that has them (and loses them).
    #[test]
    #[ignore = "needs the real packages, in the folder FRITZ_TEST_WHEELS names"]
    fn the_real_packages() {
        let d = PathBuf::from(std::env::var_os("FRITZ_TEST_WHEELS").unwrap());
        let pins = pins().unwrap();
        assert!(pins.packages.iter().all(|p| is_right(&d.join(&p.name), p.size, &p.sha256)));
        put_together(pins, &d).unwrap();
        assert!(whole(&d, pins) && !d.join("lib/adodbapi").exists() && d.join("lib/win32").is_dir());
    }
}
