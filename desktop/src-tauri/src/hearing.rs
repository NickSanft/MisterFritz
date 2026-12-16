//! What the brain Fritz runs hears with, fetched by the desk on a click in
//! Settings › Voice (plan 19, I7). It isn't in the installer: FFmpeg's
//! libraries, which come with it, have parts under the GPL, and with the
//! Whisper model it is four times the installer's size.
//!
//! `desktop/hearing-assets.json` pins all of it, and voice_fetch.rs's
//! network and checks do the fetching. In `hearing` in his folder:
//! - `lib\` holds the packages, unpacked together and swapped in whole once
//!   they all are, with a mark of what they came from and how much they are;
//! - `model\` holds the Whisper model, each file there only once it is right.
//!
//! The fetch runs nothing. He is told of the folder as he starts
//! (`FRITZ_HEARING`), and only of one that is whole and has this version's
//! packages: after an update with others he does without until they are
//! fetched, which leaves the model where it is.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::updates;
use crate::voice_fetch::{
    failed, is_right, parts_of, plain_name, swap_in, unpack, FetchError, Fetches, Files, MakeTransport, Pin, Progress,
    Transport,
};

/// What Settings › Voice hears while a fetch runs, and at its end: a
/// [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "hearing:status";
/// Generic: nothing about the PC or its owner is sent.
pub const USER_AGENT: &str = "fritz-fetch-hearing/1";
/// In `lib`, the packages it was unpacked from, and how much that is.
const MARK: &str = ".from";

/// A package, as PyPI has it: a zip of what goes into `lib`.
#[derive(Debug, Clone, Deserialize)]
pub struct Package {
    pub name: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Model {
    /// Where its files are: one commit of its repository.
    pub from: String,
    pub files: Vec<Pin>,
}

/// `desktop/hearing-assets.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Pins {
    pub packages: Vec<Package>,
    pub model: Model,
}

impl Pins {
    /// What `lib` says when it is these packages, and all of them.
    fn mark(&self, lib: &Path) -> String {
        let (files, bytes) = held(lib);
        let packages: String = self.packages.iter().map(|p| format!("{} {}\n", p.sha256, p.name)).collect();
        format!("{packages}{files} files, {bytes} bytes\n")
    }
}

const PINS_JSON: &str = include_str!("../../hearing-assets.json");

/// The pins built into the shell (a test reads them, so they always parse).
pub fn pins() -> Result<&'static Pins, String> {
    static PINS: OnceLock<Result<Pins, String>> = OnceLock::new();
    PINS.get_or_init(|| checked(serde_json::from_str(PINS_JSON).map_err(|e| format!("hearing-assets.json: {e}"))?))
        .as_ref()
        .map_err(Clone::clone)
}

/// The pins, refused unless every name is a plain file name and every place
/// is https.
fn checked(pins: Pins) -> Result<Pins, String> {
    for name in pins.packages.iter().map(|p| &p.name).chain(pins.model.files.iter().map(|f| &f.name)) {
        if !plain_name(name) {
            return Err(format!("hearing-assets.json: {name:?} isn't a plain file name"));
        }
    }
    for url in pins.packages.iter().map(|p| &p.url).chain([&pins.model.from]) {
        if !url.starts_with("https://") {
            return Err(format!("hearing-assets.json: {url} isn't https"));
        }
    }
    Ok(pins)
}

/// Where it is kept: in his folder, `home`.
#[must_use]
pub fn dir(home: &Path) -> PathBuf {
    home.join("hearing")
}

/// The files of the packages in `lib`, and their bytes: not its mark, nor
/// what Python keeps of them as it runs.
fn held(lib: &Path) -> (u64, u64) {
    let (mut files, mut bytes) = (0, 0);
    for entry in fs::read_dir(lib).into_iter().flatten().flatten().filter(|e| e.file_name() != MARK && e.file_name() != "__pycache__") {
        let Ok(is) = entry.metadata() else { continue };
        let (f, b) = if is.is_dir() { held(&entry.path()) } else { (1, is.len()) };
        files += f;
        bytes += b;
    }
    (files, bytes)
}

/// Whether `lib` is these packages with nothing gone from it since, as a
/// virus scanner may take a file away.
fn lib_is_right(dir: &Path, pins: &Pins) -> bool {
    let lib = dir.join("lib");
    fs::read_to_string(lib.join(MARK)).is_ok_and(|from| from == pins.mark(&lib))
}

/// Refused unless there is room for `of` bytes more, with `unpacked` of
/// them packages, which come to a little under three times that.
fn room(dir: &Path, of: u64, unpacked: u64, free: fn(&Path) -> Option<u64>) -> Result<(), String> {
    let needs = of + 3 * unpacked;
    match free(dir).filter(|free| *free < needs) {
        // Rounded apart, so the two never read the same.
        Some(free) => Err(format!(
            "it needs {:.1} GB free, and there is {:.1} GB",
            (needs as f64 / 1e8).ceil() / 10.0,
            (free as f64 / 1e8).floor() / 10.0
        )),
        None => Ok(()),
    }
}

/// What a fetch was in the middle of when Fritz last stopped, removed: for
/// his start, before another can begin.
pub fn clear_unfinished(home: &Path) {
    let dir = dir(home);
    for file in [dir.join("model"), dir].iter().filter_map(|d| fs::read_dir(d).ok()).flatten().flatten() {
        if file.file_name().to_string_lossy().ends_with(".part") {
            let _ = fs::remove_file(file.path());
        }
    }
}

/// The bytes still to be fetched into `dir`, by a look at what is there:
/// nothing is hashed.
fn wanting(dir: &Path, pins: &Pins) -> u64 {
    let there = |path: PathBuf, size: u64| fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == size);
    let packages = pins.packages.iter().filter(|p| !there(dir.join(&p.name), p.size)).map(|p| p.size);
    let model = pins.model.files.iter().filter(|f| !there(dir.join("model").join(&f.name), f.size)).map(|f| f.size);
    model.sum::<u64>() + if lib_is_right(dir, pins) { 0 } else { packages.sum() }
}

fn whole(dir: &Path, pins: &Pins) -> bool {
    lib_is_right(dir, pins) && wanting(dir, pins) == 0
}

/// The folder to tell him of, as he starts from `home`: None for one he
/// can't hear with.
#[must_use]
pub fn his(home: &Path) -> Option<PathBuf> {
    let dir = dir(home);
    pins().is_ok_and(|p| whole(&dir, p)).then_some(dir)
}

/// Everything he hears with into `dir`, each file fetched only if it isn't
/// already there and right; what was fetched, by name.
fn fetch(
    pins: &Pins,
    dir: &Path,
    free: fn(&Path) -> Option<u64>,
    net: &mut dyn Transport,
    tell: &mut dyn FnMut(&Progress),
) -> Result<Vec<String>, FetchError> {
    let model = dir.join("model");
    fs::create_dir_all(&model).map_err(|e| failed("his folder")(e.to_string()))?;
    tell(&Progress::default());
    let lib = !lib_is_right(dir, pins);
    let packages: Vec<&Package> =
        pins.packages.iter().filter(|p| lib && !is_right(&dir.join(&p.name), p.size, &p.sha256)).collect();
    let files: Vec<&Pin> = pins.model.files.iter().filter(|f| !is_right(&model.join(&f.name), f.size, &f.sha256)).collect();
    let of = packages.iter().map(|p| p.size).chain(files.iter().map(|f| f.size)).sum();
    let unpacked = if lib { pins.packages.iter().map(|p| p.size).sum() } else { 0 };
    room(dir, of, unpacked, free).map_err(failed("his folder"))?;
    let mut each = Files { net, tell, got: 0, of };
    let mut fetched = Vec::new();
    for p in packages {
        each.fetch(&p.name, &p.url, &dir.join(&p.name), p.size, &p.sha256)?;
        fetched.push(p.name.clone());
    }
    if lib {
        put_together(pins, dir).map_err(failed("his packages"))?;
    }
    for f in files {
        each.fetch(&f.name, &format!("{}{}", pins.model.from, f.name), &model.join(&f.name), f.size, &f.sha256)?;
        fetched.push(f.name.clone());
    }
    Ok(fetched)
}

/// `lib` from the packages, which are kept until it is whole, so a try that
/// fails here has nothing to fetch again.
fn put_together(pins: &Pins, dir: &Path) -> Result<(), String> {
    let (lib, fresh, old) = (dir.join("lib"), dir.join("lib.new"), dir.join("lib.old"));
    let _ = fs::remove_dir_all(&fresh);
    let _ = fs::remove_dir_all(&old);
    let place = |name: &str| parts_of(name).ok_or_else(|| format!("an entry goes outside its folder: {name:?}"));
    let made = pins
        .packages
        .iter()
        .try_for_each(|p| unpack(&dir.join(&p.name), &fresh, place).map_err(|e| format!("{}: {e}", p.name)))
        .and_then(|()| fs::write(fresh.join(MARK), pins.mark(&fresh)).map_err(|e| format!("couldn't unpack them: {e}")))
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

/// Whether he can hear, and any fetch: what `hearing_status` answers and
/// [`STATUS_EVENT`] says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// All of it is there, by how much there is: nothing is hashed.
    pub here: bool,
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
    Status { here: whole(dir, pins), fetching, failed, size: wanting(dir, pins) }
}

fn start_with(
    fetches: &Fetches,
    dir: &Path,
    pins: Pins,
    net: MakeTransport,
    tell: impl Fn(&Status) + Send + 'static,
    done: impl FnOnce(bool) + Send + 'static,
) -> Result<Status, String> {
    let heard = whole(dir, &pins);
    let (me, at, into, his) = (fetches.clone(), dir.to_path_buf(), dir.to_path_buf(), dir.to_path_buf());
    let (of, after) = (pins.clone(), pins.clone());
    let now = pins.clone();
    fetches.run(
        "his hearing",
        net,
        move |net, tell| fetch(&pins, &into, updates::free, net, tell),
        move || tell(&status_of(&me, &at, &of)),
        move |well| done(well && !heard && whole(&his, &after)),
    )?;
    Ok(status_of(fetches, dir, &now))
}

fn fetches() -> &'static Fetches {
    static FETCHES: OnceLock<Fetches> = OnceLock::new();
    FETCHES.get_or_init(Fetches::default)
}

/// Whether the brain in `home` can hear, and how any fetch stands.
pub fn status(home: &Path) -> Result<Status, String> {
    Ok(status_of(fetches(), &dir(home), pins()?))
}

/// Fetch what the brain in `home` hears with, on a thread of its own, unless
/// a fetch is already under way. `tell` hears how it goes, and `done`
/// whether he can now hear where he couldn't. What it answers is the status
/// as the fetch starts.
pub fn start(
    home: &Path,
    net: MakeTransport,
    tell: impl Fn(&Status) + Send + 'static,
    done: impl FnOnce(bool) + Send + 'static,
) -> Result<Status, String> {
    start_with(fetches(), &dir(home), pins()?.clone(), net, tell, done)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::voice_fetch::tests::{listing, scratch, sha, zipped, Fake};
    use std::sync::{Arc, Mutex};

    /// Have the brain in `home` look as if it could hear: every file there
    /// and of its size, with nothing in it.
    pub(crate) fn pretend(home: &Path) {
        let (dir, pins) = (dir(home), pins().unwrap());
        for folder in ["lib", "model"] {
            fs::create_dir_all(dir.join(folder)).unwrap();
        }
        fs::write(dir.join("lib").join(MARK), pins.mark(&dir.join("lib"))).unwrap();
        for f in &pins.model.files {
            fs::File::create(dir.join("model").join(&f.name)).unwrap().set_len(f.size).unwrap();
        }
    }

    const PYPI: &str = "https://pypi.example.test/";
    const MODEL: &str = "https://models.example.test/resolve/1/";

    /// Two packages and a model, pinned in place of the real ones, and
    /// served. `version` is in the packages' names and files.
    fn fakes(version: &str) -> (Pins, Fake) {
        let mut net = Fake::default();
        let inside = format!("version {version}");
        let packages = [
            ("ears", vec![("ears/", &b""[..]), ("ears/__init__.py", inside.as_bytes()), ("ears.libs/sound.dll", b"MZ")]),
            ("words", vec![("words/data/deep/list.txt", &b"a b c"[..])]),
        ]
        .map(|(name, holds)| {
            let zip = zipped(&holds, true);
            let file = format!("{name}-{version}-py3-none-any.whl");
            net.served.insert(format!("{PYPI}{file}"), zip.clone());
            Package { url: format!("{PYPI}{file}"), name: file, size: zip.len() as u64, sha256: sha(&zip) }
        });
        let files = ["config.json", "model.bin"].map(|name| {
            let data = format!("the model's {name}").into_bytes();
            net.served.insert(format!("{MODEL}{name}"), data.clone());
            Pin { name: name.to_owned(), size: data.len() as u64, sha256: sha(&data) }
        });
        (Pins { packages: packages.into(), model: Model { from: MODEL.to_owned(), files: files.into() } }, net)
    }

    const WHOLE: [&str; 13] = [
        "lib", "lib/.from", "lib/ears", "lib/ears.libs", "lib/ears.libs/sound.dll", "lib/ears/__init__.py", "lib/words",
        "lib/words/data", "lib/words/data/deep", "lib/words/data/deep/list.txt", "model", "model/config.json",
        "model/model.bin",
    ];

    fn run(pins: &Pins, net: &mut Fake, dir: &Path) -> Result<Vec<String>, String> {
        fetch(pins, dir, |_| None, net, &mut |_| {}).map_err(|e| e.to_string())
    }

    /// From nothing, all of it is fetched, the packages are unpacked
    /// together, and nothing else is left; he is told of it only then.
    #[test]
    fn all_he_hears_with_is_fetched_and_put_together() {
        let d = scratch("hearing");
        let (pins, mut net) = fakes("1");
        let all = pins.packages.iter().map(|p| p.size).sum::<u64>() + pins.model.files.iter().map(|f| f.size).sum::<u64>();
        assert!(!whole(&d, &pins));
        assert_eq!(wanting(&d, &pins), all);
        let mut heard = Vec::new();
        let names = fetch(&pins, &d, |_| None, &mut net, &mut |p| heard.push(p.clone())).unwrap();
        assert_eq!(names, ["ears-1-py3-none-any.whl", "words-1-py3-none-any.whl", "config.json", "model.bin"]);
        assert_eq!(listing(&d), WHOLE);
        assert_eq!(fs::read(d.join("lib/ears/__init__.py")).unwrap(), b"version 1");
        assert!(whole(&d, &pins));
        assert_eq!(wanting(&d, &pins), 0);
        // How far it is: a look first, then up to all of it, never back.
        assert_eq!(heard[0], Progress::default());
        assert!(heard[1..].windows(2).all(|w| w[0].got <= w[1].got));
        assert!(heard[1..].iter().all(|p| p.of == all));
        // Each file named as it is begun, before any of it has come.
        let before = [&pins.packages[0].size, &pins.packages[1].size, &pins.model.files[0].size, &0];
        let begun = names.iter().enumerate().map(|(n, name)| Progress { file: name.clone(), got: before[..n].iter().copied().sum(), of: all });
        for file in begun {
            assert!(heard.contains(&file), "{file:?}");
        }
        assert_eq!(heard.last().unwrap(), &Progress { file: "model.bin".into(), got: all, of: all });
        // Again, nothing is asked for.
        net.asked.clear();
        assert_eq!(run(&pins, &mut net, &d).unwrap(), Vec::<String>::new());
        assert!(net.asked.is_empty());
        // What Python keeps of them changes nothing.
        fs::create_dir_all(d.join("lib/ears/__pycache__")).unwrap();
        fs::write(d.join("lib/ears/__pycache__/__init__.cpython-312.pyc"), b"kept").unwrap();
        // Any file short or gone, and he isn't whole.
        for gone in ["model/model.bin", "model/config.json", "lib/.from", "lib/ears.libs/sound.dll", "lib/words/data/deep/list.txt"] {
            let kept = fs::read(d.join(gone)).unwrap();
            fs::write(d.join(gone), b"x").unwrap();
            assert!(!whole(&d, &pins), "{gone} cut short");
            fs::remove_file(d.join(gone)).unwrap();
            assert!(!whole(&d, &pins), "no {gone}");
            fs::write(d.join(gone), kept).unwrap();
            assert!(whole(&d, &pins));
        }
        // A package's file gone: the packages are fetched again, not the model.
        fs::remove_file(d.join("lib/ears.libs/sound.dll")).unwrap();
        assert_eq!(wanting(&d, &pins), pins.packages.iter().map(|p| p.size).sum::<u64>());
        assert_eq!(run(&pins, &mut net, &d).unwrap(), names[..2]);
        assert_eq!(listing(&d), WHOLE);
        assert!(whole(&d, &pins));
        // One of the model's there but not right is fetched again.
        let right = fs::read(d.join("model/model.bin")).unwrap();
        fs::write(d.join("model/model.bin"), vec![0; right.len()]).unwrap();
        assert_eq!(run(&pins, &mut net, &d).unwrap(), ["model.bin"]);
        assert_eq!(fs::read(d.join("model/model.bin")).unwrap(), right);
        // All of it fetched and the packages not unpacked yet: nothing is
        // wanting, and he still can't hear.
        fs::remove_dir_all(d.join("lib")).unwrap();
        for p in &pins.packages {
            fs::write(d.join(&p.name), &net.served[&p.url]).unwrap();
        }
        assert!(wanting(&d, &pins) == 0 && !whole(&d, &pins));
        assert_eq!(run(&pins, &mut net, &d).unwrap(), Vec::<String>::new());
        assert_eq!(listing(&d), WHOLE);
        let _ = fs::remove_dir_all(&d);
    }

    /// Nothing is fetched without room for it, and for the packages
    /// unpacked; what a fetch that was cut off left is gone at his next start.
    #[test]
    fn a_fetch_needs_room_and_leaves_no_halves() {
        let d = scratch("hearing-room");
        let (mut pins, mut net) = fakes("1");
        let packages = pins.packages.iter().map(|p| p.size).sum::<u64>();
        let needs = wanting(&d, &pins) + 3 * packages;
        assert!(room(&d, needs - 3 * packages, packages, |_| None).is_ok(), "not told, not refused");
        pins.packages[0].size += 700_000_000;
        let none = fetch(&pins, &d, |_| Some(2_799_999_999), &mut net, &mut |_| {}).unwrap_err();
        assert_eq!(none.to_string(), "his folder: it needs 2.9 GB free, and there is 2.7 GB");
        assert!(net.asked.is_empty());
        assert_eq!(room(&d, 100, 0, |_| Some(99)).unwrap_err(), "it needs 0.1 GB free, and there is 0.0 GB");
        assert!(room(&d, 100, 0, |_| Some(100)).is_ok() && room(&d, 100, 1, |_| Some(102)).is_err());
        let home = d.join("home");
        clear_unfinished(&home);
        pretend(&home);
        let hearing = dir(&home);
        for half in ["model/model.bin.part", "ears-1-py3-none-any.whl.part", "ears-0-py3-none-any.whl"] {
            fs::write(hearing.join(half), b"half").unwrap();
        }
        clear_unfinished(&home);
        let left = listing(&hearing);
        assert!(!left.iter().any(|f| f.ends_with(".part")) && left.contains(&"ears-0-py3-none-any.whl".to_owned()), "{left:?}");
        assert!(his(&home).is_some());
        let _ = fs::remove_dir_all(&d);
    }

    /// What was fetched before a failure isn't fetched again, and nothing
    /// half there is taken for the whole.
    #[test]
    fn a_fetch_goes_on_from_where_the_last_one_failed() {
        let d = scratch("hearing-again");
        let (pins, mut net) = fakes("1");
        let model = format!("{MODEL}model.bin");
        let words = pins.packages[1].url.clone();
        let (bin, whl) = (net.served.remove(&model).unwrap(), net.served.remove(&words).unwrap());
        assert_eq!(run(&pins, &mut net, &d).unwrap_err(), "words-1-py3-none-any.whl: the server answered 404");
        assert_eq!(listing(&d), ["ears-1-py3-none-any.whl", "model"], "kept for the next try");
        assert_eq!(wanting(&d, &pins), pins.packages[1].size + pins.model.files.iter().map(|f| f.size).sum::<u64>());
        net.served.insert(words.clone(), whl);
        net.asked.clear();
        assert_eq!(run(&pins, &mut net, &d).unwrap_err(), "model.bin: the server answered 404");
        assert_eq!(net.asked, [words, format!("{MODEL}config.json"), model.clone()]);
        assert_eq!(listing(&d), WHOLE[..12], "no packages left, and no model.bin");
        assert!(!whole(&d, &pins));
        assert_eq!(wanting(&d, &pins), pins.model.files[1].size);
        // Not the one pinned: never kept.
        net.served.insert(model.clone(), b"another model, or a page that says no".to_vec());
        assert!(run(&pins, &mut net, &d).unwrap_err().starts_with("model.bin: "));
        assert_eq!(listing(&d), WHOLE[..12]);
        net.served.insert(model.clone(), bin);
        net.asked.clear();
        assert_eq!(run(&pins, &mut net, &d).unwrap(), ["model.bin"]);
        assert_eq!(net.asked, [model]);
        assert!(whole(&d, &pins));
        let _ = fs::remove_dir_all(&d);
    }

    /// After an update with other packages he isn't told of the old ones;
    /// only the packages are fetched, and take the old ones' place whole.
    #[test]
    fn other_packages_take_the_olds_place_and_the_model_stays() {
        let d = scratch("hearing-newer");
        let (old, mut net) = fakes("1");
        run(&old, &mut net, &d).unwrap();
        fs::write(d.join("lib/ears/only_in_1.py"), b"x").unwrap();
        fs::write(d.join("ears-0-py3-none-any.whl"), b"left by a fetch that never ended").unwrap();
        fs::write(d.join("words-0-py3-none-any.whl.part"), b"and the half it was at").unwrap();
        // And Fritz ended as one put them together.
        for folder in ["lib.new", "lib.old"] {
            fs::create_dir_all(d.join(folder)).unwrap();
            fs::write(d.join(folder).join("half.py"), b"x").unwrap();
        }
        let (new, mut net) = fakes("2");
        assert!(!whole(&d, &new));
        assert_eq!(wanting(&d, &new), new.packages.iter().map(|p| p.size).sum::<u64>());
        assert_eq!(run(&new, &mut net, &d).unwrap(), ["ears-2-py3-none-any.whl", "words-2-py3-none-any.whl"]);
        assert_eq!(listing(&d), WHOLE);
        assert_eq!(fs::read(d.join("lib/ears/__init__.py")).unwrap(), b"version 2");
        assert!(whole(&d, &new) && !whole(&d, &old));
        let _ = fs::remove_dir_all(&d);
    }

    /// A package that can't be unpacked leaves what was there, and says
    /// which. (The pins make it one of ours, so this is the last resort.)
    #[test]
    fn packages_that_cant_be_unpacked_change_nothing() {
        let d = scratch("hearing-broken");
        let (old, mut net) = fakes("1");
        run(&old, &mut net, &d).unwrap();
        for (name, why) in [
            ("../out.txt", r#"an entry goes outside its folder: "../out.txt""#),
            ("/out.txt", r#"an entry goes outside its folder: "/out.txt""#),
            ("C:out.txt", r#"an entry goes outside its folder: "C:out.txt""#),
        ] {
            let (mut new, mut net) = fakes("2");
            let bad = zipped(&[("words/a", b"a"), (name, b"out")], true);
            let p = &mut new.packages[1];
            (p.size, p.sha256) = (bad.len() as u64, sha(&bad));
            net.served.insert(p.url.clone(), bad);
            let said = run(&new, &mut net, &d).unwrap_err();
            assert_eq!(said, format!("his packages: words-2-py3-none-any.whl: {why}"));
            assert_eq!(fs::read(d.join("lib/ears/__init__.py")).unwrap(), b"version 1");
            assert!(whole(&d, &old) && !d.join("lib.new").exists());
            assert!(!d.parent().unwrap().join("out.txt").exists() && !d.join("out.txt").exists());
        }
        let _ = fs::remove_dir_all(&d);
    }

    /// The button's fetch: on its own thread, its end told, and that he can
    /// hear now said once, where he couldn't.
    #[test]
    fn a_fetch_that_lets_him_hear_says_so() {
        let d = scratch("hearing-start");
        let fetches = Fetches::default();
        let (ends, told) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
        let start = |gone: Option<&str>| {
            let n = ends.lock().unwrap().len() + 1;
            let (pins, mut net) = fakes("1");
            gone.map(|g| net.served.remove(&format!("{MODEL}{g}")).unwrap());
            let (e, t) = (ends.clone(), told.clone());
            let net: MakeTransport = Box::new(move || Ok(Box::new(net) as Box<dyn Transport>));
            let first = start_with(
                &fetches, &d, pins, net, move |s: &Status| t.lock().unwrap().push(s.clone()), move |h| e.lock().unwrap().push(h),
            );
            for _ in 0..500 {
                if ends.lock().unwrap().len() == n {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            (first.unwrap(), told.lock().unwrap().last().unwrap().clone())
        };
        let (first, end) = start(Some("model.bin"));
        assert!(!first.here && first.failed.is_none(), "{first:?}");
        let size = fakes("1").0.model.files[1].size;
        let failed = Some("model.bin: the server answered 404".to_owned());
        assert_eq!(end, Status { here: false, fetching: None, failed, size });
        let (_, end) = start(None);
        assert_eq!(end, Status { here: true, fetching: None, failed: None, size: 0 });
        start(None);
        assert_eq!(*ends.lock().unwrap(), [false, true, false], "only where he couldn't");
        // One at a time, whatever it is of.
        let (gate, wait) = std::sync::mpsc::channel::<()>();
        let held: MakeTransport = Box::new(move || Err(wait.recv().map_or_else(|e| e.to_string(), |()| "no network".into())));
        start_with(&fetches, &d, fakes("2").0, held, |_| {}, |_| {}).unwrap();
        let second = start_with(&fetches, &d, fakes("2").0, Box::new(|| unreachable!()), |_| {}, |_| {});
        assert_eq!(second.unwrap_err(), "his hearing is already being fetched");
        gate.send(()).unwrap();
        for _ in 0..500 {
            if fetches.standing().0.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["hearingStatusSamples"];
        let says = |here, size| Status { here, fetching: None, failed: None, size };
        let model = 483_546_902;
        let all = wanting(Path::new("Z:\\nowhere"), pins().unwrap());
        for (name, status) in [
            ("deaf", says(false, all)),
            ("fetching", Status { fetching: Some(Progress { file: "model.bin".into(), got: all - model, of: all }), ..says(false, model) }),
            ("failed", Status { failed: Some("model.bin: the connection was dropped".into()), ..says(false, model) }),
            ("hears", says(true, 0)),
        ] {
            assert_eq!(serde_json::to_value(status).unwrap(), samples[name], "{name}");
        }
    }

    /// The pins it is built with: from PyPI and one commit of the model's
    /// repository. tests/test_hearing_assets.py holds them to the brain's.
    #[test]
    fn the_pins_are_plain_files_over_https() {
        let p = pins().unwrap();
        assert!(p.packages.iter().all(|p| p.url.starts_with("https://files.pythonhosted.org/packages/") && p.url.ends_with(&p.name)));
        let commit = p.model.from.strip_prefix("https://huggingface.co/Systran/faster-whisper-small/resolve/").unwrap();
        assert!(commit.len() == 41 && commit.ends_with('/') && commit[..40].bytes().all(|b| b.is_ascii_hexdigit()));
        let hashes = p.packages.iter().map(|p| &p.sha256).chain(p.model.files.iter().map(|f| &f.sha256));
        assert!(hashes.into_iter().all(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())));
        assert_eq!(wanting(Path::new("Z:\\nowhere"), p), 535_064_783, "what the READMEs say");
        for bad in ["../a", "a/b", "", "C:a"] {
            let (mut p, _) = fakes("1");
            p.model.files[0].name = bad.to_owned();
            assert!(checked(p).unwrap_err().ends_with("isn't a plain file name"), "{bad}");
            let (mut p, _) = fakes("1");
            p.packages[1].name = bad.to_owned();
            assert!(checked(p).is_err(), "{bad}");
        }
        let (mut p, _) = fakes("1");
        p.packages[0].url = "http://pypi.example.test/a".to_owned();
        assert_eq!(checked(p).unwrap_err(), "hearing-assets.json: http://pypi.example.test/a isn't https");
        let (mut p, _) = fakes("1");
        p.model.from = "http://models.example.test/".to_owned();
        assert!(checked(p).is_err());
        assert!(checked(fakes("1").0).is_ok());
    }

    /// The real packages, put together as a fetch does: run with
    /// `FRITZ_TEST_WHEELS` naming a folder that has them.
    #[test]
    #[ignore = "needs the real packages, in the folder FRITZ_TEST_WHEELS names"]
    fn the_real_packages() {
        let d = PathBuf::from(std::env::var_os("FRITZ_TEST_WHEELS").unwrap());
        let pins = pins().unwrap();
        assert!(pins.packages.iter().all(|p| is_right(&d.join(&p.name), p.size, &p.sha256)));
        put_together(pins, &d).unwrap();
        assert!(lib_is_right(&d, pins));
    }
}
