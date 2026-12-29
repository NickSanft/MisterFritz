//! His voice fetched by the desk itself, on a click in Settings › Voice
//! (plan 17 PR 21), so a PC without the repo or Python can have it.
//!
//! It fetches what `scripts/fetch_voice.py` fetches, from the same two
//! places (the owner's DivoraVoiceMod release, and PyPI's onnxruntime
//! wheel), and keeps a file only once its size and SHA-256 are the ones
//! pinned in `desktop/voice-assets.json`, which the script reads too:
//! - each file is written as `<name>.part` and renamed once it is right;
//! - espeak-ng's data is unpacked to `espeak-ng-data.new`, every path
//!   checked to stay inside it, and swapped in whole once it has phontab;
//! - `onnxruntime.dll` is taken out of the wheel and checked against its
//!   own pin.
//!
//! The fetch runs nothing. kokoro_tts.rs later runs espeak-ng and loads ONNX
//! Runtime from these files, as it always has, which is why each is pinned.
//!
//! The network is WinHTTP (through `windows`), on a worker thread, with
//! redirects followed here so each hop stays on https. The two zips are read
//! by a small reader of their central directory (stored and deflated
//! entries, `miniz_oxide`), and the hashes are `sha2`'s; both crates were
//! already in Cargo.lock.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kokoro_tts;

/// What Settings › Voice hears while a fetch runs, and at its end: a
/// [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "voice:status";
/// The script's own name for itself, generic: nothing about the PC or its
/// owner is sent.
pub const USER_AGENT: &str = "fritz-fetch-voice/1";
/// The most redirects one file may take (GitHub's release takes one).
const MAX_REDIRECTS: usize = 5;
/// What a file is read in, to hash it.
const CHUNK: usize = 1 << 20;
/// The wheel's name while it is in his folder (deleted once the DLL is out).
const WHEEL_FILE: &str = "onnxruntime.whl";

/// One of the release's files.
#[derive(Debug, Clone, Deserialize)]
pub struct Pin {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

/// espeak-ng's data: a zip of one folder, which must hold `needs`.
#[derive(Debug, Clone, Deserialize)]
pub struct EspeakData {
    pub zip: String,
    pub size: u64,
    pub sha256: String,
    pub dir: String,
    pub needs: String,
    /// Beside the data, the zip's SHA-256, so a second fetch knows it.
    pub marker: String,
}

/// ONNX Runtime: the wheel it comes in, and the DLL taken out of it.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Runtime {
    pub wheel: String,
    pub size: u64,
    pub sha256: String,
    pub member: String,
    pub name: String,
    pub name_sha256: String,
}

/// `desktop/voice-assets.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Pins {
    pub release: String,
    pub files: Vec<Pin>,
    pub espeak_data: EspeakData,
    pub runtime: Runtime,
}

impl Pins {
    /// What a fetch from nothing fetches, in bytes (about 122 MB): the
    /// tests' measure of `size_for`.
    #[cfg(test)]
    fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum::<u64>() + self.espeak_data.size + self.runtime.size
    }

    /// What a fetch fetches for the files kokoro_tts finds `missing`, by
    /// their names: each one's own download (espeak-ng's data counted once).
    #[must_use]
    pub fn size_for(&self, missing: &[&str]) -> u64 {
        let espeak = |name: &str| name.starts_with(&format!("{}/", self.espeak_data.dir));
        let files: u64 = self.files.iter().filter(|f| missing.contains(&f.name.as_str())).map(|f| f.size).sum();
        let data = if missing.iter().any(|m| espeak(m)) { self.espeak_data.size } else { 0 };
        let runtime = if missing.contains(&self.runtime.name.as_str()) { self.runtime.size } else { 0 };
        files + data + runtime
    }
}

const PINS_JSON: &str = include_str!("../../voice-assets.json");

/// The pins built into the shell (a test reads them, so they always parse).
pub fn pins() -> Result<&'static Pins, String> {
    static PINS: OnceLock<Result<Pins, String>> = OnceLock::new();
    PINS.get_or_init(|| {
        let pins: Pins = serde_json::from_str(PINS_JSON).map_err(|e| format!("voice-assets.json: {e}"))?;
        checked(pins)
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The pins, refused unless every name is a plain file name in his folder
/// and every place is https.
fn checked(pins: Pins) -> Result<Pins, String> {
    let names = pins
        .files
        .iter()
        .map(|f| f.name.as_str())
        .chain([pins.espeak_data.zip.as_str(), pins.espeak_data.dir.as_str(), pins.runtime.name.as_str()]);
    for name in names.chain([pins.espeak_data.needs.as_str(), pins.espeak_data.marker.as_str()]) {
        if !plain_name(name) {
            return Err(format!("voice-assets.json: {name:?} isn't a plain file name"));
        }
    }
    for url in [&pins.release, &pins.runtime.wheel] {
        if !url.starts_with("https://") {
            return Err(format!("voice-assets.json: {url} isn't https"));
        }
    }
    Ok(pins)
}

/// A name that stays in the folder it is joined to: no separator, drive,
/// stream or climb, and not empty.
pub(crate) fn plain_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', ':'])
}

/// Why a fetch stopped: the file, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchError {
    pub file: String,
    pub why: String,
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.file, self.why)
    }
}

pub(crate) fn failed(file: &str) -> impl Fn(String) -> FetchError + '_ {
    move |why| FetchError { file: file.to_owned(), why }
}

/// One request's end: the body has all been given, or it is elsewhere.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hop {
    Body,
    Redirect(String),
}

/// The network, as the fetch needs it (WinHTTP; a fake in the tests).
pub trait Transport {
    /// GET `url`: its body given to `body` piece by piece (an error from
    /// `body` ends the request with it), or where it has moved. An answer
    /// other than 200 or a redirect is an error.
    fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String>;

    /// How many bytes `url` is, where its server says so without giving it.
    fn length(&mut self, _url: &str) -> Option<u64> {
        None
    }
}

/// Where `location` points, from `url`: an https URL, or a path on the same
/// server. Anything else (http, another scheme, a relative path) is refused.
fn next_url(url: &str, location: &str) -> Result<String, String> {
    if location.starts_with("https://") {
        return Ok(location.to_owned());
    }
    if location.starts_with('/') && !location.starts_with("//") {
        let (host, port, _) = split_https(url)?;
        return Ok(if port == 443 {
            format!("https://{host}{location}")
        } else {
            format!("https://{host}:{port}{location}")
        });
    }
    Err(format!("it was redirected to {location:?}, which isn't https"))
}

/// An https URL's host, port and path (with its query; never a fragment).
fn split_https(url: &str) -> Result<(String, u16, String), String> {
    let refused = || format!("{url:?} isn't an https URL it can fetch");
    let rest = url.strip_prefix("https://").ok_or_else(refused)?;
    let rest = rest.split('#').next().unwrap_or_default();
    let (authority, path) = match rest.find(['/', '?']) {
        Some(at) if rest[at..].starts_with('?') => (&rest[..at], format!("/{}", &rest[at..])),
        Some(at) => (&rest[..at], rest[at..].to_owned()),
        None => (rest, "/".to_owned()),
    };
    if authority.is_empty() || authority.contains(['@', '[', ']', '\\']) {
        return Err(refused());
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port)) => (host, port.parse::<u16>().ok().filter(|p| *p != 0).ok_or_else(refused)?),
        None => (authority, 443),
    };
    if host.is_empty() {
        return Err(refused());
    }
    Ok((host.to_owned(), port, path))
}

/// How many times, and how far apart, a rename is tried while something
/// (Defender, the search indexer) still has a file it just wrote open.
const RENAME_TRIES: u32 = 20;
const RENAME_WAIT: std::time::Duration = std::time::Duration::from_millis(150);

/// `fs::rename`, tried again for about three seconds while Windows says the
/// file, or one in the folder, is in use (access denied or a sharing
/// violation); any other failure at once.
pub(crate) fn rename(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut tries = 1;
    loop {
        match fs::rename(from, to) {
            Err(e) if tries < RENAME_TRIES && in_use(&e) => {
                tries += 1;
                std::thread::sleep(RENAME_WAIT);
            }
            done => return done,
        }
    }
}

/// Windows' access denied (5) or sharing violation (32).
fn in_use(e: &std::io::Error) -> bool {
    matches!(e.raw_os_error(), Some(5 | 32))
}

fn part_of(to: &Path) -> PathBuf {
    let mut name = to.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    to.with_file_name(name)
}

/// GET `url`, its body given to `body`. Redirects are followed, https only.
pub(crate) fn follow(
    net: &mut dyn Transport,
    url: &str,
    body: &mut dyn FnMut(&[u8]) -> Result<(), String>,
) -> Result<(), String> {
    let mut at = url.to_owned();
    let mut hops = 0;
    loop {
        split_https(&at)?;
        match net.get(&at, body)? {
            Hop::Body => return Ok(()),
            Hop::Redirect(location) => {
                hops += 1;
                if hops > MAX_REDIRECTS {
                    return Err(format!("redirected more than {MAX_REDIRECTS} times"));
                }
                at = next_url(&at, &location)?;
            }
        }
    }
}

/// `url` into `to`, by way of `to.part`: kept only if it is `size` bytes and
/// hashes to `sha`, else nothing is left behind. `got` hears the bytes so
/// far.
pub(crate) fn download(
    net: &mut dyn Transport,
    url: &str,
    to: &Path,
    size: u64,
    sha: &str,
    got: &mut dyn FnMut(u64),
) -> Result<(), String> {
    let part = part_of(to);
    let result = (|| {
        let mut out = fs::File::create(&part).map_err(|e| format!("couldn't write it: {e}"))?;
        let mut hash = Sha256::new();
        let mut n: u64 = 0;
        follow(net, url, &mut |block| {
            n += block.len() as u64;
            if n > size {
                return Err(format!("more than the {size} bytes it should be"));
            }
            hash.update(block);
            out.write_all(block).map_err(|e| format!("couldn't write it: {e}"))?;
            got(n);
            Ok(())
        })?;
        out.sync_all().map_err(|e| format!("couldn't write it: {e}"))?;
        drop(out);
        if n != size {
            return Err(format!("{n} bytes, not {size}"));
        }
        if hex(&hash.finalize()) != sha {
            return Err("its SHA-256 isn't the one pinned".to_owned());
        }
        rename(&part, to).map_err(|e| format!("couldn't put it in place: {e}"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha256_of(path: &Path) -> Option<String> {
    let mut f = fs::File::open(path).ok()?;
    let mut hash = Sha256::new();
    let mut block = vec![0u8; CHUNK];
    loop {
        let n = f.read(&mut block).ok()?;
        if n == 0 {
            return Some(hex(&hash.finalize()));
        }
        hash.update(&block[..n]);
    }
}

pub(crate) fn is_right(path: &Path, size: u64, sha: &str) -> bool {
    path.is_file() && fs::metadata(path).is_ok_and(|m| m.len() == size) && sha256_of(path).as_deref() == Some(sha)
}

fn espeak_data_is_right(dest: &Path, d: &EspeakData) -> bool {
    let dir = dest.join(&d.dir);
    dir.join(&d.needs).is_file()
        && fs::read_to_string(dir.join(&d.marker)).is_ok_and(|from| from.trim() == d.sha256)
}

fn runtime_is_right(dest: &Path, r: &Runtime) -> bool {
    let p = dest.join(&r.name);
    p.is_file() && sha256_of(&p).as_deref() == Some(r.name_sha256.as_str())
}

/// One entry of a zip, as its central directory lists it.
#[derive(Debug, Clone)]
struct Entry {
    name: String,
    flags: u16,
    method: u16,
    compressed: u64,
    size: u64,
    local: u64,
}

fn u16_at(b: &[u8], at: usize) -> Result<u16, String> {
    b.get(at..at + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| "the zip is cut short".to_owned())
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "the zip is cut short".to_owned())
}

/// The zip's entries, from its central directory (no zip64: neither zip
/// needs it).
fn entries(zip: &[u8]) -> Result<Vec<Entry>, String> {
    const END: u32 = 0x0605_4b50;
    const CENTRAL: u32 = 0x0201_4b50;
    // The end record is 22 bytes, then a comment of at most 65,535.
    let last = zip.len().checked_sub(22).ok_or("it isn't a zip")?;
    let end = (last.saturating_sub(0xFFFF)..=last)
        .rev()
        .find(|&at| u32_at(zip, at) == Ok(END))
        .ok_or("it isn't a zip")?;
    let count = u16_at(zip, end + 10)?;
    let dir_size = u32_at(zip, end + 12)? as usize;
    let dir_at = u32_at(zip, end + 16)? as usize;
    if count == 0xFFFF || dir_at == 0xFFFF_FFFF {
        return Err("it is a zip64, which isn't read".to_owned());
    }
    if dir_at.checked_add(dir_size).is_none_or(|e| e > end) {
        return Err("its directory is outside it".to_owned());
    }
    let mut at = dir_at;
    let mut out = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        if u32_at(zip, at)? != CENTRAL {
            return Err("its directory is broken".to_owned());
        }
        let name_len = usize::from(u16_at(zip, at + 28)?);
        let extra_len = usize::from(u16_at(zip, at + 30)?);
        let comment_len = usize::from(u16_at(zip, at + 32)?);
        let name = zip.get(at + 46..at + 46 + name_len).ok_or("the zip is cut short")?;
        out.push(Entry {
            name: String::from_utf8(name.to_vec()).map_err(|_| "an entry's name isn't text".to_owned())?,
            flags: u16_at(zip, at + 8)?,
            method: u16_at(zip, at + 10)?,
            compressed: u64::from(u32_at(zip, at + 20)?),
            size: u64::from(u32_at(zip, at + 24)?),
            local: u64::from(u32_at(zip, at + 42)?),
        });
        at += 46 + name_len + extra_len + comment_len;
    }
    Ok(out)
}

/// An entry's bytes, stored or deflated, checked to be its size.
fn read_entry(zip: &[u8], e: &Entry) -> Result<Vec<u8>, String> {
    const LOCAL: u32 = 0x0403_4b50;
    let local = usize::try_from(e.local).map_err(|_| "the zip is cut short")?;
    if u32_at(zip, local)? != LOCAL {
        return Err(format!("{} isn't where the zip says", e.name));
    }
    if e.flags & 1 != 0 {
        return Err(format!("{} is encrypted", e.name));
    }
    let start = local + 30 + usize::from(u16_at(zip, local + 26)?) + usize::from(u16_at(zip, local + 28)?);
    let len = usize::try_from(e.compressed).map_err(|_| "the zip is cut short")?;
    let data = zip.get(start..start.saturating_add(len)).ok_or("the zip is cut short")?;
    let size = usize::try_from(e.size).map_err(|_| "an entry is too big")?;
    let bytes = match e.method {
        0 => data.to_vec(),
        8 => miniz_oxide::inflate::decompress_to_vec_with_limit(data, size)
            .map_err(|err| format!("{} couldn't be unpacked: {err}", e.name))?,
        m => return Err(format!("{} is packed in a way that isn't read ({m})", e.name)),
    };
    if bytes.len() != size {
        return Err(format!("{} isn't the size the zip says", e.name));
    }
    Ok(bytes)
}

/// An entry's path as its parts, or None for an absolute path, a drive or
/// stream, or a climb.
pub(crate) fn parts_of(name: &str) -> Option<Vec<String>> {
    let name = name.replace('\\', "/");
    let parts: Vec<String> = name.split('/').filter(|p| !p.is_empty() && *p != ".").map(str::to_owned).collect();
    (!name.starts_with('/') && !name.contains(':') && !parts.iter().any(|p| p == "..")).then_some(parts)
}

/// An entry's path inside `top`, as its parts after `top` (empty for `top`
/// itself), or why not: anything outside `top` is refused.
fn inside(name: &str, top: &str) -> Result<Vec<String>, String> {
    match parts_of(name) {
        Some(parts) if parts.first().is_some_and(|p| p == top) => Ok(parts[1..].to_vec()),
        _ => Err(format!("the zip has an entry outside {top}: {name:?}")),
    }
}

/// Everything in the zip at `zip_path`, put in `into` where `place` has it
/// (None: left out), and nothing at all if `place` refuses an entry.
pub(crate) fn unpack(
    zip_path: &Path,
    into: &Path,
    place: impl Fn(&str) -> Result<Option<Vec<String>>, String>,
) -> Result<(), String> {
    let zip = fs::read(zip_path).map_err(|e| format!("couldn't read it: {e}"))?;
    let entries = entries(&zip)?;
    // Every path is checked before anything is written.
    let paths = entries.iter().map(|e| place(&e.name)).collect::<Result<Vec<_>, _>>()?;
    let couldnt = |e: std::io::Error| format!("couldn't unpack it: {e}");
    fs::create_dir_all(into).map_err(couldnt)?;
    for (e, parts) in entries.iter().zip(paths) {
        let Some(parts) = parts else { continue };
        let target = parts.iter().fold(into.to_path_buf(), |p, part| p.join(part));
        if e.name.ends_with(['/', '\\']) {
            fs::create_dir_all(&target).map_err(couldnt)?;
            continue;
        }
        if parts.is_empty() {
            return Err("the zip has a file where its folder should be".to_owned());
        }
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(couldnt)?;
        }
        fs::write(&target, read_entry(&zip, e)?).map_err(couldnt)?;
    }
    Ok(())
}

/// `fresh` in the place of `current`, the folder there before gone, or back
/// where it was if that fails.
pub(crate) fn swap_in(fresh: &Path, current: &Path, old: &Path) -> Result<(), String> {
    let moved = current.exists();
    if moved {
        rename(current, old).map_err(|e| format!("couldn't move the old data aside: {e}"))?;
    }
    if let Err(e) = rename(fresh, current) {
        // The old data back where it was, rather than left as .old.
        if moved && !current.exists() {
            let _ = rename(old, current);
        }
        return Err(format!("couldn't put it in place: {e}"));
    }
    let _ = fs::remove_dir_all(old);
    Ok(())
}

/// The files in `lib` and their bytes: not its mark, `mark`, nor what
/// Python keeps of them as it runs.
pub(crate) fn held(lib: &Path, mark: &str) -> (u64, u64) {
    let (mut files, mut bytes) = (0, 0);
    for entry in fs::read_dir(lib).into_iter().flatten().flatten().filter(|e| e.file_name() != mark && e.file_name() != "__pycache__") {
        let Ok(is) = entry.metadata() else { continue };
        let (f, b) = if is.is_dir() { held(&entry.path(), mark) } else { (1, is.len()) };
        files += f;
        bytes += b;
    }
    (files, bytes)
}

/// Refused unless `free` says there are `needs` bytes free where `dir` is,
/// or can't say.
pub(crate) fn room_for(dir: &Path, needs: u64, free: fn(&Path) -> Option<u64>) -> Result<(), String> {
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

/// espeak-ng's data from its zip, replacing any there before, and only once
/// the whole of it is unpacked and has `needs`.
fn unpack_espeak_data(zip_path: &Path, dest: &Path, d: &EspeakData) -> Result<(), String> {
    let fresh = dest.join(format!("{}.new", d.dir));
    let old = dest.join(format!("{}.old", d.dir));
    let _ = fs::remove_dir_all(&fresh);
    let _ = fs::remove_dir_all(&old);
    let result = (|| {
        unpack(zip_path, &fresh, |name| inside(name, &d.dir).map(Some))?;
        if !fresh.join(&d.needs).is_file() {
            return Err(format!("it has no {}/{}", d.dir, d.needs));
        }
        fs::write(fresh.join(&d.marker), &d.sha256).map_err(|e| format!("couldn't unpack it: {e}"))?;
        swap_in(&fresh, &dest.join(&d.dir), &old)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&fresh);
    }
    result
}

/// `onnxruntime.dll` out of the wheel, checked against its own pin, by way
/// of a `.part`.
fn extract_runtime(wheel: &Path, dest: &Path, r: &Runtime) -> Result<(), String> {
    let to = dest.join(&r.name);
    let part = part_of(&to);
    let result = (|| {
        let zip = fs::read(wheel).map_err(|e| format!("couldn't read the wheel: {e}"))?;
        let entry = entries(&zip)?
            .into_iter()
            .find(|e| e.name == r.member)
            .ok_or_else(|| format!("the wheel has no {}", r.member))?;
        let bytes = read_entry(&zip, &entry)?;
        if hex(&Sha256::digest(&bytes)) != r.name_sha256 {
            return Err("the one in the wheel isn't the one pinned".to_owned());
        }
        fs::write(&part, &bytes).map_err(|e| format!("couldn't write it: {e}"))?;
        rename(&part, &to).map_err(|e| format!("couldn't put it in place: {e}"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

/// How far a fetch is.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    /// The file being fetched now; empty while those already there are
    /// looked at.
    pub file: String,
    /// The bytes fetched so far, of `of`: what this fetch fetches.
    pub got: u64,
    pub of: u64,
}

impl Progress {
    /// The bytes here, of how many: what the taskbar's button shows.
    pub fn at(&self) -> (u64, u64) {
        (self.got, self.of)
    }
}

/// One fetch's files, as they come: `tell` hears how far it is.
pub(crate) struct Files<'a> {
    pub net: &'a mut dyn Transport,
    pub tell: &'a mut dyn FnMut(&Progress),
    /// The bytes fetched so far, of all it fetches.
    pub got: u64,
    pub of: u64,
}

impl Files<'_> {
    /// `url` into `to`, kept only if it is the one pinned.
    pub(crate) fn fetch(&mut self, name: &str, url: &str, to: &Path, size: u64, sha: &str) -> Result<(), FetchError> {
        let mut progress = Progress { file: name.to_owned(), got: self.got, of: self.of };
        (self.tell)(&progress);
        let (before, tell) = (self.got, &mut *self.tell);
        download(self.net, url, to, size, sha, &mut |n| {
            progress.got = before + n;
            tell(&progress);
        })
        .map_err(failed(name))?;
        self.got += size;
        Ok(())
    }
}

/// Everything his voice needs into `dest`, each file fetched only if it
/// isn't already there and right; what was fetched, by name.
pub fn fetch(
    pins: &Pins,
    dest: &Path,
    net: &mut dyn Transport,
    tell: &mut dyn FnMut(&Progress),
) -> Result<Vec<String>, FetchError> {
    let folder = failed("his folder");
    fs::create_dir_all(dest).map_err(|e| folder(e.to_string()))?;
    tell(&Progress::default());
    let files: Vec<&Pin> = pins.files.iter().filter(|f| !is_right(&dest.join(&f.name), f.size, &f.sha256)).collect();
    let d = &pins.espeak_data;
    let espeak = !espeak_data_is_right(dest, d);
    let r = &pins.runtime;
    let runtime = !runtime_is_right(dest, r);
    let of = files.iter().map(|f| f.size).sum::<u64>()
        + if espeak { d.size } else { 0 }
        + if runtime { r.size } else { 0 };
    let mut each = Files { net, tell, got: 0, of };
    let mut fetched = Vec::new();
    for f in files {
        each.fetch(&f.name, &format!("{}{}", pins.release, f.name), &dest.join(&f.name), f.size, &f.sha256)?;
        fetched.push(f.name.clone());
    }
    if espeak {
        let zip = dest.join(&d.zip);
        each.fetch(&d.zip, &format!("{}{}", pins.release, d.zip), &zip, d.size, &d.sha256)?;
        let unpacked = unpack_espeak_data(&zip, dest, d).map_err(failed(&d.zip));
        let _ = fs::remove_file(&zip);
        unpacked?;
        fetched.push(d.zip.clone());
    }
    if runtime {
        let wheel = dest.join(WHEEL_FILE);
        each.fetch(&r.name, &r.wheel, &wheel, r.size, &r.sha256)?;
        let taken = extract_runtime(&wheel, dest, r).map_err(failed(&r.name));
        let _ = fs::remove_file(&wheel);
        taken?;
        fetched.push(r.name.clone());
    }
    Ok(fetched)
}

/// Whether his voice is there, and any fetch: what `voice_status` answers
/// and [`STATUS_EVENT`] says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    /// Every file kokoro_tts needs is in his folder (files only: nothing is
    /// hashed or loaded).
    pub installed: bool,
    /// Those that aren't, by name.
    pub missing: Vec<&'static str>,
    /// A fetch under way: how far.
    pub fetching: Option<Progress>,
    /// Why the last fetch failed: the file, and why.
    pub failed: Option<String>,
    /// What a fetch fetches for the files that aren't there, in bytes
    /// (those there but wrong are found, and fetched too, by the fetch).
    pub size: u64,
}

#[derive(Debug, Default)]
struct State {
    fetching: Option<Progress>,
    failed: Option<String>,
    /// Something else is being done to the folder (`idle`): no fetch
    /// begins until it is.
    changing: bool,
}

/// The fetches into one folder: at most one at a time. hearing.rs has its
/// own.
#[derive(Debug, Default, Clone)]
pub struct Fetches {
    state: Arc<Mutex<State>>,
    /// The fetch under way was asked to stop.
    stopping: Arc<AtomicBool>,
}

/// Why a request ended that a fetch was asked to stop in the middle of.
const STOPPED: &str = "it was stopped";

/// The network, for a fetch that can be stopped: each request ends at the
/// next piece of a file once it is, and none starts.
struct Stoppable<'a> {
    net: &'a mut dyn Transport,
    stopping: &'a AtomicBool,
}

impl Transport for Stoppable<'_> {
    fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
        let stopping = self.stopping;
        let going = || if stopping.load(Ordering::SeqCst) { Err(STOPPED.to_owned()) } else { Ok(()) };
        going()?;
        self.net.get(url, &mut |piece| {
            going()?;
            body(piece)
        })
    }
}

/// The fetches into his folder.
pub fn fetches() -> &'static Fetches {
    static FETCHES: OnceLock<Fetches> = OnceLock::new();
    FETCHES.get_or_init(Fetches::default)
}

/// A boxed transport, made on the fetch's own thread.
pub type MakeTransport = Box<dyn FnOnce() -> Result<Box<dyn Transport>, String> + Send>;

impl Fetches {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// How far a fetch under way is, and why the last one failed.
    pub(crate) fn standing(&self) -> (Option<Progress>, Option<String>) {
        let s = self.state();
        (s.fetching.clone(), s.failed.clone())
    }

    /// Stop the fetch under way at the next piece of a file: the files it
    /// has whole are kept, for the next to go on from, and nothing is said
    /// to have failed. A fetch that is putting what it fetched in place
    /// ends as it would have. Whether one was under way.
    pub(crate) fn stop(&self) -> bool {
        let s = self.state();
        self.stopping.store(true, Ordering::SeqCst);
        s.fetching.is_some()
    }

    /// `change` made while no fetch is under way, and none can begin until
    /// it is done, though how it stands can be read meanwhile; refused
    /// while `what` is being fetched, or changed already.
    pub(crate) fn idle<T>(&self, what: &str, change: impl FnOnce() -> T) -> Result<T, String> {
        {
            let mut s = self.state();
            if s.fetching.is_some() {
                return Err(format!("{what} is being fetched: stop that first"));
            }
            if s.changing {
                return Err(format!("{what} is being changed already"));
            }
            s.changing = true;
        }
        /// Done with, however `change` ends: a panic too.
        struct Done<'a>(&'a Fetches);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0.state().changing = false;
            }
        }
        let _done = Done(self);
        Ok(change())
    }

    /// Run `job`, which fetches `what` and answers what it fetched, on a
    /// thread of its own, unless one is under way. `tell` is called as it
    /// goes (on each new file and each MB) and at its end, and `done` hears
    /// whether it came through.
    pub(crate) fn run(
        &self,
        what: &'static str,
        net: MakeTransport,
        job: impl FnOnce(&mut dyn Transport, &mut dyn FnMut(&Progress)) -> Result<Vec<String>, FetchError> + Send + 'static,
        tell: impl Fn() + Send + 'static,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> Result<(), String> {
        {
            let mut s = self.state();
            if s.fetching.is_some() {
                return Err(format!("{what} is already being fetched"));
            }
            if s.changing {
                return Err(format!("{what} is being changed: try again once it is"));
            }
            s.fetching = Some(Progress::default());
            s.failed = None;
            // A stop asked for before this began isn't for this.
            self.stopping.store(false, Ordering::SeqCst);
        }
        let me = self.clone();
        let spawned = std::thread::Builder::new().name("fetch".into()).spawn(move || {
            let mut said: Option<(String, u64)> = None;
            // A panic is a failure like any other, so the fetch still ends.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                net().map_err(failed("the network")).and_then(|mut net| {
                    let mut net = Stoppable { net: net.as_mut(), stopping: &me.stopping };
                    job(&mut net, &mut |p| {
                        me.state().fetching = Some(p.clone());
                        let step = (p.file.clone(), p.got >> 20);
                        if said.as_ref() != Some(&step) {
                            said = Some(step);
                            tell();
                        }
                    })
                })
            }))
            .unwrap_or_else(|_| Err(failed("the fetch")("it stopped unexpectedly".to_owned())));
            let stopped = {
                let mut s = me.state();
                let stopped = me.stopping.load(Ordering::SeqCst);
                s.fetching = None;
                // Stopped, it failed only as it was asked to.
                s.failed = result.as_ref().err().filter(|_| !stopped).map(ToString::to_string);
                stopped
            };
            match &result {
                Ok(names) if names.is_empty() => tracing::info!("{what}: every file was already there"),
                Ok(names) => tracing::info!("{what}: fetched {}", names.join(", ")),
                Err(_) if stopped => tracing::info!("{what}: the fetch was stopped"),
                Err(e) => tracing::warn!(%e, "{what}: the fetch failed"),
            }
            tell();
            done(result.is_ok());
        });
        if let Err(e) = spawned {
            self.state().fetching = None;
            return Err(format!("couldn't start the fetch: {e}"));
        }
        Ok(())
    }

    /// Whether his voice is in `dir`, and how any fetch stands.
    #[must_use]
    pub fn status(&self, dir: &Path) -> Status {
        // The fetch first: one that has ended has put every file in place,
        // where one that ended after a look at them would read as a voice
        // fetched with a file missing.
        let (fetching, failed) = self.standing();
        let missing = kokoro_tts::Assets::in_dir(dir).missing();
        Status {
            installed: missing.is_empty(),
            size: pins().map(|p| p.size_for(&missing)).unwrap_or_default(),
            missing,
            fetching,
            failed,
        }
    }

    /// Fetch his voice into `dir` as `pins` say, on a thread of its own,
    /// unless a fetch is already under way. `tell` hears the status as it
    /// goes (on each new file and each MB) and at the end; `done` hears
    /// whether he can now speak where he couldn't before. What it answers is
    /// the status as the fetch starts.
    pub fn start(
        &self,
        dir: &Path,
        pins: Pins,
        net: MakeTransport,
        tell: impl Fn(&Status) + Send + 'static,
        done: impl FnOnce(bool) + Send + 'static,
    ) -> Result<Status, String> {
        let spoke = kokoro_tts::Assets::in_dir(dir).installed();
        let (me, at, into, his) = (self.clone(), dir.to_path_buf(), dir.to_path_buf(), dir.to_path_buf());
        self.run(
            "his voice",
            net,
            move |net, tell| fetch(&pins, &into, net, tell),
            move || tell(&me.status(&at)),
            move |well| done(well && !spoke && kokoro_tts::Assets::in_dir(&his).installed()),
        )?;
        Ok(self.status(dir))
    }
}

/// WinHTTP's commonest failures in words: their own text is in winhttp.dll,
/// not the system's table, so Windows would give only a number.
fn winhttp_words(code: u32) -> Option<&'static str> {
    Some(match code {
        12002 => "it timed out",
        12007 => "the server's name couldn't be found (is this PC online?)",
        12029 => "couldn't connect to the server (is this PC online?)",
        12030 => "the connection was dropped",
        12152 => "the server's answer couldn't be read",
        12175 => "the secure connection failed",
        _ => return None,
    })
}

/// What a server said that gave neither what was asked for nor where it is.
pub(crate) fn answered(code: u32) -> String {
    format!("the server answered {code}")
}

/// The real network: WinHTTP, with redirects left to [`follow`]. The server
/// is told `user_agent`.
#[cfg(windows)]
pub fn winhttp(user_agent: &'static str) -> MakeTransport {
    Box::new(move || winhttp::WinHttp::new(user_agent).map(|w| Box::new(w) as Box<dyn Transport>))
}

#[cfg(windows)]
mod winhttp {
    use super::{answered, split_https, winhttp_words, Hop, Transport};
    use std::ffi::c_void;
    use windows::core::{HSTRING, PCWSTR};
    use windows::Win32::Networking::WinHttp::{
        WinHttpCloseHandle, WinHttpConnect, WinHttpOpen, WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpReadData,
        WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts,
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_DISABLE_REDIRECTS, WINHTTP_FLAG_SECURE,
        WINHTTP_OPTION_DISABLE_FEATURE, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_LOCATION,
        WINHTTP_QUERY_STATUS_CODE,
    };

    /// What went wrong, in words where WinHTTP's own are only a number.
    fn said(e: &windows::core::Error) -> String {
        // A Win32 error as an HRESULT: 0x8007xxxx.
        let h = e.code().0 as u32;
        match (h >> 16 == 0x8007).then(|| winhttp_words(h & 0xFFFF)).flatten() {
            Some(words) => words.to_owned(),
            None => e.to_string(),
        }
    }

    /// A WinHTTP handle, closed when dropped.
    struct Handle(*mut c_void);

    impl Handle {
        fn new(h: *mut c_void, what: &str) -> Result<Self, String> {
            if h.is_null() {
                Err(format!("{what}: {}", said(&windows::core::Error::from_win32())))
            } else {
                Ok(Self(h))
            }
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: a handle WinHTTP gave, closed once.
            unsafe {
                let _ = WinHttpCloseHandle(self.0);
            }
        }
    }

    pub struct WinHttp {
        session: Handle,
    }

    impl WinHttp {
        pub fn new(user_agent: &str) -> Result<Self, String> {
            // SAFETY: plain calls with owned strings; the handle is checked.
            let session = Handle::new(
                unsafe {
                    WinHttpOpen(
                        &HSTRING::from(user_agent),
                        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                        PCWSTR::null(),
                        PCWSTR::null(),
                        0,
                    )
                },
                "couldn't start WinHTTP",
            )?;
            // Resolve, connect and send within 30 s; a minute's silence ends a read.
            // SAFETY: a live session handle.
            unsafe { WinHttpSetTimeouts(session.0, 30_000, 30_000, 30_000, 60_000) }
                .map_err(|e| format!("couldn't set WinHTTP's timeouts: {}", said(&e)))?;
            Ok(Self { session })
        }

        /// `method` of `url`, sent and answered: its headers are here.
        fn send(&self, method: &str, url: &str) -> Result<Sent, String> {
            let (host, port, path) = split_https(url)?;
            // SAFETY: a live session handle and owned strings; each handle is
            // checked, and closed when dropped (the request before its
            // connection).
            let connect = Handle::new(
                unsafe { WinHttpConnect(self.session.0, &HSTRING::from(host.as_str()), port, 0) },
                "couldn't reach the server",
            )?;
            let request = Handle::new(
                unsafe {
                    WinHttpOpenRequest(
                        connect.0,
                        &HSTRING::from(method),
                        &HSTRING::from(path.as_str()),
                        PCWSTR::null(),
                        PCWSTR::null(),
                        std::ptr::null(),
                        WINHTTP_FLAG_SECURE,
                    )
                },
                "couldn't ask the server",
            )?;
            // Redirects are followed by `follow`, which keeps each on https.
            let off = WINHTTP_DISABLE_REDIRECTS.to_ne_bytes();
            unsafe { WinHttpSetOption(Some(request.0.cast_const()), WINHTTP_OPTION_DISABLE_FEATURE, Some(&off)) }
                .map_err(|e| format!("couldn't ask the server: {}", said(&e)))?;
            unsafe { WinHttpSendRequest(request.0, None, None, 0, 0, 0) }
                .map_err(|e| format!("couldn't ask the server: {}", said(&e)))?;
            unsafe { WinHttpReceiveResponse(request.0, std::ptr::null_mut()) }
                .map_err(|e| format!("no answer from the server: {}", said(&e)))?;
            Ok(Sent { request, _connect: connect })
        }
    }

    /// A request, and the connection it is on: closed in that order.
    struct Sent {
        request: Handle,
        _connect: Handle,
    }

    /// A header that is a number.
    fn number(request: &Handle, which: u32, what: &str) -> Result<u32, String> {
        let mut number: u32 = 0;
        let mut len: u32 = 4;
        // SAFETY: a four-byte buffer for a number, as asked.
        unsafe {
            WinHttpQueryHeaders(
                request.0,
                which | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&raw mut number).cast()),
                &mut len,
                std::ptr::null_mut(),
            )
        }
        .map_err(|e| format!("no {what} in the answer: {}", said(&e)))?;
        Ok(number)
    }

    fn status_code(request: &Handle) -> Result<u32, String> {
        number(request, WINHTTP_QUERY_STATUS_CODE, "status")
    }

    fn location(request: &Handle) -> Result<String, String> {
        let mut len: u32 = 0;
        // SAFETY: no buffer: this asks only for the length, in bytes.
        let _ = unsafe {
            WinHttpQueryHeaders(request.0, WINHTTP_QUERY_LOCATION, PCWSTR::null(), None, &mut len, std::ptr::null_mut())
        };
        if len == 0 {
            return Err("it was redirected nowhere".to_owned());
        }
        let mut buf = vec![0u16; len as usize / 2 + 1];
        let mut bytes = u32::try_from(buf.len() * 2).map_err(|_| "the redirect is too long".to_owned())?;
        // SAFETY: a buffer of `bytes` bytes.
        unsafe {
            WinHttpQueryHeaders(
                request.0,
                WINHTTP_QUERY_LOCATION,
                PCWSTR::null(),
                Some(buf.as_mut_ptr().cast()),
                &mut bytes,
                std::ptr::null_mut(),
            )
        }
        .map_err(|e| format!("couldn't read the redirect: {}", said(&e)))?;
        Ok(String::from_utf16_lossy(&buf[..bytes as usize / 2]))
    }

    impl Transport for WinHttp {
        fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
            let sent = self.send("GET", url)?;
            let request = &sent.request;
            match status_code(request)? {
                200 => {}
                301 | 302 | 303 | 307 | 308 => return location(request).map(Hop::Redirect),
                code => return Err(answered(code)),
            }
            let mut buf = vec![0u8; 1 << 16];
            let cap = u32::try_from(buf.len()).unwrap_or(u32::MAX);
            loop {
                let mut read: u32 = 0;
                // SAFETY: a buffer of `cap` bytes; WinHTTP says how many it filled.
                unsafe { WinHttpReadData(request.0, buf.as_mut_ptr().cast(), cap, &mut read) }
                    .map_err(|e| format!("the download stopped: {}", said(&e)))?;
                if read == 0 {
                    return Ok(Hop::Body);
                }
                body(&buf[..read as usize])?;
            }
        }

        fn length(&mut self, url: &str) -> Option<u64> {
            let sent = self.send("HEAD", url).ok()?;
            (status_code(&sent.request) == Ok(200)).then(|| number(&sent.request, WINHTTP_QUERY_CONTENT_LENGTH, "length").ok())?.map(u64::from)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;

    pub(crate) fn scratch(name: &str) -> PathBuf {
        let d = crate::scratch::run().join(format!("voice-fetch-{name}"));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    pub(crate) fn sha(b: &[u8]) -> String {
        hex(&Sha256::digest(b))
    }

    /// A zip of `entries`, each stored or (when `deflate`) deflated, as
    /// Python's zipfile writes one: local headers, then the directory.
    pub(crate) fn zipped(entries: &[(&str, &[u8])], deflate: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut dir = Vec::new();
        for (name, data) in entries {
            let (method, packed): (u16, Vec<u8>) = if deflate && !name.ends_with('/') {
                (8, miniz_oxide::deflate::compress_to_vec(data, 6))
            } else {
                (0, data.to_vec())
            };
            let at = u32::try_from(out.len()).unwrap();
            let n = u16::try_from(name.len()).unwrap();
            let c = u32::try_from(packed.len()).unwrap();
            let s = u32::try_from(data.len()).unwrap();
            out.extend(0x0403_4b50u32.to_le_bytes());
            out.extend([20, 0, 0, 0]);
            out.extend(method.to_le_bytes());
            out.extend([0; 8]); // time, date, crc
            out.extend(c.to_le_bytes());
            out.extend(s.to_le_bytes());
            out.extend(n.to_le_bytes());
            out.extend([0, 0]);
            out.extend(name.as_bytes());
            out.extend(&packed);
            dir.extend(0x0201_4b50u32.to_le_bytes());
            dir.extend([20, 0, 20, 0, 0, 0]);
            dir.extend(method.to_le_bytes());
            dir.extend([0; 8]);
            dir.extend(c.to_le_bytes());
            dir.extend(s.to_le_bytes());
            dir.extend(n.to_le_bytes());
            dir.extend([0; 12]); // extra, comment, disk, attributes
            dir.extend(at.to_le_bytes());
            dir.extend(name.as_bytes());
        }
        let dir_at = u32::try_from(out.len()).unwrap();
        let count = u16::try_from(entries.len()).unwrap();
        let dir_len = u32::try_from(dir.len()).unwrap();
        out.extend(&dir);
        out.extend(0x0605_4b50u32.to_le_bytes());
        out.extend([0; 4]);
        out.extend(count.to_le_bytes());
        out.extend(count.to_le_bytes());
        out.extend(dir_len.to_le_bytes());
        out.extend(dir_at.to_le_bytes());
        out.extend([0, 0]);
        out
    }

    /// The network, faked: what each URL answers, and every URL asked.
    #[derive(Default, Clone)]
    pub(crate) struct Fake {
        pub served: HashMap<String, Vec<u8>>,
        moved: HashMap<String, String>,
        pub asked: Vec<String>,
        /// Bytes to give before failing, for a cut-off download.
        pub cut_after: Option<usize>,
    }

    impl Transport for Fake {
        fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
            self.asked.push(url.to_owned());
            if self.asked.len() > 50 {
                panic!("asked more than 50 times: {:?}", &self.asked[..5]);
            }
            if let Some(to) = self.moved.get(url) {
                return Ok(Hop::Redirect(to.clone()));
            }
            let data = self.served.get(url).ok_or_else(|| "the server answered 404".to_owned())?;
            let end = self.cut_after.map_or(data.len(), |n| n.min(data.len()));
            for block in data[..end].chunks(7) {
                body(block)?;
            }
            if end < data.len() {
                return Err("the download stopped".to_owned());
            }
            Ok(Hop::Body)
        }
    }

    const RELEASE: &str = "https://example.test/release/";
    const WHEEL_URL: &str = "https://pypi.example.test/onnxruntime.whl";
    const MEMBER: &str = "onnxruntime/capi/onnxruntime.dll";

    /// Fake files pinned in place of the real ones, and served.
    struct Fakes {
        pins: Pins,
        net: Fake,
    }

    fn fakes() -> Fakes {
        let names = [
            "kokoro-v1.0.int8.onnx",
            "voices-divora.bin",
            "kokoro-config.json",
            "espeak-ng.exe",
            "libespeak-ng.dll",
        ];
        let mut net = Fake::default();
        let mut files = Vec::new();
        for name in names {
            let data = format!("fake {name}").repeat(3).into_bytes();
            files.push(Pin { name: name.to_owned(), size: data.len() as u64, sha256: sha(&data) });
            net.served.insert(format!("{RELEASE}{name}"), data);
        }
        let espeak = zipped(
            &[("espeak-ng-data/", b""), ("espeak-ng-data/phontab", b"phon"), ("espeak-ng-data/voices/gb", b"gb")],
            true,
        );
        net.served.insert(format!("{RELEASE}espeak-ng-data.zip"), espeak.clone());
        let dll = b"MZ a fake runtime, long enough to deflate well: aaaaaaaaaaaaaaaaaaaaaaaa".to_vec();
        let wheel = zipped(&[("onnxruntime/__init__.py", b"x"), (MEMBER, &dll)], true);
        net.served.insert(WHEEL_URL.to_owned(), wheel.clone());
        let pins = Pins {
            release: RELEASE.to_owned(),
            files,
            espeak_data: EspeakData {
                zip: "espeak-ng-data.zip".to_owned(),
                size: espeak.len() as u64,
                sha256: sha(&espeak),
                dir: "espeak-ng-data".to_owned(),
                needs: "phontab".to_owned(),
                marker: ".from-zip".to_owned(),
            },
            runtime: Runtime {
                wheel: WHEEL_URL.to_owned(),
                size: wheel.len() as u64,
                sha256: sha(&wheel),
                member: MEMBER.to_owned(),
                name: "onnxruntime.dll".to_owned(),
                name_sha256: sha(&dll),
            },
        };
        Fakes { pins, net }
    }

    pub(crate) fn listing(d: &Path) -> Vec<String> {
        let mut out = Vec::new();
        let mut stack = vec![d.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for e in fs::read_dir(&dir).unwrap() {
                let p = e.unwrap().path();
                out.push(p.strip_prefix(d).unwrap().to_string_lossy().replace('\\', "/"));
                if p.is_dir() {
                    stack.push(p);
                }
            }
        }
        out.sort();
        out
    }

    fn run(f: &mut Fakes, d: &Path) -> (Result<Vec<String>, FetchError>, Vec<Progress>) {
        let mut heard = Vec::new();
        let r = fetch(&f.pins, d, &mut f.net, &mut |p| heard.push(p.clone()));
        (r, heard)
    }

    #[test]
    fn everything_is_fetched_checked_and_nothing_else_is_left() {
        let d = scratch("all");
        let mut f = fakes();
        let (r, heard) = run(&mut f, &d);
        let mut want: Vec<String> = f.pins.files.iter().map(|p| p.name.clone()).collect();
        want.extend(["espeak-ng-data.zip".to_owned(), "onnxruntime.dll".to_owned()]);
        assert_eq!(r.unwrap(), want);
        assert_eq!(
            listing(&d),
            [
                "espeak-ng-data",
                "espeak-ng-data/.from-zip",
                "espeak-ng-data/phontab",
                "espeak-ng-data/voices",
                "espeak-ng-data/voices/gb",
                "espeak-ng.exe",
                "kokoro-config.json",
                "kokoro-v1.0.int8.onnx",
                "libespeak-ng.dll",
                "onnxruntime.dll",
                "voices-divora.bin",
            ]
        );
        assert_eq!(fs::read(d.join("espeak-ng-data/voices/gb")).unwrap(), b"gb");
        assert_eq!(sha256_of(&d.join("onnxruntime.dll")).unwrap(), f.pins.runtime.name_sha256);
        assert_eq!(fs::read_to_string(d.join("espeak-ng-data/.from-zip")).unwrap(), f.pins.espeak_data.sha256);
        assert!(kokoro_tts::Assets::in_dir(&d).installed(), "everything the shell needs");
        // The progress: a look first, then every byte counted once, ending at all.
        assert_eq!(heard[0], Progress::default());
        let of = f.pins.size();
        assert!(heard[1..].iter().all(|p| p.of == of && !p.file.is_empty()), "{:?}", &heard[..3]);
        assert!(heard.windows(2).all(|w| w[0].got <= w[1].got), "never backwards");
        assert_eq!(heard.last().unwrap().got, of);
        assert_eq!(heard.last().unwrap().file, "onnxruntime.dll");
        assert!(heard.iter().any(|p| p.file == "espeak-ng-data.zip"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_second_fetch_fetches_nothing() {
        let d = scratch("again");
        let mut f = fakes();
        run(&mut f, &d).0.unwrap();
        f.net.asked.clear();
        let (r, heard) = run(&mut f, &d);
        assert_eq!(r.unwrap(), Vec::<String>::new());
        assert!(f.net.asked.is_empty(), "{:?}", f.net.asked);
        assert_eq!(heard, [Progress::default()]);
        // A wrong file is fetched again, and only it: one of the release's,
        // and the runtime (its wheel).
        // The pack as big as it should be, one byte changed: only its hash
        // tells.
        let mut pack = fs::read(d.join("voices-divora.bin")).unwrap();
        pack[0] ^= 1;
        fs::write(d.join("voices-divora.bin"), pack).unwrap();
        fs::write(d.join("onnxruntime.dll"), b"MZ another runtime").unwrap();
        let (r, heard) = run(&mut f, &d);
        assert_eq!(r.unwrap(), ["voices-divora.bin", "onnxruntime.dll"]);
        assert_eq!(f.net.asked, [format!("{RELEASE}voices-divora.bin"), WHEEL_URL.to_owned()]);
        assert_eq!(heard.last().unwrap().of, f.pins.files[1].size + f.pins.runtime.size, "only what it fetches");
        let _ = fs::remove_dir_all(&d);
    }

    /// A short file, a long one and a wrong one are each refused, and
    /// nothing of them is kept, not even the `.part`.
    #[test]
    fn a_wrong_file_is_never_kept() {
        let url = format!("{RELEASE}kokoro-config.json");
        let right = fakes().net.served[&url].clone();
        let mut wrong = right.clone();
        wrong[0] ^= 1;
        for (case, served, says) in [
            ("short", right[..right.len() - 1].to_vec(), format!("{} bytes, not {}", right.len() - 1, right.len())),
            ("long", [right.as_slice(), b"!"].concat(), format!("more than the {} bytes it should be", right.len())),
            ("wrong", wrong, "its SHA-256 isn't the one pinned".to_owned()),
        ] {
            let d = scratch(case);
            let mut f = fakes();
            f.net.served.insert(url.clone(), served);
            let err = run(&mut f, &d).0.unwrap_err();
            assert_eq!(err, FetchError { file: "kokoro-config.json".to_owned(), why: says }, "{case}");
            assert_eq!(listing(&d), ["kokoro-v1.0.int8.onnx", "voices-divora.bin"], "{case}");
            let _ = fs::remove_dir_all(&d);
        }
    }

    #[test]
    fn a_download_cut_off_leaves_nothing() {
        let d = scratch("cut");
        let mut f = fakes();
        f.net.cut_after = Some(10);
        let err = run(&mut f, &d).0.unwrap_err();
        assert_eq!(err.to_string(), "kokoro-v1.0.int8.onnx: the download stopped");
        assert_eq!(listing(&d), Vec::<String>::new());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_redirect_is_followed_on_https_only() {
        let d = scratch("redirect");
        let mut f = fakes();
        let name = "kokoro-v1.0.int8.onnx";
        let from = format!("{RELEASE}{name}");
        let data = f.net.served.remove(&from).unwrap();
        f.net.moved.insert(from.clone(), "https://objects.example.test/a?b=1".to_owned());
        f.net.moved.insert("https://objects.example.test/a?b=1".to_owned(), "/b/c".to_owned());
        f.net.served.insert("https://objects.example.test/b/c".to_owned(), data.clone());
        run(&mut f, &d).0.unwrap();
        assert_eq!(f.net.asked[..3], [from.clone(), "https://objects.example.test/a?b=1".to_owned(), "https://objects.example.test/b/c".to_owned()]);
        assert_eq!(fs::read(d.join(name)).unwrap(), data);
        // Off https, or round and round: refused, and nothing kept.
        for (case, to) in [("http", "http://objects.example.test/b/c"), ("loop", from.as_str())] {
            let d = scratch(case);
            let mut f = fakes();
            f.net.served.remove(&from);
            f.net.moved.insert(from.clone(), to.to_owned());
            let err = run(&mut f, &d).0.unwrap_err();
            assert_eq!(err.file, name, "{case}");
            let want = if case == "http" {
                format!("it was redirected to {to:?}, which isn't https")
            } else {
                format!("redirected more than {MAX_REDIRECTS} times")
            };
            assert_eq!(err.why, want, "{case}");
            assert_eq!(f.net.asked.len(), if case == "http" { 1 } else { MAX_REDIRECTS + 1 }, "{case}");
            assert_eq!(listing(&d), Vec::<String>::new(), "{case}");
            let _ = fs::remove_dir_all(&d);
        }
        let _ = fs::remove_dir_all(&d);
    }

    /// A place off https is never asked for, whoever names it.
    #[test]
    fn a_url_off_https_is_never_asked() {
        let d = scratch("off-https");
        let mut net = fakes().net;
        net.served.insert("http://example.test/x".to_owned(), b"x".to_vec());
        let err = download(&mut net, "http://example.test/x", &d.join("x"), 1, &sha(b"x"), &mut |_| {}).unwrap_err();
        assert_eq!(err, "\"http://example.test/x\" isn't an https URL it can fetch");
        assert!(net.asked.is_empty());
        assert_eq!(listing(&d), Vec::<String>::new());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn a_redirect_points_where_it_says() {
        let at = "https://github.example.test/a/b";
        assert_eq!(next_url(at, "https://x.test/y").unwrap(), "https://x.test/y");
        assert_eq!(next_url(at, "/y?z").unwrap(), "https://github.example.test/y?z");
        assert_eq!(next_url("https://h.test:8443/a", "/y").unwrap(), "https://h.test:8443/y");
        for bad in ["http://x.test/y", "//x.test/y", "y", "", "ftp://x.test/"] {
            assert!(next_url(at, bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn only_https_urls_are_asked_for() {
        let ok = |u: &str| split_https(u).unwrap();
        assert_eq!(ok("https://h.test/a/b?c=d#e"), ("h.test".to_owned(), 443, "/a/b?c=d".to_owned()));
        assert_eq!(ok("https://h.test"), ("h.test".to_owned(), 443, "/".to_owned()));
        assert_eq!(ok("https://h.test?q"), ("h.test".to_owned(), 443, "/?q".to_owned()));
        assert_eq!(ok("https://h.test:8443/x"), ("h.test".to_owned(), 8443, "/x".to_owned()));
        for bad in [
            "http://h.test/",
            "https://",
            "https:///x",
            "https://u:p@h.test/",
            "https://u@h.test/",
            "https://h.test:0/",
            "https://h.test:99999/",
            "https://:443/",
            "https://[::1]/",
            "HTTPS://h.test/",
        ] {
            assert!(split_https(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn espeak_data_stays_inside_its_folder() {
        for bad in [
            "espeak-ng-data/../escaped",
            "../escaped",
            "/espeak-ng-data/x",
            "\\espeak-ng-data\\x",
            "C:/espeak-ng-data/x",
            "espeak-ng-data/x:stream",
            "other/x",
            "espeak-ng-data\\..\\x",
        ] {
            let d = scratch("climb");
            let mut f = fakes();
            let zip = zipped(&[("espeak-ng-data/phontab", b"phon"), (bad, b"out")], false);
            f.pins.espeak_data.size = zip.len() as u64;
            f.pins.espeak_data.sha256 = sha(&zip);
            f.net.served.insert(format!("{RELEASE}espeak-ng-data.zip"), zip);
            let err = run(&mut f, &d).0.unwrap_err();
            assert_eq!(err.file, "espeak-ng-data.zip", "{bad}");
            assert_eq!(err.why, format!("the zip has an entry outside espeak-ng-data: {bad:?}"), "{bad}");
            let left = listing(&d);
            assert!(!left.iter().any(|p| p.starts_with("espeak-ng-data")), "{bad}: {left:?}");
            assert!(!d.join("escaped").exists() && !d.parent().unwrap().join("escaped").exists(), "{bad}");
            let _ = fs::remove_dir_all(&d);
        }
        assert_eq!(inside("espeak-ng-data/./a//b", "espeak-ng-data").unwrap(), ["a", "b"]);
        assert_eq!(inside("espeak-ng-data/", "espeak-ng-data").unwrap(), Vec::<String>::new());
    }

    /// Newer data takes the old's place whole: nothing of the old is left,
    /// nor anything beside it.
    #[test]
    fn newer_espeak_data_takes_the_olds_place() {
        let d = scratch("newer");
        let mut f = fakes();
        run(&mut f, &d).0.unwrap();
        fs::write(d.join("espeak-ng-data/.from-zip"), "an older zip").unwrap();
        fs::write(d.join("espeak-ng-data/only-in-the-old"), b"old").unwrap();
        let (r, _) = run(&mut f, &d);
        assert_eq!(r.unwrap(), ["espeak-ng-data.zip"]);
        assert!(!d.join("espeak-ng-data/only-in-the-old").exists());
        assert_eq!(fs::read_to_string(d.join("espeak-ng-data/.from-zip")).unwrap(), f.pins.espeak_data.sha256);
        assert!(!d.join("espeak-ng-data.old").exists() && !d.join("espeak-ng-data.new").exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn espeak_data_without_phontab_is_not_kept_and_the_old_stays() {
        let d = scratch("nophontab");
        let mut f = fakes();
        run(&mut f, &d).0.unwrap();
        fs::write(d.join("espeak-ng-data/.from-zip"), "an older zip").unwrap();
        let zip = zipped(&[("espeak-ng-data/voices/gb", b"gb")], true);
        f.pins.espeak_data.size = zip.len() as u64;
        f.pins.espeak_data.sha256 = sha(&zip);
        f.net.served.insert(format!("{RELEASE}espeak-ng-data.zip"), zip);
        let err = run(&mut f, &d).0.unwrap_err();
        assert_eq!(err.to_string(), "espeak-ng-data.zip: it has no espeak-ng-data/phontab");
        assert_eq!(fs::read(d.join("espeak-ng-data/phontab")).unwrap(), b"phon", "the old data stays");
        assert!(!d.join("espeak-ng-data.new").exists() && !d.join("espeak-ng-data.zip").exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn the_runtime_must_be_the_one_pinned() {
        let d = scratch("runtime");
        let mut f = fakes();
        f.pins.runtime.name_sha256 = "0".repeat(64);
        let err = run(&mut f, &d).0.unwrap_err();
        assert_eq!(err.to_string(), "onnxruntime.dll: the one in the wheel isn't the one pinned");
        assert!(!d.join("onnxruntime.dll").exists() && !d.join("onnxruntime.dll.part").exists());
        assert!(!d.join(WHEEL_FILE).exists(), "the wheel is deleted either way");
        // A wheel without the DLL.
        let mut f = fakes();
        let wheel = zipped(&[("onnxruntime/__init__.py", b"x")], false);
        f.pins.runtime.size = wheel.len() as u64;
        f.pins.runtime.sha256 = sha(&wheel);
        f.net.served.insert(WHEEL_URL.to_owned(), wheel);
        let err = run(&mut f, &d).0.unwrap_err();
        assert_eq!(err.to_string(), format!("onnxruntime.dll: the wheel has no {MEMBER}"));
        let _ = fs::remove_dir_all(&d);
    }

    /// A deflated entry read back to its pinned hash, and a stored one.
    #[test]
    fn a_zips_entries_read_back_whole() {
        let big: Vec<u8> = (0..200_000u32).flat_map(|i| (i % 251).to_le_bytes()).collect();
        for deflate in [true, false] {
            let zip = zipped(&[("d/", b""), ("d/big", &big), ("d/small", b"s")], deflate);
            let es = entries(&zip).unwrap();
            assert_eq!(es.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), ["d/", "d/big", "d/small"]);
            assert_eq!(es[1].method, if deflate { 8 } else { 0 });
            assert_eq!(sha(&read_entry(&zip, &es[1]).unwrap()), sha(&big));
            assert_eq!(read_entry(&zip, &es[2]).unwrap(), b"s");
        }
        assert!(zipped(&[("d/big", &big)], true).len() < big.len() / 2, "it really deflates");
    }

    #[test]
    fn a_broken_zip_is_refused() {
        let zip = zipped(&[("d/a", b"aaaa")], false);
        assert_eq!(entries(b"PK").unwrap_err(), "it isn't a zip");
        assert_eq!(entries(&zip[..zip.len() - 2]).unwrap_err(), "it isn't a zip");
        let mut cut = zip.clone();
        cut.drain(10..20);
        assert!(entries(&cut).is_err());
        // An entry claiming more than there is, encrypted, or packed oddly.
        let es = entries(&zip).unwrap();
        let mut e = es[0].clone();
        e.compressed = 1000;
        assert_eq!(read_entry(&zip, &e).unwrap_err(), "the zip is cut short");
        let mut e = es[0].clone();
        e.flags = 1;
        assert_eq!(read_entry(&zip, &e).unwrap_err(), "d/a is encrypted");
        let mut e = es[0].clone();
        e.method = 12;
        assert_eq!(read_entry(&zip, &e).unwrap_err(), "d/a is packed in a way that isn't read (12)");
        let mut e = es[0].clone();
        e.size = 3;
        assert_eq!(read_entry(&zip, &e).unwrap_err(), "d/a isn't the size the zip says");
        let mut e = es[0].clone();
        e.local = 5;
        assert_eq!(read_entry(&zip, &e).unwrap_err(), "d/a isn't where the zip says");
        // A zip64's markers.
        let mut z64 = zip.clone();
        let end = z64.len() - 22;
        z64[end + 10..end + 12].copy_from_slice(&[0xFF, 0xFF]);
        assert_eq!(entries(&z64).unwrap_err(), "it is a zip64, which isn't read");
        let mut far = zip.clone();
        far[end + 16..end + 20].copy_from_slice(&1000u32.to_le_bytes());
        assert_eq!(entries(&far).unwrap_err(), "its directory is outside it");
    }

    /// The pins file both the script and the shell read: the owner's files,
    /// from the owner's release and PyPI, about 122 MB in all.
    #[test]
    fn the_pins_are_the_owners_files() {
        let p = pins().unwrap();
        assert_eq!(p.release, "https://github.com/NickSanft/DivoraVoiceMod/releases/download/voice-assets-v2/");
        let names: Vec<&str> = p.files.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["kokoro-v1.0.int8.onnx", "voices-divora.bin", "kokoro-config.json", "espeak-ng.exe", "libespeak-ng.dll"]);
        assert!(p.runtime.wheel.starts_with("https://files.pythonhosted.org/"));
        assert!(p.runtime.wheel.ends_with("/onnxruntime-1.26.0-cp312-cp312-win_amd64.whl"));
        assert_eq!(p.size(), 121_758_895);
        let hexes = p
            .files
            .iter()
            .map(|f| f.sha256.as_str())
            .chain([p.espeak_data.sha256.as_str(), p.runtime.sha256.as_str(), p.runtime.name_sha256.as_str()]);
        for h in hexes {
            assert!(h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "{h}");
        }
    }

    /// Every file the shell needs is one the pins fetch or unpack, by the
    /// same name (kokoro_tts's own list).
    #[test]
    fn the_pins_fetch_every_file_the_shell_needs() {
        let p = pins().unwrap();
        let fresh = scratch("needs");
        for name in kokoro_tts::Assets::in_dir(&fresh).missing() {
            let fetched = p.files.iter().any(|f| f.name == name)
                || name == p.runtime.name
                || name == format!("{}/{}", p.espeak_data.dir, p.espeak_data.needs);
            assert!(fetched, "{name} isn't fetched");
        }
        let _ = fs::remove_dir_all(&fresh);
    }

    /// What a fetch would fetch for what is missing: a file's own size, the
    /// zip for espeak-ng's data, the wheel for the runtime.
    #[test]
    fn the_size_is_what_is_missing() {
        let p = pins().unwrap();
        let fresh = scratch("size");
        assert_eq!(p.size_for(&kokoro_tts::Assets::in_dir(&fresh).missing()), p.size());
        assert_eq!(p.size_for(&["onnxruntime.dll"]), p.runtime.size);
        assert_eq!(p.size_for(&["espeak-ng-data/phontab"]), p.espeak_data.size);
        assert_eq!(p.size_for(&["kokoro-config.json", "espeak-ng.exe"]), 2_351 + 27_136);
        assert_eq!(p.size_for(&[]), 0);
        let _ = fs::remove_dir_all(&fresh);
    }

    /// A rename waits out a file held open for a moment, as Defender holds
    /// one it is scanning; anything else fails at once.
    #[test]
    fn a_rename_waits_while_a_file_is_in_use() {
        use std::os::windows::fs::OpenOptionsExt;
        let d = scratch("rename");
        let (from, to) = (d.join("a.part"), d.join("a"));
        fs::write(&from, b"x").unwrap();
        // Shared for reading only: no rename until it is let go of.
        let held = fs::OpenOptions::new().read(true).share_mode(1).open(&from).unwrap();
        assert!(fs::rename(&from, &to).is_err_and(|e| in_use(&e)), "held, a plain rename fails");
        let letting_go = std::thread::spawn(move || {
            std::thread::sleep(RENAME_WAIT * 3);
            drop(held);
        });
        rename(&from, &to).unwrap();
        letting_go.join().unwrap();
        assert_eq!(fs::read(&to).unwrap(), b"x");
        let started = std::time::Instant::now();
        let gone = rename(&d.join("nothing"), &d.join("still nothing")).unwrap_err();
        assert_eq!(gone.kind(), std::io::ErrorKind::NotFound);
        assert!(started.elapsed() < RENAME_WAIT, "not tried again");
        let _ = fs::remove_dir_all(&d);
    }

    /// What can't be put in place leaves what was there, where it was.
    #[test]
    fn a_swap_that_fails_puts_the_old_back() {
        let d = scratch("swap");
        let (current, old) = (d.join("data"), d.join("data.old"));
        fs::create_dir_all(&current).unwrap();
        fs::write(current.join("a"), b"old").unwrap();
        assert!(swap_in(&d.join("data.new"), &current, &old).unwrap_err().starts_with("couldn't put it in place: "));
        assert_eq!(listing(&d), ["data", "data/a"]);
        let _ = fs::remove_dir_all(&d);
    }

    /// Every rename the fetch makes waits out a file in use: none calls
    /// `fs::rename` but the helper itself.
    #[test]
    fn every_rename_is_one_that_waits() {
        let src = include_str!("voice_fetch.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]\npub(crate) mod tests").unwrap()];
        assert_eq!(code.matches(concat!("fs::", "rename(")).count(), 1, "the helper's own, alone");
        assert!(code.matches("rename(").count() >= 7, "the helper, the .parts, and the swap's three");
    }

    #[test]
    fn winhttps_failures_are_said_in_words() {
        assert_eq!(winhttp_words(12007), Some("the server's name couldn't be found (is this PC online?)"));
        assert_eq!(winhttp_words(12029), Some("couldn't connect to the server (is this PC online?)"));
        assert_eq!(winhttp_words(12002), Some("it timed out"));
        assert_eq!(winhttp_words(12175), Some("the secure connection failed"));
        assert_eq!(winhttp_words(5), None);
    }

    #[test]
    fn pins_naming_anything_but_a_plain_file_are_refused() {
        for bad in ["../x", "a/b", "a\\b", "C:x", "", ".", ".."] {
            let mut p = fakes().pins;
            p.files[0].name = bad.to_owned();
            assert!(checked(p).is_err(), "{bad:?}");
            let mut p = fakes().pins;
            p.espeak_data.dir = bad.to_owned();
            assert!(checked(p).is_err(), "dir {bad:?}");
        }
        let mut p = fakes().pins;
        p.release = "http://example.test/".to_owned();
        assert!(checked(p).is_err());
        let mut p = fakes().pins;
        p.runtime.wheel = "http://example.test/w.whl".to_owned();
        assert!(checked(p).is_err());
        assert!(checked(fakes().pins).is_ok());
    }

    fn wait_for(fetches: &Fetches, d: &Path) -> Status {
        for _ in 0..500 {
            let s = fetches.status(d);
            if s.fetching.is_none() {
                return s;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the fetch never ended");
    }

    /// A fetch that ends while its status is being read: either it is still
    /// under way, or his files are there.
    #[test]
    fn a_fetch_just_ended_has_its_files() {
        let d = scratch("ended");
        fs::create_dir_all(&d).unwrap();
        let fetches = Fetches::default();
        let mut s = fetches.state();
        s.fetching = Some(Progress::default());
        let (asked, folder) = (fetches.clone(), d.clone());
        let asking = std::thread::spawn(move || asked.status(&folder));
        std::thread::sleep(std::time::Duration::from_millis(200));
        for name in kokoro_tts::Assets::in_dir(&d).missing() {
            let file = d.join(name);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, b"x").unwrap();
        }
        s.fetching = None;
        drop(s);
        let status = asking.join().unwrap();
        assert!(status.fetching.is_some() || status.installed, "{status:?}");
        let _ = fs::remove_dir_all(&d);
    }

    /// The fetch the button starts: one at a time, its progress told, its
    /// failure kept to be shown, and whether he can now speak told once.
    #[test]
    fn a_fetch_runs_on_its_own_thread_one_at_a_time() {
        let d = scratch("start");
        let fetches = Fetches::default();
        let (gate_tx, gate_rx) = std::sync::mpsc::channel::<()>();
        let told = Arc::new(Mutex::new(Vec::<Status>::new()));
        let ends = Arc::new(Mutex::new(Vec::<bool>::new()));
        // A network that waits for the gate, then fails: the real pins
        // aren't served.
        let net: MakeTransport = Box::new(move || {
            gate_rx.recv().unwrap();
            Err("no network here".to_owned())
        });
        let (t, e) = (told.clone(), ends.clone());
        let first = fetches
            .start(&d, fakes().pins, net, move |s| t.lock().unwrap().push(s.clone()), move |speaks| e.lock().unwrap().push(speaks))
            .unwrap();
        assert_eq!(first.fetching, Some(Progress::default()));
        assert!(!first.installed && first.failed.is_none());
        assert_eq!(first.size, pins().unwrap().size(), "nothing there: all of it");
        let again = fetches.start(&d, fakes().pins, Box::new(|| unreachable!()), |_| {}, |_| {});
        assert_eq!(again.unwrap_err(), "his voice is already being fetched");
        gate_tx.send(()).unwrap();
        let end = wait_for(&fetches, &d);
        assert_eq!(end.failed.as_deref(), Some("the network: no network here"));
        for _ in 0..500 {
            if !ends.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(*ends.lock().unwrap(), [false]);
        assert_eq!(told.lock().unwrap().last().unwrap(), &end, "the end is told");
        // A second fetch may start now, and clears the failure as it does.
        let nothing: MakeTransport = Box::new(|| Ok(Box::new(Fake::default()) as Box<dyn Transport>));
        let s = fetches.start(&d, fakes().pins, nothing, |_| {}, |_| {}).unwrap();
        assert!(s.failed.is_none());
        wait_for(&fetches, &d);
        let _ = fs::remove_dir_all(&d);
    }

    struct Panics;

    impl Transport for Panics {
        fn get(&mut self, _: &str, _: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
            panic!("a fault in the fetch");
        }
    }

    /// A network that gives one piece of each file, then waits to be let go
    /// on (by `go`) before it gives the rest, saying when it waits.
    struct Gated {
        waiting: std::sync::mpsc::Sender<()>,
        go: std::sync::mpsc::Receiver<()>,
    }

    impl Transport for Gated {
        fn get(&mut self, _: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
            body(b"first")?;
            self.waiting.send(()).unwrap();
            self.go.recv().unwrap();
            body(b"the rest")?;
            Ok(Hop::Body)
        }
    }

    /// A fetch that is stopped ends at the next piece, with no failure, and
    /// the next goes on as if none had been: a stop asked for when nothing
    /// was being fetched stops nothing later.
    #[test]
    fn a_fetch_can_be_stopped() {
        let fetches = Fetches::default();
        let pieces = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let ended = |f: &Fetches| {
            for _ in 0..500 {
                if f.standing().0.is_none() {
                    return f.standing();
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            panic!("the fetch never ended");
        };
        let run = |stop_it: bool| {
            pieces.lock().unwrap().clear();
            let (waiting, at_gate) = std::sync::mpsc::channel();
            let (go, gate) = std::sync::mpsc::channel();
            let net: MakeTransport = Box::new(move || Ok(Box::new(Gated { waiting, go: gate }) as Box<dyn Transport>));
            let p = pieces.clone();
            let job = move |net: &mut dyn Transport, _: &mut dyn FnMut(&Progress)| {
                net.get("https://example.test/a", &mut |piece| {
                    p.lock().unwrap().push(piece.to_vec());
                    Ok(())
                })
                .map_err(failed("a"))?;
                Ok(vec!["a".to_owned()])
            };
            fetches.run("it", net, job, || {}, |_| {}).unwrap();
            at_gate.recv().unwrap();
            if stop_it {
                assert!(fetches.stop(), "one was under way");
            }
            go.send(()).unwrap();
            ended(&fetches)
        };
        assert_eq!(run(true), (None, None), "stopped, it didn't fail");
        assert_eq!(*pieces.lock().unwrap(), [b"first".to_vec()], "nothing after the stop");
        assert!(!fetches.stop(), "none under way");
        assert_eq!(run(false), (None, None));
        assert_eq!(*pieces.lock().unwrap(), [b"first".to_vec(), b"the rest".to_vec()], "the stops before it stop nothing");
        // A request asked for once it is stopping never starts.
        let mut asked = Fake::default();
        let stopping = AtomicBool::new(true);
        let mut net = Stoppable { net: &mut asked, stopping: &stopping };
        assert_eq!(net.get("https://example.test/b", &mut |_| Ok(())), Err(STOPPED.to_owned()));
        assert!(asked.asked.is_empty());
        // A failure of its own while it was stopping is the stop's.
        let net: MakeTransport = Box::new(|| Ok(Box::new(Fake::default()) as Box<dyn Transport>));
        let f = fetches.clone();
        let job = move |net: &mut dyn Transport, _: &mut dyn FnMut(&Progress)| {
            let _ = f.stop();
            net.get("https://example.test/c", &mut |_| Ok(())).map_err(failed("c"))?;
            Ok(Vec::new())
        };
        fetches.run("it", net, job, || {}, |_| {}).unwrap();
        assert_eq!(ended(&fetches), (None, None));
    }

    /// A change made while nothing is being fetched holds back any fetch
    /// until it is done, and is refused while one is under way.
    #[test]
    fn a_change_waits_for_no_fetch() {
        let fetches = Fetches::default();
        let made = fetches.idle("it", || {
            let begun = fetches.run("it", Box::new(|| -> Result<Box<dyn Transport>, String> { unreachable!("no fetch begins") }), |_, _| Ok(Vec::new()), || {}, |_| {});
            assert_eq!(begun.unwrap_err(), "it is being changed: try again once it is");
            assert_eq!(fetches.idle("it", || ()), Err("it is being changed already".to_owned()));
            assert_eq!(fetches.standing(), (None, None), "how it stands can be read meanwhile");
            7
        });
        assert_eq!(made, Ok(7));
        // One that panics is done with all the same.
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fetches.idle("it", || panic!("a fault"))));
        assert!(panicked.is_err());
        assert_eq!(fetches.idle("it", || "again"), Ok("again"));
        let (gate, wait) = std::sync::mpsc::channel::<()>();
        let blocked: MakeTransport = Box::new(move || Err(wait.recv().map_or_else(|e| e.to_string(), |()| "no network".into())));
        fetches.run("it", blocked, |_, _| Ok(Vec::new()), || {}, |_| {}).unwrap();
        let refused = fetches.idle("his things", || unreachable!("not while it is fetched"));
        assert_eq!(refused, Err("his things is being fetched: stop that first".to_owned()));
        gate.send(()).unwrap();
        for _ in 0..500 {
            if fetches.standing().0.is_none() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(fetches.standing().1.as_deref(), Some("the network: no network"), "a failure is still one");
        assert_eq!(fetches.idle("it", || "now"), Ok("now"));
    }

    /// A panic on the fetch's thread ends the fetch as a failure, so the
    /// button comes back.
    #[test]
    fn a_panic_ends_the_fetch() {
        let d = scratch("panic");
        let fetches = Fetches::default();
        let net: MakeTransport = Box::new(|| Ok(Box::new(Panics) as Box<dyn Transport>));
        fetches.start(&d, fakes().pins, net, |_| {}, |_| {}).unwrap();
        let end = wait_for(&fetches, &d);
        assert_eq!(end.failed.as_deref(), Some("the fetch: it stopped unexpectedly"));
        let _ = fs::remove_dir_all(&d);
    }

    /// He can speak where he couldn't: told once the fetch ends well, so
    /// the link offers to voice his answers; a fetch into a folder he
    /// already speaks from, or one that fails, never says so.
    #[test]
    fn a_fetch_that_installs_him_says_so() {
        let d = scratch("speaks");
        let fetches = Fetches::default();
        let ends = Arc::new(Mutex::new(Vec::<bool>::new()));
        let told = Arc::new(Mutex::new(Vec::<Status>::new()));
        let start = |f: Fakes| {
            let n = ends.lock().unwrap().len() + 1;
            let (e, t) = (ends.clone(), told.clone());
            let net: MakeTransport = Box::new(move || Ok(Box::new(f.net) as Box<dyn Transport>));
            fetches
                .start(&d, f.pins, net, move |s| t.lock().unwrap().push(s.clone()), move |s| e.lock().unwrap().push(s))
                .unwrap();
            let end = wait_for(&fetches, &d);
            // `done` comes just after the end is told.
            for _ in 0..500 {
                if ends.lock().unwrap().len() == n {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            end
        };
        let end = start(fakes());
        assert!(end.installed && end.failed.is_none(), "{end:?}");
        assert_eq!(*ends.lock().unwrap(), [true]);
        {
            let told = told.lock().unwrap();
            assert_eq!(told.last().unwrap(), &end, "the end is told");
            let files: Vec<&str> = told.iter().filter_map(|s| s.fetching.as_ref()).map(|p| p.file.as_str()).collect();
            // Told on each new file (each is under a MB here), never on each
            // block: a look first, the release's five, the zip and the wheel.
            assert_eq!(files.len(), 8, "{files:?}");
            assert_eq!(files[0], "", "a look at what is there first");
            for name in ["kokoro-v1.0.int8.onnx", "espeak-ng-data.zip", "onnxruntime.dll"] {
                assert!(files.contains(&name), "{name}: {files:?}");
            }
        }
        // Already there: nothing fetched, and nothing new to say.
        let end = start(fakes());
        assert!(end.installed && end.failed.is_none());
        assert_eq!(*ends.lock().unwrap(), [true, false]);
        // Gone, and a fetch that fails: not said either, and the failure kept.
        fs::remove_file(d.join("onnxruntime.dll")).unwrap();
        let mut f = fakes();
        f.net.served.remove(WHEEL_URL);
        let end = start(f);
        assert!(!end.installed);
        assert_eq!(end.failed.as_deref(), Some("onnxruntime.dll: the server answered 404"));
        assert_eq!(end.missing, ["onnxruntime.dll"]);
        assert_eq!(end.size, pins().unwrap().runtime.size, "what fetching that would take: the wheel");
        assert_eq!(*ends.lock().unwrap(), [true, false, false]);
        let _ = fs::remove_dir_all(&d);
    }
}
