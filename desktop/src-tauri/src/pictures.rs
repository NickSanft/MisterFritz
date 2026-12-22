//! The pictures he conjures, kept (plan 22, R33). His page hands over a
//! turn's `done.images`, the data: URLs the brain sent, and they are saved
//! to a *Mister Fritz* folder under the owner's Pictures. His menu's *Open
//! his last picture* opens the newest picture there, so it still works
//! after a restart.
//!
//! Only what the brain sends is taken: a PNG, JPEG, GIF or WebP data: URL,
//! no larger than the brain sends (8 MiB), whose bytes are what it says
//! they are. Each is a new file, never one written over. Its name is the
//! time his page heard it, which the page gives, since the shell keeps no
//! local clock; the form is checked here.

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};

use serde::Serialize;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::UI::Shell::{FOLDERID_Pictures, SHGetKnownFolderPath, KF_FLAG_DEFAULT};

/// The folder under Pictures.
pub const FOLDER: &str = "Mister Fritz";
/// The most one picture may be, as the brain sends at most
/// (`companion_api.IMAGE_MAX_BYTES`).
pub const MAX_BYTES: usize = 8 * 1024 * 1024;
/// The most pictures one turn's handing over keeps.
pub const MOST: usize = 8;
/// The kinds he makes, and each one's file extension.
const KINDS: [(&str, &str); 4] = [("image/png", "png"), ("image/jpeg", "jpg"), ("image/gif", "gif"), ("image/webp", "webp")];
/// The most names tried for one picture, " (2)" and on, before giving up.
const NAMES: u32 = 99;

/// What was kept of a turn's pictures, for his note.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct Kept {
    pub kept: usize,
    pub failed: usize,
}

/// A picture's file extension and bytes, from a data: URL the brain sent;
/// why not, if it isn't one.
pub(crate) fn picture(url: &str) -> Result<(&'static str, Vec<u8>), &'static str> {
    let rest = url.strip_prefix("data:").ok_or("not a data: URL")?;
    let (kind, data) = rest.split_once(";base64,").ok_or("not base64")?;
    let ext = KINDS.iter().find(|(k, _)| *k == kind).map(|(_, e)| *e).ok_or("not a kind of picture he makes")?;
    if data.len() > MAX_BYTES.div_ceil(3) * 4 {
        return Err("larger than 8 MiB");
    }
    let bytes = base64(data)?;
    if bytes.len() > MAX_BYTES {
        return Err("larger than 8 MiB");
    }
    if !is(ext, &bytes) {
        return Err("its bytes aren't the kind it says");
    }
    Ok((ext, bytes))
}

/// Standard base64 with its padding, as the brain writes it
/// (`base64.b64encode`); anything else is refused.
pub(crate) fn base64(s: &str) -> Result<Vec<u8>, &'static str> {
    fn six(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some(u32::from(c - b'A')),
            b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let b = s.as_bytes();
    if !b.len().is_multiple_of(4) {
        return Err("base64 of the wrong length");
    }
    let mut out = Vec::with_capacity(b.len() / 4 * 3);
    let quads = b.len() / 4;
    for (i, quad) in b.as_chunks::<4>().0.iter().enumerate() {
        // Padding only at the very end, and at most two.
        let pad = if i + 1 == quads { quad.iter().rev().take_while(|&&c| c == b'=').count() } else { 0 };
        if pad > 2 {
            return Err("not base64");
        }
        let mut n = 0u32;
        for (j, &c) in quad.iter().enumerate() {
            let v = if j >= 4 - pad { 0 } else { six(c).ok_or("not base64")? };
            n = (n << 6) | v;
        }
        out.extend_from_slice(&n.to_be_bytes()[1..4 - pad]);
    }
    Ok(out)
}

/// Whether `b` starts as a file of `ext` does.
fn is(ext: &str, b: &[u8]) -> bool {
    match ext {
        "png" => b.starts_with(b"\x89PNG\r\n\x1a\n"),
        "jpg" => b.starts_with(&[0xFF, 0xD8, 0xFF]),
        "gif" => b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a"),
        "webp" => b.len() >= 12 && b.starts_with(b"RIFF") && &b[8..12] == b"WEBP",
        _ => false,
    }
}

/// Whether `s` is a stamp as his page writes it: "2026-12-22 15.04.05".
pub(crate) fn stamp_ok(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 19
        && b.iter().enumerate().all(|(i, &c)| match i {
            4 | 7 => c == b'-',
            10 => c == b' ',
            13 | 16 => c == b'.',
            _ => c.is_ascii_digit(),
        })
}

/// The `n`th name tried for a picture of `stamp`: "Fritz 2026-12-22
/// 15.04.05.png", then " (2)" and on.
pub(crate) fn file_name(stamp: &str, n: u32, ext: &str) -> String {
    if n <= 1 {
        format!("Fritz {stamp}.{ext}")
    } else {
        format!("Fritz {stamp} ({n}).{ext}")
    }
}

/// `bytes` as a new file in `dir`, never over one there: where.
fn write_new(dir: &Path, stamp: &str, ext: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    for n in 1..=NAMES {
        let path = dir.join(file_name(stamp, n, ext));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                return match f.write_all(bytes).and_then(|()| f.sync_all()) {
                    Ok(()) => Ok(path),
                    Err(e) => {
                        drop(f);
                        let _ = fs::remove_file(&path);
                        Err(format!("couldn't write it: {e}"))
                    }
                };
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("couldn't make the file: {e}")),
        }
    }
    Err(format!("{NAMES} pictures of that second already"))
}

/// A turn's pictures kept in `dir`, the first [`MOST`]; each one not kept
/// is logged with why, never with what it holds.
pub(crate) fn save_in(dir: &Path, stamp: &str, urls: &[String]) -> Result<Kept, String> {
    if !stamp_ok(stamp) {
        return Err("his page gave no time to name the pictures by".into());
    }
    fs::create_dir_all(dir).map_err(|e| format!("couldn't make the {FOLDER} folder: {e}"))?;
    let mut kept = Kept { kept: 0, failed: urls.len().saturating_sub(MOST) };
    for (i, url) in urls.iter().take(MOST).enumerate() {
        let done = picture(url).map_err(String::from).and_then(|(ext, bytes)| write_new(dir, stamp, ext, &bytes));
        match done {
            Ok(_) => kept.kept += 1,
            Err(why) => {
                kept.failed += 1;
                tracing::warn!(picture = i + 1, why = %why, "a picture of his wasn't kept");
            }
        }
    }
    if kept.failed > 0 && urls.len() > MOST {
        tracing::warn!(left = urls.len() - MOST, "more pictures than one turn keeps");
    }
    Ok(kept)
}

/// The *Mister Fritz* folder under the owner's Pictures (wherever Windows
/// keeps Pictures, OneDrive's included), made or not.
pub fn folder() -> Result<PathBuf, String> {
    // SAFETY: the string Windows gives is read whole, then freed once.
    unsafe {
        let p = SHGetKnownFolderPath(&FOLDERID_Pictures, KF_FLAG_DEFAULT, None)
            .map_err(|e| format!("couldn't find the Pictures folder: {}", e.message()))?;
        let dir = PathBuf::from(OsString::from_wide(p.as_wide()));
        CoTaskMemFree(Some(p.0 as *const _));
        Ok(dir.join(FOLDER))
    }
}

/// A turn's pictures kept in Pictures › Mister Fritz.
pub fn save(stamp: &str, urls: &[String]) -> Result<Kept, String> {
    save_in(&folder()?, stamp, urls)
}

/// The newest picture in `dir`: a file of a kind he makes, by when it was
/// last written, then by name.
pub(crate) fn last_in(dir: &Path) -> Option<PathBuf> {
    fs::read_dir(dir)
        .ok()?
        .filter_map(Result::ok)
        // The entry's own type and time, from the listing: a link is never
        // followed, and no file is opened.
        .filter_map(|e| {
            let m = e.metadata().ok()?;
            m.is_file().then_some(())?;
            Some((m.modified().ok()?, e.path()))
        })
        .filter(|(_, p)| {
            p.extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| KINDS.iter().any(|(_, e)| x.eq_ignore_ascii_case(e)) || x.eq_ignore_ascii_case("jpeg"))
        })
        .max()
        .map(|(_, p)| p)
}

/// His last picture, if there is one.
pub fn last() -> Option<PathBuf> {
    last_in(&folder().ok()?)
}

/// Open his last picture in the owner's picture viewer.
pub fn open_last() -> Result<(), String> {
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOASYNC, SHELLEXECUTEINFOW};
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    let path = last().ok_or("he has no picture in Pictures › Mister Fritz")?;
    let file = HSTRING::from(path.as_os_str());
    crate::autostart::with_com(move || {
        let mut what = SHELLEXECUTEINFOW {
            cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
            // Done before this thread ends, with no window of its own.
            fMask: SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI,
            lpVerb: w!("open"),
            lpFile: PCWSTR(file.as_ptr()),
            nShow: SW_SHOWNORMAL.0,
            ..Default::default()
        };
        // SAFETY: COM is started on this thread, the struct is whole, and
        // the address outlives the call.
        unsafe { ShellExecuteExW(&mut what) }.map_err(|e| format!("Windows couldn't open his last picture: {}", e.message()))
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::time::{Duration, SystemTime};

    use super::{base64, file_name, is, last_in, picture, save_in, stamp_ok, Kept, MAX_BYTES, MOST};

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nrest";

    /// Standard base64, padded, for the tests.
    fn encode(b: &[u8]) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in b.chunks(3) {
            let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
            for k in 0..4 {
                if k <= c.len() {
                    s.push(A[(n >> (18 - 6 * k) & 63) as usize] as char);
                } else {
                    s.push('=');
                }
            }
        }
        s
    }

    fn url(kind: &str, b: &[u8]) -> String {
        format!("data:{kind};base64,{}", encode(b))
    }

    /// A folder of this test's own, gone after.
    struct Dir(PathBuf);
    impl Dir {
        fn new(name: &str) -> Self {
            let d = std::env::temp_dir().join(format!("fritz-pictures-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&d);
            Self(d)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn base64_is_read_as_the_brain_writes_it_and_nothing_else() {
        for b in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar", &[0, 255, 128, 7, 63]] {
            assert_eq!(base64(&encode(b)).unwrap(), b, "{b:?}");
        }
        assert_eq!(base64("TWFu").unwrap(), b"Man");
        assert_eq!(base64("TWE=").unwrap(), b"Ma");
        assert_eq!(base64("TQ==").unwrap(), b"M");
        for bad in ["TWF", "TQ=", "T===", "====", "TW=u", "TQ==TWFu", "TWF\n", "TW-_", "TWFu "] {
            assert!(base64(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_picture_is_one_of_his_kinds_and_its_bytes_say_so() {
        assert_eq!(picture(&url("image/png", PNG)).unwrap(), ("png", PNG.to_vec()));
        let jpg = [0xFF, 0xD8, 0xFF, 0xE0, 1];
        assert_eq!(picture(&url("image/jpeg", &jpg)).unwrap().0, "jpg");
        assert_eq!(picture(&url("image/gif", b"GIF89a..")).unwrap().0, "gif");
        assert_eq!(picture(&url("image/gif", b"GIF87a..")).unwrap().0, "gif");
        assert_eq!(picture(&url("image/webp", b"RIFF\0\0\0\0WEBPVP8 ")).unwrap().0, "webp");
        assert_eq!(picture(&url("image/png", &jpg)), Err("its bytes aren't the kind it says"));
        assert_eq!(picture(&url("image/webp", b"RIFF\0\0\0\0WAVE")), Err("its bytes aren't the kind it says"));
        assert_eq!(picture(&url("image/svg+xml", b"<svg/>")), Err("not a kind of picture he makes"));
        assert_eq!(picture(&url("text/html", b"<b>")), Err("not a kind of picture he makes"));
        assert_eq!(picture("https://example.com/a.png"), Err("not a data: URL"));
        assert_eq!(picture("data:image/png,rawbytes"), Err("not base64"));
        assert!(!is("bmp", b"BM"));
    }

    #[test]
    fn a_picture_is_no_larger_than_the_brain_sends() {
        let mut big = PNG.to_vec();
        big.resize(MAX_BYTES, 0);
        assert_eq!(picture(&url("image/png", &big)).unwrap().1.len(), MAX_BYTES);
        big.push(0);
        assert_eq!(picture(&url("image/png", &big)), Err("larger than 8 MiB"));
        // Past the most its base64 can be, refused before it is read: what
        // it holds is never looked at.
        let long = format!("data:image/png;base64,{}", "!".repeat(MAX_BYTES.div_ceil(3) * 4 + 4));
        assert_eq!(picture(&long), Err("larger than 8 MiB"));
        let most = format!("data:image/png;base64,{}", "!".repeat(MAX_BYTES.div_ceil(3) * 4));
        assert_eq!(picture(&most), Err("not base64"), "the most is read");
    }

    #[test]
    fn a_stamp_is_only_the_page_s_form() {
        assert!(stamp_ok("2026-12-22 15.04.05"));
        for bad in ["2026-12-22 15:04:05", "2026-12-22T15.04.05", "..\\..\\x 15.04.05", "2026-12-22 15.04.0", "2026-12-22 15.04.055", "2026-1a-22 15.04.05", ""] {
            assert!(!stamp_ok(bad), "{bad:?}");
        }
        assert_eq!(file_name("2026-12-22 15.04.05", 1, "png"), "Fritz 2026-12-22 15.04.05.png");
        assert_eq!(file_name("2026-12-22 15.04.05", 2, "jpg"), "Fritz 2026-12-22 15.04.05 (2).jpg");
    }

    #[test]
    fn pictures_are_kept_each_as_a_new_file_and_the_bad_ones_counted() {
        let d = Dir::new("save");
        let stamp = "2026-12-22 15.04.05";
        let urls = vec![url("image/png", PNG), "data:text/plain;base64,aGk=".to_string(), url("image/png", b"\x89PNG\r\n\x1a\nmore")];
        assert_eq!(save_in(&d.0, stamp, &urls).unwrap(), Kept { kept: 2, failed: 1 });
        assert_eq!(fs::read(d.0.join("Fritz 2026-12-22 15.04.05.png")).unwrap(), PNG);
        assert_eq!(fs::read(d.0.join("Fritz 2026-12-22 15.04.05 (2).png")).unwrap(), b"\x89PNG\r\n\x1a\nmore");
        // Again in the same second: never over the ones there.
        assert_eq!(save_in(&d.0, stamp, &urls[..1]).unwrap(), Kept { kept: 1, failed: 0 });
        assert_eq!(fs::read(d.0.join("Fritz 2026-12-22 15.04.05 (3).png")).unwrap(), PNG);
        assert_eq!(fs::read(d.0.join("Fritz 2026-12-22 15.04.05.png")).unwrap(), PNG);
        // No more than one turn keeps; the rest are counted as not kept.
        let many = vec![url("image/png", PNG); MOST + 2];
        assert_eq!(save_in(&d.0, "2026-12-22 15.04.06", &many).unwrap(), Kept { kept: MOST, failed: 2 });
        // A stamp not of the page's form keeps nothing.
        assert!(save_in(&d.0, "..\\up 15.04.05", &urls).is_err());
        assert!(!d.0.parent().unwrap().join("up 15.04.05.png").exists());
    }

    /// His page sends no more than are kept (pictures.ts).
    #[test]
    fn his_page_sends_no_more_than_are_kept() {
        let page = include_str!("../../src/avatar/pictures.ts");
        assert!(page.contains(&format!("export const MOST_KEPT = {MOST};")), "MOST_KEPT is {MOST}");
    }

    #[test]
    fn his_last_picture_is_the_newest_of_his_kinds() {
        let d = Dir::new("last");
        assert_eq!(last_in(&d.0), None, "no folder");
        fs::create_dir_all(&d.0).unwrap();
        assert_eq!(last_in(&d.0), None, "an empty folder");
        let at = |name: &str, s: u64| {
            let p = d.0.join(name);
            fs::write(&p, b"x").unwrap();
            let f = fs::File::options().write(true).open(&p).unwrap();
            // Years ago, so the folder made below, now, is newer than any.
            f.set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(1_500_000_000 + s)).unwrap();
            p
        };
        at("Fritz a.png", 10);
        let newest = at("Fritz b.JPEG", 30);
        at("Fritz c.webp", 20);
        at("notes.txt", 99);
        at("run.exe", 98);
        fs::create_dir(d.0.join("newer.png")).unwrap();
        assert_eq!(last_in(&d.0), Some(newest));
        let gif = at("Fritz d.gif", 40);
        assert_eq!(last_in(&d.0), Some(gif));
    }
}
