//! Starting with Windows (plan 17, PR 18): a shortcut in the owner's Startup
//! folder, `Mister Fritz.lnk`, pointing at this exe, as Lorraine does it
//! (plan 14: the `HKCU\…\Run` key failed there without a word). When the
//! owner signs in, he starts as any other start: as he was left, shown or
//! hidden.
//!
//! The shortcut is the switch. Settings › Fritz › *Start with Windows* makes
//! or deletes it (`set`); deleting it in Explorer turns it off too. Task
//! Manager's *Startup apps* turns it off without deleting it, by an entry of
//! its own (read here, never written): Settings then says so, and leaves it
//! to Task Manager.
//!
//! Installing a new version uninstalls the old one first (the installer's
//! default), and the uninstaller's hook deletes the shortcut
//! (`windows/hooks.nsh`); nothing can tell that from an uninstall. So the
//! settings remember the owner's choice and the version that last started
//! (`settings::Autostart`): at start (`at_start`), a shortcut gone while it
//! was chosen is made again once, after a new version, and otherwise taken
//! as the owner's word that it is off. A shortcut whose exe is gone (an
//! install moved) is pointed at this one; one pointing at another exe that
//! still exists is left alone, so a build run from another folder never
//! takes it over.
//!
//! A start's look and a change from Settings take turns (`ONE`), so neither
//! can undo the other, and Settings never reads the shortcut half mended.

use std::ffi::OsString;
use std::os::windows::ffi::OsStringExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::Serialize;
use windows::core::{Interface, HSTRING};
use windows::Win32::Foundation::ERROR_SUCCESS;
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, IPersistFile, CLSCTX_INPROC_SERVER,
    COINIT_APARTMENTTHREADED, STGM_READ,
};
use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_BINARY};
use windows::Win32::UI::Shell::{FOLDERID_Startup, IShellLinkW, SHGetKnownFolderPath, ShellLink, KF_FLAG_CREATE};

use crate::settings::{self, Autostart};

/// The shortcut's name in the Startup folder. The uninstaller's hook
/// (`windows/hooks.nsh`) deletes the same name.
pub const SHORTCUT: &str = "Mister Fritz.lnk";

/// Where Task Manager's *Startup apps* keeps its switch for a Startup-folder
/// shortcut: a value named after the shortcut (undocumented by Microsoft).
const APPROVED_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder";

/// Held across each of `status`, `set` and `at_start`.
static ONE: Mutex<()> = Mutex::new(());

fn one() -> MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether he starts with Windows (the fixture's `autostartStates` holds
/// both sides to the names).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum State {
    On,
    Off,
    /// The shortcut is there, but Task Manager's *Startup apps* has it off.
    OffInTaskManager,
}

/// What Settings shows: on or off, and the exe the shortcut starts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    pub state: State,
    pub target: Option<String>,
}

/// What a start does about the shortcut, from what it finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mend {
    /// There, naming an exe that exists: left alone.
    Keep,
    /// There, but its exe is gone, or it can't be read: pointed at this one.
    Repoint,
    /// Gone though chosen, and a new version starting: an upgrade's
    /// uninstall took it, so it is made again.
    Remake,
    /// Gone though chosen, the same version starting: the owner took it
    /// away, so it is no longer chosen.
    Forget,
    /// Gone, and not chosen.
    Nothing,
}

/// What a start does, from the shortcut found (`None`: none; `Some(true)`:
/// one whose exe exists; `Some(false)`: one whose exe doesn't, or that
/// can't be read), whether it was chosen, and whether this version is new.
pub fn decide(found: Option<bool>, wanted: bool, new_version: bool) -> Mend {
    match found {
        Some(true) => Mend::Keep,
        Some(false) => Mend::Repoint,
        None if wanted && new_version => Mend::Remake,
        None if wanted => Mend::Forget,
        None => Mend::Nothing,
    }
}

/// The settings once a start did `what` (`worked`: whether making or
/// re-pointing the shortcut worked). A shortcut there means it is chosen;
/// one the owner took away means it no longer is. This version is kept as
/// the last to start, unless making the shortcut again failed: then the
/// next start tries again.
pub fn remember(a: &mut Autostart, what: Mend, worked: bool, version: &str) {
    match what {
        Mend::Keep | Mend::Repoint => a.wanted = true,
        Mend::Forget => a.wanted = false,
        Mend::Remake | Mend::Nothing => {}
    }
    if what != Mend::Remake || worked {
        a.last_version = version.to_owned();
    }
}

/// Whether Task Manager leaves the shortcut on, from its value: none means
/// on, and so does a 12-byte value whose first byte is even (02, 06); odd
/// (03) means off. Anything else isn't understood and taken as on, so
/// Settings never says Task Manager turned him off when it can't tell.
pub fn approved(value: Option<&[u8]>) -> bool {
    match value {
        Some(v) if v.len() == 12 => v[0] % 2 == 0,
        _ => true,
    }
}

pub fn state_of(present: bool, approved_value: Option<&[u8]>) -> State {
    if !present {
        State::Off
    } else if approved(approved_value) {
        State::On
    } else {
        State::OffInTaskManager
    }
}

/// The shortcut in the Startup folder `startup`.
pub fn shortcut_in(startup: &Path) -> PathBuf {
    startup.join(SHORTCUT)
}

/// Settings' word: whether he starts with Windows, and from which exe.
pub fn status() -> Result<Status, String> {
    let _one = one();
    let lnk = shortcut_in(&startup_dir()?);
    Ok(status_of(&lnk, approved_value().as_deref()))
}

fn status_of(lnk: &Path, approved_value: Option<&[u8]>) -> Status {
    let present = lnk.is_file();
    let target = if present { read_target(lnk).ok().map(|t| t.display().to_string()) } else { None };
    Status { state: state_of(present, approved_value), target }
}

/// Start with Windows, or stop: the shortcut made (pointing at this exe,
/// unless one is there whose exe exists) or deleted, and the choice
/// remembered for upgrades.
pub fn set(on: bool) -> Result<Status, String> {
    let _one = one();
    let lnk = shortcut_in(&startup_dir()?);
    switch(&lnk, &this_exe()?, on)?;
    settings::update(|s| s.autostart.wanted = on);
    Ok(status_of(&lnk, approved_value().as_deref()))
}

/// `set`'s work on the shortcut at `lnk`, for the exe at `exe`.
fn switch(lnk: &Path, exe: &Path, on: bool) -> Result<(), String> {
    if on {
        if found(lnk) != Some(true) {
            write(lnk, exe)?;
        }
        return Ok(());
    }
    match std::fs::remove_file(lnk) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("couldn't delete the shortcut: {e}")),
    }
}

/// At every start (`version`: this one's): the shortcut mended as `decide`
/// says, and the settings told what was found. Logged; nothing is shown.
pub fn at_start(version: &str) {
    let _one = one();
    let (lnk, exe) = match (startup_dir(), this_exe()) {
        (Ok(dir), Ok(exe)) => (shortcut_in(&dir), exe),
        (Err(e), _) | (_, Err(e)) => {
            tracing::warn!(error = %e, "start with Windows: couldn't look for the shortcut");
            return;
        }
    };
    let before = settings::peek(|s| s.autostart.clone());
    let (what, done) = start_in(&lnk, &exe, &before, version);
    match (&what, &done) {
        (_, Err(e)) => tracing::warn!(?what, error = %e, "start with Windows: couldn't mend the shortcut"),
        (Mend::Keep, _) => tracing::info!(exe = ?read_target(&lnk).ok(), "starts with Windows"),
        (Mend::Repoint, _) => tracing::info!("start with Windows: the shortcut's exe was gone; it points here now"),
        (Mend::Remake, _) => tracing::info!("start with Windows: the shortcut was made again after an upgrade"),
        (Mend::Forget, _) => tracing::info!("start with Windows: the shortcut was taken away, so it is off"),
        (Mend::Nothing, _) => tracing::info!("doesn't start with Windows"),
    }
    settings::update(|s| remember(&mut s.autostart, what, done.is_ok(), version));
}

/// One start's work on the shortcut at `lnk` for the exe at `exe`, from the
/// settings as they were (`before`): what it did, and whether that worked.
fn start_in(lnk: &Path, exe: &Path, before: &Autostart, version: &str) -> (Mend, Result<(), String>) {
    let what = decide(found(lnk), before.wanted, before.last_version != version);
    let done = match what {
        Mend::Repoint | Mend::Remake => write(lnk, exe),
        Mend::Keep | Mend::Forget | Mend::Nothing => Ok(()),
    };
    (what, done)
}

/// Whether a shortcut is at `lnk`, and if so whether the exe it names is.
fn found(lnk: &Path) -> Option<bool> {
    lnk.is_file().then(|| read_target(lnk).is_ok_and(|t| t.is_file()))
}

fn this_exe() -> Result<PathBuf, String> {
    std::env::current_exe().map_err(|e| format!("couldn't tell where Fritz's exe is: {e}"))
}

/// The owner's Startup folder (`shell:startup`), made if it isn't there.
fn startup_dir() -> Result<PathBuf, String> {
    // SAFETY: the string Windows gives is read whole, then freed once.
    unsafe {
        let p = SHGetKnownFolderPath(&FOLDERID_Startup, KF_FLAG_CREATE, None)
            .map_err(|e| format!("couldn't find the Startup folder: {}", e.message()))?;
        let dir = PathBuf::from(OsString::from_wide(p.as_wide()));
        CoTaskMemFree(Some(p.0 as *const _));
        Ok(dir)
    }
}

/// Task Manager's value for the shortcut, if it has one.
fn approved_value() -> Option<Vec<u8>> {
    let mut buf = [0u8; 64];
    let mut len = buf.len() as u32;
    // SAFETY: the buffer and its length are this function's own, and the
    // length says how much of it Windows may write.
    let r = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            &HSTRING::from(APPROVED_KEY),
            &HSTRING::from(SHORTCUT),
            RRF_RT_REG_BINARY,
            None,
            Some(buf.as_mut_ptr().cast()),
            Some(&mut len),
        )
    };
    (r == ERROR_SUCCESS).then(|| buf[..(len as usize).min(buf.len())].to_vec())
}

/// `f` on a thread of its own with COM, as Windows' shell wants it
/// (single-threaded), so it never meets the main thread's or a worker's.
pub(crate) fn with_com<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    std::thread::Builder::new()
        .name("shell-com".into())
        .spawn(move || {
            // SAFETY: this thread's own, undone below once `f` (and every
            // COM object it made) is done.
            let hr = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
            if hr.is_err() {
                return Err(format!("couldn't start COM ({:#010x})", hr.0));
            }
            let r = f();
            // SAFETY: matches the CoInitializeEx that succeeded above.
            unsafe { CoUninitialize() };
            r
        })
        .map_err(|e| format!("couldn't start a thread for Windows' shell: {e}"))?
        .join()
        .map_err(|_| "the thread for Windows' shell failed".to_owned())?
}

fn said(e: &windows::core::Error, doing: &str) -> String {
    format!("{doing}: {}", e.message())
}

/// Write the shortcut at `lnk`: it starts `exe` in its own folder, with its
/// icon.
fn write(lnk: &Path, exe: &Path) -> Result<(), String> {
    let (lnk, exe) = (lnk.to_owned(), exe.to_owned());
    with_com(move || {
        let dir = exe.parent().ok_or("Fritz's exe has no folder")?;
        // SAFETY: COM is started on this thread, and each string outlives
        // the call it is passed to.
        unsafe {
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| said(&e, "couldn't make a shortcut"))?;
            let to = HSTRING::from(exe.as_path());
            link.SetPath(&to).map_err(|e| said(&e, "couldn't point the shortcut at Fritz"))?;
            link.SetWorkingDirectory(&HSTRING::from(dir)).map_err(|e| said(&e, "couldn't set the shortcut's folder"))?;
            link.SetIconLocation(&to, 0).map_err(|e| said(&e, "couldn't give the shortcut his icon"))?;
            let file: IPersistFile = link.cast().map_err(|e| said(&e, "couldn't save the shortcut"))?;
            file.Save(&HSTRING::from(lnk.as_path()), true).map_err(|e| said(&e, "couldn't save the shortcut"))
        }
    })
}

/// The exe the shortcut at `lnk` names, as written (not resolved).
fn read_target(lnk: &Path) -> Result<PathBuf, String> {
    let lnk = lnk.to_owned();
    with_com(move || {
        // SAFETY: COM is started on this thread; the buffer is this
        // closure's own and its length is passed with it.
        unsafe {
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| said(&e, "couldn't read the shortcut"))?;
            let file: IPersistFile = link.cast().map_err(|e| said(&e, "couldn't read the shortcut"))?;
            file.Load(&HSTRING::from(lnk.as_path()), STGM_READ).map_err(|e| said(&e, "couldn't read the shortcut"))?;
            let mut buf = vec![0u16; 32_768];
            link.GetPath(&mut buf, std::ptr::null_mut(), 0).map_err(|e| said(&e, "couldn't read the shortcut"))?;
            let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
            if n == 0 {
                return Err("the shortcut names no program".to_owned());
            }
            Ok(PathBuf::from(OsString::from_wide(&buf[..n])))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fritz-autostart-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        long(&d)
    }

    /// `p` by its long name. A shortcut gives its exe back by the long name,
    /// and the temp folder may be named by a short one (CI's is under
    /// `C:\Users\RUNNER~1`).
    fn long(p: &Path) -> PathBuf {
        let full = std::fs::canonicalize(p).unwrap();
        let s = full.to_str().unwrap();
        PathBuf::from(s.strip_prefix(r"\\?\").unwrap_or(s))
    }

    /// A stand-in for an exe: any file will do, nothing is run.
    fn exe_in(d: &Path, name: &str) -> PathBuf {
        let p = d.join(name);
        std::fs::write(&p, b"not a program").unwrap();
        p
    }

    fn chosen(wanted: bool, last: &str) -> Autostart {
        Autostart { wanted, last_version: last.to_owned() }
    }

    #[test]
    fn a_start_keeps_repoints_remakes_forgets_or_does_nothing() {
        for (found, wanted, new, want) in [
            (Some(true), false, false, Mend::Keep),
            (Some(true), true, true, Mend::Keep),
            (Some(false), false, false, Mend::Repoint),
            (Some(false), true, true, Mend::Repoint),
            (None, true, true, Mend::Remake),
            (None, true, false, Mend::Forget),
            (None, false, true, Mend::Nothing),
            (None, false, false, Mend::Nothing),
        ] {
            assert_eq!(decide(found, wanted, new), want, "{found:?} {wanted} {new}");
        }
    }

    #[test]
    fn the_settings_learn_what_a_start_found() {
        for (before, what, worked, wanted, last) in [
            (chosen(false, "0.4.0"), Mend::Keep, true, true, "0.5.0"),
            // Re-pointing failed: still the last version to start.
            (chosen(false, "0.4.0"), Mend::Repoint, false, true, "0.5.0"),
            (chosen(true, "0.4.0"), Mend::Remake, true, true, "0.5.0"),
            // Not made again: the next start tries again.
            (chosen(true, "0.4.0"), Mend::Remake, false, true, "0.4.0"),
            (chosen(true, "0.5.0"), Mend::Forget, true, false, "0.5.0"),
            (chosen(false, ""), Mend::Nothing, true, false, "0.5.0"),
        ] {
            let mut a = before.clone();
            remember(&mut a, what, worked, "0.5.0");
            assert_eq!(a, chosen(wanted, last), "{before:?} {what:?} {worked}");
        }
    }

    #[test]
    fn task_managers_switch_is_read_from_its_first_byte_and_only_when_understood() {
        let value = |first: u8| {
            let mut v = vec![0u8; 12];
            v[0] = first;
            v
        };
        assert!(approved(None));
        assert!(approved(Some(&value(2))));
        assert!(approved(Some(&value(6))));
        assert!(!approved(Some(&value(3))));
        assert!(!approved(Some(&value(7))));
        // Short, long or empty: not understood, so not said to be off.
        assert!(approved(Some(&[3])));
        assert!(approved(Some(&[3; 11])));
        assert!(approved(Some(&[3; 13])));
        assert!(approved(Some(&[])));
        assert_eq!(state_of(false, Some(&value(3))), State::Off);
        assert_eq!(state_of(true, Some(&value(3))), State::OffInTaskManager);
        assert_eq!(state_of(true, Some(&value(2))), State::On);
        assert_eq!(state_of(true, None), State::On);
    }

    #[test]
    fn the_shortcut_is_named_in_the_startup_folder() {
        let startup = Path::new(r"C:\fake\Start Menu\Programs\Startup");
        assert_eq!(shortcut_in(startup), startup.join("Mister Fritz.lnk"));
    }

    /// The folder and icon a shortcut was given.
    fn folder_and_icon(lnk: &Path) -> (PathBuf, PathBuf, i32) {
        let lnk = lnk.to_owned();
        with_com(move || unsafe {
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER).unwrap();
            link.cast::<IPersistFile>().unwrap().Load(&HSTRING::from(lnk.as_path()), STGM_READ).unwrap();
            let (mut dir, mut icon, mut index) = (vec![0u16; 1024], vec![0u16; 1024], -1);
            link.GetWorkingDirectory(&mut dir).unwrap();
            link.GetIconLocation(&mut icon, &mut index).unwrap();
            let read = |b: &[u16]| PathBuf::from(OsString::from_wide(&b[..b.iter().position(|&c| c == 0).unwrap()]));
            Ok((read(&dir), read(&icon), index))
        })
        .unwrap()
    }

    #[test]
    fn a_shortcut_starts_fritz_in_his_folder_with_his_icon() {
        let d = dir("folder");
        let lnk = shortcut_in(&d);
        let exe = exe_in(&d, "fritz.exe");
        write(&lnk, &exe).unwrap();
        assert_eq!(folder_and_icon(&lnk), (d.clone(), exe.clone(), 0));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The switch: on makes it (unless one is there whose exe exists), and
    /// mends one whose exe is gone; off deletes it, and is off already when
    /// there is none.
    #[test]
    fn the_switch_makes_mends_or_deletes_the_shortcut() {
        let d = dir("switch");
        let lnk = shortcut_in(&d);
        let exe = exe_in(&d, "fritz.exe");
        switch(&lnk, &exe, true).unwrap();
        assert_eq!(read_target(&lnk).unwrap(), exe);
        let other = exe_in(&d, "elsewhere.exe");
        write(&lnk, &other).unwrap();
        switch(&lnk, &exe, true).unwrap();
        assert_eq!(read_target(&lnk).unwrap(), other, "on already: left alone");
        std::fs::remove_file(&other).unwrap();
        switch(&lnk, &exe, true).unwrap();
        assert_eq!(read_target(&lnk).unwrap(), exe, "its exe gone: pointed here");
        switch(&lnk, &exe, false).unwrap();
        assert!(!lnk.exists());
        switch(&lnk, &exe, false).unwrap();
        // One that can't be deleted says why.
        std::fs::create_dir(&lnk).unwrap();
        assert!(switch(&lnk, &exe, false).unwrap_err().starts_with("couldn't delete the shortcut: "));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_shortcut_written_reads_back_and_says_when_its_exe_is_gone() {
        let d = dir("roundtrip");
        let lnk = shortcut_in(&d);
        let exe = exe_in(&d, "fritz.exe");
        assert_eq!(found(&lnk), None);
        write(&lnk, &exe).unwrap();
        assert_eq!(read_target(&lnk).unwrap(), exe);
        assert_eq!(found(&lnk), Some(true));
        let s = status_of(&lnk, None);
        assert_eq!((s.state, s.target), (State::On, Some(exe.display().to_string())));
        std::fs::remove_file(&exe).unwrap();
        assert_eq!(found(&lnk), Some(false));
        // One that isn't a shortcut can't be read, and is mended like one
        // whose exe is gone.
        std::fs::write(&lnk, b"not a shortcut").unwrap();
        assert!(read_target(&lnk).is_err());
        assert_eq!(found(&lnk), Some(false));
        assert_eq!(status_of(&lnk, None).target, None);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// Starts in a row, each with the settings the last one left: made again
    /// once after an upgrade; not after the owner deleted it; never taken
    /// over from an exe that is still there; re-pointed once its exe is gone.
    #[test]
    fn starts_in_a_row_follow_the_owners_choice_through_an_upgrade() {
        let d = dir("starts");
        let lnk = shortcut_in(&d);
        let exe = exe_in(&d, "fritz.exe");
        let mut a = chosen(true, "0.4.0");
        let start = |a: &mut Autostart, version: &str| {
            let (what, done) = start_in(&lnk, &exe, a, version);
            remember(a, what, done.is_ok(), version);
            done.unwrap();
            what
        };
        // The upgrade's uninstall took it: made again, pointing here.
        assert_eq!(start(&mut a, "0.5.0"), Mend::Remake);
        assert_eq!(read_target(&lnk).unwrap(), exe);
        assert_eq!(a, chosen(true, "0.5.0"));
        // The next start finds it.
        assert_eq!(start(&mut a, "0.5.0"), Mend::Keep);
        // The owner deletes it: off, and not made again.
        std::fs::remove_file(&lnk).unwrap();
        assert_eq!(start(&mut a, "0.5.0"), Mend::Forget);
        assert!(!lnk.exists());
        assert_eq!(a, chosen(false, "0.5.0"));
        // Not chosen, a new version: still nothing.
        assert_eq!(start(&mut a, "0.6.0"), Mend::Nothing);
        assert!(!lnk.exists());
        // One pointing at another exe that is there is left alone.
        let other = exe_in(&d, "elsewhere.exe");
        write(&lnk, &other).unwrap();
        assert_eq!(start(&mut a, "0.6.0"), Mend::Keep);
        assert_eq!(read_target(&lnk).unwrap(), other);
        assert!(a.wanted, "a shortcut there means it is chosen");
        // Once that exe is gone, it points here.
        std::fs::remove_file(&other).unwrap();
        assert_eq!(start(&mut a, "0.6.0"), Mend::Repoint);
        assert_eq!(read_target(&lnk).unwrap(), exe);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The uninstaller deletes the shortcut this module makes, after its
    /// check that Fritz isn't running (so a cancelled uninstall keeps it).
    #[test]
    fn the_uninstallers_hook_deletes_this_shortcut_after_its_check() {
        let conf: serde_json::Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        assert_eq!(conf["bundle"]["windows"]["nsis"]["installerHooks"], "windows/hooks.nsh");
        // As committed: a checkout may turn its line ends into CRLF.
        let hooks = include_str!("../windows/hooks.nsh").replace("\r\n", "\n");
        let at = hooks.find("!macro NSIS_HOOK_POSTUNINSTALL").expect("a post-uninstall hook");
        let body = &hooks[at..at + hooks[at..].find("!macroend").unwrap()];
        let lnk = format!("\"$SMSTARTUP\\{SHORTCUT}\"");
        // Only one that starts this install's exe: another copy's is its own.
        let guard = body
            .find(&format!("!insertmacro IsShortcutTarget {lnk} \"$INSTDIR\\${{MAINBINARYNAME}}.exe\"\n  Pop $0\n  ${{If}} $0 = 1\n"))
            .expect("the shortcut's exe checked");
        let delete = body.find(&format!("    Delete {lnk}\n  ${{EndIf}}\n")).expect("deleted when it is this install's");
        assert!(guard < delete, "{body}");
        assert_eq!(body.matches("Delete ").count(), 1, "{body}");
        // What goes before that check, his brain, makes the same one first,
        // and leaves the shortcut be.
        assert!(hooks.contains(concat!(
            "!macro FRITZ_TAKE_BRAIN_OUT\n",
            "  !insertmacro CheckIfAppIsRunning \"${MAINBINARYNAME}.exe\" \"${PRODUCTNAME}\"\n"
        )));
        for hook in ["PREINSTALL", "PREUNINSTALL"] {
            assert!(hooks.contains(&format!("!macro NSIS_HOOK_{hook}\n  !insertmacro FRITZ_TAKE_BRAIN_OUT\n")), "{hook}");
        }
        assert_eq!(hooks.matches("$SMSTARTUP\\").count(), 2);
    }

    /// A start's look, a change and a read take turns: each takes `ONE`
    /// before anything else (a source check; the race is milliseconds wide).
    #[test]
    fn a_start_a_change_and_a_read_take_turns() {
        let src = include_str!("autostart.rs").replace("\r\n", "\n");
        for sig in ["pub fn status() -> Result<Status, String> {\n", "pub fn set(on: bool) -> Result<Status, String> {\n",
                    "pub fn at_start(version: &str) {\n"] {
            let at = src.find(sig).unwrap_or_else(|| panic!("no {sig}")) + sig.len();
            assert!(src[at..].starts_with("    let _one = one();\n"), "{sig}");
        }
    }

    #[test]
    fn the_states_names_are_the_pages() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(
            serde_json::to_value([State::On, State::Off, State::OffInTaskManager]).unwrap(),
            fixture["autostartStates"]
        );
        let s = serde_json::to_value(Status { state: State::Off, target: None }).unwrap();
        assert_eq!(s, serde_json::json!({ "state": "off", "target": null }));
    }
}
