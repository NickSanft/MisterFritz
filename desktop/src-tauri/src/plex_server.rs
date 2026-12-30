//! Plex Media Server on this PC, fetched from Plex and put in on a click in
//! Settings › Plex (plan 29, C3). Nothing of Plex's is in Fritz's installer:
//! its terms forbid that, and a carried copy would age.
//!
//! What it takes is Plex's to say, from its own listing: the newest version,
//! where it is, and its SHA-1. That is a weak hash, so what came is run only
//! if Windows finds it whole and signed by Plex too. Its certificates live a
//! few days, so it is the signer's name that counts, never one certificate.
//!
//! Its installer raises itself, and Windows asks the owner. A server that is
//! new here would let Plex carry it to them from outside; that is switched
//! off before it first starts, unless it has been somebody's before. One
//! that has no owner yet opens Plex's page to be claimed on whenever it
//! starts, and only then: so to have the page back, it is started anew.
//!
//! The same puts a newer version in, over the one that is here.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::updates;
use crate::voice_fetch::{self, follow, MakeTransport};

/// What Settings › Plex hears while something is done, and at its end: a
/// [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "plex:server";
/// Names nobody: not the PC, its owner, nor Fritz.
pub const USER_AGENT: &str = "plex-fetch/1";
/// What Plex has to download, by system: no sign-in.
const LISTING: &str = "https://plex.tv/api/downloads/5.json";
const LISTING_MOST: usize = 2_000_000;
/// The one for this PC, in it.
const BUILD: &str = "windows-x86_64";
/// An installer, about 100 MB, is never this big.
const MOST: u64 = 500_000_000;
/// What it needs beside itself, installed.
const ROOM: u64 = 1_000_000_000;
/// Who has to have signed it.
const SIGNER: &str = "Plex, Inc.";
/// Inno Setup's: no window, no question, no restart of the PC.
const SWITCHES: &str = "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART";
/// What it is called while it is here.
const FILE: &str = "plex-setup.exe";
/// The server's program, in its folder.
const PROGRAM: &str = "Plex Media Server.exe";
/// Letting it be reached from outside, and through Plex's own relay: off.
const REACHED_FROM_OUTSIDE: [&str; 2] = ["PublishServerOnPlexOnlineKey", "RelayEnabled"];
/// There once the server has an owner. It is their key: only looked for.
const OWNED: &str = "PlexOnlineToken";

const STOPPED: &str = "it was stopped";
const NOT_ALLOWED: &str = "Windows wasn't told yes, so nothing was installed";
const NOT_YET: &str = "It is installed, but hasn't answered yet. Give it a minute, then look again.";
const NOT_HERE: &str = "Plex Media Server isn't installed on this PC.";

/// How often an answer is looked for once it is in, for how long, and when
/// it is started here if its installer didn't: it took 12 seconds in the
/// trial, but an update goes through its library first. By the clock and not
/// by turns: Windows takes two seconds to say that nobody answers.
const MOMENT: Duration = Duration::from_millis(500);
const PATIENCE: Duration = Duration::from_secs(150);
const NUDGE: Duration = Duration::from_secs(30);

/// The newest there is, as Plex lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Offer {
    /// "1.43.6.11212".
    pub version: String,
    /// In bytes; 0 when Plex's server doesn't say.
    pub size: u64,
    #[serde(skip)]
    url: String,
    #[serde(skip)]
    sha1: String,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Stage {
    /// Nothing is being done.
    #[default]
    Rest,
    Fetching,
    /// Windows asks the owner, and then its installer works.
    Installing,
    /// It is waited for until it answers.
    Starting,
}

/// What `plex_server_status` answers and [`STATUS_EVENT`] says.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Status {
    /// It is installed on this PC, running or not.
    pub installed: bool,
    pub stage: Stage,
    /// The fetch: the bytes here, of how many (0 when that isn't known).
    pub got: u64,
    pub size: u64,
    /// Why the last thing done came to nothing, in a sentence.
    pub failed: Option<String>,
}

/// A server that answers on this PC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Answer {
    pub claimed: bool,
}

/// This PC, as much of it as this has to do with (Windows; made up in the
/// tests).
pub trait Pc: Send + Sync {
    /// The server's program, if it is installed.
    fn installed(&self) -> Option<PathBuf>;
    /// Which version that is.
    fn version(&self, program: &Path) -> Option<String>;
    fn free(&self, at: &Path) -> Option<u64>;
    /// Whether Windows finds `file` whole and signed by Plex.
    fn signed(&self, file: &Path) -> Result<(), String>;
    /// Run the installer to its end: what it ended with. None when the owner
    /// said no to Windows.
    fn install(&self, file: &Path) -> Result<Option<u32>, String>;
    fn answers(&self) -> Option<Answer>;
    fn running(&self, program: &Path) -> bool;
    fn start(&self, program: &Path) -> Result<(), String>;
    /// End it, and what it runs.
    fn end(&self, program: &Path) -> Result<(), String>;
    /// Have it reached from this network alone, unless it has an owner or
    /// somebody chose already.
    fn keep_in(&self) -> Result<(), String>;
}

#[derive(Default)]
struct State {
    stage: Stage,
    got: u64,
    failed: Option<String>,
    stopping: bool,
    offer: Option<Offer>,
}

pub struct Plex {
    pc: Box<dyn Pc>,
    net: Box<dyn Fn() -> MakeTransport + Send + Sync>,
    /// Where the installer is while it is needed.
    folder: PathBuf,
    tell: Box<dyn Fn(&Status) + Send + Sync>,
    /// A wait, from now: each call is a moment more of it, and says how long
    /// it is by then.
    wait: fn() -> Box<dyn FnMut() -> Duration>,
    state: Mutex<State>,
}

/// Plex's listing, as much of it as counts.
#[derive(Deserialize)]
struct Listing {
    computer: Systems,
}

#[derive(Deserialize)]
struct Systems {
    #[serde(rename = "Windows")]
    windows: Releases,
}

#[derive(Deserialize)]
struct Releases {
    version: String,
    releases: Vec<Release>,
}

#[derive(Deserialize)]
struct Release {
    build: String,
    url: String,
    checksum: String,
}

/// Whether `url` is on Plex's own servers.
fn plexs(url: &str) -> bool {
    url.strip_prefix("https://")
        .and_then(|rest| rest.split('/').next())
        .is_some_and(|host| host.ends_with(".plex.tv") && host.bytes().all(|b| b.is_ascii_alphanumeric() || b".-".contains(&b)))
}

/// "1.43.6.11212", of "1.43.6.11212-fa660d0cd".
fn plain(version: &str) -> &str {
    version.split('-').next().unwrap_or_default()
}

/// Its numbers, to tell which of two is newer; none for anything else.
fn numbers(version: &str) -> Vec<u32> {
    plain(version).split('.').map(str::parse).collect::<Result<_, _>>().unwrap_or_default()
}

fn offer_of(listing: &[u8]) -> Option<Offer> {
    let on = serde_json::from_slice::<Listing>(listing).ok()?.computer.windows;
    let one = on.releases.into_iter().find(|r| r.build == BUILD)?;
    let hash = one.checksum.len() == 40 && one.checksum.bytes().all(|b| b.is_ascii_hexdigit());
    (hash && plexs(&one.url) && !numbers(&on.version).is_empty()).then(|| Offer {
        version: plain(&on.version).to_owned(),
        size: 0,
        url: one.url,
        sha1: one.checksum.to_ascii_lowercase(),
    })
}

/// `what` came to nothing, and `why`, in a sentence: the network's own words
/// are for the log.
fn said(what: &str, why: &str) -> String {
    let has = |any: &[&str]| any.iter().any(|w| why.contains(w));
    let why = if has(&["is this PC online?"]) {
        "Plex can't be reached. Is this PC online?"
    } else if has(&["it timed out", "the connection was dropped", "the download stopped", "the secure connection failed"]) {
        "the connection to Plex broke off"
    } else if has(&["the server", "redirect", "the listing"]) {
        "Plex gave no answer Fritz could use. It may be having trouble"
    } else if has(&["SHA-1", " bytes, not ", " bytes it should be"]) {
        "what came isn't what Plex says it is, so it wasn't run"
    } else if has(&["couldn't write it", "its folder"]) {
        "it couldn't be saved on this PC"
    } else {
        why
    };
    format!("{what}: {}{}", why, if why.ends_with(['.', '?', '!']) { "" } else { "." })
}

impl Plex {
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn status(&self) -> Status {
        let installed = self.pc.installed().is_some();
        let s = self.state();
        let size = s.offer.as_ref().map(|o| o.size).unwrap_or_default();
        Status { installed, stage: s.stage, got: s.got, size, failed: s.failed.clone() }
    }

    /// Ask Plex for its newest version: only on a click, as it tells Plex
    /// that somebody asks.
    pub fn look(&self) -> Result<Offer, String> {
        const WHAT: &str = "Couldn't ask Plex for its server";
        if self.state().stage != Stage::Rest {
            return Err("One moment: Plex is being seen to already.".to_owned());
        }
        let asked = || {
            let mut net = (self.net)()()?;
            let mut listing = Vec::new();
            follow(net.as_mut(), LISTING, &mut |piece| {
                listing.extend_from_slice(piece);
                if listing.len() > LISTING_MOST { Err("the listing is too long".to_owned()) } else { Ok(()) }
            })?;
            let mut offer = offer_of(&listing).ok_or("the listing doesn't say")?;
            // Only for the page to say: what comes is measured as it does.
            offer.size = net.length(&offer.url).filter(|size| *size <= MOST).unwrap_or_default();
            Ok::<_, String>(offer)
        };
        let offer = asked().map_err(|why| {
            tracing::warn!("Plex's listing: {why}");
            said(WHAT, &why)
        })?;
        let mine = self.pc.installed().and_then(|program| self.pc.version(&program));
        if mine.is_some_and(|mine| numbers(&mine) >= numbers(&offer.version)) {
            return Err(format!(
                "Plex's own downloads are at {}, and you have that. A newer one is for those who take Plex's early versions: Plex's icon by the clock puts it in.",
                offer.version
            ));
        }
        let mut s = self.state();
        s.offer = Some(offer.clone());
        s.failed = None;
        Ok(offer)
    }

    /// Begin `work`, at `stage`, on a thread of its own, unless something is
    /// being done. Its end is told, however it ends.
    fn begin(&'static self, stage: Stage, what: &'static str, work: impl FnOnce() -> Result<(), String> + Send + 'static) -> Result<Status, String> {
        {
            let mut s = self.state();
            if s.stage != Stage::Rest {
                return Err("One moment: Plex is being seen to already.".to_owned());
            }
            (s.stage, s.got, s.failed, s.stopping) = (stage, 0, None, false);
        }
        let spawned = std::thread::Builder::new().name("plex".into()).spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                .unwrap_or_else(|_| Err("it stopped unexpectedly".to_owned()));
            {
                let mut s = self.state();
                s.failed = result.err().filter(|_| !s.stopping).map(|why| {
                    tracing::warn!("Plex Media Server: {what}: {why}");
                    if why == NOT_YET { why } else { said(what, &why) }
                });
                (s.stage, s.stopping) = (Stage::Rest, false);
            }
            (self.tell)(&self.status());
        });
        if let Err(e) = spawned {
            self.state().stage = Stage::Rest;
            return Err(format!("{what}: {e}"));
        }
        Ok(self.status())
    }

    fn at(&self, stage: Stage) {
        self.state().stage = stage;
        (self.tell)(&self.status());
    }

    /// Fetch what [`Plex::look`] found, and put it in.
    pub fn install(&'static self) -> Result<Status, String> {
        let offer = self.state().offer.clone().ok_or("Plex wasn't asked for it yet.")?;
        self.begin(Stage::Fetching, "Couldn't install Plex", move || {
            let done = self.put_in(&offer);
            self.clear();
            done
        })
    }

    fn put_in(&self, offer: &Offer) -> Result<(), String> {
        self.clear();
        fs::create_dir_all(&self.folder).map_err(|e| format!("its folder can't be made: {e}"))?;
        let needs = ROOM + offer.size;
        if let Some(there) = self.pc.free(&self.folder).filter(|there| *there < needs) {
            return Err(format!("it needs {:.1} GB free, and there is {:.1}", needs as f64 / 1e9, there as f64 / 1e9));
        }
        let file = self.folder.join(FILE);
        self.fetch(offer, &file)?;
        // From here on nobody can write to it, or put another in its place.
        let kept = held(&file)?;
        if sha1_of(&kept)? != offer.sha1 {
            return Err("its SHA-1 isn't the one Plex lists".to_owned());
        }
        self.pc.signed(&file)?;
        let new = self.pc.installed().is_none();
        {
            let mut s = self.state();
            if s.stopping {
                return Err(STOPPED.to_owned());
            }
            s.stage = Stage::Installing;
        }
        (self.tell)(&self.status());
        if new {
            self.pc.keep_in()?;
        }
        tracing::info!(version = offer.version, new, "Plex Media Server: its installer runs");
        match self.pc.install(&file)? {
            Some(0) => {}
            // Inno Setup's for "cancelled before it began", which no to
            // Windows is as well. Its 5, given up midway, is no such thing.
            None | Some(2) => return Err(NOT_ALLOWED.to_owned()),
            Some(code) => return Err(format!("its installer ended with {code}. Plex's own page has it, to run by hand")),
        }
        drop(kept);
        let program = self.pc.installed().ok_or("its installer ended well, but it isn't there. Plex's own page has it, to run by hand")?;
        self.at(Stage::Starting);
        self.wait_for(&program)
    }

    fn fetch(&self, offer: &Offer, to: &Path) -> Result<(), String> {
        use std::io::Write;
        let mut net = (self.net)()()?;
        let mut out = fs::File::create(to).map_err(|e| format!("couldn't write it: {e}"))?;
        let (mut got, mut said) = (0, 0);
        follow(net.as_mut(), &offer.url, &mut |piece| {
            got += piece.len() as u64;
            let most = if offer.size == 0 { MOST } else { offer.size };
            if got > most {
                return Err(format!("more than the {most} bytes it should be"));
            }
            out.write_all(piece).map_err(|e| format!("couldn't write it: {e}"))?;
            {
                let mut s = self.state();
                if s.stopping {
                    return Err(STOPPED.to_owned());
                }
                s.got = got;
            }
            if got >> 20 != said {
                said = got >> 20;
                (self.tell)(&self.status());
            }
            Ok(())
        })?;
        if offer.size != 0 && got != offer.size {
            return Err(format!("{got} bytes, not {}", offer.size));
        }
        out.sync_all().map_err(|e| format!("couldn't write it: {e}"))
    }

    /// Stop the fetch at its next piece. An installer that runs isn't
    /// stopped: half of Plex is worse than all of it.
    pub fn stop(&self) -> Status {
        {
            let mut s = self.state();
            s.stopping = s.stage == Stage::Fetching;
        }
        self.status()
    }

    /// Start it; or, while it has no owner, start it anew, which opens the
    /// page to claim it on. One that has an owner is left as it is.
    pub fn start(&'static self) -> Result<Status, String> {
        let program = self.pc.installed().ok_or(NOT_HERE)?;
        self.begin(Stage::Starting, "Couldn't start Plex", move || {
            match self.pc.answers() {
                Some(Answer { claimed: true }) => return Ok(()),
                Some(_) => self.pc.end(&program)?,
                None if self.pc.running(&program) => return self.wait_for(&program),
                None => {}
            }
            self.pc.keep_in()?;
            self.pc.start(&program)?;
            self.wait_for(&program)
        })
    }

    fn wait_for(&self, program: &Path) -> Result<(), String> {
        let (mut wait, mut nudged) = ((self.wait)(), false);
        loop {
            if self.pc.answers().is_some() {
                tracing::info!("Plex Media Server: it answers");
                return Ok(());
            }
            let waited = wait();
            if waited >= PATIENCE {
                return Err(NOT_YET.to_owned());
            }
            if waited >= NUDGE && !nudged {
                nudged = true;
                if !self.pc.running(program) {
                    self.pc.start(program)?;
                }
            }
        }
    }

    /// What a fetch leaves here: one Fritz was ended in the middle of, too.
    fn clear(&self) {
        let _ = fs::remove_file(self.folder.join(FILE));
        let _ = fs::remove_dir(&self.folder);
    }
}

/// `file`, open so that nobody can write to it, rename it or delete it until
/// this is dropped.
fn held(file: &Path) -> Result<fs::File, String> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows::Win32::Storage::FileSystem::FILE_SHARE_READ;
    fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ.0)
        .open(file)
        .map_err(|e| format!("its installer can't be opened: {e}"))
}

/// SHA-1, which Plex lists: Windows' own.
fn sha1_of(mut file: impl std::io::Read) -> Result<String, String> {
    use windows::Win32::Security::Cryptography::{
        BCryptCreateHash, BCryptDestroyHash, BCryptFinishHash, BCryptHashData, BCRYPT_HASH_HANDLE, BCRYPT_SHA1_ALG_HANDLE,
    };
    struct Hash(BCRYPT_HASH_HANDLE);
    impl Drop for Hash {
        fn drop(&mut self) {
            // SAFETY: a handle BCryptCreateHash gave, let go of once.
            let _ = unsafe { BCryptDestroyHash(self.0) };
        }
    }
    let failed = |e: windows::core::Error| format!("its hash couldn't be taken: {}", e.message());
    let mut hash = Hash(BCRYPT_HASH_HANDLE::default());
    // SAFETY: the handle is this function's own; Windows keeps the object.
    unsafe { BCryptCreateHash(BCRYPT_SHA1_ALG_HANDLE, &mut hash.0, None, None, 0) }.ok().map_err(failed)?;
    let mut block = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut block).map_err(|e| format!("its installer can't be read: {e}"))?;
        if n == 0 {
            break;
        }
        // SAFETY: a live handle, and so many bytes of the block.
        unsafe { BCryptHashData(hash.0, &block[..n], 0) }.ok().map_err(failed)?;
    }
    let mut sum = [0u8; 20];
    // SAFETY: SHA-1 is twenty bytes.
    unsafe { BCryptFinishHash(hash.0, &mut sum, 0) }.ok().map_err(failed)?;
    Ok(sum.iter().map(|b| format!("{b:02x}")).collect())
}

/// Who signed `file`, if Windows finds it whole and signed by somebody it
/// trusts: the organization's name, which who gives out certificates checks.
fn signer(file: &Path) -> Result<String, String> {
    use std::ffi::c_void;
    use windows::core::{HSTRING, PCWSTR};
    use windows::Win32::Foundation::{HANDLE, HWND};
    use windows::Win32::Security::Cryptography::{szOID_ORGANIZATION_NAME, CertGetNameStringW, CERT_NAME_ATTR_TYPE};
    use windows::Win32::Security::WinTrust::{
        WTHelperGetProvCertFromChain, WTHelperGetProvSignerFromChain, WTHelperProvDataFromStateData, WinVerifyTrust,
        WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO, WTD_CHOICE_FILE,
        WTD_REVOKE_NONE, WTD_STATEACTION_CLOSE, WTD_STATEACTION_VERIFY, WTD_UI_NONE,
    };
    let path = HSTRING::from(file);
    let mut what = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: PCWSTR(path.as_ptr()),
        hFile: HANDLE::default(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut asked = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        // Asking after a certificate taken back is a call of its own to
        // whoever gave it out: offline, none could be installed.
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut what },
        dwStateAction: WTD_STATEACTION_VERIFY,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    let nobody = HWND(std::ptr::without_provenance_mut(usize::MAX));
    // SAFETY: the structures are whole and outlive both calls; what the
    // helpers give is Windows' own, read before the second lets it go.
    unsafe {
        let found = WinVerifyTrust(nobody, &mut action, (&raw mut asked).cast::<c_void>());
        let name = (found == 0).then(|| {
            let about = WTHelperProvDataFromStateData(asked.hWVTStateData);
            let signer = (!about.is_null()).then(|| WTHelperGetProvSignerFromChain(about, 0, false, 0)).filter(|s| !s.is_null())?;
            let its = WTHelperGetProvCertFromChain(signer, 0);
            let its = its.as_ref().map(|c| c.pCert).filter(|c| !c.is_null())?;
            let mut name = [0u16; 256];
            let len = CertGetNameStringW(its, CERT_NAME_ATTR_TYPE, 0, Some(szOID_ORGANIZATION_NAME.0.cast()), Some(&mut name));
            Some(String::from_utf16_lossy(&name[..(len as usize).saturating_sub(1)]))
        });
        asked.dwStateAction = WTD_STATEACTION_CLOSE;
        WinVerifyTrust(nobody, &mut action, (&raw mut asked).cast::<c_void>());
        name.flatten().ok_or_else(|| format!("Windows doesn't find it whole and signed ({found:#010x}), so it wasn't run"))
    }
}

/// The real one. The registry's keys are apart for the tests.
struct Windows {
    machine: fn() -> windows::Win32::System::Registry::HKEY,
    /// Where the installer says the server is, in either half of the machine's.
    places: [&'static str; 2],
    /// Its owner's settings of it.
    settings: String,
}

impl Windows {
    fn new() -> Self {
        Self {
            machine: || windows::Win32::System::Registry::HKEY_LOCAL_MACHINE,
            places: [r"SOFTWARE\Plex, Inc.\Plex Media Server", r"SOFTWARE\WOW6432Node\Plex, Inc.\Plex Media Server"],
            settings: r"Software\Plex, Inc.\Plex Media Server".to_owned(),
        }
    }
}

/// Whether `name` is under `key`, whatever it holds: that is never read.
fn is_there(key: &str, name: &str) -> bool {
    use windows::core::HSTRING;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_ANY};
    // SAFETY: names that outlive the call, and no buffer: only whether.
    unsafe { RegGetValueW(HKEY_CURRENT_USER, &HSTRING::from(key), &HSTRING::from(name), RRF_RT_ANY, None, None, None) == ERROR_SUCCESS }
}

/// The processes run from `folder`: their ids, by their programs.
fn run_from(folder: &Path) -> Vec<(u32, PathBuf)> {
    use windows::core::PWSTR;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    let mut found = Vec::new();
    // SAFETY: a snapshot and process handles this closes; the entry and the
    // buffer are sized as Windows asks.
    unsafe {
        let Ok(all) = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) else { return found };
        let mut one = PROCESSENTRY32W { dwSize: size_of::<PROCESSENTRY32W>() as u32, ..Default::default() };
        let mut more = Process32FirstW(all, &mut one).is_ok();
        while more {
            if let Ok(process) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, one.th32ProcessID) {
                let mut name = [0u16; 1024];
                let mut len = name.len() as u32;
                if QueryFullProcessImageNameW(process, PROCESS_NAME_WIN32, PWSTR(name.as_mut_ptr()), &mut len).is_ok() {
                    let program = PathBuf::from(String::from_utf16_lossy(&name[..len as usize]));
                    if program.parent().is_some_and(|its| its.as_os_str().eq_ignore_ascii_case(folder)) {
                        found.push((one.th32ProcessID, program));
                    }
                }
                let _ = CloseHandle(process);
            }
            more = Process32NextW(all, &mut one).is_ok();
        }
        let _ = CloseHandle(all);
    }
    found
}

/// End process `id`, and wait until it is gone. One that isn't the owner's
/// (Plex's update service) or is gone already can't be, and needn't.
fn end_process(id: u32) {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{OpenProcess, TerminateProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE};
    // SAFETY: a handle this opens, checked, and closes.
    unsafe {
        if let Ok(process) = OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, false, id) {
            let _ = TerminateProcess(process, 0);
            WaitForSingleObject(process, 5_000);
            let _ = CloseHandle(process);
        }
    }
}

/// `program`'s own version, as its file has it.
fn file_version(program: &Path) -> Option<String> {
    use windows::core::{w, HSTRING};
    use windows::Win32::Storage::FileSystem::{GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW, VS_FIXEDFILEINFO};
    let name = HSTRING::from(program);
    // SAFETY: the buffer is as long as Windows says it needs; what it points
    // to in it is read while it is there.
    unsafe {
        let len = GetFileVersionInfoSizeW(&name, None);
        let mut all = vec![0u8; len as usize];
        GetFileVersionInfoW(&name, None, len, all.as_mut_ptr().cast()).ok()?;
        let (mut at, mut size) = (std::ptr::null_mut(), 0);
        if !VerQueryValueW(all.as_ptr().cast(), w!("\\"), &mut at, &mut size).as_bool() || (size as usize) < size_of::<VS_FIXEDFILEINFO>() {
            return None;
        }
        let its = at.cast::<VS_FIXEDFILEINFO>().read_unaligned();
        let (most, least) = (its.dwFileVersionMS, its.dwFileVersionLS);
        Some(format!("{}.{}.{}.{}", most >> 16, most & 0xFFFF, least >> 16, least & 0xFFFF))
    }
}

/// Run its installer with `arguments` to its end: what it ended with, or
/// None when the owner said no to Windows.
fn run_to_its_end(file: &Path, arguments: &str) -> Result<Option<u32>, String> {
    to_its_end(file, arguments, false).map_err(|why| format!("{why}. Plex's own page has its installer, to run by hand"))
}

/// Run `file` with `arguments` to its end, raised if it asks for that or is
/// to be (`raised`, and then it is hidden): what it ended with, or None when
/// the owner said no to Windows.
pub(crate) fn to_its_end(file: &Path, arguments: &str, raised: bool) -> Result<Option<u32>, String> {
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::Foundation::{CloseHandle, ERROR_CANCELLED, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject, INFINITE};
    use windows::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW};
    use windows::Win32::UI::WindowsAndMessaging::{SW_HIDE, SW_SHOWNORMAL};
    let (file, arguments, cwd) = (HSTRING::from(file), HSTRING::from(arguments), HSTRING::from(std::env::temp_dir().as_path()));
    crate::autostart::with_com(move || {
        let mut what = SHELLEXECUTEINFOW {
            cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
            fMask: SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI | SEE_MASK_NOCLOSEPROCESS,
            lpFile: PCWSTR(file.as_ptr()),
            lpParameters: PCWSTR(arguments.as_ptr()),
            lpDirectory: PCWSTR(cwd.as_ptr()),
            lpVerb: if raised { w!("runas") } else { PCWSTR::null() },
            nShow: if raised { SW_HIDE.0 } else { SW_SHOWNORMAL.0 },
            ..Default::default()
        };
        // SAFETY: COM is started on this thread, the struct is whole, its
        // strings outlive the call, and the handle it gives is closed once.
        unsafe {
            if let Err(e) = ShellExecuteExW(&mut what) {
                return if e.code() == ERROR_CANCELLED.to_hresult() {
                    Ok(None)
                } else {
                    Err(format!("Windows wouldn't start it ({})", e.message()))
                };
            }
            if what.hProcess.is_invalid() {
                return Err("Windows started it without a word of it".to_owned());
            }
            // For as long as it takes: on a locked PC Windows' question waits
            // for its owner, and a yes hours later still installs it.
            let ended = WaitForSingleObject(what.hProcess, INFINITE) == WAIT_OBJECT_0;
            let mut code = 0;
            let told = ended && GetExitCodeProcess(what.hProcess, &mut code).is_ok();
            let _ = CloseHandle(what.hProcess);
            if told { Ok(Some(code)) } else { Err("Windows didn't say how it ended".to_owned()) }
        }
    })
}

/// Whether a server answers at `at`, and whether it has an owner: what it
/// says to anybody. One still starting answers 503, which is none.
fn identity(at: std::net::SocketAddr) -> Option<Answer> {
    use std::io::{Read, Write};
    const WAIT: Duration = Duration::from_secs(2);
    let mut to = std::net::TcpStream::connect_timeout(&at, WAIT).ok()?;
    to.set_read_timeout(Some(WAIT)).ok()?;
    to.set_write_timeout(Some(WAIT)).ok()?;
    to.write_all(format!("GET /identity HTTP/1.1\r\nHost: {at}\r\nAccept: application/json\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut answer = Vec::new();
    let _ = to.take(16_384).read_to_end(&mut answer);
    let answer = String::from_utf8_lossy(&answer);
    let (head, body) = answer.split_once("\r\n\r\n")?;
    if head.split(' ').nth(1) != Some("200") {
        return None;
    }
    let body = &body[body.find('{')?..=body.rfind('}')?];
    let said = serde_json::from_str::<serde_json::Value>(body).ok()?;
    let said = said.get("MediaContainer")?;
    said.get("machineIdentifier")?.as_str()?;
    Some(Answer { claimed: matches!(said.get("claimed"), Some(c) if *c == true || *c == 1 || *c == "1") })
}

impl Pc for Windows {
    fn installed(&self) -> Option<PathBuf> {
        use windows::core::HSTRING;
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{RegGetValueW, RRF_RT_REG_SZ};
        self.places.iter().find_map(|place| {
            let mut folder = [0u16; 1024];
            let mut bytes = size_of_val(&folder) as u32;
            // SAFETY: the buffer and its size are this function's own, and
            // Windows writes no more than the size allows.
            let got = unsafe {
                RegGetValueW(
                    (self.machine)(),
                    &HSTRING::from(*place),
                    &HSTRING::from("InstallFolder"),
                    RRF_RT_REG_SZ,
                    None,
                    Some(folder.as_mut_ptr().cast()),
                    Some(&mut bytes),
                )
            };
            let len = folder.iter().position(|c| *c == 0).unwrap_or(folder.len());
            let program = Path::new(&String::from_utf16_lossy(&folder[..len])).join(PROGRAM);
            (got == ERROR_SUCCESS && program.is_absolute() && program.is_file()).then_some(program)
        })
    }

    fn version(&self, program: &Path) -> Option<String> {
        file_version(program)
    }

    fn free(&self, at: &Path) -> Option<u64> {
        updates::free(at)
    }

    fn signed(&self, file: &Path) -> Result<(), String> {
        let who = signer(file)?;
        if who == SIGNER { Ok(()) } else { Err(format!("what came is signed by {who:?}, not by Plex, so it wasn't run")) }
    }

    fn install(&self, file: &Path) -> Result<Option<u32>, String> {
        run_to_its_end(file, SWITCHES)
    }

    fn answers(&self) -> Option<Answer> {
        identity((std::net::Ipv4Addr::LOCALHOST, 32400).into())
    }

    fn running(&self, program: &Path) -> bool {
        program.parent().is_some_and(|folder| run_from(folder).iter().any(|(_, its)| its.as_os_str().eq_ignore_ascii_case(program)))
    }

    fn start(&self, program: &Path) -> Result<(), String> {
        use std::process::{Command, Stdio};
        let mut it = Command::new(program);
        if let Some(folder) = program.parent() {
            it.current_dir(folder);
        }
        it.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        crate::brain_host::start_program(&mut it).map(drop).map_err(|e| format!("Windows wouldn't start it ({e}). The Start menu has it: Plex Media Server"))
    }

    fn end(&self, program: &Path) -> Result<(), String> {
        let folder = program.parent().unwrap_or(program);
        // The server first, or it starts what it runs again.
        let mut all = run_from(folder);
        all.sort_by_key(|(_, its)| !its.as_os_str().eq_ignore_ascii_case(program));
        for (id, _) in all {
            end_process(id);
        }
        if self.running(program) { Err("it runs as somebody else here, so Fritz can't start it anew".to_owned()) } else { Ok(()) }
    }

    fn keep_in(&self) -> Result<(), String> {
        use windows::core::HSTRING;
        use windows::Win32::Foundation::ERROR_SUCCESS;
        use windows::Win32::System::Registry::{RegSetKeyValueW, HKEY_CURRENT_USER, REG_DWORD};
        if is_there(&self.settings, OWNED) {
            return Ok(());
        }
        for name in REACHED_FROM_OUTSIDE.into_iter().filter(|name| !is_there(&self.settings, name)) {
            let off = 0u32;
            // SAFETY: a number of four bytes, and names that outlive the call.
            let r = unsafe {
                RegSetKeyValueW(
                    HKEY_CURRENT_USER,
                    &HSTRING::from(self.settings.as_str()),
                    &HSTRING::from(name),
                    REG_DWORD.0,
                    Some((&raw const off).cast()),
                    size_of::<u32>() as u32,
                )
            };
            if r != ERROR_SUCCESS {
                return Err(format!("Windows didn't let Fritz switch off its remote access ({}), so it wasn't started", r.to_hresult().message()));
            }
        }
        Ok(())
    }
}

static PLEX: OnceLock<Plex> = OnceLock::new();

/// At his start: `tell` hears how it goes from then on. What a fetch was in
/// the middle of when he last stopped goes.
/// [`Plex::wait`], for real.
fn by_the_clock() -> Box<dyn FnMut() -> Duration> {
    let since = std::time::Instant::now();
    Box::new(move || {
        std::thread::sleep(MOMENT);
        since.elapsed()
    })
}

pub fn init(folder: PathBuf, tell: impl Fn(&Status) + Send + Sync + 'static) {
    let plex = PLEX.get_or_init(|| Plex {
        pc: Box::new(Windows::new()),
        net: Box::new(|| voice_fetch::winhttp(USER_AGENT)),
        folder,
        tell: Box::new(tell),
        wait: by_the_clock,
        state: Mutex::default(),
    });
    plex.clear();
}

pub fn get() -> Result<&'static Plex, String> {
    PLEX.get().ok_or_else(|| "One moment: he is still starting.".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice_fetch::tests::scratch;
    use crate::voice_fetch::{Hop, Transport};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    const AT: &str = "https://downloads.plex.tv/plex-media-server-new/1.43.7.11300-0123abcde/windows/Plex.exe";
    const INSTALLER: &[u8] = b"MZ an installer of Plex's, as far as this goes";

    fn sha1(bytes: &[u8]) -> String {
        sha1_of(bytes).unwrap()
    }

    fn listing(url: &str, checksum: &str) -> Vec<u8> {
        serde_json::json!({ "nas": {}, "computer": { "Linux": {}, "Windows": { "version": "1.43.7.11300-0123abcde", "releases": [
            { "build": "windows-x86", "url": "https://downloads.plex.tv/old.exe", "checksum": "0" },
            { "build": BUILD, "url": url, "checksum": checksum },
        ] } } })
        .to_string()
        .into_bytes()
    }

    /// Plex's servers, made up: what each address holds.
    #[derive(Clone, Default)]
    struct Net {
        holds: HashMap<String, Vec<u8>>,
        tells_length: bool,
        /// Waited for before each piece of an installer.
        gate: Option<Arc<Mutex<std::sync::mpsc::Receiver<()>>>>,
    }

    impl Transport for Net {
        fn get(&mut self, url: &str, body: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
            let all = self.holds.get(url).ok_or("the server answered 404")?;
            for piece in all.chunks(9) {
                if let Some(gate) = self.gate.as_ref().filter(|_| url == AT) {
                    let _ = gate.lock().unwrap().recv_timeout(Duration::from_secs(5));
                }
                body(piece)?;
            }
            Ok(Hop::Body)
        }

        fn length(&mut self, url: &str) -> Option<u64> {
            self.holds.get(url).filter(|_| self.tells_length).map(|all| all.len() as u64)
        }
    }

    /// A PC, made up; what was done to it, in order.
    struct Made {
        did: Mutex<Vec<String>>,
        installed: Mutex<bool>,
        version: &'static str,
        free: u64,
        signed: Result<(), String>,
        /// What happens as that is looked at.
        meanwhile: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        ends: Result<Option<u32>, String>,
        /// Whether a finished installer leaves a server.
        leaves: bool,
        answer: Mutex<Option<Answer>>,
        /// How many times it is asked before a server that runs answers.
        after: AtomicU32,
        running: Mutex<bool>,
        /// The installer starts it.
        starts: bool,
        file: PathBuf,
    }

    impl Made {
        fn new(name: &str) -> Self {
            Self {
                did: Mutex::default(),
                installed: Mutex::new(false),
                version: "1.43.6.11212",
                free: u64::MAX,
                signed: Ok(()),
                meanwhile: Mutex::default(),
                ends: Ok(Some(0)),
                leaves: true,
                answer: Mutex::new(None),
                after: AtomicU32::new(3),
                running: Mutex::new(false),
                starts: true,
                file: scratch(&format!("plex-{name}")).join("plex"),
            }
        }

        fn has(name: &str, answer: Option<Answer>) -> Self {
            let made = Self::new(name);
            *made.installed.lock().unwrap() = true;
            *made.running.lock().unwrap() = answer.is_some();
            *made.answer.lock().unwrap() = answer;
            made
        }

        fn note(&self, what: &str) {
            self.did.lock().unwrap().push(what.to_owned());
        }
    }

    impl Pc for Arc<Made> {
        fn installed(&self) -> Option<PathBuf> {
            self.installed.lock().unwrap().then(|| PathBuf::from(r"C:\Plex\Plex Media Server.exe"))
        }
        fn version(&self, _: &Path) -> Option<String> {
            Some(self.version.to_owned())
        }
        fn free(&self, _: &Path) -> Option<u64> {
            Some(self.free)
        }
        fn signed(&self, file: &Path) -> Result<(), String> {
            assert_eq!(fs::read(file).unwrap(), INSTALLER);
            self.note("looked who signed it");
            if let Some(happens) = self.meanwhile.lock().unwrap().take() {
                happens();
            }
            self.signed.clone()
        }
        fn install(&self, file: &Path) -> Result<Option<u32>, String> {
            assert!(fs::write(file, b"another").is_err() && fs::remove_file(file).is_err(), "somebody could change it");
            self.note("installed");
            if self.ends == Ok(Some(0)) {
                *self.installed.lock().unwrap() = self.leaves;
                *self.running.lock().unwrap() = self.starts;
                *self.answer.lock().unwrap() = Some(Answer { claimed: false });
            }
            self.ends.clone()
        }
        fn answers(&self) -> Option<Answer> {
            if !*self.running.lock().unwrap() {
                return None;
            }
            let left = self.after.load(Ordering::SeqCst);
            if left > 0 && self.did.lock().unwrap().iter().any(|d| d == "installed" || d == "started") {
                self.after.store(left - 1, Ordering::SeqCst);
                return None;
            }
            *self.answer.lock().unwrap()
        }
        fn running(&self, _: &Path) -> bool {
            *self.running.lock().unwrap()
        }
        fn start(&self, _: &Path) -> Result<(), String> {
            self.note("started");
            *self.running.lock().unwrap() = true;
            self.answer.lock().unwrap().get_or_insert(Answer { claimed: false });
            Ok(())
        }
        fn end(&self, _: &Path) -> Result<(), String> {
            self.note("ended");
            *self.running.lock().unwrap() = false;
            Ok(())
        }
        fn keep_in(&self) -> Result<(), String> {
            self.note("kept in");
            Ok(())
        }
    }

    /// A Plex on a made-up PC, and each status it told.
    fn plex(made: Made, net: Net) -> (&'static Plex, Arc<Made>, Arc<Mutex<Vec<Status>>>) {
        let (made, told) = (Arc::new(made), Arc::new(Mutex::new(Vec::new())));
        let heard = told.clone();
        let plex = Plex {
            pc: Box::new(made.clone()),
            net: Box::new(move || {
                let net = net.clone();
                Box::new(move || Ok(Box::new(net) as Box<dyn Transport>))
            }),
            folder: made.file.clone(),
            tell: Box::new(move |s| heard.lock().unwrap().push(s.clone())),
            wait: || {
                let mut waited = Duration::ZERO;
                Box::new(move || {
                    // As long as no answer takes on Windows, and a moment.
                    waited += Duration::from_millis(2500);
                    waited
                })
            },
            state: Mutex::default(),
        };
        (Box::leak(Box::new(plex)), made, told)
    }

    fn good() -> Net {
        let holds = [(LISTING.to_owned(), listing(AT, &sha1(INSTALLER))), (AT.to_owned(), INSTALLER.to_vec())];
        Net { holds: holds.into(), tells_length: true, gate: None }
    }

    fn at_its_end(plex: &Plex) -> Status {
        for _ in 0..500 {
            let s = plex.status();
            if s.stage == Stage::Rest {
                return s;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("it didn't end: {:?}", plex.status());
    }

    fn did(made: &Made) -> Vec<String> {
        made.did.lock().unwrap().clone()
    }

    #[test]
    fn it_is_fetched_checked_and_put_in_and_waited_for() {
        let (plex, made, told) = plex(Made::new("all"), good());
        assert_eq!(plex.status(), Status::default());
        assert!(plex.install().unwrap_err().contains("asked"), "nothing is fetched that wasn't shown");
        let offer = plex.look().unwrap();
        assert_eq!((offer.version.as_str(), offer.size), ("1.43.7.11300", INSTALLER.len() as u64));
        assert_eq!(plex.install().unwrap().stage, Stage::Fetching);
        let end = at_its_end(plex);
        assert_eq!((end.installed, end.failed), (true, None));
        assert_eq!(did(&made), ["looked who signed it", "kept in", "installed"]);
        let mut stages: Vec<_> = told.lock().unwrap().iter().map(|s| s.stage).collect();
        stages.dedup();
        assert_eq!(stages, [Stage::Installing, Stage::Starting, Stage::Rest]);
        assert!(!made.file.exists(), "a hundred megabytes left behind");
    }

    #[test]
    fn a_newer_one_goes_over_the_one_there_and_its_settings_stay() {
        let (plex, made, _) = plex(Made::has("newer", Some(Answer { claimed: true })), good());
        plex.look().unwrap();
        plex.install().unwrap();
        assert_eq!(at_its_end(plex).failed, None);
        assert_eq!(did(&made), ["looked who signed it", "installed"]);
    }

    #[test]
    fn nothing_is_fetched_when_plex_lists_no_newer() {
        for mine in ["1.43.7.11300", "1.43.10.1", "1.44.0.1"] {
            let (plex, ..) = plex(Made { version: mine, ..Made::has("same", None) }, good());
            assert!(plex.look().unwrap_err().contains("at 1.43.7.11300, and you have that"), "{mine}");
            assert!(plex.install().is_err());
        }
        let (plex, ..) = plex(Made { version: "1.43.6.99999", ..Made::has("older", None) }, good());
        assert!(plex.look().is_ok());
    }

    /// What isn't what Plex lists, or isn't signed by Plex, is never run.
    #[test]
    fn nothing_that_isnt_plexs_is_run() {
        let with = |held: Vec<u8>, tells_length: bool| {
            let mut net = Net { tells_length, ..good() };
            net.holds.insert(AT.to_owned(), held);
            net
        };
        let mut longer = INSTALLER.to_vec();
        longer.push(0);
        let mut other = INSTALLER.to_vec();
        other[5] ^= 1;
        let isnt = "what came isn't what Plex says it is, so it wasn't run";
        for (name, net) in [("other", with(other, true)), ("longer", with(longer.clone(), false)), ("shorter", with(INSTALLER[..20].to_vec(), false))] {
            let (plex, made, _) = plex(Made::new(name), net);
            plex.look().unwrap();
            plex.install().unwrap();
            assert_eq!(at_its_end(plex).failed, Some(format!("Couldn't install Plex: {isnt}.")), "{name}");
            assert!(did(&made).is_empty() && !made.file.exists(), "{name}");
        }
        // It grew, or was cut short, after Plex said how big it is.
        for (name, size) in [("grew", INSTALLER.len() as u64 - 1), ("cut", INSTALLER.len() as u64 + 1)] {
            let (plex, made, _) = plex(Made::new(name), good());
            plex.look().unwrap();
            plex.state().offer.as_mut().unwrap().size = size;
            plex.install().unwrap();
            assert!(at_its_end(plex).failed.unwrap().contains(isnt), "{name}");
            assert!(did(&made).is_empty());
        }
        let (plex, made, _) = plex(Made { signed: Err("what came is signed by \"Another\", not by Plex, so it wasn't run".into()), ..Made::new("signer") }, good());
        plex.look().unwrap();
        plex.install().unwrap();
        assert_eq!(at_its_end(plex).failed.unwrap(), "Couldn't install Plex: what came is signed by \"Another\", not by Plex, so it wasn't run.");
        assert_eq!(did(&made), ["looked who signed it"]);
    }

    #[test]
    fn only_plexs_own_servers_are_asked() {
        let hash = "302c7f700b5bc597f50d8fd7d967e25dd2628bb5";
        assert_eq!(offer_of(&listing(AT, &hash.to_uppercase())).unwrap().sha1, hash);
        for bad in ["http://downloads.plex.tv/a.exe", "https://plex.tv.example/a.exe", "https://notplex.tv/a.exe", "https://x@downloads.plex.tv/a.exe",
                    "https://evil.example/downloads.plex.tv/a.exe", "https://evil.example\\.plex.tv/a.exe", ""] {
            assert_eq!(offer_of(&listing(bad, hash)), None, "{bad}");
        }
        for bad in ["", "302c", &format!("{hash}0"), "z02c7f700b5bc597f50d8fd7d967e25dd2628bb5"] {
            assert_eq!(offer_of(&listing(AT, bad)), None, "{bad}");
        }
        assert_eq!(offer_of(b"<html>"), None);
        assert_eq!(offer_of(&String::from_utf8(listing(AT, hash)).unwrap().replace(BUILD, "windows-arm64").into_bytes()), None);
        assert_eq!(offer_of(&String::from_utf8(listing(AT, hash)).unwrap().replace("\"1.43.7.11300-0123abcde\"", "\"new\"").into_bytes()), None);
    }

    #[test]
    fn what_came_of_it_is_said_in_a_sentence() {
        for (name, ends, why) in [
            ("no", Ok(None), "Windows wasn't told yes, so nothing was installed."),
            ("cancelled", Ok(Some(2)), "Windows wasn't told yes, so nothing was installed."),
            ("midway", Ok(Some(5)), "its installer ended with 5. Plex's own page has it, to run by hand."),
            ("code", Ok(Some(8)), "its installer ended with 8. Plex's own page has it, to run by hand."),
            ("windows", Err("Windows wouldn't start its installer (no). Plex's own page has it, to run by hand".to_owned()), "Windows wouldn't start its installer (no). Plex's own page has it, to run by hand."),
        ] {
            let (plex, made, _) = plex(Made { ends, ..Made::new(name) }, good());
            plex.look().unwrap();
            plex.install().unwrap();
            assert_eq!(at_its_end(plex).failed.unwrap(), format!("Couldn't install Plex: {why}"));
            assert!(!made.file.exists());
        }
        let (gone, ..) = plex(Made { leaves: false, ..Made::new("gone") }, good());
        gone.look().unwrap();
        gone.install().unwrap();
        assert!(at_its_end(gone).failed.unwrap().contains("it isn't there"));
        let (full, made, _) = plex(Made { free: 900_000_000, ..Made::new("full") }, good());
        full.look().unwrap();
        full.install().unwrap();
        assert_eq!(at_its_end(full).failed.unwrap(), "Couldn't install Plex: it needs 1.0 GB free, and there is 0.9.");
        assert!(did(&made).is_empty());
        let (away, ..) = plex(Made::new("away"), Net::default());
        assert_eq!(away.look().unwrap_err(), "Couldn't ask Plex for its server: Plex gave no answer Fritz could use. It may be having trouble.");
        assert_eq!(said("No", "couldn't connect to the server (is this PC online?)"), "No: Plex can't be reached. Is this PC online?");
        assert_eq!(said("No", "the download stopped: the connection was dropped"), "No: the connection to Plex broke off.");
    }

    #[test]
    fn a_fetch_can_be_stopped_and_an_installer_cant() {
        let (go, gate) = std::sync::mpsc::channel();
        let (plex, made, _) = plex(Made::new("stop"), Net { gate: Some(Arc::new(Mutex::new(gate))), ..good() });
        plex.look().unwrap();
        plex.install().unwrap();
        assert!(plex.look().is_err() && plex.install().is_err() && plex.start().is_err(), "one thing at a time");
        plex.stop();
        go.send(()).unwrap();
        let end = at_its_end(plex);
        assert_eq!((end.failed, end.installed), (None, false));
        assert!(did(&made).is_empty() && !made.file.exists());
        plex.state().stage = Stage::Installing;
        plex.stop();
        assert!(!plex.state().stopping);
    }

    /// All of it is here and is being checked: it isn't put in.
    #[test]
    fn a_stop_as_it_is_checked_is_a_stop() {
        let (plex, made, _) = plex(Made::new("late"), good());
        *made.meanwhile.lock().unwrap() = Some(Box::new(|| drop(plex.stop())));
        plex.look().unwrap();
        plex.install().unwrap();
        let end = at_its_end(plex);
        assert_eq!((end.failed, end.installed), (None, false));
        assert_eq!(did(&made), ["looked who signed it"]);
        assert!(!made.file.exists());
    }

    /// Without an owner it is started anew, which opens the page to claim it
    /// on; one that has an owner is never ended.
    #[test]
    fn it_is_started_anew_only_while_nobody_owns_it() {
        let run = |made: Made| {
            let (plex, made, _) = plex(made, Net::default());
            plex.start().map(|_| (at_its_end(plex).failed, did(&made)))
        };
        let list = |all: &[&str]| all.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(run(Made::has("free", Some(Answer { claimed: false }))), Ok((None, list(&["ended", "kept in", "started"]))));
        assert_eq!(run(Made::has("owned", Some(Answer { claimed: true }))), Ok((None, list(&[]))));
        assert_eq!(run(Made::has("away", None)), Ok((None, list(&["kept in", "started"]))));
        // It runs, and hasn't come to answering.
        let slow = Made { running: Mutex::new(true), ..Made::has("slow", None) };
        assert_eq!(run(slow), Ok((Some(NOT_YET.to_owned()), list(&[]))));
        assert_eq!(run(Made::new("none")), Err(NOT_HERE.to_owned()));
    }

    /// However long each look at it takes.
    #[test]
    fn it_is_waited_for_by_the_clock() {
        let made = Made { running: Mutex::new(true), after: AtomicU32::new(u32::MAX), ..Made::has("clock", None) };
        let (plex, made, _) = plex(made, Net::default());
        made.note("started");
        plex.start().unwrap();
        assert_eq!(at_its_end(plex).failed.as_deref(), Some(NOT_YET));
        assert_eq!(u32::MAX - made.after.load(Ordering::SeqCst), 1 + 60, "asked first, and then for two and a half minutes");
        let mut wait = by_the_clock();
        let (one, two) = (wait(), wait());
        assert!(one >= MOMENT && two >= one + MOMENT && two < Duration::from_secs(30), "{one:?} {two:?}");
    }

    /// An installer that doesn't start it: Fritz does, after half a minute.
    #[test]
    fn one_that_was_put_in_and_doesnt_run_is_started() {
        let (plex, made, _) = plex(Made { starts: false, ..Made::new("nudge") }, good());
        plex.look().unwrap();
        plex.install().unwrap();
        assert_eq!(at_its_end(plex).failed, None);
        assert_eq!(did(&made).last().unwrap(), "started");
    }

    /// The names the page reads.
    #[test]
    fn the_statuses_are_the_pages() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["plexServerSamples"];
        let (got, size) = (96_201_688, 96_201_688);
        let status = |installed, stage, got, size| Status { installed, stage, got, size, failed: None };
        let failed = Some("Couldn't install Plex: Windows wasn't told yes, so nothing was installed.".to_owned());
        for (name, is) in [
            ("none", Status::default()),
            ("fetching", status(false, Stage::Fetching, 34_603_008, size)),
            ("installing", status(false, Stage::Installing, got, size)),
            ("starting", status(true, Stage::Starting, got, size)),
            ("failed", Status { failed, ..status(false, Stage::Rest, got, size) }),
            ("here", status(true, Stage::Rest, 0, 0)),
        ] {
            assert_eq!(serde_json::to_value(is).unwrap(), samples[name], "{name}");
        }
        let offer = Offer { version: "1.43.6.11212".into(), size, url: AT.into(), sha1: String::new() };
        assert_eq!(serde_json::to_value(offer).unwrap(), fixture["plexOffer"]);
    }

    // ── Windows itself ──

    #[test]
    fn windows_own_hash_is_sha1() {
        assert_eq!(sha1(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(sha1(b""), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    }

    /// Windows' own programs are signed by Microsoft; this test's by nobody.
    #[test]
    fn a_file_is_plexs_only_if_plex_signed_it() {
        let windows = Windows::new();
        let edge = PathBuf::from(std::env::var_os("ProgramFiles(x86)").unwrap()).join(r"Microsoft\Edge\Application\msedge.exe");
        if edge.is_file() {
            assert_eq!(signer(&edge).unwrap(), "Microsoft Corporation");
            assert!(windows.signed(&edge).unwrap_err().contains("signed by \"Microsoft Corporation\", not by Plex"));
        }
        let unsigned = std::env::current_exe().unwrap();
        assert!(windows.signed(&unsigned).unwrap_err().contains("doesn't find it whole and signed"));
        assert!(windows.signed(Path::new(r"C:\there is none.exe")).is_err());
    }

    /// Plex's own installer, where FRITZ_PLEX_SETUP says one is: whole it is
    /// Plex's, and with a byte of it changed it is nobody's.
    #[test]
    #[ignore = "needs an installer of Plex's (FRITZ_PLEX_SETUP)"]
    fn plexs_own_installer_is_plexs() {
        let real = PathBuf::from(std::env::var_os("FRITZ_PLEX_SETUP").expect("FRITZ_PLEX_SETUP"));
        let windows = Windows::new();
        windows.signed(&real).unwrap();
        println!("SHA-1 {}", sha1_of(&held(&real).unwrap()).unwrap());
        let mut bytes = fs::read(&real).unwrap();
        let middle = bytes.len() / 2;
        bytes[middle] ^= 1;
        let changed = scratch("plex-changed").join("setup.exe");
        fs::create_dir_all(changed.parent().unwrap()).unwrap();
        fs::write(&changed, bytes).unwrap();
        assert!(windows.signed(&changed).is_err());
    }

    /// The PC this runs on, but for its Plex being an old one.
    struct Older(Windows);

    impl Pc for Older {
        fn installed(&self) -> Option<PathBuf> {
            self.0.installed()
        }
        fn version(&self, _: &Path) -> Option<String> {
            Some("1.0.0.1".to_owned())
        }
        fn free(&self, at: &Path) -> Option<u64> {
            self.0.free(at)
        }
        fn signed(&self, file: &Path) -> Result<(), String> {
            self.0.signed(file)
        }
        fn install(&self, file: &Path) -> Result<Option<u32>, String> {
            let ended = self.0.install(file);
            println!("the installer ended with {ended:?}");
            ended
        }
        fn answers(&self) -> Option<Answer> {
            self.0.answers()
        }
        fn running(&self, program: &Path) -> bool {
            self.0.running(program)
        }
        fn start(&self, program: &Path) -> Result<(), String> {
            println!("started here");
            self.0.start(program)
        }
        fn end(&self, _: &Path) -> Result<(), String> {
            unreachable!("one that has an owner")
        }
        fn keep_in(&self) -> Result<(), String> {
            unreachable!("one that was there")
        }
    }

    /// Plex's newest, fetched from Plex and put over the one on this PC, for
    /// real: it stops and starts again, and Windows asks. FRITZ_PLEX_OVER=yes
    #[test]
    #[ignore = "installs Plex on this PC"]
    fn plexs_newest_goes_over_the_one_on_this_pc() {
        assert_eq!(std::env::var("FRITZ_PLEX_OVER").as_deref(), Ok("yes"));
        let since = std::time::Instant::now();
        let plex: &'static Plex = Box::leak(Box::new(Plex {
            pc: Box::new(Older(Windows::new())),
            net: Box::new(|| crate::voice_fetch::winhttp(USER_AGENT)),
            folder: scratch("plex-over").join("plex"),
            tell: Box::new(move |s| {
                if s.stage != Stage::Fetching || s.got >> 20 == s.size >> 20 {
                    println!("{:6.1} s  {:?} {} of {}, {:?}", since.elapsed().as_secs_f64(), s.stage, s.got, s.size, s.failed);
                }
            }),
            wait: by_the_clock,
            state: Mutex::default(),
        }));
        println!("{:?}, and it answers: {:?}", plex.look().unwrap().version, plex.pc.answers());
        plex.install().unwrap();
        while plex.state().stage != Stage::Rest {
            std::thread::sleep(MOMENT);
        }
        let end = plex.status();
        println!("{:6.1} s  it answers: {:?}", since.elapsed().as_secs_f64(), plex.pc.answers());
        assert_eq!((end.failed, end.installed), (None, true));
        assert!(!plex.folder.exists());
    }

    #[test]
    fn a_program_is_run_to_its_end() {
        let cmd = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join(r"System32\cmd.exe");
        assert_eq!(run_to_its_end(&cmd, "/d /c exit 5"), Ok(Some(5)));
        assert_eq!(run_to_its_end(&cmd, "/d /c exit 0"), Ok(Some(0)));
        assert!(run_to_its_end(Path::new(r"C:\there is none.exe"), "").unwrap_err().contains("wouldn't start"));
        let its = file_version(&cmd).unwrap();
        assert!(numbers(&its).len() == 4 && numbers(&its) > vec![6, 1], "{its}");
        assert_eq!(file_version(Path::new(r"C:\there is none.exe")), None);
    }

    /// What runs from a folder is ended, and nothing else.
    #[test]
    fn only_what_runs_from_its_folder_is_ended() {
        let at = scratch("plex-run");
        let (here, there) = (at.join("Plex"), at.join("Other"));
        let ping = PathBuf::from(std::env::var_os("SystemRoot").unwrap()).join(r"System32\PING.EXE");
        let mut all: Vec<_> = [here.join(PROGRAM), here.join("Plex Tuner Service.exe"), there.join(PROGRAM)]
            .iter()
            .map(|to| {
                fs::create_dir_all(to.parent().unwrap()).unwrap();
                fs::copy(&ping, to).unwrap();
                std::process::Command::new(to).args(["-n", "60", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap()
            })
            .collect();
        let windows = Windows::new();
        let program = PathBuf::from(here.join(PROGRAM).to_str().unwrap().to_uppercase());
        assert!(windows.running(&program));
        windows.end(&program).unwrap();
        assert!(!windows.running(&program));
        let mut other = all.pop().unwrap();
        for mut one in all {
            assert_eq!(one.wait().unwrap().code(), Some(0), "ended by this");
        }
        assert_eq!(other.try_wait().unwrap(), None, "another folder's goes on");
        other.kill().unwrap();
        other.wait().unwrap();
    }

    #[test]
    fn it_is_found_where_its_installer_says_and_kept_in_unless_it_was_somebodys() {
        use windows::core::HSTRING;
        use windows::Win32::System::Registry::{RegDeleteTreeW, RegGetValueW, RegSetKeyValueW, HKEY_CURRENT_USER, REG_SZ, RRF_RT_REG_DWORD};
        const PLACE: &str = r"Software\com.divora.fritz.test-plex";
        /// Gone however the test ends.
        struct Gone;
        impl Drop for Gone {
            fn drop(&mut self) {
                // SAFETY: a key of this test's own.
                let _ = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, &HSTRING::from(PLACE)) };
            }
        }
        let _gone = Gone;
        drop(Gone);
        let text = |key: &str, name: &str, value: &str| {
            let wide: Vec<u16> = value.encode_utf16().chain([0]).collect();
            // SAFETY: the text outlives the call; its size is in bytes.
            unsafe {
                RegSetKeyValueW(HKEY_CURRENT_USER, &HSTRING::from(key), &HSTRING::from(name), REG_SZ.0, Some(wide.as_ptr().cast()), size_of_val(wide.as_slice()) as u32)
            }
            .ok()
            .unwrap();
        };
        let number = |key: &str, name: &str| {
            let (mut value, mut size) = (7u32, 4u32);
            // SAFETY: four bytes, as asked.
            let r = unsafe {
                RegGetValueW(HKEY_CURRENT_USER, &HSTRING::from(key), &HSTRING::from(name), RRF_RT_REG_DWORD, None, Some((&raw mut value).cast()), Some(&mut size))
            };
            r.is_ok().then_some(value)
        };
        let pc = |settings: &str| Windows {
            machine: || HKEY_CURRENT_USER,
            places: [r"Software\com.divora.fritz.test-plex\none", r"Software\com.divora.fritz.test-plex\machine"],
            settings: format!(r"{PLACE}\{settings}"),
        };
        let folder = scratch("plex-found").join("Plex");
        assert_eq!(pc("new").installed(), None);
        text(&format!(r"{PLACE}\machine"), "InstallFolder", folder.to_str().unwrap());
        assert_eq!(pc("new").installed(), None, "it says so, and isn't there");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join(PROGRAM), b"").unwrap();
        assert_eq!(pc("new").installed(), Some(folder.join(PROGRAM)));

        pc("new").keep_in().unwrap();
        let new = format!(r"{PLACE}\new");
        assert_eq!(REACHED_FROM_OUTSIDE.map(|name| number(&new, name)), [Some(0), Some(0)]);
        // Somebody chose: only the other is written.
        let chose = format!(r"{PLACE}\chose");
        text(&chose, REACHED_FROM_OUTSIDE[1], "theirs");
        pc("chose").keep_in().unwrap();
        assert_eq!(REACHED_FROM_OUTSIDE.map(|name| number(&chose, name)), [Some(0), None]);
        // It has, or had, an owner: theirs to say.
        let owned = format!(r"{PLACE}\owned");
        text(&owned, OWNED, "not read");
        pc("owned").keep_in().unwrap();
        assert_eq!(REACHED_FROM_OUTSIDE.map(|name| number(&owned, name)), [None, None]);
    }

    #[test]
    fn a_server_is_one_that_says_who_it_is() {
        use std::io::{Read, Write};
        let ask = |answer: &'static str| {
            let door = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
            let at = door.local_addr().unwrap();
            let served = std::thread::spawn(move || {
                let mut to = door.accept().unwrap().0;
                let mut asked = [0u8; 512];
                let n = to.read(&mut asked).unwrap();
                to.write_all(answer.as_bytes()).unwrap();
                String::from_utf8_lossy(&asked[..n]).into_owned()
            });
            let said = identity(at);
            assert!(served.join().unwrap().starts_with("GET /identity HTTP/1.1\r\n"));
            said
        };
        let free = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n{\"MediaContainer\":{\"size\":0,\"claimed\":false,\"machineIdentifier\":\"a\",\"version\":\"1.43.6.1-a\"}}";
        assert_eq!(ask(free), Some(Answer { claimed: false }));
        let owned = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4e\r\n{\"MediaContainer\":{\"size\":0,\"claimed\":true,\"machineIdentifier\":\"a\"}}\r\n0\r\n\r\n";
        assert_eq!(ask(owned), Some(Answer { claimed: true }));
        for other in ["HTTP/1.1 503 Service Unavailable\r\n\r\n{\"MediaContainer\":{\"machineIdentifier\":\"a\"}}", "HTTP/1.1 200 OK\r\n\r\n<html>", "HTTP/1.1 200 OK\r\n\r\n{}", ""] {
            assert_eq!(ask(other), None, "{other}");
        }
        let nobody = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap().local_addr().unwrap();
        assert_eq!(identity(nobody), None);
    }
}
