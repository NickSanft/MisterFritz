//! The box the cinema runs in (plan 29, C18), and the web server at its door
//! (C21): the kind Windows makes for Store apps, an *app container*, which
//! needs no administrator.
//!
//! What runs in it can open the folders it is given to read, and nothing
//! else of the owner's: not their home, not his memory, not their films. It
//! can neither look into another program nor end one. What it starts is in
//! the box with it, and there is only so much of that at once. It has no
//! network: no internet, nothing else at home, and no other program of this
//! PC. C17 of the plan tried each of these. One that is let call out
//! ([`Boxed::calls_out`]) has the internet and with it this home's network,
//! but still no other program of this PC.
//!
//! Nor does it see the owner's screen, their windows, their keys or their
//! clipboard, which a box by itself leaves open (C25). It is started as
//! nobody who has signed in to Windows here ([`not_signed_in`]), and has its
//! windows where nobody looks ([`elsewhere`]).
//!
//! What it can still read is what Windows shows every Store app: its own
//! files, the names of what is installed, and much of the registry, with the
//! environment variables the owner has set for good. A key is no safer there
//! than on the desktop. There is a kind of box without the registry, but
//! neither Python nor Caddy runs in it (tried in C25): Windows itself looks
//! there as it loads the one's libraries, and the other's sockets.
//!
//! - **Its doors are handed in.** Windows also keeps this PC's own programs
//!   from reaching what listens in such a box. A socket that listened before
//!   it was handed in is reached all the same, so the desk opens them
//!   ([`hand_in`]).
//! - **Two boxes meet at a file.** A socket whose address is one
//!   ([`listen_at`]) can be called from a box that may write to that file.
//! - **It is in its job from the first** (`PROC_THREAD_ATTRIBUTE_JOB_LIST`),
//!   and gets two handles, its input and its output, and the sockets it is
//!   started with, whatever else the desk has open.
//! - **What is left on the PC:** the folders it reads say so, by the box's
//!   own number, for as long as they are there. Windows' record of the box
//!   goes each time it ends, and with it the folder Windows makes it for its
//!   temporary files, which is all it can write to but what it is given to
//!   ([`Boxed::writes`]).

use std::ffi::{c_void, OsStr, OsString};
use std::io::{self, PipeWriter};
use std::net::TcpListener;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, AsRawSocket, FromRawHandle, FromRawSocket, OwnedHandle, OwnedSocket, RawSocket};
use std::path::Path;
use std::sync::{OnceLock, PoisonError};
use std::time::Duration;

use windows::core::{HSTRING, PWSTR};
use windows::Win32::Foundation::{
    LocalFree, SetHandleInformation, ERROR_ALREADY_EXISTS, HANDLE, HANDLE_FLAG_INHERIT, HLOCAL, WIN32_ERROR,
};
use windows::Win32::Networking::WinSock::{
    bind, listen, WSADuplicateSocketW, WSAGetLastError, WSASocketW, ADDRESS_FAMILY, AF_UNIX, SOCKADDR_UN, SOCKET, SOCK_STREAM,
    WSAPROTOCOL_INFOW, WSA_FLAG_NO_HANDLE_INHERIT, WSA_FLAG_OVERLAPPED,
};
use windows::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, GetNamedSecurityInfoW, SetEntriesInAclW,
    SetNamedSecurityInfoW, EXPLICIT_ACCESS_W, GRANT_ACCESS, SDDL_REVISION_1, SE_FILE_OBJECT, TRUSTEE_IS_SID, TRUSTEE_W,
};
use windows::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeleteAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows::Win32::Security::{
    CreateRestrictedToken, CreateWellKnownSid, EqualSid, FreeSid, GetAce, GetSecurityDescriptorDacl, GetTokenInformation,
    IsWellKnownSid, SetTokenInformation, TokenDefaultDacl, TokenGroups, TokenUser, WinBuiltinAdministratorsSid,
    WinCapabilityInternetClientSid, ACCESS_ALLOWED_ACE, ACL, CONTAINER_INHERIT_ACE, DACL_SECURITY_INFORMATION,
    DISABLE_MAX_PRIVILEGE, INHERIT_ONLY_ACE, OBJECT_INHERIT_ACE, PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES,
    SECURITY_CAPABILITIES, SECURITY_MAX_SID_SIZE, SID_AND_ATTRIBUTES, TOKEN_ADJUST_DEFAULT, TOKEN_ASSIGN_PRIMARY,
    TOKEN_DEFAULT_DACL, TOKEN_DUPLICATE, TOKEN_GROUPS, TOKEN_INFORMATION_CLASS, TOKEN_QUERY, TOKEN_USER,
};
use windows::Win32::Storage::FileSystem::{DELETE, FILE_GENERIC_EXECUTE, FILE_GENERIC_READ, FILE_GENERIC_WRITE};
use windows::Win32::System::StationsAndDesktops::{
    CreateDesktopW, CreateWindowStationW, GetProcessWindowStation, GetUserObjectInformationW, SetProcessWindowStation,
    DESKTOP_CONTROL_FLAGS, UOI_NAME,
};
use windows::Win32::System::SystemServices::{MAXIMUM_ALLOWED, SE_GROUP_LOGON_ID};
use windows::Win32::System::Threading::{
    CreateProcessAsUserW, DeleteProcThreadAttributeList, GetCurrentProcess, GetExitCodeProcess, InitializeProcThreadAttributeList,
    OpenProcessToken, UpdateProcThreadAttribute, WaitForSingleObject, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT,
    EXTENDED_STARTUPINFO_PRESENT, INFINITE, LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST, PROC_THREAD_ATTRIBUTE_JOB_LIST, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
    STARTF_USESTDHANDLES, STARTUPINFOEXW,
};

use crate::brain_host::{Begun, Job, STARTING};

/// A box by its name: Windows makes the same number of the same name on every
/// PC, so what was opened to it once is open to it again.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Name(pub(crate) &'static str);

/// Its number, as Windows gives it.
struct Sid(PSID);

impl Drop for Sid {
    fn drop(&mut self) {
        // SAFETY: Windows allocated it for us, and it is freed once.
        unsafe { FreeSid(self.0) };
    }
}

/// Windows' record of a box, for as long as this is kept, and the folder that
/// is the box's own.
struct Known(Name);

/// How often its folder is tried, and how long is between: what ran in it has
/// been ended, and Windows takes a moment to let go of its files.
const TRIES: u32 = 20;
const BETWEEN: Duration = Duration::from_millis(100);

impl Drop for Known {
    fn drop(&mut self) {
        let name = HSTRING::from(self.0 .0);
        for left in (0..TRIES).rev() {
            // SAFETY: the string outlives the call.
            match unsafe { DeleteAppContainerProfile(&name) } {
                Ok(()) => return,
                Err(e) if left == 0 => tracing::warn!(error = %e, "something of the cinema's box is left"),
                Err(_) => std::thread::sleep(BETWEEN),
            }
        }
    }
}

impl Name {
    /// Have no such box, nor what is in it: one that never came to its own
    /// end, as when the PC lost its power, leaves it all.
    pub(crate) fn forget(self) {
        drop(Known(self));
    }

    /// Have Windows know the box, as it must before anything runs in it.
    fn made(self) -> windows::core::Result<(Known, Sid)> {
        let name = HSTRING::from(self.0);
        let shown = HSTRING::from("Mister Fritz's cinema");
        // SAFETY: the strings outlive both calls.
        unsafe {
            match CreateAppContainerProfile(&name, &shown, &shown, None) {
                Err(e) if e.code() == ERROR_ALREADY_EXISTS.to_hresult() => DeriveAppContainerSidFromAppContainerName(&name),
                made => made,
            }
        }
        .map(|sid| (Known(self), Sid(sid)))
    }
}

/// Memory of Windows' own, given back once.
struct Local(*mut c_void);

impl Drop for Local {
    fn drop(&mut self) {
        // SAFETY: it came from LocalAlloc, by the function that filled it in.
        unsafe { LocalFree(Some(HLOCAL(self.0))) };
    }
}

const READS: u32 = FILE_GENERIC_READ.0 | FILE_GENERIC_EXECUTE.0;
const WRITES: u32 = READS | FILE_GENERIC_WRITE.0 | DELETE.0;

/// Whether `acl` lets `sid` do `what` with the folder it is of, and with all
/// that is made in it.
///
/// # Safety
/// `acl` is null or a whole access list, and `sid` a whole number.
unsafe fn may(acl: *const ACL, sid: PSID, what: u32) -> bool {
    // A folder with no list at all is open to everybody but a box.
    if acl.is_null() {
        return false;
    }
    let to_all = (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE).0 as u8;
    (0..u32::from((*acl).AceCount)).any(|n| {
        let mut entry = std::ptr::null_mut();
        if GetAce(acl, n, &mut entry).is_err() {
            return false;
        }
        let ace = &*entry.cast::<ACCESS_ALLOWED_ACE>();
        const ALLOWED: u8 = 0; // ACCESS_ALLOWED_ACE_TYPE: the one with this shape
        ace.Header.AceType == ALLOWED
            && ace.Header.AceFlags & to_all == to_all
            && ace.Header.AceFlags & INHERIT_ONLY_ACE.0 as u8 == 0
            && ace.Mask & what == what
            && EqualSid(PSID(std::ptr::from_ref(&ace.SidStart).cast_mut().cast()), sid).is_ok()
    })
}

/// Let the box do `what` with `folder` and all that is in it, now and later.
/// One that may already isn't touched: the first time goes through every file.
fn let_in(folder: &Path, sid: &Sid, what: u32) -> windows::core::Result<()> {
    let path = HSTRING::from(folder.as_os_str());
    let (mut acl, mut whole) = (std::ptr::null_mut::<ACL>(), PSECURITY_DESCRIPTOR::default());
    // SAFETY: both are filled in by the call; `acl` points into `whole`,
    // which is given back as this function ends.
    let read = unsafe {
        GetNamedSecurityInfoW(&path, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, None, None, Some(&mut acl), None, &mut whole)
    };
    read.ok()?;
    let _whole = Local(whole.0);
    // SAFETY: Windows filled the list in just now, and `sid` is live.
    if unsafe { may(acl, sid.0, what) } {
        return Ok(());
    }
    let entry = EXPLICIT_ACCESS_W {
        grfAccessPermissions: what,
        grfAccessMode: GRANT_ACCESS,
        grfInheritance: OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
        // By its number: the pointer is read as one, not as a name.
        Trustee: TRUSTEE_W { TrusteeForm: TRUSTEE_IS_SID, ptstrName: PWSTR(sid.0 .0.cast()), ..Default::default() },
    };
    let mut with = std::ptr::null_mut::<ACL>();
    // SAFETY: `entry`, `acl` and `sid` are live for the calls; the new list
    // is Windows' allocation, given back once.
    unsafe {
        SetEntriesInAclW(Some(&[entry]), Some(acl), &mut with).ok()?;
        let _with = Local(with.cast());
        SetNamedSecurityInfoW(&path, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, None, None, Some(with), None).ok()
    }
}

/// `args` as one command line, each as the C runtime reads it back.
fn command_line(program: &Path, args: &[OsString]) -> Vec<u16> {
    let mut line = Vec::new();
    for arg in std::iter::once(program.as_os_str()).chain(args.iter().map(OsString::as_os_str)) {
        if !line.is_empty() {
            line.push(u16::from(b' '));
        }
        line.push(u16::from(b'"'));
        let mut slashes = 0;
        for unit in arg.encode_wide() {
            if unit == u16::from(b'"') {
                line.extend(std::iter::repeat_n(u16::from(b'\\'), slashes + 1));
            }
            slashes = if unit == u16::from(b'\\') { slashes + 1 } else { 0 };
            line.push(unit);
        }
        line.extend(std::iter::repeat_n(u16::from(b'\\'), slashes));
        line.push(u16::from(b'"'));
    }
    line.push(0);
    line
}

/// `env` as a new process takes it.
fn block(env: &[(OsString, OsString)]) -> Vec<u16> {
    let mut block: Vec<u16> = Vec::new();
    for (name, value) in env {
        block.extend(name.encode_wide().chain([u16::from(b'=')]).chain(value.encode_wide()).chain([0]));
    }
    block.push(0);
    block
}

/// What a new process is started with besides its command.
struct Attributes(Vec<usize>);

impl Attributes {
    fn new(count: u32) -> windows::core::Result<Self> {
        let mut size = 0;
        // SAFETY: asked for its size alone, it writes nothing else, and says
        // so by failing.
        let _ = unsafe { InitializeProcThreadAttributeList(None, count, None, &mut size) };
        let mut list = Self(vec![0; size.div_ceil(size_of::<usize>())]);
        // SAFETY: the list is as large as Windows asked for, and aligned.
        unsafe { InitializeProcThreadAttributeList(Some(list.list()), count, None, &mut size)? };
        Ok(list)
    }

    fn list(&mut self) -> LPPROC_THREAD_ATTRIBUTE_LIST {
        LPPROC_THREAD_ATTRIBUTE_LIST(self.0.as_mut_ptr().cast())
    }

    /// # Safety
    /// `value` stays where it is, unchanged, until the list is dropped.
    unsafe fn set<T>(&mut self, attribute: u32, value: &[T]) -> windows::core::Result<()> {
        UpdateProcThreadAttribute(self.list(), 0, attribute as usize, Some(value.as_ptr().cast()), size_of_val(value), None, None)
    }
}

impl Drop for Attributes {
    fn drop(&mut self) {
        // SAFETY: it was initialized in `new`, and is freed once.
        unsafe { DeleteProcThreadAttributeList(self.list()) };
    }
}

fn handle(of: &impl AsRawHandle) -> HANDLE {
    HANDLE(of.as_raw_handle())
}

/// What runs in the box: its number among Windows' processes, by which its
/// doors are handed to it, and its input.
pub(crate) struct Inside {
    pub(crate) pid: u32,
    pub(crate) input: PipeWriter,
}

/// What one sees of this PC's environment: where Windows is, and what Windows
/// itself wants to know to start anything in a box.
pub(crate) fn environment() -> Vec<(OsString, OsString)> {
    ["SYSTEMROOT", "LOCALAPPDATA"].iter().filter_map(|name| Some(((*name).into(), std::env::var_os(name)?))).collect()
}

/// A program in its box, and what it is let have there.
pub(crate) struct Boxed<'a> {
    pub(crate) name: Name,
    pub(crate) program: &'a Path,
    pub(crate) args: &'a [OsString],
    pub(crate) env: &'a [(OsString, OsString)],
    /// All of the owner's it can read.
    pub(crate) reads: &'a [&'a Path],
    /// And what it can write to, besides.
    pub(crate) writes: &'a [&'a Path],
    /// No more processes than this at once, itself among them.
    pub(crate) most: u32,
    /// No more memory than this, in bytes, for them all.
    pub(crate) memory: Option<usize>,
    /// Nor than this for each: one that runs away takes nothing from the rest.
    pub(crate) each: Option<usize>,
    pub(crate) calls_out: bool,
    /// Sockets it has from the first, by the numbers they have here.
    pub(crate) sockets: &'a [&'a TcpListener],
}

impl Default for Boxed<'_> {
    fn default() -> Self {
        Self {
            name: Name(""),
            program: Path::new(""),
            args: &[],
            env: &[],
            reads: &[],
            writes: &[],
            most: 1,
            memory: None,
            each: None,
            calls_out: false,
            sockets: &[],
        }
    }
}

/// The number Windows has for a box that is let call out.
fn way_out() -> windows::core::Result<[u8; SECURITY_MAX_SID_SIZE as usize]> {
    let (mut sid, mut size) = ([0u8; SECURITY_MAX_SID_SIZE as usize], SECURITY_MAX_SID_SIZE);
    // SAFETY: it is as large as any of them is, and says so.
    unsafe { CreateWellKnownSid(WinCapabilityInternetClientSid, None, Some(PSID(sid.as_mut_ptr().cast())), &mut size)? };
    Ok(sid)
}

/// What `token` says of itself.
fn told(token: &OwnedHandle, what: TOKEN_INFORMATION_CLASS) -> windows::core::Result<Vec<u64>> {
    let mut size = 0;
    // SAFETY: asked for its size alone, it writes nothing else, and says so by
    // failing. Then it has as much room as it asked for, aligned.
    unsafe {
        let _ = GetTokenInformation(handle(token), what, None, 0, &mut size);
        let mut room = vec![0u64; (size as usize).div_ceil(size_of::<u64>()).max(1)];
        GetTokenInformation(handle(token), what, Some(room.as_mut_ptr().cast()), size, &mut size)?;
        Ok(room)
    }
}

/// Who this program runs as.
fn who() -> windows::core::Result<OwnedHandle> {
    let mut mine = HANDLE::default();
    // SAFETY: the handle is ours alone, and closed once.
    unsafe {
        OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT | TOKEN_QUERY, &mut mine)?;
        Ok(OwnedHandle::from_raw_handle(mine.0))
    }
}

/// Their number, as Windows writes it.
fn whose() -> windows::core::Result<String> {
    let room = told(&who()?, TokenUser)?;
    let mut name = PWSTR::null();
    // SAFETY: Windows filled `room` with whose number it is, and it lives past
    // the call; what Windows allocates is given back once, after it is read.
    unsafe {
        ConvertSidToStringSidW((*room.as_ptr().cast::<TOKEN_USER>()).User.Sid, &mut name)?;
        let _name = Local(name.0.cast());
        let written = name.display().to_string();
        Ok(written)
    }
}

/// Who may do what, out of how Windows writes it.
fn list_of(written: &str) -> windows::core::Result<Local> {
    let mut whole = PSECURITY_DESCRIPTOR::default();
    // SAFETY: what Windows allocates is given back once.
    unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(&HSTRING::from(written), SDDL_REVISION_1, &mut whole, None)? };
    Ok(Local(whole.0))
}

/// The owner, but as one who hasn't signed in here. Windows gives each sign-in
/// a number, and to that number, not to the owner, it opens the screen, the
/// keys and the clipboard. It opens them to administrators as well, which
/// counts where the desk was started as one. This is all the owner is but
/// those two.
///
/// What it makes is the owner's: an administrator's is all administrators',
/// and one who is none any longer can't even start.
fn not_signed_in() -> windows::core::Result<OwnedHandle> {
    let mine = who()?;
    let room = told(&mine, TokenGroups)?;
    let its = list_of(&format!("D:(A;;GA;;;{})(A;;GA;;;SY)", whose()?))?;
    let (mut fewer, mut there, mut by_default) = (HANDLE::default(), false.into(), false.into());
    let mut makes = TOKEN_DEFAULT_DACL::default();
    // SAFETY: Windows filled `room` with its list, as many as it says, and it
    // lives until the call is done; the new handle is ours, closed once.
    // `makes` points into `its`, which outlives the last call.
    unsafe {
        let groups = room.as_ptr().cast::<TOKEN_GROUPS>();
        let all = std::slice::from_raw_parts(std::ptr::from_ref(&(*groups).Groups).cast::<SID_AND_ATTRIBUTES>(), (*groups).GroupCount as usize);
        let sign_in = SE_GROUP_LOGON_ID.cast_unsigned();
        let opens = |g: &&SID_AND_ATTRIBUTES| {
            g.Attributes & sign_in == sign_in || IsWellKnownSid(g.Sid, WinBuiltinAdministratorsSid).as_bool()
        };
        let without: Vec<SID_AND_ATTRIBUTES> =
            all.iter().filter(opens).map(|g| SID_AND_ATTRIBUTES { Sid: g.Sid, Attributes: 0 }).collect();
        CreateRestrictedToken(handle(&mine), DISABLE_MAX_PRIVILEGE, Some(&without), None, None, &mut fewer)?;
        let fewer = OwnedHandle::from_raw_handle(fewer.0);
        GetSecurityDescriptorDacl(PSECURITY_DESCRIPTOR(its.0), &mut there, &mut makes.DefaultDacl, &mut by_default)?;
        SetTokenInformation(handle(&fewer), TokenDefaultDacl, std::ptr::from_ref(&makes).cast(), size_of_val(&makes) as u32)?;
        Ok(fewer)
    }
}

/// Where what runs in a box has its windows and its clipboard: a *window
/// station* with one desktop in it, which no screen shows. By its name, as a
/// program is started there.
///
/// To make the desktop this whole program is in that station for a moment, so
/// the desk makes it as it starts, before it has a window or a second thread.
/// It stays for as long as the desk runs.
pub(crate) fn elsewhere() -> Result<&'static HSTRING, String> {
    static PLACE: OnceLock<Result<HSTRING, String>> = OnceLock::new();
    PLACE.get_or_init(|| make_elsewhere().map_err(|e| format!("Windows gave no box for it: {e}"))).as_ref().map_err(Clone::clone)
}

fn make_elsewhere() -> windows::core::Result<HSTRING> {
    // The owner all, and what is in a box no more than to be there.
    let list = list_of(&format!("D:(A;OICI;GA;;;{})(A;OICI;GRGWGX;;;AC)", whose()?))?;
    let may = SECURITY_ATTRIBUTES { nLength: size_of::<SECURITY_ATTRIBUTES>() as u32, lpSecurityDescriptor: list.0, bInheritHandle: false.into() };
    let (mut called, mut size) = ([0u16; 128], 0);
    // SAFETY: `may` and what it points to outlive the two that are made with
    // it, and `called` is as large as is said.
    unsafe {
        // Unnamed, it is named by Windows, which leaves other names to
        // administrators. Its handle and the desktop's are never closed.
        let station = CreateWindowStationW(None, 0, MAXIMUM_ALLOWED, Some(&may))?;
        GetUserObjectInformationW(HANDLE(station.0), UOI_NAME, Some(called.as_mut_ptr().cast()), size_of_val(&called) as u32, Some(&mut size))?;
        let ours = GetProcessWindowStation()?;
        SetProcessWindowStation(station)?;
        let made = CreateDesktopW(&HSTRING::from("default"), None, None, DESKTOP_CONTROL_FLAGS(0), MAXIMUM_ALLOWED, Some(&may));
        SetProcessWindowStation(ours)?;
        made?;
    }
    let length = called.iter().position(|c| *c == 0).unwrap_or(called.len());
    Ok(HSTRING::from(format!("{}\\default", String::from_utf16_lossy(&called[..length]))))
}

/// Start `of` in its box, hidden. `tell` is given its input, to say what it is
/// told there; the input then stays open until it is to stop.
pub(crate) fn start(of: &Boxed<'_>, tell: impl FnOnce(&mut Inside) -> Result<(), String>) -> Result<Begun, String> {
    let no_box = |e: windows::core::Error| format!("Windows gave no box for it: {e}");
    let no_pipe = |e: io::Error| format!("Windows gave no pipe for it: {e}");
    let elsewhere = elsewhere()?;
    let fewer = not_signed_in().map_err(no_box)?;
    let (known, sid) = of.name.made().map_err(no_box)?;
    for (folders, what, called) in [(of.reads, READS, "read"), (of.writes, WRITES, "write to")] {
        for folder in folders {
            let_in(folder, &sid, what).map_err(|e| format!("Its box can't be let {called} {}: {e}", folder.display()))?;
        }
    }
    let job = Job::of(Some(of.most), of.memory, of.each).map_err(|e| format!("Windows gave no job for it: {e}"))?;
    let (its_input, input) = io::pipe().map_err(no_pipe)?;
    let (output, its_output) = io::pipe().map_err(no_pipe)?;
    let (stdin, stdout) = (handle(&its_input), handle(&its_output));
    let sockets = of.sockets.iter().map(|s| HANDLE(std::ptr::without_provenance_mut(s.as_raw_socket() as usize)));
    let handles: Vec<HANDLE> = [stdin, stdout].into_iter().chain(sockets).collect();
    let jobs = [job.handle()];
    const ENABLED: u32 = 4; // SE_GROUP_ENABLED
    let mut out = way_out().map_err(no_box)?;
    let mut may = [SID_AND_ATTRIBUTES { Sid: PSID(out.as_mut_ptr().cast()), Attributes: ENABLED }];
    let mut inside = [SECURITY_CAPABILITIES { AppContainerSid: sid.0, ..Default::default() }];
    if of.calls_out {
        (inside[0].Capabilities, inside[0].CapabilityCount) = (may.as_mut_ptr(), 1);
    }
    let mut attributes = Attributes::new(3).map_err(no_box)?;
    // SAFETY: the three, and what the last points to, outlive `attributes`,
    // which is made after them, and nothing changes them.
    unsafe {
        attributes.set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &handles).map_err(no_box)?;
        attributes.set(PROC_THREAD_ATTRIBUTE_JOB_LIST, &jobs).map_err(no_box)?;
        attributes.set(PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &inside).map_err(no_box)?;
    }
    let mut how = STARTUPINFOEXW { lpAttributeList: attributes.list(), ..Default::default() };
    how.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
    how.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    let mut place: Vec<u16> = elsewhere.iter().copied().chain([0]).collect();
    how.StartupInfo.lpDesktop = PWSTR(place.as_mut_ptr());
    (how.StartupInfo.hStdInput, how.StartupInfo.hStdOutput, how.StartupInfo.hStdError) = (stdin, stdout, stdout);
    let (exe, mut line, env) = (HSTRING::from(of.program.as_os_str()), command_line(of.program, of.args), block(of.env));
    // A folder it can hold open with nobody minding: his own would be in the
    // way of an update.
    let folder = HSTRING::from(std::env::var_os("SYSTEMROOT").unwrap_or_else(|| OsStr::new(r"C:\Windows").to_owned()));
    let mut made = PROCESS_INFORMATION::default();
    let alone = STARTING.lock().unwrap_or_else(PoisonError::into_inner);
    for its in &handles {
        // SAFETY: each is open: two until they are dropped below, and the
        // sockets are the caller's.
        unsafe { SetHandleInformation(*its, HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT) }.map_err(no_box)?;
    }
    // SAFETY: every pointer is to something live for the call, the command
    // line and the desktop's name are ours to write to, and `how` says by its
    // size and its flag that the attributes follow it.
    let started = unsafe {
        CreateProcessAsUserW(
            Some(handle(&fewer)),
            &exe,
            Some(PWSTR(line.as_mut_ptr())),
            None,
            None,
            true,
            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
            Some(env.as_ptr().cast()),
            &folder,
            &how.StartupInfo,
            &mut made,
        )
    };
    drop((its_input, its_output));
    for its in &handles[2..] {
        // SAFETY: as above. Nothing else that is started gets them.
        let _ = unsafe { SetHandleInformation(*its, HANDLE_FLAG_INHERIT.0, Default::default()) };
    }
    drop(alone);
    started.map_err(|e| format!("It couldn't be started: {e}"))?;
    // SAFETY: both are ours alone, and closed once.
    let (process, _thread) = unsafe { (OwnedHandle::from_raw_handle(made.hProcess.0), OwnedHandle::from_raw_handle(made.hThread.0)) };
    let mut inside = Inside { pid: made.dwProcessId, input };
    // Untold, it is no use: the job goes with this function, and it too.
    tell(&mut inside)?;
    let wait = move || {
        let mut status = 0;
        // SAFETY: the handle is open for both calls.
        let ended = unsafe {
            WaitForSingleObject(handle(&process), INFINITE);
            GetExitCodeProcess(handle(&process), &mut status)
        };
        ended.ok().map(|()| status.cast_signed())
    };
    // Whatever it started goes with the job, and holds its folder until then.
    Ok(Begun { wait: Box::new(wait), input: Some(inside.input.into()), job, output, after: Some(Box::new(known)) })
}

/// Why this thread's last call to Winsock failed.
fn last_words() -> String {
    // SAFETY: it reads this thread's last error.
    WIN32_ERROR(unsafe { WSAGetLastError() }.0 as u32).to_hresult().message()
}

/// A socket that listens at the file `at`, which is made anew. Whoever may
/// write to that file may call it, from a box too, and nobody else can.
pub(crate) fn listen_at(at: &Path) -> Result<OwnedSocket, String> {
    let no = |why: String| format!("The way to it couldn't be opened: {why}");
    let path = at.to_str().ok_or_else(|| no("its folder has a name Windows' sockets can't read".into()))?;
    let mut there = SOCKADDR_UN { sun_family: ADDRESS_FAMILY(AF_UNIX), ..Default::default() };
    // It ends with a nought.
    if path.len() >= there.sun_path.len() {
        return Err(no(format!("{path} is longer than the {} bytes it may be", there.sun_path.len() - 1)));
    }
    for (into, byte) in there.sun_path.iter_mut().zip(path.bytes()) {
        *into = byte.cast_signed();
    }
    // One is left by whoever listened last.
    let _ = std::fs::remove_file(at);
    // Winsock is awake once the standard library has asked something of it.
    let _ = TcpListener::bind(("127.0.0.1", 0));
    // SAFETY: the address is whole and as long as is said, and the socket is
    // ours alone from the first, closed once.
    unsafe {
        let socket = WSASocketW(i32::from(AF_UNIX), SOCK_STREAM.0, 0, None, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT)
            .map_err(|e| no(e.message()))?;
        let kept = OwnedSocket::from_raw_socket(socket.0 as RawSocket);
        const WAITING: i32 = 200;
        if bind(socket, std::ptr::from_ref(&there).cast(), size_of_val(&there) as i32) != 0 || listen(socket, WAITING) != 0 {
            return Err(no(last_words()));
        }
        Ok(kept)
    }
}

/// `door`, which listens already, for the process `pid` to listen at: what
/// Python's `socket.fromshare` makes a socket of, in hex. It is that
/// process's only once it has done so, and `door` has to stay open until
/// then.
pub(crate) fn hand_in(door: &impl AsRawSocket, pid: u32) -> Result<String, String> {
    let mut shared = WSAPROTOCOL_INFOW::default();
    // SAFETY: the socket is open, and `shared` is filled in by the call.
    let status = unsafe { WSADuplicateSocketW(SOCKET(door.as_raw_socket() as usize), pid, &mut shared) };
    if status != 0 {
        return Err(format!("Its door couldn't be handed in: {}", last_words()));
    }
    // SAFETY: a plain structure of whole numbers with no gap in it, all of
    // it filled in.
    let bytes = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&shared).cast::<u8>(), size_of_val(&shared)) };
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::fs;
    use std::io::Read;
    use std::os::windows::process::CommandExt;
    use std::process::Command;

    use super::*;

    /// Windows' own reader of a command line, and the C runtime's, agree
    /// with what was written.
    #[test]
    fn its_command_is_read_back_as_it_was_given() {
        let line = |args: &[&str]| {
            let args: Vec<OsString> = args.iter().map(OsString::from).collect();
            String::from_utf16(&command_line(Path::new(r"C:\a b\python.exe"), &args)).unwrap()
        };
        assert_eq!(line(&["-X", r"D:\c d\"]), "\"C:\\a b\\python.exe\" \"-X\" \"D:\\c d\\\\\"\0");
        assert_eq!(line(&[r#"a"b\"c"#, ""]), "\"C:\\a b\\python.exe\" \"a\\\"b\\\\\\\"c\" \"\"\0");
    }

    #[test]
    fn its_environment_is_only_what_it_is_given() {
        let env = [("A".into(), "1".into()), ("B".into(), "".into())];
        assert_eq!(String::from_utf16(&block(&env)).unwrap(), "A=1\0B=\0\0");
    }

    /// `cmd.exe` in the box, as what Windows itself lets one run.
    fn run(name: Name, folders: &[&Path], line: &str) -> (Option<i32>, String) {
        run_with(&Boxed { name, reads: folders, ..Default::default() }, line)
    }

    fn run_with(of: &Boxed<'_>, line: &str) -> (Option<i32>, String) {
        let cmd = Path::new(&std::env::var_os("SYSTEMROOT").unwrap()).join(r"System32\cmd.exe");
        let env: Vec<(OsString, OsString)> =
            ["SYSTEMROOT", "LOCALAPPDATA"].iter().map(|n| ((*n).into(), std::env::var_os(n).unwrap())).collect();
        // It reads its commands from its input, and goes when that ends.
        let tell = |inside: &mut Inside| {
            use std::io::Write;
            writeln!(inside.input, "{line}").map_err(|e| e.to_string())
        };
        let of = Boxed { program: &cmd, args: &["/d".into(), "/q".into()], env: &env, ..*of };
        let mut begun = start(&of, tell).unwrap();
        drop(begun.input.take());
        let mut said = Vec::new();
        begun.output.read_to_end(&mut said).unwrap();
        ((begun.wait)(), String::from_utf8_lossy(&said).into_owned())
    }

    /// How many are let into `folder`, as icacls shows them.
    fn who_may(folder: &Path) -> usize {
        let said = Command::new("icacls").arg(folder).creation_flags(CREATE_NO_WINDOW.0).output().unwrap().stdout;
        String::from_utf8_lossy(&said).lines().filter(|l| l.contains(":(")).count()
    }

    #[test]
    fn it_reads_what_it_is_let_and_nothing_more_and_leaves_no_box() {
        let home = crate::scratch::run().join("cinema-box");
        let _ = fs::remove_dir_all(&home);
        let (its, not) = (home.join("its"), home.join("not"));
        for folder in [&its, &not] {
            fs::create_dir_all(folder.join("deep")).unwrap();
            fs::write(folder.join("deep").join("said.txt"), "it is read\r\n").unwrap();
        }
        let name = Name("com.divora.fritz.cinema.box-test");
        let read = |folder: &Path| run(name, &[&its], &format!("type \"{}\"", folder.join(r"deep\said.txt").display())).1;
        let before = who_may(&its);
        assert!(read(&its).contains("it is read"));
        let after = who_may(&its);
        assert!(after > before, "let in by its own number");
        assert!(!read(&not).contains("it is read"));
        // What comes later is open to it too, and it isn't let in twice.
        fs::write(its.join("later.txt"), "and this").unwrap();
        assert!(run(name, &[&its], &format!("type \"{}\"", its.join("later.txt").display())).1.contains("and this"));
        assert_eq!(who_may(&its), after);
        // Its own way out is heard, and Windows knows no such box after it.
        assert_eq!(run(name, &[], "exit 7").0, Some(7));
        let shown = HSTRING::from("a test");
        // SAFETY: the strings outlive the calls, and the number is freed.
        unsafe {
            let sid = CreateAppContainerProfile(&HSTRING::from(name.0), &shown, &shown, None).expect("it was gone");
            drop(Sid(sid));
            DeleteAppContainerProfile(&HSTRING::from(name.0)).unwrap();
        }
    }

    #[test]
    fn it_writes_where_it_is_let_and_nowhere_else() {
        let home = crate::scratch::run().join("cinema-box-writes");
        let _ = fs::remove_dir_all(&home);
        let (its, not) = (home.join("its"), home.join("not"));
        for folder in [&its, &not] {
            fs::create_dir_all(folder).unwrap();
            fs::write(folder.join("old.txt"), "old").unwrap();
        }
        let of = Boxed { name: Name("com.divora.fritz.cinema.box-writes"), reads: &[&not], writes: &[&its], ..Default::default() };
        for (folder, may) in [(&its, true), (&not, false)] {
            let (old, new) = (folder.join("old.txt"), folder.join("new.txt"));
            let said = run_with(&of, &format!("echo x> \"{}\"\r\necho x>> \"{}\"", new.display(), old.display()));
            let written = fs::read_to_string(&old).unwrap() != "old";
            assert_eq!((new.exists(), written), (may, may), "{}: {said:?}", folder.display());
        }
    }

    /// Try `what` as the program of that number, on a thread of its own.
    fn as_it<T: Send>(pid: u32, what: impl FnOnce() -> T + Send) -> T {
        use windows::Win32::Security::{ImpersonateLoggedOnUser, RevertToSelf, TOKEN_IMPERSONATE};
        use windows::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
        let its = |do_it: &dyn Fn(HANDLE)| {
            // SAFETY: both handles are open for what is done with them, and
            // closed once.
            unsafe {
                let process = OwnedHandle::from_raw_handle(OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).unwrap().0);
                let mut token = HANDLE::default();
                OpenProcessToken(handle(&process), TOKEN_DUPLICATE | TOKEN_IMPERSONATE | TOKEN_QUERY, &mut token).unwrap();
                do_it(handle(&OwnedHandle::from_raw_handle(token.0)));
            }
        };
        std::thread::scope(|s| {
            let done = s.spawn(move || {
                // SAFETY: the thread is itself again before it ends.
                its(&|token| unsafe { ImpersonateLoggedOnUser(token) }.unwrap());
                let got = what();
                unsafe { RevertToSelf() }.unwrap();
                got
            });
            done.join().unwrap()
        })
    }

    /// Whether whoever asks can have the desktop the owner looks at.
    fn sees_the_screen() -> bool {
        use windows::Win32::System::StationsAndDesktops::{CloseDesktop, OpenDesktopW, DESKTOP_READOBJECTS};
        // SAFETY: it is closed once, and nothing is on it.
        unsafe { OpenDesktopW(windows::core::w!("default"), DESKTOP_CONTROL_FLAGS(0), false, DESKTOP_READOBJECTS.0).map(|d| CloseDesktop(d)).is_ok() }
    }

    /// Nor the clipboard, the keys or another's window, which are there too.
    /// GitHub runs this as an administrator, who has a way of their own there.
    #[test]
    fn it_has_no_screen_and_starts_all_the_same() {
        let of_windows = |name: &str| Path::new(&std::env::var_os("SYSTEMROOT").unwrap()).join("System32").join(name);
        let (cmd, env, mut pid) = (of_windows("cmd.exe"), environment(), 0);
        let tell = |inside: &mut Inside| {
            pid = inside.pid;
            Ok(())
        };
        let of = Boxed { name: Name("com.divora.fritz.cinema.looks"), program: &cmd, args: &["/d".into(), "/q".into()], env: &env, ..Default::default() };
        let begun = start(&of, tell).unwrap();
        assert!(!as_it(pid, sees_the_screen));
        drop(begun);
        // One that asks Windows for a place for its windows ends at once where
        // it gets none; this one says how it is called.
        let its = of_windows("where.exe");
        let mut begun = start(&Boxed { program: &its, args: &["/?".into()], ..of }, |_| Ok(())).unwrap();
        begun.output.read_to_end(&mut Vec::new()).unwrap();
        assert_eq!((begun.wait)(), Some(0));
    }

    /// Call who listens at the file `at`.
    pub(crate) fn call(at: &Path) -> io::Result<std::net::TcpStream> {
        use windows::Win32::Networking::WinSock::connect;
        let mut there = SOCKADDR_UN { sun_family: ADDRESS_FAMILY(AF_UNIX), ..Default::default() };
        there.sun_path.iter_mut().zip(at.to_str().unwrap().bytes()).for_each(|(into, byte)| *into = byte.cast_signed());
        // SAFETY: as in `listen_at`.
        unsafe {
            let socket = WSASocketW(i32::from(AF_UNIX), SOCK_STREAM.0, 0, None, 0, WSA_FLAG_OVERLAPPED)?;
            let line = OwnedSocket::from_raw_socket(socket.0 as RawSocket);
            if connect(socket, std::ptr::from_ref(&there).cast(), size_of_val(&there) as i32) != 0 {
                return Err(io::Error::other(last_words()));
            }
            Ok(line.into())
        }
    }

    /// Whoever calls next at `door`, one of [`listen_at`]'s.
    pub(crate) fn take_in(door: &OwnedSocket) -> windows::core::Result<std::net::TcpStream> {
        use windows::Win32::Networking::WinSock::accept;
        // SAFETY: it is open, and what comes of it is ours alone.
        unsafe { accept(SOCKET(door.as_raw_socket() as usize), None, None).map(|line| std::net::TcpStream::from_raw_socket(line.0 as RawSocket)) }
    }

    /// A socket at a file, called as a program outside calls one.
    #[test]
    fn what_listens_at_a_file_is_called_there_and_made_anew() {
        let home = crate::scratch::run().join("cinema-way");
        fs::create_dir_all(&home).unwrap();
        let at = home.join("in.sock");
        for _ in 0..2 {
            let door = listen_at(&at).unwrap();
            let caller = call(&at).unwrap();
            drop(take_in(&door).unwrap());
            assert_eq!((&caller).read(&mut [0]).unwrap(), 0);
            drop(door);
            assert!(call(&at).is_err(), "nobody listens there any longer");
        }
        let far = listen_at(&home.join("x".repeat(120))).unwrap_err();
        assert!(far.contains("longer than the 107 bytes"), "{far}");
    }

    /// Its files are let go of a moment after what held them has ended, and
    /// one that was left whole goes as well.
    #[test]
    fn all_of_a_box_goes_and_one_that_is_none_is_no_matter() {
        let name = Name("com.divora.fritz.cinema.left");
        let its = Path::new(&std::env::var_os("LOCALAPPDATA").unwrap()).join("Packages").join(name.0);
        let (known, _sid) = name.made().unwrap();
        let film = its.join(r"AC\Temp\film-1");
        fs::create_dir_all(&film).unwrap();
        fs::write(film.join("small-1.mp4"), "x").unwrap();
        // Not even to be deleted, as ffmpeg holds what it writes.
        let held = std::os::windows::fs::OpenOptionsExt::share_mode(fs::OpenOptions::new().read(true), 0).open(film.join("small-1.mp4")).unwrap();
        let later = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            drop(held);
        });
        drop(known);
        later.join().unwrap();
        assert!(!its.exists());

        std::mem::forget(name.made().unwrap().0);
        fs::create_dir_all(&film).unwrap();
        name.forget();
        assert!(!its.exists());
        let began = std::time::Instant::now();
        name.forget();
        assert!(began.elapsed() < BETWEEN, "there is none, and that is no reason to try again");
    }

    /// The job goes as soon as nobody holds it, and all in it.
    #[test]
    fn one_that_cant_be_told_is_ended() {
        let cmd = Path::new(&std::env::var_os("SYSTEMROOT").unwrap()).join(r"System32\cmd.exe");
        let env = [("SYSTEMROOT".into(), std::env::var_os("SYSTEMROOT").unwrap()), ("LOCALAPPDATA".into(), std::env::var_os("LOCALAPPDATA").unwrap())];
        let mut pid = 0;
        let tell = |inside: &mut Inside| {
            pid = inside.pid;
            Err("no".to_owned())
        };
        let of = Boxed { name: Name("com.divora.fritz.cinema.untold"), program: &cmd, args: &["/d".into()], env: &env, ..Default::default() };
        let err = start(&of, tell).err();
        assert_eq!(err.as_deref(), Some("no"));
        let list = || {
            let said = Command::new("tasklist").args(["/fi", &format!("PID eq {pid}"), "/nh"]).creation_flags(CREATE_NO_WINDOW.0).output();
            String::from_utf8_lossy(&said.unwrap().stdout).contains("cmd.exe")
        };
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while list() && std::time::Instant::now() < until {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(!list());
    }
}
