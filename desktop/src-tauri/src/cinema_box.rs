//! The box the cinema runs in (plan 29, C18): the kind Windows makes for
//! Store apps, an *app container*, which needs no administrator.
//!
//! What runs in it can open the folders it is given to read, and nothing
//! else of the owner's: not their home, not his memory, not their films. It
//! can neither look into another program nor end one. What it starts is in
//! the box with it, and there is only so much of that at once. It has no
//! network: no internet, nothing else at home, and no other program of this
//! PC. C17 of the plan tried each of these.
//!
//! - **Its doors are handed in.** Windows also keeps this PC's own programs
//!   from reaching what listens in such a box. A socket that listened before
//!   it was handed in is reached all the same, so the desk opens them
//!   ([`hand_in`]).
//! - **It is in its job from the first** (`PROC_THREAD_ATTRIBUTE_JOB_LIST`),
//!   and gets two handles, its input and its output, whatever else the desk
//!   has open.
//! - **What is left on the PC:** the folders it reads say so, by the box's
//!   own number, for as long as they are there. Windows' record of the box
//!   goes each time it ends, and with it the one folder it could write to,
//!   which Windows makes it for its temporary files.

use std::ffi::{c_void, OsStr, OsString};
use std::io::{self, PipeWriter};
use std::net::TcpListener;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, AsRawSocket, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::sync::PoisonError;
use std::time::Duration;

use windows::core::{HSTRING, PWSTR};
use windows::Win32::Foundation::{
    LocalFree, SetHandleInformation, ERROR_ALREADY_EXISTS, HANDLE, HANDLE_FLAG_INHERIT, HLOCAL, WIN32_ERROR,
};
use windows::Win32::Networking::WinSock::{WSADuplicateSocketW, WSAGetLastError, SOCKET, WSAPROTOCOL_INFOW};
use windows::Win32::Security::Authorization::{
    GetNamedSecurityInfoW, SetEntriesInAclW, SetNamedSecurityInfoW, EXPLICIT_ACCESS_W, GRANT_ACCESS, SE_FILE_OBJECT,
    TRUSTEE_IS_SID, TRUSTEE_W,
};
use windows::Win32::Security::Isolation::{
    CreateAppContainerProfile, DeleteAppContainerProfile, DeriveAppContainerSidFromAppContainerName,
};
use windows::Win32::Security::{
    EqualSid, FreeSid, GetAce, ACCESS_ALLOWED_ACE, ACL, CONTAINER_INHERIT_ACE, DACL_SECURITY_INFORMATION, INHERIT_ONLY_ACE,
    OBJECT_INHERIT_ACE, PSECURITY_DESCRIPTOR, PSID, SECURITY_CAPABILITIES,
};
use windows::Win32::Storage::FileSystem::{FILE_GENERIC_EXECUTE, FILE_GENERIC_READ};
use windows::Win32::System::Threading::{
    CreateProcessW, DeleteProcThreadAttributeList, GetExitCodeProcess, InitializeProcThreadAttributeList,
    UpdateProcThreadAttribute, WaitForSingleObject, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT,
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

/// Whether `acl` lets `sid` read the folder it is of, and all that is made in
/// it.
///
/// # Safety
/// `acl` is null or a whole access list, and `sid` a whole number.
unsafe fn may_read(acl: *const ACL, sid: PSID) -> bool {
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
            && ace.Mask & READS == READS
            && EqualSid(PSID(std::ptr::from_ref(&ace.SidStart).cast_mut().cast()), sid).is_ok()
    })
}

/// Let the box read `folder` and all that is in it, now and later. One that
/// may already isn't touched: the first time goes through every file.
fn let_read(folder: &Path, sid: &Sid) -> windows::core::Result<()> {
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
    if unsafe { may_read(acl, sid.0) } {
        return Ok(());
    }
    let entry = EXPLICIT_ACCESS_W {
        grfAccessPermissions: READS,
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

/// Start `program` in the box `name`, hidden, able to read `folders` and
/// nothing else of the owner's, with no more than `most` processes at once,
/// itself among them. `tell` is given its input, to say what it is told
/// there; the input then stays open until it is to stop.
pub(crate) fn start(
    name: Name,
    program: &Path,
    args: &[OsString],
    env: &[(OsString, OsString)],
    folders: &[&Path],
    most: u32,
    tell: impl FnOnce(&mut Inside) -> Result<(), String>,
) -> Result<Begun, String> {
    let no_box = |e: windows::core::Error| format!("Windows gave no box for it: {e}");
    let no_pipe = |e: io::Error| format!("Windows gave no pipe for it: {e}");
    let (known, sid) = name.made().map_err(no_box)?;
    for folder in folders {
        let_read(folder, &sid).map_err(|e| format!("Its box can't be let read {}: {e}", folder.display()))?;
    }
    let job = Job::of(Some(most)).map_err(|e| format!("Windows gave no job for it: {e}"))?;
    let (its_input, input) = io::pipe().map_err(no_pipe)?;
    let (output, its_output) = io::pipe().map_err(no_pipe)?;
    let (stdin, stdout) = (handle(&its_input), handle(&its_output));
    let (handles, jobs) = ([stdin, stdout], [job.handle()]);
    let inside = [SECURITY_CAPABILITIES { AppContainerSid: sid.0, ..Default::default() }];
    let mut attributes = Attributes::new(3).map_err(no_box)?;
    // SAFETY: the three outlive `attributes`, which is made after them, and
    // nothing changes them.
    unsafe {
        attributes.set(PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &handles).map_err(no_box)?;
        attributes.set(PROC_THREAD_ATTRIBUTE_JOB_LIST, &jobs).map_err(no_box)?;
        attributes.set(PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &inside).map_err(no_box)?;
    }
    let mut how = STARTUPINFOEXW { lpAttributeList: attributes.list(), ..Default::default() };
    how.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
    how.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    (how.StartupInfo.hStdInput, how.StartupInfo.hStdOutput, how.StartupInfo.hStdError) = (stdin, stdout, stdout);
    let (exe, mut line, env) = (HSTRING::from(program.as_os_str()), command_line(program, args), block(env));
    // A folder it can hold open with nobody minding: his own would be in the
    // way of an update.
    let folder = HSTRING::from(std::env::var_os("SYSTEMROOT").unwrap_or_else(|| OsStr::new(r"C:\Windows").to_owned()));
    let mut made = PROCESS_INFORMATION::default();
    let alone = STARTING.lock().unwrap_or_else(PoisonError::into_inner);
    for its in [stdin, stdout] {
        // SAFETY: both are open until they are dropped below.
        unsafe { SetHandleInformation(its, HANDLE_FLAG_INHERIT.0, HANDLE_FLAG_INHERIT) }.map_err(no_box)?;
    }
    // SAFETY: every pointer is to something live for the call, the command
    // line is ours to write to, and `how` says by its size and its flag that
    // the attributes follow it.
    let started = unsafe {
        CreateProcessW(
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

/// `door`, which listens already, for the process `pid` to listen at: what
/// Python's `socket.fromshare` makes a socket of, in hex. It is that
/// process's only once it has done so, and `door` has to stay open until
/// then.
pub(crate) fn hand_in(door: &TcpListener, pid: u32) -> Result<String, String> {
    let mut shared = WSAPROTOCOL_INFOW::default();
    // SAFETY: the socket is open, and `shared` is filled in by the call.
    let status = unsafe { WSADuplicateSocketW(SOCKET(door.as_raw_socket() as usize), pid, &mut shared) };
    if status != 0 {
        // SAFETY: it reads this thread's last error.
        let why = WIN32_ERROR(unsafe { WSAGetLastError() }.0 as u32).to_hresult().message();
        return Err(format!("Its door couldn't be handed in: {why}"));
    }
    // SAFETY: a plain structure of whole numbers with no gap in it, all of
    // it filled in.
    let bytes = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&shared).cast::<u8>(), size_of_val(&shared)) };
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

#[cfg(test)]
mod tests {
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
        let cmd = Path::new(&std::env::var_os("SYSTEMROOT").unwrap()).join(r"System32\cmd.exe");
        let env: Vec<(OsString, OsString)> =
            ["SYSTEMROOT", "LOCALAPPDATA"].iter().map(|n| ((*n).into(), std::env::var_os(n).unwrap())).collect();
        // It reads its commands from its input, and goes when that ends.
        let tell = |inside: &mut Inside| {
            use std::io::Write;
            writeln!(inside.input, "{line}").map_err(|e| e.to_string())
        };
        let mut begun = start(name, &cmd, &["/d".into(), "/q".into()], &env, folders, 1, tell).unwrap();
        drop(begun.input.take());
        let mut said = Vec::new();
        begun.output.read_to_end(&mut said).unwrap();
        ((begun.wait)(), String::from_utf8_lossy(&said).into_owned())
    }

    /// How many are let into `folder`, as icacls shows them.
    fn let_in(folder: &Path) -> usize {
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
        let before = let_in(&its);
        assert!(read(&its).contains("it is read"));
        let after = let_in(&its);
        assert!(after > before, "let in by its own number");
        assert!(!read(&not).contains("it is read"));
        // What comes later is open to it too, and it isn't let in twice.
        fs::write(its.join("later.txt"), "and this").unwrap();
        assert!(run(name, &[&its], &format!("type \"{}\"", its.join("later.txt").display())).1.contains("and this"));
        assert_eq!(let_in(&its), after);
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
        let err = start(Name("com.divora.fritz.cinema.untold"), &cmd, &["/d".into()], &env, &[], 1, tell).err();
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
