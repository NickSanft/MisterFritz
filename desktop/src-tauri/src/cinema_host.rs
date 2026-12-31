//! The cinema, run by the desk (plan 29, C18): a program of its own beside
//! the brain, that will hand a film to the people Fritz names. The desk
//! starts it in a box ([`cinema_box`]), keeps it up, and ends it as it goes.
//!
//! - **It is the desk's own, whoever runs the brain** (C24): the one in the
//!   brain's pack, on the same Python, or in a small pack with nothing else in
//!   it, for a copy that has no brain. The desk runs no other program that
//!   somebody names, a brain that is run by hand among them.
//! - **Only while it is switched on** (`cinema.on`), in Settings › Plex.
//! - **One word is known to both**, made here at each start of Fritz. The
//!   cinema is given it over its input, with its doors, and the brain over the
//!   line his page has to him, with how its door stands ([`here`]): only a
//!   brain on this PC is told, and only its owner's desk is believed. It is in
//!   no file, no log and no command line.
//! - **Two doors, at this PC's own address**: one for Fritz, one for the page.
//!   Their numbers stay the same for as long as the desk runs. The desk holds them open only until the cinema says
//!   that it does: then somebody who knocks while it is away is refused at
//!   once, rather than kept waiting.
//! - **And a side door, at a file:** who comes from outside is passed on to it
//!   by the web server at the forwarded port, in its own box (cinema_door.rs).
//!   That port is open only while an evening is, so the cinema says the words
//!   of those that are on, each time that changes. No log has them.
//! - **ffmpeg cuts its films,** started by the cinema in the same box. It is
//!   told where that is or would be (converter.rs), and looks each time.
//! - **How it is started again** when it fails is the brain's own way
//!   (`brain_host::Host`).
//!
//! What it prints is in `logs\cinema.log`, beside the brain's.

use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::net::{Ipv4Addr, TcpListener};
use std::os::windows::io::OwnedSocket;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use serde::Serialize;

use crate::brain_host::{self, Answers, Heard, Host, Log, Pack, Prepare, Standing, Start, Status, Waits, LOG_CAP, WAITS};
use crate::cinema_box::{self, Boxed, Inside, Name};
use crate::{cinema_door, converter};

const BOX: Name = Name("com.divora.fritz.cinema");
const FOLDER: &str = "cinema";
const PROGRAM: &str = "__main__.py";
/// What it prints once both its doors are its own (cinema/__main__.py).
const READY: &str = "The cinema is ready.";
/// What it prints the words of its evenings after, as a list.
const ROOMS: &str = "rooms ";
/// cinema/rooms.py's MOST_ROOMS.
const MOST_ROOMS: usize = 4;

/// It, and an ffmpeg for each lane of each film it may have at once
/// (cinema/films.py's MOST_FILMS, cinema/order.py's HANDLES).
const MOST: u32 = 1 + 4 * 3;

/// What it and all its converters may have of this PC's memory, and each of
/// them. A film in 4K and HDR takes 2.6 GB of it where the processor makes the
/// rungs, the most of any (measured); a file that is made to can ask for all
/// there is.
const MEMORY: usize = 12 << 30;
const MEMORY_EACH: usize = 6 << 30;

/// What Settings › Plex hears as it starts, stops or fails: [`Stands`], to the
/// control window alone.
pub const STATUS_EVENT: &str = "cinema:status";
/// That there is something new to tell the brain. His page asks for it
/// ([`here`]): an event may be heard by any window, and there is a word in it.
pub const HERE_EVENT: &str = "cinema:here";

/// A copy without one.
const NONE: &str = "This copy of the desktop app has no cinema in it.";
const OFF: &str = "It is switched off: its switch is in the desktop app, under Settings › Plex.";
/// After what it still wants.
const SEEN_TO: &str = "The desktop app has the rest, under Settings › Plex.";

/// What it is started from.
#[derive(Debug, Clone)]
struct Parts {
    program: PathBuf,
    args: Vec<OsString>,
    /// All it can read, its converter's folder besides.
    folders: Vec<PathBuf>,
    /// Where its log goes, in `logs`.
    home: PathBuf,
    name: Name,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Ports {
    fritz: u16,
    page: u16,
}

/// Its listening sockets, before they are the cinema's.
struct Doors {
    fritz: TcpListener,
    page: TcpListener,
    side: Option<OwnedSocket>,
}

impl Doors {
    fn open(at: Ports) -> Result<Self, String> {
        let open = |port| TcpListener::bind((Ipv4Addr::LOCALHOST, port)).map_err(|e| format!("Windows gave no port for it: {e}"));
        Ok(Self { fritz: open(at.fritz)?, page: open(at.page)?, side: None })
    }

    /// With its side door too, for a cinema in `home`. Without one it runs all
    /// the same, for this PC alone.
    fn and_side(mut self, home: &Path) -> Self {
        let at = cinema_door::cinema_at(home);
        let folder = at.parent().map_or(Ok(()), fs::create_dir_all).map_err(|e| format!("its folder couldn't be made: {e}"));
        self.side = folder.and_then(|()| cinema_box::listen_at(&at)).inspect_err(|e| tracing::warn!("the cinema has no side door: {e}")).ok();
        self
    }

    fn ports(&self) -> Result<Ports, String> {
        let port = |door: &TcpListener| door.local_addr().map(|a| a.port()).map_err(|e| e.to_string());
        Ok(Ports { fritz: port(&self.fritz)?, page: port(&self.page)? })
    }

    /// All it is told, as one line: `cinema/__main__.py`'s `given` reads it.
    fn line(&self, word: &str, converter: &Path, pid: u32) -> Result<String, String> {
        let doors = serde_json::json!({
            "fritz": cinema_box::hand_in(&self.fritz, pid)?,
            "page": cinema_box::hand_in(&self.page, pid)?,
            "side": self.side.as_ref().map(|side| cinema_box::hand_in(side, pid)).transpose()?,
        });
        Ok(format!("{}\n", serde_json::json!({ "word": word, "doors": doors, "converter": converter })))
    }
}

/// The words in one of its lines, if it is such a line: each as the link has
/// it, or none of them counts.
fn rooms(line: &str) -> Option<Vec<String>> {
    let words: Vec<String> = serde_json::from_str(line.strip_prefix(ROOMS)?).unwrap_or_default();
    let word = |w: &String| w.len() == 43 && w.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
    Some(if words.len() <= MOST_ROOMS && words.iter().all(word) { words } else { Vec::new() })
}

/// Hears the words of the evenings that are on, whenever that changes.
type Words = Arc<dyn Fn(Vec<String>) + Send + Sync>;

struct Cinema {
    host: Host,
    word: String,
    ports: Ports,
}

impl Cinema {
    fn new(parts: Parts, waits: Waits, words: Words, heard: impl Fn(&Status) + Send + 'static) -> Result<Self, String> {
        let word = brain_host::secret()?;
        // Any two that are free, and then those two each time.
        let ports = Doors::open(Ports { fritz: 0, page: 0 })?.ports()?;
        let held: Arc<Mutex<Option<Doors>>> = Arc::default();
        let (its, holding, over) = (word.clone(), held.clone(), words.clone());
        let prepare: Prepare = Box::new(move || {
            let doors = Doors::open(ports)?.and_side(&parts.home);
            let (parts, word, held) = (parts.clone(), its.clone(), held.clone());
            let log = Log::called("cinema.log", &parts.home, LOG_CAP);
            let begin = Box::new(move || {
                let converter = converter::dir(&parts.home);
                // There before anything is in it: what is put in a folder is
                // open to the box as the folder is.
                fs::create_dir_all(&converter).map_err(|e| format!("Its converter has no folder: {e}"))?;
                let reads: Vec<&Path> = parts.folders.iter().map(PathBuf::as_path).chain([converter.as_path()]).collect();
                let tell = |inside: &mut Inside| {
                    let line = doors.line(&word, &converter::program(&parts.home), inside.pid)?;
                    inside.input.write_all(line.as_bytes()).map_err(|e| format!("It couldn't be told its word: {e}"))
                };
                let (name, program, args, env) = (parts.name, &parts.program, &parts.args, &cinema_box::environment());
                let begun = cinema_box::start(&Boxed { name, program, args, env, reads: &reads, most: MOST, memory: Some(MEMORY), each: Some(MEMORY_EACH), ..Boxed::default() }, tell)?;
                *lock(&held) = Some(doors);
                Ok(begun)
            });
            let words = words.clone();
            let hears = Box::new(move |line: &str| match rooms(line) {
                Some(now) => {
                    words(now);
                    Heard::Aside
                }
                None if line == READY => Heard::Ready,
                None => Heard::Kept,
            });
            Ok(Start { begin, answers: Answers::Heard(hears), log })
        });
        let told = move |s: &Status| {
            // Its own by now, or nobody's.
            if s.state != Standing::Starting {
                drop(lock(&holding).take());
            }
            // Its evenings went with it.
            if !matches!(s.state, Standing::Starting | Standing::Running) {
                over(Vec::new());
            }
            heard(s);
        };
        let host = Host::new("cinema", true, waits, prepare, || None, told).map_err(|e| e.to_string())?;
        Ok(Self { host, word, ports })
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The cinema in `pack`, if there is one.
fn parts(pack: &Pack, home: PathBuf) -> Option<Parts> {
    let folder = pack.app(FOLDER);
    let main = folder.join(PROGRAM);
    main.is_file().then(|| Parts {
        program: pack.python(),
        args: vec!["-X".into(), "utf8".into(), main.into()],
        folders: vec![pack.python_folder(), folder],
        home,
        name: BOX,
    })
}

static CINEMA: OnceLock<Cinema> = OnceLock::new();
static TELLS: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

/// The pack it is in: the brain's, or its own, `cinema` beside `exe`.
fn pack(brain: Option<&Pack>, exe: Option<&Path>) -> Option<Pack> {
    let program = format!("{FOLDER}\\{PROGRAM}");
    let brains = brain.filter(|pack| pack.app(&program).is_file()).cloned();
    brains.or_else(|| Pack::with(exe?.parent()?.join(FOLDER), &program))
}

/// At start: find the cinema, and run it if it is switched on. `heard` hears,
/// on a thread of its own, whenever there is something new to say of it
/// ([`status`], [`here`]).
pub(crate) fn init(heard: impl Fn() + Send + Sync + 'static) {
    let _ = TELLS.set(Box::new(heard));
    let found = pack(brain_host::pack(), std::env::current_exe().ok().as_deref());
    let Some(parts) = found.and_then(|pack| parts(&pack, brain_host::home())) else {
        tracing::info!("the cinema: none beside the desk to run");
        return;
    };
    let heard = |s: &Status| {
        match &s.why {
            Some(why) => tracing::warn!(state = ?s.state, "the cinema: {why}"),
            None => tracing::info!(state = ?s.state, "the cinema"),
        }
        changed();
    };
    match Cinema::new(parts, WAITS, Arc::new(cinema_door::words), heard) {
        Ok(cinema) => {
            let on = crate::settings::peek(|s| s.cinema.on);
            CINEMA.get_or_init(|| cinema).host.want(on);
            if !on {
                // Its films are large, and one whose end was cut short left
                // them: it sees to that itself as it starts, if it does.
                std::thread::spawn(|| BOX.forget());
            }
            // Settings may have asked before there was one.
            changed();
        }
        Err(e) => tracing::warn!("the cinema can't be run here: {e}"),
    }
}

/// Something of it, of its door or of what the owner says of it is new.
pub(crate) fn changed() {
    if let Some(tell) = TELLS.get() {
        tell();
    }
}

/// How the cinema stands, for Settings › Plex.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Stands {
    /// This copy of the desk has one.
    pub there: bool,
    pub on: bool,
    pub state: Standing,
    pub why: Option<String>,
}

#[must_use]
pub fn status() -> Stands {
    let on = crate::settings::peek(|s| s.cinema.on);
    match CINEMA.get().map(|c| c.host.status()) {
        Some(s) => Stands { there: true, on, state: s.state, why: s.why },
        None => Stands { there: false, on, state: Standing::Off, why: None },
    }
}

/// What the brain is told of it: `companion_protocol.py`'s `CinemaHere`, but
/// for its `type`. No `Debug`: the word is in it.
#[derive(Clone, PartialEq, Eq, Serialize)]
pub struct Here {
    /// 0 while there is none.
    port: u16,
    word: String,
    address: String,
    door: cinema_door::Opened,
    wants: String,
    why: String,
    line: Option<u32>,
    disk: Option<u32>,
}

/// The most either may be, as the protocol has it.
const MOST_SAID: u32 = 100_000;

fn here_of(cinema: Option<(&str, u16, &Status)>, said: &crate::settings::Cinema, converter: bool, door: &cinema_door::Status, wants: Option<String>) -> Here {
    let number = |n: Option<u32>| n.filter(|n| (1..=MOST_SAID).contains(n));
    let none = Here {
        port: 0,
        word: String::new(),
        address: String::new(),
        door: cinema_door::Opened::Shut,
        wants: String::new(),
        why: String::new(),
        line: number(said.line),
        disk: number(said.disk),
    };
    let Some((word, port, stands)) = cinema else { return Here { wants: NONE.to_owned(), ..none } };
    if !said.on {
        return Here { wants: OFF.to_owned(), ..none };
    }
    let wants = match (&stands.why, wants) {
        (Some(why), _) if stands.state == Standing::Failed => Some(format!("It doesn't run. {why}")),
        _ if !converter => Some("Its converter isn't here yet.".to_owned()),
        (_, wants) => wants,
    };
    Here {
        port,
        word: word.to_owned(),
        address: if said.name.is_empty() { String::new() } else { format!("https://{}", said.name) },
        // One that is only being tried leads nobody to an evening.
        door: if door.evening { door.opened } else { cinema_door::Opened::Shut },
        wants: wants.map(|w| format!("{w} {SEEN_TO}").chars().take(300).collect()).unwrap_or_default(),
        why: door.why.iter().flat_map(|why| why.chars()).take(300).collect(),
        ..none
    }
}

/// How it stands, for a brain on this PC: his page asks, and tells him. It
/// waits for Windows, which is asked for its rule.
#[must_use]
pub fn here() -> Here {
    let said = crate::settings::peek(|s| s.cinema.clone());
    let wants = if said.on && CINEMA.get().is_some() { cinema_door::wants() } else { None };
    let stands = CINEMA.get().map(|c| (c, c.host.status()));
    let cinema = stands.as_ref().map(|(c, stands)| (c.word.as_str(), c.ports.fritz, stands));
    here_of(cinema, &said, converter::program(&brain_host::home()).is_file(), &cinema_door::status(), wants)
}

/// Whether there is one, and it is to run: Settings has a row for its
/// converter then.
pub(crate) fn wanted() -> bool {
    CINEMA.get().is_some() && crate::settings::peek(|s| s.cinema.on)
}

/// Settings › Plex's switch. What comes of it is heard as `init` was told.
pub(crate) fn set_on(on: bool) -> Result<(), String> {
    let c = CINEMA.get().ok_or(NONE)?;
    // Asked while the settings are held, so what it is asked last is what is
    // saved last.
    crate::settings::update(|s| {
        s.cinema.on = on;
        c.host.want(on);
    });
    cinema_door::look();
    changed();
    Ok(())
}

/// Whether there is one to see out before Fritz goes.
pub(crate) fn is_up() -> bool {
    CINEMA.get().is_some_and(|c| c.host.status().state != Standing::Off)
}

/// As Fritz quits: ask it to stop, its door first. It is waited for in
/// [`see_out`].
pub(crate) fn let_go() {
    cinema_door::let_go();
    if let Some(c) = CINEMA.get() {
        c.host.want(false);
    }
}

/// How long it is waited for once the brain has gone. Its job ends it after
/// that, and nothing of it is worth more.
pub(crate) const SEE_OUT: Duration = Duration::from_secs(3);

/// Wait until it has gone, `most` at most.
pub(crate) fn see_out(most: Duration) {
    if let Some(c) = CINEMA.get() {
        if !c.host.wait_until(most, |s| s.state == Standing::Off) {
            tracing::warn!("the cinema hadn't stopped as Fritz quit: the job ends it");
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::{self, BufRead, Read};
    use std::net::TcpStream;
    use std::os::windows::io::{FromRawSocket, RawSocket};
    use std::os::windows::process::CommandExt;
    use std::process::Command;
    use std::thread;
    use std::time::Instant;

    use windows::Win32::Networking::WinSock::{WSASocketW, FROM_PROTOCOL_INFO, WSAPROTOCOL_INFOW, WSA_FLAG_OVERLAPPED};

    use super::*;

    const LONG: Duration = Duration::from_secs(60);

    /// This test program again, as the cinema. It isn't run with the others.
    const CHILD: [&str; 4] = ["cinema_host::tests::the_cinemas_part", "--exact", "--ignored", "--nocapture"];

    /// What the stand-in is told besides, by a file in its folder.
    const TRIES: &str = "tries.json";

    fn refused<T>(tried: io::Result<T>) -> String {
        tried.map_or_else(|e| format!("no ({:?})", e.kind()), |_| "yes".into())
    }

    /// Not a test: what this program does when it is started as the cinema.
    /// By hand, with nothing on its input, it does nothing.
    #[test]
    #[ignore = "a part of another test: it is started by it"]
    fn the_cinemas_part() {
        let mut line = String::new();
        io::stdin().lock().read_line(&mut line).unwrap();
        if line.is_empty() {
            return;
        }
        let told: serde_json::Value = serde_json::from_str(&line).unwrap();
        // Winsock is awake only once something was asked of it.
        let _ = TcpListener::bind((Ipv4Addr::LOCALHOST, 0));
        let mine = |whose: &str| {
            let hex = told["doors"][whose].as_str().unwrap();
            let bytes: Vec<u8> = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap()).collect();
            assert_eq!(bytes.len(), size_of::<WSAPROTOCOL_INFOW>());
            // SAFETY: as many bytes as the structure has, of one that was.
            unsafe {
                let shared = std::ptr::read_unaligned(bytes.as_ptr().cast::<WSAPROTOCOL_INFOW>());
                let any = FROM_PROTOCOL_INFO;
                let socket = WSASocketW(any, any, any, Some(&shared), 0, WSA_FLAG_OVERLAPPED).unwrap();
                TcpListener::from_raw_socket(socket.0 as RawSocket)
            }
        };
        let here = std::env::current_exe().unwrap().parent().unwrap().to_owned();
        let tries: serde_json::Value = serde_json::from_slice(&fs::read(here.join(TRIES)).unwrap()).unwrap();
        let file = tries["file"].as_str().unwrap();
        println!("reads what lies beside: {}", refused(fs::read(file)));
        println!("writes in its own folder: {}", refused(fs::write(here.join("mine.txt"), "x")));
        // It may, and that is in the box as it is.
        let there = format!("type \"{file}\"");
        let program = Command::new("cmd.exe").args(["/d", "/c"]).raw_arg(there).creation_flags(0x0800_0000).status();
        println!("a program it starts reads it: {}", refused(program.and_then(|s| s.success().then_some(()).ok_or_else(|| io::Error::other("it couldn't")))));
        println!("told of a converter: {}", Path::new(told["converter"].as_str().unwrap()).ends_with(r"converter\ffmpeg.exe"));
        let at = (Ipv4Addr::LOCALHOST, tries["port"].as_u64().unwrap() as u16);
        println!("reaches another program: {}", refused(TcpStream::connect_timeout(&at.into(), Duration::from_secs(3))));
        let names: Vec<_> = std::env::vars_os().map(|(name, _)| name.into_string().unwrap()).collect();
        println!("knows of: {}", names.join(" "));
        println!("has a side door: {}", mine("side").set_nonblocking(true).is_ok());
        println!("{ROOMS}[\"{}\"]", "W".repeat(43));
        for whose in ["fritz", "page"] {
            let (door, word) = (mine(whose), told["word"].as_str().unwrap().to_owned());
            thread::spawn(move || {
                for caller in door.incoming() {
                    let _ = write!(caller.unwrap(), "{whose} {word}");
                }
            });
        }
        println!("{READY}");
        let _ = io::copy(&mut io::stdin(), &mut io::sink());
        println!("it was let go");
        std::process::exit(0);
    }

    fn said_at(port: u16) -> io::Result<String> {
        let mut caller = TcpStream::connect_timeout(&(Ipv4Addr::LOCALHOST, port).into(), Duration::from_secs(5))?;
        caller.set_read_timeout(Some(LONG))?;
        let mut said = String::new();
        caller.read_to_string(&mut said).map(|_| said)
    }

    fn quick() -> Waits {
        Waits { stop: LONG, start: LONG, again: [Duration::from_millis(20); 4], ..WAITS }
    }

    fn comes_to(c: &Cinema, state: Standing) {
        assert!(c.host.wait_until(LONG, |s| s.state == state), "{state:?}: {:?}", c.host.status());
    }

    /// All of it but the program itself: the box, the word, the doors, and
    /// that it is started anew at the same ones.
    #[test]
    fn it_runs_in_its_box_and_answers_at_its_doors() {
        let home = crate::scratch::run().join("cinema-host");
        let _ = fs::remove_dir_all(&home);
        let folder = home.join("program");
        fs::create_dir_all(&folder).unwrap();
        let program = folder.join("stand in.exe");
        fs::copy(std::env::current_exe().unwrap(), &program).unwrap();
        let (secret, other) = (home.join("secret.txt"), TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap());
        fs::write(&secret, "the owner's").unwrap();
        let tries = serde_json::json!({ "file": secret, "port": other.local_addr().unwrap().port() });
        fs::write(folder.join(TRIES), tries.to_string()).unwrap();
        let parts = Parts {
            program,
            args: CHILD.map(OsString::from).to_vec(),
            folders: vec![folder],
            home: home.clone(),
            name: Name("com.divora.fritz.cinema.test"),
        };
        let heard = Arc::<Mutex<Vec<Vec<String>>>>::default();
        let hears = heard.clone();
        let c = Cinema::new(parts, quick(), Arc::new(move |w| lock(&hears).push(w)), |_| {}).unwrap();
        let (fritz, page) = (c.ports.fritz, c.ports.page);
        assert_ne!(fritz, page);
        assert!(said_at(fritz).is_err() && said_at(page).is_err(), "nobody is kept waiting while it is off");
        let log = || fs::read_to_string(home.join(r"logs\cinema.log")).unwrap();
        for times in 1..=2 {
            c.host.want(true);
            comes_to(&c, Standing::Running);
            assert_eq!(said_at(fritz).unwrap(), format!("fritz {}", c.word), "{}", log());
            assert_eq!(said_at(page).unwrap(), format!("page {}", c.word));
            c.host.want(false);
            comes_to(&c, Standing::Off);
            assert!(said_at(fritz).is_err() && said_at(page).is_err());
            assert_eq!(log().matches("it was let go").count(), times);
        }
        let log = log();
        assert!(log.contains("told of a converter: true"), "{log}");
        for what in ["reads what lies beside", "writes in its own folder", "a program it starts reads it", "reaches another program"] {
            assert!(log.contains(&format!("{what}: no (")), "{what}: {log}");
        }
        assert!(log.contains("reads what lies beside: no (PermissionDenied)"), "{log}");
        // Windows adds the last two itself: a folder of the box's own, which
        // goes when the box does.
        let knows = log.split("knows of: ").nth(1).unwrap().lines().next().unwrap();
        assert_eq!(knows, "SYSTEMROOT LOCALAPPDATA TEMP TMP");
        assert!(!log.contains(&c.word), "its word is in no file");
        // Nor are those of its evenings, which the desk hears, and that they
        // are over as it goes.
        assert!(log.contains("has a side door: true") && !log.contains("WWW") && !log.contains(ROOMS), "{log}");
        let heard = lock(&heard);
        assert_eq!(heard.iter().filter(|w| **w == ["W".repeat(43)]).count(), 2, "{heard:?}");
        assert!(heard.last().unwrap().is_empty());
    }

    #[test]
    fn its_words_are_words_or_none() {
        let (one, two) = ("aB3_-".repeat(9)[..43].to_owned(), "b".repeat(43));
        let line = |words: &[&String]| format!("{ROOMS}{}", serde_json::json!(words));
        assert_eq!(rooms(&line(&[&one, &two])), Some(vec![one.clone(), two]));
        assert_eq!(rooms(&line(&[])), Some(vec![]));
        // What isn't one would be read as a pattern, by Caddy.
        for not in [line(&[&one, &"x".to_owned()]), line(&[&".".repeat(43)]), line(&[&one; 5]), format!("{ROOMS}no list")] {
            assert_eq!(rooms(&not), Some(vec![]), "{not}");
        }
        assert_eq!(rooms("2026-12-29 INFO rooms []"), None);
    }

    /// One whose program isn't there is told as his brain's is, and holds
    /// neither door.
    #[test]
    fn one_that_cant_be_started_says_so() {
        let home = crate::scratch::run().join("cinema-none");
        fs::create_dir_all(&home).unwrap();
        let parts = Parts {
            program: home.join("none.exe"),
            args: Vec::new(),
            folders: vec![home.clone()],
            home,
            name: Name("com.divora.fritz.cinema.none"),
        };
        let c = Cinema::new(parts, quick(), Arc::new(|_| {}), |_| {}).unwrap();
        c.host.want(true);
        comes_to(&c, Standing::Failed);
        assert!(c.host.status().why.unwrap().starts_with("It couldn't be started: "));
        assert!(said_at(c.ports.fritz).is_err());
        c.host.want(false);
        comes_to(&c, Standing::Off);
    }

    #[test]
    fn it_is_what_the_pack_has() {
        let there = crate::scratch::run().join("cinema-pack");
        let pack = Pack::find(None, true, Some(there.clone().into()));
        assert!(pack.is_none(), "no pack at all");
        for file in [r"python\python.exe", r"app\main_local.py", r"app\main_discord.py"] {
            let at = there.join(file);
            fs::create_dir_all(at.parent().unwrap()).unwrap();
            fs::write(at, "").unwrap();
        }
        let pack = Pack::find(None, true, Some(there.clone().into())).unwrap();
        assert!(parts(&pack, there.clone()).is_none(), "one from before the cinema");
        let main = there.join(r"app\cinema\__main__.py");
        fs::create_dir_all(main.parent().unwrap()).unwrap();
        fs::write(&main, "").unwrap();
        let p = parts(&pack, there.clone()).unwrap();
        assert_eq!(p.program, there.join(r"python\python.exe"));
        assert_eq!(p.args, ["-X".into(), "utf8".into(), OsString::from(main)]);
        assert_eq!(p.folders, [there.join("python"), there.join(r"app\cinema")], "his own files aren't among them");
    }

    /// What the two sides call by the same names.
    #[test]
    fn its_program_and_fritz_know_what_it_is_told() {
        let main = include_str!("../../../cinema/__main__.py");
        assert!(main.contains(&format!("READY = \"{READY}\"")), "{READY}");
        assert!(main.contains(&format!("ROOMS = \"{ROOMS}\"")), "{ROOMS}");
        assert!(include_str!("../../../cinema/rooms.py").lines().any(|l| l == format!("MOST_ROOMS = {MOST_ROOMS}")));
        for said in ["said[\"word\"]", "said[\"doors\"][whose]", "said[\"converter\"]", "(\"fritz\", \"page\", \"side\")", "bytes.fromhex("] {
            assert!(main.contains(said), "{said}");
        }
        let (films, order) = (include_str!("../../../cinema/films.py"), include_str!("../../../cinema/order.py"));
        assert!(films.contains("MOST_FILMS = 4\n") && order.contains("HANDLES = 3 ") && MOST == 1 + 4 * 3);
    }

    /// The same without a brain in it, and which of the two it is.
    #[test]
    fn it_may_have_a_pack_of_its_own() {
        let there = crate::scratch::run().join("cinema-alone");
        let exe = there.join("fritz.exe");
        let put = |file: &str| {
            let at = there.join(file);
            fs::create_dir_all(at.parent().unwrap()).unwrap();
            fs::write(at, "").unwrap();
        };
        assert!(pack(None, Some(&exe)).is_none() && pack(None, None).is_none());
        put(r"cinema\python\python.exe");
        assert!(pack(None, Some(&exe)).is_none(), "a Python alone");
        put(r"cinema\app\cinema\__main__.py");
        let its = pack(None, Some(&exe)).unwrap();
        assert_eq!(parts(&its, there.clone()).unwrap().program, there.join(r"cinema\python\python.exe"));
        // The brain's has it as well, and is what the installer brings.
        for file in [r"brain\python\python.exe", r"brain\app\main_local.py", r"brain\app\main_discord.py"] {
            put(file);
        }
        let brain = Pack::find(Some(&exe), false, None).unwrap();
        assert!(pack(Some(&brain), Some(&exe)).unwrap().python().starts_with(there.join("cinema")), "one from before it");
        put(r"brain\app\cinema\__main__.py");
        assert!(pack(Some(&brain), Some(&exe)).unwrap().python().starts_with(there.join("brain")));
    }

    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let stands = |there, on, state, why: Option<&str>| Stands { there, on, state, why: why.map(str::to_owned) };
        for (name, status) in [
            ("none", stands(false, false, Standing::Off, None)),
            ("off", stands(true, false, Standing::Off, None)),
            ("on", stands(true, true, Standing::Running, None)),
            ("failed", stands(true, true, Standing::Failed, Some("It broke off."))),
        ] {
            assert_eq!(serde_json::to_value(status).unwrap(), fixture["cinemaSamples"][name], "{name}");
        }
    }

    /// companion_protocol.py's CinemaHere, field by field, and what it says
    /// before an evening can be opened.
    #[test]
    fn the_brain_is_told_how_it_stands() {
        use crate::cinema_door::Opened;
        use crate::settings::Cinema as Said;
        let on = Said { on: true, name: "cinema.test".into(), line: Some(460), disk: None };
        let stands = |state, why: Option<&str>| Status { state, why: why.map(str::to_owned), ..Status::none() };
        let up = stands(Standing::Running, None);
        let door = cinema_door::Status { opened: Opened::Open, evening: true, ..cinema_door::tests::nothing() };
        let told = |up: &Status, said: &Said, converter, door: &cinema_door::Status, wants: Option<&str>| {
            serde_json::to_value(here_of(Some(("w", 5000, up)), said, converter, door, wants.map(str::to_owned))).unwrap()
        };
        assert_eq!(
            told(&up, &on, true, &door, None),
            serde_json::json!({ "port": 5000, "word": "w", "address": "https://cinema.test", "door": "open", "wants": "", "why": "",
                                "line": 460, "disk": null })
        );
        let protocol = include_str!("../../../companion_protocol.py").replace("\r\n", "\n");
        let its = &protocol[protocol.find("class CinemaHere(").unwrap()..];
        for field in ["port: int", "word: str", "address: str", "door: CinemaDoor", "wants: str", "why: str", "line: int | None", "disk: int | None"] {
            assert!(its[..its.find("\n\n\n").unwrap()].contains(&format!("\n    {field}")), "{field}");
        }
        assert!(protocol.contains(r#"CinemaDoor = Literal["shut", "opening", "open", "failed"]"#));

        // Tried, with no evening on, it leads to none.
        let tried = cinema_door::Status { evening: false, ..door.clone() };
        assert_eq!(told(&up, &on, true, &tried, None)["door"], "shut");
        let shut = cinema_door::Status { opened: Opened::Failed, why: Some("The port is taken.".into()), ..door.clone() };
        assert_eq!((&told(&up, &on, true, &shut, None)["door"], &told(&up, &on, true, &shut, None)["why"]), (&"failed".into(), &"The port is taken.".into()));

        let wants = |told: serde_json::Value| told["wants"].as_str().unwrap().replace(SEEN_TO, "").trim().to_owned();
        assert_eq!(wants(told(&up, &on, false, &door, Some("It has no name yet."))), "Its converter isn't here yet.");
        assert_eq!(wants(told(&up, &on, true, &door, Some("It has no name yet."))), "It has no name yet.");
        let failed = stands(Standing::Failed, Some("It broke off."));
        assert_eq!(wants(told(&failed, &on, true, &door, None)), "It doesn't run. It broke off.");
        // It is started again by itself, and he finds it at the same port.
        let waiting = told(&stands(Standing::Waiting, Some("It broke off.")), &on, true, &door, None);
        assert_eq!((&waiting["port"], &waiting["wants"]), (&5000.into(), &"".into()));

        let off = told(&up, &Said { on: false, line: Some(0), ..on.clone() }, true, &door, None);
        assert_eq!((&off["port"], &off["word"], &off["wants"], &off["line"]), (&0.into(), &"".into(), &OFF.into(), &serde_json::Value::Null));
        let none = serde_json::to_value(here_of(None, &on, true, &door, None)).unwrap();
        assert_eq!((&none["port"], &none["wants"]), (&0.into(), &NONE.into()));
    }

    /// A brain's pack, or one with the cinema alone.
    fn tried_pack() -> Pack {
        let named = std::env::var_os("FRITZ_BRAIN_PACK").map(PathBuf::from);
        named.and_then(|at| Pack::with(at, &format!("{FOLDER}\\{PROGRAM}"))).expect("FRITZ_BRAIN_PACK names no pack")
    }

    /// What scripts/try_cinema.py is told, in Fritz's place.
    fn tried(c: &Cinema) -> [(&str, String); 2] {
        [("FRITZ_TRY_CINEMA", c.ports.fritz.to_string()), ("FRITZ_TRY_WORD", c.word.clone())]
    }

    /// A live check, by hand, with a real pack:
    /// `cargo test -- --ignored --nocapture the_real_cinema`. It is run as
    /// the desk runs it, and scripts/try_cinema.py beside it, with Fritz's
    /// side of the talk, on the pack's own Python.
    #[test]
    #[ignore = "needs a brain pack, named by FRITZ_BRAIN_PACK"]
    fn the_real_cinema() {
        let pack = tried_pack();
        let home = crate::scratch::run().join("cinema-real");
        let _ = fs::remove_dir_all(&home);
        let parts = Parts { name: Name("com.divora.fritz.cinema.real"), ..parts(&pack, home.clone()).expect("no cinema in it") };
        let began = Instant::now();
        let c = Cinema::new(parts, WAITS, Arc::new(|_| {}), move |s| println!("{:?} {s:?}", began.elapsed())).unwrap();
        for _ in 0..2 {
            c.host.want(true);
            assert!(c.host.wait_until(LONG, |s| matches!(s.state, Standing::Running | Standing::Failed)));
            assert_eq!(c.host.status().state, Standing::Running);
            // Fetched while it runs, as Settings does.
            if let Some(ffmpeg) = std::env::var_os("FRITZ_TRY_FFMPEG") {
                fs::copy(ffmpeg, converter::program(&home)).unwrap();
            }
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap();
            let mut fritz = Command::new(std::env::var_os("FRITZ_TRY_PYTHON").map_or_else(|| pack.python(), PathBuf::from));
            fritz.args(["-X", "utf8"]).arg(root.join(r"scripts\try_cinema.py")).arg(c.ports.page.to_string()).envs(tried(&c));
            assert!(fritz.status().unwrap().success());
            c.host.want(false);
            comes_to(&c, Standing::Off);
        }
        let log = fs::read_to_string(home.join(r"logs\cinema.log")).unwrap();
        println!("{log}");
        assert!(!log.contains(&c.word));
    }

    /// The same once, for an evening that guests come to by the door
    /// (cinema_door.rs's own live check): `make` is given the home and what to
    /// have the words told to, and answers its port and how it stands.
    pub(crate) fn with_a_door(make: impl FnOnce(&Path, &dyn Fn(Words)) -> (u16, Box<dyn Fn() -> String>)) {
        let pack = tried_pack();
        let home = crate::scratch::run().join("cinema-door-real");
        let _ = fs::remove_dir_all(&home);
        let parts = Parts { name: Name("com.divora.fritz.cinema.door"), ..parts(&pack, home.clone()).expect("no cinema in it") };
        let hears = Arc::<Mutex<Option<Words>>>::default();
        let told = hears.clone();
        let words = move |w: Vec<String>| {
            if let Some(hears) = &*lock(&told) {
                hears(w);
            }
        };
        let c = Cinema::new(parts, WAITS, Arc::new(words), |_| {}).unwrap();
        let (port, stands) = make(&home, &|words| *lock(&hears) = Some(words));
        c.host.want(true);
        comes_to(&c, Standing::Running);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap();
        let mut fritz = Command::new(std::env::var_os("FRITZ_TRY_PYTHON").map_or_else(|| pack.python(), PathBuf::from));
        fritz.args(["-X", "utf8"]).arg(root.join(r"scripts\try_cinema.py")).args([c.ports.page.to_string(), port.to_string()]).envs(tried(&c));
        let went = fritz.status().unwrap();
        println!("{}", stands());
        let logs = ["cinema.log", "caddy.log"].map(|name| fs::read_to_string(home.join("logs").join(name)).unwrap());
        println!("{}", logs.join("\n"));
        assert!(went.success());
        assert!(!logs.iter().any(|log| log.contains(ROOMS) || log.contains("reverse_proxy")));
        assert!(!logs[1].contains("remote_addr"), "nobody who came is in its log");
        // One that is started twice for each start would pass otherwise.
        assert!(!logs[1].contains(r#""level":"error""#));
        c.host.want(false);
        comes_to(&c, Standing::Off);
    }
}
