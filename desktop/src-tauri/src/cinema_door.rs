//! The cinema's door (plan 29, C21): what the port the owner forwards at their
//! router leads to, while an evening is on.
//!
//! - **Open only for an evening,** or for the few minutes the owner tries it
//!   for from Settings. The desk opens the port then, and closes it after:
//!   nothing listens there at any other time. Fritz never asks a router for
//!   anything.
//! - **Caddy reads what comes** (web_server.rs), and passes on only what
//!   carries the word of an evening that is on. The cinema says its words
//!   itself (cinema_host.rs). Whatever comes without one is closed on, with
//!   not a byte said and no certificate shown for any other name. Some answers
//!   are its server's own, given before it looks at any of this, and Caddy
//!   can't be kept from them: one line, "400", to plain HTTP at this port; and
//!   to who knows the name, "400", "431" or "501" to what is no whole request,
//!   and an empty "200" to `OPTIONS *`. Over HTTP/2 it is the request that is
//!   closed on, and the line goes when nothing more is asked over it. None of
//!   them says that there is an evening.
//! - **Caddy is boxed in** (cinema_box.rs). It opens nothing itself: the port
//!   is the desk's, handed in as it starts, and the way on to the cinema is a
//!   socket at a file which those two alone share. It reads its own program and
//!   its certificate, and has no network at all: neither the internet nor
//!   another device at home. No other program of this PC is in its reach. Its
//!   control address is off, and it has a cap on its memory.
//! - **A certificate is fetched before** (door_certificate.rs), by a Caddy in
//!   another box, which can call out, as it asks Let's Encrypt for one, and
//!   with that could reach this home's network too. So it has no words and no
//!   way to the cinema, answers nobody, and is there for as long as that takes:
//!   some seconds every other month.
//! - **What it is told,** the words among it, goes over its input alone: into
//!   no file, no log and no command line.
//! - **Who was turned away is counted,** and nothing else of them is kept.
//! - **The name** is led here first, where that is ours to do
//!   (door_name.rs), and again every few minutes while it is open.
//!
//! One thread, the keeper, decides all of this: it hears of each change and
//! settles what is to be. Caddy's log is `logs\caddy.log`.

use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::net::{Ipv4Addr, SocketAddr, TcpListener, UdpSocket};
use std::os::windows::io::{AsRawSocket, RawSocket};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::brain_host::{self, Answers, Heard, Hears, Host, Log, Prepare, Standing, Start, Status as Stands, Waits, LOG_CAP, WAITS};
use crate::cinema_box::{self, Boxed, Name};
use crate::door_certificate::{self, Certificate, Held};
use crate::door_name::{self, Key};
use crate::door_rule::{self, Rule};
use crate::web_server;

/// What Settings › Plex hears as the door changes: a [`Status`], to the
/// control window alone.
pub const STATUS_EVENT: &str = "door:status";

const BOX: Name = Name("com.divora.fritz.door");
/// The other box: what it may do, the first may not.
const FETCHES: Name = Name("com.divora.fritz.door.certificate");
/// The one port a browser asks at by itself.
pub(crate) const PORT: u16 = 443;
/// What Settings has the owner ask for, to try it.
const HELLO: &str = "/hello";
const HELLO_SAYS: &str = "The cinema's door is open.\n";
/// Where the program it is asked about goes back to after Discord's sign-in
/// (cinema/guests.py), with the evening's word in its `state`.
const BACK: &str = "/back";

/// How long things take. A test's are shorter.
#[derive(Clone, Copy)]
struct Times {
    /// It is tried for so long from Settings.
    tried: Duration,
    /// Its name is led here so often while it is open: the address of a home
    /// may change at any time.
    led: Duration,
    /// The first of those is waited for so long before it opens: a certificate
    /// is asked for at once, and only where the name leads.
    led_first: Duration,
    /// What it still wants is looked for so often: nobody says when the owner
    /// has seen to a rule in Windows' own window.
    wanting: Duration,
    /// A new certificate is waited for so long while the old one would do.
    renewed: Duration,
}

const TIMES: Times = Times {
    tried: Duration::from_secs(5 * 60),
    led: Duration::from_secs(5 * 60),
    led_first: Duration::from_secs(10),
    wanting: Duration::from_secs(5),
    renewed: Duration::from_secs(60),
};

/// Let's Encrypt's own, for real.
const OFFICE: &str = "https://acme-v02.api.letsencrypt.org/directory";
/// It stays so long once it is to close, for the cinema's goodbye to come
/// through to every page: longer than those have to hang up by themselves
/// (cinema/in_step.py's BYE_S).
const STOP: Duration = Duration::from_secs(2);
const MEMORY: usize = 1 << 30;
/// Go tidies up when it comes to this.
const MEMORY_WANTED: &str = "400MiB";

/// Each of what is turned away is one of these lines, and only that.
const TURNED: [&str; 2] = [r#"{"logger":"http.log.access"}"#, r#"{"logger":"http.stdlib"}"#];

/// What it serves. No `Debug`: the words are in it.
#[derive(Clone, PartialEq, Eq)]
struct Plan {
    name: String,
    /// With none it is there to fetch one, and serves nobody.
    with: Option<Certificate>,
    words: Vec<String>,
    /// It is being tried, with no evening on.
    hello: bool,
}

impl Plan {
    /// Whether what `self` serves does for `next`. The cinema itself hangs up
    /// on the word of an evening that is over, so nobody is cut off for one.
    /// But nobody stands behind the page it is tried with.
    fn does_for(&self, next: &Self) -> bool {
        self.name == next.name && self.with == next.with && self.hello == next.hello && next.words.iter().all(|w| self.words.contains(w))
    }
}

/// The folders of the door in his, `home`. The program has its own beside
/// them.
fn kept(home: &Path) -> PathBuf {
    home.join("door").join("kept")
}

fn way(home: &Path) -> PathBuf {
    home.join("door").join("way")
}

/// The file the cinema listens at for Caddy (cinema_host.rs), in a folder of
/// its own: Caddy may write there, as it must to call it.
pub(crate) fn cinema_at(home: &Path) -> PathBuf {
    way(home).join("cinema.sock")
}

// ── What Caddy is told ────────────────────────────────────────────────────

/// Its settings: one name, the words, one place to pass on to, and that is
/// all it has. `door` is the port's socket, by its number in the desk, and
/// `issuer` who signs its certificate, if it is to have one fetched.
fn settings(plan: &Plan, door: RawSocket, home: &Path, issuer: fn() -> Value) -> Value {
    let close = json!({ "handler": "static_response", "abort": true });
    let unsaid = json!({ "handler": "vars", "log_skip": true });
    let on = json!({
        "handler": "reverse_proxy",
        "upstreams": [{ "dial": format!("unix/{}", cinema_at(home).display()).replace('\\', "/") }],
        // Nobody's address goes further than this.
        "headers": { "request": { "delete": ["X-Forwarded-*", "Via"] } },
        "transport": {
            "protocol": "http",
            "compression": false,
            "versions": ["1.1"],
            "dial_timeout": "5s",
            // Less than the cinema waits for the next to be asked of it.
            "keep_alive": { "idle_timeout": "5s" },
        },
    });
    let quiet = json!({ "handler": "headers", "response": { "deferred": true, "delete": ["Via", "Server"] } });
    let mut routes = Vec::new();
    if !plan.words.is_empty() {
        let any = plan.words.join("|");
        let state = json!({ "{http.request.uri.query.state}": { "pattern": format!("^(?:{any})\\.") } });
        routes.push(json!({
            "match": [
                { "host": [plan.name], "path_regexp": { "pattern": format!("^/(?:{any})/") } },
                { "host": [plan.name], "path": [BACK], "vars_regexp": state },
            ],
            "handle": [unsaid, quiet, on],
            "terminal": true,
        }));
    }
    if plan.hello {
        let says = json!({
            "handler": "static_response",
            "headers": { "Content-Type": ["text/plain; charset=utf-8"], "Cache-Control": ["no-store"] },
            "body": HELLO_SAYS,
        });
        routes.push(json!({ "match": [{ "host": [plan.name], "path": [HELLO] }], "handle": [unsaid, quiet, says], "terminal": true }));
    }
    routes.push(json!({ "match": [{ "host": [plan.name] }], "handle": [close], "terminal": true }));
    routes.push(json!({ "handle": [close] }));
    let gone = ["request", "bytes_read", "user_id", "duration", "size", "status", "resp_headers", "ts"];
    let gone: serde_json::Map<String, Value> = gone.iter().map(|k| ((*k).to_owned(), json!({ "filter": "delete" }))).collect();
    let mut alpn = vec!["h2", "http/1.1"];
    let (mut apps, https) = match &plan.with {
        Some(it) => {
            let tls = json!({
                "certificates": { "load_files": [{ "certificate": it.is, "key": it.key }] },
                // It keeps nothing, and has nobody to ask.
                "disable_ocsp_stapling": true,
                "disable_storage_check": true,
                "disable_storage_clean": true,
            });
            (json!({ "tls": tls }), json!({ "disable": true }))
        }
        None => {
            alpn.push("acme-tls/1");
            let apps = json!({
                // Nothing of its own among what this PC trusts, whoever signs.
                "pki": { "certificate_authorities": { "local": { "install_trust": false } } },
                "tls": { "automation": { "policies": [{ "subjects": [plan.name], "issuers": [issuer()] }] } },
            });
            (apps, json!({ "disable_redirects": true }))
        }
    };
    apps["http"] = json!({
        "grace_period": "1s",
        "servers": { "door": {
            "listen": [format!("fd/{door}")],
            "protocols": ["h1", "h2"],
            "read_header_timeout": "5s",
            // All of it: nobody holds a line with a body that never comes. The
            // clock's own line is no request any more, and has no such end.
            "read_timeout": "10s",
            "idle_timeout": "60s",
            "max_header_bytes": 16384,
            "automatic_https": https,
            "tls_connection_policies": [
                { "match": { "sni": [plan.name] }, "alpn": alpn },
                { "drop": true },
            ],
            "routes": routes,
            "errors": { "routes": [{ "handle": [close] }] },
            "logs": {},
        } },
    });
    // One that serves has nothing to say of certificates but who asked for
    // what. One that fetches does, and leaves out who came.
    let mut aside = vec!["http.log", "http.handlers", "http.stdlib"];
    if plan.with.is_some() {
        aside.push("tls");
    }
    let whose: serde_json::Map<String, Value> = ["remote", "remote_addr", "server_name"].iter().map(|k| ((*k).to_owned(), json!({ "filter": "delete" }))).collect();
    json!({
        "admin": { "disabled": true, "config": { "persist": false } },
        "storage": { "module": "file_system", "root": kept(home) },
        "logging": { "logs": {
            "default": {
                "level": "INFO",
                "writer": { "output": "stdout" },
                "exclude": aside,
                "encoder": { "format": "filter", "wrap": { "format": "json" }, "fields": whose },
            },
            "turned": {
                "level": "DEBUG",
                "writer": { "output": "stdout" },
                "include": ["http.log.access", "http.stdlib"],
                "encoder": {
                    "format": "filter",
                    "wrap": { "format": "json", "message_key": "", "level_key": "", "time_key": "" },
                    "fields": gone,
                },
            },
        } },
        "apps": apps,
    })
}

/// Who signs its certificate. That the name is ours is shown at the port
/// itself, which is the only one there is; Caddy would open that a second
/// time, so it is given another of this PC's that nobody calls.
fn lets_encrypt() -> Value {
    let free = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).and_then(|l| l.local_addr()).map_or(0, |a| a.port());
    json!({
        "module": "acme",
        "ca": OFFICE,
        "challenges": { "http": { "disabled": true }, "tls-alpn": { "alternate_port": free }, "bind_host": "127.0.0.1" },
    })
}

// ── What it says ──────────────────────────────────────────────────────────

/// How something went that is somebody else's to do.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Went {
    pub well: bool,
    pub why: Option<String>,
}

impl From<Result<(), String>> for Went {
    fn from(went: Result<(), String>) -> Self {
        Self { well: went.is_ok(), why: went.err() }
    }
}

/// One of Caddy's lines, as much of it as counts.
#[derive(Deserialize)]
struct Line {
    #[serde(default)]
    logger: String,
    #[serde(default)]
    msg: String,
    #[serde(default)]
    error: String,
}

/// Why no certificate was given, for the owner: what is theirs to do, where it
/// is known.
fn refusal(error: &str) -> String {
    let has = |what: &str| error.contains(what);
    if has("rateLimited") && (has("failed authorizations") || has("authorization-failures")) {
        "Let's Encrypt has come too often in vain, and waits. See to the port and the name first, and try again in an hour."
    } else if has("rateLimited") {
        "Let's Encrypt was asked for too many this week. It gives another in a few days."
    } else if has("acme:error:dns") || has("no valid A records") {
        "Let's Encrypt doesn't find the name. A new one can take some minutes to be known."
    } else if has("acme:error:connection") || has("acme:error:tls") || has("acme:error:unauthorized") {
        "Let's Encrypt came to the name and didn't meet him there. Either the port isn't forwarded to this PC, or the name leads elsewhere."
    } else if has("acme:error:rejectedIdentifier") {
        "Let's Encrypt gives none for that name."
    } else {
        "Let's Encrypt couldn't be asked, or gave none: caddy.log in his logs has what was said."
    }
    .to_owned()
}

/// Hears Caddy: when it is up, whom it turned away, and how its certificate
/// does.
fn hears(notes: Arc<Mutex<Notes>>, changed: Sender<Message>) -> Hears {
    // Whoever signs it comes to the port then, more than once, and leaves
    // again: that is nobody who was turned away.
    let mut asking = false;
    Box::new(move |line| {
        if TURNED.contains(&line) {
            if !asking || line == TURNED[0] {
                *lock(&notes).turned.get_or_insert(0) += 1;
            }
            return Heard::Aside;
        }
        let Ok(said) = serde_json::from_str::<Line>(line) else { return Heard::Kept };
        let went = match said.msg.as_str() {
            "serving initial configuration" => return Heard::Ready,
            "obtaining certificate" | "renewing certificate" => {
                asking = true;
                return Heard::Kept;
            }
            "certificate obtained successfully" | "certificate renewed successfully" => Ok(()),
            "will retry" | "could not get certificate from issuer" if said.logger.starts_with("tls.") => Err(refusal(&said.error)),
            _ => return Heard::Kept,
        };
        asking = false;
        lock(&notes).certificate = Some(went.into());
        let _ = changed.send(Message::Look);
        Heard::Kept
    })
}

// ── The keeper ────────────────────────────────────────────────────────────

/// Has a name led here; it may take a while.
type Lead = Box<dyn FnOnce() -> Result<(), String> + Send>;

/// How to have the name that is given led here: None where that isn't his to do.
type Leads = Box<dyn Fn(&str) -> Option<Lead> + Send + Sync>;

/// What this PC and the world are to it. A test has others.
struct Ways {
    home: PathBuf,
    /// The box it serves in, and the one a certificate is fetched in.
    name: Name,
    fetches: Name,
    /// Where it listens.
    at: SocketAddr,
    waits: Waits,
    times: Times,
    program: fn(&Path) -> Option<PathBuf>,
    args: Vec<OsString>,
    issuer: fn() -> Value,
    /// What its door is called, if the cinema is switched on.
    called: Box<dyn Fn() -> Option<String> + Send + Sync>,
    rule: Box<dyn Fn() -> Rule + Send + Sync>,
    lead: Leads,
    /// Has the PC stay awake, on the keeper's thread, or lets it sleep again.
    awake: Box<dyn Fn(bool) + Send + Sync>,
    /// Hears that something has changed.
    changed: Box<dyn Fn() + Send + Sync>,
}

impl Ways {
    /// The name it can open with now, or what it still wants.
    fn ready(&self) -> Result<String, String> {
        let name = (self.called)().ok_or("The cinema is off.")?;
        if name.is_empty() {
            return Err("It has no name yet.".to_owned());
        }
        (self.program)(&self.home).ok_or("Its web server isn't here yet.")?;
        // Never before: Windows would ask the owner about every port of his.
        match (self.rule)() {
            Rule::There => Ok(name),
            Rule::Missing => Err("Windows lets nobody in at it yet.".to_owned()),
            Rule::Blocked => Err("Windows has a rule that keeps everybody out.".to_owned()),
        }
    }
}

/// What is known of the door as it stands. No `Debug`: the words are in it.
#[derive(Default)]
struct Notes {
    /// What the next start serves.
    plan: Option<Plan>,
    /// How many were turned away, since it was last opened.
    turned: Option<u64>,
    certificate: Option<Went>,
    led: Option<Went>,
    /// It is being tried until then.
    trying: Option<Instant>,
    evening: bool,
    /// Why it isn't open though it should be.
    why: Option<String>,
}

enum Message {
    /// The words of the evenings that are on.
    Words(Vec<String>),
    Try(bool),
    /// Another name, or another key.
    Named,
    /// Something it goes by has changed, or may have.
    Look,
    /// The owner has seen to something: one that was given up is begun again.
    Anew,
    /// The name was led here, or not: which time of asking it was.
    Led(u64, Result<(), String>),
    Over,
}

#[derive(Clone, Copy)]
enum Leading {
    /// Not yet, or not with this name.
    Never,
    Asking { since: Instant },
    Done { at: Instant },
}

struct Keeper {
    ways: Arc<Ways>,
    notes: Arc<Mutex<Notes>>,
    host: Host,
    stands: Arc<Mutex<Stands>>,
    tell: Sender<Message>,
    words: Vec<String>,
    /// See [`Message::Anew`].
    anew: bool,
    /// What the host was asked for.
    serves: Option<Plan>,
    /// Since when a certificate is being fetched, as it was opened.
    fetching: Option<Instant>,
    leading: Leading,
    asked: u64,
    /// It has the PC stay awake.
    awake: bool,
}

impl Keeper {
    fn keep(mut self, messages: &Receiver<Message>) {
        let mut wakes: Option<Instant> = None;
        loop {
            let message = match wakes {
                None => messages.recv().unwrap_or(Message::Over),
                Some(at) => match messages.recv_timeout(at.saturating_duration_since(Instant::now())) {
                    Ok(message) => message,
                    Err(RecvTimeoutError::Timeout) => Message::Look,
                    Err(RecvTimeoutError::Disconnected) => Message::Over,
                },
            };
            let now = Instant::now();
            match message {
                Message::Words(words) => self.words = words,
                Message::Try(on) => {
                    lock(&self.notes).trying = on.then(|| now + self.ways.times.tried);
                    self.anew = on;
                }
                Message::Anew => self.anew = true,
                Message::Named => {
                    (self.leading, self.fetching) = (Leading::Never, None);
                    let mut notes = lock(&self.notes);
                    (notes.led, notes.certificate) = (None, None);
                    drop(notes);
                    // At once, open or not: the owner hears whether it is right.
                    if let Some(name) = (self.ways.called)().filter(|n| !n.is_empty()) {
                        self.lead(&name, now);
                    }
                }
                Message::Look => {}
                Message::Led(asked, went) if asked == self.asked => {
                    self.leading = Leading::Done { at: now };
                    lock(&self.notes).led = Some(went.into());
                }
                Message::Led(..) => continue,
                // His host goes with the keeper, and Caddy with that.
                Message::Over => {
                    if self.serves.is_some() {
                        std::thread::sleep(self.ways.waits.stop);
                    }
                    return;
                }
            }
            wakes = self.settle(now);
            // Nobody may touch this PC for as long as a film lasts.
            if self.awake == self.words.is_empty() {
                self.awake = !self.awake;
                (self.ways.awake)(self.awake);
            }
            self.anew = false;
            (self.ways.changed)();
        }
    }

    /// Make the door what it is to be. When to look again, if nothing is heard
    /// before.
    fn settle(&mut self, now: Instant) -> Option<Instant> {
        let trying = {
            let mut notes = lock(&self.notes);
            // An evening has the door to itself.
            notes.trying = notes.trying.filter(|until| *until > now && self.words.is_empty());
            notes.evening = !self.words.is_empty();
            notes.trying
        };
        let asked_for = !self.words.is_empty() || trying.is_some();
        let ready = if asked_for { self.ways.ready().map(Some) } else { Ok(None) };
        let (name, why) = match ready {
            Ok(name) => (name, None),
            Err(why) => (None, Some(why)),
        };
        {
            let mut notes = lock(&self.notes);
            if let Some(why) = why.as_ref().filter(|_| notes.why != why) {
                tracing::warn!("the cinema's door can't be opened: {why}");
            }
            notes.why = why;
        }
        let Some(name) = name else {
            if self.serves.take().is_some() {
                self.host.want(false);
                let turned = lock(&self.notes).turned.unwrap_or(0);
                tracing::info!("the cinema's door: closed; {turned} were turned away");
            }
            lock(&self.notes).plan = None;
            self.fetching = None;
            let again = asked_for.then(|| now + self.ways.times.wanting);
            return [trying, again].into_iter().flatten().min();
        };
        let due = match self.leading {
            Leading::Never => true,
            Leading::Asking { .. } => false,
            Leading::Done { at } => now >= at + self.ways.times.led,
        };
        if due {
            self.lead(&name, now);
        }
        let first = match self.leading {
            Leading::Asking { since } if self.serves.is_none() => Some(since + self.ways.times.led_first).filter(|until| *until > now),
            _ => None,
        };
        if let Some(until) = first {
            return Some(trying.map_or(until, |t| t.min(until)));
        }
        let plan = match self.certificate(&name, now) {
            Some(it) => Plan { name, with: Some(it), words: self.words.clone(), hello: trying.is_some() },
            None => Plan { name, with: None, words: Vec::new(), hello: false },
        };
        let renewed = self.fetching.filter(|_| plan.with.is_none()).map(|since| since + self.ways.times.renewed).filter(|at| *at > now);
        // Given up for good, as far as the host goes, or waiting to ask for a
        // certificate again, which is longer each time.
        let given_up = self.anew && (lock(&self.stands).state == Standing::Failed || self.refused());
        if !self.serves.as_ref().is_some_and(|serves| serves.does_for(&plan)) {
            let mut notes = lock(&self.notes);
            notes.plan = Some(plan.clone());
            if self.serves.replace(plan).is_none() {
                notes.turned = Some(0);
                drop(notes);
                tracing::info!("the cinema's door: opening");
                self.host.want(true);
            } else {
                drop(notes);
                self.host.again();
            }
        } else if given_up {
            lock(&self.notes).certificate = None;
            self.host.again();
        }
        let again = match self.leading {
            Leading::Done { at } => Some(at + self.ways.times.led),
            _ => None,
        };
        [trying, again, renewed].into_iter().flatten().min()
    }

    /// Whether it is there to fetch a certificate, and was given none.
    fn refused(&self) -> bool {
        self.serves.as_ref().is_some_and(|serves| serves.with.is_none()) && lock(&self.notes).certificate.as_ref().is_some_and(|went| !went.well)
    }

    /// What it is to serve `name` with. None while that is being fetched: it
    /// serves nobody before.
    fn certificate(&mut self, name: &str, now: Instant) -> Option<Certificate> {
        // Nobody is cut off for a newer one.
        if let Some(Plan { with: Some(it), .. }) = self.serves.as_ref().filter(|serves| serves.name == name) {
            return Some(it.clone());
        }
        let held = door_certificate::held(&kept(&self.ways.home), name);
        let mut notes = lock(&self.notes);
        let due = match held {
            Held::Good(it) => {
                notes.certificate = None;
                return Some(it);
            }
            Held::Due(it) => Some(it),
            Held::Nothing => None,
        };
        let since = *self.fetching.get_or_insert_with(|| {
            notes.certificate = None;
            now
        });
        let due = due?;
        let why = match &notes.certificate {
            Some(Went { well: false, why: Some(why) }) => format!("A new one was refused: {why}"),
            _ if now >= since + self.ways.times.renewed => "A new one didn't come in time.".to_owned(),
            _ => return None,
        };
        notes.certificate = Some(Err(format!("Its certificate falls due, and serves until then. {why}")).into());
        Some(due)
    }

    /// Have `name` led here, if that is his to do, on a thread of its own.
    fn lead(&mut self, name: &str, now: Instant) {
        let Some(lead) = (self.ways.lead)(name) else {
            self.leading = Leading::Done { at: now };
            return;
        };
        self.asked += 1;
        let (asked, tell) = (self.asked, self.tell.clone());
        let begun = std::thread::Builder::new().name("door-name".into()).spawn(move || {
            let went = lead();
            if let Err(why) = &went {
                tracing::warn!("the cinema's name couldn't be led here: {why}");
            }
            let _ = tell.send(Message::Led(asked, went));
        });
        self.leading = if begun.is_ok() { Leading::Asking { since: now } } else { Leading::Done { at: now } };
    }
}

struct Door {
    ways: Arc<Ways>,
    notes: Arc<Mutex<Notes>>,
    tell: Sender<Message>,
    stands: Arc<Mutex<Stands>>,
}

impl Door {
    fn new(ways: Ways) -> Result<Self, String> {
        let (ways, notes) = (Arc::new(ways), Arc::<Mutex<Notes>>::default());
        let (tell, messages) = mpsc::channel();
        let (theirs, known, says) = (ways.clone(), notes.clone(), tell.clone());
        let prepare: Prepare = Box::new(move || {
            let ways = theirs.clone();
            let plan = lock(&known).plan.clone().ok_or("It is to be closed.")?;
            let program = (ways.program)(&ways.home).ok_or("Its web server isn't here yet.")?;
            let log = Log::called("caddy.log", &ways.home, LOG_CAP);
            let answers = Answers::Heard(hears(known.clone(), says.clone()));
            Ok(Start { begin: Box::new(move || begin(&ways, &plan, &program)), answers, log })
        });
        let changed = tell.clone();
        let stands = Arc::new(Mutex::new(Stands::none()));
        let now = stands.clone();
        let heard = move |s: &Stands| {
            match &s.why {
                Some(why) => tracing::warn!(state = ?s.state, "the cinema's door: {why}"),
                None => tracing::info!(state = ?s.state, "the cinema's door"),
            }
            *lock(&now) = s.clone();
            let _ = changed.send(Message::Look);
        };
        let host = Host::new("door", true, ways.waits, prepare, || None, heard).map_err(|e| e.to_string())?;
        let keeper = Keeper {
            ways: ways.clone(),
            notes: notes.clone(),
            host,
            stands: stands.clone(),
            tell: tell.clone(),
            words: Vec::new(),
            anew: false,
            serves: None,
            fetching: None,
            leading: Leading::Never,
            asked: 0,
            awake: false,
        };
        std::thread::Builder::new().name("door-keeper".into()).spawn(move || keeper.keep(&messages)).map_err(|e| e.to_string())?;
        Ok(Self { ways, notes, tell, stands })
    }

    fn say(&self, message: Message) {
        let _ = self.tell.send(message);
    }
}

/// Start Caddy at the port, which is opened for it. It is Caddy's alone from
/// then on, and closes with it. It can't be kept open from one Caddy to the
/// next: Windows ties a socket for good to the first program that waits at it,
/// and the second is refused.
fn begin(ways: &Ways, plan: &Plan, program: &Path) -> Result<brain_host::Begun, String> {
    let (kept, way) = (kept(&ways.home), way(&ways.home));
    for folder in [&kept, &way] {
        fs::create_dir_all(folder).map_err(|e| format!("It has no folder: {e}"))?;
    }
    let door = TcpListener::bind(ways.at).map_err(|e| match e.raw_os_error() {
        // WSAEACCES, WSAEADDRINUSE
        Some(10013 | 10048) => format!("Another program on this PC has port {}.", ways.at.port()),
        _ => format!("Windows gave it no port: {e}"),
    })?;
    let told = settings(plan, door.as_raw_socket(), &ways.home, ways.issuer).to_string();
    let its = program.parent().unwrap_or(program);
    let with = plan.with.as_ref().map(|it| it.is.parent().unwrap_or(&it.is));
    let reads: Vec<&Path> = std::iter::once(its).chain(with).collect();
    // Never both: the way to the cinema, and out.
    let (name, writes, calls_out) = if with.is_some() { (ways.name, &way, false) } else { (ways.fetches, &kept, true) };
    let mut env = cinema_box::environment();
    // What it would note for itself goes where its certificates are.
    env.extend(["APPDATA", "USERPROFILE"].map(|name| (name.into(), kept.clone().into())));
    env.push(("GOMEMLIMIT".into(), MEMORY_WANTED.into()));
    let of = Boxed {
        name,
        program,
        args: &ways.args,
        env: &env,
        reads: &reads,
        writes: &[writes],
        memory: Some(MEMORY),
        calls_out,
        sockets: &[&door],
        ..Boxed::default()
    };
    let begun = cinema_box::start(&of, |inside| {
        inside.input.write_all(told.as_bytes()).map_err(|e| format!("It couldn't be told its settings: {e}"))
    });
    // It reads them to their end.
    begun.map(|begun| brain_host::Begun { input: None, ..begun })
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ── The desk's own ────────────────────────────────────────────────────────

static DOOR: OnceLock<Option<Door>> = OnceLock::new();
static TELLS: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

/// `changed` hears, on a thread of the door's, whenever it has.
pub(crate) fn heard_by(changed: impl Fn() + Send + Sync + 'static) {
    let _ = TELLS.set(Box::new(changed));
}

/// Made once there is something for it to do: whoever has no cinema has none.
fn door() -> Option<&'static Door> {
    let made = DOOR.get_or_init(|| {
        let ways = Ways {
            home: brain_host::home(),
            name: BOX,
            fetches: FETCHES,
            at: (Ipv4Addr::UNSPECIFIED, PORT).into(),
            waits: Waits { stop: STOP, start: Duration::from_secs(30), ..WAITS },
            times: TIMES,
            program: web_server::program,
            args: ["run", "--config", "-"].map(OsString::from).to_vec(),
            issuer: lets_encrypt,
            called: Box::new(|| crate::settings::peek(|s| s.cinema.on.then(|| s.cinema.name.clone()))),
            rule: Box::new(door_rule::read),
            lead: Box::new(|name| {
                let key = door_name::key(&brain_host::home());
                let (part, Key::Kept(key)) = (door_name::duck(name)?.to_owned(), key) else { return None };
                Some(Box::new(move || door_name::lead(crate::voice_fetch::winhttp(web_server::USER_AGENT)()?.as_mut(), &part, &key)))
            }),
            awake: Box::new(stay_awake),
            changed: Box::new(|| {
                if let Some(tell) = TELLS.get() {
                    tell();
                }
            }),
        };
        Door::new(ways).inspect_err(|e| tracing::warn!("the cinema can have no door: {e}")).ok()
    });
    made.as_ref()
}

/// Windows has this PC stay awake for as long as this thread says so. Its
/// screen may go dark. On battery Windows does as it likes after some minutes,
/// and a lid that is closed is the owner's own word.
fn stay_awake(on: bool) {
    use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
    // SAFETY: it takes two flags, and gives those that were set before, or none
    // where it is refused.
    let before = unsafe { SetThreadExecutionState(if on { ES_CONTINUOUS | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS }) };
    match (on, before.0) {
        (_, 0) => tracing::warn!("Windows won't be kept awake for the evening"),
        (true, _) => tracing::info!("the PC stays awake for the evening"),
        (false, _) => tracing::info!("the PC may sleep again"),
    }
}

/// The words of the evenings that are on, whenever that changes: the cinema's
/// own, or none once it has gone.
pub(crate) fn words(words: Vec<String>) {
    if !words.is_empty() || DOOR.get().is_some() {
        if let Some(door) = door() {
            door.say(Message::Words(words));
        }
    }
}

/// Open it for a few minutes for the owner to try, or be done with that.
pub(crate) fn try_it(on: bool) -> Result<(), String> {
    let door = door().ok_or("Windows gave the door no thread to run on.")?;
    if on {
        door.ways.ready()?;
    }
    door.say(Message::Try(on));
    Ok(())
}

/// Whether its links may have that name from now on. Not in an evening: those
/// who have its link would find nobody.
pub(crate) fn may_be_called(name: &str) -> Result<(), String> {
    another_name(&status(), name)
}

fn another_name(now: &Status, name: &str) -> Result<(), String> {
    if now.evening && now.name != name {
        return Err("An evening is on, and its link has the name there is. Change it once that is over.".to_owned());
    }
    Ok(())
}

/// Its name or that name's key is another now.
pub(crate) fn named() {
    if let Some(door) = door() {
        door.say(Message::Named);
    }
}

/// Its web server or Windows' rule for it has come or gone.
pub(crate) fn look() {
    if let Some(Some(door)) = DOOR.get() {
        door.say(Message::Anew);
    }
}

/// The PC has slept, which no wait counts: what was to end in the meantime does.
pub(crate) fn woke() {
    if let Some(Some(door)) = DOOR.get() {
        door.say(Message::Look);
    }
}

/// What has to be seen to before an evening can be opened, for its owner.
pub(crate) fn wants() -> Option<String> {
    door()?.ways.ready().err()
}

/// Whether it is the owner's to set up: wherever the cinema is switched on.
pub(crate) fn wanted() -> bool {
    crate::settings::peek(|s| s.cinema.on)
}

/// As Fritz quits, or the cinema is to run no longer: it closes.
pub(crate) fn let_go() {
    if let Some(Some(door)) = DOOR.get() {
        door.say(Message::Over);
    }
}

/// Whether it is open, for Settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Opened {
    Shut,
    Opening,
    Open,
    /// It should be, and isn't: `why` says it.
    Failed,
}

/// How the door stands, for Settings › Plex: what `door_status` answers and
/// [`STATUS_EVENT`] says.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// The cinema is switched on.
    pub wanted: bool,
    pub name: String,
    /// Whether there is a key for that name, if it is one he can lead here.
    pub key: door_name::Has,
    pub rule: Rule,
    /// This PC's address at home, which the router is to forward to. It is
    /// told to nobody but the owner.
    pub address: Option<String>,
    pub opened: Opened,
    pub why: Option<String>,
    /// An evening is on.
    pub evening: bool,
    /// Seconds it is still to be tried for.
    pub trying: Option<u64>,
    pub certificate: Option<Went>,
    pub led: Option<Went>,
    /// How many were turned away, as it is open or was last.
    pub turned: Option<u64>,
}

/// This PC's address in its own network. Nothing is sent: Windows only says
/// by which way it would go to an address that is nobody's.
fn address() -> Option<String> {
    let way = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    way.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
    way.local_addr().ok().map(|at| at.ip()).filter(|ip| !ip.is_unspecified() && !ip.is_loopback()).map(|ip| ip.to_string())
}

fn status_of(door: Option<&Door>, wanted: bool, name: String, home: &Path, rule: Rule, address: Option<String>) -> Status {
    let mut status = Status {
        wanted,
        key: door_name::key(home).has(),
        rule,
        address,
        opened: Opened::Shut,
        why: None,
        evening: false,
        trying: None,
        certificate: None,
        led: None,
        turned: None,
        name,
    };
    if let Some(door) = door {
        let stands = lock(&door.stands).clone();
        let notes = lock(&door.notes);
        let failing = matches!(stands.state, Standing::Failed | Standing::Waiting);
        status.opened = match (&notes.plan, stands.state) {
            _ if notes.why.is_some() => Opened::Failed,
            (None, _) if notes.evening || notes.trying.is_some() => Opened::Opening,
            (None, _) => Opened::Shut,
            (Some(plan), Standing::Running) if plan.with.is_some() => Opened::Open,
            (Some(_), _) if failing => Opened::Failed,
            (Some(_), _) => Opened::Opening,
        };
        status.why = notes.why.clone().or(stands.why.filter(|_| failing && notes.plan.is_some()));
        status.evening = notes.evening;
        status.trying = notes.trying.map(|until| until.saturating_duration_since(Instant::now()).as_secs().max(1));
        (status.certificate, status.led, status.turned) = (notes.certificate.clone(), notes.led.clone(), notes.turned);
    }
    if status.certificate.is_none() && door_certificate::held(&kept(home), &status.name) != Held::Nothing {
        status.certificate = Some(Ok(()).into());
    }
    status
}

/// How it stands.
#[must_use]
pub fn status() -> Status {
    let name = crate::settings::peek(|s| s.cinema.name.clone());
    status_of(DOOR.get().and_then(Option::as_ref), wanted(), name, &brain_host::home(), door_rule::read(), address())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::io::{self, Read};
    use std::net::{Shutdown, TcpStream};
    use std::os::windows::io::{FromRawSocket, OwnedSocket};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    const LONG: Duration = Duration::from_secs(60);
    const NAME: &str = "door.example.test";

    /// This test program again, as the web server. It isn't run with the
    /// others.
    const CHILD: [&str; 4] = ["cinema_door::tests::the_web_servers_part", "--exact", "--ignored", "--nocapture"];

    fn word(of: char) -> String {
        of.to_string().repeat(43)
    }

    /// Good for as long as this test is, and one that falls due.
    const GOOD: &str = include_str!("../tests/certificates/good.crt");
    const DUE: &str = include_str!("../tests/certificates/due.crt");

    /// What an office gave him before.
    fn a_certificate(kept: &Path, pem: &str) -> Certificate {
        let of = kept.join("certificates").join("an-office").join(NAME);
        fs::create_dir_all(&of).unwrap();
        let it = Certificate { is: of.join(format!("{NAME}.crt")), key: of.join(format!("{NAME}.key")) };
        fs::write(&it.key, "x").unwrap();
        fs::write(&it.is, pem).unwrap();
        it
    }

    fn plan(words: &[char], hello: bool) -> Plan {
        let with = Certificate { is: r"C:\x\its.crt".into(), key: r"C:\x\its.key".into() };
        Plan { name: NAME.to_owned(), with: Some(with), words: words.iter().map(|w| word(*w)).collect(), hello }
    }

    /// Not a test: what this program does when it is started as the web
    /// server. By hand, with nothing on its input, it does nothing.
    #[test]
    #[ignore = "a part of another test: it is started by it"]
    fn the_web_servers_part() {
        let mut told = String::new();
        io::stdin().read_to_string(&mut told).unwrap();
        if told.is_empty() {
            return;
        }
        let told: Value = serde_json::from_str(&told).unwrap();
        // Winsock is awake only once something was asked of it.
        let _ = TcpListener::bind((Ipv4Addr::LOCALHOST, 0));
        let server = &told["apps"]["http"]["servers"]["door"];
        let door: RawSocket = server["listen"][0].as_str().unwrap().strip_prefix("fd/").unwrap().parse().unwrap();
        // SAFETY: it was handed in by that number, and nobody else has it here.
        let door = unsafe { TcpListener::from_raw_socket(door) };
        let on = server["routes"][0]["handle"][2]["upstreams"][0]["dial"].as_str().map(|d| PathBuf::from(d.strip_prefix("unix/").unwrap()));
        let kept = Path::new(told["storage"]["root"].as_str().unwrap()).to_owned();
        let tls = &told["apps"]["tls"];
        println!("it keeps what it has: {}", fs::write(kept.join("mine.txt"), "x").is_ok());
        println!("it reads what lies beside: {}", fs::read(kept.join(r"..\..\secret.txt")).is_ok());
        println!("it goes to the cinema: {}", fs::write(kept.join(r"..\way\mine.txt"), "x").is_ok());
        println!("{}", std::env::var("GOMEMLIMIT").unwrap());
        println!(r#"{{"level":"info","msg":"serving initial configuration"}}"#);
        if tls["automation"].is_object() {
            println!(r#"{{"level":"info","logger":"tls.obtain","msg":"obtaining certificate"}}"#);
            let office = &tls["automation"]["policies"][0]["issuers"][0]["says"];
            if office == "yes" {
                a_certificate(&kept, GOOD);
                println!(r#"{{"level":"info","logger":"tls.obtain","msg":"certificate obtained successfully"}}"#);
            } else if office == "no" {
                println!(r#"{{"level":"error","logger":"tls.obtain","msg":"will retry","error":"acme:error:connection"}}"#);
            }
        } else {
            println!("it reads its certificate: {}", fs::read(tls["certificates"]["load_files"][0]["key"].as_str().unwrap()).is_ok());
            // An address that is nobody's: a box with no network is told so at
            // once.
            let out = TcpStream::connect_timeout(&(Ipv4Addr::new(192, 0, 2, 1), 9).into(), Duration::from_secs(3));
            println!("it may not call out: {}", out.is_err_and(|e| e.raw_os_error() == Some(10013)));
        }
        for caller in door.incoming() {
            let mut caller = caller.unwrap();
            println!("{}", TURNED[0]);
            let said = match &on {
                Some(at) => cinema_box::tests::call(at).and_then(|mut line| {
                    let mut said = String::new();
                    line.read_to_string(&mut said).map(|_| said)
                }),
                None => Ok("hello".to_owned()),
            };
            let _ = caller.write_all(said.unwrap_or_else(|e| format!("no: {e}")).as_bytes());
            let _ = caller.shutdown(Shutdown::Write);
        }
    }

    fn said_at(port: u16) -> io::Result<String> {
        let mut caller = TcpStream::connect_timeout(&(Ipv4Addr::LOCALHOST, port).into(), Duration::from_secs(5))?;
        caller.set_read_timeout(Some(LONG))?;
        let mut said = String::new();
        caller.read_to_string(&mut said).map(|_| said)
    }

    /// Whether nobody has it. To call there wouldn't show it: a port that is
    /// held and answers nobody refuses callers too, once enough of them wait.
    fn shut(port: u16) -> bool {
        TcpListener::bind((Ipv4Addr::LOCALHOST, port)).is_ok()
    }

    fn until(what: &str, is: impl Fn() -> bool) {
        let end = Instant::now() + LONG;
        while !is() {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The door of a cinema of `home`, with this test program for a web
    /// server; what it is called, and its port.
    fn a_door(home: &Path, name: &'static str, more: impl FnOnce(&mut Ways)) -> (Door, u16) {
        let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap().local_addr().unwrap().port();
        let mut ways = Ways {
            home: home.to_owned(),
            name: Name(name),
            fetches: Name(format!("{name}.gets").leak()),
            at: (Ipv4Addr::LOCALHOST, port).into(),
            waits: Waits { stop: Duration::ZERO, start: LONG, again: [Duration::from_millis(20); 4], ..WAITS },
            times: Times { wanting: Duration::from_millis(50), ..TIMES },
            program: |home| Some(home.join("program").join("stand in.exe")).filter(|p| p.is_file()),
            args: CHILD.map(OsString::from).to_vec(),
            issuer: || json!({ "module": "internal" }),
            called: Box::new(|| Some(NAME.to_owned())),
            rule: Box::new(|| Rule::There),
            lead: Box::new(|_| None),
            awake: Box::new(|_| {}),
            changed: Box::new(|| {}),
        };
        more(&mut ways);
        (Door::new(ways).unwrap(), port)
    }

    fn a_home(name: &str) -> PathBuf {
        let home = crate::scratch::run().join(name);
        let _ = fs::remove_dir_all(&home);
        fs::create_dir_all(home.join("program")).unwrap();
        fs::copy(std::env::current_exe().unwrap(), home.join("program").join("stand in.exe")).unwrap();
        fs::write(home.join("secret.txt"), "the owner's").unwrap();
        a_certificate(&kept(&home), GOOD);
        home
    }

    fn stands(door: &Door) -> Status {
        status_of(Some(door), true, NAME.to_owned(), &door.ways.home, Rule::There, None)
    }

    /// The cinema's side of the way between them.
    fn a_cinema(home: &Path) -> OwnedSocket {
        fs::create_dir_all(way(home)).unwrap();
        let side = cinema_box::listen_at(&cinema_at(home)).unwrap();
        let door = side.try_clone().unwrap();
        std::thread::spawn(move || {
            while let Ok(mut line) = cinema_box::tests::take_in(&door) {
                let _ = line.write_all(b"the cinema");
            }
        });
        side
    }

    /// All of it but the program itself: the port only while there is an
    /// evening, the box, and the way through to the cinema.
    #[test]
    fn it_is_open_for_an_evening_and_leads_to_the_cinema() {
        let home = a_home("door-evening");
        // It listens before the box is let into that folder.
        let cinema = a_cinema(&home);
        let (door, port) = a_door(&home, "com.divora.fritz.door.test", |_| {});
        assert!(shut(port) && stands(&door).opened == Opened::Shut);
        door.say(Message::Words(vec![word('a')]));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(said_at(port).unwrap(), "the cinema");
        let log = || fs::read_to_string(home.join(r"logs\caddy.log")).unwrap();
        assert_eq!(said_at(port).unwrap(), "the cinema", "{}", log());
        until("they are counted", || stands(&door).turned == Some(2));
        // Another evening beside it is served too, by one started anew at the
        // same port; and one that is over changes nothing.
        door.say(Message::Words(vec![word('a'), word('b')]));
        until("it is started anew", || log().matches("serving initial").count() == 2);
        assert_eq!(said_at(port).unwrap(), "the cinema");
        door.say(Message::Words(vec![word('b')]));
        assert_eq!(said_at(port).unwrap(), "the cinema");
        until("it counts on", || stands(&door).turned == Some(4));
        assert!(stands(&door).evening);
        door.say(Message::Words(Vec::new()));
        until("it closes", || shut(port));
        until("it is shut", || stands(&door).opened == Opened::Shut);
        assert_eq!(stands(&door).turned, Some(4), "it is told after, too");
        let log = log();
        assert_eq!(log.matches("serving initial").count(), 2, "{log}");
        for says in ["it keeps what it has: false", "it reads what lies beside: false", "it goes to the cinema: true"] {
            assert_eq!(log.matches(says).count(), 2, "{says}: {log}");
        }
        assert!(log.contains("it reads its certificate: true") && !log.contains("it may not call out: false"), "{log}");
        assert!(log.contains(MEMORY_WANTED));
        assert!(!log.contains(&word('a')) && !log.contains("http.log.access"), "{log}");
        drop(cinema);
    }

    /// Tried from Settings, with no evening on; and he goes with it open.
    #[test]
    fn it_can_be_tried_and_goes_with_him() {
        let home = a_home("door-tried");
        let (door, port) = a_door(&home, "com.divora.fritz.door.tried", |_| {});
        door.say(Message::Try(true));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(said_at(port).unwrap(), "hello");
        assert!(stands(&door).trying.is_some_and(|s| (240..=300).contains(&s)) && !stands(&door).evening);
        door.say(Message::Try(false));
        until("it closes", || shut(port));
        door.say(Message::Try(true));
        until("it opens again", || stands(&door).opened == Opened::Open);
        assert_eq!(said_at(port).unwrap(), "hello");
        door.say(Message::Over);
        until("it goes", || shut(port));
    }

    /// The goodbye of an evening comes through before it closes, and the PC
    /// stays awake for as long as there is one.
    #[test]
    fn it_sees_an_evening_out_and_keeps_the_pc_awake_for_it() {
        let its = include_str!("../../../cinema/in_step.py");
        let bye: f32 = its.split_once("\nBYE_S = ").unwrap().1.split(' ').next().unwrap().parse().unwrap();
        assert!(STOP.as_secs_f32() > bye);
        let home = a_home("door-goodbye");
        let _cinema = a_cinema(&home);
        let told = Arc::<Mutex<Vec<bool>>>::default();
        let hears = told.clone();
        let (door, port) = a_door(&home, "com.divora.fritz.door.goodbye", |ways| {
            ways.waits.stop = Duration::from_millis(1500);
            ways.awake = Box::new(move |on| lock(&hears).push(on));
        });
        door.say(Message::Try(true));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert!(lock(&told).is_empty(), "a try needs nobody awake");
        door.say(Message::Words(vec![word('a')]));
        door.say(Message::Look);
        until("it is the evening's", || said_at(port).is_ok_and(|said| said == "the cinema"));
        assert_eq!(*lock(&told), [true]);
        let closes = |over: Message| {
            let ended = Instant::now();
            door.say(over);
            assert_eq!(said_at(port).unwrap(), "the cinema");
            until("it closes", || shut(port));
            assert!(ended.elapsed() >= Duration::from_millis(1400), "{:?}", ended.elapsed());
        };
        closes(Message::Words(Vec::new()));
        assert_eq!(*lock(&told), [true, false]);
        door.say(Message::Words(vec![word('b')]));
        until("it opens for another", || stands(&door).opened == Opened::Open);
        assert_eq!(*lock(&told), [true, false, true]);
        // And when he goes.
        closes(Message::Over);
    }

    /// It closes by itself. And an evening that begins in the meantime has no
    /// page that says so to whoever asks.
    #[test]
    fn a_try_ends_by_itself_and_with_an_evening() {
        let home = a_home("door-tries");
        let _cinema = a_cinema(&home);
        let short = |ways: &mut Ways| ways.times.tried = Duration::from_millis(1500);
        let (door, port) = a_door(&home, "com.divora.fritz.door.tries", short);
        door.say(Message::Try(true));
        // Whether it has opened by then is for how busy this PC is.
        until("it is tried", || stands(&door).trying.is_some());
        until("it closes by itself", || stands(&door).trying.is_none() && stands(&door).opened == Opened::Shut);
        until("nobody has its port", || shut(port));
        let ups = || fs::read_to_string(home.join(r"logs\caddy.log")).unwrap_or_default().matches("serving initial").count();
        let before = ups();

        let (door, port) = a_door(&home, "com.divora.fritz.door.tries", |_| {});
        door.say(Message::Try(true));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(said_at(port).unwrap(), "hello");
        door.say(Message::Words(vec![word('a')]));
        // Asked once that is up: the stand-in, unlike Caddy, may be ended with
        // a caller half let in.
        until("it is started anew", || ups() == before + 2);
        assert_eq!(said_at(port).unwrap(), "the cinema");
        assert!(stands(&door).trying.is_none() && !lock(&door.notes).plan.as_ref().unwrap().hello);
        // Nor does pressing it again bring that back.
        door.say(Message::Try(true));
        door.say(Message::Words(vec![word('a'), word('b')]));
        until("it is started for the other", || lock(&door.notes).plan.as_ref().is_some_and(|p| p.words.len() == 2));
        assert!(!lock(&door.notes).plan.as_ref().unwrap().hello);
    }

    /// What it still wants is said, and it is no more open than before; once
    /// it has it, it opens by itself.
    #[test]
    fn it_isnt_opened_before_all_is_there() {
        let home = a_home("door-wants");
        let let_in = Arc::new(AtomicBool::new(false));
        let is = let_in.clone();
        let rule = move || if is.load(Ordering::SeqCst) { Rule::There } else { Rule::Missing };
        let (door, port) = a_door(&home, "com.divora.fritz.door.wants", |ways| ways.rule = Box::new(rule));
        door.say(Message::Words(vec![word('a')]));
        until("it says so", || stands(&door).opened == Opened::Failed);
        assert_eq!(stands(&door).why.as_deref(), Some("Windows lets nobody in at it yet."));
        assert!(shut(port));
        // Nobody says so: he looks.
        let_in.store(true, Ordering::SeqCst);
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(stands(&door).why, None);

        let ready = |more: fn(&mut Ways)| a_door(&home, "com.divora.fritz.door.none", more).0.ways.ready();
        assert_eq!(ready(|_| {}).as_deref(), Ok(NAME));
        assert_eq!(ready(|w| w.called = Box::new(|| None)).unwrap_err(), "The cinema is off.");
        assert_eq!(ready(|w| w.called = Box::new(|| Some(String::new()))).unwrap_err(), "It has no name yet.");
        assert_eq!(ready(|w| w.program = |_| None).unwrap_err(), "Its web server isn't here yet.");
        assert!(ready(|w| w.rule = Box::new(|| Rule::Blocked)).unwrap_err().contains("keeps everybody out"));
    }

    /// A port that is another program's.
    #[test]
    fn a_port_that_is_taken_is_said() {
        let home = a_home("door-taken");
        let (door, port) = a_door(&home, "com.divora.fritz.door.taken", |_| {});
        let theirs = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap();
        door.say(Message::Try(true));
        until("it says so", || stands(&door).opened == Opened::Failed);
        assert!(stands(&door).why.unwrap().contains(&format!("Another program on this PC has port {port}")));
        // Given up, an evening's too, until the owner has seen to it.
        door.say(Message::Words(vec![word('a')]));
        until("it is given up", || stands(&door).evening && lock(&door.stands).state == Standing::Failed);
        drop(theirs);
        door.say(Message::Look);
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(stands(&door).opened, Opened::Failed);
        door.say(Message::Try(true));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert!(stands(&door).trying.is_none(), "it is the evening's");
    }

    /// Its name is led here before it opens, and when it is another.
    #[test]
    fn its_name_is_led_here_first() {
        let home = a_home("door-led");
        let (go, wait) = mpsc::channel::<Result<(), String>>();
        let (wait, asked) = (Arc::new(Mutex::new(wait)), Arc::new(AtomicUsize::new(0)));
        let count = asked.clone();
        let (door, port) = a_door(&home, "com.divora.fritz.door.led", |ways| {
            ways.lead = Box::new(move |name| {
                assert_eq!(name, NAME);
                count.fetch_add(1, Ordering::SeqCst);
                let wait = wait.clone();
                Some(Box::new(move || lock(&wait).recv().unwrap()))
            });
        });
        door.say(Message::Words(vec![word('a')]));
        until("it is asked for", || asked.load(Ordering::SeqCst) == 1);
        door.say(Message::Look);
        assert!(shut(port) && stands(&door).opened == Opened::Opening);
        go.send(Ok(())).unwrap();
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(stands(&door).led, Some(Went { well: true, why: None }));
        door.say(Message::Words(vec![word('a')]));
        door.say(Message::Named);
        until("it is asked for again", || asked.load(Ordering::SeqCst) == 2);
        go.send(Err("no".to_owned())).unwrap();
        until("it is told", || stands(&door).led == Some(Went { well: false, why: Some("no".to_owned()) }));
        assert_eq!(stands(&door).opened, Opened::Open, "it may lead here all the same");
    }

    /// It is led here again and again while it is open, and what comes of an
    /// asking for the name as it was isn't taken for this one's.
    #[test]
    fn its_name_is_led_here_again() {
        let home = a_home("door-led-again");
        let (asked, go) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)));
        let (count, late) = (asked.clone(), go.clone());
        let (door, _) = a_door(&home, "com.divora.fritz.door.again", |ways| {
            ways.times.led = Duration::from_millis(100);
            ways.lead = Box::new(move |_| {
                let (first, late) = (count.fetch_add(1, Ordering::SeqCst) == 0, late.clone());
                Some(Box::new(move || {
                    while first && !late.load(Ordering::SeqCst) {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    if first { Err("the old one's".to_owned()) } else { Ok(()) }
                }))
            });
        });
        door.say(Message::Try(true));
        until("it is asked for", || asked.load(Ordering::SeqCst) == 1);
        door.say(Message::Named);
        until("it opens", || stands(&door).opened == Opened::Open);
        go.store(true, Ordering::SeqCst);
        until("it is led here again", || asked.load(Ordering::SeqCst) > 4);
        for _ in 0..20 {
            assert_eq!(stands(&door).led, Some(Went { well: true, why: None }));
            std::thread::sleep(Duration::from_millis(3));
        }
    }

    #[test]
    fn nobody_is_cut_off_for_an_evening_that_is_over() {
        let now = plan(&['a', 'b'], false);
        assert!(now.does_for(&plan(&['b'], false)) && now.does_for(&now));
        assert!(!now.does_for(&plan(&['b', 'c'], false)));
        // The page it is tried with comes and goes with the try.
        assert!(!plan(&[], false).does_for(&plan(&[], true)) && !plan(&[], true).does_for(&plan(&[], false)));
        assert!(!now.does_for(&Plan { name: "another.example.test".into(), ..now.clone() }));
        // Nor does the one that fetches do for the one that serves.
        assert!(!Plan { with: None, ..now.clone() }.does_for(&now));
    }

    #[test]
    fn it_is_told_one_name_the_words_and_one_way_on() {
        let home = Path::new(r"C:\Users\so me one\fritz");
        let of = |plan: &Plan| settings(plan, 1234, home, lets_encrypt);
        let told = of(&plan(&['a', 'b'], false));
        assert_eq!(told["admin"], json!({ "disabled": true, "config": { "persist": false } }));
        let server = &told["apps"]["http"]["servers"]["door"];
        assert_eq!(server["listen"], json!(["fd/1234"]));
        let (routes, close) = (server["routes"].as_array().unwrap(), json!([{ "handler": "static_response", "abort": true }]));
        assert_eq!(routes.len(), 3);
        let (a, b) = (word('a'), word('b'));
        assert_eq!(
            routes[0]["match"],
            json!([
                { "host": [NAME], "path_regexp": { "pattern": format!("^/(?:{a}|{b})/") } },
                { "host": [NAME], "path": ["/back"], "vars_regexp": { "{http.request.uri.query.state}": { "pattern": format!("^(?:{a}|{b})\\.") } } },
            ])
        );
        let on = &routes[0]["handle"][2];
        assert_eq!(on["upstreams"], json!([{ "dial": "unix/C:/Users/so me one/fritz/door/way/cinema.sock" }]));
        assert_eq!(on["headers"]["request"]["delete"], json!(["X-Forwarded-*", "Via"]));
        // It says nothing of what stands there, nor of who knocked.
        let quiet = json!({ "handler": "headers", "response": { "deferred": true, "delete": ["Via", "Server"] } });
        assert_eq!((&routes[0]["handle"][0], &routes[0]["handle"][1]), (&json!({ "handler": "vars", "log_skip": true }), &quiet));
        let logs = &told["logging"]["logs"];
        assert_eq!(logs["default"]["exclude"], json!(["http.log", "http.handlers", "http.stdlib", "tls"]), "who asked it for what is nobody's to know");
        assert_eq!((&server["read_header_timeout"], &server["read_timeout"]), (&json!("5s"), &json!("10s")));
        let kept = &logs["turned"]["encoder"];
        assert_eq!(kept["fields"]["request"], json!({ "filter": "delete" }));
        assert_eq!(kept["wrap"]["message_key"], json!(""), "a TLS error has an address in it");
        // The rest, and what goes wrong, is closed on.
        assert_eq!((&routes[1]["handle"], &routes[2]), (&close, &json!({ "handle": close })));
        assert_eq!(server["errors"]["routes"], json!([{ "handle": close }]));
        assert_eq!(server["tls_connection_policies"][0]["match"], json!({ "sni": [NAME] }));
        assert_eq!(server["tls_connection_policies"][1], json!({ "drop": true }));
        // It has a certificate, and asks nobody for another.
        assert_eq!(server["automatic_https"], json!({ "disable": true }));
        assert_eq!(server["tls_connection_policies"][0]["alpn"], json!(["h2", "http/1.1"]));
        let tls = &told["apps"]["tls"];
        assert_eq!(tls["certificates"]["load_files"], json!([{ "certificate": r"C:\x\its.crt", "key": r"C:\x\its.key" }]));
        assert!(tls["automation"].is_null() && told["apps"]["pki"].is_null());
        // The one that fetches it passes nothing on, and says nothing.
        let told = of(&Plan { with: None, ..plan(&[], false) });
        let logs = &told["logging"]["logs"]["default"];
        assert_eq!(logs["exclude"], json!(["http.log", "http.handlers", "http.stdlib"]), "how it gets one is the owner's to know");
        let gone = json!({ "filter": "delete" });
        assert_eq!(logs["encoder"]["fields"], json!({ "remote": gone, "remote_addr": gone, "server_name": gone }));
        let server = &told["apps"]["http"]["servers"]["door"];
        assert_eq!(server["routes"], json!([{ "match": [{ "host": [NAME] }], "handle": close, "terminal": true }, { "handle": close }]));
        assert_eq!(server["tls_connection_policies"][0]["alpn"], json!(["h2", "http/1.1", "acme-tls/1"]));
        let signs = &told["apps"]["tls"]["automation"]["policies"];
        assert_eq!((&signs[0]["subjects"], &signs[0]["issuers"][0]["ca"]), (&json!([NAME]), &json!(OFFICE)));
        assert_eq!(signs[0]["issuers"][0]["challenges"]["http"], json!({ "disabled": true }), "it asks for no other port");
        // Tried, with no evening on: one page more, and none of the cinema's.
        let tried = of(&plan(&[], true));
        let routes = tried["apps"]["http"]["servers"]["door"]["routes"].as_array().unwrap();
        assert_eq!((routes.len(), &routes[0]["match"]), (3, &json!([{ "host": [NAME], "path": ["/hello"] }])));
        assert!(!tried.to_string().contains("reverse_proxy"));
        // Its pages keep the word in the same places.
        assert!(include_str!("../../../cinema/guests.py").contains(&format!("BACK = \"{BACK}\"")));
    }

    #[test]
    fn it_hears_whom_it_turned_away_and_how_its_certificate_does() {
        let notes = Arc::<Mutex<Notes>>::default();
        let (tell, told) = mpsc::channel();
        let mut hears = hears(notes.clone(), tell);
        for line in TURNED {
            assert_eq!(hears(line), Heard::Aside);
        }
        assert_eq!(lock(&notes).turned, Some(2));
        assert_eq!(hears(r#"{"level":"info","ts":1.5,"msg":"serving initial configuration"}"#), Heard::Ready);
        assert_eq!(hears("not one of its lines"), Heard::Kept);
        assert_eq!(hears(r#"{"level":"error","logger":"http.log.error","msg":"will retry","error":"x"}"#), Heard::Kept);
        assert!(lock(&notes).certificate.is_none() && told.try_recv().is_err());
        let error = r#"{"level":"error","logger":"tls.obtain","msg":"will retry","error":"[x] Obtain: HTTP 400 urn:ietf:params:acme:error:connection - 192.0.2.7: Timeout during connect","attempt":1}"#;
        assert_eq!(hears(error), Heard::Kept);
        let went = lock(&notes).certificate.clone().unwrap();
        assert!(!went.well && went.why.as_ref().unwrap().contains("isn't forwarded") && !went.why.unwrap().contains("192.0.2.7"));
        assert_eq!(hears(r#"{"level":"info","logger":"tls.obtain","msg":"certificate obtained successfully"}"#), Heard::Kept);
        assert_eq!(lock(&notes).certificate, Some(Went { well: true, why: None }));
        assert_eq!(told.try_iter().count(), 2);
        // Whoever signs it comes to see the name, and isn't counted for it.
        let line = |logger: &str, msg: &str| format!(r#"{{"level":"info","logger":"{logger}","msg":"{msg}","error":"acme:error:dns"}}"#);
        hears(&line("tls.renew", "renewing certificate"));
        assert_eq!((hears(TURNED[1]), hears(TURNED[0])), (Heard::Aside, Heard::Aside));
        assert_eq!(lock(&notes).turned, Some(3));
        hears(&line("tls.renew", "will retry"));
        let went = lock(&notes).certificate.clone().unwrap().why.unwrap();
        assert!(went.ends_with("to be known."), "{went}");
        hears(TURNED[1]);
        assert_eq!(lock(&notes).turned, Some(4));
        let often = "HTTP 429 urn:ietf:params:acme:error:rateLimited - too many failed authorizations (5) for";
        assert!(refusal(often).contains("in an hour"));
        for (error, says) in [("urn:ietf:params:acme:error:rateLimited", "too many"), ("acme:error:dns", "doesn't find"), ("x509", "caddy.log")] {
            assert!(refusal(error).contains(says), "{error}");
        }
    }

    #[test]
    fn a_certificate_is_kept_for_the_next_evening() {
        let home = crate::scratch::run().join("door-kept");
        let _ = fs::remove_dir_all(&home);
        let of = |name: &str| status_of(None, true, name.into(), &home, Rule::There, None).certificate;
        assert_eq!(of(NAME), None);
        for pem in [GOOD, DUE] {
            a_certificate(&kept(&home), pem);
            assert_eq!(of(NAME), Some(Went { well: true, why: None }));
        }
        assert_eq!((of("another.example.test"), of("")), (None, None));
    }

    /// The one that can call out has nothing to give away, and is gone before
    /// anybody is served.
    #[test]
    fn a_certificate_is_fetched_before_it_serves() {
        let home = a_home("door-fetches");
        fs::remove_dir_all(kept(&home)).unwrap();
        let _cinema = a_cinema(&home);
        let (door, port) = a_door(&home, "com.divora.fritz.door.fetches", |ways| ways.issuer = || json!({ "says": "yes" }));
        door.say(Message::Words(vec![word('a')]));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(said_at(port).unwrap(), "the cinema");
        assert_eq!(stands(&door).certificate, Some(Went { well: true, why: None }));
        let log = fs::read_to_string(home.join(r"logs\caddy.log")).unwrap();
        let (first, then) = log.split_once("certificate obtained").unwrap();
        for says in ["it keeps what it has: true", "it reads what lies beside: false", "it goes to the cinema: false"] {
            assert!(first.contains(says), "{says}: {log}");
        }
        assert!(then.contains("it keeps what it has: false") && then.contains("it may not call out: true"), "{log}");
        assert_eq!(log.matches("serving initial").count(), 2, "{log}");
    }

    /// Without one nobody is let in, and it says why. One that falls due does,
    /// if no other is to be had: for as long as it is open, and it isn't
    /// closed on anybody for a newer one.
    #[test]
    fn a_certificate_that_is_refused_is_told() {
        let home = a_home("door-refused");
        fs::remove_dir_all(kept(&home)).unwrap();
        let _cinema = a_cinema(&home);
        let (door, port) = a_door(&home, "com.divora.fritz.door.refused", |ways| ways.issuer = || json!({ "says": "no" }));
        door.say(Message::Words(vec![word('a')]));
        until("it says so", || stands(&door).certificate.is_some());
        let now = stands(&door);
        assert!(now.certificate.unwrap().why.unwrap().contains("isn't forwarded") && now.opened == Opened::Opening, "{:?}", now.opened);
        assert!(lock(&door.notes).plan.as_ref().is_some_and(|p| p.words.is_empty() && !p.hello));
        // It asks again by itself, and at once when the owner has seen to it.
        let log = || fs::read_to_string(home.join(r"logs\caddy.log")).unwrap();
        door.say(Message::Look);
        door.say(Message::Anew);
        until("it asks again", || log().matches("obtaining certificate").count() == 2);
        until("it says so again", || stands(&door).certificate.is_some());
        door.say(Message::Words(Vec::new()));
        until("it closes", || shut(port) && stands(&door).opened == Opened::Shut);

        a_certificate(&kept(&home), DUE);
        door.say(Message::Words(vec![word('a')]));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert_eq!(said_at(port).unwrap(), "the cinema");
        let why = || stands(&door).certificate.unwrap().why.unwrap();
        assert!(why().starts_with("Its certificate falls due, and serves until then. A new one was refused: Let's"), "{}", why());
        door.say(Message::Look);
        door.say(Message::Words(vec![word('a'), word('b')]));
        until("it serves both", || lock(&door.notes).plan.as_ref().is_some_and(|p| p.words.len() == 2));
        until("it is open", || stands(&door).opened == Opened::Open);
        assert!(why().contains("serves until then"));
        assert_eq!(log().matches("obtaining certificate").count(), 3, "{}", log());
    }

    /// And one that says nothing isn't waited for all evening.
    #[test]
    fn a_new_certificate_isnt_waited_for_without_end() {
        let home = a_home("door-waits");
        a_certificate(&kept(&home), DUE);
        let (door, _) = a_door(&home, "com.divora.fritz.door.waits", |ways| {
            ways.issuer = || json!({ "says": "nothing" });
            ways.times.renewed = Duration::from_millis(700);
        });
        door.say(Message::Try(true));
        until("it opens", || stands(&door).opened == Opened::Open);
        assert!(stands(&door).certificate.unwrap().why.unwrap().ends_with("A new one didn't come in time."));
    }

    /// Whoever has the link of an evening that is on finds it by the name.
    #[test]
    fn it_has_no_other_name_in_an_evening() {
        let now = Status { name: "one.duckdns.org".into(), ..nothing() };
        assert_eq!(another_name(&now, "two.duckdns.org"), Ok(()));
        let now = Status { evening: true, ..now };
        assert!(another_name(&now, "two.duckdns.org").unwrap_err().starts_with("An evening is on"));
        assert_eq!(another_name(&now, "one.duckdns.org"), Ok(()), "with another key, say");
    }

    /// Of one that was never asked for.
    pub(crate) fn nothing() -> Status {
        status_of(None, true, String::new(), &crate::scratch::run().join("door-nothing"), Rule::There, None)
    }

    #[test]
    fn the_status_is_the_wire_contract() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let home = crate::scratch::run().join("door-status");
        let none = status_of(None, true, String::new(), &home, Rule::Missing, Some("192.0.2.7".into()));
        let ready = Status { name: "something.duckdns.org".into(), key: door_name::Has::Kept, rule: Rule::There, ..none.clone() };
        let well = Some(Went { well: true, why: None });
        for (name, status) in [
            ("unwanted", Status { wanted: false, address: None, ..none.clone() }),
            ("none", none),
            ("trying", Status { opened: Opened::Open, trying: Some(240), certificate: well.clone(), led: well.clone(), turned: Some(0), ..ready.clone() }),
            ("evening", Status { opened: Opened::Open, evening: true, certificate: well.clone(), led: well.clone(), turned: Some(38), ..ready.clone() }),
            ("refused", Status { opened: Opened::Opening, trying: Some(240), certificate: Some(Err(refusal("acme:error:connection")).into()), led: well, turned: Some(0), ..ready.clone() }),
            ("failed", Status { rule: Rule::Blocked, opened: Opened::Failed, why: Some("Windows has a rule that keeps everybody out.".into()), evening: true, ..ready.clone() }),
            ("ready", ready),
        ] {
            assert_eq!(serde_json::to_value(status).unwrap(), fixture["doorSamples"][name], "{name}");
        }
    }

    /// A live check, by hand: the real one, before the real cinema of a pack,
    /// with a certificate of its own making, on this PC alone. FRITZ_TRY_CADDY
    /// names its program and FRITZ_BRAIN_PACK the pack; the cinema is asked
    /// for an evening by scripts/try_cinema.py, which then goes in by the door.
    /// `cargo test -- --ignored --nocapture the_real_door`
    #[test]
    #[ignore = "needs Caddy and a brain pack"]
    fn the_real_door() {
        crate::cinema_host::tests::with_a_door(|home, tell| {
            fs::create_dir_all(web_server::dir(home)).unwrap();
            fs::copy(std::env::var_os("FRITZ_TRY_CADDY").expect("FRITZ_TRY_CADDY names no program"), web_server::dir(home).join("caddy-2.11.9.exe")).unwrap();
            let (door, port) = a_door(home, "com.divora.fritz.door.real", |ways| {
                ways.waits.stop = STOP;
                ways.program = web_server::program;
                ways.args = ["run", "--config", "-"].map(OsString::from).to_vec();
            });
            let door = Arc::new(door);
            let hears = door.clone();
            tell(Arc::new(move |words| hears.say(Message::Words(words))));
            (port, Box::new(move || format!("{:?}", stands(&door))))
        });
    }
}
