//! Setting him up, for a Fritz who came with a brain (plan 19, I4 and I5):
//! Ollama, his models, his bot on Discord, and the few of his settings the
//! pages change. The questions are the pages' to ask;
//! the steps themselves are setup_steps.py's, run with the brain's own
//! Python, which the terminal wizard (scripts/setup.py) shares.
//!
//! - **A step** is a process of its own: one JSON object to its standard
//!   input, JSON lines back, the last of them `done` or `failed`. What it
//!   prints besides goes to the log, a line at a time.
//! - **Getting the models** takes as long as 20 GB do, so it goes on by
//!   itself, says how far it is (`MODELS_EVENT`), and can be stopped: its
//!   process is ended, and Ollama keeps what it has for the next time.
//! - **A bot's token** comes from a window once, and goes out only on that
//!   process's standard input, sealed into his folder (secrets.rs), or into
//!   his environment as he starts. Nothing here answers with it or logs it.
//! - **What is chosen** is written to his `.env`, by the README's own names,
//!   and he is started anew to read it. Models are only once they are there:
//!   a download that is stopped leaves him those he has.

use std::ffi::OsString;
use std::io;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::brain_host::{self, Job};
use crate::ollama_memory::{self, Memory};
use crate::secrets::{self, Discord};
use crate::{env_file, settings};

/// What Settings hears while his models are got ready, and at the end: a
/// [`Models`], to the control window alone.
pub const MODELS_EVENT: &str = "setup:models";

/// Why a step couldn't be done: `why` for the page, `say` for the owner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Failed {
    pub why: String,
    pub say: String,
}

impl Failed {
    fn new(why: &str, say: impl Into<String>) -> Self {
        Self { why: why.to_owned(), say: say.into() }
    }
}

/// A refusal of the shell's own.
impl From<String> for Failed {
    fn from(say: String) -> Self {
        Self { why: "refused".to_owned(), say }
    }
}

// ── His models ────────────────────────────────────────────────────────────

/// What he thinks with: Gemma 4 for everything, its thinking off (the
/// brain's own default); gpt-oss for everything; gpt-oss with llama3.2 for
/// what is quick; or llama3.2 for everything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Mind {
    Gemma,
    Large,
    Both,
    Small,
}

const GEMMA: &str = "gemma4-fritz";
const LARGE: &str = "gpt-oss";
const SMALL: &str = "llama3.2";
const EYES: &str = "llava";
/// What his memories are found by: he needs it whatever he thinks with.
const MEMORY: &str = "mxbai-embed-large";
const THINKING: &str = "THINKING_OLLAMA_MODEL";
const FAST: &str = "FAST_OLLAMA_MODEL";
const VISION: &str = "VISION_MODEL";

const GIB: u64 = 1 << 30;

impl Mind {
    /// The models he thinks with, and is quick with.
    fn models(self) -> (&'static str, &'static str) {
        match self {
            Self::Gemma => (GEMMA, GEMMA),
            Self::Large => (LARGE, LARGE),
            Self::Both => (LARGE, SMALL),
            Self::Small => (SMALL, SMALL),
        }
    }

    /// What the README advises for a card with this much memory: Gemma 4
    /// from 12 GB, as a card sold as 12 GB says it, a little less. It was
    /// quicker than gpt-oss and surer of his tools (plan 18, M9), so
    /// gpt-oss is the owner's to choose, never advised.
    fn for_card(memory: u64) -> Self {
        if memory >= 23 * GIB / 2 {
            Self::Gemma
        } else {
            Self::Small
        }
    }

    /// The one his settings have. None when they name other models, or none.
    fn of(env: &str) -> Option<Self> {
        let (thinking, fast) = (env_file::get(env, THINKING)?, env_file::get(env, FAST)?);
        [Self::Gemma, Self::Large, Self::Both, Self::Small].into_iter().find(|m| m.models() == (thinking.as_str(), fast.as_str()))
    }

    /// Whether he looks at pictures with what he thinks with, as the brain
    /// has him do where `VISION` names nothing (setup_steps.py's eyes_for).
    fn sees(self) -> bool {
        self == Self::Gemma
    }

    /// What has to be there for it, the smallest first, so that he can talk
    /// as soon as may be; his eyes come last, where he needs any.
    fn needs(self, pictures: bool) -> Vec<&'static str> {
        let (thinking, fast) = self.models();
        let mut names = vec![MEMORY, fast, thinking];
        names.dedup();
        names.extend((pictures && !self.sees()).then_some(EYES));
        names
    }
}

/// The graphics card he would think on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Card {
    pub name: String,
    /// Its own memory, in bytes.
    pub memory: u64,
}

/// The card with the most memory of its own, if this PC has one.
fn card() -> Option<Card> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE};
    // SAFETY: calls on an object this made, which is let go of with it.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    (0..)
        // SAFETY: as above; past the last card it answers with an error.
        .map_while(|i| unsafe { factory.EnumAdapters1(i).and_then(|a| a.GetDesc1()) }.ok())
        .filter(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0)
        .map(|d| {
            let end = d.Description.iter().position(|c| *c == 0).unwrap_or(d.Description.len());
            Card { name: String::from_utf16_lossy(&d.Description[..end]), memory: d.DedicatedVideoMemory as u64 }
        })
        .max_by_key(|c| c.memory)
}

/// Ollama, as the step `ollama` finds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ollama {
    pub version: String,
    pub models: Vec<Model>,
    /// It is this PC's own. Not said by a brain from before it was asked,
    /// nor to the page.
    #[serde(default, skip_serializing)]
    here: bool,
    /// How much of this PC's RAM it may hold for old prompts, as this PC has
    /// it: none for one elsewhere, which nothing set here reaches.
    #[serde(skip_deserializing)]
    pub memory: Option<Memory>,
}

impl Ollama {
    /// With what this PC has it keep to (`memory`), where it is this PC's.
    fn kept_to(mut self, memory: impl FnOnce() -> Result<Memory, String>) -> Self {
        if self.here {
            self.memory = memory().map_err(|e| tracing::warn!(error = %e, "how much Ollama may hold isn't known")).ok();
        }
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub ready: bool,
    /// About how many bytes there are to download for it.
    pub download: u64,
}

/// How far his models are.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Models {
    pub running: bool,
    /// Those asked for, in the order they are got.
    pub names: Vec<String>,
    /// The one at hand, and what is done about it: `starting`,
    /// `downloading` (`done` of `total` bytes), `checking`, `making`.
    pub model: Option<String>,
    pub doing: Option<String>,
    pub done: Option<u64>,
    pub total: Option<u64>,
    /// Why it ended before its time, if it did by itself.
    pub failed: Option<Failed>,
    /// They are all ready.
    pub finished: bool,
}

impl Models {
    /// How much of the one at hand is here, of how many bytes, while it
    /// downloads: what the taskbar's button shows.
    pub fn fetching(&self) -> Option<(u64, u64)> {
        let downloads = self.running && self.doing.as_deref() == Some("downloading");
        downloads.then(|| (self.done.unwrap_or(0), self.total.unwrap_or(0)))
    }
}

// ── His bot on Discord ────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Owner {
    pub id: String,
    pub name: String,
}

/// What Discord says of a token: the bot, whose it is, and whether anyone can
/// add it to a server. Read in the step's names, told in the page's.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all(serialize = "camelCase"))]
pub struct Bot {
    pub bot: String,
    pub application_id: String,
    pub owner: Option<Owner>,
    /// Anyone can add it to a server: its Public Bot setting is on. Not said
    /// by a brain from before it was asked.
    #[serde(default)]
    pub public: bool,
}

/// The token Discord was asked about last, if it knew it.
struct Checked {
    token: String,
    bot: Bot,
}

// ── His settings ──────────────────────────────────────────────────────────

/// How warm it is said to be: with the wind in mph, or in km/h.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Unit {
    Fahrenheit,
    Celsius,
}

impl Unit {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fahrenheit => "fahrenheit",
            Self::Celsius => "celsius",
        }
    }

    /// The one his settings have; Fahrenheit, as he has it, when they don't
    /// say. None for a word he would refuse.
    fn of(env: &str) -> Option<Self> {
        let said = env_file::get(env, UNIT).map_or_else(|| Self::Fahrenheit.name().to_owned(), |u| u.to_lowercase());
        [Self::Fahrenheit, Self::Celsius].into_iter().find(|u| u.name() == said)
    }

    /// What this PC's owner measures in, as Windows has it.
    pub fn here() -> Self {
        use windows::Win32::Globalization::{GetLocaleInfoEx, LOCALE_IMEASURE};
        let mut said = [0u16; 2];
        // SAFETY: Windows writes no more than the buffer holds. No name is
        // the owner's own.
        unsafe { GetLocaleInfoEx(windows::core::PCWSTR::null(), LOCALE_IMEASURE, Some(&mut said)) };
        Self::measured(said[0])
    }

    /// By Windows' word for what is measured in: `0` for metric.
    fn measured(said: u16) -> Self {
        if said == u16::from(b'0') {
            Self::Celsius
        } else {
            Self::Fahrenheit
        }
    }
}

/// Somewhere his weather may be for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Place {
    /// What it is called; empty when only where it is is known.
    pub name: String,
    pub latitude: f64,
    pub longitude: f64,
}

impl Place {
    fn on_the_globe(&self) -> bool {
        (-90.0..=90.0).contains(&self.latitude) && (-180.0..=180.0).contains(&self.longitude)
    }

    /// The one his settings have. None for no weather, and for what isn't a
    /// place, which he refuses to start with.
    fn of(env: &str) -> Option<Self> {
        let said = |name, unsaid: &str| env_file::get(env, name).unwrap_or_else(|| unsaid.to_owned());
        let (latitude, longitude) = (said(LATITUDE, UNSAID.0), said(LONGITUDE, UNSAID.1));
        // Moved by hand, it isn't called that any more.
        let name = env_file::get(env, PLACE).and_then(|p| p.strip_prefix(&format!("{latitude},{longitude} ")).map(str::to_owned));
        let place = Self {
            name: name.unwrap_or_default(),
            latitude: latitude.parse().ok()?,
            longitude: longitude.parse().ok()?,
        };
        place.on_the_globe().then_some(place)
    }
}

/// Those of his settings that the pages change.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Choices {
    /// The zone he keeps time in, by its IANA name; null for this PC's.
    pub time_zone: Option<String>,
    /// Where his weather is for; null for nowhere.
    pub place: Option<Place>,
    /// Null for a word he wouldn't start with.
    pub unit: Option<Unit>,
    /// He may look at a Guild Wars 2 account.
    pub gw2: bool,
    /// He looks at the owner's Plex server.
    pub plex: bool,
    /// He looks in the owner's documents for anyone who asks.
    pub documents: bool,
    /// The web chat is on: it has a password, which no page is told.
    pub chat: bool,
}

/// The web chat's password in his settings `env`; it is off without one.
fn chat_password(env: &str) -> Option<String> {
    env_file::get(env, CHAT).filter(|p| !p.is_empty())
}

impl Choices {
    fn of(env: &str) -> Self {
        let on = |name| env_file::get(env, name).is_some_and(|on| ["1", "true", "yes"].contains(&on.to_lowercase().as_str()));
        Self {
            time_zone: env_file::get(env, ZONE).filter(|z| !z.is_empty()),
            place: Place::of(env),
            unit: Unit::of(env),
            gw2: on(GW2),
            plex: on(PLEX),
            documents: on(DOCUMENTS),
            chat: chat_password(env).is_some(),
        }
    }
}

/// One of them, as it is to be.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Choice {
    TimeZone(Option<String>),
    Place(Option<Place>),
    Unit(Unit),
    Gw2(bool),
    Plex(bool),
    Documents(bool),
    Chat(bool),
}

impl Choice {
    /// What to write for it in his settings, `env` as they are.
    fn change(self, env: &str) -> env_file::Change {
        Ok(match self {
            Self::TimeZone(zone) => {
                let zone = zone.unwrap_or_default();
                if zone.len() > 64 || !zone.bytes().all(|b| b.is_ascii_alphanumeric() || b"_+-/".contains(&b)) {
                    return Err("That isn't the name of a time zone.".to_owned());
                }
                vec![(ZONE, zone)]
            }
            Self::Place(None) => vec![(LATITUDE, String::new()), (LONGITUDE, String::new()), (PLACE, String::new())],
            Self::Place(Some(p)) => {
                if !p.on_the_globe() {
                    return Err("That place isn't on the globe.".to_owned());
                }
                let (latitude, longitude) = (format!("{:.2}", p.latitude), format!("{:.2}", p.longitude));
                // Without what the file would read as something else.
                let name: String = p.name.chars().filter(|c| !c.is_control() && !r"#\$".contains(*c)).take(200).collect();
                let place = format!("{latitude},{longitude} {}", name.trim()).trim_end().to_owned();
                vec![(LATITUDE, latitude), (LONGITUDE, longitude), (PLACE, place)]
            }
            Self::Unit(unit) => vec![(UNIT, unit.name().to_owned())],
            Self::Gw2(on) => vec![(GW2, on.to_string())],
            Self::Plex(on) => vec![(PLEX, on.to_string())],
            Self::Documents(on) => vec![(DOCUMENTS, on.to_string())],
            // One the owner gave it is kept. Off, it is forgotten: that is
            // all that has it off, and signs out whoever was in.
            Self::Chat(true) if chat_password(env).is_some() => Vec::new(),
            Self::Chat(true) => vec![(CHAT, brain_host::secret()?)],
            Self::Chat(false) => vec![(CHAT, String::new())],
        })
    }
}

const ZONE: &str = "SCHEDULE_TIMEZONE";
const LATITUDE: &str = "WEATHER_LATITUDE";
const LONGITUDE: &str = "WEATHER_LONGITUDE";
const UNIT: &str = "WEATHER_UNIT";
const GW2: &str = "GW2_ENABLED";
const PLEX: &str = "PLEX_ENABLED";
const DOCUMENTS: &str = "DOCUMENTS_SHARED";
const CHAT: &str = "CHAT_PASSWORD";
/// What the place is called, after where it is: `48.85,2.35 Paris, …`. For
/// the pages, and for the brain to send with the weather, its card to name
/// the town (fritz_utils.weather_place_name, which reads it as Place::of).
const PLACE: &str = "WEATHER_PLACE";
/// Where his weather is for when his settings don't say (fritz_utils.py).
const UNSAID: (&str, &str) = ("35.85", "-86.39");

/// Where he takes his documents from (`DOC_FOLDER`), in his folder `home`.
pub fn documents(home: &Path) -> PathBuf {
    let env = env_file::read(home).unwrap_or_default();
    let named = env_file::get(&env, "DOC_FOLDER").filter(|d| !d.is_empty()).unwrap_or_else(|| "input".to_owned());
    // As Explorer writes it, which knows no `./input`.
    home.join(named).components().collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Kept {
    No,
    Yes,
    Unreadable,
}

/// How far he is set up, for the pages.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Status {
    pub card: Option<Card>,
    /// What suits that card.
    pub advised: Mind,
    /// What he is set to think with; null until it is chosen, and for
    /// models of the owner's own.
    pub mind: Option<Mind>,
    /// The model his settings name to think with, where they name some of
    /// the owner's own.
    pub own: Option<String>,
    /// What his settings name to look at his pictures. Null when that goes
    /// with what he thinks with.
    pub eyes: Option<String>,
    pub models: Models,
    /// Whether there is a token for his bot.
    pub token: Kept,
    /// The bot it is, if Discord was last asked about that one.
    pub bot: Option<Bot>,
    /// Who his owner is on Discord, by their number there.
    pub owner: Option<String>,
    pub choices: Choices,
}

const ROOT_USER: &str = "ROOT_USER";
const LINKS: &str = "IDENTITY_LINKS";

/// A person's number on Discord.
fn is_discord_id(id: &str) -> bool {
    (15..=20).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_digit())
}

/// `links` (IDENTITY_LINKS) with `desk` linked to `who`, and whatever was
/// linked to `desk`: he follows a link once, so one to a link leads nowhere.
fn linked(links: &str, desk: &str, who: &str) -> String {
    links
        .split(',')
        .filter_map(|pair| {
            let (alias, primary) = pair.split_once('=').unwrap_or((pair, ""));
            let alias = alias.trim();
            let whose = if primary.trim() == desk { who } else { primary.trim() };
            (!alias.is_empty() && alias != desk && alias != whose).then(|| format!("{alias}={whose}"))
        })
        .chain([format!("{desk}={who}")])
        .collect::<Vec<_>>()
        .join(",")
}

/// Who `links` has `desk` be, if somebody.
fn link_of<'a>(links: &'a str, desk: &str) -> Option<&'a str> {
    links.split(',').rev().filter_map(|pair| pair.split_once('=')).find(|(a, _)| a.trim() == desk).map(|(_, p)| p.trim())
}

/// Link `desk` to whoever his owner is, by his settings file in `home`,
/// unless it is linked to somebody.
pub(crate) fn link_to_owner(home: &Path, desk: &str) -> Result<(), String> {
    env_file::update(home, |env| {
        let (who, links) = (env_file::get(env, ROOT_USER).unwrap_or_default(), env_file::get(env, LINKS).unwrap_or_default());
        if link_of(&links, desk).is_some() {
            return Ok(Vec::new());
        }
        let who = link_of(&links, &who).unwrap_or(&who);
        Ok(vec![(LINKS, linked(&links, desk, who))])
    })
}

// ── A step ────────────────────────────────────────────────────────────────

/// How long a step that only asks may take: each thing it asks is given 15 s
/// by itself.
pub(crate) const ASKING: Duration = Duration::from_secs(100);

const ENDED: &str = "ended";

/// setup_steps.py or bring_over.py, or a test's own.
pub trait Steps: Send + Sync {
    /// Take `step` with `asked`, for at most `most`: what it came to.
    /// `began` is given its job, and `progress` each thing it says on the
    /// way.
    fn take(
        &self,
        step: &str,
        asked: &Value,
        most: Option<Duration>,
        began: &dyn Fn(Arc<Job>),
        progress: &mut dyn FnMut(&Value),
    ) -> Result<Value, Failed>;
}

/// The steps of one of his own programs.
pub(crate) struct Packed(pub &'static str);

impl Steps for Packed {
    fn take(
        &self,
        step: &str,
        asked: &Value,
        most: Option<Duration>,
        began: &dyn Fn(Arc<Job>),
        progress: &mut dyn FnMut(&Value),
    ) -> Result<Value, Failed> {
        let pack = brain_host::pack().ok_or_else(|| brain_host::NO_PACK.to_owned())?;
        let mut command = pack.command(self.0, brain_host::passed_on(std::env::vars_os()));
        command.arg(step);
        heard(command, asked, most, began, progress)
    }
}

/// Run a step's `command`: what its last line says.
pub(crate) fn heard(
    command: std::process::Command,
    asked: &Value,
    most: Option<Duration>,
    began: &dyn Fn(Arc<Job>),
    progress: &mut dyn FnMut(&Value),
) -> Result<Value, Failed> {
    let (mut part, mut end) = (Vec::new(), None);
    let mut line = |line: &[u8]| match said(line) {
        Some(Said::Progress(p)) => progress(&p),
        Some(Said::End(e)) => end = Some(e),
        None => {
            let line = String::from_utf8_lossy(line);
            if !line.trim().is_empty() {
                tracing::warn!("setup: {}", crate::printable(&line, 300));
            }
        }
    };
    let status = brain_host::run(command, asked.to_string().as_bytes(), most, began, |piece| {
        for &b in piece {
            if b == b'\n' {
                line(&part);
                part.clear();
            } else if part.len() < LINE_MAX_BYTES {
                part.push(b);
            }
        }
    })
    .map_err(|why| Failed::new("broken", format!("A step of the setup couldn't be taken. {why}")))?;
    line(&part);
    end.unwrap_or_else(|| {
        tracing::warn!(?status, "setup: a step ended without a word");
        Err(Failed::new(ENDED, "That step of the setup stopped before it was done. Try again."))
    })
}

/// Longer than any line a step prints.
const LINE_MAX_BYTES: usize = 64 * 1024;

enum Said {
    Progress(Value),
    End(Result<Value, Failed>),
}

/// What a line of a step's says, if it is one of its own.
fn said(line: &[u8]) -> Option<Said> {
    let v: Value = serde_json::from_slice(line).ok()?;
    match v.get("event")?.as_str()? {
        "progress" => Some(Said::Progress(v)),
        "done" => Some(Said::End(Ok(v))),
        "failed" => serde_json::from_value(v).ok().map(|f| Said::End(Err(f))),
        _ => None,
    }
}

/// What a step came to, as the kind of thing it is.
pub(crate) fn read<T: serde::de::DeserializeOwned>(v: Value) -> Result<T, Failed> {
    serde_json::from_value(v)
        .map_err(|e| Failed::new("broken", format!("A step of the setup said something else than it should ({e}).")))
}

// ── The setup ─────────────────────────────────────────────────────────────

#[derive(Default)]
struct Getting {
    models: Models,
    /// Its process, to end it by.
    job: Option<Arc<Job>>,
    /// The owner has stopped it.
    stopped: bool,
}

/// What Discord was asked last.
#[derive(Default)]
struct Asked {
    /// How often it was asked anything.
    times: u64,
    /// The token it was asked about, once it knew it.
    knew: Option<Checked>,
}

pub struct Setup {
    /// His data folder.
    home: PathBuf,
    /// This desk's id, as his settings have it now.
    client_id: fn() -> String,
    steps: Arc<dyn Steps>,
    /// Have him read his settings again, if Fritz runs him.
    restart: Arc<dyn Fn() + Send + Sync>,
    /// The same for what nobody pressed anything for just now: once he is
    /// done with what he is saying here. Waits.
    restart_after: Arc<dyn Fn() + Send + Sync>,
    asked: Mutex<Asked>,
    getting: Arc<Mutex<Getting>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The setup of the brain beside him, if there is one.
pub fn get() -> Result<&'static Setup, String> {
    static SETUP: std::sync::OnceLock<Setup> = std::sync::OnceLock::new();
    brain_host::pack().ok_or(brain_host::NO_PACK)?;
    Ok(SETUP.get_or_init(|| {
        let restart = || {
            // One he leaves to the owner has nothing to start anew.
            let _ = brain_host::restart();
        };
        let restart_after = move || {
            crate::once_he_is_done();
            restart();
        };
        let client_id = || settings::peek(|s| s.brain.client_id.clone());
        Setup::new(brain_host::home(), client_id, Arc::new(Packed("setup_steps.py")), Arc::new(restart), Arc::new(restart_after))
    }))
}

/// Change the settings file in `home`, made first if he has never been
/// started.
pub(crate) fn write(home: &Path, client_id: &str, change: impl FnOnce(&str) -> env_file::Change) -> Result<(), String> {
    crate::bring::settled(home)?;
    brain_host::furnish(home, client_id).map_err(|e| format!("His folder couldn't be made: {e}"))?;
    env_file::update(home, change)
}

/// Where he finds Ollama: `pc`'s own word wins over that of his settings,
/// `env`, as it does when he starts. None for where it is by itself.
fn ollama_host(pc: impl IntoIterator<Item = (OsString, OsString)>, env: &str) -> Option<String> {
    brain_host::passed_on(pc)
        .into_iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(brain_host::OLLAMA_HOST))
        .and_then(|(_, host)| host.into_string().ok())
        .or_else(|| env_file::get(env, brain_host::OLLAMA_HOST))
        .filter(|host| !host.trim().is_empty())
}

impl Setup {
    fn new(
        home: PathBuf,
        client_id: fn() -> String,
        steps: Arc<dyn Steps>,
        restart: Arc<dyn Fn() + Send + Sync>,
        restart_after: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        Self { home, client_id, steps, restart, restart_after, asked: Mutex::default(), getting: Arc::default() }
    }

    fn env(&self) -> String {
        env_file::read(&self.home).unwrap_or_default()
    }

    /// The bot Discord was asked about last, if it is the one he has.
    fn his_bot(&self, token: &Discord) -> Option<Bot> {
        lock(&self.asked).knew.as_ref().filter(|c| *token == Discord::Token(c.token.clone())).map(|c| c.bot.clone())
    }

    pub fn status(&self) -> Status {
        let (env, card, token) = (self.env(), card(), secrets::discord(&self.home));
        let (bot, mind) = (self.his_bot(&token), Mind::of(&env));
        Status {
            advised: Mind::for_card(card.as_ref().map_or(0, |c| c.memory)),
            card,
            mind,
            own: env_file::get(&env, THINKING).filter(|name| mind.is_none() && !name.is_empty()),
            eyes: env_file::get(&env, VISION).filter(|name| !name.is_empty()),
            models: self.models(),
            token: match token {
                Discord::No => Kept::No,
                Discord::Token(_) => Kept::Yes,
                Discord::Unreadable => Kept::Unreadable,
            },
            bot,
            owner: env_file::get(&env, ROOT_USER)
                .and_then(|who| who.strip_prefix("discord-").map(str::to_owned))
                .filter(|id| is_discord_id(id)),
            choices: Choices::of(&env),
        }
    }

    /// Set one of his settings, and have him read them again.
    pub fn choose(&self, choice: Choice) -> Result<(), String> {
        let change = choice.change(&self.env())?;
        write(&self.home, &(self.client_id)(), |_| Ok(change))?;
        (self.restart)();
        Ok(())
    }

    /// The password the web chat asks for; null while it is off. For the
    /// owner's clipboard alone.
    pub fn chat_password(&self) -> Option<String> {
        chat_password(&self.env())
    }

    /// The places called `name`. Waits.
    pub fn find_place(&self, name: &str) -> Result<Vec<Place>, Failed> {
        #[derive(Deserialize)]
        struct Found {
            places: Vec<Place>,
        }
        let found = self.steps.take("place", &json!({ "name": name }), Some(ASKING), &|_| {}, &mut |_| {});
        Ok(found.and_then(read::<Found>)?.places)
    }

    /// Where his settings file is, made first if he has never been started.
    fn settings_file(&self) -> Result<PathBuf, String> {
        crate::bring::settled(&self.home)?;
        brain_host::furnish(&self.home, &(self.client_id)()).map_err(|e| format!("His folder couldn't be made: {e}"))?;
        Ok(self.home.join(env_file::FILE))
    }

    /// Open his settings file, for the owner to change.
    pub fn open_settings_file(&self) -> Result<(), String> {
        // By name: Windows has no program for a file that is all extension.
        let notepad = std::process::Command::new("notepad.exe").arg(self.settings_file()?).spawn();
        notepad.map(|_| ()).map_err(|e| format!("Notepad didn't start: {e}"))
    }

    fn ollama_host(&self) -> Option<String> {
        ollama_host(std::env::vars_os(), &self.env())
    }

    /// Whether Ollama is there, and which of his models it has ready. Waits.
    pub fn ollama(&self) -> Result<Ollama, Failed> {
        let found = self.steps.take("ollama", &json!({ "host": self.ollama_host() }), Some(ASKING), &|_| {}, &mut |_| {})?;
        Ok(read::<Ollama>(found)?.kept_to(ollama_memory::status))
    }

    pub fn models(&self) -> Models {
        lock(&self.getting).models.clone()
    }

    /// Get ready what `mind` takes, with his eyes or not, and then set him to
    /// think with it: how that stands as it begins. `told` hears how it goes
    /// on, on a thread of its own; he is started anew at the end, once he is
    /// done with what he is saying. Where he looks at pictures with another
    /// model, that is before it: he can talk while it comes, and if it never
    /// does.
    pub fn get_models(
        &self,
        mind: Mind,
        pictures: bool,
        told: impl Fn(&Models) + Send + Sync + 'static,
    ) -> Result<Models, String> {
        let names: Vec<String> = mind.needs(pictures).into_iter().map(str::to_owned).collect();
        let first = {
            let mut g = lock(&self.getting);
            if g.models.running {
                return Err("His models are being got ready already.".to_owned());
            }
            let models = Models { running: true, names: names.clone(), ..Models::default() };
            *g = Getting { models: models.clone(), ..Getting::default() };
            models
        };
        let (getting, steps, restart_after) = (self.getting.clone(), self.steps.clone(), self.restart_after.clone());
        let (home, client_id) = (self.home.clone(), self.client_id);
        let asked = json!({ "host": self.ollama_host(), "models": names });
        // The last he thinks with, where his eyes come after it and he isn't
        // set to think with it already.
        let enough = match names.as_slice() {
            [.., last, eyes] if eyes == EYES && Mind::of(&self.env()) != Some(mind) => Some(last.clone()),
            _ => None,
        };
        thread::Builder::new()
            .name("setup-models".into())
            .spawn(move || {
                let change = |how: &dyn Fn(&mut Getting)| {
                    let now = {
                        let mut g = lock(&getting);
                        how(&mut g);
                        g.models.clone()
                    };
                    told(&now);
                };
                let began = |job: Arc<Job>| {
                    let mut g = lock(&getting);
                    if g.stopped {
                        job.end();
                    }
                    g.job = Some(job);
                };
                let think = || {
                    let (thinking, fast) = mind.models();
                    write(&home, &client_id(), |env| {
                        let mut his = vec![(THINKING, thinking.to_owned()), (FAST, fast.to_owned())];
                        // Setup once wrote it down for everybody: it would look in place of what sees here.
                        if mind.sees() && env_file::get(env, VISION).as_deref() == Some(EYES) {
                            his.push((VISION, String::new()));
                        }
                        Ok(his)
                    })
                };
                let mut thinks = false;
                let got = steps.take("models", &asked, None, &began, &mut |p| {
                    let word = |name: &str| p[name].as_str().map(str::to_owned);
                    if !thinks && enough.is_some() && word("model") == enough && word("doing").as_deref() == Some("ready") {
                        // Refused, it is tried again at the end, which says why.
                        thinks = think().is_ok();
                        if thinks {
                            // It waits for him, and what is still coming is
                            // heard on this thread.
                            let restart_after = restart_after.clone();
                            thread::spawn(move || restart_after());
                        }
                    }
                    change(&|g| {
                        (g.models.model, g.models.doing) = (word("model"), word("doing"));
                        (g.models.done, g.models.total) = (p["done"].as_u64(), p["total"].as_u64());
                    });
                });
                let came_to = got.and_then(|_| if thinks { Ok(()) } else { think().map_err(Failed::from) });
                change(&|g| {
                    g.models = Models {
                        names: g.models.names.clone(),
                        finished: came_to.is_ok(),
                        // Stopped, it didn't fail.
                        failed: came_to.clone().err().filter(|_| !g.stopped),
                        ..Models::default()
                    };
                    g.job = None;
                });
                // Said first: they are here, however long he goes on.
                if came_to.is_ok() && !thinks {
                    restart_after();
                }
            })
            .map_err(|e| {
                *lock(&self.getting) = Getting::default();
                format!("They can't be got ready: {e}")
            })?;
        Ok(first)
    }

    /// Stop getting them. What has come of one half downloaded is Ollama's
    /// to keep.
    pub fn stop_models(&self) {
        let mut g = lock(&self.getting);
        g.stopped = true;
        if let Some(job) = &g.job {
            job.end();
        }
    }

    /// Ask Discord whose `token` is; without one, whose the one he has is.
    /// Waits.
    pub fn check(&self, token: Option<String>) -> Result<Bot, Failed> {
        let token = match (token, secrets::discord(&self.home)) {
            (Some(t), _) | (None, Discord::Token(t)) => t,
            (None, Discord::No | Discord::Unreadable) => return Err(Failed::new("no_token", "Paste his bot's token first.")),
        };
        // None is the one to keep until Discord knows it, and then only if it
        // is the one asked about last: a page left while it was asked shows
        // another by the time the answer comes.
        let mine = {
            let mut asked = lock(&self.asked);
            asked.times += 1;
            asked.knew = None;
            asked.times
        };
        let came_to = self.steps.take("discord", &json!({ "token": token }), Some(ASKING), &|_| {}, &mut |_| {});
        let bot: Bot = came_to.and_then(read)?;
        let mut asked = lock(&self.asked);
        if asked.times == mine {
            asked.knew = Some(Checked { token: token.trim().to_owned(), bot: bot.clone() });
        }
        Ok(bot)
    }

    /// Keep the token Discord knew, and have him be on Discord from now on.
    /// `owner` is who his owner is there, by their number: the bot's own
    /// owner when none is given. This desk is theirs from then on.
    pub fn keep(&self, owner: Option<&str>) -> Result<(), String> {
        let (token, id) = {
            let asked = lock(&self.asked);
            let c = asked.knew.as_ref().ok_or("Check his bot's token first.")?;
            let id = owner.map(str::trim).or(c.bot.owner.as_ref().map(|o| o.id.as_str())).unwrap_or_default().to_owned();
            (c.token.clone(), id)
        };
        if !is_discord_id(&id) {
            return Err("That isn't a Discord user ID: those are 15 to 20 digits.".to_owned());
        }
        let (who, desk) = (format!("discord-{id}"), brain_host::desk_identity(&(self.client_id)()));
        write(&self.home, &(self.client_id)(), |env| {
            let links = env_file::get(env, LINKS).unwrap_or_default();
            // Somebody else's already, whom he knows them as: then that one.
            let who = link_of(&links, &who).filter(|p| !p.is_empty() && *p != desk).unwrap_or(&who);
            // The owner was somebody of their own at this desk until now. Said
            // before the link is there: nothing says so after it.
            if link_of(&links, &desk).is_none() && self.home.join(brain_host::DATABASE).exists() {
                brain_host::to_move(&self.home, &desk).map_err(|e| format!("What he knows at this desk can't be moved: {e}"))?;
            }
            Ok(vec![(ROOT_USER, who.to_owned()), (LINKS, linked(&links, &desk, who))])
        })?;
        secrets::keep_discord(&self.home, &token)?;
        tracing::info!("setup: his Discord token is kept, and this desk is his owner's");
        (self.restart)();
        Ok(())
    }

    /// Forget his bot's token: he is at this desk alone from then on. Whose
    /// the desk is stays as it is, and so does what he knows.
    pub fn forget(&self) -> Result<(), String> {
        crate::bring::settled(&self.home)?;
        {
            let mut asked = lock(&self.asked);
            asked.times += 1;
            asked.knew = None;
        }
        secrets::forget_discord(&self.home)?;
        tracing::info!("setup: his Discord token is forgotten");
        (self.restart)();
        Ok(())
    }

    /// The address of a page the setup opens. An invitation is for the bot he
    /// has, never for one only tried.
    pub fn page(&self, which: &str) -> Result<String, String> {
        let his = self.his_bot(&secrets::discord(&self.home));
        page(which, his.as_ref().map(|b| b.application_id.as_str()))
    }
}

/// What he asks to be let do in a server: see its channels, write in them
/// and in their threads, with links' previews and files, read what was
/// written before, join its voice channels and speak there, send voice
/// messages, put up polls and make events.
const PERMISSIONS: u64 = 1 << 10 | 1 << 11 | 1 << 38 | 1 << 14 | 1 << 15 | 1 << 16 | 1 << 20 | 1 << 21 | 1 << 46 | 1 << 49 | 1 << 44;

/// The address of a page a window asks for, with or without a brain beside
/// him: an invitation alone needs one.
pub fn address(which: &str) -> Result<String, String> {
    get().map_or_else(|_| page(which, None), |setup| setup.page(which))
}

/// Google Cloud's page that turns an API on, for its name.
const ENABLE_API: &str = "https://console.cloud.google.com/apis/enableflow;apiid=";

/// The pages a window may have opened, by name: never an address of its own.
fn page(which: &str, application: Option<&str>) -> Result<String, String> {
    match which {
        "ollama" => Ok("https://ollama.com/download/windows".to_owned()),
        "discordApplications" => Ok("https://discord.com/developers/applications".to_owned()),
        "gw2Keys" => Ok("https://account.arena.net/applications".to_owned()),
        "releases" => Ok("https://github.com/NickSanft/MisterFritz/releases".to_owned()),
        // Settings › Google's: the README's, and Google Cloud's for a client.
        "googleGuards" => Ok("https://github.com/NickSanft/MisterFritz#google-read-only-yours-alone".to_owned()),
        "googleOwnBrain" => Ok("https://github.com/NickSanft/MisterFritz#signing-in-to-google".to_owned()),
        "googlePersonal" => Ok("https://console.cloud.google.com/auth/overview/personal".to_owned()),
        "googleStart" => Ok("https://console.cloud.google.com/auth/overview".to_owned()),
        "googleAudience" => Ok("https://console.cloud.google.com/auth/audience".to_owned()),
        "googleClients" => Ok("https://console.cloud.google.com/auth/clients".to_owned()),
        "gmailApi" => Ok(format!("{ENABLE_API}gmail.googleapis.com")),
        "calendarApi" => Ok(format!("{ENABLE_API}calendar-json.googleapis.com")),
        "driveApi" => Ok(format!("{ENABLE_API}drive.googleapis.com")),
        // Settings › Plex's: Plex's own page to have the server from, and the
        // server's on this PC, where its owner claims it.
        "plexDownload" => Ok("https://www.plex.tv/media-server-downloads/".to_owned()),
        "plexHere" => Ok("http://127.0.0.1:32400/web".to_owned()),
        // To a server (0), and not to an account of somebody's (1).
        "discordInvite" => application
            .filter(|id| is_discord_id(id))
            .map(|id| {
                format!(
                    "https://discord.com/oauth2/authorize?client_id={id}&scope=bot+applications.commands&integration_type=0&permissions={PERMISSIONS}"
                )
            })
            .ok_or_else(|| "Check his bot's token first.".to_owned()),
        _ => Err(format!("there is no page {which:?}")),
    }
}

/// Open `url` in the owner's browser: one of `page`'s, his panel's, or a
/// link What he said holds (`said::link` reads it first).
pub fn open(url: &str) -> Result<(), String> {
    use windows::core::{w, HSTRING, PCWSTR};
    use windows::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_FLAG_NO_UI, SEE_MASK_NOASYNC, SHELLEXECUTEINFOW};
    use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    let url = HSTRING::from(url);
    crate::autostart::with_com(move || {
        let mut what = SHELLEXECUTEINFOW {
            cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
            // Done before this thread ends, with no window of its own.
            fMask: SEE_MASK_NOASYNC | SEE_MASK_FLAG_NO_UI,
            lpVerb: w!("open"),
            lpFile: PCWSTR(url.as_ptr()),
            nShow: SW_SHOWNORMAL.0,
            ..Default::default()
        };
        // SAFETY: COM is started on this thread, the struct is whole, and
        // the address outlives the call.
        unsafe { ShellExecuteExW(&mut what) }.map_err(|e| format!("Windows couldn't open {url} in your browser: {}", e.message()))
    })
}

// ── A brain already here ──────────────────────────────────────────────────

/// Where a brain the owner runs answers, unless they set it elsewhere.
const ITS_PORT: u16 = 8001;
/// What it asks a stranger to sign in to (admin_panel.py).
const REALM: &str = "MisterFritz admin";

/// Whether a brain the owner runs is answering on this PC. Waits, not long.
pub fn one_here() -> bool {
    is_one(SocketAddr::from((Ipv4Addr::LOCALHOST, ITS_PORT))).unwrap_or(false)
}

fn is_one(at: SocketAddr) -> io::Result<bool> {
    use std::io::{Read, Write};
    const WAIT: Duration = Duration::from_millis(700);
    let mut to = TcpStream::connect_timeout(&at, WAIT)?;
    to.set_read_timeout(Some(WAIT))?;
    to.set_write_timeout(Some(WAIT))?;
    to.write_all(format!("GET / HTTP/1.1\r\nHost: {at}\r\nConnection: close\r\n\r\n").as_bytes())?;
    let mut answer = Vec::new();
    // What came before it fell silent or went away is enough to tell by.
    let _ = to.take(4096).read_to_end(&mut answer);
    Ok(String::from_utf8_lossy(&answer).contains(REALM))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::net::TcpListener;
    use std::process::Command;
    use std::sync::mpsc;

    const APP: &str = "123456789012345678";
    const ME: &str = "223456789012345678";
    const TOKEN: &str = "a-token.that-is.nobodys";

    fn folder(name: &str) -> PathBuf {
        let d = crate::scratch::run().join(format!("setup-{name}")).join("brain");
        let _ = std::fs::remove_dir_all(d.parent().unwrap());
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Steps that answer as they are told to, and what each was asked.
    #[derive(Default)]
    struct Told {
        answers: Mutex<VecDeque<Result<Value, Failed>>>,
        asked: Mutex<Vec<(String, Value, bool)>>,
        /// Held by the test while `models` is to go on.
        going: Mutex<Option<mpsc::Receiver<()>>>,
        says: Vec<Value>,
    }

    impl Steps for Told {
        fn take(
            &self,
            step: &str,
            asked: &Value,
            most: Option<Duration>,
            _: &dyn Fn(Arc<Job>),
            progress: &mut dyn FnMut(&Value),
        ) -> Result<Value, Failed> {
            lock(&self.asked).push((step.to_owned(), asked.clone(), most.is_some()));
            self.says.iter().for_each(progress);
            // Let go of before the wait: another step may be taken meanwhile.
            let going = lock(&self.going).take();
            if let Some(going) = going {
                let _ = going.recv();
            }
            lock(&self.answers).pop_front().expect("an answer")
        }
    }

    struct Set {
        setup: Setup,
        steps: Arc<Told>,
        /// How often he was started anew: at once, and once he was done.
        restarts: Arc<Mutex<u32>>,
        after: Arc<Mutex<u32>>,
    }

    impl Set {
        fn new(name: &str, steps: Told) -> Self {
            let (steps, restarts, after) = (Arc::new(steps), Arc::new(Mutex::new(0)), Arc::new(Mutex::new(0)));
            let count = |its: &Arc<Mutex<u32>>| {
                let its = its.clone();
                Arc::new(move || *lock(&its) += 1)
            };
            let setup = Setup::new(folder(name), || "nick-pc".to_owned(), steps.clone(), count(&restarts), count(&after));
            Self { setup, steps, restarts, after }
        }

        fn answer(&self, with: Result<Value, Failed>) -> &Self {
            lock(&self.steps.answers).push_back(with);
            self
        }

        fn env(&self, name: &str) -> Option<String> {
            env_file::get(&self.setup.env(), name)
        }

        /// Wait for a step that another thread takes to have begun.
        fn until_asked(&self) {
            let began = std::time::Instant::now();
            while lock(&self.steps.asked).is_empty() {
                assert!(began.elapsed() < Duration::from_secs(10), "it is asked");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// How often he was started anew, by a press alone.
        fn restarted(&self) -> u32 {
            *lock(&self.restarts)
        }

        /// The same once his models had come, which is said first: `times`,
        /// and not at once.
        fn restarts_after(&self, times: u32) {
            let began = std::time::Instant::now();
            while *lock(&self.after) < times {
                assert!(began.elapsed() < Duration::from_secs(10), "he is started anew");
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!((*lock(&self.after), self.restarted()), (times, 0));
        }
    }

    fn bot() -> Value {
        json!({ "event": "done", "bot": "Fritz", "application_id": APP, "owner": { "id": ME, "name": "Nick" } })
    }

    /// Until what was brought over is in its place, what is set would only
    /// be set aside: it is refused, and nothing of his is touched.
    #[test]
    fn nothing_is_set_while_he_is_being_put_in_his_place() {
        let s = Set::new("unsettled", Told::default());
        s.answer(Ok(bot()));
        s.setup.check(Some(TOKEN.to_owned())).unwrap();
        secrets::keep_discord(&s.setup.home, TOKEN).unwrap();
        std::fs::create_dir(s.setup.home.join("bring.ready")).unwrap();
        // Never open_settings_file here: it would open Notepad on this PC.
        let no = [s.setup.choose(Choice::Gw2(true)), s.setup.keep(None), s.setup.forget(), s.setup.settings_file().map(|_| ())];
        for r in no {
            assert!(r.unwrap_err().contains("takes its place as he starts again"));
        }
        assert!(!s.setup.home.join(env_file::FILE).exists() && secrets::discord(&s.setup.home) == Discord::Token(TOKEN.to_owned()));
        assert_eq!(s.restarted(), 0);
        std::fs::remove_dir(s.setup.home.join("bring.ready")).unwrap();
        s.setup.choose(Choice::Gw2(true)).unwrap();
    }

    // ── His models ────────────────────────────────────────────────────────

    #[test]
    fn a_card_is_given_what_it_can_hold() {
        for (gb, want) in [(0.0, Mind::Small), (11.0, Mind::Small), (11.4, Mind::Small), (11.5, Mind::Gemma), (12.0, Mind::Gemma), (16.0, Mind::Gemma), (48.0, Mind::Gemma)] {
            assert_eq!(Mind::for_card((gb * GIB as f64) as u64), want, "{gb}");
        }
        assert_eq!(Mind::Gemma.needs(false), [MEMORY, GEMMA]);
        assert_eq!(Mind::Gemma.needs(true), [MEMORY, GEMMA], "it sees for itself");
        assert_eq!(Mind::Large.needs(false), [MEMORY, LARGE]);
        assert_eq!(Mind::Both.needs(true), [MEMORY, SMALL, LARGE, EYES]);
        assert_eq!(Mind::Small.needs(true), [MEMORY, SMALL, EYES]);
    }

    /// The models are the ones the step knows how to get, and the settings
    /// the ones the brain reads.
    #[test]
    fn the_names_are_the_brains_own() {
        let steps = include_str!("../../../setup_steps.py");
        for name in [GEMMA, LARGE, SMALL, EYES, MEMORY] {
            assert!(steps.contains(&format!("    Model(\"{name}\", ")), "{name}");
        }
        for step in ["ollama", "models", "discord", "place"] {
            assert!(steps.contains(&format!("    \"{step}\": lambda asked, say: ")), "{step}");
        }
        let utils = include_str!("../../../fritz_utils.py").replace("\r\n", "\n");
        for name in [THINKING, FAST, VISION, LINKS, ROOT_USER, ZONE, GW2, PLEX, DOCUMENTS, "DOC_FOLDER"] {
            assert!(utils.contains(&format!("\"{name}\"")), "{name}");
        }
        for (name, default) in [(LATITUDE, UNSAID.0), (LONGITUDE, UNSAID.1), (UNIT, "fahrenheit")] {
            assert!(utils.contains(&format!("os.environ.get(\"{name}\", \"{default}\")")), "{name}");
        }
        // What he thinks with when his settings don't say is the first choice.
        let (thinking, fast) = Mind::Gemma.models();
        for (name, default) in [(THINKING, thinking), (FAST, fast), ("EMBEDDING_MODEL", MEMORY)] {
            assert!(utils.contains(&format!("{name} = os.environ.get(\"{name}\", \"{default}\").strip() or \"{default}\"\n")), "{name}");
        }
        assert!(steps.lines().any(|l| l == format!("EYES = \"{EYES}\"")));
        assert!(include_str!("../../../admin_panel.py").contains(&format!("Basic realm=\"{REALM}\"")));
    }

    #[test]
    fn his_models_are_got_and_he_is_started_anew() {
        let (go_on, going) = mpsc::channel();
        let says = vec![
            json!({ "event": "progress", "model": MEMORY, "doing": "ready" }),
            json!({ "event": "progress", "model": LARGE, "doing": "downloading", "done": 5, "total": 10 }),
        ];
        let s = Set::new("models", Told { going: Mutex::new(Some(going)), says, ..Told::default() });
        s.answer(Ok(json!({ "event": "done", "models": [MEMORY, LARGE] })));
        assert_eq!(s.setup.status().mind, None, "nothing is chosen yet");
        let (tell, told) = mpsc::channel();
        let told_of = move |m: &Models| tell.send(m.clone()).unwrap();
        let first = s.setup.get_models(Mind::Large, false, told_of).unwrap();
        let names: Vec<String> = vec![MEMORY.into(), LARGE.into()];
        assert_eq!(first, Models { running: true, names: names.clone(), ..Models::default() });
        assert_eq!(told.recv().unwrap().doing.as_deref(), Some("ready"));
        let at = Models {
            running: true,
            names: names.clone(),
            model: Some(LARGE.into()),
            doing: Some("downloading".into()),
            done: Some(5),
            total: Some(10),
            ..Models::default()
        };
        assert_eq!(told.recv().unwrap(), at);
        assert_eq!(s.setup.status().models, at);
        assert!(s.setup.get_models(Mind::Small, true, |_| {}).is_err(), "one at a time");
        assert_eq!(s.env(THINKING), None, "not before they are there");
        s.restarts_after(0);
        go_on.send(()).unwrap();
        let end = Models { names: names.clone(), finished: true, ..Models::default() };
        assert_eq!(told.recv().unwrap(), end);
        assert_eq!((s.setup.models(), s.setup.status().mind), (end, Some(Mind::Large)));
        s.restarts_after(1);
        assert_eq!((s.env(THINKING), s.env(FAST)), (Some(LARGE.into()), Some(LARGE.into())));
        assert_eq!(s.env(ROOT_USER).as_deref(), Some("desktop-nick-pc"), "a file he can start with");
        let (step, asked, limited) = lock(&s.steps.asked)[0].clone();
        assert_eq!((step.as_str(), &asked["models"], limited), ("models", &json!(names), false), "as long as it takes");
        assert!(told.recv().is_err(), "that was all");
    }

    /// With llama3.2 or gpt-oss he looks at pictures with llava: 4.7 GB he
    /// was kept from talking for, with all he thinks with here.
    #[test]
    fn he_can_think_before_he_can_see() {
        let ready = |name: &str| json!({ "event": "progress", "model": name, "doing": "ready" });
        for (name, mind, his, came) in [
            ("sees", Mind::Both, vec![MEMORY, SMALL, LARGE], true),
            ("sees not", Mind::Small, vec![MEMORY, SMALL], false),
        ] {
            let (go_on, going) = mpsc::channel();
            let mut says: Vec<Value> = his.iter().map(|m| ready(m)).collect();
            says.push(json!({ "event": "progress", "model": EYES, "doing": "downloading", "done": 5, "total": 10 }));
            let s = Set::new(name, Told { going: Mutex::new(Some(going)), says, ..Told::default() });
            s.answer(if came { Ok(json!({ "event": "done" })) } else { Err(Failed::new("cut_off", "llava: gone.")) });
            let (tell, told) = mpsc::channel();
            let env = s.setup.home.join(env_file::FILE);
            let hear = move |m: &Models| tell.send((m.clone(), std::fs::read_to_string(&env).unwrap_or_default())).unwrap();
            s.setup.get_models(mind, true, hear).unwrap();
            for (i, model) in his.iter().enumerate() {
                let (m, env) = told.recv().unwrap();
                assert_eq!((m.running, m.model.as_deref(), m.doing.as_deref()), (true, Some(*model), Some("ready")));
                assert_eq!(Mind::of(&env), (i + 1 == his.len()).then_some(mind), "once he has all he thinks with, and told by then");
            }
            assert_eq!(told.recv().unwrap().0.model.as_deref(), Some(EYES));
            s.restarts_after(1);
            assert_eq!((s.setup.status().mind, s.setup.models().running), (Some(mind), true));
            go_on.send(()).unwrap();
            let (end, _) = told.recv().unwrap();
            assert_eq!((end.running, end.finished, end.failed.is_some()), (false, came, !came));
            assert!(told.recv().is_err(), "that was all");
            s.restarts_after(1);
            assert_eq!(s.setup.status().mind, Some(mind), "what never came takes nothing from him");
            // Thinking with it already, he is started anew for his eyes alone.
            s.answer(Ok(json!({ "event": "done" })));
            let (tell, told) = mpsc::channel();
            s.setup.get_models(mind, true, move |m| tell.send(m.clone()).unwrap()).unwrap();
            assert!(told.iter().last().unwrap().finished);
            s.restarts_after(2);
        }
    }

    #[test]
    fn models_that_cant_be_got_say_why_and_may_be_tried_again() {
        let s = Set::new("nomodels", Told::default());
        let why = Failed::new("no_ollama", "Ollama isn't answering.");
        s.answer(Err(why.clone()));
        let (tell, told) = mpsc::channel();
        s.setup.get_models(Mind::Small, false, move |m| tell.send(m.clone()).unwrap()).unwrap();
        let end = told.recv().unwrap();
        assert_eq!((end.running, end.finished, end.failed), (false, false, Some(why)));
        assert_eq!(s.env(THINKING), None, "he has those he had");
        assert!(told.recv().is_err(), "that was all");
        s.restarts_after(0);
        s.answer(Ok(json!({ "event": "done" })));
        let (tell, told) = mpsc::channel();
        s.setup.get_models(Mind::Small, false, move |m| tell.send(m.clone()).unwrap()).unwrap();
        assert!(told.recv().unwrap().finished);
        s.restarts_after(1);
        // There, but not his: he can't be told of them.
        std::fs::remove_file(s.setup.home.join(env_file::FILE)).unwrap();
        std::fs::create_dir(s.setup.home.join(env_file::FILE)).unwrap();
        s.answer(Ok(json!({ "event": "done" })));
        let (tell, told) = mpsc::channel();
        s.setup.get_models(Mind::Large, false, move |m| tell.send(m.clone()).unwrap()).unwrap();
        let end = told.recv().unwrap();
        assert!(!end.finished && end.failed.unwrap().say.contains("settings file"));
        assert!(told.recv().is_err(), "that was all");
        s.restarts_after(1);
    }

    /// They may take an hour to come, and he goes on answering: he isn't cut
    /// off as they do. That they are here is said without waiting for him.
    #[test]
    fn a_download_that_ends_waits_until_he_has_finished() {
        let (go_on, going) = mpsc::channel::<()>();
        let going = Mutex::new(going);
        let waits = Arc::new(move || lock(&going).recv().unwrap());
        let steps = Arc::new(Told::default());
        lock(&steps.answers).push_back(Ok(json!({ "event": "done" })));
        let setup = Setup::new(folder("waits"), || "nick-pc".to_owned(), steps, Arc::new(|| panic!("cut off")), waits);
        let (tell, told) = mpsc::channel();
        setup.get_models(Mind::Small, false, move |m| tell.send(m.clone()).unwrap()).unwrap();
        assert!(told.recv_timeout(Duration::from_secs(10)).unwrap().finished, "said while he is still speaking");
        assert_eq!((setup.models().finished, setup.status().mind), (true, Some(Mind::Small)));
        go_on.send(()).unwrap();
        let src = include_str!("setup.rs").replace("\r\n", "\n");
        let his = &src[src.find("\npub fn get() ").unwrap()..];
        let his = &his[..his.find("\n}\n").unwrap()];
        let after = ["let restart_after = move || {", "crate::once_he_is_done();", "restart();\n        };", "Arc::new(restart), Arc::new(restart_after)"];
        let mut at = 0;
        for step in after {
            at += his[at..].find(step).expect(step);
        }
    }

    /// Models of the owner's own, by name; his own choices, and none, by none.
    #[test]
    fn models_of_the_owners_own_are_told_from_none_at_all() {
        let s = Set::new("own", Told::default());
        for (thinking, fast, mind, own) in [
            (None, None, None, None),
            (Some("qwen3:30b"), Some("llama3.2"), None, Some("qwen3:30b")),
            (Some("gpt-oss:20b"), None, None, Some("gpt-oss:20b")),
            (Some(GEMMA), Some(GEMMA), Some(Mind::Gemma), None),
            (Some(""), Some("llama3.2"), None, None),
        ] {
            let his = [(THINKING, thinking), (FAST, fast)].into_iter().filter_map(|(n, v)| Some((n, v?.to_owned()))).collect();
            write(&s.setup.home, "nick-pc", |_| Ok(his)).unwrap();
            let status = s.setup.status();
            assert_eq!((status.mind, status.own.as_deref()), (mind, own), "{thinking:?}, {fast:?}");
        }
    }

    /// llava by name, as it was once written down for everybody, gives way
    /// to what sees for itself, and to nothing else; another stays.
    #[test]
    fn what_he_sees_with_goes_with_what_he_thinks_with() {
        for (had, mind, want) in [
            (None, Mind::Gemma, None),
            (Some(EYES), Mind::Gemma, Some("")),
            (Some(EYES), Mind::Small, Some(EYES)),
            (Some("qwen3-vl"), Mind::Gemma, Some("qwen3-vl")),
            (Some(GEMMA), Mind::Large, Some(GEMMA)),
        ] {
            let s = Set::new("eyes", Told::default());
            if let Some(had) = had {
                write(&s.setup.home, "nick-pc", |_| Ok(vec![(VISION, had.to_owned())])).unwrap();
            }
            s.answer(Ok(json!({ "event": "done" })));
            let (tell, told) = mpsc::channel();
            s.setup.get_models(mind, true, move |m| tell.send(m.clone()).unwrap()).unwrap();
            assert!(told.recv().unwrap().finished);
            assert_eq!(s.env(VISION).as_deref(), want, "{had:?}, {mind:?}");
            let status = s.setup.status();
            assert_eq!((status.mind, status.eyes.as_deref()), (Some(mind), want.filter(|w| !w.is_empty())), "{had:?}, {mind:?}");
        }
    }

    /// Asked where he will ask it.
    #[test]
    fn ollama_is_looked_for_where_he_looks() {
        let pc = |host: &str| vec![(OsString::from("Ollama_Host"), host.into()), ("PATH".into(), "x".into())];
        let his = "OLLAMA_HOST=http://192.168.1.5:11434";
        assert_eq!(ollama_host(pc("0.0.0.0:11500"), his).as_deref(), Some("127.0.0.1:11500"));
        assert_eq!(ollama_host([], his).as_deref(), Some("http://192.168.1.5:11434"));
        for (pc, his) in [(pc(" "), his), (vec![], ""), (vec![], "OLLAMA_HOST=")] {
            assert_eq!(ollama_host(pc, his), None);
        }
    }

    /// What this PC has set is Ollama's here, and no other's.
    #[test]
    fn what_ollama_may_hold_is_said_of_this_pcs_alone() {
        let said = |more: Value| {
            let mut done = json!({ "event": "done", "version": "0.40.25", "models": [] });
            done.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            read::<Ollama>(done).unwrap()
        };
        let memory = Memory { on: true, his: true, theirs: vec![] };
        assert_eq!(said(json!({ "here": true })).kept_to(|| Ok(memory.clone())).memory, Some(memory));
        assert_eq!(said(json!({ "here": true })).kept_to(|| Err("no".into())).memory, None);
        for elsewhere in [json!({ "here": false }), json!({}), json!({ "memory": { "on": true } })] {
            assert_eq!(said(elsewhere).kept_to(|| panic!("asked")).memory, None);
        }
    }

    #[test]
    fn his_settings_say_what_he_thinks_with() {
        for (mind, env) in [
            (Some(Mind::Gemma), "THINKING_OLLAMA_MODEL=gemma4-fritz\nFAST_OLLAMA_MODEL=gemma4-fritz"),
            (Some(Mind::Large), "THINKING_OLLAMA_MODEL=gpt-oss\nFAST_OLLAMA_MODEL=gpt-oss"),
            (Some(Mind::Both), "THINKING_OLLAMA_MODEL=gpt-oss\nFAST_OLLAMA_MODEL=llama3.2"),
            (Some(Mind::Small), "THINKING_OLLAMA_MODEL=llama3.2\nFAST_OLLAMA_MODEL=llama3.2"),
            (None, "THINKING_OLLAMA_MODEL=mine\nFAST_OLLAMA_MODEL=llama3.2"),
            (None, "THINKING_OLLAMA_MODEL=gpt-oss"),
            (None, "THINKING_OLLAMA_MODEL=gemma4-fritz\nFAST_OLLAMA_MODEL=llama3.2"),
        ] {
            assert_eq!(Mind::of(env), mind, "{env}");
        }
    }

    // ── His settings ──────────────────────────────────────────────────────

    fn paris() -> Place {
        Place { name: "Paris, Île-de-France, France".into(), latitude: 48.853, longitude: 2.35 }
    }

    /// Each is written by the name he reads it by, and read back.
    #[test]
    fn what_is_chosen_is_his_at_his_next_start() {
        let s = Set::new("choices", Told::default());
        s.setup.choose(Choice::TimeZone(None)).unwrap();
        let first = Choices { time_zone: None, place: None, unit: Some(Unit::here()), gw2: false, plex: false, documents: false, chat: false };
        assert_eq!(s.setup.status().choices, first, "nowhere, until it is chosen");
        s.setup.choose(Choice::TimeZone(Some("America/Argentina/Buenos_Aires".into()))).unwrap();
        s.setup.choose(Choice::Place(Some(paris()))).unwrap();
        s.setup.choose(Choice::Unit(Unit::Celsius)).unwrap();
        s.setup.choose(Choice::Gw2(true)).unwrap();
        s.setup.choose(Choice::Plex(true)).unwrap();
        s.setup.choose(Choice::Documents(true)).unwrap();
        for (name, want) in [
            (ZONE, "America/Argentina/Buenos_Aires"),
            (LATITUDE, "48.85"),
            (LONGITUDE, "2.35"),
            (UNIT, "celsius"),
            (GW2, "true"),
            (PLEX, "true"),
            (DOCUMENTS, "true"),
        ] {
            assert_eq!(s.env(name).as_deref(), Some(want), "{name}");
        }
        let want = Choices {
            time_zone: Some("America/Argentina/Buenos_Aires".into()),
            place: Some(Place { latitude: 48.85, ..paris() }),
            unit: Some(Unit::Celsius),
            gw2: true,
            plex: true,
            documents: true,
            chat: false,
        };
        assert_eq!(s.setup.status().choices, want);
        assert_eq!(s.restarted(), 7);
        s.setup.choose(Choice::Place(None)).unwrap();
        s.setup.choose(Choice::Unit(Unit::Fahrenheit)).unwrap();
        s.setup.choose(Choice::Gw2(false)).unwrap();
        s.setup.choose(Choice::Plex(false)).unwrap();
        s.setup.choose(Choice::Documents(false)).unwrap();
        s.setup.choose(Choice::TimeZone(None)).unwrap();
        assert_eq!(s.setup.status().choices, Choices { unit: Some(Unit::Fahrenheit), ..first });
        assert_eq!((s.env(LATITUDE), s.env(LONGITUDE)), (Some(String::new()), Some(String::new())), "both, or he won't start");
    }

    /// The web chat is on with a password for it: one Fritz makes, or the
    /// owner's own, kept. What the pages hear is only that it has one.
    #[test]
    fn the_web_chat_is_on_with_a_password_of_its_own() {
        let s = Set::new("chat", Told::default());
        assert_eq!((s.setup.status().choices.chat, s.setup.chat_password()), (false, None));
        s.setup.choose(Choice::Chat(true)).unwrap();
        let made = s.setup.chat_password().expect("made");
        assert!(made.len() == 64 && made.bytes().all(|b| b.is_ascii_hexdigit()), "{} long", made.len());
        assert_eq!(s.env(CHAT).as_ref(), Some(&made), "where he reads it");
        assert!(s.setup.status().choices.chat);
        assert!(!serde_json::to_string(&s.setup.status()).unwrap().contains(&made), "no page is told it");
        // On already, whoever is signed in stays so.
        s.setup.choose(Choice::Chat(true)).unwrap();
        assert_eq!(s.setup.chat_password().as_ref(), Some(&made));
        s.setup.choose(Choice::Chat(false)).unwrap();
        assert_eq!((s.env(CHAT).as_deref(), s.setup.chat_password()), (Some(""), None));
        assert!(!s.setup.status().choices.chat);
        s.setup.choose(Choice::Chat(true)).unwrap();
        assert_ne!(s.setup.chat_password().unwrap(), made, "a new one each time it is turned on");
        assert_eq!(s.restarted(), 4);
        // The owner's own.
        let own = "CHAT_PASSWORD=\"open # sesame\"\n";
        std::fs::write(s.setup.home.join(env_file::FILE), own).unwrap();
        s.setup.choose(Choice::Chat(true)).unwrap();
        assert_eq!((s.setup.env().as_str(), s.setup.chat_password().as_deref()), (own, Some("open # sesame")));
    }

    #[test]
    fn what_he_couldnt_start_with_is_refused() {
        let s = Set::new("nochoice", Told::default());
        let at = |latitude, longitude| Choice::Place(Some(Place { latitude, longitude, ..paris() }));
        for bad in [
            Choice::TimeZone(Some("Europe/Paris\nROOT_USER=x".into())),
            Choice::TimeZone(Some("Europe/Paris#".into())),
            Choice::TimeZone(Some("Europe/Paris Paris".into())),
            Choice::TimeZone(Some("a".repeat(65))),
            at(90.1, 0.0),
            at(0.0, -180.1),
            at(f64::NAN, 0.0),
        ] {
            assert!(s.setup.choose(bad.clone()).is_err(), "{bad:?}");
        }
        assert_eq!((s.setup.env().as_str(), s.restarted()), ("", 0));
        // A name is never the reason: what the file can't hold is left out.
        let odd = Place { name: "'s-Gravenhage #1 \\ ${HOME}\u{7}".into(), ..paris() };
        s.setup.choose(Choice::Place(Some(odd))).unwrap();
        assert_eq!(s.setup.status().choices.place.unwrap().name, "'s-Gravenhage 1  {HOME}");
        s.setup.choose(Choice::Place(Some(Place { name: " # ".into(), ..paris() }))).unwrap();
        assert_eq!(s.setup.status().choices.place.unwrap().name, "");
    }

    /// The file is the owner's to change too.
    #[test]
    fn his_settings_are_read_as_he_reads_them() {
        let place = |env: &str| Place::of(env).map(|p| (p.name, p.latitude, p.longitude));
        let kept = "WEATHER_PLACE=48.85,2.35 Paris\n";
        assert_eq!(place(&format!("{kept}WEATHER_LATITUDE=48.85\nWEATHER_LONGITUDE=2.35")), Some(("Paris".into(), 48.85, 2.35)));
        let moved = format!("{kept}WEATHER_LATITUDE=51.5\nWEATHER_LONGITUDE=2.35");
        assert_eq!(place(&moved), Some((String::new(), 51.5, 2.35)), "not called that any more");
        assert_eq!(place(""), Some((String::new(), 35.85, -86.39)), "where he has it by himself");
        for none in ["WEATHER_LATITUDE=\nWEATHER_LONGITUDE=", "WEATHER_LATITUDE=", "WEATHER_LATITUDE=here", "WEATHER_LATITUDE=91", "WEATHER_LATITUDE=nan"] {
            assert_eq!(place(none), None, "{none}");
        }
        // As Windows says it: metric, US, and nothing at all.
        assert_eq!([u16::from(b'0'), u16::from(b'1'), 0].map(Unit::measured), [Unit::Celsius, Unit::Fahrenheit, Unit::Fahrenheit]);
        let unit = |env: &str| Unit::of(env);
        assert_eq!((unit(""), unit("WEATHER_UNIT=Celsius"), unit("WEATHER_UNIT=kelvin")), (Some(Unit::Fahrenheit), Some(Unit::Celsius), None));
        for (on, said) in [(true, "=Yes"), (true, "=1"), (false, "=on"), (false, "=")] {
            assert_eq!(Choices::of(&format!("{GW2}{said}")).gw2, on, "{said}");
            assert_eq!(Choices::of(&format!("{PLEX}{said}")).plex, on, "{said}");
            assert_eq!(Choices::of(&format!("{DOCUMENTS}{said}")).documents, on, "{said}");
        }
        assert!(!Choices::of("").gw2 && !Choices::of("").plex && !Choices::of("").documents);
        assert_eq!(Choices::of("SCHEDULE_TIMEZONE=").time_zone, None);
    }

    #[test]
    fn a_town_is_found_by_its_name() {
        let s = Set::new("place", Told::default());
        s.answer(Ok(json!({ "event": "done", "places": [paris()] })));
        assert_eq!(s.setup.find_place("paris").unwrap(), [paris()]);
        assert_eq!(lock(&s.steps.asked)[0], ("place".to_owned(), json!({ "name": "paris" }), true));
        s.answer(Ok(json!({ "event": "done" })));
        assert_eq!(s.setup.find_place("paris").unwrap_err().why, "broken");
    }

    #[test]
    fn his_documents_are_where_he_looks_for_them() {
        let home = folder("documents");
        assert_eq!(documents(&home), home.join("input"));
        for (set, want) in [("", home.join("input")), ("./my/papers", home.join("my").join("papers")), ("D:/papers", PathBuf::from("D:\\papers"))] {
            std::fs::write(home.join(env_file::FILE), format!("DOC_FOLDER={set}\n")).unwrap();
            assert_eq!(documents(&home).as_os_str(), want.as_os_str(), "{set}");
        }
    }

    // ── His bot ───────────────────────────────────────────────────────────

    #[test]
    fn a_token_is_checked_then_kept_and_the_desk_is_its_owners() {
        let s = Set::new("discord", Told::default());
        assert_eq!(s.setup.check(None).unwrap_err().why, "no_token");
        assert!(s.setup.keep(None).is_err(), "nothing was checked");
        s.answer(Ok(bot()));
        let seen = s.setup.check(Some(format!(" {TOKEN}\n"))).unwrap();
        assert_eq!(seen.bot, "Fritz");
        assert_eq!(s.setup.status().token, Kept::No);
        assert_eq!(lock(&s.steps.asked)[0], ("discord".to_owned(), json!({ "token": format!(" {TOKEN}\n") }), true));
        assert_eq!(s.setup.status().bot, None, "his only once it is kept");
        assert_eq!(s.restarted(), 0);
        s.setup.keep(None).unwrap();
        assert_eq!(s.restarted(), 1);
        assert_eq!(s.env(ROOT_USER).as_deref(), Some("discord-223456789012345678"));
        assert_eq!(s.env(LINKS).as_deref(), Some("desktop-nick-pc=discord-223456789012345678"));
        assert!(secrets::discord(&s.setup.home) == Discord::Token(TOKEN.into()));
        let status = s.setup.status();
        assert_eq!((status.token, status.owner.as_deref(), status.bot), (Kept::Yes, Some(ME), Some(seen)));
        assert!(!s.setup.home.join("move-from.txt").exists(), "he knew nothing yet");
        assert!(!s.setup.env().contains(TOKEN), "not in the file that is the owner's to read");
        s.setup.forget().unwrap();
        assert_eq!((s.setup.status().token, s.setup.status().bot, s.restarted()), (Kept::No, None, 2));
        assert_eq!(s.setup.status().owner.as_deref(), Some(ME), "whose the desk is stays");
        assert!(s.setup.keep(None).is_err(), "nor is it there to be kept again");
    }

    #[test]
    fn one_discord_doesnt_know_is_never_kept() {
        let s = Set::new("refused", Told::default());
        s.answer(Ok(bot()));
        s.setup.check(Some(TOKEN.into())).unwrap();
        let refused = Failed::new("refused", "Discord refused the token.");
        s.answer(Err(refused.clone()));
        assert_eq!(s.setup.check(Some("another".into())), Err(refused));
        assert!(s.setup.keep(None).is_err(), "nor is the one before it");
        s.answer(Ok(json!({ "event": "done", "bot": "Fritz" })));
        assert_eq!(s.setup.check(Some(TOKEN.into())).unwrap_err().why, "broken", "half an answer is none");
        // The one he has is asked about when none is given, whichever was
        // tried since.
        secrets::keep_discord(&s.setup.home, "kept").unwrap();
        s.answer(Ok(bot())).answer(Ok(bot()));
        s.setup.check(Some(TOKEN.into())).unwrap();
        assert_eq!(s.setup.status().bot, None, "that one isn't his");
        assert!(s.setup.page("discordInvite").is_err(), "nor is he invited as it");
        let his = s.setup.check(None).unwrap();
        assert_eq!(lock(&s.steps.asked).last().unwrap().1, json!({ "token": "kept" }));
        assert_eq!(s.setup.status().bot, Some(his));
        assert!(s.setup.page("discordInvite").unwrap().contains(APP));
    }

    /// A page left while Discord was asked, and opened again: what it shows
    /// by then is the one asked about last, and so is what is kept.
    #[test]
    fn a_late_answer_about_another_is_never_the_one_kept() {
        for late in [Ok(bot()), Err(Failed::new("no_discord", "Discord can't be reached."))] {
            let (go, going) = mpsc::channel();
            let s = Set::new("late", Told { going: Mutex::new(Some(going)), ..Told::default() });
            let mut theirs = bot();
            theirs["owner"]["id"] = json!("323456789012345678");
            s.answer(Ok(theirs)).answer(late.clone());
            std::thread::scope(|on| {
                let slow = on.spawn(|| s.setup.check(Some("slow".into())));
                s.until_asked();
                s.setup.check(Some(TOKEN.into())).unwrap();
                go.send(()).unwrap();
                assert_eq!(slow.join().unwrap().is_ok(), late.is_ok());
            });
            s.setup.keep(None).unwrap();
            assert!(secrets::discord(&s.setup.home) == Discord::Token(TOKEN.into()));
            assert_eq!(s.setup.status().owner.as_deref(), Some("323456789012345678"));
        }
    }

    /// Nor does one asked about as it is forgotten come back.
    #[test]
    fn one_forgotten_while_discord_is_asked_stays_forgotten() {
        let (go, going) = mpsc::channel();
        let s = Set::new("forgotten", Told { going: Mutex::new(Some(going)), ..Told::default() });
        secrets::keep_discord(&s.setup.home, "kept").unwrap();
        s.answer(Ok(bot()));
        std::thread::scope(|on| {
            let slow = on.spawn(|| s.setup.check(None));
            s.until_asked();
            s.setup.forget().unwrap();
            go.send(()).unwrap();
            slow.join().unwrap().unwrap();
        });
        assert!(s.setup.keep(None).is_err());
    }

    #[test]
    fn its_owner_may_be_somebody_else() {
        let s = Set::new("owner", Told::default());
        let nobodys = json!({ "event": "done", "bot": "Fritz", "application_id": APP, "owner": null });
        s.answer(Ok(nobodys));
        s.setup.check(Some(TOKEN.into())).unwrap();
        for who in [None, Some(""), Some("nick"), Some("1234"), Some("22345678901234567a"), Some("discord-223456789012345678")] {
            assert!(s.setup.keep(who).is_err(), "{who:?}");
        }
        assert_eq!((s.env(ROOT_USER), s.restarted()), (None, 0), "nothing is written for a wrong one");
        s.setup.keep(Some(" 323456789012345678 ")).unwrap();
        assert_eq!(s.setup.status().owner.as_deref(), Some("323456789012345678"));
    }

    /// What he has kept for this desk goes with it, the first time it is
    /// linked to anybody, and only then.
    #[test]
    fn what_he_knows_at_this_desk_is_to_be_moved_once() {
        let s = Set::new("move", Told::default());
        let marker = s.setup.home.join("move-from.txt");
        std::fs::write(s.setup.home.join(brain_host::DATABASE), "x").unwrap();
        s.answer(Ok(bot()));
        s.setup.check(Some(TOKEN.into())).unwrap();
        s.setup.keep(None).unwrap();
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), "desktop-nick-pc 0\n");
        std::fs::remove_file(&marker).unwrap();
        s.setup.keep(Some("323456789012345678")).unwrap();
        assert!(!marker.exists(), "that was the first one's, and stays theirs");
        assert_eq!(s.env(LINKS).as_deref(), Some("desktop-nick-pc=discord-323456789012345678"));
    }

    /// Keeping it half way leaves nothing behind: the move is asked for
    /// before the link that calls for it.
    #[test]
    fn the_move_is_asked_for_before_the_link_is_there() {
        let s = Set::new("halfway", Told::default());
        let marker = s.setup.home.join("move-from.txt");
        std::fs::write(s.setup.home.join(brain_host::DATABASE), "x").unwrap();
        std::fs::create_dir(&marker).unwrap();
        s.answer(Ok(bot()));
        s.setup.check(Some(TOKEN.into())).unwrap();
        assert!(s.setup.keep(None).is_err());
        assert_eq!((s.env(LINKS), s.setup.status().token, s.restarted()), (None, Kept::No, 0));
        std::fs::remove_dir(&marker).unwrap();
        s.setup.keep(None).unwrap();
        assert!(marker.exists());
    }

    /// Whose Discord account is another identity's alias is that one, at
    /// this desk too: he follows a link once.
    #[test]
    fn an_owner_he_knows_as_somebody_else_stays_so() {
        for (n, (links, who, after)) in [
            ("discord-223456789012345678=web-nick", "web-nick", "discord-223456789012345678=web-nick,desktop-nick-pc=web-nick"),
            // Linked the other way round before: the account is the one now.
            (
                "discord-223456789012345678=desktop-nick-pc,web-al=desktop-nick-pc",
                "discord-223456789012345678",
                "web-al=discord-223456789012345678,desktop-nick-pc=discord-223456789012345678",
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let s = Set::new(&format!("alias{n}"), Told::default());
            std::fs::write(s.setup.home.join(env_file::FILE), format!("IDENTITY_LINKS={links}\r\n")).unwrap();
            s.answer(Ok(bot()));
            s.setup.check(Some(TOKEN.into())).unwrap();
            s.setup.keep(None).unwrap();
            assert_eq!((s.env(ROOT_USER).as_deref(), s.env(LINKS).as_deref()), (Some(who), Some(after)));
        }
    }

    /// Links that can't be read here are the owner's to put on one line:
    /// never taken for none.
    #[test]
    fn links_that_cant_be_read_arent_written_over() {
        let s = Set::new("quoted", Told::default());
        let his = "IDENTITY_LINKS=\"web-al=discord-2,\r\nweb-bo=discord-3\"\r\n";
        std::fs::write(s.setup.home.join(env_file::FILE), his).unwrap();
        s.answer(Ok(bot()));
        s.setup.check(Some(TOKEN.into())).unwrap();
        assert!(s.setup.keep(None).unwrap_err().contains("one line"));
        assert_eq!((s.setup.env().as_str(), s.setup.status().token), (his, Kept::No));
    }

    #[test]
    fn the_other_links_stay() {
        let (desk, who) = ("desktop-nick-pc", "discord-1");
        for (links, want) in [
            ("", "desktop-nick-pc=discord-1"),
            ("web-al=discord-2, desktop-b = discord-2,", "web-al=discord-2,desktop-b=discord-2,desktop-nick-pc=discord-1"),
            ("desktop-nick-pc=discord-9,web-al=discord-2", "web-al=discord-2,desktop-nick-pc=discord-1"),
            ("web-nick=desktop-nick-pc", "web-nick=discord-1,desktop-nick-pc=discord-1"),
        ] {
            assert_eq!(linked(links, desk, who), want, "{links}");
        }
        assert_eq!(link_of("a=b, desktop-nick-pc = c,desktop-nick-pc=d", desk), Some("d"), "the last, as the brain has it");
        assert_eq!(link_of("desktop-nick-pc-2=c,x=desktop-nick-pc", desk), None);
        // Whoever his owner is, by who they are linked to; but a desk that is
        // somebody's already stays theirs.
        let home = folder("links");
        for (links, want) in [
            ("", "desktop-nick-pc=owner"),
            ("owner=me,a=b", "owner=me,a=b,desktop-nick-pc=me"),
            ("desktop-nick-pc=friend", "desktop-nick-pc=friend"),
        ] {
            std::fs::write(home.join(env_file::FILE), format!("ROOT_USER=owner\nIDENTITY_LINKS={links}\n")).unwrap();
            link_to_owner(&home, desk).unwrap();
            let env = std::fs::read_to_string(home.join(env_file::FILE)).unwrap();
            assert_eq!(env_file::get(&env, LINKS).unwrap_or_default(), want);
        }
    }

    // ── A step's process ──────────────────────────────────────────────────

    const ROLE: &str = "FRITZ_TEST_STEP_ROLE";

    /// Not a test: what this test program does when it is run as a step.
    #[test]
    fn a_steps_part() {
        let Ok(role) = std::env::var(ROLE) else { return };
        // The test program's own words end without a new line.
        println!();
        match role.as_str() {
            "good" => {
                let mut asked = String::new();
                io::Read::read_to_string(&mut io::stdin(), &mut asked).unwrap();
                println!("{{\"event\": \"progress\", \"n\": 1}}");
                println!("{{\"event\": \"progress\", \"n\": 2, \"long\": \"{}\"}}", "x".repeat(LINE_MAX_BYTES));
                eprintln!("a warning of Python's");
                print!("{}", json!({ "event": "done", "asked": asked }));
            }
            "bad" => println!("{{\"event\": \"failed\", \"why\": \"refused\", \"say\": \"No.\"}}"),
            "slow" => {
                println!("{{\"event\": \"progress\", \"n\": 1}}");
                thread::sleep(Duration::from_secs(60));
            }
            _ => {}
        }
        std::process::exit(0);
    }

    fn step(role: &str) -> Command {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["setup::tests::a_steps_part", "--exact", "--nocapture"]).env(ROLE, role);
        c
    }

    #[test]
    fn a_step_is_asked_and_heard() {
        let mut on_the_way = Vec::new();
        let done = heard(step("good"), &json!({ "token": TOKEN }), Some(ASKING), &|_| {}, &mut |p| on_the_way.push(p["n"].clone()));
        assert_eq!(done.unwrap()["asked"], json!(format!("{{\"token\":\"{TOKEN}\"}}")), "all of it, and its end");
        assert_eq!(on_the_way, [json!(1)]);
        let none = &json!({});
        assert_eq!(heard(step("bad"), none, None, &|_| {}, &mut |_| {}), Err(Failed::new("refused", "No.")));
        assert_eq!(heard(step("mute"), none, None, &|_| {}, &mut |_| {}).unwrap_err().why, ENDED);
        let none_such = heard(Command::new(r"C:\no\such\python.exe"), none, None, &|_| {}, &mut |_| {});
        assert_eq!(none_such.unwrap_err().why, "broken");
    }

    #[test]
    fn a_step_is_ended_when_its_time_is_up_or_when_asked() {
        let none = &json!({});
        let began = std::time::Instant::now();
        let late = heard(step("slow"), none, Some(Duration::from_millis(300)), &|_| {}, &mut |_| {});
        assert_eq!(late.unwrap_err().why, ENDED);
        let job = Mutex::new(None);
        let asked = heard(step("slow"), none, None, &|j| *lock(&job) = Some(j), &mut |_| lock(&job).as_ref().unwrap().end());
        assert_eq!(asked.unwrap_err().why, ENDED);
        assert!(began.elapsed() < Duration::from_secs(30), "neither was waited for");
    }

    /// The models' own process, stopped by the owner.
    #[test]
    fn getting_his_models_can_be_stopped() {
        struct Slow;
        impl Steps for Slow {
            fn take(
                &self,
                _: &str,
                asked: &Value,
                most: Option<Duration>,
                began: &dyn Fn(Arc<Job>),
                progress: &mut dyn FnMut(&Value),
            ) -> Result<Value, Failed> {
                heard(step("slow"), asked, most, began, progress)
            }
        }
        let setup = Setup::new(folder("stop"), || "nick-pc".to_owned(), Arc::new(Slow), Arc::new(|| panic!("not started anew")), Arc::new(|| panic!("nor after")));
        setup.stop_models();
        let began = std::time::Instant::now();
        for at_once in [false, true] {
            let (tell, told) = mpsc::channel();
            setup.get_models(Mind::Small, false, move |m| tell.send(m.clone()).unwrap()).unwrap();
            if !at_once {
                assert!(told.recv().unwrap().running);
            }
            setup.stop_models();
            let end = told.iter().find(|m| !m.running).unwrap();
            assert_eq!((end.finished, end.failed), (false, None), "stopped, it didn't fail");
        }
        assert!(began.elapsed() < Duration::from_secs(30), "neither was waited for");
    }

    // ── Pages, and a brain already here ───────────────────────────────────

    #[test]
    fn only_the_setups_own_pages_are_opened() {
        for which in ["ollama", "discordApplications", "discordInvite"] {
            let url = page(which, Some(APP)).unwrap();
            assert!(url.starts_with("https://ollama.com/") || url.starts_with("https://discord.com/"), "{url}");
        }
        let invite = page("discordInvite", Some(APP)).unwrap();
        assert!(invite.ends_with(&format!("?client_id={APP}&scope=bot+applications.commands&integration_type=0&permissions=651185764813824")), "{invite}");
        assert!(page("discordInvite", None).is_err());
        assert!(page("discordInvite", Some("1&scope=admin")).is_err());
        assert!(page("https://example.com", Some(APP)).is_err());
    }

    /// About's page of new versions is there for a desk with no brain beside
    /// it too, as a test's has none.
    #[test]
    fn a_page_needs_no_brain_beside_him() {
        assert!(get().is_err(), "a test has no pack");
        assert_eq!(address("releases").unwrap(), "https://github.com/NickSanft/MisterFritz/releases");
        assert_eq!(address("gw2Keys").unwrap(), page("gw2Keys", None).unwrap());
        assert!(address("discordInvite").is_err());
        assert_eq!(address("googlePersonal").unwrap(), page("googlePersonal", None).unwrap());
        assert_eq!(address("plexDownload").unwrap(), "https://www.plex.tv/media-server-downloads/");
        // On this PC and nowhere else: where the server's owner claims it.
        assert_eq!(address("plexHere").unwrap(), "http://127.0.0.1:32400/web");
    }

    /// Settings › Google's pages: the README's two, and Google Cloud's for
    /// a client and the three APIs, as Google's own guides link them.
    #[test]
    fn googles_pages_are_the_readmes_and_google_clouds() {
        for (which, url) in [
            ("googleGuards", "https://github.com/NickSanft/MisterFritz#google-read-only-yours-alone"),
            ("googleOwnBrain", "https://github.com/NickSanft/MisterFritz#signing-in-to-google"),
            ("googlePersonal", "https://console.cloud.google.com/auth/overview/personal"),
            ("googleStart", "https://console.cloud.google.com/auth/overview"),
            ("googleAudience", "https://console.cloud.google.com/auth/audience"),
            ("googleClients", "https://console.cloud.google.com/auth/clients"),
            ("gmailApi", "https://console.cloud.google.com/apis/enableflow;apiid=gmail.googleapis.com"),
            ("calendarApi", "https://console.cloud.google.com/apis/enableflow;apiid=calendar-json.googleapis.com"),
            ("driveApi", "https://console.cloud.google.com/apis/enableflow;apiid=drive.googleapis.com"),
        ] {
            assert_eq!(page(which, None).as_deref(), Ok(url), "{which}");
        }
    }

    #[test]
    fn a_brain_already_here_is_told_from_anything_else() {
        let answers = |with: &'static str| {
            let port = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            let at = port.local_addr().unwrap();
            thread::spawn(move || {
                let (mut from, _) = port.accept().unwrap();
                let mut asked = [0u8; 1024];
                let _ = io::Read::read(&mut from, &mut asked);
                let _ = io::Write::write_all(&mut from, with.as_bytes());
            });
            is_one(at)
        };
        assert!(answers("HTTP/1.1 401 Unauthorized\r\nwww-authenticate: Basic realm=\"MisterFritz admin\"\r\n\r\n").unwrap());
        assert!(!answers("HTTP/1.1 200 OK\r\n\r\nhello").unwrap());
        let nobody = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap().local_addr().unwrap();
        assert!(!is_one(nobody).unwrap_or(false));
    }

    // ── The wire ──────────────────────────────────────────────────────────

    /// What the pages are sent is the fixture's. A test build has no brain
    /// to set up.
    #[test]
    fn what_the_pages_hear_is_the_wire_contract() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["setupSamples"];
        fn of(v: &impl Serialize) -> Value {
            serde_json::to_value(v).unwrap()
        }
        let fritz: Bot = read(bot()).unwrap();
        assert!(!fritz.public, "a brain from before it was asked");
        let mut anyones = bot();
        anyones["public"] = json!(true);
        assert!(read::<Bot>(anyones).unwrap().public);
        let fresh = Status {
            card: None,
            advised: Mind::Small,
            mind: None,
            own: None,
            eyes: None,
            models: Models::default(),
            token: Kept::No,
            bot: None,
            owner: None,
            choices: Choices { time_zone: None, place: None, unit: Some(Unit::Fahrenheit), gw2: false, plex: false, documents: false, chat: false },
        };
        assert_eq!(of(&fresh), samples["fresh"]);
        let done = Status {
            card: Some(Card { name: "A card".into(), memory: 16 * GIB }),
            advised: Mind::Large,
            mind: Some(Mind::Large),
            own: None,
            eyes: Some(EYES.into()),
            models: Models { names: vec![MEMORY.into(), LARGE.into()], finished: true, ..Models::default() },
            token: Kept::Yes,
            bot: Some(fritz.clone()),
            owner: Some(ME.into()),
            choices: Choices {
                time_zone: Some("Europe/Paris".into()),
                place: Some(Place { latitude: 48.85, ..paris() }),
                unit: Some(Unit::Celsius),
                gw2: true,
                plex: true,
                documents: true,
                chat: true,
            },
        };
        assert_eq!(of(&done), samples["done"]);
        let running = Models {
            running: true,
            names: vec![MEMORY.into(), LARGE.into()],
            model: Some(LARGE.into()),
            doing: Some("downloading".into()),
            done: Some(1_000_000_000),
            total: Some(13_793_000_000),
            ..Models::default()
        };
        assert_eq!(of(&running), samples["downloading"]);
        assert_eq!(running.fetching(), Some((1_000_000_000, 13_793_000_000)));
        assert_eq!(Models { running: false, ..running.clone() }.fetching(), None, "ended");
        assert_eq!(Models { doing: Some("checking".into()), ..running.clone() }.fetching(), None);
        let failed = Models {
            names: running.names.clone(),
            failed: Some(Failed::new("no_ollama", "Ollama isn't answering at http://127.0.0.1:11434.")),
            ..Models::default()
        };
        assert_eq!(of(&failed), samples["failed"]);
        let ollama = Ollama {
            version: "0.30.0".into(),
            models: vec![Model { name: LARGE.into(), ready: false, download: 13_793_000_000 }],
            here: true,
            memory: Some(Memory { on: false, his: false, theirs: vec![] }),
        };
        assert_eq!(of(&ollama), samples["ollama"]);
        assert_eq!(of(&fritz), samples["bot"]);
        assert_eq!(of(&vec![Place { latitude: 48.85, ..paris() }]), samples["places"]);
        let chosen: Vec<Choice> = serde_json::from_value(fixture["setupChoices"].clone()).unwrap();
        let want = [
            Choice::TimeZone(Some("Europe/Paris".into())),
            Choice::TimeZone(None),
            Choice::Place(Some(Place { latitude: 48.85, ..paris() })),
            Choice::Place(None),
            Choice::Unit(Unit::Celsius),
            Choice::Gw2(true),
            Choice::Plex(true),
            Choice::Documents(true),
            Choice::Chat(true),
        ];
        assert_eq!(chosen, want);
        assert_eq!(of(&[Unit::Fahrenheit, Unit::Celsius]), fixture["setupUnits"]);
        assert_eq!(json!([Mind::Gemma, Mind::Large, Mind::Both, Mind::Small]), fixture["setupMinds"]);
        for mind in [Mind::Gemma, Mind::Large, Mind::Both, Mind::Small] {
            let mut its = fixture["setupNeeds"][of(&mind).as_str().unwrap()].as_array().unwrap().clone();
            assert_eq!(json!(mind.needs(false)), json!(its));
            if !fixture["setupSees"].as_array().unwrap().contains(&of(&mind)) {
                its.push(fixture["setupEyes"].clone());
            }
            assert_eq!(json!(mind.needs(true)), json!(its));
        }
        assert_eq!(json!([Kept::No, Kept::Yes, Kept::Unreadable]), fixture["setupTokens"]);
        for which in fixture["setupPages"].as_array().unwrap() {
            assert!(page(which.as_str().unwrap(), Some(APP)).is_ok(), "{which}");
        }
        assert_eq!(get().err().as_deref(), Some(brain_host::NO_PACK));
    }

    /// The real pack's own step, on this PC: what Ollama says of itself.
    /// Asks only Ollama on this PC, and changes nothing there.
    /// `FRITZ_BRAIN_PACK=… -- --ignored --nocapture the_real_steps`
    #[test]
    #[ignore = "needs a real brain pack"]
    fn the_real_steps() {
        let pack = PathBuf::from(std::env::var_os(brain_host::PACK_ENV).expect("a pack"));
        let real = |step: &str, asked: Value| {
            let mut c = Command::new(pack.join(r"python\python.exe"));
            c.args(["-X", "utf8"]).arg(pack.join(r"app\setup_steps.py")).arg(step);
            c.env_clear().envs(brain_host::passed_on(std::env::vars_os()));
            heard(c, &asked, Some(ASKING), &|_| {}, &mut |_| {})
        };
        println!("{:?}", card());
        println!("{:?}", real("ollama", json!({ "host": null })).and_then(read::<Ollama>));
        assert_eq!(real("ollama", json!({ "host": "http://127.0.0.1:9" })).unwrap_err().why, "no_ollama");
        // Refused before Discord is asked.
        assert_eq!(real("discord", json!({ "token": "two words" })).unwrap_err().why, "not_a_token");
        assert_eq!(real("models", json!({ "models": ["no such"] })).unwrap_err().why, "bad_input");
        // And this before Open-Meteo is.
        assert_eq!(real("place", json!({ "name": "a" })).unwrap_err().why, "bad_input");
    }
}
