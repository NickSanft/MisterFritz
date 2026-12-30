//! Fritz's settings: `%APPDATA%\com.divora.fritz\settings.json`, the schema
//! of plan 14's build § 4.2, loaded once before the app is built (so a
//! window's first `get_settings` sees them) and saved on every change.
//!
//! The store is plumbing from LorraineAtelier (the owner's own app), and of
//! its fields only `WidgetPos`, with her setting and clearing of a widget's
//! place (`place_widget`, `unplace_widget`): a `OnceLock<Mutex<…>>`, the path from
//! `%APPDATA%` rather than an `AppHandle`, serde defaults so an old file
//! still loads, and a file that doesn't parse set aside rather than lost.
//! Fixed on the way:
//! - a file that exists but can't be *read* (a sharing violation from a sync
//!   client, bad permissions) is never saved over: this run keeps its changes
//!   in memory only, and says so;
//! - each corrupt file keeps its own name, so a second never replaces the
//!   first;
//! - a save is durable (`sync_all` before the rename) and atomic, with no
//!   direct-write fallback that would undo both, and one that fails is tried
//!   again by the next change or the saver's next look;
//! - changes are serialised with their saves and applied to the store as it
//!   is under the lock, so no change undoes another;
//! - a value Fritz can't use (a hand edit gone wrong) is put back to its
//!   default at load, alone, rather than blocking every later change.
//!
//! The companion token is not here (plan 14 build § 4.2): it has a file of
//! its own, `companion.token` (companion.rs), since every window hears the
//! settings on every change and settings.json is read when debugging.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The app's data folder under `%APPDATA%`: tauri.conf.json's `identifier`,
/// which is also what Tauri's `app_data_dir` resolves to (a test holds them
/// together).
pub const APP_DIR: &str = "com.divora.fritz";
pub const FILE: &str = "settings.json";
/// Spike 0's stand-in, imported once into `avatar` when there is no
/// settings file yet.
pub const SPIKE_STATE: &str = "avatar-state.json";

/// 2 (PR 8): push-to-talk's default moved from Ctrl+Alt+Space to Ctrl+Alt+V
/// (`migrate`).
pub const VERSION: u32 = 2;

/// Push-to-talk's first default: another app on the owner's PC holds it.
const OLD_PTT: &str = "Ctrl+Alt+Space";

/// Bring a file an older Fritz wrote up to `VERSION`, one line for the log
/// per change. Every save writes every field, so a version 1 file holds
/// push-to-talk's first default whether or not anyone chose it (nothing but
/// a hand edit could set it): it moves to the new one, once. A version 2
/// file keeps whatever it says, Ctrl+Alt+Space included.
pub fn migrate(s: &mut Settings) -> Vec<String> {
    let mut changed = Vec::new();
    if s.version < 2 {
        let old = crate::hotkeys::parse(OLD_PTT).ok();
        if old.is_some() && crate::hotkeys::parse(&s.hotkeys.ptt).ok() == old {
            changed.push(format!("hotkeys.ptt {:?} is push-to-talk's old default", s.hotkeys.ptt));
            s.hotkeys.ptt = Hotkeys::default().ptt;
        }
        s.version = 2;
    }
    changed
}

/// Paths a window may not set: the shell owns where Fritz stands and whether
/// he is hidden (it saves them as they change), and whether push-to-talk is
/// muted (Microphone off, which lets go of its key, or takes it again: the
/// tray's, or `mute_microphone` for Settings), or he was asked to be quiet
/// (the tray's too, quiet.rs); the version is the file's, not a preference;
/// and starting with Windows is the Startup folder's shortcut, set with
/// `set_autostart` (autostart.rs).
/// `cards.spread` goes by the file it came from.
/// `diagnostics.render` is written by hand, for measuring him, and the
/// cinema's switch and its door's name have commands of their own.
const READ_ONLY: [&str; 13] = [
    "version",
    "cards.spread",
    "brain.hosted",
    "avatar.rect",
    "avatar.parked",
    "audio.muted",
    "quiet.asked",
    "quiet.until",
    "autostart",
    "updates.told",
    "diagnostics.render",
    "cinema.on",
    "cinema.name",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    pub version: u32,
    /// PR 3: where the brain is, and who this desk is to it.
    pub brain: Brain,
    pub avatar: Avatar,
    /// PR 3.
    pub theme: Theme,
    pub hotkeys: Hotkeys,
    /// PR 8 and 10.
    pub audio: Audio,
    /// PR 12: the study scene behind the icons.
    #[serde(default = "Wallpaper::of_an_older_file")]
    pub wallpaper: Wallpaper,
    /// Plan 22 (R16): when he keeps quiet.
    pub quiet: Quiet,
    /// Phase 3: Lorraine's widget positions, by widget id.
    pub widget_layout: BTreeMap<String, WidgetPos>,
    /// Plan 28 (F9): which of the scene's cards are drawn.
    #[serde(default = "Cards::of_an_older_file")]
    pub cards: Cards,
    /// Phase 5 (PR 18): starting with Windows.
    pub autostart: Autostart,
    /// Plan 19: where the first run was left.
    pub first_run: FirstRun,
    /// Plan 19 (I8): newer versions of him.
    pub updates: Updates,
    /// Plan 20: the tour of him.
    pub tour: Tour,
    /// Plan 22 (R7): the ways to reach him he has told of.
    pub tips: Tips,
    /// Plan 29 (C18): the cinema, run beside his brain.
    pub cinema: Cinema,
    pub diagnostics: Diagnostics,
}

impl Settings {
    /// With no card where the owner put it, none is in the way of the rest.
    fn spread_out(&mut self) {
        self.cards.spread |= self.widget_layout.is_empty();
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            version: VERSION,
            brain: Brain::default(),
            avatar: Avatar::default(),
            theme: Theme::default(),
            hotkeys: Hotkeys::default(),
            audio: Audio::default(),
            wallpaper: Wallpaper::default(),
            quiet: Quiet::default(),
            widget_layout: BTreeMap::new(),
            cards: Cards::default(),
            autostart: Autostart::default(),
            first_run: FirstRun::default(),
            updates: Updates::default(),
            tour: Tour::default(),
            tips: Tips::default(),
            cinema: Cinema::default(),
            diagnostics: Diagnostics::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Brain {
    /// Run by Fritz himself (brain_host.rs), when he came with one: `url`
    /// and the saved token then wait for a brain the owner runs. Set with
    /// `set_brain_hosted`.
    pub hosted: bool,
    pub url: String,
    /// The protocol's `ClientId`: `^[a-z0-9][a-z0-9-]{0,31}$`.
    pub client_id: String,
    pub client_name: String,
}

impl Default for Brain {
    fn default() -> Self {
        let machine = std::env::var("COMPUTERNAME").unwrap_or_default();
        Self {
            hosted: false,
            url: "ws://127.0.0.1:8001/companion".to_owned(),
            client_id: client_id_from(&machine),
            client_name: if machine.trim().is_empty() {
                "this PC".to_owned()
            } else {
                machine.trim().to_owned()
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// The DPI of the monitor it was measured on, for a start on one of
    /// another scale; 0 for a spot from before it was kept.
    #[serde(default)]
    pub dpi: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Avatar {
    /// Where he last stood, in physical pixels; `None` until he has stood
    /// anywhere (he then starts bottom-right of the primary work area). The
    /// plan's `x, y, w, h`, with room to say "never placed".
    pub rect: Option<SavedRect>,
    /// The page's model scale. Not read yet: the model fills whatever size
    /// Arrange gives the window.
    pub scale: f32,
    /// The owner's Hide. A park by the cover watch is never saved.
    pub parked: bool,
    /// A VRM to use instead of `avatar\fritz.vrm` in the data folder.
    pub vrm_path: Option<String>,
    /// Whether his eyes follow the cursor (PR 2's second part).
    pub lookat_cursor: bool,
    /// Whether a press on his body is his (Settings › Fritz › Clicks on
    /// him): the mouse hook goes in only while it is on.
    pub clicks: bool,
    /// Whether his windows are kept out of screen shares and recordings
    /// (sharing.rs).
    pub hidden_from_capture: bool,
}

impl Default for Avatar {
    fn default() -> Self {
        Self {
            rect: None,
            scale: 1.0,
            parked: false,
            vrm_path: None,
            lookat_cursor: true,
            clicks: true,
            hidden_from_capture: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Theme {
    pub theme: String,
    pub mood: String,
    pub accent: String,
    pub motion: f32,
    pub grain: bool,
    pub motion_user: bool,
    /// How long a finished reply stays in his bubble (Settings › Appearance
    /// › *His words stay*, plan 22, R14): one of [`WORDS_STAY`].
    pub words_stay: String,
    /// How large his words are in every window, in percent (Settings ›
    /// Appearance › *Text size*, plan 22, R34): one of [`TEXT_SIZES`].
    pub text_size: String,
}

impl Default for Theme {
    /// Plan 14 build § 7, Q9.
    fn default() -> Self {
        Self {
            theme: "dark".to_owned(),
            mood: "ink".to_owned(),
            accent: "brand".to_owned(),
            motion: 0.6,
            grain: true,
            motion_user: false,
            words_stay: "briefly".to_owned(),
            text_size: "100".to_owned(),
        }
    }
}

/// What `theme.theme`, `theme.mood` and `theme.accent` may be: tokens.css's
/// blocks, the pages' (src/shared/settings.ts) and the tray's choices.
/// "system" is whichever Windows has its apps in: the pages work that out
/// themselves (src/divora/theme.ts), and the scene's backdrop asks
/// `windows_ext::apps_are_light`.
pub const THEMES: [&str; 3] = ["dark", "light", "system"];
pub const MOODS: [&str; 3] = ["ink", "dusk", "midnight"];
pub const ACCENTS: [&str; 3] = ["brand", "abyssal", "ember"];
/// What `theme.wordsStay` may be: the bubble's holds (src/shared/motion.ts
/// `holdMs`), as long as a reply needs, three times that, or until cleared.
pub const WORDS_STAY: [&str; 3] = ["briefly", "longer", "untilCleared"];
/// What `theme.textSize` may be: percentages (text_size.rs).
pub const TEXT_SIZES: [&str; 3] = ["100", "115", "130"];

/// The motion level `theme.motion` stands for, snapped as the pages snap it
/// (src/divora/theme.ts's `motionLevel`, after DivoraVoice): none is
/// functional, under 0.8 ambient, the rest rich. The tray ticks the level
/// the setting stands for, as Settings › Appearance's Motion row does; while
/// Windows asks for less motion and `motionUser` is off, the windows show
/// functional whatever it is.
pub fn motion_level(m: f32) -> &'static str {
    if m.is_nan() || m <= 0.0 {
        "functional"
    } else if m < 0.8 {
        "ambient"
    } else {
        "rich"
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Hotkeys {
    /// PR 4.
    pub prompt: String,
    /// PR 8.
    pub ptt: String,
    pub arrange: String,
    pub park: String,
}

impl Default for Hotkeys {
    /// Plan 14 build § 7, Q6.
    fn default() -> Self {
        Self {
            prompt: "Ctrl+Alt+F".to_owned(),
            ptt: "Ctrl+Alt+V".to_owned(),
            arrange: "Ctrl+Alt+A".to_owned(),
            park: "Ctrl+Alt+H".to_owned(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Audio {
    pub input_device: Option<String>,
    pub output_device: Option<String>,
    pub muted: bool,
    /// Plan 14 build § 7, Q2.
    pub tts_voice: String,
    /// What is typed to him is answered aloud too, as what is said to him is
    /// (plan 22, R32). Off by default (the owner's call, PR 9).
    pub read_typed: bool,
}

impl Default for Audio {
    fn default() -> Self {
        Self {
            input_device: None,
            output_device: None,
            muted: false,
            tts_voice: "bm_george".to_owned(),
            read_typed: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Wallpaper {
    /// Fritz's study scene drawn behind the desktop's icons, on every
    /// monitor (up to four), in place of the owner's own wallpaper. On by
    /// default (the owner's call); Settings › Appearance turns it off.
    pub on: bool,
    /// Which one: one of [`SCENES`]. A file that doesn't say is from a Fritz
    /// who knew one alone, now called "quiet": whoever had it keeps it, and is
    /// offered the study (plan 28, F3). So it is too once such a Fritz has
    /// saved a newer one's file, without what he didn't know of it.
    #[serde(default = "the_scene_there_was")]
    pub scene: String,
    /// Settings shows them the study, until they choose either (`with_value`).
    #[serde(default = "offered")]
    pub offer: bool,
    /// The rare moments of the study (plan 28, F6): one of [`MOMENTS`].
    pub moments: String,
    /// And, of all of them, the visitor on a moonless night.
    pub visitor: bool,
}

/// What `wallpaper.moments` may be (settings.ts `MOMENTS`): what passes by
/// the window on a few days of the year and the tree outside with the
/// seasons, the tree alone, or neither.
pub const MOMENTS: [&str; 3] = ["all", "still", "none"];

/// What is behind the icons, `wallpaper.scene` (settings.ts `SCENES`): his
/// study as a room, the circle round him on the mood's own light, or the
/// orrery he stands in the middle of.
pub const SCENES: [&str; 3] = ["study", "quiet", "orrery"];

impl Default for Wallpaper {
    fn default() -> Self {
        Self { on: true, scene: SCENES[0].to_owned(), offer: false, moments: MOMENTS[0].to_owned(), visitor: true }
    }
}

impl Wallpaper {
    fn of_an_older_file() -> Self {
        Self { scene: the_scene_there_was(), offer: offered(), ..Self::default() }
    }
}

fn the_scene_there_was() -> String {
    SCENES[1].to_owned()
}

fn offered() -> bool {
    true
}

/// When he keeps quiet (quiet.rs): his reminders wait, and he keeps still.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Quiet {
    /// The owner asked for it, from the tray or his menu.
    pub asked: bool,
    /// Until when, in Unix time and milliseconds (*Quiet for an hour*); null
    /// until the owner says. Nothing unless `asked`.
    pub until: Option<u64>,
    /// He keeps quiet too while Windows says the owner is busy (Settings ›
    /// Fritz › Quiet when you're busy). On by default.
    pub with_windows: bool,
}

impl Default for Quiet {
    fn default() -> Self {
        Self { asked: false, until: None, with_windows: true }
    }
}

/// Starting with Windows (autostart.rs). The Startup folder's shortcut is
/// the switch; this only remembers the owner's choice, to put the shortcut
/// back after an upgrade, whose uninstaller deletes it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Autostart {
    /// The owner chose to start him with Windows.
    pub wanted: bool,
    /// The version that last started (`""` before the first).
    pub last_version: String,
}

/// The first run, taken up again at the next start when Fritz was quit in
/// the middle of it, or from Settings when the owner put the rest off.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct FirstRun {
    /// The step it was at, by the page's name for it; null once it is done,
    /// or was skipped.
    pub at: Option<String>,
    /// The owner left it for later: Settings offers to go on with it, and it
    /// doesn't open by itself at the next start.
    pub later: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct WidgetPos {
    pub x: f64,
    pub y: f64,
    pub scale: f64,
    pub vertical: bool,
}

impl Default for WidgetPos {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            scale: 1.0,
            vertical: false,
        }
    }
}

/// Which of the study scene's cards are drawn, and how much is said on
/// those that hold the owner's own words, or have more to say (Settings ›
/// Layout; settings.ts `Cards`). The last three are off until the owner says
/// otherwise (plan 28, F14), and the rest on; and every one is shut.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Cards {
    pub clock: bool,
    pub weather: bool,
    pub desk: bool,
    pub agenda: bool,
    pub inbox: bool,
    pub bells: bool,
    pub omen: bool,
    pub tyria: bool,
    /// What was last asked of him, and his answer, on his desk; else his note
    /// alone.
    pub desk_words: bool,
    /// The events' names on the agenda; else their times alone.
    pub agenda_titles: bool,
    /// The newest subjects on the inbox; else how many are unread alone.
    pub inbox_subjects: bool,
    /// His reminders' words on the bells; else when they are alone.
    pub bell_words: bool,
    /// Those that are open, with all they have to say, over the others: the
    /// last opened last, and over the rest. A click on one turns it over
    /// (hook.rs).
    pub open: Vec<String>,
    /// Those with the room are drawn large, with their drawings; else every
    /// one small.
    pub drawings: bool,
    /// Whether the cards the owner hasn't placed sit where each has the room
    /// to be large. Not so in a file from before there were large ones, with
    /// places in it that were chosen round where the rest sat then: they stay
    /// there until he starts with none in it (`Settings::spread_out`).
    pub spread: bool,
}

impl Default for Cards {
    fn default() -> Self {
        Self {
            clock: true,
            weather: true,
            desk: true,
            agenda: true,
            inbox: true,
            bells: false,
            omen: false,
            tyria: false,
            desk_words: true,
            agenda_titles: true,
            inbox_subjects: true,
            bell_words: true,
            open: Vec::new(),
            drawings: true,
            spread: true,
        }
    }
}

impl Cards {
    fn of_an_older_file() -> Self {
        Self { spread: false, ..Self::default() }
    }

    /// Whether the scene is to draw widget `name`'s card.
    pub fn shows(&self, name: &str) -> bool {
        match name {
            "clock" => self.clock,
            "weather" => self.weather,
            "desk" => self.desk,
            "agenda" => self.agenda,
            "inbox" => self.inbox,
            "bells" => self.bells,
            "omen" => self.omen,
            "tyria" => self.tyria,
            _ => false,
        }
    }

    /// Those open once widget `name`'s card is turned over: shut if it was
    /// open, else over the others.
    pub fn turned(&self, name: &str) -> Vec<String> {
        let mut open: Vec<String> = self.open.iter().filter(|n| *n != name).cloned().collect();
        if open.len() == self.open.len() {
            open.push(name.to_owned());
        }
        open
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Updates {
    /// Ask GitHub once a day whether there is a newer version (updates.rs).
    /// Nothing is fetched by it.
    pub look: bool,
    /// One that has been fetched goes in as he is quit from the tray.
    pub on_quit: bool,
    /// The version of himself he last told the owner of (tips.rs).
    pub told: Option<String>,
}

impl Default for Updates {
    fn default() -> Self {
        Self { look: true, on_quit: true, told: None }
    }
}

/// Told once each, or known without (tips.rs).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Tips {
    /// What a double-click and a right-click on him do.
    pub click: bool,
    /// How to have him back once he is hidden.
    pub hide: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Tour {
    /// He says his lines aloud, where his voice is installed: the first
    /// run's tickbox, and the tour panel's sound toggle, which keeps what it
    /// is set to here. On until either says not.
    pub spoken: bool,
    /// The first run has offered the tour and had its answer, so a normal
    /// start never asks again (a replay asks all the same).
    pub offered: bool,
}

impl Default for Tour {
    fn default() -> Self {
        Self { spoken: true, offered: false }
    }
}

/// Off until the owner has it on: nobody has a cinema without knowing it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Cinema {
    /// The desk runs it. Set with `set_cinema_on`.
    pub on: bool,
    /// What its links are called by (C21): the owner's, or empty. Set with
    /// `set_door_name`.
    pub name: String,
    /// What the owner's line sends, in Mbps, and the most its films may take
    /// of the disk, in GB, where they have said so (C24).
    pub line: Option<u32>,
    pub disk: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Diagnostics {
    /// Spike 0's foreground logger (`diagnostics\foreground.log`). Off by
    /// default: it writes other apps' window titles to disk. Read at start.
    pub foreground_log: bool,
    /// How his page draws, for measuring him (plan 18, § Risks 4 and M7's
    /// live checks): written by hand, kept as written, and read by a dev
    /// build alone, as his window opens. His page reads all of it
    /// (`src/avatar/render.ts`); the shell, `cloak` alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub render: Option<Value>,
}

impl Diagnostics {
    /// `render`, if it is an object.
    pub fn render_block(&self) -> Option<&Value> {
        self.render.as_ref().filter(|r| r.is_object())
    }

    /// `render.cloak` is false: a dev build moves him to a card uncloaked,
    /// the fallback's way, to measure it.
    pub fn cloak_off(&self) -> bool {
        self.render_block().and_then(|r| r.get("cloak")) == Some(&Value::Bool(false))
    }
}

/// A `ClientId` from a machine name: lower case, anything else a dash, no
/// leading or doubled dashes, at most 32 characters; `"desk"` if nothing is
/// left.
pub fn client_id_from(machine: &str) -> String {
    let mut id = String::new();
    for c in machine.trim().chars().flat_map(char::to_lowercase) {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            id.push(c);
        } else if !id.is_empty() && !id.ends_with('-') {
            id.push('-');
        }
    }
    id.truncate(32);
    let id = id.trim_end_matches('-').to_owned();
    if id.is_empty() {
        "desk".to_owned()
    } else {
        id
    }
}

/// The longest brain URL kept, in characters.
pub const URL_MAX_CHARS: usize = 2048;
/// The protocol's longest client name (`ClientInfo.name`), in characters:
/// a longer one is a hello the brain refuses, every time.
pub const CLIENT_NAME_MAX_CHARS: usize = 64;

/// `s` without `prefix`, matched ignoring ASCII case.
fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix).then(|| &s[prefix.len()..])
}

/// What is wrong with `url` as the brain's address, if anything: it must be
/// a `ws://` or `wss://` URL with a host (and a port, if any, of digits),
/// with no space or control character, of at most 2048 characters. Anything
/// else the page's WebSocket refuses or can never reach.
pub fn brain_url_problem(url: &str) -> Option<&'static str> {
    if url.chars().count() > URL_MAX_CHARS {
        return Some("is longer than 2048 characters");
    }
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Some("has a space or a control character in it");
    }
    if url.contains('#') {
        return Some("has a #fragment, which a WebSocket address can't have");
    }
    let Some(rest) = strip_prefix_ci(url, "ws://").or_else(|| strip_prefix_ci(url, "wss://")) else {
        return Some("isn't a ws:// or wss:// address");
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let (host, port) = if host_port.starts_with('[') {
        match host_port.find(']') {
            Some(end) => (&host_port[..=end], &host_port[end + 1..]),
            None => return Some("has an IPv6 host with no closing bracket"),
        }
    } else {
        host_port.split_at(host_port.find(':').unwrap_or(host_port.len()))
    };
    if host.is_empty() || host == "[]" {
        return Some("has no host");
    }
    if let Some(digits) = port.strip_prefix(':') {
        if digits.is_empty() || digits.len() > 5 || !digits.bytes().all(|b| b.is_ascii_digit()) || digits.parse::<u32>().map_or(true, |n| n > 65_535) {
            return Some("has a port that isn't a number up to 65535");
        }
    } else if !port.is_empty() {
        return Some("has something after its host that isn't a port");
    }
    None
}

/// What is wrong with `name` as this desk's name to the brain, if anything.
pub fn client_name_problem(name: &str) -> Option<&'static str> {
    if name.trim().is_empty() {
        Some("is empty")
    } else if name.chars().count() > CLIENT_NAME_MAX_CHARS {
        Some("is longer than 64 characters")
    } else if name.chars().any(char::is_control) {
        Some("has a control character in it")
    } else {
        None
    }
}

/// A value for a message: at most 100 characters of it, quoted.
fn shown(value: &str) -> String {
    let cut: String = value.chars().take(100).collect();
    if cut.len() < value.len() {
        format!("{cut:?}…")
    } else {
        format!("{cut:?}")
    }
}

fn is_client_id(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && b.len() <= 32
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b
            .iter()
            .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
}

/// Put back to its default every value serde accepts but Fritz can't use,
/// one field at a time, and say what each was. Run on what is loaded, so a
/// hand edit gone wrong (`"Win+Shift+H"`: the hotkey library says `Super`)
/// costs that one setting, not every later change to any other.
pub fn repair(s: &mut Settings) -> Vec<String> {
    let d = Settings::default();
    let mut fixed = Vec::new();
    if !is_client_id(&s.brain.client_id) {
        fixed.push(format!(
            "brain.clientId {:?} isn't a client id: lower-case letters, digits and dashes, \
             starting with a letter or digit, at most 32",
            s.brain.client_id
        ));
        s.brain.client_id = d.brain.client_id.clone();
    }
    if let Some(why) = brain_url_problem(&s.brain.url) {
        fixed.push(format!("brain.url {} {why}", shown(&s.brain.url)));
        s.brain.url.clone_from(&d.brain.url);
    }
    if let Some(why) = client_name_problem(&s.brain.client_name) {
        fixed.push(format!("brain.clientName {} {why}", shown(&s.brain.client_name)));
        s.brain.client_name.clone_from(&d.brain.client_name);
    }
    for (field, value, ok, default) in [
        ("theme.theme", &mut s.theme.theme, &THEMES[..], &d.theme.theme),
        ("theme.mood", &mut s.theme.mood, &MOODS[..], &d.theme.mood),
        ("theme.accent", &mut s.theme.accent, &ACCENTS[..], &d.theme.accent),
        ("theme.wordsStay", &mut s.theme.words_stay, &WORDS_STAY[..], &d.theme.words_stay),
        ("theme.textSize", &mut s.theme.text_size, &TEXT_SIZES[..], &d.theme.text_size),
        ("wallpaper.scene", &mut s.wallpaper.scene, &SCENES[..], &d.wallpaper.scene),
        ("wallpaper.moments", &mut s.wallpaper.moments, &MOMENTS[..], &d.wallpaper.moments),
    ] {
        if !ok.contains(&value.as_str()) {
            fixed.push(format!("{field} is {value:?}, not one of {ok:?}"));
            value.clone_from(default);
        }
    }
    let mut open: Vec<String> = Vec::new();
    for name in &s.cards.open {
        if WIDGETS.contains(&name.as_str()) && !open.contains(name) {
            open.push(name.clone());
        }
    }
    if open != s.cards.open {
        fixed.push("cards.open isn't some of his cards, each once".to_owned());
        s.cards.open = open;
    }
    if !(0.0..=1.0).contains(&s.theme.motion) {
        fixed.push(format!("theme.motion {} isn't between 0 and 1", s.theme.motion));
        s.theme.motion = d.theme.motion;
    }
    if !(0.25..=4.0).contains(&s.avatar.scale) {
        fixed.push(format!("avatar.scale {} isn't between 0.25 and 4", s.avatar.scale));
        s.avatar.scale = d.avatar.scale;
    }
    if s.avatar.vrm_path.as_deref().is_some_and(|p| p.trim().is_empty()) {
        fixed.push("avatar.vrmPath is empty; use null for the usual place".to_owned());
        s.avatar.vrm_path = None;
    }
    if s.first_run.at.as_deref().is_some_and(|at| !(1..=20).contains(&at.len()) || !at.bytes().all(|b| b.is_ascii_alphanumeric())) {
        fixed.push("firstRun.at isn't the name of a step".to_owned());
        s.first_run.at = None;
    }
    for (field, accel, default) in [
        ("hotkeys.prompt", &mut s.hotkeys.prompt, &d.hotkeys.prompt),
        ("hotkeys.ptt", &mut s.hotkeys.ptt, &d.hotkeys.ptt),
        ("hotkeys.arrange", &mut s.hotkeys.arrange, &d.hotkeys.arrange),
        ("hotkeys.park", &mut s.hotkeys.park, &d.hotkeys.park),
    ] {
        if let Err(e) = crate::hotkeys::parse(accel) {
            fixed.push(format!("{field}: {e}"));
            accel.clone_from(default);
        }
    }
    fixed
}

/// What `set` refuses that serde would accept: anything `repair` would put
/// back.
pub fn validate(s: &Settings) -> Result<(), String> {
    match repair(&mut s.clone()).into_iter().next() {
        Some(problem) => Err(problem),
        None => Ok(()),
    }
}

/// The data folder: `%APPDATA%\com.divora.fritz`.
#[cfg(not(test))]
pub fn app_dir() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(APP_DIR)
}

/// A test build's: a folder in its run's, so no test reads or writes the
/// owner's.
#[cfg(test)]
pub fn app_dir() -> PathBuf {
    crate::scratch::run().join("appdir")
}

/// When he first ran here, in seconds since 1970: his folder was made then,
/// and nothing makes it again while he stays. None where Windows doesn't say,
/// or says a day before there was any of him (a disk that keeps no such time,
/// a clock that was wrong).
pub fn first_day() -> Option<u64> {
    first_day_of(&app_dir())
}

fn first_day_of(dir: &Path) -> Option<u64> {
    let made = fs::metadata(dir).and_then(|m| m.created()).ok()?;
    let at = made.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
    (at >= HE_BEGAN).then_some(at)
}

/// 2026-01-01, in the year he was first on a desktop.
const HE_BEGAN: u64 = 1_767_225_600;

/// What `load` found, for the start-up log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Loaded {
    /// No settings file: the defaults.
    Missing,
    Read,
    /// No settings file, but Spike 0's `avatar-state.json`: imported.
    Imported,
    /// The file didn't parse: moved here, and the defaults used.
    SetAside(PathBuf),
    /// The file exists but couldn't be read: the defaults, and nothing saved
    /// over it this run.
    Unreadable(String),
}

impl Loaded {
    pub fn describe(&self) -> String {
        match self {
            Loaded::Missing => "none yet: the defaults".to_owned(),
            Loaded::Read => "read".to_owned(),
            Loaded::Imported => format!("imported Spike 0's {SPIKE_STATE}"),
            Loaded::SetAside(p) => format!(
                "didn't parse, so it was moved to {} and the defaults used",
                p.display()
            ),
            Loaded::Unreadable(e) => format!(
                "couldn't be read ({e}), so the defaults are used and nothing is saved over \
                 it this run"
            ),
        }
    }
}

struct Store {
    settings: Settings,
    path: PathBuf,
    writable: bool,
    /// The last save failed: the file is behind the store, and the next
    /// change, or the saver's next look, writes again.
    dirty: bool,
}

fn store() -> &'static Mutex<Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE.get_or_init(|| {
        Mutex::new(Store {
            settings: Settings::default(),
            path: app_dir().join(FILE),
            writable: true,
            dirty: false,
        })
    })
}

fn lock() -> MutexGuard<'static, Store> {
    store().lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether what is changed now outlasts him, for Settings to say.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Keeping {
    Yes,
    /// The file couldn't be read at start: nothing is saved this run.
    Unread,
    /// The last save failed. The state's saver tries again every few seconds
    /// (avatar_state.rs).
    Unsaved,
}

pub fn keeping() -> Keeping {
    let s = lock();
    match (s.writable, s.dirty) {
        (false, _) => Keeping::Unread,
        (true, true) => Keeping::Unsaved,
        (true, false) => Keeping::Yes,
    }
}

/// How often a file is tried before it is given up: for 1.3 seconds as he
/// starts, before he has a window, and for a third of one after.
const AT_START: u32 = 7;
const RUNNING: u32 = 5;

/// Do `act` to a file, and again while it is refused: a virus scanner or a
/// sync client holds one for a moment. `tries` times at most, each wait twice
/// the last.
fn held<T>(tries: u32, mut act: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    let mut attempt = 0;
    loop {
        match act() {
            Err(e) if e.kind() != io::ErrorKind::NotFound && attempt + 1 < tries => {
                thread::sleep(Duration::from_millis(20 << attempt));
                attempt += 1;
            }
            done => return done,
        }
    }
}

/// Changes one at a time, each with its save: taken before the store lock,
/// never after it.
static SAVING: Mutex<()> = Mutex::new(());

fn saving() -> MutexGuard<'static, ()> {
    SAVING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Read `path`. Pure apart from the file system; `load` adds Spike 0's
/// import and installs the result. Bytes that aren't UTF-8 are a corrupt
/// file, set aside like any other; only a read the system went on refusing
/// (a sync client or scanner holding the file) is "unreadable".
pub fn read(path: &Path) -> (Settings, Loaded) {
    let bytes = match held(AT_START, || fs::read(path)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return (Settings::default(), Loaded::Missing),
        Err(e) => return (Settings::default(), Loaded::Unreadable(e.to_string())),
    };
    // A byte-order mark is what Windows PowerShell's `-Encoding utf8` writes,
    // and the README says to edit this file by hand.
    let body = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
    match serde_json::from_slice::<Settings>(body) {
        Ok(s) => (s, Loaded::Read),
        Err(e) => {
            tracing::warn!(error = %e, "settings didn't parse");
            match set_aside(path) {
                Ok(to) => (Settings::default(), Loaded::SetAside(to)),
                // Couldn't move it: don't save over it either.
                Err(e) => (Settings::default(), Loaded::Unreadable(e.to_string())),
            }
        }
    }
}

/// Move a corrupt file to `settings.corrupt-<unix seconds>[-n].json`, a name
/// no earlier one has.
fn set_aside(path: &Path) -> io::Result<PathBuf> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("settings");
    for n in 0..1000u32 {
        let name = if n == 0 {
            format!("{stem}.corrupt-{secs}.json")
        } else {
            format!("{stem}.corrupt-{secs}-{n}.json")
        };
        let to = path.with_file_name(name);
        if !to.exists() {
            held(AT_START, || fs::rename(path, &to))?;
            return Ok(to);
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "no free name to set it aside"))
}

/// Spike 0's `{ rect, parked }`, as it wrote them.
#[derive(Deserialize)]
struct SpikeState {
    rect: Option<SavedRect>,
    #[serde(default)]
    parked: bool,
}

/// Load the settings into the store, from `dir`. Once, first thing in
/// `run()`, before any window exists. Also returns what `repair` put back,
/// one line each, for the start-up log; the repaired values are saved.
pub fn load_from(dir: &Path) -> (Loaded, Vec<String>) {
    let path = dir.join(FILE);
    let (mut settings, mut loaded) = read(&path);
    if loaded == Loaded::Missing {
        let spike = dir.join(SPIKE_STATE);
        if let Some(old) = fs::read_to_string(&spike)
            .ok()
            .and_then(|t| serde_json::from_str::<SpikeState>(&t).ok())
        {
            settings.avatar.rect = old.rect;
            settings.avatar.parked = old.parked;
            loaded = Loaded::Imported;
        }
    }
    let was = settings.version;
    let mut repaired = migrate(&mut settings);
    repaired.extend(repair(&mut settings));
    settings.spread_out();
    let migrated = settings.version != was;
    let writable = !matches!(loaded, Loaded::Unreadable(_));
    {
        let mut s = lock();
        s.settings = settings;
        s.path = path.clone();
        s.writable = writable;
        s.dirty = false;
    }
    if loaded == Loaded::Imported {
        // Saved at once, and only then the old file renamed, so it is
        // imported once and never lost: if the save fails, the next start
        // imports again.
        if save_current() {
            let _ = fs::rename(dir.join(SPIKE_STATE), dir.join("avatar-state.imported.json"));
        }
    } else if (migrated || !repaired.is_empty()) && writable {
        save_current();
    }
    (loaded, repaired)
}

pub fn load() -> (Loaded, Vec<String>) {
    load_from(&app_dir())
}

/// The settings now.
pub fn get() -> Settings {
    lock().settings.clone()
}

/// One look at the settings now, without copying them all: for a reader
/// that asks often (the cursor watch, 15 times a second). `f` runs under the
/// store's lock, so it must not change the settings or call back in here.
pub fn peek<R>(f: impl FnOnce(&Settings) -> R) -> R {
    f(&lock().settings)
}

/// Change the settings with `f`, and save them if they changed (or if the
/// last save failed). Returns what `f` returned and the settings after it.
pub fn update<R>(f: impl FnOnce(&mut Settings) -> R) -> (R, Settings) {
    let _saving = saving();
    apply(f)
}

/// `update`'s work; the caller holds `SAVING`.
fn apply<R>(f: impl FnOnce(&mut Settings) -> R) -> (R, Settings) {
    let (r, after, write, path, writable) = {
        let mut s = lock();
        let before = s.settings.clone();
        let r = f(&mut s.settings);
        let after = s.settings.clone();
        let write = after != before || s.dirty;
        (r, after, write, s.path.clone(), s.writable)
    };
    if write {
        let saved = save_to(&path, &after, writable);
        if writable {
            lock().dirty = !saved;
        }
    }
    (r, after)
}

fn save_current() -> bool {
    let _saving = saving();
    let (settings, path, writable) = {
        let s = lock();
        (s.settings.clone(), s.path.clone(), s.writable)
    };
    let saved = save_to(&path, &settings, writable);
    if writable {
        lock().dirty = !saved;
    }
    saved
}

fn save_to(path: &Path, settings: &Settings, writable: bool) -> bool {
    if !writable {
        tracing::warn!(
            "settings.json couldn't be read at start, so this change isn't saved over it"
        );
        return false;
    }
    match write(path, settings) {
        Ok(()) => true,
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "couldn't save the settings");
            false
        }
    }
}

/// Write `settings` to `path` atomically and durably (`write_atomic`).
pub fn write(path: &Path, settings: &Settings) -> io::Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(settings)?)
}

/// Write `bytes` to `path` atomically and durably: a temporary file of this
/// write's own, flushed to disk, then renamed over the old file. A rename
/// refused for a moment (a virus scanner or sync client holding the file)
/// is tried again; a write that can't be made atomic isn't made. The
/// settings and the companion token are both written so.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static N: AtomicU64 = AtomicU64::new(0);
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or(FILE);
    let tmp = path.with_file_name(format!(
        "{name}.{}-{}.tmp",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    #[cfg(test)]
    {
        // A test's slow save: the next write, once, waits before its rename.
        let ms = tests::DELAY_NEXT_WRITE_MS.swap(0, Ordering::SeqCst);
        if ms > 0 {
            thread::sleep(Duration::from_millis(ms));
        }
    }
    held(RUNNING, || fs::rename(&tmp, path)).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

/// Set one value by its camelCase path, as a window sends it
/// (`"avatar.lookatCursor"`, `false`). The path must already exist; an
/// object may only be replaced by one with the same keys; the result must
/// still be settings serde accepts and `validate` passes. The shell's own
/// fields, and any group holding one, are refused.
///
/// Applied to the settings as they are under the lock, never to an earlier
/// copy, so two windows' changes, or a change and the shell's saver, can't
/// undo each other. `announce` runs with the result before the next change
/// may start, so announcements go out in the order the changes were made.
pub fn set(path: &str, value: Value, announce: impl FnOnce(&Settings)) -> Result<Settings, String> {
    let _saving = saving();
    let (r, after) = apply(|s| with_value(s, path, value).map(|next| *s = next));
    r?;
    announce(&after);
    Ok(after)
}

/// The study scene's widgets, which Settings › Layout places by name (the
/// scene's `WIDGETS`, src/wallpaper/widgets/layout.ts; the fixture's
/// `widgetLayout` holds both).
pub const WIDGETS: [&str; 8] = ["clock", "weather", "desk", "agenda", "inbox", "bells", "omen", "tyria"];
/// How far across or down the work area a widget's top-left corner may be
/// put, in percent: never past 99, so some of the card is on the screen.
pub const PLACE_MAX: f64 = 99.0;
/// A widget's own scale, on top of the monitor's: at least and at most.
pub const SCALE_MIN: f64 = 0.5;
pub const SCALE_MAX: f64 = 2.5;

fn no_widget(name: &str) -> String {
    format!("there is no widget {}", shown(name))
}

/// What is wrong with putting widget `name`'s top-left corner at `x`, `y`
/// (percent of the work area) and drawing it at `scale`, if anything.
pub fn place_problem(name: &str, x: f64, y: f64, scale: f64) -> Option<String> {
    if !WIDGETS.contains(&name) {
        return Some(no_widget(name));
    }
    for (what, v, lo, hi) in [
        ("x", x, 0.0, PLACE_MAX),
        ("y", y, 0.0, PLACE_MAX),
        ("scale", scale, SCALE_MIN, SCALE_MAX),
    ] {
        if !(lo..=hi).contains(&v) {
            return Some(format!("the {name}'s {what} {v} isn't from {lo} to {hi}"));
        }
    }
    None
}

/// Put widget `name`'s top-left corner at `x`, `y` (percent of the primary
/// monitor's work area) and draw it at `scale` (Settings › Layout): checked,
/// then saved as `set` saves, under its lock, `announce` running before the
/// next change may start. A `vertical` set by hand (Lorraine's field, which
/// Fritz's widgets don't read) is kept.
pub fn place_widget(
    name: &str,
    x: f64,
    y: f64,
    scale: f64,
    announce: impl FnOnce(&Settings),
) -> Result<Settings, String> {
    if let Some(why) = place_problem(name, x, y, scale) {
        return Err(why);
    }
    let _saving = saving();
    let ((), after) = apply(|s| {
        let vertical = s.widget_layout.get(name).is_some_and(|w| w.vertical);
        s.widget_layout.insert(name.to_owned(), WidgetPos { x, y, scale, vertical });
    });
    announce(&after);
    Ok(after)
}

/// Put widget `name` back where it sat at first, at its first size
/// (Settings › Layout's Put back): its saved place forgotten, as `set`
/// saves.
pub fn unplace_widget(name: &str, announce: impl FnOnce(&Settings)) -> Result<Settings, String> {
    if !WIDGETS.contains(&name) {
        return Err(no_widget(name));
    }
    let _saving = saving();
    // The rest stay where they are for now, `cards.spread` or not: an Undo of
    // the last put back is to find them there.
    let (_, after) = apply(|s| {
        s.widget_layout.remove(name);
    });
    announce(&after);
    Ok(after)
}

/// `current` with `path` set to `value`, checked; the store is not touched.
pub fn with_value(current: &Settings, path: &str, value: Value) -> Result<Settings, String> {
    if let Some(kept) = READ_ONLY.iter().find(|r| {
        **r == path || path.starts_with(&format!("{r}.")) || r.starts_with(&format!("{path}."))
    }) {
        return Err(if *kept == path || path.starts_with(&format!("{kept}.")) {
            format!("{path} is kept by Fritz himself and can't be set")
        } else {
            format!("{path} holds {kept}, which Fritz keeps himself: set its other parts one by one")
        });
    }
    let mut tree = serde_json::to_value(current).map_err(|e| e.to_string())?;
    let mut at = &mut tree;
    for key in path.split('.') {
        at = at
            .as_object_mut()
            .and_then(|o| o.get_mut(key))
            .ok_or_else(|| format!("there is no setting {path}"))?;
    }
    if let (Some(old), Some(new)) = (at.as_object(), value.as_object()) {
        let (mut a, mut b): (Vec<_>, Vec<_>) = (old.keys().collect(), new.keys().collect());
        a.sort();
        b.sort();
        if a != b {
            return Err(format!("{path} must be set whole, with the keys {a:?}"));
        }
    } else if at.is_object() {
        return Err(format!("{path} is a group of settings; set its parts"));
    }
    *at = value;
    let mut next: Settings =
        serde_json::from_value(tree).map_err(|e| format!("{path}: {e}"))?;
    // Chosen, wherever it was: it needn't be offered.
    if path == "wallpaper.scene" {
        next.wallpaper.offer = false;
    }
    validate(&next)?;
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Read and cleared by `write`: makes the next save slow.
    pub(super) static DELAY_NEXT_WRITE_MS: AtomicU64 = AtomicU64::new(0);

    fn dir(name: &str) -> PathBuf {
        let d = crate::scratch::run().join(format!("settings-{name}"));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// The store is one per process, so tests that load into it take turns.
    fn serial() -> MutexGuard<'static, ()> {
        static ONE: Mutex<()> = Mutex::new(());
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn a_version_1_file_gets_push_to_talks_new_key_once() {
        let _one = serial();
        let d = dir("migrate");
        fs::write(d.join(FILE), r#"{"version":1,"hotkeys":{"ptt":"Ctrl+Alt+Space","park":"Ctrl+Alt+P"}}"#).unwrap();
        let (_, changed) = load_from(&d);
        assert!(changed.iter().any(|c| c.contains("hotkeys.ptt")), "{changed:?}");
        let s = get();
        assert_eq!((s.version, s.hotkeys.ptt.as_str(), s.hotkeys.park.as_str()), (2, "Ctrl+Alt+V", "Ctrl+Alt+P"));
        assert_eq!(read(&d.join(FILE)).0, s, "saved");
        // However it was spelled.
        fs::write(d.join(FILE), r#"{"version":1,"hotkeys":{"ptt":"alt+ctrl+space"}}"#).unwrap();
        load_from(&d);
        assert_eq!(get().hotkeys.ptt, "Ctrl+Alt+V");
        // A version 2 file's choice is kept, the old key included.
        fs::write(d.join(FILE), r#"{"version":2,"hotkeys":{"ptt":"Ctrl+Alt+Space"}}"#).unwrap();
        let (_, changed) = load_from(&d);
        assert!(changed.is_empty(), "{changed:?}");
        assert_eq!(get().hotkeys.ptt, "Ctrl+Alt+Space");
        // Only the old default moves; the version is bumped and saved anyway.
        fs::write(d.join(FILE), r#"{"version":1,"hotkeys":{"ptt":"Ctrl+Alt+P"}}"#).unwrap();
        let (_, changed) = load_from(&d);
        assert!(changed.is_empty(), "{changed:?}");
        assert_eq!((get().version, get().hotkeys.ptt.as_str()), (2, "Ctrl+Alt+P"));
        assert_eq!(read(&d.join(FILE)).0.version, 2, "the bump is saved");
        // No file at all starts at version 2: nothing to move.
        let empty = dir("migrate-none");
        let (_, changed) = load_from(&empty);
        assert!(changed.is_empty(), "{changed:?}");
        assert_eq!((get().version, get().hotkeys.ptt.as_str()), (2, "Ctrl+Alt+V"));
        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&empty);
    }

    /// Whoever had Fritz before there were two scenes keeps the one they had,
    /// and is offered the other, until they choose either: once, whatever they
    /// chose and however often he starts. It goes by the file, not its version:
    /// version 1.0.0 saves a newer one's without the scene. A new desk has the
    /// study, and nothing to be offered.
    #[test]
    fn the_scene_there_was_is_kept_and_the_new_one_offered_once() {
        let _one = serial();
        let d = dir("migrate-scene");
        let scene = || {
            let w = get().wallpaper;
            (w.on, w.scene, w.offer)
        };
        for (on, file) in [
            (true, json!({"version": 2, "wallpaper": {"on": true}})),
            (false, json!({"version": 2, "wallpaper": {"on": false}})),
            (true, json!({"version": 9, "wallpaper": {"on": true}})),
            (true, json!({"wallpaper": {}})),
            (true, json!({"version": 1})),
            (true, json!({"theme": {"mood": "dusk"}})),
        ] {
            fs::write(d.join(FILE), file.to_string()).unwrap();
            // Nothing was put right, for the log to say so.
            assert_eq!(load_from(&d).1, Vec::<String>::new(), "{file}");
            assert_eq!(scene(), (on, "quiet".to_owned(), true), "{file}");
            // Not chosen yet: still offered once something else is saved.
            update(|s| s.theme.grain = !s.theme.grain);
            load_from(&d);
            assert_eq!(scene(), (on, "quiet".to_owned(), true), "{file}");
        }
        for chosen in SCENES {
            let next = with_value(&get(), "wallpaper.scene", Value::from(chosen)).unwrap();
            assert_eq!((next.wallpaper.scene.as_str(), next.wallpaper.offer), (chosen, false));
            fs::write(d.join(FILE), serde_json::to_string(&next).unwrap()).unwrap();
            assert!(load_from(&d).1.is_empty());
            assert_eq!(scene(), (true, chosen.to_owned(), false));
            // Nothing else puts it off, or away.
            fs::write(d.join(FILE), r#"{"version":2}"#).unwrap();
            load_from(&d);
            assert!(with_value(&get(), "wallpaper.on", Value::Bool(false)).unwrap().wallpaper.offer);
        }
        let empty = dir("migrate-scene-none");
        load_from(&empty);
        assert_eq!(scene(), (true, "study".to_owned(), false));
        let _ = fs::remove_dir_all(&d);
        let _ = fs::remove_dir_all(&empty);
    }

    #[test]
    fn the_folder_is_the_apps_identifier() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        assert_eq!(conf["identifier"], APP_DIR);
    }

    #[test]
    fn the_defaults_are_the_plans() {
        let s = Settings::default();
        assert_eq!(s.version, 2);
        assert_eq!(s.brain.url, "ws://127.0.0.1:8001/companion");
        assert_eq!(
            (s.hotkeys.prompt.as_str(), s.hotkeys.ptt.as_str(), s.hotkeys.arrange.as_str(), s.hotkeys.park.as_str()),
            ("Ctrl+Alt+F", "Ctrl+Alt+V", "Ctrl+Alt+A", "Ctrl+Alt+H")
        );
        assert_eq!(
            (s.theme.theme.as_str(), s.theme.mood.as_str(), s.theme.accent.as_str()),
            ("dark", "ink", "brand")
        );
        assert!((s.theme.motion - 0.6).abs() < 1e-6 && s.theme.grain && !s.theme.motion_user);
        assert_eq!(s.audio.tts_voice, "bm_george");
        assert!(s.avatar.lookat_cursor && !s.avatar.parked && s.avatar.rect.is_none());
        assert!(s.avatar.clicks, "clicks on him are on by default");
        assert!(!s.diagnostics.foreground_log, "the foreground log is opt-in");
        assert!(s.wallpaper.on, "the study scene is on by default (the owner's call)");
        assert_eq!((s.wallpaper.scene.as_str(), s.wallpaper.offer), ("study", false));
        validate(&s).unwrap();
    }

    /// A file from before the study scene has it on; one that turned it off
    /// keeps it off; a window may turn it either way.
    #[test]
    fn the_study_scene_is_a_setting() {
        let old: Settings = serde_json::from_str(r#"{"version": 2, "theme": {"mood": "dusk"}}"#).unwrap();
        assert!(old.wallpaper.on);
        let off: Settings = serde_json::from_str(r#"{"version": 2, "wallpaper": {"on": false}}"#).unwrap();
        assert!(!off.wallpaper.on);
        let turned = with_value(&Settings::default(), "wallpaper.on", Value::Bool(false)).unwrap();
        assert!(!turned.wallpaper.on);
        assert!(with_value(&turned, "wallpaper.on", Value::Bool(true)).unwrap().wallpaper.on);
        assert!(with_value(&turned, "wallpaper.on", Value::from("yes")).is_err());
        assert!(with_value(&turned, "wallpaper.scene", Value::from("attic")).is_err());
        let mut odd = Settings::default();
        odd.wallpaper.scene = "attic".to_owned();
        odd.wallpaper.moments = "some".to_owned();
        let fixed = repair(&mut odd);
        assert!(["wallpaper.scene", "wallpaper.moments"].iter().all(|name| fixed.iter().any(|f| f.contains(name))), "{fixed:?}");
        assert_eq!(odd.wallpaper.scene, "study");
        assert_eq!((odd.wallpaper.moments.as_str(), odd.wallpaper.visitor), ("all", true));
        // A file from before there were any has them all.
        assert_eq!((old.wallpaper.moments.as_str(), old.wallpaper.visitor), ("all", true));
        for moments in MOMENTS {
            assert_eq!(with_value(&turned, "wallpaper.moments", Value::from(moments)).unwrap().wallpaper.moments, moments);
        }
        assert!(with_value(&turned, "wallpaper.moments", Value::from("some")).is_err());
        assert!(!with_value(&turned, "wallpaper.visitor", Value::Bool(false)).unwrap().wallpaper.visitor);
    }

    /// Settings › Layout places a widget, and puts it back: checked, saved,
    /// and announced once each; a refusal changes and announces nothing.
    #[test]
    fn a_widget_is_placed_and_put_back() {
        let _one = serial();
        let d = dir("place");
        load_from(&d);
        let mut heard = Vec::new();
        let after = place_widget("desk", 40.0, 12.5, 1.25, |s| heard.push(s.widget_layout.clone())).unwrap();
        let desk = WidgetPos { x: 40.0, y: 12.5, scale: 1.25, vertical: false };
        assert_eq!(after.widget_layout["desk"], desk);
        assert_eq!(heard, vec![after.widget_layout.clone()], "announced once, as saved");
        assert_eq!(get(), after);
        assert_eq!(read(&d.join(FILE)).0.widget_layout["desk"], desk, "saved");
        // The owner's agenda and inbox are placed as the rest are.
        for name in ["agenda", "inbox"] {
            let placed = place_widget(name, 28.0, 3.0, 1.0, |_| {}).unwrap();
            assert_eq!(placed.widget_layout[name], WidgetPos { x: 28.0, y: 3.0, scale: 1.0, vertical: false });
        }
        // The bounds are kept to, ends included.
        place_widget("clock", 0.0, PLACE_MAX, SCALE_MIN, |_| {}).unwrap();
        place_widget("clock", PLACE_MAX, 0.0, SCALE_MAX, |_| {}).unwrap();
        for (name, x, y, scale) in [
            ("dock", 1.0, 1.0, 1.0),
            ("Clock", 1.0, 1.0, 1.0),
            ("", 1.0, 1.0, 1.0),
            ("clock", -0.1, 1.0, 1.0),
            ("clock", 99.1, 1.0, 1.0),
            ("clock", 1.0, -0.1, 1.0),
            ("clock", 1.0, 99.1, 1.0),
            ("clock", 1.0, 1.0, 0.49),
            ("clock", 1.0, 1.0, 2.51),
            ("clock", f64::NAN, 1.0, 1.0),
            ("clock", 1.0, f64::INFINITY, 1.0),
            ("clock", 1.0, 1.0, f64::NAN),
        ] {
            let before = get();
            let refused = place_widget(name, x, y, scale, |_| panic!("a refusal announced"));
            assert!(refused.is_err(), "{name:?} {x} {y} {scale}");
            assert_eq!(get(), before, "{name:?} {x} {y} {scale}");
        }
        assert!(place_problem("weather", 1.0, 1.0, 3.0).unwrap().contains("scale 3"));
        // A hand-set `vertical` is kept.
        update(|s| s.widget_layout.get_mut("desk").unwrap().vertical = true);
        assert!(place_widget("desk", 1.0, 2.0, 1.0, |_| {}).unwrap().widget_layout["desk"].vertical);
        // Put back: that one forgotten, the others kept, and saved.
        let mut told = 0;
        let after = unplace_widget("desk", |_| told += 1).unwrap();
        assert_eq!(told, 1);
        assert!(!after.widget_layout.contains_key("desk") && after.widget_layout.contains_key("clock"));
        assert!(!read(&d.join(FILE)).0.widget_layout.contains_key("desk"), "saved");
        // One with no place is put back as well (nothing to forget).
        assert_eq!(unplace_widget("desk", |_| {}).unwrap(), after);
        assert!(unplace_widget("dock", |_| panic!("a refusal announced")).is_err());
        let _ = fs::remove_dir_all(&d);
    }

    /// Whoever placed a card before there were large ones placed it round
    /// where the rest sat then, so those stay there: until none is placed.
    #[test]
    fn cards_placed_before_there_were_large_ones_keep_the_rest_where_they_were() {
        let _one = serial();
        let d = dir("migrate-cards");
        let place = json!({"x": 3.0, "y": 36.3, "scale": 1.0});
        let spread = |file: Value| {
            fs::write(d.join(FILE), file.to_string()).unwrap();
            assert_eq!(load_from(&d).1, Vec::<String>::new(), "{file}");
            get().cards.spread
        };
        assert!(spread(json!({"version": 2})), "none placed");
        assert!(spread(json!({"version": 2, "cards": {}, "widgetLayout": {"inbox": place}})), "placed since");
        assert!(!spread(json!({"version": 2, "widgetLayout": {"inbox": place, "desk": place}})));
        // Saved, and one placed or put back, it is so still.
        update(|s| s.theme.grain = !s.theme.grain);
        load_from(&d);
        assert!(!place_widget("clock", 1.0, 2.0, 1.0, |_| {}).unwrap().cards.spread);
        assert!(!unplace_widget("clock", |_| {}).unwrap().cards.spread);
        assert!(!unplace_widget("desk", |_| {}).unwrap().cards.spread);
        // The last put back and Undo pressed: all as it was. With none left,
        // at his next start.
        assert!(!unplace_widget("inbox", |_| {}).unwrap().cards.spread);
        assert!(!place_widget("inbox", 3.0, 36.3, 1.0, |_| {}).unwrap().cards.spread);
        assert!(!unplace_widget("inbox", |_| {}).unwrap().cards.spread);
        load_from(&d);
        assert!(get().cards.spread, "none left at a start");
        assert!(place_widget("clock", 1.0, 2.0, 1.0, |_| {}).unwrap().cards.spread);
        assert!(with_value(&get(), "cards.spread", Value::Bool(false)).is_err(), "not a window's to set");
        let _ = fs::remove_dir_all(&d);
    }

    /// Every card is drawn, and all of what it says, in a file from before
    /// they could be hidden, and in one that says nothing of one; each can be
    /// hidden by itself.
    #[test]
    fn each_card_can_be_hidden() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(serde_json::to_value(Cards::default()).unwrap(), fixture["cardsDefaults"]);
        let before: Settings = serde_json::from_value(json!({"version": 2})).unwrap();
        assert_eq!(before.cards, Cards { spread: false, ..Cards::default() });
        let some: Settings = serde_json::from_value(json!({"cards": {"inbox": false}})).unwrap();
        assert_eq!(some.cards, Cards { inbox: false, ..Cards::default() });
        // The last three wait to be asked for.
        let at_first: Vec<&str> = WIDGETS.into_iter().filter(|n| Cards::default().shows(n)).collect();
        assert_eq!(at_first, WIDGETS[..5].to_vec());
        for name in WIDGETS {
            let was = Cards::default().shows(name);
            let next = with_value(&Settings::default(), &format!("cards.{name}"), Value::Bool(!was)).unwrap();
            for n in WIDGETS {
                assert_eq!(next.cards.shows(n), Cards::default().shows(n) != (n == name), "{n}, with {name} turned over");
            }
        }
        for (path, on) in [("cards.deskWords", "deskWords"), ("cards.agendaTitles", "agendaTitles"), ("cards.inboxSubjects", "inboxSubjects"),
                           ("cards.bellWords", "bellWords"),
                           ("cards.drawings", "drawings")] {
            let next = with_value(&Settings::default(), path, Value::Bool(false)).unwrap();
            assert_eq!(serde_json::to_value(&next.cards).unwrap()[on], json!(false), "{path}");
        }
        // Every one is shut until it is opened, and in an older file too.
        assert!(Cards::default().open.is_empty() && some.cards.open.is_empty());
        let set = |open: Value| with_value(&Settings::default(), "cards.open", open).map(|s| s.cards.open);
        assert_eq!(set(json!(["tyria", "clock"])).unwrap(), ["tyria", "clock"]);
        for wrong in [json!(["portal"]), json!(["clock", "clock"]), json!("clock"), json!(true), json!([1])] {
            assert!(set(wrong.clone()).is_err(), "{wrong}");
        }
        assert!(!Cards::default().shows("portal"));
        assert!(with_value(&Settings::default(), "cards.portal", Value::Bool(false)).is_err());
        assert!(with_value(&Settings::default(), "cards.clock", Value::from("no")).is_err());
    }

    /// A click turns a card over: the last opened is over the others, and
    /// one shut leaves them in their order. What a file has that isn't a card,
    /// or has twice, goes by itself.
    #[test]
    fn the_cards_open_are_kept_in_their_order() {
        let mut cards = Cards::default();
        for (name, open) in [
            ("clock", &["clock"][..]),
            ("desk", &["clock", "desk"]),
            ("tyria", &["clock", "desk", "tyria"]),
            ("desk", &["clock", "tyria"]),
            ("desk", &["clock", "tyria", "desk"]),
            ("clock", &["tyria", "desk"]),
        ] {
            cards.open = cards.turned(name);
            assert_eq!(cards.open, open, "{name}");
        }
        let mut s = Settings { cards: Cards { open: ["desk", "portal", "clock", "desk"].map(str::to_owned).to_vec(), ..Cards::default() }, ..Settings::default() };
        assert_eq!(repair(&mut s), ["cards.open isn't some of his cards, each once"]);
        assert_eq!(s.cards.open, ["desk", "clock"]);
        assert!(repair(&mut s).is_empty());
    }

    /// The scene's widgets and their bounds are the pages' (layout.ts).
    #[test]
    fn the_widgets_and_their_bounds_are_the_fixtures() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let want = &fixture["widgetLayout"];
        let names: Vec<&str> = want["widgets"].as_array().unwrap().iter().map(|n| n.as_str().unwrap()).collect();
        assert_eq!(names, WIDGETS.to_vec());
        assert_eq!(want["placeMax"].as_f64(), Some(PLACE_MAX));
        assert_eq!(want["scaleMin"].as_f64(), Some(SCALE_MIN));
        assert_eq!(want["scaleMax"].as_f64(), Some(SCALE_MAX));
    }

    /// The pages read the theme with these defaults in mind (theme.ts,
    /// settings.ts): the fixture holds both sides to them. `motion` is an
    /// f32, so it is compared as near as an f32 holds 0.6.
    #[test]
    fn the_theme_defaults_are_the_fixtures() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let want = fixture["themeDefaults"].as_object().unwrap();
        let got = serde_json::to_value(Theme::default()).unwrap();
        let got = got.as_object().unwrap();
        let mut keys: Vec<&String> = got.keys().collect();
        keys.sort();
        let mut wanted: Vec<&String> = want.keys().collect();
        wanted.sort();
        assert_eq!(keys, wanted);
        for (k, v) in want {
            if k == "motion" {
                assert!((got[k].as_f64().unwrap() - v.as_f64().unwrap()).abs() < 1e-6, "{k}");
            } else {
                assert_eq!(&got[k], v, "{k}");
            }
        }
        // The choices, as the pages offer them (settings.ts).
        assert_eq!(fixture["themes"], json!(THEMES));
        assert_eq!(fixture["wordsStay"], json!(WORDS_STAY));
        assert_eq!(fixture["textSizes"], json!(TEXT_SIZES));
        assert_eq!(fixture["scenes"], json!(SCENES));
        assert_eq!(fixture["moments"], json!(MOMENTS));
    }

    /// The tray snaps `theme.motion` as the pages do: the fixture's rows,
    /// which theme.test.ts reads too, and each level's own value.
    #[test]
    fn motion_snaps_as_the_pages_snap_it() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let rows = fixture["motionSnap"].as_array().unwrap();
        assert!(rows.len() >= 6);
        for row in rows {
            let m = row[0].as_f64().unwrap() as f32;
            assert_eq!(motion_level(m), row[1].as_str().unwrap(), "{m}");
        }
        for (level, m) in fixture["motionLevels"].as_object().unwrap() {
            assert_eq!(motion_level(m.as_f64().unwrap() as f32), level);
        }
        assert_eq!(motion_level(f32::NAN), "functional");
    }

    /// The file is camelCase, as the pages see it.
    #[test]
    fn the_file_is_camel_case() {
        let v = serde_json::to_value(Settings::default()).unwrap();
        assert!(v["avatar"].get("lookatCursor").is_some(), "{v}");
        assert_eq!(v["avatar"]["clicks"], true, "{v}");
        assert!(v["brain"].get("clientId").is_some(), "{v}");
        assert!(v["autostart"].get("lastVersion").is_some() && v.get("widgetLayout").is_some(), "{v}");
        assert!(v["diagnostics"].get("foregroundLog").is_some(), "{v}");
        assert_eq!(v["wallpaper"]["on"], true, "{v}");
    }

    #[test]
    fn client_ids_follow_the_protocols_pattern() {
        let cases: Vec<(String, String)> = vec![
            ("NICK-LAPTOP".into(), "nick-laptop".into()),
            ("  Desk_01 (2)  ".into(), "desk-01-2".into()),
            ("---".into(), "desk".into()),
            (String::new(), "desk".into()),
            ("Ünïcode PC".into(), "n-code-pc".into()),
            ("a".repeat(40), "a".repeat(32)),
            ("abc-------------------------------def".into(), "abc-def".into()),
            // Cut at 32 just after a dash: the dash goes too.
            (format!("{} b", "a".repeat(31)), "a".repeat(31)),
        ];
        for (machine, want) in cases {
            let got = client_id_from(&machine);
            assert_eq!(got, want, "{machine:?}");
            assert!(is_client_id(&got), "{got:?}");
        }
    }

    #[test]
    fn a_missing_file_is_the_defaults() {
        let d = dir("missing");
        assert_eq!(read(&d.join(FILE)), (Settings::default(), Loaded::Missing));
    }

    /// An old or partial file still loads: missing fields take their
    /// defaults, unknown ones are ignored.
    #[test]
    fn a_partial_file_keeps_what_it_has() {
        let d = dir("partial");
        fs::write(
            d.join(FILE),
            r#"{"avatar":{"parked":true},"someday":42,"hotkeys":{"park":"Ctrl+Shift+H"}}"#,
        )
        .unwrap();
        let (s, loaded) = read(&d.join(FILE));
        assert_eq!(loaded, Loaded::Read);
        assert!(s.avatar.parked && s.avatar.lookat_cursor && s.avatar.clicks, "a file without clicks has them on");
        assert_eq!(s.theme.words_stay, "briefly", "a file without wordsStay holds his words briefly");
        assert_eq!(s.theme.text_size, "100", "a file without textSize has text at its first size");
        assert_eq!(s.hotkeys.park, "Ctrl+Shift+H");
        assert_eq!(s.hotkeys.arrange, "Ctrl+Alt+A");
    }

    /// A file that doesn't parse is moved aside under a name of its own; a
    /// second one doesn't replace the first.
    #[test]
    fn corrupt_files_are_set_aside_each_under_its_own_name() {
        let d = dir("corrupt");
        let path = d.join(FILE);
        fs::write(&path, b"{ not json").unwrap();
        let (s, first) = read(&path);
        assert_eq!(s, Settings::default());
        fs::write(&path, br#"{"avatar":{"parked":"yes"}}"#).unwrap();
        let (_, second) = read(&path);
        let (Loaded::SetAside(a), Loaded::SetAside(b)) = (&first, &second) else {
            panic!("{first:?} {second:?}");
        };
        assert_ne!(a, b);
        assert_eq!(fs::read(a).unwrap(), b"{ not json");
        assert_eq!(fs::read(b).unwrap(), br#"{"avatar":{"parked":"yes"}}"#);
        assert!(!path.exists());
    }

    /// A file that is there but can't be read is never saved over, even
    /// once whatever held it has let go.
    #[test]
    fn an_unreadable_file_is_never_saved_over() {
        use std::os::windows::fs::OpenOptionsExt;
        let _one = serial();
        let d = dir("unreadable");
        let path = d.join(FILE);
        let mine = br#"{"avatar":{"lookatCursor":true},"hotkeys":{"park":"Ctrl+Shift+H"}}"#;
        fs::write(&path, mine).unwrap();
        // Held with no sharing, as a sync client or a scanner may hold it.
        let held = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
        let (loaded, _) = load_from(&d);
        drop(held);
        assert!(matches!(loaded, Loaded::Unreadable(_)), "{loaded:?}");
        assert_eq!(keeping(), Keeping::Unread, "before anything is changed");
        let (_, after) = update(|s| s.avatar.lookat_cursor = false);
        assert!(!after.avatar.lookat_cursor, "kept in memory");
        assert_eq!(fs::read(&path).unwrap(), mine, "not saved over");
        assert_eq!(keeping(), Keeping::Unread);
    }

    /// His first day is his folder's, and no guess is made where that says
    /// nothing, or nothing true.
    #[test]
    fn his_first_day_is_when_his_folder_was_made() {
        use std::os::windows::fs::FileTimesExt;
        use std::os::windows::fs::OpenOptionsExt;
        let d = dir("first-day");
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        let today = first_day_of(&d).unwrap();
        assert!(today <= now + 1 && today + 60 > now, "{today} {now}");
        let made = |at: u64| {
            // FILE_WRITE_ATTRIBUTES, and a folder opened as one.
            let f = fs::OpenOptions::new().access_mode(0x100).custom_flags(0x0200_0000).open(&d).unwrap();
            f.set_times(fs::FileTimes::new().set_created(std::time::UNIX_EPOCH + Duration::from_secs(at))).unwrap();
        };
        made(HE_BEGAN + 86_400);
        fs::write(d.join("later.json"), "{}").unwrap();
        assert_eq!(first_day_of(&d), Some(HE_BEGAN + 86_400), "whatever is written there since");
        made(HE_BEGAN - 1);
        assert_eq!(first_day_of(&d), None);
        assert_eq!(first_day_of(&d.join("none")), None);
    }

    /// One held for a moment as he starts is read once it is let go of: he
    /// ran on the defaults until the next start, and kept nothing.
    #[test]
    fn a_file_held_for_a_moment_is_read_all_the_same() {
        use std::os::windows::fs::OpenOptionsExt;
        let _one = serial();
        let d = dir("held");
        let path = d.join(FILE);
        let hold = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            let held = fs::OpenOptions::new().read(true).share_mode(0).open(&path).unwrap();
            thread::spawn(move || {
                thread::sleep(Duration::from_millis(200));
                drop(held);
            })
        };
        let gone = hold(br#"{"avatar":{"lookatCursor":true}}"#);
        assert_eq!(load_from(&d).0, Loaded::Read);
        gone.join().unwrap();
        assert!(get().avatar.lookat_cursor);
        assert_eq!(keeping(), Keeping::Yes);
        // One that is there, and one that isn't: no reason to wait.
        let began = std::time::Instant::now();
        assert_eq!(read(&path).1, Loaded::Read);
        assert_eq!(read(&d.join("none.json")).1, Loaded::Missing);
        assert!(began.elapsed() < Duration::from_millis(500), "{:?}", began.elapsed());
        // Corrupt, and readable but not to be moved for a moment.
        fs::write(&path, b"{ not json").unwrap();
        let held = fs::OpenOptions::new().read(true).share_mode(1).open(&path).unwrap();
        let gone = thread::spawn(move || {
            thread::sleep(Duration::from_millis(200));
            drop(held);
        });
        assert!(matches!(read(&path).1, Loaded::SetAside(_)));
        gone.join().unwrap();
    }

    /// A save that fails is told of until one goes through, whether or not
    /// anything is changed again.
    #[test]
    fn a_failed_save_is_told_until_it_goes_through() {
        let _one = serial();
        let d = dir("unsaved");
        let path = d.join(FILE);
        load_from(&d);
        assert_eq!(keeping(), Keeping::Yes);
        // A folder of its name: nothing can be renamed over it.
        fs::create_dir(&path).unwrap();
        update(|s| s.avatar.lookat_cursor = !s.avatar.lookat_cursor);
        assert_eq!(keeping(), Keeping::Unsaved);
        fs::remove_dir(&path).unwrap();
        update(|_| ());
        assert_eq!(keeping(), Keeping::Yes);
        assert_eq!(read(&path).0, get());
    }

    #[test]
    fn how_it_is_kept_is_the_wire_contract() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(fixture["settingsKeptSamples"], json!([Keeping::Yes, Keeping::Unread, Keeping::Unsaved]));
    }

    #[test]
    fn bytes_that_arent_utf8_are_a_corrupt_file() {
        let d = dir("utf8");
        let path = d.join(FILE);
        fs::write(&path, [0xFF, 0xFE, b'{', b'}']).unwrap();
        let (s, loaded) = read(&path);
        assert_eq!(s, Settings::default());
        assert!(matches!(loaded, Loaded::SetAside(_)), "{loaded:?}");
    }

    /// Windows PowerShell's `-Encoding utf8` starts the file with a BOM.
    #[test]
    fn a_hand_edit_with_a_byte_order_mark_still_reads() {
        let d = dir("bom");
        let path = d.join(FILE);
        let mut bytes = vec![0xEF, 0xBB, 0xBF];
        bytes.extend_from_slice(br#"{"diagnostics":{"foregroundLog":true}}"#);
        fs::write(&path, bytes).unwrap();
        let (s, loaded) = read(&path);
        assert_eq!(loaded, Loaded::Read);
        assert!(s.diagnostics.foreground_log);
    }

    /// `diagnostics.render` is kept as written through a read, a save and
    /// a window's change, is no window's to set, and a file without one
    /// gets none.
    #[test]
    fn the_render_block_is_kept_as_written() {
        let d = dir("render");
        let path = d.join(FILE);
        let block = json!({"fps": 30, "loop": "hop", "cloak": false, "else": [1]});
        fs::write(&path, json!({"diagnostics": {"render": block}}).to_string()).unwrap();
        let (s, loaded) = read(&path);
        assert_eq!(loaded, Loaded::Read);
        assert_eq!(serde_json::to_value(&s).unwrap()["diagnostics"]["render"], block);
        let changed = with_value(&s, "avatar.lookatCursor", json!(false)).unwrap();
        assert_eq!(changed.diagnostics.render, Some(block.clone()));
        assert!(changed.diagnostics.cloak_off());
        // Each with what would pass but for being Fritz's own.
        let whole = serde_json::to_value(&s).unwrap()["diagnostics"].clone();
        for (path, value, why) in [
            ("diagnostics.render", block.clone(), "is kept by Fritz himself"),
            ("diagnostics.render.fps", json!(15), "is kept by Fritz himself"),
            ("diagnostics", whole, "holds diagnostics.render"),
        ] {
            let e = with_value(&s, path, value).unwrap_err();
            assert!(e.contains(why), "{path}: {e}");
        }
        assert!(with_value(&s, "diagnostics.foregroundLog", json!(true)).is_ok());
        assert!(serde_json::to_value(Settings::default()).unwrap()["diagnostics"].get("render").is_none());

        let with = |v: Value| Diagnostics {
            render: Some(v),
            ..Diagnostics::default()
        };
        for off in [json!({"cloak": true}), json!({"cloak": "false"}), json!({}), json!([{"cloak": false}])] {
            assert!(!with(off.clone()).cloak_off(), "{off}");
        }
        assert!(!Diagnostics::default().cloak_off());
        assert_eq!(with(json!([1])).render_block(), None, "not an object");
        assert_eq!(with(Value::Null).render_block(), None);
        assert_eq!(with(json!({"fps": 15})).render_block(), Some(&json!({"fps": 15})));
    }

    /// Saves are one at a time: a change made while an older one is still
    /// being written is saved after it, never overtaken by it.
    #[test]
    fn a_slow_save_is_never_overtaken() {
        let _one = serial();
        let d = dir("ordered");
        load_from(&d);
        DELAY_NEXT_WRITE_MS.store(300, Ordering::SeqCst);
        let slow = thread::spawn(|| update(|s| s.audio.tts_voice = "first".into()));
        thread::sleep(Duration::from_millis(60));
        update(|s| s.audio.tts_voice = "second".into());
        slow.join().unwrap();
        assert_eq!(get().audio.tts_voice, "second");
        assert_eq!(read(&d.join(FILE)).0.audio.tts_voice, "second", "the older save landed last");
    }

    #[test]
    fn saves_are_atomic_and_leave_nothing_behind() {
        let d = dir("save");
        let path = d.join(FILE);
        let mut s = Settings::default();
        s.avatar.rect = Some(SavedRect { x: -1200, y: 40, width: 300, height: 460, dpi: 144 });
        write(&path, &s).unwrap();
        s.avatar.parked = true;
        write(&path, &s).unwrap();
        assert_eq!(read(&path), (s, Loaded::Read));
        let left: Vec<_> = fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, vec![std::ffi::OsString::from(FILE)], "{left:?}");
    }

    /// Many threads changing settings at once: the file ends as the last
    /// change left the store, and parses.
    #[test]
    fn concurrent_changes_end_as_the_store_does() {
        let _one = serial();
        let d = dir("concurrent");
        load_from(&d);
        let threads: Vec<_> = (0..8)
            .map(|t| {
                thread::spawn(move || {
                    for i in 0..10 {
                        update(|s| {
                            s.widget_layout.insert(
                                format!("w{t}"),
                                WidgetPos { x: f64::from(i), ..WidgetPos::default() },
                            );
                        });
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let (on_disk, loaded) = read(&d.join(FILE));
        assert_eq!(loaded, Loaded::Read);
        assert_eq!(on_disk, get());
        assert_eq!(on_disk.widget_layout.len(), 8);
        assert!(on_disk.widget_layout.values().all(|w| (w.x - 9.0).abs() < 1e-9));
    }

    #[test]
    fn spike_zeros_state_is_imported_once() {
        let _one = serial();
        let d = dir("import");
        fs::write(
            d.join(SPIKE_STATE),
            r#"{"rect":{"x":-1200,"y":40,"width":300,"height":460},"parked":true}"#,
        )
        .unwrap();
        assert_eq!(load_from(&d).0, Loaded::Imported);
        let s = get();
        assert_eq!(s.avatar.rect, Some(SavedRect { x: -1200, y: 40, width: 300, height: 460, dpi: 0 }), "no scale said");
        assert!(s.avatar.parked);
        assert!(!d.join(SPIKE_STATE).exists());
        assert!(d.join("avatar-state.imported.json").exists());
        assert_eq!(read(&d.join(FILE)).0, s, "saved at once");
        assert_eq!(load_from(&d).0, Loaded::Read, "not imported again");
    }

    /// Spike 0's file is only ever a first start's: a settings file wins.
    #[test]
    fn existing_settings_win_over_spike_zeros_file() {
        let _one = serial();
        let d = dir("both");
        let mut mine = Settings::default();
        mine.avatar.rect = Some(SavedRect { x: 10, y: 20, width: 300, height: 460, dpi: 96 });
        write(&d.join(FILE), &mine).unwrap();
        fs::write(d.join(SPIKE_STATE), r#"{"rect":{"x":-1,"y":-1,"width":9,"height":9},"parked":true}"#)
            .unwrap();
        assert_eq!(load_from(&d).0, Loaded::Read);
        assert_eq!(get(), mine);
        assert!(d.join(SPIKE_STATE).exists(), "left alone");
    }

    /// A hand edit gone wrong costs that one setting: it is put back to its
    /// default at load, said so, saved, and every other change still works.
    #[test]
    fn a_bad_value_is_put_back_at_load_and_blocks_nothing() {
        let _one = serial();
        let d = dir("repair");
        fs::write(
            d.join(FILE),
            r#"{"hotkeys":{"park":"Win+Shift+H","arrange":"Ctrl+Shift+F9"},
               "brain":{"clientId":"Nick-Laptop","url":"http://127.0.0.1:8001/companion","clientName":" "},
               "theme":{"mood":"violet"}}"#,
        )
        .unwrap();
        let (loaded, repaired) = load_from(&d);
        assert_eq!(loaded, Loaded::Read);
        assert_eq!(repaired.len(), 5, "{repaired:?}");
        for field in ["hotkeys.park", "brain.clientId", "brain.url", "brain.clientName", "theme.mood"] {
            assert!(repaired.iter().any(|r| r.contains(field)), "{field}: {repaired:?}");
        }
        let s = get();
        assert_eq!(s.hotkeys.park, "Ctrl+Alt+H");
        assert_eq!(s.hotkeys.arrange, "Ctrl+Shift+F9", "the good ones are kept");
        assert_eq!(s.theme.mood, "ink");
        assert!(is_client_id(&s.brain.client_id));
        assert_eq!(s.brain.url, Brain::default().url);
        assert_eq!(s.brain.client_name, Brain::default().client_name);
        assert_eq!(read(&d.join(FILE)).0, s, "the repair is saved");
        set("avatar.lookatCursor", json!(false), |_| {}).unwrap();
        assert!(!get().avatar.lookat_cursor);
    }

    /// Two windows changing different settings at once, during a slow save,
    /// and the shell's saver moving him: every change survives, in the store
    /// and on disk.
    #[test]
    fn concurrent_sets_and_the_saver_never_undo_each_other() {
        let _one = serial();
        let d = dir("atomic");
        load_from(&d);
        DELAY_NEXT_WRITE_MS.store(300, Ordering::SeqCst);
        let slow = thread::spawn(|| set("avatar.lookatCursor", json!(false), |_| {}).unwrap());
        thread::sleep(Duration::from_millis(60));
        let other = thread::spawn(|| set("audio.ttsVoice", json!("af_heart"), |_| {}).unwrap());
        let saver = thread::spawn(|| {
            update(|s| s.avatar.rect = Some(SavedRect { x: 1, y: 2, width: 3, height: 4, dpi: 96 }))
        });
        for t in [slow.join().is_ok(), other.join().is_ok(), saver.join().is_ok()] {
            assert!(t);
        }
        for s in [get(), read(&d.join(FILE)).0] {
            assert!(!s.avatar.lookat_cursor && s.audio.tts_voice == "af_heart", "{s:?}");
            assert_eq!(s.avatar.rect, Some(SavedRect { x: 1, y: 2, width: 3, height: 4, dpi: 96 }));
        }
    }

    /// Announcements go out in the order the changes were made: the last one
    /// a window hears is the settings as they are.
    #[test]
    fn changes_are_announced_in_the_order_they_were_made() {
        let _one = serial();
        let d = dir("announce");
        load_from(&d);
        let heard = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        let h = heard.clone();
        let (there, begun) = std::sync::mpsc::channel();
        let first = thread::spawn(move || {
            set("audio.ttsVoice", json!("first"), |s| {
                // A slow announcement: a second change must wait for it.
                there.send(()).unwrap();
                thread::sleep(Duration::from_millis(200));
                h.lock().unwrap().push(s.audio.tts_voice.clone());
            })
        });
        begun.recv().unwrap();
        let h = heard.clone();
        set("audio.ttsVoice", json!("second"), move |s| {
            h.lock().unwrap().push(s.audio.tts_voice.clone());
        })
        .unwrap();
        first.join().unwrap().unwrap();
        assert_eq!(*heard.lock().unwrap(), ["first", "second"]);
        assert_eq!(get().audio.tts_voice, "second");
    }

    /// A save that fails is tried again by the next change, or by the
    /// saver's next look, even when that changes nothing.
    #[test]
    fn a_failed_save_is_tried_again() {
        use std::os::windows::fs::OpenOptionsExt;
        let _one = serial();
        let d = dir("retry");
        load_from(&d);
        update(|s| s.audio.tts_voice = "saved".into());
        // Held without delete-sharing, the file can't be renamed over.
        const SHARE_READ_WRITE: u32 = 0x1 | 0x2;
        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(SHARE_READ_WRITE)
            .open(d.join(FILE))
            .unwrap();
        update(|s| s.audio.tts_voice = "pending".into());
        drop(held);
        assert_eq!(read(&d.join(FILE)).0.audio.tts_voice, "saved", "the save failed");
        update(|_| {});
        assert_eq!(read(&d.join(FILE)).0.audio.tts_voice, "pending", "and was tried again");
    }

    #[test]
    fn a_window_sets_one_value_by_its_path() {
        let s = Settings::default();
        let next = with_value(&s, "avatar.lookatCursor", json!(false)).unwrap();
        assert!(!next.avatar.lookat_cursor);
        let next = with_value(&s, "hotkeys.park", json!("Ctrl+Shift+F12")).unwrap();
        assert_eq!(next.hotkeys.park, "Ctrl+Shift+F12");
        let next = with_value(&s, "avatar.vrmPath", json!("C:\\models\\fritz.vrm")).unwrap();
        assert_eq!(next.avatar.vrm_path.as_deref(), Some("C:\\models\\fritz.vrm"));
        let next = with_value(&next, "avatar.vrmPath", Value::Null).unwrap();
        assert_eq!(next.avatar.vrm_path, None);
    }

    /// The brain's address and this desk's name, as a window may set them:
    /// any ws:// or wss:// URL with a host, and a name of up to 64
    /// characters (code points, as the protocol counts them).
    #[test]
    fn a_window_sets_where_the_brain_is_and_what_the_desk_is_called() {
        let s = Settings::default();
        for url in [
            "ws://127.0.0.1:8001/companion",
            "wss://h:1/p",
            "WS://LOCALHOST:8001/companion",
            "ws://[::1]:8001/companion",
            "ws://fritz.lan/companion?x=1",
            "wss://brain.example",
        ] {
            let next = with_value(&s, "brain.url", json!(url)).unwrap_or_else(|e| panic!("{url}: {e}"));
            assert_eq!(next.brain.url, url);
        }
        let exactly = format!("ws://h/{}", "x".repeat(2041));
        assert_eq!(exactly.chars().count(), URL_MAX_CHARS);
        assert!(with_value(&s, "brain.url", json!(exactly)).is_ok());
        let emoji = "😀".repeat(CLIENT_NAME_MAX_CHARS);
        for name in ["Nick's PC", "x", emoji.as_str(), " Desk "] {
            let next = with_value(&s, "brain.clientName", json!(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(next.brain.client_name, name);
        }
        assert!(brain_url_problem(&Brain::default().url).is_none());
        assert!(client_name_problem(&Brain::default().client_name).is_none());
    }

    /// This desk's id and name are held to the protocol's rules as the
    /// generated protocol.ts has them (tests/test_gen_protocol_ts.py holds
    /// that file to companion_protocol.py).
    #[test]
    fn the_desks_id_and_name_follow_the_protocol() {
        let ts = include_str!("../../src/shared/protocol.ts");
        assert!(
            ts.contains(&format!("export const CLIENT_NAME_MAX_CHARS = {CLIENT_NAME_MAX_CHARS};")),
            "CLIENT_NAME_MAX_CHARS"
        );
        assert!(
            ts.contains("export const CLIENT_ID_PATTERN = /^[a-z0-9][a-z0-9-]{0,31}$/;"),
            "is_client_id implements ^[a-z0-9][a-z0-9-]{{0,31}}$: change both together"
        );
        for (id, ok) in [("a", true), ("0-a", true), (&*"a".repeat(32), true), (&*"a".repeat(33), false),
                         ("-a", false), ("A", false), ("a_b", false), ("", false), ("é", false)] {
            assert_eq!(is_client_id(id), ok, "{id:?}");
        }
    }

    #[test]
    fn what_a_window_cant_set() {
        let s = Settings::default();
        for (path, value, says) in [
            ("version", json!(2), "kept by Fritz"),
            ("avatar.rect", Value::Null, "kept by Fritz"),
            ("avatar.rect.x", json!(5), "kept by Fritz"),
            ("avatar.parked", json!(true), "kept by Fritz"),
            ("audio.muted", json!(true), "kept by Fritz"),
            ("quiet.asked", json!(true), "kept by Fritz"),
            ("quiet.until", json!(5), "kept by Fritz"),
            ("quiet", serde_json::to_value(Quiet::default()).unwrap(), "Fritz keeps himself"),
            ("quiet.withWindows", json!("yes"), "quiet.withWindows"),
            ("autostart.wanted", json!(true), "kept by Fritz"),
            ("autostart", serde_json::to_value(Autostart::default()).unwrap(), "kept by Fritz"),
            ("audio", serde_json::to_value(Audio::default()).unwrap(), "Fritz keeps himself"),
            ("avatar.nonsense", json!(1), "no setting"),
            ("avatar.lookatCursor", json!("yes"), "avatar.lookatCursor"),
            ("avatar.clicks", json!("yes"), "avatar.clicks"),
            ("avatar.hiddenFromCapture", json!("yes"), "avatar.hiddenFromCapture"),
            ("brain.hosted", json!(true), "kept by Fritz"),
            ("cinema.on", json!(true), "kept by Fritz"),
            ("cinema.name", json!("x.test"), "kept by Fritz"),
            ("cinema", serde_json::to_value(Cinema::default()).unwrap(), "Fritz keeps himself"),
            ("cinema.line", json!(-1), "cinema.line"),
            ("brain", json!({"url": "ws://elsewhere/companion"}), "Fritz keeps himself"),
            ("theme", json!({"mood": "ink"}), "set whole"),
            ("avatar", serde_json::to_value(Avatar::default()).unwrap(), "Fritz keeps himself"),
            ("theme", json!("dark"), "group of settings"),
            ("theme.mood", json!("violet"), "theme.mood"),
            ("theme.wordsStay", json!("forever"), "theme.wordsStay"),
            ("theme.wordsStay", json!(true), "theme.wordsStay"),
            ("theme.textSize", json!("200"), "theme.textSize"),
            ("theme.textSize", json!(115), "theme.textSize"),
            ("theme.motion", json!(3), "between 0 and 1"),
            ("avatar.scale", json!(0), "between 0.25 and 4"),
            ("avatar.vrmPath", json!("  "), "empty"),
            ("firstRun.at", json!("a step"), "name of a step"),
            ("firstRun.at", json!(""), "name of a step"),
            ("brain.clientId", json!("Bad Id"), "client id"),
            ("brain.url", json!("http://127.0.0.1:8001/companion"), "isn't a ws:// or wss://"),
            ("brain.url", json!("ws://"), "no host"),
            ("brain.url", json!("ws://:8001/companion"), "no host"),
            ("brain.url", json!("ws:// x/companion"), "a space"),
            ("brain.url", json!("ws://x\u{0}/companion"), "control character"),
            ("brain.url", json!("ws://host:80a/companion"), "port"),
            ("brain.url", json!("ws://host:99999/companion"), "port"),
            ("brain.url", json!("ws://host:/companion"), "port"),
            ("brain.url", json!("ws://[::1/companion"), "closing bracket"),
            ("brain.url", json!("ws://h/companion#x"), "fragment"),
            ("brain.url", json!("ws://h#x"), "fragment"),
            ("brain.url", json!("ws://[::1]x/companion"), "after its host"),
            ("brain.url", json!(format!("ws://h/{}", "x".repeat(2042))), "longer than 2048"),
            ("brain.url", json!(3), "brain.url"),
            ("brain.clientName", json!(""), "empty"),
            ("brain.clientName", json!("   "), "empty"),
            ("brain.clientName", json!("x".repeat(65)), "longer than 64"),
            ("brain.clientName", json!("Nick\u{7}PC"), "control character"),
            ("hotkeys.arrange", json!("Ctrl+Alt+Nope"), "hotkeys.arrange"),
            ("hotkeys.prompt", json!("Ctrl+Alt+Nope"), "hotkeys.prompt"),
        ] {
            let err = with_value(&s, path, value).unwrap_err();
            assert!(err.contains(says), "{path}: {err}");
        }
    }

    /// He looks for a newer version until the owner says not to, a file from
    /// before he could among them.
    #[test]
    fn he_looks_for_a_newer_version_until_told_not_to() {
        let s = Settings::default();
        assert!(s.updates.look);
        let old: Settings = serde_json::from_value(json!({ "version": 2 })).unwrap();
        assert!(old.updates.look);
        assert!(!with_value(&s, "updates.look", json!(false)).unwrap().updates.look);
        assert!(with_value(&s, "updates.look", json!("no")).is_err());
    }

    /// One he has fetched goes in as he is quit, until they say not (plan
    /// 22, R31). Which version he last told them of is his to keep.
    #[test]
    fn one_he_has_fetched_goes_in_as_he_is_quit_until_told_not_to() {
        let s = Settings::default();
        let old: Settings = serde_json::from_value(json!({ "version": 2, "updates": { "look": false } })).unwrap();
        assert!(s.updates.on_quit && old.updates.on_quit && !old.updates.look);
        assert_eq!((&s.updates.told, &old.updates.told), (&None, &None));
        assert!(!with_value(&s, "updates.onQuit", json!(false)).unwrap().updates.on_quit);
        assert!(with_value(&s, "updates.told", json!("0.1.0")).unwrap_err().contains("kept by Fritz himself"));
    }

    /// He says the tour's lines until told not to, a file from before the
    /// tour among them.
    #[test]
    fn he_speaks_the_tours_lines_until_told_not_to() {
        let s = Settings::default();
        assert!(s.tour.spoken);
        let old: Settings = serde_json::from_value(json!({ "version": 2 })).unwrap();
        assert!(old.tour.spoken);
        let quiet = with_value(&s, "tour.spoken", json!(false)).unwrap();
        assert!(!quiet.tour.spoken);
        assert_eq!(serde_json::to_value(&quiet).unwrap()["tour"], json!({ "spoken": false, "offered": false }));
        // Offered once, and kept so.
        assert!(!s.tour.offered && !old.tour.offered);
        assert!(with_value(&s, "tour.offered", json!(true)).unwrap().tour.offered);
        assert!(with_value(&s, "tour.offered", json!(1)).is_err());
        assert!(with_value(&s, "tour.spoken", json!("no")).is_err());
    }

    /// Where the first run stands is the page's to say and to forget; a step
    /// that can't be one, put in the file by hand, is forgotten too.
    #[test]
    fn where_the_first_run_was_left() {
        let s = Settings::default();
        assert_eq!(s.first_run.at, None);
        let left = with_value(&s, "firstRun.at", json!("gw2")).unwrap();
        assert_eq!(left.first_run.at.as_deref(), Some("gw2"));
        assert_eq!(with_value(&left, "firstRun.at", Value::Null).unwrap().first_run.at, None);
        // Both at once, as the page sets them.
        assert!(!s.first_run.later);
        let later = with_value(&s, "firstRun", json!({ "at": "discord", "later": true })).unwrap();
        assert_eq!(later.first_run, FirstRun { at: Some("discord".into()), later: true });
        assert_eq!(with_value(&later, "firstRun", json!({ "at": null, "later": false })).unwrap(), s);
        // Left halfway by a Fritz who couldn't put it off, it wasn't.
        let old: FirstRun = serde_json::from_value(json!({ "at": "you" })).unwrap();
        assert_eq!(old, FirstRun { at: Some("you".into()), later: false });
        let mut odd = s.clone();
        odd.first_run.at = Some("a step".into());
        assert_eq!(repair(&mut odd).len(), 1);
        assert_eq!(odd, s);
    }
}
