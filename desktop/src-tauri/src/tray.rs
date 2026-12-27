//! The tray: Ask Fritz…, Never mind, Show / Hide Fritz, Arrange / Lock,
//! Move his cards… (Settings › Layout), Microphone off, Quiet for an hour, Quiet until I say, Appearance ▸, Update
//! to a newer version… (while there is one), Settings, Fritz's logs, Quit.
//! Microphone off (push-to-talk muted, plan 22, R15) is a check item built
//! once and held, as Ask Fritz… is; its tick follows `audio.muted`. So are
//! the two of his quiet (R16), whose ticks quiet.rs says. Never mind is held too, and on only while
//! his page says there is something to stop: a turn, his voice, a bubble
//! (`stoppable`); it leaves the tour, which has its own Stop, alone. The menu is rebuilt when Arrange starts or ends (the
//! machine's `RefreshTray`) and when Fritz is parked or shown, since its
//! items follow both. Show and Hide are separate ids, so a click does what
//! the label it showed said, whatever the state is by the time it lands. So
//! are Quit and *Quit, and update to …*, where one that is here goes in.
//!
//! Ask Fritz… opens the prompt with the keyboard in it: a click on Fritz's
//! own menu is input his process received, so Windows lets the prompt take
//! the keyboard. It and the separator after it, like the Appearance submenu,
//! are built once and held by every rebuilt menu.
//!
//! The Appearance submenu is built once and held by every rebuilt menu; a
//! theme change (from here or the control window) only moves its ticks. muda
//! gives each menu object it makes an id that is never reused, and matches a
//! click by the id's low 16 bits, so every object built shortens the tray's
//! life: rebuilding the submenu's sixteen objects for each change would
//! spend them three times as fast.
//!
//! His menu (a right-click on him) is this menu, shown by popup.rs on the
//! tray's own window. A rebuild waits while any menu of Fritz's is open:
//! the check and the swap both run on the main thread, where a menu opens,
//! so one can't open between them.
//!
//! His icon is his bow tie (plan 28, F15), drawn for each size Windows may
//! ask for (art/build.py), so none is stretched. It says how things stand:
//! no tie while he is hidden, a stroke through it while the microphone is
//! off, and an amber dot once his brain has been out of reach for ten seconds
//! (plan 22, R4); the tooltip says why, at once.

use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::image::Image;
use tauri::menu::{
    CheckMenuItem, CheckMenuItemBuilder, ContextMenu, Menu, MenuBuilder, MenuEvent, MenuItem, MenuItemBuilder,
    PredefinedMenuItem, Submenu, SubmenuBuilder,
};
use tauri::tray::TrayIconBuilder;
use tauri::{AppHandle, Manager, Wry};

use crate::companion::{CompanionStatus, Host, Link, Reason};
use crate::overlay_machine::{ModeRequest, PhaseName, TRAY_LOCK_ID, TRAY_LOCK_LABEL};
use crate::{hotkeys, overlay_windows};
use crate::settings::{self, Theme};

const TRAY_ID: &str = "fritz";
const ASK: &str = "ask";
const ASK_LABEL: &str = "Ask Fritz…";
const SHOW: &str = "show";
const HIDE: &str = "hide";
const ARRANGE: &str = "arrange";
const CARDS: &str = "cards";
const CARDS_LABEL: &str = "Move his cards…";
const NEVER_MIND: &str = "never_mind";
const NEVER_MIND_LABEL: &str = "Never mind";
const SAID: &str = "said";
const SAID_LABEL: &str = "What he said…";
const PICTURE: &str = "picture";
const PICTURE_LABEL: &str = "Open his last picture";
const MUTE: &str = "mute";
const MUTE_LABEL: &str = "Microphone off";
const QUIET_HOUR: &str = "quiet_hour";
const QUIET_HOUR_LABEL: &str = "Quiet for an hour";
const QUIET_SAID: &str = "quiet_said";
const QUIET_SAID_LABEL: &str = "Quiet until I say";
const UPDATE: &str = "update";
const LINK: &str = "link";
const RECONNECT: &str = "reconnect";
const RECONNECT_LABEL: &str = "Reconnect";
const RESTART_LABEL: &str = "Restart his brain";
const BRAIN: &str = "brain";
const BRAIN_LABEL: &str = "Settings › Brain…";
const SETTINGS: &str = "settings";
const LOGS: &str = "logs";
const QUIT: &str = "quit";
const QUIT_UPDATING: &str = "quit-updating";

/// The menu the tray holds now, as Win32 knows it, for his menu; 0 before
/// the first. Set on the main thread with the menu.
static HMENU: AtomicIsize = AtomicIsize::new(0);
/// The tooltip last set, so an unchanged one isn't set again. Main thread.
static TIP: Mutex<String> = Mutex::new(String::new());
/// Whether the menu the tray holds starts with how his brain stands. Set
/// on the main thread with the menu.
static DOWN: AtomicBool = AtomicBool::new(false);
/// Whether the menu's second line said Restart his brain when last set: a
/// click does what it said, not what fits the moment it lands.
static RESTART_SAID: AtomicBool = AtomicBool::new(false);
/// Since when his brain has been out of reach. Main thread.
static OUT_SINCE: Mutex<Option<Instant>> = Mutex::new(None);
/// The icon the tray holds. Main thread.
static WORN: Mutex<Option<Worn>> = Mutex::new(None);
/// How wide it was to be when that was last looked at.
static SIZE: AtomicU32 = AtomicU32::new(0);
/// Whether a look is due because Windows wouldn't change the icon or its
/// tooltip: one at a time, however often it refuses.
static REFUSED: AtomicBool = AtomicBool::new(false);
/// How many such looks there have been since it last took a change.
static LOOKS: AtomicU32 = AtomicU32::new(0);

/// How long his brain is out of reach before the icon says so: a link that
/// drops and mends in a moment doesn't blink it. His page's sign over his
/// head keeps the same (src/avatar/adrift.ts; the wire fixture holds both
/// to it).
const ADRIFT_AFTER: Duration = Duration::from_secs(10);

/// How the brain Fritz runs stands while it isn't running, in Settings ›
/// Brain's words (src/shared/link.ts's `HOST_TITLES`).
pub(crate) fn host_title(h: Host) -> &'static str {
    match h {
        Host::Starting => "His brain is starting…",
        Host::Stopping => "His brain is stopping…",
        Host::Waiting => "His brain stopped",
        Host::Failed => "His brain isn't running",
    }
}

/// How the link stands, in the words Settings › Brain heads it with
/// (src/shared/link.ts's `connectionLines`; the fixture's
/// `linkTitleSamples` hold both to them).
pub(crate) fn link_title(s: &CompanionStatus, open: bool) -> &'static str {
    // The brain Fritz runs speaks first while it isn't running, as it
    // heads Settings › Brain.
    if let Some(h) = s.host {
        return host_title(h);
    }
    if s.link == Link::Unconfigured {
        return "He needs his brain's access code";
    }
    if !open {
        return "His window is closed";
    }
    match s.link {
        Link::Unconfigured | Link::Connecting => "Connecting…",
        Link::Online => "Connected",
        Link::Offline => match s.reason {
            Some(Reason::Full) => "His brain has all the desks it allows",
            Some(Reason::Quiet) => "His brain stopped answering",
            _ => "Can't reach his brain",
        },
        Link::Refused => match s.reason {
            Some(Reason::Token) => "His brain refused the access code",
            Some(Reason::Version) => "His brain speaks another version",
            _ => "His brain couldn't read his hello",
        },
    }
}

/// The tray icon's tooltip (plan 22, R4): his name and how his brain
/// stands, as Windows asks a notification icon's to be ("Program name:
/// status"), with his quiet and why (R16), the microphone off or an update
/// ready after.
pub(crate) fn tip(s: &CompanionStatus, open: bool, quiet: Option<&str>, muted: bool, update: bool) -> String {
    let mut t = format!("Mister Fritz: {}", link_title(s, open));
    if let Some(why) = quiet {
        t.push_str(" · ");
        t.push_str(why);
    }
    if muted {
        t.push_str(" · microphone off");
    }
    if update {
        t.push_str(" · update ready");
    }
    t
}

/// How his brain stands for the mark on his icon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reach {
    /// He has it; or nothing tries to reach it (no token yet, or his window
    /// is closed), which is no trouble.
    Fine,
    /// On its way, or being tried: the count since it was last out of reach
    /// neither starts nor stops, so trying again doesn't blink the mark.
    Between,
    /// Nothing answers, it refused him, or the brain Fritz runs stopped.
    Out,
}

pub(crate) fn reach(s: &CompanionStatus, open: bool) -> Reach {
    match s.host {
        Some(Host::Starting | Host::Stopping) => return Reach::Between,
        Some(Host::Waiting | Host::Failed) => return Reach::Out,
        None => {}
    }
    if !open {
        return Reach::Fine;
    }
    match s.link {
        Link::Online | Link::Unconfigured => Reach::Fine,
        Link::Connecting => Reach::Between,
        Link::Offline | Link::Refused => Reach::Out,
    }
}

/// Since when his brain has been out of reach, `r` being how it stands now.
pub(crate) fn out_since(was: Option<Instant>, r: Reach, now: Instant) -> Option<Instant> {
    match r {
        Reach::Fine => None,
        Reach::Between => was,
        Reach::Out => was.or(Some(now)),
    }
}

/// Whether the icon carries the mark: out of reach for `ADRIFT_AFTER`.
pub(crate) fn adrift(since: Option<Instant>, now: Instant) -> bool {
    since.is_some_and(|t| now.duration_since(t) >= ADRIFT_AFTER)
}

/// Every icon of his in one picture (art/build.py's `tray`): a row to a
/// state, a column to one of `SIZES`.
static ICONS: Image<'static> = tauri::include_image!("icons/tray.png");
/// 16 px times the screen's scale, 100% to 300%; build.py's `TRAY_SIZES`.
const SIZES: [u32; 7] = [16, 20, 24, 28, 32, 40, 48];

/// An icon of his, and what it says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Worn {
    /// One of `SIZES`.
    size: u32,
    /// He is hidden, or his window is closed: Show Fritz is in the menu.
    hidden: bool,
    /// The microphone is off.
    muted: bool,
    /// His brain has been out of reach for a while.
    adrift: bool,
}

/// The size drawn for a screen where Windows draws an icon `asked` px wide:
/// that one, or the next larger, which it shrinks.
fn drawn_for(asked: u32) -> u32 {
    SIZES.into_iter().find(|&s| s >= asked).unwrap_or(48)
}

/// `w`'s picture, `w.size` square: cut out of `ICONS`, with the mark if his
/// brain is away.
pub(crate) fn drawn(w: Worn) -> Vec<u8> {
    let (size, wide, tall) = (w.size as usize, ICONS.width() as usize, ICONS.height() as usize / 4);
    let left: u32 = SIZES.into_iter().take_while(|&s| s != w.size).sum();
    let top = tall * (usize::from(w.hidden) + 2 * usize::from(w.muted));
    let cut: Vec<u8> = (top..top + size)
        .flat_map(|row| &ICONS.rgba()[(row * wide + left as usize) * 4..][..size * 4])
        .copied()
        .collect();
    if w.adrift { marked(&cut, w.size, w.size) } else { cut }
}

/// The mark: the theme's --warning, which stands out on a dark taskbar, in
/// a ring dark enough to set it off from a light one and from his tie.
const DOT: [u8; 3] = [0xe9, 0xb1, 0x4c];
const RING: [u8; 3] = [0x0d, 0x0a, 0x16];

/// `rgba`, an icon `w` by `h`, with the mark in its lower right corner, its
/// size going with the icon's, so it stays legible at the 16 px Windows
/// draws a tray icon at.
pub(crate) fn marked(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut out = rgba.to_vec();
    let side = w.min(h) as f32;
    let (cx, cy) = (w as f32 - side * 0.29, h as f32 - side * 0.29);
    for (i, px) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        let far = (x as f32 + 0.5 - cx).hypot(y as f32 + 0.5 - cy);
        for (radius, colour) in [(side * 0.29, RING), (side * 0.2, DOT)] {
            // Its edge smoothed over a pixel, laid over what is there.
            let over = (radius - far + 0.5).clamp(0.0, 1.0);
            let under = f32::from(px[3]) / 255.0 * (1.0 - over);
            let alpha = over + under;
            if over > 0.0 {
                for (c, &new) in px.iter_mut().zip(&colour) {
                    *c = ((f32::from(new) * over + f32::from(*c) * under) / alpha).round() as u8;
                }
                px[3] = (alpha * 255.0).round() as u8;
            }
        }
    }
    out
}

/// Look at the mark (and the tooltip) again in `ADRIFT_AFTER`.
fn look_again(app: &AppHandle) {
    let h = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(ADRIFT_AFTER);
        retip(&h);
    });
}

/// How long until the look after `looks` of them: 10 s, then twice as long
/// each time, up to about five minutes.
fn next_look(looks: u32) -> Duration {
    ADRIFT_AFTER * (1 << looks.min(5))
}

/// Windows wouldn't change the icon or its tooltip: Explorer is restarting,
/// or was too busy at sign-in to take the icon at all, when it isn't there
/// to change and nothing else would ever add it (tray-icon waits for a
/// taskbar made anew). So it is added again in a while, which does nothing
/// to one that is there, and then set. Later, never at once: each call to an
/// Explorer that doesn't answer holds the main thread for seconds.
fn refused(app: &AppHandle) {
    if crate::quitting() || REFUSED.swap(true, Ordering::SeqCst) {
        return;
    }
    let wait = next_look(LOOKS.fetch_add(1, Ordering::SeqCst));
    let h = app.clone();
    std::thread::spawn(move || {
        std::thread::sleep(wait);
        let app = h.clone();
        let _ = h.run_on_main_thread(move || {
            REFUSED.store(false, Ordering::SeqCst);
            // Quit took it away for good.
            if crate::quitting() {
                return;
            }
            if let Some(tray) = app.tray_by_id(TRAY_ID) {
                let _ = tray.set_visible(true);
            }
            retip_here(&app, true);
        });
    });
}

/// Windows took a change to the icon, so it has it: the next refusal's looks
/// begin anew.
fn taken() {
    if LOOKS.swap(0, Ordering::SeqCst) > 0 {
        tracing::info!("Windows has the tray icon again");
    }
}

/// Have his icon say how things stand now, at the size the screen's scale
/// asks for. Main thread. The first time his brain is found out of reach,
/// looks again once the wait is over; and again if Windows wouldn't change
/// the icon (`refused`).
fn mark_here(app: &AppHandle, s: &CompanionStatus, open: bool) {
    let now = Instant::now();
    let since = {
        let mut out = OUT_SINCE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let was = *out;
        *out = out_since(was, reach(s, open), now);
        if was.is_none() && out.is_some() {
            look_again(app);
        }
        *out
    };
    let w = Worn {
        size: drawn_for(crate::windows_ext::small_icon()),
        hidden: !open || overlay_windows::status(app).parked,
        muted: settings::peek(|s| s.audio.muted),
        adrift: adrift(since, now),
    };
    let mut worn = WORN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if *worn == Some(w) {
        return;
    }
    let Some(tray) = app.tray_by_id(TRAY_ID) else {
        return;
    };
    match tray.set_icon(Some(Image::new_owned(drawn(w), w.size, w.size))) {
        Ok(()) => {
            *worn = Some(w);
            taken();
            tracing::info!(size = w.size, hidden = w.hidden, muted = w.muted, adrift = w.adrift, "the tray icon says how things stand");
        }
        Err(e) => {
            tracing::warn!(error = %e, "couldn't change the tray's icon");
            refused(app);
        }
    }
}

/// Whether his menu starts with how his brain stands (plan 22, R4): while
/// he isn't connected, or the brain Fritz runs isn't running. Connecting…
/// between tries keeps it, so a brain that can't be reached doesn't
/// rebuild the menu at every try.
pub(crate) fn down(s: &CompanionStatus) -> bool {
    s.link != Link::Online || s.host.is_some()
}

/// Whether the menu's second line restarts the brain Fritz runs, as
/// Settings › Brain's Restart does: it stopped, or failed.
pub(crate) fn restarts(s: &CompanionStatus) -> bool {
    matches!(s.host, Some(Host::Waiting | Host::Failed))
}

/// What the menu's second line says, and whether it can do anything: the
/// brain Fritz runs, stopped or failed, is restarted; one on its way needs
/// nothing; else Reconnect, with his window open to connect and a token
/// to connect with.
pub(crate) fn again(s: &CompanionStatus, open: bool) -> (&'static str, bool) {
    if restarts(s) {
        return (RESTART_LABEL, true);
    }
    (RECONNECT_LABEL, s.host.is_none() && open && s.link != Link::Unconfigured)
}

/// His window is there to connect: open, and not closing.
fn his_window_open(app: &AppHandle) -> bool {
    let o = overlay_windows::status(app);
    o.open && o.phase != PhaseName::Closing
}

/// How his brain stands, Reconnect and Settings › Brain…, built once and
/// held by every menu that starts with them (a rebuild spends ids).
struct LinkItems {
    line: MenuItem<Wry>,
    reconnect: MenuItem<Wry>,
    brain: MenuItem<Wry>,
    after: PredefinedMenuItem<Wry>,
}

fn build_link(app: &AppHandle) -> tauri::Result<LinkItems> {
    Ok(LinkItems {
        line: MenuItemBuilder::with_id(LINK, "Connecting…").enabled(false).build(app)?,
        reconnect: MenuItemBuilder::with_id(RECONNECT, RECONNECT_LABEL).build(app)?,
        brain: MenuItemBuilder::with_id(BRAIN, BRAIN_LABEL).build(app)?,
        after: PredefinedMenuItem::separator(app)?,
    })
}

/// Set the tooltip, the icon's mark and the menu's first lines, as things
/// stand now. The menu is rebuilt only when it starts, or stops, with his
/// brain's state.
pub fn retip(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || retip_here(&h, true));
}

/// From the watch that looks round once a second: another scale, or another
/// screen for the clock, wants the icon at another size. Only one of his
/// windows would hear of the first, and none of the second.
pub fn resized(app: &AppHandle) {
    if another_size(&SIZE, drawn_for(crate::windows_ext::small_icon())) {
        retip(app);
    }
}

/// Once for each change, even where Windows doesn't take the icon: that is
/// tried again by itself (`refused`).
fn another_size(last: &AtomicU32, now: u32) -> bool {
    last.swap(now, Ordering::SeqCst) != now
}

/// Main thread, so one tooltip can't overtake another. `may_rebuild` is
/// false when a rebuild has just run (`refresh`): one is enough.
fn retip_here(app: &AppHandle, may_rebuild: bool) {
    let s = crate::link_here();
    let open = his_window_open(app);
    let quiet = crate::quiet::words();
    let t = tip(&s, open, quiet.as_deref(), settings::peek(|s| s.audio.muted), crate::updates::offered().is_some());
    if let Some(link) = app.try_state::<LinkItems>() {
        if let Err(e) = link.line.set_text(link_title(&s, open)) {
            tracing::warn!(error = %e, "couldn't say in the tray's menu how his brain stands");
        }
        let (label, on) = again(&s, open);
        match link.reconnect.set_text(label).and_then(|()| link.reconnect.set_enabled(on)) {
            Ok(()) => RESTART_SAID.store(label == RESTART_LABEL, Ordering::SeqCst),
            Err(e) => tracing::warn!(error = %e, "couldn't set the tray's Reconnect"),
        }
    }
    if may_rebuild && down(&s) != DOWN.load(Ordering::SeqCst) {
        rebuild(app);
    }
    mark_here(app, &s, open);
    let mut last = TIP.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if *last == t {
        return;
    }
    if let Some(tray) = app.tray_by_id(TRAY_ID) {
        match tray.set_tooltip(Some(&t)) {
            Ok(()) => {
                *last = t;
                taken();
            }
            Err(e) => {
                tracing::warn!(error = %e, "couldn't set the tray's tooltip");
                refused(app);
            }
        }
    }
}

/// The Appearance submenu's choices, as Settings › Appearance names them:
/// (the setting's value, the item's id, its label).
const MOODS: [(&str, &str, &str); 3] = [
    ("ink", "appearance:mood:ink", "Ink + candle"),
    ("dusk", "appearance:mood:dusk", "Dusk violet"),
    ("midnight", "appearance:mood:midnight", "Midnight"),
];
const ACCENTS: [(&str, &str, &str); 3] = [
    ("brand", "appearance:accent:brand", "Brand accent"),
    ("abyssal", "appearance:accent:abyssal", "Abyssal accent"),
    ("ember", "appearance:accent:ember", "Ember accent"),
];
const THEMES: [(&str, &str, &str); 3] = [
    ("dark", "appearance:theme:dark", "Dark theme"),
    ("light", "appearance:theme:light", "Light theme"),
    ("system", "appearance:theme:system", "Same theme as Windows"),
];
/// (the level, the value a pick sets: the level's own, as Settings sets it,
/// the item's id, its label).
const MOTIONS: [(&str, f64, &str, &str); 3] = [
    ("functional", 0.0, "appearance:motion:functional", "Functional motion"),
    ("ambient", 0.6, "appearance:motion:ambient", "Ambient motion"),
    ("rich", 1.0, "appearance:motion:rich", "Rich motion"),
];

/// One check item in the Appearance submenu.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppearanceItem {
    pub id: &'static str,
    pub label: &'static str,
    pub checked: bool,
}

/// The Appearance submenu for `t`: the mood, the accent, the theme and the
/// motion level, each group checked where the theme stands.
pub fn appearance(t: &Theme) -> [Vec<AppearanceItem>; 4] {
    let pick = |group: &[(&'static str, &'static str, &'static str)], now: &str| {
        group
            .iter()
            .map(|&(value, id, label)| AppearanceItem { id, label, checked: value == now })
            .collect()
    };
    let level = settings::motion_level(t.motion);
    [
        pick(&MOODS, &t.mood),
        pick(&ACCENTS, &t.accent),
        pick(&THEMES, &t.theme),
        MOTIONS
            .iter()
            .map(|&(value, _, id, label)| AppearanceItem { id, label, checked: value == level })
            .collect(),
    ]
}

/// The setting a click on Appearance item `id` changes, and to what. `None`
/// for an id that isn't one of them.
pub fn appearance_change(id: &str) -> Option<(&'static str, Value)> {
    if let Some(&(value, ..)) = THEMES.iter().find(|t| t.1 == id) {
        return Some(("theme.theme", json!(value)));
    }
    if let Some(&(value, ..)) = MOODS.iter().find(|m| m.1 == id) {
        return Some(("theme.mood", json!(value)));
    }
    if let Some(&(value, ..)) = ACCENTS.iter().find(|a| a.1 == id) {
        return Some(("theme.accent", json!(value)));
    }
    MOTIONS
        .iter()
        .find(|m| m.2 == id)
        .map(|&(_, motion, ..)| ("theme.motion", json!(motion)))
}

/// Whether a change to setting `path` moves the menu's ticks: the theme's do.
pub fn follows(path: &str) -> bool {
    path == "theme" || path.starts_with("theme.")
}

/// Ask Fritz… and the separator after it, built once and held by every
/// rebuilt menu: a separator is a menu object with an id of its own too.
struct Ask {
    item: MenuItem<Wry>,
    after: PredefinedMenuItem<Wry>,
}

/// `label` with its key beside it, where Windows puts a menu's: after a tab.
fn keyed(label: &str, key: Option<&str>) -> String {
    key.map_or_else(|| label.to_owned(), |k| format!("{label}\t{}", hotkeys::shown(k)))
}

/// `label` with the key `action` has now, if it has one (plan 22, R7).
fn with_key(label: &str, action: &str) -> String {
    keyed(label, hotkeys::bound_now().remove(action).flatten().as_deref())
}

/// A key was changed: the menu says the new one.
pub fn rekey(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(ask) = h.try_state::<Ask>() {
            if let Err(e) = ask.item.set_text(with_key(ASK_LABEL, "prompt")) {
                tracing::warn!(error = %e, "couldn't put the new key in the tray's menu");
            }
        }
        rebuild(&h);
    });
}

fn build_ask(app: &AppHandle) -> tauri::Result<Ask> {
    Ok(Ask {
        item: MenuItemBuilder::with_id(ASK, with_key(ASK_LABEL, "prompt")).build(app)?,
        after: PredefinedMenuItem::separator(app)?,
    })
}

/// Never mind, built once, off, and held by every rebuilt menu: on and off
/// as his page says, never rebuilt for it.
struct Hush {
    item: MenuItem<Wry>,
}

fn build_hush(app: &AppHandle) -> tauri::Result<Hush> {
    Ok(Hush {
        item: MenuItemBuilder::with_id(NEVER_MIND, NEVER_MIND_LABEL)
            .enabled(false)
            .build(app)?,
    })
}

/// What he said…, built once and held by every rebuilt menu (plan 22, R3):
/// nothing about it changes.
struct Said {
    item: MenuItem<Wry>,
}

fn build_said(app: &AppHandle) -> tauri::Result<Said> {
    Ok(Said { item: MenuItemBuilder::with_id(SAID, SAID_LABEL).build(app)? })
}

/// Open his last picture, built once and held by every rebuilt menu (plan
/// 22, R33): off until Pictures › Mister Fritz is found to hold a picture
/// of his, which is looked for off the main thread, as the folder may be
/// large or far away (OneDrive's, or a share).
struct Picture {
    item: MenuItem<Wry>,
}

fn build_picture(app: &AppHandle) -> tauri::Result<Picture> {
    Ok(Picture { item: MenuItemBuilder::with_id(PICTURE, PICTURE_LABEL).enabled(false).build(app)? })
}

/// Open his last picture on (a picture is kept, or there is one) or off.
pub fn picture_kept(app: &AppHandle, on: bool) {
    if let Some(picture) = app.try_state::<Picture>() {
        if let Err(e) = picture.item.set_enabled(on) {
            tracing::warn!(error = %e, on, "couldn't turn the tray's Open his last picture on or off");
        }
    }
}

/// Never mind on (something to stop) or off.
pub fn stoppable(app: &AppHandle, on: bool) {
    if let Some(hush) = app.try_state::<Hush>() {
        if let Err(e) = hush.item.set_enabled(on) {
            tracing::warn!(error = %e, on, "couldn't turn the tray's Never mind on or off");
        }
    }
}

/// Microphone off, built once and held by every rebuilt menu.
struct Mute {
    item: CheckMenuItem<Wry>,
}

/// Move his cards…, beside Arrange Fritz… (plan 22, R27): built once and
/// held by every rebuilt menu, as Ask Fritz… is.
struct Cards {
    item: MenuItem<Wry>,
}

fn build_cards(app: &AppHandle) -> tauri::Result<Cards> {
    Ok(Cards { item: MenuItemBuilder::with_id(CARDS, CARDS_LABEL).build(app)? })
}

fn build_mute(app: &AppHandle) -> tauri::Result<Mute> {
    Ok(Mute {
        item: CheckMenuItemBuilder::with_id(MUTE, MUTE_LABEL)
            .checked(settings::get().audio.muted)
            .build(app)?,
    })
}

/// Quiet for an hour and Quiet until I say, built once and held by every
/// rebuilt menu: at most one is ticked, and the ticked one ends it.
struct Hushed {
    hour: CheckMenuItem<Wry>,
    said: CheckMenuItem<Wry>,
}

fn build_quiet(app: &AppHandle) -> tauri::Result<Hushed> {
    let (hour, said) = crate::quiet::ticks();
    Ok(Hushed {
        hour: CheckMenuItemBuilder::with_id(QUIET_HOUR, QUIET_HOUR_LABEL).checked(hour).build(app)?,
        said: CheckMenuItemBuilder::with_id(QUIET_SAID, QUIET_SAID_LABEL).checked(said).build(app)?,
    })
}

/// His quiet changed, or was chosen: its two ticks put where it stands, and
/// the tooltip said again.
pub(crate) fn quieted(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        if let Some(quiet) = h.try_state::<Hushed>() {
            let (hour, said) = crate::quiet::ticks();
            if let Err(e) = quiet.hour.set_checked(hour).and_then(|()| quiet.said.set_checked(said)) {
                tracing::warn!(error = %e, "couldn't tick the tray's Quiet");
            }
        }
        retip_here(&h, true);
    });
}

/// The Appearance submenu, built once, and its items by id.
struct Look {
    submenu: Submenu<Wry>,
    items: Vec<(&'static str, CheckMenuItem<Wry>)>,
}

fn build_look(app: &AppHandle) -> tauri::Result<Look> {
    let mut sub = SubmenuBuilder::new(app, "Appearance");
    let mut items = Vec::new();
    for (i, group) in appearance(&settings::get().theme).iter().enumerate() {
        if i > 0 {
            sub = sub.separator();
        }
        for item in group {
            let check = CheckMenuItemBuilder::with_id(item.id, item.label)
                .checked(item.checked)
                .build(app)?;
            sub = sub.item(&check);
            items.push((item.id, check));
        }
    }
    Ok(Look { submenu: sub.build()?, items })
}

/// Move the Appearance ticks to where the theme stands, in place: no menu
/// object is made. Logs what is ticked now, as the menu itself says.
pub fn retick(app: &AppHandle) {
    // The microphone may have been turned off or on.
    retip(app);
    let Some(look) = app.try_state::<Look>() else {
        return;
    };
    for item in appearance(&settings::get().theme).iter().flatten() {
        if let Some((_, check)) = look.items.iter().find(|(id, _)| *id == item.id) {
            if let Err(e) = check.set_checked(item.checked) {
                tracing::warn!(id = item.id, error = %e, "couldn't tick the tray's item");
            }
        }
    }
    let ticked: Vec<&str> = look
        .items
        .iter()
        .filter(|(_, c)| c.is_checked().unwrap_or(false))
        .map(|(id, _)| *id)
        .collect();
    tracing::info!(?ticked, "the tray's Appearance ticks follow the theme");
    if let Some(mute) = app.try_state::<Mute>() {
        let muted = settings::get().audio.muted;
        if let Err(e) = mute.item.set_checked(muted) {
            tracing::warn!(error = %e, "couldn't tick the tray's Microphone off");
        }
        tracing::info!(muted, "the tray's Microphone off follows the setting");
    }
}

/// The state-dependent items: (id, label) for Show / Hide, and for Arrange /
/// Lock when one is on offer. Arrange is only offered while he is on screen,
/// since the machine refuses it while he is hidden or gone.
pub fn items(
    open: bool,
    parked: bool,
    arranging: bool,
) -> (
    (&'static str, &'static str),
    Option<(&'static str, &'static str)>,
) {
    let shown = open && !parked;
    let show_hide = if shown {
        (HIDE, "Hide Fritz")
    } else {
        (SHOW, "Show Fritz")
    };
    let arrange = if arranging {
        Some((TRAY_LOCK_ID, TRAY_LOCK_LABEL))
    } else if shown {
        Some((ARRANGE, "Arrange Fritz…"))
    } else {
        None
    };
    (show_hide, arrange)
}

fn menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let status = overlay_windows::status(app);
    let ((sh_id, sh_label), arrange) =
        items(status.open, status.parked, overlay_windows::arranging(app));
    let mut m = MenuBuilder::new(app);
    // While he isn't connected, how his brain stands first, then Reconnect
    // and Settings › Brain… (R4): held, never built here.
    let down = down(&crate::link_here());
    if let Some(link) = app.try_state::<LinkItems>().filter(|_| down) {
        m = m.item(&link.line).item(&link.reconnect).item(&link.brain).item(&link.after);
    }
    DOWN.store(down, Ordering::SeqCst);
    // Ask Fritz…, then Never mind, and Ask's separator: the held ones,
    // never built here.
    if let Some(ask) = app.try_state::<Ask>() {
        m = m.item(&ask.item);
        if let Some(hush) = app.try_state::<Hush>() {
            m = m.item(&hush.item);
        }
        if let Some(said) = app.try_state::<Said>() {
            m = m.item(&said.item);
        }
        if let Some(picture) = app.try_state::<Picture>() {
            m = m.item(&picture.item);
        }
        m = m.item(&ask.after);
    }
    m = m.text(sh_id, with_key(sh_label, "park"));
    if let Some((id, label)) = arrange {
        m = m.text(id, with_key(label, "arrange"));
    }
    // The held Move his cards…, then Microphone off, never built here.
    if let Some(cards) = app.try_state::<Cards>() {
        m = m.item(&cards.item);
    }
    if let Some(mute) = app.try_state::<Mute>() {
        m = m.item(&mute.item);
    }
    // His quiet's two, held as it is.
    if let Some(quiet) = app.try_state::<Hushed>() {
        m = m.item(&quiet.hour).item(&quiet.said);
    }
    m = m.separator();
    // The one Appearance submenu: a menu dropped for the next only detaches
    // it (muda removes a child submenu before destroying its parent).
    if let Some(look) = app.try_state::<Look>() {
        m = m.item(&look.submenu);
    }
    if let Some((version, _)) = crate::updates::offered() {
        m = m.text(UPDATE, format!("Update to {version}…"));
    }
    let (id, label) = quit_item(crate::updates::at_quit().as_deref());
    m.text(SETTINGS, "Settings…").text(LOGS, "Open Fritz's logs").separator().text(id, label).build()
}

/// Quit, and the newer version that goes in as he does, if one would.
fn quit_item(update: Option<&str>) -> (&'static str, String) {
    match update {
        None => (QUIT, "Quit Mister Fritz".to_owned()),
        Some(version) => (QUIT_UPDATING, format!("Quit, and update to {version}")),
    }
}

pub fn build(app: &AppHandle) -> tauri::Result<()> {
    app.manage(build_ask(app)?);
    app.manage(build_hush(app)?);
    app.manage(build_said(app)?);
    app.manage(build_picture(app)?);
    let h = app.clone();
    std::thread::spawn(move || picture_kept(&h, crate::pictures::last().is_some()));
    app.manage(build_cards(app)?);
    app.manage(build_mute(app)?);
    app.manage(build_quiet(app)?);
    app.manage(build_look(app)?);
    app.manage(build_link(app)?);
    let held = menu(app)?;
    HMENU.store(held.hpopupmenu().unwrap_or(0), Ordering::SeqCst);
    // As he stands with nothing known yet; retip sets it right at once.
    let size = drawn_for(crate::windows_ext::small_icon());
    let plain = Worn { size, hidden: false, muted: false, adrift: false };
    TrayIconBuilder::with_id(TRAY_ID)
        .tooltip("Mister Fritz")
        .icon(Image::new_owned(drawn(plain), size, size))
        .menu(&held)
        .show_menu_on_left_click(true)
        .on_menu_event(on_menu)
        .build(app)?;
    retip(app);
    Ok(())
}

/// Rebuild the menu for the current state, on the main thread: inline
/// when already there, else posted. The tooltip follows too.
pub fn refresh(app: &AppHandle) {
    let h = app.clone();
    let _ = app.run_on_main_thread(move || {
        rebuild(&h);
        retip_here(&h, false);
    });
}

/// Main thread. While a menu of Fritz's is open the rebuild only marks
/// itself due, and runs once the menu has closed (popup.rs).
fn rebuild(app: &AppHandle) {
    if !crate::popup::may_rebuild() {
        tracing::debug!("the tray menu waits to be rebuilt: a menu of Fritz's is open");
        return;
    }
    let Some(tray) = app.tray_by_id(TRAY_ID) else {
        return;
    };
    match menu(app) {
        Ok(m) => {
            let held = m.hpopupmenu().unwrap_or(0);
            let _ = tray.set_menu(Some(m));
            HMENU.store(held, Ordering::SeqCst);
            // The first item's id is a held one's, the same at every rebuild.
            tracing::debug!("the tray menu was rebuilt (its first item's id {})", crate::windows_ext::menu_item_id(held, 0));
        }
        Err(e) => tracing::warn!(error = %e, "couldn't rebuild the tray menu"),
    }
}

/// The menu the tray holds now; 0 before the first.
pub fn hmenu() -> isize {
    HMENU.load(Ordering::SeqCst)
}

/// Take his icon away, from Quit, on the main thread: its menu does nothing
/// any more.
pub(crate) fn hide(app: &AppHandle) {
    if let Some(tray) = app.tray_by_id(TRAY_ID) {
        let _ = tray.set_visible(false);
    }
}

/// The tray's own hidden window (tray-icon's `tray_icon_app`), as an
/// integer; 0 when there is no tray. On the main thread it runs inline.
pub(crate) fn window(app: &AppHandle) -> isize {
    app.tray_by_id(TRAY_ID)
        .and_then(|t| t.with_inner_tray_icon(|i| i.window_handle() as isize).ok())
        .unwrap_or(0)
}

fn on_menu(app: &AppHandle, event: MenuEvent) {
    crate::logs::guard("tray menu", || on_menu_item(app, event.id().as_ref()));
}

/// Whether choosing `id` closes a prompt waiting for a click: every
/// choice but Ask Fritz…, which takes the keyboard into it. (A press on his
/// menu spares a waiting prompt so that its choice decides.)
fn closes_wait(id: &str) -> bool {
    id != ASK
}

fn on_menu_item(app: &AppHandle, id: &str) {
    if crate::quitting() {
        return;
    }
    if closes_wait(id) {
        let open = crate::prompt::waiting_open();
        if open != 0 {
            crate::prompt::close_later(app, crate::prompt::Why::Chose, open);
        }
    }
    match id {
        // The menu shows nothing that changes with the prompt: no rebuild.
        ASK => {
            crate::prompt::toggle(app, crate::prompt::Opener::Menu);
            return;
        }
        SHOW => crate::show_avatar(app),
        HIDE => {
            crate::tour_host::stop(app, crate::tour::Stop::Hide);
            crate::tips::hide(app);
        }
        ARRANGE => {
            crate::tour_host::stop(app, crate::tour::Stop::Arrange);
            if let Err(e) = overlay_windows::set_mode(app, ModeRequest::Arrange) {
                tracing::info!(error = %e, "arrange refused");
            }
        }
        TRAY_LOCK_ID => {
            let _ = overlay_windows::set_mode(app, ModeRequest::Locked);
        }
        // His page leaves off; nothing in the menu changes but its being on,
        // which his page says next: no rebuild.
        NEVER_MIND => {
            crate::tell_never_mind(app);
            return;
        }
        // Its window opens; nothing in the menu changes: no rebuild.
        SAID => {
            crate::said::open(app);
            return;
        }
        // Opened off this thread, as Windows may take a moment; if there is
        // none any more (the owner moved them), the item goes off.
        PICTURE => {
            let app = app.clone();
            std::thread::spawn(move || {
                if let Err(e) = crate::pictures::open_last() {
                    tracing::warn!(error = %e, "couldn't open his last picture");
                    picture_kept(&app, crate::pictures::last().is_some());
                }
            });
            return;
        }
        CARDS => {
            crate::show_control_at(app, "layout");
            return;
        }
        // The other of what its tick showed, which is the setting; the tick
        // is put back where the setting says once it has changed. Nothing
        // else in the menu follows it: no rebuild.
        MUTE => {
            crate::set_muted(app, !settings::get().audio.muted);
            return;
        }
        // Each on, or off if it is what is on; both ticks put back where
        // his quiet stands once it has changed: no rebuild.
        QUIET_HOUR => {
            crate::quiet::choose(app, crate::quiet::Pick::Hour);
            return;
        }
        QUIET_SAID => {
            crate::quiet::choose(app, crate::quiet::Pick::Said);
            return;
        }
        // His page asks for its config again and connects anew, as
        // Settings › Brain's Reconnect: what it reports says how it went.
        // The brain Fritz runs, stopped or failed, is restarted instead,
        // when that is what the item said.
        RECONNECT => {
            if RESTART_SAID.load(Ordering::SeqCst) {
                if let Err(e) = crate::brain_host::restart() {
                    tracing::warn!(error = %e, "couldn't restart his brain from the tray");
                }
            } else {
                crate::reconnect(app);
            }
            return;
        }
        BRAIN => {
            crate::show_control_at(app, "brain");
            return;
        }
        // About has the buttons: nothing is fetched or put in from here.
        UPDATE => crate::show_control_at(app, "about-updates"),
        SETTINGS => crate::show_control(app),
        LOGS => {
            let _ = std::process::Command::new("explorer")
                .arg(crate::settings::app_dir())
                .spawn();
        }
        QUIT => crate::quit(app, false),
        QUIT_UPDATING => crate::quit(app, true),
        _ => {
            if let Some((path, value)) = appearance_change(id) {
                if let Err(e) = crate::change_setting(app, path, value) {
                    tracing::warn!(path, error = %e, "the tray's change was refused");
                }
                // A check item ticks or unticks itself when clicked: put
                // every tick where the settings say, whatever the click did.
                retick(app);
                return;
            }
        }
    }
    refresh(app);
}

#[cfg(test)]
mod tests {
    use super::{
        adrift, again, appearance, appearance_change, down, follows, host_title, items, link_title, marked, out_since,
        drawn, drawn_for, reach, restarts, tip, Reach, ACCENTS, ADRIFT_AFTER, ARRANGE, DOT, ICONS, RING, SIZES, Worn, ASK, ASK_LABEL, BRAIN, BRAIN_LABEL, CARDS, CARDS_LABEL, HIDE, THEMES, LINK, LOGS, MOODS, MOTIONS, MUTE, MUTE_LABEL, QUIET_HOUR, QUIET_HOUR_LABEL, QUIET_SAID, QUIET_SAID_LABEL,
        NEVER_MIND, NEVER_MIND_LABEL, PICTURE, PICTURE_LABEL, QUIT, QUIT_UPDATING, RECONNECT, RECONNECT_LABEL, quit_item, RESTART_LABEL, SAID,
        SAID_LABEL, SETTINGS, SHOW, TRAY_ID, UPDATE,
    };
    use crate::companion::{CompanionStatus, Host, Link, Reason};
    use crate::overlay_machine::{TRAY_LOCK_ID, TRAY_LOCK_LABEL};
    use crate::settings::{self, Theme};
    use serde_json::{json, Value};

    #[test]
    fn the_menu_says_what_a_click_does() {
        assert_eq!(items(true, false, false).0, (HIDE, "Hide Fritz"));
        assert_eq!(items(true, true, false).0, (SHOW, "Show Fritz"));
        // Closed (Alt+F4, or the watchdog): Show unparks and reopens him.
        assert_eq!(items(false, false, false).0, (SHOW, "Show Fritz"));
        assert_eq!(items(false, true, false).0, (SHOW, "Show Fritz"));
    }

    /// Arrange only while he is on screen (the machine refuses it otherwise);
    /// Lock whenever arranging.
    #[test]
    fn arrange_is_offered_only_when_it_would_work() {
        assert_eq!(items(true, false, false).1.map(|i| i.0), Some(ARRANGE));
        assert_eq!(items(true, true, false).1, None, "hidden");
        assert_eq!(items(false, false, false).1, None, "closed");
        assert_eq!(
            items(true, false, true).1,
            Some((TRAY_LOCK_ID, TRAY_LOCK_LABEL))
        );
    }

    fn theme(theme: &str, mood: &str, accent: &str, motion: f32) -> Theme {
        Theme {
            theme: theme.into(),
            mood: mood.into(),
            accent: accent.into(),
            motion,
            ..Theme::default()
        }
    }

    fn checked(group: &[super::AppearanceItem]) -> Vec<&'static str> {
        group.iter().filter(|i| i.checked).map(|i| i.id).collect()
    }

    /// The submenu offers exactly what the settings accept: every mood and
    /// accent and theme.
    #[test]
    fn appearance_offers_what_the_settings_accept() {
        let offered = |group: &[(&'static str, &'static str, &'static str)]| {
            let mut v: Vec<&str> = group.iter().map(|g| g.0).collect();
            v.sort_unstable();
            v
        };
        let sorted = |group: &[&'static str]| {
            let mut v = group.to_vec();
            v.sort_unstable();
            v
        };
        assert_eq!(offered(&MOODS), sorted(&settings::MOODS));
        assert_eq!(offered(&ACCENTS), sorted(&settings::ACCENTS));
        assert_eq!(offered(&THEMES), sorted(&settings::THEMES));
    }

    /// Each group ticks exactly the one the theme is on, for every value the
    /// settings accept, and the motion group the level `theme.motion` stands
    /// for (the fixture's snap rows, which theme.test.ts holds the pages to).
    #[test]
    fn appearance_ticks_where_the_theme_stands() {
        for mood in settings::MOODS {
            for accent in settings::ACCENTS {
                for th in settings::THEMES {
                    let t = theme(th, mood, accent, 0.6);
                    let [moods, accents, themes, motions] = appearance(&t);
                    assert_eq!(checked(&moods), [format!("appearance:mood:{mood}")]);
                    assert_eq!(checked(&accents), [format!("appearance:accent:{accent}")]);
                    assert_eq!(checked(&themes), [format!("appearance:theme:{th}")]);
                    assert_eq!(checked(&motions), ["appearance:motion:ambient"]);
                }
            }
        }
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        for row in fixture["motionSnap"].as_array().unwrap() {
            let m = row[0].as_f64().unwrap() as f32;
            let t = theme("dark", "ink", "brand", m);
            let want = format!("appearance:motion:{}", row[1].as_str().unwrap());
            assert_eq!(checked(&appearance(&t)[3]), [want.as_str()], "{m}");
        }
        // Every pick is one the settings take.
        for item in appearance(&Theme::default()).iter().flatten() {
            let (path, value) = appearance_change(item.id).unwrap();
            settings::with_value(&settings::Settings::default(), path, value)
                .unwrap_or_else(|e| panic!("{}: {e}", item.id));
        }
    }

    /// A click sets what it names; a motion item sets its level's own
    /// value, as Settings does.
    #[test]
    fn a_click_changes_what_it_says() {
        for (path, group) in [("theme.mood", MOODS), ("theme.accent", ACCENTS), ("theme.theme", THEMES)] {
            for (value, id, _) in group {
                assert_eq!(appearance_change(id), Some((path, json!(value))));
            }
        }
        let fixture: Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let levels = fixture["motionLevels"].as_object().unwrap();
        assert_eq!(levels.len(), MOTIONS.len());
        for (level, _, id, _) in MOTIONS {
            let (path, value) = appearance_change(id).unwrap();
            assert_eq!(path, "theme.motion");
            assert_eq!(value.as_f64(), levels[level].as_f64(), "{level}");
            // and that value is the level it says
            let m = levels[level].as_f64().unwrap() as f32;
            assert_eq!(settings::motion_level(m), level);
        }
        for other in ["", "appearance:", "appearance:mood:violet", "appearance:light:x", SHOW, QUIT] {
            assert_eq!(appearance_change(other), None, "{other}");
        }
    }

    /// Every id in the menu is its own: no Appearance id is taken for
    /// another item, or another's for one of them.
    #[test]
    fn every_menu_id_is_unique() {
        let mut ids: Vec<&str> = vec![ASK, SHOW, HIDE, ARRANGE, TRAY_LOCK_ID, CARDS, NEVER_MIND, SAID, PICTURE, MUTE, QUIET_HOUR, QUIET_SAID, UPDATE, SETTINGS, LOGS, QUIT, QUIT_UPDATING, TRAY_ID];
        ids.extend(appearance(&Theme::default()).iter().flatten().map(|i| i.id));
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n, "{ids:?}");
        let labels: Vec<&str> = appearance(&Theme::default()).iter().flatten().map(|i| i.label).collect();
        let mut unique = labels.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), labels.len(), "{labels:?}");
    }

    /// *Update to …* is there while there is one, and only shows About,
    /// where the buttons are.
    #[test]
    fn a_newer_version_is_offered_and_chosen_in_about() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(code.contains("if let Some((version, _)) = crate::updates::offered() {\n        m = m.text(UPDATE, format!(\"Update to {version}…\"));\n    }"));
        assert!(code.contains("        UPDATE => crate::show_control_at(app, \"about-updates\"),\n"));
        // Wherever the tray goes is a place the window has.
        for at in code.split("show_control_at(app, \"").skip(1).map(|s| s.split('"').next().unwrap()) {
            assert!(crate::CONTROL_SECTIONS.contains(&at) || crate::CONTROL_ANCHORS.contains(&at), "{at}");
        }
        assert!(crate::CONTROL_SECTIONS.contains(&"about"));
        assert!(!code.contains("updates::get"));
    }

    /// Quit says so when it would put a newer version in, and does.
    #[test]
    fn quit_says_when_it_updates_him() {
        assert_eq!(quit_item(None), (QUIT, "Quit Mister Fritz".to_owned()));
        assert_eq!(quit_item(Some("0.11.0")), (QUIT_UPDATING, "Quit, and update to 0.11.0".to_owned()));
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        assert!(code.contains("    let (id, label) = quit_item(crate::updates::at_quit().as_deref());\n"));
        assert!(code.contains(".separator().text(id, label).build()"));
        assert!(code.contains("        QUIT => crate::quit(app, false),\n        QUIT_UPDATING => crate::quit(app, true),\n"));
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        assert!(lib.contains("fn quit(app: &AppHandle, updating: bool) {\n    let last = if updating { Some(Box::new(updates::quitting) as Last) } else { updates::standing_down().map("));
        assert!(lib.contains("    leave(app, \"quit from the tray\", last);\n}"));
        assert!(lib.contains("    if path == updates::ON_QUIT {\n        tray::refresh(app);\n    }"), "the setting changes it at once");
    }

    /// A rebuild runs on the main thread, and checks for an open menu first.
    #[test]
    fn a_rebuild_checks_for_an_open_menu_first() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let at = src.find("pub fn refresh(").unwrap();
        let refresh = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(refresh.contains("run_on_main_thread(move || {\n        rebuild(&h);"), "{refresh}");
        let at = src.find("fn rebuild(").unwrap();
        let rebuild = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let first = rebuild[rebuild.find('{').unwrap() + 1..].trim_start();
        assert!(
            first.starts_with("if !crate::popup::may_rebuild() {\n        tracing::debug!(\"the tray menu waits to be rebuilt: a menu of Fritz's is open\");\n        return;\n    }"),
            "{first}"
        );
        assert!(rebuild.find("HMENU.store(held").unwrap() > rebuild.find("tray.set_menu(Some(m))").unwrap());
    }

    /// The keys shown beside Ask, Show or Hide, and Arrange (plan 22, R7):
    /// as Windows holds them, after a tab, and none where there is none; a
    /// changed one is put in on the main thread, Ask's own item kept.
    #[test]
    fn a_key_is_beside_its_item() {
        assert_eq!(super::keyed(ASK_LABEL, Some("Ctrl+Alt+F")), "Ask Fritz…\tCtrl+Alt+F");
        assert_eq!(super::keyed("Hide Fritz", Some("Super+F9")), "Hide Fritz\tWin+F9");
        assert_eq!(super::keyed("Hide Fritz", None), "Hide Fritz");
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let at = src.find("pub fn rekey(").unwrap();
        let rekey = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(rekey.contains("app.run_on_main_thread(move || {"), "{rekey}");
        assert!(rekey.find("ask.item.set_text(with_key(ASK_LABEL, \"prompt\"))").unwrap() < rekey.find("rebuild(&h);").unwrap(), "{rekey}");
        let lib = include_str!("lib.rs").replace("\r\n", "\n");
        let set = &lib[lib.find("async fn set_hotkey(").unwrap()..];
        let set = &set[..set.find("\n}\n").unwrap()];
        assert!(set.find("hotkeys::rebind(").unwrap() < set.find("tray::rekey(&app);").unwrap(), "once the new one is held");
        let (keys, tray) = (lib.find("            hotkeys::register(&handle").unwrap(), lib.find("            tray::build(&handle)?;").unwrap());
        assert!(keys < tray, "held before the menu first names them");
    }

    /// Ask Fritz… and its separator are built once, at the tray's build,
    /// and every menu holds those two, first (after how his brain stands,
    /// while he isn't connected): a rebuild spends no id on them.
    #[test]
    fn ask_is_built_once_and_held_first() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        for built in ["MenuItemBuilder::with_id(ASK, with_key(ASK_LABEL, \"prompt\"))", "PredefinedMenuItem::separator(app)"] {
            assert!(body("fn build_ask(").contains(built), "{built} in build_ask");
        }
        assert_eq!(code.matches("MenuItemBuilder::with_id(ASK").count(), 1);
        // The other held separator is under how his brain stands (R4).
        assert_eq!(code.matches("PredefinedMenuItem::separator(app)").count(), 2);
        assert!(body("fn build_link(").contains("after: PredefinedMenuItem::separator(app)?,"));
        // Its id and label nowhere else: no other builder makes another.
        let words = |w: &str| {
            code.match_indices(w)
                .filter(|&(i, _)| {
                    let after = code[i + w.len()..].chars().next().unwrap_or(' ');
                    let before = code[..i].chars().next_back().unwrap_or(' ');
                    !(after.is_alphanumeric() || after == '_' || before.is_alphanumeric() || before == '_')
                })
                .count()
        };
        assert_eq!(words("ASK"), 4, "its const, build_ask, closes_wait, and the click's arm");
        assert_eq!(words("ASK_LABEL"), 3, "its const, build_ask, and its new key");
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&ask.item);").expect("held, appended");
        let after = menu.find("m = m.item(&ask.after);").expect("its separator, held");
        assert!(held < after && after < menu.find("m = m.text(sh_id, with_key(sh_label, \"park\"));").unwrap(), "first");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_ask(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        assert_eq!(code.matches("build_ask(").count(), 2, "its definition, and the one call, in build");
        assert_eq!(ASK_LABEL, "Ask Fritz…");
    }

    /// A click on it opens the prompt from his menu, and rebuilds nothing;
    /// any other choice first closes a prompt waiting for a click.
    #[test]
    fn ask_opens_the_prompt_and_never_rebuilds() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let at = src.find("fn on_menu_item(").unwrap();
        let f = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(f.contains("        ASK => {\n            crate::prompt::toggle(app, crate::prompt::Opener::Menu);\n            return;\n        }"));
        let close = f
            .find("    if closes_wait(id) {\n        let open = crate::prompt::waiting_open();\n        if open != 0 {\n            crate::prompt::close_later(app, crate::prompt::Why::Chose, open);\n        }\n    }")
            .expect("a choice closes a waiting prompt");
        assert!(close < f.find("    match id {").unwrap(), "before the choice runs");
        assert!(!super::closes_wait(ASK));
        for other in [SHOW, HIDE, ARRANGE, TRAY_LOCK_ID, SETTINGS, LOGS, QUIT, QUIT_UPDATING, THEMES[0].1, MOODS[0].1] {
            assert!(super::closes_wait(other), "{other}");
        }
    }

    /// Never mind is built once, off, at the tray's build, and held by every
    /// menu between Ask Fritz… and its separator; only `stoppable` turns it
    /// on or off, and a click on it tells his page, rebuilding nothing.
    #[test]
    fn never_mind_is_built_once_off_and_held_under_ask() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        let built = "MenuItemBuilder::with_id(NEVER_MIND, NEVER_MIND_LABEL)\n            .enabled(false)";
        assert_eq!(code.matches("MenuItemBuilder::with_id(NEVER_MIND").count(), 1);
        assert!(body("fn build_hush(").contains(built));
        assert_eq!(code.matches("build_hush(").count(), 2, "its definition, and the one call, in build");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_hush(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&hush.item);").expect("held, appended");
        assert!(menu.find("m = m.item(&ask.item);").unwrap() < held, "after Ask Fritz…");
        assert!(held < menu.find("m = m.item(&ask.after);").unwrap(), "before its separator");
        assert_eq!(code.matches("hush.item.set_enabled(").count(), 1, "only stoppable turns it on or off");
        assert!(body("pub fn stoppable(").contains("hush.item.set_enabled(on)"));
        let at = src.find("fn on_menu_item(").unwrap();
        let f = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(f.contains("        NEVER_MIND => {\n            crate::tell_never_mind(app);\n            return;\n        }"), "{f}");
        assert!(super::closes_wait(NEVER_MIND));
        assert_eq!(NEVER_MIND_LABEL, "Never mind");
    }

    /// What he said… is built once, at the tray's build, and held by every
    /// menu after Never mind, before Ask's separator; a click on it opens
    /// its window and rebuilds nothing.
    #[test]
    fn what_he_said_is_built_once_and_held_under_never_mind() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        assert_eq!(code.matches("MenuItemBuilder::with_id(SAID").count(), 1);
        assert!(body("fn build_said(").contains("MenuItemBuilder::with_id(SAID, SAID_LABEL).build(app)?"));
        assert_eq!(code.matches("build_said(").count(), 2, "its definition, and the one call, in build");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_said(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&said.item);").expect("held, appended");
        assert!(menu.find("m = m.item(&hush.item);").unwrap() < held, "after Never mind");
        assert!(held < menu.find("m = m.item(&ask.after);").unwrap(), "before Ask's separator");
        let at = src.find("fn on_menu_item(").unwrap();
        let f = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(f.contains("        SAID => {\n            crate::said::open(app);\n            return;\n        }"), "{f}");
        assert!(super::closes_wait(SAID), "a choice: a prompt waiting for a click closes");
        assert_eq!(SAID_LABEL, "What he said…");
    }

    /// Open his last picture (plan 22, R33) is built once, off, and turned
    /// on off the main thread if there is a picture; held after What he
    /// said…; a click opens it off the menu's thread, rebuilds nothing, and
    /// turns it off if there is none any more.
    #[test]
    fn open_his_last_picture_is_built_once_and_held_under_what_he_said() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        assert_eq!(code.matches("MenuItemBuilder::with_id(PICTURE").count(), 1);
        assert!(body("fn build_picture(").contains("MenuItemBuilder::with_id(PICTURE, PICTURE_LABEL).enabled(false).build(app)?"));
        assert_eq!(code.matches("build_picture(").count(), 2, "its definition, and the one call, in build");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_picture(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        let looked = build
            .find("app.manage(build_picture(app)?);\n    let h = app.clone();\n    std::thread::spawn(move || picture_kept(&h, crate::pictures::last().is_some()));")
            .expect("looked for off the main thread, once it is held");
        assert!(looked < build.find("let held = menu(app)?;").unwrap());
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&picture.item);").expect("held, appended");
        assert!(menu.find("m = m.item(&said.item);").unwrap() < held, "after What he said…");
        assert!(held < menu.find("m = m.item(&ask.after);").unwrap(), "before Ask's separator");
        assert!(body("pub fn picture_kept(").contains("picture.item.set_enabled(on)"));
        let at = src.find("fn on_menu_item(").unwrap();
        let f = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let arm = &f[f.find("        PICTURE => {").expect("its arm")..];
        let arm = &arm[..arm.find("\n        }\n").unwrap()];
        assert!(arm.contains("std::thread::spawn(move || {\n                if let Err(e) = crate::pictures::open_last() {"), "{arm}");
        assert!(arm.contains("picture_kept(&app, crate::pictures::last().is_some());"), "{arm}");
        assert!(arm.trim_end().ends_with("return;"), "no rebuild: {arm}");
        assert!(super::closes_wait(PICTURE));
        assert_eq!(PICTURE_LABEL, "Open his last picture");
    }

    /// The link as the shell would tell it.
    fn link(link: Link, reason: Option<Reason>, host: Option<Host>) -> CompanionStatus {
        CompanionStatus { link, reason, host, ..CompanionStatus::before_any_report(true) }
    }

    /// The tooltip says how his brain stands in Settings › Brain's words
    /// (plan 22, R4), then the microphone off and an update ready. The
    /// fixture's table holds the words to every window's (vitest reads it
    /// against src/shared/link.ts).
    #[test]
    fn the_tooltip_says_how_his_brain_stands() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let rows = fixture["linkTitleSamples"].as_array().unwrap();
        assert!(rows.len() > 15);
        let mut seen = std::collections::BTreeSet::new();
        for row in rows {
            let s = CompanionStatus {
                link: serde_json::from_value(row["link"].clone()).unwrap(),
                reason: serde_json::from_value(row["reason"].clone()).unwrap(),
                host: serde_json::from_value(row["host"].clone()).unwrap(),
                ..CompanionStatus::before_any_report(true)
            };
            let title = link_title(&s, row["open"].as_bool().unwrap());
            assert_eq!(title, row["title"].as_str().unwrap(), "{row}");
            seen.insert(title);
        }
        // Every word either side has is in the table, and both sides have
        // the same words for the brain Fritz runs (vitest holds the page's
        // HOST_WORDS to the fixture's hostWords).
        let every = [Host::Starting, Host::Stopping, Host::Waiting, Host::Failed];
        for h in every {
            // A new state fails to build here until it is listed.
            match h {
                Host::Starting | Host::Stopping | Host::Waiting | Host::Failed => {}
            }
            assert!(seen.contains(host_title(h)), "{h:?}");
        }
        let words: Vec<Value> = every.iter().map(|h| serde_json::to_value(h).unwrap()).collect();
        assert_eq!(&Value::Array(words), &fixture["hostWords"]);
        assert_eq!(seen.len(), 14, "{seen:?}");
        let online = link(Link::Online, None, None);
        assert_eq!(tip(&online, true, None, false, false), "Mister Fritz: Connected");
        assert_eq!(tip(&online, true, None, true, false), "Mister Fritz: Connected · microphone off");
        assert_eq!(tip(&online, true, None, false, true), "Mister Fritz: Connected · update ready");
        assert_eq!(tip(&online, true, None, true, true), "Mister Fritz: Connected · microphone off · update ready");
        let quiet = Some("quiet until 4:05 PM");
        assert_eq!(tip(&online, true, quiet, false, false), "Mister Fritz: Connected · quiet until 4:05 PM");
        assert_eq!(tip(&online, true, quiet, true, true), "Mister Fritz: Connected · quiet until 4:05 PM · microphone off · update ready");
        let far = link(Link::Offline, Some(Reason::Unreachable), None);
        assert_eq!(tip(&far, true, None, true, true), "Mister Fritz: Can't reach his brain · microphone off · update ready");
        // Windows cuts a notification icon's tooltip at 127 characters.
        for t in &seen {
            for why in crate::quiet::every_word() {
                assert!(format!("Mister Fritz: {t} · {why} · microphone off · update ready").chars().count() < 128, "{t} · {why}");
            }
        }
    }

    /// Out of reach is what a person might have to mend. On its way, or
    /// being tried again, it is as it was; and he may have no window, or no
    /// token yet, without anything being wrong.
    #[test]
    fn his_icon_is_marked_once_his_brain_is_out_of_reach_a_while() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(fixture["adriftAfterMs"], json!(ADRIFT_AFTER.as_millis() as u64), "his page's sign waits as long");
        for (l, r) in [
            (Link::Online, Reach::Fine),
            (Link::Unconfigured, Reach::Fine),
            (Link::Connecting, Reach::Between),
            (Link::Offline, Reach::Out),
            (Link::Refused, Reach::Out),
        ] {
            assert_eq!(reach(&link(l, None, None), true), r, "{l:?}");
            assert_eq!(reach(&link(l, None, None), false), Reach::Fine, "his window closed: {l:?}");
            for (h, r) in [
                (Host::Starting, Reach::Between),
                (Host::Stopping, Reach::Between),
                (Host::Waiting, Reach::Out),
                (Host::Failed, Reach::Out),
            ] {
                for open in [true, false] {
                    assert_eq!(reach(&link(l, None, Some(h)), open), r, "{l:?} {h:?} {open}");
                }
            }
        }
        let t0 = std::time::Instant::now();
        let ms = std::time::Duration::from_millis;
        let since = out_since(None, Reach::Out, t0);
        assert_eq!(since, Some(t0));
        assert!(!adrift(since, t0) && !adrift(since, t0 + ADRIFT_AFTER - ms(1)));
        assert!(adrift(since, t0 + ADRIFT_AFTER));
        // Counted from the first, through every try.
        assert_eq!(out_since(since, Reach::Between, t0 + ms(900)), since);
        assert_eq!(out_since(since, Reach::Out, t0 + ms(2000)), since);
        // Mended: nothing, and the next time counts anew.
        assert_eq!(out_since(since, Reach::Fine, t0 + ms(3000)), None);
        assert_eq!(out_since(None, Reach::Out, t0 + ms(4000)), Some(t0 + ms(4000)));
        // The brain he runs, on its way at start, is no trouble however long.
        assert_eq!(out_since(None, Reach::Between, t0), None);
        assert!(!adrift(None, t0 + ADRIFT_AFTER * 9));
        // Set beside the tooltip, on the main thread, and looked at again
        // once the wait is over.
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let body = |sig: &str| {
            let at = src.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &src[at..at + src[at..].find("\n}\n").unwrap()]
        };
        let here = body("fn retip_here(");
        assert!(here.find("mark_here(app, &s, open);").unwrap() < here.find("if *last == t {").unwrap(), "{here}");
        let mark = body("fn mark_here(");
        assert!(mark.contains("*out = out_since(was, reach(s, open), now);"), "{mark}");
        assert!(mark.contains("if was.is_none() && out.is_some() {\n            look_again(app);"), "{mark}");
        assert!(body("fn look_again(").contains("std::thread::sleep(ADRIFT_AFTER);\n        retip(&h);"));
        assert!(mark.contains("        adrift: adrift(since, now),\n"), "{mark}");
        assert!(mark.contains("match tray.set_icon(Some(Image::new_owned(drawn(w), w.size, w.size))) {"), "{mark}");
        // Windows may refuse it, and nothing else may ask: tried again.
        assert!(mark.contains("couldn't change the tray's icon\");\n            refused(app);"), "{mark}");
        assert!(mark.contains("if *worn == Some(w) {\n        return;\n    }"), "only when it changes: {mark}");
        assert!(mark.contains("Ok(()) => {\n            *worn = Some(w);"), "once it is so: {mark}");
    }

    /// His icon says he is hidden when the menu offers to show him, and that
    /// the microphone is off, at the size the screen asks for; and a change
    /// of any of them is told to it.
    #[test]
    fn his_icon_says_how_things_stand() {
        // The art kit's sizes, and its picture whole.
        let kit = include_str!("../../../art/build.py").replace("\r\n", "\n");
        assert!(kit.contains(&format!("TRAY_SIZES = {SIZES:?}").replace('[', "(").replace(']', ")")));
        assert_eq!((ICONS.width(), ICONS.height()), (SIZES.iter().sum(), 4 * 48));
        assert!(kit.contains(r#"TRAY_STATES = (("", False, False), ("hidden", True, False), ("muted", False, True), ("both", True, True))"#));
        for (asked, one) in [(16, 16), (17, 20), (20, 20), (28, 28), (36, 40), (48, 48), (64, 48), (0, 16)] {
            assert_eq!(drawn_for(asked), one, "{asked}");
        }
        for size in SIZES {
            let at = |hidden, muted, adrift| drawn(Worn { size, hidden, muted, adrift });
            let all = [at(false, false, false), at(true, false, false), at(false, true, false), at(true, true, false), at(false, false, true)];
            for (i, one) in all.iter().enumerate() {
                assert_eq!(one.len(), (size * size * 4) as usize);
                assert!(all.iter().skip(i + 1).all(|other| other != one), "{size}");
            }
            // White or the tile's own colour, by its green: on his tie, just
            // right of the middle, and in the middle, where the stroke goes.
            let white = |p: &[u8], right: u32| p[((size / 2 * size + size / 2 + right) * 4 + 1) as usize] > 180;
            let tie = size * 3 / 20;
            assert!(white(&all[0], tie) && !white(&all[1], tie), "{size}: no tie while he is hidden");
            assert!(white(&all[3], 0) && !white(&all[1], 0) && !white(&all[3], tie), "{size}: the stroke");
            // Its left and right are the tile's, not the next icon's.
            assert_eq!(all[0][((size / 2 * size) * 4 + 3) as usize], 255);
            assert_eq!(all[0][((size / 2 * size + size - 1) * 4 + 3) as usize], 255);
            assert_eq!(all[4], marked(&all[0], size, size));
        }
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let body = |src: &str, sig: &str| {
            let at = src.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            src[at..at + src[at..].find("\n}\n").unwrap()].to_owned()
        };
        let mark = body(&src, "fn mark_here(");
        assert!(mark.contains("size: drawn_for(crate::windows_ext::small_icon()),"), "{mark}");
        assert!(mark.contains("hidden: !open || overlay_windows::status(app).parked,"), "{mark}");
        assert!(mark.contains("muted: settings::peek(|s| s.audio.muted),"), "{mark}");
        assert!(body(&src, "pub fn retick(").contains("retip(app);"), "the microphone");
        assert!(body(&src, "pub fn refresh(").contains("retip_here(&h, false);"), "hidden and shown");
        // And of the scale of the screen the clock is on, whichever that is.
        let last = super::AtomicU32::new(0);
        assert_eq!([24, 24, 16, 16, 24].map(|now| super::another_size(&last, now)), [true, false, true, false, true]);
        assert!(body(&src, "pub fn resized(").contains("if another_size(&SIZE, drawn_for(crate::windows_ext::small_icon())) {\n        retip(app);"));
        let watch = include_str!("cover.rs").replace("\r\n", "\n");
        let every = &watch[watch.find("thread::sleep(EVERY);").unwrap()..];
        assert!(every.find("crate::tray::resized(&app);").unwrap() < every.find("if !status.open {").unwrap(), "hidden or not");
    }

    /// An icon Windows didn't take (Explorer too busy at sign-in, say) is
    /// added again until its tooltip is taken: one look at a time, further
    /// and further apart, never in the call that failed, and never once he
    /// has quit and taken it away.
    #[test]
    fn an_icon_windows_did_not_take_is_added_again() {
        let secs: Vec<u64> = (0..8).map(|n| super::next_look(n).as_secs()).collect();
        assert_eq!(secs, [10, 20, 40, 80, 160, 320, 320, 320]);
        assert_eq!(super::next_look(u32::MAX).as_secs(), 320);
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        let tip = body("fn retip_here(");
        assert!(tip.contains("Ok(()) => {\n                *last = t;\n                taken();"), "{tip}");
        assert!(body("fn mark_here(").contains("*worn = Some(w);\n            taken();"));
        assert!(body("fn taken(").contains("LOOKS.swap(0, Ordering::SeqCst)"));
        assert!(tip.contains("couldn't set the tray's tooltip\");\n                refused(app);"), "{tip}");
        assert_eq!(code.matches("refused(app);").count(), 2, "the icon's and the tooltip's");
        let again = body("fn refused(");
        let steps = [
            "if crate::quitting() || REFUSED.swap(true, Ordering::SeqCst) {\n        return;",
            "next_look(LOOKS.fetch_add(1, Ordering::SeqCst))",
            "std::thread::spawn(move || {",
            "std::thread::sleep(wait);",
            "h.run_on_main_thread(move || {",
            "REFUSED.store(false, Ordering::SeqCst);",
            "if crate::quitting() {\n                return;",
            "tray.set_visible(true);",
            "retip_here(&app, true);",
        ];
        let at: Vec<usize> = steps.iter().map(|s| again.find(s).unwrap_or_else(|| panic!("{s}: {again}"))).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{again}");
        assert_eq!(code.matches("set_visible(true)").count(), 1);
    }

    /// The mark is a dot in a ring in the lower right corner, and leaves
    /// the rest of the icon alone, at any size.
    #[test]
    fn the_mark_is_a_dot_in_the_icons_corner() {
        for (w, h) in [(16_u32, 16_u32), (32, 32), (24, 20)] {
            let plain: Vec<u8> = [10, 20, 30, 0].repeat((w * h) as usize);
            let m = marked(&plain, w, h);
            assert_eq!(m.len(), plain.len());
            let at = |x: u32, y: u32| &m[((y * w + x) * 4) as usize..][..4];
            let side = w.min(h);
            let centre = (side as f32 * 0.29) as u32;
            let [r, g, b] = DOT;
            assert_eq!(at(w - 1 - centre, h - 1 - centre), [r, g, b, 255], "{w}x{h}");
            // Straight up from its middle, near its edge: the ring.
            let [r, g, b] = RING;
            let up = (side as f32 * (0.29 + 0.25)) as u32;
            assert_eq!(at(w - 1 - centre, h - 1 - up), [r, g, b, 255], "{w}x{h}");
            // Nothing past its box, its own corner included.
            let box_ = (side as f32 * 0.58).ceil() as u32 + 1;
            for y in 0..h {
                for x in 0..w {
                    if x < w - box_ || y < h - box_ {
                        assert_eq!(at(x, y), [10, 20, 30, 0], "{w}x{h} at {x},{y}");
                    }
                }
            }
            assert_eq!(at(w - 1, h - 1), [10, 20, 30, 0], "round: {w}x{h}");
            assert!(at(w - 1, h - 1 - centre)[3] > 200, "to its edge: {w}x{h}");
            // Over a solid icon it stays solid, its edges between the two.
            let solid: Vec<u8> = [200, 200, 200, 255].repeat((w * h) as usize);
            let m = marked(&solid, w, h);
            assert!(m.as_chunks::<4>().0.iter().all(|px| px[3] == 255), "{w}x{h}");
            assert!(m.as_chunks::<4>().0.iter().any(|px| (30..190).contains(&px[0])), "{w}x{h}");
        }
        // Its colour is the theme's warning.
        let css = include_str!("../../src/divora/tokens.css");
        let [r, g, b] = DOT;
        assert!(css.contains(&format!("--warning: #{r:02X}{g:02X}{b:02X};")), "tokens.css's --warning");
        assert_eq!(marked(&[], 0, 0), Vec::<u8>::new());
    }

    /// His menu starts with how his brain stands while he isn't connected
    /// or the brain Fritz runs isn't running; its second line reconnects,
    /// or restarts that brain once it has stopped or failed.
    #[test]
    fn his_menu_starts_with_his_brain_while_he_isnt_connected() {
        assert!(!down(&link(Link::Online, None, None)));
        assert!(down(&link(Link::Online, None, Some(Host::Stopping))), "a restart, still connected");
        for l in [Link::Unconfigured, Link::Connecting, Link::Offline, Link::Refused] {
            assert!(down(&link(l, None, None)), "{l:?}");
        }
        let far = link(Link::Offline, Some(Reason::Unreachable), None);
        assert_eq!(again(&far, true), (RECONNECT_LABEL, true));
        assert_eq!(again(&link(Link::Refused, Some(Reason::Token), None), true), (RECONNECT_LABEL, true));
        assert_eq!(again(&link(Link::Unconfigured, None, None), true), (RECONNECT_LABEL, false), "no token to connect with");
        assert_eq!(again(&far, false), (RECONNECT_LABEL, false), "no window to connect");
        for h in [Host::Starting, Host::Stopping] {
            assert_eq!(again(&link(Link::Offline, None, Some(h)), true), (RECONNECT_LABEL, false), "on its way: {h:?}");
        }
        for h in [Host::Waiting, Host::Failed] {
            let s = link(Link::Offline, None, Some(h));
            assert!(restarts(&s), "{h:?}");
            assert_eq!(again(&s, true), (RESTART_LABEL, true), "{h:?}");
            assert_eq!(again(&s, false), (RESTART_LABEL, true), "his window needn't be open: {h:?}");
        }
        assert!(!restarts(&far) && !restarts(&link(Link::Offline, None, Some(Host::Starting))));
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        // Built once, held: the line greyed, as it is only words.
        let built = body("fn build_link(");
        assert!(built.contains("MenuItemBuilder::with_id(LINK, \"Connecting…\").enabled(false).build(app)?"), "{built}");
        assert!(built.contains("MenuItemBuilder::with_id(RECONNECT, RECONNECT_LABEL).build(app)?"), "{built}");
        assert!(built.contains("MenuItemBuilder::with_id(BRAIN, BRAIN_LABEL).build(app)?"), "{built}");
        for id in ["with_id(LINK", "with_id(RECONNECT", "with_id(BRAIN"] {
            assert_eq!(code.matches(id).count(), 1, "{id}");
        }
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_link(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        assert!(build.contains("        .build(app)?;\n    retip(app);"), "{build}");
        // First, only while down, and the menu remembers it.
        let menu = body("fn menu(");
        let first = menu.find("let down = down(&crate::link_here());").unwrap();
        let held = menu
            .find("if let Some(link) = app.try_state::<LinkItems>().filter(|_| down) {\n        m = m.item(&link.line).item(&link.reconnect).item(&link.brain).item(&link.after);\n    }\n    DOWN.store(down, Ordering::SeqCst);")
            .expect("held, first, only while down");
        assert!(first < held && held < menu.find("app.try_state::<Ask>()").unwrap());
        // The tooltip and the lines are set on the main thread; the menu is
        // rebuilt only when it starts, or stops, with his brain, and once
        // for a refresh.
        assert!(body("pub fn retip(").contains("app.run_on_main_thread(move || retip_here(&h, true));"));
        let refresh = body("pub fn refresh(");
        assert!(refresh.contains("run_on_main_thread(move || {\n        rebuild(&h);\n        retip_here(&h, false);\n    });"), "{refresh}");
        assert!(!refresh.contains("retip(app)"), "{refresh}");
        let here = body("fn retip_here(");
        assert!(here.contains("let s = crate::link_here();\n    let open = his_window_open(app);"), "{here}");
        assert!(here.contains("link.line.set_text(link_title(&s, open))"), "{here}");
        assert!(here.contains("let (label, on) = again(&s, open);"), "{here}");
        assert!(here.contains("link.reconnect.set_text(label).and_then(|()| link.reconnect.set_enabled(on))"), "{here}");
        assert!(here.contains("if may_rebuild && down(&s) != DOWN.load(Ordering::SeqCst) {\n        rebuild(app);\n    }"), "{here}");
        assert!(here.contains("if *last == t {\n        return;\n    }"), "{here}");
        assert!(here.contains("tray.set_tooltip(Some(&t))"), "{here}");
        assert!(here.contains("let quiet = crate::quiet::words();\n    let t = tip(&s, open, quiet.as_deref(), settings::peek(|s| s.audio.muted), crate::updates::offered().is_some());"), "{here}");
        assert!(body("fn his_window_open(").contains("o.open && o.phase != PhaseName::Closing"), "as push-to-talk has it");
        assert!(body("pub fn retick(").contains("retip(app);"), "the microphone may have changed");
        // Reconnect is Settings › Brain's, or its Restart; Settings › Brain…
        // opens there. Neither rebuilds.
        let at = src.find("fn on_menu_item(").unwrap();
        let f = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let arm = &f[f.find("        RECONNECT => {").expect("its arm")..];
        let arm = &arm[..arm.find("\n        }\n").unwrap()];
        assert!(arm.contains("if RESTART_SAID.load(Ordering::SeqCst) {\n                if let Err(e) = crate::brain_host::restart() {"), "{arm}");
        assert!(here.contains("Ok(()) => RESTART_SAID.store(label == RESTART_LABEL, Ordering::SeqCst),"), "what it said, once it said it: {here}");
        assert!(arm.contains("} else {\n                crate::reconnect(app);\n            }\n            return;"), "{arm}");
        assert!(f.contains("        BRAIN => {\n            crate::show_control_at(app, \"brain\");\n            return;\n        }"), "{f}");
        assert_eq!((RECONNECT_LABEL, RESTART_LABEL, BRAIN_LABEL), ("Reconnect", "Restart his brain", "Settings › Brain…"));
        assert_eq!((LINK, RECONNECT, BRAIN), ("link", "reconnect", "brain"));
        assert!(super::closes_wait(RECONNECT) && super::closes_wait(BRAIN));
    }

    /// Move his cards… is built once, held after Show / Hide and Arrange and
    /// before Microphone off, and opens Settings › Layout.
    #[test]
    fn his_cards_are_moved_from_beside_arrange() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        assert_eq!(code.matches("with_id(CARDS").count(), 1);
        assert_eq!(code.matches("build_cards(").count(), 2, "its definition, and the one call, in build");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_cards(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&cards.item);").expect("held, appended");
        assert!(held > menu.find("m = m.text(id, with_key(label, \"arrange\"));").unwrap(), "after Arrange");
        assert!(held < menu.find("m = m.item(&mute.item);").unwrap(), "before Microphone off");
        assert!(body("fn on_menu_item(").contains("        CARDS => {\n            crate::show_control_at(app, \"layout\");\n            return;\n        }"));
        assert!(super::closes_wait(CARDS));
        assert_eq!(CARDS_LABEL, "Move his cards…");
    }

    /// Microphone off is built once, at the tray's build, ticked as the
    /// setting stands, and held by every menu after Show / Hide and Arrange;
    /// retick moves its tick to the setting.
    #[test]
    fn mute_is_built_once_and_held_after_show_and_arrange() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        let built = "CheckMenuItemBuilder::with_id(MUTE, MUTE_LABEL)\n            .checked(settings::get().audio.muted)";
        assert_eq!(code.matches("CheckMenuItemBuilder::with_id(MUTE").count(), 1);
        assert!(body("fn build_mute(").contains(built));
        assert_eq!(code.matches("build_mute(").count(), 2, "its definition, and the one call, in build");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_mute(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&mute.item);").expect("held, appended");
        assert!(held > menu.find("m = m.text(id, with_key(label, \"arrange\"));").unwrap(), "after Arrange");
        assert!(held < menu.find("m = m.separator();").unwrap(), "before Appearance");
        assert!(body("pub fn retick(").contains("mute.item.set_checked(muted)"));
        assert_eq!(MUTE_LABEL, "Microphone off");
    }

    /// A click on it sets the other of what the setting says, and rebuilds
    /// nothing; it closes a waiting prompt as any choice but Ask does.
    #[test]
    fn mute_sets_the_other_and_never_rebuilds() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let at = src.find("fn on_menu_item(").unwrap();
        let f = &src[at..at + src[at..].find("\n}\n").unwrap()];
        assert!(f.contains("        MUTE => {\n            crate::set_muted(app, !settings::get().audio.muted);\n            return;\n        }"), "{f}");
        assert!(super::closes_wait(MUTE));
    }

    /// His quiet (plan 22, R16): the two items built once, ticked as it
    /// stands, held after Microphone off; a click chooses and rebuilds
    /// nothing, and both ticks and the tooltip follow on the main thread.
    #[test]
    fn his_quiet_is_two_held_ticks_after_the_microphones() {
        let src = include_str!("tray.rs").replace("\r\n", "\n");
        let code = &src[..src.find("#[cfg(test)]").unwrap()];
        let body = |sig: &str| {
            let at = code.find(sig).unwrap_or_else(|| panic!("no {sig}"));
            &code[at..at + code[at..].find("\n}\n").unwrap()]
        };
        let built = body("fn build_quiet(");
        assert!(built.contains("let (hour, said) = crate::quiet::ticks();"));
        assert!(built.contains("CheckMenuItemBuilder::with_id(QUIET_HOUR, QUIET_HOUR_LABEL).checked(hour).build(app)?"));
        assert!(built.contains("CheckMenuItemBuilder::with_id(QUIET_SAID, QUIET_SAID_LABEL).checked(said).build(app)?"));
        assert_eq!(code.matches("build_quiet(").count(), 2, "its definition, and the one call, in build");
        let build = body("pub fn build(");
        assert!(build.find("app.manage(build_quiet(app)?);").unwrap() < build.find("let held = menu(app)?;").unwrap());
        let menu = body("fn menu(");
        let held = menu.find("m = m.item(&quiet.hour).item(&quiet.said);").expect("held, appended");
        assert!(held > menu.find("m = m.item(&mute.item);").unwrap() && held < menu.find("m = m.separator();").unwrap());
        let click = body("fn on_menu_item(");
        assert!(click.contains("        QUIET_HOUR => {\n            crate::quiet::choose(app, crate::quiet::Pick::Hour);\n            return;\n        }"));
        assert!(click.contains("        QUIET_SAID => {\n            crate::quiet::choose(app, crate::quiet::Pick::Said);\n            return;\n        }"));
        let told = body("pub(crate) fn quieted(");
        assert!(told.contains("app.run_on_main_thread("));
        assert!(told.contains("quiet.hour.set_checked(hour).and_then(|()| quiet.said.set_checked(said))"));
        assert!(told.contains("retip_here(&h, true);"), "the tooltip too");
        assert_eq!((QUIET_HOUR_LABEL, QUIET_SAID_LABEL), ("Quiet for an hour", "Quiet until I say"));
    }

    #[test]
    fn the_tray_follows_the_theme_only() {
        for path in ["theme", "theme.mood", "theme.motion", "theme.motionUser"] {
            assert!(follows(path), "{path}");
        }
        for path in ["avatar.lookatCursor", "themes", "theme_x", "diagnostics.foregroundLog", ""] {
            assert!(!follows(path), "{path}");
        }
    }
}
