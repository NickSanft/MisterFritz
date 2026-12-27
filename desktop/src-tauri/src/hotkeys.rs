//! The global hotkeys, from `settings.hotkeys`: Arrange, Hide/Show, the
//! prompt and push-to-talk. Registered at start; a key set with
//! `set_hotkey` is bound the moment it is saved, and one edited into
//! settings.json by hand takes effect on the next start.
//!
//! At start, a binding that doesn't parse, or that another of ours already
//! has, falls back to its default (and says so) rather than leaving the
//! action without a key. A key set live is checked first (`check`) and, if
//! it can't be had, refused with the reason, the old key left working.
//!
//! The bound list is locked only in `with_bound`, never across a call to
//! the global-shortcut plugin: the plugin calls our handler on the main
//! thread under its own lock, and its register and unregister wait on the
//! main thread. Rebinding runs on a command's worker thread, one at a time
//! (`REBINDING`); the handler never rebinds.
//!
//! One key more is Fritz's now and then: Esc, with push-to-talk's own
//! modifiers, for as long as he listens, and until it comes up again
//! (`hold_esc`, plan 22's R32). Held with Windows like the rest, so the app
//! in front never gets that Esc, nor its repeats while those modifiers are
//! down. And while push-to-talk's own letter is down, the same letter with
//! fewer of its modifiers (`hold_letter`), or its repeats would go there as
//! Ctrl+V once Alt is let go of.

use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use tauri::AppHandle;
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut};

use crate::altgr::{self, Keyboards, Typed};
use crate::overlay_machine::HOTKEY_ARRANGE;
use crate::settings::{Hotkeys, Settings};

/// The id the park hotkey is handled under (the machine's own is Arrange's).
pub const PARK: &str = "avatar:park";
/// The id the prompt's hotkey is handled under.
pub const PROMPT: &str = "prompt:toggle";
/// The id push-to-talk is handled under: held, not pressed (its release
/// matters as much as its press).
pub const PTT: &str = "ptt:hold";

/// The id Esc is handled under while he listens: what is being said is
/// thrown away. No action of its own: it can't be set, and Settings never
/// hears of it.
pub const THROW: &str = "ptt:throw";

/// The id push-to-talk's letter is handled under with fewer of its modifiers
/// down than its key has: nothing comes of it. No action of its own either.
pub const LEFT: &str = "ptt:left";

/// The actions a key may be set for: the setting's name, the id its press
/// is handled under, and what it does (for a refusal naming it).
pub const ACTIONS: [(&str, &str, &str); 4] = [
    ("prompt", PROMPT, "ask him something"),
    ("arrange", HOTKEY_ARRANGE, "arrange him"),
    ("park", PARK, "hide or show him"),
    ("ptt", PTT, "talk to him"),
];

/// A key held: `(shortcut, id, accelerator)`, the accelerator as it was
/// set (for `bound_now`).
type Entry = (Shortcut, &'static str, String);

/// The keys registered, for the handler to tell which fired.
static BOUND: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// Taken by `rebind`, `mute`, `hold_esc`, `hold_letter` and `release` alone, so two rebinds
/// never interleave, and nothing comes between a rebind's look at the keys
/// and its swap. Each runs on a worker thread, never the main one, where the
/// plugin's calls inside them wait.
static REBINDING: Mutex<()> = Mutex::new(());

/// Refused: no Ctrl, Alt or Win at all, and not a key that may stand alone.
pub const NEEDS_A_MODIFIER: &str = "A hotkey needs Ctrl and Alt together, or Win, with it (F13 to F24 may \
     stand alone): on its own it would be taken from every app.";
/// Refused: Ctrl or Alt alone (with or without Shift), which apps use.
pub const APPS_OWN_KEYS: &str = "Ctrl or Alt by itself is what apps use for their own keys (copy, save, \
     their menus), and Fritz would take it from every app: use Ctrl and Alt together, or Win.";

/// The only code that locks a bound list. Never call the plugin, or
/// anything that waits on the main thread, inside `f`.
fn with_bound<T>(store: &Mutex<Vec<Entry>>, f: impl FnOnce(&mut Vec<Entry>) -> T) -> T {
    f(&mut store.lock().unwrap_or_else(|e| e.into_inner()))
}

/// An accelerator as the settings hold it (`"Ctrl+Alt+A"`).
pub fn parse(accel: &str) -> Result<Shortcut, String> {
    Shortcut::from_str(accel.trim()).map_err(|e| format!("{accel:?} isn't a hotkey: {e}"))
}

/// The id an action's press is handled under.
pub fn id_for(action: &str) -> Option<&'static str> {
    ACTIONS.iter().find(|(name, _, _)| *name == action).map(|(_, id, _)| *id)
}

/// What the action an id belongs to does.
fn does(id: &str) -> &'static str {
    if id == THROW {
        return "throw away what you are saying";
    }
    let id = if id == LEFT { PTT } else { id };
    ACTIONS.iter().find(|(_, i, _)| *i == id).map_or("do something else", |(_, _, d)| *d)
}

/// An action's key as the settings hold it.
fn setting<'a>(h: &'a Hotkeys, action: &str) -> Option<&'a str> {
    match action {
        "prompt" => Some(&h.prompt),
        "arrange" => Some(&h.arrange),
        "park" => Some(&h.park),
        "ptt" => Some(&h.ptt),
        _ => None,
    }
}

/// F13 to F24: no ordinary keyboard types them, so one may stand alone.
fn is_spare(key: Code) -> bool {
    use Code::*;
    matches!(key, F13 | F14 | F15 | F16 | F17 | F18 | F19 | F20 | F21 | F22 | F23 | F24)
}

/// Why a chord can't be one of Fritz's keys, or `None` if it can. Windows
/// gives a global hotkey to its owner in every app, so a chord an app uses
/// itself (Ctrl+C, Alt+F, Ctrl+F5) would stop working everywhere: a key
/// needs Ctrl and Alt together, or Win, unless it is F13 to F24. (On a
/// layout with AltGr, Ctrl+Alt and a letter types a character: such a
/// chord is the owner's call, as the defaults are, and Settings says what
/// it would type: altgr.rs.)
pub fn chord_problem(s: &Shortcut) -> Option<&'static str> {
    let win = s.mods.intersects(Modifiers::SUPER | Modifiers::META);
    let ctrl = s.mods.contains(Modifiers::CONTROL);
    let alt = s.mods.contains(Modifiers::ALT);
    if is_spare(s.key) || win || (ctrl && alt) {
        None
    } else if ctrl || alt {
        Some(APPS_OWN_KEYS)
    } else {
        Some(NEEDS_A_MODIFIER)
    }
}

/// The key `accel` would be for `action`, or why it can't be: it must
/// parse, pass `chord_problem`, and be no other action's (as set, or as
/// bound). The action's own key, however it is spelled, passes.
/// Pure: `bound` is a copy of what is registered.
pub fn check(h: &Hotkeys, action: &str, accel: &str, bound: &[Entry]) -> Result<Shortcut, String> {
    let id = id_for(action).ok_or_else(|| format!("Fritz has no hotkey {action:?}."))?;
    let accel = accel.trim();
    let s = Shortcut::from_str(accel).map_err(|_| unreadable(accel))?;
    if let Some(why) = chord_problem(&s) {
        return Err(why.to_owned());
    }
    for (other, other_id, other_does) in ACTIONS {
        if other_id != id && setting(h, other).and_then(|a| parse(a).ok()) == Some(s) {
            return Err(format!("{accel} is already Fritz's key to {other_does}."));
        }
    }
    if let Some((_, other_id, _)) = bound.iter().find(|(b, i, _)| *i != id && *b == s) {
        return Err(format!("{accel} is already Fritz's key to {}.", does(other_id)));
    }
    Ok(s)
}

/// The owner's words for a key that doesn't parse. Settings' field reads a
/// key by what it types, and with AltGr's keys down (Ctrl and Alt, on the
/// layouts that have it) that is the character alone: `Ą`, `Dead` for an
/// accent, or `AltGraph` for AltGr itself. With Ctrl, Alt or Win in it, it
/// is a key Fritz has no name for (`Ф`, `!`), which types nothing.
fn unreadable(accel: &str) -> String {
    let key = if accel.ends_with('+') { "+" } else { accel.rsplit('+').next().unwrap_or_default().trim() };
    if key == "AltGraph" {
        return "AltGr types your keyboard's other characters, so it can't be in one of Fritz's keys: \
                hold Win and the left Alt with a letter instead."
            .to_owned();
    }
    let held = accel.split('+').any(|k| ["ctrl", "alt", "super"].contains(&k.trim().to_ascii_lowercase().as_str()));
    if key == "Dead" || key.chars().count() == 1 {
        let what = if key == "Dead" { "an accent".to_owned() } else { format!("\u{201C}{key}\u{201D}") };
        if held {
            format!("Fritz can't use {what} in a key: he knows A to Z, 0 to 9, F1 to F24 and a few more.")
        } else {
            format!("That types {what} on your keyboard, so it can't be Fritz's: hold Win and the left Alt with a letter instead.")
        }
    } else {
        format!("Fritz can't use {accel:?} as a key: it isn't one he knows.")
    }
}

/// The owner's words for a key Windows wouldn't register. The plugin's
/// errors are flattened to text, and global-hotkey's own for a key another
/// app holds starts "HotKey already registered" (its error.rs).
pub fn refusal(err: &str, accel: &str) -> String {
    if err.starts_with("HotKey already registered") {
        format!("Another app already uses {accel}: pick another.")
    } else {
        format!("Windows wouldn't give Fritz {accel}: {err}")
    }
}

/// Registering keys with Windows: the plugin, or a test's fake.
pub(crate) trait Keys {
    fn register(&self, s: Shortcut) -> Result<(), String>;
    fn unregister(&self, s: Shortcut) -> Result<(), String>;
}

/// The global-shortcut plugin. Its register and unregister wait on the main
/// thread; `register_multiple` and `unregister_all` would hold its lock
/// across that wait, so they are never used.
struct Plugin<'a>(&'a AppHandle);

impl Keys for Plugin<'_> {
    fn register(&self, s: Shortcut) -> Result<(), String> {
        self.0.global_shortcut().register(s).map_err(|e| e.to_string())
    }

    fn unregister(&self, s: Shortcut) -> Result<(), String> {
        self.0.global_shortcut().unregister(s).map_err(|e| e.to_string())
    }
}

/// The bindings to register: `(shortcut, id, accelerator)`, each from the
/// settings or, when that one can't be used, the default. Pure, for tests.
pub fn bindings(h: &Hotkeys) -> Vec<Entry> {
    let defaults = Hotkeys::default();
    // In this order: an older action keeps its key over a newer one.
    let wanted = [
        (HOTKEY_ARRANGE, h.arrange.as_str(), defaults.arrange.clone()),
        (PARK, h.park.as_str(), defaults.park.clone()),
        (PROMPT, h.prompt.as_str(), defaults.prompt.clone()),
        (PTT, h.ptt.as_str(), defaults.ptt.clone()),
    ];
    let mut out: Vec<Entry> = Vec::new();
    for (id, accel, fallback) in wanted {
        let taken = |s: &Shortcut| out.iter().any(|(t, _, _)| t == s);
        let chosen = match parse(accel) {
            Ok(s) if !taken(&s) => Some((s, accel.trim().to_owned())),
            Ok(_) => {
                tracing::warn!(id, accel, "this hotkey is already Fritz's for something else; using the default");
                None
            }
            Err(e) => {
                tracing::warn!(id, error = %e, "using the default hotkey");
                None
            }
        };
        let chosen = chosen.or_else(|| {
            parse(&fallback)
                .ok()
                .filter(|s| !taken(s))
                .map(|s| (s, fallback.clone()))
        });
        match chosen {
            Some((s, accel)) => out.push((s, id, accel)),
            None => tracing::warn!(id, "no hotkey for this; the tray still works"),
        }
    }
    out
}

/// Register the settings' hotkeys, all but push-to-talk's while it is muted
/// (`audio.muted`): its chord is left to other apps. A key another app
/// holds is logged, not fatal: the tray or Settings does everything the
/// hotkeys do.
pub fn register(app: &AppHandle, h: &Hotkeys, muted: bool) {
    register_with(&Plugin(app), &BOUND, h, muted);
}

fn register_with(keys: &impl Keys, store: &Mutex<Vec<Entry>>, h: &Hotkeys, muted: bool) {
    let mut held = Vec::new();
    for (shortcut, id, accel) in bindings(h) {
        if muted && id == PTT {
            tracing::info!(accel, "push-to-talk is muted: its key is left to other apps");
            continue;
        }
        match keys.register(shortcut) {
            Ok(()) => {
                tracing::info!(id, accel, "hotkey registered");
                held.push((shortcut, id, accel));
            }
            Err(e) => tracing::warn!(id, accel, error = %e, "couldn't register a hotkey; the tray still works"),
        }
    }
    with_bound(store, |b| *b = held);
}

/// Which of ours `shortcut` is.
pub fn id_of(shortcut: &Shortcut) -> Option<&'static str> {
    id_in(&BOUND, shortcut)
}

fn id_in(store: &Mutex<Vec<Entry>>, shortcut: &Shortcut) -> Option<&'static str> {
    with_bound(store, |b| b.iter().find(|(s, _, _)| s == shortcut).map(|(_, id, _)| *id))
}

/// To the study scene's windows, once a key has changed: `bound_now`.
pub const BOUND_EVENT: &str = "hotkeys:bound";

/// Each action's key as registered now, or `None` if it has none: at start
/// a setting may have fallen back to its default, or Windows refused it.
pub fn bound_now() -> BTreeMap<&'static str, Option<String>> {
    bound_in(&BOUND)
}

fn bound_in(store: &Mutex<Vec<Entry>>) -> BTreeMap<&'static str, Option<String>> {
    with_bound(store, |b| {
        ACTIONS
            .iter()
            .map(|(name, id, _)| (*name, b.iter().find(|(_, i, _)| i == id).map(|(_, _, a)| a.clone())))
            .collect()
    })
}

/// Each action's key as registered now, with what it would type on the
/// owner's keyboards (altgr.rs), or `None`: for one that types nothing, or
/// an action with no key. The one offered in its place passes `check`, and
/// Windows would give it.
pub(crate) fn typing_now(on: &impl Keyboards) -> BTreeMap<&'static str, Option<Typed>> {
    typing_in(&BOUND, &crate::settings::get().hotkeys, on)
}

fn typing_in(store: &Mutex<Vec<Entry>>, h: &Hotkeys, on: &impl Keyboards) -> BTreeMap<&'static str, Option<Typed>> {
    let bound = with_bound(store, |b| b.clone());
    let of = |name: &str, id: &str| {
        let (s, _, accel) = bound.iter().find(|(_, i, _)| *i == id)?;
        altgr::typing(s, accel, on, |k| check(h, name, k, &bound).is_ok_and(|s| on.gives(&s)))
    };
    ACTIONS.iter().map(|(name, id, _)| (*name, of(name, id))).collect()
}

/// `accel` as the keyboard has it: the Windows key is Win, where the
/// settings say Super (divora/hotkeys.ts's `acceleratorToKeys`).
pub fn shown(accel: &str) -> String {
    let keys = accel.split('+').map(str::trim).filter(|k| !k.is_empty());
    let win = |k: &str| ["SUPER", "CMD", "COMMAND"].contains(&k.to_ascii_uppercase().as_str());
    keys.map(|k| if win(k) { "Win" } else { k }).collect::<Vec<_>>().join("+")
}

/// Bind `accel` to `action` and save it: the settings saved, and whether
/// the action moved to a new key (`rebind_with`). From a command's worker
/// thread only (the plugin waits on the main thread), one rebind at a time.
pub fn rebind(app: &AppHandle, action: &str, accel: &str) -> Result<(Settings, bool), String> {
    let _one = REBINDING.lock().unwrap_or_else(|e| e.into_inner());
    let s = crate::settings::get();
    muted_refusal(action, s.audio.muted)?;
    let done = rebind_with(&Plugin(app), &BOUND, &s.hotkeys, action, accel, |path, accel| {
        crate::change_setting(app, path, serde_json::json!(accel))
    });
    // Moved, its old key's coming up reaches Fritz no more.
    hold_letter_with(&Plugin(app), &BOUND, &LETTER);
    done
}

/// Setting push-to-talk's key while it is muted, refused: the owner's call,
/// so nothing is saved or taken from Windows until it is unmuted.
pub const PTT_MUTED: &str = "The microphone is off: turn it back on first, in Settings › Voice or from the tray.";

/// Whether `action`'s key may be set now: push-to-talk's not while muted.
pub fn muted_refusal(action: &str, muted: bool) -> Result<(), String> {
    if muted && action == "ptt" {
        Err(PTT_MUTED.to_owned())
    } else {
        Ok(())
    }
}

/// Push-to-talk muted: its key let go of, so other apps get the chord. Or
/// unmuted: its key taken from Windows again, the setting's or, as at
/// start, the default when that one can't be used. In a rebind's turn, from
/// a worker thread only (the plugin waits on the main thread). Answers the
/// key push-to-talk holds now, if any.
pub fn mute(app: &AppHandle, on: bool) -> Option<String> {
    let _one = REBINDING.lock().unwrap_or_else(|e| e.into_inner());
    let h = crate::settings::get().hotkeys;
    let key = mute_with(&Plugin(app), &BOUND, &h, on);
    // Nor does a key's he let go of.
    hold_letter_with(&Plugin(app), &BOUND, &LETTER);
    key
}

/// Fritz is quitting: every key let go of, so other apps get the chords,
/// and a Fritz started meanwhile. In a rebind's turn, from a worker thread
/// only (the plugin waits on the main thread).
pub fn release(app: &AppHandle) {
    let _one = REBINDING.lock().unwrap_or_else(|e| e.into_inner());
    release_with(&Plugin(app), &BOUND);
}

fn release_with(keys: &impl Keys, store: &Mutex<Vec<Entry>>) {
    for (s, id, accel) in with_bound(store, std::mem::take) {
        if let Err(e) = keys.unregister(s) {
            tracing::warn!(id, accel, error = %e, "couldn't let go of a hotkey");
        }
    }
}

/// Whether Esc, while his, is down. A clip it throws away is over within
/// tens of milliseconds; let go of then, a finger still on it would repeat it
/// into the app in front.
static ESC_DOWN: AtomicBool = AtomicBool::new(false);

/// Esc, while his, has gone down or come up: said before anything comes of
/// it. Windows tells of its coming up only for as long as he has it.
pub fn esc_is(down: bool) {
    ESC_DOWN.store(down, Ordering::SeqCst);
}

/// Esc, with push-to-talk's own modifiers (they are held as he listens), is
/// Fritz's while `listening` says so, and other apps' again once it doesn't
/// and it isn't down. Asked in a rebind's turn, so that of several calls the
/// last to run sees it as it is; from a worker thread only (the plugin waits
/// on the main thread). Whether it is his now.
pub fn hold_esc(app: &AppHandle, listening: impl Fn() -> bool) -> bool {
    let _one = REBINDING.lock().unwrap_or_else(|e| e.into_inner());
    hold_esc_with(&Plugin(app), &BOUND, listening(), &ESC_DOWN)
}

/// `hold_esc`'s work. Not over a key another of Fritz's actions has, nor one
/// another app does: that is only logged. `down` keeps one he has, and never
/// takes one; let go of, it is forgotten, as nobody tells of its coming up
/// then. One Windows won't let go of stays in `store`, to be let go of the
/// next time.
pub(crate) fn hold_esc_with(keys: &impl Keys, store: &Mutex<Vec<Entry>>, listening: bool, down: &AtomicBool) -> bool {
    let bound = with_bound(store, |b| b.clone());
    let of = |id: &str| bound.iter().find(|(_, i, _)| *i == id);
    let held = of(THROW).map(|(s, _, _)| *s);
    let on = listening || down.load(Ordering::SeqCst);
    let wanted = of(PTT).filter(|_| on).map(|(s, _, accel)| {
        let with = accel.rsplit_once('+').map_or(String::new(), |(mods, _)| format!("{mods}+"));
        (Shortcut::new(Some(s.mods), Code::Escape), format!("{with}Esc"))
    });
    if held.is_some() && held == wanted.as_ref().map(|(s, _)| *s) {
        return true;
    }
    if let Some(s) = held {
        if let Err(e) = keys.unregister(s) {
            tracing::warn!(error = %e, "couldn't let go of Esc");
            return false;
        }
        with_bound(store, |b| b.retain(|(_, id, _)| *id != THROW));
        down.store(false, Ordering::SeqCst);
    }
    let Some((s, accel)) = wanted.filter(|_| listening) else {
        return false;
    };
    if bound.iter().any(|(b, id, _)| *id != THROW && *b == s) {
        tracing::debug!(accel, "another of Fritz's keys: it won't throw away what is said");
        return false;
    }
    match keys.register(s) {
        Ok(()) => {
            put(store, THROW, s, &accel);
            true
        }
        Err(e) => {
            tracing::info!(accel, error = %e, "couldn't have the key that throws away what is said");
            false
        }
    }
}

/// Push-to-talk's key, while its letter is down: the letter outlasts the
/// modifiers, let go of a little before it or long before.
static LETTER: Mutex<Option<Shortcut>> = Mutex::new(None);

/// Push-to-talk's key has gone down, or its letter has come up, whichever of
/// `PTT` and `LEFT` Windows tells it as (`id`, held as `s`): said before
/// anything comes of it.
pub fn letter_is(id: &str, pressed: bool, s: &Shortcut) {
    note_letter(&LETTER, id, pressed, s);
}

fn note_letter(letter: &Mutex<Option<Shortcut>>, id: &str, pressed: bool, s: &Shortcut) {
    let mut down = letter.lock().unwrap_or_else(|e| e.into_inner());
    if !pressed {
        *down = None;
    } else if id == PTT {
        *down = Some(*s);
    }
}

/// While push-to-talk's letter is down, the letter with fewer of its
/// modifiers is Fritz's too. Windows keeps a held key's repeats from the app
/// in front only while exactly its modifiers are down: with Alt let go of
/// first they would go there as Ctrl+V, and paste. Asked in a rebind's turn
/// and by what is down then, as `hold_esc` is; from a worker thread only (the
/// plugin waits on the main thread).
pub fn hold_letter(app: &AppHandle) {
    let _one = REBINDING.lock().unwrap_or_else(|e| e.into_inner());
    hold_letter_with(&Plugin(app), &BOUND, &LETTER);
}

/// `s` with each smaller set of its modifiers.
fn with_fewer(s: Shortcut) -> Vec<Shortcut> {
    let all = s.mods.bits();
    (0..=all)
        .filter(|some| some & !all == 0 && *some != all)
        .map(|some| Shortcut::new(Some(Modifiers::from_bits_truncate(some)), s.key))
        .collect()
}

/// `hold_letter`'s work. One that another of Fritz's actions or another app
/// has (Win+V is Windows' own) is left to it. A letter down for a key that
/// isn't push-to-talk's any more is forgotten, as nobody tells of its coming
/// up then. One Windows won't let go of stays in `store`, to be let go of
/// the next time.
pub(crate) fn hold_letter_with(keys: &impl Keys, store: &Mutex<Vec<Entry>>, letter: &Mutex<Option<Shortcut>>) {
    let bound = with_bound(store, |b| b.clone());
    let down = {
        let mut down = letter.lock().unwrap_or_else(|e| e.into_inner());
        *down = down.filter(|s| bound.iter().any(|(b, id, _)| *id == PTT && b == s));
        *down
    };
    let wanted = down.map(with_fewer).unwrap_or_default();
    for (s, _, _) in bound.iter().filter(|(s, id, _)| *id == LEFT && !wanted.contains(s)) {
        match keys.unregister(*s) {
            Ok(()) => with_bound(store, |b| b.retain(|(k, id, _)| *id != LEFT || k != s)),
            Err(e) => tracing::warn!(error = %e, "couldn't let go of push-to-talk's letter"),
        }
    }
    for s in wanted.into_iter().filter(|s| !bound.iter().any(|(b, _, _)| b == s)) {
        match keys.register(s) {
            Ok(()) => with_bound(store, |b| b.push((s, LEFT, s.into_string()))),
            Err(e) => tracing::debug!(error = %e, "couldn't have push-to-talk's letter with fewer of its modifiers"),
        }
    }
}

/// `mute`'s work. Muting takes push-to-talk's entry out of `store` before
/// letting go of its key, so a press or release still coming for it is no
/// key of ours; one Windows won't let go of is only logged (muted, it
/// opens nothing).
pub(crate) fn mute_with(keys: &impl Keys, store: &Mutex<Vec<Entry>>, h: &Hotkeys, on: bool) -> Option<String> {
    let bound = with_bound(store, |b| b.clone());
    let held = bound.iter().find(|(_, id, _)| *id == PTT).cloned();
    if on {
        if let Some((s, _, accel)) = held {
            with_bound(store, |b| b.retain(|(_, id, _)| *id != PTT));
            if let Err(e) = keys.unregister(s) {
                tracing::warn!(accel, error = %e, "couldn't let go of push-to-talk's key; muted, it opens nothing");
            }
            tracing::info!(accel, "push-to-talk muted: its key let go of");
        }
        return None;
    }
    if let Some((_, _, accel)) = held {
        return Some(accel);
    }
    let taken = |s: &Shortcut| bound.iter().any(|(b, _, _)| b == s);
    let defaults = Hotkeys::default();
    let chosen = [h.ptt.as_str(), defaults.ptt.as_str()]
        .into_iter()
        .find_map(|a| parse(a).ok().filter(|s| !taken(s)).map(|s| (s, a.trim().to_owned())));
    let Some((s, accel)) = chosen else {
        tracing::warn!(accel = h.ptt.as_str(), "unmuted, but push-to-talk's key is another of Fritz's; the tray still works");
        return None;
    };
    match keys.register(s) {
        Ok(()) => {
            put(store, PTT, s, &accel);
            tracing::info!(accel, "push-to-talk unmuted: its key taken again");
            Some(accel)
        }
        Err(e) => {
            tracing::warn!(accel, error = %e, "unmuted, but couldn't take push-to-talk's key from Windows");
            None
        }
    }
}

/// The rebind, in an order that never leaves the action without a key: the
/// new key is registered, then saved, then swapped into `store`, and only
/// then is the old one let go. A key Windows refuses is never saved; a
/// failed save lets the new key go again. The same key spelled anew is only
/// saved. `save` is given the setting's path and the accelerator. Answers
/// what `save` did, and whether the action moved to a new key (false for
/// the same key respelled): push-to-talk moved must be let go, as its old
/// key's release no longer reaches Fritz.
pub(crate) fn rebind_with(
    keys: &impl Keys,
    store: &Mutex<Vec<Entry>>,
    h: &Hotkeys,
    action: &str,
    accel: &str,
    save: impl FnOnce(&str, &str) -> Result<Settings, String>,
) -> Result<(Settings, bool), String> {
    let accel = accel.trim();
    let bound = with_bound(store, |b| b.clone());
    let new = check(h, action, accel, &bound)?;
    let Some(id) = id_for(action) else {
        return Err(format!("Fritz has no hotkey {action:?}."));
    };
    let old = bound.iter().find(|(_, i, _)| *i == id).map(|(s, _, _)| *s);
    let path = format!("hotkeys.{action}");
    if old == Some(new) {
        let after = save(&path, accel)?;
        put(store, id, new, accel);
        tracing::info!(action, accel, "hotkey saved; it was already bound");
        return Ok((after, false));
    }
    keys.register(new).map_err(|e| refusal(&e, accel))?;
    let after = match save(&path, accel) {
        Ok(after) => after,
        Err(e) => {
            if let Err(u) = keys.unregister(new) {
                tracing::warn!(action, accel, error = %u, "couldn't let go of a key that wasn't saved");
            }
            return Err(e);
        }
    };
    put(store, id, new, accel);
    if let Some(old) = old {
        if let Err(e) = keys.unregister(old) {
            tracing::warn!(action, error = %e, "couldn't let go of the old hotkey");
        }
    }
    tracing::info!(action, accel, "hotkey rebound");
    Ok((after, true))
}

/// `id`'s entry in `store`, replaced or added.
fn put(store: &Mutex<Vec<Entry>>, id: &'static str, s: Shortcut, accel: &str) {
    with_bound(store, |b| match b.iter_mut().find(|(_, i, _)| *i == id) {
        Some(entry) => *entry = (s, id, accel.to_owned()),
        None => b.push((s, id, accel.to_owned())),
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_key_is_shown_by_its_keycaps() {
        for (accel, keys) in [("Ctrl+Alt+F", "Ctrl+Alt+F"), ("Super+F9", "Win+F9"), ("ctrl + CMD+K", "ctrl+Win+K"), ("F13", "F13"), ("", "")] {
            assert_eq!(super::shown(accel), keys, "{accel}");
        }
    }

    use std::cell::RefCell;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    use super::{
        bindings, bound_in, check, chord_problem, hold_esc_with, hold_letter_with, id_in, muted_refusal, mute_with,
        note_letter, parse, rebind_with, refusal, register_with, release_with, with_bound, Entry, Keys, ACTIONS,
        APPS_OWN_KEYS, LEFT, NEEDS_A_MODIFIER, PARK, PROMPT, PTT, PTT_MUTED, THROW,
    };
    use crate::overlay_machine::HOTKEY_ARRANGE;
    use crate::settings::{Hotkeys, Settings};
    use tauri_plugin_global_shortcut::Shortcut;

    fn ids(h: &Hotkeys) -> Vec<(&'static str, String)> {
        bindings(h).into_iter().map(|(_, id, a)| (id, a)).collect()
    }

    fn key(accel: &str) -> Shortcut {
        parse(accel).unwrap()
    }

    #[test]
    fn the_defaults_parse() {
        let d = Hotkeys::default();
        for accel in [&d.prompt, &d.ptt, &d.arrange, &d.park] {
            parse(accel).unwrap();
        }
        assert_eq!(
            ids(&d),
            vec![
                (HOTKEY_ARRANGE, "Ctrl+Alt+A".to_owned()),
                (PARK, "Ctrl+Alt+H".to_owned()),
                (PROMPT, "Ctrl+Alt+F".to_owned()),
                (PTT, "Ctrl+Alt+V".to_owned()),
            ]
        );
    }

    #[test]
    fn the_settings_choose_the_keys() {
        let h = Hotkeys {
            arrange: "Ctrl+Shift+F9".into(),
            park: " Alt+F10 ".into(),
            prompt: "Ctrl+Alt+Shift+F13".into(),
            ..Hotkeys::default()
        };
        assert_eq!(
            ids(&h),
            vec![
                (HOTKEY_ARRANGE, "Ctrl+Shift+F9".to_owned()),
                (PARK, "Alt+F10".to_owned()),
                (PROMPT, "Ctrl+Alt+Shift+F13".to_owned()),
                (PTT, "Ctrl+Alt+V".to_owned()),
            ]
        );
        assert_eq!(bindings(&h)[0].0, parse("Ctrl+Shift+F9").unwrap());
    }

    #[test]
    fn a_key_that_doesnt_parse_falls_back_to_its_default() {
        let h = Hotkeys { park: "Ctrl+Alt+Nope".into(), ..Hotkeys::default() };
        assert_eq!(ids(&h)[1], (PARK, "Ctrl+Alt+H".to_owned()));
    }

    /// A press is told apart by its key: each bound key is its own action,
    /// and a key that isn't ours is nothing.
    #[test]
    fn a_pressed_key_is_the_action_bound_to_it() {
        let h = Hotkeys { arrange: "Ctrl+Shift+F9".into(), ..Hotkeys::default() };
        let store = Mutex::new(bindings(&h));
        assert_eq!(id_in(&store, &key("Ctrl+Shift+F9")), Some(HOTKEY_ARRANGE));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+H")), Some(PARK));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+A")), None, "no longer arrange's");
        *store.lock().unwrap() = Vec::new();
        assert_eq!(id_in(&store, &key("Ctrl+Alt+H")), None);
    }

    /// Two actions on one key: the second gets its default, never the same
    /// key twice (one press would do both).
    #[test]
    fn one_key_never_does_two_things() {
        let h = Hotkeys { park: "Ctrl+Alt+A".into(), ..Hotkeys::default() };
        assert_eq!(
            ids(&h),
            vec![
                (HOTKEY_ARRANGE, "Ctrl+Alt+A".to_owned()),
                (PARK, "Ctrl+Alt+H".to_owned()),
                (PROMPT, "Ctrl+Alt+F".to_owned()),
                (PTT, "Ctrl+Alt+V".to_owned()),
            ]
        );
        // And if the default is the one taken, the action goes without.
        let h = Hotkeys { arrange: "Ctrl+Alt+H".into(), park: "Ctrl+Alt+H".into(), ..Hotkeys::default() };
        assert_eq!(
            ids(&h),
            vec![
                (HOTKEY_ARRANGE, "Ctrl+Alt+H".to_owned()),
                (PROMPT, "Ctrl+Alt+F".to_owned()),
                (PTT, "Ctrl+Alt+V".to_owned()),
            ]
        );
    }

    /// The prompt came last, so it never takes an older action's key: set
    /// to Arrange's, it gets its own default, and Arrange keeps its key.
    #[test]
    fn the_prompt_never_takes_an_older_actions_key() {
        let h = Hotkeys { prompt: "Ctrl+Alt+A".into(), ..Hotkeys::default() };
        assert_eq!(
            ids(&h),
            vec![
                (HOTKEY_ARRANGE, "Ctrl+Alt+A".to_owned()),
                (PARK, "Ctrl+Alt+H".to_owned()),
                (PROMPT, "Ctrl+Alt+F".to_owned()),
                (PTT, "Ctrl+Alt+V".to_owned()),
            ]
        );
        // Arrange set to the prompt's default: the prompt goes without.
        let h = Hotkeys { arrange: "Ctrl+Alt+F".into(), ..Hotkeys::default() };
        assert_eq!(
            ids(&h),
            vec![
                (HOTKEY_ARRANGE, "Ctrl+Alt+F".to_owned()),
                (PARK, "Ctrl+Alt+H".to_owned()),
                (PTT, "Ctrl+Alt+V".to_owned()),
            ]
        );
    }

    /// Push-to-talk came last of all, so it never takes another's key: set
    /// to the prompt's, it gets its own default; a key that doesn't parse
    /// does the same; and with its default taken too, it goes without.
    #[test]
    fn push_to_talk_never_takes_another_actions_key() {
        let h = Hotkeys { ptt: "Ctrl+Alt+F".into(), ..Hotkeys::default() };
        assert_eq!(ids(&h)[3], (PTT, "Ctrl+Alt+V".to_owned()));
        assert_eq!(ids(&h)[2], (PROMPT, "Ctrl+Alt+F".to_owned()));
        let h = Hotkeys { ptt: "Ctrl+Alt+Nope".into(), ..Hotkeys::default() };
        assert_eq!(ids(&h)[3], (PTT, "Ctrl+Alt+V".to_owned()));
        let h = Hotkeys { ptt: "Ctrl+Alt+A".into(), park: "Ctrl+Alt+V".into(), ..Hotkeys::default() };
        assert!(ids(&h).iter().all(|(id, _)| *id != PTT), "{:?}", ids(&h));
    }

    /// Push-to-talk's key, bound under its default because its setting
    /// doesn't parse, is still named as push-to-talk's to a rebind.
    #[test]
    fn a_rebind_onto_push_to_talks_bound_key_names_it() {
        let h = Hotkeys { ptt: "Ctrl+Alt+Nope".into(), ..Hotkeys::default() };
        let bound = bindings(&h);
        assert_eq!(
            check(&h, "prompt", "Ctrl+Alt+V", &bound),
            Err("Ctrl+Alt+V is already Fritz's key to talk to him.".to_owned())
        );
    }

    /// A chord Fritz may hold: Ctrl and Alt together, or Win, or F13 to F24
    /// alone. Ctrl or Alt by itself is an app's own key; no modifier at all
    /// is a key typed everywhere.
    #[test]
    fn what_a_chord_must_be() {
        for ok in [
            "Ctrl+Alt+F", "Ctrl+Alt+Shift+F13", "Ctrl+Super+P", "Super+P", "Shift+Super+K", "F13", "F24",
            "Shift+F24", "Ctrl+F13", "Ctrl+Alt+Space",
        ] {
            assert_eq!(chord_problem(&key(ok)), None, "{ok}");
        }
        for (no, why) in [
            ("F", NEEDS_A_MODIFIER),
            ("Shift+F", NEEDS_A_MODIFIER),
            ("F12", NEEDS_A_MODIFIER),
            ("Shift+F1", NEEDS_A_MODIFIER),
            ("Space", NEEDS_A_MODIFIER),
            ("Ctrl+C", APPS_OWN_KEYS),
            ("Ctrl+Shift+T", APPS_OWN_KEYS),
            ("Ctrl+F5", APPS_OWN_KEYS),
            ("Alt+F", APPS_OWN_KEYS),
            ("Alt+F4", APPS_OWN_KEYS),
            ("Alt+Shift+F9", APPS_OWN_KEYS),
        ] {
            assert_eq!(chord_problem(&key(no)), Some(why), "{no}");
        }
        // Both refusals give the rule itself, so following one never leads
        // to the other.
        for why in [NEEDS_A_MODIFIER, APPS_OWN_KEYS] {
            assert!(why.contains("Ctrl and Alt together") && why.contains("or Win"), "{why}");
        }
        // A Win written as Meta is a Win (the library registers it as one).
        let mut meta = key("Ctrl+P");
        meta.mods = tauri_plugin_global_shortcut::Modifiers::META;
        assert_eq!(chord_problem(&meta), None);
    }

    fn defaults_bound() -> Vec<Entry> {
        bindings(&Hotkeys::default())
    }

    #[test]
    fn a_key_is_checked_before_it_is_bound() {
        let d = Hotkeys::default();
        let bound = defaults_bound();
        // Each action's own default passes, however it is spelled.
        for (action, accel) in [("prompt", "Ctrl+Alt+F"), ("arrange", "ctrl+alt+a"), ("park", " Alt + Ctrl + H ")] {
            assert!(check(&d, action, accel, &bound).is_ok(), "{action} {accel}");
        }
        assert_eq!(check(&d, "prompt", "Ctrl+Alt+Shift+F13", &bound), Ok(key("Ctrl+Alt+Shift+F13")));
        assert_eq!(check(&d, "prompt", "F13", &bound), Ok(key("F13")));
        assert_eq!(check(&d, "park", "Ctrl+Super+P", &bound), Ok(key("Ctrl+Super+P")));
        for (action, accel, says) in [
            ("prompt", "Ctrl+Alt+A", "Ctrl+Alt+A is already Fritz's key to arrange him."),
            ("arrange", "Ctrl+Alt+H", "Ctrl+Alt+H is already Fritz's key to hide or show him."),
            ("park", " Ctrl+Alt+F ", "Ctrl+Alt+F is already Fritz's key to ask him something."),
            ("prompt", "Ctrl+Alt+V", "Ctrl+Alt+V is already Fritz's key to talk to him."),
            ("ptt", "Ctrl+Alt+F", "Ctrl+Alt+F is already Fritz's key to ask him something."),
            ("prompt", "F", NEEDS_A_MODIFIER),
            ("prompt", "Shift+F", NEEDS_A_MODIFIER),
            ("prompt", "Ctrl+S", APPS_OWN_KEYS),
            ("prompt", "Ctrl+Alt+Nope", "Fritz can't use \"Ctrl+Alt+Nope\" as a key: it isn't one he knows."),
            ("prompt", "", "Fritz can't use \"\" as a key: it isn't one he knows."),
            // As Settings' field reads them with AltGr's keys down.
            ("prompt", "Ą", "That types \u{201C}Ą\u{201D} on your keyboard, so it can't be Fritz's: hold Win and the left Alt"),
            ("prompt", "Shift+!", "That types \u{201C}!\u{201D} on your keyboard"),
            ("prompt", "Dead", "That types an accent on your keyboard"),
            ("prompt", "AltGraph", "AltGr types your keyboard's other characters"),
            // Not typed: Win+Alt+A on a Russian keyboard, Ctrl+Alt+Shift+1.
            ("prompt", "Alt+Super+Ф", "Fritz can't use \u{201C}Ф\u{201D} in a key: he knows A to Z, 0 to 9"),
            ("prompt", "Ctrl+Alt+Shift+!", "Fritz can't use \u{201C}!\u{201D} in a key: he knows"),
            ("prompt", "Ctrl+Alt++", "Fritz can't use \u{201C}+\u{201D} in a key: he knows"),
            ("prompt", "Super+Dead", "Fritz can't use an accent in a key: he knows"),
            ("nope", "Ctrl+Alt+Shift+F13", "Fritz has no hotkey \"nope\"."),
        ] {
            let err = check(&d, action, accel, &bound).unwrap_err();
            assert!(err.starts_with(says), "{action} {accel:?}: {err}");
        }
    }

    /// The names Settings' key field gives its keys (pressed.ts) are each the
    /// key pressed: the number pad's apart from the top row's, and a mark
    /// for the key Windows has it on.
    #[test]
    fn the_fields_names_are_the_keys_pressed() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        for name in fixture["hotkeyNames"].as_array().unwrap() {
            let name = name.as_str().unwrap();
            let s: Shortcut = format!("Ctrl+Alt+{name}").parse().unwrap_or_else(|e| panic!("{name}: {e}"));
            let want = match (name.strip_prefix("Num"), name.as_bytes()) {
                (Some(on_the_pad), _) => format!("Numpad{on_the_pad}"),
                (None, [b'0'..=b'9']) => format!("Digit{name}"),
                _ => format!("Key{name}"),
            };
            assert_eq!(s.key.to_string(), want);
        }
        for (mark, vk) in fixture["hotkeyMarks"].as_object().unwrap() {
            let s: Shortcut = format!("Ctrl+Alt+{mark}").parse().unwrap_or_else(|e| panic!("{mark}: {e}"));
            assert_eq!(crate::altgr::vk_of(s.key).map(u64::from), vk.as_u64(), "{mark}");
        }
        // Why the pad's = isn't one of them: it would be E's key.
        assert!("Ctrl+Alt+NumEqual".parse::<Shortcut>().is_ok(), "known, and never given");
    }

    /// What each held key would type, for Settings: of what is held, not of
    /// the setting, and offering none that is another action's.
    #[test]
    fn a_key_that_types_a_character_is_told_with_one_to_have_instead() {
        use super::typing_in;
        use crate::altgr::{tests::{CZECH, POLISH}, Typed};
        let d = Hotkeys::default();
        let store = Mutex::new(bindings(&d));
        let polish = typing_in(&store, &d, &POLISH);
        assert_eq!(polish.keys().copied().collect::<Vec<_>>(), ["arrange", "park", "prompt", "ptt"]);
        let a = Typed { key: "Ctrl+Alt+A".into(), types: "ą".into(), keyboard: "Polish".into(), instead: Some("Super+Alt+A".into()) };
        assert_eq!(polish["arrange"], Some(a));
        assert!(["park", "prompt", "ptt"].iter().all(|n| polish[n].is_none()), "{polish:?}");
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        assert_eq!(serde_json::to_value(&polish).unwrap(), fixture["hotkeysTypedSample"], "as the page reads it");
        let czech = typing_in(&store, &d, &CZECH);
        let types = |n: &str| czech[n].as_ref().map(|t| (t.types.as_str(), t.instead.as_deref()));
        // Win+Alt+F is another's (Fake): the next is offered.
        assert_eq!((types("prompt"), types("ptt")), (Some(("[", Some("Ctrl+Super+Alt+F"))), Some(("@", Some("Super+Alt+V")))));
        // Win+Alt+A is his key to hide him: the next is offered. Set to
        // another, Arrange still holds the key it types with.
        let h = Hotkeys { park: "Alt+Super+A".into(), arrange: "Ctrl+Alt+Nope".into(), ..Hotkeys::default() };
        let taken = typing_in(&Mutex::new(bindings(&h)), &h, &POLISH);
        assert_eq!(taken["arrange"].as_ref().unwrap().instead.as_deref(), Some("Ctrl+Super+Alt+A"));
        assert_eq!(taken["park"], None);
        // No key held, as with push-to-talk muted: none to tell of.
        with_bound(&store, |b| b.retain(|(_, id, _)| *id != PTT));
        assert_eq!(typing_in(&store, &d, &CZECH)["ptt"], None);
    }

    /// A key is another action's both as set and as bound: one that fell
    /// back at start holds its default, and one Windows refused still has
    /// its setting.
    #[test]
    fn another_actions_key_is_its_setting_and_what_it_holds() {
        // Arrange's setting didn't parse, so it holds its default.
        let h = Hotkeys { arrange: "Ctrl+Alt+Nope".into(), ..Hotkeys::default() };
        let bound = bindings(&h);
        let err = check(&h, "prompt", "Ctrl+Alt+A", &bound).unwrap_err();
        assert!(err.contains("to arrange him"), "{err}");
        // A key no action has passes.
        assert!(check(&h, "prompt", "Ctrl+Alt+Shift+F14", &bound).is_ok());
        // Each action's key refused by Windows: not bound, but still its
        // own, named to every other action that would take it.
        let spare = "Ctrl+Alt+Shift+F15";
        for (name, id, does) in ACTIONS {
            let mut h = Hotkeys::default();
            match name {
                "prompt" => h.prompt = spare.into(),
                "arrange" => h.arrange = spare.into(),
                "park" => h.park = spare.into(),
                "ptt" => h.ptt = spare.into(),
                _ => unreachable!("{name}"),
            }
            let bound: Vec<Entry> = bindings(&h).into_iter().filter(|(_, i, _)| *i != id).collect();
            assert!(check(&h, name, spare, &bound).is_ok(), "{name} may still set its own");
            for (other, _, _) in ACTIONS.iter().filter(|(n, _, _)| *n != name) {
                let err = check(&h, other, spare, &bound).unwrap_err();
                assert_eq!(err, format!("{spare} is already Fritz's key to {does}."), "{other} taking {name}'s");
            }
        }
    }

    /// global-hotkey's own text for a key another app holds (error.rs:
    /// `HotKey already registered: {0:?}`), as the plugin flattens it.
    #[test]
    fn a_key_another_app_holds_is_said_so() {
        let held = key("Ctrl+Alt+Shift+F13");
        let err = tauri_plugin_global_shortcut::Error::GlobalHotkey(format!("HotKey already registered: {held:?}"));
        assert_eq!(
            refusal(&err.to_string(), "Ctrl+Alt+Shift+F13"),
            "Another app already uses Ctrl+Alt+Shift+F13: pick another."
        );
        assert_eq!(
            refusal("Unable to register hotkey: Unknown VKCode for F35", "Ctrl+Alt+F35"),
            "Windows wouldn't give Fritz Ctrl+Alt+F35: Unable to register hotkey: Unknown VKCode for F35"
        );
    }

    /// Windows, as a test sees it: every call logged; keys in `held` are
    /// another app's, and `stuck` keys can't be let go. With `watch`, each
    /// call also logs what that list held for that action as it was made.
    #[derive(Default)]
    struct FakeKeys<'a> {
        calls: RefCell<Vec<String>>,
        held: Vec<Shortcut>,
        stuck: Vec<Shortcut>,
        watch: Option<(&'a Mutex<Vec<Entry>>, &'static str)>,
    }

    impl FakeKeys<'_> {
        fn holding(held: &[&str]) -> Self {
            Self { held: held.iter().map(|a| key(a)).collect(), ..Self::default() }
        }

        fn name(s: Shortcut) -> String {
            for accel in [
                "Ctrl+Alt+A", "Ctrl+Alt+H", "Ctrl+Alt+F", "Ctrl+Alt+V", "Ctrl+Alt+Shift+F13", "Ctrl+Alt+Shift+F14",
                "Ctrl+Alt+Esc", "Esc", "Ctrl+V", "Alt+V", "V", "Super+V",
            ] {
                if key(accel) == s {
                    return accel.to_owned();
                }
            }
            format!("{s:?}")
        }

        fn calls(&self) -> Vec<String> {
            self.calls.borrow().clone()
        }

        /// What the watched list held for the watched action, as a call was
        /// made.
        fn seen(&self) -> String {
            self.watch.map_or_else(String::new, |(store, action)| {
                format!(" (the {action}'s then: {})", bound_in(store)[action].as_deref().unwrap_or("none"))
            })
        }
    }

    impl Keys for FakeKeys<'_> {
        fn register(&self, s: Shortcut) -> Result<(), String> {
            self.calls.borrow_mut().push(format!("register {}{}", Self::name(s), self.seen()));
            if self.held.contains(&s) {
                return Err(format!("HotKey already registered: {s:?}"));
            }
            Ok(())
        }

        fn unregister(&self, s: Shortcut) -> Result<(), String> {
            self.calls.borrow_mut().push(format!("unregister {}{}", Self::name(s), self.seen()));
            if self.stuck.contains(&s) {
                return Err(format!("Failed to unregister hotkey: {s:?}"));
            }
            Ok(())
        }
    }

    /// A save that logs itself into a fake's calls and answers `ok`.
    fn saver(calls: &RefCell<Vec<String>>, ok: bool) -> impl FnOnce(&str, &str) -> Result<Settings, String> + '_ {
        move |path, accel| {
            calls.borrow_mut().push(format!("save {path}={accel}"));
            if ok {
                Ok(Settings::default())
            } else {
                Err("Couldn't save the settings: disk full".to_owned())
            }
        }
    }

    fn store() -> Mutex<Vec<Entry>> {
        Mutex::new(defaults_bound())
    }

    /// Esc is Fritz's while he listens and no longer, with push-to-talk's own
    /// modifiers, as those are down already; and no action's, so nothing
    /// that names his keys has it.
    #[test]
    fn esc_is_his_only_while_he_listens() {
        let (keys, store, up) = (FakeKeys::default(), store(), AtomicBool::new(false));
        assert!(!hold_esc_with(&keys, &store, false, &up));
        assert!(keys.calls().is_empty(), "never his before");
        let before = bound_in(&store);
        assert!(hold_esc_with(&keys, &store, true, &up));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Esc")), Some(THROW));
        assert!(hold_esc_with(&keys, &store, true, &up), "asked again, it is his still");
        assert_eq!(bound_in(&store), before);
        assert!(ACTIONS.iter().all(|(_, id, _)| *id != THROW));
        assert_eq!(
            check(&Hotkeys::default(), "park", "Ctrl+Alt+Esc", &store.lock().unwrap()),
            Err("Ctrl+Alt+Esc is already Fritz's key to throw away what you are saying.".to_owned())
        );
        assert!(!hold_esc_with(&keys, &store, false, &up));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Esc")), None);
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Esc", "unregister Ctrl+Alt+Esc"]);
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// Down as the clip it threw away ends, it is his until it comes up, or
    /// its repeats would go to the app in front. That keeps one he has, and
    /// never takes one.
    #[test]
    fn an_esc_that_is_down_is_kept_until_it_comes_up() {
        let (keys, store, down) = (FakeKeys::default(), store(), AtomicBool::new(true));
        assert!(!hold_esc_with(&keys, &store, false, &down), "none is taken for it");
        assert!(keys.calls().is_empty());
        assert!(hold_esc_with(&keys, &store, true, &down));
        assert!(hold_esc_with(&keys, &store, false, &down), "over, and it is down still");
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Esc")), Some(THROW));
        down.store(false, Ordering::SeqCst);
        assert!(!hold_esc_with(&keys, &store, false, &down));
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Esc", "unregister Ctrl+Alt+Esc"]);
    }

    /// Let go of while down (push-to-talk moved, or muted), nobody tells of
    /// it coming up: it is forgotten, or a later clip's Esc would be kept for
    /// good. The new key's isn't taken for it.
    #[test]
    fn an_esc_let_go_of_while_down_is_forgotten() {
        for muted in [false, true] {
            let (keys, store, down) = (FakeKeys::default(), store(), AtomicBool::new(false));
            assert!(hold_esc_with(&keys, &store, true, &down));
            down.store(true, Ordering::SeqCst);
            if muted {
                mute_with(&keys, &store, &Hotkeys::default(), true);
            } else {
                super::put(&store, PTT, key("F13"), "F13");
            }
            assert!(!hold_esc_with(&keys, &store, false, &down));
            assert_eq!(keys.calls().last().unwrap(), "unregister Ctrl+Alt+Esc");
            assert!(!down.load(Ordering::SeqCst));
        }
    }

    /// The modifiers are the key's now, whatever it was as Esc was last had;
    /// a key that stands alone has Esc alone.
    #[test]
    fn esc_goes_with_push_to_talks_own_modifiers() {
        let (keys, store, up) = (FakeKeys::default(), store(), AtomicBool::new(false));
        assert!(hold_esc_with(&keys, &store, true, &up));
        super::put(&store, PTT, key("F13"), "F13");
        assert!(hold_esc_with(&keys, &store, true, &up));
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Esc", "unregister Ctrl+Alt+Esc", "register Esc"]);
        assert_eq!((id_in(&store, &key("Esc")), id_in(&store, &key("Ctrl+Alt+Esc"))), (Some(THROW), None));
        // Quitting lets go of it with the rest.
        release_with(&keys, &store);
        assert!(keys.calls().contains(&"unregister Esc".to_owned()));
    }

    /// Not Esc over another of his keys, nor one another app has, nor with
    /// push-to-talk's key let go of (muted): nothing is thrown away then.
    #[test]
    fn esc_is_left_alone_where_it_cant_be_had() {
        let h = Hotkeys { arrange: "Ctrl+Alt+Escape".into(), ..Hotkeys::default() };
        let (keys, arranges, up) = (FakeKeys::default(), Mutex::new(bindings(&h)), AtomicBool::new(false));
        assert!(!hold_esc_with(&keys, &arranges, true, &up));
        assert_eq!(id_in(&arranges, &key("Ctrl+Alt+Esc")), Some(HOTKEY_ARRANGE));
        assert!(!hold_esc_with(&keys, &arranges, false, &up));
        let muted = store();
        mute_with(&keys, &muted, &Hotkeys::default(), true);
        assert!(!hold_esc_with(&keys, &muted, true, &up));
        assert_eq!(keys.calls(), ["unregister Ctrl+Alt+V"]);
        let (keys, store) = (FakeKeys::holding(&["Ctrl+Alt+Esc"]), store());
        assert!(!hold_esc_with(&keys, &store, true, &up));
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// One Windows won't let go of is still known for his, and tried again.
    #[test]
    fn an_esc_that_isnt_let_go_of_is_tried_again() {
        let (store, up) = (store(), AtomicBool::new(false));
        let stuck = FakeKeys { stuck: vec![key("Ctrl+Alt+Esc")], ..FakeKeys::default() };
        assert!(hold_esc_with(&stuck, &store, true, &up));
        assert!(!hold_esc_with(&stuck, &store, false, &up));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Esc")), Some(THROW));
        let keys = FakeKeys::default();
        assert!(!hold_esc_with(&keys, &store, false, &up));
        assert_eq!(keys.calls(), ["unregister Ctrl+Alt+Esc"]);
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// The letter his key is held by, and how it stands down.
    fn letter(down: Option<&str>) -> Mutex<Option<Shortcut>> {
        Mutex::new(down.map(key))
    }

    /// While push-to-talk's letter is down, so are its chords with fewer
    /// modifiers his, and none of them an action's; up, they are every app's
    /// again. Whether he still listens doesn't come into it.
    #[test]
    fn push_to_talks_letter_goes_nowhere_while_it_is_down() {
        let (keys, store, down) = (FakeKeys::default(), store(), letter(None));
        hold_letter_with(&keys, &store, &down);
        assert!(keys.calls().is_empty(), "never his before");
        let before = bound_in(&store);
        note_letter(&down, PTT, true, &key("Ctrl+Alt+V"));
        hold_letter_with(&keys, &store, &down);
        let mut took = keys.calls();
        took.sort();
        assert_eq!(took, ["register Alt+V", "register Ctrl+V", "register V"]);
        for left in ["Ctrl+V", "Alt+V", "V"] {
            assert_eq!(id_in(&store, &key(left)), Some(LEFT), "{left}");
        }
        assert_eq!(bound_in(&store), before, "no action's key");
        assert!(ACTIONS.iter().all(|(_, id, _)| *id != LEFT));
        hold_letter_with(&keys, &store, &down);
        assert_eq!(keys.calls().len(), 3, "asked again, they are his still");
        // One of them told as pressed is the letter still down.
        note_letter(&down, LEFT, true, &key("V"));
        assert_eq!(*down.lock().unwrap(), Some(key("Ctrl+Alt+V")));
        note_letter(&down, PTT, false, &key("Ctrl+Alt+V"));
        hold_letter_with(&keys, &store, &down);
        let mut gone = keys.calls().split_off(3);
        gone.sort();
        assert_eq!(gone, ["unregister Alt+V", "unregister Ctrl+V", "unregister V"]);
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// Its coming up told by a chord with fewer modifiers, or a press of one
    /// with nothing known to be down, lets go of them all the same: no plain
    /// letter is kept from the PC for good.
    #[test]
    fn a_letter_whose_coming_up_was_missed_is_let_go_of() {
        let (keys, store, down) = (FakeKeys::default(), store(), letter(Some("Ctrl+Alt+V")));
        hold_letter_with(&keys, &store, &down);
        note_letter(&down, LEFT, false, &key("V"));
        hold_letter_with(&keys, &store, &down);
        assert_eq!(*store.lock().unwrap(), defaults_bound());
        note_letter(&down, LEFT, true, &key("V"));
        assert_eq!(*down.lock().unwrap(), None);
    }

    /// Push-to-talk moved or muted while its letter is down: nobody tells of
    /// its coming up, so its chords go at once, and it isn't taken for down
    /// when the key is his again.
    #[test]
    fn a_letter_down_as_its_key_goes_is_forgotten() {
        for muted in [false, true] {
            let (keys, store, down) = (FakeKeys::default(), store(), letter(Some("Ctrl+Alt+V")));
            hold_letter_with(&keys, &store, &down);
            if muted {
                mute_with(&keys, &store, &Hotkeys::default(), true);
            } else {
                super::put(&store, PTT, key("Ctrl+Alt+Shift+F13"), "Ctrl+Alt+Shift+F13");
            }
            hold_letter_with(&keys, &store, &down);
            assert!(store.lock().unwrap().iter().all(|(_, id, _)| *id != LEFT));
            super::put(&store, PTT, key("Ctrl+Alt+V"), "Ctrl+Alt+V");
            hold_letter_with(&keys, &store, &down);
            assert!(store.lock().unwrap().iter().all(|(_, id, _)| *id != LEFT), "not taken again");
        }
        let src = include_str!("hotkeys.rs").replace("\r\n", "\n");
        for name in ["pub fn rebind(", "pub fn mute("] {
            let body = &src[src.find(name).unwrap()..];
            let body = &body[..body.find("\n}\n").unwrap()];
            let work = body.find("_with(&Plugin(app), &BOUND, &").unwrap();
            assert!(work < body.find("hold_letter_with(&Plugin(app), &BOUND, &LETTER);").unwrap(), "{name}");
        }
    }

    /// One Windows has (Win+V), another app, or another of his actions is
    /// left to it; a key that stands alone has none; and quitting lets go of
    /// them with the rest.
    #[test]
    fn a_letters_chords_that_cant_be_had_are_left_alone() {
        let h = Hotkeys { ptt: "Super+Alt+V".into(), ..Hotkeys::default() };
        let (keys, store) = (FakeKeys::holding(&["Super+V"]), Mutex::new(bindings(&h)));
        hold_letter_with(&keys, &store, &letter(Some("Super+Alt+V")));
        assert_eq!(id_in(&store, &key("Super+V")), None);
        assert_eq!((id_in(&store, &key("Alt+V")), id_in(&store, &key("V"))), (Some(LEFT), Some(LEFT)));
        release_with(&keys, &store);
        assert!(keys.calls().contains(&"unregister V".to_owned()));
        assert!(store.lock().unwrap().is_empty());

        let h = Hotkeys { ptt: "Ctrl+Alt+Shift+F13".into(), prompt: "F13".into(), ..Hotkeys::default() };
        let (keys, store) = (FakeKeys::default(), Mutex::new(bindings(&h)));
        hold_letter_with(&keys, &store, &letter(Some("Ctrl+Alt+Shift+F13")));
        assert_eq!(id_in(&store, &key("F13")), Some(PROMPT));
        assert_eq!(keys.calls().len(), 6, "each smaller set of three but the one that is taken: {:?}", keys.calls());

        let h = Hotkeys { ptt: "F13".into(), ..Hotkeys::default() };
        let (keys, store) = (FakeKeys::default(), Mutex::new(bindings(&h)));
        hold_letter_with(&keys, &store, &letter(Some("F13")));
        assert!(keys.calls().is_empty());
    }

    /// Another action's new key that is one of them is refused as
    /// push-to-talk's, which is what it is held for.
    #[test]
    fn a_letters_chord_is_refused_as_push_to_talks() {
        let h = Hotkeys { ptt: "Ctrl+Alt+Shift+V".into(), ..Hotkeys::default() };
        let store = Mutex::new(bindings(&h));
        hold_letter_with(&FakeKeys::default(), &store, &letter(Some("Ctrl+Alt+Shift+V")));
        assert_eq!(
            check(&h, "prompt", "Ctrl+Alt+V", &store.lock().unwrap()),
            Err("Ctrl+Alt+V is already Fritz's key to talk to him.".to_owned())
        );
    }

    /// One Windows won't let go of is still known for his, and tried again.
    #[test]
    fn a_letter_that_isnt_let_go_of_is_tried_again() {
        let (store, down) = (store(), letter(Some("Ctrl+Alt+V")));
        let stuck = FakeKeys { stuck: vec![key("V")], ..FakeKeys::default() };
        hold_letter_with(&stuck, &store, &down);
        note_letter(&down, PTT, false, &key("Ctrl+Alt+V"));
        hold_letter_with(&stuck, &store, &down);
        assert_eq!(id_in(&store, &key("V")), Some(LEFT));
        assert_eq!(id_in(&store, &key("Ctrl+V")), None);
        assert_eq!(
            check(&Hotkeys::default(), "prompt", "V", &store.lock().unwrap()),
            Err(NEEDS_A_MODIFIER.to_owned())
        );
        hold_letter_with(&FakeKeys::default(), &store, &down);
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// The new key is taken, saved, swapped in, and only then the old one
    /// let go: the action always has a key.
    #[test]
    fn a_rebind_takes_the_new_key_before_it_lets_the_old_go() {
        let keys = FakeKeys::default();
        let store = store();
        let d = Hotkeys::default();
        assert!(rebind_with(&keys, &store, &d, "prompt", " Ctrl+Alt+Shift+F13 ", saver(&keys.calls,true)).is_ok());
        assert_eq!(
            keys.calls(),
            ["register Ctrl+Alt+Shift+F13", "save hotkeys.prompt=Ctrl+Alt+Shift+F13", "unregister Ctrl+Alt+F"]
        );
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Shift+F13")), Some(PROMPT));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+F")), None);
        assert_eq!(bound_in(&store)["prompt"].as_deref(), Some("Ctrl+Alt+Shift+F13"));
        assert_eq!(bound_in(&store)["arrange"].as_deref(), Some("Ctrl+Alt+A"), "the others are untouched");
    }

    /// The new key is registered while the old one is still the prompt's,
    /// and the old one let go only once the new one is: at every step a
    /// press finds the prompt by one of them.
    #[test]
    fn the_old_key_is_let_go_only_once_the_new_one_is_bound() {
        let store = store();
        let keys = FakeKeys { watch: Some((&store, "prompt")), ..FakeKeys::default() };
        rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+Alt+Shift+F13", saver(&keys.calls, true)).unwrap();
        assert_eq!(
            keys.calls(),
            [
                "register Ctrl+Alt+Shift+F13 (the prompt's then: Ctrl+Alt+F)",
                "save hotkeys.prompt=Ctrl+Alt+Shift+F13",
                "unregister Ctrl+Alt+F (the prompt's then: Ctrl+Alt+Shift+F13)",
            ]
        );
    }

    /// A key another app holds is refused with the reason: never saved, and
    /// the old key still works.
    #[test]
    fn a_refused_key_leaves_the_old_one_bound() {
        let keys = FakeKeys::holding(&["Ctrl+Alt+Shift+F13"]);
        let store = store();
        let err = rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+Alt+Shift+F13", saver(&keys.calls,true))
            .unwrap_err();
        assert_eq!(err, "Another app already uses Ctrl+Alt+Shift+F13: pick another.");
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Shift+F13"]);
        assert_eq!(id_in(&store, &key("Ctrl+Alt+F")), Some(PROMPT));
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// A save that fails lets the new key go again; the old one is kept.
    #[test]
    fn a_failed_save_lets_the_new_key_go() {
        let keys = FakeKeys::default();
        let store = store();
        let err = rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+Alt+Shift+F13", saver(&keys.calls,false))
            .unwrap_err();
        assert_eq!(err, "Couldn't save the settings: disk full");
        assert_eq!(
            keys.calls(),
            ["register Ctrl+Alt+Shift+F13", "save hotkeys.prompt=Ctrl+Alt+Shift+F13", "unregister Ctrl+Alt+Shift+F13"]
        );
        assert_eq!(*store.lock().unwrap(), defaults_bound());
    }

    /// The same key spelled anew is only saved (registering it again would
    /// be refused as already held), and reported as it is now spelled.
    #[test]
    fn the_same_key_respelled_is_only_saved() {
        let keys = FakeKeys::default();
        let store = store();
        assert!(rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "alt+ctrl+f", saver(&keys.calls,true)).is_ok());
        assert_eq!(keys.calls(), ["save hotkeys.prompt=alt+ctrl+f"]);
        assert_eq!(bound_in(&store)["prompt"].as_deref(), Some("alt+ctrl+f"));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+F")), Some(PROMPT));
        // A failed save changes nothing.
        let keys = FakeKeys::default();
        assert!(rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+Alt+F", saver(&keys.calls,false)).is_err());
        assert_eq!(bound_in(&store)["prompt"].as_deref(), Some("alt+ctrl+f"));
    }

    /// A rebind says whether the action moved to a new key (`set_hotkey`
    /// lets go of push-to-talk moved): not when the key is respelled, and
    /// a refused one is an error, push-to-talk kept on its old key.
    #[test]
    fn a_rebind_says_whether_the_key_moved() {
        let store = store();
        let d = Hotkeys::default();
        let moved = |r: Result<(Settings, bool), String>| r.map(|(_, moved)| moved);
        let keys = FakeKeys::default();
        assert_eq!(moved(rebind_with(&keys, &store, &d, "ptt", "alt+ctrl+v", saver(&keys.calls, true))), Ok(false), "respelled");
        assert_eq!(keys.calls(), ["save hotkeys.ptt=alt+ctrl+v"]);
        let keys = FakeKeys::holding(&["Ctrl+Alt+Shift+F13"]);
        assert!(rebind_with(&keys, &store, &d, "ptt", "Ctrl+Alt+Shift+F13", saver(&keys.calls, true)).is_err());
        assert_eq!(id_in(&store, &key("Ctrl+Alt+V")), Some(PTT), "refused, it keeps its key");
        let keys = FakeKeys::default();
        assert!(rebind_with(&keys, &store, &d, "ptt", "Ctrl+Alt+Shift+F13", saver(&keys.calls, false)).is_err());
        assert_eq!(id_in(&store, &key("Ctrl+Alt+V")), Some(PTT), "unsaved, it keeps its key");
        let keys = FakeKeys::default();
        assert_eq!(moved(rebind_with(&keys, &store, &d, "ptt", "Ctrl+Alt+Shift+F13", saver(&keys.calls, true))), Ok(true));
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Shift+F13", "save hotkeys.ptt=Ctrl+Alt+Shift+F13", "unregister Ctrl+Alt+V"]);
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Shift+F13")), Some(PTT));
        let keys = FakeKeys::default();
        assert_eq!(moved(rebind_with(&keys, &store, &d, "prompt", "Ctrl+Alt+Shift+F14", saver(&keys.calls, true))), Ok(true));
        // An action that had no key gets one: moved, with nothing let go.
        let store = Mutex::new(defaults_bound().into_iter().filter(|(_, id, _)| *id != PTT).collect());
        let keys = FakeKeys::default();
        assert_eq!(moved(rebind_with(&keys, &store, &d, "ptt", "Ctrl+Alt+Shift+F13", saver(&keys.calls, true))), Ok(true));
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Shift+F13", "save hotkeys.ptt=Ctrl+Alt+Shift+F13"]);
    }

    /// An action that had no key (Windows refused it at start) gets one,
    /// with nothing to let go.
    #[test]
    fn an_action_without_a_key_gets_one() {
        let keys = FakeKeys::default();
        let store = Mutex::new(defaults_bound().into_iter().filter(|(_, id, _)| *id != PARK).collect());
        assert_eq!(bound_in(&store)["park"], None);
        assert!(rebind_with(&keys, &store, &Hotkeys::default(), "park", "Ctrl+Alt+Shift+F14", saver(&keys.calls,true)).is_ok());
        assert_eq!(keys.calls(), ["register Ctrl+Alt+Shift+F14", "save hotkeys.park=Ctrl+Alt+Shift+F14"]);
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Shift+F14")), Some(PARK));
    }

    /// A key the check refuses never reaches Windows or the settings; an
    /// old key Windows won't let go is only logged (the new one is bound).
    #[test]
    fn a_refused_check_touches_nothing_and_a_stuck_old_key_is_only_logged() {
        let keys = FakeKeys::default();
        let store = store();
        assert!(rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+Alt+A", saver(&keys.calls,true)).is_err());
        assert!(rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+C", saver(&keys.calls,true)).is_err());
        assert!(keys.calls().is_empty(), "{:?}", keys.calls());
        let keys = FakeKeys { stuck: vec![key("Ctrl+Alt+F")], ..FakeKeys::default() };
        assert!(rebind_with(&keys, &store, &Hotkeys::default(), "prompt", "Ctrl+Alt+Shift+F13", saver(&keys.calls,true)).is_ok());
        assert_eq!(keys.calls().last().map(String::as_str), Some("unregister Ctrl+Alt+F"));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+Shift+F13")), Some(PROMPT));
    }

    /// At start, a key Windows refuses is left out of what is bound, and
    /// reported as no key.
    #[test]
    fn at_start_a_refused_key_is_left_out() {
        let keys = FakeKeys::holding(&["Ctrl+Alt+A"]);
        let store = Mutex::new(Vec::new());
        register_with(&keys, &store, &Hotkeys::default(), false);
        assert_eq!(
            keys.calls(),
            ["register Ctrl+Alt+A", "register Ctrl+Alt+H", "register Ctrl+Alt+F", "register Ctrl+Alt+V"]
        );
        let now = bound_in(&store);
        assert_eq!(now.keys().copied().collect::<Vec<_>>(), ["arrange", "park", "prompt", "ptt"]);
        assert_eq!(now["arrange"], None);
        assert_eq!(now["park"].as_deref(), Some("Ctrl+Alt+H"));
        assert_eq!(now["prompt"].as_deref(), Some("Ctrl+Alt+F"));
        assert_eq!(id_in(&store, &key("Ctrl+Alt+A")), None);
        assert_eq!(id_in(&store, &key("Ctrl+Alt+V")), Some(PTT));
        assert_eq!(now["ptt"].as_deref(), Some("Ctrl+Alt+V"), "push-to-talk's row shows its key");
    }

    /// Muted at start, push-to-talk's key is left to other apps; the others
    /// are taken as ever.
    #[test]
    fn muted_at_start_push_to_talk_s_key_is_left_alone() {
        let keys = FakeKeys::default();
        let store = Mutex::new(Vec::new());
        register_with(&keys, &store, &Hotkeys::default(), true);
        assert_eq!(keys.calls(), ["register Ctrl+Alt+A", "register Ctrl+Alt+H", "register Ctrl+Alt+F"]);
        assert_eq!(bound_in(&store)["ptt"], None);
        assert_eq!(id_in(&store, &key("Ctrl+Alt+V")), None);
    }

    /// Muting lets go of push-to-talk's key, out of the bound list first;
    /// unmuting takes it again, into the list once Windows has given it;
    /// each twice is once.
    #[test]
    fn muting_lets_go_of_push_to_talk_s_key_and_unmuting_takes_it_again() {
        let store = store();
        let d = Hotkeys::default();
        let keys = FakeKeys { watch: Some((&store, "ptt")), ..FakeKeys::default() };
        assert_eq!(mute_with(&keys, &store, &d, true), None);
        assert_eq!(keys.calls(), ["unregister Ctrl+Alt+V (the ptt's then: none)"], "out of the list before");
        assert_eq!(id_in(&store, &key("Ctrl+Alt+V")), None);
        assert_eq!(bound_in(&store)["prompt"].as_deref(), Some("Ctrl+Alt+F"), "the others are untouched");
        let keys = FakeKeys { watch: Some((&store, "ptt")), ..FakeKeys::default() };
        assert_eq!(mute_with(&keys, &store, &d, true), None);
        assert!(keys.calls().is_empty(), "muted again: {:?}", keys.calls());
        assert_eq!(mute_with(&keys, &store, &d, false).as_deref(), Some("Ctrl+Alt+V"));
        assert_eq!(keys.calls(), ["register Ctrl+Alt+V (the ptt's then: none)"], "into the list after");
        assert_eq!(id_in(&store, &key("Ctrl+Alt+V")), Some(PTT));
        let keys = FakeKeys::default();
        assert_eq!(mute_with(&keys, &store, &d, false).as_deref(), Some("Ctrl+Alt+V"), "unmuted again");
        assert!(keys.calls().is_empty(), "{:?}", keys.calls());
    }

    /// Quitting, every key goes, out of the list before: one Windows won't
    /// let go of doesn't keep the rest.
    #[test]
    fn quitting_lets_go_of_every_key() {
        let store = store();
        let stuck = with_bound(&store, |b| b[0].0);
        let keys = FakeKeys { watch: Some((&store, "ptt")), stuck: vec![stuck], ..FakeKeys::default() };
        release_with(&keys, &store);
        let calls = keys.calls();
        assert_eq!(calls.len(), ACTIONS.len(), "{calls:?}");
        assert!(calls.iter().all(|c| c.starts_with("unregister ") && c.ends_with("(the ptt's then: none)")), "{calls:?}");
        assert!(bound_in(&store).values().all(Option::is_none));
    }

    /// Unmuted, push-to-talk takes the setting's key, or, as at start, the
    /// default when the setting's can't be used; none when neither can, and
    /// none when Windows refuses it. A key Windows won't let go of at mute is
    /// only logged: it is no key of ours.
    #[test]
    fn unmuting_takes_the_key_the_start_would() {
        let unbound = || Mutex::new(defaults_bound().into_iter().filter(|(_, id, _)| *id != PTT).collect::<Vec<_>>());
        let with_ptt = |ptt: &str| Hotkeys { ptt: ptt.into(), ..Hotkeys::default() };
        let keys = FakeKeys::default();
        let list = unbound();
        assert_eq!(mute_with(&keys, &list, &with_ptt(" Ctrl+Alt+J "), false).as_deref(), Some("Ctrl+Alt+J"));
        assert_eq!(id_in(&list, &key("Ctrl+Alt+J")), Some(PTT));
        for (ptt, why) in [("Ctrl+Alt+Nope", "unparsed"), ("Ctrl+Alt+F", "the prompt's")] {
            let keys = FakeKeys::default();
            let list = unbound();
            assert_eq!(mute_with(&keys, &list, &with_ptt(ptt), false).as_deref(), Some("Ctrl+Alt+V"), "{why}");
            assert_eq!(keys.calls(), ["register Ctrl+Alt+V"], "{why}");
        }
        let both = Mutex::new(vec![
            (key("Ctrl+Alt+F"), PROMPT, "Ctrl+Alt+F".to_owned()),
            (key("Ctrl+Alt+V"), PARK, "Ctrl+Alt+V".to_owned()),
        ]);
        let keys = FakeKeys::default();
        assert_eq!(mute_with(&keys, &both, &with_ptt("Ctrl+Alt+F"), false), None);
        assert!(keys.calls().is_empty(), "{:?}", keys.calls());
        let keys = FakeKeys::holding(&["Ctrl+Alt+V"]);
        let list = unbound();
        assert_eq!(mute_with(&keys, &list, &Hotkeys::default(), false), None);
        assert_eq!(bound_in(&list)["ptt"], None, "refused, it has no key");
        let keys = FakeKeys { stuck: vec![key("Ctrl+Alt+V")], ..FakeKeys::default() };
        let list = store();
        assert_eq!(mute_with(&keys, &list, &Hotkeys::default(), true), None);
        assert_eq!(id_in(&list, &key("Ctrl+Alt+V")), None, "stuck in Windows, but no key of ours");
    }

    /// Push-to-talk's key isn't set while it is muted; the others' are.
    #[test]
    fn push_to_talk_s_key_is_not_set_while_muted() {
        assert_eq!(muted_refusal("ptt", true), Err(PTT_MUTED.to_owned()));
        assert_eq!(muted_refusal("ptt", false), Ok(()));
        for other in ["prompt", "arrange", "park"] {
            assert_eq!(muted_refusal(other, true), Ok(()), "{other}");
        }
        let src = code(include_str!("hotkeys.rs"));
        let at = src.find("pub fn rebind(").unwrap();
        let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
        let lock = body.find("let _one = REBINDING.lock()").unwrap();
        let refusal = body.find("muted_refusal(action, s.audio.muted)?;").expect("refused in rebind");
        let work = body.find("rebind_with(").unwrap();
        assert!(lock < refusal && refusal < work, "{body}");
    }

    /// The actions a window may name are the fixture's, and each is handled
    /// under its own id.
    #[test]
    fn the_actions_are_the_wire_contract() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let mut names: Vec<&str> = ACTIONS.iter().map(|(n, _, _)| *n).collect();
        names.sort_unstable();
        assert_eq!(fixture["hotkeyActions"], serde_json::json!(names));
        // Settings' Default sends these: the settings' own defaults.
        let d = Hotkeys::default();
        assert_eq!(
            fixture["hotkeyDefaults"],
            serde_json::json!({ "prompt": d.prompt, "arrange": d.arrange, "park": d.park, "ptt": d.ptt })
        );
        assert_eq!(super::id_for("prompt"), Some(PROMPT));
        assert_eq!(super::id_for("arrange"), Some(HOTKEY_ARRANGE));
        assert_eq!(super::id_for("park"), Some(PARK));
        assert_eq!(super::id_for("ptt"), Some(PTT));
    }

    /// This module's code, without its tests.
    fn code(src: &str) -> String {
        let src = src.replace("\r\n", "\n");
        src[..src.find("#[cfg(test)]").unwrap()].to_owned()
    }

    /// The text from `open` (just after a `(`) to its matching `)`.
    fn to_close(s: &str) -> &str {
        let mut depth = 1;
        for (i, c) in s.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return &s[..i];
                    }
                }
                _ => {}
            }
        }
        panic!("unclosed")
    }

    /// The bound list is locked in `with_bound` alone, and nothing given to
    /// it calls the plugin: the handler takes that lock on the main thread,
    /// where the plugin's calls wait.
    #[test]
    fn bound_is_never_held_across_a_plugin_call() {
        let src = code(include_str!("hotkeys.rs"));
        let def = src.find("fn with_bound<").unwrap();
        let body = &src[def..def + src[def..].find("\n}\n").unwrap()];
        let locks: Vec<usize> = src.match_indices(".lock()").map(|(i, _)| i).collect();
        assert_eq!(locks.len(), 8, "one in with_bound, REBINDING's for rebind, mute, hold_esc, hold_letter and release, and the letter's two");
        for at in locks {
            let in_with_bound = at > def && at < def + body.len();
            let named = ["REBINDING", "letter"].iter().any(|l| src[..at].ends_with(l));
            assert!(in_with_bound || named, "a lock outside with_bound: {}", &src[at - 40..at]);
        }
        // Nor is the letter's, which the handler takes too: it is let go of
        // before the first call.
        let letter = &src[src.find("fn hold_letter_with(").unwrap()..];
        let let_go = letter.find("        *down\n    };\n").unwrap();
        assert!(let_go < letter.find("keys.").unwrap());
        let calls: Vec<usize> = src.match_indices("with_bound(").map(|(i, _)| i).collect();
        assert!(calls.len() >= 5, "{}", calls.len());
        for at in calls {
            let args = to_close(&src[at + "with_bound(".len()..]);
            for plugin in ["register(", "unregister(", "global_shortcut", "keys.", "save(", "change_setting"] {
                assert!(!args.contains(plugin), "with_bound given {plugin}: {args}");
            }
        }
    }

    /// One rebind at a time, and only `rebind`, `mute`, `hold_esc`,
    /// `hold_letter` and `release` take that turn: none of those can come
    /// between a rebind's look at the keys and its swap.
    #[test]
    fn only_what_changes_the_keys_takes_the_rebinding_lock() {
        let src = code(include_str!("hotkeys.rs"));
        let uses = src.lines().filter(|l| !l.trim_start().starts_with("//")).filter(|l| l.contains("REBINDING"));
        assert_eq!(uses.count(), 6, "its static, rebind, mute, hold_esc, hold_letter and release");
        for call in ["pub fn rebind(", "pub fn mute(", "pub fn hold_esc(", "pub fn hold_letter(", "pub fn release("] {
            let at = src.find(call).unwrap();
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            assert!(body.contains("let _one = REBINDING.lock()"), "{body}");
        }
        // Whether he listens is asked once its turn has come, not before.
        let esc = &src[src.find("pub fn hold_esc(").unwrap()..];
        assert!(esc.find("REBINDING.lock()").unwrap() < esc.find("&BOUND, listening(), ").unwrap());
    }

    /// What the app binds, reads and rebinds is the one list the handler
    /// finds its keys in: each of the app's calls hands its pure half `BOUND`.
    #[test]
    fn the_app_s_calls_use_the_one_bound_list() {
        let src = code(include_str!("hotkeys.rs"));
        for (call, inner) in [
            ("pub fn register(", "register_with(&Plugin(app), &BOUND, h, muted);"),
            ("pub fn id_of(", "id_in(&BOUND, shortcut)"),
            ("pub fn bound_now(", "bound_in(&BOUND)"),
            ("pub fn rebind(", "rebind_with(&Plugin(app), &BOUND, &s.hotkeys, action, accel,"),
            ("pub fn mute(", "mute_with(&Plugin(app), &BOUND, &h, on)"),
            ("pub fn hold_esc(", "hold_esc_with(&Plugin(app), &BOUND, listening(), &ESC_DOWN)"),
            ("pub fn letter_is(", "note_letter(&LETTER, id, pressed, s);"),
            ("pub fn hold_letter(", "hold_letter_with(&Plugin(app), &BOUND, &LETTER);"),
            ("pub fn release(", "release_with(&Plugin(app), &BOUND);"),
        ] {
            let at = src.find(call).unwrap_or_else(|| panic!("{call}"));
            let body = &src[at..at + src[at..].find("\n}\n").unwrap()];
            assert!(body.contains(inner), "{body}");
        }
    }

    /// The handler never rebinds or calls the plugin: it runs on the main
    /// thread, inside the plugin's lock, where the plugin's calls wait.
    /// Rebinding runs on a blocking worker, from `set_hotkey` alone.
    #[test]
    fn the_handler_never_rebinds() {
        let lib = code(include_str!("lib.rs"));
        let at = lib.find("fn on_shortcut(").unwrap();
        let handler = &lib[at..at + lib[at..].find("\n}\n").unwrap()];
        for (name, src) in [
            ("on_shortcut", handler.to_owned()),
            ("prompt.rs", code(include_str!("prompt.rs"))),
            ("overlay_windows.rs", code(include_str!("overlay_windows.rs"))),
            ("overlay_machine.rs", code(include_str!("overlay_machine.rs"))),
        ] {
            for call in ["hotkeys::rebind", "global_shortcut()", "hotkeys::register("] {
                assert!(!src.contains(call), "{name} calls {call}");
            }
        }
        assert_eq!(lib.matches("hotkeys::rebind(").count(), 1, "one caller");
        let at = lib.find("async fn set_hotkey(").unwrap();
        let body = &lib[at..at + lib[at..].find("\n}\n").unwrap()];
        assert!(body.contains("spawn_blocking(move || hotkeys::rebind("), "{body}");
    }
}
