//! What a brain the owner ran from a folder knows, brought over to the one
//! Fritz runs (plan 19, I7): his database, his memories, his documents, his
//! settings and his bot's token.
//!
//! bring_over.py, with his own Python, looks at the folder and copies what
//! is in it, so that brain is left as it was. The token alone is the shell's
//! to read there and to seal, as ever (secrets.rs). In his folder here:
//! - `bring.new\` is a copy being made, and goes if it isn't done;
//! - `bring.ready\` is a whole one. As he starts next, everything he has here
//!   goes to `bring.old\`, and the copy is then
//! - `bring.in\`, while what is in it takes its place;
//! - `backups\before-bringing-1` is what `bring.old\` is called at the end.
//!
//! Each of these is one rename, and each says what is still to do: he can be
//! cut short anywhere, and goes on from there at his next start.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::brain_host;
use crate::env_file;
use crate::secrets::{self, Discord};
use crate::settings;
use crate::setup::{self, Failed, Steps};
use crate::voice_fetch::rename;

/// What Settings › Brain hears while he is brought over, and at its end: a
/// [`Status`], to the control window alone.
pub const STATUS_EVENT: &str = "bring:status";

const NEW: &str = "bring.new";
const READY: &str = "bring.ready";
const IN: &str = "bring.in";
const OLD: &str = "bring.old";
const BACKUPS: &str = "backups";
/// What in his folder here is this Fritz's own rather than what he knows:
/// it stays. So do the four above.
const STAYS: [&str; 7] = [BACKUPS, "google", "hearing", "logs", "output", "version.txt", ".chat_cookie_secret"];

// ── In its place, as he starts ────────────────────────────────────────────

/// What is in `folder`, by name.
fn names(folder: &Path) -> io::Result<Vec<OsString>> {
    fs::read_dir(folder)?.map(|e| Ok(e?.file_name())).collect()
}

/// `from` moved to `to`, or which it is that can't be.
fn moved(from: &Path, to: &Path) -> Result<(), String> {
    rename(from, to).map_err(|e| {
        let its = from.file_name().unwrap_or_default().to_string_lossy();
        format!("{its} couldn't be moved. Close whatever has it open. ({e})")
    })
}

/// Put what `home` has as `name` by in `old`, and never over what is there:
/// he couldn't be started after that was put by, and a button in Settings
/// has made another since.
fn put_by(home: &Path, name: &OsStr, old: &Path) -> Result<(), String> {
    let from = home.join(name);
    let first = old.join(name);
    if first.exists() && fs::remove_dir(&from).is_ok() {
        return Ok(());
    }
    let more = (2..).map(|n| old.join(format!("{}.{n}", name.to_string_lossy())));
    let free = std::iter::once(first).chain(more).find(|p| !p.exists());
    moved(&from, &free.expect("a name that is free"))
}

/// Put what was brought in the place of what he has here, if anything was.
/// Only while he isn't running, before his folder is looked at: the one who
/// starts him does this first.
pub(crate) fn take_in(home: &Path) -> Result<(), String> {
    let said = |e: io::Error| e.to_string();
    let [ready, coming, old] = [READY, IN, OLD].map(|n| home.join(n));
    if ready.try_exists().map_err(said)? {
        fs::create_dir_all(&old).map_err(said)?;
        for name in names(home).map_err(said)? {
            let its = name.to_string_lossy();
            if !STAYS.iter().any(|s| its.eq_ignore_ascii_case(s)) && !its.starts_with("bring.") {
                put_by(home, &name, &old)?;
            }
        }
        moved(&ready, &coming)?;
    }
    if coming.try_exists().map_err(said)? {
        for name in names(&coming).map_err(said)? {
            let to = home.join(&name);
            if to.exists() {
                put_by(home, &name, &old)?;
            }
            moved(&coming.join(&name), &to)?;
        }
        fs::remove_dir(&coming).map_err(said)?;
        tracing::info!("what was brought over is in its place");
    }
    if old.try_exists().map_err(said)? {
        let backups = home.join(BACKUPS);
        fs::create_dir_all(&backups).map_err(said)?;
        let aside = (1..).map(|n| backups.join(format!("before-bringing-{n}"))).find(|p| !p.exists());
        moved(&old, &aside.expect("a number that is free"))?;
    }
    Ok(())
}

/// Whether his folder is to stay as it is. While a whole copy waits for his
/// next start, or is part of the way in, what is changed there would only be
/// set aside with the rest.
pub(crate) fn settled(home: &Path) -> Result<(), String> {
    // OLD is there from before IN is until after.
    if [READY, OLD].iter().any(|n| home.join(n).exists()) {
        return Err("What was brought over takes its place as he starts again. Try once he has, or press Restart in Settings › Brain.".to_owned());
    }
    Ok(())
}

/// Take away a copy that was never done. At start, and before another.
pub fn clear_unfinished(home: &Path) -> io::Result<()> {
    match fs::remove_dir_all(home.join(NEW)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

// ── What is said of it ────────────────────────────────────────────────────

/// What is in the folder the owner chose, as bring_over.py's `look` says it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Found {
    pub folder: String,
    /// He is running from there now, and has to be stopped first.
    pub running: bool,
    pub conversations: u64,
    pub documents: u64,
    /// All there is to copy.
    pub bytes: u64,
    /// When he last kept something there, in seconds since 1970.
    pub used: i64,
    /// What he does otherwise from then on, in a sentence each.
    pub missed: Vec<String>,
    /// Whether he is on Discord there: the shell's own word, as it alone
    /// reads the token.
    #[serde(default)]
    pub discord: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
}

/// How it stands, for the page.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Status {
    /// What is in the folder chosen last, until it is brought.
    pub found: Option<Found>,
    /// He is being brought over: how far.
    pub bringing: Option<Progress>,
    /// Why the last look, or the last bringing, came to nothing.
    pub failed: Option<String>,
    /// He was brought over since Fritz started, and is started with it.
    pub brought: bool,
}

// ── The bringing ──────────────────────────────────────────────────────────

/// bring_over.py's answer to `bring`.
#[derive(Deserialize)]
struct Copied {
    /// This desk is to be linked to his owner.
    link_desk: bool,
}

pub struct Bring {
    /// His data folder.
    home: PathBuf,
    /// This desk's id, as his settings have it now.
    client_id: fn() -> String,
    steps: Arc<dyn Steps>,
    /// Have him start anew, once he has finished what he is saying.
    restart: Arc<dyn Fn() + Send + Sync>,
    status: Arc<Mutex<Status>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The one for the brain beside him, if there is one. `restart` is taken
/// from the first who asks.
pub fn get(restart: fn()) -> Result<&'static Bring, String> {
    static BRING: OnceLock<Bring> = OnceLock::new();
    brain_host::pack().ok_or(brain_host::NO_PACK)?;
    Ok(BRING.get_or_init(|| {
        let client_id = || settings::peek(|s| s.brain.client_id.clone());
        Bring::new(brain_host::home(), client_id, Arc::new(setup::Packed("bring_over.py")), Arc::new(restart))
    }))
}

/// His bot's token in `folder`, by itself in his settings there or in the
/// older config.json, as he finds it.
fn token_in(folder: &Path) -> Option<String> {
    let older = || {
        let text = fs::read(folder.join("config.json")).ok()?;
        Some(serde_json::from_slice::<Value>(&text).ok()?.get("discord_bot_token")?.as_str()?.to_owned())
    };
    let whole = |t: String| Some(t.trim().to_owned()).filter(|t| !t.is_empty() && t.bytes().all(|b| b.is_ascii_graphic()));
    env_file::read(folder).ok().and_then(|env| env_file::get(&env, "DISCORD_BOT_TOKEN")).and_then(whole).or_else(|| older().and_then(whole))
}

impl Bring {
    pub(crate) fn new(home: PathBuf, client_id: fn() -> String, steps: Arc<dyn Steps>, restart: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self { home, client_id, steps, restart, status: Arc::default() }
    }

    pub fn status(&self) -> Status {
        lock(&self.status).clone()
    }

    /// Look at what is in `folder`. Waits.
    pub fn look(&self, folder: &Path) -> Status {
        {
            let mut now = lock(&self.status);
            if now.bringing.is_some() {
                return now.clone();
            }
            *now = Status::default();
        }
        // The names of what this PC's environment sets, and not to what: of
        // his settings there, he is told nothing here.
        let pc: Vec<String> = std::env::vars_os().filter_map(|(name, _)| name.into_string().ok()).collect();
        let asked = json!({ "folder": folder, "home": self.home, "pc": pc });
        let found = self.steps.take("look", &asked, Some(setup::ASKING), &|_| {}, &mut |_| {}).and_then(setup::read::<Found>);
        let mut now = lock(&self.status);
        // One begun while this looked has its own folder.
        if now.bringing.is_none() {
            *now = match found {
                Ok(f) => Status { found: Some(Found { discord: token_in(Path::new(&f.folder)).is_some(), ..f }), ..Status::default() },
                Err(e) => Status { failed: Some(e.say), ..Status::default() },
            };
        }
        now.clone()
    }

    /// Bring over what was found, on a thread of its own: how it stands as
    /// it begins. `tell` hears the rest.
    pub fn bring(&self, tell: impl Fn(&Status) + Send + 'static) -> Result<Status, String> {
        let (folder, first) = {
            let mut now = lock(&self.status);
            if now.bringing.is_some() {
                return Ok(now.clone());
            }
            let found = now.found.as_ref().ok_or("Choose the folder he was run from first.")?;
            let (folder, total) = (found.folder.clone(), found.bytes);
            settled(&self.home)?;
            now.bringing = Some(Progress { done: 0, total });
            now.failed = None;
            (folder, now.clone())
        };
        let (home, desk, steps) = (self.home.clone(), brain_host::desk_identity(&(self.client_id)()), self.steps.clone());
        let (status, restart) = (self.status.clone(), self.restart.clone());
        let spawned = std::thread::Builder::new().name("bring-over".into()).spawn(move || {
            let done = copied(&*steps, &home, Path::new(&folder), &desk, &mut |p| {
                let now = {
                    let mut now = lock(&status);
                    now.bringing = Some(p);
                    now.clone()
                };
                tell(&now);
            });
            let brought = done.is_ok();
            let now = {
                let mut now = lock(&status);
                now.bringing = None;
                match done {
                    Ok(()) => *now = Status { brought: true, ..Status::default() },
                    Err(e) => {
                        tracing::warn!(why = %e.why, "he couldn't be brought over");
                        let _ = clear_unfinished(&home);
                        now.failed = Some(e.say);
                    }
                }
                now.clone()
            };
            tell(&now);
            if brought {
                tracing::info!("he is brought over: he starts with it");
                restart();
            }
        });
        if let Err(e) = spawned {
            lock(&self.status).bringing = None;
            return Err(format!("It couldn't be begun: {e}"));
        }
        Ok(first)
    }
}

/// Make the whole copy in `home`, for his next start.
fn copied(steps: &dyn Steps, home: &Path, folder: &Path, desk: &str, got: &mut dyn FnMut(Progress)) -> Result<(), Failed> {
    let into = home.join(NEW);
    let refused = |what: &str, e: io::Error| Failed::from(format!("{what}: {e}. Nothing has changed here."));
    clear_unfinished(home).map_err(|e| refused("What was left of the last try couldn't be taken away", e))?;
    fs::create_dir_all(home).map_err(|e| refused("His folder here couldn't be made", e))?;
    let asked = json!({ "folder": folder, "home": home, "into": into, "desk": desk });
    let done = steps.take("bring", &asked, None, &|_| {}, &mut |p| {
        if let Ok(p) = serde_json::from_value(p.clone()) {
            got(p);
        }
    });
    let done: Copied = done.and_then(setup::read)?;
    match token_in(folder) {
        Some(token) => secrets::keep_discord(&into, &token)?,
        // Never on Discord there: the bot he has here stays his.
        None if secrets::discord(home) != Discord::No => {
            fs::copy(home.join(secrets::FILE), into.join(secrets::FILE)).map_err(|e| refused("His bot's token couldn't be kept", e))?;
        }
        None => {}
    }
    if done.link_desk {
        setup::link_to_owner(&into, desk)?;
    }
    rename(&into, &home.join(READY)).map_err(|e| refused("The copy couldn't be finished", e))
}

// ── The folder ────────────────────────────────────────────────────────────

/// Have the owner choose a folder, in Windows' own window over the window
/// `over`; None when they don't. Waits for them.
pub fn choose_folder(over: isize) -> Result<Option<PathBuf>, String> {
    crate::autostart::with_com(move || {
        use windows::core::w;
        use windows::Win32::Foundation::{ERROR_CANCELLED, HWND};
        let said = |e: windows::core::Error| format!("The window to choose a folder in didn't open: {}", e.message());
        let dialog = folder_dialog().map_err(said)?;
        // SAFETY: the dialog is this thread's own, with COM started on it, and
        // the window it is over is Fritz's, or none by the time it opens,
        // which Windows answers with an error.
        unsafe {
            dialog.SetTitle(w!("Where you ran him from")).map_err(said)?;
            match dialog.Show(Some(HWND(over as *mut _))) {
                Err(e) if e.code() == ERROR_CANCELLED.to_hresult() => return Ok(None),
                shown => shown.map_err(said)?,
            }
            chosen(&dialog).map(Some).map_err(said)
        }
    })
}

/// The window itself, for one folder that is on a disk.
fn folder_dialog() -> windows::core::Result<windows::Win32::UI::Shell::IFileOpenDialog> {
    use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
    use windows::Win32::UI::Shell::{
        FileOpenDialog, IFileOpenDialog, FOS_DONTADDTORECENT, FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS,
    };
    // SAFETY: plain COM calls on an object made here, with COM started by
    // whoever asks.
    unsafe {
        let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
        let options = dialog.GetOptions()?;
        dialog.SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_DONTADDTORECENT)?;
        Ok(dialog)
    }
}

/// The folder chosen in `dialog`.
fn chosen(dialog: &windows::Win32::UI::Shell::IFileOpenDialog) -> windows::core::Result<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::SIGDN_FILESYSPATH;
    // SAFETY: the name is Windows' own zero-ended string, copied before it is
    // given back, once.
    unsafe {
        let name = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
        let path = OsString::from_wide(name.as_wide());
        CoTaskMemFree(Some(name.0.cast_const().cast()));
        Ok(path.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    const DESK: &str = "desktop-nick-pc";
    const TOKEN: &str = "a-token.that-is.nobodys";

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fritz-bring-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("his")).unwrap();
        fs::create_dir_all(d.join("brain")).unwrap();
        d
    }

    fn put(at: &Path, files: &[(&str, &str)]) {
        for (name, holds) in files {
            let path = at.join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, holds).unwrap();
        }
    }

    /// Every file under `at`, by its name there, and what it holds.
    fn all(at: &Path) -> Vec<(String, String)> {
        let mut found = Vec::new();
        let mut left = vec![at.to_path_buf()];
        while let Some(d) = left.pop() {
            for e in fs::read_dir(d).unwrap().flatten() {
                if e.path().is_dir() {
                    left.push(e.path());
                } else {
                    let name = e.path().strip_prefix(at).unwrap().to_string_lossy().replace('\\', "/");
                    found.push((name, String::from_utf8_lossy(&fs::read(e.path()).unwrap()).into_owned()));
                }
            }
        }
        found.sort();
        found
    }

    // ── In its place ──────────────────────────────────────────────────────

    const HERE: [(&str, &str); 16] = [
        (".chat_cookie_secret", "c"), (".env", "here"), ("audit.log", "here"), ("backups/fritz-0.6.0.db", "b"),
        ("chroma_store/one/data.bin", "here"), ("fritz.db", "here"), ("fritz.db-wal", "here"), ("google/lib/x", "g"), ("hearing/lib/x", "h"), ("input/mine.txt", "here"),
        ("logs/brain.log", "l"), ("mine.db", "here"), ("output/a.png", "o"), ("secrets.bin", "here"), ("version.txt", "0.7.0"),
        ("workspaces/a/w", "here"),
    ];
    const BROUGHT: [(&str, &str); 5] = [
        (".env", "his"), ("chroma_store/two/data.bin", "his"), ("fritz.db", "his"), ("input/paper.txt", "his"), ("secrets.bin", "his"),
    ];

    /// What there is once he is in his place: what he had here aside, whole,
    /// and only this Fritz's own things left where they were.
    fn after(aside: &str) -> Vec<(String, String)> {
        let mut want: Vec<_> = HERE
            .iter()
            .map(|(n, h)| (if *h == "here" { format!("backups/{aside}/{n}") } else { (*n).to_owned() }, (*h).to_owned()))
            .chain(BROUGHT.iter().map(|(n, h)| ((*n).to_owned(), (*h).to_owned())))
            .collect();
        want.sort();
        want
    }

    #[test]
    fn what_was_brought_takes_the_place_of_what_he_had() {
        let home = scratch("in-place").join("brain");
        put(&home, &HERE);
        let before = all(&home);
        take_in(&home).unwrap();
        assert_eq!(all(&home), before, "nothing was brought");
        settled(&home).unwrap();
        // One never done isn't put anywhere.
        put(&home.join(NEW), &BROUGHT);
        take_in(&home).unwrap();
        settled(&home).unwrap();
        assert_eq!(all(&home).len(), before.len() + BROUGHT.len());

        rename(&home.join(NEW), &home.join(READY)).unwrap();
        settled(&home).unwrap_err();
        take_in(&home).unwrap();
        assert_eq!(all(&home), after("before-bringing-1"));
        settled(&home).unwrap();

        // And again: beside the first.
        put(&home.join(READY), &[("fritz.db", "second")]);
        take_in(&home).unwrap();
        assert_eq!(fs::read_to_string(home.join("fritz.db")).unwrap(), "second");
        assert_eq!(all(&home.join("backups/before-bringing-2")), BROUGHT.map(|(n, h)| (n.to_owned(), h.to_owned())));
        assert_eq!(all(&home.join("backups/before-bringing-1")).len(), 9);
    }

    /// Cut short after any of its renames, he goes on from there.
    #[test]
    fn it_goes_on_from_wherever_it_was_cut_short() {
        let out = [".env", "audit.log", "chroma_store", "fritz.db", "fritz.db-wal", "input", "mine.db", "secrets.bin", "workspaces"];
        let inside = [".env", "chroma_store", "fritz.db", "input", "secrets.bin"];
        for cut in 0..=out.len() + inside.len() + 3 {
            let home = scratch("cut").join("brain");
            put(&home, &HERE);
            put(&home.join(READY), &BROUGHT);
            let (ready, coming, old) = (home.join(READY), home.join(IN), home.join(OLD));
            let mut steps: Vec<(PathBuf, PathBuf)> = out.iter().map(|n| (home.join(n), old.join(n))).collect();
            steps.push((ready, coming.clone()));
            steps.extend(inside.iter().map(|n| (coming.join(n), home.join(n))));
            fs::create_dir(&old).unwrap();
            for (from, to) in steps.iter().take(cut) {
                fs::rename(from, to).unwrap();
            }
            if cut > steps.len() {
                fs::remove_dir(&coming).unwrap();
            }
            settled(&home).unwrap_err();
            take_in(&home).unwrap();
            assert_eq!(all(&home), after("before-bringing-1"), "cut after {cut}");
            assert!([READY, IN, OLD].iter().all(|n| !home.join(n).exists()), "cut after {cut}");
        }
    }

    /// Something of his held open by another program: he isn't started, and
    /// the next try goes on. What Settings' buttons made meanwhile is set
    /// aside too, and over nothing.
    #[test]
    fn one_that_is_in_use_is_tried_again() {
        use std::os::windows::fs::OpenOptionsExt;
        let home = scratch("in-use").join("brain");
        put(&home, &HERE);
        put(&home.join(READY), &BROUGHT);
        fs::create_dir(home.join("temp_images")).unwrap();
        let hold = |name: &str| fs::File::options().read(true).share_mode(0).open(home.join(name)).unwrap();
        let held = hold("workspaces/a/w");
        let why = take_in(&home).unwrap_err();
        assert!(why.starts_with("workspaces couldn't be moved. "), "{why}");
        // An empty folder made since is nothing to keep.
        fs::create_dir(home.join("chroma_store")).unwrap();
        put(&home, &[(".env", "since"), ("input/since.txt", "since")]);
        take_in(&home).unwrap_err();
        put(&home, &[(".env", "later")]);
        drop(held);
        let held = hold(&format!("{READY}/input/paper.txt"));
        take_in(&home).unwrap_err();
        drop(held);
        // On the way in as well.
        rename(&home.join(READY), &home.join(IN)).unwrap();
        fs::create_dir(home.join("chroma_store")).unwrap();
        put(&home, &[("input/last.txt", "last")]);
        take_in(&home).unwrap();
        let aside = home.join("backups/before-bringing-1");
        assert!(aside.join("temp_images").is_dir() && !aside.join("chroma_store.2").exists());
        let mut want = after("before-bringing-1");
        let since = [(".env.2", "since"), (".env.3", "later"), ("input.2/since.txt", "since"), ("input.3/last.txt", "last")];
        want.extend(since.map(|(n, h)| (format!("backups/before-bringing-1/{n}"), h.to_owned())));
        want.sort();
        assert_eq!(all(&home), want);
    }

    #[test]
    fn he_is_started_only_once_it_is_in_its_place() {
        let host = include_str!("brain_host.rs");
        let ready = &host[host.find("fn made_ready(").unwrap()..];
        let at = ["crate::bring::take_in(home)", "furnish(home, client_id)", "back_up(home, version)", "secrets::discord(home)"]
            .map(|step| ready.find(step).expect(step));
        assert!(at.is_sorted());
    }

    /// Setup and this each run the brain's program that has their steps.
    #[test]
    fn each_step_asked_for_is_in_the_program_that_is_run() {
        let setup = include_str!("setup.rs");
        assert!(setup.contains("pack.command(self.0, "));
        for (its, name, program) in [
            (setup, "setup_steps.py", include_str!("../../../setup_steps.py")),
            (include_str!("bring.rs"), "bring_over.py", include_str!("../../../bring_over.py")),
        ] {
            let code = its.split("#[cfg(test)]").next().unwrap();
            assert!(code.contains(&format!("Packed(\"{name}\"))")), "{name}");
            let steps = program.split("\nSTEPS").nth(1).unwrap();
            let asked: Vec<&str> = code.split(".take(\"").skip(1).map(|s| s.split('"').next().unwrap()).collect();
            assert!(asked.len() > 1 && asked.iter().all(|s| steps.contains(&format!("\"{s}\": "))), "{name}: {asked:?}");
        }
    }

    // ── The bringing ──────────────────────────────────────────────────────

    type Act = Box<dyn Fn(&str, &Value, &mut dyn FnMut(&Value)) -> Result<Value, Failed> + Send + Sync>;
    struct Told(Act, Mutex<Vec<(String, Value, bool)>>);

    impl Steps for Told {
        fn take(
            &self,
            step: &str,
            asked: &Value,
            most: Option<Duration>,
            _: &dyn Fn(Arc<brain_host::Job>),
            progress: &mut dyn FnMut(&Value),
        ) -> Result<Value, Failed> {
            lock(&self.1).push((step.to_owned(), asked.clone(), most.is_some()));
            (self.0)(step, asked, progress)
        }
    }

    struct Case {
        bring: Bring,
        steps: Arc<Told>,
        folder: PathBuf,
        told: mpsc::Receiver<Status>,
        tell: mpsc::Sender<Status>,
        restarts: mpsc::Receiver<()>,
    }

    impl Case {
        fn new(name: &str, act: Act) -> Self {
            let at = scratch(name);
            let steps = Arc::new(Told(act, Mutex::default()));
            let (tell, told) = mpsc::channel();
            let (again, restarts) = mpsc::channel();
            let again = Mutex::new(again);
            let restart = Arc::new(move || lock(&again).send(()).unwrap());
            let bring = Bring::new(at.join("brain"), || "nick-pc".to_owned(), steps.clone(), restart);
            Self { bring, steps, folder: at.join("his"), told, tell, restarts }
        }

        fn start(&self) -> Result<Status, String> {
            let tell = self.tell.clone();
            self.bring.bring(move |s| tell.send(s.clone()).unwrap())
        }

        /// All that is said until it is over.
        fn to_the_end(&self) -> Vec<Status> {
            let mut all = Vec::new();
            loop {
                all.push(self.told.recv_timeout(Duration::from_secs(20)).unwrap());
                if all.last().unwrap().bringing.is_none() {
                    return all;
                }
            }
        }
    }

    fn found(folder: &Value) -> Value {
        json!({ "event": "done", "folder": folder, "running": false, "conversations": 3, "documents": 2, "bytes": 900,
                "used": 1_700_000_000, "missed": ["He isn't on Telegram."] })
    }

    /// Looks, and copies a settings file that has `env`.
    fn copies(env: &'static str, link: bool) -> Act {
        Box::new(move |step, asked, progress| {
            if step == "look" {
                return Ok(found(&asked["folder"]));
            }
            assert!(Path::new(asked["home"].as_str().unwrap()).is_dir());
            put(Path::new(asked["into"].as_str().unwrap()), &[(".env", env), ("fritz.db", "his")]);
            progress(&json!({ "event": "progress", "done": 0, "total": 1000 }));
            progress(&json!({ "event": "progress", "done": 1000, "total": 1000 }));
            Ok(json!({ "event": "done", "link_desk": link }))
        })
    }

    #[test]
    fn he_is_brought_over_and_starts_with_it() {
        let c = Case::new("whole", copies("ROOT_USER=web-owner\r\nIDENTITY_LINKS=web-owner=discord-1\r\n", true));
        put(&c.folder, &[(".env", &format!("DISCORD_BOT_TOKEN={TOKEN}\n"))]);
        put(&c.bring.home.join(NEW), &[("left.txt", "of one that was cut short")]);
        let s = c.bring.look(&c.folder);
        let f = s.found.clone().unwrap();
        assert_eq!((f.conversations, f.documents, f.bytes, f.discord), (3, 2, 900, true));
        assert_eq!(s, c.bring.status());
        assert_eq!(c.start().unwrap(), Status { bringing: Some(Progress { done: 0, total: 900 }), ..s.clone() });
        let said = c.to_the_end();
        assert_eq!(said[..2], [0, 1000].map(|done| Status { bringing: Some(Progress { done, total: 1000 }), ..s.clone() }));
        assert_eq!(said[2..], [Status { brought: true, ..Status::default() }]);
        c.restarts.recv_timeout(Duration::from_secs(20)).expect("he starts with it");
        assert!(c.restarts.try_recv().is_err(), "once");

        let (home, ready) = (&c.bring.home, c.bring.home.join(READY));
        assert_eq!(all(home).iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(), [".env", "fritz.db", "secrets.bin"].map(|n| format!("{READY}/{n}")));
        assert!(secrets::discord(&ready) == Discord::Token(TOKEN.to_owned()));
        let env = env_file::read(&ready).unwrap();
        assert_eq!(env_file::get(&env, "IDENTITY_LINKS").unwrap(), format!("web-owner=discord-1,{DESK}=discord-1"));
        let asked = lock(&c.steps.1).clone();
        let (folder, home, into) = (&c.folder, &c.bring.home, c.bring.home.join(NEW));
        let (look, mut given, timed) = asked[0].clone();
        let pc = given.as_object_mut().unwrap().remove("pc").unwrap();
        assert_eq!((look.as_str(), given, timed), ("look", json!({ "folder": folder, "home": home }), true));
        let mut named: Vec<String> = serde_json::from_value(pc).unwrap();
        let mut set: Vec<String> = std::env::vars_os().map(|(name, _)| name.into_string().unwrap()).collect();
        named.sort();
        set.sort();
        assert_eq!(named, set, "by name alone");
        assert_eq!(asked[1], ("bring".to_owned(), json!({ "folder": folder, "home": home, "into": into, "desk": DESK }), false));
        assert!(!format!("{asked:?}{:?}", c.bring.status()).contains(TOKEN));

        // Another waits until this one is in its place.
        c.bring.look(&c.folder);
        assert!(c.start().unwrap_err().contains("Restart"));
        assert!(c.bring.status().bringing.is_none());
        take_in(home).unwrap();
        c.start().unwrap();
        c.to_the_end();
    }

    #[test]
    fn the_bot_he_has_here_stays_his_where_there_was_none() {
        let c = Case::new("no-token", copies("ROOT_USER=web-owner\r\n", false));
        secrets::keep_discord(&c.bring.home, TOKEN).unwrap();
        assert!(!c.bring.look(&c.folder).found.unwrap().discord);
        c.start().unwrap();
        c.to_the_end();
        let ready = c.bring.home.join(READY);
        assert!(secrets::discord(&ready) == Discord::Token(TOKEN.to_owned()));
        assert_eq!(env_file::read(&ready).unwrap(), "ROOT_USER=web-owner\r\n", "and the desk isn't linked unasked");
        // Nor any made up.
        let c = Case::new("none-at-all", copies("", false));
        fs::remove_dir(&c.bring.home).unwrap();
        c.bring.look(&c.folder);
        c.start().unwrap();
        assert!(c.to_the_end().last().unwrap().brought);
        assert!(secrets::discord(&c.bring.home.join(READY)) == Discord::No);
    }

    #[test]
    fn one_that_fails_leaves_him_as_he_was() {
        let c = Case::new("fails", Box::new(|step, asked, _| {
            if step == "look" {
                return Ok(found(&asked["folder"]));
            }
            put(Path::new(asked["into"].as_str().unwrap()), &[("fritz.db", "half")]);
            Err(Failed { why: "copy".to_owned(), say: "It couldn't be read.".to_owned() })
        }));
        put(&c.bring.home, &[("fritz.db", "here")]);
        assert!(c.start().unwrap_err().contains("Choose"), "nothing was looked at");
        let s = c.bring.look(&c.folder);
        c.start().unwrap();
        assert_eq!(c.to_the_end(), [Status { failed: Some("It couldn't be read.".to_owned()), ..s }], "and it can be tried again");
        assert_eq!(all(&c.bring.home), [("fritz.db".to_owned(), "here".to_owned())]);
        assert!(c.restarts.try_recv().is_err());
        assert_eq!(c.start().unwrap().failed, None);
        c.to_the_end();
    }

    #[test]
    fn a_folder_that_isnt_his_is_said_to_be() {
        let c = Case::new("not-his", Box::new(|_, _, _| Err(Failed { why: "not_his".to_owned(), say: "Not his.".to_owned() })));
        let s = c.bring.look(&c.folder);
        assert_eq!(s, Status { failed: Some("Not his.".to_owned()), ..Status::default() });
        assert!(c.start().is_err());
    }

    /// While he is brought over, neither a look nor another click does
    /// anything to it.
    #[test]
    fn one_at_a_time() {
        let (go, wait) = mpsc::channel::<()>();
        let wait = Mutex::new(wait);
        let copy = copies("", false);
        let c = Case::new("one", Box::new(move |step, asked, progress| {
            if step == "bring" {
                lock(&wait).recv().unwrap();
            }
            copy(step, asked, progress)
        }));
        c.bring.look(&c.folder);
        let first = c.start().unwrap();
        assert_eq!(c.start().unwrap(), first);
        assert_eq!(c.bring.look(Path::new("another")), first);
        go.send(()).unwrap();
        c.to_the_end();
        assert_eq!(lock(&c.steps.1).iter().map(|(s, ..)| s.clone()).collect::<Vec<_>>(), ["look", "bring"]);
    }

    /// Nothing found before can be brought while another folder is looked at,
    /// and a look that ends late says nothing of one begun since.
    #[test]
    fn a_look_that_ends_late_changes_nothing() {
        let (go, wait) = mpsc::channel::<()>();
        let (go_on, waits_too) = mpsc::channel::<()>();
        let (wait, waits_too) = (Mutex::new(wait), Mutex::new(waits_too));
        let copy = copies("", false);
        let c = Case::new("late", Box::new(move |step, asked, progress| {
            match step {
                "bring" => lock(&waits_too).recv_timeout(Duration::from_secs(20)).unwrap(),
                _ if asked["folder"] == "slow" => lock(&wait).recv_timeout(Duration::from_secs(20)).unwrap(),
                _ => {}
            }
            copy(step, asked, progress)
        }));
        c.bring.look(&c.folder);
        std::thread::scope(|s| {
            let late = s.spawn(|| c.bring.look(Path::new("slow")));
            let since = std::time::Instant::now();
            while lock(&c.steps.1).len() < 2 {
                assert!(since.elapsed() < Duration::from_secs(20));
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(c.bring.status(), Status::default());
            c.bring.look(&c.folder);
            let begun = c.start().unwrap();
            go.send(()).unwrap();
            assert_eq!(late.join().unwrap(), begun);
        });
        go_on.send(()).unwrap();
        assert!(c.to_the_end().last().unwrap().brought);
    }

    #[test]
    fn the_token_is_found_where_he_finds_it() {
        let his = scratch("token").join("his");
        let older = r#"{"discord_bot_token": " older\n", "root_user": "x"}"#;
        assert_eq!(token_in(&his), None);
        put(&his, &[("config.json", older)]);
        assert_eq!(token_in(&his).as_deref(), Some("older"));
        for (env, want) in [
            ("DISCORD_BOT_TOKEN=first\nDISCORD_BOT_TOKEN='its own' # x\n", "older"),
            ("DISCORD_BOT_TOKEN=first\nexport DISCORD_BOT_TOKEN=\"last\"\n", "last"),
            ("DISCORD_BOT_TOKEN=\n", "older"),
            ("# DISCORD_BOT_TOKEN=off\n", "older"),
        ] {
            put(&his, &[(".env", env)]);
            assert_eq!(token_in(&his).as_deref(), Some(want), "{env}");
        }
        for broken in ["[", "{}", r#"{"discord_bot_token": 5}"#] {
            put(&his, &[("config.json", broken), (".env", "")]);
            assert_eq!(token_in(&his), None, "{broken}");
        }
    }

    /// What the page is sent is the fixture's.
    #[test]
    fn what_the_page_hears_is_the_wire_contract() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["bringSamples"];
        let found = |missed: &[&str], discord: bool| Found {
            folder: r"C:\his\MisterFritz".to_owned(),
            running: false,
            conversations: 12,
            documents: 1,
            bytes: 120_400_000,
            used: 1_764_763_200,
            missed: missed.iter().map(|m| (*m).to_owned()).collect(),
            discord,
        };
        let is = |s: Status, name: &str| assert_eq!(serde_json::to_value(s).unwrap(), samples[name], "{name}");
        is(Status::default(), "none");
        is(Status { failed: Some("He has kept nothing in that folder.".into()), ..Status::default() }, "notHis");
        is(Status { found: Some(found(&["He hears with the processor.", "He isn't on Telegram."], true)), ..Status::default() }, "found");
        let bringing = Some(Progress { done: 60_200_000, total: 120_400_000 });
        is(Status { found: Some(found(&[], false)), bringing, ..Status::default() }, "bringing");
        is(Status { brought: true, ..Status::default() }, "brought");
    }

    /// The steps are his program's own, and it says what is read here.
    #[test]
    fn the_steps_are_the_brains_own() {
        let its = include_str!("../../../bring_over.py");
        for said in ["{\"look\": lambda asked, say: look(asked), \"bring\": bring}", "return {\"link_desk\": "] {
            assert!(its.contains(said), "{said}");
        }
        let f: Found = serde_json::from_value(found(&json!("C:/his"))).unwrap();
        for (name, _) in serde_json::to_value(f).unwrap().as_object().unwrap().iter().filter(|(n, _)| *n != "discord") {
            assert!(its.contains(&format!("        \"{name}\": ")), "{name}");
        }
    }

    /// Made as it would be shown, and not shown.
    #[test]
    fn only_a_folder_can_be_chosen() {
        use windows::Win32::UI::Shell::{FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS};
        let options = crate::autostart::with_com(|| {
            let dialog = folder_dialog().map_err(|e| e.message())?;
            // SAFETY: asks the object made above what it was told.
            unsafe { dialog.GetOptions() }.map_err(|e| e.message())
        });
        let options = options.unwrap();
        assert!(options.contains(FOS_PICKFOLDERS) && options.contains(FOS_FORCEFILESYSTEM));
    }
}
