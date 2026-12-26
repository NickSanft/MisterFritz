//! Settings › Google's last rows (plan 25, W4): whether the brain Fritz
//! runs is signed in to Google, the sign-in, the switch that lets him read
//! it (`GOOGLE_MCP_ENABLED`), and Forget.
//!
//! - **The steps are google_mcp.py's** (`status`, `sign-in`, `forget`), run
//!   with the brain's own Python as he is: his folder as `FRITZ_HOME` and
//!   working folder, and what he is told of Google (`google::told`: his
//!   parts, his own token folder), so they see what he will.
//!   setup_steps.py's contract, through setup.rs.
//! - **The sign-in** goes on by itself, as his models do, and says how it
//!   goes (`SIGN_IN_EVENT`). Its link is opened here, outside the step's
//!   job, so the browser outlives the step, and is kept for *Open it
//!   again*. Nothing logs it or answers with it: it names the owner's
//!   address. Only Google's own sign-in pages are opened.
//! - **Signed in** is the `status` step's word, with the client his settings
//!   have, asked again once his settings change, or half a minute after it
//!   was heard: each asking starts Python. Google can have ended a sign-in
//!   without its knowing, so another can always be begun: the one there
//!   stays until the new one is whole.
//! - **Nothing here starts him again**: he reads these settings as he
//!   starts, and Settings leaves that to the owner, as it could cut short an
//!   answer on Discord.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::brain_host::{self, Job};
use crate::setup::{self, Failed, Steps};
use crate::{env_file, google, settings};

/// What Settings hears as a sign-in goes on, and at its end: an
/// [`Account`], to the control window alone.
pub const SIGN_IN_EVENT: &str = "google:sign-in";
/// The switch: whether he reads Google as he starts.
pub const ENABLED: &str = "GOOGLE_MCP_ENABLED";
const PROGRAM: &str = "google_mcp.py";
/// The sign-in waits five minutes for Google (google_mcp's
/// `SIGN_IN_WAIT_S`), once workspace-mcp has started (two at most,
/// `LOAD_TIMEOUT_S`): past that and a minute more, it is ended.
const SIGN_IN_MOST: Duration = Duration::from_secs(5 * 60 + 2 * 60 + 60);
/// What Google's sign-in pages begin with: no other link is opened.
const GOOGLES: &str = "https://accounts.google.com/";
/// A status heard this long ago is asked again.
const STATUS_FOR: Duration = Duration::from_secs(30);
const BROWSER_WOULDNT: &str = "Windows couldn't open Google's page in your browser: press Open it again.";

/// How Settings › Google's last rows stand: what `google_account` answers,
/// and the sign-in's event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct Account {
    /// There are tokens for his address and client, as the `status` step
    /// last said; None until it has.
    pub signed_in: Option<bool>,
    /// What the owner didn't allow him as they signed in, by its name
    /// ("Gmail").
    pub not_allowed: Vec<String>,
    /// There are tokens a Forget would take back: an earlier address's or
    /// client's, where he isn't signed in.
    pub to_forget: bool,
    /// He reads Google as he starts (`GOOGLE_MCP_ENABLED`).
    pub enabled: bool,
    /// A sign-in is under way.
    pub signing_in: bool,
    /// It has a page on Google to be opened (again).
    pub linked: bool,
    /// Why the last sign-in didn't end signed in (none for one stopped), or
    /// its page couldn't be opened.
    pub failed: Option<Failed>,
    /// What the last Forget had to say: that Google hasn't said it took the
    /// access back.
    pub said: Option<String>,
}

/// google_mcp.py's steps, run as the brain is.
pub(crate) struct HisSteps;

impl Steps for HisSteps {
    fn take(
        &self,
        step: &str,
        asked: &Value,
        most: Option<Duration>,
        began: &dyn Fn(Arc<Job>),
        progress: &mut dyn FnMut(&Value),
    ) -> Result<Value, Failed> {
        let pack = brain_host::pack().ok_or_else(|| brain_host::NO_PACK.to_owned())?;
        let home = brain_host::home();
        let mut command = pack.command(PROGRAM, his_env(std::env::vars_os(), &home));
        // His settings may name a folder by where he is run: before he
        // has ever started there is no folder, and no settings to read.
        if home.is_dir() {
            command.current_dir(&home);
        }
        command.arg(step);
        setup::heard(command, asked, most, began, progress)
    }
}

/// What the steps are run with: what is passed on of `pc`'s, his folder,
/// and what he is told of Google, as he is given them.
fn his_env(pc: impl IntoIterator<Item = (OsString, OsString)>, home: &Path) -> Vec<(OsString, OsString)> {
    let mut env = brain_host::passed_on(pc);
    env.push(("FRITZ_HOME".into(), home.into()));
    env.extend(google::told(home));
    env
}

#[derive(Default)]
struct Signing {
    /// Its process, to end it by.
    job: Option<Arc<Job>>,
    /// Google's page for it, once the step has said it.
    link: Option<String>,
    /// The owner has stopped it.
    stopped: bool,
}

#[derive(Default)]
struct State {
    /// The `status` step's word, when it was heard, and the settings it
    /// was heard with.
    heard: Option<(Status, Instant, String)>,
    /// Counted up as a sign-in ends or a Forget is done: a `status` step
    /// begun before either is older than what they heard.
    changes: u64,
    signing: Option<Signing>,
    failed: Option<Failed>,
    said: Option<String>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Opens a link in the owner's browser: whether it did. Never says why, as
/// Windows' words would hold the link.
type Open = Arc<dyn Fn(&str) -> bool + Send + Sync>;

pub struct Accounts {
    /// His data folder.
    home: PathBuf,
    /// This desk's id, as his settings have it now.
    desk: fn() -> String,
    steps: Arc<dyn Steps>,
    open: Open,
    state: Arc<Mutex<State>>,
    /// Held while the `status` step is asked: another asking meanwhile
    /// waits for its word.
    asking: Mutex<()>,
}

/// Those of the brain beside him, if there is one.
pub fn get() -> Result<&'static Accounts, String> {
    static ACCOUNTS: OnceLock<Accounts> = OnceLock::new();
    brain_host::pack().ok_or(brain_host::NO_PACK)?;
    Ok(ACCOUNTS.get_or_init(|| {
        Accounts::new(
            brain_host::home(),
            || settings::peek(|s| s.brain.client_id.clone()),
            Arc::new(HisSteps),
            Arc::new(|link| setup::open(link).is_ok()),
        )
    }))
}

/// His settings' text in `home`: empty with none.
fn settings_of(home: &Path) -> Result<String, String> {
    env_file::read(home).map_err(|e| format!("His settings file couldn't be read: {e}"))
}

/// The client and the address `env` has: a sign-in is with those.
fn signs_in_with(env: &str) -> [Option<String>; 2] {
    [google::ID, google::ADDRESS].map(|name| env_file::get(env, name))
}

/// Whether `env` lets him read Google, as fritz_utils reads it.
fn enabled_in(env: &str) -> bool {
    env_file::get(env, ENABLED).is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// How it all stands now, `env` being his settings.
fn now(state: &State, env: &str) -> Account {
    let status = state.heard.as_ref().map(|(status, ..)| status.clone());
    let signed_in = status.as_ref().map(|s| s.signed_in);
    let Status { not_allowed, to_forget, .. } = status.unwrap_or_default();
    Account {
        signed_in,
        not_allowed,
        to_forget,
        enabled: enabled_in(env),
        signing_in: state.signing.is_some(),
        linked: state.signing.as_ref().is_some_and(|s| s.link.is_some()),
        failed: state.failed.clone(),
        said: state.said.clone(),
    }
}

/// What the `status` step answers, and `sign-in` at its end, of what
/// Settings uses.
#[derive(Debug, Clone, Default, Deserialize)]
struct Status {
    signed_in: bool,
    #[serde(default)]
    not_allowed: Vec<String>,
    #[serde(default)]
    to_forget: bool,
}

/// What the `forget` step answers.
#[derive(Deserialize)]
struct Forgot {
    forgotten: bool,
    revoked: bool,
    say: Option<String>,
}

impl Accounts {
    fn new(home: PathBuf, desk: fn() -> String, steps: Arc<dyn Steps>, open: Open) -> Self {
        Self { home, desk, steps, open, state: Arc::default(), asking: Mutex::new(()) }
    }

    fn account_now(&self) -> Result<Account, String> {
        let env = settings_of(&self.home)?;
        Ok(now(&lock(&self.state), &env))
    }

    /// How it stands, signed in asked of the `status` step unless it was
    /// heard of these settings lately. Waits.
    pub fn account(&self) -> Result<Account, String> {
        let fresh = |env: &str| {
            lock(&self.state).heard.as_ref().is_some_and(|(_, at, of)| at.elapsed() < STATUS_FOR && of == env)
        };
        if !fresh(&settings_of(&self.home)?) {
            let _one = lock(&self.asking);
            let env = settings_of(&self.home)?;
            if !fresh(&env) {
                let since = lock(&self.state).changes;
                let said = self.steps.take("status", &json!({}), Some(setup::ASKING), &|_| {}, &mut |_| {});
                let status: Status = said.and_then(setup::read).map_err(|f| f.say)?;
                let mut s = lock(&self.state);
                if s.changes == since {
                    s.heard = Some((status, Instant::now(), env));
                }
            }
        }
        self.account_now()
    }

    /// Begin a sign-in, the first or another: how it stands as it begins.
    /// `told` hears how it goes on, on a thread of its own: its page opened,
    /// and its end, which turns the switch on, or leaves how he stands to be
    /// asked again.
    pub fn sign_in(&self, told: impl Fn(&Account) + Send + 'static) -> Result<Account, String> {
        {
            let mut s = lock(&self.state);
            if s.signing.is_some() {
                return Err("A sign-in is under way already.".to_owned());
            }
            s.signing = Some(Signing::default());
            (s.failed, s.said) = (None, None);
        }
        let (home, desk, steps, open, state) = (self.home.clone(), self.desk, self.steps.clone(), self.open.clone(), self.state.clone());
        let begun = thread::Builder::new().name("google-sign-in".into()).spawn(move || {
            let tell = |state: &State| told(&now(state, &settings_of(&home).unwrap_or_default()));
            let began = |job: Arc<Job>| {
                let mut s = lock(&state);
                if let Some(signing) = s.signing.as_mut() {
                    if signing.stopped {
                        job.end();
                    }
                    signing.job = Some(job);
                }
            };
            let with = signs_in_with(&settings_of(&home).unwrap_or_default());
            let got = steps.take("sign-in", &json!({}), Some(SIGN_IN_MOST), &began, &mut |p| {
                let Some(link) = p["link"].as_str().filter(|l| p["doing"] == "browser" && l.starts_with(GOOGLES)) else { return };
                let opened = open(link);
                let mut s = lock(&state);
                if let Some(signing) = s.signing.as_mut() {
                    signing.link = Some(link.to_owned());
                }
                s.failed = (!opened).then(|| Failed { why: "browser".to_owned(), say: BROWSER_WOULDNT.to_owned() });
                tell(&s);
            });
            let came_to = got.and_then(setup::read::<Status>).and_then(|status| {
                setup::write(&home, &desk(), |_| Ok(vec![(ENABLED, "true".to_owned())])).map_err(Failed::from)?;
                Ok(status)
            });
            let mut s = lock(&state);
            let stopped = s.signing.take().is_some_and(|signing| signing.stopped);
            s.changes += 1;
            match &came_to {
                Ok(status) => {
                    // As it was with the client and the address it began with:
                    // of others since saved, the status step is asked.
                    let env = settings_of(&home).unwrap_or_default();
                    s.heard = (signs_in_with(&env) == with).then(|| (status.clone(), Instant::now(), env));
                    s.failed = None;
                }
                Err(f) => {
                    s.failed = (!stopped).then(|| f.clone());
                    s.heard = None;
                }
            }
            tracing::info!(signed_in = came_to.is_ok(), stopped, why = came_to.as_ref().err().map(|f| f.why.as_str()), "Settings › Google: a sign-in ended");
            tell(&s);
        });
        if let Err(e) = begun {
            lock(&self.state).signing = None;
            return Err(format!("A sign-in couldn't be begun: {e}"));
        }
        tracing::info!("Settings › Google: a sign-in began");
        self.account_now()
    }

    /// *Open it again*: the sign-in's page, in the owner's browser.
    pub fn open_again(&self) -> Result<Account, String> {
        let link = lock(&self.state).signing.as_ref().and_then(|s| s.link.clone());
        let link = link.ok_or_else(|| "No sign-in is waiting on Google's page.".to_owned())?;
        if !(self.open)(&link) {
            return Err(BROWSER_WOULDNT.to_owned());
        }
        {
            let mut s = lock(&self.state);
            if s.failed.as_ref().is_some_and(|f| f.why == "browser") {
                s.failed = None;
            }
        }
        self.account_now()
    }

    /// *Stop*: the sign-in's process is ended, and its end told as any end
    /// is, failing nothing.
    pub fn stop_sign_in(&self) -> Result<Account, String> {
        {
            let mut s = lock(&self.state);
            if let Some(signing) = s.signing.as_mut() {
                signing.stopped = true;
                if let Some(job) = &signing.job {
                    job.end();
                }
            }
        }
        self.account_now()
    }

    /// The switch, into his settings (made first, as this desk's, if he has
    /// never started).
    pub fn set_enabled(&self, on: bool) -> Result<Account, String> {
        setup::write(&self.home, &(self.desk)(), |_| Ok(vec![(ENABLED, on.to_string())]))?;
        tracing::info!(on, "Settings › Google: whether he reads it");
        self.account_now()
    }

    /// *Forget*: his tokens taken back from Google and deleted, and the
    /// switch turned off; with `client_too`, the client and address emptied
    /// as well. Not while a sign-in is under way. Waits.
    pub fn forget(&self, client_too: bool) -> Result<Account, String> {
        if lock(&self.state).signing.is_some() {
            return Err("A sign-in is under way: stop it first.".to_owned());
        }
        let said = self.steps.take("forget", &json!({}), Some(setup::ASKING), &|_| {}, &mut |_| {});
        let forgot: Forgot = said.and_then(setup::read).map_err(|f| f.say)?;
        {
            let mut s = lock(&self.state);
            (s.heard, s.changes) = (None, s.changes + 1);
            (s.failed, s.said) = (None, forgot.say.clone());
        }
        tracing::info!(forgotten = forgot.forgotten, revoked = forgot.revoked, client_too, "Settings › Google: forgotten");
        setup::write(&self.home, &(self.desk)(), |env| {
            let mut off = vec![(ENABLED, "false".to_owned())];
            if client_too {
                off.extend(google::without_client(env));
            }
            Ok(off)
        })
            .map_err(|e| format!("His tokens are forgotten, but his settings couldn't be changed: {e}"))?;
        // Nothing of his is left to forget: no step need say so.
        let env = settings_of(&self.home)?;
        lock(&self.state).heard = Some((Status::default(), Instant::now(), env));
        self.account_now()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::mpsc;

    fn folder(name: &str) -> PathBuf {
        let d = crate::scratch::run().join(format!("gaccount-{name}")).join("brain");
        let _ = fs::remove_dir_all(d.parent().unwrap());
        fs::create_dir_all(&d).unwrap();
        d
    }

    const LINK: &str = "https://accounts.google.com/o/oauth2/auth?client_id=1.apps.googleusercontent.com&login_hint=owner%40example.com";

    /// Steps that answer as they are told to, and what each was asked.
    #[derive(Default)]
    struct Told {
        answers: Mutex<VecDeque<Result<Value, Failed>>>,
        asked: Mutex<Vec<(String, bool)>>,
        /// What the sign-in says on its way.
        says: Vec<Value>,
        /// Held by the test while the sign-in is to go on: dropped to let
        /// it end.
        going: Mutex<Option<mpsc::Receiver<()>>>,
        /// Taken by a `status` step: it says it has begun, then waits.
        held: Mutex<Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>>,
    }

    impl Steps for Told {
        fn take(
            &self,
            step: &str,
            _: &Value,
            most: Option<Duration>,
            _: &dyn Fn(Arc<Job>),
            progress: &mut dyn FnMut(&Value),
        ) -> Result<Value, Failed> {
            lock(&self.asked).push((step.to_owned(), most.is_some()));
            let held = if step == "status" { lock(&self.held).take() } else { None };
            if let Some((begun, go)) = held {
                begun.send(()).unwrap();
                let _ = go.recv();
            }
            if step == "sign-in" {
                self.says.iter().for_each(progress);
                let going = lock(&self.going).take();
                if let Some(going) = going {
                    let _ = going.recv();
                }
            }
            lock(&self.answers).pop_front().expect("an answer")
        }
    }

    struct Set {
        accounts: Accounts,
        steps: Arc<Told>,
        opened: Arc<Mutex<Vec<String>>>,
        opens: Arc<Mutex<bool>>,
    }

    impl Set {
        fn new(name: &str, steps: Told) -> Self {
            let (steps, opened, opens) = (Arc::new(steps), Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(true)));
            let (o, ok) = (opened.clone(), opens.clone());
            let open: Open = Arc::new(move |link| {
                lock(&o).push(link.to_owned());
                *lock(&ok)
            });
            Self { accounts: Accounts::new(folder(name), || "test-pc".to_owned(), steps.clone(), open), steps, opened, opens }
        }

        fn answer(&self, with: Result<Value, Failed>) -> &Self {
            lock(&self.steps.answers).push_back(with);
            self
        }

        fn asked(&self) -> Vec<String> {
            lock(&self.steps.asked).iter().map(|(s, _)| s.clone()).collect()
        }

        fn env(&self, name: &str) -> Option<String> {
            env_file::get(&env_file::read(&self.accounts.home).unwrap(), name)
        }

        /// Wait for the sign-in to have ended, with what it told.
        fn ended(&self, told: &mpsc::Receiver<Account>) -> Account {
            loop {
                let a = told.recv_timeout(Duration::from_secs(10)).expect("its end told");
                if !a.signing_in {
                    return a;
                }
            }
        }
    }

    /// How the `sign-in` step ends, everything allowed.
    fn signed() -> Result<Value, Failed> {
        done(json!({ "signed_in": true, "not_allowed": [], "to_forget": true, "folder": "x" }))
    }

    /// And how it all stands then.
    fn signed_in() -> Account {
        Account { signed_in: Some(true), to_forget: true, enabled: true, ..Account::default() }
    }

    fn done(mut v: Value) -> Result<Value, Failed> {
        v["event"] = json!("done");
        Ok(v)
    }

    /// A step that is a real process, which runs half a minute unless it is
    /// ended: begun once the test lets it.
    struct Slow {
        gate: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl Steps for Slow {
        fn take(
            &self,
            _: &str,
            asked: &Value,
            most: Option<Duration>,
            began: &dyn Fn(Arc<Job>),
            progress: &mut dyn FnMut(&Value),
        ) -> Result<Value, Failed> {
            let gate = lock(&self.gate).take();
            if let Some(gate) = gate {
                let _ = gate.recv();
            }
            let mut c = std::process::Command::new("cmd");
            c.args(["/c", "ping -n 30 127.0.0.1 >nul"]);
            setup::heard(c, asked, most, began, progress)
        }
    }

    #[test]
    fn the_steps_see_what_he_will() {
        let home = folder("env");
        let pc = [
            ("PATH", r"C:\Windows"),
            ("FRITZ_HOME", r"C:\elsewhere"),
            ("GOOGLE_MCP_ENABLED", "true"),
            ("GOOGLE_MCP_CREDENTIALS_DIR", r"C:\theirs"),
            ("FRITZ_GOOGLE_TOKENS", r"C:\theirs"),
            ("SystemRoot", r"C:\Windows"),
        ]
            .map(|(n, v)| (OsString::from(n), OsString::from(v)));
        let names = |env: &[(OsString, OsString)]| env.iter().map(|(n, v)| (n.to_string_lossy().into_owned(), v.clone())).collect::<Vec<_>>();
        let env = names(&his_env(pc.clone(), &home));
        let homes: Vec<_> = env.iter().filter(|(n, _)| n.eq_ignore_ascii_case("FRITZ_HOME")).collect();
        assert_eq!(homes, [&("FRITZ_HOME".to_owned(), OsString::from(&home))], "his own, and only his");
        assert!(!env.iter().any(|(n, _)| n == "FRITZ_GOOGLE"), "no parts, none to see");
        assert!(!env.iter().any(|(n, _)| n == "GOOGLE_MCP_ENABLED"), "nothing of Google's but from his settings");
        let tokens: Vec<_> = env.iter().filter(|(n, _)| n.to_ascii_uppercase().contains("TOKENS") || n.eq_ignore_ascii_case(google::TOKENS)).collect();
        assert_eq!(tokens, [&("FRITZ_GOOGLE_TOKENS".to_owned(), OsString::from(home.join("google-tokens")))], "his own, as he is told");
        crate::google_parts::tests::pretend(&home);
        let env = names(&his_env(pc, &home));
        assert_eq!(env.iter().find(|(n, _)| n == "FRITZ_GOOGLE").map(|(_, v)| v.clone()), Some(home.join("google").into()));
        let code = include_str!("google_account.rs").replace("\r\n", "\n");
        let take = &code[code.find("impl Steps for HisSteps").unwrap()..];
        let take = &take[..take.find("\n}\n").unwrap()];
        for its in ["pack.command(PROGRAM, his_env(std::env::vars_os(), &home))", "command.current_dir(&home);", "command.arg(step);", "setup::heard(command"] {
            assert!(take.contains(its), "{its}");
        }
    }

    #[test]
    fn signed_in_is_the_status_steps_word_until_the_settings_change() {
        let set = Set::new("status", Told::default());
        set.answer(done(json!({ "signed_in": false, "folder": "x", "missing": [], "from_its_folder": true })));
        let a = set.accounts.account().unwrap();
        assert_eq!(a, Account { signed_in: Some(false), ..Account::default() });
        assert_eq!(set.accounts.account().unwrap(), a, "heard lately: not asked again");
        assert_eq!(set.asked(), ["status"]);
        assert!(lock(&set.steps.asked)[0].1, "given a time");
        // Settings changed: asked again.
        set.accounts.set_enabled(true).unwrap();
        set.answer(done(json!({ "signed_in": true })));
        assert_eq!(set.accounts.account().unwrap(), Account { signed_in: Some(true), enabled: true, ..Account::default() });
        assert_eq!(set.asked(), ["status", "status"]);
        // Heard long ago: asked again.
        lock(&set.accounts.state).heard.as_mut().unwrap().1 -= STATUS_FOR;
        set.answer(Err(Failed { why: "broken".into(), say: "It broke.".into() }));
        assert_eq!(set.accounts.account(), Err("It broke.".to_owned()));
        set.answer(done(json!({ "nothing": "of it" })));
        assert!(set.accounts.account().unwrap_err().starts_with("A step of the setup said something else"));
        assert_eq!(set.asked(), ["status", "status", "status", "status"]);
    }

    /// What the owner didn't allow him, and what an earlier client left.
    #[test]
    fn what_was_left_out_and_what_there_is_to_forget_are_said() {
        let set = Set::new("left-out", Told::default());
        set.answer(done(json!({ "signed_in": true, "not_allowed": ["Gmail", "Google Drive"], "to_forget": true })));
        let a = set.accounts.account().unwrap();
        assert_eq!((a.signed_in, a.not_allowed, a.to_forget), (Some(true), vec!["Gmail".to_owned(), "Google Drive".to_owned()], true));
        // Signing in again allows it.
        set.answer(signed());
        let (tell, told) = mpsc::channel();
        set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
        assert_eq!(set.ended(&told), signed_in());
        // The client replaced: not signed in, with tokens to forget.
        set.accounts.set_enabled(false).unwrap();
        set.answer(done(json!({ "signed_in": false, "not_allowed": [], "to_forget": true })));
        let a = set.accounts.account().unwrap();
        assert_eq!(a, Account { signed_in: Some(false), to_forget: true, ..Account::default() });
        set.answer(done(json!({ "forgotten": true, "revoked": true })));
        assert_eq!(set.accounts.forget(false).unwrap(), Account { signed_in: Some(false), ..Account::default() });
    }

    /// The client replaced while Google's page was open: that sign-in was
    /// with the one before, and how he stands now is asked.
    #[test]
    fn a_sign_in_with_a_client_since_replaced_is_not_this_ones() {
        let save = |set: &Set, id: &str, address: &str| {
            google::set_client(&set.accounts.home, "test-pc", id, Some("GOCSPX-abcdefghijklmnopqrstu-wxYz"), address).unwrap();
        };
        let (old, new) = ("1.apps.googleusercontent.com", "2.apps.googleusercontent.com");
        for (id, address, stands) in [(new, "owner@example.com", None), (old, "other@example.com", None), (old, "owner@example.com", Some(true))] {
            let set = Set::new("replaced", Told::default());
            save(&set, old, "owner@example.com");
            let (go, going) = mpsc::channel();
            *lock(&set.steps.going) = Some(going);
            set.answer(signed());
            let (tell, told) = mpsc::channel();
            set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
            // The step has begun with the one there then.
            let begun = Instant::now();
            while set.asked().is_empty() && begun.elapsed() < Duration::from_secs(10) {
                thread::sleep(Duration::from_millis(5));
            }
            save(&set, id, address);
            go.send(()).unwrap();
            let end = set.ended(&told);
            assert_eq!((end.signed_in, end.enabled, end.failed), (stands, true, None), "{id} {address}");
            if stands.is_none() {
                set.answer(done(json!({ "signed_in": false, "to_forget": true })));
                assert_eq!(set.accounts.account().unwrap().signed_in, Some(false));
            }
        }
    }

    /// Another sign-in, given up: how he stands is asked again, as the one
    /// before it is still there; and one whose end can't be read is a
    /// failure, the switch as it was.
    #[test]
    fn another_sign_in_that_fails_leaves_the_one_before() {
        let set = Set::new("another", Told::default());
        set.answer(done(json!({ "signed_in": true, "to_forget": true })));
        assert_eq!(set.accounts.account().unwrap().signed_in, Some(true));
        let timeout = Failed { why: "timeout".into(), say: "Nothing came back from Google.".into() };
        for (ends, why) in [(Err(timeout), "timeout"), (done(json!({ "folder": "x" })), "broken")] {
            set.answer(ends);
            let (go, going) = mpsc::channel();
            *lock(&set.steps.going) = Some(going);
            let (tell, told) = mpsc::channel();
            assert_eq!(set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap().signed_in, Some(true), "said meanwhile");
            go.send(()).unwrap();
            let end = set.ended(&told);
            assert_eq!((end.signed_in, end.failed.map(|f| f.why)), (None, Some(why.to_owned())));
            set.answer(done(json!({ "signed_in": true, "to_forget": true })));
            let a = set.accounts.account().unwrap();
            assert_eq!((a.signed_in, a.enabled, a.failed.map(|f| f.why)), (Some(true), false, Some(why.to_owned())));
        }
        assert_eq!(set.asked(), ["status", "sign-in", "status", "sign-in", "status"]);
    }

    #[test]
    fn the_switch_is_his_settings_as_fritz_utils_reads_them() {
        for (value, on) in [("true", true), ("1", true), ("YES", true), (" True ", true), ("false", false), ("0", false), ("on", false), ("", false)] {
            assert_eq!(enabled_in(&format!("{ENABLED}={value}\n")), on, "{value:?}");
        }
        assert!(!enabled_in(""));
        let set = Set::new("switch", Told::default());
        assert!(set.accounts.set_enabled(true).unwrap().enabled);
        assert_eq!(set.env(ENABLED).as_deref(), Some("true"));
        assert_eq!(set.env("ROOT_USER").as_deref(), Some("desktop-test-pc"), "made as this desk's");
        assert!(!set.accounts.set_enabled(false).unwrap().enabled);
        assert_eq!(set.env(ENABLED).as_deref(), Some("false"));
        assert!(set.asked().is_empty(), "no step for it");
    }

    #[test]
    fn a_sign_in_opens_googles_page_and_turns_the_switch_on() {
        let (go, going) = mpsc::channel::<()>();
        let says = vec![
            json!({ "event": "progress", "doing": "browser", "link": "https://evil.example/o/oauth2/auth" }),
            json!({ "event": "progress", "doing": "loading", "link": "https://accounts.google.com/not-for-a-browser" }),
            json!({ "event": "progress", "doing": "browser", "link": LINK }),
        ];
        let set = Set::new("sign-in", Told { says, going: Mutex::new(Some(going)), ..Told::default() });
        set.answer(signed());
        let (tell, told) = mpsc::channel();
        let first = set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
        // Its page may be had already.
        assert_eq!(first, Account { signing_in: true, linked: first.linked, ..Account::default() });
        let linked = told.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(linked, Account { signing_in: true, linked: true, ..Account::default() });
        assert_eq!(*lock(&set.opened), [LINK], "Google's alone, once");
        assert!(set.accounts.sign_in(|_| {}).unwrap_err().contains("under way already"));
        assert!(set.accounts.forget(false).unwrap_err().contains("stop it first"));
        // Open it again.
        assert_eq!(set.accounts.open_again().unwrap(), linked);
        assert_eq!(*lock(&set.opened), [LINK, LINK]);
        *lock(&set.opens) = false;
        assert_eq!(set.accounts.open_again(), Err(BROWSER_WOULDNT.to_owned()));
        assert!(!format!("{:?}", set.accounts.open_again()).contains("accounts.google"), "never the link");
        go.send(()).unwrap();
        let end = set.ended(&told);
        assert_eq!(end, signed_in());
        assert_eq!(set.env(ENABLED).as_deref(), Some("true"));
        assert_eq!(set.accounts.account().unwrap(), end, "heard: no step asked");
        assert_eq!(set.asked(), ["sign-in"]);
        assert!(lock(&set.steps.asked)[0].1, "given a time");
        assert_eq!(set.accounts.open_again(), Err("No sign-in is waiting on Google's page.".to_owned()));
    }

    /// A page that couldn't be opened is said until it is, or the sign-in
    /// ends signed in.
    #[test]
    fn a_page_unopened_is_said_until_it_opens() {
        let (go, going) = mpsc::channel::<()>();
        let says = vec![json!({ "event": "progress", "doing": "browser", "link": LINK })];
        let set = Set::new("unopened", Told { says, going: Mutex::new(Some(going)), ..Told::default() });
        *lock(&set.opens) = false;
        set.answer(signed());
        let (tell, told) = mpsc::channel();
        set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
        assert_eq!(told.recv_timeout(Duration::from_secs(10)).unwrap().failed.unwrap().why, "browser");
        *lock(&set.opens) = true;
        assert_eq!(set.accounts.open_again().unwrap().failed, None, "opened now");
        *lock(&set.opens) = false;
        assert_eq!(set.accounts.open_again(), Err(BROWSER_WOULDNT.to_owned()));
        // Signed in all the same (from a link copied, say): nothing failed.
        lock(&set.accounts.state).failed = Some(Failed { why: "browser".into(), say: BROWSER_WOULDNT.into() });
        go.send(()).unwrap();
        assert_eq!(set.ended(&told), signed_in());
    }

    #[test]
    fn a_sign_in_that_fails_says_why_and_one_stopped_doesnt() {
        let says = vec![json!({ "event": "progress", "doing": "browser", "link": LINK })];
        let set = Set::new("sign-in-fails", Told { says, ..Told::default() });
        *lock(&set.opens) = false;
        let timeout = Failed { why: "timeout".into(), say: "Nothing came back from Google.".into() };
        set.answer(Err(timeout.clone()));
        let (tell, told) = mpsc::channel();
        set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
        let unopened = told.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(unopened.failed, Some(Failed { why: "browser".into(), say: BROWSER_WOULDNT.into() }), "said as it waits");
        assert!(unopened.signing_in && unopened.linked);
        let end = set.ended(&told);
        assert_eq!(end, Account { failed: Some(timeout), ..Account::default() });
        assert_eq!(set.env(ENABLED), None, "the switch as it was");
        // The next begins afresh; stopped, it fails nothing.
        *lock(&set.opens) = true;
        let (go, going) = mpsc::channel::<()>();
        *lock(&set.steps.going) = Some(going);
        set.answer(Err(Failed { why: "ended".into(), say: "That step of the setup stopped.".into() }));
        let (tell, told) = mpsc::channel();
        assert_eq!(set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap().failed, None);
        told.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(set.accounts.stop_sign_in().unwrap().signing_in, "it ends a moment later, and says so then");
        drop(go);
        assert_eq!(set.ended(&told), Account::default());
        assert!(!set.accounts.stop_sign_in().unwrap().signing_in, "none to stop");
    }

    /// Stop ends the step's process, whether it has begun yet or not.
    #[test]
    fn a_stop_ends_its_process_whenever_it_comes() {
        let (go, gate) = mpsc::channel();
        let steps: Arc<dyn Steps> = Arc::new(Slow { gate: Mutex::new(Some(gate)) });
        let accounts = Accounts::new(folder("stop"), || "test-pc".to_owned(), steps, Arc::new(|_| true));
        let ends = |accounts: &Accounts, told: &mpsc::Receiver<Account>| {
            let a = told.recv_timeout(Duration::from_secs(20)).expect("ended long before its half minute");
            assert_eq!(a, Account::default(), "stopped: nothing failed");
            assert!(lock(&accounts.state).signing.is_none());
        };
        let began = std::time::Instant::now();
        let (tell, told) = mpsc::channel();
        accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
        accounts.stop_sign_in().unwrap();
        go.send(()).unwrap();
        ends(&accounts, &told);
        // Once it has.
        let (tell, told) = mpsc::channel();
        accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
        while lock(&accounts.state).signing.as_ref().is_some_and(|s| s.job.is_none()) {
            thread::sleep(Duration::from_millis(20));
        }
        accounts.stop_sign_in().unwrap();
        ends(&accounts, &told);
        assert!(began.elapsed() < Duration::from_secs(25), "neither was waited for");
    }

    #[test]
    fn forget_takes_the_tokens_back_and_turns_the_switch_off() {
        let set = Set::new("forget", Told::default());
        set.accounts.set_enabled(true).unwrap();
        let desk = "test-pc";
        google::set_client(&set.accounts.home, desk, "1.apps.googleusercontent.com", Some("GOCSPX-abcdefghijklmnopqrstu-wxYz"), "owner@example.com").unwrap();
        set.answer(done(json!({ "forgotten": true, "revoked": true })));
        let a = set.accounts.forget(false).unwrap();
        assert_eq!(a, Account { signed_in: Some(false), ..Account::default() });
        assert_eq!(set.env(ENABLED).as_deref(), Some("false"));
        assert_eq!(google::client(&set.accounts.home).unwrap().address.as_deref(), Some("owner@example.com"), "the client kept");
        assert_eq!(set.accounts.account().unwrap(), a, "nothing left: no step asked");
        // Google didn't say: said so. And the client too.
        let not = "Forgotten here, but Google hasn't said it took the access back.";
        set.answer(done(json!({ "forgotten": true, "revoked": false, "say": not })));
        setup::write(&set.accounts.home, desk, |_| Ok(vec![(google::TOKENS, "C:/theirs".to_owned())])).unwrap();
        assert_eq!(set.accounts.forget(true).unwrap().said.as_deref(), Some(not));
        assert_eq!(google::client(&set.accounts.home).unwrap(), google::Client { id: None, secret_ends: None, address: None });
        assert_eq!(set.env(google::TOKENS).as_deref(), Some(""), "a folder named for its sign-in, with it");
        // Refused: nothing changed.
        set.accounts.set_enabled(true).unwrap();
        set.answer(Err(Failed { why: "delete".into(), say: "The tokens couldn't be deleted.".into() }));
        assert_eq!(set.accounts.forget(false), Err("The tokens couldn't be deleted.".to_owned()));
        assert_eq!(set.env(ENABLED).as_deref(), Some("true"));
        assert_eq!(set.asked(), ["forget", "forget", "forget"]);
    }

    /// A `status` step begun before a Forget, and answered after it, is
    /// older than what the Forget heard; so for a sign-in's end.
    #[test]
    fn a_late_status_is_older_than_a_forget_or_a_sign_in() {
        let (begun, has_begun) = mpsc::channel();
        let (go, going) = mpsc::channel();
        let set = Set::new("late", Told { held: Mutex::new(Some((begun, going))), ..Told::default() });
        set.accounts.set_enabled(false).unwrap();
        set.answer(done(json!({ "forgotten": true, "revoked": true })));
        set.answer(done(json!({ "signed_in": true })));
        thread::scope(|scope| {
            let asking = scope.spawn(|| set.accounts.account().unwrap());
            has_begun.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(set.accounts.forget(false).unwrap().signed_in, Some(false));
            go.send(()).unwrap();
            assert_eq!(asking.join().unwrap().signed_in, Some(false), "the Forget's word, not the late step's");
        });
        assert_eq!(set.accounts.account().unwrap().signed_in, Some(false));
        // A sign-in that ends meanwhile, the same.
        lock(&set.accounts.state).heard = None;
        let (begun, has_begun) = mpsc::channel();
        let (go, going) = mpsc::channel();
        *lock(&set.steps.held) = Some((begun, going));
        set.answer(signed());
        set.answer(done(json!({ "signed_in": false })));
        thread::scope(|scope| {
            let asking = scope.spawn(|| set.accounts.account().unwrap());
            has_begun.recv_timeout(Duration::from_secs(10)).unwrap();
            let (tell, told) = mpsc::channel();
            set.accounts.sign_in(move |a| tell.send(a.clone()).unwrap()).unwrap();
            assert_eq!(set.ended(&told).signed_in, Some(true));
            go.send(()).unwrap();
            assert_eq!(asking.join().unwrap().signed_in, Some(true), "the sign-in's word");
        });
        assert_eq!(set.asked(), ["status", "forget", "status", "sign-in"]);
    }

    #[test]
    fn the_wire_has_its_shape() {
        let fixture: Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let samples = &fixture["googleAccountSamples"];
        let failed = Some(Failed { why: "timeout".into(), say: "Nothing came back from Google within 5 minutes, so no tokens were written. If Google refused there, or you pressed Cancel, sign in again.".into() });
        for (name, a) in [
            ("unknown", Account::default()),
            ("out", Account { signed_in: Some(false), ..Account::default() }),
            ("starting", Account { signed_in: Some(false), signing_in: true, ..Account::default() }),
            ("waiting", Account { signed_in: Some(false), signing_in: true, linked: true, ..Account::default() }),
            ("failed", Account { signed_in: None, failed, ..Account::default() }),
            ("in", signed_in()),
            ("inPart", Account { not_allowed: vec!["Gmail".into(), "Google Drive".into()], ..signed_in() }),
            ("replaced", Account { signed_in: Some(false), to_forget: true, enabled: true, ..Account::default() }),
            ("forgotten", Account { signed_in: Some(false), said: Some("Forgotten here, but Google hasn't said it took the access back, so it may still count him as allowed: take that back on your Google Account's Third-party apps & services page (myaccount.google.com/connections).".into()), ..Account::default() }),
        ] {
            assert_eq!(serde_json::to_value(a).unwrap(), samples[name], "{name}");
        }
        assert_eq!(fixture["events"]["googleSignIn"], SIGN_IN_EVENT);
    }
}
