//! The brain's connection, as the shell sees it (plan 14 build § 4.2, PR 3).
//! The avatar's page holds the one session (its `CompanionClient`); the
//! shell keeps the token it connects with and what the page last said of
//! the link, for the control window.
//!
//! The token is the brain's `COMPANION_TOKEN`, in `companion.token` beside
//! settings.json: a file of its own, since every window hears the settings
//! on every change and settings.json gets read and shared when debugging.
//! The per-user `%APPDATA%` ACL is its protection. It is never logged, and
//! only the avatar's page is given it (`companion_config` in lib.rs).

use std::io;
use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

pub const TOKEN_FILE: &str = "companion.token";
/// The longest token kept, in characters. The brain's are 32 or more.
pub const TOKEN_MAX_CHARS: usize = 1024;
/// A token file larger than this isn't read: it isn't a token.
const TOKEN_FILE_MAX_BYTES: u64 = 4096;
/// The longest string kept from the page's report, in characters.
pub const REPORT_TEXT_MAX_CHARS: usize = 120;
/// The longest wait kept from the page's report, in seconds.
pub const RETRY_MAX_S: u32 = 3600;

/// A token as the owner pastes it: trimmed, and a line copied from the
/// brain's `.env` read as the brain's python-dotenv reads it, so the token is
/// the one the brain holds. Its `COMPANION_TOKEN=` goes (spaces either side
/// of the `=`, and an `export ` before it, as dotenv allows), and so do the
/// value's quotes and a comment after it: `# ...` after a closing quote, or
/// after a space when unquoted (`abc#def` is one token, as it is to dotenv).
/// Anything else is refused, never mended: the brain compares it exactly. So
/// is what dotenv would read otherwise than as written (quotes that don't
/// close as it needs, a backslash inside them, a `${` it would expand), and a
/// token that would not read back as itself: the saved token is read with
/// this same reading, since a hand edit of the file may be the .env's line.
pub fn token_from(pasted: &str) -> Result<String, String> {
    let t = value_of(pasted)?;
    if value_of(&t).as_deref() != Ok(t.as_str()) {
        return Err("The access code is itself quoted, or a COMPANION_TOKEN= line: paste the code alone.".to_owned());
    }
    Ok(t)
}

/// The token a pasted line gives, as token_from reads it, checked.
fn value_of(pasted: &str) -> Result<String, String> {
    let mut t = pasted.trim();
    if let Some(value) = setting_value(t) {
        t = value;
    }
    let quoted = t.starts_with(['"', '\'']);
    t = if quoted {
        unquoted(t).ok_or("The access code's quotes don't close as the brain's .env reads them.")?
    } else {
        without_comment(t)
    };
    if quoted && t.contains('\\') {
        return Err("The access code has a backslash inside its quotes, which the brain's .env reads as an escape.".to_owned());
    }
    if t.contains("${") {
        return Err("The access code has \"${\" in it, which the brain's .env reads as a variable.".to_owned());
    }
    if t.is_empty() {
        return Err("The access code is empty: paste COMPANION_TOKEN from the brain's .env.".to_owned());
    }
    if t.chars().any(char::is_whitespace) {
        return Err("The access code has a space in it, which it never has.".to_owned());
    }
    if t.chars().any(char::is_control) {
        return Err("The access code has a control character in it.".to_owned());
    }
    if t.chars().count() > TOKEN_MAX_CHARS {
        return Err(format!("The access code is longer than {TOKEN_MAX_CHARS} characters."));
    }
    Ok(t.to_owned())
}

/// The value of a `COMPANION_TOKEN` line, trimmed: `[export ]COMPANION_TOKEN
/// = value`, spaces or tabs either side of the `=`. None for anything else.
fn setting_value(line: &str) -> Option<&str> {
    let blank = [' ', '\t'];
    let line = match line.strip_prefix("export") {
        Some(rest) if rest.starts_with(blank) => rest.trim_start_matches(blank),
        _ => line,
    };
    let rest = line.strip_prefix("COMPANION_TOKEN")?;
    Some(rest.trim_start_matches(blank).strip_prefix('=')?.trim())
}

/// What a quoted value holds (`t` begins with its quote): from that quote to
/// the next of the same, when nothing but a comment follows (dotenv drops it,
/// any blank but a line's end before it, or none). None otherwise, a lone
/// quote included.
pub(crate) fn unquoted(t: &str) -> Option<&str> {
    let q = t.chars().next()?;
    let close = 1 + t[1..].find(q)?;
    let after = t[close + 1..].trim_start_matches(|c: char| c.is_whitespace() && !matches!(c, '\n' | '\r'));
    (after.is_empty() || after.starts_with('#')).then(|| &t[1..close])
}

/// An unquoted value without the comment after it: cut at the first `#`
/// with a space before it, the spaces trimmed, as dotenv drops `\s+#.*`.
/// A `#` with no space before it is part of the value.
pub(crate) fn without_comment(t: &str) -> &str {
    let mut after_blank = false;
    for (i, c) in t.char_indices() {
        if c == '#' && after_blank {
            return t[..i].trim_end();
        }
        after_blank = c.is_whitespace();
    }
    t
}

/// The token in `dir`, if there is one that reads as a token.
pub fn read_token(dir: &Path) -> Option<String> {
    let path = dir.join(TOKEN_FILE);
    let meta = std::fs::metadata(&path).ok()?;
    if !meta.is_file() || meta.len() > TOKEN_FILE_MAX_BYTES {
        return None;
    }
    let text = std::fs::read_to_string(&path).ok()?;
    token_from(text.trim_start_matches('\u{feff}')).ok()
}

/// Save `token` (already checked by `token_from`) in `dir`, atomically.
pub fn write_token(dir: &Path, token: &str) -> io::Result<()> {
    crate::settings::write_atomic(&dir.join(TOKEN_FILE), format!("{token}\n").as_bytes())
}

/// Whether the control window shows at start: when asked to
/// (`FRITZ_SHOW_SETTINGS`), and for the first run: while there is no token
/// yet, or when Fritz was quit in the middle of it (`halfway`).
pub fn shows_control_at_start(token_present: bool, halfway: bool, env: bool) -> bool {
    env || halfway || !token_present
}

/// Where the link stands, as the page's `CompanionClient` says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Link {
    Unconfigured,
    Connecting,
    Online,
    Offline,
    Refused,
}

/// Why the link is offline or refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Reason {
    Token,
    Version,
    Hello,
    Full,
    Quiet,
    Unreachable,
}

impl Link {
    fn word(self) -> &'static str {
        match self {
            Self::Unconfigured => "unconfigured",
            Self::Connecting => "connecting",
            Self::Online => "online",
            Self::Offline => "offline",
            Self::Refused => "refused",
        }
    }
}

impl Reason {
    fn word(self) -> &'static str {
        match self {
            Self::Token => "token",
            Self::Version => "version",
            Self::Hello => "hello",
            Self::Full => "full",
            Self::Quiet => "quiet",
            Self::Unreachable => "unreachable",
        }
    }
}

/// How the brain Fritz runs stands while it isn't running (plan 22, R4):
/// the shell's word, which heads Settings › Brain (src/control/view.ts's
/// `hostLines`) and every window's line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Host {
    Starting,
    Stopping,
    /// It failed, and is started again shortly.
    Waiting,
    /// It isn't started again until the owner asks.
    Failed,
}

/// The link, as the page reports it and the control window shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CompanionStatus {
    pub link: Link,
    pub reason: Option<Reason>,
    /// Seconds until it tries again; `None` while it tries, or won't.
    pub retry_in: Option<u32>,
    /// The welcome's, while online: who the brain takes this desk to be.
    pub identity: Option<String>,
    pub display_name: Option<String>,
    pub thread_id: Option<String>,
    /// The welcome's `server_caps`, while online: what the brain can take
    /// (`audio-in`: it can hear). Only the protocol's caps are kept.
    #[serde(default)]
    pub server_caps: Vec<String>,
    /// The shell's word, never the page's (plan 22, R4): the brain it
    /// reaches runs on this PC, so the LOCAL mark is true.
    #[serde(default)]
    pub local: bool,
    /// The shell's word, never the page's: how the brain Fritz runs stands
    /// while it isn't running.
    #[serde(default)]
    pub host: Option<Host>,
}

/// The protocol's caps (companion_protocol.py's `Cap`): anything else a
/// page reports is dropped.
pub const KNOWN_CAPS: [&str; 6] = ["text", "audio-in", "audio-out", "speak-local", "vrm", "widgets"];

impl CompanionStatus {
    /// Before the page has said anything: unconfigured without a token,
    /// else connecting.
    pub fn before_any_report(token_present: bool) -> Self {
        Self {
            link: if token_present { Link::Connecting } else { Link::Unconfigured },
            reason: None,
            retry_in: None,
            identity: None,
            display_name: None,
            thread_id: None,
            server_caps: Vec::new(),
            local: false,
            host: None,
        }
    }

    /// Online, to a brain that can hear (its welcome offered `audio-in`).
    pub fn hears(&self) -> bool {
        self.link == Link::Online && self.server_caps.iter().any(|c| c == "audio-in")
    }

    /// Online, to a brain that speaks a spoken turn's reply back (its
    /// welcome offered `speak-local`).
    pub fn speaks_back(&self) -> bool {
        self.link == Link::Online && self.server_caps.iter().any(|c| c == "speak-local")
    }

    /// What changed enough to log: the link, and why.
    pub fn headline(&self) -> (Link, Option<Reason>) {
        (self.link, self.reason)
    }

    /// One line for the log: never the token, which the page never reports.
    pub fn describe(&self) -> String {
        let mut line = format!("companion: {}", self.link.word());
        if let Some(r) = self.reason {
            line.push_str(&format!(": {}", r.word()));
        }
        if self.link == Link::Online {
            if let Some(id) = &self.identity {
                line.push_str(&format!(" as {id}"));
            }
            if let Some(thread) = &self.thread_id {
                line.push_str(&format!(" ({thread})"));
            }
        }
        line
    }
}

/// `s` cut to `REPORT_TEXT_MAX_CHARS` printable characters; empty is none.
fn printable(s: Option<String>) -> Option<String> {
    s.map(|s| crate::printable(&s, REPORT_TEXT_MAX_CHARS)).filter(|s| !s.trim().is_empty())
}

/// The page's report, checked: an unknown link or reason (or field) is
/// refused; its strings are cut to printable text of a sensible length, and
/// its wait to an hour.
pub fn status_from(report: serde_json::Value) -> Result<CompanionStatus, String> {
    let s: CompanionStatus =
        serde_json::from_value(report).map_err(|e| format!("that isn't a companion report: {e}"))?;
    let mut caps: Vec<String> = Vec::new();
    for c in &s.server_caps {
        if KNOWN_CAPS.contains(&c.as_str()) && !caps.contains(c) {
            caps.push(c.clone());
        }
    }
    Ok(CompanionStatus {
        retry_in: s.retry_in.map(|n| n.min(RETRY_MAX_S)),
        identity: printable(s.identity),
        display_name: printable(s.display_name),
        thread_id: printable(s.thread_id),
        server_caps: caps,
        // Only the shell says these (lib.rs's `link_now`).
        local: false,
        host: None,
        ..s
    })
}

/// Why push-to-talk can't be heard: his brain can't hear yet. These four are
/// his own words, in the first person, as his bubble is where they show.
pub const BRAIN_CANT_HEAR: &str = "My brain can't hear yet: type to me instead.";

/// The same of the brain Fritz runs, which hears once the owner has had
/// what it needs fetched (hearing.rs).
pub const HE_COULD_HEAR: &str = "I can't hear you yet: Settings › Voice has what I need. Until then, type to me.";

/// The same once that is here, until that brain has started again with it.
pub const HE_WILL_HEAR: &str = "I can hear you once my brain has started again, in a moment.";

/// The same while he has no link to one ([`NOT_CONNECTED`], as he says it).
pub const PTT_NOT_CONNECTED: &str = "I'm not connected to my brain just now.";

/// Why a brain that can't hear can't: `hosted` by Fritz or not, and whether
/// it `hears_next`, as it starts again.
#[must_use]
pub fn why_deaf(hosted: bool, hears_next: bool) -> &'static str {
    match (hosted, hears_next) {
        (false, _) => BRAIN_CANT_HEAR,
        (true, false) => HE_COULD_HEAR,
        (true, true) => HE_WILL_HEAR,
    }
}

/// Why push-to-talk can't be heard now, in his words; `None` when it can. As `say_refusal`: his window first (the page holds the session),
/// then the link, then whether the brain can hear at all (`deaf`, if not).
pub fn ptt_refusal(last: &CompanionStatus, avatar_open: bool, deaf: &'static str) -> Option<&'static str> {
    if !avatar_open {
        return Some("His window is closed: show him first.");
    }
    if last.link != Link::Online {
        return Some(PTT_NOT_CONNECTED);
    }
    if !last.hears() {
        return Some(deaf);
    }
    None
}

/// The longest turn he can be asked, in characters once trimmed: the
/// protocol's `SAY_MAX_CHARS` (held to protocol.ts by a test).
pub const SAY_MAX_CHARS: usize = 8000;

/// Why a turn wasn't asked when the link isn't online.
pub const NOT_CONNECTED: &str = "He isn't connected to his brain just now.";

/// Why a turn can't be asked now, in words for whoever asked; `None` when
/// it can. Trimmed as the page trims (Unicode's White_Space, which is
/// `str::trim`'s). His window closed comes before the link: the page holds
/// the session, and the last report outlives a window closed under it.
pub fn say_refusal(text: &str, last: &CompanionStatus, avatar_open: bool) -> Option<&'static str> {
    let t = text.trim();
    if t.is_empty() {
        return Some("There's nothing to ask.");
    }
    if t.chars().count() > SAY_MAX_CHARS {
        return Some("That's more than he can be asked at once (8,000 characters at most).");
    }
    if !avatar_open {
        return Some("His window is closed: show him first.");
    }
    if last.link != Link::Online {
        return Some(NOT_CONNECTED);
    }
    None
}

/// The text `FRITZ_PRETEND_SAY` asks for, in a debug build only (`debug`
/// is `cfg!(debug_assertions)` at the one caller): a release build never
/// reads it.
pub fn pretend_say_text(debug: bool, env: Option<String>) -> Option<String> {
    if !debug {
        return None;
    }
    env.filter(|t| !t.trim().is_empty())
}

/// What the page last reported; `None` before its first report.
static LAST: Mutex<Option<CompanionStatus>> = Mutex::new(None);

/// Keep the page's report, returning the one it replaces.
pub fn keep(s: CompanionStatus) -> Option<CompanionStatus> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(s)
}

/// Forget the page's last report: his window, and its session, are gone.
pub fn forget() {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// The link now: the page's last report, or what it will be before one.
pub fn current(token_present: bool) -> CompanionStatus {
    current_with(|| token_present)
}

/// [`current`], asking whether there is a token only before the page's
/// first report: the answer may be read from the disk.
pub fn current_with(token_present: impl FnOnce() -> bool) -> CompanionStatus {
    LAST.lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_else(|| CompanionStatus::before_any_report(token_present()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_pasted_token_is_trimmed_and_unwrapped_and_never_mended() {
        let t = "t0k-".to_owned() + &"x".repeat(40);
        for pasted in [
            t.clone(),
            format!("  {t}\r\n"),
            format!("COMPANION_TOKEN={t}"),
            format!("COMPANION_TOKEN=\"{t}\""),
            format!("'{t}'"),
            format!(" COMPANION_TOKEN= {t} "),
            // Read as the brain's python-dotenv reads the line (each of these
            // gives the brain this token: checked against python-dotenv 1.2.1).
            format!("COMPANION_TOKEN={t}  # the desk's"),
            format!("COMPANION_TOKEN={t} #"),
            format!("COMPANION_TOKEN={t}\t# a tab before"),
            format!("COMPANION_TOKEN=\"{t}\" # quoted, then a comment"),
            format!("COMPANION_TOKEN=\"{t}\"# no space before it"),
            format!("COMPANION_TOKEN='{t}'   # say \"hi\""),
            format!("COMPANION_TOKEN=\"{t}\" # say \"hi\": the next quote closes it"),
            format!("COMPANION_TOKEN=\"{t}\"\t# a tab after the quote"),
            format!("COMPANION_TOKEN = {t} # spaced"),
            format!("COMPANION_TOKEN\t=\t{t}"),
            format!("export COMPANION_TOKEN={t} # exported"),
            format!("export\tCOMPANION_TOKEN={t}"),
            format!("{t} # the value alone, with its comment"),
        ] {
            assert_eq!(token_from(&pasted).as_deref(), Ok(t.as_str()), "{pasted:?}");
        }
        for (bad, says) in [
            ("", "empty"),
            ("   ", "empty"),
            ("COMPANION_TOKEN=", "empty"),
            ("\"\"", "empty"),
            ("abc def", "space"),
            ("abc\u{0}def", "control"),
            ("abc\u{7f}def", "control"),
        ] {
            let e = token_from(bad).unwrap_err();
            assert!(e.contains(says), "{bad:?}: {e}");
        }
        assert!(token_from(&"x".repeat(TOKEN_MAX_CHARS)).is_ok());
        assert!(token_from(&"x".repeat(TOKEN_MAX_CHARS + 1)).unwrap_err().contains("longer"));
        // A `#` with no space before it is the token's, as it is dotenv's.
        assert_eq!(token_from("COMPANION_TOKEN=abc#def").as_deref(), Ok("abc#def"));
        assert_eq!(token_from("abc# def").unwrap_err(), token_from("a b").unwrap_err());
        // Quoted, a space inside is the token's, and refused as one.
        for bad in ["COMPANION_TOKEN=\"abc # def\"", "COMPANION_TOKEN=abc def # c"] {
            assert!(token_from(bad).unwrap_err().contains("space"), "{bad:?}");
        }
        // Any blank but a line's end before a comment after the quote.
        assert_eq!(token_from("COMPANION_TOKEN=\"abc\"\u{a0}# c").as_deref(), Ok("abc"));
        assert_eq!(token_from("COMPANION_TOKEN=\"abc\"\u{3000}# c").as_deref(), Ok("abc"));
        // Quotes that don't close as dotenv needs give the brain no token,
        // or another: refused, never read as a token with its quotes on.
        for bad in ["\"abc", "\"abc\" def", "\"abc\"def", "COMPANION_TOKEN=\" # c",
                    "COMPANION_TOKEN=\"abc\"\n# c", "'abc\""] {
            assert!(token_from(bad).unwrap_err().contains("quotes don't close"), "{bad:?}");
        }
        // What dotenv reads otherwise than as written.
        for (bad, says) in [
            ("COMPANION_TOKEN=\"abc\\\" # c\"", "backslash"),
            ("COMPANION_TOKEN=\"ab\\\\cd\"", "backslash"),
            ("'ab\\cd'", "backslash"),
            ("COMPANION_TOKEN=abc${X}", "variable"),
            ("COMPANION_TOKEN='abc${X}'", "variable"),
        ] {
            assert!(token_from(bad).unwrap_err().contains(says), "{bad:?}");
        }
        assert_eq!(token_from("ab\\cd$e").as_deref(), Ok("ab\\cd$e"), "unquoted, a backslash is the token's");
        // A token that would read back otherwise once saved (read_token reads
        // the file as a pasted line, for a hand edit).
        for bad in ["COMPANION_TOKEN='\"abc\"#x'", "COMPANION_TOKEN=\"'abc'\"", "COMPANION_TOKEN=COMPANION_TOKEN=abc"] {
            assert!(token_from(bad).unwrap_err().contains("paste the code alone"), "{bad:?}");
        }
        // Only a quote opens a quoted value: a token beginning and ending
        // with the same letter is whole.
        assert_eq!(token_from("abca").as_deref(), Ok("abca"));
        assert_eq!(token_from("COMPANION_TOKEN=abc# #x").as_deref(), Ok("abc#"));
        // Only the setting's own name, and only `export` and a blank before it.
        assert_eq!(token_from("COMPANION_TOKENS=abc").as_deref(), Ok("COMPANION_TOKENS=abc"));
        assert_eq!(token_from("exportCOMPANION_TOKEN=abc").as_deref(), Ok("exportCOMPANION_TOKEN=abc"));
    }

    fn dir(name: &str) -> std::path::PathBuf {
        let d = crate::scratch::run().join(format!("token-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_token_is_written_and_read_back() {
        let d = dir("roundtrip");
        assert_eq!(read_token(&d), None, "no file");
        write_token(&d, "t0k-abc").unwrap();
        assert_eq!(std::fs::read_to_string(d.join(TOKEN_FILE)).unwrap(), "t0k-abc\n");
        assert_eq!(read_token(&d).as_deref(), Some("t0k-abc"));
        write_token(&d, "t0k-new").unwrap();
        assert_eq!(read_token(&d).as_deref(), Some("t0k-new"), "replaced");
        let left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, [TOKEN_FILE], "nothing left behind");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_file_that_isnt_a_token_is_none() {
        let d = dir("odd");
        // A token, then 5 KiB of blank lines: a token once trimmed, but no
        // file a token is kept in.
        std::fs::write(d.join(TOKEN_FILE), format!("t0k-abc{}", "\n".repeat(5 * 1024))).unwrap();
        assert_eq!(read_token(&d), None, "5 KiB");
        std::fs::write(d.join(TOKEN_FILE), format!("t0k-abc{}", "\n".repeat(4000))).unwrap();
        assert_eq!(read_token(&d).as_deref(), Some("t0k-abc"), "under 4 KiB");
        std::fs::write(d.join(TOKEN_FILE), "  \n").unwrap();
        assert_eq!(read_token(&d), None, "blank");
        std::fs::write(d.join(TOKEN_FILE), "two words\n").unwrap();
        assert_eq!(read_token(&d), None, "a space");
        // A hand edit: the .env's line, with Notepad's byte order mark.
        std::fs::write(d.join(TOKEN_FILE), "\u{feff}COMPANION_TOKEN=t0k-hand\r\n").unwrap();
        assert_eq!(read_token(&d).as_deref(), Some("t0k-hand"));
        std::fs::remove_file(d.join(TOKEN_FILE)).unwrap();
        std::fs::create_dir(d.join(TOKEN_FILE)).unwrap();
        assert_eq!(read_token(&d), None, "a folder");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_control_window_shows_at_start_without_a_token_or_when_asked() {
        assert!(shows_control_at_start(false, false, false), "the first run");
        assert!(shows_control_at_start(false, false, true));
        assert!(shows_control_at_start(true, false, true), "FRITZ_SHOW_SETTINGS");
        assert!(shows_control_at_start(true, true, false), "left halfway");
        assert!(!shows_control_at_start(true, false, false), "an ordinary start");
    }

    /// The settings every window hears never carry the token: it has no
    /// field there.
    #[test]
    fn the_token_is_never_in_the_settings() {
        let s = serde_json::to_string(&crate::settings::Settings::default()).unwrap().to_lowercase();
        assert!(!s.contains("token"), "{s}");
    }

    #[test]
    fn the_pages_report_is_checked() {
        let ok = json!({"link": "online", "reason": null, "retryIn": null, "identity": "desktop-nick-pc",
                        "displayName": "Nick", "threadId": "desktop-nick-pc#desktop", "serverCaps": ["text", "audio-in"]});
        let s = status_from(ok.clone()).unwrap();
        assert_eq!(s.link, Link::Online);
        assert_eq!(s.describe(), "companion: online as desktop-nick-pc (desktop-nick-pc#desktop)");
        let mut kept = ok.clone();
        kept["local"] = json!(false);
        kept["host"] = json!(null);
        assert_eq!(serde_json::to_value(&s).unwrap(), kept, "as the page sent it, the shell's word not yet added");
        for bad in [
            json!({"link": "sideways", "reason": null, "retryIn": null, "identity": null, "displayName": null, "threadId": null}),
            json!({"link": "offline", "reason": "sulking", "retryIn": 1, "identity": null, "displayName": null, "threadId": null}),
            json!({"link": "offline", "reason": "full", "retryIn": -1, "identity": null, "displayName": null, "threadId": null}),
            json!({"link": "offline", "reason": "full", "retryIn": 1, "identity": null, "displayName": null, "threadId": null, "token": "x"}),
            json!({"reason": "full"}),
            json!("online"),
        ] {
            assert!(status_from(bad.clone()).is_err(), "{bad}");
        }
        // A field left out is none, as null is.
        let bare = status_from(json!({"link": "offline"})).unwrap();
        assert_eq!(bare, CompanionStatus { link: Link::Offline, ..CompanionStatus::before_any_report(true) });
        let long = json!({"link": "online", "reason": null, "retryIn": 99999, "identity": format!("a\u{1b}[31m{}", "x".repeat(500)),
                          "displayName": "  ", "threadId": "t\r\nx"});
        let s = status_from(long).unwrap();
        let id = s.identity.unwrap();
        assert_eq!(id.chars().count(), REPORT_TEXT_MAX_CHARS);
        assert!(!id.contains('\u{1b}'), "{id}");
        assert_eq!(s.display_name, None, "blank is none");
        assert_eq!(s.thread_id.as_deref(), Some("tx"));
        assert_eq!(s.retry_in, Some(RETRY_MAX_S));
        // Only the protocol's caps, each once, in the order given.
        let caps = status_from(json!({"link": "online", "serverCaps": ["audio-in", "x", "text", "audio-in", "AUDIO-IN", ""]})).unwrap();
        assert_eq!(caps.server_caps, ["audio-in", "text"]);
        assert!(status_from(json!({"link": "online", "serverCaps": "audio-in"})).is_err(), "a list, or nothing");
        assert!(status_from(json!({"link": "online", "serverCaps": [1]})).is_err());
        // Where his brain is, and whether it starts, are the shell's to say
        // (plan 22, R4): whatever the page says is dropped.
        let claimed = status_from(json!({"link": "offline", "local": true, "host": "failed"})).unwrap();
        assert_eq!((claimed.local, claimed.host), (false, None));
        assert!(status_from(json!({"link": "offline", "host": "sulking"})).is_err(), "only a word the shell has");
    }

    /// He hears only online, to a brain whose welcome offered `audio-in`;
    /// push-to-talk's refusal says which of those isn't so, his window first.
    #[test]
    fn push_to_talk_is_heard_only_by_a_brain_that_can_hear() {
        let hearing = CompanionStatus { link: Link::Online, server_caps: vec!["text".into(), "audio-in".into()],
                                        ..CompanionStatus::before_any_report(true) };
        assert!(hearing.hears());
        assert_eq!(ptt_refusal(&hearing, true, BRAIN_CANT_HEAR), None);
        let deaf = CompanionStatus { server_caps: vec!["text".into()], ..hearing.clone() };
        assert!(!deaf.hears());
        for why in [BRAIN_CANT_HEAR, HE_COULD_HEAR] {
            assert_eq!(ptt_refusal(&deaf, true, why), Some(why));
        }
        let why = [(false, false), (false, true), (true, false), (true, true)].map(|(hosted, next)| why_deaf(hosted, next));
        assert_eq!(why, [BRAIN_CANT_HEAR, BRAIN_CANT_HEAR, HE_COULD_HEAR, HE_WILL_HEAR]);
        for link in [Link::Unconfigured, Link::Connecting, Link::Offline, Link::Refused] {
            let s = CompanionStatus { link, ..hearing.clone() };
            assert!(!s.hears(), "{link:?}");
            assert_eq!(ptt_refusal(&s, true, HE_COULD_HEAR), Some(PTT_NOT_CONNECTED), "{link:?}");
        }
        assert!(ptt_refusal(&hearing, false, BRAIN_CANT_HEAR).unwrap().contains("window is closed"));
        assert!(ptt_refusal(&CompanionStatus::before_any_report(true), false, HE_COULD_HEAR).unwrap().contains("window"));
    }

    /// He answers aloud only online, to a brain whose welcome offered
    /// `speak-local` (it sends a spoken turn's sentences, PR 10).
    #[test]
    fn a_brain_speaks_back_only_online_and_only_when_it_says_so() {
        let speaking = CompanionStatus { link: Link::Online, server_caps: vec!["text".into(), "speak-local".into()],
                                         ..CompanionStatus::before_any_report(true) };
        assert!(speaking.speaks_back());
        assert!(!speaking.hears(), "speaking isn't hearing");
        let quiet = CompanionStatus { server_caps: vec!["text".into(), "audio-in".into()], ..speaking.clone() };
        assert!(!quiet.speaks_back());
        for link in [Link::Unconfigured, Link::Connecting, Link::Offline, Link::Refused] {
            assert!(!CompanionStatus { link, ..speaking.clone() }.speaks_back(), "{link:?}");
        }
        // As the page reports it, the cap survives the filter.
        let reported = status_from(serde_json::json!({"link": "online", "serverCaps": ["speak-local"]})).unwrap();
        assert!(reported.speaks_back());
    }

    #[test]
    fn the_log_line_says_what_changed() {
        let refused = status_from(json!({"link": "refused", "reason": "token", "retryIn": null, "identity": null,
                                         "displayName": null, "threadId": null})).unwrap();
        assert_eq!(refused.describe(), "companion: refused: token");
        let offline = CompanionStatus { link: Link::Offline, reason: Some(Reason::Unreachable), retry_in: Some(4),
                                        ..CompanionStatus::before_any_report(true) };
        assert_eq!(offline.describe(), "companion: offline: unreachable");
        // A new wait is no news; a new reason is.
        assert_eq!(offline.headline(), CompanionStatus { retry_in: None, ..offline.clone() }.headline());
        assert_ne!(offline.headline(), CompanionStatus { reason: Some(Reason::Full), ..offline.clone() }.headline());
        assert_eq!(CompanionStatus::before_any_report(false).link, Link::Unconfigured);
        assert_eq!(CompanionStatus::before_any_report(true).link, Link::Connecting);
    }

    /// A turn is asked only with something to ask, his window open and the
    /// link online; each refusal says which.
    #[test]
    fn a_turn_is_asked_only_when_he_can_answer() {
        let online = CompanionStatus { link: Link::Online, ..CompanionStatus::before_any_report(true) };
        assert_eq!(say_refusal("good evening", &online, true), None);
        assert_eq!(say_refusal(&"x".repeat(SAY_MAX_CHARS), &online, true), None);
        // Counted in characters, as the protocol counts them, once trimmed.
        assert_eq!(say_refusal(&format!("  {}\u{85}", "😀".repeat(SAY_MAX_CHARS)), &online, true), None);
        assert!(say_refusal(&"x".repeat(SAY_MAX_CHARS + 1), &online, true).unwrap().contains("8,000"));
        for blank in ["", "   ", "\r\n\t", "\u{3000}\u{85}"] {
            assert_eq!(say_refusal(blank, &online, true), Some("There's nothing to ask."), "{blank:?}");
        }
        assert!(say_refusal("hi", &online, false).unwrap().contains("window is closed"));
        for link in [Link::Unconfigured, Link::Connecting, Link::Offline, Link::Refused] {
            let s = CompanionStatus { link, ..online.clone() };
            assert!(say_refusal("hi", &s, true).unwrap().contains("isn't connected"), "{link:?}");
        }
        // The window first: a report can outlive the window that made it.
        assert!(say_refusal("hi", &CompanionStatus::before_any_report(true), false).unwrap().contains("window"));
        assert_eq!(say_refusal("", &online, false), Some("There's nothing to ask."));
    }

    /// His window gone, its last report goes with it: an Ask then is
    /// refused until a new page says it is online. (The one test that
    /// touches the kept report.)
    #[test]
    fn a_closed_windows_report_is_forgotten() {
        let online = CompanionStatus { link: Link::Online, ..CompanionStatus::before_any_report(true) };
        keep(online.clone());
        assert_eq!(current(true), online);
        forget();
        assert_eq!(current(true), CompanionStatus::before_any_report(true));
        assert!(say_refusal("hi", &current(true), true).unwrap().contains("isn't connected"));
    }

    #[test]
    fn the_pretend_say_is_a_debug_builds_only() {
        assert_eq!(pretend_say_text(true, Some("good evening".into())).as_deref(), Some("good evening"));
        assert_eq!(pretend_say_text(false, Some("good evening".into())), None);
        assert_eq!(pretend_say_text(true, None), None);
        assert_eq!(pretend_say_text(true, Some("  ".into())), None);
    }
}
