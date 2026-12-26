//! Settings › Google (plan 25, W4): the OAuth client the owner made in
//! Google Cloud, and the address he reads, kept in his `.env` by the
//! README's names, as `scripts/setup.py --google` keeps them. The brain
//! reads them as it starts.
//!
//! - **The client's secret** goes there with them (plan 25's question 3):
//!   Google says a desktop client's can't be kept secret, and
//!   workspace-mcp's token file holds a copy anyway. All the same, nothing
//!   here answers with more of it than its last four characters, as
//!   Google's console shows it, and nothing logs it.
//! - **What is taken is checked** before anything is written: the ID by how
//!   Google's end, the secret by the characters Google's have, the address
//!   by its shape. The window checks the same, from the same samples
//!   (`googleClientChecks` in the wire fixture).
//! - **His tokens are his own**: what Google gives him at sign-in is kept in
//!   his folder (`OWN_TOKENS`, which he is told of as `OWN`). Left to
//!   himself he would keep it where a brain the owner runs does, whatever
//!   his folder, so that Settings would show that brain's sign-in, another
//!   client's, as his, and *Forget* would take that brain's access away. A
//!   folder his settings name wins, as he reads them himself: *Bring him
//!   over* names the one his sign-in was in, with his client. Another
//!   client empties it, as the sign-in there was the one before's. What is
//!   in his own then stays, and isn't taken for the new one's (each token
//!   file names its client: google_mcp.py), until a sign-in or a *Forget*.

use std::ffi::OsString;
use std::path::Path;

use serde::Serialize;

use crate::{env_file, google_parts, setup};

pub const ADDRESS: &str = "GOOGLE_USER_EMAIL";
pub const ID: &str = "GOOGLE_OAUTH_CLIENT_ID";
pub const SECRET: &str = "GOOGLE_OAUTH_CLIENT_SECRET";
/// Where workspace-mcp keeps what Google gives him at sign-in, and its log.
pub const TOKENS: &str = "GOOGLE_MCP_CREDENTIALS_DIR";
/// His own folder for them, which `TOKENS` in his settings wins over: he
/// reads them himself, so nothing here need.
pub const OWN: &str = "FRITZ_GOOGLE_TOKENS";
/// In his folder, his own.
pub const OWN_TOKENS: &str = "google-tokens";

/// How every Google client's ID ends.
pub const ID_END: &str = ".apps.googleusercontent.com";
/// The secret's characters shown, from its end; of one shorter than
/// `SHOWN_FROM`, none, as four would be most of it.
const SHOWN: usize = 4;
const SHOWN_FROM: usize = 12;
/// The longest of each that is taken: an address's longest.
const MOST: usize = 254;

/// The client and address his settings have: what `google_client` answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Client {
    /// The client's ID, which isn't a secret.
    pub id: Option<String>,
    /// That there is a secret, by its last four characters: empty for one
    /// too short to show any of.
    pub secret_ends: Option<String>,
    /// The Google address he reads.
    pub address: Option<String>,
}

/// What `env` sets `name` to, unless that is nothing.
fn set_in(env: &str, name: &str) -> Option<String> {
    env_file::get(env, name).map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

impl Client {
    fn of(env: &str) -> Self {
        let ends = |secret: String| {
            let chars: Vec<char> = secret.chars().collect();
            if chars.len() < SHOWN_FROM {
                return String::new();
            }
            chars[chars.len() - SHOWN..].iter().collect()
        };
        Self { id: set_in(env, ID), secret_ends: set_in(env, SECRET).map(ends), address: set_in(env, ADDRESS) }
    }
}

/// What the brain in `home` is told of Google as he starts, and the steps
/// with him, so that they see what he will: his parts' folder when they are
/// whole, and his own token folder.
pub fn told(home: &Path) -> Vec<(OsString, OsString)> {
    let mut env: Vec<(OsString, OsString)> = Vec::new();
    env.extend(google_parts::his(home).map(|folder| ("FRITZ_GOOGLE".into(), folder.into())));
    env.push((OWN.into(), home.join(OWN_TOKENS).into()));
    env
}

/// What emptying his client in `env` sets: the client and address, and a
/// token folder named for its sign-in, so that he keeps his own again.
pub fn without_client(env: &str) -> Vec<(&'static str, String)> {
    let mut values: Vec<_> = [ID, SECRET, ADDRESS].map(|name| (name, String::new())).into();
    values.extend(set_in(env, TOKENS).map(|_| (TOKENS, String::new())));
    values
}

/// The client and address in his settings in `home`.
pub fn client(home: &Path) -> Result<Client, String> {
    env_file::read(home).map(|env| Client::of(&env)).map_err(|e| format!("His settings file couldn't be read: {e}"))
}

/// A Google client's ID: its project's number and a name, in letters,
/// digits and dashes, then [`ID_END`].
#[must_use]
pub fn is_id(id: &str) -> bool {
    id.len() <= MOST
        && id.strip_suffix(ID_END).is_some_and(|name| !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

/// A client's secret as Google makes them (`GOCSPX-` and 28 more, or 24 of
/// an older one's): letters, digits, `-` and `_`.
#[must_use]
pub fn is_secret(secret: &str) -> bool {
    (8..=MOST).contains(&secret.len()) && secret.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// An address: a name, one `@`, and a domain with a dot inside it, in
/// what his settings file keeps as it is.
#[must_use]
pub fn is_address(address: &str) -> bool {
    let Some((name, domain)) = address.split_once('@') else { return false };
    address.len() <= MOST
        && !name.is_empty()
        && !domain.contains('@')
        && domain.contains('.')
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && address.chars().all(|c| c.is_ascii_graphic() && !"\"'`\\#$".contains(c))
}

/// The client and address into his settings in `home` (made first, as
/// this desk's, `desk`, if he has never started): `secret` None keeps the
/// one there, which only the same client can. What his settings have then.
pub fn set_client(home: &Path, desk: &str, id: &str, secret: Option<&str>, address: &str) -> Result<Client, String> {
    let (id, secret, address) = (id.trim(), secret.map(str::trim), address.trim());
    if !is_id(id) {
        return Err(format!("That isn't a client's ID: Google's end in {ID_END}."));
    }
    if secret.is_some_and(|s| !is_secret(s)) {
        return Err("That isn't a client's secret: Google's are letters, digits, - and _.".to_owned());
    }
    if !is_address(address) {
        return Err("That isn't an email address.".to_owned());
    }
    setup::write(home, desk, |env| {
        let now = Client::of(env);
        let mut values = vec![(ID, id.to_owned())];
        match secret {
            Some(s) => values.push((SECRET, s.to_owned())),
            None if now.secret_ends.is_none() => return Err("Give the client's secret too.".to_owned()),
            None if now.id.as_deref() != Some(id) => return Err("Another client needs its own secret.".to_owned()),
            None => {}
        }
        values.push((ADDRESS, address.to_owned()));
        // A folder named for the one before's sign-in isn't this one's.
        if now.id.as_deref() != Some(id) && set_in(env, TOKENS).is_some() {
            values.push((TOKENS, String::new()));
        }
        Ok(values)
    })?;
    tracing::info!(secret = secret.is_some(), "Settings › Google: his client was set");
    client(home)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use std::fs;
    use std::path::PathBuf;

    fn folder(name: &str) -> PathBuf {
        let d = crate::scratch::run().join(format!("google-{name}")).join("brain");
        let _ = fs::remove_dir_all(d.parent().unwrap());
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// His own token folder, whatever his settings say, as he reads them
    /// himself; and his parts only when they are whole.
    #[test]
    fn he_is_told_of_tokens_of_his_own() {
        let home = folder("told");
        let told = |home: &Path| {
            told(home).into_iter().map(|(n, v)| (n.into_string().unwrap(), PathBuf::from(v))).collect::<Vec<_>>()
        };
        let own = ("FRITZ_GOOGLE_TOKENS".to_owned(), home.join("google-tokens"));
        assert_eq!(told(&home), vec![own.clone()], "no settings: his own");
        fs::write(home.join(".env"), "GOOGLE_MCP_CREDENTIALS_DIR=C:\\keys\n").unwrap();
        assert_eq!(told(&home), vec![own.clone()], "his settings are his to read");
        crate::google_parts::tests::pretend(&home);
        assert_eq!(told(&home), [("FRITZ_GOOGLE".to_owned(), home.join("google")), own]);
        let _ = fs::remove_dir_all(home.parent().unwrap());
    }

    /// A token folder his settings name is the client's it came with: kept
    /// for that client, emptied for another, or with the client.
    #[test]
    fn another_client_has_his_own_tokens_again() {
        let home = folder("another");
        let named = |home: &Path| env_file::get(&env_file::read(home).unwrap(), TOKENS);
        fs::write(home.join(".env"), format!("{TOKENS}=C:\\theirs\r\n")).unwrap();
        set_client(&home, "test-pc", AN_ID, Some(SECRET_NOW), "owner@example.com").unwrap();
        assert_eq!(named(&home).as_deref(), Some(""), "a first client isn't the one it was named for");
        fs::write(home.join(".env"), format!("{ID}={AN_ID}\r\n{SECRET}={SECRET_NOW}\r\n{TOKENS}=C:\\theirs\r\n")).unwrap();
        set_client(&home, "test-pc", AN_ID, None, "other@example.com").unwrap();
        assert_eq!(named(&home).as_deref(), Some("C:\\theirs"), "the same client keeps it");
        set_client(&home, "test-pc", &AN_ID.replacen('1', "9", 1), Some(SECRET_NOW), "other@example.com").unwrap();
        assert_eq!(named(&home).as_deref(), Some(""), "another empties it");
        // None named: none written.
        fs::write(home.join(".env"), format!("{ID}={AN_ID}\r\n")).unwrap();
        set_client(&home, "test-pc", &AN_ID.replacen('1', "8", 1), Some(SECRET_NOW), "owner@example.com").unwrap();
        assert_eq!(named(&home), None);
        // Emptying the client, the same.
        let all = |v: Vec<(&'static str, String)>| v.into_iter().map(|(n, _)| n).collect::<Vec<_>>();
        assert_eq!(all(without_client("GOOGLE_OAUTH_CLIENT_ID=x\n")), [ID, SECRET, ADDRESS]);
        assert_eq!(all(without_client("GOOGLE_MCP_CREDENTIALS_DIR=\n")), [ID, SECRET, ADDRESS]);
        assert_eq!(all(without_client("GOOGLE_MCP_CREDENTIALS_DIR=C:\\theirs\n")), [ID, SECRET, ADDRESS, TOKENS]);
        assert!(without_client("GOOGLE_MCP_CREDENTIALS_DIR=C:\\theirs\n").iter().all(|(_, v)| v.is_empty()));
        let _ = fs::remove_dir_all(home.parent().unwrap());
    }

    const SECRET_NOW: &str = "GOCSPX-abcdefghijklmnopqrstu-wxYz";
    const AN_ID: &str = "123456789012-abcdefghijklmnopqrstuvwxyz012345.apps.googleusercontent.com";

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap()
    }

    /// Only the secret's last four characters are ever answered, and only
    /// of one long enough that they are a small part of it.
    #[test]
    fn a_client_is_read_with_no_more_of_its_secret_than_its_end() {
        let env = format!("# Google\r\n{ID}={AN_ID}\r\n{SECRET}= {SECRET_NOW} \r\n{ADDRESS}=owner@example.com\r\n");
        let read = Client::of(&env);
        assert_eq!(read, Client { id: Some(AN_ID.into()), secret_ends: Some("wxYz".into()), address: Some("owner@example.com".into()) });
        let short = |secret: &str| Client::of(&format!("{SECRET}={secret}")).secret_ends;
        assert_eq!(short("abcdefghijk"), Some(String::new()), "eleven: none of it");
        assert_eq!(short("abcdefghijkl"), Some("ijkl".into()), "twelve: its end");
        assert_eq!(short("ééééééééééé1é"), Some("éé1é".into()), "characters, not bytes");
        let none = Client { id: None, secret_ends: None, address: None };
        assert_eq!(Client::of(&format!("{ID}=\n{SECRET}=  \n# {ADDRESS}=a@b.c\n")), none, "empty is unset");
        assert_eq!(client(&folder("none")).unwrap(), none, "no file");
        // The wire's.
        let samples = &fixture()["googleClientSamples"];
        assert_eq!(serde_json::to_value(&none).unwrap(), samples["none"]);
        let set = Client { id: Some(AN_ID.into()), secret_ends: Some("wxYz".into()), address: Some("owner@example.com".into()) };
        assert_eq!(serde_json::to_value(&set).unwrap(), samples["set"]);
    }

    /// The samples both sides check: what is taken, and what isn't.
    #[test]
    fn only_what_looks_like_googles_is_taken() {
        let checks = &fixture()["googleClientChecks"];
        let each = |kind: &str, take: fn(&str) -> bool| {
            for (good, want) in [("good", true), ("bad", false)] {
                for v in checks[kind][good].as_array().unwrap() {
                    assert_eq!(take(v.as_str().unwrap()), want, "{kind} {v}");
                }
            }
        };
        each("ids", is_id);
        each("secrets", is_secret);
        each("addresses", is_address);
        assert!(is_id(&format!("{}{ID_END}", "1".repeat(MOST - ID_END.len()))));
        assert!(!is_id(&format!("{}{ID_END}", "1".repeat(MOST + 1 - ID_END.len()))));
        assert!(is_secret(&"a".repeat(MOST)) && !is_secret(&"a".repeat(MOST + 1)));
        let long = |n: usize| format!("{}@example.com", "a".repeat(n - "@example.com".len()));
        assert!(is_address(&long(MOST)) && !is_address(&long(MOST + 1)));
    }

    /// What is taken goes into his settings by the README's names, made
    /// first if he never started; the secret stays for the same client
    /// alone, and nothing is written of what is refused.
    #[test]
    fn a_client_is_kept_in_his_settings() {
        let home = folder("set");
        let refused = set_client(&home, "test-pc", "not-an-id", Some(SECRET_NOW), "owner@example.com");
        assert_eq!(refused.unwrap_err(), format!("That isn't a client's ID: Google's end in {ID_END}."));
        let refused = set_client(&home, "test-pc", AN_ID, Some("has a space"), "owner@example.com");
        assert_eq!(refused.unwrap_err(), "That isn't a client's secret: Google's are letters, digits, - and _.");
        let refused = set_client(&home, "test-pc", AN_ID, Some(SECRET_NOW), "owner");
        assert_eq!(refused.unwrap_err(), "That isn't an email address.");
        assert!(!home.join(env_file::FILE).exists(), "nothing written of what was refused");
        assert_eq!(set_client(&home, "test-pc", AN_ID, None, "owner@example.com").unwrap_err(), "Give the client's secret too.");
        assert_eq!(client(&home).unwrap(), Client { id: None, secret_ends: None, address: None }, "nor of this");

        let set = set_client(&home, "test-pc", &format!(" {AN_ID} "), Some(&format!("{SECRET_NOW}\t")), " owner@example.com ").unwrap();
        assert_eq!(set, Client { id: Some(AN_ID.into()), secret_ends: Some("wxYz".into()), address: Some("owner@example.com".into()) });
        let env = env_file::read(&home).unwrap();
        assert!(env.contains("ROOT_USER=desktop-test-pc\r\n"), "furnished first: {env}");
        assert!(env.ends_with(&format!("{ID}={AN_ID}\r\n{SECRET}={SECRET_NOW}\r\n{ADDRESS}=owner@example.com\r\n")), "{env}");

        // Another address, the same client: its secret stays.
        let moved = set_client(&home, "test-pc", AN_ID, None, "other@example.com").unwrap();
        assert_eq!(moved.address.as_deref(), Some("other@example.com"));
        assert_eq!(env_file::get(&env_file::read(&home).unwrap(), SECRET).as_deref(), Some(SECRET_NOW));
        // Another client needs its own.
        let other = AN_ID.replacen('1', "9", 1);
        assert_eq!(set_client(&home, "test-pc", &other, None, "other@example.com").unwrap_err(), "Another client needs its own secret.");
        assert_eq!(client(&home).unwrap().id.as_deref(), Some(AN_ID), "nothing changed");
        let changed = set_client(&home, "test-pc", &other, Some("older-secret_24-chars-ab"), "other@example.com").unwrap();
        assert_eq!((changed.id.as_deref(), changed.secret_ends.as_deref()), (Some(other.as_str()), Some("s-ab")));
        // One line each, still.
        let env = env_file::read(&home).unwrap();
        assert_eq!(env.matches(&format!("{SECRET}=")).count(), 1, "{env}");
        let _ = fs::remove_dir_all(home.parent().unwrap());
    }
}
