//! The name the cinema's links have (plan 29, C21), and what keeps it leading
//! to this home.
//!
//! It is the owner's. One of Duck DNS's, which are free, he leads here himself
//! while the door is open: Duck DNS is asked over https with the key the owner
//! copied from its page, and takes the address that is asked from. So he
//! needn't know what this home's address is, and none is written down. Any
//! other name is the owner's own to lead here.
//!
//! The key is in `door-key.bin` in his folder, sealed as his secrets are
//! (secrets.rs). It is in no log and no message: Duck DNS wants it in the
//! address that is asked for, so that isn't either.

use std::io;
use std::path::Path;

use serde::Serialize;

use crate::secrets::dpapi;
use crate::voice_fetch::{Hop, Transport};

pub const FILE: &str = "door-key.bin";
const MARK: &[u8] = b"fritz-door-key";
const DUCK: &str = ".duckdns.org";
const ASKS: &str = "https://www.duckdns.org/update";
/// Far more than it ever is, sealed.
const MOST: u64 = 4096;

/// `said` as a name, if it is one: a link's beginning and end are let go.
pub fn read(said: &str) -> Result<String, String> {
    let said = said.trim().to_ascii_lowercase();
    let name = said.strip_prefix("https://").unwrap_or(&said).trim_end_matches('/').trim_end_matches('.');
    if name.is_empty() {
        return Ok(String::new());
    }
    let part = |p: &str| (1..=63).contains(&p.len()) && !p.starts_with('-') && !p.ends_with('-') && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
    let parts: Vec<&str> = name.split('.').collect();
    // An address of numbers alone gets no certificate.
    let ends = parts.last().is_some_and(|last| last.bytes().any(|b| b.is_ascii_alphabetic()));
    if parts.len() >= 2 && name.len() <= 253 && ends && parts.iter().all(|p| part(p)) {
        Ok(name.to_owned())
    } else {
        Err("That isn't a name a link can have. One looks like something.duckdns.org.".to_owned())
    }
}

/// What Duck DNS knows `name` by, if it is one of its own.
pub fn duck(name: &str) -> Option<&str> {
    name.strip_suffix(DUCK)?.rsplit('.').next().filter(|part| !part.is_empty())
}

/// The key of a Duck DNS account. No `Debug`, as it may be the key.
#[derive(PartialEq, Eq)]
pub enum Key {
    No,
    Kept(String),
    /// Windows won't open it: see [`crate::secrets::Discord`].
    Unreadable,
}

/// The same, as Settings hears it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Has {
    No,
    Kept,
    Unreadable,
}

impl Key {
    pub fn has(&self) -> Has {
        match self {
            Self::No => Has::No,
            Self::Kept(_) => Has::Kept,
            Self::Unreadable => Has::Unreadable,
        }
    }
}

fn is_key(said: &str) -> bool {
    (16..=64).contains(&said.len()) && said.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

pub fn key(home: &Path) -> Key {
    let path = home.join(FILE);
    match std::fs::metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Key::No,
        Ok(m) if m.is_file() && m.len() <= MOST => {}
        _ => return Key::Unreadable,
    }
    let opened = std::fs::read(&path).ok().and_then(|sealed| dpapi(&sealed, MARK, false));
    opened.and_then(|plain| String::from_utf8(plain).ok()).filter(|k| is_key(k)).map_or(Key::Unreadable, Key::Kept)
}

/// Keep `said` as the key, in place of any before; nothing at all forgets it.
pub fn keep_key(home: &Path, said: &str) -> Result<(), String> {
    let (said, at) = (said.trim(), home.join(FILE));
    if said.is_empty() {
        return match std::fs::remove_file(at) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => Err(format!("The key couldn't be deleted: {e}")),
            _ => Ok(()),
        };
    }
    if !is_key(said) {
        return Err("That isn't a Duck DNS key. Its page calls it the token: letters and numbers, with four dashes.".to_owned());
    }
    let sealed = dpapi(said.as_bytes(), MARK, true).ok_or("Windows wouldn't seal the key, so it isn't kept.")?;
    crate::settings::write_atomic(&at, &sealed).map_err(|e| format!("The key couldn't be kept: {e}"))
}

/// Have Duck DNS lead `part`, a name of its own, to where this is asked from.
pub fn lead(net: &mut dyn Transport, part: &str, key: &str) -> Result<(), String> {
    let mut said = Vec::new();
    let went = net.get(&format!("{ASKS}?domains={part}&token={key}"), &mut |piece| {
        said.extend_from_slice(piece);
        if said.len() > 1024 { Err("its answer is too long".to_owned()) } else { Ok(()) }
    });
    match went {
        Ok(Hop::Body) if said.trim_ascii() == b"OK" => Ok(()),
        Ok(Hop::Body) if said.trim_ascii() == b"KO" => {
            Err("Duck DNS turned it down: the key isn't that account's, or it has no such name.".to_owned())
        }
        // Nowhere else is told the key.
        Ok(_) => Err("Duck DNS gave an answer that isn't one.".to_owned()),
        Err(why) => Err(format!("Duck DNS couldn't be asked: {}", why.replace(key, "…"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice_fetch::tests::Fake;

    const KEY: &str = "00000000-1111-2222-3333-444444444444";

    #[test]
    fn a_name_is_read_from_what_was_typed() {
        for (said, name) in [
            ("something.duckdns.org", "something.duckdns.org"),
            (" https://Something.DuckDNS.org/ ", "something.duckdns.org"),
            ("films.example.com.", "films.example.com"),
            ("", ""),
            ("  ", ""),
        ] {
            assert_eq!(read(said).as_deref(), Ok(name));
        }
        let long = format!("{}.com", "a".repeat(64));
        for not in ["localhost", "192.0.2.7", "a b.com", "-a.com", "a-.com", "a..com", "a.com/x", "a.com:443", "*.a.com", "a_b.com", "\u{fc}.com", &long, "a.com|b.com", "http://a.com"] {
            assert!(read(not).is_err(), "{not}");
        }
    }

    #[test]
    fn duck_dns_knows_its_own() {
        assert_eq!(duck("something.duckdns.org"), Some("something"));
        assert_eq!(duck("films.something.duckdns.org"), Some("something"));
        assert!(duck("something.example.com").is_none() && duck("duckdns.org").is_none() && duck("notduckdns.org").is_none());
    }

    #[test]
    fn its_key_is_kept_sealed_and_can_be_forgotten() {
        let home = crate::scratch::run().join("door-key");
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        assert!(key(&home) == Key::No);
        keep_key(&home, &format!(" {KEY}\n")).unwrap();
        assert!(key(&home) == Key::Kept(KEY.into()));
        let sealed = std::fs::read(home.join(FILE)).unwrap();
        assert!(!sealed.windows(8).any(|w| KEY.as_bytes().windows(8).any(|k| k == w)));
        for not in ["short", "00000000-1111-2222-3333-44444444444&", &"a".repeat(65)] {
            assert!(!keep_key(&home, not).unwrap_err().contains(not), "it isn't said again");
        }
        assert!(key(&home) == Key::Kept(KEY.into()), "the one there was stays");
        // What was sealed as something else doesn't open as this.
        std::fs::write(home.join(FILE), dpapi(KEY.as_bytes(), b"another", true).unwrap()).unwrap();
        assert!(key(&home) == Key::Unreadable);
        assert_eq!(Key::Kept(KEY.into()).has(), Has::Kept);
        keep_key(&home, "").unwrap();
        keep_key(&home, "").unwrap();
        assert!(key(&home) == Key::No);
    }

    #[test]
    fn it_is_led_here_and_the_key_is_in_no_message() {
        let at = format!("{ASKS}?domains=something&token={KEY}");
        let asked = |answer: Option<&[u8]>| {
            let mut net = Fake::default();
            if let Some(answer) = answer {
                net.served.insert(at.clone(), answer.to_vec());
            }
            let went = lead(&mut net, "something", KEY);
            assert_eq!(net.asked, std::slice::from_ref(&at), "once, and with no address of this home's");
            went
        };
        assert_eq!(asked(Some(b"OK")), Ok(()));
        assert!(asked(Some(b"KO")).unwrap_err().contains("turned it down"));
        for odd in [&b"<html>"[..], b"", &[b'O'; 2000]] {
            assert!(!asked(Some(odd)).unwrap_err().contains(KEY));
        }
        assert_eq!(asked(None).unwrap_err(), "Duck DNS couldn't be asked: the server answered 404");
        /// One that says what it was asked.
        struct Says;
        impl Transport for Says {
            fn get(&mut self, url: &str, _: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
                Err(format!("no way to {url}"))
            }
        }
        assert!(!lead(&mut Says, "something", KEY).unwrap_err().contains(KEY));
        /// One that sends it elsewhere.
        struct Moves(u32);
        impl Transport for Moves {
            fn get(&mut self, _: &str, _: &mut dyn FnMut(&[u8]) -> Result<(), String>) -> Result<Hop, String> {
                self.0 += 1;
                Ok(Hop::Redirect("https://example.test/".to_owned()))
            }
        }
        let mut moves = Moves(0);
        assert!(lead(&mut moves, "something", KEY).is_err() && moves.0 == 1, "nobody else is told the key");
    }
}
