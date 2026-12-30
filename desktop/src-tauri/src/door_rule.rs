//! Windows' firewall and the cinema's door (plan 29, C21): one rule that lets
//! callers in, for this program and one port, and nothing wider.
//!
//! It names Fritz's desk app and not Caddy, as the port is the desk's: it opens
//! it, and hands it to Caddy as it is (cinema_door.rs). So Caddy can be called
//! at nothing it might open itself. The rule is made only at the owner's click
//! in Settings › Plex, and taken away the same way, and Windows asks them each
//! time. The door isn't opened without it: Windows would then ask by itself,
//! and make a rule for every port.
//!
//! Whether it is there is read from the registry, where Windows keeps its
//! rules, which anybody may read.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

use serde::Serialize;
use windows::core::{w, PWSTR};
use windows::Win32::Foundation::{ERROR_MORE_DATA, ERROR_NO_MORE_ITEMS, ERROR_SUCCESS};
use windows::Win32::System::Registry::{RegCloseKey, RegEnumValueW, RegOpenKeyExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ, REG_SZ, REG_VALUE_TYPE};
use windows::Win32::UI::Shell::{FOLDERID_System, SHGetKnownFolderPath, KF_FLAG_DEFAULT};

use crate::cinema_door::PORT;

/// What it is called in Windows' own list.
const CALLED: &str = "Mister Fritz (cinema door)";

/// How the rules stand to him.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Rule {
    There,
    Missing,
    /// There is one that keeps callers from him, and in Windows that counts
    /// for more than any that lets them in.
    Blocked,
}

/// What a rule can say that keeps nobody from it: one that says more lets in
/// some callers alone, and is taken for none.
const PLAIN: [&str; 11] = ["Action", "Active", "Dir", "Protocol", "LPort", "App", "Name", "Desc", "EmbedCtxt", "Edge", "Defer"];

/// Whether one of Windows' rules is about callers at the door of `exe`: true
/// for one that lets them in, false for one that doesn't.
fn about(rule: &str, exe: &str) -> Option<bool> {
    let (mut active, mut comes, mut its, mut lets, mut kind, mut ports) = (false, false, false, None, None, Vec::new());
    let mut plain = true;
    for (name, value) in rule.split('|').filter_map(|part| part.split_once('=')) {
        plain &= PLAIN.contains(&name) || name.starts_with("LPort2");
        match name {
            "Active" => active = value.eq_ignore_ascii_case("TRUE"),
            "Dir" => comes = value.eq_ignore_ascii_case("In"),
            "App" => its = expanded(value).eq_ignore_ascii_case(exe),
            "Action" => lets = Some(value.eq_ignore_ascii_case("Allow")),
            "Protocol" => kind = Some(value.to_owned()),
            "LPort" => ports.push(value.parse() == Ok(PORT)),
            _ if name.starts_with("LPort2") => ports.push(value.split_once('-').is_some_and(|(from, to)| {
                from.parse().is_ok_and(|from: u16| from <= PORT) && to.parse().is_ok_and(|to: u16| to >= PORT)
            })),
            _ => {}
        }
    }
    const TCP: &str = "6";
    let here = kind.is_none_or(|k| k == TCP) && (ports.is_empty() || ports.contains(&true));
    lets.filter(|lets| active && comes && its && here && (plain || !lets))
}

/// `%SystemDrive%` and its like, as they are here.
fn expanded(path: &str) -> String {
    match path.strip_prefix('%').and_then(|rest| rest.split_once('%')) {
        Some((name, rest)) => std::env::var(name).map_or_else(|_| path.to_owned(), |is| is + rest),
        None => path.to_owned(),
    }
}

fn of(rules: impl Iterator<Item = String>, exe: &str) -> Rule {
    let mut rule = Rule::Missing;
    for lets in rules.filter_map(|r| about(&r, exe)) {
        if !lets {
            return Rule::Blocked;
        }
        rule = Rule::There;
    }
    rule
}

/// Windows' rules for its firewall, each as the line it keeps; None if they
/// couldn't be read to their end.
fn rules() -> Option<Vec<String>> {
    let mut all = Vec::new();
    let mut key = HKEY::default();
    let at = w!(r"SYSTEM\CurrentControlSet\Services\SharedAccess\Parameters\FirewallPolicy\FirewallRules");
    // SAFETY: the key is closed once, and each buffer is as long as is said.
    unsafe {
        if RegOpenKeyExW(HKEY_LOCAL_MACHINE, at, None, KEY_READ, &mut key) != ERROR_SUCCESS {
            return None;
        }
        let (mut name, mut value) = ([0u16; 512], vec![0u16; 32 * 1024]);
        let whole = (0..).find_map(|i| {
            let (mut names, mut bytes) = (name.len() as u32, (value.len() * 2) as u32);
            let mut kind = REG_VALUE_TYPE::default();
            let said = RegEnumValueW(
                key,
                i,
                Some(PWSTR(name.as_mut_ptr())),
                &mut names,
                None,
                Some(&raw mut kind.0),
                Some(value.as_mut_ptr().cast()),
                Some(&mut bytes),
            );
            match said {
                ERROR_SUCCESS if kind == REG_SZ => {
                    all.push(String::from_utf16_lossy(&value[..bytes as usize / 2]).trim_end_matches('\0').to_owned());
                    None
                }
                // One that is too long is none of these.
                ERROR_SUCCESS | ERROR_MORE_DATA => None,
                other => Some(other == ERROR_NO_MORE_ITEMS),
            }
        });
        let _ = RegCloseKey(key);
        whole.filter(|whole| *whole).map(|_| all)
    }
}

fn this_program() -> Option<String> {
    std::env::current_exe().ok()?.into_os_string().into_string().ok()
}

/// How they stand now, or stood last where Windows won't say: nobody's evening
/// is to end for that.
#[must_use]
pub fn read() -> Rule {
    static LAST: Mutex<Rule> = Mutex::new(Rule::Missing);
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    if let (Some(exe), Some(rules)) = (this_program(), rules()) {
        *last = of(rules.into_iter(), &exe);
    }
    *last
}

/// What Windows' own program for it is told.
fn asks(there: bool, exe: &str) -> String {
    if there {
        format!(r#"advfirewall firewall add rule name="{CALLED}" dir=in action=allow program="{exe}" protocol=TCP localport={PORT}"#)
    } else {
        format!(r#"advfirewall firewall delete rule name="{CALLED}" dir=in program="{exe}" protocol=TCP localport={PORT}"#)
    }
}

/// Have the rule there, or no longer. Windows asks the owner first, and until
/// they have answered this waits.
pub fn ask(there: bool) -> Result<Rule, String> {
    let exe = this_program().ok_or("Windows wouldn't say where he runs from.")?;
    // SAFETY: the path is copied, and the memory Windows gave is given back.
    let system = unsafe {
        let path = SHGetKnownFolderPath(&FOLDERID_System, KF_FLAG_DEFAULT, None).map_err(|e| format!("Windows wouldn't say where it is: {e}"))?;
        let said = path.to_string();
        windows::Win32::System::Com::CoTaskMemFree(Some(path.0.cast_const().cast()));
        said.map_err(|e| e.to_string())?
    };
    let ended = crate::plex_server::to_its_end(&Path::new(&system).join("netsh.exe"), &asks(there, &exe), true)?;
    let now = read();
    match ended {
        None => Err("Windows was told no, so nothing has changed.".to_owned()),
        Some(_) if (now == Rule::Missing) != there => {
            tracing::info!(?now, "Windows' rule for the cinema's door");
            Ok(now)
        }
        Some(code) => Err(format!("Windows' firewall didn't take it ({code}).")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXE: &str = r"C:\Users\someone\AppData\Local\Mister Fritz\fritz.exe";

    fn line(more: &str) -> String {
        format!("v2.33|Action=Allow|Active=TRUE|Dir=In|Protocol=6|LPort=443|App={EXE}|Name={CALLED}|{more}")
    }

    #[test]
    fn it_is_the_rule_for_him_and_the_one_port() {
        let ours = line("");
        assert_eq!(about(&ours, EXE), Some(true));
        assert_eq!(about(&ours, &EXE.to_uppercase()), Some(true));
        for (from, to) in [
            ("Active=TRUE", "Active=FALSE"),
            ("Dir=In", "Dir=Out"),
            ("Protocol=6", "Protocol=17"),
            ("LPort=443", "LPort=8443"),
            ("LPort=443", "LPort2_10=500-600"),
            ("fritz.exe", "caddy.exe"),
            ("Action=Allow|", ""),
        ] {
            assert_eq!(about(&ours.replace(from, to), EXE), None, "{to}");
        }
        assert_eq!(about(&ours.replace("Action=Allow", "Action=Block"), EXE), Some(false));
        // One that is wider lets them in as well.
        for wide in ["LPort=80|LPort=443", "LPort2_10=400-500", ""] {
            assert_eq!(about(&ours.replace("LPort=443", wide), EXE), Some(true), "{wide}");
        }
        assert_eq!(about(&ours.replace("Protocol=6|LPort=443|", ""), EXE), Some(true));
        // One for some callers alone isn't what the door needs; one that keeps
        // some of them out may be keeping out the owner's friends.
        for some in ["Profile=Private|", "RA4=LocalSubnet|", "LA4=192.0.2.7|", "IFType=Lan|", "RPort=9|"] {
            assert_eq!(about(&line(some), EXE), None, "{some}");
            assert_eq!(about(&line(some).replace("Action=Allow", "Action=Block"), EXE), Some(false), "{some}");
        }
    }

    #[test]
    fn one_that_keeps_them_out_counts_for_more() {
        let all = |lines: &[String]| of(lines.iter().cloned(), EXE);
        let blocks = line("").replace("Allow", "Block");
        assert_eq!(all(&[]), Rule::Missing);
        assert_eq!(all(&["v2.33|Action=Allow|Active=TRUE|Dir=In|Name=another|".into(), line("")]), Rule::There);
        assert_eq!(all(&[line(""), blocks.clone()]), Rule::Blocked);
        assert_eq!(all(&[blocks, line("")]), Rule::Blocked);
    }

    #[test]
    fn a_path_is_read_as_windows_writes_it() {
        let system = std::env::var("SystemDrive").unwrap();
        assert_eq!(expanded(r"%SystemDrive%\fritz.exe"), format!(r"{system}\fritz.exe"));
        assert_eq!(expanded(r"%nothing of the kind%\x"), r"%nothing of the kind%\x");
        assert_eq!(expanded(r"C:\100%\x"), r"C:\100%\x");
    }

    /// This PC's own, only read. There are always some.
    #[test]
    fn windows_rules_can_be_read_by_anybody() {
        let rules = rules().unwrap();
        assert!(rules.len() > 10 && rules.iter().all(|r| r.starts_with('v')), "{}", rules.len());
        assert!(rules.iter().any(|r| r.contains("|LPort=")));
        assert_eq!(read(), Rule::Missing, "no test has one");
    }

    #[test]
    fn windows_is_asked_for_that_and_nothing_wider() {
        assert_eq!(
            asks(true, EXE),
            format!(r#"advfirewall firewall add rule name="Mister Fritz (cinema door)" dir=in action=allow program="{EXE}" protocol=TCP localport=443"#)
        );
        assert_eq!(
            asks(false, EXE),
            format!(r#"advfirewall firewall delete rule name="Mister Fritz (cinema door)" dir=in program="{EXE}" protocol=TCP localport=443"#)
        );
    }
}
