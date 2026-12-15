//! His settings file, `.env`, in his data folder: one setting read or
//! written by name, with every other line left as it is, as the file is the
//! owner's to change too. Read as the brain's python-dotenv reads it: the
//! last line for a name is the one that counts.

use std::io;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use crate::companion::{unquoted, without_comment};

pub const FILE: &str = ".env";

/// What `line` sets `name` to, as it is written, if it does.
fn assigned<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let blank = [' ', '\t'];
    let line = line.trim();
    let line = match line.strip_prefix("export") {
        Some(rest) if rest.starts_with(blank) => rest.trim_start_matches(blank),
        _ => line,
    };
    Some(line.strip_prefix(name)?.trim_start_matches(blank).strip_prefix('=')?.trim_start())
}

/// What `text` sets `name` to.
pub fn get(text: &str, name: &str) -> Option<String> {
    let value = text.lines().rev().find_map(|l| assigned(l, name))?;
    let value = if value.starts_with(['"', '\'']) { unquoted(value)? } else { without_comment(value) };
    Some(value.to_owned())
}

/// `text` with each name set to its value: on the line that counts, or on a
/// new one at the end. Refused for a value that wouldn't be read back as it
/// is, and in place of one that can't be read here (in quotes that go on on
/// the next line, say), which may be more than this line.
pub fn set(text: &str, values: &[(&str, String)]) -> Result<String, String> {
    let end = if text.contains("\r\n") || text.is_empty() { "\r\n" } else { "\n" };
    let mut lines: Vec<String> = text.split_inclusive('\n').map(str::to_owned).collect();
    for (name, value) in values {
        let line = format!("{name}={value}");
        if value.contains(['\n', '\r', '\\']) || value.contains("${") || get(&line, name).as_ref() != Some(value) {
            return Err(format!("{name} can't be kept in his settings file as it is."));
        }
        match lines.iter().rposition(|l| assigned(l, name).is_some()) {
            Some(_) if get(text, name).is_none() => {
                return Err(format!("{name} in his settings file ({FILE}) isn't written in a way Fritz can change. Put it on one line."));
            }
            Some(i) => lines[i] = line + end,
            None => {
                if let Some(last) = lines.last_mut().filter(|l| !l.ends_with('\n')) {
                    last.push_str(end);
                }
                lines.push(line + end);
            }
        }
    }
    Ok(lines.concat())
}

/// The file in `home`; empty when there is none.
pub fn read(home: &Path) -> io::Result<String> {
    match std::fs::read_to_string(home.join(FILE)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
        text => text,
    }
}

/// What `update` is to set, or why not.
pub type Change = Result<Vec<(&'static str, String)>, String>;

/// Set what `change` makes of the file in `home`, one change at a time.
pub fn update(home: &Path, change: impl FnOnce(&str) -> Change) -> Result<(), String> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let refused = |e| format!("His settings file couldn't be changed: {e}");
    let text = read(home).map_err(refused)?;
    let after = set(&text, &change(&text)?)?;
    if after == text {
        return Ok(());
    }
    crate::settings::write_atomic(&home.join(FILE), after.as_bytes()).map_err(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HIS: &str = "# His settings.\r\nROOT_USER=desktop-nick-pc\r\n\r\n# export WEATHER=off\r\nexport WEATHER = \"a, b\" # here\r\nEMPTY=\r\nLINKS=a=b , c=d #no\r\n";

    #[test]
    fn a_setting_is_read_as_the_brain_reads_it() {
        for (name, want) in [
            ("ROOT_USER", Some("desktop-nick-pc")),
            ("WEATHER", Some("a, b")),
            ("EMPTY", Some("")),
            ("LINKS", Some("a=b , c=d")),
            ("ROOT", None),
            ("USER", None),
            ("", None),
        ] {
            assert_eq!(get(HIS, name).as_deref(), want, "{name}");
        }
        assert_eq!(get("A=1\nA=2\n#A=3", "A").as_deref(), Some("2"), "the last counts");
        assert_eq!(get("A='one' two", "A"), None, "what dotenv can't read is no value");
        assert_eq!(get("exportA=1", "A"), None, "another name");
    }

    #[test]
    fn a_setting_is_changed_and_nothing_else_is() {
        let after = set(HIS, &[("ROOT_USER", "discord-1".into()), ("WEATHER", "c".into()), ("NEW", "x y".into())]).unwrap();
        let want = HIS
            .replace("desktop-nick-pc", "discord-1")
            .replace("\r\nexport WEATHER = \"a, b\" # here", "\r\nWEATHER=c")
            + "NEW=x y\r\n";
        assert_eq!(after, want);
        assert_eq!(set("A=1\nA=2\nB=3", &[("A", "4".into()), ("C", "5".into())]).unwrap(), "A=1\nA=4\nB=3\nC=5\n");
        assert_eq!(set("", &[("A", "1".into())]).unwrap(), "A=1\r\n");
    }

    /// Nothing is written that would be read as something else.
    #[test]
    fn a_value_that_wouldnt_read_back_is_refused() {
        for value in ["a\nROOT_USER=x", "a\rb", "a #b", " a", "\"a\"", "'a", "${HOME}", "a\\b"] {
            assert!(set(HIS, &[("A", value.into())]).is_err(), "{value:?}");
        }
        // Nor one that can't be read: what follows may be more of it.
        for his in ["A=\"b,\nc\"\n", "A='b' c", "A=\"b"] {
            assert_eq!(get(his, "A"), None);
            assert!(set(his, &[("A", "1".into())]).is_err(), "{his}");
            assert!(set(his, &[("B", "1".into())]).is_ok(), "another's is no matter");
        }
        for value in ["", "a#b", "a=b,c=d", "a b"] {
            assert_eq!(get(&set(HIS, &[("A", value.into())]).unwrap(), "A").as_deref(), Some(value));
        }
    }

    #[test]
    fn the_file_is_made_changed_and_left_alone() {
        let home = std::env::temp_dir().join(format!("fritz-env-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        update(&home, |text| {
            assert_eq!(text, "");
            Ok(vec![("A", "1".into())])
        })
        .unwrap();
        update(&home, |text| Ok(vec![("B", get(text, "A").unwrap() + "2")])).unwrap();
        assert_eq!(read(&home).unwrap(), "A=1\r\nB=12\r\n");
        let written = |h: &Path| std::fs::metadata(h.join(FILE)).unwrap().modified().unwrap();
        let before = written(&home);
        std::thread::sleep(std::time::Duration::from_millis(30));
        update(&home, |_| Ok(vec![("A", "1".into())])).unwrap();
        assert_eq!(written(&home), before, "nothing new to write");
        assert!(update(&home, |_| Ok(vec![("A", "1\n".into())])).is_err());
        assert_eq!(update(&home, |_| Err("No.".into())), Err("No.".into()));
        assert_eq!(read(&home).unwrap(), "A=1\r\nB=12\r\n");
        // Neither one that isn't text nor a folder in its place is ever
        // taken for none.
        std::fs::write(home.join(FILE), b"A=\xff\r\n").unwrap();
        assert!(update(&home, |_| Ok(vec![("A", "1".into())])).is_err());
        assert_eq!(std::fs::read(home.join(FILE)).unwrap(), b"A=\xff\r\n");
        std::fs::remove_file(home.join(FILE)).unwrap();
        std::fs::create_dir(home.join(FILE)).unwrap();
        assert!(update(&home, |_| Ok(vec![("A", "1".into())])).is_err());
        std::fs::remove_dir_all(&home).unwrap();
    }
}
