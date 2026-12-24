//! Keeping down the RAM Ollama holds for old prompts (plan 26, E1): two
//! settings of its server's own, offered beneath his models and set only
//! where the owner ticks it, as they are for all that Ollama runs.
//!
//! Ollama takes them from its environment as it starts. So they are the
//! owner's own variables (`HKCU\Environment`, as `setx` writes them), and
//! Windows is told, so that an Ollama started afterwards has them without a
//! sign-out. Fritz doesn't quit the one that runs: the page says to.
//!
//! One that is there already is the owner's, whatever it is: it is shown,
//! and left alone. What Fritz writes he notes down (`WROTE`), and only that
//! is taken away again, and only while it is still as he wrote it: here as
//! it is unticked, or by the uninstaller (`windows/hooks.nsh`), which reads
//! the note where Fritz's settings would be out of its reach.

use std::sync::{Mutex, PoisonError};

use serde::Serialize;
use windows::core::HSTRING;
use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS, LPARAM, WIN32_ERROR, WPARAM};
use windows::Win32::System::Registry::{
    RegDeleteKeyValueW, RegGetValueW, RegSetKeyValueW, HKEY, HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, REG_SZ, RRF_NOEXPAND,
    RRF_RT_REG_EXPAND_SZ, RRF_RT_REG_SZ,
};
use windows::Win32::UI::WindowsAndMessaging::{SendMessageTimeoutW, HWND_BROADCAST, SMTO_ABORTIFHUNG, WM_SETTINGCHANGE};

/// The two, and what they are set to: how many checkpoints of one prompt are
/// kept (32 without it), and how many MiB of other prompts (8192). The same
/// as setup_steps.py's OLLAMA_MEMORY, by a test.
pub const LIMITS: [(&str, &str); 2] = [("LLAMA_ARG_CTX_CHECKPOINTS", "8"), ("LLAMA_ARG_CACHE_RAM", "4096")];

/// The owner's variables, and those of everybody on this PC.
const OWNERS: &str = "Environment";
const EVERYBODYS: &str = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment";
/// Where Fritz notes down what he wrote, each under its variable's name. The
/// uninstaller's hook reads the same place.
const WROTE: &str = r"Software\com.divora.fritz\OllamaMemory";

/// Held while they are changed, so that two changes never mix.
static ONE: Mutex<()> = Mutex::new(());

/// How the two stand on this PC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Memory {
    /// Both are set, by whomever.
    pub on: bool,
    /// Fritz set one or both.
    pub his: bool,
    /// Those that somebody else set.
    pub theirs: Vec<Variable>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Variable {
    pub name: &'static str,
    pub value: String,
}

/// How they stand.
pub fn status() -> Result<Memory, String> {
    Keys::real().status()
}

/// Set those that aren't there, or take away those Fritz set. Waits for
/// Windows to pass it on.
pub fn set(on: bool) -> Result<Memory, String> {
    let _one = ONE.lock().unwrap_or_else(PoisonError::into_inner);
    let keys = Keys::real();
    let done = keys.switch(on);
    // Of the first, even if the second was refused.
    tell_windows();
    done?;
    keys.status()
}

/// Where they are read and written.
struct Keys {
    owners: Key,
    everybodys: Key,
    wrote: Key,
}

struct Key(HKEY, HSTRING);

impl Keys {
    fn real() -> Self {
        Self {
            owners: Key(HKEY_CURRENT_USER, OWNERS.into()),
            everybodys: Key(HKEY_LOCAL_MACHINE, EVERYBODYS.into()),
            wrote: Key(HKEY_CURRENT_USER, WROTE.into()),
        }
    }

    /// What the variable `name` is, the owner's before everybody's, as
    /// Windows has it; and whether it is as Fritz wrote it.
    fn there(&self, name: &str) -> Result<Option<(String, bool)>, String> {
        if let Some(value) = self.owners.get(name)? {
            let his = self.wrote.get(name)?.as_ref() == Some(&value);
            return Ok(Some((value, his)));
        }
        Ok(self.everybodys.get(name)?.map(|value| (value, false)))
    }

    fn status(&self) -> Result<Memory, String> {
        let mut now = Memory { on: true, his: false, theirs: Vec::new() };
        for (name, _) in LIMITS {
            match self.there(name)? {
                None => now.on = false,
                Some((_, true)) => now.his = true,
                Some((value, false)) => now.theirs.push(Variable { name, value }),
            }
        }
        Ok(now)
    }

    fn switch(&self, on: bool) -> Result<(), String> {
        for (name, value) in LIMITS {
            let there = self.there(name)?;
            if on {
                if there.is_none() {
                    // Noted first: cut off between the two, there is nothing
                    // that would pass for the owner's.
                    self.wrote.set(name, value)?;
                    self.owners.set(name, value)?;
                }
                continue;
            }
            if matches!(there, Some((_, true))) {
                self.owners.delete(name)?;
            }
            self.wrote.delete(name)?;
        }
        Ok(())
    }
}

impl Key {
    /// None where there is no such value, or an empty one, which to Windows
    /// is no variable.
    fn get(&self, name: &str) -> Result<Option<String>, String> {
        let mut buf = [0u16; 1024];
        let mut bytes = size_of_val(&buf) as u32;
        // SAFETY: the buffer and its size are this function's own, and
        // Windows writes no more than the size allows.
        let r = unsafe {
            RegGetValueW(
                self.0,
                &self.1,
                &HSTRING::from(name),
                RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ | RRF_NOEXPAND,
                None,
                Some(buf.as_mut_ptr().cast()),
                Some(&mut bytes),
            )
        };
        if r == ERROR_FILE_NOT_FOUND {
            return Ok(None);
        }
        said(r, name, "read")?;
        let len = buf.iter().position(|c| *c == 0).unwrap_or(buf.len());
        Ok(Some(String::from_utf16_lossy(&buf[..len])).filter(|v| !v.is_empty()))
    }

    /// Makes the key too, where there is none.
    fn set(&self, name: &str, value: &str) -> Result<(), String> {
        let wide: Vec<u16> = value.encode_utf16().chain([0]).collect();
        // SAFETY: the text outlives the call, and its size is given in bytes,
        // the zero at its end included.
        let r = unsafe {
            RegSetKeyValueW(
                self.0,
                &self.1,
                &HSTRING::from(name),
                REG_SZ.0,
                Some(wide.as_ptr().cast()),
                size_of_val(wide.as_slice()) as u32,
            )
        };
        said(r, name, "set")
    }

    fn delete(&self, name: &str) -> Result<(), String> {
        // SAFETY: only names, which outlive the call.
        let r = unsafe { RegDeleteKeyValueW(self.0, &self.1, &HSTRING::from(name)) };
        if r == ERROR_FILE_NOT_FOUND {
            return Ok(());
        }
        said(r, name, "take away")
    }
}

fn said(r: WIN32_ERROR, name: &str, doing: &str) -> Result<(), String> {
    if r == ERROR_SUCCESS {
        return Ok(());
    }
    Err(format!("Windows didn't let Fritz {doing} {name}: {}", r.to_hresult().message()))
}

/// Have whoever starts programs read the variables again, as `setx` does.
fn tell_windows() {
    let what = HSTRING::from("Environment");
    // SAFETY: the text outlives the call, which waits for each window, a
    // second at most, and for none that hangs.
    unsafe {
        SendMessageTimeoutW(
            HWND_BROADCAST,
            WM_SETTINGCHANGE,
            WPARAM(0),
            LPARAM(what.as_ptr() as isize),
            SMTO_ABORTIFHUNG,
            1000,
            None,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Registry::{RegDeleteTreeW, RegSetKeyValueW, REG_DWORD};

    const FIRST: &str = LIMITS[0].0;
    const SECOND: &str = LIMITS[1].0;

    /// Keys of a test's own, gone with it.
    struct Mine(Keys, HSTRING);

    impl Mine {
        fn new(name: &str) -> Self {
            // No key shared with another test, which could be deleting it.
            let root = format!(r"Software\com.divora.fritz.test-{}-{name}", std::process::id());
            let key = |leaf: &str| Key(HKEY_CURRENT_USER, format!(r"{root}\{leaf}").into());
            Self(Keys { owners: key("owners"), everybodys: key("everybodys"), wrote: key("wrote") }, root.into())
        }

        fn now(&self) -> (bool, bool, Vec<(&'static str, String)>) {
            let m = self.0.status().unwrap();
            (m.on, m.his, m.theirs.into_iter().map(|v| (v.name, v.value)).collect())
        }

        /// The owner's two, as they are in the registry.
        fn owners(&self) -> [Option<String>; 2] {
            [FIRST, SECOND].map(|name| self.0.owners.get(name).unwrap())
        }

        fn wrote(&self) -> [Option<String>; 2] {
            [FIRST, SECOND].map(|name| self.0.wrote.get(name).unwrap())
        }
    }

    impl Drop for Mine {
        fn drop(&mut self) {
            // SAFETY: only a name, of the test's own key.
            unsafe {
                let _ = RegDeleteTreeW(HKEY_CURRENT_USER, &self.1);
                let _ = windows::Win32::System::Registry::RegDeleteKeyW(HKEY_CURRENT_USER, &self.1);
            }
        }
    }

    fn some(a: &str, b: &str) -> [Option<String>; 2] {
        [Some(a.to_owned()), Some(b.to_owned())]
    }

    #[test]
    fn ticked_it_sets_both_and_unticked_it_takes_them_away() {
        let k = Mine::new("both");
        assert_eq!(k.now(), (false, false, vec![]));
        // Nothing to take away, which is no trouble.
        k.0.switch(false).unwrap();
        k.0.switch(true).unwrap();
        assert_eq!(k.owners(), some("8", "4096"));
        assert_eq!(k.now(), (true, true, vec![]));
        k.0.switch(true).unwrap();
        assert_eq!(k.now(), (true, true, vec![]));
        k.0.switch(false).unwrap();
        assert_eq!((k.owners(), k.wrote()), ([None, None], [None, None]));
        assert_eq!(k.now(), (false, false, vec![]));
    }

    /// The owner's stay as they are, on and off, though they be the same.
    #[test]
    fn what_was_there_is_shown_and_left_alone() {
        let k = Mine::new("theirs");
        k.0.owners.set(SECOND, "2048").unwrap();
        assert_eq!(k.now(), (false, false, vec![(SECOND, "2048".into())]));
        k.0.switch(true).unwrap();
        assert_eq!(k.now(), (true, true, vec![(SECOND, "2048".into())]));
        assert_eq!(k.wrote(), [Some("8".into()), None]);
        k.0.switch(false).unwrap();
        assert_eq!(k.owners(), [None, Some("2048".into())]);
        for (name, value) in LIMITS {
            k.0.owners.set(name, value).unwrap();
        }
        assert_eq!(k.now(), (true, false, vec![(FIRST, "8".into()), (SECOND, "4096".into())]));
        k.0.switch(true).unwrap();
        k.0.switch(false).unwrap();
        assert_eq!(k.owners(), some("8", "4096"));
    }

    /// One of his that the owner has changed is the owner's from then on.
    #[test]
    fn one_changed_since_is_the_owners() {
        let k = Mine::new("changed");
        k.0.switch(true).unwrap();
        k.0.owners.set(FIRST, "16").unwrap();
        assert_eq!(k.now(), (true, true, vec![(FIRST, "16".into())]));
        k.0.switch(false).unwrap();
        assert_eq!((k.owners(), k.wrote()), ([Some("16".into()), None], [None, None]));
        // Set back to what Fritz would have written, it is still theirs.
        k.0.owners.set(FIRST, "8").unwrap();
        assert_eq!(k.now(), (false, false, vec![(FIRST, "8".into())]));
    }

    /// Set for everybody on this PC, one is there: not the owner's to undo,
    /// nor Fritz's to set over.
    #[test]
    fn one_for_everybody_counts() {
        let k = Mine::new("everybody");
        k.0.everybodys.set(FIRST, "4").unwrap();
        assert_eq!(k.now(), (false, false, vec![(FIRST, "4".into())]));
        k.0.switch(true).unwrap();
        assert_eq!(k.owners(), [None, Some("4096".into())]);
        assert_eq!(k.now(), (true, true, vec![(FIRST, "4".into())]));
    }

    /// An empty one is none to Windows, and what can't be read isn't taken
    /// for nothing.
    #[test]
    fn an_empty_one_is_none_and_an_odd_one_is_not() {
        let k = Mine::new("odd");
        k.0.owners.set(FIRST, "").unwrap();
        assert_eq!(k.now(), (false, false, vec![]));
        let number = 8u32;
        // SAFETY: the number outlives the call, which is told its size.
        let r = unsafe {
            RegSetKeyValueW(
                k.0.owners.0,
                &k.0.owners.1,
                &HSTRING::from(SECOND),
                REG_DWORD.0,
                Some((&raw const number).cast()),
                size_of_val(&number) as u32,
            )
        };
        assert_eq!(r, ERROR_SUCCESS);
        let why = k.0.status().unwrap_err();
        assert!(why.starts_with(&format!("Windows didn't let Fritz read {SECOND}: ")), "{why}");
        assert!(k.0.switch(true).is_err());
        assert_eq!(k.0.owners.get(FIRST).unwrap().as_deref(), Some("8"));
    }

    /// The setup's script prints the same two, and the README has them.
    #[test]
    fn they_are_the_brains_own() {
        let steps = include_str!("../../../setup_steps.py");
        let [(a, x), (b, y)] = LIMITS;
        assert!(steps.contains(&format!("OLLAMA_MEMORY = {{\"{a}\": \"{x}\", \"{b}\": \"{y}\"}}")));
    }

    /// The uninstaller's hook takes away these two and no more, by Fritz's
    /// own note, and not as a new version is put in.
    #[test]
    fn the_uninstallers_hook_undoes_it_by_the_same_note() {
        let hooks = include_str!("../windows/hooks.nsh").replace("\r\n", "\n");
        assert!(hooks.contains(&format!("!define FRITZ_OLLAMA_WROTE \"{WROTE}\"\n")));
        let at = hooks.find("!macro NSIS_HOOK_POSTUNINSTALL").expect("a post-uninstall hook");
        let body = &hooks[at..at + hooks[at..].find("!macroend").unwrap()];
        assert!(body.contains("  ${If} $EXEFILE != \"uninstall.exe\"\n    !insertmacro FRITZ_LET_OLLAMA_BE\n  ${EndIf}\n"), "{body}");
        for (name, _) in LIMITS {
            assert!(hooks.contains(&format!("  !insertmacro FRITZ_TAKE_AWAY \"{name}\"\n")), "{name}");
        }
        assert_eq!(hooks.matches("!insertmacro FRITZ_TAKE_AWAY ").count(), LIMITS.len());
    }

    #[test]
    fn the_pages_have_its_words() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../../src/avatar/wire.fixture.json")).unwrap();
        let [none, theirs, his] = fixture["ollamaMemorySamples"].as_array().unwrap().as_slice() else { panic!("three") };
        let of = |m: Memory| serde_json::to_value(m).unwrap();
        assert_eq!(&of(Memory { on: false, his: false, theirs: vec![] }), none);
        let two = LIMITS.map(|(name, value)| Variable { name, value: value.into() }).to_vec();
        assert_eq!(&of(Memory { on: true, his: false, theirs: two }), theirs);
        let one = vec![Variable { name: SECOND, value: "2048".into() }];
        assert_eq!(&of(Memory { on: true, his: true, theirs: one }), his);
    }

    /// Reads this PC's real ones, and changes nothing.
    #[test]
    #[ignore = "says how this PC is set"]
    fn the_real_ones() {
        println!("{:?}", status());
    }
}
