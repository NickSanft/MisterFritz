//! What his keys would type (plan 22, R26). AltGr, on the layouts that have
//! it, is Ctrl and Alt together to Windows: a hotkey on Ctrl+Alt+A takes
//! AltGr+A too, so on a Polish keyboard no app gets the "ą", and nothing
//! says why. His four keys come on Ctrl+Alt.
//!
//! Such a key is the owner's call ([`crate::hotkeys::chord_problem`]):
//! Settings › Hotkeys says what each of his keys would type, on its row, and
//! offers another, never refusing one.
//!
//! The one offered is on Win and Alt, or Win, Ctrl and Alt: with Win down no
//! layout types anything. Windows is asked for it first, and has several of
//! the first kind already (Win+Alt+F, on the PC this was written on).
//! Ctrl+Alt+Shift would be no better: of the 56 layouts of Windows' own that
//! type something with Ctrl+Alt+A, most do with Shift as well (Ą).
//!
//! Every layout the owner has is asked, not the one in use alone: Windows
//! keeps his key whichever they change to.

use std::collections::BTreeMap;

use serde::Serialize;
use tauri_plugin_global_shortcut::{Code, Modifiers, Shortcut};
use windows::core::PCWSTR;
use windows::Win32::Globalization::{GetLocaleInfoEx, LCIDToLocaleName, LOCALE_SENGLISHLANGUAGENAME};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetKeyboardLayoutList, MapVirtualKeyExW, RegisterHotKey, ToUnicodeEx, UnregisterHotKey, HKL, HOT_KEY_MODIFIERS,
    MAPVK_VK_TO_VSC, MOD_ALT, MOD_CONTROL, MOD_NOREPEAT, MOD_SHIFT, MOD_WIN, VK_CONTROL, VK_LCONTROL, VK_LSHIFT, VK_MENU,
    VK_OEM_1, VK_OEM_2, VK_OEM_3, VK_OEM_4, VK_OEM_5, VK_OEM_6, VK_OEM_7, VK_OEM_COMMA, VK_OEM_MINUS, VK_OEM_PERIOD,
    VK_OEM_PLUS, VK_RMENU, VK_SHIFT, VK_SPACE,
};

/// What one of his keys would type, were it not his.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Typed {
    /// The key, as it is held (`hotkeys::bound_now`).
    pub key: String,
    /// The character, or an accent waiting for its letter.
    pub types: String,
    /// The language of the layout that types it, in English; "" if it is
    /// for none Windows names.
    pub keyboard: String,
    /// A key that types nothing, is none of his and is free to have, to
    /// offer; `None` if there is none.
    pub instead: Option<String>,
}

/// The owner's keyboard layouts: Windows', or a test's.
pub(crate) trait Keyboards {
    /// What the first of them to type anything types with Ctrl, Alt and the
    /// virtual key `vk` (and Shift), and its language.
    fn typed(&self, vk: u16, shift: bool) -> Option<(String, String)>;

    /// Whether Windows would give `s` as a hotkey now: no app holds it, nor
    /// Windows itself.
    fn gives(&self, s: &Shortcut) -> bool;
}

/// What is held with the letter for a key that types nothing, in the order
/// offered.
const INSTEAD: [&str; 2] = ["Super+Alt", "Ctrl+Super+Alt"];

/// The virtual key a hotkey on `key` is registered with (global-hotkey's
/// `key_to_vk`), for the keys a layout gives characters to: the letters,
/// the digits, Space and the marks. The number pad's type theirs with no
/// key held.
pub(crate) fn vk_of(key: Code) -> Option<u16> {
    let name = key.to_string();
    if let Some([c]) = name.strip_prefix("Key").or_else(|| name.strip_prefix("Digit")).map(str::as_bytes) {
        return Some(u16::from(*c));
    }
    Some(
        match key {
            Code::Space => VK_SPACE,
            Code::Equal => VK_OEM_PLUS,
            Code::Comma => VK_OEM_COMMA,
            Code::Minus => VK_OEM_MINUS,
            Code::Period => VK_OEM_PERIOD,
            Code::Semicolon => VK_OEM_1,
            Code::Slash => VK_OEM_2,
            Code::Backquote => VK_OEM_3,
            Code::BracketLeft => VK_OEM_4,
            Code::Backslash => VK_OEM_5,
            Code::BracketRight => VK_OEM_6,
            Code::Quote => VK_OEM_7,
            _ => return None,
        }
        .0,
    )
}

/// What `s` would type: Ctrl and Alt with a key that has characters, and no
/// Win, with which nothing is typed.
fn would_type(s: &Shortcut, on: &impl Keyboards) -> Option<(String, String)> {
    if !s.mods.contains(Modifiers::CONTROL | Modifiers::ALT) || s.mods.intersects(Modifiers::SUPER | Modifiers::META) {
        return None;
    }
    on.typed(vk_of(s.key)?, s.mods.contains(Modifiers::SHIFT))
}

/// Of a key held as `accel`, what it would type, with the one to offer in
/// its place: the first on its letter that `free` lets it have.
pub(crate) fn typing(
    s: &Shortcut,
    accel: &str,
    on: &impl Keyboards,
    free: impl Fn(&str) -> bool,
) -> Option<Typed> {
    let (types, keyboard) = would_type(s, on)?;
    let key = accel.rsplit('+').next().unwrap_or_default().trim();
    let instead = INSTEAD.iter().map(|held| format!("{held}+{key}")).find(|k| free(k));
    Some(Typed { key: accel.to_owned(), types, keyboard, instead })
}

/// Each action's key as held now, with what it would type, or `None`. Any
/// thread.
pub fn now() -> BTreeMap<&'static str, Option<Typed>> {
    crate::hotkeys::typing_now(&Installed)
}

/// The owner's layouts as Windows has them.
struct Installed;

impl Keyboards for Installed {
    fn typed(&self, vk: u16, shift: bool) -> Option<(String, String)> {
        let held = altgr(shift);
        layouts().into_iter().find_map(|l| Some((types(l, vk, &held)?, language(l))))
    }

    /// Taken and let go at once, on this thread, as there is no asking.
    fn gives(&self, s: &Shortcut) -> bool {
        const ID: i32 = 1;
        let Some(vk) = vk_of(s.key) else { return false };
        unsafe { RegisterHotKey(None, ID, held_as(s.mods), u32::from(vk)).is_ok() && UnregisterHotKey(None, ID).is_ok() }
    }
}

/// `mods` as a hotkey is registered with.
fn held_as(mods: Modifiers) -> HOT_KEY_MODIFIERS {
    [
        (Modifiers::CONTROL, MOD_CONTROL),
        (Modifiers::ALT, MOD_ALT),
        (Modifiers::SHIFT, MOD_SHIFT),
        (Modifiers::SUPER, MOD_WIN),
        (Modifiers::META, MOD_WIN),
    ]
    .into_iter()
    .filter(|(m, _)| mods.contains(*m))
    .fold(MOD_NOREPEAT, |all, (_, held)| all | held)
}

/// The layouts Windows has for the owner to change between.
fn layouts() -> Vec<HKL> {
    let count = |n: i32| usize::try_from(n).unwrap_or(0);
    let mut all = vec![HKL::default(); count(unsafe { GetKeyboardLayoutList(None) })];
    let n = count(unsafe { GetKeyboardLayoutList(Some(&mut all)) });
    all.truncate(n);
    all
}

/// A keyboard with AltGr down as Windows has it, left Ctrl and right Alt,
/// and Shift or not.
fn altgr(shift: bool) -> [u8; 256] {
    let mut keys = [0; 256];
    let held = [VK_CONTROL, VK_LCONTROL, VK_MENU, VK_RMENU].into_iter().chain([VK_SHIFT, VK_LSHIFT].into_iter().filter(|_| shift));
    for k in held {
        keys[usize::from(k.0)] = 0x80;
    }
    keys
}

/// `ToUnicodeEx`'s flag to leave the keyboard as it is (Windows 10, 1607):
/// without it, asking would drop an accent the owner had just typed.
const LEAVE_IT: u32 = 1 << 2;

/// What `layout` types with `vk` while `keys` are down.
fn types(layout: HKL, vk: u16, keys: &[u8; 256]) -> Option<String> {
    let mut out = [0u16; 8];
    let vk = u32::from(vk);
    let n = unsafe {
        let scan = MapVirtualKeyExW(vk, MAPVK_VK_TO_VSC, Some(layout));
        ToUnicodeEx(vk, scan, keys, &mut out, LEAVE_IT, Some(layout))
    };
    said(n, &out)
}

/// `ToUnicodeEx`'s answer as text: `n` characters, or one waiting for its
/// letter when negative. A control character (what Ctrl alone gives) is
/// nothing typed.
fn said(n: i32, out: &[u16]) -> Option<String> {
    let n = if n < 0 { 1 } else { usize::try_from(n).ok()?.min(out.len()) };
    let text = String::from_utf16_lossy(&out[..n]);
    (!text.is_empty() && !text.chars().any(char::is_control)).then_some(text)
}

/// The language `layout` is for, in English ("Polish"), or "". Its high
/// half is the layout's own and its low half the language it was added to
/// (Polish keys, for typing English in); a variant of a language's layout
/// has a number of its own there (from 0xF000 up), and is taken for that of
/// the low half.
fn language(layout: HKL) -> String {
    let whole = layout.0 as usize;
    let (of_its_own, added_to) = ((whole >> 16 & 0xFFFF) as u32, (whole & 0xFFFF) as u32);
    let id = if of_its_own >> 12 == 0 { of_its_own } else { added_to };
    // Languages without a number of theirs: Windows would answer with the
    // owner's own.
    if id & 0x3FF == 0 {
        return String::new();
    }
    let (mut locale, mut name) = ([0u16; 85], [0u16; 128]);
    let n = unsafe {
        if LCIDToLocaleName(id, Some(&mut locale), 0) == 0 {
            return String::new();
        }
        GetLocaleInfoEx(PCWSTR(locale.as_ptr()), LOCALE_SENGLISHLANGUAGENAME, Some(&mut name))
    };
    // The count takes in the closing nul.
    String::from_utf16_lossy(&name[..usize::try_from(n - 1).unwrap_or(0)])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Windows' own Polish (Programmers), Czech and no-AltGr layouts, as far
    /// as his keys go (read from their files).
    pub(crate) struct Fake(pub &'static [(u8, bool, &'static str, &'static str)]);

    pub(crate) const POLISH: Fake = Fake(&[(b'A', false, "ą", "Polish"), (b'A', true, "Ą", "Polish")]);
    pub(crate) const CZECH: Fake = Fake(&[(b'F', false, "[", "Czech"), (b'V', false, "@", "Czech")]);

    impl Keyboards for Fake {
        fn typed(&self, vk: u16, shift: bool) -> Option<(String, String)> {
            let hit = self.0.iter().find(|(k, s, _, _)| u16::from(*k) == vk && *s == shift)?;
            Some((hit.2.to_owned(), hit.3.to_owned()))
        }

        /// Win+Alt+F is another's, as on the PC this was written on.
        fn gives(&self, s: &Shortcut) -> bool {
            *s != key("Super+Alt+F")
        }
    }

    fn key(accel: &str) -> Shortcut {
        crate::hotkeys::parse(accel).unwrap()
    }

    fn typed(accel: &str, on: &Fake) -> Option<Typed> {
        typing(&key(accel), accel, on, |_| true)
    }

    #[test]
    fn a_key_on_ctrl_and_alt_says_what_it_would_type_and_win_and_alt_types_nothing() {
        let a = Typed { key: "Ctrl+Alt+A".into(), types: "ą".into(), keyboard: "Polish".into(), instead: Some("Super+Alt+A".into()) };
        assert_eq!(typed("Ctrl+Alt+A", &POLISH), Some(a));
        let shifted = typed("Ctrl+Alt+Shift+A", &POLISH).unwrap();
        assert_eq!((shifted.types.as_str(), shifted.instead.as_deref()), ("Ą", Some("Super+Alt+A")), "Shift is no way out");
        for silent in ["Ctrl+Alt+F", "Super+Alt+A", "Ctrl+Super+A", "Ctrl+Super+Alt+A", "Shift+Super+A", "F13", "Ctrl+Alt+F13", "Alt+A", "Ctrl+Shift+A", "A"] {
            assert_eq!(typed(silent, &POLISH), None, "{silent}");
        }
        // Win as Meta is Win.
        let mut meta = key("Ctrl+Alt+A");
        meta.mods |= Modifiers::META;
        assert_eq!(would_type(&meta, &POLISH), None);
    }

    /// The one offered is what Fritz may have, or none is.
    #[test]
    fn the_key_offered_is_free() {
        let offered = |free: &dyn Fn(&str) -> bool| typing(&key("Ctrl+Alt+A"), "Ctrl + Alt + A ", &POLISH, free).unwrap().instead;
        assert_eq!(offered(&|_| true).as_deref(), Some("Super+Alt+A"));
        assert_eq!(offered(&|k| k != "Super+Alt+A").as_deref(), Some("Ctrl+Super+Alt+A"));
        assert_eq!(offered(&|_| false), None);
        for held in INSTEAD {
            let s = key(&format!("{held}+A"));
            assert_eq!((crate::hotkeys::chord_problem(&s), would_type(&s, &POLISH)), (None, None), "{held}");
        }
    }

    /// The virtual keys the hotkeys are registered with: global-hotkey's
    /// table, which is its own.
    #[test]
    fn the_keys_asked_of_are_the_ones_registered() {
        for (accel, vk) in [
            ("A", 0x41), ("Z", 0x5A), ("0", 0x30), ("9", 0x39), ("Space", 0x20), (";", 0xBA), ("=", 0xBB), (",", 0xBC),
            ("-", 0xBD), (".", 0xBE), ("/", 0xBF), ("`", 0xC0), ("[", 0xDB), ("\\", 0xDC), ("]", 0xDD), ("'", 0xDE),
        ] {
            assert_eq!(vk_of(key(&format!("Ctrl+Alt+{accel}")).key), Some(vk), "{accel}");
        }
        for none in ["F1", "F13", "Tab", "Enter", "Left", "Delete", "Numpad1"] {
            assert_eq!(vk_of(key(&format!("Ctrl+Alt+{none}")).key), None, "{none}");
        }
    }

    /// Asked of Windows itself: a key held is no key to offer, and asking
    /// leaves a free one free. (Where no key can be had at all there is
    /// nothing to ask.)
    #[test]
    fn a_key_held_elsewhere_isnt_given() {
        let s = key("Ctrl+Super+Alt+Shift+`");
        assert_eq!(held_as(s.mods), MOD_CONTROL | MOD_WIN | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT);
        assert_eq!(held_as(Modifiers::META | Modifiers::ALT), MOD_WIN | MOD_ALT | MOD_NOREPEAT);
        assert!(!Installed.gives(&key("Ctrl+Super+Alt+F13")), "no key it would offer");
        if unsafe { RegisterHotKey(None, 7, held_as(s.mods), u32::from(VK_OEM_3.0)) }.is_err() {
            return;
        }
        assert!(!Installed.gives(&s));
        unsafe { UnregisterHotKey(None, 7) }.unwrap();
        assert!(Installed.gives(&s) && Installed.gives(&s));
    }

    #[test]
    fn windows_answer_is_read_as_text() {
        let out = |s: &str| {
            let mut o = [0xFFFFu16; 8];
            s.encode_utf16().enumerate().for_each(|(i, u)| o[i] = u);
            o
        };
        assert_eq!(said(1, &out("ą")).as_deref(), Some("ą"));
        assert_eq!(said(-1, &out("´")).as_deref(), Some("´"), "an accent waiting");
        assert_eq!(said(2, &out("\u{1F600}")).as_deref(), Some("\u{1F600}"));
        assert_eq!(said(0, &out("ą")), None);
        assert_eq!(said(1, &out("\u{1}")), None, "Ctrl+A's own character");
        assert_eq!(said(99, &out("abcdefgh")).as_deref(), Some("abcdefgh"));
        let keys = |shift| altgr(shift).iter().enumerate().filter(|(_, k)| **k == 0x80).map(|(i, _)| i).collect::<Vec<_>>();
        assert_eq!(keys(false), [0x11, 0x12, 0xA2, 0xA5]);
        assert_eq!(keys(true), [0x10, 0x11, 0x12, 0xA0, 0xA2, 0xA5]);
        assert_eq!(LEAVE_IT, 4);
    }

    /// The calls themselves, on whatever layouts this PC has: each types
    /// something with a letter alone and has a language, and US English,
    /// which has no AltGr, types nothing with it.
    #[test]
    fn windows_is_asked_of_each_layout() {
        for l in layouts() {
            assert!(types(l, 0x41, &[0; 256]).is_some_and(|t| t.chars().all(char::is_alphabetic)), "{l:?}");
            assert!(!language(l).is_empty(), "{l:?}");
            if l.0 as usize & 0xFFFF_FFFF == 0x0409_0409 {
                assert_eq!(language(l), "English");
                assert_eq!(types(l, 0x41, &altgr(false)), None);
            }
        }
        // No layout is needed to name its language.
        for (id, name) in [
            (0x0415_0415usize, "Polish"),
            (0x0415_0409, "Polish"), // Polish keys, for typing English in
            (0xF001_0409, "English"), // US-International
            (0x0C00_0C00, ""),
            (0xF0C0_2000, ""),
        ] {
            assert_eq!(language(HKL(id as *mut _)), name, "{id:X}");
        }
    }

    /// Windows' own Polish, Czech, German and US-International, loaded for
    /// as long as the test runs. By hand only: they join this PC's keyboards
    /// meanwhile.
    #[test]
    #[ignore = "adds keyboard layouts to this PC while it runs"]
    fn real_layouts_with_altgr() {
        use windows::core::HSTRING;
        use windows::Win32::UI::Input::KeyboardAndMouse::{LoadKeyboardLayoutW, UnloadKeyboardLayout, KLF_NOTELLSHELL};
        let had = layouts();
        for (id, vk, shift, want, from) in [
            ("00000415", b'A', false, "ą", "Polish"),
            ("00000415", b'A', true, "Ą", "Polish"),
            ("00000405", b'V', false, "@", "Czech"),
            ("00000405", b'F', false, "[", "Czech"),
            ("00000407", b'Q', false, "@", "German"),
            ("00020409", b'A', false, "á", "English"),
        ] {
            let l = unsafe { LoadKeyboardLayoutW(&HSTRING::from(id), KLF_NOTELLSHELL) }.expect(id);
            let got = (types(l, u16::from(vk), &altgr(shift)), language(l));
            if !had.contains(&l) {
                let _ = unsafe { UnloadKeyboardLayout(l) };
            }
            assert_eq!(got, (Some(want.to_owned()), from.to_owned()), "{id}");
        }
        assert_eq!(layouts(), had, "left as they were");
    }
}
