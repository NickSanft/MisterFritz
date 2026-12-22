//! How the owner writes the time, from Windows' Region settings (Settings ›
//! Time & language › Language & region › Regional format, and its short
//! time: a 12- or 24-hour clock, the hour in one digit or two), for the
//! study scene's clock (`wallpaper_clock`), and a time written so
//! (`time_of`), for the tray's tooltip.
//! WebView2 knows only its own language, which follows Windows' display
//! language, not the Regional format, and never the clock's hours.

use serde::Serialize;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{FILETIME, SYSTEMTIME};
use windows::Win32::Globalization::{
    GetLocaleInfoEx, GetTimeFormatEx, GetUserDefaultLocaleName, LOCALE_SSHORTTIME, TIME_FORMAT_FLAGS,
};
use windows::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToTzSpecificLocalTime};

/// The Regional format's locale as a BCP 47 tag (as "en-GB"), whether its
/// short time is on a 12-hour clock, and its hour's digits (2 for "HH:mm",
/// 1 for "H:mm"); each none when Windows doesn't say.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClockFormat {
    pub locale: Option<String>,
    pub hour12: Option<bool>,
    pub hour_digits: Option<u8>,
}

/// The owner's clock format now.
pub fn clock_format() -> ClockFormat {
    let hours = short_time().as_deref().and_then(hours_of);
    ClockFormat {
        locale: user_locale().as_deref().and_then(tag_of),
        hour12: hours.map(|h| h.twelve),
        hour_digits: hours.map(|h| h.digits),
    }
}

/// A time pattern's hours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hours {
    /// On a 12-hour clock (h), not a 24-hour one (H).
    pub twelve: bool,
    /// 2 for a doubled letter ("hh", "HH"), else 1.
    pub digits: u8,
}

/// The hours of a Windows time pattern ("h:mm tt", "HH:mm"), from its
/// first hour letter outside quoted text; none without one. Pure.
pub fn hours_of(pattern: &str) -> Option<Hours> {
    let mut quoted = false;
    let mut chars = pattern.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' => quoted = !quoted,
            'h' | 'H' if !quoted => {
                let digits = if chars.peek() == Some(&c) { 2 } else { 1 };
                return Some(Hours { twelve: c == 'h', digits });
            }
            _ => {}
        }
    }
    None
}

/// A Windows locale name as a BCP 47 tag: an alternate sort order's
/// suffix ("es-ES_tradnl", "de-DE_phoneb") cut off, since a browser takes
/// no "_"; none when nothing is left. Pure.
pub fn tag_of(name: &str) -> Option<String> {
    let tag = name.split('_').next().unwrap_or_default();
    (!tag.is_empty()).then(|| tag.to_owned())
}

/// A wide-string answer `n` characters long, its NUL counted, as text;
/// none when it is empty, failed (0) or longer than `buf`. Pure.
fn text_of(buf: &[u16], n: i32) -> Option<String> {
    let len = usize::try_from(n).ok()?.checked_sub(1)?;
    (len > 0 && len < buf.len()).then(|| String::from_utf16_lossy(&buf[..len]))
}

fn user_locale() -> Option<String> {
    // LOCALE_NAME_MAX_LENGTH.
    let mut buf = [0u16; 85];
    // SAFETY: a buffer the call writes at most its length of.
    let n = unsafe { GetUserDefaultLocaleName(&mut buf) };
    text_of(&buf, n)
}

fn short_time() -> Option<String> {
    // The longest a pattern may be, its NUL counted.
    let mut buf = [0u16; 80];
    // SAFETY: the user's own locale (no name) and a buffer the call writes
    // at most its length of.
    let n = unsafe { GetLocaleInfoEx(PCWSTR::null(), LOCALE_SSHORTTIME, Some(&mut buf)) };
    text_of(&buf, n)
}

/// 1970 in Windows' file time: hundreds of nanoseconds since 1601.
const UNIX_IN_FILETIME: u64 = 116_444_736_000_000_000;

/// The time of day at `ms` (Unix time, in milliseconds), here, as the owner
/// writes a short time; none when Windows won't say.
pub fn time_of(ms: u64) -> Option<String> {
    let ticks = ms.checked_mul(10_000)?.checked_add(UNIX_IN_FILETIME)?;
    let at = FILETIME { dwLowDateTime: ticks as u32, dwHighDateTime: (ticks >> 32) as u32 };
    let (mut utc, mut local) = (SYSTEMTIME::default(), SYSTEMTIME::default());
    let pattern: Vec<u16> = short_time()?.encode_utf16().chain([0]).collect();
    let mut buf = [0u16; 80];
    // SAFETY: each is given values of ours to read and to write; the pattern
    // ends in a NUL, and the buffer is written at most its length of.
    let n = unsafe {
        FileTimeToSystemTime(&raw const at, &raw mut utc).ok()?;
        SystemTimeToTzSpecificLocalTime(None, &raw const utc, &raw mut local).ok()?;
        GetTimeFormatEx(PCWSTR::null(), TIME_FORMAT_FLAGS(0), Some(&raw const local), PCWSTR(pattern.as_ptr()), Some(&mut buf))
    };
    text_of(&buf, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hours_say_which_clock_and_how_many_digits() {
        let h = |twelve, digits| Some(Hours { twelve, digits });
        assert_eq!(hours_of("h:mm tt"), h(true, 1));
        assert_eq!(hours_of("hh:mm tt"), h(true, 2));
        assert_eq!(hours_of("tt h:mm"), h(true, 1));
        assert_eq!(hours_of("HH:mm"), h(false, 2));
        assert_eq!(hours_of("H.mm"), h(false, 1));
        assert_eq!(hours_of("'h' HH:mm"), h(false, 2), "quoted text is no hour");
        assert_eq!(hours_of("'at' h:mm"), h(true, 1));
        assert_eq!(hours_of("Hh:mm"), h(false, 1), "another letter is no second digit");
        assert_eq!(hours_of("mm:ss"), None);
        assert_eq!(hours_of(""), None);
    }

    /// 22:13:20 UTC: 13 minutes past the hour here, or 43 or 58 where the
    /// clock is a half or three quarters of an hour out; an hour on, the
    /// same minutes and another hour.
    #[test]
    fn a_time_is_written_as_the_owner_writes_one() {
        let t = time_of(1_700_000_000_000).expect("Windows says");
        assert!(["13", "43", "58"].iter().any(|m| t.contains(m)), "{t}");
        assert!(!t.contains(":20"), "no seconds: {t}");
        assert_ne!(time_of(1_700_003_600_000).unwrap(), t);
        assert_eq!(time_of(1_700_086_400_000).unwrap(), t, "a day on, the same time");
        assert_eq!(time_of(u64::MAX), None);
        assert_eq!(UNIX_IN_FILETIME, 134_774 * 86_400 * 10_000_000, "the days from 1601 to 1970");
        // Here, not in Greenwich: which a PC there, as CI's is, can't tell.
        let all = include_str!("region.rs").replace("\r\n", "\n");
        let src = &all[..all.find("#[cfg(test)]").unwrap()];
        assert!(src.contains("SystemTimeToTzSpecificLocalTime(None, &raw const utc, &raw mut local).ok()?;"));
        assert!(src.contains("TIME_FORMAT_FLAGS(0), Some(&raw const local), PCWSTR"));
    }

    #[test]
    fn a_locale_name_is_a_tag() {
        assert_eq!(tag_of("en-GB").as_deref(), Some("en-GB"));
        assert_eq!(tag_of("es-ES_tradnl").as_deref(), Some("es-ES"));
        assert_eq!(tag_of("de-DE_phoneb").as_deref(), Some("de-DE"));
        assert_eq!(tag_of("_tradnl"), None);
        assert_eq!(tag_of(""), None);
    }

    #[test]
    fn an_answer_is_its_text_less_its_nul() {
        let buf: Vec<u16> = "en-GB\0".encode_utf16().collect();
        assert_eq!(text_of(&buf, 6), Some("en-GB".to_owned()));
        assert_eq!(text_of(&buf, 2), Some("e".to_owned()));
        assert_eq!(text_of(&buf, 1), None, "empty");
        assert_eq!(text_of(&buf, 0), None, "failed");
        assert_eq!(text_of(&buf, -1), None);
        assert_eq!(text_of(&buf, 7), None, "longer than its buffer");
    }

    #[test]
    fn windows_says_the_owners_format() {
        let f = clock_format();
        let locale = f.locale.expect("a Regional format");
        assert!(locale.len() >= 2 && locale.is_ascii() && !locale.contains(['\0', '_']), "{locale}");
        assert!(f.hour12.is_some(), "a short time with its hours");
        assert!(matches!(f.hour_digits, Some(1 | 2)), "{:?}", f.hour_digits);
        let wire = serde_json::to_value(ClockFormat { locale: Some("en-GB".into()), hour12: Some(false), hour_digits: Some(2) }).unwrap();
        assert_eq!(wire, serde_json::json!({"locale": "en-GB", "hour12": false, "hourDigits": 2}));
        let none = serde_json::to_value(ClockFormat { locale: None, hour12: None, hour_digits: None }).unwrap();
        assert_eq!(none, serde_json::json!({"locale": null, "hour12": null, "hourDigits": null}));
    }
}
