//! The certificate of the cinema's door (plan 29, C21): where Caddy keeps it,
//! and how long it is good for.
//!
//! Whether the door has to ask for one is settled here and not by Caddy: the
//! one that serves an evening can't call out at all (cinema_door.rs), so
//! another has to have fetched it before.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use windows::Win32::Foundation::FILETIME;
use windows::Win32::Security::Cryptography::{
    CertCreateCertificateContext, CertFreeCertificateContext, CryptStringToBinaryA, CRYPT_STRING_BASE64, PKCS_7_ASN_ENCODING, X509_ASN_ENCODING,
};

/// An evening is over before one that is good for so long is.
const EVENING: u64 = 8 * 60 * 60 * SECOND;
const SECOND: u64 = 10_000_000;
/// The first of Windows' days, 1601, before that of the others, in seconds.
const EARLIER: u64 = 11_644_473_600;

/// One Caddy has fetched, and the key to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Certificate {
    pub(crate) is: PathBuf,
    pub(crate) key: PathBuf,
}

/// What there is for a name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Held {
    /// None, or none that would last an evening.
    Nothing,
    /// One that serves, and is to be renewed: less than three tenths of its
    /// time is left. Caddy goes by a third, so that it agrees.
    Due(Certificate),
    Good(Certificate),
}

/// From when until when the first certificate in `text` is good, in Windows'
/// own count: tenths of a microsecond.
fn dates(text: &str) -> Option<(u64, u64)> {
    let (_, rest) = text.split_once("-----BEGIN CERTIFICATE-----")?;
    let (its, _) = rest.split_once("-----END CERTIFICATE-----")?;
    // What it comes to is always shorter than how it is written.
    let mut bytes = vec![0; its.len()];
    let mut len = u32::try_from(bytes.len()).ok()?;
    // SAFETY: `bytes` has room for what is said, and the context is given back
    // once, after its dates were copied.
    unsafe {
        CryptStringToBinaryA(its.as_bytes(), CRYPT_STRING_BASE64, Some(bytes.as_mut_ptr()), &mut len, None, None).ok()?;
        let read = CertCreateCertificateContext(X509_ASN_ENCODING | PKCS_7_ASN_ENCODING, bytes.get(..len as usize)?);
        let info = read.as_ref()?.pCertInfo.as_ref().map(|info| (count(info.NotBefore), count(info.NotAfter)));
        let _ = CertFreeCertificateContext(Some(read));
        info
    }
}

fn count(t: FILETIME) -> u64 {
    (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| (d.as_secs() + EARLIER) * SECOND)
}

/// How long `text` is good for from `now` on, and how long it was in all; none
/// for one that isn't good any more, or not for an evening.
fn left(text: &str, now: u64) -> Option<(u64, u64)> {
    let (from, to) = dates(text)?;
    let left = to.checked_sub(now).filter(|left| *left >= EVENING && from <= now)?;
    Some((left, to - from))
}

fn held_at(kept: &Path, name: &str, now: u64) -> Held {
    let offices = fs::read_dir(kept.join("certificates")).into_iter().flatten().flatten();
    let all = offices.filter_map(|office| {
        let of = |end: &str| office.path().join(name).join(format!("{name}.{end}"));
        let (is, key) = (of("crt"), of("key"));
        let left = left(&fs::read_to_string(&is).ok()?, now)?;
        key.is_file().then_some((left, Certificate { is, key }))
    });
    match all.max_by_key(|((left, _), _)| *left) {
        Some(((left, whole), it)) if left / 3 >= whole / 10 => Held::Good(it),
        Some((_, it)) => Held::Due(it),
        None => Held::Nothing,
    }
}

/// What is kept in `kept`, Caddy's own folder, for `name`.
pub(crate) fn held(kept: &Path, name: &str) -> Held {
    held_at(kept, name, now())
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAME: &str = "door.example.test";
    /// Made for this test: good from 2026-01-01 for ninety days. A second is
    /// after it, as whoever signed it has one.
    const PEM: &str = include_str!("../tests/certificates/ninety-days.crt");
    const FROM: u64 = (1_767_225_600 + EARLIER) * SECOND;
    const DAY: u64 = 24 * 60 * 60 * SECOND;

    #[test]
    fn its_dates_are_the_first_ones() {
        assert_eq!(PEM.matches("BEGIN").count(), 2);
        assert_eq!(dates(PEM), Some((FROM, FROM + 90 * DAY)));
        for none in ["", "nothing of the kind", "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----", &PEM[..200]] {
            assert_eq!(dates(none), None, "{none}");
        }
        assert!(now() > FROM);
    }

    #[test]
    fn it_is_renewed_in_time_and_served_until_then() {
        let kept = crate::scratch::run().join("door-certificate");
        let _ = fs::remove_dir_all(&kept);
        let at = |day: u64| held_at(&kept, NAME, FROM + day * DAY);
        assert_eq!(at(1), Held::Nothing);
        let of = kept.join("certificates").join("an-office").join(NAME);
        fs::create_dir_all(&of).unwrap();
        fs::write(of.join(format!("{NAME}.crt")), PEM).unwrap();
        assert_eq!(at(1), Held::Nothing, "one without its key");
        fs::write(of.join(format!("{NAME}.key")), "x").unwrap();
        let it = Certificate { is: of.join(format!("{NAME}.crt")), key: of.join(format!("{NAME}.key")) };
        assert_eq!((at(0), at(62)), (Held::Good(it.clone()), Held::Good(it.clone())));
        assert_eq!((at(64), at(89)), (Held::Due(it.clone()), Held::Due(it.clone())));
        assert_eq!(held_at(&kept, NAME, FROM + 90 * DAY - EVENING / 2), Held::Nothing, "it would end in the middle of a film");
        assert_eq!((at(90), at(200)), (Held::Nothing, Held::Nothing));
        assert_eq!(held_at(&kept, NAME, FROM - DAY), Held::Nothing);
        assert_eq!(held_at(&kept, "another.example.test", FROM), Held::Nothing);
        // The one that lasts longest, of whichever office: a broken one is
        // none.
        let other = kept.join("certificates").join("a-second");
        fs::create_dir_all(other.join(NAME)).unwrap();
        for end in ["crt", "key"] {
            fs::write(other.join(NAME).join(format!("{NAME}.{end}")), "broken").unwrap();
        }
        assert_eq!(at(1), Held::Good(it));
        let third = kept.join("certificates").join("zz-another").join(NAME);
        fs::create_dir_all(&third).unwrap();
        fs::write(third.join(format!("{NAME}.crt")), include_str!("../tests/certificates/good.crt")).unwrap();
        fs::write(third.join(format!("{NAME}.key")), "x").unwrap();
        for day in [1, 64, 89] {
            assert!(matches!(at(day), Held::Good(it) if it.is.starts_with(&third)), "{day}");
        }
    }
}
