//! What the brain Fritz runs is trusted with and Fritz keeps for it: his
//! Discord bot's token. It is in `secrets.bin` in his data folder, sealed by
//! Windows (DPAPI) for this Windows user on this PC, and handed to him in his
//! environment as he starts. So a copy of his folder, a backup or a synced
//! one, doesn't hold it. Another program this user runs could still have
//! Windows open it.

use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const FILE: &str = "secrets.bin";
/// Sealed with it, as the brain seals its own (secret_box.py): what another
/// program seals for this user doesn't open as one of these.
const MARK: &[u8] = b"fritz-desk-secrets";
/// Far more than it ever is.
const MAX_BYTES: u64 = 64 * 1024;

/// What is in the file, unsealed. Never in a log: it has no `Debug`.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Kept {
    discord_token: String,
}

/// The token of his Discord bot. No `Debug`, as it may be the token.
#[derive(PartialEq, Eq)]
pub enum Discord {
    No,
    Token(String),
    /// There is one, but Windows won't open it: it was sealed for another
    /// user or on another PC, or the file is broken. It has to be pasted
    /// again.
    Unreadable,
}

pub fn discord(home: &Path) -> Discord {
    let path = home.join(FILE);
    match std::fs::metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Discord::No,
        Ok(m) if m.is_file() && m.len() <= MAX_BYTES => {}
        _ => return Discord::Unreadable,
    }
    std::fs::read(&path)
        .ok()
        .and_then(|sealed| dpapi(&sealed, MARK, false))
        .and_then(|plain| serde_json::from_slice::<Kept>(&plain).ok())
        .map_or(Discord::Unreadable, |kept| Discord::Token(kept.discord_token))
}

/// Keep `token`, in place of any kept before.
pub fn keep_discord(home: &Path, token: &str) -> Result<(), String> {
    let plain = serde_json::to_vec(&Kept { discord_token: token.to_owned() }).map_err(|e| e.to_string())?;
    let sealed = dpapi(&plain, MARK, true).ok_or("Windows wouldn't seal the token, so it isn't kept.")?;
    crate::settings::write_atomic(&home.join(FILE), &sealed).map_err(|e| format!("The token couldn't be kept: {e}"))
}

pub fn forget_discord(home: &Path) -> Result<(), String> {
    match std::fs::remove_file(home.join(FILE)) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(format!("The token couldn't be deleted: {e}")),
        _ => Ok(()),
    }
}

/// `bytes` sealed for this Windows user, with `mark`, or unsealed, with no
/// window of Windows' own. None when it refuses.
pub(crate) fn dpapi(bytes: &[u8], mark: &[u8], seal: bool) -> Option<Vec<u8>> {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{LocalFree, HLOCAL};
    use windows::Win32::Security::Cryptography::{
        CryptProtectData, CryptUnprotectData, CRYPTPROTECT_UI_FORBIDDEN, CRYPT_INTEGER_BLOB,
    };
    let blob = |b: &[u8]| Some(CRYPT_INTEGER_BLOB { cbData: u32::try_from(b.len()).ok()?, pbData: b.as_ptr().cast_mut() });
    let (given, mark) = (blob(bytes)?, blob(mark)?);
    let mut out = CRYPT_INTEGER_BLOB::default();
    // SAFETY: both blobs are live slices Windows only reads, and `out` is
    // filled in with memory of its own, which is ours to free.
    let done = unsafe {
        if seal {
            CryptProtectData(&given, PCWSTR::null(), Some(&mark), None, None, CRYPTPROTECT_UI_FORBIDDEN, &mut out)
        } else {
            CryptUnprotectData(&given, None, Some(&mark), None, None, CRYPTPROTECT_UI_FORBIDDEN, &mut out)
        }
    };
    if done.is_err() || out.pbData.is_null() {
        return None;
    }
    // SAFETY: Windows wrote `cbData` bytes there; they are copied before the
    // memory is given back, once.
    unsafe {
        let copied = std::slice::from_raw_parts(out.pbData, out.cbData as usize).to_vec();
        LocalFree(Some(HLOCAL(out.pbData.cast())));
        Some(copied)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "a-token.that-is.nobodys";

    #[test]
    fn a_token_is_kept_sealed_and_read_back() {
        let home = crate::scratch::run().join("secrets");
        let _ = std::fs::remove_dir_all(&home);
        let file = home.join(FILE);
        assert!(discord(&home) == Discord::No);
        forget_discord(&home).unwrap();
        keep_discord(&home, TOKEN).unwrap();
        assert!(discord(&home) == Discord::Token(TOKEN.into()));
        let sealed = std::fs::read(&file).unwrap();
        for plain in [TOKEN.as_bytes(), b"discordToken"] {
            assert!(!sealed.windows(plain.len()).any(|w| w == plain), "it can be read in the file");
        }
        keep_discord(&home, "another").unwrap();
        assert!(discord(&home) == Discord::Token("another".into()), "in place of the first");
        // What this user's Windows didn't seal as one of these is said to
        // be unreadable, never taken for none or for a token.
        for broken in [&sealed[..sealed.len() - 1], b"", b"{\"discordToken\":\"x\"}", &vec![0; MAX_BYTES as usize + 1]] {
            std::fs::write(&file, broken).unwrap();
            assert!(discord(&home) == Discord::Unreadable);
        }
        std::fs::write(&file, dpapi(b"{}", MARK, true).unwrap()).unwrap();
        assert!(discord(&home) == Discord::Unreadable, "sealed, but not one");
        keep_discord(&home, TOKEN).unwrap();
        assert!(discord(&home) == Discord::Token(TOKEN.into()), "pasted again");
        forget_discord(&home).unwrap();
        assert!(discord(&home) == Discord::No && !file.exists());
        std::fs::create_dir(&file).unwrap();
        assert!(discord(&home) == Discord::Unreadable);
        assert!(forget_discord(&home).is_err());
        std::fs::remove_dir_all(&home).unwrap();
    }
}
