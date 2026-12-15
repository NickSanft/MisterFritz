//! A secret on the clipboard, for the owner to paste once. Windows keeps a
//! history of what is copied (Win+V) and can send it to their other PCs:
//! this is marked to be left out of both, and programs that keep a history
//! of their own are asked to leave it be.

use windows::core::{w, Error, PCWSTR};
use windows::Win32::Foundation::{GlobalFree, HANDLE, HWND};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, OpenClipboard, RegisterClipboardFormatW, SetClipboardData,
};
use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};

/// CF_UNICODETEXT.
const TEXT: u32 = 13;
/// Windows' names for what a copy says of itself, each 0 here: no.
const APART: [PCWSTR; 3] = [
    w!("ExcludeClipboardContentFromMonitorProcessing"),
    w!("CanIncludeInClipboardHistory"),
    w!("CanUploadToCloudClipboard"),
];

/// Put `bytes` on the open clipboard as `format`.
fn put(format: u32, bytes: &[u8]) -> Result<(), Error> {
    // SAFETY: the memory is this call's, as long as `bytes`, and written
    // while it is held in place. Taken by the clipboard, it is Windows' to
    // free; refused, it is freed here.
    unsafe {
        let memory = GlobalAlloc(GMEM_MOVEABLE, bytes.len())?;
        let free = |e| {
            let _ = GlobalFree(Some(memory));
            e
        };
        let to = GlobalLock(memory);
        if to.is_null() {
            return Err(free(Error::from_win32()));
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.cast(), bytes.len());
        // Let go of for the last time, it answers as if it had failed.
        let _ = GlobalUnlock(memory);
        SetClipboardData(format, Some(HANDLE(memory.0))).map(|_| ()).map_err(free)
    }
}

/// Copy `secret`, as the window `owner`. Waits a little for a program that
/// has the clipboard open.
pub fn copy_secret(owner: isize, secret: &str) -> Result<(), String> {
    let refused = |e: Error| format!("The password couldn't be copied: {}", e.message());
    // SAFETY: a plain call; what it opens is closed below.
    let open = || unsafe { OpenClipboard(Some(HWND(owner as *mut _))) };
    let mut opened = open();
    for _ in 0..20 {
        if opened.is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
        opened = open();
    }
    opened.map_err(refused)?;
    let text: Vec<u8> = secret.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect();
    let put_all = || {
        // SAFETY: the clipboard is open, and this thread's.
        unsafe { EmptyClipboard() }?;
        for name in APART {
            // SAFETY: a name that lives as long as the program.
            let format = unsafe { RegisterClipboardFormatW(name) };
            if format == 0 {
                return Err(Error::from_win32());
            }
            put(format, &0u32.to_le_bytes())?;
        }
        // Last: never there without those.
        put(TEXT, &text)
    };
    let done = put_all();
    // SAFETY: it was opened above.
    let _ = unsafe { CloseClipboard() };
    done.map_err(refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn CreateWindowStationW(name: *const u16, flags: u32, access: u32, security: *const core::ffi::c_void) -> isize;
        fn SetProcessWindowStation(station: isize) -> i32;
        fn GetClipboardData(format: u32) -> isize;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalSize(memory: isize) -> usize;
    }

    /// In a window station of this process's own, whose clipboard is
    /// nobody's: the owner's is never touched. By itself, as the whole
    /// process moves there: `-- --ignored a_secret_is_copied`.
    #[test]
    #[ignore = "moves the whole test process to a window station of its own"]
    fn a_secret_is_copied_and_kept_out_of_the_history() {
        const ALL: u32 = 0x37F;
        unsafe {
            let station = CreateWindowStationW(std::ptr::null(), 0, ALL, std::ptr::null());
            assert_ne!(station, 0, "{:?}", Error::from_win32());
            assert_ne!(SetProcessWindowStation(station), 0, "{:?}", Error::from_win32());
        }
        copy_secret(0, "a pässword").unwrap();
        copy_secret(0, "another").unwrap();
        let held = |format: u32| unsafe {
            let memory = GetClipboardData(format);
            assert_ne!(memory, 0, "{format}: {:?}", Error::from_win32());
            let at = GlobalLock(windows::Win32::Foundation::HGLOBAL(memory as *mut _)).cast::<u8>();
            std::slice::from_raw_parts(at, GlobalSize(memory)).to_vec()
        };
        unsafe { OpenClipboard(None) }.unwrap();
        let text = held(TEXT);
        let wide: Vec<u16> = text.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).take_while(|c| *c != 0).collect();
        assert_eq!(String::from_utf16(&wide).unwrap(), "another");
        for name in APART {
            assert_eq!(held(unsafe { RegisterClipboardFormatW(name) })[..4], [0, 0, 0, 0]);
        }
        let _ = unsafe { CloseClipboard() };
    }
}
