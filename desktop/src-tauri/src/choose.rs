//! Windows' own window to choose something in, over one of Fritz's: a folder
//! to bring him over from (bring.rs), or a model of the owner's for him to
//! wear (plan 22, R11).

use std::ffi::OsString;
use std::path::PathBuf;

use windows::core::{w, HSTRING};
use windows::Win32::Foundation::{ERROR_CANCELLED, HWND};
use windows::Win32::System::Com::{CoCreateInstance, CoTaskMemFree, CLSCTX_INPROC_SERVER};
use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
use windows::Win32::UI::Shell::{
    FileOpenDialog, IFileOpenDialog, FILEOPENDIALOGOPTIONS, FOS_DONTADDTORECENT, FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM,
    FOS_PATHMUSTEXIST, FOS_PICKFOLDERS, SIGDN_FILESYSPATH,
};

/// Have the owner choose a folder, in Windows' own window called `title`,
/// over the window `over`; None when they don't. Waits for them.
pub fn folder(over: isize, title: &'static str) -> Result<Option<PathBuf>, String> {
    ask(over, title, folder_dialog)
}

/// Have them choose a VRM file, the same way.
pub fn model(over: isize) -> Result<Option<PathBuf>, String> {
    ask(over, "A model for him to wear", model_dialog)
}

/// What a window is made by, on the thread that shows it.
type Make = fn() -> windows::core::Result<IFileOpenDialog>;

fn ask(over: isize, title: &'static str, make: Make) -> Result<Option<PathBuf>, String> {
    crate::autostart::with_com(move || {
        let said = |e: windows::core::Error| format!("The window to choose it in didn't open: {}", e.message());
        let dialog = make().map_err(said)?;
        // SAFETY: the dialog is this thread's own, with COM started on it, and
        // the window it is over is Fritz's, or none by the time it opens,
        // which Windows answers with an error.
        unsafe {
            dialog.SetTitle(&HSTRING::from(title)).map_err(said)?;
            match dialog.Show(Some(HWND(over as *mut _))) {
                Err(e) if e.code() == ERROR_CANCELLED.to_hresult() => return Ok(None),
                shown => shown.map_err(said)?,
            }
            chosen(&dialog).map(Some).map_err(said)
        }
    })
}

/// One folder that is on a disk.
fn folder_dialog() -> windows::core::Result<IFileOpenDialog> {
    dialog(FOS_PICKFOLDERS)
}

/// One `.vrm` file that is on a disk.
fn model_dialog() -> windows::core::Result<IFileOpenDialog> {
    let dialog = dialog(FOS_FILEMUSTEXIST)?;
    let only = [COMDLG_FILTERSPEC { pszName: w!("VRM models (*.vrm)"), pszSpec: w!("*.vrm") }];
    // SAFETY: a call on the object made above; Windows copies what it is
    // given.
    unsafe { dialog.SetFileTypes(&only)? };
    Ok(dialog)
}

fn dialog(and: FILEOPENDIALOGOPTIONS) -> windows::core::Result<IFileOpenDialog> {
    // SAFETY: plain COM calls on an object made here, with COM started by
    // whoever asks.
    unsafe {
        let dialog: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
        let options = dialog.GetOptions()?;
        dialog.SetOptions(options | and | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST | FOS_DONTADDTORECENT)?;
        Ok(dialog)
    }
}

/// What was chosen in `dialog`.
fn chosen(dialog: &IFileOpenDialog) -> windows::core::Result<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    // SAFETY: the name is Windows' own zero-ended string, copied before it is
    // given back, once.
    unsafe {
        let name = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
        let path = OsString::from_wide(name.as_wide());
        CoTaskMemFree(Some(name.0.cast_const().cast()));
        Ok(path.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made as each would be shown, and not shown.
    #[test]
    fn a_folder_or_a_file_that_is_on_a_disk_is_all_that_can_be_chosen() {
        let options = |make: Make| {
            crate::autostart::with_com(move || {
                let dialog = make().map_err(|e| e.message())?;
                // SAFETY: asks the object made above what it was told.
                unsafe { dialog.GetOptions() }.map_err(|e| e.message())
            })
            .unwrap()
        };
        let folder = options(folder_dialog);
        assert!(folder.contains(FOS_PICKFOLDERS) && folder.contains(FOS_FORCEFILESYSTEM));
        let file = options(model_dialog);
        assert!(!file.contains(FOS_PICKFOLDERS) && file.contains(FOS_FORCEFILESYSTEM) && file.contains(FOS_FILEMUSTEXIST));
    }
}
