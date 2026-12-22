//! Where the tests keep their files: one folder for the run,
//! `%TEMP%\fritz-desk-tests-<pid>`, and nothing else in `%TEMP%`.
//!
//! Some tests' brains look as if they could hear and had Google's parts,
//! with files the size of the real ones (about 680 MB a brain), so a run
//! leaves a couple of GB. Left in folders of their own, they once took
//! 400 GB. Each run now takes away the folders of runs that have ended
//! before it makes its own; the last run's stays until the next.
//! Only a test build has it.
#![cfg(test)]

use std::fs::{self, File};
use std::io::ErrorKind;
use std::os::windows::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// The start of every run's folder's name; the rest is its process's id.
const RUNS: &str = "fritz-desk-tests-";
/// The file a run holds open while it runs, letting no one else in.
const RUNNING: &str = "running";
/// How old a run's folder with no `running` file is before it is taken
/// to be an ended one's. A run makes the file just after the folder.
const UNHELD: Duration = Duration::from_secs(10 * 60);

/// This run's folder, made the first time it is asked for.
pub(crate) fn run() -> &'static Path {
    static RUN: OnceLock<(PathBuf, File)> = OnceLock::new();
    &RUN.get_or_init(|| make(&std::env::temp_dir(), std::process::id())).0
}

/// Makes the folder in `temp` of the run with process id `id`, and holds
/// it, once the folders of runs that have ended are gone.
fn make(temp: &Path, id: u32) -> (PathBuf, File) {
    tidy(temp);
    let run = temp.join(format!("{RUNS}{id}"));
    fs::create_dir_all(&run).unwrap();
    let held = hold(&run.join(RUNNING)).unwrap();
    (run, held)
}

/// Opens `path` for as long as the file is kept, with no one else let in:
/// not even to remove it.
fn hold(path: &Path) -> std::io::Result<File> {
    fs::OpenOptions::new().write(true).create(true).truncate(true).share_mode(0).open(path)
}

/// Takes away the folders in `temp` of runs that have ended: one whose
/// `running` file can be removed, so no run holds it, or that has none and
/// is older than [`UNHELD`]. Anything else there is left alone.
fn tidy(temp: &Path) {
    let Ok(all) = fs::read_dir(temp) else { return };
    for entry in all.flatten() {
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|name| name.strip_prefix(RUNS)) else { continue };
        if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let folder = entry.path();
        let ended = match fs::remove_file(folder.join(RUNNING)) {
            Ok(()) => true,
            Err(e) if e.kind() == ErrorKind::NotFound => unheld(&folder),
            Err(_) => false,
        };
        if ended {
            let _ = fs::remove_dir_all(&folder);
        }
    }
}

fn unheld(folder: &Path) -> bool {
    let changed = fs::metadata(folder).and_then(|m| m.modified());
    changed.is_ok_and(|at| at.elapsed().is_ok_and(|age| age > UNHELD))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::SystemTime;

    #[test]
    fn this_run_has_one_folder_and_holds_it() {
        let run = run();
        assert!(run.is_dir());
        assert_eq!(run.file_name().unwrap().to_str().unwrap(), format!("{RUNS}{}", std::process::id()));
        assert_eq!(run.parent().unwrap(), std::env::temp_dir());
        assert!(std::ptr::eq(run, super::run()), "made once");
        assert!(fs::remove_file(run.join(RUNNING)).is_err(), "no one may remove it while the run is on");
    }

    #[test]
    fn only_the_folders_of_runs_that_have_ended_are_taken_away() {
        let temp = run().join("temp");
        let _ = fs::remove_dir_all(&temp);
        fs::create_dir_all(&temp).unwrap();
        let folder = |name: &str| {
            let at = temp.join(name);
            fs::create_dir_all(&at).unwrap();
            fs::write(at.join("model.bin"), b"his ears").unwrap();
            at
        };
        let ended = folder(&format!("{RUNS}11"));
        fs::write(ended.join(RUNNING), b"").unwrap();
        let on = folder(&format!("{RUNS}12"));
        let _held = hold(&on.join(RUNNING)).unwrap();
        let just_made = folder(&format!("{RUNS}13"));
        // As old as one that crashed before it held its file.
        let old = |at: &Path| {
            // FILE_WRITE_ATTRIBUTES, and FILE_FLAG_BACKUP_SEMANTICS to open a folder.
            let opened = fs::OpenOptions::new().access_mode(0x100).custom_flags(0x0200_0000).open(at).unwrap();
            opened.set_modified(SystemTime::now() - UNHELD * 2).unwrap();
        };
        let crashed = folder(&format!("{RUNS}14"));
        old(&crashed);
        let others = ["fritz-tests-12ab", "fritz-desk-tests-", "fritz-desk-tests-1x", "fritz-gw2-15"].map(folder);
        let a_file = temp.join(format!("{RUNS}16"));
        fs::write(&a_file, b"").unwrap();
        others.iter().chain([&a_file]).for_each(|at| old(at));

        let (made, _held) = make(&temp, 17);

        assert!(!ended.exists() && !crashed.exists(), "ended ones go, whatever is in them");
        assert!(on.join("model.bin").exists(), "a run that's on keeps all of its");
        assert!(just_made.join("model.bin").exists(), "as does one about to hold its own");
        assert!(others.iter().all(|at| at.join("model.bin").exists()), "names not a run's are left alone");
        assert!(a_file.is_file(), "a file is no run's folder: removing one fails");
        assert_eq!(made, temp.join(format!("{RUNS}17")));
        assert!(fs::remove_file(made.join(RUNNING)).is_err(), "the new one is held");
        tidy(Path::new(r"C:\fritz-no-such-folder"));
    }
}
