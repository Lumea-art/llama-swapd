//! Crash-safe commit for slot files.
//!
//! llama-server writes the slot file itself, so the daemon cannot add a
//! container format with per-block checksums (that is V2 work, where the
//! daemon owns the bytes). What it *can* do for the slot API is make the
//! commit atomic and verified:
//!
//! 1. the server is asked to write `<name>.tmp`;
//! 2. the daemon checks the bytes on disk against `n_written` from the reply -
//!    a save that was cut short leaves a short file and is rejected;
//! 3. the file is fsynced, renamed to its final name, and the directory is
//!    fsynced so the rename survives a power loss;
//! 4. only then is the resident KV erased.
//!
//! Readers only ever open the final name, so a torn save is invisible to them
//! instead of being restored as if it were complete.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// Result of a verified commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommitOutcome {
    pub bytes: u64,
    pub path: PathBuf,
}

/// Verify `<dir>/<tmp_name>` and rename it to `<dir>/<final_name>`.
///
/// `expected_bytes` comes from llama-server's reply (`n_written`). When it is
/// `0` the server did not report a size; the file is then only checked for
/// being non-empty, which is weaker but still catches an aborted save.
pub fn commit_saved_slot(
    dir: &Path,
    tmp_name: &str,
    final_name: &str,
    expected_bytes: u64,
) -> Result<CommitOutcome> {
    let tmp_path = dir.join(tmp_name);
    let final_path = dir.join(final_name);

    let metadata = std::fs::metadata(&tmp_path).map_err(|e| {
        Error::Backend(format!(
            "saved slot {} is missing after the server reported success: {e}",
            tmp_path.display()
        ))
    })?;
    let actual = metadata.len();

    if actual == 0 {
        return Err(Error::Backend(format!(
            "saved slot {} is empty",
            tmp_path.display()
        )));
    }
    if expected_bytes > 0 && actual != expected_bytes {
        return Err(Error::Backend(format!(
            "saved slot {} is {} bytes but the server reported {} - torn save",
            tmp_path.display(),
            actual,
            expected_bytes
        )));
    }

    // Durability, not just ordering: rename is atomic, fsync is what makes it
    // survive a power cut.
    File::open(&tmp_path)?.sync_all()?;
    std::fs::rename(&tmp_path, &final_path)?;
    if let Ok(dir_handle) = OpenOptions::new().read(true).open(dir) {
        let _ = dir_handle.sync_all();
    }

    Ok(CommitOutcome {
        bytes: actual,
        path: final_path,
    })
}

/// Best-effort removal of the staging file, used when a save is rejected.
pub fn discard_staging(dir: &Path, tmp_name: &str) {
    let _ = std::fs::remove_file(dir.join(tmp_name));
}

/// Remove staging files left behind by a daemon that died between the save and
/// the rename.
///
/// A `.tmp` file is never a valid slot: readers only open final names, so these
/// are pure garbage. They are removed unconditionally - a live save holds the
/// staging name for milliseconds, and `run_slot_pipeline` re-stages after this
/// runs. Returns how many were removed.
pub fn gc_stale_staging(dir: &Path) -> Result<usize> {
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(Error::Io(e)),
    };
    let mut removed = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        let is_staging = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| n.ends_with(".kv.tmp"))
            .unwrap_or(false);
        if is_staging && std::fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("kvswapd-commit-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn commits_a_verified_file_under_its_final_name() {
        let dir = tmpdir("ok");
        std::fs::write(dir.join("a.kv.tmp"), b"hello").unwrap();

        let out = commit_saved_slot(&dir, "a.kv.tmp", "a.kv", 5).unwrap();

        assert_eq!(out.bytes, 5);
        assert!(dir.join("a.kv").exists());
        assert!(!dir.join("a.kv.tmp").exists(), "staging file must be gone");
        assert_eq!(std::fs::read(dir.join("a.kv")).unwrap(), b"hello");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_a_torn_save_and_keeps_the_previous_file() {
        let dir = tmpdir("torn");
        std::fs::write(dir.join("a.kv"), b"the previous good copy").unwrap();
        std::fs::write(dir.join("a.kv.tmp"), b"partial").unwrap();

        let err = commit_saved_slot(&dir, "a.kv.tmp", "a.kv", 10_000).unwrap_err();

        assert!(format!("{err}").contains("torn save"), "got: {err}");
        assert_eq!(
            std::fs::read(dir.join("a.kv")).unwrap(),
            b"the previous good copy",
            "a bad save must not overwrite the last good one"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_an_empty_file() {
        let dir = tmpdir("empty");
        std::fs::write(dir.join("a.kv.tmp"), b"").unwrap();
        assert!(commit_saved_slot(&dir, "a.kv.tmp", "a.kv", 0).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let dir = tmpdir("missing");
        assert!(commit_saved_slot(&dir, "nope.kv.tmp", "nope.kv", 1).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every truncation of a real save must be rejected, and the previous good
    /// copy must survive. This is the deterministic half of the torn-write
    /// matrix: a killed save leaves exactly this shape (a prefix of the file).
    #[test]
    fn every_truncation_of_a_save_is_rejected() {
        let dir = tmpdir("matrix");
        let full: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("good.kv"), &full).unwrap();

        for fraction in [0usize, 1, 10, 50, 99] {
            let cut = full.len() * fraction / 100;
            std::fs::write(dir.join("good.kv.tmp"), &full[..cut]).unwrap();

            let err = commit_saved_slot(&dir, "good.kv.tmp", "good.kv", full.len() as u64)
                .expect_err(&format!("a {fraction}% save must be rejected"));
            assert!(
                format!("{err}").contains("torn save") || format!("{err}").contains("empty"),
                "{fraction}%: unexpected error {err}"
            );
            assert_eq!(
                std::fs::read(dir.join("good.kv")).unwrap(),
                full,
                "{fraction}%: the last good copy must survive"
            );
        }

        // The 100% case commits.
        std::fs::write(dir.join("good.kv.tmp"), &full).unwrap();
        commit_saved_slot(&dir, "good.kv.tmp", "good.kv", full.len() as u64).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_staging_files_from_a_dead_daemon_are_collected() {
        let dir = tmpdir("gc");
        std::fs::write(dir.join("slot-0-0000000000000001.kv"), b"good").unwrap();
        std::fs::write(dir.join("slot-0-0000000000000002.kv.tmp"), b"orphan").unwrap();
        std::fs::write(dir.join("slot-1-0000000000000003.kv.tmp"), b"orphan").unwrap();
        std::fs::write(dir.join("not-a-slot.txt"), b"keep").unwrap();

        let removed = gc_stale_staging(&dir).unwrap();

        assert_eq!(removed, 2);
        assert!(dir.join("slot-0-0000000000000001.kv").exists());
        assert!(dir.join("not-a-slot.txt").exists(), "only *.kv.tmp is ours");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gc_on_a_missing_directory_is_not_an_error() {
        let dir = std::env::temp_dir().join("kvswapd-definitely-not-here-12345");
        assert_eq!(gc_stale_staging(&dir).unwrap(), 0);
    }

    #[test]
    fn discard_removes_the_staging_file_only() {
        let dir = tmpdir("discard");
        std::fs::write(dir.join("a.kv"), b"keep").unwrap();
        std::fs::write(dir.join("a.kv.tmp"), b"drop").unwrap();
        discard_staging(&dir, "a.kv.tmp");
        assert!(!dir.join("a.kv.tmp").exists());
        assert!(dir.join("a.kv").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
