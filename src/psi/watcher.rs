//! Memory PSI (pressure stall information) watcher.
//!
//! Preferred mode registers a PSI *trigger* (Linux >= 5.2, requires root)
//! and blocks in `poll()` — zero CPU cost until the kernel reports a stall.
//! When the trigger cannot be registered (non-root, PSI disabled, older
//! kernel) we fall back to periodic sampling of `some avg10`.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::BorrowedFd;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Duration;

use nix::poll::{poll, PollFd, PollFlags, PollTimeout};
use tracing::{info, warn};

use crate::config::PsiConfig;
use crate::error::{Error, Result};

/// One reading of /proc/pressure/memory.
#[derive(Debug, Clone, Copy, Default)]
pub struct PsiSnapshot {
    pub some_avg10: f64,
    pub some_avg60: f64,
    pub some_avg300: f64,
    pub some_total_us: u64,
    pub full_avg10: f64,
    pub full_total_us: u64,
    /// True when this wake-up came from a registered PSI trigger (as opposed
    /// to the periodic sampling fallback).
    pub triggered: bool,
}

impl PsiSnapshot {
    pub fn summary(&self) -> String {
        format!(
            "some avg10={:.2} avg60={:.2} avg300={:.2} full avg10={:.2}",
            self.some_avg10, self.some_avg60, self.some_avg300, self.full_avg10
        )
    }
}

/// Parse the two-line PSI file format:
/// `some avg10=0.00 avg60=0.00 avg300=0.00 total=0`
pub fn parse(text: &str) -> Result<PsiSnapshot> {
    let mut snap = PsiSnapshot::default();
    let mut saw_some = false;

    for line in text.lines() {
        let Some((kind, rest)) = line.split_once(' ') else {
            continue;
        };
        let field = |key: &str| -> Result<f64> {
            for kv in rest.split_whitespace() {
                if let Some(v) = kv.strip_prefix(key).and_then(|s| s.strip_prefix('=')) {
                    return v
                        .parse::<f64>()
                        .map_err(|e| Error::Psi(format!("bad {key} value in {line:?}: {e}")));
                }
            }
            Err(Error::Psi(format!("missing {key}= in PSI line {line:?}")))
        };

        match kind {
            "some" => {
                snap.some_avg10 = field("avg10")?;
                snap.some_avg60 = field("avg60")?;
                snap.some_avg300 = field("avg300")?;
                snap.some_total_us = field("total")? as u64;
                saw_some = true;
            }
            "full" => {
                snap.full_avg10 = field("avg10")?;
                snap.full_total_us = field("total")? as u64;
            }
            _ => {}
        }
    }

    if !saw_some {
        return Err(Error::Psi("PSI file missing 'some' line".into()));
    }
    Ok(snap)
}

pub struct PsiWatcher {
    file: File,
    cfg: PsiConfig,
    trigger_armed: bool,
}

impl PsiWatcher {
    /// Open the PSI file. The file is opened read-write when permissions
    /// allow, because PSI trigger registration is a write to the file and
    /// requires root.
    pub fn open(cfg: &PsiConfig) -> Result<Self> {
        let path = Path::new(&cfg.source);
        let (file, writable) = match OpenOptions::new().read(true).write(true).open(path) {
            Ok(f) => (f, true),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                warn!(
                    "{} not writable (PSI triggers need root); falling back to {}ms sampling",
                    path.display(),
                    cfg.sample_interval_ms
                );
                let f = OpenOptions::new()
                    .read(true)
                    .open(path)
                    .map_err(|e| Error::Psi(format!("cannot open {}: {e}", path.display())))?;
                (f, false)
            }
            Err(e) => {
                return Err(Error::Psi(format!(
                    "cannot open {}: {e}. PSI needs Linux >= 4.20 (if the kernel was built with \
                     CONFIG_PSI_DEFAULT_DISABLED, boot with psi=enable)",
                    path.display()
                )))
            }
        };

        let mut watcher = Self {
            file,
            cfg: cfg.clone(),
            trigger_armed: false,
        };
        if writable {
            watcher.trigger_armed = watcher.register_trigger().is_ok();
        }
        Ok(watcher)
    }

    /// Register `some <stall_us> <window_us>`; the kernel wakes poll() when
    /// the task set stalls at least `stall_us` within a `window_us` window.
    fn register_trigger(&mut self) -> Result<()> {
        let spec = format!(
            "some {} {}\n",
            self.cfg.trigger_stall_us, self.cfg.trigger_window_us
        );
        self.file.write_all(spec.as_bytes()).map_err(|e| {
            let hint = if e.kind() == std::io::ErrorKind::PermissionDenied {
                " (PSI triggers require root)"
            } else {
                ""
            };
            warn!("PSI trigger registration failed: {e}{hint}");
            Error::Psi(format!("trigger registration failed: {e}"))
        })?;
        info!(
            stall_us = self.cfg.trigger_stall_us,
            window_us = self.cfg.trigger_window_us,
            "PSI trigger registered; waiting via poll()"
        );
        Ok(())
    }

    pub fn trigger_armed(&self) -> bool {
        self.trigger_armed
    }

    /// Block until the next pressure event (trigger mode) or the next sample
    /// tick (fallback mode). Seek+read on the trigger fd consumes the event
    /// and re-arms it.
    pub fn wait(&mut self) -> Result<PsiSnapshot> {
        if self.trigger_armed {
            // SAFETY: the fd is borrowed from self.file, which outlives the
            // poll call below.
            let borrowed = unsafe { BorrowedFd::borrow_raw(self.file.as_raw_fd()) };
            let mut pfd = [PollFd::new(borrowed, PollFlags::POLLPRI)];
            poll(&mut pfd, PollTimeout::NONE)?;
        } else {
            std::thread::sleep(Duration::from_millis(self.cfg.sample_interval_ms));
        }
        let mut snap = self.read_snapshot()?;
        snap.triggered = self.trigger_armed;
        Ok(snap)
    }

    pub fn read_snapshot(&mut self) -> Result<PsiSnapshot> {
        self.file.seek(SeekFrom::Start(0))?;
        let mut buf = String::new();
        self.file
            .read_to_string(&mut buf)
            .map_err(|e| Error::Psi(format!("read PSI file: {e}")))?;
        parse(&buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_psi_file() {
        let s = "some avg10=0.00 avg60=0.10 avg300=0.05 total=123456\n\
                 full avg10=1.50 avg60=2.00 avg300=0.00 total=999\n";
        let snap = parse(s).unwrap();
        assert!((snap.some_avg10 - 0.0).abs() < 1e-9);
        assert!((snap.some_avg60 - 0.10).abs() < 1e-9);
        assert_eq!(snap.some_total_us, 123456);
        assert!((snap.full_avg10 - 1.5).abs() < 1e-9);
        assert_eq!(snap.full_total_us, 999);
        assert!(!snap.triggered);
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse("").is_err());
        assert!(parse("garbage\n").is_err());
    }
}
