//! Raw zram block-device backend: pread/pwrite into a *dedicated* zram
//! device (never one enabled as system swap — that would corrupt swap).
//! The kernel compresses each 4 KiB page with the configured algorithm
//! (lz4 recommended; see tools/setup_zram.sh --raw).
//!
//! Allocation is a bump allocator over the disksize with a free list; keys
//! map to page-aligned device offsets.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::advise::align_up;
use crate::error::{Error, Result};
use crate::swap::backend::{BackendKind, SwapBackend};

const PAGE: usize = 4096;

#[derive(Debug, Clone, Copy)]
struct Range {
    offset: u64,
    len: u64,
}

pub struct ZramBackend {
    dev: File,
    capacity: u64,
    next_offset: AtomicU64,
    ranges: Mutex<HashMap<u64, Range>>,
    free: Mutex<Vec<Range>>,
}

impl ZramBackend {
    /// Open a dedicated zram device. Capacity is read from sysfs.
    pub fn open(dev: &Path) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(dev)
            .map_err(|e| Error::Backend(format!("open {}: {e}", dev.display())))?;
        let capacity = read_disksize(dev)?;
        Ok(Self {
            dev: file,
            capacity,
            next_offset: AtomicU64::new(0),
            ranges: Mutex::new(HashMap::new()),
            free: Mutex::new(Vec::new()),
        })
    }

    fn alloc_range(&self, len: usize) -> Result<Range> {
        let len = align_up(len, PAGE) as u64;

        let mut free = self.free.lock().unwrap();
        if let Some(pos) = free.iter().position(|r| r.len >= len) {
            return Ok(free.remove(pos));
        }
        drop(free);

        let offset = self.next_offset.fetch_add(len, Ordering::Relaxed);
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Backend("zram offset overflow".into()))?;
        if end > self.capacity {
            return Err(Error::Backend(format!(
                "zram device full: need {len} bytes, capacity {}",
                self.capacity
            )));
        }
        Ok(Range { offset, len })
    }
}

fn read_disksize(dev: &Path) -> Result<u64> {
    let name = dev
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::Backend(format!("bad zram device path {}", dev.display())))?;
    let sysfs = Path::new("/sys/block").join(name).join("disksize");
    let s = std::fs::read_to_string(&sysfs).map_err(|e| {
        Error::Backend(format!(
            "cannot read {}: {e} (is {name:?} a zram device?)",
            sysfs.display()
        ))
    })?;
    s.trim()
        .parse::<u64>()
        .map_err(|e| Error::Backend(format!("bad disksize in {}: {e}", sysfs.display())))
}

impl SwapBackend for ZramBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Zram
    }

    fn capacity(&self) -> Option<u64> {
        Some(self.capacity)
    }

    fn used(&self) -> u64 {
        self.ranges.lock().unwrap().values().map(|r| r.len).sum()
    }

    fn len(&self) -> usize {
        self.ranges.lock().unwrap().len()
    }

    fn put(&self, key: u64, data: &[u8]) -> Result<()> {
        // Free any previous object for this key first.
        self.remove(key)?;
        let r = self.alloc_range(data.len())?;
        self.dev
            .write_all_at(data, r.offset)
            .map_err(|e| Error::Backend(format!("zram write at {}: {e}", r.offset)))?;
        self.ranges.lock().unwrap().insert(key, r);
        Ok(())
    }

    fn get(&self, key: u64, buf: &mut [u8]) -> Result<()> {
        let r = self
            .ranges
            .lock()
            .unwrap()
            .get(&key)
            .copied()
            .ok_or_else(|| Error::Backend(format!("unknown zram key {key}")))?;
        if buf.len() as u64 > r.len {
            return Err(Error::Backend(format!(
                "zram key {key}: buffer {} > stored {}",
                buf.len(),
                r.len
            )));
        }
        self.dev
            .read_exact_at(buf, r.offset)
            .map_err(|e| Error::Backend(format!("zram read at {}: {e}", r.offset)))?;
        Ok(())
    }

    fn remove(&self, key: u64) -> Result<()> {
        if let Some(r) = self.ranges.lock().unwrap().remove(&key) {
            self.free.lock().unwrap().push(r);
        }
        Ok(())
    }
}
