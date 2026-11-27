//! `bench-dummy`: round-trip swap benchmark over in-process dummy buffers.
//!
//! Week-3 validation, no model needed. Verifies two things the whole design
//! rests on:
//! 1. MADV_DONTNEED actually drops the pages (a private-anonymous read
//!    afterwards returns zeros), and
//! 2. put/get round-trips through the backend byte-exactly.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::advise;
use crate::error::{Error, Result};
use crate::swap::backend::{BackendKind, SwapBackend};
use crate::swap::file_backend::FileBackend;
use crate::swap::zram_backend::ZramBackend;

/// Transparent Huge Page policy applied to the benchmark buffer, so the
/// THP-vs-reclaim-granularity interaction can be measured directly
/// (DESIGN.md §5.7).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThpMode {
    /// MADV_HUGEPAGE: allow 2 MiB pages (requires THP=madvise/always).
    On,
    /// MADV_NOHUGEPAGE: force 4 KiB granularity — precise reclaim.
    Off,
    /// Leave the buffer on the process/global THP default.
    Inherit,
}

impl ThpMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            "inherit" => Ok(Self::Inherit),
            other => Err(Error::Config(format!(
                "unknown thp mode {other:?} (on|off|inherit)"
            ))),
        }
    }
}

pub struct BenchParams {
    pub size_mb: usize,
    pub block_mb: usize,
    pub backend: BackendKind,
    pub thp: ThpMode,
    pub swap_dir: String,
    pub zram_device: String,
    pub rounds: usize,
    pub verify: bool,
}

pub fn run(params: BenchParams) -> Result<()> {
    let page = advise::page_size();
    let total = params.size_mb.saturating_mul(1024 * 1024);
    let block_len = params.block_mb.saturating_mul(1024 * 1024).max(page);
    let n_blocks = total / block_len;
    if n_blocks == 0 {
        return Err(Error::Other("--size-mb smaller than --block-mb".into()));
    }

    let (addr, map_ptr, map_len) = alloc_buffer(total, params.thp)?;
    if params.thp != ThpMode::Inherit {
        advise::hugepage_advise(addr, total, params.thp == ThpMode::On)?;
    }
    fill_pattern(addr, total, page);
    let sums: Vec<u64> = (0..n_blocks)
        .map(|b| fnv64(block_slice(addr, b, block_len)))
        .collect();

    let backend: Arc<dyn SwapBackend> = match params.backend {
        BackendKind::File => Arc::new(FileBackend::new(&params.swap_dir)?),
        BackendKind::Zram => Arc::new(ZramBackend::open(Path::new(&params.zram_device))?),
    };
    println!(
        "bench-dummy: {n_blocks} blocks x {} KiB = {} MiB, backend={:?}, thp={:?}, rounds={}, verify={}",
        block_len / 1024,
        params.size_mb,
        params.backend,
        params.thp,
        params.rounds,
        params.verify
    );
    println!("round   swap_out          drop       restore       verify");

    for round in 1..=params.rounds.max(1) {
        // swap out
        let t0 = Instant::now();
        for b in 0..n_blocks {
            backend.put(b as u64, block_slice(addr, b, block_len))?;
        }
        let out_us = t0.elapsed().as_micros();

        // drop resident pages
        let t1 = Instant::now();
        for b in 0..n_blocks {
            advise::dontneed(addr + b * block_len, block_len)?;
        }
        let drop_us = t1.elapsed().as_micros();

        // untimed: check the pages really are gone (reads return zeros)
        let mut retained = 0usize;
        if params.verify {
            retained = count_retained_pages(addr, n_blocks, block_len, page);
        }

        // restore (copy back from the backend)
        let t2 = Instant::now();
        for b in 0..n_blocks {
            backend.get(b as u64, block_slice_mut(addr, b, block_len))?;
        }
        let in_us = t2.elapsed().as_micros();

        let mut mismatched = 0usize;
        if params.verify {
            for (b, &expected) in sums.iter().enumerate() {
                if fnv64(block_slice(addr, b, block_len)) != expected {
                    mismatched += 1;
                }
            }
        }

        let mib = (n_blocks * block_len) as f64 / (1024.0 * 1024.0);
        println!(
            "{:>5}   {:>6.1} MiB/s  {:>6.1} ms  {:>6.1} MiB/s  {}",
            round,
            mib / (out_us as f64 / 1e6),
            drop_us as f64 / 1000.0,
            mib / (in_us as f64 / 1e6),
            if params.verify {
                format!("retained_pages={retained} checksum_errors={mismatched}")
            } else {
                "skipped".to_owned()
            }
        );
    }

    unsafe { nix::sys::mman::munmap(map_ptr, map_len)? };
    Ok(())
}

const HPAGE: usize = 2 * 1024 * 1024;

/// Allocate the anonymous buffer. For explicit THP modes the mapping is
/// oversized and the start is 2 MiB-aligned, so MADV_HUGEPAGE/NOHUGEPAGE can
/// actually take effect (THP needs PMD-aligned ranges). Returns the aligned
/// address plus the original mapping handle for munmap.
fn alloc_buffer(
    len: usize,
    thp: ThpMode,
) -> Result<(usize, std::ptr::NonNull<std::ffi::c_void>, usize)> {
    let map_len = if thp == ThpMode::Inherit {
        len
    } else {
        len + HPAGE
    };
    let length = std::num::NonZeroUsize::new(map_len)
        .ok_or_else(|| Error::Other("zero-size mmap".into()))?;
    let ptr = unsafe {
        nix::sys::mman::mmap_anonymous(
            None,
            length,
            nix::sys::mman::ProtFlags::PROT_READ | nix::sys::mman::ProtFlags::PROT_WRITE,
            nix::sys::mman::MapFlags::MAP_PRIVATE,
        )?
    };
    let addr = if thp == ThpMode::Inherit {
        ptr.as_ptr() as usize
    } else {
        advise::align_up(ptr.as_ptr() as usize, HPAGE)
    };
    Ok((addr, ptr, map_len))
}

fn block_slice<'a>(addr: usize, block: usize, len: usize) -> &'a [u8] {
    unsafe { std::slice::from_raw_parts((addr + block * len) as *const u8, len) }
}

fn block_slice_mut<'a>(addr: usize, block: usize, len: usize) -> &'a mut [u8] {
    unsafe { std::slice::from_raw_parts_mut((addr + block * len) as *mut u8, len) }
}

/// Non-zero, position-dependent pattern so a dropped page is detectable.
fn fill_pattern(addr: usize, total: usize, page: usize) {
    let buf = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, total) };
    for (i, byte) in buf.iter_mut().enumerate() {
        *byte = ((i / page) as u8).wrapping_mul(31).wrapping_add(1);
    }
}

fn count_retained_pages(addr: usize, n_blocks: usize, block_len: usize, page: usize) -> usize {
    let mut retained = 0;
    for b in 0..n_blocks {
        let s = block_slice(addr, b, block_len);
        for p in 0..(block_len / page) {
            if s[p * page] != 0 {
                retained += 1;
            }
        }
    }
    retained
}

fn fnv64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
