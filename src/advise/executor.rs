//! Thin wrappers around madvise/mlock with the semantics spelled out.
//!
//! The subtle point (and a common misconception — see docs/DESIGN.md §4.4):
//! MADV_DONTNEED on *anonymous private* memory drops the pages and a later
//! access faults in *zero* pages — the data does not "come back" via the
//! fault. Restoring anonymous memory means copying data back from the swap
//! backend. Fault-driven restore (touch a page, kernel reads it back in)
//! only works for file-backed mappings, which is the V2 staging design.

use std::ptr::NonNull;

use crate::error::{Error, Result};

/// System page size. `sysconf` is cheap; no caching needed at our call rates.
pub fn page_size() -> usize {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// nix 0.29 takes `NonNull<c_void>`; our addresses come from live mappings.
fn nonnull(addr: usize) -> Result<NonNull<std::ffi::c_void>> {
    NonNull::new(addr as *mut std::ffi::c_void)
        .ok_or_else(|| Error::Other("null address for madvise/mlock".into()))
}

pub fn align_down(v: usize, alignment: usize) -> usize {
    debug_assert!(alignment.is_power_of_two());
    v / alignment * alignment
}

pub fn align_up(v: usize, alignment: usize) -> usize {
    (v + alignment - 1) / alignment * alignment
}

fn check_range(addr: usize, len: usize) -> Result<()> {
    if len == 0 {
        return Err(Error::Other("empty madvise range".into()));
    }
    addr.checked_add(len)
        .ok_or_else(|| Error::Other("address range overflow".into()))?;
    Ok(())
}

/// Drop the resident pages of `[addr, addr+len)` while keeping the mapping.
/// Callers must have saved the data first — see the module docs.
pub fn dontneed(addr: usize, len: usize) -> Result<()> {
    check_range(addr, len)?;
    let ps = page_size();
    let base = align_down(addr, ps);
    let span = align_up(addr + len - base, ps);
    unsafe {
        nix::sys::mman::madvise(
            nonnull(base)?,
            span,
            nix::sys::mman::MmapAdvise::MADV_DONTNEED,
        )?;
    }
    Ok(())
}

/// Hint that `[addr, addr+len)` will be used soon (file-backed restore path).
pub fn willneed(addr: usize, len: usize) -> Result<()> {
    check_range(addr, len)?;
    let ps = page_size();
    let base = align_down(addr, ps);
    let span = align_up(addr + len - base, ps);
    unsafe {
        nix::sys::mman::madvise(
            nonnull(base)?,
            span,
            nix::sys::mman::MmapAdvise::MADV_WILLNEED,
        )?;
    }
    Ok(())
}

/// Apply MADV_HUGEPAGE (`enable`) or MADV_NOHUGEPAGE (`!enable`) to a range.
///
/// This is the THP lever of the tuning playbook (DESIGN.md §5.7): cold
/// regions get NOHUGEPAGE for precise 4 KiB reclaim granularity, the active
/// working window gets HUGEPAGE for TLB-friendly residency.
///
/// MADV_HUGEPAGE fails with EINVAL when the kernel runs with THP=never —
/// callers should treat that as "unavailable", not fatal.
pub fn hugepage_advise(addr: usize, len: usize, enable: bool) -> Result<()> {
    check_range(addr, len)?;
    let ps = page_size();
    let base = align_down(addr, ps);
    let span = align_up(addr + len - base, ps);
    let advice = if enable {
        nix::sys::mman::MmapAdvise::MADV_HUGEPAGE
    } else {
        nix::sys::mman::MmapAdvise::MADV_NOHUGEPAGE
    };
    unsafe { nix::sys::mman::madvise(nonnull(base)?, span, advice)? };
    Ok(())
}

/// Lock pages in RAM — protects the hot working window from our own evictor
/// and (for small windows) from kernel reclaim.
pub fn mlock_range(addr: usize, len: usize) -> Result<()> {
    check_range(addr, len)?;
    let base = align_down(addr, page_size());
    let span = align_up(addr + len - base, page_size());
    unsafe { nix::sys::mman::mlock(nonnull(base)?, span)? };
    Ok(())
}

pub fn munlock_range(addr: usize, len: usize) -> Result<()> {
    check_range(addr, len)?;
    let base = align_down(addr, page_size());
    let span = align_up(addr + len - base, page_size());
    unsafe { nix::sys::mman::munlock(nonnull(base)?, span)? };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hugepage_advise_tolerates_thp_never() {
        let page = page_size();
        let ptr = unsafe {
            nix::sys::mman::mmap_anonymous(
                None,
                std::num::NonZeroUsize::new(page * 4).unwrap(),
                nix::sys::mman::ProtFlags::PROT_READ | nix::sys::mman::ProtFlags::PROT_WRITE,
                nix::sys::mman::MapFlags::MAP_PRIVATE,
            )
            .unwrap()
        };
        let addr = ptr.as_ptr() as usize;
        // NOHUGEPAGE always succeeds.
        assert!(hugepage_advise(addr, page * 4, false).is_ok());
        // HUGEPAGE may fail with EINVAL under THP=never; both outcomes are
        // acceptable — the wrapper must not panic or corrupt anything.
        let _ = hugepage_advise(addr, page * 4, true);
        unsafe { nix::sys::mman::munmap(ptr, page * 4).unwrap() };
    }
}
