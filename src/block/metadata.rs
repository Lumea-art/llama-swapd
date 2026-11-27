//! Metadata describing one KV-cache block.

use std::time::Instant;

use crate::swap::BackendKind;

/// Where the data of a swapped-out block lives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwapRecord {
    pub backend: BackendKind,
    /// Backend-allocated key (file name id / device offset).
    pub key: u64,
    pub size: usize,
    pub swapped_at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockState {
    /// Resident and recently accessed.
    Hot,
    /// Resident but idle past the cold-age threshold; eviction candidate.
    Cold,
    /// Data lives in the swap backend; the mapping is kept (block mode) or
    /// the slot's resident KV was freed (slot mode).
    SwappedOut,
    /// Being copied back from the swap backend.
    Restoring,
}

/// One KV-cache block. `addr` is a virtual address in the process that owns
/// the KV cache — the daemon's own mmap'd buffer for the benchmark and the
/// future block mode, or (in V2, via the injected shim) llama-server's
/// address space. It is stored as `usize` so the metadata is `Send`; it is
/// only dereferenced where the "valid in this process" invariant holds
/// (see docs/DESIGN.md §4.4).
#[derive(Debug, Clone)]
pub struct BlockMeta {
    pub block_id: u64,
    pub addr: usize,
    pub size: usize,
    pub seq_id: u32,
    pub pos_range: (u32, u32),
    pub last_access: Instant,
    pub state: BlockState,
}
