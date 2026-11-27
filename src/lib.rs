//! llama-swapd — an on-device KV-cache swap daemon for llama.cpp on
//! memory-constrained edge devices.
//!
//! The library exposes the building blocks used by the `llama-swapd` binary:
//! PSI pressure watching, a generational-LRU block manager, file/zram swap
//! backends, madvise/mlock wrappers, async restore workers, the llama-server
//! HTTP client and the restore proxy. See `docs/DESIGN.md` for the full
//! design and rationale.

pub mod advise;
pub mod bench;
pub mod block;
pub mod config;
pub mod daemon;
pub mod error;
pub mod ipc;
pub mod psi;
pub mod restore;
pub mod swap;
