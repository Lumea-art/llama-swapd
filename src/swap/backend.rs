//! Object-granularity swap backend contract.
//!
//! A backend stores opaque byte objects keyed by `u64` (block id). Two
//! implementations exist: [`crate::swap::file_backend::FileBackend`] (one
//! file per object; works on SSD or on a zram-backed filesystem) and
//! [`crate::swap::zram_backend::ZramBackend`] (pread/pwrite into a dedicated
//! raw zram device — the benchmark and V2 block path).

use serde::{Deserialize, Serialize};

use crate::error::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BackendKind {
    File,
    Zram,
}

pub trait SwapBackend: Send + Sync {
    fn kind(&self) -> BackendKind;

    /// Backing capacity in bytes, when known (zram exposes its disksize).
    fn capacity(&self) -> Option<u64>;

    /// Bytes currently stored.
    fn used(&self) -> u64;

    /// Number of stored objects.
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Store `data` under `key`, overwriting any previous object.
    fn put(&self, key: u64, data: &[u8]) -> Result<()>;

    /// Read `key` into `buf` (must be at least the stored size).
    fn get(&self, key: u64, buf: &mut [u8]) -> Result<()>;

    /// Drop `key`; a missing key is not an error.
    fn remove(&self, key: u64) -> Result<()>;
}
