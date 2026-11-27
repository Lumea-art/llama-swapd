//! Generational LRU over KV blocks: a hot list (recently touched), a cold
//! list (eviction candidates, coldest first) and swap bookkeeping.
//!
//! The manager deliberately knows nothing about *how* blocks move; it only
//! decides *which* blocks and tracks *state*. Executors (swap backends,
//! restore workers, the llama-server slot evictor) act on its decisions —
//! mechanism vs policy.

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use crate::block::metadata::{BlockMeta, BlockState, SwapRecord};
use crate::config::SwapConfig;
use crate::error::{Error, Result};

#[derive(Debug, Default, Clone, Copy)]
pub struct BlockStats {
    pub hot: usize,
    pub cold: usize,
    pub swapped: usize,
    pub hot_bytes: usize,
    pub cold_bytes: usize,
    pub swapped_bytes: usize,
}

pub struct BlockManager {
    cfg: SwapConfig,
    blocks: HashMap<u64, BlockMeta>,
    /// front = most recently used
    hot: VecDeque<u64>,
    /// front = coldest, evicted first
    cold: VecDeque<u64>,
    swapped: HashMap<u64, SwapRecord>,
}

impl BlockManager {
    pub fn new(cfg: SwapConfig) -> Self {
        Self {
            cfg,
            blocks: HashMap::new(),
            hot: VecDeque::new(),
            cold: VecDeque::new(),
            swapped: HashMap::new(),
        }
    }

    pub fn cold_age(&self) -> Duration {
        Duration::from_millis(self.cfg.cold_age_ms)
    }

    /// Register a new block as Hot. Re-registering an existing id is a touch.
    pub fn register(
        &mut self,
        block_id: u64,
        addr: usize,
        size: usize,
        seq_id: u32,
        pos_range: (u32, u32),
    ) {
        if self.blocks.contains_key(&block_id) {
            self.touch(block_id);
            return;
        }
        self.blocks.insert(
            block_id,
            BlockMeta {
                block_id,
                addr,
                size,
                seq_id,
                pos_range,
                last_access: Instant::now(),
                state: BlockState::Hot,
            },
        );
        self.hot.push_front(block_id);
    }

    /// Record an access; promotes Cold blocks back to the hot generation.
    pub fn touch(&mut self, block_id: u64) -> bool {
        let Some(meta) = self.blocks.get_mut(&block_id) else {
            return false;
        };
        meta.last_access = Instant::now();
        match meta.state {
            BlockState::Hot => {
                self.hot.retain(|id| *id != block_id);
                self.hot.push_front(block_id);
            }
            BlockState::Cold => {
                self.cold.retain(|id| *id != block_id);
                meta.state = BlockState::Hot;
                self.hot.push_front(block_id);
            }
            BlockState::SwappedOut | BlockState::Restoring => {}
        }
        true
    }

    /// Move hot blocks idle for longer than the cold age to the cold list.
    /// Returns the number of aged blocks.
    pub fn age(&mut self) -> usize {
        let cutoff = self.cold_age();
        let now = Instant::now();
        let mut aged = 0;
        while let Some(id) = self.hot.back().copied() {
            let old = self
                .blocks
                .get(&id)
                .map(|m| now.duration_since(m.last_access) >= cutoff)
                .unwrap_or(false);
            if !old {
                break;
            }
            self.hot.pop_back();
            if let Some(meta) = self.blocks.get_mut(&id) {
                meta.state = BlockState::Cold;
            }
            self.cold.push_back(id);
            aged += 1;
        }
        aged
    }

    /// Pick eviction candidates from the cold list (coldest first) until at
    /// least `target_bytes` are covered. `target_bytes == 0` means "no byte
    /// limit": return every cold candidate in eviction order.
    pub fn select_evictions(&self, target_bytes: usize) -> Vec<u64> {
        let mut picked = Vec::new();
        let mut sum = 0usize;
        for id in &self.cold {
            if target_bytes > 0 && sum >= target_bytes {
                break;
            }
            if let Some(m) = self.blocks.get(id) {
                if m.state == BlockState::Cold {
                    picked.push(*id);
                    sum = sum.saturating_add(m.size);
                }
            }
        }
        picked
    }

    pub fn mark_swapped(&mut self, block_id: u64, rec: SwapRecord) -> Result<()> {
        let meta = self
            .blocks
            .get_mut(&block_id)
            .ok_or_else(|| Error::Backend(format!("unknown block {block_id}")))?;
        match meta.state {
            BlockState::Hot | BlockState::Cold => {}
            BlockState::SwappedOut | BlockState::Restoring => {
                return Err(Error::Backend(format!("block {block_id} already swapped")));
            }
        }
        meta.state = BlockState::SwappedOut;
        self.hot.retain(|id| *id != block_id);
        self.cold.retain(|id| *id != block_id);
        self.swapped.insert(block_id, rec);
        Ok(())
    }

    /// Transition to Restoring; returns the swap record with the backend key.
    pub fn mark_restoring(&mut self, block_id: u64) -> Result<SwapRecord> {
        let meta = self
            .blocks
            .get_mut(&block_id)
            .ok_or_else(|| Error::Backend(format!("unknown block {block_id}")))?;
        if meta.state != BlockState::SwappedOut {
            return Err(Error::Backend(format!("block {block_id} not swapped out")));
        }
        meta.state = BlockState::Restoring;
        self.swapped
            .get(&block_id)
            .copied()
            .ok_or_else(|| Error::Backend(format!("block {block_id} missing swap record")))
    }

    /// Restore finished: back to the hot generation.
    pub fn mark_restored(&mut self, block_id: u64) -> Result<()> {
        let meta = self
            .blocks
            .get_mut(&block_id)
            .ok_or_else(|| Error::Backend(format!("unknown block {block_id}")))?;
        if meta.state != BlockState::Restoring {
            return Err(Error::Backend(format!(
                "block {block_id} not being restored"
            )));
        }
        meta.state = BlockState::Hot;
        meta.last_access = Instant::now();
        self.swapped.remove(&block_id);
        self.hot.push_front(block_id);
        Ok(())
    }

    /// Roll a failed restore back to SwappedOut so it can be retried.
    pub fn mark_restore_failed(&mut self, block_id: u64) {
        if let Some(meta) = self.blocks.get_mut(&block_id) {
            if meta.state == BlockState::Restoring {
                meta.state = BlockState::SwappedOut;
            }
        }
    }

    pub fn meta(&self, block_id: u64) -> Option<&BlockMeta> {
        self.blocks.get(&block_id)
    }

    pub fn swap_record(&self, block_id: u64) -> Option<&SwapRecord> {
        self.swapped.get(&block_id)
    }

    pub fn stats(&self) -> BlockStats {
        let mut s = BlockStats::default();
        for m in self.blocks.values() {
            match m.state {
                BlockState::Hot => {
                    s.hot += 1;
                    s.hot_bytes += m.size;
                }
                BlockState::Cold => {
                    s.cold += 1;
                    s.cold_bytes += m.size;
                }
                BlockState::SwappedOut | BlockState::Restoring => {
                    s.swapped += 1;
                    s.swapped_bytes += m.size;
                }
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mgr() -> BlockManager {
        BlockManager::new(SwapConfig {
            cold_age_ms: 0,
            ..Default::default()
        })
    }

    fn rec(key: u64, size: usize) -> SwapRecord {
        SwapRecord {
            backend: crate::swap::BackendKind::File,
            key,
            size,
            swapped_at: Instant::now(),
        }
    }

    #[test]
    fn aging_moves_idle_blocks_to_cold_coldest_first() {
        let mut m = mgr();
        m.register(1, 0x1000, 4096, 0, (0, 8));
        m.register(2, 0x2000, 4096, 0, (8, 16));
        m.register(3, 0x3000, 4096, 0, (16, 24));
        assert_eq!(m.stats().hot, 3);

        assert_eq!(m.age(), 3);
        assert_eq!(m.stats().cold, 3);
        // Coldest first: block 1 was registered first.
        assert_eq!(m.select_evictions(0), vec![1, 2, 3]);
    }

    #[test]
    fn touch_promotes_and_reorders() {
        let mut m = mgr();
        m.register(1, 0x1000, 4096, 0, (0, 8));
        m.register(2, 0x2000, 4096, 0, (8, 16));
        m.age();
        m.touch(1);
        m.age();
        assert_eq!(m.select_evictions(0), vec![2, 1]);
    }

    #[test]
    fn select_evictions_respects_target_bytes() {
        let mut m = mgr();
        m.register(1, 0x1000, 4096, 0, (0, 8));
        m.register(2, 0x2000, 4096, 0, (8, 16));
        m.register(3, 0x3000, 4096, 0, (16, 24));
        m.age();
        // 4096 bytes per block → target 8192 picks two.
        assert_eq!(m.select_evictions(8192), vec![1, 2]);
        assert_eq!(m.select_evictions(usize::MAX), vec![1, 2, 3]);
    }

    #[test]
    fn swap_lifecycle() {
        let mut m = mgr();
        m.register(7, 0x1000, 4096, 3, (0, 8));
        m.age();

        m.mark_swapped(7, rec(100, 4096)).unwrap();
        let s = m.stats();
        assert_eq!(s.swapped, 1);
        assert_eq!(s.hot, 0);
        assert_eq!(m.swap_record(7).unwrap().key, 100);

        let r = m.mark_restoring(7).unwrap();
        assert_eq!(r.key, 100);
        assert_eq!(m.meta(7).unwrap().state, BlockState::Restoring);

        m.mark_restored(7).unwrap();
        assert_eq!(m.meta(7).unwrap().state, BlockState::Hot);
        assert_eq!(m.stats().hot, 1);
    }

    #[test]
    fn failed_restore_rolls_back() {
        let mut m = mgr();
        m.register(7, 0x1000, 4096, 0, (0, 8));
        m.age();
        m.mark_swapped(7, rec(100, 4096)).unwrap();
        m.mark_restoring(7).unwrap();
        m.mark_restore_failed(7);
        assert_eq!(m.meta(7).unwrap().state, BlockState::SwappedOut);
        // Still restorable afterwards.
        m.mark_restoring(7).unwrap();
        m.mark_restored(7).unwrap();
        assert_eq!(m.stats().hot, 1);
    }

    #[test]
    fn double_swap_rejected() {
        let mut m = mgr();
        m.register(7, 0x1000, 4096, 0, (0, 8));
        m.mark_swapped(7, rec(100, 4096)).unwrap();
        assert!(m.mark_swapped(7, rec(101, 4096)).is_err());
    }
}
