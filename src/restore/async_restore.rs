//! Background restore workers for block-granularity mode (V2) and shared
//! logic used by the benchmark. A worker pool drains a queue of block ids;
//! each job copies the object from the swap backend back into the owning
//! buffer, then flips the block back to Hot in the manager.

use std::sync::{mpsc, Arc, Mutex};

use tracing::{debug, warn};

use crate::block::manager::BlockManager;
use crate::error::Result;
use crate::swap::backend::SwapBackend;

pub struct RestoreCtx {
    pub manager: Arc<Mutex<BlockManager>>,
    pub backend: Arc<dyn SwapBackend>,
    /// Lock restored blocks in RAM (protects the working window).
    pub mlock_restored: bool,
}

pub struct Restorer {
    tx: Option<mpsc::Sender<u64>>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Restorer {
    pub fn start(ctx: Arc<RestoreCtx>, workers: usize) -> Self {
        let (tx, rx) = mpsc::channel::<u64>();
        let rx = Arc::new(Mutex::new(rx));
        let mut threads = Vec::new();
        for i in 0..workers.max(1) {
            let rx = Arc::clone(&rx);
            let ctx = Arc::clone(&ctx);
            let handle = std::thread::Builder::new()
                .name(format!("kvswapd-restore-{i}"))
                .spawn(move || loop {
                    let id = {
                        let guard = rx.lock().unwrap();
                        match guard.recv() {
                            Ok(id) => id,
                            Err(_) => break, // channel closed
                        }
                    };
                    if let Err(e) = restore_one(&ctx, id) {
                        warn!(block = id, error = %e, "async restore failed");
                    }
                })
                .expect("spawn restore worker");
            threads.push(handle);
        }
        Self {
            tx: Some(tx),
            threads,
        }
    }

    /// Queue a restore; returns false if the pool is shutting down.
    pub fn submit(&self, block_id: u64) -> bool {
        self.tx
            .as_ref()
            .map(|tx| tx.send(block_id).is_ok())
            .unwrap_or(false)
    }

    /// Close the queue and join the workers.
    pub fn shutdown(mut self) {
        self.tx.take(); // dropping the sender closes the channel
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Blocking restore of a single block. SAFETY: `addr`/`size` from the block
/// metadata must describe a live mapping in *this* process (daemon-owned
/// benchmark buffer, or shim-registered region in V2).
pub fn restore_one(ctx: &RestoreCtx, block_id: u64) -> Result<()> {
    let (addr, size, key) = {
        let mut mgr = ctx.manager.lock().unwrap();
        let rec = mgr.mark_restoring(block_id)?;
        let meta = mgr
            .meta(block_id)
            .expect("meta exists after mark_restoring");
        (meta.addr, meta.size, rec.key)
    };

    let buf = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, size) };
    if let Err(e) = ctx.backend.get(key, buf) {
        ctx.manager.lock().unwrap().mark_restore_failed(block_id);
        return Err(e);
    }

    if ctx.mlock_restored {
        if let Err(e) = crate::advise::mlock_range(addr, size) {
            debug!(
                block = block_id,
                error = %e,
                "mlock after restore failed (RLIMIT_MEMLOCK?)"
            );
        }
    }
    ctx.manager.lock().unwrap().mark_restored(block_id)?;
    Ok(())
}
