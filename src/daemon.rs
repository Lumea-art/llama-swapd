//! Daemon runtime (`llama-swapd run`):
//!
//! ```text
//!  psi thread (blocking)            slots poller (async)
//!         │                                │
//!         ▼                                ▼
//!  evictor task: PSI event → pick coldest idle slot
//!         │           → llama-server save → erase
//!         ▼
//!  proxy: next request → restore slot → forward
//! ```

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use tracing::{debug, error, info, warn};

use crate::config::{Config, PsiConfig};
use crate::error::{Error, Result};
use crate::ipc::llama_ipc::{LlamaClient, SlotTracker};
use crate::ipc::proxy;
use crate::psi::watcher::{PsiSnapshot, PsiWatcher};

#[derive(Debug, Default)]
pub struct Stats {
    pub psi_events: AtomicU64,
    pub evictions: AtomicU64,
    pub restores: AtomicU64,
    pub restore_failed: AtomicU64,
    pub restore_us_total: AtomicU64,
}

#[derive(Debug, Serialize)]
pub struct StatsSnapshot {
    pub psi_events: u64,
    pub evictions: u64,
    pub restores: u64,
    pub restore_failed: u64,
    pub avg_restore_ms: f64,
}

impl Stats {
    pub fn record_restore(&self, d: Duration) {
        self.restores.fetch_add(1, Ordering::Relaxed);
        self.restore_us_total
            .fetch_add(d.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> StatsSnapshot {
        let restores = self.restores.load(Ordering::Relaxed);
        let us = self.restore_us_total.load(Ordering::Relaxed);
        StatsSnapshot {
            psi_events: self.psi_events.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            restores,
            restore_failed: self.restore_failed.load(Ordering::Relaxed),
            avg_restore_ms: if restores > 0 {
                us as f64 / restores as f64 / 1000.0
            } else {
                0.0
            },
        }
    }
}

struct Evictor {
    client: LlamaClient,
    tracker: Arc<Mutex<SlotTracker>>,
    stats: Arc<Stats>,
    max_evict_per_event: u32,
    erase_after_save: bool,
    min_interval: Duration,
    sample_threshold: f64,
    last_evict: Mutex<Instant>,
    /// `llama-server --slot-save-path`; enables verify+rename commits.
    slot_dir: Option<PathBuf>,
}

impl Evictor {
    /// Trigger wake-ups are already thresholded by the kernel; in sampling
    /// mode we filter on `some avg10` ourselves.
    fn should_act(&self, snap: &PsiSnapshot) -> bool {
        snap.triggered || snap.some_avg10 >= self.sample_threshold
    }

    /// Evict up to `max_evict_per_event` coldest idle slots: save their KV
    /// via llama-server, then erase the resident copy. Returns how many
    /// slots were evicted.
    async fn evict(&self) -> Result<usize> {
        {
            let mut last = self.last_evict.lock().unwrap();
            if last.elapsed() < self.min_interval {
                return Ok(0);
            }
            *last = Instant::now();
        }

        let slots = self.client.slots().await?;
        let mut evicted = 0;
        for _ in 0..self.max_evict_per_event {
            let candidate = self.tracker.lock().unwrap().coldest_idle(&slots);
            let Some(id) = candidate else {
                break;
            };
            // The file is named after the conversation, not just the slot, so
            // a restore can prove it belongs to the requester. A slot whose
            // conversation we never saw (a client talking to llama-server
            // directly) cannot be named, and restoring it later would be a
            // guess - so it is not evicted.
            let identity = self.tracker.lock().unwrap().bound_identity(id);
            let Some(identity) = identity else {
                debug!(
                    slot = id,
                    "skipping eviction: slot has no known conversation identity"
                );
                break;
            };
            let filename = crate::ipc::identity::swap_filename(id, Some(identity));
            let t0 = Instant::now();

            // Stage, verify and rename before anything is erased: a save that
            // was cut short must not be restorable later.
            match &self.slot_dir {
                Some(dir) => {
                    let staging = format!("{filename}.tmp");
                    let outcome = self.client.save_slot(id, &staging).await?;
                    if let Err(e) = crate::swap::commit::commit_saved_slot(
                        dir,
                        &staging,
                        &filename,
                        outcome.n_written,
                    ) {
                        crate::swap::commit::discard_staging(dir, &staging);
                        warn!(slot = id, error = %e, "save rejected; slot stays resident");
                        break;
                    }
                }
                None => {
                    self.client.save_slot(id, &filename).await?;
                }
            }
            if self.erase_after_save {
                match self.client.erase_slot(id).await {
                    Ok(()) => {}
                    Err(e) => {
                        // Older llama.cpp builds without ?action=erase: the
                        // saved copy is still valid (the slot stays resident)
                        // and restoring over it stays consistent.
                        warn!(
                            slot = id,
                            error = %e,
                            "erase failed; memory not freed but restore stays consistent"
                        );
                    }
                }
            }

            self.tracker
                .lock()
                .unwrap()
                .mark_swapped(id, Some(identity), &filename);
            self.stats.evictions.fetch_add(1, Ordering::Relaxed);
            info!(
                slot = id,
                file = %filename,
                elapsed_ms = t0.elapsed().as_millis() as u64,
                "evicted slot (save+erase)"
            );
            evicted += 1;
        }
        if evicted == 0 {
            debug!("no idle slot to evict under memory pressure");
        }
        Ok(evicted)
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    pub restore_on_exit: bool,
}

pub async fn run(cfg: Config, opts: RunOptions) -> Result<()> {
    info!(
        psi = %cfg.psi.source.display(),
        llama = format!("{}:{}", cfg.llama.host, cfg.llama.port),
        proxy = format!("{}:{}", cfg.proxy.enabled, cfg.proxy.listen),
        "llama-swapd starting (slot-granularity MVP)"
    );

    let (psi_tx, mut psi_rx) = tokio::sync::mpsc::unbounded_channel::<PsiSnapshot>();
    let psi_cfg = cfg.psi.clone();
    std::thread::Builder::new()
        .name("kvswapd-psi".into())
        .spawn(move || psi_thread(psi_cfg, psi_tx))
        .map_err(|e| Error::Other(format!("spawn psi thread: {e}")))?;

    let client = LlamaClient::new(&cfg.llama)?;
    client
        .wait_healthy(Duration::from_secs(cfg.llama.startup_timeout_secs))
        .await?;

    // A crashed run leaves `<name>.kv.tmp` files behind; they are never valid
    // slots, so clear them before the first save reuses the staging names.
    if let Some(dir) = &cfg.llama.slot_dir {
        match crate::swap::commit::gc_stale_staging(dir) {
            Ok(0) => {}
            Ok(n) => info!(removed = n, dir = %dir.display(), "collected stale save staging files"),
            Err(e) => warn!(error = %e, dir = %dir.display(), "could not collect staging files"),
        }
    }

    let tracker = Arc::new(Mutex::new(SlotTracker::default()));
    let stats = Arc::new(Stats::default());

    // Slot idleness tracker — the LRU basis for eviction.
    {
        let client = client.clone();
        let tracker = Arc::clone(&tracker);
        let period = Duration::from_millis(cfg.llama.slots_poll_ms.max(100));
        tokio::spawn(async move {
            loop {
                match client.slots().await {
                    Ok(slots) => tracker.lock().unwrap().observe(&slots),
                    Err(e) => debug!(error = %e, "slots poll failed"),
                }
                tokio::time::sleep(period).await;
            }
        });
    }

    // Pressure-driven evictor.
    let evictor = Arc::new(Evictor {
        client: client.clone(),
        tracker: Arc::clone(&tracker),
        stats: Arc::clone(&stats),
        max_evict_per_event: cfg.swap.max_evict_per_event.max(1),
        erase_after_save: cfg.swap.erase_after_save,
        min_interval: Duration::from_millis(cfg.swap.min_evict_interval_ms),
        sample_threshold: cfg.psi.sample_threshold_avg10,
        last_evict: Mutex::new(Instant::now() - Duration::from_secs(60)),
        slot_dir: cfg.llama.slot_dir.clone(),
    });
    if cfg.llama.slot_dir.is_none() {
        warn!(
            "llama.slot_dir is unset: slot saves cannot be verified or committed atomically; \
             set it to the value of llama-server --slot-save-path"
        );
    }
    {
        let evictor = Arc::clone(&evictor);
        let stats = Arc::clone(&stats);
        tokio::spawn(async move {
            while let Some(snap) = psi_rx.recv().await {
                stats.psi_events.fetch_add(1, Ordering::Relaxed);
                if evictor.should_act(&snap) {
                    debug!(summary = snap.summary(), "psi pressure event");
                    if let Err(e) = evictor.evict().await {
                        warn!(error = %e, "eviction failed");
                    }
                }
            }
        });
    }

    // Proxy — the automatic restore path.
    if cfg.proxy.enabled {
        let listen: SocketAddr = cfg
            .proxy
            .listen
            .parse()
            .map_err(|_| Error::Config(format!("bad proxy.listen {:?}", cfg.proxy.listen)))?;
        let state = proxy::ProxyState {
            upstream: client.base().to_owned(),
            client: client.clone(),
            tracker: Arc::clone(&tracker),
            stats: Arc::clone(&stats),
            restore_locks: Mutex::new(std::collections::HashMap::new()),
        };
        tokio::spawn(async move {
            if let Err(e) = proxy::serve(listen, state).await {
                error!(error = %e, "proxy terminated");
                std::process::exit(3);
            }
        });
    } else {
        warn!(
            "proxy disabled — automatic restore is off; use `llama-swapd slots --restore <id>` \
             or llama-server's /slots API manually"
        );
    }

    tokio::signal::ctrl_c().await?;
    info!("shutdown signal received");

    if opts.restore_on_exit {
        let swapped = tracker.lock().unwrap().swapped_ids();
        for (id, filename) in swapped {
            match client.restore_slot(id, &filename).await {
                Ok(()) => {
                    tracker.lock().unwrap().mark_restored(id);
                    info!(slot = id, "restored slot on shutdown");
                }
                Err(e) => warn!(slot = id, error = %e, "restore on shutdown failed"),
            }
        }
    }
    info!("bye");
    Ok(())
}

/// Blocking PSI loop; runs on its own thread and forwards snapshots to the
/// async world. Restarts the watcher if PSI breaks.
fn psi_thread(cfg: PsiConfig, tx: tokio::sync::mpsc::UnboundedSender<PsiSnapshot>) {
    loop {
        match PsiWatcher::open(&cfg) {
            Ok(mut watcher) => loop {
                match watcher.wait() {
                    Ok(snap) => {
                        if tx.send(snap).is_err() {
                            return; // daemon shutting down
                        }
                    }
                    Err(e) => {
                        error!(error = %e, "psi wait failed; restarting watcher in 1s");
                        std::thread::sleep(Duration::from_secs(1));
                        break;
                    }
                }
            },
            Err(e) => {
                error!(error = %e, "PSI unavailable; retrying in 5s");
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    }
}
