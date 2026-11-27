//! Client for llama-server's public HTTP API — the MVP integration path
//! (zero llama.cpp changes). Requires the server to be started with
//! `--slot-save-path <dir>`; filenames are interpreted relative to that dir.
//!
//! Endpoints used:
//! - GET  /slots                     → slot state (idle/processing, n_ctx)
//! - POST /slots/{id}?action=save    → dump slot KV to a file
//! - POST /slots/{id}?action=restore → load slot KV from a file
//! - POST /slots/{id}?action=erase   → free the slot's resident KV

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;
use tracing::{debug, info};

use crate::config::LlamaConfig;
use crate::error::{Error, Result};

#[derive(Debug, Clone)]
pub struct LlamaClient {
    http: reqwest::Client,
    base: String,
}

impl LlamaClient {
    pub fn new(cfg: &LlamaConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            // The proxy forwards long-running chat completions and SSE
            // streams: never apply a total request timeout, and never follow
            // redirects ourselves — forward them untouched.
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(cfg.connect_timeout_secs.max(1)))
            .build()?;
        Ok(Self {
            http,
            base: format!("http://{}:{}", cfg.host, cfg.port),
        })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    pub fn http(&self) -> &reqwest::Client {
        &self.http
    }

    pub async fn health(&self) -> bool {
        matches!(
            self.http
                .get(format!("{}/health", self.base))
                .send()
                .await,
            Ok(resp) if resp.status().is_success()
        )
    }

    /// Poll /health until the server answers or the timeout expires.
    pub async fn wait_healthy(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if self.health().await {
                info!(base = %self.base, "llama-server is healthy");
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        Err(Error::Ipc(format!(
            "llama-server at {} not healthy after {timeout:?}; is it running with --slot-save-path?",
            self.base
        )))
    }

    pub async fn slots(&self) -> Result<Vec<SlotInfo>> {
        let resp = self
            .http
            .get(format!("{}/slots", self.base))
            .send()
            .await?
            .error_for_status()?;
        Ok(resp.json().await?)
    }

    pub async fn save_slot(&self, id: u32, filename: &str) -> Result<()> {
        self.slot_action(id, "save", json!({ "filename": filename }))
            .await
    }

    pub async fn restore_slot(&self, id: u32, filename: &str) -> Result<()> {
        self.slot_action(id, "restore", json!({ "filename": filename }))
            .await
    }

    pub async fn erase_slot(&self, id: u32) -> Result<()> {
        self.slot_action(id, "erase", json!({})).await
    }

    async fn slot_action(&self, id: u32, action: &str, body: serde_json::Value) -> Result<()> {
        let url = format!("{}/slots/{id}?action={action}", self.base);
        let resp = self.http.post(url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
            Error::Ipc(format!(
                "slot {id} {action}: HTTP {status}, non-JSON response: {e}"
            ))
        })?;
        if !status.is_success() || value.get("success").and_then(|s| s.as_bool()) != Some(true) {
            return Err(Error::Ipc(format!(
                "slot {id} {action} failed: HTTP {status} {text}"
            )));
        }
        debug!(slot = id, action, "slot action ok");
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SlotInfo {
    #[serde(default, alias = "id_slot")]
    pub id: u32,
    #[serde(default)]
    pub n_ctx: u32,
    #[serde(default)]
    pub is_processing: bool,
    #[serde(default)]
    pub n_past: u32,
}

/// Shared view of slot idleness and swap state, updated by the /slots poller,
/// read by the PSI-driven evictor and the restore proxy.
#[derive(Debug, Default)]
pub struct SlotTracker {
    processing: HashSet<u32>,
    last_idle: HashMap<u32, Instant>,
    swapped: HashMap<u32, SlotSwap>,
}

#[derive(Debug, Clone)]
pub struct SlotSwap {
    pub filename: String,
    pub swapped_at: Instant,
}

impl SlotTracker {
    /// Feed one /slots observation. A slot that just went from processing to
    /// idle gets its idle timestamp reset; unseen slots start idle "now".
    pub fn observe(&mut self, slots: &[SlotInfo]) {
        let now = Instant::now();
        for s in slots {
            if s.is_processing {
                self.processing.insert(s.id);
            } else if self.processing.remove(&s.id) || !self.last_idle.contains_key(&s.id) {
                self.last_idle.insert(s.id, now);
            }
        }
    }

    /// The idle, not-yet-swapped slot that has been idle the longest.
    pub fn coldest_idle(&self, slots: &[SlotInfo]) -> Option<u32> {
        slots
            .iter()
            .filter(|s| !s.is_processing && !self.swapped.contains_key(&s.id))
            .max_by_key(|s| {
                self.last_idle
                    .get(&s.id)
                    .map(|t| t.elapsed())
                    .unwrap_or(Duration::MAX)
            })
            .map(|s| s.id)
    }

    pub fn mark_swapped(&mut self, id: u32, filename: &str) {
        self.swapped.insert(
            id,
            SlotSwap {
                filename: filename.to_owned(),
                swapped_at: Instant::now(),
            },
        );
        self.last_idle.remove(&id);
    }

    pub fn mark_restored(&mut self, id: u32) -> Option<SlotSwap> {
        let rec = self.swapped.remove(&id);
        if rec.is_some() {
            self.last_idle.insert(id, Instant::now());
        }
        rec
    }

    pub fn swapped(&self) -> &HashMap<u32, SlotSwap> {
        &self.swapped
    }

    pub fn swapped_ids(&self) -> Vec<(u32, String)> {
        self.swapped
            .iter()
            .map(|(k, v)| (*k, v.filename.clone()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(id: u32, processing: bool) -> SlotInfo {
        SlotInfo {
            id,
            n_ctx: 4096,
            is_processing: processing,
            n_past: 0,
        }
    }

    #[test]
    fn coldest_idle_prefers_longest_idle() {
        let mut t = SlotTracker::default();
        t.observe(&[slot(0, false), slot(1, false)]);
        std::thread::sleep(Duration::from_millis(30));
        t.observe(&[slot(0, false), slot(1, true)]); // 1 starts processing
        std::thread::sleep(Duration::from_millis(15));
        t.observe(&[slot(0, false), slot(1, false)]); // 1 just went idle
                                                      // Slot 0 has been idle longer than slot 1.
        assert_eq!(t.coldest_idle(&[slot(0, false), slot(1, false)]), Some(0));
    }

    #[test]
    fn processing_slots_never_evicted() {
        let mut t = SlotTracker::default();
        t.observe(&[slot(0, true)]);
        assert_eq!(t.coldest_idle(&[slot(0, true)]), None);
        t.observe(&[slot(0, false)]);
        assert_eq!(t.coldest_idle(&[slot(0, false)]), Some(0));
    }

    #[test]
    fn swapped_slots_are_excluded_until_restored() {
        let mut t = SlotTracker::default();
        t.observe(&[slot(0, false)]);
        t.mark_swapped(0, "slot-0.kv");
        assert_eq!(t.coldest_idle(&[slot(0, false)]), None);
        assert!(t.mark_restored(0).is_some());
        assert_eq!(t.coldest_idle(&[slot(0, false)]), Some(0));
    }
}
