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
            // llama-server is always on loopback. Without this, an http_proxy
            // in the environment (common on developer laptops) sends the
            // /slots calls to the proxy, which answers 502 and makes every
            // save/erase/restore look like a server failure.
            .no_proxy()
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

    /// Point a client at a local base URL (tests).
    #[cfg(test)]
    pub fn for_base(base: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            base: base.into(),
        }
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

    /// Save a slot's KV to `filename` (relative to the server's
    /// `--slot-save-path`). Returns the byte count the server says it wrote,
    /// which the caller re-checks against the file on disk before it is
    /// committed (a torn save is otherwise indistinguishable from a good one).
    pub async fn save_slot(&self, id: u32, filename: &str) -> Result<SaveOutcome> {
        let value = self
            .slot_action(id, "save", json!({ "filename": filename }))
            .await?;
        Ok(SaveOutcome {
            n_saved: value.get("n_saved").and_then(|v| v.as_u64()).unwrap_or(0),
            n_written: value
                .get("n_written")
                .and_then(|v| v.as_u64())
                .or_else(|| {
                    value
                        .get("n_written")
                        .and_then(|v| v.as_i64())
                        .map(|v| v.max(0) as u64)
                })
                .unwrap_or(0),
        })
    }

    pub async fn restore_slot(&self, id: u32, filename: &str) -> Result<()> {
        self.slot_action(id, "restore", json!({ "filename": filename }))
            .await
            .map(|_| ())
    }

    pub async fn erase_slot(&self, id: u32) -> Result<()> {
        self.slot_action(id, "erase", json!({})).await.map(|_| ())
    }

    /// One `POST /slots/{id}?action=...`, with the response handling that real
    /// llama.cpp requires.
    ///
    /// Older builds answered `{"success": true}` and the code used to require
    /// that field, which made every save/erase/restore against a current build
    /// fail: save now answers `{"id_slot":0,"n_saved":3,"n_written":37540,
    /// "timings":{...}}` with no `success` key at all. The HTTP status is the
    /// authority; an `error` field (some builds return it with 200) is a
    /// failure, and `"success": false` is kept for compatibility.
    async fn slot_action(
        &self,
        id: u32,
        action: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let url = format!("{}/slots/{id}?action={action}", self.base);
        let resp = self.http.post(url).json(&body).send().await?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(Error::Ipc(format!(
                "slot {id} {action} failed: HTTP {status} {text}"
            )));
        }
        let value: serde_json::Value =
            serde_json::from_str(&text).unwrap_or(serde_json::Value::Null);
        if let Some(err) = value.get("error").and_then(|e| e.as_str()) {
            return Err(Error::Ipc(format!("slot {id} {action} failed: {err}")));
        }
        if value.get("success").and_then(|s| s.as_bool()) == Some(false) {
            return Err(Error::Ipc(format!("slot {id} {action} failed: {text}")));
        }
        debug!(slot = id, action, "slot action ok");
        Ok(value)
    }
}

/// What llama-server reported after a slot save.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SaveOutcome {
    pub n_saved: u64,
    pub n_written: u64,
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
    /// Which conversation each slot is currently serving. `/slots` cannot
    /// report this, so the proxy records it when it pins `id_slot`.
    bound: HashMap<u32, u64>,
}

#[derive(Debug, Clone)]
pub struct SlotSwap {
    pub filename: String,
    /// Conversation the file belongs to. `None` means the slot was evicted
    /// while serving a client that bypassed the proxy, so the file cannot be
    /// proven to match anyone and is only restored slot-to-slot.
    pub identity: Option<u64>,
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

    pub fn mark_swapped(&mut self, id: u32, identity: Option<u64>, filename: &str) {
        self.swapped.insert(
            id,
            SlotSwap {
                filename: filename.to_owned(),
                identity,
                swapped_at: Instant::now(),
            },
        );
        self.last_idle.remove(&id);
        // The slot no longer holds that conversation's KV in memory.
        self.bound.remove(&id);
    }

    /// Record that `slot` is now serving `identity`, dropping whatever it was
    /// serving before. A swapped file for the previous occupant is kept: it
    /// stays valid and is looked up by identity, not by slot.
    pub fn bind(&mut self, slot: u32, identity: u64) {
        self.bound.retain(|_, v| *v != identity);
        self.bound.insert(slot, identity);
    }

    pub fn bound_identity(&self, slot: u32) -> Option<u64> {
        self.bound.get(&slot).copied()
    }

    /// Every slot currently pinned to a conversation.
    pub fn bindings(&self) -> &HashMap<u32, u64> {
        &self.bound
    }

    /// The swapped file that belongs to `identity`, wherever it was saved from.
    pub fn swapped_for(&self, identity: u64) -> Option<(u32, String)> {
        self.swapped
            .iter()
            .find(|(_, s)| s.identity == Some(identity))
            .map(|(slot, s)| (*slot, s.filename.clone()))
    }

    /// Pick the slot this conversation should use.
    ///
    /// 1. the slot it is already bound to, if that slot is still idle;
    /// 2. any idle slot that is not bound to a *different* conversation;
    /// 3. otherwise the coldest idle slot, whose binding is then replaced.
    ///
    /// Returns `None` when every slot is busy, in which case the proxy leaves
    /// the choice to llama-server rather than fighting the scheduler.
    pub fn choose_slot(&self, slots: &[SlotInfo], identity: u64) -> Option<u32> {
        if let Some((slot, _)) = self.bound.iter().find(|(_, v)| **v == identity) {
            let slot = *slot;
            if slots.iter().any(|s| s.id == slot && !s.is_processing) {
                return Some(slot);
            }
        }

        let mut free: Vec<u32> = slots
            .iter()
            .filter(|s| !s.is_processing)
            .filter(|s| match self.bound.get(&s.id) {
                Some(other) => *other == identity,
                None => true,
            })
            .map(|s| s.id)
            .collect();
        free.sort_unstable();
        if let Some(id) = free.first() {
            return Some(*id);
        }

        slots
            .iter()
            .filter(|s| !s.is_processing)
            .max_by_key(|s| {
                self.last_idle
                    .get(&s.id)
                    .map(|t| t.elapsed())
                    .unwrap_or(Duration::MAX)
            })
            .map(|s| s.id)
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
    fn identity_pins_the_same_slot() {
        let mut t = SlotTracker::default();
        let slots = [slot(0, false), slot(1, false)];
        t.observe(&slots);
        let first = t.choose_slot(&slots, 42).unwrap();
        t.bind(first, 42);
        assert_eq!(t.choose_slot(&slots, 42), Some(first));
    }

    #[test]
    fn a_second_conversation_gets_a_different_slot() {
        let mut t = SlotTracker::default();
        let slots = [slot(0, false), slot(1, false)];
        t.observe(&slots);
        let a = t.choose_slot(&slots, 1).unwrap();
        t.bind(a, 1);
        let b = t.choose_slot(&slots, 2).unwrap();
        assert_ne!(a, b, "two conversations must not share a slot");
    }

    #[test]
    fn no_slot_is_chosen_when_every_slot_is_busy() {
        let t = SlotTracker::default();
        let slots = [slot(0, true), slot(1, true)];
        assert_eq!(t.choose_slot(&slots, 7), None);
    }

    #[test]
    fn a_swapped_file_is_found_by_identity_not_by_slot() {
        let mut t = SlotTracker::default();
        t.observe(&[slot(0, false)]);
        t.bind(0, 99);
        t.mark_swapped(0, Some(99), "slot-0-0000000000000063.kv");
        // The slot id is no longer what identifies the file.
        assert_eq!(
            t.swapped_for(99),
            Some((0, "slot-0-0000000000000063.kv".to_owned()))
        );
        assert_eq!(t.swapped_for(100), None);
        // A restored slot is free again, but the binding was dropped on evict.
        assert!(t.mark_restored(0).is_some());
        assert_eq!(t.bound_identity(0), None);
    }

    #[test]
    fn rebinding_a_slot_releases_the_old_conversation() {
        let mut t = SlotTracker::default();
        t.bind(0, 1);
        t.bind(0, 2);
        assert_eq!(t.bound_identity(0), Some(2));
        let slots = [slot(0, false)];
        // Conversation 1 no longer owns slot 0, so it must be given one by the
        // normal free-slot rules rather than reporting the slot it lost.
        assert_eq!(t.choose_slot(&slots, 1), Some(0));
    }

    #[test]
    fn swapped_slots_are_excluded_until_restored() {
        let mut t = SlotTracker::default();
        t.observe(&[slot(0, false)]);
        t.mark_swapped(0, None, "slot-0.kv");
        assert_eq!(t.coldest_idle(&[slot(0, false)]), None);
        assert!(t.mark_restored(0).is_some());
        assert_eq!(t.coldest_idle(&[slot(0, false)]), Some(0));
    }
}

#[cfg(test)]
mod ipc_tests {
    use super::*;

    /// Reply to every /slots/:id with a fixed body, like a real llama-server.
    async fn mock(status: u16, body: serde_json::Value) -> String {
        use axum::routing::post;
        use axum::Router;
        let app = Router::new().route(
            "/slots/:id",
            post(move || {
                let body = body.clone();
                async move {
                    (
                        axum::http::StatusCode::from_u16(status).unwrap(),
                        axum::Json(body),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    // The exact shape llama.cpp b12844 returns: no "success" key anywhere.
    #[tokio::test]
    async fn save_parses_the_real_llamacpp_reply() {
        let base = mock(
            200,
            serde_json::json!({
                "id_slot": 0, "filename": "q.kv", "n_saved": 14,
                "n_written": 172884, "timings": { "save_ms": 0.361 }
            }),
        )
        .await;
        let out = LlamaClient::for_base(base)
            .save_slot(0, "q.kv")
            .await
            .expect("a 200 reply without 'success' is still a success");
        assert_eq!(
            out,
            SaveOutcome {
                n_saved: 14,
                n_written: 172884
            }
        );
    }

    #[tokio::test]
    async fn erase_and_restore_accept_the_real_shapes() {
        let base = mock(200, serde_json::json!({ "id_slot": 0, "n_erased": 3 })).await;
        LlamaClient::for_base(base)
            .erase_slot(0)
            .await
            .expect("erase should accept the id_slot/n_erased shape");

        let base = mock(
            200,
            serde_json::json!({ "id_slot": 0, "n_restored": 3, "n_read": 37540 }),
        )
        .await;
        LlamaClient::for_base(base)
            .restore_slot(0, "a.kv")
            .await
            .expect("restore should accept the id_slot/n_restored shape");
    }

    #[tokio::test]
    async fn legacy_success_flag_still_works() {
        let base = mock(200, serde_json::json!({ "success": true })).await;
        LlamaClient::for_base(base)
            .erase_slot(1)
            .await
            .expect("legacy success:true must keep working");
    }

    #[tokio::test]
    async fn an_error_body_with_http_200_is_an_error() {
        let base = mock(200, serde_json::json!({ "error": "no slot with this id" })).await;
        let err = LlamaClient::for_base(base).erase_slot(7).await.unwrap_err();
        assert!(format!("{err}").contains("no slot"), "got: {err}");
    }

    #[tokio::test]
    async fn http_500_is_an_error() {
        let base = mock(500, serde_json::json!({ "id_slot": 0 })).await;
        assert!(LlamaClient::for_base(base)
            .restore_slot(0, "a.kv")
            .await
            .is_err());
    }
}
