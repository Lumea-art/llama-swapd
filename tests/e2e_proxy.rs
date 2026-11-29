//! End-to-end test of the daemon's own pipeline: a real proxy process, the
//! real SlotTracker, the real LlamaClient and real HTTP, against an upstream
//! that speaks llama-server's wire protocol.
//!
//! The upstream is a mock rather than llama.cpp itself because CI has no model;
//! every shape it returns was captured from llama.cpp b12844 first (see
//! `ipc_tests` for those recorded bodies). What is *not* mocked is the part
//! this change is about: request parsing, identity hashing, slot choice,
//! `id_slot` pinning, restore targeting and single-flight.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use llama_swapd::config::LlamaConfig;
use llama_swapd::daemon::Stats;
use llama_swapd::ipc::identity;
use llama_swapd::ipc::llama_ipc::{LlamaClient, SlotTracker};
use llama_swapd::ipc::proxy::{self, ProxyState};

#[derive(Debug, Clone)]
struct Rec {
    path: String,
    action: Option<String>,
    body: Value,
}

#[derive(Clone, Default)]
struct Upstream {
    seen: Arc<Mutex<Vec<Rec>>>,
    restore_delay_ms: u64,
}

impl Upstream {
    fn records(&self) -> Vec<Rec> {
        self.seen.lock().unwrap().clone()
    }
    fn count(&self, action: &str) -> usize {
        self.records()
            .iter()
            .filter(|r| r.action.as_deref() == Some(action))
            .count()
    }
    fn completions(&self) -> Vec<Value> {
        self.records()
            .into_iter()
            .filter(|r| r.path == "/completion")
            .map(|r| r.body)
            .collect()
    }
}

async fn slots() -> Json<Value> {
    Json(json!([
        { "id": 0, "n_ctx": 4096, "is_processing": false },
        { "id": 1, "n_ctx": 4096, "is_processing": false }
    ]))
}

async fn completion(State(up): State<Upstream>, Json(body): Json<Value>) -> Json<Value> {
    up.seen.lock().unwrap().push(Rec {
        path: "/completion".into(),
        action: None,
        body,
    });
    Json(json!({ "content": "ok", "id_slot": 0 }))
}

async fn slot_action(
    State(up): State<Upstream>,
    Path(id): Path<u32>,
    Query(q): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let action = q.get("action").cloned().unwrap_or_default();
    if action == "restore" && up.restore_delay_ms > 0 {
        tokio::time::sleep(Duration::from_millis(up.restore_delay_ms)).await;
    }
    up.seen.lock().unwrap().push(Rec {
        path: format!("/slots/{id}"),
        action: Some(action),
        body,
    });
    Json(json!({ "id_slot": id, "n_saved": 1, "n_written": 16, "n_erased": 1, "n_restored": 1 }))
}

/// Start a mock llama-server and return its port.
async fn start_upstream(up: Upstream) -> u16 {
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/slots", get(slots))
        .route("/completion", post(completion))
        .route("/slots/:id", post(slot_action))
        .with_state(up);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    port
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Start the real proxy against `upstream_port`, returning its port and the
/// tracker it uses (so a test can mark a slot as swapped).
async fn start_proxy(upstream_port: u16) -> (u16, Arc<Mutex<SlotTracker>>) {
    let cfg = LlamaConfig {
        host: "127.0.0.1".into(),
        port: upstream_port,
        ..LlamaConfig::default()
    };
    let client = LlamaClient::new(&cfg).unwrap();
    let tracker = Arc::new(Mutex::new(SlotTracker::default()));
    let state = ProxyState {
        upstream: client.base().to_owned(),
        client,
        tracker: Arc::clone(&tracker),
        stats: Arc::new(Stats::default()),
        restore_locks: Mutex::new(HashMap::new()),
    };
    let port = free_port();
    let addr: std::net::SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    tokio::spawn(async move {
        let _ = proxy::serve(addr, state).await;
    });
    // Wait for the listener.
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    (port, tracker)
}

fn prompt_body(text: &str) -> Value {
    json!({ "prompt": text, "n_predict": 2 })
}

/// Loopback only: a proxy in the environment would send these to the proxy and
/// every assertion would be testing the proxy instead of the daemon.
fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

async fn post_completion(proxy_port: u16, body: &Value) -> reqwest::Response {
    client()
        .post(format!("http://127.0.0.1:{proxy_port}/completion"))
        .json(body)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn two_conversations_are_pinned_to_different_slots() {
    let up = Upstream::default();
    let upstream_port = start_upstream(up.clone()).await;
    let (proxy_port, _tracker) = start_proxy(upstream_port).await;

    post_completion(proxy_port, &prompt_body("conversation A about PSI")).await;
    post_completion(proxy_port, &prompt_body("conversation B about zram")).await;

    let completions = up.completions();
    assert_eq!(completions.len(), 2, "both requests must reach upstream");
    let a = completions[0]["id_slot"].as_u64().expect("id_slot pinned");
    let b = completions[1]["id_slot"].as_u64().expect("id_slot pinned");
    assert_ne!(a, b, "two conversations must not share a slot");
}

#[tokio::test]
async fn a_swapped_conversation_is_restored_into_its_own_slot() {
    let up = Upstream::default();
    let upstream_port = start_upstream(up.clone()).await;
    let (proxy_port, tracker) = start_proxy(upstream_port).await;

    let body = prompt_body("a conversation that gets evicted");
    let ident = identity::identity_of(serde_json::to_vec(&body).unwrap().as_slice()).unwrap();

    // Pin it once, then pretend the evictor swapped it out.
    post_completion(proxy_port, &body).await;
    let filename = identity::swap_filename(0, Some(ident));
    tracker
        .lock()
        .unwrap()
        .mark_swapped(0, Some(ident), &filename);
    assert_eq!(up.count("restore"), 0);

    // The same conversation comes back: exactly one restore, of its own file.
    let resp = post_completion(proxy_port, &body).await;
    assert!(resp.status().is_success());

    let restores: Vec<Rec> = up
        .records()
        .into_iter()
        .filter(|r| r.action.as_deref() == Some("restore"))
        .collect();
    assert_eq!(restores.len(), 1, "exactly one restore for one request");
    assert_eq!(restores[0].body["filename"], serde_json::json!(filename));
}

#[tokio::test]
async fn concurrent_requests_for_one_conversation_restore_only_once() {
    let up = Upstream {
        restore_delay_ms: 150,
        ..Upstream::default()
    };
    let upstream_port = start_upstream(up.clone()).await;
    let (proxy_port, tracker) = start_proxy(upstream_port).await;

    let body = prompt_body("a hot conversation restored under load");
    let ident = identity::identity_of(serde_json::to_vec(&body).unwrap().as_slice()).unwrap();
    post_completion(proxy_port, &body).await;
    let filename = identity::swap_filename(0, Some(ident));
    tracker
        .lock()
        .unwrap()
        .mark_swapped(0, Some(ident), &filename);

    // Fire both before either can finish: single-flight must collapse them.
    let (r1, r2) = tokio::join!(
        post_completion(proxy_port, &body),
        post_completion(proxy_port, &body)
    );
    assert!(r1.status().is_success() && r2.status().is_success());

    assert_eq!(
        up.count("restore"),
        1,
        "two concurrent requests must not both restore the same conversation"
    );
}

#[tokio::test]
async fn a_request_without_a_prompt_falls_back_to_restore_all() {
    let up = Upstream::default();
    let upstream_port = start_upstream(up.clone()).await;
    let (proxy_port, tracker) = start_proxy(upstream_port).await;

    // A slot swapped for an unknown conversation, then a /health-style request
    // that carries no prompt.
    tracker.lock().unwrap().mark_swapped(1, None, "slot-1.kv");

    let resp = client()
        .post(format!("http://127.0.0.1:{proxy_port}/completion"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert!(resp.status().is_success());
    assert_eq!(
        up.count("restore"),
        1,
        "a request without an identity keeps the old restore-everything path"
    );
}
