//! Transparent reverse proxy in front of llama-server.
//!
//! This is what makes eviction safe in the MVP: llama-server does not
//! restore slots on its own, so clients talk to the proxy; before every
//! forwarded request, any swapped-out slot is restored so the model
//! continues from the saved KV cache instead of a cold re-prefill.
//!
//! Control endpoints (not forwarded):
//! - GET  /__kvswapd/status   → swap state + counters
//! - POST /__kvswapd/restore  → {"slot": N} force-restore

use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, info, warn};

use crate::daemon::Stats;
use crate::error::Result;
use crate::ipc::identity;
use crate::ipc::llama_ipc::{LlamaClient, SlotTracker};

/// Headers that must not be copied between client and upstream.
const HOP_BY_HOP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    // re-computed per hop
    "host",
    "content-length",
];

pub struct ProxyState {
    pub upstream: String,
    pub client: LlamaClient,
    pub tracker: Arc<Mutex<SlotTracker>>,
    pub stats: Arc<Stats>,
    /// One lock per conversation: the second request for a conversation that is
    /// already being restored waits for that restore instead of issuing its
    /// own. Without it two concurrent requests both see the slot swapped and
    /// both call `action=restore`, wasting I/O and racing the engine.
    pub restore_locks: Mutex<std::collections::HashMap<u64, Arc<tokio::sync::Mutex<()>>>>,
}

impl ProxyState {
    fn restore_lock(&self, identity: u64) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self.restore_locks.lock().unwrap();
        Arc::clone(
            locks
                .entry(identity)
                .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(()))),
        )
    }
}

pub async fn serve(listen: SocketAddr, state: ProxyState) -> Result<()> {
    let state = Arc::new(state);
    let app = Router::new()
        .route("/__kvswapd/status", get(status_handler))
        .route("/__kvswapd/restore", post(manual_restore))
        .fallback(proxy_all)
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(listen).await?;
    info!(%listen, "kvswapd proxy listening (point clients here)");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn status_handler(State(st): State<Arc<ProxyState>>) -> Json<serde_json::Value> {
    let tracker = st.tracker.lock().unwrap();
    let swapped: Vec<serde_json::Value> = tracker
        .swapped()
        .iter()
        .map(|(id, s)| {
            json!({
                "slot": id,
                "filename": s.filename,
                "swapped_secs_ago": s.swapped_at.elapsed().as_secs(),
            })
        })
        .collect();
    let bindings: Vec<serde_json::Value> = tracker
        .bindings()
        .iter()
        .map(|(slot, identity)| json!({ "slot": slot, "identity": format!("{identity:016x}") }))
        .collect();
    Json(json!({
        "upstream": st.upstream,
        "swapped": swapped,
        "bindings": bindings,
        "stats": st.stats.snapshot(),
    }))
}

#[derive(Deserialize)]
struct RestoreRequest {
    slot: u32,
}

async fn manual_restore(
    State(st): State<Arc<ProxyState>>,
    Json(req): Json<RestoreRequest>,
) -> Response {
    let filename = st
        .tracker
        .lock()
        .unwrap()
        .swapped()
        .get(&req.slot)
        .map(|s| s.filename.clone());
    let Some(filename) = filename else {
        return (
            StatusCode::NOT_FOUND,
            format!("slot {} is not swapped out", req.slot),
        )
            .into_response();
    };
    match st.client.restore_slot(req.slot, &filename).await {
        Ok(()) => {
            st.tracker.lock().unwrap().mark_restored(req.slot);
            Json(json!({ "restored": req.slot })).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")).into_response(),
    }
}

#[axum::debug_handler]
async fn proxy_all(
    State(st): State<Arc<ProxyState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // 1. Pin the request to a slot and restore *that* conversation's KV.
    //
    // Restoring every swapped slot (the old behaviour) is correct but makes
    // each request pay for every other conversation, and it cannot tell whose
    // file is whose - a slot id is a worker slot, not a conversation. The
    // identity is a hash of the prompt prefix, so the file can be matched to
    // the requester.
    let mut forward_body = body.clone();
    let mut pinned = false;
    let identity = identity::identity_of(&body);

    if let Some(ident) = identity {
        let chosen = match st.client.slots().await {
            Ok(slots) => st.tracker.lock().unwrap().choose_slot(&slots, ident),
            Err(e) => {
                debug!(error = %e, "slots lookup failed; leaving slot choice to llama-server");
                None
            }
        };

        if let Some(slot) = chosen {
            // Single-flight: the first request for this conversation performs
            // the restore, any concurrent one waits and then finds nothing to
            // do (the swapped record is gone).
            let lock = st.restore_lock(ident);
            let _guard = lock.lock().await;

            // Only this conversation's file, and only if one exists.
            let swapped = st.tracker.lock().unwrap().swapped_for(ident);
            if let Some((from_slot, filename)) = swapped {
                let t0 = Instant::now();
                match st.client.restore_slot(slot, &filename).await {
                    Ok(()) => {
                        st.tracker.lock().unwrap().mark_restored(from_slot);
                        let elapsed = t0.elapsed();
                        st.stats.record_restore(elapsed);
                        info!(
                            slot,
                            from_slot,
                            elapsed_ms = elapsed.as_millis() as u64,
                            "restored this conversation's slot before forward"
                        );
                    }
                    Err(e) => {
                        st.stats.restore_failed.fetch_add(1, Ordering::Relaxed);
                        warn!(
                            slot,
                            error = %e,
                            "restore failed; llama-server will re-prefill from scratch"
                        );
                    }
                }
            }

            if let Some(body) = inject_id_slot(&body, slot) {
                forward_body = Bytes::from(body);
            }
            st.tracker.lock().unwrap().bind(slot, ident);
            pinned = true;
        }
    }

    // 2. Fallback: no identity (health checks, embeddings, a client that talks
    // to llama-server directly) - restore everything swapped, as before.
    if !pinned {
        let swapped = st.tracker.lock().unwrap().swapped_ids();
        for (id, filename) in swapped {
            let t0 = Instant::now();
            match st.client.restore_slot(id, &filename).await {
                Ok(()) => {
                    st.tracker.lock().unwrap().mark_restored(id);
                    let elapsed = t0.elapsed();
                    st.stats.record_restore(elapsed);
                    info!(
                        slot = id,
                        elapsed_ms = elapsed.as_millis() as u64,
                        "restored slot before forward (no identity)"
                    );
                }
                Err(e) => {
                    st.stats.restore_failed.fetch_add(1, Ordering::Relaxed);
                    warn!(
                        slot = id,
                        error = %e,
                        "restore failed; llama-server will re-prefill from scratch"
                    );
                }
            }
        }
    }

    // 2. Forward to llama-server, streaming the response back.
    let path = uri
        .path_and_query()
        .map(|p| p.as_str().to_owned())
        .unwrap_or_else(|| "/".to_owned());
    let url = format!("{}{}", st.upstream.trim_end_matches('/'), path);

    let mut out = st.client.http().request(method, &url);
    for (name, value) in headers.iter() {
        if HOP_BY_HOP.contains(&name.as_str()) {
            continue;
        }
        out = out.header(name.clone(), value.clone());
    }

    let upstream = match out.body(forward_body).send().await {
        Ok(resp) => resp,
        Err(e) => return (StatusCode::BAD_GATEWAY, format!("upstream error: {e}")).into_response(),
    };

    let mut resp_headers = HeaderMap::new();
    for (name, value) in upstream.headers().iter() {
        if HOP_BY_HOP.contains(&name.as_str()) {
            continue;
        }
        resp_headers.insert(name.clone(), value.clone());
    }

    let mut builder = Response::builder().status(upstream.status());
    if let Some(h) = builder.headers_mut() {
        h.extend(resp_headers);
    }
    match builder.body(Body::from_stream(upstream.bytes_stream())) {
        Ok(resp) => resp,
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("response build: {e}"),
        )
            .into_response(),
    }
}

/// Pin the request to `slot`. llama-server honours `id_slot` on `/completion`
/// and `/v1/chat/completions`, which is what lets the daemon restore exactly
/// one conversation instead of all of them. Returns `None` for bodies that are
/// not JSON objects, so the caller keeps the original bytes untouched.
fn inject_id_slot(body: &[u8], slot: u32) -> Option<Vec<u8>> {
    let mut value: serde_json::Value = serde_json::from_slice(body).ok()?;
    value
        .as_object_mut()?
        .insert("id_slot".to_owned(), serde_json::json!(slot));
    serde_json::to_vec(&value).ok()
}

#[cfg(test)]
mod tests {
    use super::inject_id_slot;

    #[test]
    fn pins_the_request_to_one_slot_and_keeps_the_rest() {
        let out = inject_id_slot(br#"{"prompt":"hi","n_predict":4}"#, 2).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["id_slot"], 2);
        assert_eq!(v["n_predict"], 4);
        assert_eq!(v["prompt"], "hi");
    }

    #[test]
    fn overwrites_a_client_supplied_slot() {
        let out = inject_id_slot(br#"{"prompt":"hi","id_slot":9}"#, 1).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["id_slot"], 1);
    }

    #[test]
    fn leaves_non_json_bodies_alone() {
        assert!(inject_id_slot(b"not json", 0).is_none());
        assert!(inject_id_slot(b"[1,2,3]", 0).is_none());
    }
}
