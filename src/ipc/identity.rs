//! Conversation identity.
//!
//! llama-server's slot ids are *worker slots*, not conversations. After a slot
//! is erased and the next request arrives, the same `id` serves a different
//! conversation, and the daemon cannot see that reassignment in `/slots`
//! (which reports `n_prompt_tokens` but never the prompt itself). Restoring a
//! saved KV file by slot id alone can therefore hand conversation A's cache to
//! conversation B - a silent, wrong-context failure rather than a crash.
//!
//! The identity here is a stable 64-bit hash of the request's prompt prefix.
//! It names the swap file (`slot-<id>-<identity>.kv`) and lets a restore prove
//! which conversation the file belongs to.
//!
//! The prefix is deliberately capped: two conversations with the same opening
//! few kilobytes are almost certainly the same conversation, and hashing a
//! 32K-token prompt on every request would cost more than the restore saves.

/// Bytes of prompt text that take part in the identity.
pub const PREFIX_BYTES: usize = 4096;

/// FNV-1a, 64-bit. Chosen because it needs no dependency and is stable across
/// runs and machines - `DefaultHasher` is explicitly not (its seed is random
/// per process, which would make saved files unmatchable after a restart).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The text a request is "about": the `prompt` of a `/completion`, or the
/// concatenated roles and contents of a `/v1/chat/completions` `messages`
/// array. Anything else returns `None`, and the caller falls back to
/// slot-only behaviour.
pub fn canonical_text(body: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    if let Some(prompt) = value.get("prompt").and_then(|p| p.as_str()) {
        return Some(prompt.to_owned());
    }
    if let Some(messages) = value.get("messages").and_then(|m| m.as_array()) {
        let mut out = String::new();
        for message in messages {
            let role = message.get("role").and_then(|r| r.as_str()).unwrap_or("");
            let content = message
                .get("content")
                .and_then(|c| c.as_str())
                .unwrap_or("");
            out.push_str(role);
            out.push('\u{1}');
            out.push_str(content);
            out.push('\u{2}');
            if out.len() >= PREFIX_BYTES * 4 {
                break;
            }
        }
        if !out.is_empty() {
            return Some(out);
        }
    }
    None
}

/// Identity of the conversation a request belongs to, or `None` when the body
/// carries no prompt (control endpoints, `/health`, embeddings, ...).
pub fn identity_of(body: &[u8]) -> Option<u64> {
    let text = canonical_text(body)?;
    if text.is_empty() {
        return None;
    }
    let bytes = text.as_bytes();
    let prefix = &bytes[..bytes.len().min(PREFIX_BYTES)];
    Some(fnv1a64(prefix))
}

/// File name for a swapped slot, carrying the identity so a restore can prove
/// which conversation it belongs to.
pub fn swap_filename(slot: u32, identity: Option<u64>) -> String {
    match identity {
        Some(id) => format!("slot-{slot}-{id:016x}.kv"),
        None => format!("slot-{slot}.kv"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_prompt_same_identity() {
        let body = br#"{"prompt":"The quick brown fox"}"#;
        assert_eq!(identity_of(body), identity_of(body));
    }

    #[test]
    fn different_prompts_differ() {
        let a = identity_of(br#"{"prompt":"The quick brown fox"}"#);
        let b = identity_of(br#"{"prompt":"A different question entirely"}"#);
        assert!(a.is_some() && b.is_some());
        assert_ne!(a, b);
    }

    #[test]
    fn sampling_parameters_do_not_change_identity() {
        let a = br#"{"messages":[{"role":"system","content":"be terse"},{"role":"user","content":"hi"}]}"#;
        let b = br#"{"messages":[{"role":"system","content":"be terse"},{"role":"user","content":"hi"}],"temperature":0.9}"#;
        assert_eq!(identity_of(a), identity_of(b));
    }

    #[test]
    fn a_different_chat_differs() {
        let a = br#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let b = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        assert_ne!(identity_of(a), identity_of(b));
    }

    #[test]
    fn no_prompt_no_identity() {
        assert_eq!(identity_of(br#"{"prompt": null}"#), None);
        assert_eq!(identity_of(br#"{}"#), None);
        assert_eq!(identity_of(b"not json"), None);
    }

    #[test]
    fn only_the_prefix_takes_part() {
        let long_a = format!("{{\"prompt\":\"{}AAAA\"}}", "x".repeat(PREFIX_BYTES));
        let long_b = format!("{{\"prompt\":\"{}BBBB\"}}", "x".repeat(PREFIX_BYTES));
        assert_eq!(
            identity_of(long_a.as_bytes()),
            identity_of(long_b.as_bytes())
        );
    }

    #[test]
    fn filenames_carry_the_identity() {
        assert_eq!(swap_filename(0, Some(0xab)), "slot-0-00000000000000ab.kv");
        assert_eq!(swap_filename(2, None), "slot-2.kv");
    }
}
