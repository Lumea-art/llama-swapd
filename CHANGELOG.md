# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-29

First public cut. This is a **policy layer**: it moves llama.cpp's KV state
with the engine's public slot API and stock Linux interfaces, and changes
neither llama.cpp nor the kernel.

### Added

- **PSI watcher** (`psi-test`): kernel trigger via `poll()` on
  `/proc/pressure/memory` (or a cgroup's `memory.pressure`), with a 200 ms
  sampling fallback when triggers are unavailable without root.
- **llama-server slot client**: save / erase / restore through
  `POST /slots/<id>?action=...`, plus a slot idleness tracker used as the LRU
  basis.
- **Restore-before-forward proxy** on `127.0.0.1:8081` with
  `/__kvswapd/status` and `/__kvswapd/restore`.
- **Block manager**: generational LRU over slots, with file and raw-zram swap
  backends behind a `SwapBackend` trait.
- **`bench-dummy`**: block-level round-trip harness (no model required) that
  also proves `MADV_DONTNEED` really drops pages and that a backend returns the
  bytes it took.
- **`tools/bench.sh`** for one running server, and **`tools/bench_matrix.sh`**
  for the control matrix (KV-precision arms, median repeats).
- **`tools/setup_zram.sh`** and **`tools/tune_memory.sh`** for provisioning and
  for reporting THP / zram / PSI state.
- **`docs/PAPER_NOTES.md`**: the verified mzCache citation, what that paper does,
  and the boundary between its mechanism and this project's policy layer.

### Measured

x86 CPU-only, Qwen2.5-0.5B-Instruct Q4_K_M, 8192 ctx, 4 threads, ~1500-token
prompt, median of three runs per arm (`docs/bench.md` §3b):

| arm | KV file MB | cold re-prefill | restore | next request | speedup |
|---|---|---|---|---|---|
| none (fp16 KV) | 23.6 | 8.19 s | 5.9 ms | 0.177 s | 47.9x |
| q8_0 | 12.5 | 15.37 s | 5.1 ms | 0.213 s | 72.6x |
| q4_0 | 6.6 | 19.92 s | 4.0 ms | 0.253 s | 73.8x |

KV quantization is **not** a substitute for swapping: it cut the KV file by
47% / 72% but made prefill slower (9.18 s -> 15.50 s -> 19.19 s). The ordering
held in all three runs, including a reversed-order run, so it is an arm effect
rather than warm-up noise.

### Known limits

- Slot granularity only; partial-KV eviction needs an injected shim (V2).
- The numbers above are x86 with a 0.5B model and do not transfer to edge
  boards; restore was measured with a warm page cache.
- The cgroup memory-pressure arm (`MemoryHigh`/`MemoryMax` sandbox) has not been
  recorded yet: it needs root.

[0.1.0]: https://github.com/Lumea-art/llama-swapd/releases/tag/v0.1.0
