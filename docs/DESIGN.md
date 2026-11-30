# llama-swapd design

*An on-device KV-cache swap daemon for llama.cpp on memory-constrained edge devices.*

## 1. Goals and non-goals

**Goals**

- Extend usable context length on 2–8 GB edge devices by moving cold KV state out of DRAM into compressed RAM (zram) or SSD.
- Recover from eviction faster than a cold re-prefill (the whole point): restore must beat re-prefill by a large, measurable factor.
- Zero changes to llama.cpp and zero changes to the kernel. Stock interfaces only: PSI, zram, madvise/mlock, and llama-server's public slot API.
- Mechanism vs policy: the engine stays a dumb engine; placement/eviction policy lives in the daemon and is tunable per device.

**Non-goals**

- Multi-node KV sharing or a distributed cache (that is LMCache's niche).
- Supporting engines other than llama.cpp in the MVP (the slot API is llama.cpp-specific; the block manager/backends are not).
- Improving *throughput* under heavy concurrency — this project targets latency (TTFT) and capacity under conversational, bursty workloads.

## 2. Background

- **mzCache** (academic work on KV swap for unified-memory edge devices) demonstrates the win: swapping cold KV units instead of recomputing yields 2.1–5.5× TTFT improvements. No public code exists; llama-swapd is the engineering artifact of the same idea, on the llama.cpp stack.
- **llama.cpp** already ships the perfect MVP primitive: `--slot-save-path` plus `POST /slots/{id}?action=save|restore|erase`. Upstream declined auto-persisting slot state ([#17107](https://github.com/ggml-org/llama.cpp/issues/17107), closed as not planned) — deliberately leaving *mechanism vs policy* to the outside, which is exactly the sidecar's seat.
- **LMCache** occupies KV offload for the vLLM ecosystem (multi-node, cross-instance). Complementary, not competing.

## 3. Architecture

```text
  psi thread (blocking)              slots poller (async)
         │                                  │
         │  PSI snapshot                    │  idle timestamps (LRU basis)
         ▼                                  ▼
  evictor task ◀────────────────── SlotTracker ──────────────────┐
         │  pick coldest idle slot                              │
         │  save → erase via HTTP                               │
         ▼                                                      │
  llama-server ── slot files ──▶ zram fs / SSD                  │
                                                                │
  client ──▶ restore proxy ── restore swapped slots ──▶ llama-server
                (before forwarding any request)
```

Components (see `src/`):

| Module | Role |
|---|---|
| `psi/` | PSI watcher: kernel trigger + `poll()` (preferred), periodic sampling (fallback) |
| `ipc/llama_ipc` | llama-server HTTP client; slot save/restore/erase; slot idleness tracker |
| `daemon` | runtime wiring: psi thread → evictor task → proxy; counters |
| `ipc/proxy` | reverse proxy; restore-before-forward; `/__kvswapd/status`, `/__kvswapd/restore` |
| `block/` | generational LRU block manager (mechanism vs policy: decides *what*, not *how*) |
| `swap/` | `SwapBackend` trait; file backend (per-object files) and raw-zram backend (pread/pwrite + bump allocator) |
| `advise/` | madvise/mlock wrappers with semantics spelled out |
| `restore/` | async restore worker pool for block mode (V2) and the benchmark |
| `bench.rs` | `bench-dummy`: round-trip validation without a model |

## 4. MVP pipeline (slot granularity)

**Eviction** (pressure event):

1. PSI trigger fires (or sampling threshold is crossed).
2. Evictor asks `SlotTracker` for the coldest **idle** slot (never a slot that is mid-inference; cooldown prevents eviction storms).
3. `POST /slots/{id}?action=save {"filename": "slot-{id}.kv"}` — llama-server writes the KV dump itself; if the file lands on the zram-backed mount, it is compressed into RAM by the kernel with zero userspace copies.
4. `POST /slots/{id}?action=erase` — resident KV freed. (If a build lacks `erase`, the saved copy stays consistent — restore overwrites slot state wholesale — but memory is not freed; we log loudly.)
5. `SlotTracker` marks the slot swapped.

**Restore** (request arrives at the proxy):

1. Proxy sees swapped slots exist.
2. For each: `POST /slots/{id}?action=restore` (usually 0–1 slots). Timed and counted for the status endpoint.
3. Forward the request. llama-server's prompt-cache matching continues the conversation from the restored prefix.

Why a proxy at all? llama-server does not restore anything on its own; without an interception point the client would silently get a cold re-prefill. A localhost reverse proxy keeps llama.cpp untouched and the client untouched.

## 5. Key design decisions

### 5.1 PSI as the pressure signal

Memory pressure is bursty; sampling `MemAvailable` either overreacts or reacts late. PSI (`/proc/pressure/memory`, Linux ≥ 4.20) reports *stall time* — how much wall time tasks spent waiting on memory — with µs resolution, and since 5.2 supports **triggers**: write `some <stall_us> <window_us>`, then block in `poll()` (POLLPRI). Zero CPU cost until the kernel says "tasks stalled ≥ X µs within a Y µs window".

Constraints we code around:

- Registering a trigger **requires root** (the write to the procfile needs privileges). Non-root: llama-swapd opens the file read-only and falls back to sampling `some avg10` every 200 ms against a configurable threshold — same behavior, coarser reaction time.
- Kernel-enforced window bounds vary by version; an `EINVAL` on registration automatically drops us to sampling rather than failing the daemon.

### 5.2 Why slot granularity first

- It works through llama-server's **public HTTP API**: no source hooking, no version churn against `llama_kv_cache` internals (which are refactored frequently).
- It is the correct V1 granularity for the dominant edge pattern: one or few conversations, one long-context slot to protect.
- Block granularity is *impossible* from a pure sidecar — see §5.4 — and needs the V2 shim (§6). Slot mode ships value in week 2; block mode is a V2 with a hard prerequisite.

### 5.3 Storage: zram, two ways

- **zram-backed filesystem (MVP default)** — `tools/setup_zram.sh` creates a *dedicated* zram device, formats it ext4 (no journal: the device is RAM; a journal would only waste memory) and mounts it at `/var/cache/kvswapd`. llama-server writes slot files there; the kernel compresses pages (lz4 recommended: best throughput; zstd only with spare CPU). This is the cleanest zero-extra-copy path: one `write()` from llama-server into kernel-compressed RAM.
- **Raw zram device (benchmark / V2)** — `ZramBackend` pread/pwrite's into a dedicated device with a page-aligned bump allocator + free list; capacity read from sysfs `disksize`. Never share a device with system swap (`swapon`) — that would corrupt swap.
- Sizing: 1.5–2× physical RAM is a conservative starting point at ~2:1 expected compression; real KV ratios must be measured (§7) because KV data is high-dimensional float and may compress worse than text.

### 5.4 Memory semantics — three corrections to the naive design

These are the points most often gotten wrong (they were wrong in this project's own first sketch):

1. **`MADV_DONTNEED` on anonymous private memory does not preserve data.** It drops the pages; the next access faults in **zero** pages. There is no "fault it back from zram" — anonymous memory has no backing store. Therefore *restore = copy back from the swap backend* (`restore/async_restore.rs`), and swap-out must happen **before** the advise. The fault-back story only works for **file-backed** mappings, which is the V2 staging design (§6).
2. **A sidecar cannot `madvise` another process's address space.** There is no cross-process madvise syscall; `process_vm_readv/writev` can move bytes but cannot drop another process's pages. Hence block-granular eviction requires an injected agent inside llama-server (§6) — the MVP's slot API path is the only zero-injection route.
3. **mmap to zram is not zero-copy.** Mapping a block device and copying into it is still a copy (through the block device's page cache). The actually-zero-copy paths are: llama-server writing slot files onto a zram-backed fs (one `write()`, kernel compresses), and — in V2 — GPU/UMA access to restored pages without a CPU bounce buffer.

### 5.5 Restore cost model (why batching matters)

Per-token restore is dominated by fixed costs (syscall/fault/IO round-trip); per-chunk restore amortizes them. mzCache's numbers (2.1–5.5× TTFT) assume **bulk restore** of a whole swapped unit, not page-at-a-time. Consequences:

- Restore always operates on whole slots (MVP) or whole block runs (V2), never single pages.
- On UMA devices (Jetson), every fault is one unified-memory access; batch the reads, and keep the *active* window resident (`restore.mlock` protects it) while only the cold tail is swapped.

### 5.6 The restore proxy

Trade-offs accepted in the MVP:

- We restore **all** swapped slots before forwarding, because the proxy cannot know which slot the server's scheduler will pick. With ≤2 slots on an edge device this is fine; a slot-prediction heuristic is a possible refinement.
- The proxy buffers request bodies (LLM requests are small JSON) and streams responses (SSE passes through untouched — `transfer-encoding` and `content-length` are stripped per hop).
- llama-server's `/slots` response does not expose last-use time; the daemon builds its own LRU view by polling `/slots` (default 2 s) and tracking processing→idle transitions.

### 5.7 Tuning playbook — THP, zram algorithms, madvise combinations

The tuning surface is small but easy to get wrong; `tools/tune_memory.sh`
reports and applies it, `bench-dummy --thp` measures the interaction, and
`docs/bench.md` records the numbers.

**THP (transparent huge pages).** THP is both friend and enemy for a swap
daemon:

- *Enemy:* reclaim granularity becomes 2 MiB. `MADV_DONTNEED` over part of a
  huge page forces the kernel to split it (a soft-latency spike, precisely
  what a daemon trying to keep tail latency flat should avoid), and
  khugepaged later re-collapses the freshly re-faulted zero pages of an
  evicted region — spending memory and CPU on pages we deliberately dropped.
- *Friend:* the restored hot working window benefits from 2 MiB pages
  (fewer TLB misses on the attention hot path).

Policy: run the system with `THP=madvise` (never `always`), and steer per
region — `MADV_NOHUGEPAGE` on cold/evictable regions for precise 4 KiB
reclaim, `MADV_HUGEPAGE` on the protected active window. `THP=never` is the
most conservative fallback (no khugepaged interference at all, no TLB
benefit); `tools/tune_memory.sh report` picks between the two based on
measured workload. Explicit THP modes need PMD-aligned (2 MiB) ranges —
`bench-dummy` aligns its buffer accordingly when `--thp` is used.

**zram algorithm selection.** lz4 is the default (best decompression
throughput, which is what restore latency feels); zstd only when cores are
idle and compressed footprint is the binding constraint. KV data is
high-dimensional float and may compress far worse than text — measure per
model (docs/bench.md §4) before sizing, and re-measure after llama.cpp
quantization changes. Note a device can host several zram devices with
different algorithms (`zramctl -f`); keep one per tier if you profile.

**madvise/mlock combination matrix.**

| Call | Semantics | Use in kvswapd | Trap |
|---|---|---|---|
| `MADV_DONTNEED` | drop resident pages now (anon → zeros on next access) | deterministic eviction, after data is saved | anon data does NOT fault back; THP split cost |
| `MADV_FREE` | lazily freeable; reads keep returning old data until pressure | **not used** — "freed" memory may never come back | fake-release semantics mislead accounting |
| `MADV_WILLNEED` | prefetch (meaningful for file-backed ranges) | V2 restore pre-warm of the staging mapping | no-op on anonymous memory |
| `MADV_HUGEPAGE` / `MADV_NOHUGEPAGE` | THP policy for the range | hot window on / cold region off | HUGEPAGE fails (EINVAL) under THP=never |
| `mlock` / `munlock` | pin pages in RAM | protect the active window from our own evictor and kernel reclaim | RLIMIT_MEMLOCK caps; pinned pages defeat swap |

## 6. V2: block granularity via an injected shim

**Status: prototype implemented** (`kvshim/`, `tools/shim_demo.sh`).

A sidecar cannot `madvise` another process's pages. Loaded with `LD_PRELOAD`,
the shim runs *inside* llama-server, where the call is legal, and hands the
daemon a handle on the KV allocation:

- The interception point is `posix_memalign`, not a ggml symbol. Checked on
  llama.cpp `b12844`: `ggml_backend_buffer_type_alloc_buffer` no longer exists,
  the exported names are `ggml_backend_buft_alloc_buffer`,
  `ggml_backend_alloc_buffer`, `ggml_backend_alloc_ctx_tensors` and
  `ggml_aligned_malloc`, and `libggml-base.so` imports `posix_memalign` -
  which is what `ggml_aligned_malloc` calls. The POSIX signature is stable, so
  interposing it survives ggml renaming its own wrappers.
- Every aligned allocation >= 4 MiB is recorded; the list is served on a Unix
  socket (`KVSHIM_SOCK`), and `pageout <index> <offset> <len>` calls
  `madvise(MADV_PAGEOUT)` on that byte range.
- The kernel then owns the rest: pages move to swap/zram, and the engine's next
  read faults them back transparently. There is no custom pager, and no code
  change in llama.cpp.

Measured on llama.cpp `b12844` + Qwen2.5-0.5B Q4_K_M, 8192 ctx (`shim_demo.sh`):

```
tracked allocation 1: 96.0 MiB      <- the KV cache
pageout 32 MiB -> ok paged_out 32772
before: rss=708 MiB swap=0 MiB
after : rss=676 MiB swap=32 MiB     <- pages really moved
completion after pageout: HTTP 200  <- engine faults them back, unaware
```

Measured cost of the fault-in path (`bench.md` §6):

- Paging out up to the entire 96 MiB KV adds **at most ~4 ms** to the next
  request, inside the run-to-run noise. The engine never notices.
- **The feared THP interaction did not appear**: with THP `always` and `never`
  the post-pageout latency was identical within noise, so `MADV_PAGEOUT`
  splitting huge pages does not cancel the restore win measured in §2.

Known limits, before this can be a default path:

1. **It needs configured swap.** Many edge boards ship without it; the zram
   device from `setup_zram.sh` should be made a swap device first.
2. **`MADV_PAGEOUT` is best-effort**: it can return `EAGAIN` for referenced or
   unevictable pages. Callers must verify with `smaps_rollup`/`mincore` rather
   than trust the return code - which is what `shim_demo.sh` does.
3. **The fault-in numbers above are a lower bound**: the test host's swap is a
   VHDX on an SSD, not eMMC.
4. **Choosing which pages to age out is still policy, but it is now
   expressible.** The shim identifies `cache_k_lN` / `cache_v_lN` by
   interposing `ggml_backend_alloc_ctx_tensors_from_buft` (the entry point
   libllama imports) and pages by *position range* across all KV tensors.
   Measured cost is flat: oldest and newest halves of the conversation both
   land within noise of zero (`bench.md` §6). The earlier "upper half of the
   buffer is 10x worse" result did **not** survive tensor-level control - it was
   an address-layout artifact - which is exactly why the policy belongs on
   names and positions rather than on byte offsets.

### The cell primitives

`tier_cells <c0> <c1>` and `drop_cells <c0> <c1>` address the KV pool by cell
(one cell = one position of one layer's K and V), after the daemon sends
`geometry <n_cells>` - `n_ctx` is visible in `/slots`, whereas tensor sizes
alone cannot determine it. Verified against b12844 with `-c 8192 -np 2`:

- `tier_cells 0 2048` moved exactly 23.8 MiB of the 96 MiB pool to swap (48
  tensors, 0 failures), i.e. one quarter, as asked;
- `drop_cells` frees those pages without faulting them back in, which is what a
  slot reassignment needs - restoring the old conversation's pages just to zero
  them is pure waste;
- ranges are rounded in/out at page boundaries because tensors are 64-byte
  aligned, not page aligned.

**Open question: which cells belong to which slot.** Two experiments disagree.
With two populated slots, tiering cells `[0, 2048)` was followed by a slot 1
request that touched nothing (swap delta 0) and a slot 0 request that brought
21 MiB back - suggesting the static partition `slot i = [i*C, (i+1)*C)` with
`C = n_ctx / n_parallel`. But tiering `[4096, 6144)` was followed by a **slot 0**
request that brought 24 MiB back, which that partition does not explain. Until
the mapping is established with a definitive experiment, tiering is only
unambiguous for `-np 1`, where slot 0 owns the whole pool - which is the mode
policy v1 should ship in.

## 7. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| llama.cpp KV/slot API drift | save/restore breaks | MVP only uses the public HTTP API; watch upstream in CI-less manual checks; V2 shim pinned to stable `pos`/`seq_id` concepts |
| GPU racing an evicted region | page faults / hangs | never evict a slot that is processing; V2: inactive-window only + mlock the active window |
| KV compresses worse than 2:1 | less capacity than planned | per-model profiling of lz4/lzo/zstd on real KV dumps → `docs/bench.md`; size zram from measurements, not guesses |
| PSI trigger unavailable (no root, old kernel) | slower reaction | sampling fallback is automatic and always on; document the delta |
| Restore slower than re-prefill for tiny contexts | regression | cooldown + minimum-context guard before evicting (V1.1); never swap short slots |
| Proxy adds latency on the happy path | ~1 ms localhost hop | acceptable; can be bypassed by pointing clients directly at llama-server (then restore is manual) |

## 8. Benchmark plan

Harnesses ship with the code (`docs/bench.md` records results):

1. **`psi-test`** — PSI wake-up latency: fire `stress-ng --vm 1 --vm-bytes 80%`, measure trigger-to-wake (target: < 10 ms in trigger mode).
2. **`bench-dummy`** — MADV_DONTNEED drop verification + backend round-trip MiB/s on file/zram backends (target: round-trip < 5 ms/MB on zram).
3. **`tools/bench.sh`** — on a live server: cold prefill → save → erase → re-prefill vs restore → warm request; report the speedup factor per model/context.

## 9. Roadmap

| Stage | Deliverable | Exit criteria |
|---|---|---|
| Week 1 | PSI watcher + zram provisioning | trigger wake < 10 ms after pressure onset |
| Week 2 | llama-server HTTP integration + `bench.sh` | restore-vs-reprefill factor measured on a real model |
| Week 3 | Block manager + backends + `bench-dummy` | round-trip verified, page drops verified |
| Week 4 | End-to-end: pressure → evict → proxy restore | Jetson Orin, 7B model, 4 GB free, 32K context |
| V2a | Shim prototype: `LD_PRELOAD` + `MADV_PAGEOUT` (`kvshim/`, `tools/shim_demo.sh`) | pages really move to swap; engine keeps serving (**done**) |
| V2b | Policy: which ranges to age out, TTFT-vs-eviction-ratio curve, THP interaction | match mzCache's 2.1–5.5× TTFT band |

## 10. References

- PSI: [Documentation/accounting/psi.rst](https://docs.kernel.org/accounting/psi.html)
- zram: [Documentation/admin-guide/blockdev/zram.rst](https://docs.kernel.org/admin-guide/blockdev/zram.html)
- THP: [Documentation/admin-guide/mm/transhuge.rst](https://docs.kernel.org/admin-guide/mm/transhuge.html)
- llama.cpp server: slots API (`--slot-save-path`, `/slots`), [#17107](https://github.com/ggml-org/llama.cpp/issues/17107)
- mzCache: KV cache swapping for unified-memory edge devices (paper; no public code)
- LMCache: <https://github.com/LMCache/LMCache>
