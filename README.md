# llama-swapd

**An on-device KV-cache swap daemon for [llama.cpp](https://github.com/ggml-org/llama.cpp) on memory-constrained edge devices.**

llama-swapd runs as a sidecar next to `llama-server`. It watches kernel memory-pressure signals (PSI), and when the device comes under pressure it *swaps out* the KV cache of cold conversations to zram or SSD. The zram
tier is **placement, not compression**: measured on a real KV dump, lz4 saves
only 2.4% and zstd ~10% ([docs/bench.md](docs/bench.md) §4), so do not count on
shrinkage from the storage tier. When the next request arrives, it restores the saved state instead of letting the server re-prefill the whole prompt from scratch.

> **Status: work in progress (v0.1.0).** The MVP is slot-granularity: it uses llama-server's public slot save/restore API and touches no llama.cpp code and no kernel code. See [docs/DESIGN.md](docs/DESIGN.md) for the full design and the V2 (block-granularity) plan.

## What this is / what it isn't

**This is a policy layer.** It decides *when* KV state moves, *which* slot moves and
*where* it lands, using llama.cpp's public slot API and stock Linux interfaces (PSI,
zram, and `madvise` on files the daemon itself owns).

**This is not a reimplementation of [mzCache](docs/PAPER_NOTES.md).** That paper gets
its 2.1-5.5x by changing the engine: fine-grained shared KV buffers, restore overlapped
with inference on unified memory, and custom attention kernels. A sidecar cannot
`madvise(2)` or `mmap(MAP_FIXED)` another process's address space, so partial-KV
eviction and overlapped restore are out of reach here by construction.

| | mzCache | llama-swapd (MVP) |
|---|---|---|
| eviction unit | partial KV, fine-grained shared buffers | whole slot (`/slots` save/erase/restore) |
| restore overlapped with inference | yes | no - restore completes before the request is forwarded |
| engine / kernel changes | yes (Android, custom kernels) | none |
| platform | Android | generic Linux |

Same idea, policy side only. See [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md) for the
citation, what the paper actually does, and what a sidecar cannot reproduce.

## Why

On edge hardware (2–8 GB RAM — Jetson, Raspberry Pi, phones), a long context is often the difference between "runs" and "doesn't run", and a cold re-prefill of a multi-K-token prompt costs seconds of TTFT. Restoring a saved slot is an order of magnitude faster (community measurements: save ≈ 211 ms / restore ≈ 87 ms for a 4K-token slot vs ≈ 9.9 s cold re-prefill), and the mzCache paper reports **2.1–5.5× TTFT improvements** from the same idea on edge devices.

Our own first measurement (`docs/bench.md` §3b, x86 CPU-only, 0.5B model): returning to a
cold conversation cost **8.2 s of re-prefill** versus **5.9 ms restore + 0.18 s** for the next
request (24.7 ms for the restore when the page cache is cold). The advantage grows as the
device gets weaker: on a single core the same swap turns 20.3 s of re-prefill into a 203 ms
return (100x), against 80x on four cores, because restore is I/O-bound while prefill is not
([docs/bench.md](docs/bench.md) §5). The same table also shows why KV quantization is not a
substitute: q4_0 cut the KV
file by 72% but made prefill 2.1× slower, so the two approaches trade different resources.

Why a sidecar, and not a llama.cpp feature?

- llama.cpp upstream declined auto-persisting slot state ([#17107](https://github.com/ggml-org/llama.cpp/issues/17107), closed as not planned) — deliberately leaving *mechanism vs policy* to the outside. A daemon is exactly that outside.
- Swap policy (when, what, where) is device- and workload-specific; it does not belong inside an inference engine.
- PSI/zram/madvise are stock Linux kernel interfaces: no kernel patches, no forks, nothing exotic to maintain.

## How it works

```text
                ┌───────────────────── edge device (2–8 GB) ─────────────────────┐
                │                                                                │
 client ──────▶ │  ┌───────────────┐  restore-before-forward  ┌────────────────┐ │
 (OpenAI API)   │  │  llama-swapd  │ ────────────────────────▶ │ llama-server   │ │
                │  │               │ ◀──────────────────────── │ (--slot-save-  │ │
                │  │  PSI watcher  │  GET /slots, save/erase   │   path)        │ │
                │  │  slot LRU     │                           └───────┬────────┘ │
                │  │  proxy :8081  │                                   │ slot     │
                │  └──────┬────────┘                                   │ files    │
                │         │ PSI (/proc/pressure/memory)                ▼          │
                │         └─────────────────────────────────────▶ ┌──────────────┐
                │                                                 │ zram / SSD   │
                │                                                 │ or SSD dir   │
                │                                                 └──────────────┘
                └────────────────────────────────────────────────────────────────┘
```

1. A poller tracks slot idleness (`GET /slots`) — the LRU basis.
2. The PSI watcher (kernel trigger via `poll()`, or a sampling fallback) reports memory pressure.
3. Under pressure, the evictor picks the coldest **idle** slot and asks llama-server to `save` its KV to the zram-backed dir, then `erase` the resident copy — DRAM is freed.
4. Clients talk to the built-in proxy. Before forwarding a request, the proxy restores any swapped-out slot, so the model continues from warm KV instead of re-prefilling.

## Quickstart

```bash
# 1. build (Linux; tested on x86_64 and aarch64)
cargo build --release

# 2. provision a dedicated zram device as compressed swap storage (root)
sudo tools/setup_zram.sh 2G lz4        # mounts /var/cache/kvswapd

# 3. start llama-server with slot persistence enabled
llama-server -m <model>.gguf -c 16384 -np 2 \
    --slot-save-path /var/cache/kvswapd --port 8080

# 4. start the daemon (restore proxy listens on 127.0.0.1:8081)
./target/release/llama-swapd run

# 5. point clients at the proxy, not at llama-server
curl http://127.0.0.1:8081/v1/chat/completions -d '...'
```

Inspect and poke slots manually:

```bash
llama-swapd slots                       # list slots
llama-swapd slots --evict 0             # save + erase slot 0
llama-swapd slots --restore 0           # restore slot 0
curl http://127.0.0.1:8081/__kvswapd/status
```

## Verification

Each roadmap stage has a standalone harness — no model required for the first and third:

```bash
# Week 1 — PSI wake-up latency (PSI trigger fires under memory pressure)
./target/release/llama-swapd psi-test
#   in another terminal: stress-ng --vm 1 --vm-bytes 80% --timeout 30s

# Week 3 — swap round-trip throughput on dummy buffers; also proves that
# MADV_DONTNEED really drops pages and that the backend round-trips bytes
./target/release/llama-swapd bench-dummy --size-mb 128 --block-mb 8 --backend file
./target/release/llama-swapd bench-dummy --backend zram --zram-device /dev/zram1   # setup_zram.sh --raw
# THP interaction (2 MiB pages vs precise 4 KiB reclaim — see DESIGN.md §5.7)
sudo tools/tune_memory.sh report       # THP/zram/PSI state + recommendations
./target/release/llama-swapd bench-dummy --thp off --backend file
./target/release/llama-swapd bench-dummy --thp on  --backend file

# Week 2 — restore vs cold re-prefill on a live server
tools/bench.sh

# Week 2 — control matrix: the same protocol re-run per KV-precision arm
# (none / q8_0 / q4_0), so a swap number is never published without the
# quantization control beside it
MODEL=<model>.gguf tools/bench_matrix.sh
```

Recorded numbers live in [docs/bench.md](docs/bench.md).

### Real-model harnesses

Three harnesses need a llama-server binary and a GGUF; they are what the V2a
numbers in [docs/bench.md](docs/bench.md) §6 come from:

```bash
MODEL=<model>.gguf tools/shim_demo.sh       # page KV out, prove smaps moved
MODEL=<model>.gguf tools/pageout_curve.sh   # eviction-ratio curve (FRACTIONS="0 25 50 75 100")
MODEL=<model>.gguf tools/e2e_identity.sh    # two conversations -> two slots
```

They start their own llama-server, so `LLAMA_SERVER` (default `llama-server`) must
be on `PATH`, the shim must be built (`cargo build --release -p kvshim`), and
`shim_demo.sh`/`pageout_curve.sh` need configured swap: `MADV_PAGEOUT` has to have
somewhere to put the pages. `e2e_identity.sh` only needs the binary and a model.

### V2a shim: what can be paged out

`tools/shim_demo.sh` proves the mechanism end to end. The control socket it
opens (`KVSHIM_SOCK`) also exposes the primitives a policy will use. It is a
line protocol on a Unix socket:

| command | effect |
|---|---|
| `geometry <n_cells>` | tell the shim the pool size (`n_ctx`, visible in `/slots`); tensor sizes alone cannot determine it |
| `tensors` | list `cache_k_lN` / `cache_v_lN` with address and size |
| `tier_cells <c0> <c1>` | `MADV_PAGEOUT` those positions in every KV tensor |
| `drop_cells <c0> <c1>` | `MADV_DONTNEED` instead: discard, do not page back in |
| `pageout <idx> <off> <len>` | raw byte range of one tracked allocation |
| `pageout-frac <start%> <end%>` | a position fraction across all KV tensors |

`drop_cells` is what a slot reassignment wants — faulting the previous
conversation's pages back in just to zero them is wasted I/O. Cell ranges are
only unambiguous for `-np 1` today; which slot owns which cells is an open
question, recorded in [DESIGN.md §6](docs/DESIGN.md).

## Configuration

Every field is optional and defaults are built in; see
[config/kvswapd.toml.example](config/kvswapd.toml.example). CLI flags
(`llama-swapd run --help`) override the config file.

## Scope & limitations (MVP)

- **Slot granularity** — eviction units are llama-server slots, not individual KV blocks. Block granularity needs an injected shim (V2, [DESIGN.md §6](docs/DESIGN.md)); a pure sidecar cannot call `madvise` on another process's address space.
- **Restore-before-forward** — the proxy restores swapped slots before the request goes through; it does not (yet) predict *which* slot a request will use.
- **PSI triggers need root** — otherwise the daemon falls back to 200 ms sampling (`some avg10` threshold), at slightly coarser reaction latency.
- **Single llama-server instance**, localhost; no multi-node coordination (see [LMCache](https://github.com/LMCache/LMCache) for that niche).

## Roadmap

- [x] PSI watcher: kernel trigger + sampling fallback (`psi-test`)
- [x] Slot save/erase/restore via llama-server HTTP API (`slots`)
- [x] Restore proxy + `/__kvswapd/*` endpoints (`run`)
- [x] Generational-LRU block manager, file/zram backends, madvise executor (`bench-dummy`)
- [x] Memory-tuning playbook: THP policy, zram algorithm switching, madvise matrix (`tools/tune_memory.sh`, `bench-dummy --thp`, DESIGN.md §5.7)
- [ ] End-to-end validation: Jetson Orin + 7B model, 4 GB free, 32K context
- [x] Conversation identity + slot affinity: swap files are keyed by prompt
      identity, and a request restores only its own slot instead of every
      swapped slot (`src/ipc/identity.rs`)
- [x] Verified slot commits: stage as `.tmp`, check `n_written` against the
      file, `fsync`, `rename`, then erase (`src/swap/commit.rs`)
- [x] V2a prototype: `LD_PRELOAD` shim that pages the KV cache out with
      `madvise(MADV_PAGEOUT)` ([DESIGN.md §6](docs/DESIGN.md),
      `tools/shim_demo.sh`)
- [ ] V2b: policy for which token ranges to age out, and the TTFT-vs-
      eviction-ratio curve
- [ ] V2: batched restore, lz4/zstd compression self-tuning

## Design & related work

- [CHANGELOG.md](CHANGELOG.md) — what changed in each release.
- [docs/DESIGN.md](docs/DESIGN.md) — architecture, kernel-interface choices, memory-semantics notes, risks, V2 plan.
- **[mzCache](docs/PAPER_NOTES.md)** — Yu, Kim, Park & Lee, *mzCache: On-Device LLM Memory Management under Multitasking*, MobiCom 2026 ([arXiv:2609.01338](https://arxiv.org/abs/2609.01338), [DOI](https://doi.org/10.1145/3795866.3844495)). The research this project is the policy-side engineering response to; notes and caveats in [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md).
- **LMCache** — KV offload/sharing for the vLLM ecosystem; a different (multi-node, vLLM-side) niche.
- [PSI documentation](https://docs.kernel.org/accounting/psi.html) — the pressure interface llama-swapd is built on.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Hardware validation on real edge boards and compression profiling on real KV data are the two most valuable contributions right now.

## License

Apache-2.0 — see [LICENSE](LICENSE).
