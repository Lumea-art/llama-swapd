# Benchmarks

Recorded results from the harnesses in `src/` and `tools/`. Fill more rows as
you test on real hardware; keep the methodology identical so numbers stay
comparable. Everything below was measured on one WSL2 x86 host in November
2026 - read the per-section caveats before quoting a number.

## 1. PSI wake-up latency (`llama-swapd psi-test`)

Method: start `psi-test`, then `stress-ng --vm 1 --vm-bytes 80% --timeout 30s`
in another terminal. Record the timestamp delta between pressure onset and
the first wake line. Trigger mode requires root; sampling mode is the
fallback (no root / PSI disabled).

Target: trigger mode < 10 ms from pressure onset.

| Device | Kernel | Mode | trigger config | wake latency | notes |
|---|---|---|---|---|---|
| WSL2 x86, 24 vCPU | 6.18.33 WSL2 | trigger, root (`some 50 ms / 1000 ms`) | registers and arms | not measurable here | `PSI trigger registered; waiting via poll()`; `some avg10` stayed at `0.00` through 24 GiB of pressure, so `poll()` never returns |
| WSL2 x86, 24 vCPU | 6.18.33 WSL2 | sampling fallback (100 ms) | n/a | n/a | tick 100.146 ms mean, 0.165 ms peak-to-peak jitter over 189 samples |

**Trigger mode arms correctly; this host produces no pressure signal.** Run as
root, `psi-test` registers the trigger and blocks in `poll()`. The unprivileged
attempt fails with `EINVAL` rather than `EACCES`, which is easy to misread as a
kernel that does not support triggers - it is not: the root run arming cleanly
proves otherwise. What is missing is the accounting. With a process holding and
touching 24 GiB of this 31 GiB box, `some avg10` stays at `0.00` for the whole
window and no wake ever arrives. This WSL2 kernel does not do memory-stall
accounting, so wake latency is **untestable here** rather than broken. Record
this row on a native Linux host as root.

What *is* measurable is the sampling fallback: **100.146 ms mean with 0.165 ms
peak-to-peak jitter** over 189 samples, i.e. `--sample-ms` is honoured to within
0.2%.

## 2. Swap round-trip (`llama-swapd bench-dummy`)

Method: anonymous buffer, per-block pattern fill → backend put →
MADV_DONTNEED → verify pages dropped (reads return zeros) → backend get →
verify checksums. Report the tool's own table. Run each cell twice, with
`--thp off` (precise 4 KiB reclaim) and `--thp on` (2 MiB pages), to measure
the THP-vs-reclaim interaction from DESIGN.md §5.7.

| Device | THP mode | Backend | block size | swap_out MiB/s | restore MiB/s | retained pages | checksum errors |
|---|---|---|---|---|---|---|---|
| WSL2 x86, 24 vCPU | off | file (ext4 `/tmp`) | 4 MiB | 2387-2600 | 2071-2133 | 0 | 0 |
| WSL2 x86, 24 vCPU | on | file (ext4 `/tmp`) | 4 MiB | 2668-2709 | 5252-5347 | 0 | 0 |
| WSL2 x86, 24 vCPU | inherit | file (ext4 `/tmp`) | 4 MiB | 2677-2795 | 1200-2180 | 0 | 0 |
| WSL2 x86, 24 vCPU | off | zram raw (512 MiB) | 4 MiB | 4036-6038 | 1106-1137 | 0 | 0 |
| WSL2 x86, 24 vCPU | on | zram raw (512 MiB) | 4 MiB | 4307-6430 | 4904-5082 | 0 | 0 |

Ranges are three rounds of `--size-mb 256 --block-mb 4 --rounds 3 --verify`.

**THP is worth 2.5x on the restore path.** With `--thp on` restore runs at
5.2-5.3 GiB/s and the page drop costs 0.8-1.1 ms; with `--thp off` restore is
2.1 GiB/s and the drop costs 6.4-8.3 ms. Fewer, larger pages means far fewer
PTE operations on both ends, which is what DESIGN.md §5.7 predicted. The
`inherit` row (host default is `madvise`, so THP only when the mapping asks for
it) lands between the two on restore and matches `off` on drop.

**zram writes faster than the file backend but restores slower.** The zram rows
are root-only (`modprobe zram`, 512 MiB, algorithm `lzo-rle` - this kernel
exposes only `lzo-rle` and `lzo`, not `lz4`). Writing a block to zram is a
memcpy plus compression, so it beats the file backend (4.0-6.4 GiB/s against
2.4-2.8 GiB/s), but every restored page pays decompression: with THP off, zram
restores at 1.1 GiB/s, about half the file backend's 2.1 GiB/s. With THP on the
gap closes to 4.9-5.1 GiB/s, still slightly under file+THP (5.2-5.3 GiB/s).

The `file` rows are on ext4, not on a zram mount, so they represent the SSD tier
rather than the compressed one. `retained_pages=0` and `checksum_errors=0` in
every row, so the pages really were dropped and the bytes really came back.

Target: round-trip < 5 ms/MB on zram; retained = 0 (pages really dropped);
checksum errors = 0.

## 3. Restore vs cold re-prefill (`tools/bench.sh`)

Method: live llama-server with `--slot-save-path` on a zram mount; prime a
long prompt → save → erase → re-send (cold re-prefill) → restore → re-send
(warm). The script prints all six timings and the speedup
`(T_reprefill) / (T_restore + T_next)`.

| Device | Model | ctx | prompt tokens | T_prefill | T_save | T_reprefill | T_restore | T_warm | speedup |
|---|---|---|---|---|---|---|---|---|---|
| WSL2 x86, 24 vCPU, `-t 4` | Qwen2.5-0.5B-Instruct Q4_K_M | 8192 | 2001 | 8.716 s | 13.2 ms | 8.538 s | 6.3 ms | 0.168 s | 48.9x |

Same host and prompt as §3b (`PARAS=200` = 9000 chars = 2001 tokens, 12.3 KB of
KV per token). One run here; medians over three runs are in §3b. Returning to
the conversation cost **0.17 s** (6.3 ms restore + 168 ms for the next request)
against **8.54 s** of cold re-prefill.

The 48.9x is much larger than the paper's 2.1-5.5x because this is a CPU-only
x86 box: prefill is compute-bound and slow here, while restore is a 24 MB file
read. On a phone or a Jetson both sides move. Treat the ratio as an upper bound
for this class of machine, not as a portable result.

**Cold versus warm restore** (root; `sync; echo 3 > /proc/sys/vm/drop_caches`
between the save and the restore, 24.7 MB slot):

| page cache | restore |
|---|---|
| hot (the 6.3 ms row above) | 7.7 ms |
| cold (dropped before restore) | **24.7 ms** |

A cold restore is 3.2x slower than a warm one and still ~350x below the 8.5 s
re-prefill, which is the number that survives on a real device. The 6.3 ms and
5.9 ms figures elsewhere in this file are warm-cache numbers; quote 24.7 ms when
the storage tier is actually cold.

Reference points (from community measurements and the mzCache paper, your
numbers will differ):

- 4K-token slot: save ≈ 211 ms, restore ≈ 87 ms, cold re-prefill ≈ 9.9 s.
- mzCache: 2.1–5.5× TTFT improvement by swapping cold KV units instead of
  recomputing, on unified-memory edge devices.

## 3b. Control matrix (`tools/bench_matrix.sh`)

`tools/bench.sh` measures one already-running server. It cannot answer the two
questions a reviewer asks first: what does returning to a cold conversation cost
*without* the daemon, and does simply lowering KV precision (`-ctk`/`-ctv`)
already deliver the same thing, with no swap at all?

`tools/bench_matrix.sh` owns the server lifecycle and restarts it once per arm,
running the identical six-step protocol each time. Every arm reports the KV file
size, so the quantization effect is visible in the same table:

```bash
MODEL=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf tools/bench_matrix.sh
# point SLOT_DIR at a zram mount to make the storage tier the compressed one:
MODEL=... SLOT_DIR=/var/cache/kvswapd QUANT_ARMS="none q8_0 q4_0" tools/bench_matrix.sh
# no model needed - prints the arms and exits:
tools/bench_matrix.sh --dry-run
```

CSV columns (`OUT`, default `docs/bench-matrix.csv`): `kv_type, ctx,
prompt_chars, prefill_s, kv_file_mb, save_s, reprefill_s, restore_s, warm_s,
speedup, rss_peak_mb`. `speedup = reprefill_s / (restore_s + warm_s)`, the same
definition as section 3.

Reading the table: `prefill_s` vs `reprefill_s` shows the no-swap cost, `restore_s
+ warm_s` shows the swap cost, and `kv_file_mb` across arms shows what
quantization already buys in bytes. A swap speedup that quantization also
delivers is not a swap speedup - see [PAPER_NOTES.md](PAPER_NOTES.md).

### First recorded matrix (x86, CPU-only, 2026-11-29)

Host: WSL2 Ubuntu 22.04 on a 24-vCPU x86 box (shared with the host, load 5-20
during the runs), 31 GiB RAM. Server: llama.cpp `b12844` (v1.1.0-dev).
Model: Qwen2.5-0.5B-Instruct Q4_K_M (463 MiB). `-c 8192 -np 1 -t 4`,
9000-char prompt (~1500 tokens), `n_predict 8`, slot dir on ext4 (`/tmp`, not
zram). Values are the median of three runs per arm; two runs used the arm order
none/q8_0/q4_0 and one used q4_0/q8_0/none, to separate arm order from arm
effect. One matrix run per row set, `REPEATS=3` inside each:

| arm | kv file MB | prefill s | save ms | cold re-prefill s | restore ms | next request s | speedup | peak RSS MB |
|---|---|---|---|---|---|---|---|---|
| none (fp16 KV) | 23.6 | 9.18 | 15.3 | 8.19 | 5.9 | 0.177 | 47.9x | 710 |
| q8_0 | 12.5 | 15.50 | 8.7 | 15.37 | 5.1 | 0.213 | 72.6x | 665 |
| q4_0 | 6.6 | 19.19 | 4.8 | 19.92 | 4.0 | 0.253 | 73.8x | 641 |

What the table says:

1. **Returning to a cold conversation is 30-360x cheaper with swap than without**
   on this box: 8.19 s of cold re-prefill versus 5.9 ms restore + 177 ms of the
   next request. The restore itself is a 24 MB file read, so it is orders of
   magnitude below prefill even when the storage tier is a plain file.
2. **Restore cost scales with the KV file, and so does save** (15.3 -> 8.7 -> 4.8 ms
   for save; 23.6 -> 12.5 -> 6.6 MB of KV). Quantization shrinks everything the
   swap path moves.
3. **Quantization is not a free substitute for swapping, and this is the part
   worth publishing.** Lowering KV precision cut the KV bytes by 47% (q8_0) and
   72% (q4_0), but it made prefill *slower*: 9.18 s -> 15.50 s -> 19.19 s, and
   the next request after a restore also got slower (0.177 -> 0.213 -> 0.253 s).
   The ordering held in all three runs including the reversed-order one, so it
   is an arm effect, not a warm-up effect: quantized KV costs compute during
   prefill to save memory. The two approaches trade different resources.

Caveats that keep this honest:

- x86 with 4 threads and a 0.5B model is **not** an edge device. Absolute
  numbers will not transfer; the ratios are what to watch.
- The slot directory was ext4, and the slot file was written moments before it
  was restored, so these restore reads were page-cache hits. The cold-cache
  measurement is in §3: 24.7 ms instead of 7.7 ms for the same slot.
- Prefill varied 7.4-11.0 s for `none` across the three runs because the host
  was shared; treat anything below ~30% as noise.

Further device rows go here once there is hardware to fill them. Keep the
`tools/bench_matrix.sh` columns identical so rows stay comparable.

## 4. Compression profiling (`docs/bench.md`, real KV dump)

KV data is high-dimensional float; text-tuned ratios (2:1) may not hold.
Profile on real KV dumps: for each algorithm (`lz4`, `lzo`, `zstd`), record
ratio and throughput, then size zram from the measured ratio:

```bash
# dump a slot file, then test compressors on it
lz4 -b -B64K <slot.kv>   ; zstd -b -B64K <slot.kv>   # zstd --fast levels too
```

| Model | quant | KV dump size | lz4 ratio | lz4 MiB/s | zstd ratio | zstd MiB/s |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | Q4_K_M, fp16 KV | 23.6 MiB / 2001 tokens (12.3 KB per token) | 97.6% (2.4% saved) | 541 | 90.1% at zstd-3, 89.4% at zstd-19 (9.9% / 10.6% saved) | 394 / 3.7 |

Measured on a real slot dump from the §3 server (`POST /slots/0?action=save`),
compressed with `lz4.frame.compress(level=0)` and `zstandard` at levels 3 and 19.

**The suspicion holds.** The dump contains all 256 byte values and only 0.3%
zeros, and the best generic result is ~10% saved at ~400 MiB/s (or 10.6% saved
at 3.7 MiB/s, far too slow for an edge device). That matches the 0.2-9.3% range
quoted in [PAPER_NOTES.md](PAPER_NOTES.md), so the design decision stands: the
zram tier is **placement, not compression**, and the only real size lever is KV
quantization.

## 5. Simulated edge profile (not a device row)

The device row at the end of §3 is still empty on purpose: nobody has run this
on a Jetson or a Pi yet. What *can* be done without the hardware is to vary the
two properties that make an edge device an edge device - few cores, slow
storage - and see how the result moves. That is this section, and it is
labelled as simulation everywhere it appears.

What the simulation can and cannot stand in for:

| edge property | simulated here? | how |
|---|---|---|
| 1-2 weak cores (prefill-bound) | yes | `-t 1` / `-t 2`, host otherwise idle-ish |
| slow storage (eMMC/SD) | partly | measured cold-cache restore, then extrapolated by bandwidth |
| 2-8 GB RAM, eviction pressure | no | needs cgroup `MemoryHigh`/`MemoryMax` plus working PSI; PSI accounting is dead on this host (§1) |
| ARM IPC / instruction mix | no | x86 only |
| unified memory + GPU overlap (Jetson) | no | out of MVP scope |
| thermal throttling, Android LMK | no | real hardware only |

Measured (Qwen2.5-0.5B Q4_K_M, 2001-token prompt, 23.5 MiB slot, cold page cache
before every restore):

| threads | re-prefill | cold restore | next request | swap path | speedup |
|---|---|---|---|---|---|
| 1 | 20.31 s | 13.9 ms | 189 ms | 203 ms | **100x** |
| 2 | 11.53 s | 12.8 ms | 120 ms | 133 ms | 87x |
| 4 | 7.24 s | 14.2 ms | 76 ms | 90 ms | 80x |
| 8 | 9.08 s | 19.7 ms | 84 ms | 104 ms | 87x |

Two things fall out of it:

- **Prefill tracks the core count; restore does not.** Going from 4 threads to 1
  multiplies re-prefill by 2.8x (7.2 s -> 20.3 s) and leaves restore where it
  was (14.2 -> 13.9 ms), because restore is I/O-bound. So the weaker the device,
  the *better* the swap looks: 80x on four cores, 100x on one. The 8-thread row
  is slower than 4 on this shared host and should be read as noise, not scaling.
- **Restore scales with slot size, not with CPU.** A second sizing point at
  4001 tokens and a 47.0 MiB slot restores in 28.3 ms (2 threads), i.e. about
  0.66 ms per MiB, which is a ~1.5 GB/s effective cold read on this disk.

That last number is what lets us extrapolate to storage we do not have. A 23.5 MiB
slot read at an eMMC's 100 MB/s costs ~235 ms, and at 300 MB/s ~78 ms; adding the
189 ms next request gives 424 ms and 267 ms, so the one-thread speedup on an eMMC
would be **~48x** and **~76x** respectively - still an order of magnitude above
the paper's phone numbers.

The crossover is worth stating because it is the honest limit of the design: with
1 thread and a 20.31 s re-prefill, restore could take up to 20.1 s before the swap
stops paying, which for a 23.5 MiB slot means a storage tier slower than **~1.2
MB/s**. Every plausible edge storage is 50-250x faster than that. The risk in this
design is not slow storage; it is the parts a simulation cannot see - ARM IPC,
thermal throttling, and how the OS actually reclaims under pressure.

## 6. Paging out the KV cache (V2a shim)

Method: llama-server `b12844` started with `LD_PRELOAD=libkvshim.so` and
`KVSHIM_SOCK` set, Qwen2.5-0.5B Q4_K_M, 8192 ctx, 4 threads, 2001-token prompt.
The shim tracks aligned allocations >= 4 MiB; the 96 MiB KV buffer is the
largest. A byte range is paged out with `madvise(MADV_PAGEOUT)`, verified
through `/proc/<pid>/smaps_rollup` (RSS down, Swap up), then the same request is
re-sent and timed. Each row is a fresh server process, so pages start resident.

**Eviction ratio vs next-request latency** (`tools/pageout_curve.sh` logic,
0% is the control):

| KV paged out | RSS delta | Swap delta | request before | request after | delta |
|---|---|---|---|---|---|
| 0 MiB (0%) | 0 | 0 | 89 ms | 85 ms | -4 ms |
| 24 MiB (25%) | -25 | +24 | 116 ms | 117 ms | +1 ms |
| 48 MiB (50%) | -49 | +48 | 94 ms | 91 ms | -3 ms |
| 72 MiB (75%) | -73 | +72 | 86 ms | 88 ms | +2 ms |
| 96 MiB (100%) | -97 | +96 | 89 ms | 93 ms | +4 ms |

**The fault-in cost is inside the noise band (+/-4 ms) even when the whole
96 MiB of KV has been pushed to swap.** The mechanism is transparent as
designed: no restore call, no copy loop, the engine faults pages back as it
touches them.

**THP interaction** - the risk flagged in DESIGN.md section 6, that
`MADV_PAGEOUT` splits huge pages and cancels the 2.5x restore win from
section 2 - did **not** appear at this granularity:

| THP mode | request before | request after 32 MiB pageout | delta | swap delta |
|---|---|---|---|---|
| always | 98 ms | 89 ms | -9 ms | +30 MiB |
| never | 86 ms | 87 ms | +1 ms | +32 MiB |

Both modes pay the same, which is consistent with the fault-in being dominated
by swap read throughput rather than by page-table work.

Caveats that matter before quoting this as an edge result:

- **WSL2's swap here is `/dev/sdc`, a VHDX on the host SSD.** Reads are fast and
  there is no wear-levelling to worry about. On an eMMC-backed Pi the fault-in
  would be slower, so treat these numbers as a **lower bound** on the cost.
- x86, 4 threads, one seed, 0.5B model. The absolute latencies are not portable.
- Pageout is best-effort; every row above was confirmed through `smaps_rollup`
  rather than by trusting the `madvise` return code.
- This measures the *mechanism* (fault-in cost), not a policy. Which token
  ranges to age out, and the TTFT-vs-ratio trade-off under a real workload, is
  the remaining V2b work.

### Which pages? Byte offsets vs named tensors

Two experiments, same request, same 48 MiB paged out.

**A. Coarse byte offsets** (3 runs each): paging the lower half of the 96 MiB
buffer cost a median **+2 ms**, the upper half a median **+20 ms**
(runs +40/+20/-2). That looked like a 10x layer-order effect, and it is what an
earlier commit in this repository claimed.

**B. Named tensors and positions.** The shim now interposes
`ggml_backend_alloc_ctx_tensors_from_buft` - the entry point `libllama` actually
imports - and walks the context, recording `cache_k_l0` ... `cache_v_l23` with
their addresses and sizes. `pageout-frac <start> <end>` pages the same
*position* range of every KV tensor. Verified against b12844: 47 distinct KV
tensors (2 MiB each = 8192 positions x 128 dims x 2 bytes, so position-major
and therefore position-addressable), plus 47 `(view)` aliases that are deduped.

| arm | runs (delta) | median |
|---|---|---|
| oldest half of positions (0-50%) | -3, -1, -0 ms | -1 ms |
| newest half of positions (50-100%) | -1, -1, -3 ms | -1 ms |

Both are indistinguishable from zero.

**So the 10x difference in A was an artifact of address-space layout, not layer
order.** A raw byte range does not correspond to a meaningful set of layers or
positions - which tensors it happens to straddle varies with allocator layout -
so the same 48 MiB can hit very different code paths. With named tensors the
cost is flat and, more importantly, *predictable*.

The value of tensor identification is therefore not "cheaper eviction" but
"eviction you can reason about": the cost of paging positions is measurable and
flat, so a policy can be written against positions and layers instead of byte
offsets.
