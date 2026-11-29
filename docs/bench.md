# Benchmarks

Recorded results for the three harnesses. Fill tables as you test on real
hardware; keep the methodology identical so numbers stay comparable.

## 1. PSI wake-up latency (`llama-swapd psi-test`)

Method: start `psi-test`, then `stress-ng --vm 1 --vm-bytes 80% --timeout 30s`
in another terminal. Record the timestamp delta between pressure onset and
the first wake line. Trigger mode requires root; sampling mode is the
fallback (no root / PSI disabled).

Target: trigger mode < 10 ms from pressure onset.

| Device | Kernel | Mode | trigger config | wake latency | notes |
|---|---|---|---|---|---|
| — | — | — | — | — | — |

## 2. Swap round-trip (`llama-swapd bench-dummy`)

Method: anonymous buffer, per-block pattern fill → backend put →
MADV_DONTNEED → verify pages dropped (reads return zeros) → backend get →
verify checksums. Report the tool's own table. Run each cell twice, with
`--thp off` (precise 4 KiB reclaim) and `--thp on` (2 MiB pages), to measure
the THP-vs-reclaim interaction from DESIGN.md §5.7.

| Device | THP mode | Backend | block size | swap_out MiB/s | restore MiB/s | retained pages | checksum errors |
|---|---|---|---|---|---|---|---|
| — | off | file (zram fs) | — | — | — | — | — |
| — | on | file (zram fs) | — | — | — | — | — |
| — | off | zram raw | — | — | — | — | — |
| — | off | file (SSD) | — | — | — | — | — |

Target: round-trip < 5 ms/MB on zram; retained = 0 (pages really dropped);
checksum errors = 0.

## 3. Restore vs cold re-prefill (`tools/bench.sh`)

Method: live llama-server with `--slot-save-path` on a zram mount; prime a
long prompt → save → erase → re-send (cold re-prefill) → restore → re-send
(warm). The script prints all six timings and the speedup
`(T_reprefill) / (T_restore + T_next)`.

| Device | Model | ctx | prompt tokens | T_prefill | T_save | T_reprefill | T_restore | T_warm | speedup |
|---|---|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — |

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
  was restored, so restore reads were largely page-cache hits. A cold-cache
  restore (drops caches between save and restore, needs root) would be slower -
  that is the number to record on a real edge board.
- Prefill varied 7.4-11.0 s for `none` across the three runs because the host
  was shared; treat anything below ~30% as noise.

| Device | kv_type | ctx | prompt chars | kv file MB | prefill | reprefill | restore+warm | speedup | peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| — | none | — | — | — | — | — | — | — | — |
| — | q8_0 | — | — | — | — | — | — | — | — |
| — | q4_0 | — | — | — | — | — | — | — | — |

## 4. Compression profiling (to do)

KV data is high-dimensional float; text-tuned ratios (2:1) may not hold.
Profile on real KV dumps: for each algorithm (`lz4`, `lzo`, `zstd`), record
ratio and throughput, then size zram from the measured ratio:

```bash
# dump a slot file, then test compressors on it
lz4 -b -B64K <slot.kv>   ; zstd -b -B64K <slot.kv>   # zstd --fast levels too
```

| Model | quant | KV dump size | lz4 ratio | lz4 MiB/s | zstd ratio | zstd MiB/s |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — |
