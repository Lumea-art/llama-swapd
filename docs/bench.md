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
| WSL2 x86, 24 vCPU | 6.18.33 WSL2 | sampling fallback (100 ms) | trigger registration rejected | not measurable here | tick 100.146 ms mean, 0.165 ms jitter over 189 samples; PSI counters stayed at 0 through 24 GiB of pressure |

**Not measurable on this host, for two independent reasons.** Writing any PSI
trigger to `/proc/pressure/memory` fails with `EINVAL` even though the file is
`rw-rw-rw-` and the trigger string is well formed (`echo "some 50000 1000000" >`
fails the same way), so trigger mode cannot be armed at all. Separately,
`some avg10` never left `0.00` while a process allocated and touched 24 GiB of
this 31 GiB box, so the kernel here does not expose memory-pressure accounting
at all. `psi-test` falls back to sampling correctly, but there is nothing to
wake on. Record this row on a native Linux host as root instead.

What *is* measurable: the sampling fallback ticks at **100.146 ms mean with
0.165 ms peak-to-peak jitter** over 189 samples, i.e. `--sample-ms` is honoured
to within 0.2%.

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
| WSL2 x86, 24 vCPU | off | zram raw | 4 MiB | not measured | not measured | - | - |

Ranges are three rounds of `--size-mb 256 --block-mb 4 --rounds 3 --verify`.

**THP is worth 2.5x on the restore path.** With `--thp on` restore runs at
5.2-5.3 GiB/s and the page drop costs 0.8-1.1 ms; with `--thp off` restore is
2.1 GiB/s and the drop costs 6.4-8.3 ms. Fewer, larger pages means far fewer
PTE operations on both ends, which is what DESIGN.md §5.7 predicted. The
`inherit` row (host default is `madvise`, so THP only when the mapping asks for
it) lands between the two on restore and matches `off` on drop.

Not measured: the zram-raw row needs `/dev/zram0`; no zram module is loaded and
there is no root on this host, so the raw block-device comparison is still open.
The `file` rows are on ext4, not on a zram mount, so they represent the SSD tier
rather than the compressed one.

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
