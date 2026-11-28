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
