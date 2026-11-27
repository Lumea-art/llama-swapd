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
