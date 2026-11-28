# mzCache notes: what the paper does, what this project can and cannot copy

llama-swapd exists because of **mzCache**. The project only stays honest if the line
between what that paper does and what a sidecar can do is written down, because the
paper's gain and this daemon's gain are produced by different mechanisms. Every number
quoted in the README should be traceable to this file.

## Citation (verified 2026-11-28)

| field | value |
|---|---|
| title | mzCache: On-Device LLM Memory Management under Multitasking |
| authors | Hongseung Yu, Minsung Kim, Jongseok Park, Kyunghan Lee |
| venue | ACM MobiCom 2026 (The 32nd Annual International Conference on Mobile Computing and Networking) |
| arXiv | [2609.01338](https://arxiv.org/abs/2609.01338), cs.OS, submitted 2026-09-01 |
| DOI | [10.1145/3795866.3844495](https://doi.org/10.1145/3795866.3844495) |
| companion demo | [Responsive On-Device LLM Inference under Multitasking](https://dl.acm.org/doi/pdf/10.1145/3795866.3848469?download=true) |

How this was checked: the arXiv abstract page returns the title and abstract quoted
below; the DOI resolves to the ACM Digital Library record; the arXiv comments field
reads "MobiCom 2026". Author affiliations are not shown on arXiv and were not
independently verified here.

```bibtex
@inproceedings{yu2026mzcache,
  title     = {mzCache: On-Device LLM Memory Management under Multitasking},
  author    = {Yu, Hongseung and Kim, Minsung and Park, Jongseok and Lee, Kyunghan},
  booktitle = {Proceedings of the 32nd Annual International Conference on Mobile
               Computing and Networking (MobiCom '26)},
  year      = {2026},
  doi       = {10.1145/3795866.3844495}
}
```

## What the paper does (from the published abstract)

Mobile devices multitask, and under memory pressure the OS evicts LLM state - model
weights and KV cache. The next request then either restores that state from slow
storage or recomputes the KV cache, and the user experiences that as a long
time-to-first-token.

mzCache's answer is *restoration-oriented* memory management:

1. LLM memory is partitioned into **fine-grained shared buffers**, which makes
   **partial** eviction and restoration possible, with the CPU and the GPU touching the
   restored part concurrently.
2. **Hybrid swap** plus a **backward-out eviction** policy keep every eviction state
   cheap to return from.
3. Restored work runs on the GPU while the CPU restores the rest ("zero-wait").
4. It is implemented on llama.cpp and deployed as an Android application; the reported
   result is a **2.1-5.5x reduction in Time-to-First-Token versus storage-backed
   partial offload**, measured on flagship phones in real multitasking.

## What a sidecar cannot reproduce

Everything in that list that produces the gain is *mechanism*, and mechanism lives
inside the engine:

| | mzCache | llama-swapd (MVP) |
|---|---|---|
| eviction unit | fine-grained shared buffers, partial KV | one whole slot (`/slots` save/erase/restore) |
| who knows the KV buffer layout | the engine | nobody - a sidecar cannot see it |
| restore overlapped with inference | yes, on unified memory | no - restore completes before the request is forwarded |
| engine / kernel changes | yes (Android, custom attention kernel) | none (stock Linux + public HTTP API) |
| eviction order | backward-out, layer-aware | coldest idle slot first |

The reason is structural, not a temporary limitation: `madvise(2)` and
`mmap(MAP_FIXED)` act on the caller's own address space, so a separate process cannot
drop or remap pages belonging to `llama-server`. The only correct sidecar path is the
engine's own save/restore primitive, which is whole-slot and copy-based. That is why
the README says "slot granularity", and why block-granularity work (DESIGN.md section 6)
needs an injected shim instead of a pure daemon.

## Why not just compress the KV cache

KV cache bytes are high-entropy arithmetic data (FP16 or already-quantized), with no
byte-level repetition for a general-purpose compressor to find. The reading this project
was started from reports lz4/zstd ratios on real KV data in the single digits
(0.2-9.3%); that number has **not** been independently reproduced in this repository
yet - `bench-dummy` over real slot files is how we would check it.

Consequences:

- The zram tier is **placement, not compression**. It keeps slot files out of DRAM (and
  out of the page cache, with `posix_fadvise(DONTNEED)`); it does not make them smaller.
- The real size lever is **KV-cache quantization**, which llama.cpp already ships
  (`--cache-type-k` / `--cache-type-v`, e.g. `q8_0`). It is lossy but large, and it is
  done by the engine at the source. It must therefore appear in our benchmarks as a
  **control**: a speedup that lowering KV precision also delivers is not a speedup this
  project can claim.
- A structure-aware (KV-aware) compressor is V2 work, and its entry ticket is beating
  quantization at equal quality for equal size.

## Benchmark controls this project must report

Any "restore beats re-prefill" number is only meaningful next to:

1. the no-eviction baseline - what the device does today (OOM-kill, or cold re-prefill);
2. llama-swapd with the zram tier, and with the file tier;
3. **KV quantization** (`-ctk/-ctv q8_0` and `q4_0`) as the engine-level competitor;
4. THP on/off - 2 MiB pages change both eviction granularity and restore cost.

## Still to read in the paper

The contributions live in the eviction policy, the shared-buffer/unified-memory design
and the restore-path pipeline. Until those sections have been read against this
repository's design, treat "2.1-5.5x" as **the paper's result on the paper's workload**,
not as a property of this daemon.
