# Contributing to llama-swapd

Thanks for your interest! llama-swapd is an early-stage systems project and
every kind of contribution helps — code, benchmarks, hardware validation,
documentation, bug reports.

## Development setup

You need a Linux environment (the daemon talks to Linux-specific interfaces:
PSI, zram, madvise) with a stable Rust toolchain:

```bash
rustup update stable
cargo build
cargo test
cargo fmt --all
cargo clippy --all-targets -- -D warnings
```

CI enforces exactly these four commands, so please run them before opening a
PR. You can exercise the swap machinery without a model:

```bash
cargo run -- bench-dummy --size-mb 64 --block-mb 4 --backend file
cargo run -- psi-test        # needs PSI; triggers need root
```

## Where help is needed most

- **Hardware validation** — end-to-end runs on Jetson Orin/Nano, Raspberry Pi
  5 and other aarch64 edge boards; numbers go into `docs/bench.md`.
- **Compression profiling** — lz4/lzo/zstd ratio & throughput on real KV
  data (see docs/DESIGN.md §7).
- **V2 shim design** — the LD_PRELOAD agent for block-granularity eviction
  (docs/DESIGN.md §6). Design discussion welcome before code.
- **llama.cpp version drift** — the slot API is public but young; patches
  keeping the client in sync with upstream are valuable.

## Pull requests

- Keep PRs focused; one feature or fix per PR.
- For behavior changes, include how you tested it (command + device/kernel).
- New user-facing flags/config belong in `config/kvswapd.toml.example` and
  the README.
- Contributions are licensed under the repository license (MIT).
