//! llama-swapd binary entry point.

use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use llama_swapd::bench::{self, BenchParams};
use llama_swapd::config::{Config, PsiConfig};
use llama_swapd::daemon::{self, RunOptions};
use llama_swapd::error::{Error, Result};
use llama_swapd::ipc::llama_ipc::LlamaClient;
use llama_swapd::psi::watcher::PsiWatcher;
use llama_swapd::swap::BackendKind;

#[derive(Parser)]
#[command(
    name = "llama-swapd",
    version,
    about = "On-device KV-cache swap daemon for llama.cpp on memory-constrained edge devices"
)]
struct Cli {
    /// Path to a TOML config file (defaults are built in).
    #[arg(short, long)]
    config: Option<String>,

    /// Override the log level (trace|debug|info|warn|error).
    #[arg(long)]
    log_level: Option<String>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Watch PSI pressure, evict idle llama-server slots to swap storage,
    /// and restore them on demand via the built-in proxy.
    Run(RunArgs),
    /// Print PSI wake-ups and their latency (week-1 validation; try
    /// `stress-ng --vm 1 --vm-bytes 80%` in another terminal).
    PsiTest(PsiTestArgs),
    /// Round-trip swap benchmark on in-process dummy buffers (week-3
    /// validation, no model required).
    BenchDummy(BenchDummyArgs),
    /// Inspect llama-server slots; optionally restore or evict one manually.
    Slots(SlotsArgs),
}

#[derive(Args)]
struct RunArgs {
    /// llama-server port.
    #[arg(long, default_value_t = 8080)]
    llama_port: u16,

    /// Disable the built-in restore proxy.
    #[arg(long)]
    no_proxy: bool,

    /// Proxy listen address.
    #[arg(long, default_value = "127.0.0.1:8081")]
    proxy_listen: String,

    /// Restore swapped slots back into llama-server on shutdown.
    #[arg(long)]
    restore_on_exit: bool,

    /// Swap storage directory (ideally the zram-backed mount from
    /// tools/setup_zram.sh). Note: llama-server writes slot files into its
    /// own --slot-save-path; this dir is for kvswapd's own bookkeeping and
    /// the block backend.
    #[arg(long, default_value = "/var/cache/kvswapd")]
    swap_dir: String,

    /// Minimum delay between two pressure-driven evictions (hysteresis).
    #[arg(long, default_value_t = 2000)]
    evict_cooldown_ms: u64,

    /// Max slots evicted per pressure event.
    #[arg(long, default_value_t = 1)]
    max_evict_per_event: u32,
}

#[derive(Args)]
struct PsiTestArgs {
    /// PSI trigger stall threshold in microseconds.
    #[arg(long, default_value_t = 50_000)]
    stall_us: u64,

    /// PSI trigger window in microseconds.
    #[arg(long, default_value_t = 1_000_000)]
    window_us: u64,

    /// Fallback sampling interval (used when triggers are unavailable).
    #[arg(long, default_value_t = 200)]
    sample_ms: u64,
}

#[derive(Args)]
struct BenchDummyArgs {
    /// Total buffer size in MiB.
    #[arg(long, default_value_t = 128)]
    size_mb: usize,

    /// Block size in MiB.
    #[arg(long, default_value_t = 8)]
    block_mb: usize,

    /// Swap backend: file or zram.
    #[arg(long, default_value = "file")]
    backend: String,

    /// Transparent Huge Page policy for the buffer: on (MADV_HUGEPAGE),
    /// off (MADV_NOHUGEPAGE, precise 4 KiB reclaim) or inherit.
    #[arg(long, default_value = "inherit")]
    thp: String,

    /// Directory for the file backend.
    #[arg(long, default_value = "/tmp/kvswapd-bench")]
    swap_dir: String,

    /// zram device for the zram backend (tools/setup_zram.sh --raw).
    #[arg(long, default_value = "/dev/zram0")]
    zram_device: String,

    /// Number of swap/restore rounds.
    #[arg(long, default_value_t = 3)]
    rounds: usize,

    /// Verify page drops and checksums.
    #[arg(long, default_value_t = true)]
    verify: bool,
}

#[derive(Args)]
struct SlotsArgs {
    /// llama-server host.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// llama-server port.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Restore this slot from its saved file before printing.
    #[arg(long)]
    restore: Option<u32>,

    /// Evict this slot (save + erase) — manual pressure, useful in tests.
    #[arg(long)]
    evict: Option<u32>,
}

fn main() {
    let cli = Cli::parse();

    let cfg = match Config::load(cli.config.as_deref()) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("config error: {e}");
            std::process::exit(1);
        }
    };

    let level = cli.log_level.unwrap_or_else(|| cfg.log.level.clone());
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_new(&level).unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let result = match cli.command {
        Command::Run(args) => {
            let mut cfg = cfg;
            cfg.llama.port = args.llama_port;
            cfg.proxy.enabled = !args.no_proxy;
            cfg.proxy.listen = args.proxy_listen;
            cfg.swap.swap_dir = args.swap_dir.into();
            cfg.swap.min_evict_interval_ms = args.evict_cooldown_ms;
            cfg.swap.max_evict_per_event = args.max_evict_per_event;
            tokio_run(daemon::run(
                cfg,
                RunOptions {
                    restore_on_exit: args.restore_on_exit,
                },
            ))
        }
        Command::PsiTest(args) => {
            let mut cfg = cfg;
            cfg.psi.trigger_stall_us = args.stall_us;
            cfg.psi.trigger_window_us = args.window_us;
            cfg.psi.sample_interval_ms = args.sample_ms;
            psi_test(cfg.psi)
        }
        Command::BenchDummy(args) => bench_dummy(args),
        Command::Slots(args) => {
            let mut cfg = cfg;
            cfg.llama.host = args.host.clone();
            cfg.llama.port = args.port;
            tokio_run(slots_cmd(cfg, args))
        }
    };

    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn tokio_run<F>(fut: F) -> Result<()>
where
    F: std::future::Future<Output = Result<()>>,
{
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    rt.block_on(fut)
}

fn psi_test(cfg: PsiConfig) -> Result<()> {
    let mut watcher = PsiWatcher::open(&cfg)?;
    if watcher.trigger_armed() {
        println!(
            "PSI trigger armed (stall {}us / window {}us) — Ctrl-C to stop. \
             Generate pressure: stress-ng --vm 1 --vm-bytes 80% --timeout 30s",
            cfg.trigger_stall_us, cfg.trigger_window_us
        );
    } else {
        println!(
            "PSI trigger unavailable — sampling every {}ms. Ctrl-C to stop.",
            cfg.sample_interval_ms
        );
    }
    loop {
        let t0 = Instant::now();
        let snap = watcher.wait()?;
        let waited = t0.elapsed();
        println!(
            "{:>10.3} ms since last wake | triggered={} | {}",
            waited.as_secs_f64() * 1000.0,
            snap.triggered,
            snap.summary()
        );
    }
}

fn bench_dummy(args: BenchDummyArgs) -> Result<()> {
    let backend = match args.backend.as_str() {
        "file" => BackendKind::File,
        "zram" => BackendKind::Zram,
        other => {
            return Err(Error::Config(format!(
                "unknown backend {other:?} (file|zram)"
            )))
        }
    };
    bench::run(BenchParams {
        size_mb: args.size_mb,
        block_mb: args.block_mb,
        backend,
        thp: bench::ThpMode::parse(&args.thp)?,
        swap_dir: args.swap_dir,
        zram_device: args.zram_device,
        rounds: args.rounds,
        verify: args.verify,
    })
}

async fn slots_cmd(cfg: Config, args: SlotsArgs) -> Result<()> {
    let client = LlamaClient::new(&cfg.llama)?;
    client
        .wait_healthy(Duration::from_secs(cfg.llama.startup_timeout_secs))
        .await?;

    if let Some(id) = args.evict {
        let filename = format!("slot-{id}.kv");
        client.save_slot(id, &filename).await?;
        match client.erase_slot(id).await {
            Ok(()) => println!("slot {id}: saved to {filename} and erased"),
            Err(e) => {
                println!("slot {id}: saved to {filename}; erase failed ({e}) — memory not freed")
            }
        }
    }
    if let Some(id) = args.restore {
        let filename = format!("slot-{id}.kv");
        client.restore_slot(id, &filename).await?;
        println!("slot {id}: restored from {filename}");
    }

    let slots = client.slots().await?;
    println!("{:<6} {:<8} {:<8} processing", "slot", "n_ctx", "n_past");
    for s in slots {
        println!(
            "{:<6} {:<8} {:<8} {}",
            s.id, s.n_ctx, s.n_past, s.is_processing
        );
    }
    Ok(())
}
