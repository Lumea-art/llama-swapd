//! Daemon configuration (TOML). Every field has a default, so partial
//! configuration files are accepted. See `config/kvswapd.toml.example`.
//!
//! Precedence: config file < CLI flags (CLI flags override these fields).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::swap::BackendKind;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub psi: PsiConfig,
    pub swap: SwapConfig,
    pub llama: LlamaConfig,
    pub proxy: ProxyConfig,
    pub restore: RestoreConfig,
    pub log: LogConfig,
}

impl Config {
    /// Load from a TOML file; `None` uses the built-in defaults.
    pub fn load(path: Option<&str>) -> Result<Self> {
        let cfg = match path {
            None => Config::default(),
            Some(p) => {
                let text = std::fs::read_to_string(p)
                    .map_err(|e| Error::Config(format!("cannot read {p}: {e}")))?;
                toml::from_str(&text)
                    .map_err(|e| Error::Config(format!("cannot parse {p}: {e}")))?
            }
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.llama.port == 0 {
            return Err(Error::Config("llama.port must be non-zero".into()));
        }
        if self.proxy.enabled {
            self.proxy
                .listen
                .parse::<std::net::SocketAddr>()
                .map_err(|_| {
                    Error::Config(format!(
                        "proxy.listen {:?} is not a valid socket address",
                        self.proxy.listen
                    ))
                })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PsiConfig {
    /// Pressure file. Triggers need root + Linux >= 5.2; without them the
    /// daemon falls back to periodic sampling.
    pub source: PathBuf,
    /// Trigger: wake when tasks stall >= stall_us within a window_us window.
    pub trigger_stall_us: u64,
    pub trigger_window_us: u64,
    /// Fallback sampling interval.
    pub sample_interval_ms: u64,
    /// In sampling mode, act when `some avg10` exceeds this percentage.
    pub sample_threshold_avg10: f64,
}

impl Default for PsiConfig {
    fn default() -> Self {
        Self {
            source: PathBuf::from("/proc/pressure/memory"),
            trigger_stall_us: 50_000,
            trigger_window_us: 1_000_000,
            sample_interval_ms: 200,
            sample_threshold_avg10: 20.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SwapMode {
    /// Slot-granularity via llama-server's HTTP API (MVP).
    #[default]
    Slot,
    /// Block-granularity via the injected shim (V2, see docs/DESIGN.md).
    Block,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SwapConfig {
    pub mode: SwapMode,
    /// Storage backend for kvswapd-managed blocks.
    pub backend: BackendKind,
    /// Ideally the zram-backed mount created by tools/setup_zram.sh.
    pub swap_dir: PathBuf,
    /// Dedicated zram device for backend = "zram" (tools/setup_zram.sh --raw).
    pub zram_device: PathBuf,
    /// Blocks/slots idle longer than this become eviction candidates.
    pub cold_age_ms: u64,
    /// Max slots evicted per pressure event.
    pub max_evict_per_event: u32,
    /// Hysteresis: minimum delay between two pressure-driven evictions.
    pub min_evict_interval_ms: u64,
    /// POST `?action=erase` after a successful save (frees resident KV).
    pub erase_after_save: bool,
}

impl Default for SwapConfig {
    fn default() -> Self {
        Self {
            mode: SwapMode::Slot,
            backend: BackendKind::File,
            swap_dir: PathBuf::from("/var/cache/kvswapd"),
            zram_device: PathBuf::from("/dev/zram0"),
            cold_age_ms: 30_000,
            max_evict_per_event: 1,
            min_evict_interval_ms: 2_000,
            erase_after_save: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaConfig {
    pub host: String,
    pub port: u16,
    /// How long to wait for /health on startup.
    pub startup_timeout_secs: u64,
    /// How often to poll /slots to track idleness (LRU basis).
    pub slots_poll_ms: u64,
    pub connect_timeout_secs: u64,
    /// The directory passed to `llama-server --slot-save-path`. When set, a
    /// save is staged as `<name>.tmp`, checked against `n_written`, fsynced and
    /// renamed into place before the resident KV is erased. When unset the
    /// daemon cannot verify or atomically commit the server's file, so it
    /// saves in place (the pre-0.2 behaviour).
    pub slot_dir: Option<std::path::PathBuf>,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            startup_timeout_secs: 60,
            slots_poll_ms: 2_000,
            connect_timeout_secs: 5,
            slot_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProxyConfig {
    /// Reverse proxy in front of llama-server; restores swapped slots before
    /// forwarding requests. Point clients at `listen` instead of llama.port.
    pub enabled: bool,
    pub listen: String,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            listen: "127.0.0.1:8081".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RestoreConfig {
    /// Block-mode restore worker pool (V2).
    pub workers: usize,
    /// Lock restored blocks in RAM.
    pub mlock: bool,
}

impl Default for RestoreConfig {
    fn default() -> Self {
        Self {
            workers: 1,
            mlock: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LogConfig {
    pub level: String,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            level: "info".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_config() {
        let cfg: Config = toml::from_str(include_str!("../config/kvswapd.toml.example"))
            .expect("example config parses");
        cfg.validate().expect("example config validates");
        assert_eq!(cfg.llama.port, 8080);
        assert_eq!(cfg.swap.mode, SwapMode::Slot);
        assert_eq!(cfg.swap.backend, BackendKind::File);
    }

    #[test]
    fn partial_file_takes_defaults() {
        let cfg: Config = toml::from_str("[llama]\nport = 9090\n").unwrap();
        assert_eq!(cfg.llama.port, 9090);
        assert_eq!(cfg.psi.trigger_stall_us, 50_000);
        assert_eq!(cfg.proxy.listen, "127.0.0.1:8081");
    }

    #[test]
    fn rejects_bad_listen_address() {
        let cfg: Config = toml::from_str("[proxy]\nenabled = true\nlisten = \"nope\"\n").unwrap();
        assert!(cfg.validate().is_err());
    }
}
