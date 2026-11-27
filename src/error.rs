use thiserror::Error;

/// Convenience alias used across the crate.
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Error)]
pub enum Error {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("nix error: {0}")]
    Nix(#[from] nix::errno::Errno),

    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("psi error: {0}")]
    Psi(String),

    #[error("config error: {0}")]
    Config(String),

    #[error("swap backend error: {0}")]
    Backend(String),

    #[error("llama-server ipc error: {0}")]
    Ipc(String),

    #[error("{0}")]
    Other(String),
}
