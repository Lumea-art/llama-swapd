//! One file per swapped object. On a zram-backed filesystem (see
//! tools/setup_zram.sh) files land in kernel-compressed RAM; on SSD this is
//! the durable tier. Writes go to a temp file + atomic rename so a crash
//! never leaves a half-written object that looks complete.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;

use tracing::warn;

use crate::error::{Error, Result};
use crate::swap::backend::{BackendKind, SwapBackend};

pub struct FileBackend {
    dir: PathBuf,
    sizes: Mutex<HashMap<u64, usize>>,
}

impl FileBackend {
    pub fn new(dir: impl Into<PathBuf>) -> Result<Self> {
        let dir = dir.into();
        fs::create_dir_all(&dir).map_err(|e| {
            Error::Backend(format!("cannot create swap dir {}: {e}", dir.display()))
        })?;
        Ok(Self {
            dir,
            sizes: Mutex::new(HashMap::new()),
        })
    }

    fn path_for(&self, key: u64) -> PathBuf {
        self.dir.join(format!("block-{key:016x}.kvswap"))
    }
}

impl SwapBackend for FileBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::File
    }

    fn capacity(&self) -> Option<u64> {
        None
    }

    fn used(&self) -> u64 {
        self.sizes.lock().unwrap().values().sum::<usize>() as u64
    }

    fn len(&self) -> usize {
        self.sizes.lock().unwrap().len()
    }

    fn put(&self, key: u64, data: &[u8]) -> Result<()> {
        let final_path = self.path_for(key);
        let tmp_path = self.dir.join(format!(".tmp-{key:016x}"));
        {
            let mut f = File::create(&tmp_path)
                .map_err(|e| Error::Backend(format!("create {}: {e}", tmp_path.display())))?;
            f.write_all(data)
                .map_err(|e| Error::Backend(format!("write {}: {e}", tmp_path.display())))?;
            // No fsync on purpose: this is a cache tier — losing an object
            // only costs a cold re-prefill, never correctness.
        }
        fs::rename(&tmp_path, &final_path)
            .map_err(|e| Error::Backend(format!("rename {}: {e}", final_path.display())))?;
        self.sizes.lock().unwrap().insert(key, data.len());
        Ok(())
    }

    fn get(&self, key: u64, buf: &mut [u8]) -> Result<()> {
        let mut f = File::open(self.path_for(key))
            .map_err(|e| Error::Backend(format!("open block {key}: {e}")))?;
        f.read_exact(buf)
            .map_err(|e| Error::Backend(format!("read block {key}: {e}")))?;
        Ok(())
    }

    fn remove(&self, key: u64) -> Result<()> {
        match fs::remove_file(self.path_for(key)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.sizes.lock().unwrap().remove(&key);
                return Ok(());
            }
            Err(e) => {
                warn!("remove block {key}: {e}");
                return Err(Error::Backend(format!("remove block {key}: {e}")));
            }
        }
        self.sizes.lock().unwrap().remove(&key);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("kvswapd-test-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn roundtrip_put_get_remove() {
        let dir = tmpdir("rt");
        let be = FileBackend::new(&dir).unwrap();
        let data = vec![7u8; 4096];
        be.put(1, &data).unwrap();
        be.put(2, b"hello").unwrap();
        assert_eq!(be.len(), 2);
        assert_eq!(be.used(), 4096 + 5);

        let mut out = vec![0u8; 4096];
        be.get(1, &mut out).unwrap();
        assert_eq!(out, data);

        be.remove(1).unwrap();
        assert_eq!(be.len(), 1);
        // Removing again is fine (missing key is not an error).
        be.remove(1).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn get_missing_is_error() {
        let dir = tmpdir("missing");
        let be = FileBackend::new(&dir).unwrap();
        let mut out = vec![0u8; 16];
        assert!(be.get(42, &mut out).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn put_overwrites() {
        let dir = tmpdir("overwrite");
        let be = FileBackend::new(&dir).unwrap();
        be.put(9, b"first").unwrap();
        be.put(9, b"second-version").unwrap();
        let mut out = vec![0u8; 14];
        be.get(9, &mut out).unwrap();
        assert_eq!(out, b"second-version");
        assert_eq!(be.used(), 14);
        let _ = fs::remove_dir_all(&dir);
    }
}
