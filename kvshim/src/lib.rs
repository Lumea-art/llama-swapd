//! `LD_PRELOAD` shim for block-granularity eviction.
//!
//! A sidecar cannot `madvise` another process's address space, which is why the
//! MVP works at slot granularity. Loaded with `LD_PRELOAD`, this shim runs
//! *inside* llama-server, where `madvise` is legal, and gives the daemon a
//! handle on the KV allocation:
//!
//! 1. interpose `posix_memalign` (the allocator ggml actually uses - verified
//!    with `nm -D` on libggml-base.so) and remember every aligned allocation
//!    above a threshold;
//! 2. expose the registry on a Unix socket (`KVSHIM_SOCK`);
//! 3. `pageout <index> <offset> <len>` calls `madvise(MADV_PAGEOUT)` on that
//!    byte range, i.e. the kernel pushes those KV pages into swap/zram. The
//!    engine keeps reading them normally; the kernel faults them back.
//!
//! This is deliberately only the mechanism. Choosing *which* tokens to page out
//! is policy and stays in the daemon, exactly as with the slot API.

use std::ffi::c_void;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::sync::{Mutex, OnceLock};

/// Ignore allocations smaller than this: the KV cache is tens of MiB, whereas
/// logits and small tensors are a few KiB.
const MIN_TRACKED_BYTES: usize = 4 * 1024 * 1024;

/// `MADV_PAGEOUT` (Linux 5.4+). libc does not expose it on every target.
const MADV_PAGEOUT: libc::c_int = 21;

type PosixMemalign = unsafe extern "C" fn(*mut *mut c_void, usize, usize) -> libc::c_int;

#[derive(Debug, Clone, Copy)]
struct Alloc {
    ptr: usize,
    size: usize,
}

struct Shim {
    real: PosixMemalign,
    allocs: Mutex<Vec<Alloc>>,
}

static SHIM: OnceLock<&'static Shim> = OnceLock::new();

fn shim() -> &'static Shim {
    SHIM.get_or_init(|| {
        let sym = unsafe { libc::dlsym(libc::RTLD_NEXT, c"posix_memalign".as_ptr()) };
        assert!(
            !sym.is_null(),
            "kvshim: could not resolve the real posix_memalign"
        );
        let real: PosixMemalign = unsafe { std::mem::transmute(sym) };
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real,
            allocs: Mutex::new(Vec::new()),
        }));
        start_control_socket(shim);
        shim
    })
}

fn record(shim: &'static Shim, ptr: *mut c_void, size: usize) {
    if size < MIN_TRACKED_BYTES {
        return;
    }
    let mut allocs = shim.allocs.lock().unwrap();
    // ggml routes through both posix_memalign and its own wrapper; keep one
    // entry per address.
    if allocs.iter().any(|a| a.ptr == ptr as usize) {
        return;
    }
    allocs.push(Alloc {
        ptr: ptr as usize,
        size,
    });
}

/// The interposed allocator. Same contract as POSIX: returns 0 on success and
/// writes the pointer through `memptr`.
///
/// # Safety
/// `memptr` must be a valid, writable pointer, as with the libc function.
#[no_mangle]
pub unsafe extern "C" fn posix_memalign(
    memptr: *mut *mut c_void,
    alignment: usize,
    size: usize,
) -> libc::c_int {
    let shim = shim();
    let rc = (shim.real)(memptr, alignment, size);
    if rc == 0 && !memptr.is_null() {
        record(shim, *memptr, size);
    }
    rc
}

fn start_control_socket(shim: &'static Shim) {
    let Ok(path) = std::env::var("KVSHIM_SOCK") else {
        return;
    };
    let _ = std::fs::remove_file(&path);
    let Ok(listener) = UnixListener::bind(&path) else {
        return;
    };
    std::thread::Builder::new()
        .name("kvshim-control".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut out = stream.try_clone().expect("clone control stream");
                let reader = BufReader::new(stream);
                for line in reader.lines().map_while(std::result::Result::ok) {
                    let reply = handle(shim, line.trim());
                    if out.write_all(reply.as_bytes()).is_err() {
                        break;
                    }
                    let _ = out.flush();
                }
            }
        })
        .ok();
}

fn handle(shim: &'static Shim, line: &str) -> String {
    let mut parts = line.split_whitespace();
    match parts.next().unwrap_or("") {
        "ping" => "ok pong\n".to_owned(),
        "list" => {
            let allocs = shim.allocs.lock().unwrap();
            let mut s = format!("ok {}\n", allocs.len());
            for (i, a) in allocs.iter().enumerate() {
                s.push_str(&format!("{} {:#x} {}\n", i, a.ptr, a.size));
            }
            s
        }
        "pageout" => {
            let idx: usize = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => return "err usage: pageout <index> <offset> <len>\n".to_owned(),
            };
            let off: usize = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            let len: usize = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => return "err usage: pageout <index> <offset> <len>\n".to_owned(),
            };
            let alloc = {
                let allocs = shim.allocs.lock().unwrap();
                match allocs.get(idx) {
                    Some(a) => *a,
                    None => return format!("err no allocation {idx}\n"),
                }
            };
            if off >= alloc.size || len == 0 || off + len > alloc.size {
                return format!(
                    "err range {off}+{len} outside allocation of {}\n",
                    alloc.size
                );
            }
            let addr = alloc.ptr + off;
            let page = 4096;
            let start = addr & !(page - 1);
            let end = (addr + len + page - 1) & !(page - 1);
            let ret = unsafe { libc::madvise(start as *mut c_void, end - start, MADV_PAGEOUT) };
            if ret == 0 {
                format!("ok paged_out {}\n", (end - start) / 1024)
            } else {
                format!("err madvise failed: {}\n", std::io::Error::last_os_error())
            }
        }
        other => format!("err unknown command {other}\n"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_allocations_are_not_tracked() {
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
        }));
        let mut buf = [0u8; 64];
        let ptr = buf.as_mut_ptr() as *mut c_void;
        record(shim, ptr, MIN_TRACKED_BYTES - 1);
        assert!(shim.allocs.lock().unwrap().is_empty());
        record(shim, ptr, MIN_TRACKED_BYTES);
        assert_eq!(shim.allocs.lock().unwrap().len(), 1);
        // The same address is recorded once.
        record(shim, ptr, MIN_TRACKED_BYTES);
        assert_eq!(shim.allocs.lock().unwrap().len(), 1);
    }

    #[test]
    fn bad_commands_are_rejected() {
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
        }));
        assert!(handle(shim, "pageout 0 0 4096").starts_with("err no allocation"));
        assert!(handle(shim, "pageout x").starts_with("err usage"));
        assert!(handle(shim, "nope").starts_with("err unknown"));
        assert_eq!(handle(shim, "ping"), "ok pong\n");
    }

    unsafe extern "C" fn dummy_real(_p: *mut *mut c_void, _a: usize, _s: usize) -> libc::c_int {
        0
    }
}
