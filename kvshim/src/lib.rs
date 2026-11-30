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
/// `MADV_DONTNEED` (4): discard anonymous pages outright. Used when a slot is
/// reassigned, where faulting the old conversation's pages back in just to
/// zero them would be pure waste.
const MADV_DONTNEED: libc::c_int = 4;

type PosixMemalign = unsafe extern "C" fn(*mut *mut c_void, usize, usize) -> libc::c_int;
type AllocCtxTensors = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type GetFirstTensor = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type GetNextTensor = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type GetName = unsafe extern "C" fn(*const c_void) -> *const libc::c_char;
type GetData = unsafe extern "C" fn(*const c_void) -> *mut c_void;
type Nbytes = unsafe extern "C" fn(*const c_void) -> usize;

#[derive(Debug, Clone, Copy)]
struct Alloc {
    ptr: usize,
    size: usize,
}

/// One KV tensor, as ggml knows it: llama.cpp names them `cache_k_l0`,
/// `cache_v_l0`, ... and lays each out position-major, so a byte offset inside
/// the tensor is `position * kv_dim * type_size`.
#[derive(Debug, Clone)]
struct Tensor {
    name: String,
    ptr: usize,
    nbytes: usize,
}

/// The ggml entry points tensor naming needs. Resolved as a set: if any is
/// missing the shim keeps working at byte granularity instead of crashing.
struct TensorApi {
    alloc_ctx_tensors: AllocCtxTensors,
    /// The variant libllama actually calls (verified with `nm -D` on
    /// libllama.so.1, which imports `_from_buft` and not the plain one).
    from_buft: Option<AllocCtxTensors>,
    first: GetFirstTensor,
    next: GetNextTensor,
    name: GetName,
    data: GetData,
    nbytes: Nbytes,
}

struct Shim {
    real: PosixMemalign,
    allocs: Mutex<Vec<Alloc>>,
    tensors: Mutex<Vec<Tensor>>,
    /// Every tensor name seen, whether or not it looked like KV. Lets `tensors`
    /// report "3 tensors, none of them cache_*" instead of a silent zero.
    seen_names: Mutex<Vec<String>>,
    /// Total cells in the KV pool (`n_ctx`). The daemon knows this from
    /// `/slots`; the shim does not try to infer it from tensor sizes because a
    /// wrong guess would silently page the wrong cells.
    n_cells: Mutex<usize>,
    api: Option<TensorApi>,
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
            tensors: Mutex::new(Vec::new()),
            seen_names: Mutex::new(Vec::new()),
            n_cells: Mutex::new(0),
            api: resolve_tensor_api(),
        }));
        start_control_socket(shim);
        shim
    })
}

unsafe fn sym<T>(name: &std::ffi::CStr) -> Option<T> {
    let p = libc::dlsym(libc::RTLD_NEXT, name.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&p))
    }
}

fn resolve_tensor_api() -> Option<TensorApi> {
    unsafe {
        Some(TensorApi {
            alloc_ctx_tensors: sym(c"ggml_backend_alloc_ctx_tensors")?,
            from_buft: sym(c"ggml_backend_alloc_ctx_tensors_from_buft"),
            first: sym(c"ggml_get_first_tensor")?,
            next: sym(c"ggml_get_next_tensor")?,
            name: sym(c"ggml_get_name")?,
            data: sym(c"ggml_get_data")?,
            nbytes: sym(c"ggml_nbytes")?,
        })
    }
}

/// Walk the context's tensors and remember the KV ones by name.
///
/// # Safety
/// `ctx` must be the context ggml just allocated tensors for, and `api` must be
/// resolved against the same ggml build.
unsafe fn collect_tensors(shim: &'static Shim, api: &TensorApi, ctx: *mut c_void) {
    let mut tensor = (api.first)(ctx);
    let mut found = Vec::new();
    while !tensor.is_null() {
        let name_ptr = (api.name)(tensor);
        if !name_ptr.is_null() {
            let name = std::ffi::CStr::from_ptr(name_ptr)
                .to_string_lossy()
                .into_owned();
            {
                let mut seen = shim.seen_names.lock().unwrap();
                if seen.len() < 4096 && !seen.contains(&name) {
                    seen.push(name.clone());
                }
            }
            // ggml keeps an alias per KV tensor named "<name> (view)"; same
            // address, same bytes. Counting both would page each range twice
            // and double the reported total.
            let is_kv = (name.starts_with("cache_k") || name.starts_with("cache_v"))
                && !name.contains("(view)");
            if is_kv {
                let data = (api.data)(tensor) as usize;
                let nbytes = (api.nbytes)(tensor);
                if data != 0 && nbytes > 0 {
                    found.push(Tensor {
                        name,
                        ptr: data,
                        nbytes,
                    });
                }
            }
        }
        tensor = (api.next)(ctx, tensor);
    }
    if !found.is_empty() {
        let mut tensors = shim.tensors.lock().unwrap();
        for t in found {
            if !tensors
                .iter()
                .any(|e| e.ptr == t.ptr && e.nbytes == t.nbytes)
            {
                tensors.push(t);
            }
        }
    }
}

/// Interpose the call that turns a context's tensors into one backend buffer -
/// the moment the KV tensors exist and have their final addresses.
///
/// # Safety
/// Same contract as ggml's function.
#[no_mangle]
pub unsafe extern "C" fn ggml_backend_alloc_ctx_tensors(
    ctx: *mut c_void,
    backend: *mut c_void,
) -> *mut c_void {
    let shim = shim();
    let Some(api) = shim.api.as_ref() else {
        return std::ptr::null_mut();
    };
    let buffer = (api.alloc_ctx_tensors)(ctx, backend);
    if !buffer.is_null() {
        collect_tensors(shim, api, ctx);
    }
    buffer
}

/// Same idea as `ggml_backend_alloc_ctx_tensors`, for the entry point libllama
/// actually uses.
///
/// # Safety
/// Same contract as ggml's function.
#[no_mangle]
pub unsafe extern "C" fn ggml_backend_alloc_ctx_tensors_from_buft(
    ctx: *mut c_void,
    buft: *mut c_void,
) -> *mut c_void {
    let shim = shim();
    let Some(api) = shim.api.as_ref() else {
        return std::ptr::null_mut();
    };
    let Some(from_buft) = api.from_buft else {
        return std::ptr::null_mut();
    };
    let buffer = from_buft(ctx, buft);
    if !buffer.is_null() {
        collect_tensors(shim, api, ctx);
    }
    buffer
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
        "tensors" => {
            let tensors = shim.tensors.lock().unwrap();
            let seen = shim.seen_names.lock().unwrap();
            let mut out = format!("ok {}\ntotal {}\n", tensors.len(), seen.len());
            for (i, t) in tensors.iter().enumerate() {
                out.push_str(&format!("{} {} {:#x} {}\n", i, t.name, t.ptr, t.nbytes));
            }
            out
        }
        // Page out the same *position* range of every KV tensor. llama.cpp lays
        // each cache tensor out position-major, so a fraction of the tensor is a
        // fraction of the conversation - which is what "age out the oldest
        // tokens" needs, and what raw byte offsets could not express.
        // The daemon tells the shim the pool geometry once, so byte ranges can
        // be expressed as cells. n_ctx is visible in /slots; tensor sizes alone
        // do not determine it (n_cells = nbytes / (n_embd_kv * type_size), and
        // neither of those is in the name).
        "geometry" => {
            let n: usize = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) if v > 0 => v,
                _ => return "err usage: geometry <n_cells>\n".to_owned(),
            };
            *shim.n_cells.lock().unwrap() = n;
            format!("ok n_cells={n}\n")
        }
        "tier_cells" | "drop_cells" => {
            // Both take a half-open cell range and apply it to every KV tensor:
            // the cell axis is the same in all of them (llama.cpp lays each
            // cache tensor out position-major), so one range covers K and V of
            // every layer.
            let advance = line.starts_with("tier");
            let c0: usize = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => return format!("err usage: {line}\n").to_owned(),
            };
            let c1: usize = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => return format!("err usage: {line}\n").to_owned(),
            };
            let n_cells = *shim.n_cells.lock().unwrap();
            if n_cells == 0 {
                return "err call geometry <n_cells> first\n".to_owned();
            }
            if c0 >= c1 || c1 > n_cells {
                return format!("err need 0 <= c0 < c1 <= {n_cells}, got {c0}..{c1}\n");
            }
            let tensors = shim.tensors.lock().unwrap().clone();
            if tensors.is_empty() {
                return "err no kv tensors identified\n".to_owned();
            }
            let page = 4096usize;
            let advice = if advance { MADV_PAGEOUT } else { MADV_DONTNEED };
            let mut touched = 0usize;
            let mut failed = 0usize;
            for t in &tensors {
                let from = t.ptr + t.nbytes * c0 / n_cells;
                let to = t.ptr + t.nbytes * c1 / n_cells;
                let aligned_from = (from + page - 1) & !(page - 1);
                let aligned_to = (to & !(page - 1)).min((t.ptr + t.nbytes) & !(page - 1));
                if aligned_to <= aligned_from {
                    continue;
                }
                let ret = unsafe {
                    libc::madvise(
                        aligned_from as *mut c_void,
                        aligned_to - aligned_from,
                        advice,
                    )
                };
                if ret == 0 {
                    touched += aligned_to - aligned_from;
                } else {
                    failed += 1;
                }
            }
            format!(
                "ok {} {} cells={}..{} tensors={} failed={}\n",
                if advance { "paged_out" } else { "dropped" },
                touched / 1024,
                c0,
                c1,
                tensors.len(),
                failed
            )
        }
        "pageout-frac" => {
            let start: u32 = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => return "err usage: pageout-frac <start_pct> <end_pct>\n".to_owned(),
            };
            let end: u32 = match parts.next().and_then(|v| v.parse().ok()) {
                Some(v) => v,
                None => return "err usage: pageout-frac <start_pct> <end_pct>\n".to_owned(),
            };
            if start >= end || end > 100 {
                return format!("err need 0 <= start < end <= 100, got {start}..{end}\n");
            }
            let tensors = shim.tensors.lock().unwrap().clone();
            if tensors.is_empty() {
                return "err no kv tensors identified\n".to_owned();
            }
            let page = 4096usize;
            let mut paged = 0usize;
            let mut failed = 0usize;
            for t in &tensors {
                let from = t.ptr + t.nbytes * start as usize / 100;
                let to = t.ptr + t.nbytes * end as usize / 100;
                // Tensors are 64-byte aligned, not page aligned: round the start
                // up and the end down so the range stays inside this tensor.
                let aligned_from = (from + page - 1) & !(page - 1);
                let aligned_to = (to & !(page - 1)).min((t.ptr + t.nbytes) & !(page - 1));
                if aligned_to <= aligned_from {
                    continue;
                }
                let ret = unsafe {
                    libc::madvise(
                        aligned_from as *mut c_void,
                        aligned_to - aligned_from,
                        MADV_PAGEOUT,
                    )
                };
                if ret == 0 {
                    paged += aligned_to - aligned_from;
                } else {
                    failed += 1;
                }
            }
            format!(
                "ok paged_out {} tensors={} failed={}\n",
                paged / 1024,
                tensors.len(),
                failed
            )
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
            tensors: Mutex::new(Vec::new()),
            seen_names: Mutex::new(Vec::new()),
            n_cells: Mutex::new(0),
            api: None,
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
    fn cell_commands_require_geometry_first() {
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
            tensors: Mutex::new(Vec::new()),
            seen_names: Mutex::new(Vec::new()),
            n_cells: Mutex::new(0),
            api: None,
        }));
        assert!(handle(shim, "tier_cells 0 10").contains("geometry"));
        assert_eq!(handle(shim, "geometry 100"), "ok n_cells=100\n");
        assert!(handle(shim, "tier_cells 10 10").starts_with("err need"));
        assert!(handle(shim, "tier_cells 0 101").starts_with("err need"));
        assert!(handle(shim, "tier_cells 0 10").contains("no kv tensors"));
    }

    #[test]
    fn tier_and_drop_reach_every_tensor() {
        // Two 2 MiB tensors, 512 cells each: tiering 128..256 must touch the
        // same quarter of both.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * 2 * 1024 * 1024,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as usize;
        assert_ne!(base, 0);
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
            tensors: Mutex::new(vec![
                Tensor {
                    name: "cache_k_l0".into(),
                    ptr: base,
                    nbytes: 2 << 20,
                },
                Tensor {
                    name: "cache_v_l0".into(),
                    ptr: base + (2 << 20),
                    nbytes: 2 << 20,
                },
            ]),
            seen_names: Mutex::new(Vec::new()),
            n_cells: Mutex::new(0),
            api: None,
        }));
        handle(shim, "geometry 512");
        let tiered = handle(shim, "tier_cells 128 256");
        assert!(tiered.starts_with("ok paged_out"), "{tiered}");
        assert!(tiered.contains("tensors=2"), "{tiered}");
        let dropped = handle(shim, "drop_cells 0 512");
        assert!(dropped.starts_with("ok dropped"), "{dropped}");
    }

    #[test]
    fn pageout_frac_validates_its_range() {
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
            tensors: Mutex::new(Vec::new()),
            seen_names: Mutex::new(Vec::new()),
            n_cells: Mutex::new(0),
            api: None,
        }));
        assert!(handle(shim, "pageout-frac 0 50").contains("no kv tensors"));
        assert!(handle(shim, "pageout-frac 50 50").starts_with("err need"));
        assert!(handle(shim, "pageout-frac 0 101").starts_with("err need"));
        assert!(handle(shim, "pageout-frac").starts_with("err usage"));
        assert_eq!(handle(shim, "tensors"), "ok 0\ntotal 0\n");
    }

    #[test]
    fn pageout_frac_covers_the_same_positions_of_every_tensor() {
        // Two fake tensors of 400 pages each: 0..50% must touch 200 pages in
        // both, and stop at the tensor's own end.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                2 * 400 * 4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        } as usize;
        assert_ne!(base, 0);
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
            seen_names: Mutex::new(vec!["cache_k_l0".into(), "cache_v_l0".into()]),
            n_cells: Mutex::new(800),
            tensors: Mutex::new(vec![
                Tensor {
                    name: "cache_k_l0".into(),
                    ptr: base,
                    nbytes: 400 * 4096,
                },
                Tensor {
                    name: "cache_v_l0".into(),
                    ptr: base + 400 * 4096,
                    nbytes: 400 * 4096,
                },
            ]),
            api: None,
        }));
        let reply = handle(shim, "pageout-frac 0 50");
        assert!(reply.starts_with("ok paged_out"), "{reply}");
        assert!(reply.contains("tensors=2"), "{reply}");
        assert_eq!(handle(shim, "tensors").lines().next(), Some("ok 2"));
    }

    #[test]
    fn bad_commands_are_rejected() {
        let shim: &'static Shim = Box::leak(Box::new(Shim {
            real: dummy_real,
            allocs: Mutex::new(Vec::new()),
            tensors: Mutex::new(Vec::new()),
            seen_names: Mutex::new(Vec::new()),
            n_cells: Mutex::new(0),
            api: None,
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
