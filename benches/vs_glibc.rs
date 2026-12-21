//! Ultra-fast (~0.5s full suite, ~0.1s `--fleet`) apples-to-apples benchmark
//! comparing `faststrings` against system libc (`glibc` on Linux, `libSystem` on macOS) across:
//! 1. Realistic mixed-size fleet traces sampled from the empirical P50/P80/P85/P90/tail curve
//!    (stresses branch predictor & icache with varied sizes and alignments).
//! 2. Fixed-size sweeps across `0..=4096` bytes (aligned & unaligned), plus a random-size
//!    `257..=1024B` trace for `memcpy` / `memset` whose bulk loop trip count and tail length
//!    the branch predictor cannot learn.
//! 3. Opt-in `--large` sweeps across `16 KiB..=256 MiB` (hot-reused, ping-pong, cold-streaming
//!    outside LLC, unaligned, and overlapping) with throughput in GB/s.
//!
//! Both `faststrings` and system libc are invoked through `extern "C"` function pointers
//! passed via `core::hint::black_box` so call overhead is identical on both sides.
//!
//! Usage:
//! ```text
//! cargo bench --bench vs_glibc               # run all 23 functions (21 on non-Linux) (fleet + sweep)
//! cargo bench --bench vs_glibc -- memcpy     # filter to specific function(s)
//! cargo bench --bench vs_glibc -- --fleet    # fleet distribution summary only
//! cargo bench --bench vs_glibc -- --large    # large buffers (16 KiB..=256 MiB) with GB/s
//! cargo bench --bench vs_glibc -- --large memcpy memset memmove
//! cargo bench --bench vs_glibc -- edge       # page-edge / null cases only (Linux, macOS)
//! ```
//!
//! Copying functions also run a "+ read dst" fleet trace that loads the start of `dst` after
//! each call and feeds it into the next call's address (store-to-load forwarding), and the full
//! run ends with buffers flush against a `PROT_NONE` page plus null `n == 0` calls (masked
//! vector accesses near an inaccessible page can take a microcode assist).

use core::ffi::c_int;
use core::hint::black_box;
use std::time::Instant;

#[allow(suspicious_runtime_symbol_definitions)]
unsafe extern "C" {
    #[link_name = "memcpy"]
    fn libc_memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    #[link_name = "memset"]
    fn libc_memset(dst: *mut u8, c: c_int, n: usize) -> *mut u8;
    #[link_name = "memcmp"]
    fn libc_memcmp(a: *const u8, b: *const u8, n: usize) -> c_int;
    #[link_name = "strlen"]
    fn libc_strlen(s: *const u8) -> usize;
    #[link_name = "strchr"]
    fn libc_strchr(s: *const u8, c: c_int) -> *const u8;
    #[link_name = "strrchr"]
    fn libc_strrchr(s: *const u8, c: c_int) -> *const u8;
    #[link_name = "strcpy"]
    fn libc_strcpy(dst: *mut u8, src: *const u8) -> *mut u8;
    #[link_name = "memmove"]
    fn libc_memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    #[link_name = "memchr"]
    fn libc_memchr(s: *const u8, c: c_int, n: usize) -> *const u8;
    #[cfg(target_os = "linux")]
    #[link_name = "memrchr"]
    fn libc_memrchr(s: *const u8, c: c_int, n: usize) -> *const u8;
    #[link_name = "strcmp"]
    fn libc_strcmp(a: *const u8, b: *const u8) -> c_int;
    #[link_name = "strncmp"]
    fn libc_strncmp(a: *const u8, b: *const u8, n: usize) -> c_int;
    #[link_name = "strnlen"]
    fn libc_strnlen(s: *const u8, maxlen: usize) -> usize;
    #[cfg(target_os = "linux")]
    #[link_name = "strchrnul"]
    fn libc_strchrnul(s: *const u8, c: c_int) -> *const u8;
    #[link_name = "stpcpy"]
    fn libc_stpcpy(dst: *mut u8, src: *const u8) -> *mut u8;
    #[link_name = "strncpy"]
    fn libc_strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    #[link_name = "stpncpy"]
    fn libc_stpncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    #[link_name = "strstr"]
    fn libc_strstr(haystack: *const u8, needle: *const u8) -> *const u8;
    #[link_name = "memmem"]
    fn libc_memmem(haystack: *const u8, hlen: usize, needle: *const u8, nlen: usize) -> *const u8;
    #[link_name = "memccpy"]
    fn libc_memccpy(dst: *mut u8, src: *const u8, c: c_int, n: usize) -> *mut u8;
    #[link_name = "strspn"]
    fn libc_strspn(s: *const u8, accept: *const u8) -> usize;
    #[link_name = "strcspn"]
    fn libc_strcspn(s: *const u8, reject: *const u8) -> usize;
    #[link_name = "strpbrk"]
    fn libc_strpbrk(s: *const u8, accept: *const u8) -> *const u8;
}

type MemcpyFn = unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8;
type MemsetFn = unsafe extern "C" fn(*mut u8, c_int, usize) -> *mut u8;
type MemcmpFn = unsafe extern "C" fn(*const u8, *const u8, usize) -> c_int;
type MemchrFn = unsafe extern "C" fn(*const u8, c_int, usize) -> *const u8;
type StrlenFn = unsafe extern "C" fn(*const u8) -> usize;
type StrnlenFn = unsafe extern "C" fn(*const u8, usize) -> usize;
type StrchrFn = unsafe extern "C" fn(*const u8, c_int) -> *const u8;
type StrcmpFn = unsafe extern "C" fn(*const u8, *const u8) -> c_int;
type StrcpyFn = unsafe extern "C" fn(*mut u8, *const u8) -> *mut u8;
type StrstrFn = unsafe extern "C" fn(*const u8, *const u8) -> *const u8;
type MemmemFn = unsafe extern "C" fn(*const u8, usize, *const u8, usize) -> *const u8;
type MemccpyFn = unsafe extern "C" fn(*mut u8, *const u8, c_int, usize) -> *mut u8;
type StrspnFn = unsafe extern "C" fn(*const u8, *const u8) -> usize;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn range(&mut self, lo: usize, hi_incl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_incl - lo + 1)
    }
}

/// Samples a size matching empirical fleet telemetry:
/// - ~50% (P50): 0..=16B (concentrated in 8..=16B)
/// - ~75% (P70-80): <= 32B (24..=32B SSO tier)
/// - ~85%: <= 128B (64..=128B 1-2 cache lines)
/// - ~90% (P90): <= 256B (128..=256B medium strings/URLs/headers)
/// - 10% tail: 257..=1024B (8%) + 1025..=4096B (2%)
fn sample_fleet_size(rng: &mut Rng) -> usize {
    let p = (rng.next_u64() % 1000) as usize;
    match p {
        0..=14 => 0,
        15..=99 => rng.range(1, 7),
        100..=499 => rng.range(8, 16),
        500..=749 => rng.range(17, 32),
        750..=849 => rng.range(33, 128),
        850..=899 => rng.range(129, 256),
        900..=979 => rng.range(257, 1024),
        _ => rng.range(1025, 4096),
    }
}

const TRACE_LEN: usize = 2048;
const FLEET_PASSES: usize = 100;
const FLEET_CALLS: usize = TRACE_LEN * FLEET_PASSES;
/// Distinct calls in a "MIXED" trace: 8x the fleet trace, so replaying it does not let the branch
/// predictor memorize the size sequence.
const MIXED_TRACE_LEN: usize = 8 * TRACE_LEN;
const MIXED_PASSES: usize = 3;
const MIXED_LABEL: &str = "MIXED 257..=1024B";
const SAMPLES: usize = 7;
const LARGE_SAMPLES: usize = 5;
const BASELINE_NAME: &str = if cfg!(target_os = "macos") {
    "libSystem"
} else {
    "libc"
};
const SWEEP_SIZES: &[usize] = &[
    0, 1, 3, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024, 4096,
];
const COARSE_SWEEP_SIZES: &[usize] = &[16, 32, 64, 128, 256, 512, 1024, 4096];
const LARGE_BULK_SIZES: &[usize] = &[
    16 << 10,
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    16 << 20,
    64 << 20,
    128 << 20,
];
const LARGE_MEMSET_SIZES: &[usize] = &[
    16 << 10,
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    16 << 20,
    64 << 20,
    128 << 20,
    256 << 20,
];
const LARGE_SCAN_SIZES: &[usize] = &[
    16 << 10,
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    16 << 20,
    64 << 20,
];
const LARGE_SUBSTR_SIZES: &[usize] = &[16 << 10, 256 << 10, 4 << 20, 16 << 20];
/// Per-buffer size for two-buffer cold streaming (`2 * 256 MiB = 512 MiB` total, exceeding even
/// 112–260 MiB server L3 caches so every pass streams from DRAM).
const LARGE_COPY_RING: usize = 256 << 20;
/// Single-buffer ring size for `memset` cold streaming (`384 MiB > 260 MiB` server L3, divisible by
/// every power-of-two size from 64 KiB through 128 MiB).
const LARGE_SET_RING: usize = 384 << 20;
/// Bytes per timed sample for cold streaming rows (at least one call). The ring cursor carries
/// over between samples, so a slot is only revisited after a full ring cycle (still cold).
const LARGE_STREAM_BUDGET: usize = 64 << 20;

const fn sweep_iters(sz: usize) -> usize {
    if sz <= 128 {
        80_000
    } else if sz <= 512 {
        30_000
    } else if sz <= 1024 {
        25_000
    } else {
        10_000
    }
}

/// Calls per timed sample for cache-hot large rows: ~128 MiB of traffic, clamped to `1..=4096`.
const fn large_hot_iters(sz: usize) -> usize {
    let iters = (128usize << 20) / sz;
    if iters == 0 {
        1
    } else if iters > 4096 {
        4096
    } else {
        iters
    }
}

fn fmt_size(sz: usize) -> String {
    if sz >= (1 << 20) && (sz & ((1 << 20) - 1)) == 0 {
        format!("{:3}M", sz >> 20)
    } else if sz >= (1 << 10) && (sz & ((1 << 10) - 1)) == 0 {
        format!("{:3}K", sz >> 10)
    } else {
        format!("{sz:4}B")
    }
}

fn fmt_time(ns: f64) -> String {
    if ns >= 1_000_000.0 {
        format!("{:6.2} ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:6.2} us", ns / 1_000.0)
    } else {
        format!("{ns:6.2} ns")
    }
}

const fn is_secondary_sweep_size(sz: usize) -> bool {
    matches!(sz, 12 | 24 | 64 | 192 | 1024)
}

#[derive(Default)]
struct Stats {
    fleet_speedups: Vec<f64>,
    fixed_speedups: Vec<f64>,
    wins: usize,
    ties: usize,
    losses: usize,
}

impl Stats {
    fn record_fleet(&mut self, label: &str, fs_ns: f64, libc_ns: f64) {
        self.record(label, true, fs_ns, libc_ns);
    }

    fn record_fixed(&mut self, sz: usize, tag: &str, fs_ns: f64, libc_ns: f64) {
        let label = format!("fixed {sz:4}B ({tag})");
        self.record(&label, false, fs_ns, libc_ns);
    }

    fn tally(&mut self, is_fleet: bool, fs_ns: f64, libc_ns: f64) -> (f64, f64, &'static str) {
        let speedup = libc_ns / fs_ns;
        let pct = (speedup - 1.0) * 100.0;
        let mark = if speedup >= 1.05 {
            self.wins += 1;
            "WIN"
        } else if speedup >= 0.98 {
            self.ties += 1;
            "TIE"
        } else {
            self.losses += 1;
            "LOSS"
        };
        if is_fleet {
            self.fleet_speedups.push(speedup);
        } else {
            self.fixed_speedups.push(speedup);
        }
        (speedup, pct, mark)
    }

    #[allow(clippy::cast_precision_loss)]
    fn record_large(&mut self, sz: usize, tag: &str, fs_ns: f64, libc_ns: f64) {
        let (speedup, pct, mark) = self.tally(false, fs_ns, libc_ns);
        let label = format!("large {} ({tag})", fmt_size(sz));
        let fs_gbps = sz as f64 / fs_ns;
        let lc_gbps = sz as f64 / libc_ns;
        let fs_t = fmt_time(fs_ns);
        let lc_t = fmt_time(libc_ns);
        println!(
            "  {label:<28} | faststrings: {fs_t} ({fs_gbps:6.2} GB/s) | {BASELINE_NAME}: {lc_t} ({lc_gbps:6.2} GB/s) | {speedup:5.2}x ({pct:+6.1}%) [{mark}]"
        );
    }

    fn record(&mut self, label: &str, is_fleet: bool, fs_ns: f64, libc_ns: f64) {
        let (speedup, pct, mark) = self.tally(is_fleet, fs_ns, libc_ns);
        println!(
            "  {label:<28} | faststrings: {fs_ns:6.2} ns | {BASELINE_NAME}: {libc_ns:6.2} ns | {speedup:5.2}x ({pct:+6.1}%) [{mark}]"
        );
    }

    #[allow(clippy::cast_precision_loss)]
    fn print_summary(&self) {
        let geomean = |xs: &[f64]| -> f64 {
            if xs.is_empty() {
                return 1.0;
            }
            (xs.iter().map(|v| v.ln()).sum::<f64>() / xs.len() as f64).exp()
        };
        let fleet_gm = geomean(&self.fleet_speedups);
        let fixed_gm = geomean(&self.fixed_speedups);
        println!(
            "\nSummary: {} wins, {} ties, {} losses | fleet geomean: {fleet_gm:.2}x | fixed geomean: {fixed_gm:.2}x",
            self.wins, self.ties, self.losses
        );
    }
}

/// Times a single invocation of `run(f)`. The `SLOT` const generic instantiates two
/// identical monomorphized copies (`0` for `faststrings`, `1` for `libc`) so both sides
/// execute identical loop code while keeping each indirect `call` site strictly
/// monomorphic (avoiding polymorphic indirect-branch predictor pollution on Zen 3).
#[inline(never)]
#[allow(clippy::cast_precision_loss)]
fn time_one<const SLOT: u8, F: Copy, R: FnMut(F)>(iters: usize, f: F, run: &mut R) -> f64 {
    let t0 = Instant::now();
    // Hide the function pointer so LLVM can never inline or delete a libc builtin call
    // (`memcpy` / `memset` / `memcmp` with constant sizes) on the `libc` side.
    run(black_box(f));
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    // Prevent LLVM/LTO from merging `SLOT == 0` and `SLOT == 1` into one shared indirect call site.
    black_box(SLOT);
    ns
}

/// Runs `run(sf)` `N` times interleaved with `run(lc)` and returns
/// `(median_ns_sf, median_ns_lc)` per op.
fn measure_pair_n<const N: usize, F: Copy, R: FnMut(F)>(
    iters: usize,
    sf: F,
    lc: F,
    mut run: R,
) -> (f64, f64) {
    let _ = time_one::<0, _, _>(iters, sf, &mut run);
    let _ = time_one::<1, _, _>(iters, lc, &mut run);

    let mut tf = [0.0f64; N];
    let mut tg = [0.0f64; N];
    for s in 0..N {
        if s % 2 == 0 {
            tf[s] = time_one::<0, _, _>(iters, sf, &mut run);
            tg[s] = time_one::<1, _, _>(iters, lc, &mut run);
        } else {
            tg[s] = time_one::<1, _, _>(iters, lc, &mut run);
            tf[s] = time_one::<0, _, _>(iters, sf, &mut run);
        }
    }
    tf.sort_by(f64::total_cmp);
    tg.sort_by(f64::total_cmp);
    (tf[N / 2], tg[N / 2])
}

/// Runs `run(sf)` `SAMPLES` times interleaved with `run(lc)` and returns
/// `(median_ns_sf, median_ns_lc)` per op.
fn measure_pair<F: Copy, R: FnMut(F)>(iters: usize, sf: F, lc: F, run: R) -> (f64, f64) {
    measure_pair_n::<SAMPLES, _, _>(iters, sf, lc, run)
}

/// Times a "MIXED" trace of independent calls: sizes just past the straight-line size classes,
/// where a fixed-size loop predicts every loop-exit and tail branch and a fleet trace (~10% of
/// calls) dilutes their cost.
fn measure_mixed<F: Copy, Op>(
    sf: F,
    lc: F,
    ops: &[Op],
    call: impl Fn(F, &Op) -> usize,
) -> (f64, f64) {
    measure_pair(ops.len() * MIXED_PASSES, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..MIXED_PASSES {
            for op in ops {
                acc ^= call(f, op);
            }
        }
        black_box(acc);
    })
}

/// Interleaved `LARGE_SAMPLES`-median timing for multi-KiB / multi-MiB benchmarks.
fn measure_large<F: Copy, R: FnMut(F)>(iters: usize, sf: F, lc: F, run: R) -> (f64, f64) {
    measure_pair_n::<LARGE_SAMPLES, _, _>(iters, sf, lc, run)
}

/// Reads what a caller typically reads right after a copy/fill: the first 8 bytes of `dst`
/// (or its first byte when `len < 8`). "+ read dst" fleet workloads feed this value into the
/// next call's destination address, so a store-to-load forwarding stall after the call (e.g.
/// after a masked store) shows up as latency instead of hiding behind back-to-back calls.
#[inline]
fn first_word(d: *const u8, len: usize) -> usize {
    if len >= 8 {
        unsafe { core::ptr::read_unaligned(d.cast::<u64>()) as usize }
    } else if len > 0 {
        usize::from(unsafe { *d })
    } else {
        0
    }
}

/// Fleet trace in which each call's destination depends on a value `call` reads back from the
/// previous call's destination (`carry & zero` adds a data dependency without moving the address),
/// so a store-to-load forwarding stall after the call shows up as latency instead of hiding behind
/// back-to-back independent calls.
fn measure_dep<F: Copy, Op>(
    sf: F,
    lc: F,
    ops: &[Op],
    mut call: impl FnMut(F, &Op, usize) -> usize,
) -> (f64, f64) {
    let zero = black_box(0usize);
    measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut carry = 0usize;
        for _ in 0..FLEET_PASSES {
            for op in ops {
                carry = call(f, op, carry & zero);
            }
        }
        black_box(carry);
    })
}

struct AlignedBuf {
    raw: Vec<u8>,
    base: usize,
    len: usize,
}

impl AlignedBuf {
    /// `len` bytes starting `page_off` bytes past an `align`-aligned (power of two) address.
    fn with_align(len: usize, align: usize, page_off: usize, fill: u8) -> Self {
        let raw = vec![fill; len + 2 * align];
        let addr = raw.as_ptr() as usize;
        let base = ((align - (addr & (align - 1))) & (align - 1)) + page_off;
        Self { raw, base, len }
    }

    fn new(len: usize, page_off: usize, fill: u8) -> Self {
        Self::with_align(len, 4096, page_off, fill)
    }

    /// Allocates a 64 KiB-aligned buffer offset by `page_off` bytes and guarantees every 4 KiB
    /// page is physically faulted in before timing (even when `fill == 0`, where `vec![0; n]`
    /// uses lazy demand-zero pages from `calloc`).
    fn new_large(len: usize, page_off: usize, fill: u8) -> Self {
        let mut buf = Self::with_align(len, 65536, page_off, fill);
        if fill == 0 {
            for b in buf.raw.iter_mut().step_by(4096) {
                unsafe { core::ptr::write_volatile(b, 0) };
            }
        }
        buf
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.raw[self.base..self.base + self.len]
    }
}

fn bench_memcpy(sweep: bool, stats: &mut Stats) {
    println!("\n=== memcpy ===");
    let mut rng = Rng::new(0x1111_2222_3333_4444);
    let mut src_buf = AlignedBuf::new(65536, 64, 0x5A);
    let mut dst_buf = AlignedBuf::new(65536, 2112, 0x00);
    let src = src_buf.as_mut_slice();
    let dst = dst_buf.as_mut_slice();
    for (i, b) in src.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37) ^ 0xA5) as u8;
    }

    let mut ops = Vec::with_capacity(TRACE_LEN);
    for _ in 0..TRACE_LEN {
        let len = sample_fleet_size(&mut rng);
        let sa = rng.range(0, 4095);
        let da = rng.range(0, 4095);
        ops.push((da, sa, len));
    }

    let dst_ptr = dst.as_mut_ptr();
    let sf: MemcpyFn = black_box(faststrings::memcpy);
    let lc: MemcpyFn = black_box(libc_memcpy);
    let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..FLEET_PASSES {
            for &(da, sa, len) in &ops {
                let r = unsafe { f(dst_ptr.add(da), src.as_ptr().add(sa), len) };
                acc ^= r as usize;
            }
        }
        black_box(acc);
    });
    stats.record_fleet("FLEET (P50=12 P90=256)", sf_ns, lc_ns);
    let (sf_ns, lc_ns) = measure_dep(sf, lc, &ops, |f, &(da, sa, len), z| {
        let d = unsafe { dst_ptr.add(da + z) };
        unsafe { f(d, src.as_ptr().add(sa), len) };
        first_word(d, len)
    });
    stats.record_fleet("FLEET + read dst (dep)", sf_ns, lc_ns);

    if sweep {
        let mixed: Vec<_> = (0..MIXED_TRACE_LEN)
            .map(|_| {
                let len = rng.range(257, 1024);
                (rng.range(0, 4095), rng.range(0, 4095), len)
            })
            .collect();
        let (sf_ns, lc_ns) = measure_mixed(sf, lc, &mixed, |f, &(da, sa, len)| {
            (unsafe { f(dst_ptr.add(da), src.as_ptr().add(sa), len) }) as usize
        });
        stats.record(MIXED_LABEL, false, sf_ns, lc_ns);
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, sa, da)) in
                [("aligned", 0usize, 0usize), ("unaligned", 3usize, 5usize)]
                    .iter()
                    .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                let s = unsafe { src.as_ptr().add(sa) };
                let d = unsafe { dst_ptr.add(da) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        let r = unsafe { f(black_box(d), black_box(s), black_box(sz)) };
                        acc ^= r as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_memset(sweep: bool, stats: &mut Stats) {
    println!("\n=== memset ===");
    let mut rng = Rng::new(0x2222_3333_4444_5555);
    let mut dst_buf = AlignedBuf::new(65536, 64, 0x00);
    let dst = dst_buf.as_mut_slice();
    let mut ops = Vec::with_capacity(TRACE_LEN);
    for i in 0..TRACE_LEN {
        let len = sample_fleet_size(&mut rng);
        let da = rng.range(0, 4095);
        let val = if i % 5 < 3 {
            0
        } else {
            (i & 0x7F) as c_int + 1
        };
        ops.push((da, val, len));
    }

    let dst_ptr = dst.as_mut_ptr();
    let sf: MemsetFn = black_box(faststrings::memset);
    let lc: MemsetFn = black_box(libc_memset);
    let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..FLEET_PASSES {
            for &(da, val, len) in &ops {
                let r = unsafe { f(dst_ptr.add(da), val, len) };
                acc ^= r as usize;
            }
        }
        black_box(acc);
    });
    stats.record_fleet("FLEET (P50=12 P90=256)", sf_ns, lc_ns);
    let (sf_ns, lc_ns) = measure_dep(sf, lc, &ops, |f, &(da, val, len), z| {
        let d = unsafe { dst_ptr.add(da + z) };
        unsafe { f(d, val, len) };
        first_word(d, len)
    });
    stats.record_fleet("FLEET + read dst (dep)", sf_ns, lc_ns);

    if sweep {
        let mixed: Vec<_> = (0..MIXED_TRACE_LEN)
            .map(|_| {
                let len = rng.range(257, 1024);
                let val = if rng.range(0, 4) < 3 { 0 } else { 0x5A };
                (rng.range(0, 4095), val, len)
            })
            .collect();
        let (sf_ns, lc_ns) = measure_mixed(sf, lc, &mixed, |f, &(da, val, len)| {
            (unsafe { f(dst_ptr.add(da), val, len) }) as usize
        });
        stats.record(MIXED_LABEL, false, sf_ns, lc_ns);
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, val, da)) in [("zero", 0, 0usize), ("nonzero-unalign", 0x5A, 5usize)]
                .iter()
                .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                let d = unsafe { dst_ptr.add(da) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        let r = unsafe { f(black_box(d), black_box(val), black_box(sz)) };
                        acc ^= r as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_memcmp(sweep: bool, stats: &mut Stats) {
    println!("\n=== memcmp ===");
    let mut rng = Rng::new(0x3333_4444_5555_6666);
    let mut a_buf = AlignedBuf::new(65536, 64, 0x41);
    let mut b_buf = AlignedBuf::new(65536, 2112, 0x41);
    let a = a_buf.as_mut_slice();
    let b_eq = b_buf.as_mut_slice();
    for i in 0..a.len() {
        let v = ((i.wrapping_mul(53) + 7) & 0xFF) as u8;
        a[i] = v;
        b_eq[i] = v;
    }

    let mut ops_eq = Vec::with_capacity(TRACE_LEN);
    let mut b_mix_buf = Vec::new();
    let mut ops_mix = Vec::with_capacity(TRACE_LEN);
    for i in 0..TRACE_LEN {
        let len = sample_fleet_size(&mut rng);
        let off = rng.range(0, 4095);
        ops_eq.push((off, len));

        let b_off = b_mix_buf.len();
        b_mix_buf.extend_from_slice(&a[off..off + len]);
        if len > 0 && i % 2 == 1 {
            let diff_pos = if i % 4 == 1 {
                rng.range(0, (len - 1).min(7))
            } else {
                rng.range(0, len - 1)
            };
            b_mix_buf[b_off + diff_pos] ^= 0x01;
        }
        ops_mix.push((off, b_off, len));
    }

    let sf: MemcmpFn = black_box(faststrings::memcmp);
    let lc: MemcmpFn = black_box(libc_memcmp);

    let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut acc = 0i32;
        for _ in 0..FLEET_PASSES {
            for &(off, len) in &ops_eq {
                acc = acc
                    .wrapping_add(unsafe { f(a.as_ptr().add(off), b_eq.as_ptr().add(off), len) });
            }
        }
        black_box(acc);
    });
    stats.record_fleet("FLEET equal", sf_ns, lc_ns);

    let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut acc = 0i32;
        for _ in 0..FLEET_PASSES {
            for &(a_off, b_off, len) in &ops_mix {
                acc = acc.wrapping_add(unsafe {
                    f(a.as_ptr().add(a_off), b_mix_buf.as_ptr().add(b_off), len)
                });
            }
        }
        black_box(acc);
    });
    stats.record_fleet("FLEET mixed (50% diff)", sf_ns, lc_ns);

    if sweep {
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                let mut acc = 0i32;
                for _ in 0..iters {
                    acc = acc.wrapping_add(unsafe {
                        f(
                            black_box(a.as_ptr()),
                            black_box(b_eq.as_ptr()),
                            black_box(sz),
                        )
                    });
                }
                black_box(acc);
            });
            stats.record_fixed(sz, "equal", sf_ns, lc_ns);
        }
    }
}

struct StringArena {
    buf: Vec<u8>,
    offsets: Vec<usize>,
    lens: Vec<usize>,
}

impl StringArena {
    /// Clones `self.buf` and mutates 1 byte in 50% of strings (early mismatch on 25%,
    /// uniform mismatch on 25%) for mixed-diff `strcmp`/`strncmp` fleet workloads.
    fn clone_with_half_diffs(&self, seed: u64) -> Vec<u8> {
        let mut out = self.buf.clone();
        let mut rng = Rng::new(seed);
        for (i, (&off, &len)) in self.offsets.iter().zip(&self.lens).enumerate() {
            if len > 0 && i % 2 == 1 {
                let pos = if i % 4 == 1 {
                    rng.range(0, (len - 1).min(7))
                } else {
                    rng.range(0, len - 1)
                };
                out[off + pos] ^= 0x01;
            }
        }
        out
    }
}

/// Builds a packed arena of NUL-terminated strings sampled from the fleet size distribution.
fn build_string_arena(seed: u64, insert_slash: bool) -> StringArena {
    let mut rng = Rng::new(seed);
    let mut buf = Vec::with_capacity(256 * 1024);
    let mut offsets = Vec::with_capacity(TRACE_LEN);
    let mut lens = Vec::with_capacity(TRACE_LEN);
    for _ in 0..TRACE_LEN {
        let pad = rng.range(0, 15);
        buf.extend(core::iter::repeat_n(b'#', pad));
        let off = buf.len();
        let len = sample_fleet_size(&mut rng);
        for i in 0..len {
            let ch = if insert_slash && i > 0 && (i % 19 == 7 || i + 5 == len) {
                b'/'
            } else {
                b'a' + (i % 26) as u8
            };
            buf.push(ch);
        }
        buf.push(0);
        offsets.push(off);
        lens.push(len);
    }
    buf.resize(buf.len() + 128, b'z');
    StringArena { buf, offsets, lens }
}

fn bench_strlen(sweep: bool, stats: &mut Stats) {
    println!("\n=== strlen ===");
    let arena = build_string_arena(0x4444_5555_6666_7777, false);
    let sf: StrlenFn = black_box(faststrings::strlen);
    let lc: StrlenFn = black_box(libc_strlen);

    let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..FLEET_PASSES {
            for &off in &arena.offsets {
                acc = acc.wrapping_add(unsafe { f(arena.buf.as_ptr().add(off)) });
            }
        }
        black_box(acc);
    });
    stats.record_fleet("FLEET (P50=12 P90=256)", sf_ns, lc_ns);

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b'a');
        let buf = buf_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, al)) in [("aligned", 0usize), ("unaligned", 5usize)]
                .iter()
                .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                buf[al..al + sz].fill(b'a');
                buf[al + sz] = 0;
                let p = unsafe { buf.as_ptr().add(al) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc = acc.wrapping_add(unsafe { f(black_box(p)) });
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strchr_like(
    name: &str,
    seed: u64,
    sf: StrchrFn,
    lc: StrchrFn,
    sweep: bool,
    stats: &mut Stats,
) {
    println!("\n=== {name} ===");
    let arena = build_string_arena(seed, true);
    let sf = black_box(sf);
    let lc = black_box(lc);

    for &(label, needle) in &[
        ("FLEET hit ('/')", i32::from(b'/')),
        ("FLEET miss ('?')", i32::from(b'?')),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &off in &arena.offsets {
                    acc ^= unsafe { f(arena.buf.as_ptr().add(off), needle) } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b'a');
        let buf = buf_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, al)) in [("miss-al", 0usize), ("miss-unal", 5usize)]
                .iter()
                .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                buf[al..al + sz].fill(b'a');
                buf[al + sz] = 0;
                let p = unsafe { buf.as_ptr().add(al) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(p), black_box(i32::from(b'?'))) } as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strrchr(sweep: bool, stats: &mut Stats) {
    println!("\n=== strrchr ===");
    let arena = build_string_arena(0x6666_7777_8888_9999, true);
    let sf: StrchrFn = black_box(faststrings::strrchr);
    let lc: StrchrFn = black_box(libc_strrchr);

    for &(label, needle) in &[
        ("FLEET multi-hit ('/')", i32::from(b'/')),
        ("FLEET miss ('?')", i32::from(b'?')),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &off in &arena.offsets {
                    acc ^= unsafe { f(arena.buf.as_ptr().add(off), needle) } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b'a');
        let buf = buf_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, needle, al)) in [
                ("path '/'", i32::from(b'/'), 3usize),
                ("miss '?'", i32::from(b'?'), 0usize),
            ]
            .iter()
            .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                for i in 0..sz {
                    buf[al + i] = if i % 17 == 5 { b'/' } else { b'a' };
                }
                buf[al + sz] = 0;
                let p = unsafe { buf.as_ptr().add(al) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(p), black_box(needle)) } as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strcpy_like(
    name: &str,
    seed: u64,
    sf_fn: StrcpyFn,
    lc_fn: StrcpyFn,
    sweep: bool,
    stats: &mut Stats,
) {
    println!("\n=== {name} ===");
    let arena = build_string_arena(seed, false);
    let mut dst_alloc = AlignedBuf::new(8192, 2112, 0);
    let dst_ptr = dst_alloc.as_mut_slice().as_mut_ptr();
    let sf: StrcpyFn = black_box(sf_fn);
    let lc: StrcpyFn = black_box(lc_fn);

    let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..FLEET_PASSES {
            for &off in &arena.offsets {
                let da = off & 15;
                acc ^= unsafe { f(dst_ptr.add(da), arena.buf.as_ptr().add(off)) } as usize;
            }
        }
        black_box(acc);
    });
    stats.record_fleet("FLEET (P50=12 P90=256)", sf_ns, lc_ns);
    let (sf_ns, lc_ns) = measure_dep(sf, lc, &arena.offsets, |f, &off, z| {
        let d = unsafe { dst_ptr.add((off & 15) + z) };
        unsafe { f(d, arena.buf.as_ptr().add(off)) };
        usize::from(unsafe { *d })
    });
    stats.record_fleet("FLEET + read dst[0] (dep)", sf_ns, lc_ns);

    if sweep {
        let mut src_alloc = AlignedBuf::new(8192, 64, b'a');
        let src = src_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, sa, da)) in
                [("aligned", 0usize, 0usize), ("unaligned", 5usize, 3usize)]
                    .iter()
                    .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                src[sa..sa + sz].fill(b'a');
                src[sa + sz] = 0;
                let s = unsafe { src.as_ptr().add(sa) };
                let d = unsafe { dst_ptr.add(da) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(d), black_box(s)) } as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_memmove(sweep: bool, stats: &mut Stats) {
    println!("\n=== memmove ===");
    let mut rng = Rng::new(0x8888_9999_AAAA_BBBB);
    let mut buf_alloc = AlignedBuf::new(65536, 64, 0x5A);
    let buf = buf_alloc.as_mut_slice();
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i.wrapping_mul(41) ^ 0x3C) as u8;
    }

    let mut ops_ov = Vec::with_capacity(TRACE_LEN);
    let mut ops_disj = Vec::with_capacity(TRACE_LEN);
    for i in 0..TRACE_LEN {
        let len = sample_fleet_size(&mut rng);
        let sa = rng.range(64, 4095);
        let shift = rng.range(1, 31);
        let da = if i % 2 == 0 { sa + shift } else { sa - shift };
        ops_ov.push((da, sa, len));
        ops_disj.push((sa + 8192, sa, len));
    }

    let ptr = buf.as_mut_ptr();
    let sf: MemcpyFn = black_box(faststrings::memmove);
    let lc: MemcpyFn = black_box(libc_memmove);

    for &(label, ops) in &[
        ("FLEET overlap (fwd+bwd)", ops_ov.as_slice()),
        ("FLEET disjoint", ops_disj.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(da, sa, len) in ops {
                    let r = unsafe { f(ptr.add(da), ptr.add(sa), len) };
                    acc ^= r as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, da, sa)) in [
                ("bwd-overlap", 71usize, 64usize),
                ("fwd-overlap", 57usize, 64usize),
            ]
            .iter()
            .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                let d = unsafe { ptr.add(da) };
                let s = unsafe { ptr.add(sa) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        let r = unsafe { f(black_box(d), black_box(s), black_box(sz)) };
                        acc ^= r as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_memchr_like(
    name: &str,
    seed: u64,
    sf: MemchrFn,
    lc: MemchrFn,
    sweep: bool,
    stats: &mut Stats,
) {
    println!("\n=== {name} ===");
    let arena = build_string_arena(seed, true);
    let sf = black_box(sf);
    let lc = black_box(lc);
    let ops: Vec<(usize, usize)> = arena
        .offsets
        .iter()
        .copied()
        .zip(arena.lens.iter().copied())
        .collect();

    for &(label, needle) in &[
        ("FLEET hit ('/')", i32::from(b'/')),
        ("FLEET miss ('?')", i32::from(b'?')),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(off, len) in &ops {
                    acc ^= unsafe { f(arena.buf.as_ptr().add(off), needle, len) } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b'a');
        let buf = buf_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, al)) in [("miss-al", 0usize), ("miss-unal", 5usize)]
                .iter()
                .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                let p = unsafe { buf.as_ptr().add(al) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(p), black_box(i32::from(b'?')), black_box(sz)) }
                            as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strcmp(sweep: bool, stats: &mut Stats) {
    println!("\n=== strcmp ===");
    let arena_a = build_string_arena(0x9999_AAAA_BBBB_CCCC, false);
    let arena_b_eq = arena_a.buf.clone();
    let arena_b_mix = arena_a.clone_with_half_diffs(0xAAAA_BBBB_CCCC_DDDD);

    let sf: StrcmpFn = black_box(faststrings::strcmp);
    let lc: StrcmpFn = black_box(libc_strcmp);

    for &(label, rhs) in &[
        ("FLEET equal", arena_b_eq.as_slice()),
        ("FLEET mixed (50% diff)", arena_b_mix.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0i32;
            for _ in 0..FLEET_PASSES {
                for &off in &arena_a.offsets {
                    acc = acc.wrapping_add(unsafe {
                        f(arena_a.buf.as_ptr().add(off), rhs.as_ptr().add(off))
                    });
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut a_alloc = AlignedBuf::new(8192, 64, b'a');
        let mut b_alloc = AlignedBuf::new(8192, 2112, b'a');
        let a = a_alloc.as_mut_slice();
        let b = b_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            a[..sz].fill(b'a');
            b[..sz].fill(b'a');
            a[sz] = 0;
            b[sz] = 0;
            let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                let mut acc = 0i32;
                for _ in 0..iters {
                    acc = acc
                        .wrapping_add(unsafe { f(black_box(a.as_ptr()), black_box(b.as_ptr())) });
                }
                black_box(acc);
            });
            stats.record_fixed(sz, "equal", sf_ns, lc_ns);
        }
    }
}

fn bench_strncmp(sweep: bool, stats: &mut Stats) {
    println!("\n=== strncmp ===");
    let arena_a = build_string_arena(0xBBBB_CCCC_DDDD_EEEE, false);
    let arena_b_eq = arena_a.buf.clone();
    let arena_b_mix = arena_a.clone_with_half_diffs(0xCCCC_DDDD_EEEE_FFFF);
    let ops: Vec<(usize, usize)> = arena_a
        .offsets
        .iter()
        .zip(&arena_a.lens)
        .enumerate()
        .map(|(i, (&off, &len))| (off, if i % 3 == 0 { len } else { len + 64 }))
        .collect();

    let sf: MemcmpFn = black_box(faststrings::strncmp);
    let lc: MemcmpFn = black_box(libc_strncmp);

    for &(label, rhs) in &[
        ("FLEET equal", arena_b_eq.as_slice()),
        ("FLEET mixed (50% diff)", arena_b_mix.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0i32;
            for _ in 0..FLEET_PASSES {
                for &(off, max_n) in &ops {
                    acc = acc.wrapping_add(unsafe {
                        f(arena_a.buf.as_ptr().add(off), rhs.as_ptr().add(off), max_n)
                    });
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut a_alloc = AlignedBuf::new(8192, 64, b'a');
        let mut b_alloc = AlignedBuf::new(8192, 2112, b'a');
        let a = a_alloc.as_mut_slice();
        let b = b_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            a[..sz].fill(b'a');
            b[..sz].fill(b'a');
            a[sz] = 0;
            b[sz] = 0;
            let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                let mut acc = 0i32;
                for _ in 0..iters {
                    acc = acc.wrapping_add(unsafe {
                        f(
                            black_box(a.as_ptr()),
                            black_box(b.as_ptr()),
                            black_box(sz + 32),
                        )
                    });
                }
                black_box(acc);
            });
            stats.record_fixed(sz, "equal", sf_ns, lc_ns);
        }
    }
}

fn bench_strnlen(sweep: bool, stats: &mut Stats) {
    println!("\n=== strnlen ===");
    let arena = build_string_arena(0xDDDD_EEEE_FFFF_0001, false);
    let mut ops_nul = Vec::with_capacity(TRACE_LEN);
    let mut ops_cap = Vec::with_capacity(TRACE_LEN);
    for (&off, &len) in arena.offsets.iter().zip(&arena.lens) {
        ops_nul.push((off, len + 64));
        ops_cap.push((off, len));
    }

    let sf: StrnlenFn = black_box(faststrings::strnlen);
    let lc: StrnlenFn = black_box(libc_strnlen);

    for &(label, ops) in &[
        ("FLEET (NUL < max)", ops_nul.as_slice()),
        ("FLEET (bounded max)", ops_cap.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(off, max_n) in ops {
                    acc = acc.wrapping_add(unsafe { f(arena.buf.as_ptr().add(off), max_n) });
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b'a');
        let buf = buf_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for (idx, &(tag, al)) in [("aligned", 0usize), ("unaligned", 5usize)]
                .iter()
                .enumerate()
            {
                if idx > 0 && !is_secondary_sweep_size(sz) {
                    continue;
                }
                buf[al..al + sz].fill(b'a');
                buf[al + sz] = 0;
                let p = unsafe { buf.as_ptr().add(al) };
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc = acc.wrapping_add(unsafe { f(black_box(p), black_box(sz + 64)) });
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strncpy_like(
    name: &str,
    seed: u64,
    sf_fn: MemcpyFn,
    lc_fn: MemcpyFn,
    sweep: bool,
    stats: &mut Stats,
) {
    println!("\n=== {name} ===");
    let arena = build_string_arena(seed, false);
    let mut rng = Rng::new(seed ^ 0x55AA_55AA_1234_5678);
    let mut ops_pad = Vec::with_capacity(TRACE_LEN);
    let mut ops_trunc = Vec::with_capacity(TRACE_LEN);
    for (&off, &len) in arena.offsets.iter().zip(&arena.lens) {
        let da = off & 15;
        let pad = rng.range(1, 32);
        ops_pad.push((da, off, len + pad));
        let cap = if len == 0 { 0 } else { rng.range(1, len) };
        ops_trunc.push((da, off, cap));
    }

    let mut dst_alloc = AlignedBuf::new(8192, 2112, 0);
    let dst_ptr = dst_alloc.as_mut_slice().as_mut_ptr();
    let sf: MemcpyFn = black_box(sf_fn);
    let lc: MemcpyFn = black_box(lc_fn);

    for &(label, ops) in &[
        ("FLEET (NUL + pad)", ops_pad.as_slice()),
        ("FLEET (truncated)", ops_trunc.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(da, off, n) in ops {
                    acc ^= unsafe { f(dst_ptr.add(da), arena.buf.as_ptr().add(off), n) } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }
    let (sf_ns, lc_ns) = measure_dep(sf, lc, &ops_pad, |f, &(da, off, n), z| {
        let d = unsafe { dst_ptr.add(da + z) };
        unsafe { f(d, arena.buf.as_ptr().add(off), n) };
        usize::from(unsafe { *d })
    });
    stats.record_fleet("FLEET (NUL + pad) + read dst[0] (dep)", sf_ns, lc_ns);

    if sweep {
        let mut src_alloc = AlignedBuf::new(8192, 64, b'a');
        let src = src_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for &(tag, n_add, truncate) in &[("pad+16", 16usize, false), ("trunc", 0usize, true)] {
                if truncate && !is_secondary_sweep_size(sz) {
                    continue;
                }
                src[..sz].fill(b'a');
                src[sz] = if truncate { b'a' } else { 0 };
                let s = src.as_ptr();
                let d = dst_ptr;
                let n = sz + n_add;
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(d), black_box(s), black_box(n)) } as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

struct SubstrArena {
    arena: Vec<u8>,
    needles: Vec<u8>,
    ops_hit: Vec<(u32, u32, u32, u32)>,
    ops_miss: Vec<(u32, u32, u32, u32)>,
}

fn build_substr_arena(seed: u64, nul_terminate: bool) -> SubstrArena {
    let mut rng = Rng::new(seed);
    let mut arena = Vec::with_capacity(512 * 1024);
    let mut needles = Vec::with_capacity(32 * 1024);
    let mut ops_hit = Vec::with_capacity(TRACE_LEN);
    let mut ops_miss = Vec::with_capacity(TRACE_LEN);

    for _ in 0..TRACE_LEN {
        let hlen = sample_fleet_size(&mut rng).max(8);
        let align = rng.range(0, 31);
        arena.resize(arena.len() + align, b'z');
        let hoff = arena.len();
        for j in 0..hlen {
            arena.push(b'a' + ((j.wrapping_mul(7) ^ (hoff & 15)) % 22) as u8);
        }
        if nul_terminate {
            arena.push(0);
        }

        let nlen = rng.range(2, 12).min(hlen);
        let pos = rng.range(0, hlen - nlen);
        let nhit_off = needles.len();
        needles.extend_from_slice(&arena[hoff + pos..hoff + pos + nlen]);
        if nul_terminate {
            needles.push(0);
        }
        let nmiss_off = needles.len();
        needles.extend_from_slice(&arena[hoff + pos..hoff + pos + nlen]);
        *needles.last_mut().unwrap() = b'Z';
        if nul_terminate {
            needles.push(0);
        }

        ops_hit.push((hoff as u32, hlen as u32, nhit_off as u32, nlen as u32));
        ops_miss.push((hoff as u32, hlen as u32, nmiss_off as u32, nlen as u32));
    }

    SubstrArena {
        arena,
        needles,
        ops_hit,
        ops_miss,
    }
}

fn fill_substr_haystack(buf: &mut [u8]) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = b'a' + ((i.wrapping_mul(11) ^ (i >> 3)) % 22) as u8;
    }
}

fn build_substr_sweep_buf() -> AlignedBuf {
    let mut hbuf = AlignedBuf::new(8192, 64, b'a');
    fill_substr_haystack(hbuf.as_mut_slice());
    hbuf
}

fn bench_strstr(sweep: bool, stats: &mut Stats) {
    println!("\n=== strstr ===");
    let data = build_substr_arena(0x9090_A1A1_B2B2_C3C3, true);

    let sf: StrstrFn = black_box(faststrings::strstr);
    let lc: StrstrFn = black_box(libc_strstr);
    for &(label, ops) in &[
        ("FLEET hit (2..12B ndl)", data.ops_hit.as_slice()),
        ("FLEET miss (2..12B ndl)", data.ops_miss.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(ho, _, no, _) in ops {
                    acc ^= unsafe {
                        f(
                            data.arena.as_ptr().add(ho as usize),
                            data.needles.as_ptr().add(no as usize),
                        )
                    } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut hbuf = build_substr_sweep_buf();
        let hay = hbuf.as_mut_slice();
        let mut ndl = [0u8; 128];
        for &sz in COARSE_SWEEP_SIZES {
            let iters = sweep_iters(sz);
            hay[sz] = 0;
            for &(tag, nlen, miss) in &[
                ("ndl=2-miss", 2usize, true),
                ("ndl=6-hit", 6usize, false),
                ("ndl=6-miss", 6usize, true),
                ("ndl=16-miss", 16usize, true),
            ] {
                if nlen > sz {
                    continue;
                }
                ndl[..nlen].copy_from_slice(&hay[sz - nlen..sz]);
                if miss {
                    ndl[nlen - 1] = b'Z';
                }
                ndl[nlen] = 0;
                let h = hay.as_ptr();
                let n = ndl.as_ptr();
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(h), black_box(n)) } as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
            hay[sz] = b'a';
        }
    }
}

fn bench_memmem(sweep: bool, stats: &mut Stats) {
    println!("\n=== memmem ===");
    let data = build_substr_arena(0x9191_A2A2_B3B3_C4C4, false);

    let sf: MemmemFn = black_box(faststrings::memmem);
    let lc: MemmemFn = black_box(libc_memmem);
    for &(label, ops) in &[
        ("FLEET hit (2..12B ndl)", data.ops_hit.as_slice()),
        ("FLEET miss (2..12B ndl)", data.ops_miss.as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(ho, hl, no, nl) in ops {
                    acc ^= unsafe {
                        f(
                            data.arena.as_ptr().add(ho as usize),
                            hl as usize,
                            data.needles.as_ptr().add(no as usize),
                            nl as usize,
                        )
                    } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut hbuf = build_substr_sweep_buf();
        let hay = hbuf.as_mut_slice();
        let mut ndl = [0u8; 128];
        for &sz in COARSE_SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for &(tag, nlen, miss) in &[
                ("ndl=2-miss", 2usize, true),
                ("ndl=6-hit", 6usize, false),
                ("ndl=6-miss", 6usize, true),
                ("ndl=32-miss", 32usize, true),
            ] {
                if nlen > sz {
                    continue;
                }
                ndl[..nlen].copy_from_slice(&hay[sz - nlen..sz]);
                if miss {
                    ndl[nlen - 1] = b'Z';
                }
                let h = hay.as_ptr();
                let n = ndl.as_ptr();
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe {
                            f(black_box(h), black_box(sz), black_box(n), black_box(nlen))
                        } as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_memccpy(sweep: bool, stats: &mut Stats) {
    println!("\n=== memccpy ===");
    let arena = build_string_arena(0x9292_A3A3_B4B4_C5C5, true);
    let ops: Vec<(usize, usize)> = arena
        .offsets
        .iter()
        .copied()
        .zip(arena.lens.iter().copied())
        .collect();

    let mut dst_alloc = AlignedBuf::new(8192, 2112, 0);
    let dst_ptr = dst_alloc.as_mut_slice().as_mut_ptr();
    let sf: MemccpyFn = black_box(faststrings::memccpy);
    let lc: MemccpyFn = black_box(libc_memccpy);

    for &(label, n_pad, stop) in &[
        ("FLEET hit ('/')", 32usize, i32::from(b'/')),
        ("FLEET miss ('?')", 0usize, i32::from(b'?')),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &(off, len) in &ops {
                    acc ^= unsafe {
                        f(
                            dst_ptr.add(off & 15),
                            arena.buf.as_ptr().add(off),
                            stop,
                            len + n_pad,
                        )
                    } as usize;
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }
    let stop = i32::from(b'/');
    let (sf_ns, lc_ns) = measure_dep(sf, lc, &ops, |f, &(off, len), z| {
        let d = unsafe { dst_ptr.add((off & 15) + z) };
        unsafe { f(d, arena.buf.as_ptr().add(off), stop, len + 32) };
        usize::from(unsafe { *d })
    });
    stats.record_fleet("FLEET hit ('/') + read dst[0] (dep)", sf_ns, lc_ns);

    if sweep {
        let mut src_alloc = AlignedBuf::new(8192, 64, b'a');
        let src = src_alloc.as_mut_slice();
        for &sz in SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for &(tag, stop_at_end) in &[("hit-end", true), ("miss", false)] {
                if !stop_at_end && !is_secondary_sweep_size(sz) {
                    continue;
                }
                src[..sz].fill(b'a');
                let (c, n) = if stop_at_end && sz > 0 {
                    src[sz - 1] = b'/';
                    (i32::from(b'/'), sz + 16)
                } else {
                    (i32::from(b'?'), sz)
                };
                let s = src.as_ptr();
                let d = dst_ptr;
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= unsafe { f(black_box(d), black_box(s), black_box(c), black_box(n)) }
                            as usize;
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strspn(sweep: bool, stats: &mut Stats) {
    println!("\n=== strspn ===");
    let mut rng = Rng::new(0x9393_A4A4_B5B5_C6C6);
    let mut arena_ws = Vec::with_capacity(512 * 1024);
    let mut arena_hex = Vec::with_capacity(512 * 1024);
    let mut offs_ws = Vec::with_capacity(TRACE_LEN);
    let mut offs_hex = Vec::with_capacity(TRACE_LEN);
    let hex = b"0123456789abcdef";

    for _ in 0..TRACE_LEN {
        let len = sample_fleet_size(&mut rng);
        let align = rng.range(0, 31);
        arena_ws.resize(arena_ws.len() + align, b'Z');
        offs_ws.push(arena_ws.len());
        for j in 0..len {
            arena_ws.push(if j % 4 == 0 { b'\t' } else { b' ' });
        }
        arena_ws.extend_from_slice(b"end\0");

        arena_hex.resize(arena_hex.len() + align, b'Z');
        offs_hex.push(arena_hex.len());
        for j in 0..len {
            arena_hex.push(hex[(j * 5 + align) & 15]);
        }
        arena_hex.extend_from_slice(b"Z\0");
    }

    let sf: StrspnFn = black_box(faststrings::strspn);
    let lc: StrspnFn = black_box(libc_strspn);
    for &(label, buf, offs, set) in &[
        (
            "FLEET small-set (2B)",
            arena_ws.as_slice(),
            offs_ws.as_slice(),
            b" \t\0".as_slice(),
        ),
        (
            "FLEET large-set (16B)",
            arena_hex.as_slice(),
            offs_hex.as_slice(),
            b"0123456789abcdef\0".as_slice(),
        ),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &off in offs {
                    acc = acc.wrapping_add(unsafe { f(buf.as_ptr().add(off), set.as_ptr()) });
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b' ');
        let buf = buf_alloc.as_mut_slice();
        for &sz in COARSE_SWEEP_SIZES {
            let iters = sweep_iters(sz);
            for &(tag, fill_ch, set) in &[
                ("set=2B", b' ', b" \t\0".as_slice()),
                ("set=4B", b' ', b" \t\r\n\0".as_slice()),
                ("set=16B", b'a', b"0123456789abcdef\0".as_slice()),
            ] {
                buf[..sz].fill(fill_ch);
                buf[sz] = b'Z';
                buf[sz + 1] = 0;
                let s = buf.as_ptr();
                let a = set.as_ptr();
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc = acc.wrapping_add(unsafe { f(black_box(s), black_box(a)) });
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

fn bench_strcspn_like<F: Copy>(
    name: &str,
    seed: u64,
    sf_fn: F,
    lc_fn: F,
    call: impl Fn(F, *const u8, *const u8) -> usize,
    sweep: bool,
    stats: &mut Stats,
) {
    println!("\n=== {name} ===");
    let arena = build_string_arena(seed, true);
    let sf = black_box(sf_fn);
    let lc = black_box(lc_fn);

    for &(label, set) in &[
        ("FLEET 2B hit ('/:')", b"/:\0".as_slice()),
        ("FLEET 4B miss ('?!;=')", b"?!;=\0".as_slice()),
        ("FLEET 12B miss (delims)", b"?!;= \t\r\n<>[]\0".as_slice()),
    ] {
        let (sf_ns, lc_ns) = measure_pair(FLEET_CALLS, sf, lc, |f| {
            let mut acc = 0usize;
            for _ in 0..FLEET_PASSES {
                for &off in &arena.offsets {
                    acc ^= call(f, unsafe { arena.buf.as_ptr().add(off) }, set.as_ptr());
                }
            }
            black_box(acc);
        });
        stats.record_fleet(label, sf_ns, lc_ns);
    }

    if sweep {
        let mut buf_alloc = AlignedBuf::new(8192, 64, b'a');
        let buf = buf_alloc.as_mut_slice();
        for &sz in COARSE_SWEEP_SIZES {
            let iters = sweep_iters(sz);
            buf[..sz].fill(b'a');
            buf[sz] = 0;
            for &(tag, set) in &[
                ("set=2B-miss", b"\r\n\0".as_slice()),
                ("set=4B-miss", b" \t\r\n\0".as_slice()),
                ("set=12B-miss", b"?!;= \t\r\n<>[]\0".as_slice()),
            ] {
                let s = buf.as_ptr();
                let r = set.as_ptr();
                let (sf_ns, lc_ns) = measure_pair(iters, sf, lc, |f| {
                    let mut acc = 0usize;
                    for _ in 0..iters {
                        acc ^= call(f, black_box(s), black_box(r));
                    }
                    black_box(acc);
                });
                stats.record_fixed(sz, tag, sf_ns, lc_ns);
            }
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod guard {
    use core::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn sysconf(name: c_int) -> isize;
    }

    const PROT_READ_WRITE: c_int = 3;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANON: c_int = 0x20;
    #[cfg(target_os = "macos")]
    const MAP_ANON: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;

    /// Maps (and leaks) `[RW page][RW page][PROT_NONE page]`; returns `(start, guard_start)`.
    pub fn rw_then_guard() -> (*mut u8, *mut u8) {
        unsafe {
            let page = sysconf(SC_PAGESIZE) as usize;
            let base = mmap(
                core::ptr::null_mut(),
                3 * page,
                PROT_READ_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            );
            assert_ne!(base as usize, usize::MAX, "mmap failed");
            let base = base.cast::<u8>();
            let guard = base.add(2 * page);
            assert_eq!(mprotect(guard.cast(), page, 0), 0, "mprotect failed");
            (base, guard)
        }
    }
}

/// Short buffers that end right before an inaccessible page, and `n == 0` calls with null
/// pointers. Masked vector accesses whose masked-off lanes touch such a page are legal (no
/// fault) but can take a ~100+ ns microcode assist; fixed-size sweeps never place buffers there.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn bench_page_edge(stats: &mut Stats) {
    /// Times 5,000 calls of `call(f)` for both implementations and records a fixed case.
    fn edge_case<F: Copy, R>(
        stats: &mut Stats,
        sz: usize,
        tag: &str,
        (sf, lc): (F, F),
        mut call: impl FnMut(F) -> R,
    ) {
        const ITERS: usize = 5_000;
        let (a, b) = measure_pair(ITERS, sf, lc, |f| {
            for _ in 0..ITERS {
                black_box(call(f));
            }
        });
        stats.record_fixed(sz, tag, a, b);
    }

    println!("\n=== page edge (flush against PROT_NONE; null with n = 0) ===");
    let (base, guard) = guard::rw_then_guard();
    let rw_len = guard as usize - base as usize;
    for i in 0..rw_len {
        unsafe { *base.add(i) = b'a' + (i % 7) as u8 };
    }
    let scratch = unsafe { base.add(512) };
    let null = core::ptr::null_mut::<u8>();
    let cpy: (MemcpyFn, MemcpyFn) = (faststrings::memcpy, libc_memcpy);
    let set: (MemsetFn, MemsetFn) = (faststrings::memset, libc_memset);
    let cmp: (MemcmpFn, MemcmpFn) = (faststrings::memcmp, libc_memcmp);
    let mem: (MemmemFn, MemmemFn) = (faststrings::memmem, libc_memmem);

    for &n in &[8usize, 24] {
        let edge = unsafe { guard.sub(n) };
        edge_case(stats, n, "memcpy src@edge", cpy, |f| unsafe {
            f(black_box(scratch), black_box(edge), n)
        });
        edge_case(stats, n, "memset dst@edge", set, |f| unsafe {
            f(black_box(edge), 0x61, n)
        });
        edge_case(stats, n, "memcmp a,b@edge", cmp, |f| unsafe {
            f(black_box(edge), black_box(edge), n)
        });
    }
    let needle = b"zzzzzzzz";
    let (hay_edge, needle_edge) = unsafe { (guard.sub(40), guard.sub(8)) };
    edge_case(stats, 40, "memmem hay@edge", mem, |f| unsafe {
        f(black_box(hay_edge), 40, needle.as_ptr(), 8)
    });
    edge_case(stats, 40, "memmem needle@edge", mem, |f| unsafe {
        f(black_box(scratch), 40, black_box(needle_edge), 8)
    });
    edge_case(stats, 0, "memcpy null", cpy, |f| unsafe {
        f(black_box(null), black_box(null), 0)
    });
    edge_case(stats, 0, "memset null", set, |f| unsafe {
        f(black_box(null), 0, 0)
    });
    edge_case(stats, 0, "memcmp null", cmp, |f| unsafe {
        f(black_box(null), black_box(null), 0)
    });
}

const LARGE_UNALIGN_SIZES: &[usize] = &[64 << 10, 1 << 20, 16 << 20, 128 << 20];
const LARGE_PINGPONG_SIZES: &[usize] = &[256 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20];
const LARGE_OVERLAP_SIZES: &[usize] = &[64 << 10, 1 << 20, 16 << 20, 64 << 20, 128 << 20];
const LARGE_ZERO_PAD_SIZES: &[usize] = LARGE_OVERLAP_SIZES;
const LARGE_MEMCMP_UNALIGN_SIZES: &[usize] = &[1 << 20, 16 << 20, 64 << 20];
const LARGE_PAGE_EDGE_SIZES: &[usize] = &[1 << 20, 16 << 20];

/// Reusable pair of 64 KiB-aligned large buffers (`page_off = 0` and `2048`) shared across
/// `bench_*_large` routines so a full `--large` run faults at most two arenas instead of ~3 GiB
/// of repeated `mmap`/`munmap` churn.
struct LargePool {
    a: Option<AlignedBuf>,
    b: Option<AlignedBuf>,
    min_a: usize,
}

impl LargePool {
    fn new(min_a: usize) -> Self {
        Self {
            a: None,
            b: None,
            min_a,
        }
    }

    fn ensure(
        slot: &mut Option<AlignedBuf>,
        len: usize,
        min_alloc: usize,
        page_off: usize,
        fill: Option<u8>,
    ) -> &mut [u8] {
        if slot.as_ref().is_none_or(|buf| buf.len < len) {
            *slot = Some(AlignedBuf::new_large(
                len.max(min_alloc),
                page_off,
                fill.unwrap_or(0x5A),
            ));
        } else if let Some(ch) = fill {
            slot.as_mut().unwrap().as_mut_slice()[..len].fill(ch);
        }
        &mut slot.as_mut().unwrap().as_mut_slice()[..len]
    }

    fn a(&mut self, len: usize, fill: u8) -> &mut [u8] {
        Self::ensure(&mut self.a, len, self.min_a, 0, Some(fill))
    }

    fn a_raw(&mut self, len: usize) -> &mut [u8] {
        Self::ensure(&mut self.a, len, self.min_a, 0, None)
    }

    fn pair(
        &mut self,
        len_a: usize,
        fill_a: u8,
        len_b: usize,
        fill_b: u8,
    ) -> (&mut [u8], &mut [u8]) {
        let a = Self::ensure(&mut self.a, len_a, self.min_a, 0, Some(fill_a));
        let b = Self::ensure(&mut self.b, len_b, 0, 2048, Some(fill_b));
        (a, b)
    }
}

fn bench_large_hot<F: Copy>(
    stats: &mut Stats,
    sz: usize,
    tag: &str,
    sf: F,
    lc: F,
    mut call: impl FnMut(F) -> usize,
) {
    let iters = large_hot_iters(sz);
    let (sf_ns, lc_ns) = measure_large(iters, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..iters {
            acc ^= call(f);
        }
        black_box(acc);
    });
    stats.record_large(sz, tag, sf_ns, lc_ns);
}

fn bench_large_stream<F: Copy>(
    stats: &mut Stats,
    sz: usize,
    ring: usize,
    tag: &str,
    sf: F,
    lc: F,
    mut call: impl FnMut(F, usize) -> usize,
) {
    let slots = ring / sz;
    let calls = (LARGE_STREAM_BUDGET / sz).clamp(1, slots);
    let mut next = 0usize;
    let (sf_ns, lc_ns) = measure_large(calls, sf, lc, |f| {
        let mut acc = 0usize;
        for _ in 0..calls {
            acc ^= call(f, next * sz);
            next = (next + 1) % slots;
        }
        black_box(acc);
    });
    stats.record_large(sz, tag, sf_ns, lc_ns);
}

fn bench_memcpy_large(pool: &mut LargePool, stats: &mut Stats) {
    println!("\n=== memcpy (large) ===");
    let (src_buf, dst_buf) = pool.pair(LARGE_COPY_RING + 64, 0x5A, LARGE_COPY_RING + 64, 0xA5);
    let src_ptr = src_buf.as_mut_ptr();
    let dst_ptr = dst_buf.as_mut_ptr();
    let sf: MemcpyFn = black_box(faststrings::memcpy);
    let lc: MemcpyFn = black_box(libc_memcpy);

    for &sz in LARGE_BULK_SIZES {
        bench_large_hot(stats, sz, "aligned-hot", sf, lc, |f| unsafe {
            f(
                black_box(dst_ptr),
                black_box(src_ptr.cast_const()),
                black_box(sz),
            ) as usize
        });

        if LARGE_UNALIGN_SIZES.contains(&sz) {
            let s = unsafe { src_ptr.cast_const().add(3) };
            let d = unsafe { dst_ptr.add(5) };
            bench_large_hot(stats, sz, "unalign-hot", sf, lc, |f| unsafe {
                f(black_box(d), black_box(s), black_box(sz)) as usize
            });
        }

        if LARGE_PINGPONG_SIZES.contains(&sz) {
            let pairs = (large_hot_iters(sz) / 2).max(1);
            let (sf_ns, lc_ns) = measure_large(pairs * 2, sf, lc, |f| {
                let mut acc = 0usize;
                for _ in 0..pairs {
                    acc ^= unsafe {
                        f(
                            black_box(dst_ptr),
                            black_box(src_ptr.cast_const()),
                            black_box(sz),
                        )
                    } as usize;
                    acc ^= unsafe {
                        f(
                            black_box(src_ptr),
                            black_box(dst_ptr.cast_const()),
                            black_box(sz),
                        )
                    } as usize;
                }
                black_box(acc);
            });
            stats.record_large(sz, "ping-pong", sf_ns, lc_ns);
        }

        if sz >= (64 << 10) {
            bench_large_stream(
                stats,
                sz,
                LARGE_COPY_RING,
                "cold-stream",
                sf,
                lc,
                |f, off| unsafe {
                    f(
                        dst_ptr.add(off),
                        src_ptr.cast_const().add(off),
                        black_box(sz),
                    ) as usize
                },
            );
        }
    }
}

fn bench_memset_large(pool: &mut LargePool, stats: &mut Stats) {
    println!("\n=== memset (large) ===");
    let dst_ptr = pool.a(LARGE_SET_RING + 64, 0xA5).as_mut_ptr();
    let sf: MemsetFn = black_box(faststrings::memset);
    let lc: MemsetFn = black_box(libc_memset);

    for &sz in LARGE_MEMSET_SIZES {
        for &(tag, val) in &[("zero-hot", 0i32), ("nonzero-hot", 0x5Ai32)] {
            bench_large_hot(stats, sz, tag, sf, lc, |f| unsafe {
                f(black_box(dst_ptr), black_box(val), black_box(sz)) as usize
            });
        }

        if LARGE_UNALIGN_SIZES.contains(&sz) {
            let d = unsafe { dst_ptr.add(5) };
            bench_large_hot(stats, sz, "unalign-hot", sf, lc, |f| unsafe {
                f(black_box(d), black_box(0x5A), black_box(sz)) as usize
            });
        }

        if ((64 << 10)..=(128 << 20)).contains(&sz) {
            for &(tag, val) in &[("zero-cold", 0i32), ("nonzero-cold", 0x5Ai32)] {
                bench_large_stream(stats, sz, LARGE_SET_RING, tag, sf, lc, |f, off| unsafe {
                    f(dst_ptr.add(off), black_box(val), black_box(sz)) as usize
                });
            }
        }
    }
}

fn bench_memmove_large(pool: &mut LargePool, stats: &mut Stats) {
    println!("\n=== memmove (large) ===");
    let (src_buf, dst_buf) = pool.pair(LARGE_COPY_RING + 64, 0x5A, LARGE_COPY_RING + 64, 0xA5);
    let src_ptr = src_buf.as_ptr();
    let dst_ptr = dst_buf.as_mut_ptr();
    let sf: MemcpyFn = black_box(faststrings::memmove);
    let lc: MemcpyFn = black_box(libc_memmove);

    for &sz in LARGE_BULK_SIZES {
        bench_large_hot(stats, sz, "disjoint-hot", sf, lc, |f| unsafe {
            f(black_box(dst_ptr), black_box(src_ptr), black_box(sz)) as usize
        });

        if LARGE_OVERLAP_SIZES.contains(&sz) {
            let s_fwd = unsafe { dst_ptr.add(64) };
            bench_large_hot(stats, sz, "fwd-overlap", sf, lc, |f| unsafe {
                f(black_box(dst_ptr), black_box(s_fwd), black_box(sz)) as usize
            });
            bench_large_hot(stats, sz, "bwd-overlap", sf, lc, |f| unsafe {
                f(black_box(s_fwd), black_box(dst_ptr), black_box(sz)) as usize
            });
        }

        if sz >= (1 << 20) {
            bench_large_stream(
                stats,
                sz,
                LARGE_COPY_RING,
                "disjoint-cold",
                sf,
                lc,
                |f, off| unsafe { f(dst_ptr.add(off), src_ptr.add(off), black_box(sz)) as usize },
            );
        }
    }
}

fn bench_memcmp_large(pool: &mut LargePool, stats: &mut Stats) {
    println!("\n=== memcmp (large) ===");
    let max_sz = *LARGE_BULK_SIZES.last().unwrap();
    let (a_buf, b_buf) = pool.pair(max_sz + 64, 0x41, max_sz + 64, 0x41);
    let (a_ptr, b_ptr) = (a_buf.as_ptr(), b_buf.as_ptr());
    let sf: MemcmpFn = black_box(faststrings::memcmp);
    let lc: MemcmpFn = black_box(libc_memcmp);

    for &sz in LARGE_BULK_SIZES {
        bench_large_hot(stats, sz, "equal", sf, lc, |f| unsafe {
            f(black_box(a_ptr), black_box(b_ptr), black_box(sz)).cast_unsigned() as usize
        });

        if LARGE_MEMCMP_UNALIGN_SIZES.contains(&sz) {
            let a = unsafe { a_ptr.add(3) };
            let b = unsafe { b_ptr.add(5) };
            bench_large_hot(stats, sz, "equal-unalign", sf, lc, |f| unsafe {
                f(black_box(a), black_box(b), black_box(sz)).cast_unsigned() as usize
            });
        }
    }
}

fn bench_scan_large<F: Copy>(
    name: &str,
    tag: &str,
    sf_fn: F,
    lc_fn: F,
    call: impl Fn(F, *const u8, usize) -> usize,
    pool: &mut LargePool,
    stats: &mut Stats,
) {
    println!("\n=== {name} (large) ===");
    let max_sz = *LARGE_SCAN_SIZES.last().unwrap();
    let buf = pool.a(max_sz + 64, b'a');
    let sf = black_box(sf_fn);
    let lc = black_box(lc_fn);

    for &sz in LARGE_SCAN_SIZES {
        buf[sz] = 0;
        let ptr = buf.as_ptr();
        bench_large_hot(stats, sz, tag, sf, lc, |f| call(f, black_box(ptr), sz));
        buf[sz] = b'a';
    }
}

fn bench_strcmp_like_large<F: Copy>(
    name: &str,
    sf_fn: F,
    lc_fn: F,
    call: impl Fn(F, *const u8, *const u8, usize) -> i32,
    pool: &mut LargePool,
    stats: &mut Stats,
) {
    println!("\n=== {name} (large) ===");
    let max_sz = *LARGE_SCAN_SIZES.last().unwrap();
    let (a, b) = pool.pair(max_sz + 64, b'a', max_sz + 64, b'a');
    let sf = black_box(sf_fn);
    let lc = black_box(lc_fn);

    for &sz in LARGE_SCAN_SIZES {
        a[sz] = 0;
        b[sz] = 0;
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        bench_large_hot(stats, sz, "equal", sf, lc, |f| {
            call(f, black_box(ap), black_box(bp), sz).cast_unsigned() as usize
        });
        a[sz] = b'a';
        b[sz] = b'a';
    }
}

fn bench_strcpy_like_large(
    name: &str,
    sf: StrcpyFn,
    lc: StrcpyFn,
    pool: &mut LargePool,
    stats: &mut Stats,
) {
    println!("\n=== {name} (large) ===");
    let max_sz = *LARGE_SCAN_SIZES.last().unwrap();
    let (src, dst) = pool.pair(max_sz + 8192, b'a', max_sz + 8192, 0xA5);
    let dst_ptr = dst.as_mut_ptr();
    let sf = black_box(sf);
    let lc = black_box(lc);

    for &sz in LARGE_SCAN_SIZES {
        src[sz] = 0;
        let s = src.as_ptr();
        bench_large_hot(stats, sz, "aligned", sf, lc, |f| unsafe {
            f(black_box(dst_ptr), black_box(s)) as usize
        });
        src[sz] = b'a';

        if LARGE_PAGE_EDGE_SIZES.contains(&sz) {
            let sa = 4096 - 16;
            src[sa + sz] = 0;
            let s = unsafe { src.as_ptr().add(sa) };
            bench_large_hot(stats, sz, "page-edge", sf, lc, |f| unsafe {
                f(black_box(dst_ptr), black_box(s)) as usize
            });
            src[sa + sz] = b'a';
        }
    }
}

fn bench_strncpy_like_large(
    name: &str,
    sf: MemcpyFn,
    lc: MemcpyFn,
    pool: &mut LargePool,
    stats: &mut Stats,
) {
    println!("\n=== {name} (large) ===");
    let max_copy = *LARGE_SCAN_SIZES.last().unwrap();
    let max_pad = *LARGE_ZERO_PAD_SIZES.last().unwrap();
    let (src, dst) = pool.pair(max_copy + 64, b'a', max_pad + 64, 0xA5);
    let dst_ptr = dst.as_mut_ptr();
    let sf = black_box(sf);
    let lc = black_box(lc);

    for &sz in LARGE_SCAN_SIZES {
        src[sz] = 0;
        let s = src.as_ptr();
        bench_large_hot(stats, sz, "full-copy", sf, lc, |f| unsafe {
            f(black_box(dst_ptr), black_box(s), black_box(sz + 1)) as usize
        });
        src[sz] = b'a';
    }

    let short = b"hi\0";
    for &sz in LARGE_ZERO_PAD_SIZES {
        bench_large_hot(stats, sz, "zero-pad", sf, lc, |f| unsafe {
            f(black_box(dst_ptr), black_box(short.as_ptr()), black_box(sz)) as usize
        });
    }
}

fn bench_memccpy_large(pool: &mut LargePool, stats: &mut Stats) {
    println!("\n=== memccpy (large) ===");
    let max_sz = *LARGE_SCAN_SIZES.last().unwrap();
    let (src, dst) = pool.pair(max_sz + 64, b'a', max_sz + 64, 0xA5);
    let (src_ptr, dst_ptr) = (src.as_ptr(), dst.as_mut_ptr());
    let sf: MemccpyFn = black_box(faststrings::memccpy);
    let lc: MemccpyFn = black_box(libc_memccpy);

    for &sz in LARGE_SCAN_SIZES {
        bench_large_hot(stats, sz, "miss", sf, lc, |f| unsafe {
            f(
                black_box(dst_ptr),
                black_box(src_ptr),
                black_box(i32::from(b'?')),
                black_box(sz),
            ) as usize
        });
    }
}

fn bench_substr_like_large<F: Copy>(
    name: &str,
    sf_fn: F,
    lc_fn: F,
    call: impl Fn(F, *const u8, usize, *const u8, usize) -> usize,
    pool: &mut LargePool,
    stats: &mut Stats,
) {
    println!("\n=== {name} (large) ===");
    let max_sz = *LARGE_SUBSTR_SIZES.last().unwrap();
    let hay = pool.a_raw(max_sz + 64);
    fill_substr_haystack(hay);
    let needle = b"abcdeZ\0";
    let sf = black_box(sf_fn);
    let lc = black_box(lc_fn);

    for &sz in LARGE_SUBSTR_SIZES {
        let saved = hay[sz];
        hay[sz] = 0;
        let h = hay.as_ptr();
        bench_large_hot(stats, sz, "ndl=6-miss", sf, lc, |f| {
            call(
                f,
                black_box(h),
                black_box(sz),
                black_box(needle.as_ptr()),
                black_box(needle.len() - 1),
            )
        });
        hay[sz] = saved;
    }
}

fn bench_strspn_large(pool: &mut LargePool, stats: &mut Stats) {
    println!("\n=== strspn (large) ===");
    let max_sz = *LARGE_SUBSTR_SIZES.last().unwrap();
    let buf = pool.a_raw(max_sz + 64);
    let sf: StrspnFn = black_box(faststrings::strspn);
    let lc: StrspnFn = black_box(libc_strspn);

    for &(tag, fill_ch, set) in &[
        ("set=4B", b' ', b" \t\r\n\0".as_slice()),
        ("set=16B", b'a', b"0123456789abcdef\0".as_slice()),
    ] {
        buf[..max_sz].fill(fill_ch);
        for &sz in LARGE_SUBSTR_SIZES {
            buf[sz] = b'Z';
            buf[sz + 1] = 0;
            let s = buf.as_ptr();
            bench_large_hot(stats, sz, tag, sf, lc, |f| unsafe {
                f(black_box(s), black_box(set.as_ptr()))
            });
            buf[sz] = fill_ch;
            buf[sz + 1] = fill_ch;
        }
    }
}

fn bench_strcspn_like_large<F: Copy>(
    name: &str,
    sf_fn: F,
    lc_fn: F,
    call: impl Fn(F, *const u8, *const u8) -> usize,
    pool: &mut LargePool,
    stats: &mut Stats,
) {
    println!("\n=== {name} (large) ===");
    let max_sz = *LARGE_SUBSTR_SIZES.last().unwrap();
    let buf = pool.a(max_sz + 64, b'a');
    let sf = black_box(sf_fn);
    let lc = black_box(lc_fn);

    for &(tag, set) in &[
        ("set=4B-miss", b" \t\r\n\0".as_slice()),
        ("set=12B-miss", b"?!;= \t\r\n<>[]\0".as_slice()),
    ] {
        for &sz in LARGE_SUBSTR_SIZES {
            buf[sz] = 0;
            let s = buf.as_ptr();
            bench_large_hot(stats, sz, tag, sf, lc, |f| {
                call(f, black_box(s), black_box(set.as_ptr()))
            });
            buf[sz] = b'a';
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run_large(run: impl Fn(&str) -> bool, stats: &mut Stats) {
    let min_a = if run("memset") {
        LARGE_SET_RING + 64
    } else {
        0
    };
    let mut pool = LargePool::new(min_a);
    if run("memcpy") {
        bench_memcpy_large(&mut pool, stats);
    }
    if run("memset") {
        bench_memset_large(&mut pool, stats);
    }
    if run("memmove") {
        bench_memmove_large(&mut pool, stats);
    }
    if run("memcmp") {
        bench_memcmp_large(&mut pool, stats);
    }
    if run("memchr") {
        bench_scan_large::<MemchrFn>(
            "memchr",
            "miss",
            faststrings::memchr,
            libc_memchr,
            |f, p, sz| unsafe { f(p, black_box(i32::from(b'?')), black_box(sz)) } as usize,
            &mut pool,
            stats,
        );
    }
    #[cfg(target_os = "linux")]
    if run("memrchr") {
        bench_scan_large::<MemchrFn>(
            "memrchr",
            "miss",
            faststrings::memrchr,
            libc_memrchr,
            |f, p, sz| unsafe { f(p, black_box(i32::from(b'?')), black_box(sz)) } as usize,
            &mut pool,
            stats,
        );
    }
    if run("strlen") {
        bench_scan_large::<StrlenFn>(
            "strlen",
            "aligned",
            faststrings::strlen,
            libc_strlen,
            |f, p, _| unsafe { f(p) },
            &mut pool,
            stats,
        );
    }
    if run("strnlen") {
        bench_scan_large::<StrnlenFn>(
            "strnlen",
            "aligned",
            faststrings::strnlen,
            libc_strnlen,
            |f, p, sz| unsafe { f(p, black_box(sz + 64)) },
            &mut pool,
            stats,
        );
    }
    if run("strchr") {
        bench_scan_large::<StrchrFn>(
            "strchr",
            "miss",
            faststrings::strchr,
            libc_strchr,
            |f, p, _| unsafe { f(p, black_box(i32::from(b'?'))) } as usize,
            &mut pool,
            stats,
        );
    }
    #[cfg(target_os = "linux")]
    if run("strchrnul") {
        bench_scan_large::<StrchrFn>(
            "strchrnul",
            "miss",
            faststrings::strchrnul,
            libc_strchrnul,
            |f, p, _| unsafe { f(p, black_box(i32::from(b'?'))) } as usize,
            &mut pool,
            stats,
        );
    }
    if run("strrchr") {
        bench_scan_large::<StrchrFn>(
            "strrchr",
            "miss",
            faststrings::strrchr,
            libc_strrchr,
            |f, p, _| unsafe { f(p, black_box(i32::from(b'?'))) } as usize,
            &mut pool,
            stats,
        );
    }
    if run("strcmp") {
        bench_strcmp_like_large::<StrcmpFn>(
            "strcmp",
            faststrings::strcmp,
            libc_strcmp,
            |f, a, b, _| unsafe { f(a, b) },
            &mut pool,
            stats,
        );
    }
    if run("strncmp") {
        bench_strcmp_like_large::<MemcmpFn>(
            "strncmp",
            faststrings::strncmp,
            libc_strncmp,
            |f, a, b, sz| unsafe { f(a, b, black_box(sz + 64)) },
            &mut pool,
            stats,
        );
    }
    if run("strcpy") {
        bench_strcpy_like_large("strcpy", faststrings::strcpy, libc_strcpy, &mut pool, stats);
    }
    if run("stpcpy") {
        bench_strcpy_like_large("stpcpy", faststrings::stpcpy, libc_stpcpy, &mut pool, stats);
    }
    if run("strncpy") {
        bench_strncpy_like_large(
            "strncpy",
            faststrings::strncpy,
            libc_strncpy,
            &mut pool,
            stats,
        );
    }
    if run("stpncpy") {
        bench_strncpy_like_large(
            "stpncpy",
            faststrings::stpncpy,
            libc_stpncpy,
            &mut pool,
            stats,
        );
    }
    if run("memccpy") {
        bench_memccpy_large(&mut pool, stats);
    }
    if run("strstr") {
        bench_substr_like_large::<StrstrFn>(
            "strstr",
            faststrings::strstr,
            libc_strstr,
            |f, h, _, n, _| unsafe { f(h, n) } as usize,
            &mut pool,
            stats,
        );
    }
    if run("memmem") {
        bench_substr_like_large::<MemmemFn>(
            "memmem",
            faststrings::memmem,
            libc_memmem,
            |f, h, hl, n, nl| unsafe { f(h, hl, n, nl) } as usize,
            &mut pool,
            stats,
        );
    }
    if run("strspn") {
        bench_strspn_large(&mut pool, stats);
    }
    if run("strcspn") {
        bench_strcspn_like_large::<StrspnFn>(
            "strcspn",
            faststrings::strcspn,
            libc_strcspn,
            |f, s, r| unsafe { f(s, r) },
            &mut pool,
            stats,
        );
    }
    if run("strpbrk") {
        bench_strcspn_like_large::<StrstrFn>(
            "strpbrk",
            faststrings::strpbrk,
            libc_strpbrk,
            |f, s, a| unsafe { f(s, a) } as usize,
            &mut pool,
            stats,
        );
    }
}

/// The default (non-`--large`) suites, in order; `run(name)` applies the CLI name filters.
#[allow(clippy::too_many_lines)]
fn run_suites(run: impl Fn(&str) -> bool, sweep: bool, stats: &mut Stats) {
    if run("memcpy") {
        bench_memcpy(sweep, stats);
    }
    if run("memset") {
        bench_memset(sweep, stats);
    }
    if run("memcmp") {
        bench_memcmp(sweep, stats);
    }
    if run("strlen") {
        bench_strlen(sweep, stats);
    }
    if run("strchr") {
        bench_strchr_like(
            "strchr",
            0x5555_6666_7777_8888,
            faststrings::strchr,
            libc_strchr,
            sweep,
            stats,
        );
    }
    if run("strrchr") {
        bench_strrchr(sweep, stats);
    }
    if run("strcpy") {
        bench_strcpy_like(
            "strcpy",
            0x7777_8888_9999_AAAA,
            faststrings::strcpy,
            libc_strcpy,
            sweep,
            stats,
        );
    }
    if run("stpcpy") {
        bench_strcpy_like(
            "stpcpy",
            0x7888_9999_AAAA_BBBB,
            faststrings::stpcpy,
            libc_stpcpy,
            sweep,
            stats,
        );
    }
    if run("strncpy") {
        bench_strncpy_like(
            "strncpy",
            0x7999_AAAA_BBBB_CCCC,
            faststrings::strncpy,
            libc_strncpy,
            sweep,
            stats,
        );
    }
    if run("stpncpy") {
        bench_strncpy_like(
            "stpncpy",
            0x7AAA_BBBB_CCCC_DDDD,
            faststrings::stpncpy,
            libc_stpncpy,
            sweep,
            stats,
        );
    }
    if run("memmove") {
        bench_memmove(sweep, stats);
    }
    if run("memchr") {
        bench_memchr_like(
            "memchr",
            0x8111_2222_3333_4444,
            faststrings::memchr,
            libc_memchr,
            sweep,
            stats,
        );
    }
    #[cfg(target_os = "linux")]
    if run("memrchr") {
        bench_memchr_like(
            "memrchr",
            0x8222_3333_4444_5555,
            faststrings::memrchr,
            libc_memrchr,
            sweep,
            stats,
        );
    }
    if run("strcmp") {
        bench_strcmp(sweep, stats);
    }
    if run("strncmp") {
        bench_strncmp(sweep, stats);
    }
    if run("strnlen") {
        bench_strnlen(sweep, stats);
    }
    #[cfg(target_os = "linux")]
    if run("strchrnul") {
        bench_strchr_like(
            "strchrnul",
            0xEEEE_FFFF_0001_0002,
            faststrings::strchrnul,
            libc_strchrnul,
            sweep,
            stats,
        );
    }
    if run("strstr") {
        bench_strstr(sweep, stats);
    }
    if run("memmem") {
        bench_memmem(sweep, stats);
    }
    if run("memccpy") {
        bench_memccpy(sweep, stats);
    }
    if run("strspn") {
        bench_strspn(sweep, stats);
    }
    if run("strcspn") {
        bench_strcspn_like::<StrspnFn>(
            "strcspn",
            0x9494_A5A5_B6B6_C7C7,
            faststrings::strcspn,
            libc_strcspn,
            |f, s, r| unsafe { f(s, r) },
            sweep,
            stats,
        );
    }
    if run("strpbrk") {
        bench_strcspn_like::<StrstrFn>(
            "strpbrk",
            0x9595_A6A6_B7B7_C8C8,
            faststrings::strpbrk,
            libc_strpbrk,
            |f, s, a| unsafe { f(s, a) } as usize,
            sweep,
            stats,
        );
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if sweep && run("edge") {
        bench_page_edge(stats);
    }
}

#[allow(clippy::assertions_on_constants)]
fn main() {
    assert!(
        !cfg!(feature = "c-abi"),
        "vs_glibc must be built without --features c-abi (c-abi wrappers shadow {BASELINE_NAME})",
    );

    let args: Vec<String> = std::env::args().skip(1).collect();
    let fleet_only = args.iter().any(|a| a == "--fleet");
    let large_only = args.iter().any(|a| a == "--large");
    let filters: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| !a.starts_with("--"))
        .collect();
    let run = |name: &str| filters.is_empty() || filters.contains(&name);

    let sweep = !fleet_only;
    // Brief ~30ms warmup spin so hybrid P/E-core schedulers promote the thread to a P-core.
    let warm_start = Instant::now();
    let mut spin = 1u64;
    while warm_start.elapsed().as_millis() < 30 {
        spin = spin.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    }
    black_box(spin);

    let t_start = Instant::now();
    let mut stats = Stats::default();
    if large_only {
        run_large(run, &mut stats);
    } else {
        run_suites(run, sweep, &mut stats);
    }
    stats.print_summary();
    println!(
        "Total benchmark wall time: {:.2}s",
        t_start.elapsed().as_secs_f64()
    );
}
