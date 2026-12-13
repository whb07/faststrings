//! faststrings against glibc, per call, on identical inputs.
//!
//! Both sides are called through black-boxed function pointers (the way a C
//! caller reaches glibc through the PLT), so neither is inlined into the
//! timing loop. faststrings is measured through its public safe API: the
//! cost of slices and run-time dispatch is included.
//!
//! Each case takes 11 interleaved samples per side (alternating which side
//! goes first) and reports the median time per call and the median of the
//! paired faststrings/glibc ratios with its interquartile range.
//! A full run takes well under a minute.
//!
//! Run (pinning to one core steadies the numbers):
//!   taskset -c 2 cargo bench --bench vs_glibc
//!   taskset -c 2 cargo bench --bench vs_glibc -- strcmp       # substring filter
//!   taskset -c 2 cargo bench --bench vs_glibc -- --wide       # wide input-length matrix
//!   FASTSTRINGS_BENCH_WIDE=1 taskset -c 2 cargo bench --bench vs_glibc
//!   taskset -c 2 cargo bench --bench vs_glibc -- --small      # only the size mixes
//! This measures the generic x86-64 build that downstream crates get (AVX2
//! detected at run time); add RUSTFLAGS="-C target-cpu=x86-64-v3" to measure
//! a build with AVX2 enabled at compile time.
//! FASTSTRINGS_MAX_RATIO=<r> exits non-zero when any median ratio exceeds r.
//! FASTSTRINGS_BENCH_SAMPLE_US=<us> overrides the per-sample target (default 400).
//!
//! Besides the fixed-size cases, every commonly used function has a "mix"
//! case: each call takes the next entry of a 4096-entry table of sizes (and
//! offsets, hit positions, ...) drawn from the heavily small-skewed,
//! multimodal distributions that production profiles of these functions
//! report (most calls under 64 bytes; comparisons that usually differ within
//! the first few bytes). Unlike a fixed-size case, the size-class branches of
//! both implementations are not perfectly predicted there. The name of each
//! mix case gives the median and 90th-percentile size of its table.
//!
//! Buffers are hot in cache. Source and destination sit 2 KiB apart modulo
//! 4 KiB (no 4K aliasing) unless a case says otherwise.

#![cfg_attr(
    not(all(target_os = "linux", target_env = "gnu")),
    allow(dead_code, unused_imports)
)]

use core::ffi::{c_char, c_int, c_void};
use faststrings as fs;
use faststrings::types::wchar_t;
use std::hint::black_box as bb;
use std::time::{Duration, Instant};

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn main() {
    eprintln!("vs_glibc needs Linux with glibc");
}

type W = wchar_t;

#[cfg(all(target_os = "linux", target_env = "gnu"))]
unsafe extern "C" {
    fn memcpy(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void;
    fn memmove(d: *mut c_void, s: *const c_void, n: usize) -> *mut c_void;
    fn memset(d: *mut c_void, c: c_int, n: usize) -> *mut c_void;
    fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int;
    fn memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void;
    fn memrchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void;
    fn memmem(h: *const c_void, hl: usize, n: *const c_void, nl: usize) -> *mut c_void;
    fn strlen(s: *const c_char) -> usize;
    fn strnlen(s: *const c_char, n: usize) -> usize;
    fn strcmp(a: *const c_char, b: *const c_char) -> c_int;
    fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int;
    fn strcasecmp(a: *const c_char, b: *const c_char) -> c_int;
    fn strverscmp(a: *const c_char, b: *const c_char) -> c_int;
    fn strchr(s: *const c_char, c: c_int) -> *mut c_char;
    fn strrchr(s: *const c_char, c: c_int) -> *mut c_char;
    fn strstr(h: *const c_char, n: *const c_char) -> *mut c_char;
    fn strcasestr(h: *const c_char, n: *const c_char) -> *mut c_char;
    fn strspn(s: *const c_char, a: *const c_char) -> usize;
    fn strcspn(s: *const c_char, a: *const c_char) -> usize;
    fn strpbrk(s: *const c_char, a: *const c_char) -> *mut c_char;
    fn strcpy(d: *mut c_char, s: *const c_char) -> *mut c_char;
    fn strncpy(d: *mut c_char, s: *const c_char, n: usize) -> *mut c_char;
    fn strcat(d: *mut c_char, s: *const c_char) -> *mut c_char;
    fn strlcpy(d: *mut c_char, s: *const c_char, n: usize) -> usize;
    fn strtok_r(s: *mut c_char, d: *const c_char, save: *mut *mut c_char) -> *mut c_char;
    fn wcslen(s: *const W) -> usize;
    fn wcscmp(a: *const W, b: *const W) -> c_int;
    fn wcsncmp(a: *const W, b: *const W, n: usize) -> c_int;
    fn wcschr(s: *const W, c: W) -> *mut W;
    fn wcsrchr(s: *const W, c: W) -> *mut W;
    fn wcsstr(h: *const W, n: *const W) -> *mut W;
    fn wcscpy(d: *mut W, s: *const W) -> *mut W;
    fn wmemchr(s: *const W, c: W, n: usize) -> *mut W;
    fn wmemcmp(a: *const W, b: *const W, n: usize) -> c_int;
    fn wmemset(d: *mut W, c: W, n: usize) -> *mut W;
}

const REPEATS: usize = 11;
/// Default target duration of one sample.
const DEFAULT_SAMPLE_US: u64 = 400;

struct Row {
    group: &'static str,
    ratio: f64,
    mix: bool,
}

struct Bench {
    filter: Option<String>,
    wide: bool,
    small_only: bool,
    sample: Duration,
    rows: Vec<Row>,
}

impl Bench {
    fn pick<'a, T>(&self, default: &'a [T], wide: &'a [T]) -> &'a [T] {
        if self.wide { wide } else { default }
    }

    fn case(
        &mut self,
        group: &'static str,
        name: &str,
        mut fast: impl FnMut(),
        mut libc: impl FnMut(),
    ) {
        let label = format!("{group}/{name}");
        if self.filter.as_deref().is_some_and(|f| !label.contains(f)) {
            return;
        }
        // Calibrate the batch size on glibc so both sides run the same count.
        let mut iters = 1u64;
        loop {
            let t = Instant::now();
            for _ in 0..iters {
                libc();
            }
            if t.elapsed() >= self.sample / 2 || iters >= 1 << 26 {
                break;
            }
            iters *= 2;
        }
        let sample = |f: &mut dyn FnMut()| {
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            t.elapsed().as_nanos() as f64 / iters as f64
        };
        let (mut fs_ns, mut gl_ns) = ([0.0; REPEATS], [0.0; REPEATS]);
        for i in 0..REPEATS {
            if i % 2 == 0 {
                fs_ns[i] = sample(&mut fast);
                gl_ns[i] = sample(&mut libc);
            } else {
                gl_ns[i] = sample(&mut libc);
                fs_ns[i] = sample(&mut fast);
            }
        }
        let mut ratios: [f64; REPEATS] = core::array::from_fn(|i| fs_ns[i] / gl_ns[i]);
        ratios.sort_by(f64::total_cmp);
        fs_ns.sort_by(f64::total_cmp);
        gl_ns.sort_by(f64::total_cmp);
        let ratio = ratios[REPEATS / 2];
        let verdict = if ratio < 0.95 {
            "win"
        } else if ratio > 1.05 {
            "LOSS"
        } else {
            "tie"
        };
        println!(
            "{label:<52} {:>11.1} {:>11.1} {ratio:>7.2}x [{:.2}-{:.2}] {verdict}",
            gl_ns[REPEATS / 2],
            fs_ns[REPEATS / 2],
            ratios[REPEATS / 4],
            ratios[3 * REPEATS / 4],
        );
        self.rows.push(Row {
            group,
            ratio,
            mix: name.starts_with("mix"),
        });
    }
}

/// Random lowercase text (no NUL) followed by a NUL.
fn text(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            b'a' + (x % 23) as u8
        })
        .collect();
    v.push(0);
    v
}

fn wide(n: usize) -> Vec<W> {
    let mut v: Vec<W> = (0..n).map(|i| ('a' as W) + (i as W % 23)).collect();
    v.push(0);
    v
}

/// One 64-byte-aligned arena: `src(o)` and `dst(o)` are 2 KiB apart mod 4 KiB.
struct Arena {
    buf: Vec<u8>,
}
const ARENA_HALF: usize = 40 << 20;
impl Arena {
    fn new() -> Self {
        let buf = (0..2 * ARENA_HALF + 8192)
            .map(|i| (i % 251) as u8 | 1)
            .collect();
        Arena { buf }
    }
    fn base(&self) -> *mut u8 {
        let p = self.buf.as_ptr() as usize;
        ((p + 63) & !63) as *mut u8
    }
    fn src(&self, off: usize) -> *mut u8 {
        unsafe { self.base().add(off) }
    }
    fn dst(&self, off: usize) -> *mut u8 {
        unsafe { self.base().add(ARENA_HALF + 2048 + off) }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wide = args.iter().any(|a| a == "--wide")
        || std::env::var("FASTSTRINGS_BENCH_WIDE")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"));
    let small_only = args.iter().any(|a| a == "--small")
        || std::env::var("FASTSTRINGS_BENCH_SMALL")
            .ok()
            .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"));
    let filter = args.into_iter().find(|a| !a.starts_with('-'));
    let sample_us = std::env::var("FASTSTRINGS_BENCH_SAMPLE_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&us| us > 0)
        .unwrap_or(if wide { 250 } else { DEFAULT_SAMPLE_US });
    let mut b = Bench {
        filter,
        wide,
        small_only,
        sample: Duration::from_micros(sample_us),
        rows: Vec::new(),
    };
    let start = Instant::now();
    #[cfg(target_arch = "x86_64")]
    println!(
        "faststrings vs glibc — AVX2 {} ({}), {} suite, {} samples/case, median per call",
        if fs::has_avx2() { "on" } else { "off" },
        if cfg!(target_feature = "avx2") {
            "compile time"
        } else {
            "run-time dispatch"
        },
        if small_only {
            "size-mix"
        } else if wide {
            "wide"
        } else {
            "default"
        },
        REPEATS
    );
    #[cfg(target_arch = "aarch64")]
    println!(
        "faststrings vs glibc — AArch64 NEON (compile time), {} suite, {} samples/case, median per call",
        if small_only {
            "size-mix"
        } else if wide {
            "wide"
        } else {
            "default"
        },
        REPEATS
    );
    println!(
        "{:<52} {:>11} {:>11} {:>8} {:>11}",
        "case", "glibc ns", "fast ns", "ratio", "IQR"
    );

    if !b.small_only {
        let arena = Arena::new();
        mem_benches(&mut b, &arena);
        drop(arena);
        str_benches(&mut b);
        search_benches(&mut b);
        wide_benches(&mut b);
    }
    mix_benches(&mut b);

    // Summary.
    let rows = &b.rows;
    let geo = |rs: &mut dyn Iterator<Item = f64>| {
        let (s, n) = rs.fold((0.0, 0), |(s, n), r| (s + r.ln(), n + 1));
        (s / n.max(1) as f64).exp()
    };
    let (win, loss) = (
        rows.iter().filter(|r| r.ratio < 0.95).count(),
        rows.iter().filter(|r| r.ratio > 1.05).count(),
    );
    println!(
        "\n{} cases: {win} faster, {loss} slower, {} within 5%; geometric-mean ratio {:.3}",
        rows.len(),
        rows.len() - win - loss,
        geo(&mut rows.iter().map(|r| r.ratio))
    );
    let mut groups: Vec<&str> = Vec::new();
    for r in rows {
        if !groups.contains(&r.group) {
            groups.push(r.group);
        }
    }
    for g in groups {
        let mut it = rows.iter().filter(|r| r.group == g).map(|r| r.ratio);
        print!("{g}={:.2} ", geo(&mut it));
    }
    let mixes = rows.iter().filter(|r| r.mix);
    let (mix_n, mix_loss) = (
        mixes.clone().count(),
        mixes.clone().filter(|r| r.ratio > 1.05).count(),
    );
    if mix_n > 0 {
        print!(
            "\nsize mixes: {mix_n} cases, {mix_loss} slower; geometric-mean ratio {:.3}",
            geo(&mut mixes.map(|r| r.ratio))
        );
    }
    println!("\nwall time {:.1}s", start.elapsed().as_secs_f64());

    if let Some(max) = std::env::var("FASTSTRINGS_MAX_RATIO")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
    {
        let worst = rows.iter().map(|r| r.ratio).fold(0.0, f64::max);
        if worst > max {
            eprintln!("worst ratio {worst:.2} exceeds FASTSTRINGS_MAX_RATIO={max}");
            std::process::exit(1);
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn mem_benches(b: &mut Bench, a: &Arena) {
    let f_cpy = bb(fs::raw::memcpy as unsafe fn(*mut u8, *const u8, usize) -> *mut u8);
    let g_cpy =
        bb(memcpy as unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void);
    let sizes = [
        1usize,
        7,
        16,
        31,
        32,
        33,
        63,
        64,
        65,
        100,
        127,
        128,
        129,
        200,
        255,
        256,
        257,
        511,
        512,
        513,
        1000,
        1023,
        1024,
        1025,
        4096,
        16384,
        65536,
        1 << 20,
        32 << 20,
    ];
    let wide = b.wide;
    let mut run_cpy = |tag: &str, d: *mut u8, s: *mut u8, ns: &[usize]| {
        for &n in ns {
            b.case(
                "memcpy",
                &format!("{n} {tag}"),
                || unsafe {
                    bb(f_cpy(bb(d), bb(s), n));
                },
                || unsafe {
                    bb(g_cpy(bb(d).cast(), bb(s).cast(), n));
                },
            );
        }
    };
    run_cpy("src+3", a.dst(0), a.src(3), &sizes);
    run_cpy("aligned", a.dst(0), a.src(0), &[64, 256, 1024, 4096]);
    if wide {
        run_cpy(
            "unaligned",
            a.dst(1),
            a.src(5),
            &[
                2,
                4,
                15,
                17,
                48,
                96,
                192,
                384,
                768,
                1280,
                2048,
                8192,
                256 << 10,
                4 << 20,
            ],
        );
    }
    // dst - src == 16 (mod 4096): adjacent heap buffers often look like this.
    run_cpy("4K-alias", a.src(8192 + 16), a.src(0), &[4096, 8192]);

    let f_mov = bb(fs::raw::memmove as unsafe fn(*mut u8, *const u8, usize) -> *mut u8);
    let g_mov =
        bb(memmove as unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void);
    let mut run_mov = |tag: &str, shift: usize, ns: &[usize]| {
        for &n in ns {
            for (label, d, s) in [
                ("fwd", a.src(0), a.src(shift)),
                ("bwd", a.src(shift), a.src(0)),
            ] {
                b.case(
                    "memmove",
                    &format!("{n} {tag} {label}"),
                    || unsafe {
                        bb(f_mov(bb(d), bb(s), n));
                    },
                    || unsafe {
                        bb(g_mov(bb(d).cast(), bb(s).cast(), n));
                    },
                );
            }
        }
    };
    run_mov(
        "overlap",
        1,
        &[32, 64, 100, 128, 200, 256, 257, 500, 4096, 65536, 1 << 20],
    );
    if wide {
        run_mov(
            "overlap+17",
            17,
            &[1, 7, 16, 31, 63, 65, 127, 129, 255, 512, 1024, 16384],
        );
    }
    let (d, s) = (a.dst(0), a.src(0));
    b.case(
        "memmove",
        "4096 disjoint",
        || unsafe {
            bb(f_mov(bb(d), bb(s), 4096));
        },
        || unsafe {
            bb(g_mov(bb(d).cast(), bb(s).cast(), 4096));
        },
    );

    let f_set = bb(fs::raw::memset as unsafe fn(*mut u8, u8, usize) -> *mut u8);
    let g_set = bb(memset as unsafe extern "C" fn(*mut c_void, c_int, usize) -> *mut c_void);
    let mut run_set = |suffix: &str, d: *mut u8, ns: &[usize]| {
        for &n in ns {
            let name = if suffix.is_empty() {
                format!("{n}")
            } else {
                format!("{n} {suffix}")
            };
            b.case(
                "memset",
                &name,
                || unsafe {
                    bb(f_set(bb(d), 0x41, n));
                },
                || unsafe {
                    bb(g_set(bb(d).cast(), 0x41, n));
                },
            );
        }
    };
    run_set(
        "",
        a.dst(1),
        &[
            1,
            8,
            16,
            31,
            32,
            64,
            65,
            100,
            128,
            256,
            512,
            1000,
            4096,
            65536,
            1 << 20,
            4 << 20,
        ],
    );
    if wide {
        run_set(
            "dst+3",
            a.dst(3),
            &[
                0,
                3,
                15,
                33,
                48,
                96,
                192,
                257,
                384,
                513,
                768,
                2048,
                16384,
                256 << 10,
            ],
        );
    }

    let f_cmp = bb(fs::mem::memcmp as fn(&[u8], &[u8]) -> i32);
    let g_cmp = bb(memcmp as unsafe extern "C" fn(*const c_void, *const c_void, usize) -> c_int);
    for &n in b.pick(
        &[1, 8, 16, 32, 64, 128, 256, 1024, 4096, 65536],
        &[
            1, 3, 7, 8, 15, 16, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 255, 256,
            257, 384, 512, 768, 1024, 2048, 4096, 16384, 65536,
        ],
    ) {
        let x = text(n, 1);
        let y = x.clone();
        b.case(
            "memcmp",
            &format!("{n} equal"),
            || {
                bb(f_cmp(bb(&x[..n]), bb(&y[..n])));
            },
            || unsafe {
                bb(g_cmp(bb(x.as_ptr()).cast(), bb(y.as_ptr()).cast(), n));
            },
        );
    }
    let x = text(4096, 1);
    let mut y = x.clone();
    y[16] ^= 1;
    b.case(
        "memcmp",
        "4096 differ@16",
        || {
            bb(f_cmp(bb(&x[..4096]), bb(&y[..4096])));
        },
        || unsafe {
            bb(g_cmp(bb(x.as_ptr()).cast(), bb(y.as_ptr()).cast(), 4096));
        },
    );

    let f_chr = bb(fs::mem::memchr as fn(&[u8], u8) -> Option<usize>);
    let g_chr = bb(memchr as unsafe extern "C" fn(*const c_void, c_int, usize) -> *mut c_void);
    for &n in b.pick(
        &[1, 8, 16, 32, 64, 128, 256, 1024, 4096, 65536],
        &[
            1, 3, 7, 8, 15, 16, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 255, 256,
            257, 512, 1024, 4096, 16384, 65536,
        ],
    ) {
        let x = text(n, 2);
        b.case(
            "memchr",
            &format!("{n} miss"),
            || {
                bb(f_chr(bb(&x[..n]), b'#'));
            },
            || unsafe {
                bb(g_chr(bb(x.as_ptr()).cast(), b'#' as c_int, n));
            },
        );
    }
    let mut x = text(4096, 2);
    x[5] = b'#';
    b.case(
        "memchr",
        "4096 hit@5",
        || {
            bb(f_chr(bb(&x[..4096]), b'#'));
        },
        || unsafe {
            bb(g_chr(bb(x.as_ptr()).cast(), b'#' as c_int, 4096));
        },
    );
    let f_rchr = bb(fs::mem::memrchr as fn(&[u8], u8) -> Option<usize>);
    let g_rchr = bb(memrchr as unsafe extern "C" fn(*const c_void, c_int, usize) -> *mut c_void);
    for &n in b.pick(
        &[64, 4096],
        &[1, 8, 16, 31, 32, 64, 128, 256, 512, 1024, 4096, 65536],
    ) {
        let x = text(n, 3);
        b.case(
            "memrchr",
            &format!("{n} miss"),
            || {
                bb(f_rchr(bb(&x[..n]), b'#'));
            },
            || unsafe {
                bb(g_rchr(bb(x.as_ptr()).cast(), b'#' as c_int, n));
            },
        );
    }

    let f_mem = bb(fs::mem::memmem as fn(&[u8], &[u8]) -> Option<usize>);
    let g_mem =
        bb(memmem
            as unsafe extern "C" fn(*const c_void, usize, *const c_void, usize) -> *mut c_void);
    let hay = text(65536, 4);
    for &m in &[2usize, 12, 64] {
        let nd = hay[65536 - m..65536].to_vec();
        b.case(
            "memmem",
            &format!("64K text, {m}B needle at end"),
            || {
                bb(f_mem(bb(&hay[..65536]), bb(&nd)));
            },
            || unsafe {
                bb(g_mem(bb(hay.as_ptr()).cast(), 65536, nd.as_ptr().cast(), m));
            },
        );
    }
    let short = text(64, 4);
    let nd = short[40..44].to_vec();
    b.case(
        "memmem",
        "64B text, 4B needle",
        || {
            bb(f_mem(bb(&short[..64]), bb(&nd)));
        },
        || unsafe {
            bb(g_mem(bb(short.as_ptr()).cast(), 64, nd.as_ptr().cast(), 4));
        },
    );
    let flat = vec![b'a'; 1 << 20];
    let mut adv = vec![b'a'; 1024];
    adv[512] = b'b';
    b.case(
        "memmem",
        "adversarial 1M 'a', needle a..b..a 1K",
        || {
            bb(f_mem(bb(&flat), bb(&adv)));
        },
        || unsafe {
            bb(g_mem(
                bb(flat.as_ptr()).cast(),
                flat.len(),
                adv.as_ptr().cast(),
                adv.len(),
            ));
        },
    );
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn str_benches(b: &mut Bench) {
    let f_len = bb(fs::str::strlen as fn(&[u8]) -> usize);
    let g_len = bb(strlen as unsafe extern "C" fn(*const c_char) -> usize);
    for &n in b.pick(
        &[
            0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 100, 128, 256, 1024, 4096, 65536,
        ],
        &[
            0, 1, 3, 7, 8, 15, 16, 24, 31, 32, 33, 48, 63, 64, 65, 96, 100, 127, 128, 129, 192,
            255, 256, 257, 384, 512, 768, 1024, 2048, 4096, 16384, 65536,
        ],
    ) {
        let s = text(n, 5);
        b.case(
            "strlen",
            &format!("{n}"),
            || {
                bb(f_len(bb(&s)));
            },
            || unsafe {
                bb(g_len(bb(s.as_ptr()).cast()));
            },
        );
    }
    let f_nlen = bb(fs::str::strnlen as fn(&[u8], usize) -> usize);
    let g_nlen = bb(strnlen as unsafe extern "C" fn(*const c_char, usize) -> usize);
    let s = text(4096, 5);
    for &cap in b.pick(&[100], &[8, 32, 100, 256, 1024, 4096]) {
        b.case(
            "strnlen",
            &format!("4096, max {cap}"),
            || {
                bb(f_nlen(bb(&s), cap));
            },
            || unsafe {
                bb(g_nlen(bb(s.as_ptr()).cast(), cap));
            },
        );
    }

    let f_cmp = bb(fs::str::strcmp as fn(&[u8], &[u8]) -> i32);
    let g_cmp = bb(strcmp as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    for &n in b.pick(
        &[1, 8, 16, 31, 32, 64, 128, 1024, 4096],
        &[
            1, 3, 7, 8, 15, 16, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 256, 512, 1024,
            4096, 16384,
        ],
    ) {
        let x = text(n, 6);
        let y = x.clone();
        b.case(
            "strcmp",
            &format!("{n} equal"),
            || {
                bb(f_cmp(bb(&x), bb(&y)));
            },
            || unsafe {
                bb(g_cmp(bb(x.as_ptr()).cast(), bb(y.as_ptr()).cast()));
            },
        );
    }
    let x = text(1024, 6);
    let mut y = x.clone();
    y[0] ^= 1;
    b.case(
        "strcmp",
        "1024 differ@0",
        || {
            bb(f_cmp(bb(&x), bb(&y)));
        },
        || unsafe {
            bb(g_cmp(bb(x.as_ptr()).cast(), bb(y.as_ptr()).cast()));
        },
    );
    let f_ncmp = bb(fs::str::strncmp as fn(&[u8], &[u8], usize) -> i32);
    let g_ncmp = bb(strncmp as unsafe extern "C" fn(*const c_char, *const c_char, usize) -> c_int);
    let y = x.clone();
    for &n in b.pick(&[16, 512], &[8, 16, 64, 128, 256, 512, 1024]) {
        b.case(
            "strncmp",
            &format!("1024 equal, n={n}"),
            || {
                bb(f_ncmp(bb(&x), bb(&y), n));
            },
            || unsafe {
                bb(g_ncmp(bb(x.as_ptr()).cast(), bb(y.as_ptr()).cast(), n));
            },
        );
    }
    let f_case = bb(fs::str::strcasecmp as fn(&[u8], &[u8]) -> i32);
    let g_case = bb(strcasecmp as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    for &n in b.pick(
        &[16, 128, 1024],
        &[1, 8, 16, 32, 64, 128, 256, 512, 1024, 4096],
    ) {
        let x = text(n, 7);
        let y: Vec<u8> = x.iter().map(|c| c.to_ascii_uppercase()).collect();
        b.case(
            "strcasecmp",
            &format!("{n} equal"),
            || {
                bb(f_case(bb(&x), bb(&y)));
            },
            || unsafe {
                bb(g_case(bb(x.as_ptr()).cast(), bb(y.as_ptr()).cast()));
            },
        );
    }
    let f_ver = bb(fs::str::strverscmp as fn(&[u8], &[u8]) -> i32);
    let g_ver = bb(strverscmp as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    let (v1, v2) = (
        b"libfaststrings-1.22.10.so\0",
        b"libfaststrings-1.22.9.so\0",
    );
    b.case(
        "strverscmp",
        "versions",
        || {
            bb(f_ver(bb(v1), bb(v2)));
        },
        || unsafe {
            bb(g_ver(bb(v1.as_ptr()).cast(), bb(v2.as_ptr()).cast()));
        },
    );

    let f_cpy = bb(fs::str::strcpy as fn(&mut [u8], &[u8]) -> usize);
    let g_cpy = bb(strcpy as unsafe extern "C" fn(*mut c_char, *const c_char) -> *mut c_char);
    for &n in b.pick(
        &[8, 16, 31, 32, 64, 256, 1024, 4096],
        &[
            1, 4, 8, 15, 16, 24, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 256, 512, 1024,
            4096, 16384,
        ],
    ) {
        let s = text(n, 8);
        let mut d = vec![0u8; n + 64];
        let dp = d.as_mut_ptr();
        b.case(
            "strcpy",
            &format!("{n}"),
            || {
                bb(f_cpy(
                    bb(unsafe { std::slice::from_raw_parts_mut(dp, n + 64) }),
                    bb(&s),
                ));
            },
            || unsafe {
                bb(g_cpy(bb(dp).cast(), bb(s.as_ptr()).cast()));
            },
        );
    }
    let f_ncpy = bb(fs::str::strncpy as fn(&mut [u8], &[u8], usize) -> usize);
    let g_ncpy =
        bb(strncpy as unsafe extern "C" fn(*mut c_char, *const c_char, usize) -> *mut c_char);
    let s = text(4096, 8);
    let mut d = vec![0u8; 8192];
    let dp = d.as_mut_ptr();
    b.case(
        "strncpy",
        "4096 into n=8192 (pads 4K)",
        || {
            bb(f_ncpy(
                bb(unsafe { std::slice::from_raw_parts_mut(dp, 8192) }),
                bb(&s),
                8192,
            ));
        },
        || unsafe {
            bb(g_ncpy(bb(dp).cast(), bb(s.as_ptr()).cast(), 8192));
        },
    );
    let f_cat = bb(fs::str::strcat as fn(&mut [u8], &[u8]) -> usize);
    let g_cat = bb(strcat as unsafe extern "C" fn(*mut c_char, *const c_char) -> *mut c_char);
    for &(dlen, slen) in b.pick(
        &[(100, 100)],
        &[
            (8, 8),
            (16, 16),
            (32, 32),
            (64, 64),
            (100, 100),
            (256, 256),
            (1024, 64),
            (1024, 1024),
        ],
    ) {
        let s = text(slen, 9);
        let cap = dlen + slen + 64;
        let mut d = vec![b'a'; cap];
        let dp = d.as_mut_ptr();
        b.case(
            "strcat",
            &format!("{dlen} + {slen}"),
            || unsafe {
                *dp.add(dlen) = 0;
                bb(f_cat(bb(std::slice::from_raw_parts_mut(dp, cap)), bb(&s)));
            },
            || unsafe {
                *dp.add(dlen) = 0;
                bb(g_cat(bb(dp).cast(), bb(s.as_ptr()).cast()));
            },
        );
    }
    let f_lcpy = bb(fs::str::strlcpy as fn(&mut [u8], &[u8]) -> usize);
    let g_lcpy = bb(strlcpy as unsafe extern "C" fn(*mut c_char, *const c_char, usize) -> usize);
    for &(slen, cap) in b.pick(
        &[(256, 512)],
        &[(16, 64), (64, 128), (256, 512), (1024, 64), (4096, 8192)],
    ) {
        let s = text(slen, 9);
        let mut d = vec![0u8; cap];
        let dp = d.as_mut_ptr();
        b.case(
            "strlcpy",
            &format!("{slen} into {cap}"),
            || {
                bb(f_lcpy(
                    bb(unsafe { std::slice::from_raw_parts_mut(dp, cap) }),
                    bb(&s),
                ));
            },
            || unsafe {
                bb(g_lcpy(bb(dp).cast(), bb(s.as_ptr()).cast(), cap));
            },
        );
    }

    // strtok_r over a whole 16 KiB string with a token every 8 bytes.
    let f_tok =
        bb(fs::strtok_r::strtok_r as for<'a> fn(&'a [u8], &[u8], &mut usize) -> Option<&'a [u8]>);
    let g_tok = bb(strtok_r
        as unsafe extern "C" fn(*mut c_char, *const c_char, *mut *mut c_char) -> *mut c_char);
    let mut base = text(16384, 10);
    for i in (7..16384).step_by(8) {
        base[i] = b',';
    }
    let mut work = base.clone();
    let wp = work.as_mut_ptr();
    b.case(
        "strtok_r",
        "16K, 2048 tokens",
        || {
            let mut st = 0usize;
            while let Some(t) = f_tok(bb(&base), b",\0", &mut st) {
                bb(t);
            }
        },
        || unsafe {
            std::ptr::copy_nonoverlapping(base.as_ptr(), wp, base.len());
            let mut save = std::ptr::null_mut();
            let mut p = g_tok(wp.cast(), c",".as_ptr(), &mut save);
            while !p.is_null() {
                bb(p);
                p = g_tok(std::ptr::null_mut(), c",".as_ptr(), &mut save);
            }
        },
    );
    drop(work);
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn search_benches(b: &mut Bench) {
    let f_chr = bb(fs::search::strchr as fn(&[u8], u8) -> Option<usize>);
    let g_chr = bb(strchr as unsafe extern "C" fn(*const c_char, c_int) -> *mut c_char);
    for &(n, pos) in b.pick(
        &[(16, 15), (64, 63), (1024, 1023), (1 << 20, 0), (1 << 20, 3)],
        &[
            (1, 0),
            (8, 7),
            (16, 15),
            (31, 30),
            (32, 31),
            (64, 63),
            (128, 127),
            (256, 255),
            (1024, 1023),
            (4096, 4095),
            (65536, 65535),
            (1 << 20, 0),
            (1 << 20, 3),
        ],
    ) {
        let mut s = text(n, 11);
        s[pos] = b'#';
        b.case(
            "strchr",
            &format!("{n} hit@{pos}"),
            || {
                bb(f_chr(bb(&s), b'#'));
            },
            || unsafe {
                bb(g_chr(bb(s.as_ptr()).cast(), b'#' as c_int));
            },
        );
    }
    let s = text(4096, 11);
    b.case(
        "strchr",
        "4096 miss",
        || {
            bb(f_chr(bb(&s), b'#'));
        },
        || unsafe {
            bb(g_chr(bb(s.as_ptr()).cast(), b'#' as c_int));
        },
    );
    let f_rchr = bb(fs::search::strrchr as fn(&[u8], u8) -> Option<usize>);
    let g_rchr = bb(strrchr as unsafe extern "C" fn(*const c_char, c_int) -> *mut c_char);
    for &n in b.pick(
        &[16, 64, 1024],
        &[1, 8, 16, 31, 32, 64, 128, 256, 1024, 4096, 65536],
    ) {
        let s = text(n, 12);
        b.case(
            "strrchr",
            &format!("{n} frequent char"),
            || {
                bb(f_rchr(bb(&s), b'c'));
            },
            || unsafe {
                bb(g_rchr(bb(s.as_ptr()).cast(), b'c' as c_int));
            },
        );
    }
    let mut path = b"/usr/local/share/applications/org.example.App.desktop".to_vec();
    path.push(0);
    b.case(
        "strrchr",
        "path basename '/'",
        || {
            bb(f_rchr(bb(&path), b'/'));
        },
        || unsafe {
            bb(g_rchr(bb(path.as_ptr()).cast(), b'/' as c_int));
        },
    );

    let f_str = bb(fs::search::strstr as fn(&[u8], &[u8]) -> Option<usize>);
    let g_str = bb(strstr as unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_char);
    let hay = text(65536, 13);
    for &m in &[1usize, 2, 10, 64] {
        let mut nd = hay[65536 - m..65536].to_vec();
        nd.push(0);
        b.case(
            "strstr",
            &format!("64K text, {m}B needle at end"),
            || {
                bb(f_str(bb(&hay), bb(&nd)));
            },
            || unsafe {
                bb(g_str(bb(hay.as_ptr()).cast(), nd.as_ptr().cast()));
            },
        );
    }
    let short = text(100, 13);
    let mut nd = short[60..66].to_vec();
    nd.push(0);
    b.case(
        "strstr",
        "100B text, 6B needle",
        || {
            bb(f_str(bb(&short), bb(&nd)));
        },
        || unsafe {
            bb(g_str(bb(short.as_ptr()).cast(), nd.as_ptr().cast()));
        },
    );
    let mut flat = vec![b'a'; 1 << 20];
    flat.push(0);
    let mut adv = vec![b'a'; 1024];
    adv[512] = b'b';
    adv.push(0);
    b.case(
        "strstr",
        "adversarial 1M 'a', needle a..b..a 1K",
        || {
            bb(f_str(bb(&flat), bb(&adv)));
        },
        || unsafe {
            bb(g_str(bb(flat.as_ptr()).cast(), adv.as_ptr().cast()));
        },
    );
    let f_case = bb(fs::search::strcasestr as fn(&[u8], &[u8]) -> Option<usize>);
    let g_case =
        bb(strcasestr as unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_char);
    let hay = text(4096, 14);
    let mut nd: Vec<u8> = hay[4086..4096]
        .iter()
        .map(|c| c.to_ascii_uppercase())
        .collect();
    nd.push(0);
    b.case(
        "strcasestr",
        "4K text, 10B needle at end",
        || {
            bb(f_case(bb(&hay), bb(&nd)));
        },
        || unsafe {
            bb(g_case(bb(hay.as_ptr()).cast(), nd.as_ptr().cast()));
        },
    );

    let f_spn = bb(fs::search::strspn as fn(&[u8], &[u8]) -> usize);
    let g_spn = bb(strspn as unsafe extern "C" fn(*const c_char, *const c_char) -> usize);
    let f_cspn = bb(fs::search::strcspn as fn(&[u8], &[u8]) -> usize);
    let g_cspn = bb(strcspn as unsafe extern "C" fn(*const c_char, *const c_char) -> usize);
    let f_brk = bb(fs::search::strpbrk as fn(&[u8], &[u8]) -> Option<usize>);
    let g_brk = bb(strpbrk as unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_char);
    let s = text(1024, 15);
    for (label, set) in [
        ("3-byte set", &b"abc\0"[..]),
        ("23-byte set", &b"abcdefghijklmnopqrstuvw\0"[..]),
    ] {
        let all: Vec<u8> = s
            .iter()
            .map(|&c| {
                if c == 0 {
                    0
                } else {
                    set[c as usize % (set.len() - 1)]
                }
            })
            .collect();
        b.case(
            "strspn",
            &format!("1024 all accepted, {label}"),
            || {
                bb(f_spn(bb(&all), bb(set)));
            },
            || unsafe {
                bb(g_spn(bb(all.as_ptr()).cast(), set.as_ptr().cast()));
            },
        );
    }
    for (label, set) in [
        ("2-byte set", &b"#!\0"[..]),
        ("8-byte set", &b"#!$%&*+?\0"[..]),
    ] {
        b.case(
            "strcspn",
            &format!("1024 none rejected, {label}"),
            || {
                bb(f_cspn(bb(&s), bb(set)));
            },
            || unsafe {
                bb(g_cspn(bb(s.as_ptr()).cast(), set.as_ptr().cast()));
            },
        );
        b.case(
            "strpbrk",
            &format!("1024 miss, {label}"),
            || {
                bb(f_brk(bb(&s), bb(set)));
            },
            || unsafe {
                bb(g_brk(bb(s.as_ptr()).cast(), set.as_ptr().cast()));
            },
        );
    }
    let short = b"key=value;\0";
    b.case(
        "strcspn",
        "short token, 2-byte set",
        || {
            bb(f_cspn(bb(short), b"=;\0"));
        },
        || unsafe {
            bb(g_cspn(bb(short.as_ptr()).cast(), c"=;".as_ptr()));
        },
    );
    let mut big = vec![b'b'; 1 << 20];
    big[1] = b'x';
    big.push(0);
    b.case(
        "strspn",
        "1M, span ends @1",
        || {
            bb(f_spn(bb(&big), b"ab\0"));
        },
        || unsafe {
            bb(g_spn(bb(big.as_ptr()).cast(), c"ab".as_ptr()));
        },
    );
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn wide_benches(b: &mut Bench) {
    let f_len = bb(fs::wide::wcslen as fn(&[W]) -> usize);
    let g_len = bb(wcslen as unsafe extern "C" fn(*const W) -> usize);
    for &n in b.pick(
        &[8, 64, 1024],
        &[1, 4, 8, 16, 32, 64, 128, 256, 1024, 4096, 16384],
    ) {
        let s = wide(n);
        b.case(
            "wcslen",
            &format!("{n}"),
            || {
                bb(f_len(bb(&s)));
            },
            || unsafe {
                bb(g_len(bb(s.as_ptr())));
            },
        );
    }
    let f_cmp = bb(fs::wide::wcscmp as fn(&[W], &[W]) -> i32);
    let g_cmp = bb(wcscmp as unsafe extern "C" fn(*const W, *const W) -> c_int);
    for &n in b.pick(&[16, 1024], &[1, 4, 8, 16, 32, 64, 128, 256, 1024, 4096]) {
        let (x, y) = (wide(n), wide(n));
        b.case(
            "wcscmp",
            &format!("{n} equal"),
            || {
                bb(f_cmp(bb(&x), bb(&y)));
            },
            || unsafe {
                bb(g_cmp(bb(x.as_ptr()), bb(y.as_ptr())));
            },
        );
    }
    let f_ncmp = bb(fs::wide::wcsncmp as fn(&[W], &[W], usize) -> i32);
    let g_ncmp = bb(wcsncmp as unsafe extern "C" fn(*const W, *const W, usize) -> c_int);
    let (x, y) = (wide(1024), wide(1024));
    b.case(
        "wcsncmp",
        "1024 equal, n=512",
        || {
            bb(f_ncmp(bb(&x), bb(&y), 512));
        },
        || unsafe {
            bb(g_ncmp(bb(x.as_ptr()), bb(y.as_ptr()), 512));
        },
    );
    let f_chr = bb(fs::wide::wcschr as fn(&[W], W) -> Option<usize>);
    let g_chr = bb(wcschr as unsafe extern "C" fn(*const W, W) -> *mut W);
    let wchr_sizes = b.pick(&[1024], &[8, 32, 64, 256, 1024, 4096]);
    for &n in wchr_sizes {
        let s = wide(n);
        b.case(
            "wcschr",
            &format!("{n} miss"),
            || {
                bb(f_chr(bb(&s), 0x3b1));
            },
            || unsafe {
                bb(g_chr(bb(s.as_ptr()), 0x3b1));
            },
        );
    }
    let f_rchr = bb(fs::wide::wcsrchr as fn(&[W], W) -> Option<usize>);
    let g_rchr = bb(wcsrchr as unsafe extern "C" fn(*const W, W) -> *mut W);
    for &n in wchr_sizes {
        let s = wide(n);
        b.case(
            "wcsrchr",
            &format!("{n} frequent char"),
            || {
                bb(f_rchr(bb(&s), 'c' as W));
            },
            || unsafe {
                bb(g_rchr(bb(s.as_ptr()), 'c' as W));
            },
        );
    }
    let f_mchr = bb(fs::wmem::wmemchr as fn(&[W], W) -> Option<usize>);
    let g_mchr = bb(wmemchr as unsafe extern "C" fn(*const W, W, usize) -> *mut W);
    for &n in wchr_sizes {
        let s = wide(n);
        b.case(
            "wmemchr",
            &format!("{n} miss"),
            || {
                bb(f_mchr(bb(&s[..n]), 0x3b1));
            },
            || unsafe {
                bb(g_mchr(bb(s.as_ptr()), 0x3b1, n));
            },
        );
    }
    let f_mcmp = bb(fs::wmem::wmemcmp as fn(&[W], &[W]) -> i32);
    let g_mcmp = bb(wmemcmp as unsafe extern "C" fn(*const W, *const W, usize) -> c_int);
    for &n in wchr_sizes {
        let (a, c) = (wide(n), wide(n));
        b.case(
            "wmemcmp",
            &format!("{n} equal"),
            || {
                bb(f_mcmp(bb(&a[..n]), bb(&c[..n])));
            },
            || unsafe {
                bb(g_mcmp(bb(a.as_ptr()), bb(c.as_ptr()), n));
            },
        );
    }
    let f_mset = bb(fs::wmem::wmemset as fn(&mut [W], W) -> usize);
    let g_mset = bb(wmemset as unsafe extern "C" fn(*mut W, W, usize) -> *mut W);
    for &n in wchr_sizes {
        let mut d = vec![0 as W; n + 64];
        let dp = d.as_mut_ptr();
        b.case(
            "wmemset",
            &format!("{n}"),
            || {
                bb(f_mset(
                    bb(unsafe { std::slice::from_raw_parts_mut(dp, n) }),
                    0x3b1,
                ));
            },
            || unsafe {
                bb(g_mset(bb(dp), 0x3b1, n));
            },
        );
    }
    let f_cpy = bb(fs::wide::wcscpy as fn(&mut [W], &[W]) -> usize);
    let g_cpy = bb(wcscpy as unsafe extern "C" fn(*mut W, *const W) -> *mut W);
    for &n in wchr_sizes {
        let s = wide(n);
        let mut d = vec![0 as W; n + 64];
        let dp = d.as_mut_ptr();
        b.case(
            "wcscpy",
            &format!("{n}"),
            || {
                bb(f_cpy(
                    bb(unsafe { std::slice::from_raw_parts_mut(dp, n + 64) }),
                    bb(&s),
                ));
            },
            || unsafe {
                bb(g_cpy(bb(dp), bb(s.as_ptr())));
            },
        );
    }
    let f_str = bb(fs::wide::wcsstr as fn(&[W], &[W]) -> Option<usize>);
    let g_str = bb(wcsstr as unsafe extern "C" fn(*const W, *const W) -> *mut W);
    let hay = wide(4096);
    let nd: Vec<W> = hay[4086..].to_vec();
    b.case(
        "wcsstr",
        "4096 text, 10-char needle at end",
        || {
            bb(f_str(bb(&hay), bb(&nd)));
        },
        || unsafe {
            bb(g_str(bb(hay.as_ptr()), nd.as_ptr()));
        },
    );
    let mut flat = vec!['a' as W; 16384];
    flat.push(0);
    let mut adv = vec!['a' as W; 256];
    adv[128] = 'b' as W;
    adv.push(0);
    b.case(
        "wcsstr",
        "adversarial 16K 'a', needle a..b..a 256",
        || {
            bb(f_str(bb(&flat), bb(&adv)));
        },
        || unsafe {
            bb(g_str(bb(flat.as_ptr()), adv.as_ptr()));
        },
    );
}

// ---------------------------------------------------------------------------
// Size mixes
// ---------------------------------------------------------------------------

/// Entries per mix table (a power of two). Large enough that the branch
/// predictor cannot simply replay the size sequence.
const MIX: usize = 4096;
/// Distinct inputs a string mix draws from (keeps the data in L1/L2).
const POOL: usize = 256;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 16) % n.max(1) as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    /// Log-normal size with the given median and 90th percentile.
    fn lognormal(&mut self, median: f64, p90: f64, cap: usize) -> usize {
        let sigma = (p90 / median).ln() / 1.2816;
        let z = (-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos();
        ((median * (sigma * z).exp()).round() as usize).min(cap)
    }
    fn letter(&mut self) -> u8 {
        b'a' + self.below(23) as u8
    }
    /// `memcpy`/`memmove`: struct- and string-header-sized spikes over a
    /// long tail.
    fn copy_size(&mut self) -> usize {
        if self.chance(0.35) {
            [4, 8, 16, 24, 32][self.below(5)]
        } else {
            self.lognormal(12.0, 110.0, 4096)
        }
    }
    /// `memset`: small initializations, plus a long tail.
    fn set_size(&mut self) -> usize {
        if self.chance(0.25) {
            [8, 16, 32, 64][self.below(4)]
        } else {
            self.lognormal(24.0, 256.0, 4096)
        }
    }
    /// String length: identifiers, keys, headers, paths.
    fn str_len(&mut self) -> usize {
        self.lognormal(16.0, 100.0, 2048)
    }
}

/// `"med M p90 P"` (median and 90th percentile) of a list of sizes.
fn spread(sizes: impl Iterator<Item = usize>) -> String {
    let mut v: Vec<usize> = sizes.collect();
    v.sort_unstable();
    format!("med {} p90 {}", v[v.len() / 2], v[v.len() * 9 / 10])
}

/// One mix case: each call gets the next table index.
fn mix_case(
    b: &mut Bench,
    group: &'static str,
    what: &str,
    mut fast: impl FnMut(usize),
    mut libc: impl FnMut(usize),
) {
    let (mut i, mut j) = (0usize, 0usize);
    b.case(
        group,
        &format!("mix {what}"),
        || {
            fast(i);
            i = (i + 1) & (MIX - 1);
        },
        || {
            libc(j);
            j = (j + 1) & (MIX - 1);
        },
    );
}

/// `POOL` byte strings packed into one arena (so their alignments vary), and
/// the order in which a mix visits them.
struct Pool {
    arena: Vec<u8>,
    /// `(start, len)`; `len` excludes the terminating NUL every entry has.
    at: Vec<(usize, usize)>,
    order: Vec<u16>,
}
impl Pool {
    /// `fill(rng, out)` appends one string (without NUL) to `out`.
    fn new(seed: u64, mut fill: impl FnMut(&mut Rng, &mut Vec<u8>)) -> Self {
        let mut rng = Rng(seed);
        let (mut arena, mut at) = (Vec::new(), Vec::new());
        for _ in 0..POOL {
            let start = arena.len();
            fill(&mut rng, &mut arena);
            at.push((start, arena.len() - start));
            arena.push(0);
        }
        let order = (0..MIX).map(|_| rng.below(POOL) as u16).collect();
        Pool { arena, at, order }
    }
    /// `(pointer, len)` of the string visited at table index `i`.
    fn get(&self, i: usize) -> (*const u8, usize) {
        let (start, len) = self.at[self.order[i] as usize];
        (unsafe { self.arena.as_ptr().add(start) }, len)
    }
    fn spread(&self) -> String {
        spread(self.order.iter().map(|&k| self.at[k as usize].1))
    }
}

fn text_into(rng: &mut Rng, out: &mut Vec<u8>, n: usize) {
    for _ in 0..n {
        let c = rng.letter();
        out.push(c);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn mix_benches(b: &mut Bench) {
    let sl = |p: *const u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };

    // --- memcpy / memmove / memset: raw kernels on fixed 8 KiB buffers ----
    let src = text(8192, 21);
    let mut dst = vec![0u8; 8192];
    let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // (size, source offset, destination offset)
    let copies: Vec<(u32, u8, u8)> = (0..MIX)
        .map(|_| {
            (
                rng.copy_size() as u32,
                rng.below(64) as u8,
                rng.below(64) as u8,
            )
        })
        .collect();
    let f_cpy = bb(fs::raw::memcpy as unsafe fn(*mut u8, *const u8, usize) -> *mut u8);
    let g_cpy =
        bb(memcpy as unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void);
    mix_case(
        b,
        "memcpy",
        &spread(copies.iter().map(|c| c.0 as usize)),
        |i| unsafe {
            let (n, so, d_o) = copies[i];
            bb(f_cpy(dp.add(d_o as usize), sp.add(so as usize), n as usize));
        },
        |i| unsafe {
            let (n, so, d_o) = copies[i];
            bb(g_cpy(
                dp.add(d_o as usize).cast(),
                sp.add(so as usize).cast(),
                n as usize,
            ));
        },
    );
    // memmove inside one buffer: the source starts 1..=32 bytes before or
    // after the destination, so most calls overlap.
    let moves: Vec<(u32, u8, i8)> = (0..MIX)
        .map(|_| {
            let shift = 1 + rng.below(32) as i8;
            (
                rng.copy_size() as u32,
                rng.below(64) as u8,
                if rng.chance(0.5) { shift } else { -shift },
            )
        })
        .collect();
    let f_mov = bb(fs::raw::memmove as unsafe fn(*mut u8, *const u8, usize) -> *mut u8);
    let g_mov =
        bb(memmove as unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void);
    mix_case(
        b,
        "memmove",
        &format!(
            "{}, overlapping",
            spread(moves.iter().map(|c| c.0 as usize))
        ),
        |i| unsafe {
            let (n, o, shift) = moves[i];
            let d = dp.add(64 + o as usize);
            bb(f_mov(d, d.offset(shift as isize), n as usize));
        },
        |i| unsafe {
            let (n, o, shift) = moves[i];
            let d = dp.add(64 + o as usize);
            bb(g_mov(d.cast(), d.offset(shift as isize).cast(), n as usize));
        },
    );
    let sets: Vec<(u32, u8)> = (0..MIX)
        .map(|_| (rng.set_size() as u32, rng.below(64) as u8))
        .collect();
    let f_set = bb(fs::raw::memset as unsafe fn(*mut u8, u8, usize) -> *mut u8);
    let g_set = bb(memset as unsafe extern "C" fn(*mut c_void, c_int, usize) -> *mut c_void);
    mix_case(
        b,
        "memset",
        &spread(sets.iter().map(|c| c.0 as usize)),
        |i| unsafe {
            let (n, o) = sets[i];
            bb(f_set(dp.add(o as usize), 0, n as usize));
        },
        |i| unsafe {
            let (n, o) = sets[i];
            bb(g_set(dp.add(o as usize).cast(), 0, n as usize));
        },
    );

    // --- comparisons: half differ within the first 8 bytes, half are equal -
    // Two pools with identical layout; `b` differs from `a` where noted.
    let mut diff_at: Vec<Option<usize>> = Vec::new();
    let pa = Pool::new(31, |rng, out| {
        let equal = rng.chance(0.5);
        let n = if equal {
            rng.lognormal(24.0, 56.0, 256).max(1)
        } else {
            rng.lognormal(24.0, 128.0, 1024).max(1)
        };
        diff_at.push((!equal).then(|| rng.below(n.min(8))));
        text_into(rng, out, n);
    });
    let variant = |upper: bool| {
        let mut arena = pa.arena.clone();
        for (k, &(start, len)) in pa.at.iter().enumerate() {
            if upper {
                arena[start..start + len].make_ascii_uppercase();
            }
            if let Some(p) = diff_at[k] {
                arena[start + p] = b'#';
            }
        }
        arena
    };
    let (pb, pb_upper) = (variant(false), variant(true));
    let other =
        |arena: &Vec<u8>, i: usize| unsafe { arena.as_ptr().add(pa.at[pa.order[i] as usize].0) };
    let what = format!("{}, half differ <8", pa.spread());
    let f_mcmp = bb(fs::mem::memcmp as fn(&[u8], &[u8]) -> i32);
    let g_mcmp = bb(memcmp as unsafe extern "C" fn(*const c_void, *const c_void, usize) -> c_int);
    mix_case(
        b,
        "memcmp",
        &what,
        |i| {
            let (x, n) = pa.get(i);
            bb(f_mcmp(bb(sl(x, n)), bb(sl(other(&pb, i), n))));
        },
        |i| unsafe {
            let (x, n) = pa.get(i);
            bb(g_mcmp(bb(x).cast(), bb(other(&pb, i)).cast(), n));
        },
    );
    let f_scmp = bb(fs::str::strcmp as fn(&[u8], &[u8]) -> i32);
    let g_scmp = bb(strcmp as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    mix_case(
        b,
        "strcmp",
        &what,
        |i| {
            let (x, n) = pa.get(i);
            bb(f_scmp(bb(sl(x, n + 1)), bb(sl(other(&pb, i), n + 1))));
        },
        |i| unsafe {
            let (x, _) = pa.get(i);
            bb(g_scmp(bb(x).cast(), bb(other(&pb, i)).cast()));
        },
    );
    let f_sncmp = bb(fs::str::strncmp as fn(&[u8], &[u8], usize) -> i32);
    let g_sncmp = bb(strncmp as unsafe extern "C" fn(*const c_char, *const c_char, usize) -> c_int);
    mix_case(
        b,
        "strncmp",
        &format!("{what}, n=64"),
        |i| {
            let (x, n) = pa.get(i);
            bb(f_sncmp(bb(sl(x, n + 1)), bb(sl(other(&pb, i), n + 1)), 64));
        },
        |i| unsafe {
            let (x, _) = pa.get(i);
            bb(g_sncmp(bb(x).cast(), bb(other(&pb, i)).cast(), 64));
        },
    );
    let f_ccmp = bb(fs::str::strcasecmp as fn(&[u8], &[u8]) -> i32);
    let g_ccmp = bb(strcasecmp as unsafe extern "C" fn(*const c_char, *const c_char) -> c_int);
    mix_case(
        b,
        "strcasecmp",
        &what,
        |i| {
            let (x, n) = pa.get(i);
            bb(f_ccmp(bb(sl(x, n + 1)), bb(sl(other(&pb_upper, i), n + 1))));
        },
        |i| unsafe {
            let (x, _) = pa.get(i);
            bb(g_ccmp(bb(x).cast(), bb(other(&pb_upper, i)).cast()));
        },
    );

    // --- strlen / strnlen / strcpy ---------------------------------------
    let ps = Pool::new(41, |rng, out| {
        let n = rng.str_len();
        text_into(rng, out, n);
    });
    let what = ps.spread();
    let f_len = bb(fs::str::strlen as fn(&[u8]) -> usize);
    let g_len = bb(strlen as unsafe extern "C" fn(*const c_char) -> usize);
    mix_case(
        b,
        "strlen",
        &what,
        |i| {
            let (x, n) = ps.get(i);
            bb(f_len(bb(sl(x, n + 1))));
        },
        |i| unsafe {
            bb(g_len(bb(ps.get(i).0).cast()));
        },
    );
    let f_nlen = bb(fs::str::strnlen as fn(&[u8], usize) -> usize);
    let g_nlen = bb(strnlen as unsafe extern "C" fn(*const c_char, usize) -> usize);
    mix_case(
        b,
        "strnlen",
        &format!("{what}, max 256"),
        |i| {
            let (x, n) = ps.get(i);
            bb(f_nlen(bb(sl(x, n + 1)), 256));
        },
        |i| unsafe {
            bb(g_nlen(bb(ps.get(i).0).cast(), 256));
        },
    );
    let f_scpy = bb(fs::str::strcpy as fn(&mut [u8], &[u8]) -> usize);
    let g_scpy = bb(strcpy as unsafe extern "C" fn(*mut c_char, *const c_char) -> *mut c_char);
    mix_case(
        b,
        "strcpy",
        &what,
        |i| {
            let (x, n) = ps.get(i);
            bb(f_scpy(
                bb(unsafe { std::slice::from_raw_parts_mut(dp, 4096) }),
                bb(sl(x, n + 1)),
            ));
        },
        |i| unsafe {
            bb(g_scpy(bb(dp).cast(), bb(ps.get(i).0).cast()));
        },
    );

    // --- character searches: the byte is present in 70% of the inputs -----
    let pc = Pool::new(51, |rng, out| {
        let n = rng.str_len();
        let start = out.len();
        text_into(rng, out, n);
        if n > 0 && rng.chance(0.7) {
            out[start + rng.below(n)] = b'#';
        }
    });
    let what = format!("{}, 70% hit", pc.spread());
    let f_mchr = bb(fs::mem::memchr as fn(&[u8], u8) -> Option<usize>);
    let g_mchr = bb(memchr as unsafe extern "C" fn(*const c_void, c_int, usize) -> *mut c_void);
    mix_case(
        b,
        "memchr",
        &what,
        |i| {
            let (x, n) = pc.get(i);
            bb(f_mchr(bb(sl(x, n)), b'#'));
        },
        |i| unsafe {
            let (x, n) = pc.get(i);
            bb(g_mchr(bb(x).cast(), b'#' as c_int, n));
        },
    );
    let f_mrchr = bb(fs::mem::memrchr as fn(&[u8], u8) -> Option<usize>);
    let g_mrchr = bb(memrchr as unsafe extern "C" fn(*const c_void, c_int, usize) -> *mut c_void);
    mix_case(
        b,
        "memrchr",
        &what,
        |i| {
            let (x, n) = pc.get(i);
            bb(f_mrchr(bb(sl(x, n)), b'#'));
        },
        |i| unsafe {
            let (x, n) = pc.get(i);
            bb(g_mrchr(bb(x).cast(), b'#' as c_int, n));
        },
    );
    let f_schr = bb(fs::search::strchr as fn(&[u8], u8) -> Option<usize>);
    let g_schr = bb(strchr as unsafe extern "C" fn(*const c_char, c_int) -> *mut c_char);
    mix_case(
        b,
        "strchr",
        &what,
        |i| {
            let (x, n) = pc.get(i);
            bb(f_schr(bb(sl(x, n + 1)), b'#'));
        },
        |i| unsafe {
            bb(g_schr(bb(pc.get(i).0).cast(), b'#' as c_int));
        },
    );
    // Paths: a '/' every few characters, the last component is the target.
    let pp = Pool::new(61, |rng, out| {
        let n = rng.lognormal(32.0, 110.0, 1024);
        let mut next = rng.below(4);
        for k in 0..n {
            if k == next {
                out.push(b'/');
                next = k + 2 + rng.below(12);
            } else {
                let c = rng.letter();
                out.push(c);
            }
        }
    });
    let f_srchr = bb(fs::search::strrchr as fn(&[u8], u8) -> Option<usize>);
    let g_srchr = bb(strrchr as unsafe extern "C" fn(*const c_char, c_int) -> *mut c_char);
    mix_case(
        b,
        "strrchr",
        &format!("paths, {}", pp.spread()),
        |i| {
            let (x, n) = pp.get(i);
            bb(f_srchr(bb(sl(x, n + 1)), b'/'));
        },
        |i| unsafe {
            bb(g_srchr(bb(pp.get(i).0).cast(), b'/' as c_int));
        },
    );

    // --- strcspn: a "key=value;" token scan -------------------------------
    let pt = Pool::new(71, |rng, out| {
        let n = rng.lognormal(8.0, 28.0, 256);
        text_into(rng, out, n);
        out.push(if rng.chance(0.5) { b'=' } else { b';' });
        let rest = rng.below(16);
        text_into(rng, out, rest);
    });
    let f_cspn = bb(fs::search::strcspn as fn(&[u8], &[u8]) -> usize);
    let g_cspn = bb(strcspn as unsafe extern "C" fn(*const c_char, *const c_char) -> usize);
    mix_case(
        b,
        "strcspn",
        &format!("tokens, {}", pt.spread()),
        |i| {
            let (x, n) = pt.get(i);
            bb(f_cspn(bb(sl(x, n + 1)), b"=;\0"));
        },
        |i| unsafe {
            bb(g_cspn(bb(pt.get(i).0).cast(), c"=;".as_ptr()));
        },
    );

    // --- strstr: short haystacks, 3..=8 byte needles, 70% present ---------
    let mut needles: Vec<[u8; 9]> = Vec::new();
    let ph = Pool::new(81, |rng, out| {
        let n = rng.lognormal(40.0, 200.0, 2048).max(8);
        let start = out.len();
        text_into(rng, out, n);
        let m = 3 + rng.below(6);
        let mut nd = [0u8; 9];
        if rng.chance(0.7) {
            let at = start + rng.below(n - m + 1);
            nd[..m].copy_from_slice(&out[at..at + m]);
        } else {
            nd[..m].fill(b'#');
        }
        needles.push(nd);
    });
    let needle = |i: usize| {
        let nd = &needles[ph.order[i] as usize];
        &nd[..=nd.iter().position(|&c| c == 0).unwrap()]
    };
    let f_str = bb(fs::search::strstr as fn(&[u8], &[u8]) -> Option<usize>);
    let g_str = bb(strstr as unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_char);
    mix_case(
        b,
        "strstr",
        &format!("{}, 3-8B needle", ph.spread()),
        |i| {
            let (x, n) = ph.get(i);
            bb(f_str(bb(sl(x, n + 1)), bb(needle(i))));
        },
        |i| unsafe {
            bb(g_str(bb(ph.get(i).0).cast(), bb(needle(i)).as_ptr().cast()));
        },
    );

    // --- wide strings -----------------------------------------------------
    let mut wrng = Rng(91);
    let (mut warena, mut wat): (Vec<W>, Vec<(usize, usize)>) = (Vec::new(), Vec::new());
    for _ in 0..POOL {
        let n = wrng.lognormal(12.0, 64.0, 1024);
        wat.push((warena.len(), n));
        warena.extend((0..n).map(|_| wrng.letter() as W));
        warena.push(0);
    }
    let worder: Vec<u16> = (0..MIX).map(|_| wrng.below(POOL) as u16).collect();
    let wcopy = warena.clone();
    let wget = |arena: &[W], i: usize| -> *const W {
        unsafe { arena.as_ptr().add(wat[worder[i] as usize].0) }
    };
    let wlen = |i: usize| wat[worder[i] as usize].1 + 1;
    let wsl = |p: *const W, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
    let what = spread(worder.iter().map(|&k| wat[k as usize].1));
    let f_wlen = bb(fs::wide::wcslen as fn(&[W]) -> usize);
    let g_wlen = bb(wcslen as unsafe extern "C" fn(*const W) -> usize);
    mix_case(
        b,
        "wcslen",
        &what,
        |i| {
            bb(f_wlen(bb(wsl(wget(&warena, i), wlen(i)))));
        },
        |i| unsafe {
            bb(g_wlen(bb(wget(&warena, i))));
        },
    );
    let f_wcmp = bb(fs::wide::wcscmp as fn(&[W], &[W]) -> i32);
    let g_wcmp = bb(wcscmp as unsafe extern "C" fn(*const W, *const W) -> c_int);
    mix_case(
        b,
        "wcscmp",
        &format!("{what}, equal"),
        |i| {
            let n = wlen(i);
            bb(f_wcmp(
                bb(wsl(wget(&warena, i), n)),
                bb(wsl(wget(&wcopy, i), n)),
            ));
        },
        |i| unsafe {
            bb(g_wcmp(bb(wget(&warena, i)), bb(wget(&wcopy, i))));
        },
    );
    drop(dst);
}
