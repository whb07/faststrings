//! Differential test against glibc: every function is fed the same random
//! inputs (small alphabets, embedded NULs, high bytes, many sizes and
//! alignments) as the system C library and must agree with it.
//!
//! `FASTSTRINGS_FUZZ_ITERS` sets the iteration count (default 3000).
#![cfg(all(target_os = "linux", target_env = "gnu"))]
use core::ffi::{c_char, c_int, c_void};
use faststrings as fs;
use faststrings::types::wchar_t;
use std::collections::BTreeMap;

type W = wchar_t;

unsafe extern "C" {
    fn memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void;
    fn memrchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void;
    fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int;
    fn memmem(h: *const c_void, hl: usize, n: *const c_void, nl: usize) -> *mut c_void;
    fn memccpy(d: *mut c_void, s: *const c_void, c: c_int, n: usize) -> *mut c_void;
    fn strlen(s: *const c_char) -> usize;
    fn strnlen(s: *const c_char, n: usize) -> usize;
    fn strcmp(a: *const c_char, b: *const c_char) -> c_int;
    fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int;
    fn strcasecmp(a: *const c_char, b: *const c_char) -> c_int;
    fn strncasecmp(a: *const c_char, b: *const c_char, n: usize) -> c_int;
    fn strverscmp(a: *const c_char, b: *const c_char) -> c_int;
    fn strchr(s: *const c_char, c: c_int) -> *mut c_char;
    fn strchrnul(s: *const c_char, c: c_int) -> *mut c_char;
    fn strrchr(s: *const c_char, c: c_int) -> *mut c_char;
    fn strstr(h: *const c_char, n: *const c_char) -> *mut c_char;
    fn strcasestr(h: *const c_char, n: *const c_char) -> *mut c_char;
    fn strspn(s: *const c_char, a: *const c_char) -> usize;
    fn strcspn(s: *const c_char, a: *const c_char) -> usize;
    fn strpbrk(s: *const c_char, a: *const c_char) -> *mut c_char;
    fn strcpy(d: *mut c_char, s: *const c_char) -> *mut c_char;
    fn stpcpy(d: *mut c_char, s: *const c_char) -> *mut c_char;
    fn strncpy(d: *mut c_char, s: *const c_char, n: usize) -> *mut c_char;
    fn stpncpy(d: *mut c_char, s: *const c_char, n: usize) -> *mut c_char;
    fn strcat(d: *mut c_char, s: *const c_char) -> *mut c_char;
    fn strncat(d: *mut c_char, s: *const c_char, n: usize) -> *mut c_char;
    fn strlcpy(d: *mut c_char, s: *const c_char, n: usize) -> usize;
    fn strlcat(d: *mut c_char, s: *const c_char, n: usize) -> usize;
    fn strtok_r(s: *mut c_char, d: *const c_char, save: *mut *mut c_char) -> *mut c_char;
    fn strxfrm(d: *mut c_char, s: *const c_char, n: usize) -> usize;
    fn strerror(e: c_int) -> *const c_char;
    fn __xpg_strerror_r(e: c_int, buf: *mut c_char, n: usize) -> c_int;
    fn ffs(i: c_int) -> c_int;
    fn wcslen(s: *const W) -> usize;
    fn wcsnlen(s: *const W, n: usize) -> usize;
    fn wcscmp(a: *const W, b: *const W) -> c_int;
    fn wcsncmp(a: *const W, b: *const W, n: usize) -> c_int;
    fn wcscasecmp(a: *const W, b: *const W) -> c_int;
    fn wcsncasecmp(a: *const W, b: *const W, n: usize) -> c_int;
    fn wcschr(s: *const W, c: W) -> *mut W;
    fn wcschrnul(s: *const W, c: W) -> *mut W;
    fn wcsrchr(s: *const W, c: W) -> *mut W;
    fn wcsstr(h: *const W, n: *const W) -> *mut W;
    fn wcsspn(s: *const W, a: *const W) -> usize;
    fn wcscspn(s: *const W, a: *const W) -> usize;
    fn wcspbrk(s: *const W, a: *const W) -> *mut W;
    fn wmemcmp(a: *const W, b: *const W, n: usize) -> c_int;
    fn wmemchr(s: *const W, c: W, n: usize) -> *mut W;
    fn wcpcpy(d: *mut W, s: *const W) -> *mut W;
    fn wcsncpy(d: *mut W, s: *const W, n: usize) -> *mut W;
    fn wcpncpy(d: *mut W, s: *const W, n: usize) -> *mut W;
    fn wcscat(d: *mut W, s: *const W) -> *mut W;
    fn wcslcpy(d: *mut W, s: *const W, n: usize) -> usize;
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn len(&mut self) -> usize {
        match self.below(10) {
            0..=5 => self.below(80),
            6..=8 => self.below(600),
            _ => self.below(5000),
        }
    }
}

const ALPHA: &[u8] = b"aAbB01\x80\xff9z";

/// Non-NUL bytes from a small alphabet (to provoke matches, case folds, digits, high bytes).
fn body(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| ALPHA[r.below(ALPHA.len())]).collect()
}
/// NUL-terminated C string followed by non-NUL junk (checks the impl stops at NUL).
fn cstr(r: &mut Rng, n: usize) -> Vec<u8> {
    let mut v = body(r, n);
    v.push(0);
    let junk = r.below(40);
    v.extend(body(r, junk));
    v
}
fn wbody(r: &mut Rng, n: usize) -> Vec<W> {
    // On x86_64 Linux (`wchar_t = i32`) include a negative value; on aarch64
    // Linux (`wchar_t = u32`) glibc's `wcscmp`/`wcscasecmp` subtract as `int`
    // and overflow on values >= 0x8000_0000, so test max Unicode (0x10_FFFF).
    #[cfg(target_arch = "x86_64")]
    const EXTRA: W = -5;
    #[cfg(not(target_arch = "x86_64"))]
    const EXTRA: W = 0x10_FFFF;
    const WA: [W; 9] = [
        b'a' as W, b'A' as W, b'b' as W, b'B' as W, 0x80, 0x3B1, 0x10000, b'9' as W, EXTRA,
    ];
    (0..n).map(|_| WA[r.below(WA.len())]).collect()
}
fn wcstr(r: &mut Rng, n: usize) -> Vec<W> {
    let mut v = wbody(r, n);
    v.push(0);
    let j = r.below(20);
    v.extend(wbody(r, j));
    v
}
fn sgn(x: i32) -> i32 {
    x.signum()
}
fn off<T>(p: *const T, base: *const T) -> Option<usize> {
    if p.is_null() {
        None
    } else {
        Some((p as usize - base as usize) / size_of::<T>())
    }
}

#[derive(Default)]
struct Report {
    runs: BTreeMap<&'static str, (u64, u64, Vec<String>)>,
}
impl Report {
    fn check(&mut self, name: &'static str, ok: bool, msg: impl FnOnce() -> String) {
        let e = self.runs.entry(name).or_default();
        e.0 += 1;
        if !ok {
            e.1 += 1;
            if e.2.len() < 3 {
                e.2.push(msg());
            }
        }
    }
}

fn show(b: &[u8]) -> String {
    let s: String = b
        .iter()
        .take(48)
        .map(|&c| if c.is_ascii_graphic() { c as char } else { '.' })
        .collect();
    if b.len() > 48 {
        format!("{s}..(len {})", b.len())
    } else {
        s
    }
}

#[test]
fn agrees_with_glibc() {
    let iters: usize = std::env::var("FASTSTRINGS_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3000);
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    let mut rep = Report::default();

    // ---------------- raw kernels: memcpy / memmove / memset ----------------
    {
        let cap = 64 * 1024 + 256;
        let src: Vec<u8> = (0..cap).map(|i| (i * 7 % 251) as u8).collect();
        let mut dst = vec![0u8; cap];
        for n in (0..=4200).chain((0..300).map(|_| 0)) {
            let n = if n == 0 && rep.runs.contains_key("memcpy_kernel") {
                r.below(64 * 1024)
            } else {
                n
            };
            let so = r.below(64);
            let d0 = r.below(64);
            dst.fill(0xEE);
            unsafe { fs::raw::memcpy(dst.as_mut_ptr().add(d0), src.as_ptr().add(so), n) };
            let ok = dst[d0..d0 + n] == src[so..so + n]
                && dst[..d0].iter().all(|&b| b == 0xEE)
                && dst[d0 + n..].iter().all(|&b| b == 0xEE);
            rep.check("memcpy_kernel", ok, || format!("n={n} so={so} do={d0}"));
        }
        // memmove: random overlaps, compared to core::ptr::copy on raw pointers.
        let mut a = vec![0u8; cap];
        let mut b = vec![0u8; cap];
        for _ in 0..iters {
            let n = match r.below(4) {
                0 => r.below(300),
                1 => r.below(2000),
                _ => r.below(60_000),
            };
            let so = r.below(cap - n);
            let d0 = if r.below(2) == 0 {
                so.saturating_sub(r.below(300))
            } else {
                (so + r.below(300)).min(cap - n)
            };
            for (i, x) in a.iter_mut().enumerate() {
                *x = (i * 13 % 251) as u8;
            }
            b.copy_from_slice(&a);
            unsafe {
                fs::raw::memmove(a.as_mut_ptr().add(d0), a.as_ptr().add(so), n);
                core::ptr::copy(b.as_ptr().add(so), b.as_mut_ptr().add(d0), n);
            }
            rep.check("memmove_kernel", a == b, || {
                format!("n={n} so={so} do={d0}")
            });
        }
        for n in (0..=4200).chain((0..300).map(|_| usize::MAX)) {
            let n = if n == usize::MAX {
                r.below(64 * 1024)
            } else {
                n
            };
            let d0 = r.below(64);
            let v = r.next() as u8;
            dst.fill(!v);
            unsafe { fs::raw::memset(dst.as_mut_ptr().add(d0), v, n) };
            let ok = dst[d0..d0 + n].iter().all(|&x| x == v)
                && dst[..d0].iter().all(|&x| x == !v)
                && dst[d0 + n..].iter().all(|&x| x == !v);
            rep.check("memset_kernel", ok, || format!("n={n} do={d0}"));
        }
        // Large paths: prefetch loop (>512 KiB), memset NT (>=2 MiB), memcpy NT (>=24 MiB).
        let big = 25 * 1024 * 1024;
        let bs: Vec<u8> = (0..big).map(|i| (i % 253) as u8).collect();
        let mut bd = vec![0u8; big];
        for &(n, so, d0) in &[
            (600 * 1024 + 77, 3usize, 17usize),
            (3 * 1024 * 1024 + 5, 0, 0),
            (24 * 1024 * 1024 + 4099, 31, 1),
        ] {
            {
                bd.fill(0);
                unsafe { fs::raw::memcpy(bd.as_mut_ptr().add(d0), bs.as_ptr().add(so), n) };
                let ok = bd[d0..d0 + n] == bs[so..so + n]
                    && bd[d0 + n..d0 + n + 64].iter().all(|&x| x == 0);
                rep.check("memcpy_kernel_large", ok, || {
                    format!("n={n} so={so} do={d0}")
                });
                bd.fill(1);
                unsafe { fs::raw::memset(bd.as_mut_ptr().add(d0), 0x5A, n) };
                let ok = bd[d0..d0 + n].iter().all(|&x| x == 0x5A)
                    && bd[d0 + n] == 1
                    && (d0 == 0 || bd[d0 - 1] == 1);
                rep.check("memset_kernel_large", ok, || format!("n={n} do={d0}"));
            }
        }
        // Large overlapping memmove.
        for &(n, delta, fwd) in &[
            (3 * 1024 * 1024usize, 1usize, true),
            (3 * 1024 * 1024, 1, false),
            (25 * 1024 * 1024, 4096 + 3, true),
            (25 * 1024 * 1024, 77, false),
        ] {
            let mut x: Vec<u8> = (0..n + delta).map(|i| (i % 249) as u8).collect();
            let mut y = x.clone();
            let (so, d0) = if fwd { (delta, 0) } else { (0, delta) };
            unsafe {
                fs::raw::memmove(x.as_mut_ptr().add(d0), x.as_ptr().add(so), n);
                core::ptr::copy(y.as_ptr().add(so), y.as_mut_ptr().add(d0), n);
            }
            rep.check("memmove_kernel_large", x == y, || {
                format!("n={n} delta={delta} fwd={fwd}")
            });
        }
    }

    for _ in 0..iters {
        // ---------------- byte memory functions ----------------
        let n = r.len();
        let a = body(&mut r, n);
        let mut b = a.clone();
        if n > 0 && r.below(3) > 0 {
            let i = r.below(n);
            b[i] = ALPHA[r.below(ALPHA.len())];
        }
        let c = ALPHA[r.below(ALPHA.len())];
        unsafe {
            let g = sgn(memcmp(a.as_ptr().cast(), b.as_ptr().cast(), n));
            let f = sgn(fs::mem::memcmp(&a, &b));
            rep.check("memcmp", g == f, || format!("n={n} glibc={g} fast={f}"));
            let g = off(
                memchr(a.as_ptr().cast(), c as i32, n) as *const u8,
                a.as_ptr(),
            );
            rep.check("memchr", g == fs::mem::memchr(&a, c), || format!("n={n}"));
            let g = off(
                memrchr(a.as_ptr().cast(), c as i32, n) as *const u8,
                a.as_ptr(),
            );
            rep.check("memrchr", g == fs::mem::memrchr(&a, c), || format!("n={n}"));
            let nl = if r.below(4) == 0 {
                30 + r.below(70)
            } else {
                r.below(6)
            };
            let st = r.below(n.max(1));
            let needle: Vec<u8> = if r.below(2) == 0 && st + nl <= n {
                a[st..st + nl].to_vec()
            } else {
                body(&mut r, nl)
            };
            let g = off(
                memmem(a.as_ptr().cast(), n, needle.as_ptr().cast(), nl) as *const u8,
                a.as_ptr(),
            );
            let f = fs::mem::memmem(&a, &needle);
            rep.check("memmem", g == f, || {
                format!(
                    "hay={} needle={} glibc={g:?} fast={f:?}",
                    show(&a),
                    show(&needle)
                )
            });
            let mut d1 = vec![0u8; n];
            let mut d2 = vec![0u8; n];
            let g = memccpy(d1.as_mut_ptr().cast(), a.as_ptr().cast(), c as i32, n);
            let g = off(g as *const u8, d1.as_ptr());
            let f = fs::mem::memccpy(&mut d2, &a, c);
            rep.check("memccpy", g == f && d1 == d2, || {
                format!("n={n} glibc={g:?} fast={f:?}")
            });
        }

        // ---------------- C strings ----------------
        let la = r.len();
        let s1 = cstr(&mut r, la);
        let mut s2 = if r.below(2) == 0 {
            let mut t = s1.clone();
            if la > 0 && r.below(2) == 0 {
                let i = r.below(la);
                t[i] = ALPHA[r.below(ALPHA.len())];
            }
            if r.below(4) == 0 && la > 0 {
                let i = r.below(la); // truncate: s2 a prefix of s1
                t[i] = 0;
            }
            t
        } else {
            let lb = r.len();
            cstr(&mut r, lb)
        };
        if r.below(8) == 0 {
            // case-flipped copy for strcasecmp
            s2 = s1
                .iter()
                .map(|&x| if x.is_ascii_alphabetic() { x ^ 0x20 } else { x })
                .collect();
        }
        let p1 = s1.as_ptr() as *const c_char;
        let p2 = s2.as_ptr() as *const c_char;
        let nn = r.below(la + 8);
        let ch = if r.below(10) == 0 {
            0
        } else {
            ALPHA[r.below(ALPHA.len())]
        };
        unsafe {
            rep.check("strlen", strlen(p1) == fs::str::strlen(&s1), || show(&s1));
            rep.check(
                "strnlen",
                strnlen(p1, nn) == fs::str::strnlen(&s1, nn),
                || format!("n={nn}"),
            );
            let (g, f) = (sgn(strcmp(p1, p2)), sgn(fs::str::strcmp(&s1, &s2)));
            rep.check("strcmp", g == f, || {
                format!("{} vs {} glibc={g} fast={f}", show(&s1), show(&s2))
            });
            let (g, f) = (
                sgn(strncmp(p1, p2, nn)),
                sgn(fs::str::strncmp(&s1, &s2, nn)),
            );
            rep.check("strncmp", g == f, || {
                format!(
                    "{:?} vs {:?} n={nn} glibc={g} fast={f}",
                    show(&s1),
                    show(&s2)
                )
            });
            let (g, f) = (sgn(strcasecmp(p1, p2)), sgn(fs::str::strcasecmp(&s1, &s2)));
            rep.check("strcasecmp", g == f, || {
                format!("{} vs {} glibc={g} fast={f}", show(&s1), show(&s2))
            });
            let (g, f) = (
                sgn(strncasecmp(p1, p2, nn)),
                sgn(fs::str::strncasecmp(&s1, &s2, nn)),
            );
            rep.check("strncasecmp", g == f, || {
                format!(
                    "{:?} vs {:?} n={nn} glibc={g} fast={f}",
                    show(&s1),
                    show(&s2)
                )
            });
            let (g, f) = (sgn(strverscmp(p1, p2)), sgn(fs::str::strverscmp(&s1, &s2)));
            rep.check("strverscmp", g == f, || {
                format!("{:?} vs {:?} glibc={g} fast={f}", show(&s1), show(&s2))
            });
            let g = off(strchr(p1, ch as i32), p1);
            let f = fs::search::strchr(&s1, ch);
            rep.check("strchr", g == f, || {
                format!("c={ch} glibc={g:?} fast={f:?}")
            });
            let g = off(strchrnul(p1, ch as i32), p1).unwrap();
            rep.check("strchrnul", g == fs::search::strchrnul(&s1, ch), || {
                format!("c={ch}")
            });
            let g = off(strrchr(p1, ch as i32), p1);
            let f = fs::search::strrchr(&s1, ch);
            rep.check("strrchr", g == f, || {
                format!("c={ch} glibc={g:?} fast={f:?}")
            });
            // needle: substring of s1 or random short string
            let nlen = if r.below(4) == 0 {
                30 + r.below(70)
            } else {
                r.below(6)
            };
            let mut ndl: Vec<u8> = if r.below(2) == 0 && la > nlen {
                let st = r.below(la - nlen);
                s1[st..st + nlen].to_vec()
            } else {
                body(&mut r, nlen)
            };
            ndl.push(0);
            let pn = ndl.as_ptr() as *const c_char;
            let g = off(strstr(p1, pn), p1);
            rep.check("strstr", g == fs::search::strstr(&s1, &ndl), || {
                format!("needle={}", show(&ndl))
            });
            let g = off(strcasestr(p1, pn), p1);
            let f = fs::search::strcasestr(&s1, &ndl);
            rep.check("strcasestr", g == f, || {
                format!(
                    "hay={} needle={} glibc={g:?} fast={f:?}",
                    show(&s1),
                    show(&ndl)
                )
            });
            let k = 1 + r.below(7);
            let mut set = body(&mut r, k);
            set.dedup();
            set.push(0);
            let ps = set.as_ptr() as *const c_char;
            rep.check(
                "strspn",
                strspn(p1, ps) == fs::search::strspn(&s1, &set),
                || format!("set={}", show(&set)),
            );
            rep.check(
                "strcspn",
                strcspn(p1, ps) == fs::search::strcspn(&s1, &set),
                || format!("set={}", show(&set)),
            );
            rep.check(
                "strpbrk",
                off(strpbrk(p1, ps), p1) == fs::search::strpbrk(&s1, &set),
                || format!("set={}", show(&set)),
            );

            // copies (destination always large enough => defined C behaviour)
            let cap = la + 64;
            let (mut d1, mut d2) = (vec![0xAAu8; cap], vec![0xAAu8; cap]);
            strcpy(d1.as_mut_ptr().cast(), p1);
            let f = fs::str::strcpy(&mut d2, &s1);
            rep.check("strcpy", d1 == d2 && f == la + 1, || {
                format!("len={la} ret={f}")
            });
            let (mut d1, mut d2) = (vec![0xAAu8; cap], vec![0xAAu8; cap]);
            let g = off(stpcpy(d1.as_mut_ptr().cast(), p1) as *const u8, d1.as_ptr()).unwrap();
            let f = fs::str::stpcpy(&mut d2, &s1);
            rep.check("stpcpy", d1 == d2 && g == f, || {
                format!("glibc={g} fast={f}")
            });
            let (mut d1, mut d2) = (vec![0xAAu8; cap], vec![0xAAu8; cap]);
            strncpy(d1.as_mut_ptr().cast(), p1, nn);
            fs::str::strncpy(&mut d2, &s1, nn);
            rep.check("strncpy", d1 == d2, || format!("n={nn}"));
            let (mut d1, mut d2) = (vec![0xAAu8; cap], vec![0xAAu8; cap]);
            let g = off(
                stpncpy(d1.as_mut_ptr().cast(), p1, nn) as *const u8,
                d1.as_ptr(),
            )
            .unwrap();
            let f = fs::stpncpy::stpncpy(&mut d2, &s1, nn);
            rep.check("stpncpy", d1 == d2 && g == f, || {
                format!("n={nn} glibc={g} fast={f}")
            });
            let l2 = fs::str::strlen(&s2);
            let cap2 = la + l2 + 64;
            let mut d1 = vec![0xAAu8; cap2];
            d1[..=la].copy_from_slice(&s1[..=la]);
            let mut d2 = d1.clone();
            strcat(d1.as_mut_ptr().cast(), p2);
            let f = fs::str::strcat(&mut d2, &s2);
            rep.check("strcat", d1 == d2 && f == la + l2, || format!("ret={f}"));
            let mut d1 = vec![0xAAu8; cap2];
            d1[..=la].copy_from_slice(&s1[..=la]);
            let mut d2 = d1.clone();
            strncat(d1.as_mut_ptr().cast(), p2, nn);
            fs::str::strncat(&mut d2, &s2, nn);
            rep.check("strncat", d1 == d2, || format!("n={nn}"));
            let sz = r.below(la + 10);
            let (mut d1, mut d2) = (vec![0xAAu8; sz], vec![0xAAu8; sz]);
            let g = strlcpy(d1.as_mut_ptr().cast(), p1, sz);
            let f = fs::str::strlcpy(&mut d2, &s1);
            rep.check("strlcpy", d1 == d2 && g == f, || {
                format!("size={sz} glibc={g} fast={f}")
            });
            let sz = r.below(la + l2 + 10);
            let mut d1 = vec![0xAAu8; sz];
            let k = (la + 1).min(sz);
            d1[..k].copy_from_slice(&s1[..k]);
            let mut d2 = d1.clone();
            let g = strlcat(d1.as_mut_ptr().cast(), p2, sz);
            let f = fs::str::strlcat(&mut d2, &s2);
            rep.check("strlcat", d1 == d2 && g == f, || {
                format!("size={sz} glibc={g} fast={f}")
            });
            let (mut d1, mut d2) = (vec![0xAAu8; sz], vec![0xAAu8; sz]);
            let g = strxfrm(d1.as_mut_ptr().cast(), p1, sz);
            let f = fs::strxfrm::strxfrm(&mut d2, &s1);
            // C leaves dest indeterminate when the result does not fit; compare only when it fits.
            rep.check("strxfrm", g == f && (g >= sz || d1 == d2), || {
                format!("size={sz}")
            });

            // strtok_r: full token sequence
            let mut cbuf = s1.clone();
            let mut save: *mut c_char = core::ptr::null_mut();
            let mut gt = Vec::new();
            let mut tp = strtok_r(cbuf.as_mut_ptr().cast(), ps, &mut save);
            while !tp.is_null() {
                let l = strlen(tp);
                gt.push(core::slice::from_raw_parts(tp as *const u8, l).to_vec());
                tp = strtok_r(core::ptr::null_mut(), ps, &mut save);
            }
            let mut st = 0usize;
            let mut ft = Vec::new();
            while let Some(t) = fs::strtok_r::strtok_r(&s1, &set, &mut st) {
                ft.push(t.to_vec());
            }
            rep.check("strtok_r", gt == ft, || {
                format!("s={} set={}", show(&s1), show(&set))
            });
            let it: Vec<Vec<u8>> = fs::token::Tokenizer::new(&s1, &set)
                .map(|t| t.to_vec())
                .collect();
            rep.check("token::Tokenizer", gt == it, || {
                format!("s={} set={}", show(&s1), show(&set))
            });
        }

        // ---------------- wide strings ----------------
        let wl = r.len() / 4;
        let w1 = wcstr(&mut r, wl);
        let mut w2 = if r.below(2) == 0 {
            let mut t = w1.clone();
            if wl > 0 && r.below(2) == 0 {
                let i = r.below(wl);
                t[i] = b'b' as W;
            }
            if wl > 0 && r.below(4) == 0 {
                let i = r.below(wl);
                t[i] = 0;
            }
            t
        } else {
            let l = r.len() / 4;
            wcstr(&mut r, l)
        };
        if r.below(8) == 0 {
            w2 = w1
                .iter()
                .map(|&x| {
                    if (x as u8).is_ascii_alphabetic() && x < 128 {
                        x ^ 0x20
                    } else {
                        x
                    }
                })
                .collect();
        }
        let wn = r.below(wl + 6);
        let wc: W = [b'a' as W, b'B' as W, 0x3B1, 0x10000, 0][r.below(5)];
        let k = 1 + r.below(4);
        let mut wset = wbody(&mut r, k);
        wset.push(0);
        let (q1, q2, qs) = (w1.as_ptr(), w2.as_ptr(), wset.as_ptr());
        unsafe {
            rep.check("wcslen", wcslen(q1) == fs::wide::wcslen(&w1), String::new);
            rep.check(
                "wcsnlen",
                wcsnlen(q1, wn) == fs::wide::wcsnlen(&w1, wn),
                String::new,
            );
            let (g, f) = (sgn(wcscmp(q1, q2)), sgn(fs::wide::wcscmp(&w1, &w2)));
            rep.check("wcscmp", g == f, || format!("glibc={g} fast={f}"));
            let (g, f) = (
                sgn(wcsncmp(q1, q2, wn)),
                sgn(fs::wide::wcsncmp(&w1, &w2, wn)),
            );
            rep.check("wcsncmp", g == f, || {
                format!(
                    "n={wn} len1={} len2={} glibc={g} fast={f}",
                    fs::wide::wcslen(&w1),
                    fs::wide::wcslen(&w2)
                )
            });
            let (g, f) = (sgn(wcscasecmp(q1, q2)), sgn(fs::wide::wcscasecmp(&w1, &w2)));
            rep.check("wcscasecmp", g == f, || format!("glibc={g} fast={f}"));
            let (g, f) = (
                sgn(wcsncasecmp(q1, q2, wn)),
                sgn(fs::wide::wcsncasecmp(&w1, &w2, wn)),
            );
            rep.check("wcsncasecmp", g == f, || {
                format!("n={wn} glibc={g} fast={f}")
            });
            rep.check(
                "wcschr",
                off(wcschr(q1, wc), q1) == fs::wide::wcschr(&w1, wc),
                || format!("c={wc}"),
            );
            rep.check(
                "wcschrnul",
                off(wcschrnul(q1, wc), q1).unwrap() == fs::wide::wcschrnul(&w1, wc),
                || format!("c={wc}"),
            );
            rep.check(
                "wcsrchr",
                off(wcsrchr(q1, wc), q1) == fs::wide::wcsrchr(&w1, wc),
                || format!("c={wc}"),
            );
            rep.check(
                "wcsstr",
                off(wcsstr(q1, qs), q1) == fs::wide::wcsstr(&w1, &wset),
                String::new,
            );
            rep.check(
                "wcsspn",
                wcsspn(q1, qs) == fs::wide::wcsspn(&w1, &wset),
                String::new,
            );
            rep.check(
                "wcscspn",
                wcscspn(q1, qs) == fs::wide::wcscspn(&w1, &wset),
                String::new,
            );
            rep.check(
                "wcspbrk",
                off(wcspbrk(q1, qs), q1) == fs::wide::wcspbrk(&w1, &wset),
                String::new,
            );
            let m = wl.min(w2.len());
            let (g, f) = (
                sgn(wmemcmp(q1, q2, m)),
                sgn(fs::wmem::wmemcmp(&w1[..m], &w2[..m])),
            );
            rep.check("wmemcmp", g == f, || format!("glibc={g} fast={f}"));
            rep.check(
                "wmemchr",
                off(wmemchr(q1, wc, wl), q1) == fs::wmem::wmemchr(&w1[..wl], wc),
                String::new,
            );
            let cap = wl + 16;
            let (mut d1, mut d2) = (vec![7 as W; cap], vec![7 as W; cap]);
            let g = off(wcpcpy(d1.as_mut_ptr(), q1) as *const W, d1.as_ptr()).unwrap();
            let f = fs::wide::wcpcpy(&mut d2, &w1);
            rep.check("wcpcpy", d1 == d2 && g == f, String::new);
            let (mut d1, mut d2) = (vec![7 as W; cap], vec![7 as W; cap]);
            wcsncpy(d1.as_mut_ptr(), q1, wn.min(cap));
            fs::wide::wcsncpy(&mut d2, &w1, wn.min(cap));
            rep.check("wcsncpy", d1 == d2, String::new);
            let (mut d1, mut d2) = (vec![7 as W; cap], vec![7 as W; cap]);
            let g = off(
                wcpncpy(d1.as_mut_ptr(), q1, wn.min(cap)) as *const W,
                d1.as_ptr(),
            )
            .unwrap();
            let f = fs::wide::wcpncpy(&mut d2, &w1, wn.min(cap));
            rep.check("wcpncpy", d1 == d2 && g == f, String::new);
            let l2 = fs::wide::wcslen(&w2);
            let mut d1 = vec![7 as W; wl + l2 + 8];
            d1[..=wl].copy_from_slice(&w1[..=wl]);
            let mut d2 = d1.clone();
            wcscat(d1.as_mut_ptr(), q2);
            fs::wide::wcscat(&mut d2, &w2);
            rep.check("wcscat", d1 == d2, String::new);
            let sz = r.below(wl + 4);
            let (mut d1, mut d2) = (vec![7 as W; sz], vec![7 as W; sz]);
            let g = wcslcpy(d1.as_mut_ptr(), q1, sz);
            let f = fs::wide::wcslcpy(&mut d2, &w1);
            rep.check("wcslcpy", d1 == d2 && g == f, String::new);
        }
    }

    unsafe {
        for e in -2..140 {
            for size in [64usize, 12, 1] {
                let mut g = vec![0u8; size];
                let mut f = vec![0u8; size];
                let gr = __xpg_strerror_r(e, g.as_mut_ptr().cast(), size);
                let fr = fs::strerror_r::strerror_r(e, &mut f);
                rep.check("strerror_r", g == f && gr == fr, || {
                    format!(
                        "errno {e} size {size}: glibc={gr} {:?} fast={fr} {:?}",
                        String::from_utf8_lossy(&g),
                        String::from_utf8_lossy(&f)
                    )
                });
            }
            if fs::strerror_r::strerror_r(e, &mut [0u8; 64]) == 0 {
                let g = std::ffi::CStr::from_ptr(strerror(e))
                    .to_bytes_with_nul()
                    .to_vec();
                rep.check("strerror", g == fs::strerror::strerror(e), || {
                    format!("errno {e}")
                });
            }
        }
        for _ in 0..100_000 {
            let x = r.next() as i32 >> r.below(32);
            rep.check("ffs", ffs(x) == fs::ffs::ffs(x), || format!("{x}"));
        }
    }

    let mut bad = 0;
    println!("{:<22} {:>8} {:>8}", "function", "cases", "FAILED");
    for (name, (n, f, ex)) in &rep.runs {
        println!("{:<22} {:>8} {:>8}", name, n, f);
        if *f > 0 {
            bad += 1;
            for e in ex {
                println!("      e.g. {e}");
            }
        }
    }
    println!(
        "\n{} of {} functions had mismatches vs glibc",
        bad,
        rep.runs.len()
    );
    assert_eq!(bad, 0, "faststrings disagrees with glibc");
}
