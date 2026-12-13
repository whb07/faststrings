//! Exhaustive boundary, alignment, canary, differential-vs-libc (or pure-Rust
//! reference under Miri / `c-abi`), and real OS guard-page (`mmap` + `mprotect(PROT_NONE)`)
//! tests for all 14 `faststrings` functions.

use core::ffi::CStr;
use std::cmp::Ordering;

#[cfg(any(miri, feature = "c-abi", not(target_os = "linux")))]
unsafe fn pure_memrchr(s: *const u8, c: i32, n: usize) -> *const u8 {
    let target = c as u8;
    for i in (0..n).rev() {
        if unsafe { *s.add(i) } == target {
            return unsafe { s.add(i) };
        }
    }
    core::ptr::null()
}

#[cfg(any(miri, feature = "c-abi", not(target_os = "linux")))]
unsafe fn pure_strchrnul(mut s: *const u8, c: i32) -> *const u8 {
    let target = c as u8;
    loop {
        let b = unsafe { *s };
        if b == target || b == 0 {
            return s;
        }
        s = unsafe { s.add(1) };
    }
}

#[cfg(all(not(miri), not(feature = "c-abi")))]
mod ref_impl {
    use core::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        #[link_name = "memcpy"]
        fn libc_memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
        #[link_name = "memset"]
        fn libc_memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void;
        #[link_name = "memcmp"]
        fn libc_memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int;
        #[link_name = "strlen"]
        fn libc_strlen(s: *const c_char) -> usize;
        #[link_name = "strchr"]
        fn libc_strchr(s: *const c_char, c: c_int) -> *mut c_char;
        #[link_name = "strrchr"]
        fn libc_strrchr(s: *const c_char, c: c_int) -> *mut c_char;
        #[link_name = "strcpy"]
        fn libc_strcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char;
        #[link_name = "memmove"]
        fn libc_memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
        #[link_name = "memchr"]
        fn libc_memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void;
        #[link_name = "strcmp"]
        fn libc_strcmp(a: *const c_char, b: *const c_char) -> c_int;
        #[link_name = "strncmp"]
        fn libc_strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int;
        #[link_name = "strnlen"]
        fn libc_strnlen(s: *const c_char, maxlen: usize) -> usize;
        #[cfg(target_os = "linux")]
        #[link_name = "memrchr"]
        fn libc_memrchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void;
        #[cfg(target_os = "linux")]
        #[link_name = "strchrnul"]
        fn libc_strchrnul(s: *const c_char, c: c_int) -> *mut c_char;
    }

    pub unsafe fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe { libc_memcpy(dst.cast(), src.cast(), n).cast() }
    }
    pub unsafe fn memset(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        unsafe { libc_memset(dst.cast(), c, n).cast() }
    }
    pub unsafe fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
        unsafe { libc_memcmp(a.cast(), b.cast(), n) }
    }
    pub unsafe fn strlen(s: *const u8) -> usize {
        unsafe { libc_strlen(s.cast()) }
    }
    pub unsafe fn strchr(s: *const u8, c: i32) -> *const u8 {
        unsafe { libc_strchr(s.cast(), c).cast::<u8>().cast_const() }
    }
    pub unsafe fn strrchr(s: *const u8, c: i32) -> *const u8 {
        unsafe { libc_strrchr(s.cast(), c).cast::<u8>().cast_const() }
    }
    pub unsafe fn strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
        unsafe { libc_strcpy(dst.cast(), src.cast()).cast() }
    }
    pub unsafe fn memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe { libc_memmove(dst.cast(), src.cast(), n).cast() }
    }
    pub unsafe fn memchr(s: *const u8, c: i32, n: usize) -> *const u8 {
        unsafe { libc_memchr(s.cast(), c, n).cast::<u8>().cast_const() }
    }
    pub unsafe fn strcmp(a: *const u8, b: *const u8) -> i32 {
        unsafe { libc_strcmp(a.cast(), b.cast()) }
    }
    pub unsafe fn strncmp(a: *const u8, b: *const u8, n: usize) -> i32 {
        unsafe { libc_strncmp(a.cast(), b.cast(), n) }
    }
    pub unsafe fn strnlen(s: *const u8, maxlen: usize) -> usize {
        unsafe { libc_strnlen(s.cast(), maxlen) }
    }
    #[cfg(target_os = "linux")]
    pub unsafe fn memrchr(s: *const u8, c: i32, n: usize) -> *const u8 {
        unsafe { libc_memrchr(s.cast(), c, n).cast::<u8>().cast_const() }
    }
    #[cfg(not(target_os = "linux"))]
    pub(super) use super::pure_memrchr as memrchr;
    #[cfg(target_os = "linux")]
    pub unsafe fn strchrnul(s: *const u8, c: i32) -> *const u8 {
        unsafe { libc_strchrnul(s.cast(), c).cast::<u8>().cast_const() }
    }
    #[cfg(not(target_os = "linux"))]
    pub(super) use super::pure_strchrnul as strchrnul;
}

#[cfg(any(miri, feature = "c-abi"))]
mod ref_impl {
    use core::ptr;

    pub unsafe fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        for i in 0..n {
            unsafe {
                *dst.add(i) = *src.add(i);
            }
        }
        dst
    }
    pub unsafe fn memset(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
        for i in 0..n {
            unsafe {
                *dst.add(i) = c as u8;
            }
        }
        dst
    }
    pub unsafe fn memcmp(lhs: *const u8, rhs: *const u8, len: usize) -> i32 {
        for idx in 0..len {
            let (lhs_byte, rhs_byte) = unsafe { (*lhs.add(idx), *rhs.add(idx)) };
            if lhs_byte != rhs_byte {
                return i32::from(lhs_byte) - i32::from(rhs_byte);
            }
        }
        0
    }
    pub unsafe fn strlen(s: *const u8) -> usize {
        let mut i = 0;
        while unsafe { *s.add(i) } != 0 {
            i += 1;
        }
        i
    }
    pub unsafe fn strchr(mut s: *const u8, c: i32) -> *const u8 {
        let target = c as u8;
        loop {
            let b = unsafe { *s };
            if b == target {
                return s;
            }
            if b == 0 {
                return ptr::null();
            }
            s = unsafe { s.add(1) };
        }
    }
    pub unsafe fn strrchr(mut s: *const u8, c: i32) -> *const u8 {
        let target = c as u8;
        let mut last = ptr::null();
        loop {
            let b = unsafe { *s };
            if b == target {
                last = s;
            }
            if b == 0 {
                return last;
            }
            s = unsafe { s.add(1) };
        }
    }
    pub unsafe fn strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
        let mut i = 0;
        loop {
            let b = unsafe { *src.add(i) };
            unsafe {
                *dst.add(i) = b;
            }
            if b == 0 {
                return dst;
            }
            i += 1;
        }
    }
    pub unsafe fn memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        if n == 0 || core::ptr::eq(dst.cast_const(), src) {
            return dst;
        }
        if (dst as usize) < (src as usize) {
            for i in 0..n {
                unsafe {
                    *dst.add(i) = *src.add(i);
                }
            }
        } else {
            for i in (0..n).rev() {
                unsafe {
                    *dst.add(i) = *src.add(i);
                }
            }
        }
        dst
    }
    pub unsafe fn memchr(s: *const u8, c: i32, n: usize) -> *const u8 {
        let target = c as u8;
        for i in 0..n {
            if unsafe { *s.add(i) } == target {
                return unsafe { s.add(i) };
            }
        }
        ptr::null()
    }
    pub(super) use super::{pure_memrchr as memrchr, pure_strchrnul as strchrnul};
    pub unsafe fn strcmp(lhs: *const u8, rhs: *const u8) -> i32 {
        let mut i = 0;
        loop {
            let (a, b) = unsafe { (*lhs.add(i), *rhs.add(i)) };
            if a != b || a == 0 {
                return i32::from(a) - i32::from(b);
            }
            i += 1;
        }
    }
    pub unsafe fn strncmp(lhs: *const u8, rhs: *const u8, n: usize) -> i32 {
        for i in 0..n {
            let (a, b) = unsafe { (*lhs.add(i), *rhs.add(i)) };
            if a != b || a == 0 {
                return i32::from(a) - i32::from(b);
            }
        }
        0
    }
    pub unsafe fn strnlen(s: *const u8, maxlen: usize) -> usize {
        for i in 0..maxlen {
            if unsafe { *s.add(i) } == 0 {
                return i;
            }
        }
        maxlen
    }
}

const CANARY: u8 = 0xA5;

fn assert_canary_write(
    dst_fast: &mut [u8],
    dst_ref: &mut [u8],
    da: usize,
    write_len: usize,
    context: core::fmt::Arguments<'_>,
    mut run_fast: impl FnMut(*mut u8) -> *mut u8,
    mut run_ref: impl FnMut(*mut u8),
) {
    const GUARD: usize = 16;
    let total = GUARD + da + write_len + GUARD;
    dst_fast[..total].fill(CANARY);
    dst_ref[..total].fill(CANARY);

    let df = unsafe { dst_fast.as_mut_ptr().add(GUARD + da) };
    let dr = unsafe { dst_ref.as_mut_ptr().add(GUARD + da) };

    assert_eq!(run_fast(df), df, "{context} return value mismatch");
    run_ref(dr);

    assert_eq!(dst_fast[..total], dst_ref[..total], "{context}");
}

/// Lengths covering every branch boundary (0..=300 exhaustively + key medium/large tiers).
fn test_lengths() -> Vec<usize> {
    if cfg!(miri) {
        return vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129];
    }
    let mut v: Vec<usize> = (0..=300).collect();
    v.extend_from_slice(&[
        320, 383, 384, 385, 511, 512, 513, 767, 768, 769, 1023, 1024, 1025, 2047, 2048, 4095, 4096,
        4097,
    ]);
    v
}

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

#[test]
fn test_memcpy_boundaries_and_alignments() {
    let mut src_buf = vec![0u8; 4300];
    for (i, b) in src_buf.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131) ^ (i >> 3) ^ 0x5A) & 0xFF) as u8;
    }
    let mut dst_fast = vec![CANARY; 4300];
    let mut dst_ref = vec![CANARY; 4300];

    // Zero-length must not touch pointers (including dangling/non-null sentinel).
    unsafe {
        let p = core::ptr::without_provenance_mut::<u8>(0x1000);
        assert_eq!(faststrings::memcpy(p, p.cast_const(), 0), p);
    }

    let alignments: &[usize] = if cfg!(miri) {
        &[0, 1, 7]
    } else {
        &[0, 1, 3, 7, 8, 15, 16, 31]
    };
    for &len in &test_lengths() {
        let align_slice = if len <= 140 {
            alignments
        } else {
            &[0, 1, 7, 15][..]
        };
        for &sa in align_slice {
            for &da in align_slice {
                let s = unsafe { src_buf.as_ptr().add(sa) };
                assert_canary_write(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    len,
                    format_args!("memcpy mismatch at len={len} sa={sa} da={da}"),
                    |df| unsafe { faststrings::memcpy(df, s, len) },
                    |dr| unsafe {
                        ref_impl::memcpy(dr, s, len);
                    },
                );
            }
        }
    }
}

#[test]
fn test_memset_boundaries_and_alignments() {
    let mut dst_fast = vec![CANARY; 4300];
    let mut dst_ref = vec![CANARY; 4300];

    // Zero-length must not dereference.
    unsafe {
        let p = core::ptr::without_provenance_mut::<u8>(0x1000);
        assert_eq!(faststrings::memset(p, 0x42, 0), p);
    }

    let fill_vals = [0i32, 0x01, 0x7F, 0x80, 0xFF, 0x1234_56AB];
    let alignments: &[usize] = if cfg!(miri) {
        &[0, 1, 7]
    } else {
        &[0, 1, 3, 7, 8, 15, 16, 31]
    };
    for &len in &test_lengths() {
        let align_slice = if len <= 140 {
            alignments
        } else {
            &[0, 1, 15, 31][..]
        };
        for &da in align_slice {
            let val = fill_vals[(len + da) % fill_vals.len()];
            assert_canary_write(
                &mut dst_fast,
                &mut dst_ref,
                da,
                len,
                format_args!("memset mismatch at len={len} da={da} val={val:#x}"),
                |df| unsafe { faststrings::memset(df, val, len) },
                |dr| unsafe {
                    ref_impl::memset(dr, val, len);
                },
            );
        }
    }
}

#[test]
fn test_memcmp_boundaries_signs_and_high_bits() {
    let mut a = vec![0u8; 4300];
    let mut b = vec![0u8; 4300];
    for i in 0..a.len() {
        let v = ((i.wrapping_mul(73) + 19) & 0xFF) as u8;
        a[i] = v;
        b[i] = v;
    }

    // Zero-length must not dereference.
    unsafe {
        let p = core::ptr::without_provenance::<u8>(0x1000);
        assert_eq!(faststrings::memcmp(p, p, 0), 0);
    }

    // Test unsigned comparison semantics (0x7F < 0x80 < 0xFF).
    let x = [0x7Fu8; 32];
    let y = [0x80u8; 32];
    for len in 1..=32 {
        assert!(unsafe { faststrings::memcmp(x.as_ptr(), y.as_ptr(), len) } < 0);
        assert!(unsafe { faststrings::memcmp(y.as_ptr(), x.as_ptr(), len) } > 0);
    }

    let mut positions = Vec::with_capacity(18);
    for &len in &test_lengths() {
        positions.clear();
        if len > 0 {
            positions.push(0);
            positions.push(len - 1);
            if len > 2 {
                positions.push(1);
                positions.push(len / 2);
                positions.push(len - 2);
            }
            for &pos in &[7, 8, 15, 16, 31, 32, 47, 48, 63, 64, 95, 127, 128] {
                if pos < len {
                    positions.push(pos);
                }
            }
            positions.sort_unstable();
            positions.dedup();
        }

        let aligns: &[usize] = if cfg!(miri) {
            &[0, 3]
        } else if len <= 140 {
            &[0, 1, 7, 15]
        } else {
            &[0, 3]
        };
        for &al in aligns {
            let pa = unsafe { a.as_ptr().add(al) };
            let pb = unsafe { b.as_ptr().add(al) };

            // Equal case.
            assert_eq!(
                unsafe { faststrings::memcmp(pa, pb, len) },
                0,
                "equal len={len} al={al}"
            );

            for &pos in &positions {
                let orig = b[al + pos];
                for &delta in &[1u8, 0x80u8, 0xFFu8] {
                    let cand = orig.wrapping_add(delta);
                    b[al + pos] = cand;
                    let pb = unsafe { b.as_ptr().add(al) };
                    let got = unsafe { faststrings::memcmp(pa, pb, len) }.signum();
                    let want = unsafe { ref_impl::memcmp(pa, pb, len) }.signum();
                    assert_eq!(
                        got, want,
                        "memcmp sign mismatch len={len} al={al} pos={pos} a={orig:#x} b={cand:#x}"
                    );
                }
                b[al + pos] = orig;
            }
        }
    }
}

#[test]
fn test_memcmp_cross_align() {
    let mut a = vec![0u8; 4300];
    let mut b = vec![0u8; 4300];
    for i in 0..a.len() {
        let v = ((i.wrapping_mul(97) ^ 0x3D) & 0xFF) as u8;
        a[i] = v;
        b[i] = v;
    }

    let align_pairs: &[(usize, usize)] = if cfg!(miri) {
        &[(0, 1), (7, 15)]
    } else {
        &[(0, 1), (1, 0), (0, 7), (7, 15), (15, 31), (3, 29), (17, 63)]
    };
    let lengths: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 3, 7, 8, 15, 16, 24, 32, 64, 129]
    } else {
        &[
            0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 23, 24, 25, 31, 32, 33, 48, 63, 64, 65, 95, 96, 97,
            127, 128, 129, 160, 191, 192, 193, 224, 255, 256, 257, 288, 320, 384, 511, 512, 513,
            768, 1024, 2048, 4096,
        ]
    };

    for &(al_a, al_b) in align_pairs {
        for &len in lengths {
            b[al_b..al_b + len].copy_from_slice(&a[al_a..al_a + len]);
            let pa = unsafe { a.as_ptr().add(al_a) };
            let pb = unsafe { b.as_ptr().add(al_b) };
            assert_eq!(
                unsafe { faststrings::memcmp(pa, pb, len) },
                0,
                "cross-align equal len={len} al_a={al_a} al_b={al_b}"
            );
            if len == 0 {
                continue;
            }
            for &pos in &[
                0,
                1,
                7,
                8,
                15,
                16,
                23,
                24,
                31,
                32,
                63,
                64,
                95,
                127,
                128,
                191,
                224,
                255,
                256,
                len / 2,
                len - 1,
            ] {
                if pos >= len {
                    continue;
                }
                let orig = b[al_b + pos];
                b[al_b + pos] = orig ^ 0x80;
                let pb = unsafe { b.as_ptr().add(al_b) };
                let got = unsafe { faststrings::memcmp(pa, pb, len) }.signum();
                let want = unsafe { ref_impl::memcmp(pa, pb, len) }.signum();
                assert_eq!(
                    got, want,
                    "cross-align diff len={len} al_a={al_a} al_b={al_b} pos={pos}"
                );
                b[al_b + pos] = orig;
            }
        }
    }
}

#[test]
fn test_memcmp_multi_diff_leftmost_order() {
    // Simultaneous two-byte opposite-sign diffs: verify strict leftmost-byte ordering
    // across every overlapping load, vector lane, and fused remainder resolver.
    let mut a = vec![0x7Fu8; 1100];
    let mut b = vec![0x7Fu8; 1100];
    let multi_lens: &[usize] = if cfg!(miri) {
        &[2, 3, 7, 8, 16, 24, 32, 65, 129]
    } else {
        &[
            2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33, 48, 63, 64, 65, 96, 127,
            128, 129, 160, 192, 224, 255, 256, 257, 287, 288, 320, 352, 384, 416, 480, 512, 544,
            640, 768, 1024,
        ]
    };
    let mut pts = Vec::with_capacity(24);
    for &len in multi_lens {
        pts.clear();
        for &p in &[
            0,
            1,
            3,
            7,
            8,
            15,
            16,
            23,
            24,
            31,
            32,
            47,
            48,
            63,
            64,
            95,
            96,
            127,
            128,
            159,
            160,
            191,
            192,
            223,
            224,
            255,
            256,
            287,
            288,
            319,
            384,
            511,
            512,
            len / 2,
            len - 2,
            len - 1,
        ] {
            if p < len {
                pts.push(p);
            }
        }
        pts.sort_unstable();
        pts.dedup();

        let (al_a, al_b) = (3usize, 11usize);
        a[al_a..al_a + len].fill(0x7F);
        b[al_b..al_b + len].fill(0x7F);
        for (idx1, &p1) in pts.iter().enumerate() {
            for &p2 in &pts[idx1 + 1..] {
                // `p1 < p2`: `p1` MUST dominate `p2` regardless of opposite sign at `p2`.
                for &(b1, b2) in &[(0x80u8, 0x00u8), (0x00u8, 0xFFu8)] {
                    b[al_b + p1] = b1;
                    b[al_b + p2] = b2;
                    let pa = unsafe { a.as_ptr().add(al_a) };
                    let pb = unsafe { b.as_ptr().add(al_b) };
                    let got = unsafe { faststrings::memcmp(pa, pb, len) }.signum();
                    let want = unsafe { ref_impl::memcmp(pa, pb, len) }.signum();
                    assert_eq!(
                        got, want,
                        "multi-diff order bug len={len} p1={p1}({b1:#x}) p2={p2}({b2:#x})"
                    );
                }
                b[al_b + p1] = 0x7F;
                b[al_b + p2] = 0x7F;
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_strlen_strnlen_strchr_strchrnul_strrchr_strcpy_exhaustive() {
    unsafe {
        let p = core::ptr::without_provenance::<u8>(0x1000);
        assert_eq!(faststrings::strnlen(p, 0), 0);
    }

    let mut buf = vec![0u8; 4300];
    let mut dst_fast = vec![CANARY; 4300];
    let mut dst_ref = vec![CANARY; 4300];

    let alignments: &[usize] = if cfg!(miri) {
        &[0, 1, 15]
    } else {
        &[0, 1, 2, 7, 8, 15, 16, 31, 32, 63]
    };
    for &len in &test_lengths() {
        let aligns = if len <= 140 {
            alignments
        } else {
            &[0, 1, 5, 15, 31, 63][..]
        };
        for &al in aligns {
            for i in 0..len {
                let v = match i % 17 {
                    0 => b'/',
                    5 => 0x80,
                    9 => 0xFF,
                    13 => 0x01,
                    _ => b'a' + (i % 26) as u8,
                };
                buf[al + i] = v;
            }
            buf[al + len] = 0;
            // Decoy matching bytes AFTER the NUL terminator.
            for j in 1..=64 {
                buf[al + len + j] = if j % 2 == 0 { b'/' } else { 0xFF };
            }

            let s = unsafe { buf.as_ptr().add(al) };

            // 1. strlen & strnlen
            let got_len = unsafe { faststrings::strlen(s) };
            let ref_len = unsafe { ref_impl::strlen(s) };
            assert_eq!(got_len, len, "strlen mismatch len={len} al={al}");
            assert_eq!(got_len, ref_len);

            for &maxlen in &[
                0,
                1,
                len.saturating_sub(1),
                len,
                len + 1,
                31,
                32,
                33,
                63,
                64,
                65,
                127,
                128,
                129,
                191,
                192,
                193,
                256,
                usize::MAX,
            ] {
                assert_eq!(
                    unsafe { faststrings::strnlen(s, maxlen) },
                    unsafe { ref_impl::strnlen(s, maxlen) },
                    "strnlen mismatch len={len} al={al} maxlen={maxlen}"
                );
            }

            // 2. strchr, strchrnul & strrchr across NUL, frequent, high-bit, first/last, miss, and high-i32 bits.
            let needles: [i32; 8] = [
                0,
                i32::from(b'/'),
                0x80,
                0xFF,
                i32::from(b'Z'),
                0x1200 | i32::from(b'/'),
                if len > 0 {
                    i32::from(buf[al])
                } else {
                    i32::from(b'a')
                },
                if len > 0 {
                    i32::from(buf[al + len - 1])
                } else {
                    i32::from(b'b')
                },
            ];
            for &c in &needles {
                let got_chr = unsafe { faststrings::strchr(s, c) };
                let ref_chr = unsafe { ref_impl::strchr(s, c) };
                assert_eq!(
                    got_chr, ref_chr,
                    "strchr mismatch len={len} al={al} c={c:#x}"
                );

                let got_nul = unsafe { faststrings::strchrnul(s, c) };
                let ref_nul = unsafe { ref_impl::strchrnul(s, c) };
                assert_eq!(
                    got_nul, ref_nul,
                    "strchrnul mismatch len={len} al={al} c={c:#x}"
                );

                let got_rchr = unsafe { faststrings::strrchr(s, c) };
                let ref_rchr = unsafe { ref_impl::strrchr(s, c) };
                assert_eq!(
                    got_rchr, ref_rchr,
                    "strrchr mismatch len={len} al={al} c={c:#x}"
                );
            }

            // 3. strcpy — verify exact bytes AND that zero bytes past `dst + len + 1` are overwritten.
            let da = al & 15;
            assert_canary_write(
                &mut dst_fast,
                &mut dst_ref,
                da,
                len + 1,
                format_args!("strcpy mismatch/overwrite len={len} al={al} da={da}"),
                |df| unsafe { faststrings::strcpy(df, s) },
                |dr| unsafe {
                    ref_impl::strcpy(dr, s);
                },
            );
        }
    }
}

#[test]
fn test_strchr_and_strrchr_single_occurrence_every_position() {
    let mut buf = [b'x'; 450];
    let lens: &[usize] = if cfg!(miri) {
        &[1, 7, 15, 16, 17, 32]
    } else {
        &[
            1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 128, 191, 192, 193, 255, 256, 257, 320,
        ]
    };
    let aligns: &[usize] = if cfg!(miri) {
        &[0, 1, 15]
    } else {
        &[0, 1, 15, 31, 63]
    };
    for &len in lens {
        for &al in aligns {
            buf[al..al + len].fill(b'x');
            buf[al + len] = 0;
            buf[al + len + 1..al + len + 65].fill(b'Q');
            let s = unsafe { buf.as_ptr().add(al) };

            assert!(unsafe { faststrings::strchr(s, i32::from(b'Q')) }.is_null());
            assert!(unsafe { faststrings::strrchr(s, i32::from(b'Q')) }.is_null());

            for pos in 0..len {
                buf[al + pos] = b'Q';
                let s = unsafe { buf.as_ptr().add(al) };
                let expect = unsafe { s.add(pos) };
                assert_eq!(
                    unsafe { faststrings::strchr(s, i32::from(b'Q')) },
                    expect,
                    "strchr single pos={pos} len={len} al={al}"
                );
                assert_eq!(
                    unsafe { faststrings::strrchr(s, i32::from(b'Q')) },
                    expect,
                    "strrchr single pos={pos} len={len} al={al}"
                );
                buf[al + pos] = b'x';
            }
        }
    }
}

#[test]
fn test_strchr_strrchr_multi_occurrence_and_state_transitions() {
    let mut buf = vec![b'a'; 700];
    let lengths: &[usize] = if cfg!(miri) {
        &[20, 48, 96]
    } else {
        &[20, 48, 80, 130, 192, 224, 260, 384, 520]
    };
    let aligns: &[usize] = if cfg!(miri) { &[0, 7] } else { &[0, 5, 31, 63] };

    for &len in lengths {
        for &al in aligns {
            buf[al..al + len].fill(b'a');
            buf[al + len] = 0;
            buf[al + len + 1..al + len + 65].fill(b'/');

            // Candidate positions spanning Tier 1 (0..31), Tier 2 (32..63), Tier 2.5 (64..191),
            // and Tier 3 (192..520) so State 1 -> State 2 and State 2 best-block updates are hit.
            let spots: Vec<usize> = [
                0,
                15,
                31,
                32,
                63,
                64,
                96,
                127,
                128,
                191,
                192,
                255,
                256,
                384,
                len - 1,
            ]
            .into_iter()
            .filter(|&p| p < len)
            .collect();

            for (i, &p1) in spots.iter().enumerate() {
                for &p2 in &spots[i + 1..] {
                    buf[al + p1] = b'/';
                    buf[al + p2] = b'/';
                    let s = unsafe { buf.as_ptr().add(al) };
                    assert_eq!(
                        unsafe { faststrings::strchr(s, i32::from(b'/')) },
                        unsafe { s.add(p1) },
                        "strchr multi len={len} al={al} p1={p1} p2={p2}"
                    );
                    assert_eq!(
                        unsafe { faststrings::strrchr(s, i32::from(b'/')) },
                        unsafe { s.add(p2) },
                        "strrchr multi len={len} al={al} p1={p1} p2={p2}"
                    );
                    buf[al + p1] = b'a';
                    buf[al + p2] = b'a';
                }
            }
        }
    }
}

fn sample_rand_len(rng: &mut Rng, iter: usize) -> usize {
    if cfg!(miri) {
        return match iter % 3 {
            0 => rng.range(0, 32),
            1 => rng.range(33, 96),
            _ => rng.range(97, 256),
        };
    }
    match iter % 5 {
        0 => rng.range(0, 32),
        1 => rng.range(33, 128),
        2 => rng.range(129, 320),
        3 => rng.range(321, 1024),
        _ => rng.range(0, 4096),
    }
}

#[test]
fn test_randomized_differential_all_functions() {
    let mut rng = Rng::new(0xC0FF_EE12_3456_789A);
    let mut src = vec![0u8; 4300];
    let mut alt = vec![0u8; 4300];
    let mut dst_fast = vec![CANARY; 4300];
    let mut dst_ref = vec![CANARY; 4300];

    let iters = if cfg!(miri) { 25 } else { 2_000 };
    for iter in 0..iters {
        let len = sample_rand_len(&mut rng, iter);
        let sa = rng.range(0, 64);
        let da = rng.range(0, 64);

        // Fill `src[sa..sa+len]` with arbitrary non-zero bytes for string ops + general bytes.
        for i in 0..len {
            let b = (rng.next_u64() & 0xFF) as u8;
            src[sa + i] = b;
        }

        // 1. memcpy
        let s_ptr = unsafe { src.as_ptr().add(sa) };
        assert_canary_write(
            &mut dst_fast,
            &mut dst_ref,
            da,
            len,
            format_args!("rand memcpy iter={iter} len={len} sa={sa} da={da}"),
            |df| unsafe { faststrings::memcpy(df, s_ptr, len) },
            |dr| unsafe {
                ref_impl::memcpy(dr, s_ptr, len);
            },
        );

        // 2. memset (including high i32 bits that must be truncated to u8)
        let fill_c = (rng.next_u64() & 0xFFFF_FFFF) as i32;
        assert_canary_write(
            &mut dst_fast,
            &mut dst_ref,
            da,
            len,
            format_args!("rand memset iter={iter} len={len} da={da} c={fill_c:#x}"),
            |df| unsafe { faststrings::memset(df, fill_c, len) },
            |dr| unsafe {
                ref_impl::memset(dr, fill_c, len);
            },
        );

        // 3. memcmp (equal, 1 diff, or 2-3 simultaneous random diffs across independent alignments)
        alt[da..da + len].copy_from_slice(&src[sa..sa + len]);
        if len > 0 && iter % 3 != 0 {
            let diffs = rng.range(1, 3);
            for _ in 0..diffs {
                let p = rng.range(0, len - 1);
                alt[da + p] = alt[da + p].wrapping_add(rng.range(1, 255) as u8);
            }
        }
        let a_ptr = unsafe { src.as_ptr().add(sa) };
        let b_ptr = unsafe { alt.as_ptr().add(da) };
        assert_eq!(
            unsafe { faststrings::memcmp(a_ptr, b_ptr, len) }.signum(),
            unsafe { ref_impl::memcmp(a_ptr, b_ptr, len) }.signum(),
            "rand memcmp iter={iter} len={len} sa={sa} da={da}"
        );

        // 4. NUL-terminated string ops: scrub interior NULs, place NUL at `len`, add post-NUL decoys.
        for i in 0..len {
            if src[sa + i] == 0 {
                src[sa + i] = 1;
            }
        }
        src[sa + len] = 0;
        let needle_u8 = (rng.next_u64() & 0xFF) as u8;
        for j in 1..=64 {
            src[sa + len + j] = if j % 2 == 0 { needle_u8 } else { 0xFF };
        }
        let s_ptr = unsafe { src.as_ptr().add(sa) };

        assert_eq!(
            unsafe { faststrings::strlen(s_ptr) },
            unsafe { ref_impl::strlen(s_ptr) },
            "rand strlen iter={iter} len={len} sa={sa}"
        );

        let needle_c = ((rng.next_u64() as i32) & !0xFF) | i32::from(needle_u8);
        assert_eq!(
            unsafe { faststrings::strchr(s_ptr, needle_c) },
            unsafe { ref_impl::strchr(s_ptr, needle_c) },
            "rand strchr iter={iter} len={len} sa={sa} c={needle_c:#x}"
        );
        assert_eq!(
            unsafe { faststrings::strrchr(s_ptr, needle_c) },
            unsafe { ref_impl::strrchr(s_ptr, needle_c) },
            "rand strrchr iter={iter} len={len} sa={sa} c={needle_c:#x}"
        );

        assert_canary_write(
            &mut dst_fast,
            &mut dst_ref,
            da,
            len + 1,
            format_args!("rand strcpy iter={iter} len={len} sa={sa} da={da}"),
            |df| unsafe { faststrings::strcpy(df, s_ptr) },
            |dr| unsafe {
                ref_impl::strcpy(dr, s_ptr);
            },
        );
    }
}

#[test]
fn test_strrchr_swar_borrow_regression() {
    let mut buf = [0u8; 48];
    for pos in 0..32 {
        for &target in &[0x01u8, 0x02, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF] {
            buf.fill(b'a');
            buf[pos] = target;
            buf[pos + 1] = target ^ 1;
            buf[pos + 2] = 0;
            let s = buf.as_ptr();
            let got = unsafe { faststrings::strrchr(s, i32::from(target)) };
            let want = unsafe { s.add(pos) };
            assert_eq!(
                got, want,
                "borrow false positive at pos={pos} target={target:#x}"
            );

            buf[pos + 1] = 0;
            let s = buf.as_ptr();
            let want = unsafe { s.add(pos) };
            let got2 = unsafe { faststrings::strrchr(s, i32::from(target)) };
            assert_eq!(
                got2, want,
                "borrow before NUL at pos={pos} target={target:#x}"
            );
        }
    }
}

#[test]
fn test_safe_helpers() {
    let src = b"hello faststrings world!";
    let mut dst = [0u8; 24];
    faststrings::copy_bytes(&mut dst, src);
    assert_eq!(&dst, src);

    faststrings::fill_bytes(&mut dst, 0x5A);
    assert_eq!(dst, [0x5A; 24]);

    assert_eq!(faststrings::compare_bytes(b"abc", b"abc"), Ordering::Equal);
    assert_eq!(faststrings::compare_bytes(b"abc", b"abd"), Ordering::Less);
    assert_eq!(faststrings::compare_bytes(b"ab", b"abc"), Ordering::Less);
    assert_eq!(
        faststrings::compare_bytes(b"abd", b"abc"),
        Ordering::Greater
    );

    let cs: &CStr = c"path/to/faststrings/file.rs";
    assert_eq!(faststrings::cstr_len(cs), 27);
    assert_eq!(faststrings::cstr_find_byte(cs, b'/'), Some(4));
    assert_eq!(faststrings::cstr_rfind_byte(cs, b'/'), Some(19));
    assert_eq!(faststrings::cstr_find_byte(cs, 0), Some(27));
    assert_eq!(faststrings::cstr_rfind_byte(cs, 0), Some(27));
    assert_eq!(faststrings::cstr_find_byte(cs, b'?'), None);
    assert_eq!(faststrings::cstr_rfind_byte(cs, b'?'), None);

    let mut ov = *b"0123456789abcdef";
    faststrings::copy_within_bytes(&mut ov, 0, 3, 10);
    assert_eq!(&ov[..13], b"0120123456789");
    faststrings::copy_within_bytes(&mut ov, 3, 0, 10);
    assert_eq!(&ov[..10], b"0123456789");

    assert_eq!(faststrings::find_byte(b"a/b/c", b'/'), Some(1));
    assert_eq!(faststrings::find_byte(b"a/b/c", b'?'), None);
    assert_eq!(faststrings::rfind_byte(b"a/b/c", b'/'), Some(3));
    assert_eq!(faststrings::rfind_byte(b"a/b/c", b'?'), None);
    assert_eq!(faststrings::cstr_compare(c"abc", c"abc"), Ordering::Equal);
    assert_eq!(faststrings::cstr_compare(c"abc", c"abd"), Ordering::Less);
    assert_eq!(
        faststrings::cstr_compare_n(c"abc", c"abd", 2),
        Ordering::Equal
    );
    assert_eq!(
        faststrings::cstr_compare_n(c"abc", c"abd", 3),
        Ordering::Less
    );
    assert_eq!(faststrings::cstr_len_bounded(cs, 100), 27);
    assert_eq!(faststrings::cstr_len_bounded(cs, 10), 10);
    assert_eq!(faststrings::cstr_find_byte_or_end(cs, b'/'), 4);
    assert_eq!(faststrings::cstr_find_byte_or_end(cs, b'?'), 27);
}

#[test]
fn test_memmove_overlaps_boundaries_and_alignments() {
    // Zero-length must not touch pointers (including dangling/non-null sentinel).
    unsafe {
        let p = core::ptr::without_provenance_mut::<u8>(0x1000);
        assert_eq!(faststrings::memmove(p, p.cast_const(), 0), p);
    }

    let mut buf_fast = vec![CANARY; 9000];
    let mut buf_ref = vec![CANARY; 9000];
    let lengths: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 65, 129, 257]
    } else {
        let mut v: Vec<usize> = (0..=300).collect();
        v.extend_from_slice(&[320, 384, 511, 512, 513, 1023, 1024, 1025, 2048, 4096]);
        v
    };
    let shifts: &[isize] = if cfg!(miri) {
        &[0, 1, -1, 7, -7, 33, -33]
    } else {
        &[
            0, 1, -1, 3, -3, 7, -7, 15, -15, 16, -16, 31, -31, 32, -32, 63, -63, 64, -64, 127,
            -127, 128, -128, 256, -256,
        ]
    };

    let base = 4200usize;
    let pattern: Vec<u8> = (0..4096usize)
        .map(|i| ((i.wrapping_mul(131) ^ (i >> 2) ^ 0x5A) & 0xFF) as u8)
        .collect();

    for &len in &lengths {
        let al_list: &[usize] = if cfg!(miri) || len > 300 {
            &[0, 5]
        } else {
            &[0, 1, 15, 31]
        };
        for &al in al_list {
            let src_off = base + al;
            for &shift in shifts {
                let dst_off = src_off.wrapping_add_signed(shift);
                let lo = src_off.min(dst_off) - 16;
                let hi = src_off.max(dst_off) + len + 16;
                buf_fast[lo..hi].fill(CANARY);
                buf_fast[src_off..src_off + len].copy_from_slice(&pattern[..len]);
                buf_ref[lo..hi].copy_from_slice(&buf_fast[lo..hi]);

                let ret = unsafe {
                    faststrings::memmove(
                        buf_fast.as_mut_ptr().add(dst_off),
                        buf_fast.as_ptr().add(src_off),
                        len,
                    )
                };
                assert_eq!(ret, unsafe { buf_fast.as_mut_ptr().add(dst_off) });
                unsafe {
                    ref_impl::memmove(
                        buf_ref.as_mut_ptr().add(dst_off),
                        buf_ref.as_ptr().add(src_off),
                        len,
                    );
                }
                assert_eq!(
                    buf_fast[lo..hi],
                    buf_ref[lo..hi],
                    "memmove mismatch len={len} al={al} shift={shift}"
                );
            }
        }
    }
}

#[test]
fn test_memchr_and_memrchr_exhaustive() {
    unsafe {
        let p = core::ptr::without_provenance::<u8>(0x1000);
        assert!(faststrings::memchr(p, i32::from(b'a'), 0).is_null());
        assert!(faststrings::memrchr(p, i32::from(b'a'), 0).is_null());
    }

    let mut buf = vec![0u8; 4400];
    let aligns: &[usize] = if cfg!(miri) {
        &[0, 1, 15]
    } else {
        &[0, 1, 7, 15, 16, 31, 32, 63]
    };

    for &len in &test_lengths() {
        let al_slice = if len <= 140 { aligns } else { &[0, 5, 31][..] };
        for &al in al_slice {
            let start = 64 + al;
            // Place decoy matches immediately BEFORE and AFTER `[start, start + len)`.
            buf[start - 32..start].fill(b'/');
            buf[start + len..start + len + 32].fill(b'/');
            for i in 0..len {
                buf[start + i] = match i % 23 {
                    0 => 0x00,
                    4 => b'/',
                    9 => 0x80,
                    15 => 0xFF,
                    _ => b'a' + (i % 26) as u8,
                };
            }
            let s = unsafe { buf.as_ptr().add(start) };
            for &c in &[
                0i32,
                i32::from(b'/'),
                0x80,
                0xFF,
                i32::from(b'Z'),
                0x1200 | i32::from(b'/'),
            ] {
                assert_eq!(
                    unsafe { faststrings::memchr(s, c, len) },
                    unsafe { ref_impl::memchr(s, c, len) },
                    "memchr mismatch len={len} al={al} c={c:#x}"
                );
                assert_eq!(
                    unsafe { faststrings::memrchr(s, c, len) },
                    unsafe { ref_impl::memrchr(s, c, len) },
                    "memrchr mismatch len={len} al={al} c={c:#x}"
                );
            }
        }
    }

    // Single-occurrence every position (with decoys on both sides) up to 320B.
    let single_lens: &[usize] = if cfg!(miri) {
        &[1, 3, 7, 8, 15, 16, 31, 32]
    } else {
        &[
            1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 192, 256, 320,
        ]
    };
    for &len in single_lens {
        for &al in &[0usize, 5, 31] {
            let start = 64 + al;
            buf[start - 32..start].fill(b'Q');
            buf[start..start + len].fill(b'x');
            buf[start + len..start + len + 32].fill(b'Q');
            let s = unsafe { buf.as_ptr().add(start) };
            assert!(unsafe { faststrings::memchr(s, i32::from(b'Q'), len) }.is_null());
            assert!(unsafe { faststrings::memrchr(s, i32::from(b'Q'), len) }.is_null());
            for pos in 0..len {
                buf[start + pos] = b'Q';
                let s = unsafe { buf.as_ptr().add(start) };
                let expect = unsafe { s.add(pos) };
                assert_eq!(
                    unsafe { faststrings::memchr(s, i32::from(b'Q'), len) },
                    expect,
                    "memchr single pos={pos} len={len} al={al}"
                );
                // C11 §7.24.5.1: `n` may exceed allocation (including `usize::MAX`) when `c` is present.
                for &huge_n in &[len + 64, isize::MAX as usize, usize::MAX] {
                    assert_eq!(
                        unsafe { faststrings::memchr(s, i32::from(b'Q'), huge_n) },
                        expect,
                        "memchr huge_n={huge_n} pos={pos} len={len} al={al}"
                    );
                }
                assert_eq!(
                    unsafe { faststrings::memrchr(s, i32::from(b'Q'), len) },
                    expect,
                    "memrchr single pos={pos} len={len} al={al}"
                );
                buf[start + pos] = b'x';
            }
        }
    }
}

#[test]
fn test_strcmp_and_strncmp_exhaustive() {
    unsafe {
        let p = core::ptr::without_provenance::<u8>(0x1000);
        assert_eq!(faststrings::strncmp(p, p, 0), 0);
    }

    // Unsigned byte ordering (0x7F < 0x80 < 0xFF) and prefix ordering.
    assert!(unsafe { faststrings::strcmp(c"a\x7f".as_ptr().cast(), c"a\x80".as_ptr().cast()) } < 0);
    assert!(unsafe { faststrings::strcmp(c"a\x80".as_ptr().cast(), c"a\x7f".as_ptr().cast()) } > 0);
    assert!(unsafe { faststrings::strcmp(c"abc".as_ptr().cast(), c"abcd".as_ptr().cast()) } < 0);
    assert!(unsafe { faststrings::strcmp(c"abcd".as_ptr().cast(), c"abc".as_ptr().cast()) } > 0);

    let mut a = vec![0u8; 4400];
    let mut b = vec![0u8; 4400];
    let align_pairs: &[(usize, usize)] = if cfg!(miri) {
        &[(0, 0), (1, 7)]
    } else {
        &[(0, 0), (0, 1), (1, 0), (7, 15), (15, 31), (3, 29)]
    };

    for &len in &test_lengths() {
        let pairs = if len <= 140 {
            align_pairs
        } else {
            &[(0, 0), (3, 29)][..]
        };
        for &(al_a, al_b) in pairs {
            for i in 0..len {
                let v = b'a' + (i % 26) as u8;
                a[al_a + i] = v;
                b[al_b + i] = v;
            }
            a[al_a + len] = 0;
            b[al_b + len] = 0;
            // Differing decoy bytes AFTER the NUL terminator must be ignored.
            a[al_a + len + 1..al_a + len + 33].fill(0x11);
            b[al_b + len + 1..al_b + len + 33].fill(0xEE);

            let pa = unsafe { a.as_ptr().add(al_a) };
            let pb = unsafe { b.as_ptr().add(al_b) };
            assert_eq!(unsafe { faststrings::strcmp(pa, pb) }, 0);
            for &bound in &[0, 1, len / 2, len, len + 1, len + 64, usize::MAX] {
                assert_eq!(unsafe { faststrings::strncmp(pa, pb, bound) }, 0);
            }

            if len == 0 {
                continue;
            }
            for &pos in &[0, 1, 15, 31, 32, 63, 64, 127, 128, len / 2, len - 1] {
                if pos >= len {
                    continue;
                }
                let orig = b[al_b + pos];
                for &cand in &[0u8, orig.wrapping_add(1), 0x80u8, 0xFFu8] {
                    if cand == orig {
                        continue;
                    }
                    b[al_b + pos] = cand;
                    let pb = unsafe { b.as_ptr().add(al_b) };
                    assert_eq!(
                        unsafe { faststrings::strcmp(pa, pb) }.signum(),
                        unsafe { ref_impl::strcmp(pa, pb) }.signum(),
                        "strcmp diff len={len} al=({al_a},{al_b}) pos={pos} cand={cand:#x}"
                    );
                    for &bound in &[pos, pos + 1, len, len + 32, usize::MAX] {
                        assert_eq!(
                            unsafe { faststrings::strncmp(pa, pb, bound) }.signum(),
                            unsafe { ref_impl::strncmp(pa, pb, bound) }.signum(),
                            "strncmp diff len={len} al=({al_a},{al_b}) pos={pos} bound={bound}"
                        );
                    }
                }
                b[al_b + pos] = orig;
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
mod guard_pages {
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
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn sysconf(name: c_int) -> isize;
    }

    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANON: c_int = 0x20;
    #[cfg(target_os = "macos")]
    const MAP_ANON: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;

    /// Owns a 5-page mapping `[PROT_NONE left] [RW] [RW] [RW] [PROT_NONE right]` and
    /// unmaps it on drop (including on test failure unwind). Having 3 RW pages (`>= 12 KiB`)
    /// keeps flush-left and flush-right regions completely disjoint through `len = 4096`.
    pub(super) struct GuardPages {
        base: *mut c_void,
        total: usize,
        pub(super) page: usize,
    }

    impl GuardPages {
        pub(super) fn new() -> Self {
            let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
            assert!(page >= 4096 && page.is_power_of_two());
            let total = page * 5;
            let base = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    total,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };
            assert_ne!(base, usize::MAX as *mut c_void, "mmap failed");
            let guard = Self { base, total, page };
            assert_eq!(
                unsafe { mprotect(guard.base, page, PROT_NONE) },
                0,
                "left mprotect failed"
            );
            assert_eq!(
                unsafe { mprotect(guard.right_guard().cast(), page, PROT_NONE) },
                0,
                "right mprotect failed"
            );
            guard
        }

        pub(super) fn rw_start(&self) -> *mut u8 {
            unsafe { self.base.cast::<u8>().add(self.page) }
        }

        pub(super) fn right_guard(&self) -> *mut u8 {
            unsafe { self.base.cast::<u8>().add(self.page * 4) }
        }
    }

    impl Drop for GuardPages {
        fn drop(&mut self) {
            let rc = unsafe { munmap(self.base, self.total) };
            if !std::thread::panicking() {
                assert_eq!(rc, 0, "munmap failed");
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
unsafe fn check_guard_string(s: *const u8, len: usize, side: &str) {
    assert_eq!(
        unsafe { faststrings::strlen(s) },
        len,
        "{side} guard strlen len={len}"
    );
    for &c in &[
        0i32,
        i32::from(b'/'),
        0xFF,
        0x1200 | i32::from(b'/'),
        i32::from(b'Z'),
    ] {
        assert_eq!(
            unsafe { faststrings::strchr(s, c) },
            unsafe { ref_impl::strchr(s, c) },
            "{side} guard strchr len={len} c={c:#x}"
        );
        assert_eq!(
            unsafe { faststrings::strchrnul(s, c) },
            unsafe { ref_impl::strchrnul(s, c) },
            "{side} guard strchrnul len={len} c={c:#x}"
        );
        assert_eq!(
            unsafe { faststrings::strrchr(s, c) },
            unsafe { ref_impl::strrchr(s, c) },
            "{side} guard strrchr len={len} c={c:#x}"
        );
    }
    for &bound in &[0, 1, len / 2, len, len + 1, len + 64, usize::MAX] {
        assert_eq!(
            unsafe { faststrings::strnlen(s, bound) },
            len.min(bound),
            "{side} guard strnlen len={len} bound={bound}"
        );
    }
    // C11 §7.24.5.1: `memchr` must stop at the terminating NUL without touching a right PROT_NONE
    // guard page even when `bound` extends well past the allocation (including `usize::MAX`).
    for &bound in &[
        len + 1,
        len + 32,
        len + 64,
        len + 256,
        len + 4096,
        isize::MAX as usize,
        usize::MAX,
    ] {
        assert_eq!(
            unsafe { faststrings::memchr(s, 0, bound) },
            unsafe { s.add(len) },
            "{side} guard memchr NUL stop len={len} bound={bound}"
        );
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
fn guard_test_lengths() -> Vec<usize> {
    let mut lens: Vec<usize> = (0..=300).collect();
    lens.extend_from_slice(&[
        320, 383, 384, 385, 511, 512, 513, 768, 1023, 1024, 1025, 2048, 4095, 4096,
    ]);
    lens
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_page_boundary_guard_no_sigsegv() {
    // Two independent 5-page mappings `[PROT_NONE] [RW] [RW] [RW] [PROT_NONE]` so `src`
    // and `dst` can simultaneously touch left and right guard pages without overlapping.
    let src_map = guard_pages::GuardPages::new();
    let dst_map = guard_pages::GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    for &len in &guard_test_lengths() {
        // Fill a flush-right string ending on the exact last mapped byte `s_end - 1`.
        let s_right = unsafe { s_end.sub(len + 1) };
        for i in 0..len {
            let ch = match i % 17 {
                3 => b'/',
                11 => 0xFF,
                _ => b'a' + (i % 26) as u8,
            };
            unsafe {
                *s_right.add(i) = ch;
            }
        }
        unsafe {
            *s_right.add(len) = 0;
            check_guard_string(s_right, len, "right");

            // strcpy: all 4 combinations of (src left/right) x (dst left/right) against PROT_NONE.
            let d_right_str = d_end.sub(len + 1);
            faststrings::strcpy(d_left, s_right);
            assert_eq!(
                faststrings::memcmp(d_left, s_right, len + 1),
                0,
                "guard strcpy R->L len={len}"
            );
            check_guard_string(d_left, len, "left");

            faststrings::strcpy(d_right_str, s_right);
            assert_eq!(
                faststrings::memcmp(d_right_str, s_right, len + 1),
                0,
                "guard strcpy R->R len={len}"
            );

            faststrings::strcpy(s_left, d_left);
            faststrings::strcpy(d_right_str, s_left);
            assert_eq!(
                faststrings::memcmp(d_right_str, s_left, len + 1),
                0,
                "guard strcpy L->R len={len}"
            );

            // strcmp & strncmp on NUL-terminated strings across guard combinations.
            assert_eq!(faststrings::strcmp(s_right, d_right_str), 0);
            assert_eq!(faststrings::strcmp(s_right, d_left), 0);
            assert_eq!(faststrings::strcmp(d_left, s_right), 0);
            assert_eq!(faststrings::strncmp(s_right, d_right_str, usize::MAX), 0);
            assert_eq!(faststrings::strncmp(s_right, d_left, usize::MAX), 0);
            if len > 0 {
                let orig = *d_right_str.add(len - 1);
                *d_right_str.add(len - 1) = orig ^ 0x80;
                assert_eq!(
                    faststrings::strcmp(s_right, d_right_str).signum(),
                    ref_impl::strcmp(s_right, d_right_str).signum()
                );
                assert_eq!(
                    faststrings::strncmp(s_right, d_right_str, len).signum(),
                    ref_impl::strncmp(s_right, d_right_str, len).signum()
                );
                *d_right_str.add(len - 1) = orig;
            }

            // memcpy, memset, memcmp across BOTH flush-left and flush-right guard pages.
            let src_r = s_end.sub(len);
            let dst_r = d_end.sub(len);
            for &(dst_p, src_p, tag) in &[
                (d_left, src_r, "R->L"),
                (dst_r, src_r, "R->R"),
                (dst_r, s_left, "L->R"),
                (d_left, s_left, "L->L"),
            ] {
                faststrings::memcpy(dst_p, src_p, len);
                assert_eq!(
                    faststrings::memcmp(dst_p, src_p, len),
                    0,
                    "guard memcpy/memcmp {tag} len={len}"
                );
                if len > 0 {
                    // Verify memcmp with mismatches at both edges next to PROT_NONE.
                    for &pos in &[0, len - 1] {
                        let orig = *dst_p.add(pos);
                        *dst_p.add(pos) = orig ^ 0x80;
                        assert_eq!(
                            faststrings::memcmp(dst_p, src_p, len).signum(),
                            ref_impl::memcmp(dst_p, src_p, len).signum(),
                            "guard memcmp diff {tag} len={len} pos={pos}"
                        );
                        *dst_p.add(pos) = orig;
                    }
                }
            }

            // memset flush-left AND flush-right against PROT_NONE.
            for &dst_p in &[d_left, dst_r] {
                faststrings::memset(dst_p, 0x3C, len);
                if len > 0 {
                    assert_eq!(*dst_p, 0x3C);
                    assert_eq!(*dst_p.add(len / 2), 0x3C);
                    assert_eq!(*dst_p.add(len - 1), 0x3C);
                }
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_bounded_and_memmove_guard_pages_no_sigsegv() {
    let src_map = guard_pages::GuardPages::new();
    let dst_map = guard_pages::GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    for &len in &guard_test_lengths() {
        unsafe {
            // Bounded ops on NON-NUL-terminated buffers flush-right & flush-left against PROT_NONE.
            let s_r = s_end.sub(len);
            let d_r = d_end.sub(len);
            for i in 0..len {
                let ch = if i % 19 == 5 {
                    b'/'
                } else {
                    b'a' + (i % 26) as u8
                };
                *s_r.add(i) = ch;
                *s_left.add(i) = ch;
            }
            // strnlen & strncmp MUST stop at `len` without reading into `PROT_NONE` (no NUL present!).
            assert_eq!(faststrings::strnlen(s_r, len), len);
            assert_eq!(faststrings::strnlen(s_left, len), len);
            assert_eq!(faststrings::strncmp(s_r, s_left, len), 0);
            assert_eq!(faststrings::strncmp(s_left, s_r, len), 0);

            // memchr & memrchr strictly in-bounds flush-right & flush-left (hit & miss).
            for &p in &[s_r, s_left] {
                for &c in &[i32::from(b'/'), i32::from(b'Z')] {
                    assert_eq!(faststrings::memchr(p, c, len), ref_impl::memchr(p, c, len));
                    assert_eq!(
                        faststrings::memrchr(p, c, len),
                        ref_impl::memrchr(p, c, len)
                    );
                }
            }
            // C11 sequential-stop right against PROT_NONE: when `/` is present in `[0..len)`,
            // oversized `n` (including `usize::MAX`) must find it without faulting on `s_end`.
            if len > 5 {
                for &huge_n in &[len + 1, len + 64, len + 4096, usize::MAX] {
                    assert_eq!(
                        faststrings::memchr(s_r, i32::from(b'/'), huge_n),
                        s_r.add(5),
                        "guard memchr early hit huge_n={huge_n} len={len}"
                    );
                }
            }
            // Match on the exact last mapped byte `s_end - 1` with `n` extending into `PROT_NONE`.
            if len > 0 {
                let saved = *s_r.add(len - 1);
                *s_r.add(len - 1) = b'!';
                for &huge_n in &[len, len + 1, len + 32, len + 128, len + 4096, usize::MAX] {
                    assert_eq!(
                        faststrings::memchr(s_r, i32::from(b'!'), huge_n),
                        s_r.add(len - 1),
                        "guard memchr last-byte hit huge_n={huge_n} len={len}"
                    );
                }
                *s_r.add(len - 1) = saved;
            }

            // memmove flush-left & flush-right (disjoint + in-place forward/backward overlap).
            faststrings::memmove(d_r, s_r, len);
            assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
            faststrings::memmove(d_left, s_r, len);
            assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);
            if len >= 2 {
                // Backward overlap ending flush-right (`dst = d_end - len`, `src = dst - 1`).
                let ov_src = d_end.sub(len + 1);
                faststrings::memcpy(ov_src, s_r, len);
                faststrings::memmove(d_r, ov_src, len);
                assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
                // Forward overlap starting flush-left (`dst = d_left`, `src = d_left + 1`).
                faststrings::memcpy(d_left.add(1), s_r, len);
                faststrings::memmove(d_left, d_left.add(1), len);
                assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_page_cross_handoff_no_sigsegv() {
    let src_map = guard_pages::GuardPages::new();
    let dst_map = guard_pages::GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_end = dst_map.right_guard();

    // Cold page-cross handoff (`(s & 0xfff) > 0xfc0` crossing a 4 KiB boundary into RW page 2):
    // exercises `80:` -> Tier 3 State 1 / State 2 handoffs with matches before, after, both, or none.
    let mid = unsafe { s_left.add(src_map.page) };
    for start_back in 1..=64usize {
        for &tail in &[0usize, 1, 15, 16, 31, 32, 63, 64, 127, 128, 192, 256, 320] {
            let total_len = start_back + tail;
            unsafe {
                let s = mid.sub(start_back);
                faststrings::memset(s, i32::from(b'm'), total_len);
                *s.add(total_len) = 0;

                // Case 1: no match (miss) across page-cross handoff.
                assert_eq!(faststrings::strlen(s), total_len);
                assert_eq!(faststrings::strnlen(s, total_len + 64), total_len);
                assert_eq!(faststrings::strnlen(s, start_back), start_back);
                assert_eq!(faststrings::memchr(s, 0, total_len + 1), s.add(total_len));
                assert_eq!(faststrings::memchr(s, 0, usize::MAX), s.add(total_len));
                assert!(faststrings::memchr(s, 0, total_len).is_null());
                assert!(faststrings::memchr(s, i32::from(b'!'), total_len + 1).is_null());
                assert!(faststrings::strchr(s, i32::from(b'!')).is_null());
                assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(total_len));
                assert!(faststrings::strrchr(s, i32::from(b'!')).is_null());

                // Case 2: match ONLY before the page boundary (tests `strrchr` 80: -> State 2 handoff).
                let pre = start_back / 2;
                *s.add(pre) = b'!';
                assert_eq!(
                    faststrings::memchr(s, i32::from(b'!'), usize::MAX),
                    s.add(pre)
                );
                assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(pre));
                assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(pre));
                assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(pre));

                // Case 3: matches BOTH before and after the page boundary.
                if tail > 0 {
                    let post = start_back + tail - 1;
                    *s.add(post) = b'!';
                    assert_eq!(
                        faststrings::memchr(s, i32::from(b'!'), usize::MAX),
                        s.add(pre)
                    );
                    assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(pre));
                    assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(pre));
                    assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(post));

                    // Case 4: match ONLY after the page boundary (tests `strrchr` 80: -> State 1 handoff).
                    *s.add(pre) = b'm';
                    assert_eq!(
                        faststrings::memchr(s, i32::from(b'!'), usize::MAX),
                        s.add(post)
                    );
                    assert_eq!(
                        faststrings::memchr(s, i32::from(b'!'), post),
                        core::ptr::null()
                    );
                    assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(post));
                    assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(post));
                    assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(post));
                }

                // strcpy + strcmp/strncmp from cold page-cross source to flush-right destination.
                let d_right = d_end.sub(total_len + 1);
                assert_eq!(faststrings::strcpy(d_right, s), d_right);
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                assert_eq!(faststrings::strcmp(d_right, s), 0);
                assert_eq!(faststrings::strncmp(d_right, s, total_len + 64), 0);
            }
        }
    }

    // Long strings (~4 KiB / ~16 KiB) crossing a full OS page boundary and ending right at `s_end - 1`.
    for start_back in 1..=96usize {
        let len = src_map.page + start_back - 1;
        unsafe {
            let s = s_end.sub(len + 1);
            faststrings::memset(s, i32::from(b'm'), len);
            *s.add(len) = 0;
            *s.add(5) = b'!';
            *s.add(len - 3) = b'!';
            assert_eq!(faststrings::strlen(s), len);
            assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(5));
            assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(len - 3));
            assert!(faststrings::strchr(s, i32::from(b'?')).is_null());
            assert!(faststrings::strrchr(s, i32::from(b'?')).is_null());
        }
    }
}
