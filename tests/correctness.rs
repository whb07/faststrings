//! Exhaustive boundary, alignment, canary and differential-vs-libc (or pure-Rust reference under
//! Miri / `c-abi`) tests for all 23 `faststrings` functions, and guard-page tests in `guard_pages`.

use core::ffi::CStr;
use std::cmp::Ordering;

#[cfg(all(any(target_os = "linux", target_os = "macos", windows), not(miri)))]
mod guard_pages;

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

#[cfg(any(miri, feature = "c-abi", windows))]
unsafe fn pure_stpcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    let mut i = 0;
    loop {
        let b = unsafe { *src.add(i) };
        unsafe {
            *dst.add(i) = b;
        }
        if b == 0 {
            return unsafe { dst.add(i) };
        }
        i += 1;
    }
}

#[cfg(any(miri, feature = "c-abi", windows))]
unsafe fn pure_stpncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let mut i = 0;
    while i < n {
        let b = unsafe { *src.add(i) };
        unsafe {
            *dst.add(i) = b;
        }
        if b == 0 {
            let ret = unsafe { dst.add(i) };
            i += 1;
            while i < n {
                unsafe {
                    *dst.add(i) = 0;
                }
                i += 1;
            }
            return ret;
        }
        i += 1;
    }
    unsafe { dst.add(n) }
}

#[cfg(any(miri, feature = "c-abi", windows))]
unsafe fn pure_memmem(hay: *const u8, hlen: usize, needle: *const u8, nlen: usize) -> *const u8 {
    if nlen == 0 {
        return hay;
    }
    if nlen > hlen {
        return core::ptr::null();
    }
    let h = unsafe { core::slice::from_raw_parts(hay, hlen) };
    let n = unsafe { core::slice::from_raw_parts(needle, nlen) };
    for i in 0..=(hlen - nlen) {
        if &h[i..i + nlen] == n {
            return unsafe { hay.add(i) };
        }
    }
    core::ptr::null()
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
        #[cfg(not(windows))]
        #[link_name = "stpcpy"]
        fn libc_stpcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char;
        #[link_name = "strncpy"]
        fn libc_strncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char;
        #[cfg(not(windows))]
        #[link_name = "stpncpy"]
        fn libc_stpncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char;
        #[link_name = "strstr"]
        fn libc_strstr(haystack: *const c_char, needle: *const c_char) -> *mut c_char;
        #[cfg(not(windows))]
        #[link_name = "memmem"]
        fn libc_memmem(
            haystack: *const c_void,
            hlen: usize,
            needle: *const c_void,
            nlen: usize,
        ) -> *mut c_void;
        #[cfg_attr(windows, link_name = "_memccpy")]
        #[cfg_attr(not(windows), link_name = "memccpy")]
        fn libc_memccpy(dst: *mut c_void, src: *const c_void, c: c_int, n: usize) -> *mut c_void;
        #[link_name = "strspn"]
        fn libc_strspn(s: *const c_char, accept: *const c_char) -> usize;
        #[link_name = "strcspn"]
        fn libc_strcspn(s: *const c_char, reject: *const c_char) -> usize;
        #[link_name = "strpbrk"]
        fn libc_strpbrk(s: *const c_char, accept: *const c_char) -> *mut c_char;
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
    #[cfg(not(windows))]
    pub unsafe fn stpcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
        unsafe { libc_stpcpy(dst.cast(), src.cast()).cast() }
    }
    pub unsafe fn strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe { libc_strncpy(dst.cast(), src.cast(), n).cast() }
    }
    #[cfg(not(windows))]
    pub unsafe fn stpncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe { libc_stpncpy(dst.cast(), src.cast(), n).cast() }
    }
    pub unsafe fn strstr(haystack: *const u8, needle: *const u8) -> *const u8 {
        unsafe {
            libc_strstr(haystack.cast(), needle.cast())
                .cast::<u8>()
                .cast_const()
        }
    }
    #[cfg(not(windows))]
    pub unsafe fn memmem(hay: *const u8, hlen: usize, needle: *const u8, nlen: usize) -> *const u8 {
        // POSIX.1-2024 & glibc return `hay` when `nlen == 0` (macOS libSystem returns NULL when `hlen == 0`).
        if nlen == 0 {
            return hay;
        }
        unsafe {
            libc_memmem(hay.cast(), hlen, needle.cast(), nlen)
                .cast::<u8>()
                .cast_const()
        }
    }
    pub unsafe fn memccpy(dst: *mut u8, src: *const u8, c: i32, n: usize) -> *mut u8 {
        unsafe { libc_memccpy(dst.cast(), src.cast(), c, n).cast() }
    }
    pub unsafe fn strspn(s: *const u8, accept: *const u8) -> usize {
        unsafe { libc_strspn(s.cast(), accept.cast()) }
    }
    pub unsafe fn strcspn(s: *const u8, reject: *const u8) -> usize {
        unsafe { libc_strcspn(s.cast(), reject.cast()) }
    }
    pub unsafe fn strpbrk(s: *const u8, accept: *const u8) -> *const u8 {
        unsafe {
            libc_strpbrk(s.cast(), accept.cast())
                .cast::<u8>()
                .cast_const()
        }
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
    #[cfg(windows)]
    pub(super) use super::{pure_memmem as memmem, pure_stpcpy as stpcpy, pure_stpncpy as stpncpy};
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
    pub(super) use super::{
        pure_memmem as memmem, pure_memrchr as memrchr, pure_stpcpy as stpcpy,
        pure_stpncpy as stpncpy, pure_strchrnul as strchrnul,
    };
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
    pub unsafe fn strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe {
            stpncpy(dst, src, n);
        }
        dst
    }
    pub unsafe fn strstr(haystack: *const u8, needle: *const u8) -> *const u8 {
        let nlen = unsafe { strlen(needle) };
        if nlen == 0 {
            return haystack;
        }
        let hlen = unsafe { strlen(haystack) };
        unsafe { memmem(haystack, hlen, needle, nlen) }
    }
    pub unsafe fn memccpy(dst: *mut u8, src: *const u8, c: i32, n: usize) -> *mut u8 {
        let target = c as u8;
        for i in 0..n {
            let b = unsafe { *src.add(i) };
            unsafe {
                *dst.add(i) = b;
            }
            if b == target {
                return unsafe { dst.add(i + 1) };
            }
        }
        ptr::null_mut()
    }
    unsafe fn charset_table(set: *const u8) -> [bool; 256] {
        let mut table = [false; 256];
        let mut j = 0;
        loop {
            let b = unsafe { *set.add(j) };
            if b == 0 {
                break;
            }
            table[usize::from(b)] = true;
            j += 1;
        }
        table
    }
    pub unsafe fn strspn(s: *const u8, accept: *const u8) -> usize {
        let table = unsafe { charset_table(accept) };
        let mut i = 0;
        while table[usize::from(unsafe { *s.add(i) })] {
            i += 1;
        }
        i
    }
    pub unsafe fn strcspn(s: *const u8, reject: *const u8) -> usize {
        let mut table = unsafe { charset_table(reject) };
        table[0] = true;
        let mut i = 0;
        while !table[usize::from(unsafe { *s.add(i) })] {
            i += 1;
        }
        i
    }
    pub unsafe fn strpbrk(s: *const u8, accept: *const u8) -> *const u8 {
        let off = unsafe { strcspn(s, accept) };
        let p = unsafe { s.add(off) };
        if unsafe { *p } == 0 { ptr::null() } else { p }
    }
}

const CANARY: u8 = 0xA5;
/// Canary bytes kept on each side of every checked write (`assert_canary_write_ret`).
const GUARD: usize = 16;

fn assert_canary_write_ret(
    dst_fast: &mut [u8],
    dst_ref: &mut [u8],
    da: usize,
    write_len: usize,
    context: core::fmt::Arguments<'_>,
    mut run_fast: impl FnMut(*mut u8) -> *mut u8,
    mut run_ref: impl FnMut(*mut u8) -> *mut u8,
) -> Option<usize> {
    let total = GUARD + da + write_len + GUARD;
    dst_fast[..total].fill(CANARY);
    dst_ref[..total].fill(CANARY);

    let df = unsafe { dst_fast.as_mut_ptr().add(GUARD + da) };
    let dr = unsafe { dst_ref.as_mut_ptr().add(GUARD + da) };

    let rf = run_fast(df);
    let rr = run_ref(dr);
    let ret_fast = (!rf.is_null()).then(|| rf as usize - df as usize);
    let ret_ref = (!rr.is_null()).then(|| rr as usize - dr as usize);
    assert_eq!(ret_fast, ret_ref, "{context} return value mismatch");
    assert_eq!(dst_fast[..total], dst_ref[..total], "{context}");
    ret_fast
}

fn assert_canary_write(
    dst_fast: &mut [u8],
    dst_ref: &mut [u8],
    da: usize,
    write_len: usize,
    context: core::fmt::Arguments<'_>,
    run_fast: impl FnMut(*mut u8) -> *mut u8,
    mut run_ref: impl FnMut(*mut u8),
) {
    assert_canary_write_ret(dst_fast, dst_ref, da, write_len, context, run_fast, |dr| {
        run_ref(dr);
        dr
    });
}

unsafe fn assert_span_ops_eq(s: *const u8, set: *const u8, context: core::fmt::Arguments<'_>) {
    assert_eq!(
        unsafe { faststrings::strspn(s, set) },
        unsafe { ref_impl::strspn(s, set) },
        "strspn {context}"
    );
    assert_eq!(
        unsafe { faststrings::strcspn(s, set) },
        unsafe { ref_impl::strcspn(s, set) },
        "strcspn {context}"
    );
    assert_eq!(
        unsafe { faststrings::strpbrk(s, set) },
        unsafe { ref_impl::strpbrk(s, set) },
        "strpbrk {context}"
    );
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

            // Candidate positions in every tier of every backend, so State 1 -> State 2 and State 2
            // best-block updates are hit.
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
    assert_eq!(faststrings::find_bytes(b"hello world", b"world"), Some(6));
    assert_eq!(faststrings::find_bytes(b"hello world", b"xyz"), None);
    assert_eq!(faststrings::find_bytes(b"hello", b""), Some(0));
    assert_eq!(faststrings::cstr_find_substr(cs, c"faststrings"), Some(8));
    assert_eq!(faststrings::cstr_find_substr(cs, c"missing"), None);
    assert_eq!(faststrings::cstr_find_substr(cs, c""), Some(0));

    let mut out = [0xAAu8; 16];
    assert_eq!(
        faststrings::copy_until_byte(&mut out, b"hello/world", b'/'),
        Some(6)
    );
    assert_eq!(&out[..6], b"hello/");
    assert_eq!(out[6], 0xAA);
    assert_eq!(
        faststrings::copy_until_byte(&mut out[..5], b"hello/world", b'/'),
        None
    );
    assert_eq!(&out[..5], b"hello");

    assert_eq!(faststrings::cstr_span(cs, c"ahtp"), 4);
    assert_eq!(faststrings::cstr_span(cs, c""), 0);
    assert_eq!(faststrings::cstr_cspan(cs, c"./"), 4);
    assert_eq!(faststrings::cstr_cspan(cs, c""), 27);
    assert_eq!(faststrings::cstr_find_any(cs, c"./"), Some(4));
    assert_eq!(faststrings::cstr_find_any(cs, c"?!"), None);
    assert_eq!(faststrings::cstr_find_any(cs, c""), None);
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
                // C11 §7.24.5.1: `n` may match or exceed allocation (including `usize::MAX`) when `c` is present.
                for &bound in &[len, len + 64, isize::MAX as usize, usize::MAX] {
                    assert_eq!(
                        unsafe { faststrings::memchr(s, i32::from(b'Q'), bound) },
                        expect,
                        "memchr single pos={pos} len={len} al={al} bound={bound}"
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

/// The first difference decides at every position, although the byte after it differs the other way
/// and the one before it not at all: reading either of those instead changes the sign.
#[test]
fn test_compare_decided_by_first_difference() {
    let len = if cfg!(miri) { 70 } else { 1200 };
    let mut a = vec![b'm'; len + 64];
    let mut b = a.clone();
    for (al_a, al_b) in [(0, 0), (3, 29)] {
        a[al_a + len] = 0;
        b[al_b + len] = 0;
        for pos in 0..len - 1 {
            b[al_b + pos] = b'n';
            b[al_b + pos + 1] = b'a';
            let (pa, pb) = (a[al_a..].as_ptr(), b[al_b..].as_ptr());
            let ctx = format!("al=({al_a},{al_b}) pos={pos}");
            unsafe {
                assert!(faststrings::strcmp(pa, pb) < 0, "strcmp {ctx}");
                assert!(faststrings::strcmp(pb, pa) > 0, "strcmp swapped {ctx}");
                for n in [pos + 1, len, usize::MAX] {
                    assert!(faststrings::strncmp(pa, pb, n) < 0, "strncmp {ctx} n={n}");
                    assert!(faststrings::strncmp(pb, pa, n) > 0, "swapped {ctx} n={n}");
                }
                assert_eq!(faststrings::strncmp(pa, pb, pos), 0, "short {ctx}");
                assert!(faststrings::memcmp(pa, pb, len) < 0, "memcmp {ctx}");
                assert!(faststrings::memcmp(pb, pa, len) > 0, "memcmp swapped {ctx}");
            }
            b[al_b + pos] = b'm';
            b[al_b + pos + 1] = b'm';
        }
        a[al_a + len] = b'm';
        b[al_b + len] = b'm';
    }
}

#[test]
fn test_stpcpy_strncpy_stpncpy_exhaustive() {
    unsafe {
        let p = core::ptr::without_provenance_mut::<u8>(0x1000);
        assert_eq!(faststrings::strncpy(p, p.cast_const(), 0), p);
        assert_eq!(faststrings::stpncpy(p, p.cast_const(), 0), p);
    }

    let mut src = vec![0u8; 4400];
    let mut dst_fast = vec![CANARY; 4600];
    let mut dst_ref = vec![CANARY; 4600];

    let lens: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 129]
    } else {
        let mut v: Vec<usize> = (0..=160).collect();
        v.extend_from_slice(&[191, 192, 193, 255, 256, 257, 511, 512, 1024, 2048]);
        v
    };

    for &len in &lens {
        let aligns: &[usize] = if cfg!(miri) || len > 160 {
            &[0, 5, 31]
        } else {
            &[0, 1, 7, 15, 16, 31, 32, 63]
        };
        let bounds_miri = [0, 1, len / 2, len, len + 1, len + 33];
        let bounds_full = [
            0,
            1,
            3,
            7,
            8,
            15,
            16,
            31,
            32,
            33,
            len.saturating_sub(1),
            len,
            len + 1,
            len + 16,
            len + 64,
            len + 193,
        ];
        let bounds: &[usize] = if cfg!(miri) {
            &bounds_miri
        } else {
            &bounds_full
        };
        for &al in aligns {
            for i in 0..len {
                src[al + i] = b'a' + (i % 26) as u8;
            }
            src[al + len] = 0;
            src[al + len + 1..al + len + 65].fill(b'X');
            let s = unsafe { src.as_ptr().add(al) };
            let da = (al * 3) & 31;

            // 1. stpcpy: exact bytes + zero canary clobber + return pointer == dst + len.
            assert_canary_write_ret(
                &mut dst_fast,
                &mut dst_ref,
                da,
                len + 1,
                format_args!("stpcpy len={len} al={al}"),
                |df| unsafe { faststrings::stpcpy(df, s) },
                |dr| unsafe { ref_impl::stpcpy(dr, s) },
            );

            // 2. strncpy & stpncpy across truncation, exact, and zero-padding bounds.
            for &n in bounds {
                assert_canary_write(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    n,
                    format_args!("strncpy len={len} al={al} da={da} n={n}"),
                    |df| unsafe { faststrings::strncpy(df, s, n) },
                    |dr| unsafe {
                        ref_impl::strncpy(dr, s, n);
                    },
                );
                assert_canary_write_ret(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    n,
                    format_args!("stpncpy len={len} al={al} da={da} n={n}"),
                    |df| unsafe { faststrings::stpncpy(df, s, n) },
                    |dr| unsafe { ref_impl::stpncpy(dr, s, n) },
                );
            }
        }
    }
}

/// Two near misses right before the match, wrong in only one byte: for each byte of the needle,
/// including those the search probes first.
#[test]
fn test_strstr_and_memmem_near_misses() {
    let long: Vec<u8> = (0..62).map(|i| b'a' + i % 26).collect();
    let needles: [&[u8]; 7] = [b"ab", b"aa", b"abc", b"abca", b"aaaa", b"abcabcab", &long];
    for needle in needles {
        for wrong in 0..needle.len() {
            let mut miss = needle.to_vec();
            miss[wrong] = b'.';
            for gap in 0..if cfg!(miri) { 3 } else { 70 } {
                let mut hay = vec![b'-'; gap];
                hay.extend_from_slice(&miss);
                hay.extend_from_slice(&miss);
                let at = hay.len();
                hay.extend_from_slice(needle);
                hay.push(0);
                let ndl = [needle, b"\0"].concat();
                let ctx = format!("nlen={} wrong={wrong} gap={gap}", needle.len());
                let h = hay.as_ptr();
                unsafe {
                    let want = ref_impl::strstr(h, ndl.as_ptr());
                    assert!(want <= h.add(at), "{ctx}");
                    assert_eq!(faststrings::strstr(h, ndl.as_ptr()), want, "strstr {ctx}");
                    let got = faststrings::memmem(h, at + needle.len(), ndl.as_ptr(), needle.len());
                    assert_eq!(got, want, "memmem {ctx}");
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_strstr_and_memmem_exhaustive() {
    // Empty needle returns haystack without dereferencing either pointer for memmem.
    unsafe {
        let p = core::ptr::without_provenance::<u8>(0x1000);
        assert_eq!(faststrings::memmem(p, 0, p, 0), p);
        assert_eq!(faststrings::memmem(p, 16, p, 0), p);
        assert!(faststrings::memmem(p, 0, p, 1).is_null());
        assert!(faststrings::memmem(p, 3, p, 4).is_null());
        let empty = b"\0";
        assert_eq!(
            faststrings::strstr(empty.as_ptr(), empty.as_ptr()),
            empty.as_ptr()
        );
    }

    let mut hbuf = vec![0u8; 1600];
    let mut nbuf = vec![0u8; 400];
    let h_lens: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 7, 16, 32, 65]
    } else {
        &[
            0, 1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 128, 256, 513,
        ]
    };
    let n_lens: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 3, 5, 17]
    } else {
        &[
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 64, 97,
        ]
    };

    for &hlen in h_lens {
        let hal_list: &[usize] = if cfg!(miri) || hlen > 128 {
            &[0, 7]
        } else {
            &[0, 1, 15, 31]
        };
        for &hal in hal_list {
            let hstart = 64 + hal;
            hbuf[hstart - 32..hstart].fill(b'Q');
            for i in 0..hlen {
                hbuf[hstart + i] = b'a' + (i % 13) as u8;
            }
            hbuf[hstart + hlen] = 0;
            hbuf[hstart + hlen + 1..hstart + hlen + 33].fill(b'Q');

            for &nlen in n_lens {
                let nstart = 32 + (hal & 7);
                nbuf[nstart - 16..nstart].fill(b'Z');
                nbuf[nstart..nstart + nlen].fill(b'Q');
                nbuf[nstart + nlen] = 0;
                nbuf[nstart + nlen + 1..nstart + nlen + 17].fill(b'Z');
                let h = unsafe { hbuf.as_ptr().add(hstart) };
                let n = unsafe { nbuf.as_ptr().add(nstart) };

                // Miss case (decoy 'Q' sits strictly outside [hstart..hstart+hlen)).
                assert_eq!(
                    unsafe { faststrings::memmem(h, hlen, n, nlen) },
                    unsafe { ref_impl::memmem(h, hlen, n, nlen) },
                    "memmem miss hlen={hlen} nlen={nlen} hal={hal}"
                );
                assert_eq!(
                    unsafe { faststrings::strstr(h, n) },
                    unsafe { ref_impl::strstr(h, n) },
                    "strstr miss hlen={hlen} nlen={nlen} hal={hal}"
                );

                // Hit at start, middle, and end (when nlen in 1..=hlen).
                if nlen > 0 && nlen <= hlen {
                    for &pos in &[0, (hlen - nlen) / 2, hlen - nlen] {
                        nbuf[nstart..nstart + nlen]
                            .copy_from_slice(&hbuf[hstart + pos..hstart + pos + nlen]);
                        nbuf[nstart + nlen] = 0;
                        let h = unsafe { hbuf.as_ptr().add(hstart) };
                        let n = unsafe { nbuf.as_ptr().add(nstart) };
                        assert_eq!(
                            unsafe { faststrings::memmem(h, hlen, n, nlen) },
                            unsafe { ref_impl::memmem(h, hlen, n, nlen) },
                            "memmem hit hlen={hlen} nlen={nlen} pos={pos} hal={hal}"
                        );
                        assert_eq!(
                            unsafe { faststrings::strstr(h, n) },
                            unsafe { ref_impl::strstr(h, n) },
                            "strstr hit hlen={hlen} nlen={nlen} pos={pos} hal={hal}"
                        );
                    }
                }
            }
        }
    }

    // Embedded NUL bytes & high-bit bytes in memmem (must NOT stop at NUL!).
    let bin_hay = b"abc\x00def\x00\x80\xff\x00needle\x00end";
    let bin_ndl = b"\x00\x80\xff\x00needle";
    assert_eq!(
        unsafe {
            faststrings::memmem(
                bin_hay.as_ptr(),
                bin_hay.len(),
                bin_ndl.as_ptr(),
                bin_ndl.len(),
            )
        },
        unsafe { bin_hay.as_ptr().add(7) }
    );

    // Regression: NEON `eor` diff reduction must use `umaxp`, NOT `addp` (`0x80` at bytes 7 & 15
    // of a 16B diff vector sums to `0x8000_0000_0000_0000 * 2 == 0 mod 2^64` under `addp`!).
    for &nlen in &[17usize, 24, 32, 33, 48] {
        let mut ndl = vec![b'A'; nlen];
        ndl[0] = b'S';
        ndl[nlen - 1] = b'E';
        let mut hay = vec![b'x'; nlen + 64];
        for &off in &[0usize, 1, 7, 16, 33] {
            hay[off..off + nlen].copy_from_slice(&ndl);
            // Flip bit 7 at byte 7 and byte 15 (keeps non-NUL bytes `'A' ^ 0x80 == 0xC1`!).
            hay[off + 7] ^= 0x80;
            hay[off + 15] ^= 0x80;
            let mut hay_z = hay.clone();
            hay_z.push(0);
            let mut ndl_z = ndl.clone();
            ndl_z.push(0);
            assert!(
                unsafe { faststrings::memmem(hay.as_ptr(), hay.len(), ndl.as_ptr(), nlen) }
                    .is_null(),
                "memmem addp wrap regression nlen={nlen} off={off}"
            );
            assert!(
                unsafe { faststrings::strstr(hay_z.as_ptr(), ndl_z.as_ptr()) }.is_null(),
                "strstr addp wrap regression nlen={nlen} off={off}"
            );
            hay[off..off + nlen].fill(b'x');
        }
    }

    // Adversarial periodic workloads exercising the amortized-debt Two-Way fallback
    // (both periodic and non-periodic critical factorizations, hit-at-end and miss).
    let adv_hlen = if cfg!(miri) { 180 } else { 2048 };
    let mut adv_h = vec![b'a'; adv_hlen + 1];
    adv_h[adv_hlen] = 0;
    let periodic_needles: Vec<Vec<u8>> = vec![
        [vec![b'a'; 19], vec![b'b'], vec![b'a'; 19]].concat(), // same first & last -> trips the debt pointer
        [vec![b'a'; 31], vec![b'b'], vec![b'a'; 31]].concat(),
        [vec![b'a'; 40], vec![b'b']].concat(),
        b"aaabaaaa".to_vec(),
        b"aaaaaabaaaaaa".to_vec(),
        b"abababababababababababac".to_vec(),
        vec![b'a'; 64],
    ];
    for ndl in &periodic_needles {
        let mut ndl_z = ndl.clone();
        ndl_z.push(0);
        // Miss (except all-'a' needle which hits at 0).
        assert_eq!(
            unsafe { faststrings::memmem(adv_h.as_ptr(), adv_hlen, ndl.as_ptr(), ndl.len()) },
            unsafe { ref_impl::memmem(adv_h.as_ptr(), adv_hlen, ndl.as_ptr(), ndl.len()) }
        );
        assert_eq!(
            unsafe { faststrings::strstr(adv_h.as_ptr(), ndl_z.as_ptr()) },
            unsafe { ref_impl::strstr(adv_h.as_ptr(), ndl_z.as_ptr()) }
        );
        // Plant exact match at the very end of the periodic haystack.
        if ndl.len() < adv_hlen {
            let plant = adv_hlen - ndl.len();
            adv_h[plant..plant + ndl.len()].copy_from_slice(ndl);
            assert_eq!(
                unsafe { faststrings::memmem(adv_h.as_ptr(), adv_hlen, ndl.as_ptr(), ndl.len()) },
                unsafe { ref_impl::memmem(adv_h.as_ptr(), adv_hlen, ndl.as_ptr(), ndl.len()) }
            );
            assert_eq!(
                unsafe { faststrings::strstr(adv_h.as_ptr(), ndl_z.as_ptr()) },
                unsafe { ref_impl::strstr(adv_h.as_ptr(), ndl_z.as_ptr()) }
            );
            adv_h[plant..plant + ndl.len()].fill(b'a');
        }
    }
}

#[test]
fn test_memccpy_exhaustive() {
    unsafe {
        let p = core::ptr::without_provenance_mut::<u8>(0x1000);
        assert!(faststrings::memccpy(p, p.cast_const(), i32::from(b'a'), 0).is_null());
    }

    let mut src = vec![0u8; 4400];
    let mut dst_fast = vec![CANARY; 4600];
    let mut dst_ref = vec![CANARY; 4600];

    let lens: Vec<usize> = if cfg!(miri) {
        vec![0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 33, 64, 129]
    } else {
        let mut v: Vec<usize> = (0..=140).collect();
        v.extend_from_slice(&[191, 192, 193, 255, 256, 257, 511, 512, 1024, 2048]);
        v
    };

    for &len in &lens {
        let aligns: &[usize] = if cfg!(miri) || len > 140 {
            &[0, 5, 31]
        } else {
            &[0, 1, 7, 15, 16, 31, 32, 63]
        };
        let last = len.saturating_sub(1);
        let pos_miri = [0, len / 2, last];
        let pos_full = [
            0,
            1,
            3,
            7,
            8,
            15,
            16,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            len / 2,
            last,
        ];
        let positions: &[usize] = if cfg!(miri) { &pos_miri } else { &pos_full };
        for &al in aligns {
            for i in 0..len {
                src[al + i] = b'a' + (i % 24) as u8;
            }
            // Plant decoy target right past `len` (must NOT be copied on miss!).
            src[al + len..al + len + 65].fill(b'Z');
            let da = (al * 5) & 31;

            // 1. Miss case (including high-bit `c` values that truncate to `b'Z'`).
            for &c_arg in &[i32::from(b'Z'), 0x100 | i32::from(b'Z'), 0, 0xFF, -1] {
                let s = unsafe { src.as_ptr().add(al) };
                let ret = assert_canary_write_ret(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    len,
                    format_args!("memccpy miss len={len} al={al} c={c_arg}"),
                    |df| unsafe { faststrings::memccpy(df, s, c_arg, len) },
                    |dr| unsafe { ref_impl::memccpy(dr, s, c_arg, len) },
                );
                assert_eq!(ret, None);
            }

            if len == 0 {
                continue;
            }
            // 2. Hit cases at every critical boundary offset: verify exact return & ZERO writes past `pos + 1`.
            for &pos in positions {
                if pos >= len {
                    continue;
                }
                let orig = src[al + pos];
                for &(target_b, c_arg) in &[
                    (b'Z', i32::from(b'Z')),
                    (0u8, 0),
                    (0xFFu8, -1),
                    (0x80u8, 0x380),
                ] {
                    src[al + pos] = target_b;
                    let s = unsafe { src.as_ptr().add(al) };
                    let ret = assert_canary_write_ret(
                        &mut dst_fast,
                        &mut dst_ref,
                        da,
                        len,
                        format_args!("memccpy hit len={len} pos={pos} al={al} c={c_arg:#x}"),
                        |df| unsafe { faststrings::memccpy(df, s, c_arg, len) },
                        |dr| unsafe { ref_impl::memccpy(dr, s, c_arg, len) },
                    );
                    assert_eq!(ret, Some(pos + 1));
                }
                src[al + pos] = orig;
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_strspn_strcspn_strpbrk_exhaustive() {
    let mut sbuf = vec![0u8; 1024];

    // Cover EVERY charset tier: 0, 1, 2, 3, 4, 5, 8, 16, 32, high-bit bytes, duplicates, and all 255 bytes!
    let mut all_255: Vec<u8> = (1u8..=255u8).collect();
    all_255.push(0);
    let mut sets: Vec<Vec<u8>> = vec![
        b"\0".to_vec(),
        b"a\0".to_vec(),
        b"\x80\0".to_vec(),
        b"\xff\0".to_vec(),
        b"ab\0".to_vec(),
        b"a\xff\0".to_vec(),
        b"abc\0".to_vec(),
        b"abcd\0".to_vec(),
        b"aabb\0".to_vec(),
        b"abcde\0".to_vec(),
        b" \t\r\n/:;=\0".to_vec(),
        b"0123456789abcdef\0".to_vec(),
        b"0123456789abcdefghijklmnopqrstuvwxyz\0".to_vec(),
        vec![0x01, 0x0f, 0x10, 0x7f, 0x80, 0x81, 0xfe, 0xff, 0],
        all_255,
    ];
    if cfg!(miri) {
        sets.truncate(12);
    }
    let set_cases: Vec<(Vec<u8>, u8, Option<u8>)> = sets
        .into_iter()
        .map(|set| {
            let set_slice = &set[..set.len() - 1];
            let in_b = set_slice.first().copied().unwrap_or(b'a');
            let out_b = (1u8..=255u8).find(|b| !set_slice.contains(b));
            (set, in_b, out_b)
        })
        .collect();

    let lens: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 7, 15, 16, 31, 32, 33, 65]
    } else {
        &[
            0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 128, 256, 513,
        ]
    };

    for &len in lens {
        let aligns: &[usize] = if cfg!(miri) || len > 128 {
            &[0, 7, 31]
        } else {
            &[0, 1, 15, 16, 31, 63]
        };
        for &al in aligns {
            for (set, in_b, out_b) in &set_cases {
                let set_slice = &set[..set.len() - 1];

                // Pattern A: all bytes in `set`.
                for i in 0..len {
                    sbuf[al + i] = if set_slice.is_empty() {
                        b'x'
                    } else {
                        set_slice[i % set_slice.len()]
                    };
                }
                sbuf[al + len] = 0;
                sbuf[al + len + 1..al + len + 65].fill(*in_b);
                let sp = unsafe { sbuf.as_ptr().add(al) };
                let tp = set.as_ptr();
                unsafe {
                    assert_span_ops_eq(
                        sp,
                        tp,
                        format_args!("all-in len={len} al={al} setlen={}", set_slice.len()),
                    );
                }

                if let Some(ob) = *out_b {
                    // Pattern B: all bytes NOT in `set`.
                    sbuf[al..al + len].fill(ob);
                    sbuf[al + len] = 0;
                    let sp = unsafe { sbuf.as_ptr().add(al) };
                    unsafe {
                        assert_span_ops_eq(
                            sp,
                            tp,
                            format_args!("all-out len={len} al={al} setlen={}", set_slice.len()),
                        );
                    }

                    // Pattern C: transitions at critical positions.
                    if len > 0 && !set_slice.is_empty() {
                        let splits: &[usize] = if cfg!(miri) {
                            &[0, len / 2, len - 1]
                        } else {
                            &[0, 1, 15, 16, 31, 32, 33, 63, 64, len / 2, len - 1]
                        };
                        for &pos in splits {
                            if pos >= len {
                                continue;
                            }
                            for i in 0..len {
                                sbuf[al + i] = set_slice[i % set_slice.len()];
                            }
                            sbuf[al + pos] = ob;
                            sbuf[al + len] = 0;
                            let sp = unsafe { sbuf.as_ptr().add(al) };
                            assert_eq!(
                                unsafe { faststrings::strspn(sp, tp) },
                                unsafe { ref_impl::strspn(sp, tp) },
                                "strspn split len={len} al={al} pos={pos} setlen={}",
                                set_slice.len()
                            );

                            sbuf[al..al + len].fill(ob);
                            sbuf[al + pos] = set_slice[pos % set_slice.len()];
                            sbuf[al + len] = 0;
                            let sp = unsafe { sbuf.as_ptr().add(al) };
                            assert_eq!(
                                unsafe { faststrings::strcspn(sp, tp) },
                                unsafe { ref_impl::strcspn(sp, tp) },
                                "strcspn split len={len} al={al} pos={pos} setlen={}",
                                set_slice.len()
                            );
                            assert_eq!(
                                unsafe { faststrings::strpbrk(sp, tp) },
                                unsafe { ref_impl::strpbrk(sp, tp) },
                                "strpbrk split len={len} al={al} pos={pos} setlen={}",
                                set_slice.len()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_zero_length_null_and_dangling_no_deref() {
    // C23 N3322 + Rust safety contract: all 12 `n`-bounded functions must never dereference
    // null or unmapped pointers when `n == 0` (and `memmem` when `nlen == 0` or `nlen > hlen`).
    let ptrs: [*mut u8; 2] = [
        core::ptr::null_mut(),
        core::ptr::without_provenance_mut::<u8>(0x1000),
    ];
    for p in ptrs {
        let pc = p.cast_const();
        unsafe {
            assert_eq!(faststrings::memcpy(p, pc, 0), p);
            assert_eq!(faststrings::memmove(p, pc, 0), p);
            assert_eq!(faststrings::memset(p, 0x42, 0), p);
            assert_eq!(faststrings::memcmp(pc, pc, 0), 0);
            assert!(faststrings::memchr(pc, i32::from(b'a'), 0).is_null());
            assert!(faststrings::memrchr(pc, i32::from(b'a'), 0).is_null());
            assert!(faststrings::memccpy(p, pc, i32::from(b'a'), 0).is_null());
            assert_eq!(faststrings::memmem(pc, 0, pc, 0), pc);
            assert_eq!(faststrings::memmem(pc, 16, pc, 0), pc);
            assert!(faststrings::memmem(pc, 0, pc, 1).is_null());
            assert!(faststrings::memmem(pc, 3, pc, 4).is_null());
            assert_eq!(faststrings::strnlen(pc, 0), 0);
            assert_eq!(faststrings::strncmp(pc, pc, 0), 0);
            assert_eq!(faststrings::strncpy(p, pc, 0), p);
            assert_eq!(faststrings::stpncpy(p, pc, 0), p);
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_large_copy_fill_and_zero_pad_boundaries() {
    // Exercises `> 256B` / `> 512B` loops (AArch64 `dc zva` zero-fills, AArch64 `src`-aligned
    // `memcpy`/`memmove`, and x86_64 64B-aligned loops) across alignment boundaries with tight
    // canaries.
    let lens: &[usize] = if cfg!(miri) {
        &[256, 257, 320, 512, 513, 640]
    } else {
        &[
            256, 257, 258, 319, 320, 321, 383, 384, 385, 448, 511, 512, 513, 575, 576, 577, 639,
            640, 641, 768, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 8255, 16384, 16449,
        ]
    };
    let aligns: &[usize] = if cfg!(miri) {
        &[0, 1, 15, 63]
    } else {
        &[0, 1, 3, 7, 15, 16, 31, 32, 33, 63, 64]
    };

    let max_len = *lens.last().unwrap();
    let buf_sz = GUARD + 128 + max_len + 128 + GUARD;
    let mut src = vec![0u8; buf_sz];
    for (i, b) in src.iter_mut().enumerate() {
        *b = b'a' + (i % 23) as u8;
    }
    let mut dst_fast = vec![CANARY; buf_sz];
    let mut dst_ref = vec![CANARY; buf_sz];

    for &len in lens {
        for &da in aligns {
            let sa = (da * 5 + 3) & 63;
            let s = unsafe { src.as_ptr().add(GUARD + sa) };

            // `memset` with `0`, `0x100` (masked zero -> must take `dc zva` safely!), and non-zero.
            for &fill in &[0i32, 0x100, 0x3A5] {
                assert_canary_write(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    len,
                    format_args!("large memset len={len} da={da} fill={fill:#x}"),
                    |df| unsafe { faststrings::memset(df, fill, len) },
                    |dr| unsafe {
                        ref_impl::memset(dr, fill, len);
                    },
                );
            }

            // `memcpy` and disjoint `memmove` across mismatched `src`/`dst` alignments (`sa != da`).
            for (name, f, r) in [
                (
                    "memcpy",
                    faststrings::memcpy
                        as unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8,
                    ref_impl::memcpy as unsafe fn(*mut u8, *const u8, usize) -> *mut u8,
                ),
                ("memmove disjoint", faststrings::memmove, ref_impl::memmove),
            ] {
                assert_canary_write(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    len,
                    format_args!("large {name} len={len} da={da} sa={sa}"),
                    |df| unsafe { f(df, s, len) },
                    |dr| unsafe {
                        r(dr, s, len);
                    },
                );
            }
        }

        // `memmove` overlapping forward and backward with unaligned `src`/`dst`.
        for &shift in &[-65isize, -17, -1, 0, 1, 17, 65] {
            let src_off = GUARD + 80 + (len & 63);
            let dst_off = src_off.wrapping_add_signed(shift);
            let hi = src_off.max(dst_off) + len + GUARD;
            dst_fast[..hi].fill(CANARY);
            dst_fast[src_off..src_off + len].copy_from_slice(&src[GUARD..GUARD + len]);
            dst_ref[..hi].copy_from_slice(&dst_fast[..hi]);
            let dg = unsafe { dst_fast.as_mut_ptr().add(dst_off) };
            let dr = unsafe { dst_ref.as_mut_ptr().add(dst_off) };
            assert_eq!(
                unsafe { faststrings::memmove(dg, dst_fast.as_ptr().add(src_off), len) },
                dg
            );
            unsafe { ref_impl::memmove(dr, dst_ref.as_ptr().add(src_off), len) };
            assert_eq!(
                dst_fast[..hi],
                dst_ref[..hi],
                "large memmove overlap len={len} shift={shift}"
            );
        }
    }

    // `strncpy` & `stpncpy` large zero-pad tails (exercises `dc zva` and aligned bulk zero-pad).
    let mut short = [0u8; 96];
    let pad_aligns: &[usize] = if cfg!(miri) {
        aligns
    } else {
        &[0, 1, 15, 31, 32, 63, 64]
    };
    for &slen in &[0usize, 1, 17, 32, 63, 64] {
        for (i, b) in short[..slen].iter_mut().enumerate() {
            *b = b'a' + (i % 23) as u8;
        }
        short[slen] = 0;
        for &n in lens {
            for &da in pad_aligns {
                assert_canary_write(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    n,
                    format_args!("large strncpy pad slen={slen} n={n} da={da}"),
                    |df| unsafe { faststrings::strncpy(df, short.as_ptr(), n) },
                    |dr| unsafe {
                        ref_impl::strncpy(dr, short.as_ptr(), n);
                    },
                );
                assert_canary_write_ret(
                    &mut dst_fast,
                    &mut dst_ref,
                    da,
                    n,
                    format_args!("large stpncpy pad slen={slen} n={n} da={da}"),
                    |df| unsafe { faststrings::stpncpy(df, short.as_ptr(), n) },
                    |dr| unsafe { ref_impl::stpncpy(dr, short.as_ptr(), n) },
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_large_strstr_and_memmem_benign_and_adversarial() {
    fn assert_substr_both(
        hay: &[u8],
        hlen: usize,
        ndl_nul: &[u8],
        expect_off: Option<usize>,
        ctx: &str,
    ) {
        let nlen = ndl_nul.len() - 1;
        let expect = expect_off.map_or(core::ptr::null(), |off| unsafe { hay.as_ptr().add(off) });
        assert_eq!(
            unsafe { faststrings::strstr(hay.as_ptr(), ndl_nul.as_ptr()) },
            expect,
            "{ctx} strstr nlen={nlen}"
        );
        assert_eq!(
            unsafe { faststrings::memmem(hay.as_ptr(), hlen, ndl_nul.as_ptr(), nlen) },
            expect,
            "{ctx} memmem nlen={nlen}"
        );
    }

    // 1. 1 MiB benign haystack with frequent `(b0, b1)` and `(b0, b_last)` false positives
    //    across hundreds of pages (guards the amortized anti-quadratic debt pointer across all
    //    `strstr` and `memmem` prefilter probe strategies).
    let benign_len = if cfg!(miri) { 512 } else { 1024 * 1024 };
    let mut hay = vec![0u8; benign_len + 1];
    for (i, b) in hay[..benign_len].iter_mut().enumerate() {
        *b = b'a' + ((i.wrapping_mul(11) ^ (i >> 3)) % 22) as u8;
    }
    hay[benign_len] = 0;

    let mut long_miss = [b'a'; 81];
    long_miss[40] = b'f';
    long_miss[79] = b'Z';
    long_miss[80] = 0;
    let mut long_miss_same_ends = [b'a'; 81];
    long_miss_same_ends[78] = b'Z';
    long_miss_same_ends[80] = 0;
    for needle in [
        b"abcdeZ\0".as_slice(),
        b"abcdefZ\0".as_slice(),
        b"aZcdba\0".as_slice(),
        b"abZdeb\0".as_slice(),
        &long_miss[..],
        &long_miss_same_ends[..],
    ] {
        let nlen = needle.len() - 1;
        assert_substr_both(&hay, benign_len, needle, None, "benign large miss");

        let pos = benign_len - nlen - 7;
        let saved = hay[pos..pos + nlen].to_vec();
        hay[pos..pos + nlen].copy_from_slice(&needle[..nlen]);
        assert_substr_both(&hay, benign_len, needle, Some(pos), "benign large hit");
        hay[pos..pos + nlen].copy_from_slice(&saved);
    }

    // 2. Adversarial periodic inputs must trigger Two-Way in `O(n + m)` time across BOTH
    //    `(b0, b1)` prefilters (`"a"*(m-1) + "b"`) and `(b0, b_last)` / `(b0, b_mid)` prefilters
    //    (`"a"*(m-2) + "ba"`, where `b0 == b1 == b_mid == b_last == 'a'`).
    let (adv_h, adv_ms): (usize, &[usize]) = if cfg!(miri) {
        (400, &[32, 96])
    } else {
        (100_000, &[64, 512, 4096])
    };
    let mut adv_hay = vec![b'a'; adv_h + 1];
    adv_hay[adv_h] = 0;
    for &m in adv_ms {
        // Variant A: `"a"*(m-1) + "b"`.
        let mut ndl = vec![b'a'; m + 1];
        ndl[m - 1] = b'b';
        ndl[m] = 0;
        assert_substr_both(&adv_hay, adv_h, &ndl, None, "adversarial-end miss");
        adv_hay[adv_h - 1] = b'b';
        assert_substr_both(
            &adv_hay,
            adv_h,
            &ndl,
            Some(adv_h - m),
            "adversarial-end hit",
        );
        adv_hay[adv_h - 1] = b'a';

        // Variant B: `"a"*(m-2) + "ba"` (hits every `memmem` and default `aarch64/strstr` probe).
        ndl[m - 1] = b'a';
        ndl[m - 2] = b'b';
        assert_substr_both(&adv_hay, adv_h, &ndl, None, "adversarial-penult miss");
        adv_hay[adv_h - 2] = b'b';
        assert_substr_both(
            &adv_hay,
            adv_h,
            &ndl,
            Some(adv_h - m),
            "adversarial-penult hit",
        );
        adv_hay[adv_h - 2] = b'a';
    }

    // 3. Tiny `span` (`1..=64`) with long adversarial needle (`needle[0..m-2] == 'a'`,
    //    `needle[m-2] == 'Z'`, `needle[m-1] == 'a'`): exercises short-span -> long-verify ->
    //    Two-Way handoff on both `memmem` (including `avx2` `span < 32`) and `strstr` (including
    //    `aarch64` cold alignment loop `83:`-`87:` across alignments `0..32`).
    let long_m = if cfg!(miri) { 96 } else { 4096 };
    let mut long_ndl = vec![b'a'; long_m + 1];
    long_ndl[long_m - 2] = b'Z';
    long_ndl[long_m] = 0;
    let mut h = vec![b'a'; long_m + 96];
    for &span in &[1usize, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64] {
        let hlen = long_m + span - 1;
        h[hlen] = 0;
        assert_substr_both(&h, hlen, &long_ndl, None, "long-ndl short-span miss");
        let z_pos = span - 1 + long_m - 2;
        h[z_pos] = b'Z';
        assert_substr_both(
            &h,
            hlen,
            &long_ndl,
            Some(span - 1),
            "long-ndl short-span hit",
        );
        h[z_pos] = b'a';
        h[hlen] = b'a';
    }
    // Sweep start alignment `0..32` for `strstr` cold alignment loop (`83:`-`87:` on AArch64);
    // Miri only runs `portable.rs`, so a few alignments suffice there.
    let al_span = 33usize;
    for al in (0..32usize).step_by(if cfg!(miri) { 15 } else { 1 }) {
        let hlen = long_m + al_span - 1;
        h[al + hlen] = 0;
        assert!(
            unsafe { faststrings::strstr(h.as_ptr().add(al), long_ndl.as_ptr()) }.is_null(),
            "long-ndl align miss al={al}"
        );
        let z_pos = al + al_span - 1 + long_m - 2;
        h[z_pos] = b'Z';
        assert_eq!(
            unsafe { faststrings::strstr(h.as_ptr().add(al), long_ndl.as_ptr()) },
            unsafe { h.as_ptr().add(al + al_span - 1) },
            "long-ndl align hit al={al}"
        );
        h[z_pos] = b'a';
        h[al + hlen] = b'a';
    }
}

/// Win64 makes a callee preserve `rdi`, `rsi` and `xmm6..15`, which System V code clobbers freely. A
/// routine that does not restore one corrupts its caller, and no comparison of results notices.
#[cfg(all(windows, target_arch = "x86_64", not(miri)))]
mod win64_abi {
    use super::guard_pages::GuardPages;

    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Preserved {
        xmm6_15: [u128; 10],
        rbx_rbp_rdi_rsi_r12_15: [u64; 8],
    }

    /// Calls `f(args[0], .., args[3])` with the preserved registers set to `set`, then stores what
    /// `f` left in them to `got`.
    #[unsafe(naked)]
    unsafe extern "C" fn call_with(
        f: *const (),
        args: *const [usize; 4],
        set: *const Preserved,
        got: *mut Preserved,
    ) {
        core::arch::naked_asm!(
            ".irp r, rbx,rbp,rdi,rsi,r12,r13,r14,r15",
            "push \\r",
            ".endr",
            "sub rsp, 216",
            ".irp r, 6,7,8,9,10,11,12,13,14,15",
            "movaps xmmword ptr [rsp + 32 + 16 * (\\r - 6)], xmm\\r",
            "movaps xmm\\r, xmmword ptr [r8 + 16 * (\\r - 6)]",
            ".endr",
            "mov qword ptr [rsp + 192], r9",
            "mov rbx, qword ptr [r8 + 160]",
            "mov rbp, qword ptr [r8 + 168]",
            "mov rdi, qword ptr [r8 + 176]",
            "mov rsi, qword ptr [r8 + 184]",
            "mov r12, qword ptr [r8 + 192]",
            "mov r13, qword ptr [r8 + 200]",
            "mov r14, qword ptr [r8 + 208]",
            "mov r15, qword ptr [r8 + 216]",
            "mov rax, rcx",
            "mov r10, rdx",
            "mov rcx, qword ptr [r10]",
            "mov rdx, qword ptr [r10 + 8]",
            "mov r8, qword ptr [r10 + 16]",
            "mov r9, qword ptr [r10 + 24]",
            "call rax",
            "mov r9, qword ptr [rsp + 192]",
            "mov qword ptr [r9 + 160], rbx",
            "mov qword ptr [r9 + 168], rbp",
            "mov qword ptr [r9 + 176], rdi",
            "mov qword ptr [r9 + 184], rsi",
            "mov qword ptr [r9 + 192], r12",
            "mov qword ptr [r9 + 200], r13",
            "mov qword ptr [r9 + 208], r14",
            "mov qword ptr [r9 + 216], r15",
            ".irp r, 6,7,8,9,10,11,12,13,14,15",
            "movaps xmmword ptr [r9 + 16 * (\\r - 6)], xmm\\r",
            "movaps xmm\\r, xmmword ptr [rsp + 32 + 16 * (\\r - 6)]",
            ".endr",
            "add rsp, 216",
            ".irp r, r15,r14,r13,r12,rsi,rdi,rbp,rbx",
            "pop \\r",
            ".endr",
            "ret",
        )
    }

    /// Calls `f` and fails if it changed a preserved register.
    fn check(name: &str, len: usize, f: *const (), args: &[usize]) {
        let mut regs = [0; 4];
        regs[..args.len()].copy_from_slice(args);
        let set = Preserved {
            xmm6_15: core::array::from_fn(|i| u128::MAX / 251 * (i as u128 + 3)),
            rbx_rbp_rdi_rsi_r12_15: core::array::from_fn(|i| u64::MAX / 241 * (i as u64 + 5)),
        };
        let mut got = Preserved {
            xmm6_15: [0; 10],
            rbx_rbp_rdi_rsi_r12_15: [0; 8],
        };
        unsafe { call_with(f, &raw const regs, &raw const set, &raw mut got) };
        assert_eq!(got, set, "{name} len={len} clobbered a preserved register");
    }

    #[test]
    fn test_win64_callee_saved_registers() {
        let (a_map, b_map) = (
            GuardPages::with_rw_bytes(1 << 16),
            GuardPages::with_rw_bytes(1 << 16),
        );
        let (a_base, b_base) = (a_map.rw_start(), b_map.rw_start());
        let z = usize::from(b'z');
        let q = usize::from(b'?');
        let lens = (0..=300).chain([383, 384, 512, 513, 1000, 2048, 4096, 9000, 20000]);
        for len in lens {
            // Page offsets: well inside a page, and so close to its end that short reads cross it.
            for off in [0usize, 5, 4096 - 40, 4096 - 7] {
                let (a, b) = unsafe { (a_base.add(off), b_base.add(off / 2)) };
                // `a`: `len` letters with a 'z' in the middle and at the end, then NUL. `b`: the same.
                unsafe {
                    for i in 0..len {
                        *a.add(i) = b'a' + (i % 23) as u8;
                    }
                    if len > 0 {
                        *a.add(len / 2) = b'z';
                        *a.add(len - 1) = b'z';
                    }
                    *a.add(len) = 0;
                    core::ptr::copy_nonoverlapping(a, b, len + 1);
                }
                let (a, b) = (a as usize, b as usize);
                let dst = b_base as usize + 32768 + off;
                macro_rules! check {
                    ($($name:ident($($arg:expr),+);)*) => {$({
                        check(stringify!($name), len, faststrings::$name as *const (), &[$($arg),+]);
                    })*};
                }
                check! {
                    memcmp(a, b, len);
                    memchr(a, z, len);
                    memchr(a, q, len);
                    memrchr(a, z, len);
                    memrchr(a, q, len);
                    memmem(a, len, c"zz".as_ptr() as usize, 2);
                    memmem(a, len, c"klm".as_ptr() as usize, 3);
                    memmem(a, len, b, len / 2);
                    strlen(a);
                    strnlen(a, len / 2);
                    strnlen(a, usize::MAX);
                    strchr(a, z);
                    strchr(a, q);
                    strchrnul(a, z);
                    strchrnul(a, q);
                    strrchr(a, z);
                    strrchr(a, q);
                    strstr(a, c"klm".as_ptr() as usize);
                    strstr(a, c"zz".as_ptr() as usize);
                    strcmp(a, b);
                    strncmp(a, b, len);
                    strncmp(a, b, usize::MAX);
                    strspn(a, c"ab".as_ptr() as usize);
                    strspn(a, c"abcdefghijklmnopqrstuvwxyz".as_ptr() as usize);
                    strcspn(a, c"?".as_ptr() as usize);
                    strcspn(a, c"?!".as_ptr() as usize);
                    strcspn(a, c"?!;=".as_ptr() as usize);
                    strcspn(a, c"?!;=0123456789ABCDEF".as_ptr() as usize);
                    strpbrk(a, c"?".as_ptr() as usize);
                    strpbrk(a, c"?!".as_ptr() as usize);
                    strpbrk(a, c"?!;=".as_ptr() as usize);
                    strpbrk(a, c"?!;=0123456789ABCDEF".as_ptr() as usize);
                    memcpy(dst, a, len);
                    memccpy(dst, a, z, len);
                    memccpy(dst, a, q, len);
                    memset(dst, z, len);
                    strcpy(dst, a);
                    stpcpy(dst, a);
                    strncpy(dst, a, len);
                    strncpy(dst, a, len + 100);
                    stpncpy(dst, a, len / 2);
                    stpncpy(dst, a, len + 300);
                    memmove(dst, a, len);
                    memmove(dst + 9, dst, len);
                    memmove(dst, dst + 9, len);
                }
            }
        }
    }

    #[cfg(not(faststrings_sanitizer))]
    mod unwind {
        use core::ffi::c_void;
        use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};

        #[repr(C)]
        pub struct ExceptionPointers {
            record: *const ExceptionRecord,
            context: *mut Context,
        }
        #[repr(C)]
        struct ExceptionRecord {
            code: u32,
            flags: u32,
            next: *const c_void,
            address: *const c_void,
            info_len: u32,
            info: [usize; 15],
        }
        /// `CONTEXT` for x86-64; only `Rsp` and `Rip` are used by name.
        #[repr(C, align(16))]
        struct Context {
            before_rsp: [u8; 0x98],
            rsp: u64,
            between: [u8; 0xf8 - 0xa0],
            rip: u64,
            after_rip: [u8; 1232 - 0x100],
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn AddVectoredExceptionHandler(
                first: u32,
                handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32,
            ) -> *mut c_void;
            fn RemoveVectoredExceptionHandler(handle: *mut c_void) -> u32;
            fn RtlLookupFunctionEntry(
                pc: u64,
                image_base: *mut u64,
                history: *mut c_void,
            ) -> *mut c_void;
            fn RtlVirtualUnwind(
                handler_type: u32,
                image_base: u64,
                pc: u64,
                function_entry: *mut c_void,
                context: *mut Context,
                handler_data: *mut *mut c_void,
                establisher_frame: *mut u64,
                nonvolatile: *mut c_void,
            ) -> *mut c_void;
        }

        static GUARD_START: AtomicUsize = AtomicUsize::new(0);
        static GUARD_LEN: AtomicUsize = AtomicUsize::new(0);
        static FAULTS: AtomicUsize = AtomicUsize::new(0);

        /// On an access violation in the guard page, unwinds to `call_with` and continues there, as
        /// if the routine that faulted had returned.
        unsafe extern "system" fn handler(info: *mut ExceptionPointers) -> i32 {
            const ACCESS_VIOLATION: u32 = 0xc000_0005;
            const CONTINUE_SEARCH: i32 = 0;
            const CONTINUE_EXECUTION: i32 = -1;
            unsafe {
                let record = &*(*info).record;
                if record.code != ACCESS_VIOLATION
                    || record.info[1].wrapping_sub(GUARD_START.load(SeqCst))
                        >= GUARD_LEN.load(SeqCst)
                {
                    return CONTINUE_SEARCH;
                }
                let context = (*info).context;
                // Kernel, thunk, bridge: a few frames at most.
                for depth in 0..8 {
                    let rip = (*context).rip;
                    if rip.wrapping_sub(super::call_with as *const () as u64) < 512 {
                        FAULTS.fetch_add(1, SeqCst);
                        return CONTINUE_EXECUTION;
                    }
                    let mut base = 0;
                    let entry = RtlLookupFunctionEntry(rip, &raw mut base, core::ptr::null_mut());
                    if entry.is_null() {
                        // No unwind data means a leaf function: `rsp` points at the return address.
                        // Only the innermost frame can be one.
                        if depth > 0 {
                            break;
                        }
                        (*context).rip = *((*context).rsp as *const u64);
                        (*context).rsp += 8;
                    } else {
                        let (mut data, mut frame) = (core::ptr::null_mut(), 0);
                        RtlVirtualUnwind(
                            0,
                            base,
                            rip,
                            entry,
                            context,
                            &raw mut data,
                            &raw mut frame,
                            core::ptr::null_mut(),
                        );
                    }
                }
                eprintln!("missing or wrong unwind data: the unwinder lost the caller");
                CONTINUE_SEARCH
            }
        }

        /// While it lives, faults in the given guard page unwind to `call_with`.
        pub struct Catcher(*mut c_void);

        impl Catcher {
            pub fn new(guard: usize, len: usize) -> Self {
                GUARD_START.store(guard, SeqCst);
                GUARD_LEN.store(len, SeqCst);
                Self(unsafe { AddVectoredExceptionHandler(1, handler) })
            }
            pub fn faults() -> usize {
                FAULTS.load(SeqCst)
            }
        }
        impl Drop for Catcher {
            fn drop(&mut self) {
                unsafe { RemoveVectoredExceptionHandler(self.0) };
            }
        }
    }

    /// Every routine runs into an inaccessible page and is unwound from there. Code that moves `rsp`
    /// or changes a preserved register without (correct) `.seh_*` directives fails.
    #[test]
    #[cfg(not(faststrings_sanitizer))]
    fn test_win64_unwind_from_access_violation() {
        let (src_map, dst_map) = (
            GuardPages::with_rw_bytes(1 << 17),
            GuardPages::with_rw_bytes(1 << 17),
        );
        let len = 1 << 17;
        let (src, dst) = (src_map.rw_start(), dst_map.rw_start());
        // `src`: all 'a' and no NUL up to the guard page. `dst`: the same, for the compares.
        unsafe {
            src.write_bytes(b'a', len);
            dst.write_bytes(b'a', len);
        }
        let src_end = src_map.right_guard() as usize;
        let good = c"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let needle = c"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab";
        let (good, good_len) = (good.as_ptr() as usize, good.count_bytes());
        let (needle, needle_len) = (needle.as_ptr() as usize, needle.count_bytes());
        let z = usize::from(b'z');

        macro_rules! check_faults {
            ($before:expr, $($name:ident($($arg:expr),+);)*) => {$({
                let faults = unwind::Catcher::faults();
                check(stringify!($name), $before, faststrings::$name as *const (), &[$($arg),+]);
                assert_eq!(unwind::Catcher::faults(), faults + 1, "{} before={}", stringify!($name), $before);
            })*};
        }

        // Reads: `before` bytes in front of the guard page, from the first load to the long loops
        // and (for the substring searches) the Two-Way fallback.
        {
            let _catcher = unwind::Catcher::new(src_end, src_map.page);
            for before in [0, 7, 40, 100, 250, 600, 5000, 100_000] {
                let s = src_end - before;
                let d = dst as usize;
                let n = before + 64;
                check_faults! { before,
                    memcpy(d, s, n);
                    memmove(d, s, n);
                    memccpy(d, s, z, n);
                    memcmp(s, d, n);
                    memcmp(d, s, n);
                    memchr(s, z, n);
                    memrchr(s, z, n);
                    memmem(s, n, c"ab".as_ptr() as usize, 2);
                    memmem(s, n + 64, needle, needle_len);
                    strlen(s);
                    strnlen(s, n);
                    strchr(s, z);
                    strchrnul(s, z);
                    strrchr(s, z);
                    strrchr(s, usize::from(b'a'));
                    strstr(s, c"ab".as_ptr() as usize);
                    strstr(s, needle);
                    strcmp(s, d);
                    strncmp(d, s, n);
                    strcpy(d, s);
                    stpcpy(d, s);
                    strncpy(d, s, n);
                    stpncpy(d, s, n);
                    strspn(s, c"a".as_ptr() as usize);
                    strspn(s, c"abcdefghijklmnopqrstuvwxyz".as_ptr() as usize);
                    strcspn(s, c"?".as_ptr() as usize);
                    strcspn(s, c"?!;=0123456789ABCDEF".as_ptr() as usize);
                    strpbrk(s, c"?!;=".as_ptr() as usize);
                    // The set runs into the guard page.
                    strspn(d, s);
                    strcspn(d, s);
                    strpbrk(d, s);
                };
            }
        }
        // Writes.
        let dst_end = dst_map.right_guard() as usize;
        let _catcher = unwind::Catcher::new(dst_end, dst_map.page);
        for before in [0, 7, 30] {
            let d = dst_end - before;
            for n in [31, 60, 100, 150, 200, 250, 600, 20_000] {
                check_faults! { before,
                    memcpy(d, src as usize, n);
                    memmove(d, src as usize, n);
                    memset(d, z, n);
                    memccpy(d, src as usize, z, n);
                    strncpy(d, src as usize, n);
                    stpncpy(d, good, n + 100);
                };
            }
            assert!(good_len > 64);
            check_faults! { before,
                strcpy(d, good);
                stpcpy(d, good);
            };
        }
    }
}
