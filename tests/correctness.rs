//! Exhaustive boundary, alignment, canary, differential-vs-libc (or pure-Rust
//! reference under Miri / `c-abi`), and real OS guard-page (`mmap` + `mprotect(PROT_NONE)`)
//! tests for all 23 `faststrings` functions.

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
        #[link_name = "stpcpy"]
        fn libc_stpcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char;
        #[link_name = "strncpy"]
        fn libc_strncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char;
        #[link_name = "stpncpy"]
        fn libc_stpncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char;
        #[link_name = "strstr"]
        fn libc_strstr(haystack: *const c_char, needle: *const c_char) -> *mut c_char;
        #[link_name = "memmem"]
        fn libc_memmem(
            haystack: *const c_void,
            hlen: usize,
            needle: *const c_void,
            nlen: usize,
        ) -> *mut c_void;
        #[link_name = "memccpy"]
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
    pub unsafe fn stpcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
        unsafe { libc_stpcpy(dst.cast(), src.cast()).cast() }
    }
    pub unsafe fn strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe { libc_strncpy(dst.cast(), src.cast(), n).cast() }
    }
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
    pub unsafe fn stpcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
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
    pub unsafe fn strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        unsafe {
            stpncpy(dst, src, n);
        }
        dst
    }
    pub unsafe fn stpncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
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
    pub unsafe fn strstr(haystack: *const u8, needle: *const u8) -> *const u8 {
        let nlen = unsafe { strlen(needle) };
        if nlen == 0 {
            return haystack;
        }
        let hlen = unsafe { strlen(haystack) };
        unsafe { memmem(haystack, hlen, needle, nlen) }
    }
    pub unsafe fn memmem(hay: *const u8, hlen: usize, needle: *const u8, nlen: usize) -> *const u8 {
        if nlen == 0 {
            return hay;
        }
        if nlen > hlen {
            return ptr::null();
        }
        let h = unsafe { core::slice::from_raw_parts(hay, hlen) };
        let n = unsafe { core::slice::from_raw_parts(needle, nlen) };
        for i in 0..=(hlen - nlen) {
            if &h[i..i + nlen] == n {
                return unsafe { hay.add(i) };
            }
        }
        ptr::null()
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
        [vec![b'a'; 19], vec![b'b'], vec![b'a'; 19]].concat(), // same first & last -> forces FP budget!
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

    /// Owns a mapping `[PROT_NONE left] [RW] x rw_pages [PROT_NONE right]` and unmaps it on
    /// drop (including on test failure unwind). The default 3 RW pages (`>= 12 KiB`) keep
    /// flush-left and flush-right regions completely disjoint through `len = 4096`.
    pub(super) struct GuardPages {
        base: *mut c_void,
        total: usize,
        rw_pages: usize,
        pub(super) page: usize,
    }

    impl GuardPages {
        pub(super) fn new() -> Self {
            Self::with_rw_bytes(0)
        }

        /// Like [`GuardPages::new`], with at least `min_rw` bytes (and 3 pages) between guards.
        pub(super) fn with_rw_bytes(min_rw: usize) -> Self {
            let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
            assert!(page >= 4096 && page.is_power_of_two());
            let rw_pages = min_rw.div_ceil(page).max(3);
            let total = page * (rw_pages + 2);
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
            let guard = Self {
                base,
                total,
                rw_pages,
                page,
            };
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
            unsafe { self.base.cast::<u8>().add(self.page * (self.rw_pages + 1)) }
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
unsafe fn check_memchr_oversized(
    s: *const u8,
    c: i32,
    mapped_len: usize,
    expect: *const u8,
    ctx: &str,
) {
    for &bound in &[
        mapped_len,
        mapped_len + 1,
        mapped_len + 32,
        mapped_len + 64,
        mapped_len + 128,
        mapped_len + 256,
        mapped_len + 4096,
        isize::MAX as usize,
        usize::MAX,
    ] {
        assert_eq!(
            unsafe { faststrings::memchr(s, c, bound) },
            expect,
            "guard memchr ({ctx}) mapped_len={mapped_len} bound={bound}"
        );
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
    unsafe {
        check_memchr_oversized(s, 0, len + 1, s.add(len), side);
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
#[allow(clippy::too_many_lines)]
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

            // strcpy & stpcpy: all 4 combinations of (src left/right) x (dst left/right) against PROT_NONE.
            let d_right_str = d_end.sub(len + 1);
            assert_eq!(faststrings::strcpy(d_left, s_right), d_left);
            assert_eq!(
                faststrings::memcmp(d_left, s_right, len + 1),
                0,
                "guard strcpy R->L len={len}"
            );
            check_guard_string(d_left, len, "left");

            assert_eq!(
                faststrings::stpcpy(d_right_str, s_right),
                d_right_str.add(len)
            );
            assert_eq!(
                faststrings::memcmp(d_right_str, s_right, len + 1),
                0,
                "guard stpcpy R->R len={len}"
            );

            assert_eq!(faststrings::stpcpy(s_left, d_left), s_left.add(len));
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

            // strstr on flush-right haystack & flush-right needle against PROT_NONE (including nlen > 32).
            assert_eq!(faststrings::strstr(s_right, d_right_str), s_right);
            for &nlen in &[0usize, 1, 2, 3, 7, 16, 32, 33, 64, 128] {
                if nlen <= len {
                    let tail_n = d_end.sub(nlen + 1);
                    faststrings::memcpy(tail_n, s_right.add(len - nlen), nlen + 1);
                    assert_eq!(
                        faststrings::strstr(s_right, tail_n),
                        ref_impl::strstr(s_right, tail_n),
                        "guard strstr tail len={len} nlen={nlen}"
                    );
                }
            }
            let miss_n = d_end.sub(4);
            faststrings::memcpy(miss_n, c"ZZZ".as_ptr().cast(), 4);
            assert!(faststrings::strstr(s_right, miss_n).is_null());

            // strspn, strcspn, strpbrk with flush-right `s_right` AND flush-right charset against PROT_NONE.
            let guard_sets: &[&[u8]] = &[
                b"\0",
                b"Z\0",
                b"/\0",
                b"ZY\0",
                b"Z/\0",
                b"ZYX\0",
                b"ZYXW\0",
                b"ZYXWVUT!\0",
                b"abcdefghijklm/\0",
                b"abcdefghijklmnopqrstuvwxyz/\0",
            ];
            for &gset in guard_sets {
                let set_r = d_end.sub(gset.len());
                faststrings::memcpy(set_r, gset.as_ptr(), gset.len());
                assert_span_ops_eq(
                    s_right,
                    set_r,
                    format_args!("guard len={len} setlen={}", gset.len() - 1),
                );
            }

            // strncpy & stpncpy on NUL-terminated flush-right src with pad > len + 1 (must NOT read past NUL!).
            let pad_n = len + 64;
            let d_pad = d_end.sub(pad_n);
            assert_eq!(faststrings::strncpy(d_pad, s_right, pad_n), d_pad);
            assert_eq!(faststrings::memcmp(d_pad, s_right, len + 1), 0);
            for z in (len + 1)..pad_n {
                assert_eq!(*d_pad.add(z), 0);
            }
            assert_eq!(faststrings::stpncpy(d_pad, s_right, pad_n), d_pad.add(len));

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
#[allow(clippy::too_many_lines)]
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
            // strnlen, strncmp, strncpy, stpncpy MUST stop at `len` without reading into `PROT_NONE` (no NUL present!).
            assert_eq!(faststrings::strnlen(s_r, len), len);
            assert_eq!(faststrings::strnlen(s_left, len), len);
            assert_eq!(faststrings::strncmp(s_r, s_left, len), 0);
            assert_eq!(faststrings::strncmp(s_left, s_r, len), 0);
            assert_eq!(faststrings::strncpy(d_r, s_r, len), d_r);
            assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
            assert_eq!(faststrings::stpncpy(d_left, s_r, len), d_left.add(len));
            assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);

            // memccpy flush-right & flush-left (miss strictly in-bounds; hit with oversized `n`
            // AND tight flush-right `dst` so any read/write past `c` faults on `PROT_NONE`!).
            assert!(faststrings::memccpy(d_r, s_r, i32::from(b'Z'), len).is_null());
            assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
            assert!(faststrings::memccpy(d_left, s_r, i32::from(b'Z'), len).is_null());
            assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);
            if len > 5 {
                let tight_d = d_end.sub(6);
                assert_eq!(
                    faststrings::memccpy(tight_d, s_r, i32::from(b'/'), usize::MAX),
                    tight_d.add(6)
                );
                assert_eq!(faststrings::memcmp(tight_d, s_r, 6), 0);
            }
            if len > 0 {
                let saved = *s_r.add(len - 1);
                *s_r.add(len - 1) = b'!';
                assert_eq!(
                    faststrings::memccpy(d_r, s_r, i32::from(b'!'), usize::MAX),
                    d_r.add(len)
                );
                assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
                *s_r.add(len - 1) = saved;
            }

            // memmem flush-right/left haystack x flush-right needle (hit & miss, strictly in-bounds!).
            for &nlen in &[0usize, 1, 2, 3, 8, 17, 33] {
                if nlen <= len {
                    let n_r = d_end.sub(nlen);
                    if nlen > 0 {
                        faststrings::memcpy(n_r, s_r.add(len - nlen), nlen);
                    }
                    assert_eq!(
                        faststrings::memmem(s_r, len, n_r, nlen),
                        ref_impl::memmem(s_r, len, n_r, nlen),
                        "guard memmem hit len={len} nlen={nlen}"
                    );
                    if nlen > 0 {
                        faststrings::memset(n_r, i32::from(b'Z'), nlen);
                        assert!(faststrings::memmem(s_r, len, n_r, nlen).is_null());
                        assert!(faststrings::memmem(s_left, len, n_r, nlen).is_null());
                    }
                }
            }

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
            // C11 sequential-stop right against PROT_NONE: oversized `n` (including `usize::MAX`)
            // must find an earlier match or last-byte match without faulting on `s_end`.
            if len > 5 {
                check_memchr_oversized(s_r, i32::from(b'/'), len, s_r.add(5), "early hit");
            }
            if len > 0 {
                let saved = *s_r.add(len - 1);
                *s_r.add(len - 1) = b'!';
                check_memchr_oversized(
                    s_r,
                    i32::from(b'!'),
                    len,
                    s_r.add(len - 1),
                    "last-byte hit",
                );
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
#[allow(clippy::too_many_lines)]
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
                    assert!(faststrings::memchr(s, i32::from(b'!'), post).is_null());
                    assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(post));
                    assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(post));
                    assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(post));
                }

                // strcpy + stpcpy + strncpy + stpncpy + strcmp/strncmp/strstr from cold page-cross source.
                let d_right = d_end.sub(total_len + 1);
                faststrings::memset(d_right, 0xCC, total_len + 1);
                assert_eq!(faststrings::strcpy(d_right, s), d_right);
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                faststrings::memset(d_right, 0xDD, total_len + 1);
                assert_eq!(faststrings::stpcpy(d_right, s), d_right.add(total_len));
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                assert_eq!(faststrings::strcmp(d_right, s), 0);
                assert_eq!(faststrings::strncmp(d_right, s, total_len + 64), 0);
                assert_eq!(faststrings::strstr(s, d_right), s);
                assert!(faststrings::strstr(s, c"ZZZ".as_ptr().cast()).is_null());

                for &n in &[start_back, total_len, total_len + 1, total_len + 64] {
                    let dn = d_end.sub(n);
                    assert_eq!(faststrings::strncpy(dn, s, n), dn);
                    let copy_n = n.min(total_len + 1);
                    assert_eq!(faststrings::memcmp(dn, s, copy_n), 0);
                    for z in copy_n..n {
                        assert_eq!(*dn.add(z), 0);
                    }
                    assert_eq!(faststrings::stpncpy(dn, s, n), dn.add(n.min(total_len)));
                }

                // memccpy + strspn/strcspn/strpbrk across cold page-cross handoff (`(s & 0xfff) > 0xfc0`).
                assert_eq!(
                    faststrings::memccpy(d_right, s, 0, total_len + 64),
                    d_right.add(total_len + 1)
                );
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                for &gset in &[
                    b"\0".as_slice(),
                    b"m\0",
                    b"!\0",
                    b"m!\0",
                    b"?!\0",
                    b"m!x\0",
                    b"m!xy\0",
                    b"m!xyz123\0",
                    b"?!xyz123\0",
                ] {
                    assert_span_ops_eq(
                        s,
                        gset.as_ptr(),
                        format_args!("page-cross start_back={start_back} tail={tail}"),
                    );
                }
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

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
#[allow(clippy::too_many_lines)]
fn test_extra_guard_page_edge_cases_no_sigsegv() {
    let src_map = guard_pages::GuardPages::new();
    let dst_map = guard_pages::GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    // 1. Adversarial periodic `strstr` & `memmem` running the amortized debt into the Two-Way fallback
    //    flush-right AND flush-left against `PROT_NONE` (both haystack and needle flush-right).
    let periodic_needles: &[Vec<u8>] = &[
        [vec![b'a'; 19], vec![b'b'], vec![b'a'; 19]].concat(),
        [vec![b'a'; 31], vec![b'b'], vec![b'a'; 31]].concat(),
        [vec![b'a'; 40], vec![b'b']].concat(),
        [vec![b'a'; 64], vec![b'b']].concat(),
    ];
    for &hlen in &[256usize, 512, 1024] {
        for ndl in periodic_needles {
            let nlen = ndl.len();
            unsafe {
                let h_r = s_end.sub(hlen + 1);
                let h_bin_r = s_end.sub(hlen);
                let n_r = d_end.sub(nlen + 1);
                let n_bin_r = d_end.sub(nlen);

                // Miss (all `'a'`), flush-right & flush-left haystack against flush-right needle.
                faststrings::memset(h_r, i32::from(b'a'), hlen);
                *h_r.add(hlen) = 0;
                faststrings::memcpy(n_r, ndl.as_ptr(), nlen);
                *n_r.add(nlen) = 0;
                assert!(faststrings::strstr(h_r, n_r).is_null());
                faststrings::memcpy(s_left, h_r, hlen + 1);
                assert!(faststrings::strstr(s_left, n_r).is_null());

                // Plant hit at the very end flush-right against `PROT_NONE`.
                let plant = hlen - nlen;
                faststrings::memcpy(h_r.add(plant), ndl.as_ptr(), nlen);
                assert_eq!(faststrings::strstr(h_r, n_r), h_r.add(plant));
                faststrings::memcpy(s_left, h_r, hlen + 1);
                assert_eq!(faststrings::strstr(s_left, n_r), s_left.add(plant));

                // Same for `memmem` strictly in-bounds (no trailing NUL before `PROT_NONE`).
                faststrings::memset(h_bin_r, i32::from(b'a'), hlen);
                faststrings::memcpy(n_bin_r, ndl.as_ptr(), nlen);
                assert!(faststrings::memmem(h_bin_r, hlen, n_bin_r, nlen).is_null());
                faststrings::memcpy(s_left, h_bin_r, hlen);
                assert!(faststrings::memmem(s_left, hlen, n_bin_r, nlen).is_null());

                faststrings::memcpy(h_bin_r.add(plant), ndl.as_ptr(), nlen);
                assert_eq!(
                    faststrings::memmem(h_bin_r, hlen, n_bin_r, nlen),
                    h_bin_r.add(plant)
                );
                faststrings::memcpy(s_left, h_bin_r, hlen);
                assert_eq!(
                    faststrings::memmem(s_left, hlen, n_bin_r, nlen),
                    s_left.add(plant)
                );
            }
        }
    }

    // 2. Asymmetric `strcmp` / `strncmp` against `PROT_NONE`: short flush-right string vs long string.
    let long_len = 512usize;
    unsafe {
        faststrings::memset(d_left, i32::from(b'k'), long_len);
        *d_left.add(long_len) = 0;
        for short_len in (0..=96).chain([127, 128, 129, 192, 256]) {
            let short_r = s_end.sub(short_len + 1);
            faststrings::memset(short_r, i32::from(b'k'), short_len);
            *short_r.add(short_len) = 0;

            assert!(faststrings::strcmp(short_r, d_left) < 0);
            assert!(faststrings::strcmp(d_left, short_r) > 0);
            for &bound in &[short_len, short_len + 1, short_len + 64, usize::MAX] {
                let want = if bound <= short_len { 0 } else { -1 };
                assert_eq!(
                    faststrings::strncmp(short_r, d_left, bound).signum(),
                    want,
                    "asym strncmp S-vs-L short_len={short_len} bound={bound}"
                );
                assert_eq!(
                    faststrings::strncmp(d_left, short_r, bound).signum(),
                    -want,
                    "asym strncmp L-vs-S short_len={short_len} bound={bound}"
                );
            }
        }
    }

    // 3. `memrchr` backward page-cross (`s < mid < s + n` with `((s + n - 1) & 0xfff) < 31`).
    let mid = unsafe { s_left.add(src_map.page) };
    for end_past in 1..=32usize {
        for &pre in &[1usize, 2, 7, 15, 16, 17, 31, 32, 33, 64, 128, 260] {
            let n = pre + end_past;
            unsafe {
                let s = mid.sub(pre);
                faststrings::memset(s, i32::from(b'r'), n);
                assert!(faststrings::memrchr(s, i32::from(b'!'), n).is_null());

                // Match ONLY before page boundary.
                let pre_pos = pre / 2;
                *s.add(pre_pos) = b'!';
                assert_eq!(
                    faststrings::memrchr(s, i32::from(b'!'), n),
                    s.add(pre_pos),
                    "memrchr page-cross pre-only pre={pre} end_past={end_past}"
                );

                // Match on BOTH sides -> must pick the one after `mid`.
                let post_pos = pre + end_past - 1;
                *s.add(post_pos) = b'!';
                assert_eq!(
                    faststrings::memrchr(s, i32::from(b'!'), n),
                    s.add(post_pos),
                    "memrchr page-cross both pre={pre} end_past={end_past}"
                );

                // Match ONLY after page boundary.
                *s.add(pre_pos) = b'r';
                assert_eq!(
                    faststrings::memrchr(s, i32::from(b'!'), n),
                    s.add(post_pos),
                    "memrchr page-cross post-only pre={pre} end_past={end_past}"
                );
            }
        }
    }

    // 4. `strspn` / `strcspn` / `strpbrk`: flush-right exact 16B charset (tests `rsi + 16` NUL
    //    check at page edge) AND `> 1024B` strings triggering `vpcmpistri -> vpshufb` upgrade
    //    flush-right and flush-left against `PROT_NONE`.
    let set16 = b"abcdefghijklmnop\0";
    let set17 = b"abcdefghijklmnopq\0";
    let set8 = b"abcdefgh\0";
    for &gset in &[set8.as_slice(), set16.as_slice(), set17.as_slice()] {
        unsafe {
            let set_r = d_end.sub(gset.len());
            faststrings::memcpy(set_r, gset.as_ptr(), gset.len());
            // Also align `set_r` to `page_end - 16` (16B charset ending its NUL on the next page)
            // via `mid.sub(16)` so `esi & 0xfff == 0xff0` is explicitly exercised!
            let set_edge = d_left.add(dst_map.page).sub(16);
            faststrings::memcpy(set_edge, gset.as_ptr(), gset.len());

            for &slen in &[0usize, 15, 16, 17, 512, 1024, 1088, 1200, 2048] {
                let s_r = s_end.sub(slen + 1);
                // All-in-set (`strspn` scans all `slen` bytes and upgrades `vpcmpistri -> vpshufb`).
                faststrings::memset(s_r, i32::from(b'a'), slen);
                *s_r.add(slen) = 0;
                faststrings::memcpy(s_left, s_r, slen + 1);
                for &(sp, tp) in &[(s_r, set_r), (s_left, set_r), (s_r, set_edge)] {
                    assert_span_ops_eq(
                        sp,
                        tp,
                        format_args!("extra guard all-in slen={slen} setlen={}", gset.len() - 1),
                    );
                }

                // All-out-of-set (`strcspn` / `strpbrk` scan all `slen` bytes and upgrade).
                faststrings::memset(s_r, i32::from(b'Z'), slen);
                *s_r.add(slen) = 0;
                faststrings::memcpy(s_left, s_r, slen + 1);
                for &(sp, tp) in &[(s_r, set_r), (s_left, set_r), (s_r, set_edge)] {
                    assert_span_ops_eq(
                        sp,
                        tp,
                        format_args!("extra guard all-out slen={slen} setlen={}", gset.len() - 1),
                    );
                }
            }
        }
    }

    // 5. `strstr` flush-right candidate-match-before-NUL against `PROT_NONE`:
    //    `hay = "...aba\0"` right at page end with needles whose `needle[0]` and `needle[off]`
    //    both match `"aba"`, exercising the scalar candidate verify without crossing `PROT_NONE`.
    for &prefix in &[0usize, 1, 15, 60, 61, 64, 192, 256] {
        unsafe {
            let total = prefix + 3; // prefix + "aba" + NUL
            let h_r = s_end.sub(total + 1);
            faststrings::memset(h_r, i32::from(b'x'), prefix);
            faststrings::memcpy(h_r.add(prefix), c"aba".to_bytes_with_nul().as_ptr(), 4);
            for &needle in &[
                b"abada\0".as_slice(),
                b"abac\0".as_slice(),
                b"abacdefghijklmnop\0".as_slice(),
                b"aba\0".as_slice(),
            ] {
                let n_r = d_end.sub(needle.len());
                faststrings::memcpy(n_r, needle.as_ptr(), needle.len());
                let got = faststrings::strstr(h_r, n_r);
                let want = if needle == b"aba\0" {
                    h_r.add(prefix)
                } else {
                    core::ptr::null()
                };
                assert_eq!(
                    got,
                    want,
                    "strstr flush-right candidate prefix={prefix} nlen={}",
                    needle.len() - 1
                );
            }
        }
    }

    // 6. `memmem` `span <= 64 && nlen > 64` flush-right & flush-left against `PROT_NONE`:
    //    covers both exact hit and full 64-candidate false-positive exhaustion.
    for &nlen in &[65usize, 96, 128, 129] {
        for &span in &[1usize, 2, 16, 63, 64] {
            let hlen = nlen + span - 1;
            unsafe {
                let h_r = s_end.sub(hlen);
                let n_r = d_end.sub(nlen);
                // All `'a'` haystack vs needle `"aaZaaa..."` (`ndl[0] == ndl[1] == ndl[nlen/2] == ndl[nlen-1] == 'a'`,
                // mismatching byte at offset 2 forces ALL `span` (up to 64) candidates through the long-needle verify loop).
                faststrings::memset(h_r, i32::from(b'a'), hlen);
                faststrings::memset(n_r, i32::from(b'a'), nlen);
                *n_r.add(2) = b'Z';
                assert!(
                    faststrings::memmem(h_r, hlen, n_r, nlen).is_null(),
                    "memmem flush-right fp-exhaustion nlen={nlen} span={span}"
                );
                faststrings::memcpy(s_left, h_r, hlen);
                assert!(
                    faststrings::memmem(s_left, hlen, n_r, nlen).is_null(),
                    "memmem flush-left fp-exhaustion nlen={nlen} span={span}"
                );

                // Exact hit at last valid start offset `span - 1` (flush against `PROT_NONE`).
                *h_r.add(span - 1 + 2) = b'Z';
                assert_eq!(
                    faststrings::memmem(h_r, hlen, n_r, nlen),
                    h_r.add(span - 1),
                    "memmem flush-right hit-last nlen={nlen} span={span}"
                );
                // Exact hit at offset 0.
                *h_r.add(span - 1 + 2) = b'a';
                *h_r.add(2) = b'Z';
                assert_eq!(
                    faststrings::memmem(h_r, hlen, n_r, nlen),
                    h_r,
                    "memmem flush-right hit-first nlen={nlen} span={span}"
                );
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_strcpy_cold_page_cross_start_then_vector_tiers() {
    // Strings starting within 64 bytes of a page end that continue onto the next page take the
    // cold byte loop, then re-enter the vector tiers at the page boundary. NULs at every position
    // through ~320 bytes past the boundary cover each tier transition and tail copy (the x86_64
    // AVX-512 tails copy up to 64 bytes ending at the NUL, so they must never start before `src`).
    // `dst` ends flush against `PROT_NONE` with a canary before it.
    type CopyFn = unsafe extern "C" fn(*mut u8, *const u8) -> *mut u8;
    let src_map = guard_pages::GuardPages::new();
    let dst_map = guard_pages::GuardPages::new();
    let page = src_map.page;
    for back in 1..=64usize {
        let s = unsafe { src_map.rw_start().add(page - back) };
        for i in 0..back + 320 {
            unsafe { *s.add(i) = b'a' + (i % 26) as u8 };
        }
        for len in 0..=back + 320 {
            let saved = unsafe { *s.add(len) };
            unsafe { *s.add(len) = 0 };
            for (name, f, ret_off) in [
                ("strcpy", faststrings::strcpy as CopyFn, 0),
                ("stpcpy", faststrings::stpcpy as CopyFn, len),
            ] {
                unsafe {
                    let d = dst_map.right_guard().sub(len + 1);
                    *d.sub(1) = 0xA5;
                    faststrings::memset(d, 0x5A, len + 1);
                    assert_eq!(f(d, s), d.add(ret_off), "{name} ret back={back} len={len}");
                    assert_eq!(
                        core::slice::from_raw_parts(d, len + 1),
                        core::slice::from_raw_parts(s, len + 1),
                        "{name} bytes back={back} len={len}"
                    );
                    assert_eq!(*d.sub(1), 0xA5, "{name} underflow back={back} len={len}");
                }
            }
            unsafe { *s.add(len) = saved };
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_strstr_dense_run_across_page_edge() {
    // A haystack made of `needle[0]` crossing a page boundary, with the only match planted at
    // every position around the boundary (including matches whose second probe byte is on the
    // next page), plus all-miss haystacks that end flush against `PROT_NONE`. Guards the
    // page-edge second-probe filter (it must neither drop such matches nor touch the next page).
    let map = guard_pages::GuardPages::new();
    let page = map.page;
    let needles: [&[u8]; 5] = [
        b"ab\0",
        b"aab\0",
        b"aaaaaaab\0",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab\0",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab\0",
    ];
    let hay_len = 400usize;
    for &back in &[1usize, 17, 63, 64, 65, 127, 128, 200, 300] {
        let h = unsafe { map.rw_start().add(page - back) };
        for needle in needles {
            let nlen = needle.len() - 1;
            for b_pos in 0..hay_len {
                unsafe {
                    faststrings::memset(h, i32::from(b'a'), hay_len);
                    *h.add(hay_len) = 0;
                    *h.add(b_pos) = b'b';
                    let got = faststrings::strstr(h, needle.as_ptr());
                    let want = ref_impl::strstr(h, needle.as_ptr());
                    assert_eq!(got, want, "strstr back={back} nlen={nlen} b_pos={b_pos}");
                    if b_pos + 1 >= nlen {
                        assert_eq!(
                            got,
                            h.add(b_pos + 1 - nlen),
                            "strstr hit back={back} nlen={nlen}"
                        );
                    }
                }
            }
        }
    }
    // All-miss dense haystacks whose NUL is the last byte before `PROT_NONE`.
    for len in 0..=300usize {
        unsafe {
            let h = map.right_guard().sub(len + 1);
            faststrings::memset(h, i32::from(b'a'), len);
            *h.add(len) = 0;
            for needle in needles {
                assert!(
                    faststrings::strstr(h, needle.as_ptr()).is_null(),
                    "strstr miss len={len}"
                );
            }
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

type CopyN = unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8;

/// Checks `memset(d, fill, len)` for a zero, a masked-zero (`0x100`) and a non-zero `fill`, then
/// the `strncpy`/`stpncpy(d, src, len)` copy + zero-pad (`src` is NUL-terminated and shorter than
/// `len`). `[d, d + len)` is poisoned with `0x77` before every call so each one has to write all
/// of it; `check_bounds(name)` runs after every call (e.g. to verify bytes outside the range).
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
unsafe fn assert_fill_and_zero_pad(
    d: *mut u8,
    len: usize,
    src: &[u8],
    ctx: core::fmt::Arguments<'_>,
    check_bounds: &dyn Fn(&str),
) {
    let slen = src.len() - 1;
    let poison = || unsafe { core::ptr::write_bytes(d, 0x77, len) };
    let written = || unsafe { core::slice::from_raw_parts(d, len) };
    for fill in [0i32, 0x100, 0x5A] {
        poison();
        assert_eq!(unsafe { faststrings::memset(d, fill, len) }, d);
        let expected = (fill & 0xff) as u8;
        assert!(
            written().iter().all(|&b| b == expected),
            "memset fill={fill:#x} {ctx}"
        );
        check_bounds("memset");
    }
    for (name, f, ret_off) in [
        ("strncpy", faststrings::strncpy as CopyN, 0usize),
        ("stpncpy", faststrings::stpncpy as CopyN, slen),
    ] {
        poison();
        assert_eq!(
            unsafe { f(d, src.as_ptr(), len) },
            d.wrapping_add(ret_off),
            "{name} ret {ctx}"
        );
        assert_eq!(&written()[..slen], &src[..slen], "{name} copy {ctx}");
        assert!(
            written()[slen..].iter().all(|&b| b == 0),
            "{name} zero-pad {ctx}"
        );
        check_bounds(name);
    }
}

/// Zero-fills straddling the `AArch64` `dc zva` floor (Apple targets: `>= 16 KiB`, 64B blocks;
/// elsewhere every zero-fill `> 256B` takes `dc zva`, so this still covers its phases) flush against
/// `PROT_NONE` on both edges, at every 64B phase of the head and tail: `memset` with `0`,
/// `0x100` (zero low byte) and non-zero fills, and `strncpy`/`stpncpy` zero-pad tails whose
/// pad length lands on either side of the floor.
#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_zero_fill_dc_zva_threshold_guard_pages() {
    const FLOOR: usize = 16 * 1024;

    let map = guard_pages::GuardPages::with_rw_bytes(2 * FLOOR + 4096);
    let left = map.rw_start();
    let end = map.right_guard();
    let rw_len = end as usize - left as usize;
    // Every byte of the RW region outside `[d, d + len)` must still hold `0xCC`.
    let cc = vec![0xCCu8; rw_len];
    unsafe { core::ptr::write_bytes(left, 0xCC, rw_len) };
    for base_len in [FLOOR - 64, FLOOR, FLOOR + 256, 2 * FLOOR] {
        for phase in [0usize, 1, 15, 16, 31, 32, 47, 63, 64, 65] {
            let len = base_len + phase;
            for d in unsafe { [left, left.add(phase), end.sub(len)] } {
                let off = d as usize - left as usize;
                let check_bounds = |name: &str| {
                    let rw = unsafe { core::slice::from_raw_parts(left, rw_len) };
                    assert!(
                        rw[..off] == cc[..off] && rw[off + len..] == cc[off + len..],
                        "{name} len={len} phase={phase} wrote out of bounds"
                    );
                };
                unsafe {
                    assert_fill_and_zero_pad(
                        d,
                        len,
                        b"faststrings\0",
                        format_args!("len={len} phase={phase}"),
                        &check_bounds,
                    );
                    core::ptr::write_bytes(d, 0xCC, len);
                }
            }
        }
    }
}

#[cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]
#[test]
fn test_large_dc_zva_copy_and_memmem_guard_pages_no_sigsegv() {
    // Verifies strict `[ptr, ptr + n)` bounds against `PROT_NONE` on BOTH left and right edges
    // for large `memset` (`0` / `0x100` / non-zero -> AArch64 `dc zva`), `memcpy`, `memmove`,
    // `strncpy`/`stpncpy` zero-pad, and long-needle short-span `memmem` Two-Way fallback.
    let src_map = guard_pages::GuardPages::new();
    let dst_map = guard_pages::GuardPages::new();
    let page = src_map.page;
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    let lens = [
        257usize,
        319,
        320,
        321,
        384,
        511,
        512,
        513,
        640,
        1023,
        1024,
        1025,
        page - 1,
        page,
        page + 1,
        page + 63,
        2 * page - 1,
        2 * page,
        2 * page + 63,
    ];

    // Populate all 3 RW pages of `src_map` once before read-only copy/pad sweeps.
    unsafe {
        for i in 0..3 * page {
            *s_left.add(i) = b'a' + (i % 23) as u8;
        }
    }

    for &len in &lens {
        unsafe {
            // `memset` (including `0` and `0x100` for `dc zva`) and `strncpy`/`stpncpy` zero-pad,
            // flush-left and flush-right against `PROT_NONE`.
            for d in [d_left, d_end.sub(len)] {
                assert_fill_and_zero_pad(d, len, b"hi\0", format_args!("guard len={len}"), &|_| {});
            }

            // `memcpy` & disjoint `memmove` flush-left/right and unaligned-against-guard.
            for &(s, d) in &[
                (s_left, d_end.sub(len)),
                (s_end.sub(len), d_left),
                (s_end.sub(len), d_end.sub(len)),
            ] {
                for (name, f, poison) in [
                    ("memcpy", faststrings::memcpy as CopyN, 0x33),
                    ("memmove", faststrings::memmove as CopyN, 0x44),
                ] {
                    faststrings::memset(d, poison, len);
                    assert_eq!(f(d, s, len), d);
                    assert_eq!(
                        core::slice::from_raw_parts(d, len),
                        core::slice::from_raw_parts(s, len),
                        "guard {name} len={len}"
                    );
                }
            }
        }
    }

    // `memmem` short-span (`1..=64`) with long adversarial needle (`nlen = 1024`) flush-right
    // against `PROT_NONE`: trips amortized Two-Way fallback and must NOT read past `s_end`.
    let long_m = 1024usize;
    unsafe {
        let n_r = d_end.sub(long_m);
        faststrings::memset(n_r, i32::from(b'a'), long_m);
        *n_r.add(long_m - 2) = b'Z';
        for &span in &[1usize, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64] {
            let hlen = long_m + span - 1;
            let h_r = s_end.sub(hlen);
            faststrings::memset(h_r, i32::from(b'a'), hlen);
            assert!(
                faststrings::memmem(h_r, hlen, n_r, long_m).is_null(),
                "guard long-ndl short-span memmem miss span={span}"
            );
            *h_r.add(span - 1 + long_m - 2) = b'Z';
            assert_eq!(
                faststrings::memmem(h_r, hlen, n_r, long_m),
                h_r.add(span - 1),
                "guard long-ndl short-span memmem hit span={span}"
            );
        }

        // `memmem` cold one-shot prefilter (`1 <= span <= 64`) with `hay` flush against LEFT
        // `PROT_NONE` and `p2 + span` flush against RIGHT `PROT_NONE` (or 4 KiB page end):
        // verifies neither operand ever reaches backward onto `P - 1` or forward onto `P + 1`.
        for hlen in [4096usize, 3 * page] {
            for &span in &[1usize, 10, 32, 63, 64] {
                let nlen = hlen - span + 1;
                let n_buf = d_end.sub(nlen);
                faststrings::memset(s_left, i32::from(b'a'), hlen);
                faststrings::memset(n_buf, i32::from(b'a'), nlen);
                *n_buf.add(nlen - 1) = b'Z';
                assert!(
                    faststrings::memmem(s_left, hlen, n_buf, nlen).is_null(),
                    "guard dual-edge memmem miss hlen={hlen} span={span}"
                );
                *s_left.add(span - 1 + nlen - 1) = b'Z';
                assert_eq!(
                    faststrings::memmem(s_left, hlen, n_buf, nlen),
                    s_left.add(span - 1),
                    "guard dual-edge memmem hit hlen={hlen} span={span}"
                );
            }
        }
    }
}
