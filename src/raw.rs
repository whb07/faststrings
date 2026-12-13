//! Raw-pointer memory kernels with C semantics.
//!
//! These are the length-bounded routines the safe API is built on. They
//! write exactly the `n` bytes named and never read across a page boundary
//! outside them, so they are safe to use on any valid allocation, including
//! at the end of a page. (On aarch64, `memchr` and `memrchr` of fewer than
//! 16 bytes load one 16-byte vector that may extend past the range inside
//! its page; the `strict-bounds` feature turns that off.)

#[cfg(target_arch = "x86_64")]
use crate::scan::Mismatch;
use crate::scan::{Eq, first, last};
use crate::vector::Vector;

/// C `memcpy`: copies `n` bytes from `src` to `dest`; returns `dest`.
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n` bytes, and the
/// ranges must not overlap.
#[inline(always)]
pub unsafe fn memcpy(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe { crate::memcpy::memcpy(dest, src, n) }
}

/// C `memmove`: copies `n` bytes from `src` to `dest`, which may overlap;
/// returns `dest`.
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n` bytes.
#[inline(always)]
pub unsafe fn memmove(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe { crate::memmove::memmove(dest, src, n) }
}

/// C `memset`: sets `n` bytes at `dest` to `c`; returns `dest`.
///
/// # Safety
///
/// `dest` must be valid for writes of `n` bytes.
#[cfg_attr(target_arch = "aarch64", inline)]
#[cfg_attr(not(target_arch = "aarch64"), inline(always))]
pub unsafe fn memset(dest: *mut u8, c: u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe { crate::memset::memset(dest, c, n) }
}

crate::arch::simd_kernel! {
    /// C `memcmp`: the difference of the first differing bytes (as `u8`), or 0.
    ///
    /// # Safety
    ///
    /// `a` and `b` must be valid for reads of `n` bytes.
    pub unsafe fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 = memcmp_g;
    /// C `memchr`: index of the first byte equal to `c` in `[s, s + n)`.
    ///
    /// # Safety
    ///
    /// `s` must be valid for reads of `n` bytes.
    pub unsafe fn memchr(s: *const u8, c: u8, n: usize) -> Option<usize> = memchr_g;
    /// GNU `memrchr`: index of the last byte equal to `c` in `[s, s + n)`.
    ///
    /// # Safety
    ///
    /// `s` must be valid for reads of `n` bytes.
    pub unsafe fn memrchr(s: *const u8, c: u8, n: usize) -> Option<usize> = memrchr_g;
}

/// `memcmp` body: byte difference at the first mismatch.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn memcmp_g<V: Vector>(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: forwarded from the caller.
    unsafe {
        match first::<V, _>(Mismatch { a, b }, n) {
            Some(i) => *a.add(i) as i32 - *b.add(i) as i32,
            None => 0,
        }
    }
}

/// `memcmp` body on AArch64: GPR `ldp`/`cmp`/`ccmp` for short/medium buffers
/// and early mismatches, plus an unpaired-`ldr q` 128-byte NEON loop for large
/// buffers.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn memcmp_g<V: Vector>(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: forwarded from the caller.
    unsafe { aarch64_memcmp::memcmp_aarch64(a, b, n) }
}

#[cfg(target_arch = "aarch64")]
mod aarch64_memcmp {
    use core::arch::aarch64::*;

    use crate::arch::{load_q_off, out_of_line, pin};

    #[inline(always)]
    fn diff_u64(x: u64, y: u64) -> i32 {
        debug_assert!(x != y);
        let sh = (x ^ y).trailing_zeros() & !7;
        let d = ((x >> sh) & 0xff) as i32 - ((y >> sh) & 0xff) as i32;
        // SAFETY: `x != y` guarantees the lowest differing byte has `a != b`, so `d != 0`.
        if d == 0 {
            unsafe { core::hint::unreachable_unchecked() }
        }
        d
    }

    #[inline(always)]
    fn diff_u128(x: u128, y: u128) -> i32 {
        let (x0, y0) = (x as u64, y as u64);
        if x0 != y0 {
            diff_u64(x0, y0)
        } else {
            diff_u64((x >> 64) as u64, (y >> 64) as u64)
        }
    }

    #[inline(always)]
    unsafe fn cmp16_ne(a: *const u8, b: *const u8) -> Option<i32> {
        unsafe {
            let x = core::ptr::read_unaligned(a.cast::<u128>());
            let y = core::ptr::read_unaligned(b.cast::<u128>());
            if x == y { None } else { Some(diff_u128(x, y)) }
        }
    }

    #[inline(always)]
    unsafe fn cmp64_umaxp(a: *const u8, b: *const u8) -> u64 {
        unsafe {
            let d0 = veorq_u8(load_q_off::<0>(a), load_q_off::<0>(b));
            let d1 = veorq_u8(load_q_off::<16>(a), load_q_off::<16>(b));
            let m0 = vpmaxq_u8(d0, d1);
            let d2 = veorq_u8(load_q_off::<32>(a), load_q_off::<32>(b));
            let d3 = veorq_u8(load_q_off::<48>(a), load_q_off::<48>(b));
            let m1 = vpmaxq_u8(d2, d3);
            let m = vpmaxq_u8(m0, m1);
            let p = vpmaxq_u8(m, m);
            vgetq_lane_u64(vreinterpretq_u64_u8(p), 0)
        }
    }

    #[inline(always)]
    unsafe fn resolve_umaxp64(a: *const u8, b: *const u8, mask: u64) -> i32 {
        unsafe {
            let off = (mask.trailing_zeros() & !7) as usize;
            let x = core::ptr::read_unaligned(a.add(off).cast::<u64>());
            let y = core::ptr::read_unaligned(b.add(off).cast::<u64>());
            diff_u64(x, y)
        }
    }

    #[inline(always)]
    unsafe fn cmp64_ne(a: *const u8, b: *const u8) -> Option<i32> {
        unsafe {
            let m = cmp64_umaxp(a, b);
            (m != 0).then(|| resolve_umaxp64(a, b, m))
        }
    }

    /// 64-byte diff accumulator using unpaired `ldr q` on both inputs so
    /// unaligned pointers never emit page-straddling `ldp q, q`.
    #[inline(always)]
    unsafe fn diff_vec_64_unpaired(pa: *const u8, pb: *const u8) -> uint8x16_t {
        unsafe {
            let d0 = veorq_u8(load_q_off::<0>(pa), load_q_off::<0>(pb));
            let d1 = veorq_u8(load_q_off::<16>(pa), load_q_off::<16>(pb));
            let d2 = veorq_u8(load_q_off::<32>(pa), load_q_off::<32>(pb));
            let d3 = veorq_u8(load_q_off::<48>(pa), load_q_off::<48>(pb));
            vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3))
        }
    }

    /// 64-byte diff accumulator where `pa` is 32B-aligned (`vld1q_u8` -> `ldp q, q`)
    /// and `pb` uses unpaired `ldr q`.
    #[inline(always)]
    unsafe fn diff_vec_64_aligned_a(pa: *const u8, pb: *const u8) -> uint8x16_t {
        unsafe {
            let d0 = veorq_u8(vld1q_u8(pa), load_q_off::<0>(pb));
            let d1 = veorq_u8(vld1q_u8(pa.add(16)), load_q_off::<16>(pb));
            let d2 = veorq_u8(vld1q_u8(pa.add(32)), load_q_off::<32>(pb));
            let d3 = veorq_u8(vld1q_u8(pa.add(48)), load_q_off::<48>(pb));
            vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3))
        }
    }

    #[inline(always)]
    unsafe fn vec_nonzero(acc: uint8x16_t) -> bool {
        unsafe {
            let p = vpmaxq_u32(vreinterpretq_u32_u8(acc), vreinterpretq_u32_u8(acc));
            vgetq_lane_u64(vreinterpretq_u64_u32(p), 0) != 0
        }
    }

    #[inline(always)]
    unsafe fn any_diff_64_aligned_a(pa: *const u8, pb: *const u8) -> bool {
        unsafe { vec_nonzero(diff_vec_64_aligned_a(pa, pb)) }
    }

    #[inline(always)]
    unsafe fn diff_vec_128_unpaired(pa: *const u8, pb: *const u8) -> uint8x16_t {
        unsafe {
            vorrq_u8(
                diff_vec_64_unpaired(pa, pb),
                diff_vec_64_unpaired(pa.add(64), pb.add(64)),
            )
        }
    }

    #[inline(always)]
    unsafe fn resolve_diff_128(pa: *const u8, pb: *const u8) -> i32 {
        unsafe {
            if let Some(d) = cmp64_ne(pa, pb) {
                return d;
            }
            let m = cmp64_umaxp(pa.add(64), pb.add(64));
            resolve_umaxp64(pa.add(64), pb.add(64), m)
        }
    }

    /// Byte difference at the first mismatch of two words, or 0 when they
    /// are equal; no branch either way.
    #[inline(always)]
    fn diff_or_zero(x: u64, y: u64) -> i32 {
        // Equal words give a shift of `64 & 56 == 0` and equal low bytes.
        let sh = (x ^ y).trailing_zeros() & 56;
        ((x >> sh) & 0xff) as i32 - ((y >> sh) & 0xff) as i32
    }

    /// Result for two overlapping word pairs: the first pair decides unless
    /// it is equal. Branch-free, because whether (and where) short inputs
    /// differ is as unpredictable as their data.
    #[inline(always)]
    fn diff2(a0: u64, b0: u64, a1: u64, b1: u64) -> i32 {
        // The barriers keep LLVM from sinking the second pair's loads
        // behind a branch on the first pair.
        let (a1, b1) = (pin(a1), pin(b1));
        let first = a0 != b0;
        diff_or_zero(if first { a0 } else { a1 }, if first { b0 } else { b1 })
    }

    /// `memcmp` for `n < 16` (overlapping GPR loads per size class).
    #[inline(always)]
    unsafe fn memcmp_lt16(a: *const u8, b: *const u8, n: usize) -> i32 {
        // SAFETY: all loads lie inside [0, n).
        unsafe {
            if n >= 8 {
                let a0 = core::ptr::read_unaligned(a.cast::<u64>());
                let b0 = core::ptr::read_unaligned(b.cast::<u64>());
                let a1 = core::ptr::read_unaligned(a.add(n - 8).cast::<u64>());
                let b1 = core::ptr::read_unaligned(b.add(n - 8).cast::<u64>());
                return diff2(a0, b0, a1, b1);
            }
            if n >= 4 {
                let a0 = core::ptr::read_unaligned(a.cast::<u32>()) as u64;
                let b0 = core::ptr::read_unaligned(b.cast::<u32>()) as u64;
                let a1 = core::ptr::read_unaligned(a.add(n - 4).cast::<u32>()) as u64;
                let b1 = core::ptr::read_unaligned(b.add(n - 4).cast::<u32>()) as u64;
                return diff2(a0, b0, a1, b1);
            }
            if n == 0 {
                return 0;
            }
            // 1..=3 bytes: first, middle and last byte as one word.
            let (h, l) = (n >> 1, n - 1);
            let x = *a as u64 | (*a.add(h) as u64) << 8 | (*a.add(l) as u64) << 16;
            let y = *b as u64 | (*b.add(h) as u64) << 8 | (*b.add(l) as u64) << 16;
            diff_or_zero(x, y)
        }
    }

    /// Pure leaf `memcmp` on AArch64 (zero stack frame, zero callee-saved spills).
    #[inline(always)]
    pub(super) unsafe fn memcmp_aarch64(a: *const u8, b: *const u8, n: usize) -> i32 {
        // SAFETY: all loads lie inside [0, n).
        unsafe {
            // The helper is specialized by the range of `n` at each call.
            if n < 8 {
                out_of_line();
                return memcmp_lt16(a, b, n);
            }
            if n < 16 {
                out_of_line();
                return memcmp_lt16(a, b, n);
            }

            // The first 16 bytes are compared before any further size
            // dispatch: comparisons that fail usually fail right there, and
            // those calls then never reach the size-class branches (which
            // are hard to predict when sizes vary).
            // The first 16 bytes are compared before any further size
            // dispatch: comparisons that fail usually fail right there, and
            // those calls then never reach the size-class branches (which
            // are hard to predict when sizes vary). General-purpose
            // registers resolve this branch several cycles earlier than a
            // NEON reduction would, which is what a misprediction costs.
            if let Some(d) = cmp16_ne(a, b) {
                return d;
            }
            // From here on equal inputs are the fall-through path of every
            // class; the mismatch resolution sits out of line.
            if n <= 32 {
                let (ta, tb) = (a.add(n - 16), b.add(n - 16));
                if vec_nonzero(veorq_u8(vld1q_u8(ta), vld1q_u8(tb))) {
                    out_of_line();
                    return cmp16_ne(ta, tb).unwrap_or(0);
                }
                return 0;
            }
            // `n > 32`: every class needs `[16, 32)`; checking it here lets
            // an early mismatch skip the ladder. Below, `[0, 32)` is equal.
            if let Some(d) = cmp16_ne(a.add(16), b.add(16)) {
                return d;
            }
            if n <= 64 {
                out_of_line();
                let (ta, tb) = (a.add(n - 32), b.add(n - 32));
                let d2 = veorq_u8(load_q_off::<0>(ta), load_q_off::<0>(tb));
                let d3 = veorq_u8(load_q_off::<16>(ta), load_q_off::<16>(tb));
                if vec_nonzero(vorrq_u8(d2, d3)) {
                    out_of_line();
                    if let Some(d) = cmp16_ne(ta, tb) {
                        return d;
                    }
                    return cmp16_ne(ta.add(16), tb.add(16)).unwrap_or(0);
                }
                return 0;
            }
            if n <= 128 {
                out_of_line();
                let d2 = veorq_u8(load_q_off::<32>(a), load_q_off::<32>(b));
                let d3 = veorq_u8(load_q_off::<48>(a), load_q_off::<48>(b));
                let acc = vorrq_u8(
                    vorrq_u8(d2, d3),
                    diff_vec_64_unpaired(a.add(n - 64), b.add(n - 64)),
                );
                if vec_nonzero(acc) {
                    out_of_line();
                    // In this order the first unequal block holds the first
                    // mismatch (the tail may start before byte 64, but then
                    // everything before it is already equal).
                    if let Some(d) = cmp16_ne(a.add(32), b.add(32)) {
                        return d;
                    }
                    if let Some(d) = cmp16_ne(a.add(48), b.add(48)) {
                        return d;
                    }
                    return cmp64_ne(a.add(n - 64), b.add(n - 64)).unwrap_or(0);
                }
                return 0;
            }
            if n <= 192 {
                out_of_line();
                let d2 = veorq_u8(load_q_off::<32>(a), load_q_off::<32>(b));
                let d3 = veorq_u8(load_q_off::<48>(a), load_q_off::<48>(b));
                let a1 = diff_vec_64_unpaired(a.add(64), b.add(64));
                let a2 = diff_vec_64_unpaired(a.add(n - 64), b.add(n - 64));
                if vec_nonzero(vorrq_u8(vorrq_u8(vorrq_u8(d2, d3), a1), a2)) {
                    out_of_line();
                    if let Some(d) = cmp64_ne(a, b) {
                        return d;
                    }
                    if let Some(d) = cmp64_ne(a.add(64), b.add(64)) {
                        return d;
                    }
                    return cmp64_ne(a.add(n - 64), b.add(n - 64)).unwrap_or(0);
                }
                return 0;
            }
            if n <= 256 {
                out_of_line();
                let d2 = veorq_u8(load_q_off::<32>(a), load_q_off::<32>(b));
                let d3 = veorq_u8(load_q_off::<48>(a), load_q_off::<48>(b));
                let acc0 = vorrq_u8(vorrq_u8(d2, d3), diff_vec_64_unpaired(a.add(64), b.add(64)));
                let ta = a.add(n - 128);
                let tb = b.add(n - 128);
                let acc1 = diff_vec_128_unpaired(ta, tb);
                if vec_nonzero(vorrq_u8(acc0, acc1)) {
                    out_of_line();
                    if vec_nonzero(acc0) {
                        return resolve_diff_128(a, b);
                    }
                    return resolve_diff_128(ta, tb);
                }
                return 0;
            }

            // Large buffers (`n > 256`, `[0, 32)` equal): align `pa` to 32B
            // and stream 64B NEON chunks (`ldp q, q` on `pa`, unpaired
            // `ldr q` on `pb`).
            let adv = 32 - (a.addr() & 31);
            let mut pa = a.add(adv);
            let mut pb = b.add(adv);
            let mut rem = n - adv;

            while rem > 64 {
                if any_diff_64_aligned_a(pa, pb) {
                    let m = cmp64_umaxp(pa, pb);
                    return resolve_umaxp64(pa, pb, m);
                }
                pa = pa.add(64);
                pb = pb.add(64);
                rem -= 64;
            }
            cmp64_ne(a.add(n - 64), b.add(n - 64)).unwrap_or(0)
        }
    }
}

#[inline(always)]
unsafe fn memchr_g<V: Vector>(p: *const u8, c: u8, n: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe { first::<V, _>(Eq { p, c }, n) }
}

#[inline(always)]
unsafe fn memrchr_g<V: Vector>(p: *const u8, c: u8, n: usize) -> Option<usize> {
    // SAFETY: forwarded from the caller.
    unsafe { last::<V, _>(Eq { p, c }, n) }
}
