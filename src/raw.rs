//! Raw-pointer memory kernels with C semantics.
//!
//! These are the length-bounded routines the safe API is built on. They read
//! and write exactly the `n` bytes named (never past them), so they are safe
//! to use on any valid allocation, including at the end of a page.

use crate::scan::{Eq, Mismatch, first, last};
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
#[inline(always)]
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
