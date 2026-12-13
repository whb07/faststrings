//! Ultra-fast `#![no_std]` straight-assembly memory and C-string primitives tuned for
//! production fleet size distributions (P50 = 8–16B, P80 = 24–32B, P85 = 64–128B,
//! P90 = 128–256B).
//!
//! Provides both raw-pointer `extern "C"` functions with standard C `<string.h>`
//! contracts (callable directly from Rust or via function pointer with zero trampoline
//! overhead) and safe Rust slice / [`CStr`] helpers.
//!
//! # Features
//!
//! - `c-abi`: export `#[no_mangle] extern "C"` drop-in symbols (`memcpy`, `memset`,
//!   `memcmp`, `strlen`, `strchr`, `strrchr`, `strcpy`).
//! - `mte-safe`: on `AArch64`, restrict NUL-terminated string scans to 16-byte-aligned-only
//!   loads so scans never cross an Arm MTE 16-byte memory tagging granule.
//!
//! # Hardening & Sanitizers
//!
//! - All `AArch64` assembly entry points begin with `hint #34` (`bti c`) for Linux BTI
//!   compatibility (a free NOP on Apple Silicon / ARMv8.0–8.4).
//! - Under Miri (`#[cfg(miri)]`) and `AddressSanitizer` (`-Zsanitizer=address`),
//!   all routines automatically route to the portable Rust fallbacks so sanitizer and
//!   interpreter runs work cleanly out of the box.

#![no_std]

#[allow(missing_docs, clippy::missing_safety_doc)]
mod arch;
#[cfg(feature = "c-abi")]
mod c_abi;
#[allow(missing_docs, clippy::missing_safety_doc)]
pub(crate) mod portable;

use core::cmp::Ordering;
use core::ffi::CStr;

/// Copies `n` bytes from `src` to `dst`. The memory regions must not overlap.
///
/// Returns `dst`. When `n == 0`, neither pointer is dereferenced.
///
/// # Safety
///
/// - When `n > 0`, `src` must be valid for reads of `n` bytes and `dst` must be
///   valid for writes of `n` bytes.
/// - The regions `[src, src + n)` and `[dst, dst + n)` must not overlap.
pub use arch::memcpy;

/// Fills `n` bytes starting at `dst` with `c as u8`.
///
/// Returns `dst`. When `n == 0`, `dst` is not dereferenced.
///
/// # Safety
///
/// - When `n > 0`, `dst` must be valid for writes of `n` bytes.
pub use arch::memset;

/// Compares `n` unsigned bytes starting at `a` and `b`.
///
/// Returns `< 0` if `a < b`, `0` if equal, or `> 0` if `a > b`.
/// When `n == 0`, returns `0` without dereferencing `a` or `b`.
///
/// # Safety
///
/// - When `n > 0`, `a` and `b` must each be valid for reads of `n` bytes.
pub use arch::memcmp;

/// Returns the length in bytes of the NUL-terminated string starting at `s`,
/// excluding the terminating NUL byte.
///
/// # Safety
///
/// - `s` must point to a valid NUL-terminated byte sequence within mapped memory.
pub use arch::strlen;

/// Finds the first occurrence of `c as u8` in the NUL-terminated string `s`.
///
/// The terminating NUL byte is considered part of the string: if `(c as u8) == 0`,
/// returns a pointer to the terminator. Returns null if not found.
///
/// # Safety
///
/// - `s` must point to a valid NUL-terminated byte sequence within mapped memory.
pub use arch::strchr;

/// Finds the last occurrence of `c as u8` in the NUL-terminated string `s`.
///
/// The terminating NUL byte is considered part of the string: if `(c as u8) == 0`,
/// returns a pointer to the terminator. Returns null if not found.
///
/// # Safety
///
/// - `s` must point to a valid NUL-terminated byte sequence within mapped memory.
pub use arch::strrchr;

/// Copies the NUL-terminated string from `src` to `dst`, including the terminating NUL.
///
/// Returns `dst`. Never writes beyond `dst + strlen(src) + 1`.
///
/// # Safety
///
/// - `src` must point to a valid NUL-terminated byte sequence.
/// - `dst` must be valid for writes of `strlen(src) + 1` bytes.
/// - The source and destination regions must not overlap.
pub use arch::strcpy;

/// Copies all bytes from `src` into `dst`.
///
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn copy_bytes(dst: &mut [u8], src: &[u8]) {
    assert_eq!(
        dst.len(),
        src.len(),
        "source and destination slice lengths must match"
    );
    // SAFETY: Both slices have identical length and Rust's aliasing rules
    // guarantee non-overlap between `&mut [u8]` and `&[u8]`.
    unsafe {
        memcpy(dst.as_mut_ptr(), src.as_ptr(), src.len());
    }
}

/// Fills every byte of `dst` with `value`.
#[inline]
pub fn fill_bytes(dst: &mut [u8], value: u8) {
    // SAFETY: `dst` is valid for writes of `dst.len()` bytes.
    unsafe {
        memset(dst.as_mut_ptr(), i32::from(value), dst.len());
    }
}

/// Lexicographically compares two byte slices.
#[inline]
#[must_use]
pub fn compare_bytes(a: &[u8], b: &[u8]) -> Ordering {
    let min_len = a.len().min(b.len());
    // SAFETY: Both slices are valid for reads of at least `min_len` bytes.
    let cmp = unsafe { memcmp(a.as_ptr(), b.as_ptr(), min_len) };
    cmp.cmp(&0).then_with(|| a.len().cmp(&b.len()))
}

/// Computes the byte length of a [`CStr`], excluding the NUL terminator.
#[inline]
#[must_use]
pub fn cstr_len(s: &CStr) -> usize {
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence.
    unsafe { strlen(s.as_ptr().cast::<u8>()) }
}

/// Finds the byte offset of the first occurrence of `needle` in `s`.
///
/// If `needle == 0`, returns `Some(cstr_len(s))`.
#[inline]
#[must_use]
pub fn cstr_find_byte(s: &CStr, needle: u8) -> Option<usize> {
    let base = s.as_ptr().cast::<u8>();
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence.
    let found = unsafe { strchr(base, i32::from(needle)) };
    if found.is_null() {
        None
    } else {
        // SAFETY: `found` points within the same allocation at or after `base`.
        Some(unsafe { found.offset_from_unsigned(base) })
    }
}

/// Finds the byte offset of the last occurrence of `needle` in `s`.
///
/// If `needle == 0`, returns `Some(cstr_len(s))`.
#[inline]
#[must_use]
pub fn cstr_rfind_byte(s: &CStr, needle: u8) -> Option<usize> {
    let base = s.as_ptr().cast::<u8>();
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence.
    let found = unsafe { strrchr(base, i32::from(needle)) };
    if found.is_null() {
        None
    } else {
        // SAFETY: `found` points within the same allocation at or after `base`.
        Some(unsafe { found.offset_from_unsigned(base) })
    }
}
