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
//! - `c-abi`: export `#[no_mangle] extern "C"` drop-in symbols (`memcpy`, `memmove`,
//!   `memset`, `memcmp`, `memchr`, `memrchr`, `strlen`, `strnlen`, `strchr`, `strchrnul`,
//!   `strrchr`, `strcmp`, `strncmp`, `strcpy`).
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

/// Copies `n` bytes from `src` to `dst`; the memory regions may overlap.
///
/// Returns `dst`. When `n == 0`, neither pointer is dereferenced.
///
/// # Safety
///
/// - When `n > 0`, `src` must be valid for reads of `n` bytes and `dst` must be
///   valid for writes of `n` bytes.
pub use arch::memmove;

/// Finds the first occurrence of `c as u8` in the first `n` bytes of `s`.
///
/// Returns null if not found or when `n == 0` (without dereferencing `s`).
/// Obeys the C11 §7.24.5.1 / POSIX sequential-stop guarantee: stops as soon as `c as u8` is
/// found without faulting on unmapped pages past the match, even when `n` exceeds the
/// allocation size (including `usize::MAX`).
///
/// # Safety
///
/// - When `n > 0`, `s` must be valid for reads up to `n` bytes or the first occurrence of
///   `c as u8`, whichever comes first.
pub use arch::memchr;

/// Finds the last occurrence of `c as u8` in the first `n` bytes of `s`.
///
/// Returns null if not found or when `n == 0` (without dereferencing `s`).
/// Never reads outside `[s, s + n)`.
///
/// # Safety
///
/// - When `n > 0`, `s` must be valid for reads of `n` bytes.
pub use arch::memrchr;

/// Lexicographically compares two NUL-terminated unsigned byte strings `a` and `b`.
///
/// Returns `< 0` if `a < b`, `0` if equal, or `> 0` if `a > b`.
///
/// # Safety
///
/// - Both `a` and `b` must point to valid NUL-terminated byte sequences in mapped memory.
pub use arch::strcmp;

/// Lexicographically compares at most `n` unsigned bytes of NUL-terminated strings `a` and `b`.
///
/// Returns `< 0` if `a < b`, `0` if equal (or `n == 0`), or `> 0` if `a > b`.
/// When `n == 0`, neither pointer is dereferenced.
///
/// # Safety
///
/// - When `n > 0`, `a` and `b` must each be valid for reads up to `n` bytes or their
///   respective terminating NUL byte, whichever comes first.
pub use arch::strncmp;

/// Returns the length in bytes of the NUL-terminated string `s`, bounded above by `maxlen`.
///
/// When `maxlen == 0`, returns `0` without dereferencing `s`.
///
/// # Safety
///
/// - When `maxlen > 0`, `s` must be valid for reads up to `maxlen` bytes or its
///   terminating NUL byte, whichever comes first.
pub use arch::strnlen;

/// Finds the first occurrence of `c as u8` in the NUL-terminated string `s`, or returns
/// a pointer to the terminating NUL byte if `c as u8` is not present.
///
/// # Safety
///
/// - `s` must point to a valid NUL-terminated byte sequence within mapped memory.
pub use arch::strchrnul;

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

#[inline]
unsafe fn ptr_offset_opt(base: *const u8, found: *const u8) -> Option<usize> {
    if found.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `found` lies in the same allocation at or after `base`.
        Some(unsafe { found.offset_from_unsigned(base) })
    }
}

/// Finds the byte offset of the first occurrence of `needle` in `s`.
///
/// If `needle == 0`, returns `Some(cstr_len(s))`.
#[inline]
#[must_use]
pub fn cstr_find_byte(s: &CStr, needle: u8) -> Option<usize> {
    let base = s.as_ptr().cast::<u8>();
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence, and any non-null
    // pointer returned by `strchr` points within `s` at or after `base`.
    unsafe { ptr_offset_opt(base, strchr(base, i32::from(needle))) }
}

/// Finds the byte offset of the last occurrence of `needle` in `s`.
///
/// If `needle == 0`, returns `Some(cstr_len(s))`.
#[inline]
#[must_use]
pub fn cstr_rfind_byte(s: &CStr, needle: u8) -> Option<usize> {
    let base = s.as_ptr().cast::<u8>();
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence, and any non-null
    // pointer returned by `strrchr` points within `s` at or after `base`.
    unsafe { ptr_offset_opt(base, strrchr(base, i32::from(needle))) }
}

/// Copies `len` bytes from `buf[src_start..src_start + len]` to `buf[dst_start..dst_start + len]`.
///
/// The source and destination ranges may overlap. Panics if either range is out of bounds.
#[inline]
pub fn copy_within_bytes(buf: &mut [u8], src_start: usize, dst_start: usize, len: usize) {
    assert!(
        src_start.checked_add(len).is_some_and(|e| e <= buf.len()),
        "source range out of bounds"
    );
    assert!(
        dst_start.checked_add(len).is_some_and(|e| e <= buf.len()),
        "destination range out of bounds"
    );
    let ptr = buf.as_mut_ptr();
    // SAFETY: Both ranges are checked to be in-bounds of `buf`, and `memmove` permits overlap.
    unsafe {
        memmove(ptr.add(dst_start), ptr.add(src_start), len);
    }
}

/// Finds the byte offset of the first occurrence of `needle` in `haystack`.
#[inline]
#[must_use]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let base = haystack.as_ptr();
    // SAFETY: `haystack` is valid for reads of `haystack.len()` bytes, and any non-null
    // pointer returned by `memchr` points within `haystack` at or after `base`.
    unsafe { ptr_offset_opt(base, memchr(base, i32::from(needle), haystack.len())) }
}

/// Finds the byte offset of the last occurrence of `needle` in `haystack`.
#[inline]
#[must_use]
pub fn rfind_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let base = haystack.as_ptr();
    // SAFETY: `haystack` is valid for reads of `haystack.len()` bytes, and any non-null
    // pointer returned by `memrchr` points within `haystack` at or after `base`.
    unsafe { ptr_offset_opt(base, memrchr(base, i32::from(needle), haystack.len())) }
}

/// Lexicographically compares two [`CStr`] values as unsigned byte sequences.
#[inline]
#[must_use]
pub fn cstr_compare(a: &CStr, b: &CStr) -> Ordering {
    // SAFETY: Both `CStr` values guarantee valid NUL-terminated byte sequences.
    unsafe { strcmp(a.as_ptr().cast::<u8>(), b.as_ptr().cast::<u8>()) }.cmp(&0)
}

/// Lexicographically compares at most `max_len` bytes of two [`CStr`] values.
#[inline]
#[must_use]
pub fn cstr_compare_n(a: &CStr, b: &CStr, max_len: usize) -> Ordering {
    // SAFETY: Both `CStr` values guarantee valid NUL-terminated byte sequences.
    unsafe { strncmp(a.as_ptr().cast::<u8>(), b.as_ptr().cast::<u8>(), max_len) }.cmp(&0)
}

/// Computes the byte length of a [`CStr`], bounded above by `max_len`.
#[inline]
#[must_use]
pub fn cstr_len_bounded(s: &CStr, max_len: usize) -> usize {
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence.
    unsafe { strnlen(s.as_ptr().cast::<u8>(), max_len) }
}

/// Finds the byte offset of the first occurrence of `needle` in `s`, or returns `cstr_len(s)`.
#[inline]
#[must_use]
pub fn cstr_find_byte_or_end(s: &CStr, needle: u8) -> usize {
    let base = s.as_ptr().cast::<u8>();
    // SAFETY: `CStr` guarantees a valid NUL-terminated byte sequence.
    let found = unsafe { strchrnul(base, i32::from(needle)) };
    // SAFETY: `found` points within `s` at or after `base`.
    unsafe { found.offset_from_unsigned(base) }
}
