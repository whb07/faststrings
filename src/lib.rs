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
//! - `c-abi`: export `#[no_mangle] extern "C"` drop-in symbols (`memcpy`, `memccpy`, `memmove`,
//!   `memset`, `memcmp`, `memchr`, `memrchr`, `memmem`, `strlen`, `strnlen`, `strchr`,
//!   `strchrnul`, `strrchr`, `strstr`, `strspn`, `strcspn`, `strpbrk`, `strcmp`, `strncmp`,
//!   `strcpy`, `stpcpy`, `strncpy`, `stpncpy`).
//! - `mte-safe`: on `AArch64`, restrict the scans of every routine that may over-read (all string
//!   routines, `memchr`, `memrchr` and `memccpy`) to 16-byte-aligned loads, so they never cross an
//!   Arm MTE 16-byte memory tagging granule.
//!
//! # Hardening & Sanitizers
//!
//! - All assembly entry points begin with `hint #34` (`bti c`, Linux BTI) on `AArch64` and
//!   `endbr64` (Intel CET IBT) on `x86_64`.
//! - Under Miri (`#[cfg(miri)]`) and sanitizers (`-Zsanitizer=address`, `hwaddress` or `memory`),
//!   all routines automatically route to the portable Rust fallbacks so sanitizer and
//!   interpreter runs work cleanly out of the box.

#![no_std]

#[allow(missing_docs, clippy::missing_safety_doc)]
mod arch;
#[cfg(feature = "c-abi")]
mod c_abi;
#[allow(missing_docs, clippy::missing_safety_doc)]
pub(crate) mod portable;
pub(crate) mod twoway;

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
/// Never crosses a 4 KiB page boundary outside `[s, s + n)` (and under `--features mte-safe`
/// on `AArch64`, never crosses a 16-byte MTE granule outside `[s, s + n)`).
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

/// Copies the NUL-terminated string `src` (including the terminating NUL) into `dst`,
/// returning a pointer to the terminating NUL byte written in `dst`.
///
/// # Safety
///
/// - `src` must point to a valid NUL-terminated byte sequence.
/// - `dst` must be valid for writes of `strlen(src) + 1` bytes.
/// - The source and destination regions must not overlap.
pub use arch::stpcpy;

/// Copies at most `n` bytes from `src` to `dst`, stopping at the first NUL byte in `src`,
/// and NUL-pads any remaining bytes up to `n`.
///
/// Always writes `n` bytes to `dst` (does not NUL-terminate if `strlen(src) >= n`).
/// Returns `dst`. When `n == 0`, neither pointer is dereferenced.
///
/// # Safety
///
/// - When `n > 0`, `dst` must be valid for writes of `n` bytes and `src` must be valid for
///   reads up to `n` bytes or its terminating NUL byte, whichever comes first.
/// - The source and destination regions must not overlap.
pub use arch::strncpy;

/// Copies at most `n` bytes from `src` to `dst`, stopping at the first NUL byte in `src`,
/// and NUL-pads any remaining bytes up to `n`.
///
/// Returns a pointer to the first NUL byte written to `dst`, or `dst + n` if no NUL byte
/// was encountered within `n` bytes. When `n == 0`, returns `dst` without dereferencing.
///
/// # Safety
///
/// - When `n > 0`, `dst` must be valid for writes of `n` bytes and `src` must be valid for
///   reads up to `n` bytes or its terminating NUL byte, whichever comes first.
/// - The source and destination regions must not overlap.
pub use arch::stpncpy;

/// Finds the first occurrence of the NUL-terminated string `needle` in the NUL-terminated
/// string `haystack`.
///
/// Returns `haystack` if `needle` is empty, or null if `needle` is not found.
///
/// # Safety
///
/// - Both `haystack` and `needle` must point to valid NUL-terminated byte sequences in
///   mapped memory.
pub use arch::strstr;

/// Finds the first occurrence of `needle[..nlen]` inside `haystack[..hlen]`.
///
/// Returns `haystack` when `nlen == 0` (without dereferencing either pointer), or null
/// when `nlen > hlen` or `needle` is not found. Never reads outside `[haystack, haystack + hlen)`
/// or `[needle, needle + nlen)`.
///
/// # Safety
///
/// - When `nlen > 0` and `hlen >= nlen`, `haystack` must be valid for reads of `hlen` bytes
///   and `needle` must be valid for reads of `nlen` bytes.
pub use arch::memmem;

/// Copies up to `n` bytes from `src` to `dst`, stopping immediately after copying the first
/// occurrence of `c as u8`.
///
/// Returns a pointer to the byte immediately after the copied `c as u8` in `dst`, or null if
/// `c as u8` does not occur within the first `n` bytes (or when `n == 0`). Never writes beyond
/// the copied byte or `dst + n`, and never crosses a 4 KiB page boundary past `c` or `n`.
///
/// # Safety
///
/// - When `n > 0`, `src` must be valid for reads and `dst` valid for writes up to `n` bytes
///   or through the first occurrence of `c as u8`, whichever comes first.
/// - The source and destination regions must not overlap.
pub use arch::memccpy;

/// Returns the length in bytes of the maximum initial segment of NUL-terminated string `s`
/// consisting entirely of bytes present in NUL-terminated string `accept`.
///
/// # Safety
///
/// - Both `s` and `accept` must point to valid NUL-terminated byte sequences in mapped memory.
pub use arch::strspn;

/// Returns the length in bytes of the maximum initial segment of NUL-terminated string `s`
/// consisting entirely of bytes not present in NUL-terminated string `reject`.
///
/// # Safety
///
/// - Both `s` and `reject` must point to valid NUL-terminated byte sequences in mapped memory.
pub use arch::strcspn;

/// Finds the first occurrence in NUL-terminated string `s` of any byte present in
/// NUL-terminated string `accept`.
///
/// Returns null if no byte from `accept` occurs in `s` before its terminating NUL.
///
/// # Safety
///
/// - Both `s` and `accept` must point to valid NUL-terminated byte sequences in mapped memory.
pub use arch::strpbrk;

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

/// Finds the byte offset of the first occurrence of `needle` inside `haystack`.
///
/// Returns `Some(0)` if `needle` is empty.
#[inline]
#[must_use]
pub fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let base = haystack.as_ptr();
    // SAFETY: Both slices are valid for reads of their respective lengths, and any non-null
    // pointer returned by `memmem` lies within `haystack` at or after `base`.
    unsafe {
        ptr_offset_opt(
            base,
            memmem(base, haystack.len(), needle.as_ptr(), needle.len()),
        )
    }
}

/// Finds the byte offset of the first occurrence of `needle` inside `haystack`.
///
/// Returns `Some(0)` if `needle` is empty.
#[inline]
#[must_use]
pub fn cstr_find_substr(haystack: &CStr, needle: &CStr) -> Option<usize> {
    let base = haystack.as_ptr().cast::<u8>();
    // SAFETY: Both `CStr` values guarantee valid NUL-terminated byte sequences, and any
    // non-null pointer returned by `strstr` lies within `haystack` at or after `base`.
    unsafe { ptr_offset_opt(base, strstr(base, needle.as_ptr().cast::<u8>())) }
}

/// Copies up to `dst.len().min(src.len())` bytes from `src` into `dst`, stopping immediately
/// after copying `stop`.
///
/// Returns `Some(written)` (including the `stop` byte) if `stop` was found and copied, or
/// `None` if all `dst.len().min(src.len())` bytes were copied without encountering `stop`.
#[inline]
pub fn copy_until_byte(dst: &mut [u8], src: &[u8], stop: u8) -> Option<usize> {
    let n = dst.len().min(src.len());
    let base = dst.as_mut_ptr();
    // SAFETY: Both slices are valid for `n` bytes and Rust aliasing guarantees non-overlap.
    let end = unsafe { memccpy(base, src.as_ptr(), i32::from(stop), n) };
    // SAFETY: Any non-null pointer returned by `memccpy` lies in `[base, base + n]`.
    unsafe { ptr_offset_opt(base.cast_const(), end.cast_const()) }
}

/// Returns the byte length of the maximum initial prefix of `s` made solely of bytes in `accept`.
#[inline]
#[must_use]
pub fn cstr_span(s: &CStr, accept: &CStr) -> usize {
    // SAFETY: Both `CStr` values guarantee valid NUL-terminated byte sequences.
    unsafe { strspn(s.as_ptr().cast::<u8>(), accept.as_ptr().cast::<u8>()) }
}

/// Returns the byte length of the maximum initial prefix of `s` containing no byte from `reject`.
#[inline]
#[must_use]
pub fn cstr_cspan(s: &CStr, reject: &CStr) -> usize {
    // SAFETY: Both `CStr` values guarantee valid NUL-terminated byte sequences.
    unsafe { strcspn(s.as_ptr().cast::<u8>(), reject.as_ptr().cast::<u8>()) }
}

/// Finds the byte offset of the first byte in `s` that matches any byte in `accept`.
#[inline]
#[must_use]
pub fn cstr_find_any(s: &CStr, accept: &CStr) -> Option<usize> {
    let base = s.as_ptr().cast::<u8>();
    // SAFETY: Both `CStr` values guarantee valid NUL-terminated byte sequences, and any
    // non-null pointer returned by `strpbrk` lies within `s` at or after `base`.
    unsafe { ptr_offset_opt(base, strpbrk(base, accept.as_ptr().cast::<u8>())) }
}
