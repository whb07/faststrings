//! Feature-gated C ABI drop-in symbol exports (`feature = "c-abi"`).

use core::ffi::{c_char, c_int, c_void};

/// C ABI `memcpy`.
///
/// # Safety
///
/// Standard C `memcpy` contract: non-overlapping valid ranges when `n > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memcpy` contract.
    unsafe { crate::arch::memcpy(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_void>() }
}

/// C ABI `memset`.
///
/// # Safety
///
/// Standard C `memset` contract: `dst` valid for `n` byte writes when `n > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memset` contract.
    unsafe { crate::arch::memset(dst.cast::<u8>(), c, n).cast::<c_void>() }
}

/// C ABI `memcmp`.
///
/// # Safety
///
/// Standard C `memcmp` contract: `a` and `b` valid for `n` byte reads when `n > 0`.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
    // SAFETY: Caller upholds the C `memcmp` contract.
    unsafe { crate::arch::memcmp(a.cast::<u8>(), b.cast::<u8>(), n) }
}

/// C ABI `strlen`.
///
/// # Safety
///
/// Standard C `strlen` contract: `s` points to a valid NUL-terminated string.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strlen(s: *const c_char) -> usize {
    // SAFETY: Caller upholds the C `strlen` contract.
    unsafe { crate::arch::strlen(s.cast::<u8>()) }
}

/// C ABI `strchr`.
///
/// # Safety
///
/// Standard C `strchr` contract: `s` points to a valid NUL-terminated string.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strchr(s: *const c_char, c: c_int) -> *mut c_char {
    // SAFETY: Caller upholds the C `strchr` contract; C `strchr` returns `char *`.
    unsafe {
        crate::arch::strchr(s.cast::<u8>(), c)
            .cast::<c_char>()
            .cast_mut()
    }
}

/// C ABI `strrchr`.
///
/// # Safety
///
/// Standard C `strrchr` contract: `s` points to a valid NUL-terminated string.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strrchr(s: *const c_char, c: c_int) -> *mut c_char {
    // SAFETY: Caller upholds the C `strrchr` contract; C `strrchr` returns `char *`.
    unsafe {
        crate::arch::strrchr(s.cast::<u8>(), c)
            .cast::<c_char>()
            .cast_mut()
    }
}

/// C ABI `strcpy`.
///
/// # Safety
///
/// Standard C `strcpy` contract: `src` is NUL-terminated, `dst` holds `strlen(src) + 1` bytes, non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char {
    // SAFETY: Caller upholds the C `strcpy` contract.
    unsafe { crate::arch::strcpy(dst.cast::<u8>(), src.cast::<u8>()).cast::<c_char>() }
}

/// C ABI `memmove`.
///
/// # Safety
///
/// Standard C `memmove` contract: valid ranges of `n` bytes when `n > 0` (may overlap).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memmove` contract.
    unsafe { crate::arch::memmove(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_void>() }
}

/// C ABI `memchr`.
///
/// # Safety
///
/// Standard C `memchr` contract: `s` valid for `n` byte reads when `n > 0`.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memchr` contract; C `memchr` returns `void *`.
    unsafe {
        crate::arch::memchr(s.cast::<u8>(), c, n)
            .cast::<c_void>()
            .cast_mut()
    }
}

/// C ABI `memrchr`.
///
/// # Safety
///
/// Standard GNU/BSD `memrchr` contract: `s` valid for `n` byte reads when `n > 0`.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memrchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the `memrchr` contract; returns `void *`.
    unsafe {
        crate::arch::memrchr(s.cast::<u8>(), c, n)
            .cast::<c_void>()
            .cast_mut()
    }
}

/// C ABI `strcmp`.
///
/// # Safety
///
/// Standard C `strcmp` contract: `a` and `b` point to valid NUL-terminated strings.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcmp(a: *const c_char, b: *const c_char) -> c_int {
    // SAFETY: Caller upholds the C `strcmp` contract.
    unsafe { crate::arch::strcmp(a.cast::<u8>(), b.cast::<u8>()) }
}

/// C ABI `strncmp`.
///
/// # Safety
///
/// Standard C `strncmp` contract: `a` and `b` valid for reads up to `n` bytes or NUL.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    // SAFETY: Caller upholds the C `strncmp` contract.
    unsafe { crate::arch::strncmp(a.cast::<u8>(), b.cast::<u8>(), n) }
}

/// C ABI `strnlen`.
///
/// # Safety
///
/// Standard POSIX `strnlen` contract: `s` valid for reads up to `maxlen` bytes or NUL.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strnlen(s: *const c_char, maxlen: usize) -> usize {
    // SAFETY: Caller upholds the POSIX `strnlen` contract.
    unsafe { crate::arch::strnlen(s.cast::<u8>(), maxlen) }
}

/// C ABI `strchrnul`.
///
/// # Safety
///
/// Standard GNU/POSIX `strchrnul` contract: `s` points to a valid NUL-terminated string.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strchrnul(s: *const c_char, c: c_int) -> *mut c_char {
    // SAFETY: Caller upholds the `strchrnul` contract; returns `char *`.
    unsafe {
        crate::arch::strchrnul(s.cast::<u8>(), c)
            .cast::<c_char>()
            .cast_mut()
    }
}
