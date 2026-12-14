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

/// C ABI `stpcpy`.
///
/// # Safety
///
/// Standard POSIX `stpcpy` contract: `src` is NUL-terminated, `dst` holds `strlen(src) + 1` bytes, non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stpcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char {
    // SAFETY: Caller upholds the POSIX `stpcpy` contract.
    unsafe { crate::arch::stpcpy(dst.cast::<u8>(), src.cast::<u8>()).cast::<c_char>() }
}

/// C ABI `strncpy`.
///
/// # Safety
///
/// Standard C `strncpy` contract: `dst` valid for `n` byte writes, `src` readable up to `n` or NUL, non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
    // SAFETY: Caller upholds the C `strncpy` contract.
    unsafe { crate::arch::strncpy(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_char>() }
}

/// C ABI `stpncpy`.
///
/// # Safety
///
/// Standard POSIX `stpncpy` contract: `dst` valid for `n` byte writes, `src` readable up to `n` or NUL, non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stpncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
    // SAFETY: Caller upholds the POSIX `stpncpy` contract.
    unsafe { crate::arch::stpncpy(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_char>() }
}

/// C ABI `strstr`.
///
/// # Safety
///
/// Standard C `strstr` contract: both `haystack` and `needle` point to valid NUL-terminated strings.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strstr(haystack: *const c_char, needle: *const c_char) -> *mut c_char {
    // SAFETY: Caller upholds the C `strstr` contract; C `strstr` returns `char *`.
    unsafe {
        crate::arch::strstr(haystack.cast::<u8>(), needle.cast::<u8>())
            .cast::<c_char>()
            .cast_mut()
    }
}

/// C ABI `memmem`.
///
/// # Safety
///
/// Standard GNU/POSIX `memmem` contract: valid readable buffers when `nlen > 0` and `hlen >= nlen`.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmem(
    haystack: *const c_void,
    hlen: usize,
    needle: *const c_void,
    nlen: usize,
) -> *mut c_void {
    // SAFETY: Caller upholds the `memmem` contract; returns `void *`.
    unsafe {
        crate::arch::memmem(haystack.cast::<u8>(), hlen, needle.cast::<u8>(), nlen)
            .cast::<c_void>()
            .cast_mut()
    }
}

/// C ABI `memccpy`.
///
/// # Safety
///
/// Standard C23 / POSIX `memccpy` contract: non-overlapping valid ranges up to `n` or first `c`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memccpy(
    dst: *mut c_void,
    src: *const c_void,
    c: c_int,
    n: usize,
) -> *mut c_void {
    // SAFETY: Caller upholds the `memccpy` contract.
    unsafe { crate::arch::memccpy(dst.cast::<u8>(), src.cast::<u8>(), c, n).cast::<c_void>() }
}

/// C ABI `strspn`.
///
/// # Safety
///
/// Standard C `strspn` contract: both `s` and `accept` point to valid NUL-terminated strings.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strspn(s: *const c_char, accept: *const c_char) -> usize {
    // SAFETY: Caller upholds the C `strspn` contract.
    unsafe { crate::arch::strspn(s.cast::<u8>(), accept.cast::<u8>()) }
}

/// C ABI `strcspn`.
///
/// # Safety
///
/// Standard C `strcspn` contract: both `s` and `reject` point to valid NUL-terminated strings.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcspn(s: *const c_char, reject: *const c_char) -> usize {
    // SAFETY: Caller upholds the C `strcspn` contract.
    unsafe { crate::arch::strcspn(s.cast::<u8>(), reject.cast::<u8>()) }
}

/// C ABI `strpbrk`.
///
/// # Safety
///
/// Standard C `strpbrk` contract: both `s` and `accept` point to valid NUL-terminated strings.
#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strpbrk(s: *const c_char, accept: *const c_char) -> *mut c_char {
    // SAFETY: Caller upholds the C `strpbrk` contract; C `strpbrk` returns `char *`.
    unsafe {
        crate::arch::strpbrk(s.cast::<u8>(), accept.cast::<u8>())
            .cast::<c_char>()
            .cast_mut()
    }
}
