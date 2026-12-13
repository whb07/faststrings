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
