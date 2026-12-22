//! Feature-gated C ABI drop-in symbol exports (`feature = "c-abi"`).

use core::ffi::{c_char, c_int, c_void};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memcpy` contract.
    unsafe { crate::arch::memcpy(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_void>() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memset` contract.
    unsafe { crate::arch::memset(dst.cast::<u8>(), c, n).cast::<c_void>() }
}

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
    // SAFETY: Caller upholds the C `memcmp` contract.
    unsafe { crate::arch::memcmp(a.cast::<u8>(), b.cast::<u8>(), n) }
}

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strlen(s: *const c_char) -> usize {
    // SAFETY: Caller upholds the C `strlen` contract.
    unsafe { crate::arch::strlen(s.cast::<u8>()) }
}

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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char {
    // SAFETY: Caller upholds the C `strcpy` contract.
    unsafe { crate::arch::strcpy(dst.cast::<u8>(), src.cast::<u8>()).cast::<c_char>() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: Caller upholds the C `memmove` contract.
    unsafe { crate::arch::memmove(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_void>() }
}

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

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcmp(a: *const c_char, b: *const c_char) -> c_int {
    // SAFETY: Caller upholds the C `strcmp` contract.
    unsafe { crate::arch::strcmp(a.cast::<u8>(), b.cast::<u8>()) }
}

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
    // SAFETY: Caller upholds the C `strncmp` contract.
    unsafe { crate::arch::strncmp(a.cast::<u8>(), b.cast::<u8>(), n) }
}

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strnlen(s: *const c_char, maxlen: usize) -> usize {
    // SAFETY: Caller upholds the POSIX `strnlen` contract.
    unsafe { crate::arch::strnlen(s.cast::<u8>(), maxlen) }
}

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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stpcpy(dst: *mut c_char, src: *const c_char) -> *mut c_char {
    // SAFETY: Caller upholds the POSIX `stpcpy` contract.
    unsafe { crate::arch::stpcpy(dst.cast::<u8>(), src.cast::<u8>()).cast::<c_char>() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn strncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
    // SAFETY: Caller upholds the C `strncpy` contract.
    unsafe { crate::arch::strncpy(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_char>() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn stpncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
    // SAFETY: Caller upholds the POSIX `stpncpy` contract.
    unsafe { crate::arch::stpncpy(dst.cast::<u8>(), src.cast::<u8>(), n).cast::<c_char>() }
}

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

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strspn(s: *const c_char, accept: *const c_char) -> usize {
    // SAFETY: Caller upholds the C `strspn` contract.
    unsafe { crate::arch::strspn(s.cast::<u8>(), accept.cast::<u8>()) }
}

#[must_use]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcspn(s: *const c_char, reject: *const c_char) -> usize {
    // SAFETY: Caller upholds the C `strcspn` contract.
    unsafe { crate::arch::strcspn(s.cast::<u8>(), reject.cast::<u8>()) }
}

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
