//! Portable `#![no_std]` reference fallbacks (used on unsupported targets and under
//! Miri / sanitizer builds: `ASan`, `HWASan`, `MSan`).
//!
//! Uses volatile accesses so LLVM cannot lower loops into recursive
//! `memcpy`/`memset`/`memcmp`/`strlen` calls when `c-abi` is enabled or during LTO.

#![allow(dead_code)]

use core::ptr;

pub unsafe extern "C" fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let mut i = 0;
    while i < n {
        // SAFETY: Caller guarantees `[src, src + n)` and `[dst, dst + n)` are valid.
        unsafe {
            let b = ptr::read_volatile(src.add(i));
            ptr::write_volatile(dst.add(i), b);
        }
        i += 1;
    }
    dst
}

pub unsafe extern "C" fn memset(dst: *mut u8, c: i32, n: usize) -> *mut u8 {
    let byte = c as u8;
    let mut i = 0;
    while i < n {
        // SAFETY: Caller guarantees `[dst, dst + n)` is valid for writes.
        unsafe {
            ptr::write_volatile(dst.add(i), byte);
        }
        i += 1;
    }
    dst
}

#[must_use]
pub unsafe extern "C" fn memcmp(lhs: *const u8, rhs: *const u8, len: usize) -> i32 {
    let mut idx = 0;
    while idx < len {
        // SAFETY: Caller guarantees `[lhs, lhs + len)` and `[rhs, rhs + len)` are valid.
        let (lhs_byte, rhs_byte) = unsafe {
            (
                ptr::read_volatile(lhs.add(idx)),
                ptr::read_volatile(rhs.add(idx)),
            )
        };
        if lhs_byte != rhs_byte {
            return i32::from(lhs_byte) - i32::from(rhs_byte);
        }
        idx += 1;
    }
    0
}

#[must_use]
pub unsafe extern "C" fn strlen(s: *const u8) -> usize {
    // SAFETY: Caller guarantees `s` is NUL-terminated (length <= `isize::MAX < usize::MAX`).
    unsafe { strnlen(s, usize::MAX) }
}

#[must_use]
pub unsafe extern "C" fn strchr(mut s: *const u8, c: i32) -> *const u8 {
    let target = c as u8;
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated in mapped memory.
        let byte = unsafe { ptr::read_volatile(s) };
        if byte == target {
            return s;
        }
        if byte == 0 {
            return ptr::null();
        }
        // SAFETY: Advancing past a non-NUL byte stays inside the string.
        s = unsafe { s.add(1) };
    }
}

#[must_use]
pub unsafe extern "C" fn strrchr(mut s: *const u8, c: i32) -> *const u8 {
    let target = c as u8;
    let mut last = ptr::null();
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated in mapped memory.
        let byte = unsafe { ptr::read_volatile(s) };
        if byte == target {
            last = s;
        }
        if byte == 0 {
            return last;
        }
        // SAFETY: Advancing past a non-NUL byte stays inside the string.
        s = unsafe { s.add(1) };
    }
}

pub unsafe extern "C" fn strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: Caller guarantees `src` is NUL-terminated, `dst` has space, non-overlapping.
    unsafe {
        stpcpy(dst, src);
    }
    dst
}

pub unsafe extern "C" fn stpcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    let mut idx = 0;
    loop {
        // SAFETY: Caller guarantees `src` is NUL-terminated and `dst` has space.
        let byte = unsafe { ptr::read_volatile(src.add(idx)) };
        // SAFETY: `idx <= strlen(src)` so `dst.add(idx)` is valid for writes.
        unsafe {
            ptr::write_volatile(dst.add(idx), byte);
        }
        if byte == 0 {
            // SAFETY: `dst.add(idx)` points to the terminating NUL just written.
            return unsafe { dst.add(idx) };
        }
        idx += 1;
    }
}

pub unsafe extern "C" fn strncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: Caller guarantees C `strncpy` preconditions.
    unsafe {
        stpncpy(dst, src, n);
    }
    dst
}

pub unsafe extern "C" fn stpncpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let mut idx = 0;
    while idx < n {
        // SAFETY: Caller guarantees `src` is readable up to `n` bytes or NUL.
        let byte = unsafe { ptr::read_volatile(src.add(idx)) };
        // SAFETY: `idx < n`, so `dst.add(idx)` is valid for writes.
        unsafe {
            ptr::write_volatile(dst.add(idx), byte);
        }
        if byte == 0 {
            // SAFETY: `dst.add(idx)` is the first NUL written.
            let nul_ptr = unsafe { dst.add(idx) };
            idx += 1;
            while idx < n {
                // SAFETY: `idx < n`, so `dst.add(idx)` is valid for writes.
                unsafe {
                    ptr::write_volatile(dst.add(idx), 0);
                }
                idx += 1;
            }
            return nul_ptr;
        }
        idx += 1;
    }
    // SAFETY: `dst.add(n)` is one-past-the-end of the `n`-byte write region.
    unsafe { dst.add(n) }
}

pub unsafe extern "C" fn memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if n == 0 || core::ptr::eq(dst.cast_const(), src) {
        return dst;
    }
    if (dst as usize) < (src as usize) {
        let mut i = 0;
        while i < n {
            // SAFETY: Caller guarantees `[src, src + n)` and `[dst, dst + n)` are valid;
            // forward copy is safe when `dst < src` or disjoint.
            unsafe {
                let b = ptr::read_volatile(src.add(i));
                ptr::write_volatile(dst.add(i), b);
            }
            i += 1;
        }
    } else {
        let mut i = n;
        while i > 0 {
            i -= 1;
            // SAFETY: Caller guarantees `[src, src + n)` and `[dst, dst + n)` are valid;
            // backward copy is safe when `dst > src`.
            unsafe {
                let b = ptr::read_volatile(src.add(i));
                ptr::write_volatile(dst.add(i), b);
            }
        }
    }
    dst
}

#[must_use]
pub unsafe extern "C" fn memchr(s: *const u8, c: i32, n: usize) -> *const u8 {
    let target = c as u8;
    let mut i = 0;
    while i < n {
        // SAFETY: Caller guarantees readable bytes up to `n` or the first `target` byte.
        if unsafe { ptr::read_volatile(s.add(i)) } == target {
            // SAFETY: `i < n` stays within the readable prefix ending at `target`.
            return unsafe { s.add(i) };
        }
        i += 1;
    }
    ptr::null()
}

#[must_use]
pub unsafe extern "C" fn memrchr(s: *const u8, c: i32, n: usize) -> *const u8 {
    let target = c as u8;
    let mut i = n;
    while i > 0 {
        i -= 1;
        // SAFETY: Caller guarantees `[s, s + n)` is valid for reads.
        if unsafe { ptr::read_volatile(s.add(i)) } == target {
            // SAFETY: `i < n` stays within `[s, s + n)`.
            return unsafe { s.add(i) };
        }
    }
    ptr::null()
}

#[must_use]
pub unsafe extern "C" fn strcmp(lhs: *const u8, rhs: *const u8) -> i32 {
    // SAFETY: Caller guarantees both `lhs` and `rhs` are NUL-terminated (length <= `isize::MAX < usize::MAX`).
    unsafe { strncmp(lhs, rhs, usize::MAX) }
}

#[must_use]
pub unsafe extern "C" fn strncmp(lhs: *const u8, rhs: *const u8, n: usize) -> i32 {
    let mut i = 0;
    while i < n {
        // SAFETY: Caller guarantees readable bytes up to NUL or `n`.
        let (a, b) = unsafe {
            (
                ptr::read_volatile(lhs.add(i)),
                ptr::read_volatile(rhs.add(i)),
            )
        };
        if a != b || a == 0 {
            return i32::from(a) - i32::from(b);
        }
        i += 1;
    }
    0
}

#[must_use]
pub unsafe extern "C" fn strnlen(s: *const u8, maxlen: usize) -> usize {
    let mut i = 0;
    while i < maxlen {
        // SAFETY: Caller guarantees readable bytes up to NUL or `maxlen`.
        if unsafe { ptr::read_volatile(s.add(i)) } == 0 {
            return i;
        }
        i += 1;
    }
    maxlen
}

#[must_use]
pub unsafe extern "C" fn strchrnul(mut s: *const u8, c: i32) -> *const u8 {
    let target = c as u8;
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated in mapped memory.
        let byte = unsafe { ptr::read_volatile(s) };
        if byte == target || byte == 0 {
            return s;
        }
        // SAFETY: Advancing past a non-NUL byte stays inside the string.
        s = unsafe { s.add(1) };
    }
}

#[must_use]
pub unsafe extern "C" fn strstr(haystack: *const u8, needle: *const u8) -> *const u8 {
    // SAFETY: Caller guarantees both `haystack` and `needle` are NUL-terminated.
    unsafe { crate::twoway::strstr_twoway(haystack, needle) }
}

#[must_use]
pub unsafe extern "C" fn memmem(
    haystack: *const u8,
    hlen: usize,
    needle: *const u8,
    nlen: usize,
) -> *const u8 {
    // SAFETY: Caller guarantees `haystack[..hlen]` and `needle[..nlen]` are readable.
    unsafe { crate::twoway::memmem_twoway(haystack, hlen, needle, nlen) }
}

pub unsafe extern "C" fn memccpy(dst: *mut u8, src: *const u8, c: i32, n: usize) -> *mut u8 {
    let target = c as u8;
    let mut i = 0;
    while i < n {
        // SAFETY: Caller guarantees `src` is readable up to `n` or first `target`.
        let byte = unsafe { ptr::read_volatile(src.add(i)) };
        // SAFETY: Caller guarantees `dst` is writable up to `n` or first `target`.
        unsafe { ptr::write_volatile(dst.add(i), byte) };
        i += 1;
        if byte == target {
            // SAFETY: `i <= n` lies within or one-past `dst`.
            return unsafe { dst.add(i) };
        }
    }
    ptr::null_mut()
}

#[inline]
unsafe fn build_byte_bitset(mut set: *const u8) -> [u64; 4] {
    let mut bits = [0u64; 4];
    loop {
        // SAFETY: Caller guarantees `set` is NUL-terminated.
        let b = unsafe { ptr::read_volatile(set) };
        if b == 0 {
            break;
        }
        bits[usize::from(b >> 6)] |= 1u64 << (b & 63);
        // SAFETY: Advancing past a non-NUL byte stays inside `set`.
        set = unsafe { set.add(1) };
    }
    bits
}

#[must_use]
pub unsafe extern "C" fn strspn(s: *const u8, accept: *const u8) -> usize {
    // SAFETY: Caller guarantees `accept` is NUL-terminated.
    if unsafe { ptr::read_volatile(accept) } == 0 {
        return 0;
    }
    // SAFETY: `accept` is NUL-terminated; bit 0 remains clear so NUL always stops the scan.
    let bits = unsafe { build_byte_bitset(accept) };
    let mut i = 0;
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated.
        let b = unsafe { ptr::read_volatile(s.add(i)) };
        if (bits[usize::from(b >> 6)] & (1u64 << (b & 63))) == 0 {
            return i;
        }
        i += 1;
    }
}

#[must_use]
pub unsafe extern "C" fn strcspn(s: *const u8, reject: *const u8) -> usize {
    // SAFETY: Caller guarantees `reject` is NUL-terminated.
    let mut bits = unsafe { build_byte_bitset(reject) };
    // Setting bit 0 ensures the terminating NUL stops the scan without a separate branch.
    bits[0] |= 1;
    let mut i = 0;
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated.
        let b = unsafe { ptr::read_volatile(s.add(i)) };
        if (bits[usize::from(b >> 6)] & (1u64 << (b & 63))) != 0 {
            return i;
        }
        i += 1;
    }
}

#[must_use]
pub unsafe extern "C" fn strpbrk(mut s: *const u8, accept: *const u8) -> *const u8 {
    // SAFETY: Caller guarantees `accept` is NUL-terminated.
    if unsafe { ptr::read_volatile(accept) } == 0 {
        return ptr::null();
    }
    // SAFETY: `accept` is NUL-terminated.
    let mut bits = unsafe { build_byte_bitset(accept) };
    // Setting bit 0 ensures the terminating NUL stops the scan.
    bits[0] |= 1;
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated.
        let b = unsafe { ptr::read_volatile(s) };
        if (bits[usize::from(b >> 6)] & (1u64 << (b & 63))) != 0 {
            return if b == 0 { ptr::null() } else { s };
        }
        // SAFETY: Advancing past a non-NUL byte stays inside `s`.
        s = unsafe { s.add(1) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn portable_fallbacks_match_contracts() {
        let mut buf = [0u8; 32];
        unsafe {
            assert_eq!(memset(buf.as_mut_ptr(), 0x5A, 16), buf.as_mut_ptr());
        }
        assert!(buf[..16].iter().all(|&b| b == 0x5A));

        let mut dst = [0u8; 32];
        unsafe {
            assert_eq!(memcpy(dst.as_mut_ptr(), buf.as_ptr(), 16), dst.as_mut_ptr());
            assert_eq!(memcmp(dst.as_ptr(), buf.as_ptr(), 16), 0);
            dst[7] = 0x80;
            assert!(memcmp(dst.as_ptr(), buf.as_ptr(), 16) > 0);
            assert!(memcmp(buf.as_ptr(), dst.as_ptr(), 16) < 0);
        }

        let s = b"hello/world/path\0";
        unsafe {
            assert_eq!(strlen(s.as_ptr()), 16);
            assert_eq!(strchr(s.as_ptr(), i32::from(b'/')), s.as_ptr().add(5));
            assert_eq!(strchr(s.as_ptr(), 0), s.as_ptr().add(16));
            assert!(strchr(s.as_ptr(), i32::from(b'Z')).is_null());
            assert_eq!(strrchr(s.as_ptr(), i32::from(b'/')), s.as_ptr().add(11));
            assert_eq!(strrchr(s.as_ptr(), 0), s.as_ptr().add(16));
            assert!(strrchr(s.as_ptr(), i32::from(b'Z')).is_null());

            dst.fill(0xAA);
            assert_eq!(strcpy(dst.as_mut_ptr(), s.as_ptr()), dst.as_mut_ptr());
        }
        assert_eq!(&dst[..17], s);
        assert_eq!(dst[17], 0xAA);

        // New routines: memmove, memchr, memrchr, strcmp, strncmp, strnlen, strchrnul.
        let mut ov = *b"0123456789abcdef";
        unsafe {
            assert_eq!(
                memmove(ov.as_mut_ptr().add(2), ov.as_ptr(), 10),
                ov.as_mut_ptr().add(2)
            );
        }
        assert_eq!(&ov[..12], b"010123456789");
        unsafe {
            assert_eq!(
                memmove(ov.as_mut_ptr(), ov.as_ptr().add(2), 10),
                ov.as_mut_ptr()
            );
        }
        assert_eq!(&ov[..10], b"0123456789");

        unsafe {
            assert_eq!(memchr(s.as_ptr(), i32::from(b'/'), 16), s.as_ptr().add(5));
            assert!(memchr(s.as_ptr(), i32::from(b'/'), 5).is_null());
            assert_eq!(memrchr(s.as_ptr(), i32::from(b'/'), 16), s.as_ptr().add(11));
            assert_eq!(memrchr(s.as_ptr(), i32::from(b'/'), 10), s.as_ptr().add(5));
            assert!(memrchr(s.as_ptr(), i32::from(b'Z'), 16).is_null());
            assert_eq!(strcmp(c"abc".as_ptr().cast(), c"abc".as_ptr().cast()), 0);
            assert!(strcmp(c"abc".as_ptr().cast(), c"abd".as_ptr().cast()) < 0);
            assert!(strcmp(c"ab\x80".as_ptr().cast(), c"ab\x7f".as_ptr().cast()) > 0);
            assert_eq!(
                strncmp(c"abc".as_ptr().cast(), c"abd".as_ptr().cast(), 2),
                0
            );
            assert!(strncmp(c"abc".as_ptr().cast(), c"abd".as_ptr().cast(), 3) < 0);
            assert_eq!(strnlen(s.as_ptr(), 100), 16);
            assert_eq!(strnlen(s.as_ptr(), 5), 5);
            assert_eq!(strchrnul(s.as_ptr(), i32::from(b'/')), s.as_ptr().add(5));
            assert_eq!(strchrnul(s.as_ptr(), i32::from(b'Z')), s.as_ptr().add(16));

            dst.fill(0xAA);
            assert_eq!(
                stpcpy(dst.as_mut_ptr(), s.as_ptr()),
                dst.as_mut_ptr().add(16)
            );
            assert_eq!(&dst[..17], s);
            assert_eq!(dst[17], 0xAA);

            dst.fill(0xAA);
            assert_eq!(strncpy(dst.as_mut_ptr(), s.as_ptr(), 20), dst.as_mut_ptr());
            assert_eq!(&dst[..17], s);
            assert_eq!(&dst[17..20], &[0, 0, 0]);
            assert_eq!(dst[20], 0xAA);

            dst.fill(0xAA);
            assert_eq!(
                stpncpy(dst.as_mut_ptr(), s.as_ptr(), 20),
                dst.as_mut_ptr().add(16)
            );
            assert_eq!(
                stpncpy(dst.as_mut_ptr(), s.as_ptr(), 5),
                dst.as_mut_ptr().add(5)
            );

            assert_eq!(
                strstr(s.as_ptr(), c"world".as_ptr().cast()),
                s.as_ptr().add(6)
            );
            assert!(strstr(s.as_ptr(), c"xyz".as_ptr().cast()).is_null());
            assert_eq!(strstr(s.as_ptr(), c"".as_ptr().cast()), s.as_ptr());
            assert_eq!(
                memmem(s.as_ptr(), 16, b"world".as_ptr(), 5),
                s.as_ptr().add(6)
            );
            assert!(memmem(s.as_ptr(), 10, b"world".as_ptr(), 5).is_null());
            assert_eq!(memmem(s.as_ptr(), 16, b"".as_ptr(), 0), s.as_ptr());

            dst.fill(0xAA);
            assert_eq!(
                memccpy(dst.as_mut_ptr(), s.as_ptr(), i32::from(b'/'), 16),
                dst.as_mut_ptr().add(6)
            );
            assert_eq!(&dst[..6], b"hello/");
            assert_eq!(dst[6], 0xAA);
            assert!(memccpy(dst.as_mut_ptr(), s.as_ptr(), i32::from(b'Z'), 5).is_null());
            assert_eq!(&dst[..5], b"hello");

            assert_eq!(strspn(s.as_ptr(), c"ehlo".as_ptr().cast()), 5);
            assert_eq!(strspn(s.as_ptr(), c"".as_ptr().cast()), 0);
            assert_eq!(strcspn(s.as_ptr(), c"/".as_ptr().cast()), 5);
            assert_eq!(strcspn(s.as_ptr(), c"".as_ptr().cast()), 16);
            assert_eq!(
                strpbrk(s.as_ptr(), c"w/".as_ptr().cast()),
                s.as_ptr().add(5)
            );
            assert!(strpbrk(s.as_ptr(), c"xyz".as_ptr().cast()).is_null());
            assert!(strpbrk(s.as_ptr(), c"".as_ptr().cast()).is_null());
        }
    }
}
