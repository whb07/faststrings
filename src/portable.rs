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
    let mut idx = 0;
    loop {
        // SAFETY: Caller guarantees `s` is NUL-terminated in mapped memory.
        if unsafe { ptr::read_volatile(s.add(idx)) } == 0 {
            return idx;
        }
        idx += 1;
    }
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
    let mut idx = 0;
    loop {
        // SAFETY: Caller guarantees `src` is NUL-terminated and `dst` has space.
        let byte = unsafe { ptr::read_volatile(src.add(idx)) };
        // SAFETY: `idx <= strlen(src)` so `dst.add(idx)` is valid for writes.
        unsafe {
            ptr::write_volatile(dst.add(idx), byte);
        }
        if byte == 0 {
            return dst;
        }
        idx += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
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
    }
}
