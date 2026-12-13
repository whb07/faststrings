//! POSIX `strndup` (requires the `alloc` feature).

use alloc::vec::Vec;

/// POSIX `strndup`: an owned, NUL-terminated copy of at most `n` bytes of
/// the string in `src`.
#[inline]
pub fn strndup(src: &[u8], n: usize) -> Vec<u8> {
    let len = crate::str::strnlen(src, n);
    let mut out = Vec::with_capacity(len + 1);
    // SAFETY: capacity is len + 1; every byte is written before set_len.
    unsafe {
        crate::raw::memcpy(out.as_mut_ptr(), src.as_ptr(), len);
        out.as_mut_ptr().add(len).write(0);
        out.set_len(len + 1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::strndup;

    #[test]
    fn bounded() {
        assert_eq!(strndup(b"ab\0cd", 5), b"ab\0");
        assert_eq!(strndup(b"abcdef\0", 3), b"abc\0");
    }
}
