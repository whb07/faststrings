//! POSIX `strdup` (requires the `alloc` feature).

use alloc::vec::Vec;

/// POSIX `strdup`: an owned, NUL-terminated copy of the string in `src`.
#[inline]
pub fn strdup(src: &[u8]) -> Vec<u8> {
    crate::strndup::strndup(src, usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::strdup;

    #[test]
    fn terminates() {
        assert_eq!(strdup(b"abc\0def"), b"abc\0");
        assert_eq!(strdup(b"abc"), b"abc\0");
    }
}
