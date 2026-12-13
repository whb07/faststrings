//! C `strxfrm`.

/// C `strxfrm` in the C/POSIX locale (the identity transform). Copies the
/// string if it fits in `dest` with its NUL, and returns its length; when
/// the result is `>= dest.len()`, the contents of `dest` are unspecified.
#[inline]
pub fn strxfrm(dest: &mut [u8], src: &[u8]) -> usize {
    crate::str::strlcpy(dest, src)
}

#[cfg(test)]
mod tests {
    use super::strxfrm;

    #[test]
    fn copy_and_length() {
        let mut dest = [0u8; 8];
        assert_eq!(strxfrm(&mut dest, b"abc\0"), 3);
        assert_eq!(&dest[..4], b"abc\0");
        let mut dest = [0u8; 3];
        assert_eq!(strxfrm(&mut dest, b"hello\0"), 5);
    }
}
