//! POSIX `stpncpy`.

/// POSIX `stpncpy`: [`crate::str::strncpy`], returning the index of the first
/// NUL written, or `min(n, dest.len())` when none was.
pub fn stpncpy(dest: &mut [u8], src: &[u8], n: usize) -> usize {
    crate::arch::simd_api! {
        fn imp(dest: &mut [u8], src: &[u8], n: usize) -> usize = body;
    }
    #[inline(always)]
    fn body<V: crate::vector::Vector>(dest: &mut [u8], src: &[u8], n: usize) -> usize {
        crate::str::strncpy_parts::<V>(dest, src, n).0
    }
    imp(dest, src, n)
}

#[cfg(test)]
mod tests {
    use super::stpncpy;

    #[test]
    fn pads_or_truncates() {
        let mut dest = [0xAAu8; 8];
        assert_eq!(stpncpy(&mut dest, b"hi\0", 6), 2);
        assert_eq!(&dest[..6], b"hi\0\0\0\0");
        assert_eq!(dest[6], 0xAA);
        let mut dest = [0u8; 4];
        assert_eq!(stpncpy(&mut dest, b"abcdef\0", 4), 4);
        assert_eq!(&dest, b"abcd");
    }
}
