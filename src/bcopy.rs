//! BSD `bcopy`.

/// BSD `bcopy` (note the C argument order: source first). Copies
/// `min(src.len(), dest.len())` bytes and returns the count.
///
/// Overlapping `&`/`&mut` slices cannot exist in safe Rust; use
/// [`crate::raw::memmove`] for overlapping regions.
#[inline]
pub fn bcopy(src: &[u8], dest: &mut [u8]) -> usize {
    crate::mem::memcpy(dest, src)
}

#[cfg(test)]
mod tests {
    use super::bcopy;

    #[test]
    fn copies() {
        let mut dst = [0u8; 5];
        assert_eq!(bcopy(b"hello", &mut dst), 5);
        assert_eq!(&dst, b"hello");
    }

    #[test]
    fn raw_memmove_handles_overlap() {
        for (src, dst, n) in [
            (0usize, 2usize, 4usize),
            (2, 0, 4),
            (0, 1, 300),
            (1, 0, 300),
            (0, 33, 5000),
        ] {
            let mut buf: std::vec::Vec<u8> = (0..6000).map(|i| (i % 251) as u8).collect();
            let mut want = buf.clone();
            want.copy_within(src..src + n, dst);
            // SAFETY: both ranges lie inside `buf`.
            unsafe { crate::raw::memmove(buf.as_mut_ptr().add(dst), buf.as_ptr().add(src), n) };
            assert_eq!(buf, want, "src={src} dst={dst} n={n}");
        }
    }
}
