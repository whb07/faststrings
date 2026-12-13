//! POSIX `wcsdup` (requires the `alloc` feature).

use alloc::vec::Vec;

use crate::types::wchar_t;

/// POSIX `wcsdup`: an owned, 0-terminated copy of the wide string in `src`.
#[inline]
pub fn wcsdup(src: &[wchar_t]) -> Vec<wchar_t> {
    let len = crate::wide::wcslen(src);
    let mut out = Vec::<wchar_t>::with_capacity(len + 1);
    // SAFETY: capacity is len + 1; every element is written before set_len.
    unsafe {
        crate::raw::memcpy(
            out.as_mut_ptr().cast(),
            src.as_ptr().cast(),
            len * crate::wmem::U,
        );
        out.as_mut_ptr().add(len).write(0);
        out.set_len(len + 1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::wcsdup;
    use crate::types::wchar_t;

    #[test]
    fn terminates() {
        let src = [b'a' as wchar_t, b'b' as wchar_t];
        assert_eq!(wcsdup(&src), std::vec![b'a' as wchar_t, b'b' as wchar_t, 0]);
        assert_eq!(
            wcsdup(&[b'a' as wchar_t, 0, 5]),
            std::vec![b'a' as wchar_t, 0]
        );
    }
}
