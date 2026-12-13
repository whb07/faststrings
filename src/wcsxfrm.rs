//! C `wcsxfrm`.

use crate::types::wchar_t;

/// C `wcsxfrm` in the C/POSIX locale (the identity transform); see
/// [`crate::strxfrm::strxfrm`].
#[inline]
pub fn wcsxfrm(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    crate::wide::wcslcpy(dest, src)
}

#[cfg(test)]
mod tests {
    use super::wcsxfrm;
    use crate::types::wchar_t;

    #[test]
    fn copy_and_length() {
        let mut dest = [0 as wchar_t; 8];
        let src = [b'a' as wchar_t, b'b' as wchar_t, 0];
        assert_eq!(wcsxfrm(&mut dest, &src), 2);
        assert_eq!(&dest[..3], &src);
    }
}
