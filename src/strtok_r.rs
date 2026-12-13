//! POSIX `strtok_r`.

use crate::arch::simd_api;
use crate::search::{strcspn_g, strspn_g};
use crate::vector::Vector;

simd_api! {
    /// POSIX `strtok_r` with an index for the save pointer (start at 0).
    ///
    /// Returns the next token of the string in `s` delimited by any byte of
    /// `delim`. Each call scans only the token it returns, so tokenizing a whole
    /// string is linear.
    ///
    /// # Examples
    /// ```
    /// use faststrings::strtok_r::strtok_r;
    /// let mut save = 0;
    /// assert_eq!(strtok_r(b"a,,b\0", b",\0", &mut save), Some(&b"a"[..]));
    /// assert_eq!(strtok_r(b"a,,b\0", b",\0", &mut save), Some(&b"b"[..]));
    /// assert_eq!(strtok_r(b"a,,b\0", b",\0", &mut save), None);
    /// ```
    pub fn strtok_r<'a>(s: &'a [u8], delim: &[u8], saveptr: &mut usize) -> Option<&'a [u8]> = strtok_r_g;
}

#[inline(always)]
fn strtok_r_g<'a, V: Vector>(s: &'a [u8], delim: &[u8], saveptr: &mut usize) -> Option<&'a [u8]> {
    let rest = s.get(*saveptr..)?;
    let start = *saveptr + strspn_g::<V>(rest, delim);
    if start >= s.len() || s[start] == 0 {
        *saveptr = s.len() + 1;
        return None;
    }
    let end = start + strcspn_g::<V>(&s[start..], delim);
    // Skip the delimiter that ended the token, but never past a NUL.
    *saveptr = if end < s.len() && s[end] != 0 {
        end + 1
    } else {
        s.len() + 1
    };
    Some(&s[start..end])
}

#[cfg(test)]
mod tests {
    use super::strtok_r;

    #[test]
    fn sequence() {
        let s = b"aa,bb,,cc\0zz";
        let mut save = 0usize;
        assert_eq!(strtok_r(s, b",\0", &mut save), Some(&b"aa"[..]));
        assert_eq!(strtok_r(s, b",\0", &mut save), Some(&b"bb"[..]));
        assert_eq!(strtok_r(s, b",\0", &mut save), Some(&b"cc"[..]));
        assert_eq!(strtok_r(s, b",\0", &mut save), None);
        assert_eq!(strtok_r(s, b",\0", &mut save), None);
    }

    #[test]
    fn only_delims_and_unterminated() {
        let mut save = 0usize;
        assert_eq!(strtok_r(b",,,\0", b",\0", &mut save), None);
        let mut save = 0usize;
        assert_eq!(strtok_r(b"x y", b" \0", &mut save), Some(&b"x"[..]));
        assert_eq!(strtok_r(b"x y", b" \0", &mut save), Some(&b"y"[..]));
        assert_eq!(strtok_r(b"x y", b" \0", &mut save), None);
    }
}
