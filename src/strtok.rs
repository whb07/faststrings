//! C `strtok`.

/// C `strtok` with caller-held state instead of hidden global state (start
/// `*state` at 0). Identical to [`crate::strtok_r::strtok_r`].
#[inline]
pub fn strtok<'a>(s: &'a [u8], delim: &[u8], state: &mut usize) -> Option<&'a [u8]> {
    crate::strtok_r::strtok_r(s, delim, state)
}

#[cfg(test)]
mod tests {
    use super::strtok;

    #[test]
    fn sequence() {
        let s = b"one:two:three\0";
        let mut state = 0usize;
        assert_eq!(strtok(s, b":\0", &mut state), Some(&b"one"[..]));
        assert_eq!(strtok(s, b":\0", &mut state), Some(&b"two"[..]));
        assert_eq!(strtok(s, b":\0", &mut state), Some(&b"three"[..]));
        assert_eq!(strtok(s, b":\0", &mut state), None);
    }
}
