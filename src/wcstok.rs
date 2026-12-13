//! C `wcstok`.

use crate::types::wchar_t;
use crate::wide::{wcscspn, wcsspn};

/// C `wcstok` with an index for the save pointer (start at 0). Linear over
/// the whole string, like [`crate::strtok_r::strtok_r`].
pub fn wcstok<'a>(
    s: &'a [wchar_t],
    delim: &[wchar_t],
    saveptr: &mut usize,
) -> Option<&'a [wchar_t]> {
    let rest = s.get(*saveptr..)?;
    let start = *saveptr + wcsspn(rest, delim);
    if start >= s.len() || s[start] == 0 {
        *saveptr = s.len() + 1;
        return None;
    }
    let end = start + wcscspn(&s[start..], delim);
    *saveptr = if end < s.len() && s[end] != 0 {
        end + 1
    } else {
        s.len() + 1
    };
    Some(&s[start..end])
}

#[cfg(test)]
mod tests {
    use super::wcstok;
    use crate::types::wchar_t;

    #[test]
    fn sequence() {
        let s: std::vec::Vec<wchar_t> = "a,b,,c\0".chars().map(|c| c as wchar_t).collect();
        let delim = [b',' as wchar_t, 0];
        let mut save = 0usize;
        assert_eq!(wcstok(&s, &delim, &mut save), Some(&[b'a' as wchar_t][..]));
        assert_eq!(wcstok(&s, &delim, &mut save), Some(&[b'b' as wchar_t][..]));
        assert_eq!(wcstok(&s, &delim, &mut save), Some(&[b'c' as wchar_t][..]));
        assert_eq!(wcstok(&s, &delim, &mut save), None);
    }
}
