//! C string functions (`<string.h>` `str*`, BSD `strl*`) on byte slices.
//!
//! A string is the bytes of the slice before its first NUL, or the whole
//! slice when there is none; positions past the end of a slice read as NUL.

use crate::arch::simd_api;
use crate::mem::{copy_g, fill_g};
use crate::memcpy::copy_tiny;
use crate::scan::{Nul, StrMismatch, first};
use crate::vector::{Vector, mask_from};

#[inline(always)]
fn at(s: &[u8], i: usize) -> u8 {
    s.get(i).copied().unwrap_or(0)
}

simd_api! {
    /// C `strlen`: bytes before the first NUL (the slice length if none).
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strlen;
    /// assert_eq!(strlen(b"hello\0world"), 5);
    /// assert_eq!(strlen(b"hello"), 5);
    /// ```
    pub fn strlen(s: &[u8]) -> usize = strlen_g;
    /// C `strnlen`: [`strlen`] capped at `maxlen`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strnlen;
    /// assert_eq!(strnlen(b"hello\0", 10), 5);
    /// assert_eq!(strnlen(b"hello", 3), 3);
    /// ```
    pub fn strnlen(s: &[u8], maxlen: usize) -> usize = strnlen_g;
    /// C `strcmp`: difference of the first differing bytes (as `u8`), or 0.
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strcmp;
    /// assert!(strcmp(b"abc\0", b"abd\0") < 0);
    /// assert_eq!(strcmp(b"abc\0", b"abc\0"), 0);
    /// assert!(strcmp(b"abcd\0", b"abc\0") > 0);
    /// ```
    pub fn strcmp(s1: &[u8], s2: &[u8]) -> i32 = strcmp_g;
    /// C `strncmp`: [`strcmp`] over at most `n` bytes.
    pub fn strncmp(s1: &[u8], s2: &[u8], n: usize) -> i32 = strncmp_g;
    /// POSIX `strcasecmp` (C locale): [`strcmp`] after ASCII lower-casing.
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strcasecmp;
    /// assert_eq!(strcasecmp(b"Hello\0", b"hello\0"), 0);
    /// assert!(strcasecmp(b"ABC\0", b"abd\0") < 0);
    /// ```
    pub fn strcasecmp(s1: &[u8], s2: &[u8]) -> i32 = strcasecmp_g;
    /// POSIX `strncasecmp` (C locale): [`strcasecmp`] over at most `n` bytes.
    pub fn strncasecmp(s1: &[u8], s2: &[u8], n: usize) -> i32 = strncasecmp_g;
    /// GNU `strverscmp`: compares digit runs as version numbers.
    pub fn strverscmp(s1: &[u8], s2: &[u8]) -> i32 = strverscmp_g;
    /// C `strcpy`: copies `src` including its NUL. Returns the bytes written
    /// (string length + 1), or `min(dest.len(), src.len())` when the string
    /// does not fit (no NUL is written then).
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strcpy;
    /// let mut dest = [0u8; 10];
    /// assert_eq!(strcpy(&mut dest, b"hello\0"), 6);
    /// assert_eq!(&dest[..6], b"hello\0");
    /// ```
    pub fn strcpy(dest: &mut [u8], src: &[u8]) -> usize = strcpy_g;
    /// C `stpcpy`: like [`strcpy`], but returns the index of the written NUL
    /// (or the number of bytes copied when none was written).
    pub fn stpcpy(dest: &mut [u8], src: &[u8]) -> usize = stpcpy_g;
    /// C `strncpy`: copies at most `n` bytes of `src` and pads the rest of
    /// the first `min(n, dest.len())` bytes with NUL. Returns that count.
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strncpy;
    /// let mut dest = [0xFFu8; 10];
    /// strncpy(&mut dest, b"hi\0", 5);
    /// assert_eq!(&dest[..5], b"hi\0\0\0");
    /// ```
    pub fn strncpy(dest: &mut [u8], src: &[u8], n: usize) -> usize = strncpy_g;
    /// C `strcat`: appends `src` to the string in `dest`, truncating to keep
    /// a terminating NUL inside `dest`. Returns the new string length.
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strcat;
    /// let mut dest = [0u8; 20];
    /// dest[..6].copy_from_slice(b"hello\0");
    /// assert_eq!(strcat(&mut dest, b" world\0"), 11);
    /// assert_eq!(&dest[..12], b"hello world\0");
    /// ```
    pub fn strcat(dest: &mut [u8], src: &[u8]) -> usize = strcat_g;
    /// C `strncat`: appends at most `n` bytes of `src`, always
    /// NUL-terminating inside `dest`. Returns the new string length.
    pub fn strncat(dest: &mut [u8], src: &[u8], n: usize) -> usize = strncat_g;
    /// BSD `strlcpy`: copies up to `dest.len() - 1` bytes and NUL-terminates
    /// (when `dest` is not empty). Returns `strlen(src)`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::str::strlcpy;
    /// let mut dest = [0u8; 5];
    /// assert_eq!(strlcpy(&mut dest, b"hello world\0"), 11);
    /// assert_eq!(&dest, b"hell\0");
    /// ```
    pub fn strlcpy(dest: &mut [u8], src: &[u8]) -> usize = strlcpy_g;
    /// BSD `strlcat`: appends `src` within `dest.len()` bytes,
    /// NUL-terminating. Returns the length the result would have without
    /// truncation.
    pub fn strlcat(dest: &mut [u8], src: &[u8]) -> usize = strlcat_g;
}

/// C `strcoll`; in the C/POSIX locale this is [`strcmp`].
#[inline]
pub fn strcoll(s1: &[u8], s2: &[u8]) -> i32 {
    strcmp(s1, s2)
}

/// `strlen` body.
#[inline(always)]
pub(crate) fn strlen_g<V: Vector>(s: &[u8]) -> usize {
    // SAFETY: the slice is readable for its length.
    unsafe { first::<V, _>(Nul { p: s.as_ptr() }, s.len()) }.unwrap_or(s.len())
}

#[inline(always)]
fn strnlen_g<V: Vector>(s: &[u8], maxlen: usize) -> usize {
    strlen_g::<V>(&s[..s.len().min(maxlen)])
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

/// First index `< min(len, n)` where the strings differ (after optional
/// folding) or `s1` ends, or `None` if they agree on the first `n` bytes.
#[inline(always)]
fn mismatch<V: Vector, const FOLD: bool>(s1: &[u8], s2: &[u8], n: usize) -> Result<usize, ()> {
    let m = s1.len().min(s2.len()).min(n);
    // SAFETY: both slices hold at least `m` bytes.
    match unsafe {
        first::<V, _>(
            StrMismatch::<FOLD> {
                a: s1.as_ptr(),
                b: s2.as_ptr(),
            },
            m,
        )
    } {
        Some(i) => Ok(i),
        None if m == n => Err(()),
        None => Ok(m), // one slice ended: its next byte reads as NUL
    }
}

#[inline(always)]
fn compare<V: Vector, const FOLD: bool>(s1: &[u8], s2: &[u8], n: usize) -> i32 {
    let Ok(i) = mismatch::<V, FOLD>(s1, s2, n) else {
        return 0;
    };
    let (a, b) = (at(s1, i), at(s2, i));
    if FOLD {
        a.to_ascii_lowercase() as i32 - b.to_ascii_lowercase() as i32
    } else {
        a as i32 - b as i32
    }
}

#[inline(always)]
fn strcmp_g<V: Vector>(s1: &[u8], s2: &[u8]) -> i32 {
    compare::<V, false>(s1, s2, usize::MAX)
}

#[inline(always)]
fn strncmp_g<V: Vector>(s1: &[u8], s2: &[u8], n: usize) -> i32 {
    compare::<V, false>(s1, s2, n)
}

#[inline(always)]
fn strcasecmp_g<V: Vector>(s1: &[u8], s2: &[u8]) -> i32 {
    compare::<V, true>(s1, s2, usize::MAX)
}

#[inline(always)]
fn strncasecmp_g<V: Vector>(s1: &[u8], s2: &[u8], n: usize) -> i32 {
    compare::<V, true>(s1, s2, n)
}

#[inline(always)]
fn strverscmp_g<V: Vector>(s1: &[u8], s2: &[u8]) -> i32 {
    fn digit(c: u8) -> bool {
        c.is_ascii_digit()
    }
    let Ok(i) = mismatch::<V, false>(s1, s2, usize::MAX) else {
        return 0;
    };
    if at(s1, i) == at(s2, i) {
        return 0; // both strings end here
    }
    // Start of the digit run the mismatch belongs to, and whether that run
    // (in the common prefix) is all zeros.
    let mut dp = i;
    while dp > 0 && digit(s1[dp - 1]) {
        dp -= 1;
    }
    let zeros = s1[dp..i].iter().all(|&c| c == b'0');

    let (d1, d2) = (at(s1, dp), at(s2, dp));
    if (b'1'..=b'9').contains(&d1) && (b'1'..=b'9').contains(&d2) {
        // Both are numbers without leading zeros: the longer one is larger.
        let mut j = i;
        while digit(at(s1, j)) {
            if !digit(at(s2, j)) {
                return 1;
            }
            j += 1;
        }
        if digit(at(s2, j)) {
            return -1;
        }
    } else if zeros && dp < i && (digit(at(s1, i)) || digit(at(s2, i))) {
        // Leading zeros: fractional comparison.
        return at(s1, i).wrapping_sub(b'0') as i32 - at(s2, i).wrapping_sub(b'0') as i32;
    }
    at(s1, i) as i32 - at(s2, i) as i32
}

// ---------------------------------------------------------------------------
// Copying
// ---------------------------------------------------------------------------

/// Copies `s[..m]` (`m >= V::BYTES`) to `d` up to and including the first
/// NUL, in one pass. Returns the NUL's index, or `m` when there is none.
///
/// Once the first vector is written, a NUL at `j` is finished with one
/// vector store ending at `j` (it overlaps bytes already written with the
/// same data), so nothing past the NUL is ever written.
#[inline(always)]
unsafe fn copy_str_raw<V: Vector>(d: *mut u8, s: *const u8, m: usize) -> usize {
    let w = V::BYTES;
    // SAFETY: reads stay in s[..m] and writes in d[..=NUL] within d[..m].
    unsafe {
        let zero = V::splat8(0);
        let v = V::load(s);
        let z = v.eq8(zero).mask();
        if z != 0 {
            let k = z.trailing_zeros() as usize + 1;
            if k == w {
                v.store(d);
            } else {
                copy_tiny(d, s, k);
            }
            return k - 1;
        }
        v.store(d);
        // Finishes the copy at NUL index `j` (j >= w).
        let finish = |j: usize| {
            V::load(s.add(j + 1 - w)).store(d.add(j + 1 - w));
            j
        };
        let mut i = w;
        while i + 4 * w <= m {
            let (a, b) = (V::load(s.add(i)), V::load(s.add(i + w)));
            let (c, e) = (V::load(s.add(i + 2 * w)), V::load(s.add(i + 3 * w)));
            if a.min_u8(b).min_u8(c.min_u8(e)).eq8(zero).mask() != 0 {
                break; // the block loop below finds the NUL
            }
            a.store(d.add(i));
            b.store(d.add(i + w));
            c.store(d.add(i + 2 * w));
            e.store(d.add(i + 3 * w));
            i += 4 * w;
        }
        while i + w <= m {
            let v = V::load(s.add(i));
            let z = v.eq8(zero).mask();
            if z != 0 {
                return finish(i + z.trailing_zeros() as usize);
            }
            v.store(d.add(i));
            i += w;
        }
        if i < m {
            let off = m - w;
            let v = V::load(s.add(off));
            let z = mask_from(v.eq8(zero).mask(), i - off);
            if z != 0 {
                return finish(off + z.trailing_zeros() as usize);
            }
            v.store(d.add(off));
        }
        m
    }
}

#[inline(always)]
unsafe fn copy_str_small<V: Vector>(d: *mut u8, s: *const u8, m: usize) -> usize {
    // SAFETY: forwarded; m < 32.
    unsafe {
        match first::<V, _>(Nul { p: s }, m) {
            Some(j) => {
                copy_tiny(d, s, j + 1);
                j
            }
            None => {
                copy_tiny(d, s, m);
                m
            }
        }
    }
}

/// Copies `src` into `dest` up to and including the first NUL, at most
/// `min(dest.len(), src.len(), limit)` bytes. Returns the index of the
/// copied NUL, or the number of bytes copied when no NUL was reached.
#[inline(always)]
pub(crate) fn copy_str_g<V: Vector>(dest: &mut [u8], src: &[u8], limit: usize) -> usize {
    let m = dest.len().min(src.len()).min(limit);
    // SAFETY: both slices hold at least `m` bytes and cannot alias.
    unsafe {
        if m < 32 {
            copy_str_small::<V>(dest.as_mut_ptr(), src.as_ptr(), m)
        } else {
            copy_str_raw::<V>(dest.as_mut_ptr(), src.as_ptr(), m)
        }
    }
}

#[inline(always)]
fn strcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    let m = dest.len().min(src.len());
    let r = copy_str_g::<V>(dest, src, m);
    if r < m { r + 1 } else { m }
}

#[inline(always)]
fn stpcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    copy_str_g::<V>(dest, src, usize::MAX)
}

/// `strncpy`/`stpncpy` body: returns `(string length copied, limit)`.
#[inline(always)]
pub(crate) fn strncpy_parts<V: Vector>(dest: &mut [u8], src: &[u8], n: usize) -> (usize, usize) {
    let limit = dest.len().min(n);
    let len = copy_str_g::<V>(dest, src, limit);
    fill_g::<V>(&mut dest[len..limit], 0);
    (len, limit)
}

#[inline(always)]
fn strncpy_g<V: Vector>(dest: &mut [u8], src: &[u8], n: usize) -> usize {
    strncpy_parts::<V>(dest, src, n).1
}

#[inline(always)]
fn strcat_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    strncat_g::<V>(dest, src, usize::MAX)
}

#[inline(always)]
fn strncat_g<V: Vector>(dest: &mut [u8], src: &[u8], n: usize) -> usize {
    let start = strlen_g::<V>(dest);
    if start >= dest.len() {
        return start;
    }
    let room = dest.len() - start - 1;
    let tail = &mut dest[start..];
    let m = room.min(src.len()).min(n);
    let r = copy_str_g::<V>(tail, src, m);
    if r == m {
        tail[m] = 0;
    }
    start + r
}

#[inline(always)]
fn strlcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    let len = strlen_g::<V>(src);
    if let Some(cap) = dest.len().checked_sub(1) {
        let k = copy_g::<V>(dest, src, len.min(cap));
        dest[k] = 0;
    }
    len
}

#[inline(always)]
fn strlcat_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    let size = dest.len();
    let start = strlen_g::<V>(dest);
    let len = strlen_g::<V>(src);
    if start >= size {
        return size + len;
    }
    let k = copy_g::<V>(&mut dest[start..], src, len.min(size - start - 1));
    dest[start + k] = 0;
    start + len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_across_thresholds() {
        let mut buf = [b'x'; 2100];
        for off in 0..33 {
            for len in [
                0usize, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 129, 1024, 2000,
            ] {
                buf[off + len] = 0;
                let s = &buf[off..off + len + 1];
                assert_eq!(strlen(s), len);
                assert_eq!(strlen(&s[..len]), len);
                assert_eq!(strnlen(s, len / 2), len / 2);
                buf[off + len] = b'x';
            }
        }
    }

    #[test]
    fn ncmp_one_string_ends_before_n() {
        // Regression: these returned 0 when exactly one string reached `n`.
        assert!(strncmp(b"\0", b"B\0", 1) < 0);
        assert!(strncmp(b"abc\0", b"ab\0", 3) > 0);
        assert!(strncasecmp(b"\0", b"b\0", 1) < 0);
        assert!(strncasecmp(b"ABC\0", b"ab\0", 3) > 0);
        assert_eq!(strncmp(b"abcX\0", b"abcY\0", 3), 0);
        assert_eq!(strncmp(b"a\0", b"b\0", 0), 0);
    }

    #[test]
    fn compare_sign_and_case() {
        assert!(strcmp(b"\x80\0", b"\x7f\0") > 0); // compared as unsigned char
        assert_eq!(strcasecmp(b"HeLLo World\0", b"hello wORLD\0"), 0);
        assert!(strcasecmp(b"a[\0", b"A{\0") < 0);
        assert!(strcmp(b"abc", b"abcd\0") < 0); // slice end reads as NUL
    }

    #[test]
    fn copy_family() {
        let mut d = [0xAAu8; 80];
        for len in [0usize, 1, 15, 31, 32, 33, 63, 64, 70] {
            let mut src = std::vec![b'q'; len];
            src.push(0);
            d.fill(0xAA);
            assert_eq!(strcpy(&mut d, &src), len + 1);
            assert_eq!(&d[..=len], &src[..]);
            assert!(
                d[len + 1..].iter().all(|&b| b == 0xAA),
                "wrote past NUL at {len}"
            );
        }
        let mut small = [0u8; 4];
        assert_eq!(strcpy(&mut small, b"hello\0"), 4);
        assert_eq!(&small, b"hell");
        assert_eq!(stpcpy(&mut d, b"abc\0"), 3);
        assert_eq!(strncpy(&mut d, b"ab\0", 6), 6);
        assert_eq!(&d[..6], b"ab\0\0\0\0");
        let mut d = [0u8; 8];
        d[..3].copy_from_slice(b"ab\0");
        assert_eq!(strncat(&mut d, b"cdefghij\0", 3), 5);
        assert_eq!(&d[..6], b"abcde\0");
        assert_eq!(strcat(&mut d, b"xyz\0"), 7);
        assert_eq!(&d, b"abcdexy\0");
        let mut d = [0u8; 6];
        d[..3].copy_from_slice(b"ab\0");
        assert_eq!(strlcat(&mut d, b"cdefg\0"), 7);
        assert_eq!(&d, b"abcde\0");
    }

    #[test]
    fn strverscmp_orders_versions() {
        assert!(strverscmp(b"a1\0", b"a2\0") < 0);
        assert!(strverscmp(b"a2\0", b"a10\0") < 0);
        assert!(strverscmp(b"a10\0", b"a2\0") > 0);
        assert!(strverscmp(b"a01\0", b"a1\0") < 0);
        assert!(strverscmp(b"v000\0", b"v0\0") < 0);
        assert_eq!(strverscmp(b"1.2.3\0", b"1.2.3\0"), 0);
    }
}
