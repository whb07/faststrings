//! C string search functions (`strchr`, `strstr`, `strspn`, ...) on byte
//! slices. Each scans the string once and stops at its NUL.

use core::arch::x86_64::*;

use crate::arch::simd_api;
use crate::find;
use crate::scan::{EqOrNul, InSetOrNul, LastEq, NotInSet, first, last_before_nul};
use crate::str::strlen_g;
use crate::vector::Vector;

simd_api! {
    /// C `strchr`: index of the first `c` in the string. For `c == 0` this
    /// is the terminator's index (`None` if the slice has no NUL).
    ///
    /// # Examples
    /// ```
    /// use faststrings::search::strchr;
    /// assert_eq!(strchr(b"hello\0world", b'l'), Some(2));
    /// assert_eq!(strchr(b"hello\0world", b'w'), None);
    /// assert_eq!(strchr(b"hello\0", 0), Some(5));
    /// ```
    pub fn strchr(s: &[u8], c: u8) -> Option<usize> = strchr_g;
    /// GNU `strchrnul`: like [`strchr`], but returns the string length when
    /// `c` is absent.
    pub fn strchrnul(s: &[u8], c: u8) -> usize = strchrnul_g;
    /// C `strrchr`: index of the last `c` in the string (the terminator's
    /// index for `c == 0`).
    ///
    /// # Examples
    /// ```
    /// use faststrings::search::strrchr;
    /// assert_eq!(strrchr(b"hello\0", b'l'), Some(3));
    /// assert_eq!(strrchr(b"hello\0", b'x'), None);
    /// ```
    pub fn strrchr(s: &[u8], c: u8) -> Option<usize> = strrchr_g;
    /// C `strstr`: index of the first occurrence of string `needle` in
    /// string `haystack` (`Some(0)` for an empty needle). Linear time in the
    /// worst case.
    ///
    /// # Examples
    /// ```
    /// use faststrings::search::strstr;
    /// assert_eq!(strstr(b"hello world\0", b"wor\0"), Some(6));
    /// assert_eq!(strstr(b"hello world\0", b"xyz\0"), None);
    /// assert_eq!(strstr(b"hello\0", b"\0"), Some(0));
    /// ```
    pub fn strstr(haystack: &[u8], needle: &[u8]) -> Option<usize> = strstr_g;
    /// GNU `strcasestr` (C locale): [`strstr`] ignoring ASCII case.
    pub fn strcasestr(haystack: &[u8], needle: &[u8]) -> Option<usize> = strcasestr_g;
    /// C `strspn`: length of the initial run of bytes that are in `accept`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::search::strspn;
    /// assert_eq!(strspn(b"hello\0", b"ehlo\0"), 5);
    /// assert_eq!(strspn(b"hello\0", b"xyz\0"), 0);
    /// ```
    pub fn strspn(s: &[u8], accept: &[u8]) -> usize = strspn_g;
    /// C `strcspn`: length of the initial run of bytes that are not in
    /// `reject`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::search::strcspn;
    /// assert_eq!(strcspn(b"hello\0", b"lo\0"), 2);
    /// assert_eq!(strcspn(b"hello\0", b"xyz\0"), 5);
    /// ```
    pub fn strcspn(s: &[u8], reject: &[u8]) -> usize = strcspn_g;
    /// C `strpbrk`: index of the first byte of the string that is in
    /// `accept`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::search::strpbrk;
    /// assert_eq!(strpbrk(b"hello\0", b"lo\0"), Some(2));
    /// assert_eq!(strpbrk(b"hello\0", b"xyz\0"), None);
    /// ```
    pub fn strpbrk(s: &[u8], accept: &[u8]) -> Option<usize> = strpbrk_g;
}

/// BSD `index`: alias of [`strchr`].
#[inline]
pub fn index(s: &[u8], c: u8) -> Option<usize> {
    strchr(s, c)
}

/// BSD `rindex`: alias of [`strrchr`].
#[inline]
pub fn rindex(s: &[u8], c: u8) -> Option<usize> {
    strrchr(s, c)
}

#[inline(always)]
fn chr_or_nul<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe { first::<V, _>(EqOrNul { p: s.as_ptr(), c }, s.len()) }
}

#[inline(always)]
fn strchr_g<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    chr_or_nul::<V>(s, c).filter(|&i| s[i] == c)
}

#[inline(always)]
fn strchrnul_g<V: Vector>(s: &[u8], c: u8) -> usize {
    chr_or_nul::<V>(s, c).unwrap_or(s.len())
}

#[inline(always)]
fn strrchr_g<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    if c == 0 {
        return strchr_g::<V>(s, 0);
    }
    // SAFETY: the slice is readable for its length.
    unsafe { last_before_nul::<V, _>(LastEq { p: s.as_ptr(), c }, s.len()) }
}

#[inline(always)]
fn strstr_g<V: Vector>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let needle = &needle[..strlen_g::<V>(needle)];
    if needle.is_empty() {
        return Some(0);
    }
    find::strstr::<V, false>(haystack, needle)
}

#[inline(always)]
fn strcasestr_g<V: Vector>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let needle = &needle[..strlen_g::<V>(needle)];
    if needle.is_empty() {
        return Some(0);
    }
    find::strstr::<V, true>(haystack, needle)
}

/// A byte set of up to four bytes, padded by repetition, if `set` is that
/// small.
#[inline(always)]
fn small_set(set: &[u8]) -> Option<[u8; 4]> {
    match *set {
        [a] => Some([a; 4]),
        [a, b] => Some([a, b, a, b]),
        [a, b, c] => Some([a, b, c, a]),
        [a, b, c, d] => Some([a, b, c, d]),
        _ => None,
    }
}

#[inline(always)]
fn strspn_g<V: Vector>(s: &[u8], accept: &[u8]) -> usize {
    let accept = &accept[..strlen_g::<V>(accept)];
    if accept.is_empty() {
        return 0;
    }
    let hit = match small_set(accept) {
        // SAFETY: the slice is readable for its length.
        Some(set) => unsafe { first::<V, _>(NotInSet { p: s.as_ptr(), set }, s.len()) },
        None => span::<V>(s, &Lut::new(accept, false), false),
    };
    hit.unwrap_or(s.len())
}

#[inline(always)]
fn strcspn_g<V: Vector>(s: &[u8], reject: &[u8]) -> usize {
    first_of::<V>(s, reject).unwrap_or(s.len())
}

#[inline(always)]
fn strpbrk_g<V: Vector>(s: &[u8], accept: &[u8]) -> Option<usize> {
    first_of::<V>(s, accept).filter(|&i| s[i] != 0)
}

/// First byte of `s` that is in `set` (cut at its NUL) or is NUL.
#[inline(always)]
fn first_of<V: Vector>(s: &[u8], set: &[u8]) -> Option<usize> {
    let set = &set[..strlen_g::<V>(set)];
    match small_set(set) {
        // SAFETY: the slice is readable for its length.
        Some(set) => unsafe { first::<V, _>(InSetOrNul { p: s.as_ptr(), set }, s.len()) },
        None if set.is_empty() => chr_or_nul::<V>(s, 0),
        None => span::<V>(s, &Lut::new(set, true), true),
    }
}

/// A 256-entry byte class as two 16-byte nibble tables: entry `lo` of `a`
/// has bit `hi` set when byte `hi << 4 | lo` (`hi < 8`) is in the set, and
/// `b` does the same for `hi >= 8`.
pub(crate) struct Lut {
    a: [u8; 16],
    b: [u8; 16],
}

impl Lut {
    fn new(set: &[u8], with_nul: bool) -> Self {
        let mut lut = Lut {
            a: [0; 16],
            b: [0; 16],
        };
        for &c in set.iter().chain(with_nul.then_some(&0)) {
            let tab = if c >= 0x80 { &mut lut.b } else { &mut lut.a };
            tab[(c & 15) as usize] |= 1 << ((c >> 4) & 7);
        }
        lut
    }

    #[inline(always)]
    fn has(&self, c: u8) -> bool {
        let tab = if c >= 0x80 { &self.b } else { &self.a };
        (tab[(c & 15) as usize] >> ((c >> 4) & 7)) & 1 != 0
    }
}

/// First index of `s` whose membership in `lut` equals `member`: nibble
/// tables with `vpshufb` in the AVX2 instance, scalar lookups otherwise.
#[inline(always)]
fn span<V: Vector>(s: &[u8], lut: &Lut, member: bool) -> Option<usize> {
    // SAFETY: the slice is readable for its length; the AVX2 kernel is only
    // reached from the AVX2 instance.
    unsafe {
        if V::BYTES == 32 {
            span_avx2(s.as_ptr(), s.len(), lut, member)
        } else {
            span_scalar(s.as_ptr(), s.len(), lut, member)
        }
    }
}

#[inline]
unsafe fn span_scalar(p: *const u8, n: usize, lut: &Lut, member: bool) -> Option<usize> {
    // SAFETY: forwarded; reads stay in [0, n).
    (0..n).find(|&i| lut.has(unsafe { *p.add(i) }) == member)
}

/// Nibble-table classifier state (AVX2).
#[derive(Clone, Copy)]
struct Classes {
    ta: __m128i,
    tb: __m128i,
    bits: __m128i,
    flip: i32,
}

/// Match mask (one bit per byte) for the 32 bytes at `q`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn classify32(c: Classes, q: *const u8) -> u32 {
    // SAFETY: the caller guarantees 32 readable bytes at `q`.
    unsafe {
        let v = _mm256_loadu_si256(q.cast());
        let low = _mm256_set1_epi8(0x0f);
        let lo = _mm256_and_si256(v, low);
        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
        let t = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(c.ta), lo),
            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(c.tb), lo),
            v,
        );
        let hit = _mm256_and_si256(
            t,
            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(c.bits), hi),
        );
        let outside = _mm256_cmpeq_epi8(hit, _mm256_setzero_si256());
        (_mm256_movemask_epi8(outside) ^ c.flip) as u32
    }
}

/// Match mask for the 16 bytes at `q`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn classify16(c: Classes, q: *const u8) -> u32 {
    // SAFETY: the caller guarantees 16 readable bytes at `q`.
    unsafe {
        let v = _mm_loadu_si128(q.cast());
        let low = _mm_set1_epi8(0x0f);
        let lo = _mm_and_si128(v, low);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), low);
        let t = _mm_blendv_epi8(_mm_shuffle_epi8(c.ta, lo), _mm_shuffle_epi8(c.tb, lo), v);
        let hit = _mm_and_si128(t, _mm_shuffle_epi8(c.bits, hi));
        let outside = _mm_cmpeq_epi8(hit, _mm_setzero_si128());
        ((_mm_movemask_epi8(outside) ^ c.flip) & 0xffff) as u32
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn span_avx2(p: *const u8, n: usize, lut: &Lut, member: bool) -> Option<usize> {
    // SAFETY: every classified range lies in [0, n); the tables are 16 bytes.
    unsafe {
        if n < 16 {
            return span_scalar(p, n, lut, member);
        }
        let c = Classes {
            ta: _mm_loadu_si128(lut.a.as_ptr().cast()),
            tb: _mm_loadu_si128(lut.b.as_ptr().cast()),
            bits: _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128),
            flip: if member { -1 } else { 0 },
        };
        if n < 32 {
            let m = classify16(c, p);
            if m != 0 {
                return Some(m.trailing_zeros() as usize);
            }
            let m = classify16(c, p.add(n - 16));
            return (m != 0).then(|| n - 16 + m.trailing_zeros() as usize);
        }
        let mut i = 0;
        while i + 32 <= n {
            let m = classify32(c, p.add(i));
            if m != 0 {
                return Some(i + m.trailing_zeros() as usize);
            }
            i += 32;
        }
        if i < n {
            // Overlaps classified bytes, which did not match.
            let m = classify32(c, p.add(n - 32));
            if m != 0 {
                return Some(n - 32 + m.trailing_zeros() as usize);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chr_family() {
        assert_eq!(strchr(b"hello\0", b'l'), Some(2));
        assert_eq!(strchr(b"hello\0", b'w'), None);
        assert_eq!(strchr(b"hello\0", 0), Some(5));
        assert_eq!(strchr(b"hello", 0), None);
        assert_eq!(strchrnul(b"hello\0", b'x'), 5);
        assert_eq!(strrchr(b"hello\0hello", b'l'), Some(3));
        assert_eq!(index(b"hello\0", b'h'), Some(0));
        assert_eq!(rindex(b"hello\0", b'h'), Some(0));
        let mut long = std::vec![b'/'; 300];
        long[250] = 0;
        assert_eq!(strrchr(&long, b'/'), Some(249));
    }

    #[test]
    fn spans_small_and_large_sets() {
        assert_eq!(strspn(b"hello\0", b"ehlo\0"), 5);
        assert_eq!(strcspn(b"hello\0", b"lo\0"), 2);
        assert_eq!(strpbrk(b"hello\0", b"xyz\0"), None);
        let text: std::vec::Vec<u8> = (0..100)
            .map(|i| b"abcdefgh"[i % 8])
            .chain([b'!', 0])
            .collect();
        assert_eq!(strspn(&text, b"abcdefgh\0"), 100);
        assert_eq!(strcspn(&text, b"!?\xff\x80.\0"), 100);
        assert_eq!(strpbrk(&text, b"!?\xff\x80.\0"), Some(100));
        assert_eq!(strpbrk(&text, b"?\xff\x80.,\0"), None);
        assert_eq!(strcspn(&text, b"?\xff\x80.,\0"), 101);
    }

    #[test]
    fn substrings() {
        assert_eq!(strstr(b"hello world\0", b"wor\0"), Some(6));
        assert_eq!(strstr(b"hello\0world\0", b"wor\0"), None);
        assert_eq!(strstr(b"hello\0", b"\0"), Some(0));
        assert_eq!(strcasestr(b"Hello\0", b"hEl\0"), Some(0));
        assert_eq!(strcasestr(b"xxHELLO\0", b"l\0"), Some(4));
    }
}
