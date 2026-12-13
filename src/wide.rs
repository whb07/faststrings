//! Wide string functions (`<wchar.h>` `wcs*`) on `wchar_t` slices.
//!
//! A wide string is the elements before the first 0, or the whole slice
//! when there is none; positions past the end of a slice read as 0.
//! Comparisons order elements as `wchar_t` values.

use crate::arch::simd_api;
use crate::scan::{WEq, WMismatch, WNul, first, wide_eq};
use crate::types::wchar_t;
use crate::vector::{Mask, Vector};
use crate::wmem::{U, copy_g, fill_g, wmemrchr_g};

#[inline(always)]
fn at(s: &[wchar_t], i: usize) -> wchar_t {
    s.get(i).copied().unwrap_or(0)
}

simd_api! {
    /// C `wcslen`: elements before the first 0 (the slice length if none).
    ///
    /// # Examples
    /// ```
    /// use faststrings::wide::wcslen;
    /// use faststrings::types::wchar_t;
    /// let s = [b'h' as wchar_t, b'i' as wchar_t, 0, b'!' as wchar_t];
    /// assert_eq!(wcslen(&s), 2);
    /// ```
    pub fn wcslen(s: &[wchar_t]) -> usize = wcslen_g;
    /// C `wcsnlen`: [`wcslen`] capped at `maxlen`.
    pub fn wcsnlen(s: &[wchar_t], maxlen: usize) -> usize = wcsnlen_g;
    /// C `wcscpy`: copies `src` including its 0. Returns the elements
    /// written, or `min(dest.len(), src.len())` when the string does not
    /// fit.
    pub fn wcscpy(dest: &mut [wchar_t], src: &[wchar_t]) -> usize = wcscpy_g;
    /// C `wcsncpy`: copies at most `n` elements and pads the rest of the
    /// first `min(n, dest.len())` with 0. Returns that count.
    pub fn wcsncpy(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> usize = wcsncpy_g;
    /// POSIX `wcpcpy`: copies `src` and always 0-terminates inside `dest`
    /// (truncating if needed). Returns the index of the terminator.
    pub fn wcpcpy(dest: &mut [wchar_t], src: &[wchar_t]) -> usize = wcpcpy_g;
    /// POSIX `wcpncpy`: [`wcsncpy`], returning the index of the first 0
    /// written, or the count when none was.
    pub fn wcpncpy(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> usize = wcpncpy_g;
    /// C `wcsncat`: appends at most `n` elements of `src`, always
    /// 0-terminating inside `dest`. Returns the new length.
    pub fn wcsncat(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> usize = wcsncat_g;
    /// C `wcscmp`: `-1`, `0` or `1`.
    pub fn wcscmp(s1: &[wchar_t], s2: &[wchar_t]) -> i32 = wcscmp_g;
    /// C `wcsncmp`: [`wcscmp`] over at most `n` elements.
    pub fn wcsncmp(s1: &[wchar_t], s2: &[wchar_t], n: usize) -> i32 = wcsncmp_g;
    /// C `wcschr`: index of the first `c` (the terminator's index for
    /// `c == 0`).
    pub fn wcschr(s: &[wchar_t], c: wchar_t) -> Option<usize> = wcschr_g;
    /// GNU `wcschrnul`: like [`wcschr`], but returns the string length when
    /// `c` is absent.
    pub fn wcschrnul(s: &[wchar_t], c: wchar_t) -> usize = wcschrnul_g;
    /// C `wcsrchr`: index of the last `c` (the terminator's index for
    /// `c == 0`).
    pub fn wcsrchr(s: &[wchar_t], c: wchar_t) -> Option<usize> = wcsrchr_g;
    /// C `wcsstr`: index of the first occurrence of `needle` (`Some(0)`
    /// when empty). Linear time in the worst case.
    pub fn wcsstr(haystack: &[wchar_t], needle: &[wchar_t]) -> Option<usize> = wcsstr_g;
    /// BSD `wcslcpy`: copies up to `dest.len() - 1` elements and
    /// 0-terminates. Returns `wcslen(src)`.
    pub fn wcslcpy(dest: &mut [wchar_t], src: &[wchar_t]) -> usize = wcslcpy_g;
    /// BSD `wcslcat`: appends within `dest.len()` elements, 0-terminating.
    /// Returns the length the result would have without truncation.
    pub fn wcslcat(dest: &mut [wchar_t], src: &[wchar_t]) -> usize = wcslcat_g;
}

/// C `wcscat`: appends `src`, truncating to keep a 0 inside `dest`. Returns
/// the new length.
#[inline]
pub fn wcscat(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    wcsncat(dest, src, usize::MAX)
}

/// C `wcscoll`; in the C/POSIX locale this is [`wcscmp`].
#[inline]
pub fn wcscoll(s1: &[wchar_t], s2: &[wchar_t]) -> i32 {
    wcscmp(s1, s2)
}

/// Index of the first zero `wchar_t` in `s`, if any.
#[inline(always)]
fn find_wnul_g<V: Vector>(s: &[wchar_t]) -> Option<usize> {
    // SAFETY: `s` is readable for `s.len() * U` bytes.
    unsafe {
        first::<V, _>(
            WNul {
                p: s.as_ptr().cast(),
            },
            s.len() * U,
        )
    }
    .map(|b| b / U)
}

/// `wcslen` body.
#[inline(always)]
pub(crate) fn wcslen_g<V: Vector>(s: &[wchar_t]) -> usize {
    find_wnul_g::<V>(s).unwrap_or(s.len())
}

#[inline(always)]
fn wcsnlen_g<V: Vector>(s: &[wchar_t], maxlen: usize) -> usize {
    wcslen_g::<V>(&s[..s.len().min(maxlen)])
}

/// Single-pass SIMD wide-string copy: copies `src[..m]` up to and including
/// the first 0, returning the 0's element index or `m`.
#[inline(always)]
unsafe fn copy_wcs_raw<V: Vector>(d: *mut u8, s: *const u8, m_bytes: usize) -> usize {
    let w = V::BYTES;
    // SAFETY: reads stay in s[..m_bytes] and writes in d[..=0] within d[..m_bytes].
    unsafe {
        let zero = V::splat8(0);
        if m_bytes < w {
            let elems = m_bytes / U;
            let (dp, sp) = (d.cast::<wchar_t>(), s.cast::<wchar_t>());
            for i in 0..elems {
                let c = *sp.add(i);
                *dp.add(i) = c;
                if c == 0 {
                    return i;
                }
            }
            return elems;
        }
        let v = V::load(s);
        let z = wide_eq(v, zero).mask().opaque_x86();
        if !z.is_zero() {
            let k_bytes = z.first_byte() + U;
            if k_bytes == w {
                v.store(d);
            } else {
                crate::memcpy::copy_tiny(d, s, k_bytes);
            }
            return (k_bytes - U) / U;
        }
        v.store(d);
        #[cfg(target_arch = "aarch64")]
        let mut i = if m_bytes >= 2 * w {
            // Copy `[w..2*w)` and align `d + i` up to 32 bytes so paired
            // `stp q, q` stores in the 64B loop are 32B-aligned. `d` is
            // `wchar_t`-aligned so `32 - (d.addr() & 31)` is a multiple of `U`.
            let v1 = V::load(s.add(w));
            let z1 = wide_eq(v1, zero).mask();
            if !z1.is_zero() {
                let j = w + z1.first_byte();
                V::load(s.add(j + U - w)).store(d.add(j + U - w));
                return j / U;
            }
            v1.store(d.add(w));
            32 - (d.addr() & 31)
        } else {
            w
        };
        #[cfg(not(target_arch = "aarch64"))]
        let mut i = w;
        while i + 4 * w <= m_bytes {
            let a = V::load(s.add(i));
            let b = V::load(s.add(i + w));
            let c = V::load(s.add(i + 2 * w));
            let e = V::load(s.add(i + 3 * w));
            let hit = if V::HAS_MIN_U32 && U == 4 {
                a.min_u32(b).min_u32(c.min_u32(e)).has_zero_u32()
            } else {
                crate::vector::any_nonzero_opaque(
                    wide_eq(a, zero)
                        .or(wide_eq(b, zero))
                        .or(wide_eq(c, zero).or(wide_eq(e, zero))),
                )
            };
            if hit {
                break;
            }
            a.store(d.add(i));
            b.store(d.add(i + w));
            c.store(d.add(i + 2 * w));
            e.store(d.add(i + 3 * w));
            i += 4 * w;
        }
        if i + 3 * w <= m_bytes && V::HAS_MIN_U32 && U == 4 {
            let v1 = V::load(s.add(i));
            let v2 = V::load(s.add(i + w));
            let v3 = V::load(s.add(i + 2 * w));
            if !v1.min_u32(v2).min_u32(v3).has_zero_u32() {
                v1.store(d.add(i));
                v2.store(d.add(i + w));
                v3.store(d.add(i + 2 * w));
                i += 3 * w;
            }
        }
        while i + w <= m_bytes {
            let v = V::load(s.add(i));
            let z = wide_eq(v, zero).mask().opaque_x86();
            if !z.is_zero() {
                let j = i + z.first_byte();
                V::load(s.add(j + U - w)).store(d.add(j + U - w));
                return j / U;
            }
            v.store(d.add(i));
            i += w;
        }
        if i < m_bytes {
            let off = m_bytes - w;
            let v = V::load(s.add(off));
            let z = wide_eq(v, zero).mask().opaque_x86().starting_at(i - off);
            if !z.is_zero() {
                let j = off + z.first_byte();
                if j + U == m_bytes {
                    v.store(d.add(off));
                } else {
                    V::load(s.add(j + U - w)).store(d.add(j + U - w));
                }
                return j / U;
            }
            v.store(d.add(off));
        }
        m_bytes / U
    }
}

/// Copies the string in `src[..m]` (`m = min(dest.len(), src.len(), limit)`)
/// including its 0 when present. Returns the 0's index, or `m`.
#[inline(always)]
fn copy_wcs<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t], limit: usize) -> usize {
    let m = dest.len().min(src.len()).min(limit);
    // SAFETY: both slices hold at least `m` elements and cannot alias.
    unsafe { copy_wcs_raw::<V>(dest.as_mut_ptr().cast(), src.as_ptr().cast(), m * U) }
}

#[inline(always)]
fn wcscpy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    let m = dest.len().min(src.len());
    let len = copy_wcs::<V>(dest, src, m);
    if len < m { len + 1 } else { m }
}

#[inline(always)]
fn wcsncpy_parts<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> (usize, usize) {
    let limit = dest.len().min(n);
    let len = copy_wcs::<V>(dest, src, limit);
    fill_g::<V>(&mut dest[len..limit], 0);
    (len, limit)
}

#[inline(always)]
fn wcsncpy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> usize {
    wcsncpy_parts::<V>(dest, src, n).1
}

#[inline(always)]
fn wcpcpy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    let Some(cap) = dest.len().checked_sub(1) else {
        return 0;
    };
    let len = copy_wcs::<V>(dest, src, cap);
    dest[len] = 0;
    len
}

#[inline(always)]
fn wcpncpy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> usize {
    wcsncpy_parts::<V>(dest, src, n).0
}

#[inline(always)]
fn wcsncat_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t], n: usize) -> usize {
    let start = wcslen_g::<V>(dest);
    if start >= dest.len() {
        return start;
    }
    let room = dest.len() - start - 1;
    let tail = &mut dest[start..];
    let len = copy_wcs::<V>(tail, src, room.min(n));
    tail[len] = 0;
    start + len
}

#[inline(always)]
fn wcscmp_g<V: Vector>(s1: &[wchar_t], s2: &[wchar_t]) -> i32 {
    wcsncmp_g::<V>(s1, s2, usize::MAX)
}

#[inline(always)]
fn wcsncmp_g<V: Vector>(s1: &[wchar_t], s2: &[wchar_t], n: usize) -> i32 {
    let m = s1.len().min(s2.len()).min(n);
    let (a, b) = (s1.as_ptr().cast(), s2.as_ptr().cast());
    // SAFETY: both slices hold at least `m` elements.
    match unsafe { first::<V, _>(WMismatch::<true> { a, b }, m * U) } {
        Some(i) => {
            let idx = i / U;
            // SAFETY: idx < m <= s1.len() and s2.len().
            unsafe { (*s1.as_ptr().add(idx)).cmp(&*s2.as_ptr().add(idx)) as i32 }
        }
        None if m == n => 0,
        None => at(s1, m).cmp(&at(s2, m)) as i32,
    }
}

#[inline(always)]
fn chr_or_nul<V: Vector>(s: &[wchar_t], c: wchar_t) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe {
        first::<V, _>(
            WEq::<true> {
                p: s.as_ptr().cast(),
                c,
            },
            s.len() * U,
        )
    }
    .map(|i| i / U)
}

#[inline(always)]
fn wcschr_g<V: Vector>(s: &[wchar_t], c: wchar_t) -> Option<usize> {
    if c == 0 {
        return find_wnul_g::<V>(s);
    }
    chr_or_nul::<V>(s, c).filter(|&i| unsafe { *s.as_ptr().add(i) } == c)
}

#[inline(always)]
fn wcschrnul_g<V: Vector>(s: &[wchar_t], c: wchar_t) -> usize {
    if c == 0 {
        return wcslen_g::<V>(s);
    }
    chr_or_nul::<V>(s, c).unwrap_or(s.len())
}

#[inline(always)]
fn wcsrchr_g<V: Vector>(s: &[wchar_t], c: wchar_t) -> Option<usize> {
    if c == 0 {
        return find_wnul_g::<V>(s);
    }
    let len = wcslen_g::<V>(s);
    wmemrchr_g::<V>(&s[..len], c)
}

#[inline(always)]
fn wcsstr_g<V: Vector>(haystack: &[wchar_t], needle: &[wchar_t]) -> Option<usize> {
    let needle = &needle[..wcslen_g::<V>(needle)];
    if needle.is_empty() {
        return Some(0);
    }
    crate::find::wcsstr::<V>(haystack, needle)
}

#[inline(always)]
fn wcslcpy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    let len = wcslen_g::<V>(src);
    if let Some(cap) = dest.len().checked_sub(1) {
        let k = copy_g::<V>(dest, src, len.min(cap));
        dest[k] = 0;
    }
    len
}

#[inline(always)]
fn wcslcat_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    let size = dest.len();
    let start = wcslen_g::<V>(dest);
    let len = wcslen_g::<V>(src);
    if start >= size {
        return size + len;
    }
    let k = copy_g::<V>(&mut dest[start..], src, len.min(size - start - 1));
    dest[start + k] = 0;
    start + len
}

/// First element that is 0 or whose membership in `set` equals `member`.
#[inline(always)]
fn span(s: &[wchar_t], set: &[wchar_t], member: bool) -> usize {
    let set = &set[..wcslen(set)];
    if set.is_empty() {
        return if member { wcslen(s) } else { 0 };
    }
    s.iter()
        .position(|&c| c == 0 || set.contains(&c) == member)
        .unwrap_or(s.len())
}

/// C `wcsspn`: length of the initial run of elements in `accept`.
#[inline]
pub fn wcsspn(s: &[wchar_t], accept: &[wchar_t]) -> usize {
    span(s, accept, false)
}

/// C `wcscspn`: length of the initial run of elements not in `reject`.
#[inline]
pub fn wcscspn(s: &[wchar_t], reject: &[wchar_t]) -> usize {
    span(s, reject, true)
}

/// C `wcspbrk`: index of the first element in `accept`.
#[inline]
pub fn wcspbrk(s: &[wchar_t], accept: &[wchar_t]) -> Option<usize> {
    if accept.is_empty() || accept[0] == 0 {
        return None;
    }
    let i = span(s, accept, true);
    (i < s.len() && s[i] != 0).then_some(i)
}

#[inline(always)]
fn lower(c: wchar_t) -> wchar_t {
    if (b'A' as wchar_t..=b'Z' as wchar_t).contains(&c) {
        c + 32
    } else {
        c
    }
}

#[inline(always)]
fn case_compare(s1: &[wchar_t], s2: &[wchar_t], n: usize) -> i32 {
    let mut i = 0;
    while i < n {
        let (a, b) = (lower(at(s1, i)), lower(at(s2, i)));
        if a != b {
            return a.cmp(&b) as i32;
        }
        if a == 0 {
            break;
        }
        i += 1;
    }
    0
}

/// POSIX `wcscasecmp` (C locale: ASCII case folding).
#[inline]
pub fn wcscasecmp(s1: &[wchar_t], s2: &[wchar_t]) -> i32 {
    case_compare(s1, s2, usize::MAX)
}

/// POSIX `wcsncasecmp` (C locale): [`wcscasecmp`] over at most `n` elements.
#[inline]
pub fn wcsncasecmp(s1: &[wchar_t], s2: &[wchar_t], n: usize) -> i32 {
    case_compare(s1, s2, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> std::vec::Vec<wchar_t> {
        s.chars().map(|c| c as wchar_t).chain([0]).collect()
    }

    #[test]
    fn lengths_and_search() {
        let long: std::vec::Vec<wchar_t> = (0..100)
            .map(|i| 'a' as wchar_t + i % 20)
            .chain([0, 7])
            .collect();
        for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 40, 100] {
            assert_eq!(wcslen(&long[100 - n..]), n);
        }
        assert_eq!(wcsnlen(&w("hi"), 1), 1);
        let s = w("abcabc");
        assert_eq!(wcschr(&s, 'c' as wchar_t), Some(2));
        assert_eq!(wcschr(&s, 0), Some(6));
        assert_eq!(wcsrchr(&s, 'a' as wchar_t), Some(3));
        assert_eq!(wcschrnul(&s, 'z' as wchar_t), 6);
        assert_eq!(wcsstr(&s, &w("ca")), Some(2));
        assert_eq!(wcsstr(&s, &w("")), Some(0));
        assert_eq!(wcsspn(&s, &w("ab")), 2);
        assert_eq!(wcscspn(&s, &w("c")), 2);
        assert_eq!(wcspbrk(&s, &w("xc")), Some(2));
        assert_eq!(wcspbrk(&s, &w("xy")), None);
    }

    #[test]
    fn compare() {
        assert!(wcscmp(&w("a"), &w("b")) < 0);
        assert_eq!(wcscmp(&w("same"), &w("same")), 0);
        assert!(wcsncmp(&w(""), &w("b"), 1) < 0); // regression: was 0
        assert!(wcsncmp(&w("abc"), &w("ab"), 3) > 0);
        assert_eq!(wcsncmp(&w("abX"), &w("abY"), 2), 0);
        assert_eq!(wcscasecmp(&w("AbC"), &w("aBc")), 0);
        assert!(wcsncasecmp(&w(""), &w("B"), 1) < 0);
    }

    #[test]
    fn copies() {
        let mut d = [7 as wchar_t; 6];
        assert_eq!(wcscpy(&mut d, &w("hey")), 4);
        assert_eq!(&d[..4], &w("hey")[..]);
        assert_eq!(wcsncpy(&mut d, &w("a"), 4), 4);
        assert_eq!(&d[..4], &[b'a' as wchar_t, 0, 0, 0]);
        assert_eq!(wcpcpy(&mut d, &w("toolong")), 5);
        assert_eq!(d[5], 0);
        let mut d = [0 as wchar_t; 6];
        d[0] = 'x' as wchar_t;
        assert_eq!(wcscat(&mut d, &w("yz")), 3);
        assert_eq!(wcsncat(&mut d, &w("0123"), 9), 5);
        assert_eq!(&d, &w("xyz01")[..]);
        assert_eq!(wcslcpy(&mut d[..3], &w("abcd")), 4);
        assert_eq!(wcslcat(&mut d, &w("123")), 5);
    }
}
