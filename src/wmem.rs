//! Wide memory functions (`<wchar.h>` `wmem*`) on `wchar_t` slices.

use crate::arch::simd_api;
use crate::scan::{WEq, WMismatch, WideUnit, first, last};
use crate::types::wchar_t;
use crate::vector::Vector;

pub(crate) const U: usize = core::mem::size_of::<wchar_t>();

/// Copies `n` wide characters with the `V`-width kernel.
#[inline(always)]
pub(crate) fn copy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t], n: usize) {
    assert!(n <= dest.len() && n <= src.len());
    // SAFETY: both slices hold at least `n` elements and cannot alias.
    unsafe { V::copy(dest.as_mut_ptr().cast(), src.as_ptr().cast(), n * U) };
}

/// Sets every element of `dest` to `c` with the `V`-width kernel.
#[inline(always)]
pub(crate) fn fill_g<V: Vector>(dest: &mut [wchar_t], c: wchar_t) {
    let (p, n) = (dest.as_mut_ptr().cast::<u8>(), dest.len() * U);
    let bytes = c.to_ne_bytes();
    // SAFETY: stores stay in the slice; `n` is a multiple of the element size.
    unsafe {
        if bytes.iter().all(|&b| b == bytes[0]) {
            return V::fill(p, bytes[0], n);
        }
        let w = V::BYTES;
        if n < w {
            // `c` is not a repeated byte here, so this loop cannot be turned
            // into a `memset` call.
            for x in dest.iter_mut() {
                *x = c;
            }
            return;
        }
        let v = <wchar_t as WideUnit>::splat::<V>(c);
        let mut i = 0;
        while i + w <= n {
            v.store(p.add(i));
            i += w;
        }
        if i < n {
            v.store(p.add(n - w));
        }
    }
}

simd_api! {
    /// C `wmemcpy`: copies `min(dest.len(), src.len())` elements; returns
    /// the count.
    pub fn wmemcpy(dest: &mut [wchar_t], src: &[wchar_t]) -> usize = wmemcpy_g;
    /// C `wmemset`: sets every element of `dest` to `c`; returns the count.
    pub fn wmemset(dest: &mut [wchar_t], c: wchar_t) -> usize = wmemset_g;
    /// C `wmemcmp` over the common prefix (`-1`/`1` by element value, as
    /// `wchar_t`), then by length.
    pub fn wmemcmp(s1: &[wchar_t], s2: &[wchar_t]) -> i32 = wmemcmp_g;
    /// C `wmemchr`: index of the first `c`.
    pub fn wmemchr(s: &[wchar_t], c: wchar_t) -> Option<usize> = wmemchr_g;
    /// `wmemrchr` (extension): index of the last `c`.
    pub fn wmemrchr(s: &[wchar_t], c: wchar_t) -> Option<usize> = wmemrchr_g;
}

/// GNU `wmempcpy`: [`wmemcpy`], returning the index one past the last copied
/// element.
#[inline]
pub fn wmempcpy(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    wmemcpy(dest, src)
}

/// C `wmemmove` on slices. Borrowing rules make overlapping `&mut`/`&`
/// slices impossible, so this is [`wmemcpy`]; use [`crate::raw::memmove`]
/// on the underlying bytes for overlapping regions.
#[inline]
pub fn wmemmove(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    wmemcpy(dest, src)
}

#[inline(always)]
fn wmemcpy_g<V: Vector>(dest: &mut [wchar_t], src: &[wchar_t]) -> usize {
    let n = dest.len().min(src.len());
    copy_g::<V>(dest, src, n);
    n
}

#[inline(always)]
fn wmemset_g<V: Vector>(dest: &mut [wchar_t], c: wchar_t) -> usize {
    fill_g::<V>(dest, c);
    dest.len()
}

#[inline(always)]
fn wmemcmp_g<V: Vector>(s1: &[wchar_t], s2: &[wchar_t]) -> i32 {
    let n = s1.len().min(s2.len());
    let (a, b) = (s1.as_ptr().cast(), s2.as_ptr().cast());
    // SAFETY: both slices hold at least `n` elements.
    match unsafe { first::<V, _>(WMismatch::<false> { a, b }, n * U) } {
        Some(i) => s1[i / U].cmp(&s2[i / U]) as i32,
        None => s1.len().cmp(&s2.len()) as i32,
    }
}

/// `wmemchr` body (element index).
#[inline(always)]
pub(crate) fn wmemchr_g<V: Vector>(s: &[wchar_t], c: wchar_t) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe {
        first::<V, _>(
            WEq::<false> {
                p: s.as_ptr().cast(),
                c,
            },
            s.len() * U,
        )
    }
    .map(|i| i / U)
}

#[inline(always)]
fn wmemrchr_g<V: Vector>(s: &[wchar_t], c: wchar_t) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe {
        last::<V, _>(
            WEq::<false> {
                p: s.as_ptr().cast(),
                c,
            },
            s.len() * U,
        )
    }
    .map(|i| i / U)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> std::vec::Vec<wchar_t> {
        s.chars().map(|c| c as wchar_t).collect()
    }

    #[test]
    fn copy_set_compare_search() {
        let src = w("hello wide world");
        let mut dest = std::vec![0 as wchar_t; 20];
        assert_eq!(wmemcpy(&mut dest, &src), 16);
        assert_eq!(&dest[..16], &src[..]);
        for n in [0usize, 1, 3, 7, 8, 9, 17, 40] {
            let mut d = std::vec![0 as wchar_t; n + 2];
            assert_eq!(wmemset(&mut d[1..=n], 0x1234), n);
            assert!(d[1..=n].iter().all(|&x| x == 0x1234));
            assert_eq!((d[0], d[n + 1]), (0, 0));
            wmemset(&mut d[1..=n], -1i32 as wchar_t);
            assert!(d[1..=n].iter().all(|&x| x == -1i32 as wchar_t));
        }
        assert_eq!(wmemcmp(&src, &src), 0);
        assert!(wmemcmp(&w("abc"), &w("abd")) < 0);
        assert!(wmemcmp(&w("ab"), &w("abc")) < 0);
        assert_eq!(wmemchr(&src, 'w' as wchar_t), Some(6));
        assert_eq!(wmemrchr(&src, 'w' as wchar_t), Some(11));
        assert_eq!(wmemchr(&src, 'z' as wchar_t), None);
    }
}
