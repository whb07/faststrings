//! Memory functions (`<string.h>` `mem*`, BSD `bzero`/`bcmp`) on slices.
//!
//! Copies run on the crate's own kernels; nothing here lowers to a call into
//! the system C library.

use crate::arch::simd_api;
use crate::vector::Vector;
use crate::{find, raw, scan};

/// C `memmove` on slices: copies `min(dest.len(), src.len())` bytes.
///
/// Borrowing rules make overlapping `&mut`/`&` slices impossible, so this is
/// [`memcpy`]; use [`raw::memmove`] for overlapping regions.
#[inline]
pub fn memmove(dest: &mut [u8], src: &[u8]) -> usize {
    memcpy(dest, src)
}

simd_api! {
    /// C `memcpy`: copies `min(dest.len(), src.len())` bytes; returns the
    /// count.
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memcpy;
    /// let mut dest = [0u8; 5];
    /// assert_eq!(memcpy(&mut dest, b"hello"), 5);
    /// assert_eq!(&dest, b"hello");
    /// ```
    pub fn memcpy(dest: &mut [u8], src: &[u8]) -> usize = memcpy_g;
    /// C `memset`: sets every byte of `dest` to `c`; returns `dest.len()`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memset;
    /// let mut buf = [0u8; 5];
    /// memset(&mut buf, b'x');
    /// assert_eq!(&buf, b"xxxxx");
    /// ```
    pub fn memset(dest: &mut [u8], c: u8) -> usize = memset_g;
    /// C `memcmp` over the common prefix; when that is equal, the shorter
    /// slice orders first.
    ///
    /// Returns the difference of the first differing bytes (as `u8`), or
    /// `-1`, `0`, `1` by length.
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memcmp;
    /// assert!(memcmp(b"abc", b"abd") < 0);
    /// assert_eq!(memcmp(b"abc", b"abc"), 0);
    /// assert!(memcmp(b"abd", b"abc") > 0);
    /// ```
    pub fn memcmp(s1: &[u8], s2: &[u8]) -> i32 = memcmp_g;
    /// C `memcmp` over exactly `min(n, s1.len(), s2.len())` bytes.
    pub fn memcmp_n(s1: &[u8], s2: &[u8], n: usize) -> i32 = memcmp_n_g;
    /// C `memchr`: index of the first `c` in `s`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memchr;
    /// assert_eq!(memchr(b"hello", b'l'), Some(2));
    /// assert_eq!(memchr(b"hello", b'x'), None);
    /// ```
    pub fn memchr(s: &[u8], c: u8) -> Option<usize> = memchr_g;
    /// GNU `memrchr`: index of the last `c` in `s`.
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memrchr;
    /// assert_eq!(memrchr(b"hello", b'l'), Some(3));
    /// ```
    pub fn memrchr(s: &[u8], c: u8) -> Option<usize> = memrchr_g;
    /// C `memccpy`: copies bytes up to and including the first `c`, at most
    /// `min(dest.len(), src.len())` bytes. Returns the index just past the
    /// copied `c`, or `None` if `c` was not found (everything was copied).
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memccpy;
    /// let mut dest = [0u8; 10];
    /// assert_eq!(memccpy(&mut dest, b"hello world", b' '), Some(6));
    /// assert_eq!(&dest[..6], b"hello ");
    /// ```
    pub fn memccpy(dest: &mut [u8], src: &[u8], c: u8) -> Option<usize> = memccpy_g;
    /// GNU `memmem`: index of the first occurrence of `needle` in
    /// `haystack` (`Some(0)` for an empty needle). Linear time in the worst
    /// case.
    ///
    /// # Examples
    /// ```
    /// use faststrings::mem::memmem;
    /// assert_eq!(memmem(b"hello world", b"wor"), Some(6));
    /// assert_eq!(memmem(b"hello world", b"xyz"), None);
    /// assert_eq!(memmem(b"hello", b""), Some(0));
    /// ```
    pub fn memmem(haystack: &[u8], needle: &[u8]) -> Option<usize> = memmem_g;
}

#[inline(always)]
fn memcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    copy_g::<V>(dest, src, usize::MAX)
}

#[inline(always)]
fn memset_g<V: Vector>(dest: &mut [u8], c: u8) -> usize {
    fill_g::<V>(dest, c);
    dest.len()
}

#[inline(always)]
fn memcmp_g<V: Vector>(s1: &[u8], s2: &[u8]) -> i32 {
    // Equal lengths (the C use of `memcmp`) return the kernel's result as
    // is: no `min`, and "equal" ends in a two-instruction epilogue that
    // LLVM duplicates into every size class instead of branching to a
    // shared one. Slices of different lengths take one tail jump.
    #[cfg(target_arch = "aarch64")]
    {
        let n = s1.len();
        // Both rare cases leave the hot path together (the kernel's own
        // `n < 8` test folds into this one).
        if (n != s2.len()) | (n < 8) {
            crate::arch::out_of_line();
            if n != s2.len() {
                return memcmp_uneven(s1, s2);
            }
        }
        // SAFETY: both slices hold `n` bytes.
        unsafe { raw::memcmp_g::<V>(s1.as_ptr(), s2.as_ptr(), n) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        memcmp_len_g::<V>(s1, s2)
    }
}

/// [`memcmp`] for slices of different lengths (kept out of line).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn memcmp_uneven(s1: &[u8], s2: &[u8]) -> i32 {
    memcmp_len_g::<core::arch::aarch64::uint8x16_t>(s1, s2)
}

/// `memcmp` over the common prefix, then by length.
#[inline(always)]
fn memcmp_len_g<V: Vector>(s1: &[u8], s2: &[u8]) -> i32 {
    let n = s1.len().min(s2.len());
    // SAFETY: both slices hold at least `n` bytes.
    let cmp = unsafe { raw::memcmp_g::<V>(s1.as_ptr(), s2.as_ptr(), n) };
    if cmp != 0 {
        cmp
    } else {
        s1.len().cmp(&s2.len()) as i32
    }
}

#[inline(always)]
fn memcmp_n_g<V: Vector>(s1: &[u8], s2: &[u8], n: usize) -> i32 {
    let n = s1.len().min(s2.len()).min(n);
    // SAFETY: both slices hold at least `n` bytes.
    unsafe { raw::memcmp_g::<V>(s1.as_ptr(), s2.as_ptr(), n) }
}

/// `memchr` body.
#[inline(always)]
pub(crate) fn memchr_g<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe { scan::first::<V, _>(scan::Eq { p: s.as_ptr(), c }, s.len()) }
}

#[inline(always)]
pub(crate) fn memrchr_g<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe { scan::last::<V, _>(scan::Eq { p: s.as_ptr(), c }, s.len()) }
}

/// Copies `min(dest.len(), src.len(), n)` bytes with the `V`-width kernel.
#[inline(always)]
pub(crate) fn copy_g<V: Vector>(dest: &mut [u8], src: &[u8], n: usize) -> usize {
    let n = dest.len().min(src.len()).min(n);
    // SAFETY: both slices hold at least `n` bytes and cannot alias.
    unsafe { V::copy(dest.as_mut_ptr(), src.as_ptr(), n) };
    n
}

/// Fills `dest` with `c` using the `V`-width kernel.
#[inline(always)]
pub(crate) fn fill_g<V: Vector>(dest: &mut [u8], c: u8) {
    // SAFETY: the slice is writable for its length.
    unsafe { V::fill(dest.as_mut_ptr(), c, dest.len()) };
}

#[inline(always)]
fn memccpy_g<V: Vector>(dest: &mut [u8], src: &[u8], c: u8) -> Option<usize> {
    let n = dest.len().min(src.len());
    let stop = memchr_g::<V>(&src[..n], c).map(|i| i + 1);
    copy_g::<V>(dest, src, stop.unwrap_or(n));
    stop
}

#[inline(always)]
fn memmem_g<V: Vector>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    find::memmem::<V>(haystack, needle)
}

/// C23/BSD `explicit_bzero`: zeroes `s` in a way the optimizer cannot
/// remove, even when `s` is never read again.
#[inline]
pub fn explicit_bzero(s: &mut [u8]) {
    memset(s, 0);
    // The empty asm takes the pointer and may read memory, so the stores
    // above are observable and cannot be eliminated as dead.
    #[cfg(not(miri))]
    // SAFETY: the asm block does nothing.
    unsafe {
        core::arch::asm!("/* {0} */", in(reg) s.as_ptr(), options(nostack, preserves_flags))
    };
    #[cfg(miri)]
    core::hint::black_box(s.as_ptr());
}

/// BSD `bzero`: zeroes `s`.
#[inline]
pub fn bzero(s: &mut [u8]) {
    memset(s, 0);
}

/// BSD `bcmp`: 0 when the slices are equal, nonzero otherwise.
#[inline]
pub fn bcmp(s1: &[u8], s2: &[u8]) -> i32 {
    memcmp(s1, s2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    #[test]
    fn copies_set_compare() {
        let mut dest = [0u8; 5];
        assert_eq!(memcpy(&mut dest, b"hello"), 5);
        assert_eq!(&dest, b"hello");
        let mut short = [0u8; 3];
        assert_eq!(memmove(&mut short, b"hello"), 3);
        assert_eq!(&short, b"hel");
        assert_eq!(memcmp(b"abc", b"abc"), 0);
        assert!(memcmp(b"abc", b"abd") < 0);
        assert!(memcmp(b"ab", b"abc") < 0);
        assert_eq!(memcmp(b"\xff", b"\x01"), 0xfe);
        assert_eq!(memcmp_n(b"abc", b"abd", 2), 0);
    }

    #[test]
    fn memchr_memrchr_every_position_and_alignment() {
        // Regression: the aligned long-scan path once skipped bytes between
        // the unaligned head vectors and the first aligned block.
        let mut buf = std::vec![b'.'; 1300];
        for n in [
            0usize, 1, 3, 15, 31, 33, 64, 127, 129, 511, 512, 513, 700, 1100,
        ] {
            for off in [0usize, 1, 7, 16, 31, 33, 48, 63] {
                let probe: std::vec::Vec<usize> =
                    (0..n).filter(|&p| p < 140 || p + 140 > n).collect();
                for &p in &probe {
                    buf[off + p] = b'#';
                    let s = &buf[off..off + n];
                    assert_eq!(memchr(s, b'#'), Some(p), "memchr n={n} off={off} p={p}");
                    assert_eq!(memrchr(s, b'#'), Some(p), "memrchr n={n} off={off} p={p}");
                    buf[off + p] = b'.';
                }
                assert_eq!(memchr(&buf[off..off + n], b'#'), None);
            }
        }
    }

    #[test]
    fn memcmp_every_size_class_and_mismatch_position() {
        let a: Vec<u8> = (0..1200u32).map(|i| (i % 251) as u8 | 1).collect();
        let mut b = a.clone();
        for n in (0usize..=300).chain([383, 384, 511, 512, 513, 1023, 1100]) {
            for off in [0usize, 1, 15, 31] {
                let (x, range) = (&a[off..off + n], off..off + n);
                assert_eq!(memcmp(x, &b[range.clone()]), 0, "equal n={n} off={off}");
                let probe = (0..n).filter(|&p| p < 70 || p + 70 > n || p % 61 == 0);
                for p in probe {
                    // A later, opposite-sign difference must not win.
                    let last = off + n - 1;
                    b[off + p] = b[off + p].wrapping_add(2);
                    if p != n - 1 {
                        b[last] = b[last].wrapping_sub(1);
                    }
                    let want = a[off + p] as i32 - b[off + p] as i32;
                    assert_eq!(memcmp(x, &b[range.clone()]), want, "n={n} off={off} p={p}");
                    assert_eq!(memcmp(&b[range.clone()], x), -want, "n={n} off={off} p={p}");
                    b[off + p] = a[off + p];
                    b[last] = a[last];
                }
            }
        }
    }

    #[test]
    fn memccpy_and_memmem() {
        let mut dest = [0u8; 10];
        assert_eq!(memccpy(&mut dest, b"hello world", b' '), Some(6));
        assert_eq!(&dest[..6], b"hello ");
        assert_eq!(memccpy(&mut dest, b"abc", b'z'), None);
        assert_eq!(memmem(b"hello world", b"wor"), Some(6));
        assert_eq!(memmem(b"hello", b""), Some(0));
        assert_eq!(memmem(b"ab", b"abc"), None);
    }

    #[test]
    fn memmem_adversarial_stays_linear_and_correct() {
        // First and last needle bytes match everywhere; mismatch mid-needle.
        let hay = std::vec![b'a'; 1 << 16];
        let mut needle = std::vec![b'a'; 2048];
        needle[1024] = b'b';
        assert_eq!(memmem(&hay, &needle), None);
        let mut hay2 = hay.clone();
        hay2[40_000..40_000 + 2048].copy_from_slice(&needle);
        assert_eq!(memmem(&hay2, &needle), Some(40_000));
    }

    #[test]
    fn zeroing() {
        let mut buf: Vec<u8> = (1..=200).collect();
        explicit_bzero(&mut buf);
        assert!(buf.iter().all(|&b| b == 0));
        let mut buf = [1u8, 2, 3];
        bzero(&mut buf);
        assert_eq!(buf, [0; 3]);
        assert_eq!(bcmp(b"abc", b"abc"), 0);
    }

    #[test]
    fn memcmp_orders_unequal_lengths() {
        let a: Vec<u8> = (0..80u8).map(|i| i | 1).collect();
        for n in (0usize..=40).chain([63, 64, 65]) {
            for extra in 1..=3usize {
                let (short, long) = (&a[..n], &a[..n + extra]);
                assert_eq!(memcmp(short, long), -1, "n={n}");
                assert_eq!(memcmp(long, short), 1, "n={n}");
                if n > 0 {
                    // A difference in the common prefix wins over the lengths.
                    let mut b = long.to_vec();
                    b[n - 1] = b[n - 1].wrapping_add(2);
                    assert_eq!(memcmp(short, &b), -2, "n={n}");
                    assert_eq!(memcmp(&b, short), 2, "n={n}");
                }
            }
        }
    }
}
