//! C string functions (`<string.h>` `str*`, BSD `strl*`) on byte slices.
//!
//! A string is the bytes of the slice before its first NUL, or the whole
//! slice when there is none; positions past the end of a slice read as NUL.

#[cfg(target_arch = "aarch64")]
use crate::arch::out_of_line;
use crate::arch::simd_api;
use crate::mem::{copy_g, fill_g};
use crate::memcpy::copy_tiny;
use crate::scan::{Nul, StrMismatch, first, has_zero32, has_zero64};
use crate::vector::{Mask, V128, Vector};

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

/// Index of the first NUL byte in `s`, if any.
#[inline(always)]
pub(crate) fn find_nul_g<V: Vector>(s: &[u8]) -> Option<usize> {
    // SAFETY: the slice is readable for its length.
    unsafe { first::<V, _>(Nul { p: s.as_ptr() }, s.len()) }
}

/// `strlen` body.
#[inline(always)]
pub(crate) fn strlen_g<V: Vector>(s: &[u8]) -> usize {
    find_nul_g::<V>(s).unwrap_or(s.len())
}

#[inline(always)]
fn strnlen_g<V: Vector>(s: &[u8], maxlen: usize) -> usize {
    strlen_g::<V>(&s[..s.len().min(maxlen)])
}

// ---------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------

#[inline(always)]
fn compare<V: Vector, const FOLD: bool>(s1: &[u8], s2: &[u8], n: usize) -> i32 {
    let m = s1.len().min(s2.len()).min(n);
    #[cfg(target_arch = "aarch64")]
    if !FOLD {
        return compare_exact_aarch64::<V>(s1, s2, n, m);
    }
    // SAFETY: both slices hold at least `m` bytes.
    let (a, b) = match unsafe {
        first::<V, _>(
            StrMismatch::<FOLD> {
                a: s1.as_ptr(),
                b: s2.as_ptr(),
            },
            m,
        )
    } {
        Some(i) => unsafe { (*s1.as_ptr().add(i), *s2.as_ptr().add(i)) },
        None if m == n => return 0,
        None => (at(s1, m), at(s2, m)),
    };
    if FOLD {
        if a == b {
            return 0;
        }
        a.to_ascii_lowercase() as i32 - b.to_ascii_lowercase() as i32
    } else {
        a as i32 - b as i32
    }
}

/// Evaluates to the `i32` it is given, through an empty assembly block that
/// is unique to the call site (`$tag`). Return paths that end in the same
/// few instructions keep their own copy this way; otherwise LLVM merges them
/// and all but one pay a taken branch to reach it.
#[cfg(target_arch = "aarch64")]
macro_rules! unmerged {
    ($tag:literal, $e:expr) => {{
        #[allow(unused_mut)]
        let mut r: i32 = $e;
        #[cfg(not(miri))]
        // SAFETY: the asm is empty.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::asm!(
                concat!("/* ", $tag, " {0:w} */"),
                inout(reg) r,
                options(nomem, nostack, preserves_flags)
            )
        };
        r
    }};
}

/// Difference of the bytes of `x` and `y` at the lowest set bit of `d`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn byte_diff(x: u64, y: u64, d: u64) -> i32 {
    let sh = d.trailing_zeros() & 56;
    ((x >> sh) & 0xff) as i32 - ((y >> sh) & 0xff) as i32
}

/// Nonzero when `x` holds a NUL or differs from `y`; the lowest set bit lies
/// in the first such byte.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn nul_or_diff(x: u64, y: u64) -> u64 {
    // Kept opaque so the subtraction is not rewritten into an addition of
    // `-LO`, a constant that takes two instructions to build.
    let lo = crate::arch::opaque_usize(0x0101_0101_0101_0101) as u64;
    (x ^ y) | (x.wrapping_sub(lo) & !x & 0x8080_8080_8080_8080)
}

/// [`compare`] without case folding on AArch64 (`m` is the number of bytes
/// both slices hold, capped by `n`).
///
/// Up to 16 bytes are compared in general-purpose registers, one class per
/// load width (bytes, 4 and 8) and without a data-dependent branch inside a
/// class: the result comes from the words already loaded. Longer strings
/// are the fall-through path into the NEON scan.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn compare_exact_aarch64<V: Vector>(s1: &[u8], s2: &[u8], n: usize, m: usize) -> i32 {
    use crate::arch::{out_of_line, pin};
    let (a, b) = (s1.as_ptr(), s2.as_ptr());
    // No NUL and no difference in `[0, m)`: equal when that is all of `n`
    // (each caller keeps its own copy of that return), else the strings end
    // with their slices.
    let ends = || at(s1, m) as i32 - at(s2, m) as i32;
    macro_rules! none {
        ($tag:literal) => {{
            if m == n {
                return unmerged!($tag, 0);
            }
            return ends();
        }};
    }
    let word =
        |p: *const u8, i: usize| unsafe { core::ptr::read_unaligned(p.add(i).cast::<u64>()) };
    let half = |p: *const u8, i: usize| unsafe {
        core::ptr::read_unaligned(p.add(i).cast::<u32>()) as u64
    };
    // SAFETY: every read lies inside `[0, m)`, except the page-safe loads.
    unsafe {
        // Below 16 bytes one page-safe 16-byte load per string covers the
        // slices (unless one of them sits in the last 15 bytes of a page:
        // then the in-bounds classes below take over).
        #[cfg(all(not(feature = "strict-bounds"), not(miri)))]
        if m < 16 {
            use crate::scan::{low_lanes, page_has_16};
            out_of_line();
            if m != 0 && page_has_16(a) & page_has_16(b) {
                let x = crate::arch::load_q_off::<0>(a);
                let y = crate::arch::load_q_off::<0>(b);
                let d = StrMismatch::<false>::mismatch_mask::<V128>(x, y) & low_lanes(m);
                if d == 0 {
                    none!("n6");
                }
                let i = d.first_byte();
                return unmerged!("over", *a.add(i) as i32 - *b.add(i) as i32);
            }
        }
        // Below 16 bytes the loads of a class overlap and are combined
        // without a branch; they are in string order, so the first hit found
        // is the first hit of the strings.
        if m < 8 {
            out_of_line();
            if m < 4 {
                out_of_line();
                if m == 0 {
                    none!("n0");
                }
                // First, middle and last byte; the rest is equal and not NUL.
                let (h, l) = (m >> 1, m - 1);
                let x = *a as u64 | (*a.add(h) as u64) << 8 | (*a.add(l) as u64) << 16;
                let y = *b as u64 | (*b.add(h) as u64) << 8 | (*b.add(l) as u64) << 16;
                let (x, y) = (x | !0 << 24, y | !0 << 24);
                let d = nul_or_diff(x, y);
                if d == 0 {
                    none!("n1");
                }
                return unmerged!("tiny", byte_diff(x, y, d));
            }
            let x = half(a, 0) | half(a, m - 4) << 32;
            let y = half(b, 0) | half(b, m - 4) << 32;
            let d = nul_or_diff(x, y);
            if d == 0 {
                none!("n2");
            }
            return unmerged!("small", byte_diff(x, y, d));
        }
        if m <= 16 {
            out_of_line();
            let (x, y) = (word(a, 0), word(b, 0));
            let d = nul_or_diff(x, y);
            let (x1, y1) = (pin(word(a, m - 8)), pin(word(b, m - 8)));
            let d1 = pin(nul_or_diff(x1, y1));
            let (x, y, d) = if d != 0 { (x, y, d) } else { (x1, y1, d1) };
            if d == 0 {
                none!("n3");
            }
            return unmerged!("mid", byte_diff(x, y, d));
        }
        if let Some(i) = first::<V, _>(StrMismatch::<false> { a, b }, m) {
            return *a.add(i) as i32 - *b.add(i) as i32;
        }
        none!("n5");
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
    let m = s1.len().min(s2.len());
    // SAFETY: both slices hold at least `m` bytes.
    let i = unsafe {
        first::<V, _>(
            StrMismatch::<false> {
                a: s1.as_ptr(),
                b: s2.as_ptr(),
            },
            m,
        )
    }
    .unwrap_or(m);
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

/// Writes `s[..=k]` when the first vector `[0..V::BYTES)` contains a NUL
/// (`!z.is_zero()`) and returns the NUL's index.
#[inline(always)]
unsafe fn finish_first_nul<V: Vector>(d: *mut u8, s: *const u8, v: V, z: V::Mask) -> usize {
    let k = z.first_byte() + 1;
    // SAFETY: `1 <= k <= V::BYTES <= m`; writes stay inside `d[..=NUL]`.
    unsafe {
        if k == V::BYTES {
            v.store(d);
        } else {
            copy_tiny(d, s, k);
        }
    }
    k - 1
}

/// Writes the final vector for a NUL found in the tail window `[m - w, m)`
/// (`!z.is_zero()`) after at least `w` bytes were already written, returning
/// the NUL's index.
#[inline(always)]
unsafe fn finish_tail_nul<V: Vector>(
    d: *mut u8,
    s: *const u8,
    m: usize,
    v: V,
    z: V::Mask,
) -> usize {
    let w = V::BYTES;
    let off = m - w;
    let j = off + z.first_byte();
    // SAFETY: `off + w == m` and `j + 1 >= w`, so both stores lie in `[0, m)`.
    unsafe {
        if j + 1 == m {
            v.store(d.add(off));
        } else {
            V::load(s.add(j + 1 - w)).store(d.add(j + 1 - w));
        }
    }
    j
}

/// Finishes copying the final `V::BYTES`-byte overlapping window `[m - w, m)`
/// after at least `w` bytes of `s` have already been copied into `d`.
/// Ignores any NUL bytes strictly before `m - w + skip` (`skip < w`).
#[inline(always)]
unsafe fn copy_str_tail<V: Vector>(
    d: *mut u8,
    s: *const u8,
    m: usize,
    zero: V,
    skip: usize,
) -> usize {
    let w = V::BYTES;
    let off = m - w;
    // SAFETY: `off + w == m` and `skip < w`; at least `w` bytes were already
    // written without a NUL, so any NUL found here satisfies `j + 1 >= w`.
    unsafe {
        let v = V::load(s.add(off));
        let raw = v.eq8(zero).mask();
        let z = if skip == 0 {
            raw
        } else {
            raw.starting_at(skip)
        };
        if z.is_zero() {
            v.store(d.add(off));
            return m;
        }
        finish_tail_nul(d, s, m, v, z)
    }
}

/// Writes the final overlapping `V::BYTES`-byte vector ending at the NUL byte
/// at `base + z.first_byte()` and returns that index.
#[inline(always)]
unsafe fn finish_nul<V: Vector>(d: *mut u8, s: *const u8, base: usize, z: V::Mask) -> usize {
    let j = base + z.first_byte();
    let off = j + 1 - V::BYTES;
    // SAFETY: caller guarantees `!z.is_zero()` and the NUL lies at index
    // `>= V::BYTES - 1` (everything before it was already verified NUL-free),
    // so `off + V::BYTES <= m`.
    unsafe {
        V::load(s.add(off)).store(d.add(off));
    }
    j
}

/// AArch64 64-byte copy-until-NUL block starting at `off` (`off + 64 <= m`),
/// assuming `s[0..16)` was already verified NUL-free and `s[0..off]` copied.
/// Returns `Some(nul_idx)` if a NUL was found in `[off..off+64)`, or `None`
/// after storing all 64 bytes.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy_4vec_at(d: *mut u8, s: *const u8, off: usize, m: usize) -> Option<usize> {
    use core::arch::aarch64::*;
    // SAFETY: caller guarantees `off + 64 <= m` and `s[0..16)` has no NUL.
    unsafe {
        let p = s.add(off);
        let v0 = crate::arch::load_q_off::<0>(p);
        let v1 = crate::arch::load_q_off::<16>(p);
        let v2 = crate::arch::load_q_off::<32>(p);
        let v3 = crate::arch::load_q_off::<48>(p);
        let m01 = vminq_u8(v0, v1);
        let m012 = vminq_u8(m01, v2);
        if vminvq_u8(vminq_u8(m012, v3)) != 0 {
            vst1q_u8(d.add(off), v0);
            vst1q_u8(d.add(off + 16), v1);
            vst1q_u8(d.add(off + 32), v2);
            vst1q_u8(d.add(off + 48), v3);
            return None;
        }
        // Fast path for NUL in the 4th vector (the common case at the end of a string):
        // no reload of `v3` and no redundant load in `finish_tail_nul` when `j + 1 == m`.
        if vminvq_u8(m012) != 0 {
            vst1q_u8(d.add(off), v0);
            vst1q_u8(d.add(off + 16), v1);
            vst1q_u8(d.add(off + 32), v2);
            let z3 = vceqzq_u8(v3).mask();
            return Some(if off + 64 == m {
                finish_tail_nul::<uint8x16_t>(d, s, m, v3, z3)
            } else {
                finish_nul::<uint8x16_t>(d, s, off + 48, z3)
            });
        }
        let z0 = vceqzq_u8(v0).mask();
        if !z0.is_zero() {
            return Some(finish_nul::<uint8x16_t>(d, s, off, z0));
        }
        vst1q_u8(d.add(off), v0);
        let z1 = vceqzq_u8(v1).mask();
        if !z1.is_zero() {
            return Some(finish_nul::<uint8x16_t>(d, s, off + 16, z1));
        }
        vst1q_u8(d.add(off + 16), v1);
        Some(finish_nul::<uint8x16_t>(
            d,
            s,
            off + 32,
            vceqzq_u8(v2).mask(),
        ))
    }
}

/// Copies `s[..m]` (`m >= V::BYTES`) to `d` up to and including the first
/// NUL, in one pass. Returns the NUL's index, or `m` when there is none.
///
/// Once the first vector is written, a NUL at `j` is finished with one
/// vector store ending at `j` (it overlaps bytes already written with the
/// same data), so nothing past the NUL is ever written.
#[inline(always)]
unsafe fn copy_str_raw<V: Vector>(d: *mut u8, s: *const u8, m: usize) -> usize {
    // SAFETY: reads stay in s[..m] and writes in d[..=NUL] within d[..m].
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let zero = V::splat8(0);
        let v = V::load(s);
        let z = v.eq8(zero).mask();
        if !z.is_zero() {
            out_of_line();
            return finish_first_nul(d, s, v, z);
        }
        v.store(d);
        // `m > 144` (anything from 80 works): check `[16..32)` and align
        // `d + i` up to 32 bytes so paired `stp q, q` stores in the 128B
        // loop are always 32B-aligned.
        let v1 = V::load(s.add(16));
        let z1 = v1.eq8(zero).mask();
        if !z1.is_zero() {
            return finish_nul::<V>(d, s, 16, z1);
        }
        v1.store(d.add(16));
        let mut i = 32 - (d.addr() & 31);
        while i + 128 <= m {
            let p = s.add(i);
            let a = V::load_off::<0>(p);
            let b = V::load_off::<16>(p);
            let c = V::load_off::<32>(p);
            let e = V::load_off::<48>(p);
            let f = V::load_off::<64>(p);
            let g = V::load_off::<80>(p);
            let h = V::load_off::<96>(p);
            let k = V::load_off::<112>(p);
            let mn0 = a.min_u8(b).min_u8(c.min_u8(e));
            let mn1 = f.min_u8(g).min_u8(h.min_u8(k));
            if mn0.min_u8(mn1).has_zero_u8() {
                if !mn0.has_zero_u8() {
                    a.store(d.add(i));
                    b.store(d.add(i + 16));
                    c.store(d.add(i + 32));
                    e.store(d.add(i + 48));
                    i += 64;
                }
                return copy_4vec_at(d, s, i, m).unwrap_or(m);
            }
            a.store(d.add(i));
            b.store(d.add(i + 16));
            c.store(d.add(i + 32));
            e.store(d.add(i + 48));
            f.store(d.add(i + 64));
            g.store(d.add(i + 80));
            h.store(d.add(i + 96));
            k.store(d.add(i + 112));
            i += 128;
        }
        if i + 64 <= m {
            if let Some(j) = copy_4vec_at(d, s, i, m) {
                return j;
            }
            i += 64;
        }
        if i < m {
            return copy_4vec_at(d, s, m - 64, m).unwrap_or(m);
        }
        m
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let w = V::BYTES;
        let zero = V::splat8(0);
        let v = V::load(s);
        let z = v.eq8(zero).mask();
        if !z.is_zero() {
            return finish_first_nul(d, s, v, z);
        }
        v.store(d);
        if m <= 2 * w {
            return copy_str_tail::<V>(d, s, m, zero, 0);
        }
        if m <= 5 * w {
            let v1 = V::load(s.add(w));
            if m <= 3 * w {
                let z1 = v1.eq8(zero).mask();
                if !z1.is_zero() {
                    return finish_nul::<V>(d, s, w, z1);
                }
                v1.store(d.add(w));
                return copy_str_tail::<V>(d, s, m, zero, 0);
            }
            let v2 = V::load(s.add(2 * w));
            if m <= 4 * w {
                if !v1.min_u8(v2).has_zero_u8() {
                    v1.store(d.add(w));
                    v2.store(d.add(2 * w));
                    return copy_str_tail::<V>(d, s, m, zero, 0);
                }
                let z1 = v1.eq8(zero).mask();
                if !z1.is_zero() {
                    return finish_nul::<V>(d, s, w, z1);
                }
                v1.store(d.add(w));
                return finish_nul::<V>(d, s, 2 * w, v2.eq8(zero).mask());
            }
            // 4*w < m <= 5*w (129..=160 B on AVX2): one combined check covers
            // `[w..4*w)` so 128-byte strings take 3 checks instead of 5.
            let v3 = V::load(s.add(3 * w));
            if !v1.min_u8(v2).min_u8(v3).has_zero_u8() {
                v1.store(d.add(w));
                v2.store(d.add(2 * w));
                v3.store(d.add(3 * w));
                return copy_str_tail::<V>(d, s, m, zero, 0);
            }
            let z1 = v1.eq8(zero).mask();
            if !z1.is_zero() {
                return finish_nul::<V>(d, s, w, z1);
            }
            v1.store(d.add(w));
            let z2 = v2.eq8(zero).mask();
            if !z2.is_zero() {
                return finish_nul::<V>(d, s, 2 * w, z2);
            }
            v2.store(d.add(2 * w));
            return finish_nul::<V>(d, s, 3 * w, v3.eq8(zero).mask());
        }
        let mut i = w;
        while i + 4 * w <= m {
            let (a, b) = (V::load(s.add(i)), V::load(s.add(i + w)));
            let (c, e) = (V::load(s.add(i + 2 * w)), V::load(s.add(i + 3 * w)));
            if a.min_u8(b).min_u8(c.min_u8(e)).has_zero_u8() {
                break; // the block loop below finds the NUL
            }
            a.store(d.add(i));
            b.store(d.add(i + w));
            c.store(d.add(i + 2 * w));
            e.store(d.add(i + 3 * w));
            i += 4 * w;
        }
        if i + 3 * w <= m {
            let v1 = V::load(s.add(i));
            let v2 = V::load(s.add(i + w));
            let v3 = V::load(s.add(i + 2 * w));
            if !v1.min_u8(v2).min_u8(v3).has_zero_u8() {
                v1.store(d.add(i));
                v2.store(d.add(i + w));
                v3.store(d.add(i + 2 * w));
                i += 3 * w;
            }
        }
        while i + w <= m {
            let v = V::load(s.add(i));
            let z = v.eq8(zero).mask();
            if !z.is_zero() {
                return finish_nul::<V>(d, s, i, z);
            }
            v.store(d.add(i));
            i += w;
        }
        if i < m {
            return copy_str_tail::<V>(d, s, m, zero, i - (m - w));
        }
        m
    }
}

/// Single-pass copy for `m < 32`: avoids touching YMM registers or re-loading
/// already-loaded bytes.
#[inline(always)]
unsafe fn copy_str_small(d: *mut u8, s: *const u8, m: usize) -> usize {
    // SAFETY: forwarded; m < 32, reads in s[..m], writes in d[..=NUL].
    unsafe {
        if m >= 16 {
            let zero = V128::splat8(0);
            let v0 = V128::load(s);
            let z0 = v0.eq8(zero).mask();
            if !z0.is_zero() {
                return finish_first_nul(d, s, v0, z0);
            }
            v0.store(d);
            return copy_str_tail::<V128>(d, s, m, zero, 0);
        }
        if m >= 8 {
            let x0 = core::ptr::read_unaligned(s.cast::<u64>());
            let z0 = has_zero64(x0);
            if z0 != 0 {
                let k = (z0.trailing_zeros() >> 3) as usize + 1;
                if k == 8 {
                    core::ptr::write_unaligned(d.cast::<u64>(), x0);
                } else {
                    copy_tiny(d, s, k);
                }
                return k - 1;
            }
            core::ptr::write_unaligned(d.cast::<u64>(), x0);
            let off = m - 8;
            let x1 = core::ptr::read_unaligned(s.add(off).cast::<u64>());
            let z1 = has_zero64(x1);
            if z1 == 0 {
                core::ptr::write_unaligned(d.add(off).cast::<u64>(), x1);
                return m;
            }
            let j = off + (z1.trailing_zeros() >> 3) as usize;
            if j + 1 == m {
                core::ptr::write_unaligned(d.add(off).cast::<u64>(), x1);
            } else {
                let tail = core::ptr::read_unaligned(s.add(j + 1 - 8).cast::<u64>());
                core::ptr::write_unaligned(d.add(j + 1 - 8).cast::<u64>(), tail);
            }
            return j;
        }
        if m >= 4 {
            let x0 = core::ptr::read_unaligned(s.cast::<u32>());
            let z0 = has_zero32(x0);
            if z0 != 0 {
                let k = (z0.trailing_zeros() >> 3) as usize + 1;
                if k == 4 {
                    core::ptr::write_unaligned(d.cast::<u32>(), x0);
                } else {
                    copy_tiny(d, s, k);
                }
                return k - 1;
            }
            core::ptr::write_unaligned(d.cast::<u32>(), x0);
            let off = m - 4;
            let x1 = core::ptr::read_unaligned(s.add(off).cast::<u32>());
            let z1 = has_zero32(x1);
            if z1 == 0 {
                core::ptr::write_unaligned(d.add(off).cast::<u32>(), x1);
                return m;
            }
            let j = off + (z1.trailing_zeros() >> 3) as usize;
            if j + 1 == m {
                core::ptr::write_unaligned(d.add(off).cast::<u32>(), x1);
            } else {
                let tail = core::ptr::read_unaligned(s.add(j + 1 - 4).cast::<u32>());
                core::ptr::write_unaligned(d.add(j + 1 - 4).cast::<u32>(), tail);
            }
            return j;
        }
        let mut i = 0;
        while i < m {
            let c = *s.add(i);
            *d.add(i) = c;
            if c == 0 {
                return i;
            }
            i += 1;
        }
        m
    }
}

/// AArch64 path for `m >= V::BYTES` when `s[..m - 1]` contains a NUL: one
/// vector at a time, finishing with a vector that ends at the NUL.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy_str_mid<V: Vector>(d: *mut u8, s: *const u8, m: usize) -> usize {
    let w = V::BYTES;
    // SAFETY: reads stay in s[..m] and writes in d[..=NUL] within d[..m].
    unsafe {
        let zero = V::splat8(0);
        let v = V::load(s);
        let z = v.eq8(zero).mask();
        if !z.is_zero() {
            return finish_first_nul(d, s, v, z);
        }
        v.store(d);
        let mut i = w;
        while i + w <= m {
            let v = V::load(s.add(i));
            let z = v.eq8(zero).mask();
            if !z.is_zero() {
                return finish_nul::<V>(d, s, i, z);
            }
            v.store(d.add(i));
            i += w;
        }
        if i < m {
            return copy_str_tail::<V>(d, s, m, zero, i - (m - w));
        }
        m
    }
}

/// AArch64 `8 <= m < 16` (`W = u64`) and `4 <= m < 8` (`W = u32`): one
/// checked head word, then the tail word. Evaluates to the NUL's index (or
/// `m`); leaves `$mid` when the head word holds a NUL.
///
/// When the NUL is the last byte (or absent) the tail is stored at the fixed
/// offset `m - W`. Only a NUL in the middle uses an address computed from the
/// data: a store whose address resolves late stalls loads that read the
/// destination soon afterwards (`strcat`, or `strlen` on the copy).
#[cfg(target_arch = "aarch64")]
macro_rules! copy_str_words {
    ($d:ident, $s:ident, $m:ident, $ty:ty, $has_zero:ident, $mid:lifetime) => {{
        const W: usize = core::mem::size_of::<$ty>();
        let x0 = core::ptr::read_unaligned($s.cast::<$ty>());
        if $has_zero(x0) != 0 {
            out_of_line();
            break $mid;
        }
        core::ptr::write_unaligned($d.cast::<$ty>(), x0);
        let off = $m - W;
        let x1 = core::ptr::read_unaligned($s.add(off).cast::<$ty>());
        // A tail word without a NUL gives `off + W == m`.
        let r = off + ($has_zero(x1).trailing_zeros() >> 3) as usize;
        if r + 1 >= $m {
            core::ptr::write_unaligned($d.add(off).cast::<$ty>(), x1);
        } else {
            out_of_line();
            let tail = core::ptr::read_unaligned($s.add(r + 1 - W).cast::<$ty>());
            core::ptr::write_unaligned($d.add(r + 1 - W).cast::<$ty>(), tail);
        }
        r
    }};
}

/// AArch64 size class `16 * K < m <= 16 * K + 16`: when `s[..m - 1]` has no
/// NUL, copies all `m` bytes with `K + 1` stores and returns `true`;
/// otherwise writes nothing and returns `false`.
///
/// One combined check covers `[0, 16 * K)` and `[m - 17, m - 1)`; the last
/// byte rides along in the tail vector `[m - 16, m)` unexamined.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy_str_class<V: Vector, const K: usize>(d: *mut u8, s: *const u8, m: usize) -> bool {
    // SAFETY: caller guarantees `16 * K < m <= 16 * K + 16` readable and
    // writable bytes; all accesses stay inside `[0, m)`.
    unsafe {
        let mut a = [V::load(s); K];
        let mut mn = a[0].min_u8(V::load(s.add(m - 17)));
        let mut i = 1;
        while i < K {
            a[i] = V::load(s.add(16 * i));
            mn = mn.min_u8(a[i]);
            i += 1;
        }
        if mn.has_zero_u8() {
            return false;
        }
        let t = V::load(s.add(m - 16));
        let mut i = 0;
        while i < K {
            a[i].store(d.add(16 * i));
            i += 1;
        }
        t.store(d.add(m - 16));
        true
    }
}

/// AArch64 copy-until-NUL. Returns the NUL's index (or `m` when there is
/// none); with `END`, the number of bytes copied instead (`strcpy`'s result,
/// which the fast paths know without looking at the last byte).
///
/// The expected call has its NUL as the last byte of the source slice (or
/// no NUL at all). From 17 to 144 bytes every 16-byte size class makes one
/// combined check that `s[..m - 1]` is NUL-free and then copies all `m`
/// bytes with `ceil(m / 16)` stores at fixed, length-derived addresses and
/// no branch on the data: on current cores a short copy costs about a cycle
/// per store and per taken branch, and little else. (A store whose address
/// is computed from loaded data resolves late and stalls loads that read the
/// destination soon afterwards: `strcat`, or `strlen` on the copy.) A NUL
/// anywhere earlier takes a slower out-of-line path.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy_str_a64<V: Vector, const END: bool>(d: *mut u8, s: *const u8, m: usize) -> usize {
    // Converts a NUL index (or `m`) to the result.
    macro_rules! fin {
        ($r:expr) => {{
            let r = $r;
            if END && r < m { r + 1 } else { r }
        }};
    }
    // Result of a fast path: all `m` bytes were copied and only the last one
    // can be a NUL. The barrier keeps LLVM from merging the class epilogues
    // behind an extra jump.
    macro_rules! done {
        () => {{
            let m = crate::arch::opaque_usize(m);
            if END {
                m
            } else {
                m - (*s.add(m - 1) == 0) as usize
            }
        }};
    }
    macro_rules! class {
        ($k:literal, $mid:lifetime) => {{
            if !copy_str_class::<V, $k>(d, s, m) {
                out_of_line();
                break $mid;
            }
            return done!();
        }};
    }
    // SAFETY: both buffers hold `m` non-aliasing bytes. Each class reads and
    // writes only `[0, m)`, and writes past a NUL only when that NUL is the
    // last byte.
    unsafe {
        'mid: {
            if m < 4 {
                out_of_line();
                break 'mid;
            }
            if m < 8 {
                out_of_line();
                return fin!(copy_str_words!(d, s, m, u32, has_zero32, 'mid));
            }
            if m < 16 {
                out_of_line();
                return fin!(copy_str_words!(d, s, m, u64, has_zero64, 'mid));
            }
            if m == 16 {
                out_of_line();
                let v = V::load(s);
                if !v.eq8(V::splat8(0)).mask().low_bytes(15).is_zero() {
                    out_of_line();
                    break 'mid;
                }
                v.store(d);
                return done!();
            }
            // The short classes get one taken branch each.
            if m <= 32 {
                out_of_line();
                class!(1, 'mid)
            }
            if m <= 48 {
                out_of_line();
                class!(2, 'mid)
            }
            if m <= 64 {
                out_of_line();
                class!(3, 'mid)
            }
            if m > 144 {
                out_of_line();
                return fin!(copy_str_raw::<V>(d, s, m));
            }
            // 65..=144: a `match` (LLVM lowers it to a short compare tree)
            // instead of a ladder that would cost the later classes a
            // branch per step; not-taken branches are not free either.
            match (m - 1) >> 4 {
                4 => class!(4, 'mid),
                5 => class!(5, 'mid),
                6 => class!(6, 'mid),
                7 => class!(7, 'mid),
                8 => class!(8, 'mid),
                // SAFETY: `65 <= m <= 144` here.
                _ => core::hint::unreachable_unchecked(),
            }
        }
        // `m < 4`, or a NUL before the last byte. One shared copy of the
        // slow paths and no calls, so the function needs no frame.
        fin!(if m < 16 {
            copy_str_small(d, s, m)
        } else {
            copy_str_mid::<V>(d, s, m)
        })
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy_str_ptr<V: Vector>(d: *mut u8, s: *const u8, m: usize) -> usize {
    // SAFETY: forwarded.
    unsafe { copy_str_a64::<V, false>(d, s, m) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn copy_str_ptr<V: Vector>(d: *mut u8, s: *const u8, m: usize) -> usize {
    // SAFETY: forwarded; both buffers hold `m` non-aliasing bytes.
    unsafe {
        if m < V::BYTES {
            copy_str_small(d, s, m)
        } else {
            copy_str_raw::<V>(d, s, m)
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
    unsafe { copy_str_ptr::<V>(dest.as_mut_ptr(), src.as_ptr(), m) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn strcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    let m = dest.len().min(src.len());
    let r = copy_str_g::<V>(dest, src, m);
    if r < m { r + 1 } else { m }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn strcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    let m = dest.len().min(src.len());
    // SAFETY: both slices hold at least `m` bytes and cannot alias.
    unsafe { copy_str_a64::<V, true>(dest.as_mut_ptr(), src.as_ptr(), m) }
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
fn find_dest_end<V: Vector>(dest: &[u8]) -> usize {
    let w = V::BYTES;
    let n = dest.len();
    if n < w {
        return strlen_g::<V>(dest);
    }
    let p = dest.as_ptr();
    // SAFETY: every block load checks `off + w <= n`.
    unsafe {
        let zero = V::splat8(0);
        'tail: {
            macro_rules! check_block {
                ($k:expr) => {
                    if n < ($k + 1) * w {
                        break 'tail;
                    }
                    let z = V::load(p.add($k * w)).eq8(zero).mask();
                    if !z.is_zero() {
                        return $k * w + z.first_byte();
                    }
                };
            }
            let z0 = V::load(p).eq8(zero).mask();
            if !z0.is_zero() {
                return z0.first_byte();
            }
            check_block!(1);
            check_block!(2);
            check_block!(3);
            // On 16-byte vectors (AArch64/SSE2), unroll to 128 bytes so medium
            // `strcat` destinations avoid entering the 128B-aligned loop and
            // triggering store-forwarding reloads on the terminating NUL.
            if w == 16 {
                check_block!(4);
                check_block!(5);
                check_block!(6);
                check_block!(7);
            }
            return 128 + strlen_g::<V>(&dest[128..]);
        }
        let off = n - w;
        let z = V::load(p.add(off)).eq8(zero).mask();
        if !z.is_zero() {
            off + z.first_byte()
        } else {
            n
        }
    }
}

#[inline(always)]
fn strcat_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    strncat_g::<V>(dest, src, usize::MAX)
}

#[inline(always)]
fn strncat_g<V: Vector>(dest: &mut [u8], src: &[u8], n: usize) -> usize {
    let dlen = dest.len();
    let start = find_dest_end::<V>(dest);
    if start >= dlen {
        return start;
    }
    let room = dlen - start - 1;
    let m = room.min(src.len()).min(n);
    // SAFETY: `start + m < dlen`, and `dest` and `src` cannot alias.
    unsafe {
        let dp = dest.as_mut_ptr().add(start);
        let r = copy_str_ptr::<V>(dp, src.as_ptr(), m);
        if r == m {
            *dp.add(m) = 0;
        }
        start + r
    }
}

#[inline(always)]
fn strlcpy_g<V: Vector>(dest: &mut [u8], src: &[u8]) -> usize {
    let Some(cap) = dest.len().checked_sub(1) else {
        return strlen_g::<V>(src);
    };
    let m = dest.len().min(src.len());
    let r = copy_str_g::<V>(dest, src, m);
    if r < m {
        return r;
    }
    dest[m.min(cap)] = 0;
    m + strlen_g::<V>(&src[m..])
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
    fn strlen_and_strchr_every_size_class_and_position() {
        let mut buf = std::vec![b'.'; 700];
        for n in (0usize..=300).chain([383, 384, 511, 512, 513, 640]) {
            for off in [0usize, 1, 15, 16, 31] {
                assert_eq!(strlen(&buf[off..off + n]), n, "no NUL n={n} off={off}");
                let probe = (0..n).filter(|&p| p < 150 || p + 150 > n || p % 61 == 0);
                for p in probe {
                    buf[off + p] = 0;
                    let s = &buf[off..off + n];
                    assert_eq!(strlen(s), p, "strlen n={n} off={off} p={p}");
                    assert_eq!(strnlen(s, n), p);
                    assert_eq!(crate::search::strchr(s, b'#'), None);
                    assert_eq!(crate::search::strchrnul(s, b'#'), p);
                    buf[off + p] = b'#';
                    let s = &buf[off..off + n];
                    assert_eq!(crate::search::strchr(s, b'#'), Some(p), "n={n} off={off}");
                    // A later match or NUL must not win.
                    if p + 1 < n {
                        buf[off + n - 1] = 0;
                        let s = &buf[off..off + n];
                        assert_eq!(crate::search::strchr(s, b'#'), Some(p));
                        assert_eq!(strlen(s), n - 1);
                        buf[off + n - 1] = b'.';
                    }
                    buf[off + p] = b'.';
                }
            }
        }
    }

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
    fn compare_pair8_second_half_no_underflow() {
        // Regression: `pair8` for lengths 8..16 previously computed `n - 16 + tz`,
        // underflowing in debug builds whenever the NUL or mismatch lay in the upper half.
        for len in 8..16 {
            let mut a = std::vec![b'a'; len];
            let mut b = std::vec![b'A'; len];
            a[len - 1] = 0;
            b[len - 1] = 0;
            assert_eq!(strcasecmp(&a, &b), 0);
            assert!(strcmp(&a, &b) > 0);
            b[..len - 1].fill(b'a');
            assert_eq!(strcmp(&a, &b), 0);
            b[len - 2] = b'b';
            assert!(strcmp(&a, &b) < 0);
            assert!(strcasecmp(&a, &b) < 0);
        }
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

    /// Every slice length across the size classes with the first NUL at
    /// every position (and absent): exact results, nothing written past the
    /// NUL or outside the destination slice.
    #[test]
    fn copy_every_length_and_nul_position() {
        const MAX: usize = 200;
        let mut buf = [0u8; MAX + 32];
        for m in 0..=MAX {
            for p in 0..=m {
                let mut src: std::vec::Vec<u8> = (0..m).map(|i| b'a' + (i % 23) as u8).collect();
                if p < m {
                    src[p] = 0;
                    if p + 3 < m {
                        src[p + 3] = 0; // a later NUL must not matter
                    }
                }
                for stp in [false, true] {
                    buf.fill(0xAA);
                    let dest = &mut buf[16..16 + m];
                    let r = if stp {
                        stpcpy(dest, &src)
                    } else {
                        strcpy(dest, &src)
                    };
                    let copied = if p < m { p + 1 } else { m };
                    let want = if stp { p } else { copied };
                    assert_eq!(r, want, "m={m} p={p} stp={stp}");
                    assert_eq!(&buf[16..16 + copied], &src[..copied], "m={m} p={p}");
                    assert!(
                        buf[..16].iter().all(|&b| b == 0xAA)
                            && buf[16 + copied..].iter().all(|&b| b == 0xAA),
                        "stray write: m={m} p={p} stp={stp}"
                    );
                }
            }
        }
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

    #[test]
    fn cmp_short_strings_every_length_hit_and_limit() {
        // Reference on the same slice semantics.
        fn reference(a: &[u8], b: &[u8], n: usize) -> i32 {
            for i in 0..n {
                let (x, y) = (at(a, i), at(b, i));
                if x != y || x == 0 {
                    return x as i32 - y as i32;
                }
            }
            0
        }
        let base: std::vec::Vec<u8> = (0..48u8).map(|i| b'a' + i % 23).collect();
        for len in 0..=40usize {
            for off in [0usize, 1, 7] {
                let mut a = base[off..off + len].to_vec();
                let mut b = a.clone();
                // No NUL: the strings end with their slices.
                for n in [0, 1, len.saturating_sub(1), len, len + 1, usize::MAX] {
                    assert_eq!(strncmp(&a, &b, n), 0, "len={len} n={n}");
                    assert_eq!(
                        strncmp(&a, &b[..len / 2], n),
                        reference(&a, &b[..len / 2], n),
                        "short len={len} n={n}"
                    );
                }
                for p in 0..len {
                    for (xa, xb) in [(0u8, 0u8), (0, b'z'), (b'z', 0), (0xff, 1), (1, 0xff)] {
                        let (sa, sb) = (a[p], b[p]);
                        (a[p], b[p]) = (xa, xb);
                        // A later, opposite-sign difference must not win.
                        let last = (p + 1 < len).then(|| (a[len - 1], b[len - 1]));
                        if p + 1 < len {
                            (a[len - 1], b[len - 1]) = (xb | 1, xa | 2);
                        }
                        assert_eq!(
                            strcmp(&a, &b),
                            reference(&a, &b, usize::MAX),
                            "len={len} p={p}"
                        );
                        for n in [p, p + 1, len, len + 3] {
                            assert_eq!(
                                strncmp(&a, &b, n),
                                reference(&a, &b, n),
                                "len={len} p={p} n={n}"
                            );
                        }
                        if let Some((la, lb)) = last {
                            (a[len - 1], b[len - 1]) = (la, lb);
                        }
                        (a[p], b[p]) = (sa, sb);
                    }
                }
            }
        }
    }
}
