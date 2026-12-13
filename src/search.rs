//! C string search functions (`strchr`, `strstr`, `strspn`, ...) on byte
//! slices. Each scans the string once and stops at its NUL.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::arch::simd_api;
use crate::find;
use crate::mem::memrchr_g;
use crate::scan::{EqOrNul, InSet2OrNul, InSetOrNul, NotInSet, NotInSet2, first};
#[cfg(target_arch = "x86_64")]
use crate::scan::{has_zero_exact32, has_zero_exact64, splat32, splat64};
use crate::str::{find_nul_g, strlen_g};
#[cfg(target_arch = "x86_64")]
use crate::vector::V128;
use crate::vector::{Mask, Vector};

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

/// One bit per byte (in order) of four `0x00`/`0xFF` match vectors.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn movemask64(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t, d: uint8x16_t) -> u64 {
    const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: NEON is part of the AArch64 baseline; `BITS` is 16 bytes.
    unsafe {
        let bits = vld1q_u8(BITS.as_ptr());
        let ab = vpaddq_u8(vandq_u8(a, bits), vandq_u8(b, bits));
        let cd = vpaddq_u8(vandq_u8(c, bits), vandq_u8(d, bits));
        let s = vpaddq_u8(ab, cd);
        vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(s, s)), 0)
    }
}

/// `strchr` on AArch64.
///
/// A C string passed as a slice usually ends exactly at its NUL, so the
/// scan covers the body `[0, len)` with `len = n - 1` and a miss lands on
/// the last byte: the candidate position is then always readable and one
/// byte compare decides the result, whatever stopped the scan. Size classes
/// are those of the body length; from 4 to 15 and from 33 to 80 bytes they
/// have no data-dependent branch.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn strchr_neon(s: &[u8], c: u8) -> Option<usize> {
    use crate::arch::opaque_usize;
    use crate::arch::out_of_line;
    use crate::scan::{Scan, first_after_block0, pair4};
    let (p, n) = (s.as_ptr(), s.len());
    let e = EqOrNul { p, c };
    // SAFETY: every read lies inside `[0, n)`.
    unsafe {
        // Every class computes `len` and ends on its own: the barriers keep
        // LLVM from hoisting the subtraction above the dispatch and from
        // merging the epilogues behind a jump.
        let fin = |pos: usize| (*p.add(pos) == c).then_some(pos);
        // Below 16 bytes one page-safe 16-byte load covers the slice.
        #[cfg(all(not(feature = "strict-bounds"), not(miri)))]
        if n < 16 {
            out_of_line();
            if n == 0 {
                return None;
            }
            let m = crate::scan::overread_mask(e, n);
            if m == 0 {
                return None;
            }
            return fin(m.first_byte());
        }
        if n < 5 {
            out_of_line();
            if n == 0 {
                return None;
            }
            let len = n - 1;
            // Probes at 0, `len / 2` and `len - 1` cover a body of up to
            // three bytes.
            let hit = |i: usize| {
                let b = *p.add(i);
                b == 0 || b == c
            };
            let mid = len >> 1;
            let pos = if len == 0 || hit(0) {
                0
            } else if hit(mid) {
                mid
            } else if hit(len - 1) {
                len - 1
            } else {
                len
            };
            return fin(pos);
        }
        if n < 9 {
            out_of_line();
            let len = opaque_usize(n) - 1;
            // Lanes 0..4 are `[0, 4)`, lanes 4..8 are `[len - 4, len)`; the
            // sentinel makes a miss read as lane 8, i.e. `len`.
            let x = pair4(p, len);
            let m = e.test(x, x).mask() | 1 << 32;
            let back = if m as u16 == 0 {
                len.wrapping_sub(8)
            } else {
                0
            };
            return fin(opaque_usize(back.wrapping_add(m.first_byte())));
        }
        if n < 17 {
            out_of_line();
            let len = opaque_usize(n) - 1;
            // Lanes 0..8 are `[0, 8)`, lanes 8..16 are `[len - 8, len)`; a
            // miss reads as lane 16, i.e. `len`.
            let x = vld1q_lane_u64::<1>(
                p.add(len - 8).cast(),
                vreinterpretq_u64_u8(vcombine_u8(vld1_u8(p), vdup_n_u8(0))),
            );
            let x = vreinterpretq_u8_u64(x);
            let m = e.test(x, x).mask();
            let back = if m as u32 == 0 {
                len.wrapping_sub(16)
            } else {
                0
            };
            return fin(opaque_usize(back.wrapping_add(m.first_byte())));
        }
        // Early hits leave before any dispatch on the length.
        let m = e.block_mask::<uint8x16_t>(0);
        if m != 0 {
            out_of_line();
            return fin(m.first_byte());
        }
        let len = opaque_usize(n) - 1;
        if len <= 32 {
            out_of_line();
            // A miss reads as lane 16, i.e. `len`.
            let m = e.block_mask::<uint8x16_t>(len - 16);
            return fin(opaque_usize(len - 16 + m.first_byte()));
        }
        if len <= 80 {
            out_of_line();
            // Blocks at 16, `o1`, `len - 32` and `len - 16` cover
            // `[16, len)`; the first match in that order is the first in
            // the string (a tail block that starts before byte 32 only
            // repeats bytes the earlier blocks ruled out).
            let (o1, tail) = ((len - 16).min(32), len - 32);
            let m = movemask64(
                e.block::<uint8x16_t>(16),
                e.block::<uint8x16_t>(o1),
                e.block::<uint8x16_t>(tail),
                e.block::<uint8x16_t>(tail + 16),
            );
            let i = m.trailing_zeros() as usize;
            let front = if i < 16 { 16 } else { o1 - 16 };
            // A miss is bit 64, i.e. `len`.
            let base = if i < 32 { front } else { len.wrapping_sub(64) };
            return fin(opaque_usize(base.wrapping_add(i)));
        }
        fin(first_after_block0::<uint8x16_t, _>(e, len).unwrap_or(len))
    }
}

#[inline(always)]
fn strchr_g<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    {
        strchr_neon(s, c)
    }
    #[cfg(target_arch = "x86_64")]
    {
        chr_or_nul::<V>(s, c).filter(|&i| unsafe { *s.as_ptr().add(i) } == c)
    }
}

#[inline(always)]
fn strchrnul_g<V: Vector>(s: &[u8], c: u8) -> usize {
    chr_or_nul::<V>(s, c).unwrap_or(s.len())
}

/// Last match strictly before the first NUL byte, from byte masks.
#[inline(always)]
fn resolve_before_nul<M: Mask>(mc: M, z: M, base: usize) -> Option<usize> {
    let mc = if !z.is_zero() { mc.before_first(z) } else { mc };
    (!mc.is_zero()).then(|| base + mc.last_elem(1))
}

/// Single-pass `strrchr` for `V::BYTES <= n <= 2 * V::BYTES` (`c != 0`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn strrchr_2vec<V: Vector>(p: *const u8, n: usize, c: u8) -> Option<usize> {
    let w = V::BYTES;
    // SAFETY: every read lies inside [0, n).
    unsafe {
        let zero = V::splat8(0);
        let vc = V::splat8(c);
        let v0 = V::load(p);
        let z0 = v0.eq8(zero).mask();
        if !z0.is_zero() {
            return resolve_before_nul(v0.eq8(vc).mask(), z0, 0);
        }
        let v1 = V::load(p.add(n - w));
        let z1 = v1.eq8(zero).mask();
        if let Some(pos) = resolve_before_nul(v1.eq8(vc).mask(), z1, n - w) {
            return Some(pos);
        }
        let m0 = v0.eq8(vc).mask();
        (!m0.is_zero()).then(|| m0.last_elem(1))
    }
}

/// Single-pass `strrchr` for `n <= 32` (`c != 0`): SWAR for `< 16` bytes and
/// two 128-bit vectors for `16..=32` (stays off YMM registers on x86-64).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn strrchr_le32(p: *const u8, n: usize, c: u8) -> Option<usize> {
    // SAFETY: every read lies inside [0, n).
    unsafe {
        if n < 16 {
            if n >= 8 {
                let k = splat64(c);
                let x0 = core::ptr::read_unaligned(p.cast::<u64>());
                let z0 = has_zero_exact64(x0);
                let m0 = has_zero_exact64(x0 ^ k);
                if z0 != 0 {
                    let mask = m0 & ((z0 & z0.wrapping_neg()) - 1);
                    return (mask != 0).then(|| (63 - mask.leading_zeros() as usize) >> 3);
                }
                let x1 = core::ptr::read_unaligned(p.add(n - 8).cast::<u64>());
                let z1 = has_zero_exact64(x1);
                let m1 = has_zero_exact64(x1 ^ k);
                let mask1 = if z1 != 0 {
                    m1 & ((z1 & z1.wrapping_neg()) - 1)
                } else {
                    m1
                };
                if mask1 != 0 {
                    return Some(n - 8 + ((63 - mask1.leading_zeros() as usize) >> 3));
                }
                return (m0 != 0).then(|| (63 - m0.leading_zeros() as usize) >> 3);
            }
            if n >= 4 {
                let k = splat32(c);
                let x0 = core::ptr::read_unaligned(p.cast::<u32>());
                let z0 = has_zero_exact32(x0);
                let m0 = has_zero_exact32(x0 ^ k);
                if z0 != 0 {
                    let mask = m0 & ((z0 & z0.wrapping_neg()) - 1);
                    return (mask != 0).then(|| (31 - mask.leading_zeros() as usize) >> 3);
                }
                let x1 = core::ptr::read_unaligned(p.add(n - 4).cast::<u32>());
                let z1 = has_zero_exact32(x1);
                let m1 = has_zero_exact32(x1 ^ k);
                let mask1 = if z1 != 0 {
                    m1 & ((z1 & z1.wrapping_neg()) - 1)
                } else {
                    m1
                };
                if mask1 != 0 {
                    return Some(n - 4 + ((31 - mask1.leading_zeros() as usize) >> 3));
                }
                return (m0 != 0).then(|| (31 - m0.leading_zeros() as usize) >> 3);
            }
            let mut found = None;
            for i in 0..n {
                let b = *p.add(i);
                if b == 0 {
                    break;
                }
                if b == c {
                    found = Some(i);
                }
            }
            return found;
        }
        strrchr_2vec::<V128>(p, n, c)
    }
}

/// Fast single-pass `strrchr` for `n <= 4 * V::BYTES` (`c != 0`): avoids a
/// second pass and keeps `n <= 32` off YMM registers.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn strrchr_short<V: Vector>(p: *const u8, n: usize, c: u8) -> Option<usize> {
    // SAFETY: every read lies inside [0, n).
    unsafe {
        if n <= 32 {
            return strrchr_le32(p, n, c);
        }
        let w = V::BYTES;
        if n <= 2 * w {
            return strrchr_2vec::<V>(p, n, c);
        }
        // 65..=128 bytes on AVX2 (33..=64 on SSE2).
        let zero = V::splat8(0);
        let vc = V::splat8(c);
        let v0 = V::load(p);
        let z0 = v0.eq8(zero).mask();
        if !z0.is_zero() {
            return resolve_before_nul(v0.eq8(vc).mask(), z0, 0);
        }
        let v1 = V::load(p.add(w));
        let z1 = v1.eq8(zero).mask();
        if !z1.is_zero() {
            if let Some(pos) = resolve_before_nul(v1.eq8(vc).mask(), z1, w) {
                return Some(pos);
            }
            let m0 = v0.eq8(vc).mask();
            return (!m0.is_zero()).then(|| m0.last_elem(1));
        }
        if n <= 3 * w {
            let v2 = V::load(p.add(n - w));
            let z2 = v2.eq8(zero).mask();
            if let Some(pos) = resolve_before_nul(v2.eq8(vc).mask(), z2, n - w) {
                return Some(pos);
            }
            let m1 = v1.eq8(vc).mask();
            if !m1.is_zero() {
                return Some(w + m1.last_elem(1));
            }
            let m0 = v0.eq8(vc).mask();
            return (!m0.is_zero()).then(|| m0.last_elem(1));
        }
        let v2 = V::load(p.add(2 * w));
        let z2 = v2.eq8(zero).mask();
        if !z2.is_zero() {
            if let Some(pos) = resolve_before_nul(v2.eq8(vc).mask(), z2, 2 * w) {
                return Some(pos);
            }
            let m1 = v1.eq8(vc).mask();
            if !m1.is_zero() {
                return Some(w + m1.last_elem(1));
            }
            let m0 = v0.eq8(vc).mask();
            return (!m0.is_zero()).then(|| m0.last_elem(1));
        }
        let v3 = V::load(p.add(n - w));
        let z3 = v3.eq8(zero).mask();
        if let Some(pos) = resolve_before_nul(v3.eq8(vc).mask(), z3, n - w) {
            return Some(pos);
        }
        let m2 = v2.eq8(vc).mask();
        if !m2.is_zero() {
            return Some(2 * w + m2.last_elem(1));
        }
        let m1 = v1.eq8(vc).mask();
        if !m1.is_zero() {
            return Some(w + m1.last_elem(1));
        }
        let m0 = v0.eq8(vc).mask();
        (!m0.is_zero()).then(|| m0.last_elem(1))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn strrchr_long_avx2(s: &[u8], c: u8) -> Option<usize> {
    let len = strlen_g::<__m256i>(s);
    memrchr_g::<__m256i>(&s[..len], c)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn strrchr_short_neon(p: *const u8, n: usize, c: u8) -> Option<usize> {
    // Single-pass 32-byte-per-step NEON scan for `32 < n <= 128`: halves
    // NEON->GPR `fmov` transfers compared to 16-byte stepping.
    unsafe {
        let zero = uint8x16_t::splat8(0);
        let vc = uint8x16_t::splat8(c);
        let mut last_off = 0usize;
        let mut last_c0 = zero;
        let mut last_c1 = zero;
        let mut last_pm = 0u64;
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = uint8x16_t::load(p.add(i));
            let v1 = uint8x16_t::load(p.add(i + 16));
            if v0.min_u8(v1).has_zero_u8() {
                let z0 = v0.eq8(zero).mask();
                if !z0.is_zero() {
                    if let Some(pos) = resolve_before_nul(v0.eq8(vc).mask(), z0, i) {
                        return Some(pos);
                    }
                    return resolve_last_pair(last_off, last_c0, last_c1, last_pm);
                }
                let z1 = v1.eq8(zero).mask();
                if let Some(pos) = resolve_before_nul(v1.eq8(vc).mask(), z1, i + 16) {
                    return Some(pos);
                }
                let m0 = v0.eq8(vc).mask();
                if !m0.is_zero() {
                    return Some(i + m0.last_elem(1));
                }
                return resolve_last_pair(last_off, last_c0, last_c1, last_pm);
            }
            let c0 = v0.eq8(vc);
            let c1 = v1.eq8(vc);
            let pm = c0.pair_mask(c1);
            if pm != 0 {
                last_off = i;
                last_c0 = c0;
                last_c1 = c1;
                last_pm = pm;
            }
            i += 32;
        }
        if i + 16 <= n {
            let v = uint8x16_t::load(p.add(i));
            let z = v.eq8(zero).mask();
            if !z.is_zero() {
                if let Some(pos) = resolve_before_nul(v.eq8(vc).mask(), z, i) {
                    return Some(pos);
                }
                return resolve_last_pair(last_off, last_c0, last_c1, last_pm);
            }
            let c0 = v.eq8(vc);
            if c0.any_nonzero() {
                last_off = i;
                last_c0 = c0;
                last_pm = 1;
            }
            i += 16;
        }
        if i < n {
            // `[0, i)` has no NUL bytes, so `[off, i)` has no NUL bits in `z`,
            // and any `c` in `[off, i)` is strictly after `[0, off)` and before
            // any NUL in `[i, n)`.
            let off = n - 16;
            let v = uint8x16_t::load(p.add(off));
            if let Some(pos) = resolve_before_nul(v.eq8(vc).mask(), v.eq8(zero).mask(), off) {
                return Some(pos);
            }
        }
        resolve_last_pair(last_off, last_c0, last_c1, last_pm)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn resolve_last_pair(off: usize, c0: uint8x16_t, c1: uint8x16_t, pm: u64) -> Option<usize> {
    if pm == 0 {
        return None;
    }
    unsafe {
        if (pm >> 32) != 0 {
            Some(off + 16 + c1.mask().last_elem(1))
        } else {
            Some(off + c0.mask().last_elem(1))
        }
    }
}

/// Nibble mask of `x`: the low two bits of a byte's nibble say it equals
/// `c`, the high two bits that it is NUL (one `fmov` carries both facts).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn chr_nul_mask(x: uint8x16_t, vc: uint8x16_t) -> u64 {
    // SAFETY: NEON is part of the AArch64 baseline.
    unsafe { vbslq_u8(vdupq_n_u8(0x33), vceqq_u8(x, vc), vceqzq_u8(x)).mask() }
}

#[cfg(target_arch = "aarch64")]
const NUL_BITS: u64 = 0xcccc_cccc_cccc_cccc;

/// Match bits of a [`chr_nul_mask`] that lie before its first NUL.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn hits_before_nul(m: u64) -> u64 {
    // A NUL byte is not a match (`c != 0`), so clearing from the lowest NUL
    // bit up loses nothing below it; without a NUL the borrow keeps all.
    m & !NUL_BITS & (m & NUL_BITS).wrapping_sub(1)
}

/// Byte lane of the highest set bit of a nonzero nibble mask.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn last_lane(m: u64) -> usize {
    (63 - m.leading_zeros() as usize) >> 2
}

/// `strrchr` for `n <= 128` on AArch64 (`c != 0`).
///
/// A string passed as a slice usually ends at its NUL, so from 33 bytes on
/// one test rules out a NUL before the last block and the rest is a
/// reverse search. Returns `None` when an early NUL needs the general scan.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn strrchr_le128_neon(p: *const u8, n: usize, c: u8) -> Option<Option<usize>> {
    use crate::arch::out_of_line;
    use crate::scan::{pair4, pair8};
    // SAFETY: every read lies inside `[0, n)`.
    unsafe {
        let vc = vdupq_n_u8(c);
        if n < 4 {
            out_of_line();
            let (mut i, mut found) = (0, None);
            while i < n {
                let b = *p.add(i);
                if b == 0 {
                    break;
                }
                if b == c {
                    found = Some(i);
                }
                i += 1;
            }
            return Some(found);
        }
        if n < 8 {
            out_of_line();
            // Lanes 0..4 are `[0, 4)`, lanes 4..8 are `[n - 4, n)`: lane
            // order agrees with position order for both the first NUL and
            // the last match before it.
            let m = hits_before_nul(chr_nul_mask(pair4(p, n), vc) & 0xffff_ffff);
            let i = last_lane(m | 1);
            return Some((m != 0).then_some(if i >= 4 { i + n - 8 } else { i }));
        }
        if n <= 16 {
            out_of_line();
            let m = hits_before_nul(chr_nul_mask(pair8(p, n), vc));
            let i = last_lane(m | 1);
            return Some((m != 0).then_some(if i >= 8 { i + n - 16 } else { i }));
        }
        // From here on the classes are those of the body `[0, len)`: once
        // it is known to hold no NUL, the last byte is a match exactly if
        // it equals `c`, and otherwise the answer is the last match in the
        // body.
        let len = n - 1;
        let eq = |v: uint8x16_t| vceqq_u8(v, vc);
        if len <= 32 {
            let v0 = vld1q_u8(p);
            let v1 = vld1q_u8(p.add(len - 16));
            if vminq_u8(v0, v1).has_zero_u8() {
                out_of_line();
                return None;
            }
            if *p.add(len) == c {
                out_of_line();
                return Some(Some(len));
            }
            let (m0, m1) = (eq(v0).mask(), eq(v1).mask());
            let (m, base) = if m1 != 0 { (m1, len - 16) } else { (m0, 0) };
            return Some((m != 0).then_some(base + last_lane(m | 1)));
        }
        let zero = vdupq_n_u8(0);
        if len <= 64 {
            out_of_line();
            let v0 = vld1q_u8(p);
            let v1 = vld1q_u8(p.add(16));
            let v2 = vld1q_u8(p.add(len - 32));
            let v3 = vld1q_u8(p.add(len - 16));
            if vminq_u8(vminq_u8(v0, v1), vminq_u8(v2, v3)).has_zero_u8() {
                out_of_line();
                return None;
            }
            if *p.add(len) == c {
                out_of_line();
                return Some(Some(len));
            }
            let t = eq(v3).mask();
            if t != 0 {
                return Some(Some(len - 16 + last_lane(t)));
            }
            let h = movemask64(eq(v0), eq(v1), eq(v2), zero);
            let i = 63 - (h | 1).leading_zeros() as usize;
            return Some((h != 0).then_some(if i >= 32 { i + len - 64 } else { i }));
        }
        let q = p.add(n - 64);
        let (v0, v1) = (vld1q_u8(p), vld1q_u8(p.add(16)));
        let (v2, v3) = (vld1q_u8(p.add(32)), vld1q_u8(p.add(48)));
        let (w0, w1) = (vld1q_u8(q), vld1q_u8(q.add(16)));
        let (w2, w3) = (vld1q_u8(q.add(32)), vld1q_u8(q.add(48)));
        let front = vminq_u8(vminq_u8(v0, v1), vminq_u8(v2, v3));
        let back = vminq_u8(vminq_u8(w0, w1), w2);
        if vminq_u8(front, back).has_zero_u8() {
            out_of_line();
            return None;
        }
        let t = hits_before_nul(chr_nul_mask(w3, vc));
        if t != 0 {
            return Some(Some(n - 16 + last_lane(t)));
        }
        let h = movemask64(eq(w0), eq(w1), eq(w2), zero);
        if h != 0 {
            return Some(Some(n - 64 + 63 - h.leading_zeros() as usize));
        }
        let h = movemask64(eq(v0), eq(v1), eq(v2), eq(v3));
        Some((h != 0).then(|| 63 - h.leading_zeros() as usize))
    }
}

/// Everything [`strrchr_le128_neon`] leaves: long strings and short ones
/// with an early NUL. One out-of-line function, so that the hot code makes
/// a single tail call and needs no stack frame.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn strrchr_slow_neon(s: &[u8], c: u8) -> Option<usize> {
    if s.len() <= 128 {
        // SAFETY: the slice is readable for its length (33..=128 here).
        return unsafe { strrchr_short_neon(s.as_ptr(), s.len(), c) };
    }
    let len = strlen_g::<uint8x16_t>(s);
    memrchr_g::<uint8x16_t>(&s[..len], c)
}

#[inline(always)]
fn strrchr_g<V: Vector>(s: &[u8], c: u8) -> Option<usize> {
    if c == 0 {
        return find_nul_g::<V>(s);
    }
    let n = s.len();
    #[cfg(target_arch = "aarch64")]
    {
        if n <= 128 {
            // SAFETY: slice is readable for `n` bytes.
            if let Some(r) = unsafe { strrchr_le128_neon(s.as_ptr(), n, c) } {
                return r;
            }
        }
        strrchr_slow_neon(s, c)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n <= 4 * V::BYTES {
            // SAFETY: slice is readable for `n` bytes.
            return unsafe { strrchr_short::<V>(s.as_ptr(), n, c) };
        }
        if V::BYTES == 32 {
            // SAFETY: only reached from the AVX2 instantiation.
            return unsafe { strrchr_long_avx2(s, c) };
        }
        let len = strlen_g::<V>(s);
        memrchr_g::<V>(&s[..len], c)
    }
}

#[inline(always)]
fn strstr_entry<V: Vector, const FOLD: bool>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    // Fast path for empty and 1-byte needles without calling `strlen_g`.
    let nl = needle.len();
    if nl == 0 {
        return Some(0);
    }
    // SAFETY: nl >= 1.
    let n0 = unsafe { *needle.as_ptr() };
    if n0 == 0 {
        return Some(0);
    }
    if nl == 1 || unsafe { *needle.as_ptr().add(1) } == 0 {
        if FOLD {
            let (lo, up) = (n0.to_ascii_lowercase(), n0.to_ascii_uppercase());
            if lo != up {
                // SAFETY: `haystack` is readable for its length; `i < haystack.len()`.
                let hit = unsafe {
                    first::<V, _>(
                        InSet2OrNul {
                            p: haystack.as_ptr(),
                            c0: lo,
                            c1: up,
                        },
                        haystack.len(),
                    )
                };
                return hit.filter(|&i| unsafe { *haystack.as_ptr().add(i) } != 0);
            }
        }
        return strchr_g::<V>(haystack, n0);
    }
    let needle = &needle[..strlen_g::<V>(needle)];
    find::strstr::<V, FOLD>(haystack, needle)
}

#[inline(always)]
fn strstr_g<V: Vector>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    strstr_entry::<V, false>(haystack, needle)
}

#[inline(always)]
fn strcasestr_g<V: Vector>(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    strstr_entry::<V, true>(haystack, needle)
}

/// Inline classification of a C-string byte set up to 4 bytes without `strlen`.
enum SmallSet {
    Empty,
    One(u8),
    Two(u8, u8),
    Four([u8; 4]),
    Large,
}

#[inline(always)]
fn parse_set(set: &[u8]) -> SmallSet {
    let n = set.len();
    let p = set.as_ptr();
    // SAFETY: each read is guarded by `n`.
    unsafe {
        if n == 0 || *p == 0 {
            return SmallSet::Empty;
        }
        let a = *p;
        if n == 1 || *p.add(1) == 0 {
            return SmallSet::One(a);
        }
        let b = *p.add(1);
        if n == 2 || *p.add(2) == 0 {
            return SmallSet::Two(a, b);
        }
        let c = *p.add(2);
        if n == 3 || *p.add(3) == 0 {
            return SmallSet::Four([a, b, c, a]);
        }
        let d = *p.add(3);
        if n == 4 || *p.add(4) == 0 {
            return SmallSet::Four([a, b, c, d]);
        }
        SmallSet::Large
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn span_large_avx2(s: &[u8], set: &[u8], member: bool) -> Option<usize> {
    let set = &set[..strlen_g::<__m256i>(set)];
    let lut = Lut::new(set, member);
    unsafe { span_avx2(s.as_ptr(), s.len(), &lut, member) }
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn span_large_sse2(s: &[u8], set: &[u8], member: bool) -> Option<usize> {
    let set = &set[..strlen_g::<__m128i>(set)];
    let lut = Lut::new(set, member);
    // SAFETY: reads stay in [0, s.len()).
    unsafe { span_scalar(s.as_ptr(), s.len(), &lut, member) }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn span_large_neon(s: &[u8], set: &[u8], member: bool) -> Option<usize> {
    let set = &set[..strlen_g::<uint8x16_t>(set)];
    let lut = Lut::new(set, member);
    // SAFETY: reads stay in [0, s.len()).
    unsafe { span_neon(s.as_ptr(), s.len(), &lut, member) }
}

#[inline(always)]
fn span_large<V: Vector>(s: &[u8], set: &[u8], member: bool) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if V::BYTES == 32 {
            // SAFETY: only reached from the AVX2 instantiation.
            unsafe { span_large_avx2(s, set, member) }
        } else {
            span_large_sse2(s, set, member)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        span_large_neon(s, set, member)
    }
}

#[inline(always)]
pub(crate) fn strspn_g<V: Vector>(s: &[u8], accept: &[u8]) -> usize {
    let p = s.as_ptr();
    let n = s.len();
    // SAFETY: the slice is readable for its length.
    let hit = match parse_set(accept) {
        SmallSet::Empty => return 0,
        SmallSet::One(c) => unsafe { first::<V, _>(NotInSet2 { p, c0: c, c1: c }, n) },
        SmallSet::Two(c0, c1) => unsafe { first::<V, _>(NotInSet2 { p, c0, c1 }, n) },
        SmallSet::Four(set) => unsafe { first::<V, _>(NotInSet { p, set }, n) },
        SmallSet::Large => span_large::<V>(s, accept, false),
    };
    hit.unwrap_or(n)
}

#[inline(always)]
pub(crate) fn strcspn_g<V: Vector>(s: &[u8], reject: &[u8]) -> usize {
    first_of::<V>(s, reject).unwrap_or(s.len())
}

#[inline(always)]
fn strpbrk_g<V: Vector>(s: &[u8], accept: &[u8]) -> Option<usize> {
    if accept.is_empty() || accept[0] == 0 {
        return None;
    }
    first_of::<V>(s, accept).filter(|&i| unsafe { *s.as_ptr().add(i) } != 0)
}

/// First byte of `s` that is in `set` (cut at its NUL) or is NUL.
#[inline(always)]
fn first_of<V: Vector>(s: &[u8], set: &[u8]) -> Option<usize> {
    let p = s.as_ptr();
    let n = s.len();
    // SAFETY: the slice is readable for its length.
    match parse_set(set) {
        SmallSet::Empty => find_nul_g::<V>(s),
        SmallSet::One(c) => unsafe { first::<V, _>(EqOrNul { p, c }, n) },
        SmallSet::Two(c0, c1) => unsafe { first::<V, _>(InSet2OrNul { p, c0, c1 }, n) },
        SmallSet::Four(set) => unsafe { first::<V, _>(InSetOrNul { p, set }, n) },
        SmallSet::Large => span_large::<V>(s, set, true),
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

#[inline]
unsafe fn span_scalar(p: *const u8, n: usize, lut: &Lut, member: bool) -> Option<usize> {
    // SAFETY: forwarded; reads stay in [0, n).
    (0..n).find(|&i| lut.has(unsafe { *p.add(i) }) == member)
}

/// Nibble-table classifier state (AVX2).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Classes {
    ta: __m128i,
    tb: __m128i,
    bits: __m128i,
    flip: i32,
}

/// Match mask (one bit per byte) for the 32 bytes at `q`.
#[cfg(target_arch = "x86_64")]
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
#[cfg(target_arch = "x86_64")]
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

#[cfg(target_arch = "x86_64")]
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

/// Nibble-table classifier state (AArch64 NEON): a single 32-byte `vqtbl2q_u8`
/// table plus a 16-byte bitmask table.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct NeonClasses {
    tbl: uint8x16x2_t,
    bits: uint8x16_t,
}

/// Returns a `0x00`/`0xFF` byte vector where `0xFF` means "stopping byte".
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn stop_vec16_neon(c: NeonClasses, q: *const u8) -> uint8x16_t {
    // SAFETY: caller guarantees 16 readable bytes at `q`.
    unsafe {
        let v = vld1q_u8(q);
        // `idx = (v & 0x0f) | ((v >> 7) << 4)` in 0..32 via `ushr` + `sli`.
        let idx = vsliq_n_u8(v, vshrq_n_u8(v, 7), 4);
        let t = vqtbl2q_u8(c.tbl, idx);
        let bit = vqtbl1q_u8(c.bits, vshrq_n_u8(v, 4));
        vtstq_u8(t, bit)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn span_neon(p: *const u8, n: usize, lut: &Lut, member: bool) -> Option<usize> {
    static BIT_TABLE: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    // SAFETY: every classified range lies in [0, n); the tables are 16 bytes.
    unsafe {
        if n < 16 {
            return span_scalar(p, n, lut, member);
        }
        let mut ta = vld1q_u8(lut.a.as_ptr());
        let mut tb = vld1q_u8(lut.b.as_ptr());
        // `idx` is always in 0..32 and every `BIT_TABLE` entry has one bit set,
        // so inverting `ta`/`tb` once makes `vtstq_u8` return `0xFF` on stopping
        // bytes for both `strcspn`/`strpbrk` (`member`) and `strspn` (`!member`).
        if !member {
            ta = vmvnq_u8(ta);
            tb = vmvnq_u8(tb);
        }
        let c = NeonClasses {
            tbl: uint8x16x2_t(ta, tb),
            bits: vld1q_u8(BIT_TABLE.as_ptr()),
        };
        let m = stop_vec16_neon(c, p).mask();
        if !m.is_zero() {
            return Some(m.first_byte());
        }
        if n <= 32 {
            let m = stop_vec16_neon(c, p.add(n - 16)).mask();
            return (!m.is_zero()).then(|| n - 16 + m.first_byte());
        }
        let m = stop_vec16_neon(c, p.add(16)).mask();
        if !m.is_zero() {
            return Some(16 + m.first_byte());
        }
        // Align `p + i` up to 32 bytes so paired `ldp q, q` loads in the 64B
        // loop never straddle a 32B/64B boundary.
        let mut i = 32 - (p.addr() & 31);
        while i + 64 <= n {
            let v0 = stop_vec16_neon(c, p.add(i));
            let v1 = stop_vec16_neon(c, p.add(i + 16));
            let v2 = stop_vec16_neon(c, p.add(i + 32));
            let v3 = stop_vec16_neon(c, p.add(i + 48));
            if v0.or(v1).or(v2.or(v3)).any_nonzero() {
                let m0 = v0.mask();
                if !m0.is_zero() {
                    return Some(i + m0.first_byte());
                }
                let m1 = v1.mask();
                if !m1.is_zero() {
                    return Some(i + 16 + m1.first_byte());
                }
                let m2 = v2.mask();
                if !m2.is_zero() {
                    return Some(i + 32 + m2.first_byte());
                }
                return Some(i + 48 + v3.mask().first_byte());
            }
            i += 64;
        }
        while i + 16 <= n {
            let m = stop_vec16_neon(c, p.add(i)).mask();
            if !m.is_zero() {
                return Some(i + m.first_byte());
            }
            i += 16;
        }
        if i < n {
            let m = stop_vec16_neon(c, p.add(n - 16)).mask();
            if !m.is_zero() {
                return Some(n - 16 + m.first_byte());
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

    /// `strchr`/`strrchr` against a byte loop for every length up to 300,
    /// with the NUL at the end (the size classes of the body), anywhere
    /// else, or absent, and with matches up to the last byte.
    #[test]
    fn chr_and_rchr_every_size_class_and_nul_position() {
        fn model(s: &[u8], c: u8) -> (Option<usize>, Option<usize>) {
            let end = s.iter().position(|&b| b == 0);
            let body = &s[..end.unwrap_or(s.len())];
            if c == 0 {
                return (end, end);
            }
            (
                body.iter().position(|&b| b == c),
                body.iter().rposition(|&b| b == c),
            )
        }
        let mut x = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as usize
        };
        for n in 0..=300usize {
            for round in 0..48 {
                let mut s: std::vec::Vec<u8> = (0..n).map(|_| b'a' + (next() % 5) as u8).collect();
                // A sparse or dense sprinkling of the searched byte.
                let hits = [0, 1, 2, n / 8 + 1][round % 4];
                for _ in 0..hits.min(n) {
                    s[next() % n] = b'#';
                }
                if n > 0 {
                    match round % 6 {
                        // The NUL as last byte, with or without a match
                        // right before it.
                        0..=2 => s[n - 1] = 0,
                        // A match in the last byte and no NUL at all.
                        3 => s[n - 1] = b'#',
                        // A NUL anywhere (and maybe a second one).
                        4 => {
                            s[next() % n] = 0;
                            s[next() % n] = 0;
                        }
                        _ => {}
                    }
                }
                for c in [b'#', b'a', b'z', 0] {
                    let want = model(&s, c);
                    assert_eq!(strchr(&s, c), want.0, "strchr n={n} c={c} {s:?}");
                    assert_eq!(strrchr(&s, c), want.1, "strrchr n={n} c={c} {s:?}");
                }
            }
        }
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
