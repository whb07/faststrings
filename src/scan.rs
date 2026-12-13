//! Width-generic scanning engine.
//!
//! A [`Scan`] says which elements match, given same-offset blocks of one or
//! two inputs. [`first`] and [`last`] drive it over a byte range:
//!
//! - below 16 bytes: pure GPR/SWAR for common predicates (zero XMM/YMM),
//!   SSE2 pair loads for the general fallback;
//! - 16..32 bytes (AVX2): two 128-bit XMM checks (no `vinserti128`, no YMM);
//! - 32 bytes and above: branch-light unrolled paths up to `9 * V::BYTES`
//!   (288 bytes on AVX2), and an immediate first-vector check followed by a
//!   `V::BYTES`-aligned 8-vector (256-byte) unrolled hot loop above that.
//!
//! Every C function that searches or compares (memchr, strlen, strchr,
//! memcmp, strcmp, strcasecmp, strspn, wcslen, wcscmp, ...) is one small
//! `Scan` plugged into these drivers. Offsets and lengths are in bytes; wide
//! scans use `UNIT > 1` and only see offsets that are multiples of `UNIT`.

use core::arch::x86_64::*;

use crate::types::wchar_t;
use crate::vector::Vector;

// ---------------------------------------------------------------------------
// SWAR helpers (little-endian x86_64)
// ---------------------------------------------------------------------------

const LO64: u64 = 0x0101_0101_0101_0101;
const HI64: u64 = 0x8080_8080_8080_8080;
const LO32: u32 = 0x0101_0101;
const HI32: u32 = 0x8080_8080;

#[inline(always)]
pub(crate) fn has_zero64(x: u64) -> u64 {
    x.wrapping_sub(LO64) & !x & HI64
}

#[inline(always)]
pub(crate) fn has_zero32(x: u32) -> u32 {
    x.wrapping_sub(LO32) & !x & HI32
}

/// Exact zero-byte mask (bit 7 of each byte set iff that byte is 0, with no
/// cross-byte borrows so `leading_zeros` is exact too).
#[inline(always)]
pub(crate) fn has_zero_exact64(x: u64) -> u64 {
    let m = 0x7f7f_7f7f_7f7f_7f7f_u64;
    !(((x & m).wrapping_add(m)) | x | m)
}

#[inline(always)]
pub(crate) fn has_zero_exact32(x: u32) -> u32 {
    let m = 0x7f7f_7f7f_u32;
    !(((x & m).wrapping_add(m)) | x | m)
}

#[inline(always)]
pub(crate) fn splat64(c: u8) -> u64 {
    (c as u64).wrapping_mul(LO64)
}

#[inline(always)]
pub(crate) fn splat32(c: u8) -> u32 {
    (c as u32).wrapping_mul(LO32)
}

/// A match predicate over elements of `UNIT` bytes.
pub(crate) trait Scan: Copy {
    /// Element size in bytes.
    const UNIT: usize;
    /// Whether [`Scan::test`] reads the second input.
    const TWO: bool;
    /// Primary input.
    fn a(self) -> *const u8;
    /// Secondary input (read only when `TWO`).
    fn b(self) -> *const u8;
    /// All bytes of each matching element set, given same-offset blocks of
    /// the inputs (`y == x` for one-input scans).
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V;

    /// Matches in the vector at byte `i`.
    #[inline(always)]
    unsafe fn block<V: Vector>(self, i: usize) -> V {
        // SAFETY: the caller guarantees `V::BYTES` readable bytes at `i`.
        unsafe {
            let x = V::load(self.a().add(i));
            let y = if Self::TWO {
                V::load(self.b().add(i))
            } else {
                x
            };
            self.test(x, y)
        }
    }

    /// Match bitmask (one bit per byte, low `V::BYTES` bits) at byte `i`.
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        // SAFETY: forwarded from the caller.
        unsafe { self.block::<V>(i).mask() }
    }

    /// Combined match bitmask for the two consecutive vectors at `i` and `i + V::BYTES`.
    #[inline(always)]
    unsafe fn block_mask2<V: Vector>(self, i: usize) -> u64 {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe { self.block_mask::<V>(i) as u64 | (self.block_mask::<V>(i + w) as u64) << w }
    }

    /// First match in `[0, n)` for `n < 16`.
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = small_mask_lt16(self, n);
            (m != 0).then(|| m.trailing_zeros() as usize)
        }
    }

    /// Last match in `[0, n)` for `n < 16`.
    #[inline(always)]
    unsafe fn small_last(self, n: usize) -> Option<usize> {
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = small_mask_lt16(self, n);
            (m != 0).then(|| high(m, Self::UNIT))
        }
    }

    /// Bitwise OR of the four match vectors starting at byte `i`.
    #[inline(always)]
    unsafe fn or4<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let (a, b) = (self.block::<V>(i), self.block::<V>(i + w));
            let (c, d) = (self.block::<V>(i + 2 * w), self.block::<V>(i + 3 * w));
            a.or(b).or(c.or(d))
        }
    }

    /// Whether any of the four vectors from byte `i` matches.
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { self.or4::<V>(i).mask() != 0 }
    }

    /// Whether any of the eight vectors from byte `i` matches.
    /// Defaults to two 4-vector checks to avoid spilling vector registers on
    /// multi-constant predicates; lightweight predicates override this to fold
    /// all 8 vectors into a single `movemask`.
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe { self.any4::<V>(i) || self.any4::<V>(i + 4 * w) }
    }
}

// ---------------------------------------------------------------------------
// Sub-vector loads (SSE2 is baseline, so these work in every instance)
// ---------------------------------------------------------------------------

/// Bytes `[0, 8)` and `[n - 8, n)` of `p` in one vector (`8 <= n < 16`).
#[inline(always)]
unsafe fn pair8(p: *const u8, n: usize) -> __m128i {
    unsafe {
        _mm_unpacklo_epi64(
            _mm_loadl_epi64(p.cast()),
            _mm_loadl_epi64(p.add(n - 8).cast()),
        )
    }
}

/// Bytes `[0, 4)` and `[n - 4, n)` of `p` in lanes 0..8 (`4 <= n < 8`).
#[inline(always)]
unsafe fn pair4(p: *const u8, n: usize) -> __m128i {
    unsafe {
        let lo = core::ptr::read_unaligned(p.cast::<i32>());
        let hi = core::ptr::read_unaligned(p.add(n - 4).cast::<i32>());
        _mm_unpacklo_epi32(_mm_cvtsi32_si128(lo), _mm_cvtsi32_si128(hi))
    }
}

/// Bytes `[0, 2)` and `[n - 2, n)` of `p` in lanes 0..4 (`2 <= n < 4`).
#[inline(always)]
unsafe fn pair2(p: *const u8, n: usize) -> __m128i {
    unsafe {
        let lo = core::ptr::read_unaligned(p.cast::<u16>()) as i32;
        let hi = core::ptr::read_unaligned(p.add(n - 2).cast::<u16>()) as i32;
        _mm_cvtsi32_si128(lo | hi << 16)
    }
}

/// The byte at `p` in lane 0 (zeros elsewhere).
#[inline(always)]
unsafe fn one(p: *const u8) -> __m128i {
    unsafe { _mm_cvtsi32_si128(*p as i32) }
}

/// Maps a pair-load mask (`half` lanes from the front, then `half` from the
/// back of an `n`-byte range) to byte positions.
#[inline(always)]
fn positions(m: u32, n: usize, half: usize) -> u32 {
    (m & ((1 << half) - 1)) | ((m >> half) << (n - half))
}

/// Byte-position match mask of a scan over `n < 16` bytes (general fallback).
#[inline(always)]
unsafe fn small_mask_lt16<S: Scan>(s: S, n: usize) -> u32 {
    debug_assert!(n < 16);
    // SAFETY: every load lies inside [0, n) of each input.
    unsafe {
        let (a, b) = (s.a(), s.b());
        if n >= 8 {
            let x = pair8(a, n);
            let y = if S::TWO { pair8(b, n) } else { x };
            return positions(s.test(x, y).mask(), n, 8);
        }
        if n >= 4 {
            let x = pair4(a, n);
            let y = if S::TWO { pair4(b, n) } else { x };
            return positions(s.test(x, y).mask() & 0xff, n, 4);
        }
        if n >= 2 {
            let x = pair2(a, n);
            let y = if S::TWO { pair2(b, n) } else { x };
            return positions(s.test(x, y).mask() & 0xf, n, 2);
        }
        if n == 1 {
            let x = one(a);
            let y = if S::TWO { one(b) } else { x };
            return s.test(x, y).mask() & 1;
        }
        0
    }
}

/// Start of the highest matching element in a byte mask.
#[inline(always)]
pub(crate) fn high(mask: u32, unit: usize) -> usize {
    31 - mask.leading_zeros() as usize - (unit - 1)
}

#[inline(always)]
fn high64(mask: u64, unit: usize) -> usize {
    63 - mask.leading_zeros() as usize - (unit - 1)
}

// ---------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------

/// Long reverse scans (`last`) switch to `2 * V::BYTES`-aligned loads.
const ALIGN_MIN: usize = 512;

/// Finds the first match inside the 4-vector group `[base, base + 4 * w)`.
#[inline(always)]
unsafe fn resolve4<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    let w = V::BYTES;
    // SAFETY: forwarded from the caller.
    unsafe {
        let m = s.block_mask2::<V>(base);
        if m != 0 {
            return Some(base + m.trailing_zeros() as usize);
        }
        let m = s.block_mask2::<V>(base + 2 * w);
        if m != 0 {
            return Some(base + 2 * w + m.trailing_zeros() as usize);
        }
        None
    }
}

/// Finds the first match inside the 8-vector group `[base, base + 8 * w)`.
#[inline(always)]
unsafe fn resolve8<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    let w = V::BYTES;
    let base = crate::arch::opaque_usize(base);
    // SAFETY: forwarded from the caller.
    unsafe {
        if s.any4::<V>(base) {
            return resolve4::<V, S>(s, base);
        }
        resolve4::<V, S>(s, base + 4 * w)
    }
}

/// Finds the last match inside the 4-vector group `[base, base + 4 * w)`.
#[inline(always)]
unsafe fn resolve4_last<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    let w = V::BYTES;
    let u = S::UNIT;
    // SAFETY: forwarded from the caller.
    unsafe {
        let m = s.block_mask2::<V>(base + 2 * w);
        if m != 0 {
            return Some(base + 2 * w + high64(m, u));
        }
        let m = s.block_mask2::<V>(base);
        if m != 0 {
            return Some(base + high64(m, u));
        }
        None
    }
}

/// Byte offset of the first matching element in `[0, n)`.
///
/// # Safety
///
/// Both inputs (one for one-input scans) must be readable for `n` bytes;
/// `n` must be a multiple of `S::UNIT`.
#[inline(always)]
pub(crate) unsafe fn first<V: Vector, S: Scan>(s: S, n: usize) -> Option<usize> {
    let w = V::BYTES;
    // SAFETY: every block lies inside [0, n).
    unsafe {
        if n < w {
            if V::BYTES == 32 && n >= 16 {
                let m = s.block_mask::<__m128i>(0);
                if m != 0 {
                    return Some(m.trailing_zeros() as usize);
                }
                let m = s.block_mask::<__m128i>(n - 16);
                return (m != 0).then(|| n - 16 + m.trailing_zeros() as usize);
            }
            return s.small_first(n);
        }
        if n <= 2 * w {
            let m = s.block_mask::<V>(0);
            if m == 0 {
                let m = s.block_mask::<V>(n - w);
                return (m != 0).then(|| n - w + m.trailing_zeros() as usize);
            }
            return Some(m.trailing_zeros() as usize);
        }
        if n <= 9 * w {
            if n < 4 * w {
                let m = s.block_mask::<V>(0);
                if m != 0 {
                    return Some(m.trailing_zeros() as usize);
                }
                let m = s.block_mask::<V>(w);
                if m != 0 {
                    return Some(w + m.trailing_zeros() as usize);
                }
                if n <= 3 * w {
                    let m = s.block_mask::<V>(n - w);
                    return (m != 0).then(|| n - w + m.trailing_zeros() as usize);
                }
                let m = s.block_mask2::<V>(n - 2 * w);
                return (m != 0).then(|| n - 2 * w + m.trailing_zeros() as usize);
            }
            if n < 8 * w {
                if s.any4::<V>(0) {
                    return resolve4::<V, S>(s, crate::arch::opaque_usize(0));
                }
                if n <= 5 * w {
                    if n > 4 * w {
                        let m = s.block_mask::<V>(n - w);
                        return (m != 0).then(|| n - w + m.trailing_zeros() as usize);
                    }
                    return None;
                }
                // 5*w < n < 8*w: second 4-vector check covering `[n - 4*w, n)`.
                let base = n - 4 * w;
                if s.any4::<V>(base) {
                    return resolve4::<V, S>(s, crate::arch::opaque_usize(base));
                }
                return None;
            }
            // 8*w <= n <= 9*w.
            if s.any8::<V>(0) {
                return resolve8::<V, S>(s, 0);
            }
            if n > 8 * w {
                let m = s.block_mask::<V>(n - w);
                return (m != 0).then(|| n - w + m.trailing_zeros() as usize);
            }
            return None;
        }
        // Long inputs (`n > 9 * w`): check `[0..w)` immediately for early
        // exits, then advance to the next `w`-byte boundary (32 B on AVX2,
        // never splitting a 64 B cache line) and stream 8-vector chunks.
        let m = s.block_mask::<V>(0);
        if m != 0 {
            return Some(m.trailing_zeros() as usize);
        }
        let mut i = (w - (s.a() as usize & (w - 1))) & !(S::UNIT - 1);
        let last8 = n - 8 * w;
        while i <= last8 {
            if s.any8::<V>(i) {
                return resolve8::<V, S>(s, i);
            }
            i += 8 * w;
        }
        if i + 4 * w <= n {
            if s.any4::<V>(i) {
                return resolve4::<V, S>(s, crate::arch::opaque_usize(i));
            }
            i += 4 * w;
        }
        let rem = n - i;
        if rem > 0 {
            if rem <= w {
                let m = s.block_mask::<V>(n - w);
                if m != 0 {
                    return Some(n - w + m.trailing_zeros() as usize);
                }
            } else if rem <= 2 * w {
                let m = s.block_mask::<V>(i);
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                let m = s.block_mask::<V>(n - w);
                if m != 0 {
                    return Some(n - w + m.trailing_zeros() as usize);
                }
            } else {
                let m = s.block_mask2::<V>(i);
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                if rem <= 3 * w {
                    let m = s.block_mask::<V>(n - w);
                    if m != 0 {
                        return Some(n - w + m.trailing_zeros() as usize);
                    }
                } else {
                    let m = s.block_mask2::<V>(n - 2 * w);
                    if m != 0 {
                        return Some(n - 2 * w + m.trailing_zeros() as usize);
                    }
                }
            }
        }
        None
    }
}

/// Byte offset of the last matching element in `[0, n)`.
///
/// # Safety
///
/// As for [`first`].
#[inline(always)]
pub(crate) unsafe fn last<V: Vector, S: Scan>(s: S, n: usize) -> Option<usize> {
    let w = V::BYTES;
    let u = S::UNIT;
    // SAFETY: every block lies inside [0, n).
    unsafe {
        if n < w {
            if V::BYTES == 32 && n >= 16 {
                let m = s.block_mask::<__m128i>(n - 16);
                if m != 0 {
                    return Some(n - 16 + high(m, u));
                }
                let m = s.block_mask::<__m128i>(0);
                return (m != 0).then(|| high(m, u));
            }
            return s.small_last(n);
        }
        let m = s.block_mask::<V>(n - w);
        if m != 0 {
            return Some(n - w + high(m, u));
        }
        if n <= 2 * w {
            let m = s.block_mask::<V>(0);
            return (m != 0).then(|| high(m, u));
        }
        if n <= 4 * w {
            let m = s.block_mask::<V>(n - 2 * w);
            if m != 0 {
                return Some(n - 2 * w + high(m, u));
            }
            let m = s.block_mask2::<V>(0);
            return (m != 0).then(|| high64(m, u));
        }
        if n <= 8 * w {
            let hi = n - 4 * w;
            if s.any4::<V>(hi) {
                return resolve4_last::<V, S>(s, crate::arch::opaque_usize(hi));
            }
            if s.any4::<V>(0) {
                return resolve4_last::<V, S>(s, crate::arch::opaque_usize(0));
            }
            return None;
        }
        let mut i = n - w;
        if n >= ALIGN_MIN {
            // End the reverse loop on a 2w-byte boundary.
            let m = s.block_mask::<V>(n - 2 * w);
            if m != 0 {
                return Some(n - 2 * w + high(m, u));
            }
            i = (n - ((s.a() as usize + n) & (2 * w - 1))) & !(u - 1);
        }
        while i >= 8 * w {
            let base = i - 8 * w;
            if s.any8::<V>(base) {
                let base = crate::arch::opaque_usize(base);
                if s.any4::<V>(base + 4 * w) {
                    return resolve4_last::<V, S>(s, base + 4 * w);
                }
                return resolve4_last::<V, S>(s, base);
            }
            i -= 8 * w;
        }
        if i > 4 * w {
            let base = i - 4 * w;
            if s.any4::<V>(base) {
                return resolve4_last::<V, S>(s, crate::arch::opaque_usize(base));
            }
        }
        if i > 0 && s.any4::<V>(0) {
            return resolve4_last::<V, S>(s, crate::arch::opaque_usize(0));
        }
        None
    }
}

// ---------------------------------------------------------------------------
// Byte scans
// ---------------------------------------------------------------------------

macro_rules! one_input {
    () => {
        const TWO: bool = false;
        #[inline(always)]
        fn a(self) -> *const u8 {
            self.p
        }
        #[inline(always)]
        fn b(self) -> *const u8 {
            self.p
        }
    };
}

macro_rules! two_inputs {
    () => {
        const TWO: bool = true;
        #[inline(always)]
        fn a(self) -> *const u8 {
            self.a
        }
        #[inline(always)]
        fn b(self) -> *const u8 {
            self.b
        }
    };
}

/// NUL byte (strlen): vectors are combined with unsigned min.
#[derive(Clone, Copy)]
pub(crate) struct Nul {
    pub p: *const u8,
}
impl Nul {
    #[inline(always)]
    unsafe fn min4<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let m0 = V::load(p).min_u8(V::load(p.add(w)));
            let m1 = V::load(p.add(2 * w)).min_u8(V::load(p.add(3 * w)));
            m0.min_u8(m1)
        }
    }
}
impl Scan for Nul {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { x.eq8(V::splat8(0)) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        unsafe { Eq { p: self.p, c: 0 }.small_first(n) }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { self.min4::<V>(i).eq8(V::splat8(0)).mask() != 0 }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            self.min4::<V>(i)
                .min_u8(self.min4::<V>(i + 4 * w))
                .eq8(V::splat8(0))
                .mask()
                != 0
        }
    }
}

/// Byte equal to `c`.
#[derive(Clone, Copy)]
pub(crate) struct Eq {
    pub p: *const u8,
    pub c: u8,
}
impl Scan for Eq {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { x.eq8(V::splat8(self.c)) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (p, c) = (self.p, self.c);
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                let k = splat64(c);
                let m0 = has_zero64(core::ptr::read_unaligned(p.cast::<u64>()) ^ k);
                if m0 != 0 {
                    return Some((m0.trailing_zeros() >> 3) as usize);
                }
                let m1 = has_zero64(core::ptr::read_unaligned(p.add(n - 8).cast::<u64>()) ^ k);
                return (m1 != 0).then(|| n - 8 + (m1.trailing_zeros() >> 3) as usize);
            }
            if n >= 4 {
                let k = splat32(c);
                let m0 = has_zero32(core::ptr::read_unaligned(p.cast::<u32>()) ^ k);
                if m0 != 0 {
                    return Some((m0.trailing_zeros() >> 3) as usize);
                }
                let m1 = has_zero32(core::ptr::read_unaligned(p.add(n - 4).cast::<u32>()) ^ k);
                return (m1 != 0).then(|| n - 4 + (m1.trailing_zeros() >> 3) as usize);
            }
            if n == 0 {
                return None;
            }
            if *p == c {
                return Some(0);
            }
            if n >= 2 && *p.add(1) == c {
                return Some(1);
            }
            if n == 3 && *p.add(2) == c {
                return Some(2);
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn small_last(self, n: usize) -> Option<usize> {
        let (p, c) = (self.p, self.c);
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                let k = splat64(c);
                let m1 =
                    has_zero_exact64(core::ptr::read_unaligned(p.add(n - 8).cast::<u64>()) ^ k);
                if m1 != 0 {
                    return Some(n - 8 + ((63 - m1.leading_zeros() as usize) >> 3));
                }
                let m0 = has_zero_exact64(core::ptr::read_unaligned(p.cast::<u64>()) ^ k);
                return (m0 != 0).then(|| (63 - m0.leading_zeros() as usize) >> 3);
            }
            if n >= 4 {
                let k = splat32(c);
                let m1 =
                    has_zero_exact32(core::ptr::read_unaligned(p.add(n - 4).cast::<u32>()) ^ k);
                if m1 != 0 {
                    return Some(n - 4 + ((31 - m1.leading_zeros() as usize) >> 3));
                }
                let m0 = has_zero_exact32(core::ptr::read_unaligned(p.cast::<u32>()) ^ k);
                return (m0 != 0).then(|| (31 - m0.leading_zeros() as usize) >> 3);
            }
            let mut i = n;
            while i > 0 {
                i -= 1;
                if *p.add(i) == c {
                    return Some(i);
                }
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let vc = V::splat8(self.c);
            let a = V::load(p).eq8(vc).or(V::load(p.add(w)).eq8(vc));
            let b = V::load(p.add(2 * w))
                .eq8(vc)
                .or(V::load(p.add(3 * w)).eq8(vc));
            let c = V::load(p.add(4 * w))
                .eq8(vc)
                .or(V::load(p.add(5 * w)).eq8(vc));
            let d = V::load(p.add(6 * w))
                .eq8(vc)
                .or(V::load(p.add(7 * w)).eq8(vc));
            a.or(b).or(c.or(d)).mask() != 0
        }
    }
}

/// Byte equal to `c` or NUL.
#[derive(Clone, Copy)]
pub(crate) struct EqOrNul {
    pub p: *const u8,
    pub c: u8,
}
impl EqOrNul {
    #[inline(always)]
    unsafe fn min4<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let vc = V::splat8(self.c);
            let v0 = V::load(p);
            let v1 = V::load(p.add(w));
            let m0 = v0.min_u8(v0.xor(vc)).min_u8(v1.min_u8(v1.xor(vc)));
            let v2 = V::load(p.add(2 * w));
            let v3 = V::load(p.add(3 * w));
            let m1 = v2.min_u8(v2.xor(vc)).min_u8(v3.min_u8(v3.xor(vc)));
            m0.min_u8(m1)
        }
    }
}
impl Scan for EqOrNul {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { x.eq8(V::splat8(self.c)).or(x.eq8(V::splat8(0))) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (p, c) = (self.p, self.c);
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                let k = splat64(c);
                let x0 = core::ptr::read_unaligned(p.cast::<u64>());
                let m0 = has_zero64(x0) | has_zero64(x0 ^ k);
                if m0 != 0 {
                    return Some((m0.trailing_zeros() >> 3) as usize);
                }
                let x1 = core::ptr::read_unaligned(p.add(n - 8).cast::<u64>());
                let m1 = has_zero64(x1) | has_zero64(x1 ^ k);
                return (m1 != 0).then(|| n - 8 + (m1.trailing_zeros() >> 3) as usize);
            }
            if n >= 4 {
                let k = splat32(c);
                let x0 = core::ptr::read_unaligned(p.cast::<u32>());
                let m0 = has_zero32(x0) | has_zero32(x0 ^ k);
                if m0 != 0 {
                    return Some((m0.trailing_zeros() >> 3) as usize);
                }
                let x1 = core::ptr::read_unaligned(p.add(n - 4).cast::<u32>());
                let m1 = has_zero32(x1) | has_zero32(x1 ^ k);
                return (m1 != 0).then(|| n - 4 + (m1.trailing_zeros() >> 3) as usize);
            }
            if n >= 2 {
                let b0 = *p;
                if b0 == 0 || b0 == c {
                    return Some(0);
                }
                let b1 = *p.add(1);
                if b1 == 0 || b1 == c {
                    return Some(1);
                }
                let b2 = *p.add(n - 1);
                if b2 == 0 || b2 == c {
                    return Some(n - 1);
                }
                return None;
            }
            if n == 1 {
                let b0 = *p;
                if b0 == 0 || b0 == c {
                    return Some(0);
                }
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { self.min4::<V>(i).eq8(V::splat8(0)).mask() != 0 }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            self.min4::<V>(i)
                .min_u8(self.min4::<V>(i + 4 * w))
                .eq8(V::splat8(0))
                .mask()
                != 0
        }
    }
}

/// Byte equal to `c0`, `c1`, or NUL.
#[derive(Clone, Copy)]
pub(crate) struct InSet2OrNul {
    pub p: *const u8,
    pub c0: u8,
    pub c1: u8,
}
impl Scan for InSet2OrNul {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe {
            x.eq8(V::splat8(self.c0))
                .or(x.eq8(V::splat8(self.c1)))
                .or(x.eq8(V::splat8(0)))
        }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (p, c0, c1) = (self.p, self.c0, self.c1);
        unsafe {
            if n >= 8 {
                let (k0, k1) = (splat64(c0), splat64(c1));
                let x0 = core::ptr::read_unaligned(p.cast::<u64>());
                let m0 = has_zero64(x0) | has_zero64(x0 ^ k0) | has_zero64(x0 ^ k1);
                if m0 != 0 {
                    return Some((m0.trailing_zeros() >> 3) as usize);
                }
                let x1 = core::ptr::read_unaligned(p.add(n - 8).cast::<u64>());
                let m1 = has_zero64(x1) | has_zero64(x1 ^ k0) | has_zero64(x1 ^ k1);
                return (m1 != 0).then(|| n - 8 + (m1.trailing_zeros() >> 3) as usize);
            }
            if n >= 4 {
                let (k0, k1) = (splat32(c0), splat32(c1));
                let x0 = core::ptr::read_unaligned(p.cast::<u32>());
                let m0 = has_zero32(x0) | has_zero32(x0 ^ k0) | has_zero32(x0 ^ k1);
                if m0 != 0 {
                    return Some((m0.trailing_zeros() >> 3) as usize);
                }
                let x1 = core::ptr::read_unaligned(p.add(n - 4).cast::<u32>());
                let m1 = has_zero32(x1) | has_zero32(x1 ^ k0) | has_zero32(x1 ^ k1);
                return (m1 != 0).then(|| n - 4 + (m1.trailing_zeros() >> 3) as usize);
            }
            for i in 0..n {
                let b = *p.add(i);
                if b == 0 || b == c0 || b == c1 {
                    return Some(i);
                }
            }
            None
        }
    }
}

#[inline(always)]
unsafe fn in_set4<V: Vector>(x: V, [a, b, c, d]: [u8; 4]) -> V {
    unsafe {
        x.eq8(V::splat8(a))
            .or(x.eq8(V::splat8(b)))
            .or(x.eq8(V::splat8(c)).or(x.eq8(V::splat8(d))))
    }
}

/// Byte not equal to either nonzero `c0` or `c1` (so NUL always matches).
#[derive(Clone, Copy)]
pub(crate) struct NotInSet2 {
    pub p: *const u8,
    pub c0: u8,
    pub c1: u8,
}
impl NotInSet2 {
    #[inline(always)]
    unsafe fn matched<V: Vector>(self, x: V) -> V {
        unsafe { x.eq8(V::splat8(self.c0)).or(x.eq8(V::splat8(self.c1))) }
    }
}
impl Scan for NotInSet2 {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { self.matched(x).eq8(V::splat8(0)) }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        unsafe { !self.matched(V::load(self.p.add(i))).mask() & V::ALL_MASK }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let m0 = self.matched(V::load(p));
            let m1 = self.matched(V::load(p.add(w)));
            let mut ok = m0.and(m1);
            let m2 = self.matched(V::load(p.add(2 * w)));
            let m3 = self.matched(V::load(p.add(3 * w)));
            ok = ok.and(m2.and(m3));
            ok.mask() != V::ALL_MASK
        }
    }
}

/// Byte in a set of up to four bytes (`set` padded with repeats), or NUL.
#[derive(Clone, Copy)]
pub(crate) struct InSetOrNul {
    pub p: *const u8,
    pub set: [u8; 4],
}
impl Scan for InSetOrNul {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { in_set4(x, self.set).or(x.eq8(V::splat8(0))) }
    }
}

/// Byte not in a set of up to four nonzero bytes (so NUL always matches).
#[derive(Clone, Copy)]
pub(crate) struct NotInSet {
    pub p: *const u8,
    pub set: [u8; 4],
}
impl Scan for NotInSet {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { in_set4(x, self.set).eq8(V::splat8(0)) }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        unsafe { !in_set4(V::load(self.p.add(i)), self.set).mask() & V::ALL_MASK }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let m0 = in_set4(V::load(p), self.set);
            let m1 = in_set4(V::load(p.add(w)), self.set);
            let mut ok = m0.and(m1);
            let m2 = in_set4(V::load(p.add(2 * w)), self.set);
            let m3 = in_set4(V::load(p.add(3 * w)), self.set);
            ok = ok.and(m2.and(m3));
            ok.mask() != V::ALL_MASK
        }
    }
}

/// Bytes that differ between `a` and `b`.
#[derive(Clone, Copy)]
pub(crate) struct Mismatch {
    pub a: *const u8,
    pub b: *const u8,
}
impl Mismatch {
    #[inline(always)]
    unsafe fn eq4<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let (a, b) = (self.a.add(i), self.b.add(i));
            let e0 = V::load(a)
                .eq8(V::load(b))
                .and(V::load(a.add(w)).eq8(V::load(b.add(w))));
            let e1 = V::load(a.add(2 * w))
                .eq8(V::load(b.add(2 * w)))
                .and(V::load(a.add(3 * w)).eq8(V::load(b.add(3 * w))));
            e0.and(e1)
        }
    }
}
impl Scan for Mismatch {
    const UNIT: usize = 1;
    two_inputs!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V {
        unsafe { x.eq8(y).eq8(V::splat8(0)) }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        unsafe { !V::load(self.a.add(i)).eq8(V::load(self.b.add(i))).mask() & V::ALL_MASK }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (a, b) = (self.a, self.b);
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                let d0 = core::ptr::read_unaligned(a.cast::<u64>())
                    ^ core::ptr::read_unaligned(b.cast::<u64>());
                if d0 != 0 {
                    return Some((d0.trailing_zeros() >> 3) as usize);
                }
                let d1 = core::ptr::read_unaligned(a.add(n - 8).cast::<u64>())
                    ^ core::ptr::read_unaligned(b.add(n - 8).cast::<u64>());
                return (d1 != 0).then(|| n - 8 + (d1.trailing_zeros() >> 3) as usize);
            }
            if n >= 4 {
                let d0 = core::ptr::read_unaligned(a.cast::<u32>())
                    ^ core::ptr::read_unaligned(b.cast::<u32>());
                if d0 != 0 {
                    return Some((d0.trailing_zeros() >> 3) as usize);
                }
                let d1 = core::ptr::read_unaligned(a.add(n - 4).cast::<u32>())
                    ^ core::ptr::read_unaligned(b.add(n - 4).cast::<u32>());
                return (d1 != 0).then(|| n - 4 + (d1.trailing_zeros() >> 3) as usize);
            }
            if n >= 2 {
                let d0 = core::ptr::read_unaligned(a.cast::<u16>())
                    ^ core::ptr::read_unaligned(b.cast::<u16>());
                if d0 != 0 {
                    return Some((d0.trailing_zeros() >> 3) as usize);
                }
                let d1 = core::ptr::read_unaligned(a.add(n - 2).cast::<u16>())
                    ^ core::ptr::read_unaligned(b.add(n - 2).cast::<u16>());
                return (d1 != 0).then(|| n - 2 + (d1.trailing_zeros() >> 3) as usize);
            }
            if n == 1 && *a != *b {
                return Some(0);
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { self.eq4::<V>(i).mask() != V::ALL_MASK }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe { self.eq4::<V>(i).and(self.eq4::<V>(i + 4 * w)).mask() != V::ALL_MASK }
    }
}

/// Byte lane is `0` iff `x` and `y` are equal ignoring ASCII case.
///
/// Uses one alpha-range test on `x` (`(x | 0x20) in 'a'..='z'`) instead of
/// lower-casing both inputs: `(x ^ y) & !(is_alpha(x) & 0x20) == 0`.
#[inline(always)]
unsafe fn case_bad_diff<V: Vector>(x: V, y: V) -> V {
    unsafe {
        let c20 = V::splat8(0x20);
        let lc = x.or(c20);
        // Map 'a'..='z' (0x61..=0x7a) to -128..=-103 (i8), i.e. signed < -102.
        let rel = lc.sub8(V::splat8(b'a' ^ 0x80));
        let alpha = V::splat8((-102i8) as u8).gt_i8(rel);
        alpha.and(c20).andnot(x.xor(y))
    }
}

/// Bytes that differ (after optional ASCII case folding), or NUL in `a`:
/// `(x == y) & !(x == 0)`.
#[derive(Clone, Copy)]
pub(crate) struct StrMismatch<const FOLD: bool> {
    pub a: *const u8,
    pub b: *const u8,
}
impl<const FOLD: bool> StrMismatch<FOLD> {
    #[inline(always)]
    unsafe fn fold4_exact<V: Vector>(self, i: usize) -> (V, V) {
        let w = V::BYTES;
        unsafe {
            let (a, b) = (self.a.add(i), self.b.add(i));
            let x0 = V::load(a);
            let x1 = V::load(a.add(w));
            let eq0 = x0.eq8(V::load(b)).and(x1.eq8(V::load(b.add(w))));
            let mn0 = x0.min_u8(x1);
            let x2 = V::load(a.add(2 * w));
            let x3 = V::load(a.add(3 * w));
            let eq = eq0.and(
                x2.eq8(V::load(b.add(2 * w)))
                    .and(x3.eq8(V::load(b.add(3 * w)))),
            );
            let mn = mn0.min_u8(x2.min_u8(x3));
            (eq, mn)
        }
    }

    #[inline(always)]
    unsafe fn fold4_fold<V: Vector>(self, i: usize) -> (V, V) {
        let w = V::BYTES;
        unsafe {
            let (a, b) = (self.a.add(i), self.b.add(i));
            let x0 = V::load(a);
            let x1 = V::load(a.add(w));
            let b0 = case_bad_diff(x0, V::load(b)).or(case_bad_diff(x1, V::load(b.add(w))));
            let mn0 = x0.min_u8(x1);
            let x2 = V::load(a.add(2 * w));
            let x3 = V::load(a.add(3 * w));
            let b1 = case_bad_diff(x2, V::load(b.add(2 * w)))
                .or(case_bad_diff(x3, V::load(b.add(3 * w))));
            let mn1 = x2.min_u8(x3);
            (b0.or(b1), mn0.min_u8(mn1))
        }
    }
    /// Bitmask of lanes where `x` is NUL or differs from `y` (after optional ASCII folding).
    #[inline(always)]
    unsafe fn mismatch_mask<V: Vector>(x: V, y: V) -> u32 {
        unsafe {
            let zero = V::splat8(0);
            let eq = if FOLD {
                case_bad_diff(x, y).eq8(zero)
            } else {
                x.eq8(y)
            };
            !x.eq8(zero).andnot(eq).mask() & V::ALL_MASK
        }
    }
}
impl<const FOLD: bool> Scan for StrMismatch<FOLD> {
    const UNIT: usize = 1;
    two_inputs!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V {
        unsafe {
            let eq = if FOLD {
                case_bad_diff(x, y).eq8(V::splat8(0))
            } else {
                x.eq8(y)
            };
            eq.min_u8(x).eq8(V::splat8(0))
        }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        unsafe { Self::mismatch_mask(V::load(self.a.add(i)), V::load(self.b.add(i))) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (a, b) = (self.a, self.b);
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                // Use SSE2 `pair8` instead of 64-bit SWAR so `strcmp` stays
                // completely register-clean (no `movabs`, no `%bh` spill).
                let m = Self::mismatch_mask(pair8(a, n), pair8(b, n));
                if m != 0 {
                    let tz = m.trailing_zeros() as usize;
                    return Some(if tz < 8 { tz } else { (n - 8) + (tz - 8) });
                }
                return None;
            }
            if n >= 4 {
                if FOLD {
                    let m = Self::mismatch_mask(pair4(a, n), pair4(b, n)) & 0xff;
                    if m != 0 {
                        let tz = m.trailing_zeros() as usize;
                        return Some(if tz < 4 { tz } else { (n - 4) + (tz - 4) });
                    }
                    return None;
                }
                let x0 = core::ptr::read_unaligned(a.cast::<u32>());
                let d0 = (x0 ^ core::ptr::read_unaligned(b.cast::<u32>())) | has_zero32(x0);
                if d0 != 0 {
                    return Some((d0.trailing_zeros() >> 3) as usize);
                }
                let x1 = core::ptr::read_unaligned(a.add(n - 4).cast::<u32>());
                let d1 =
                    (x1 ^ core::ptr::read_unaligned(b.add(n - 4).cast::<u32>())) | has_zero32(x1);
                return (d1 != 0).then(|| n - 4 + (d1.trailing_zeros() >> 3) as usize);
            }
            if FOLD {
                for i in 0..n {
                    let x = *a.add(i);
                    if x == 0 || !x.eq_ignore_ascii_case(&*b.add(i)) {
                        return Some(i);
                    }
                }
                return None;
            }
            if n == 0 {
                return None;
            }
            let x0 = *a;
            if x0 == 0 || x0 != *b {
                return Some(0);
            }
            if n >= 2 {
                let x1 = *a.add(1);
                if x1 == 0 || x1 != *b.add(1) {
                    return Some(1);
                }
            }
            if n == 3 {
                let x2 = *a.add(2);
                if x2 == 0 || x2 != *b.add(2) {
                    return Some(2);
                }
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            let zero = V::splat8(0);
            let m = if FOLD {
                let (bad, mn) = self.fold4_fold::<V>(i);
                mn.eq8(zero).andnot(bad.eq8(zero)).mask()
            } else {
                let (eq, mn) = self.fold4_exact::<V>(i);
                mn.eq8(zero).andnot(eq).mask()
            };
            // `opaque_u32` prevents LLVM from pushing `!= ALL_MASK` back into
            // vector IR and De-Morganing `vpand` into 4x/8x `vpxor` + `vpor`.
            crate::arch::opaque_u32(m) != V::ALL_MASK
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let zero = V::splat8(0);
            let m = if FOLD {
                let (bad0, mn0) = self.fold4_fold::<V>(i);
                let (bad1, mn1) = self.fold4_fold::<V>(i + 4 * w);
                mn0.min_u8(mn1)
                    .eq8(zero)
                    .andnot(bad0.or(bad1).eq8(zero))
                    .mask()
            } else {
                let (eq0, mn0) = self.fold4_exact::<V>(i);
                let (eq1, mn1) = self.fold4_exact::<V>(i + 4 * w);
                mn0.min_u8(mn1).eq8(zero).andnot(eq0.and(eq1)).mask()
            };
            crate::arch::opaque_u32(m) != V::ALL_MASK
        }
    }
}

// ---------------------------------------------------------------------------
// Wide-character scans
// ---------------------------------------------------------------------------

/// Lane operations for a `wchar_t` representation.
trait WideUnit: Copy + core::cmp::Eq {
    unsafe fn eq<V: Vector>(a: V, b: V) -> V;
    unsafe fn splat<V: Vector>(x: Self) -> V;
    fn pattern32(x: Self) -> u32;
}

impl WideUnit for i32 {
    #[inline(always)]
    unsafe fn eq<V: Vector>(a: V, b: V) -> V {
        unsafe { a.eq32(b) }
    }
    #[inline(always)]
    unsafe fn splat<V: Vector>(x: Self) -> V {
        unsafe { V::splat32(x as u32) }
    }
    #[inline(always)]
    fn pattern32(x: Self) -> u32 {
        x as u32
    }
}

impl WideUnit for u16 {
    #[inline(always)]
    unsafe fn eq<V: Vector>(a: V, b: V) -> V {
        unsafe { a.eq16(b) }
    }
    #[inline(always)]
    unsafe fn splat<V: Vector>(x: Self) -> V {
        unsafe { V::splat16(x) }
    }
    #[inline(always)]
    fn pattern32(x: Self) -> u32 {
        (x as u32) | ((x as u32) << 16)
    }
}

/// Lane-wise equality for `wchar_t`.
#[inline(always)]
pub(crate) unsafe fn wide_eq<V: Vector>(a: V, b: V) -> V {
    unsafe { <wchar_t as WideUnit>::eq(a, b) }
}

/// Broadcast a `wchar_t` across all lanes.
#[inline(always)]
pub(crate) unsafe fn wide_splat<V: Vector>(c: wchar_t) -> V {
    unsafe { <wchar_t as WideUnit>::splat(c) }
}

/// Repeating 32-bit pattern for `c` (for scalar-argument NT fill calls).
#[inline(always)]
pub(crate) fn wide_pattern32(c: wchar_t) -> u32 {
    <wchar_t as WideUnit>::pattern32(c)
}

/// Zero `wchar_t` scan (`wcslen`/`wcsnlen`), using `vpminud` reductions.
#[derive(Clone, Copy)]
pub(crate) struct WNul {
    pub p: *const u8,
}
impl WNul {
    #[inline(always)]
    unsafe fn min4_u32<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let m0 = V::load(p).min_u32(V::load(p.add(w)));
            let m1 = V::load(p.add(2 * w)).min_u32(V::load(p.add(3 * w)));
            m0.min_u32(m1)
        }
    }
}
impl Scan for WNul {
    const UNIT: usize = core::mem::size_of::<wchar_t>();
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { wide_eq(x, V::splat8(0)) }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        // SAFETY: forwarded from the caller.
        unsafe { crate::arch::opaque_u32(self.block::<V>(i).mask()) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        unsafe { WEq::<false> { p: self.p, c: 0 }.small_first(n) }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = if V::HAS_MIN_U32 && Self::UNIT == 4 {
                wide_eq(self.min4_u32::<V>(i), V::splat8(0)).mask()
            } else {
                self.or4::<V>(i).mask()
            };
            crate::arch::opaque_u32(m) != 0
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = if V::HAS_MIN_U32 && Self::UNIT == 4 {
                wide_eq(
                    self.min4_u32::<V>(i).min_u32(self.min4_u32::<V>(i + 4 * w)),
                    V::splat8(0),
                )
                .mask()
            } else {
                return self.any4::<V>(i) || self.any4::<V>(i + 4 * w);
            };
            crate::arch::opaque_u32(m) != 0
        }
    }
}

/// Wide character equal to `c`, or (with `NUL`) equal to 0.
#[derive(Clone, Copy)]
pub(crate) struct WEq<const NUL: bool> {
    pub p: *const u8,
    pub c: wchar_t,
}
impl<const NUL: bool> WEq<NUL> {
    #[inline(always)]
    unsafe fn min4_u32<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let p = self.p.add(i);
            let vc = wide_splat::<V>(self.c);
            let v0 = V::load(p);
            let v1 = V::load(p.add(w));
            let m0 = v0.min_u32(v0.xor(vc)).min_u32(v1.min_u32(v1.xor(vc)));
            let v2 = V::load(p.add(2 * w));
            let v3 = V::load(p.add(3 * w));
            let m1 = v2.min_u32(v2.xor(vc)).min_u32(v3.min_u32(v3.xor(vc)));
            m0.min_u32(m1)
        }
    }
}
impl<const NUL: bool> Scan for WEq<NUL> {
    const UNIT: usize = core::mem::size_of::<wchar_t>();
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe {
            let m = wide_eq(x, wide_splat::<V>(self.c));
            if NUL {
                m.or(wide_eq(x, V::splat8(0)))
            } else {
                m
            }
        }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        // SAFETY: forwarded from the caller.
        unsafe { crate::arch::opaque_u32(self.block::<V>(i).mask()) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (p, c) = (self.p.cast::<wchar_t>(), self.c);
        let elems = n / Self::UNIT;
        // SAFETY: reads stay inside [0, n).
        unsafe {
            for i in 0..elems {
                let v = *p.add(i);
                if v == c || (NUL && v == 0) {
                    return Some(i * Self::UNIT);
                }
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn small_last(self, n: usize) -> Option<usize> {
        let (p, c) = (self.p.cast::<wchar_t>(), self.c);
        let mut i = n / Self::UNIT;
        // SAFETY: reads stay inside [0, n).
        unsafe {
            while i > 0 {
                i -= 1;
                let v = *p.add(i);
                if v == c || (NUL && v == 0) {
                    return Some(i * Self::UNIT);
                }
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = if NUL && V::HAS_MIN_U32 && Self::UNIT == 4 {
                wide_eq(self.min4_u32::<V>(i), V::splat8(0)).mask()
            } else {
                self.or4::<V>(i).mask()
            };
            crate::arch::opaque_u32(m) != 0
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = if NUL && V::HAS_MIN_U32 && Self::UNIT == 4 {
                wide_eq(
                    self.min4_u32::<V>(i).min_u32(self.min4_u32::<V>(i + 4 * w)),
                    V::splat8(0),
                )
                .mask()
            } else {
                self.or4::<V>(i).or(self.or4::<V>(i + 4 * w)).mask()
            };
            crate::arch::opaque_u32(m) != 0
        }
    }
}

/// Wide characters that differ, or (with `NUL`) are 0 in `a`.
#[derive(Clone, Copy)]
pub(crate) struct WMismatch<const NUL: bool> {
    pub a: *const u8,
    pub b: *const u8,
}
impl<const NUL: bool> WMismatch<NUL> {
    #[inline(always)]
    unsafe fn eq4<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let (a, b) = (self.a.add(i), self.b.add(i));
            let e0 =
                wide_eq(V::load(a), V::load(b)).and(wide_eq(V::load(a.add(w)), V::load(b.add(w))));
            let e1 = wide_eq(V::load(a.add(2 * w)), V::load(b.add(2 * w)))
                .and(wide_eq(V::load(a.add(3 * w)), V::load(b.add(3 * w))));
            e0.and(e1)
        }
    }

    #[inline(always)]
    unsafe fn fold4_u32<V: Vector>(self, i: usize) -> (V, V) {
        let w = V::BYTES;
        unsafe {
            let (a, b) = (self.a.add(i), self.b.add(i));
            let x0 = V::load(a);
            let x1 = V::load(a.add(w));
            let eq0 = wide_eq(x0, V::load(b)).and(wide_eq(x1, V::load(b.add(w))));
            let mn0 = x0.min_u32(x1);
            let x2 = V::load(a.add(2 * w));
            let x3 = V::load(a.add(3 * w));
            let eq =
                eq0.and(wide_eq(x2, V::load(b.add(2 * w))).and(wide_eq(x3, V::load(b.add(3 * w)))));
            let mn = mn0.min_u32(x2.min_u32(x3));
            (eq, mn)
        }
    }
}
impl<const NUL: bool> Scan for WMismatch<NUL> {
    const UNIT: usize = core::mem::size_of::<wchar_t>();
    two_inputs!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V {
        unsafe {
            if NUL {
                wide_eq(x, y).eq8(V::splat8(0)).or(wide_eq(x, V::splat8(0)))
            } else {
                wide_eq(x, y).eq8(V::splat8(0))
            }
        }
    }
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> u32 {
        unsafe {
            let x = V::load(self.a.add(i));
            let y = V::load(self.b.add(i));
            let eq = wide_eq(x, y);
            let m = if NUL {
                wide_eq(x, V::splat8(0)).andnot(eq).mask()
            } else {
                eq.mask()
            };
            !crate::arch::opaque_u32(m) & V::ALL_MASK
        }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (a, b) = (self.a.cast::<wchar_t>(), self.b.cast::<wchar_t>());
        let elems = n / Self::UNIT;
        // SAFETY: reads stay inside [0, n).
        unsafe {
            for i in 0..elems {
                let x = *a.add(i);
                if x != *b.add(i) || (NUL && x == 0) {
                    return Some(i * Self::UNIT);
                }
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            if !NUL {
                return crate::arch::opaque_u32(self.eq4::<V>(i).mask()) != V::ALL_MASK;
            }
            if V::HAS_MIN_U32 && Self::UNIT == 4 {
                let (eq, mn) = self.fold4_u32::<V>(i);
                return crate::arch::opaque_u32(wide_eq(mn, V::splat8(0)).andnot(eq).mask())
                    != V::ALL_MASK;
            }
            crate::arch::opaque_u32(self.or4::<V>(i).mask()) != 0
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            if !NUL {
                return crate::arch::opaque_u32(
                    self.eq4::<V>(i).and(self.eq4::<V>(i + 4 * w)).mask(),
                ) != V::ALL_MASK;
            }
            if V::HAS_MIN_U32 && Self::UNIT == 4 {
                let (eq0, mn0) = self.fold4_u32::<V>(i);
                let (eq1, mn1) = self.fold4_u32::<V>(i + 4 * w);
                return crate::arch::opaque_u32(
                    wide_eq(mn0.min_u32(mn1), V::splat8(0))
                        .andnot(eq0.and(eq1))
                        .mask(),
                ) != V::ALL_MASK;
            }
            self.any4::<V>(i) || self.any4::<V>(i + 4 * w)
        }
    }
}
