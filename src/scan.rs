//! Width-generic scanning engine.
//!
//! A [`Scan`] says which elements match, given same-offset blocks of one or
//! two inputs. [`first`] and [`last`] drive it over a byte range:
//!
//! - below one vector: SSE2 "pair" loads (two `movd`/`movq`/16-byte loads
//!   from both ends, merged into one vector) and a single test;
//! - up to four vectors: overlapping head/tail vectors and one branch;
//! - longer: a 4x-unrolled loop, then one overlapping vector for the tail.
//!
//! Every C function that searches or compares (memchr, strlen, strchr,
//! memcmp, strcmp, strcasecmp, strspn, wcslen, wcscmp, ...) is one small
//! `Scan` plugged into these drivers. Offsets and lengths are in bytes; wide
//! scans use `UNIT > 1` and only see offsets that are multiples of `UNIT`.

use core::arch::x86_64::*;

use crate::types::wchar_t;
use crate::vector::{Vector, to_lower};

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

    /// Whether any of the four vectors from byte `i` matches.
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let (a, b) = (self.block::<V>(i), self.block::<V>(i + w));
            let (c, d) = (self.block::<V>(i + 2 * w), self.block::<V>(i + 3 * w));
            a.or(b).or(c.or(d)).mask() != 0
        }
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

/// Bytes `[0, 16)` and `[n - 16, n)` of `p` in one 32-byte vector
/// (`16 <= n < 32`; only used by the AVX2 instance).
#[inline(always)]
unsafe fn pair16<V: Vector>(p: *const u8, n: usize) -> V {
    unsafe {
        V::join(
            _mm_loadu_si128(p.cast()),
            _mm_loadu_si128(p.add(n - 16).cast()),
        )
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

/// Byte-position match mask of a scan over `n < V::BYTES` bytes.
#[inline(always)]
unsafe fn small_mask<V: Vector, S: Scan>(s: S, n: usize) -> u32 {
    debug_assert!(n < V::BYTES);
    // SAFETY: every load lies inside [0, n) of each input.
    unsafe {
        let (a, b) = (s.a(), s.b());
        if V::BYTES == 32 && n >= 16 {
            let x = pair16::<V>(a, n);
            let y = if S::TWO { pair16::<V>(b, n) } else { x };
            return positions(s.test(x, y).mask(), n, 16);
        }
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
fn high(mask: u32, unit: usize) -> usize {
    31 - mask.leading_zeros() as usize - (unit - 1)
}

// ---------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------

/// Long scans switch to `2 * V::BYTES`-aligned loads of the primary input.
const ALIGN_MIN: usize = 512;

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
            let m = small_mask::<V, S>(s, n);
            return (m != 0).then(|| m.trailing_zeros() as usize);
        }
        if n <= 2 * w {
            let m = s.block::<V>(0).mask();
            if m != 0 {
                return Some(m.trailing_zeros() as usize);
            }
            let m = s.block::<V>(n - w).mask();
            return (m != 0).then(|| n - w + m.trailing_zeros() as usize);
        }
        if n <= 4 * w {
            // Head pair and tail pair, checked in position order.
            let (a, b) = (s.block::<V>(0), s.block::<V>(w));
            let (c, d) = (s.block::<V>(n - 2 * w), s.block::<V>(n - w));
            if a.or(b).or(c.or(d)).mask() == 0 {
                return None;
            }
            let m = a.mask() as u64 | (b.mask() as u64) << w;
            if m != 0 {
                return Some(m.trailing_zeros() as usize);
            }
            let m = c.mask() as u64 | (d.mask() as u64) << w;
            return Some(n - 2 * w + m.trailing_zeros() as usize);
        }
        // Early exits are common: test the first vector on its own.
        let m = s.block::<V>(0).mask();
        if m != 0 {
            return Some(m.trailing_zeros() as usize);
        }
        // The hot loop only detects a hit; the group is resolved after it,
        // which keeps the loop body minimal.
        let mut i = w;
        if n >= ALIGN_MIN {
            // A second unaligned vector, then continue from the next 2w-byte
            // boundary of the primary input (64 bytes with AVX2), so no load
            // splits a cache line; re-read bytes cannot match.
            let m = s.block::<V>(w).mask();
            if m != 0 {
                return Some(w + m.trailing_zeros() as usize);
            }
            i = (2 * w - (s.a() as usize & (2 * w - 1))) & !(S::UNIT - 1);
        }
        let last4 = n - 4 * w;
        while i <= last4 {
            if s.any4::<V>(i) {
                break;
            }
            i += 4 * w;
        }
        // Resolve the group that hit, or check the final four vectors (they
        // cover everything after the loop; earlier bytes cannot match).
        let base = crate::arch::opaque_usize(if i <= last4 { i } else { last4 });
        let (a, b) = (s.block::<V>(base), s.block::<V>(base + w));
        let m = a.mask() as u64 | (b.mask() as u64) << w;
        if m != 0 {
            return Some(base + m.trailing_zeros() as usize);
        }
        let (c, d) = (s.block::<V>(base + 2 * w), s.block::<V>(base + 3 * w));
        let m = c.mask() as u64 | (d.mask() as u64) << w;
        if m != 0 {
            return Some(base + 2 * w + m.trailing_zeros() as usize);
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
            let m = small_mask::<V, S>(s, n);
            return (m != 0).then(|| high(m, u));
        }
        if n <= 2 * w {
            let m = s.block::<V>(n - w).mask();
            if m != 0 {
                return Some(n - w + high(m, u));
            }
            let m = s.block::<V>(0).mask();
            return (m != 0).then(|| high(m, u));
        }
        if n <= 4 * w {
            // Tail pair, then head pair (highest positions first).
            let (c, d) = (s.block::<V>(n - 2 * w), s.block::<V>(n - w));
            let m = c.mask() as u64 | (d.mask() as u64) << w;
            if m != 0 {
                return Some(n - 2 * w + (63 - m.leading_zeros() as usize) - (u - 1));
            }
            let (a, b) = (s.block::<V>(0), s.block::<V>(w));
            let m = a.mask() as u64 | (b.mask() as u64) << w;
            return (m != 0).then(|| (63 - m.leading_zeros() as usize) - (u - 1));
        }
        let m = s.block::<V>(n - w).mask();
        if m != 0 {
            return Some(n - w + high(m, u));
        }
        let mut i = n - w;
        if n >= ALIGN_MIN {
            // Mirror of `first`: end the loop on a 2w-byte boundary.
            let m = s.block::<V>(n - 2 * w).mask();
            if m != 0 {
                return Some(n - 2 * w + high(m, u));
            }
            i = (n - ((s.a() as usize + n) & (2 * w - 1))) & !(u - 1);
        }
        while i >= 4 * w {
            if s.any4::<V>(i - 4 * w) {
                break;
            }
            i -= 4 * w;
        }
        // Resolve the group that hit, or check the first four vectors (they
        // cover everything below the loop; later bytes cannot match).
        let base = crate::arch::opaque_usize(i.saturating_sub(4 * w));
        let (c, d) = (s.block::<V>(base + 2 * w), s.block::<V>(base + 3 * w));
        let m = c.mask() as u64 | (d.mask() as u64) << w;
        if m != 0 {
            return Some(base + 2 * w + (63 - m.leading_zeros() as usize) - (u - 1));
        }
        let (a0, b0) = (s.block::<V>(base), s.block::<V>(base + w));
        let m = a0.mask() as u64 | (b0.mask() as u64) << w;
        if m != 0 {
            return Some(base + (63 - m.leading_zeros() as usize) - (u - 1));
        }
        None
    }
}

/// A scan reporting matches and terminators separately (strrchr, wcsrchr).
pub(crate) trait Pair: Copy {
    const UNIT: usize;
    fn a(self) -> *const u8;
    /// `(match, terminator)` element vectors for a loaded block.
    unsafe fn split<V: Vector>(self, x: V) -> (V, V);

    #[inline(always)]
    unsafe fn vecs<V: Vector>(self, i: usize) -> (V, V) {
        // SAFETY: the caller guarantees `V::BYTES` readable bytes at `i`.
        unsafe { self.split(V::load(self.a().add(i))) }
    }

    /// `(any match, any terminator)` across the four vectors at `i`.
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> (bool, bool) {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let (m0, z0) = self.vecs::<V>(i);
            let (m1, z1) = self.vecs::<V>(i + w);
            let (m2, z2) = self.vecs::<V>(i + 2 * w);
            let (m3, z3) = self.vecs::<V>(i + 3 * w);
            (
                m0.or(m1).or(m2.or(m3)).mask() != 0,
                z0.or(z1).or(z2.or(z3)).mask() != 0,
            )
        }
    }
}

/// Last match strictly before the first terminator, from byte masks.
#[inline(always)]
fn resolve(mc: u32, z: u32, base: usize, unit: usize) -> Option<usize> {
    let mc = if z != 0 {
        mc & ((z & z.wrapping_neg()) - 1)
    } else {
        mc
    };
    (mc != 0).then(|| base + high(mc, unit))
}

/// [`resolve`] on 64-bit position masks.
#[inline(always)]
fn resolve64(mc: u64, z: u64, base: usize, unit: usize) -> Option<usize> {
    let mc = if z != 0 {
        mc & ((z & z.wrapping_neg()) - 1)
    } else {
        mc
    };
    (mc != 0).then(|| base + 63 - mc.leading_zeros() as usize - (unit - 1))
}

/// Byte offset of the last match before the first terminator in `[0, n)`.
///
/// The main loop only checks four vectors at a time for a terminator and
/// remembers the last group that held a match; the position is resolved
/// once, at the end.
///
/// # Safety
///
/// As for [`first`].
#[inline(always)]
pub(crate) unsafe fn last_before_nul<V: Vector, P: Pair>(p: P, n: usize) -> Option<usize> {
    let w = V::BYTES;
    let u = P::UNIT;
    // SAFETY: every access lies inside [0, n).
    unsafe {
        let a = p.a();
        if n < w {
            let (mc, z) = if V::BYTES == 32 && n >= 16 {
                let (mc, z) = p.split(pair16::<V>(a, n));
                (positions(mc.mask(), n, 16), positions(z.mask(), n, 16))
            } else if n >= 8 {
                let (mc, z) = p.split(pair8(a, n));
                (positions(mc.mask(), n, 8), positions(z.mask(), n, 8))
            } else if n >= 4 {
                let (mc, z) = p.split(pair4(a, n));
                (
                    positions(mc.mask() & 0xff, n, 4),
                    positions(z.mask() & 0xff, n, 4),
                )
            } else if n >= 2 {
                let (mc, z) = p.split(pair2(a, n));
                (
                    positions(mc.mask() & 0xf, n, 2),
                    positions(z.mask() & 0xf, n, 2),
                )
            } else if n == 1 {
                let (mc, z) = p.split(one(a));
                (mc.mask() & 1, z.mask() & 1)
            } else {
                (0, 0)
            };
            return resolve(mc, z, 0, u);
        }
        if n <= 2 * w {
            // Head and tail vectors as one position mask (n <= 64 bits).
            let (m0, z0) = p.vecs::<V>(0);
            let (m1, z1) = p.vecs::<V>(n - w);
            let mc = m0.mask() as u64 | (m1.mask() as u64) << (n - w);
            let z = z0.mask() as u64 | (z1.mask() as u64) << (n - w);
            return resolve64(mc, z, 0, u);
        }
        if n <= 4 * w {
            // Head pair covers [0, 2w), tail pair covers [n - 2w, n).
            let (m0, z0) = p.vecs::<V>(0);
            let (m1, z1) = p.vecs::<V>(w);
            let (m2, z2) = p.vecs::<V>(n - 2 * w);
            let (m3, z3) = p.vecs::<V>(n - w);
            let head_z = z0.mask() as u64 | (z1.mask() as u64) << w;
            let head_m = m0.mask() as u64 | (m1.mask() as u64) << w;
            if head_z != 0 {
                return resolve64(head_m, head_z, 0, u);
            }
            let tail_z = z2.mask() as u64 | (z3.mask() as u64) << w;
            let tail_m = m2.mask() as u64 | (m3.mask() as u64) << w;
            return resolve64(tail_m, tail_z, n - 2 * w, u).or_else(|| resolve64(head_m, 0, 0, u));
        }
        // Start of the last 4-vector group known to contain a match.
        let mut group = usize::MAX;
        let mut i = 0;
        while i + 4 * w <= n {
            let (any_m, any_z) = p.any4::<V>(i);
            if any_z {
                break; // resolved below, block by block
            }
            if any_m {
                group = i;
            }
            i += 4 * w;
        }
        // Highest match in the remembered group (all before any terminator).
        let group = crate::arch::opaque_usize(group);
        let in_group = || {
            if group == usize::MAX {
                return None;
            }
            (0..4).rev().find_map(|k| {
                let m = p.vecs::<V>(group + k * w).0.mask();
                (m != 0).then(|| group + k * w + high(m, u))
            })
        };
        // Remaining whole blocks, up to and including a terminator's block.
        let mut found = None;
        while i + w <= n {
            let (mc, z) = p.vecs::<V>(i);
            let (mc, z) = (mc.mask(), z.mask());
            if let Some(f) = resolve(mc, z, i, u) {
                found = Some(f);
            }
            if z != 0 {
                return found.or_else(in_group);
            }
            i += w;
        }
        if i < n {
            // Overlapping tail; bytes below `i` were already seen.
            let off = n - w;
            let keep = u32::MAX << (i - off);
            let (mc, z) = p.vecs::<V>(off);
            if let Some(f) = resolve(mc.mask() & keep, z.mask() & keep, off, u) {
                found = Some(f);
            }
        }
        found.or_else(in_group)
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

/// NUL byte (strlen): four vectors are combined with one unsigned min.
#[derive(Clone, Copy)]
pub(crate) struct Nul {
    pub p: *const u8,
}
impl Scan for Nul {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { x.eq8(V::splat8(0)) }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let p = self.p.add(i);
            let (a, b) = (V::load(p), V::load(p.add(w)));
            let (c, d) = (V::load(p.add(2 * w)), V::load(p.add(3 * w)));
            a.min_u8(b).min_u8(c.min_u8(d)).eq8(V::splat8(0)).mask() != 0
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
}

/// Byte equal to `c` or NUL.
#[derive(Clone, Copy)]
pub(crate) struct EqOrNul {
    pub p: *const u8,
    pub c: u8,
}
impl Scan for EqOrNul {
    const UNIT: usize = 1;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe { x.eq8(V::splat8(self.c)).or(x.eq8(V::splat8(0))) }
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
        unsafe {
            let [a, b, c, d] = self.set;
            let m = x.eq8(V::splat8(a)).or(x.eq8(V::splat8(b)));
            let m = m.or(x.eq8(V::splat8(c))).or(x.eq8(V::splat8(d)));
            m.or(x.eq8(V::splat8(0)))
        }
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
        unsafe {
            let [a, b, c, d] = self.set;
            let m = x.eq8(V::splat8(a)).or(x.eq8(V::splat8(b)));
            let m = m.or(x.eq8(V::splat8(c))).or(x.eq8(V::splat8(d)));
            m.eq8(V::splat8(0))
        }
    }
}

/// Bytes that differ between `a` and `b`.
#[derive(Clone, Copy)]
pub(crate) struct Mismatch {
    pub a: *const u8,
    pub b: *const u8,
}
impl Scan for Mismatch {
    const UNIT: usize = 1;
    two_inputs!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V {
        unsafe { x.eq8(y).eq8(V::splat8(0)) }
    }
}

/// Bytes that differ (after optional ASCII case folding), or NUL in `a`:
/// `min(x == y, x) == 0`.
#[derive(Clone, Copy)]
pub(crate) struct StrMismatch<const FOLD: bool> {
    pub a: *const u8,
    pub b: *const u8,
}
impl<const FOLD: bool> Scan for StrMismatch<FOLD> {
    const UNIT: usize = 1;
    two_inputs!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V {
        unsafe {
            let (x, y) = if FOLD {
                (to_lower(x), to_lower(y))
            } else {
                (x, y)
            };
            x.eq8(y).min_u8(x).eq8(V::splat8(0))
        }
    }
}

/// Last byte equal to `c` before the first NUL.
#[derive(Clone, Copy)]
pub(crate) struct LastEq {
    pub p: *const u8,
    pub c: u8,
}
impl Pair for LastEq {
    const UNIT: usize = 1;
    #[inline(always)]
    fn a(self) -> *const u8 {
        self.p
    }
    #[inline(always)]
    unsafe fn split<V: Vector>(self, x: V) -> (V, V) {
        unsafe { (x.eq8(V::splat8(self.c)), x.eq8(V::splat8(0))) }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> (bool, bool) {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let p = self.p.add(i);
            let (a, b) = (V::load(p), V::load(p.add(w)));
            let (c, d) = (V::load(p.add(2 * w)), V::load(p.add(3 * w)));
            let k = V::splat8(self.c);
            let m = a.eq8(k).or(b.eq8(k)).or(c.eq8(k).or(d.eq8(k)));
            let z = a.min_u8(b).min_u8(c.min_u8(d)).eq8(V::splat8(0));
            (m.mask() != 0, z.mask() != 0)
        }
    }
}

// ---------------------------------------------------------------------------
// Wide-character scans
// ---------------------------------------------------------------------------

/// Lane operations for a `wchar_t` representation.
pub(crate) trait WideUnit: Copy + core::cmp::Eq {
    const SIZE: usize;
    unsafe fn eq<V: Vector>(a: V, b: V) -> V;
    unsafe fn splat<V: Vector>(x: Self) -> V;
}

impl WideUnit for i32 {
    const SIZE: usize = 4;
    #[inline(always)]
    unsafe fn eq<V: Vector>(a: V, b: V) -> V {
        unsafe { a.eq32(b) }
    }
    #[inline(always)]
    unsafe fn splat<V: Vector>(x: Self) -> V {
        unsafe { V::splat32(x as u32) }
    }
}

impl WideUnit for u16 {
    const SIZE: usize = 2;
    #[inline(always)]
    unsafe fn eq<V: Vector>(a: V, b: V) -> V {
        unsafe { a.eq16(b) }
    }
    #[inline(always)]
    unsafe fn splat<V: Vector>(x: Self) -> V {
        unsafe { V::splat16(x) }
    }
}

type Wu = wchar_t;

/// Wide character equal to `c`, or (with `NUL`) equal to 0.
#[derive(Clone, Copy)]
pub(crate) struct WEq<const NUL: bool> {
    pub p: *const u8,
    pub c: wchar_t,
}
impl<const NUL: bool> Scan for WEq<NUL> {
    const UNIT: usize = <Wu as WideUnit>::SIZE;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        unsafe {
            let m = <Wu as WideUnit>::eq(x, <Wu as WideUnit>::splat::<V>(self.c));
            if NUL {
                m.or(<Wu as WideUnit>::eq(x, V::splat8(0)))
            } else {
                m
            }
        }
    }
}

/// Wide characters that differ, or (with `NUL`) are 0 in `a`.
#[derive(Clone, Copy)]
pub(crate) struct WMismatch<const NUL: bool> {
    pub a: *const u8,
    pub b: *const u8,
}
impl<const NUL: bool> Scan for WMismatch<NUL> {
    const UNIT: usize = <Wu as WideUnit>::SIZE;
    two_inputs!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, y: V) -> V {
        unsafe {
            let ne = <Wu as WideUnit>::eq(x, y).eq8(V::splat8(0));
            if NUL {
                ne.or(<Wu as WideUnit>::eq(x, V::splat8(0)))
            } else {
                ne
            }
        }
    }
}

/// Last wide character equal to `c` before the first 0.
#[derive(Clone, Copy)]
pub(crate) struct WLastEq {
    pub p: *const u8,
    pub c: wchar_t,
}
impl Pair for WLastEq {
    const UNIT: usize = <Wu as WideUnit>::SIZE;
    #[inline(always)]
    fn a(self) -> *const u8 {
        self.p
    }
    #[inline(always)]
    unsafe fn split<V: Vector>(self, x: V) -> (V, V) {
        unsafe {
            let m = <Wu as WideUnit>::eq(x, <Wu as WideUnit>::splat::<V>(self.c));
            (m, <Wu as WideUnit>::eq(x, V::splat8(0)))
        }
    }
}
