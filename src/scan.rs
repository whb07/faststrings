//! Width-generic scanning engine.
//!
//! A [`Scan`] says which elements match, given same-offset blocks of one or
//! two inputs. [`first`] and [`last`] drive it over a byte range:
//!
//! - below 16 bytes: pure GPR/SWAR for common predicates (zero SIMD regs),
//!   128-bit pair loads for the general fallback;
//! - 16..32 bytes (AVX2): two 128-bit XMM checks (no `vinserti128`, no YMM);
//! - 32 bytes and above: branch-light unrolled paths up to `9 * V::BYTES`
//!   (288 bytes on AVX2; 144 bytes on AArch64 NEON via unpaired `umaxp` trees),
//!   and an immediate first-vector check followed by an aligned 8-vector
//!   unrolled hot loop above that (32B-aligned on AVX2 and AArch64 NEON).
//!
//! On AArch64 a short call costs about as many cycles as it has taken
//! branches, so the one-input driver keeps each size class behind a single
//! taken branch (see `first_one_input`) and the classes themselves are
//! branch-free where the expected outcome allows.
//!
//! Every C function that searches or compares (memchr, strlen, strchr,
//! memcmp, strcmp, strcasecmp, strspn, wcslen, wcscmp, ...) is one small
//! `Scan` plugged into these drivers. Offsets and lengths are in bytes; wide
//! scans use `UNIT > 1` and only see offsets that are multiples of `UNIT`.

#[cfg(target_arch = "aarch64")]
use crate::arch::opaque_usize;
use crate::types::wchar_t;
use crate::vector::{Mask, V128, Vector, all_ones_opaque, any_nonzero_opaque};

// ---------------------------------------------------------------------------
// SWAR helpers (little-endian x86_64 / aarch64)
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
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_zero_exact64(x: u64) -> u64 {
    let m = 0x7f7f_7f7f_7f7f_7f7f_u64;
    !(((x & m).wrapping_add(m)) | x | m)
}

#[inline(always)]
#[cfg(target_arch = "x86_64")]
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
    /// Whether short/medium inputs almost always find a match (e.g. C-string
    /// NUL/char scans), so speculative 8-vector lookahead that re-scans on hit
    /// should be avoided in favor of 4-vector blocks.
    #[cfg(target_arch = "aarch64")]
    const HIT_LIKELY: bool = false;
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

    /// Matches in the vector at byte `i + OFF` loaded via unpaired `ldr q` so
    /// unaligned scans never emit page-straddling `ldp q, q` instructions.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn block_off<V: Vector, const OFF: usize>(self, base: usize) -> V {
        // SAFETY: the caller guarantees `V::BYTES` readable bytes at `base + OFF`.
        unsafe {
            let x = V::load_off::<OFF>(self.a().add(base));
            let y = if Self::TWO {
                V::load_off::<OFF>(self.b().add(base))
            } else {
                x
            };
            self.test(x, y)
        }
    }

    /// Match bitmask at byte `i`.
    #[inline(always)]
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        // SAFETY: forwarded from the caller.
        unsafe { self.block::<V>(i).mask() }
    }

    /// First match in the two consecutive vectors `[i, i + 2 * V::BYTES)`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn first2<V: Vector>(self, i: usize) -> Option<usize> {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = self.block_mask::<V>(i).to_u64() | (self.block_mask::<V>(i + w).to_u64()) << w;
            (m != 0).then(|| i + m.trailing_zeros() as usize)
        }
    }

    /// Last match in the two consecutive vectors `[i, i + 2 * V::BYTES)`.
    #[inline(always)]
    unsafe fn last2<V: Vector>(self, i: usize) -> Option<usize> {
        let w = V::BYTES;
        let u = Self::UNIT;
        // SAFETY: forwarded from the caller.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            {
                let m =
                    self.block_mask::<V>(i).to_u64() | (self.block_mask::<V>(i + w).to_u64()) << w;
                (m != 0).then(|| i + high64(m, u))
            }
            #[cfg(target_arch = "aarch64")]
            {
                let m1 = self.block_mask::<V>(i + w);
                if !m1.is_zero() {
                    return Some(i + w + m1.last_elem(u));
                }
                let m0 = self.block_mask::<V>(i);
                (!m0.is_zero()).then(|| i + m0.last_elem(u))
            }
        }
    }

    /// First match in `[0, n)` for `n < 16`.
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = small_mask_lt16(self, n);
            (!m.is_zero()).then(|| m.first_byte())
        }
    }

    /// Last match in `[0, n)` for `n < 16`.
    #[inline(always)]
    unsafe fn small_last(self, n: usize) -> Option<usize> {
        // SAFETY: forwarded from the caller.
        unsafe {
            let m = small_mask_lt16(self, n);
            (!m.is_zero()).then(|| m.last_elem(Self::UNIT))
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
        unsafe { self.or4::<V>(i).any_nonzero() }
    }

    /// Compresses 4 consecutive 16-byte blocks starting at `base` (loaded via
    /// unpaired `ldr q`) into a 64-bit quad mask (16 bits per vector).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad_mask_at<V: Vector>(self, base: usize) -> u64 {
        unsafe {
            let c0 = self.block_off::<V, 0>(base);
            let c1 = self.block_off::<V, 16>(base);
            let c2 = self.block_off::<V, 32>(base);
            let c3 = self.block_off::<V, 48>(base);
            c0.quad_mask(c1, c2, c3)
        }
    }

    /// Quad mask (16 bits per vector) of the blocks at `16`, `o1`, `tail`
    /// and `tail + 16`.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad_mask_spread<V: Vector>(self, o1: usize, tail: usize) -> u64 {
        unsafe {
            let c0 = self.block_off::<V, 16>(0);
            let c1 = self.block_off::<V, 0>(o1);
            let c2 = self.block_off::<V, 0>(tail);
            let c3 = self.block_off::<V, 16>(tail);
            c0.quad_mask(c1, c2, c3)
        }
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
// Sub-vector loads (128-bit baseline on both x86_64 and aarch64)
// ---------------------------------------------------------------------------

/// Bytes `[0, 8)` and `[n - 8, n)` of `p` in one vector (`8 <= n < 16`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pair8(p: *const u8, n: usize) -> V128 {
    use core::arch::x86_64::*;
    unsafe {
        _mm_unpacklo_epi64(
            _mm_loadl_epi64(p.cast()),
            _mm_loadl_epi64(p.add(n - 8).cast()),
        )
    }
}

/// Bytes `[0, 8)` and `[n - 8, n)` of `p` in one vector (`8 <= n < 16`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn pair8(p: *const u8, n: usize) -> V128 {
    use core::arch::aarch64::*;
    unsafe { vcombine_u8(vld1_u8(p), vld1_u8(p.add(n - 8))) }
}

/// Bytes `[0, 4)` and `[n - 4, n)` of `p` in lanes 0..8 (`4 <= n < 8`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pair4(p: *const u8, n: usize) -> V128 {
    use core::arch::x86_64::*;
    unsafe {
        let lo = core::ptr::read_unaligned(p.cast::<i32>());
        let hi = core::ptr::read_unaligned(p.add(n - 4).cast::<i32>());
        _mm_unpacklo_epi32(_mm_cvtsi32_si128(lo), _mm_cvtsi32_si128(hi))
    }
}

/// Bytes `[0, 4)` and `[n - 4, n)` of `p` in lanes 0..8 (`4 <= n < 8`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn pair4(p: *const u8, n: usize) -> V128 {
    use core::arch::aarch64::*;
    unsafe {
        let lo = core::ptr::read_unaligned(p.cast::<u32>());
        let hi = core::ptr::read_unaligned(p.add(n - 4).cast::<u32>());
        let v = vsetq_lane_u32(lo, vdupq_n_u32(0), 0);
        vreinterpretq_u8_u32(vsetq_lane_u32(hi, v, 1))
    }
}

/// Bytes `[0, 2)` and `[n - 2, n)` of `p` in lanes 0..4 (`2 <= n < 4`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pair2(p: *const u8, n: usize) -> V128 {
    use core::arch::x86_64::*;
    unsafe {
        let lo = core::ptr::read_unaligned(p.cast::<u16>()) as i32;
        let hi = core::ptr::read_unaligned(p.add(n - 2).cast::<u16>()) as i32;
        _mm_cvtsi32_si128(lo | hi << 16)
    }
}

/// Bytes `[0, 2)` and `[n - 2, n)` of `p` in lanes 0..4 (`2 <= n < 4`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pair2(p: *const u8, n: usize) -> V128 {
    use core::arch::aarch64::*;
    unsafe {
        let lo = core::ptr::read_unaligned(p.cast::<u16>()) as u32;
        let hi = core::ptr::read_unaligned(p.add(n - 2).cast::<u16>()) as u32;
        vreinterpretq_u8_u32(vsetq_lane_u32(lo | (hi << 16), vdupq_n_u32(0), 0))
    }
}

/// The byte at `p` in lane 0 (zeros elsewhere).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn one(p: *const u8) -> V128 {
    use core::arch::x86_64::*;
    unsafe { _mm_cvtsi32_si128(*p as i32) }
}

/// The byte at `p` in lane 0 (zeros elsewhere).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn one(p: *const u8) -> V128 {
    use core::arch::aarch64::*;
    unsafe { vsetq_lane_u8(*p, vdupq_n_u8(0), 0) }
}

/// First match of a one-input byte scan over `4 <= n < 16` bytes, with no
/// branch inside either size class: both overlapping words are tested in a
/// single vector and the lane index is mapped back to a position.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn small_pairs<S: Scan>(s: S, n: usize) -> Option<usize> {
    debug_assert!((4..16).contains(&n) && !S::TWO && S::UNIT == 1);
    // SAFETY: every load lies inside [0, n).
    unsafe {
        let p = s.a();
        let pos = if n >= 8 {
            // Lanes 0..8 are `[0, 8)` and lanes 8..16 are `[n - 8, n)`; a
            // miss reads as lane 16, i.e. `16 + n - 16`.
            let x = pair8(p, n);
            let i = s.test(x, x).mask().first_byte();
            if i < 8 { i } else { i + n - 16 }
        } else {
            // Lanes 0..4 are `[0, 4)` and lanes 4..8 are `[n - 4, n)`; the
            // sentinel bit makes a miss read as lane 8, i.e. `n`.
            let x = pair4(p, n);
            let i = (s.test(x, x).mask() | 1 << 32).first_byte();
            if i < 4 { i } else { i + n - 8 }
        };
        (pos != n).then_some(pos)
    }
}

/// Byte-position match mask of a scan over `n < 16` bytes (general fallback).
#[inline(always)]
unsafe fn small_mask_lt16<S: Scan>(s: S, n: usize) -> <V128 as Vector>::Mask {
    debug_assert!(n < 16);
    // SAFETY: every load lies inside [0, n) of each input.
    unsafe {
        let (a, b) = (s.a(), s.b());
        if n >= 8 {
            let x = pair8(a, n);
            let y = if S::TWO { pair8(b, n) } else { x };
            return s.test(x, y).mask().pair_positions(n, 8);
        }
        if n >= 4 {
            let x = pair4(a, n);
            let y = if S::TWO { pair4(b, n) } else { x };
            return s.test(x, y).mask().low_bytes(8).pair_positions(n, 4);
        }
        if n >= 2 {
            let x = pair2(a, n);
            let y = if S::TWO { pair2(b, n) } else { x };
            return s.test(x, y).mask().low_bytes(4).pair_positions(n, 2);
        }
        if n == 1 {
            let x = one(a);
            let y = if S::TWO { one(b) } else { x };
            return s.test(x, y).mask().low_bytes(1);
        }
        <V128 as Vector>::Mask::ZERO
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn high64(mask: u64, unit: usize) -> usize {
    63 - mask.leading_zeros() as usize - (unit - 1)
}

// ---------------------------------------------------------------------------
// Drivers
// ---------------------------------------------------------------------------

/// Loads the `LANE`-th vector from `p` (`p.add(LANE * V::BYTES)`), emitting an
/// unpaired `ldr q` on AArch64 so unaligned secondary inputs (`b`) cannot be
/// combined by LLVM into page-straddling `ldp q, q`.
#[inline(always)]
unsafe fn load_unpaired<V: Vector, const LANE: usize>(p: *const u8) -> V {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match LANE {
            0 => V::load_off::<0>(p),
            1 => V::load_off::<16>(p),
            2 => V::load_off::<32>(p),
            3 => V::load_off::<48>(p),
            _ => V::load(p.add(LANE * V::BYTES)),
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        V::load(p.add(LANE * V::BYTES))
    }
}

/// Long reverse scans (`last`) on x86-64 switch to `2 * V::BYTES`-aligned loads.
#[cfg(target_arch = "x86_64")]
const ALIGN_MIN: usize = 512;

/// Finds the first match inside `[base, base + 32)` on AArch64 using one
/// `umaxp` + `shrn` + `fmov` and unpaired `ldr q` loads so unaligned scans
/// never emit page-straddling `ldp q, q`. Resolves via `block_mask` on hit so
/// LLVM cannot speculate extra `shrn`+`fmov` crossings onto the miss path.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn first2_umaxp<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    unsafe {
        let c0 = s.block_off::<V, 0>(base);
        let c1 = s.block_off::<V, 16>(base);
        let m = c0.pair_mask(c1);
        if m == 0 {
            return None;
        }
        let off = base + if (m as u32) != 0 { 0 } else { 16 };
        Some(off + s.block_mask::<V>(off).first_byte())
    }
}

/// First match in `[16, n)` for `48 <= n <= 80`, with no branch on `n`: four
/// blocks at `16`, `32`, `n - 32` and `n - 16` cover the range for every such
/// `n`, and the first block (in that order) with a match always holds the
/// first match: the tail blocks may start before byte 48, but then the
/// blocks at 16 and 32 have already ruled out everything before it.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn first4_spread<V: Vector, S: Scan>(s: S, n: usize) -> Option<usize> {
    unsafe {
        let o1 = 32;
        let tail = n - 32;
        let m = s.quad_mask_spread::<V>(o1, tail);
        if m == 0 {
            return None;
        }
        let k = m.trailing_zeros() >> 4;
        let hi = if k == 2 { tail } else { tail + 16 };
        let lo = if k == 0 { 16 } else { o1 };
        let off = if k < 2 { lo } else { hi };
        // The barrier keeps this epilogue distinct from the other classes',
        // so it is not tail-merged into a shared block behind a jump.
        Some(off + opaque_usize(s.block_mask::<V>(off).first_byte()))
    }
}

/// Finds the first match inside `[base, base + 64)` on AArch64 using one
/// `umaxp`/`uminp` tree + `shrn` + `fmov` and branchless vector selection, with
/// unpaired `ldr q` loads so unaligned scans never emit page-straddling `ldp`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn first4_umaxp<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    unsafe {
        let m = s.quad_mask_at::<V>(base);
        if m == 0 {
            return None;
        }
        Some(resolve_quad::<V, S>(s, base, m))
    }
}

/// Position of the first match given the nonzero quad mask `m` of
/// `[base, base + 64)`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn resolve_quad<V: Vector, S: Scan>(s: S, base: usize, m: u64) -> usize {
    unsafe {
        let vec_idx = (m.trailing_zeros() >> 4) as usize;
        let off = base + (vec_idx << 4);
        off + s.block_mask::<V>(off).first_byte()
    }
}

/// Unpaired 8-vector (128-byte) check covering `[base0, base0+64)` and
/// `[base1, base1+64)` in a single NEON->GPR crossing on AArch64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn first8_unpaired<V: Vector, S: Scan>(s: S, base0: usize, base1: usize) -> Option<usize> {
    unsafe {
        let m0 = s
            .block_off::<V, 0>(base0)
            .or(s.block_off::<V, 16>(base0))
            .or(s.block_off::<V, 32>(base0).or(s.block_off::<V, 48>(base0)));
        let m1 = s
            .block_off::<V, 0>(base1)
            .or(s.block_off::<V, 16>(base1))
            .or(s.block_off::<V, 32>(base1).or(s.block_off::<V, 48>(base1)));
        if !m0.or(m1).any_nonzero() {
            return None;
        }
        if let Some(pos) = first4_umaxp::<V, S>(s, base0) {
            return Some(pos);
        }
        first4_umaxp::<V, S>(s, base1)
    }
}

/// Finds the first match inside the 4-vector group `[base, base + 4 * w)`.
#[inline(always)]
unsafe fn resolve4<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        first4_umaxp::<V, S>(s, base)
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let w = V::BYTES;
        if let Some(pos) = s.first2::<V>(base) {
            return Some(pos);
        }
        s.first2::<V>(base + 2 * w)
    }
}

/// Finds the first match inside the 8-vector group `[base, base + 8 * w)`.
#[inline(always)]
unsafe fn resolve8<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    let w = V::BYTES;
    #[cfg(target_arch = "x86_64")]
    let base = crate::arch::opaque_usize(base);
    // SAFETY: forwarded from the caller.
    unsafe {
        if s.any4::<V>(base) {
            return resolve4::<V, S>(s, base);
        }
        resolve4::<V, S>(s, base + 4 * w)
    }
}

/// Finds the last match inside `[base, base + 64)` on AArch64 using one
/// `umaxp`/`uminp` tree + `shrn` + `fmov` and branchless vector selection, with
/// unpaired `ldr q` loads so unaligned scans never emit page-straddling `ldp`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn last4_umaxp<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    unsafe {
        let m = s.quad_mask_at::<V>(base);
        if m == 0 {
            return None;
        }
        // `m` holds four 16-bit lane summaries in little-endian order
        // (bits 0..16 = vec 0, ..., 48..64 = vec 3).
        let vec_idx = 3 - (m.leading_zeros() >> 4) as usize;
        let off = base + (vec_idx << 4);
        Some(off + s.block_mask::<V>(off).last_elem(S::UNIT))
    }
}

/// Finds the last match inside the 4-vector group `[base, base + 4 * w)`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn resolve4_last<V: Vector, S: Scan>(s: S, base: usize) -> Option<usize> {
    let w = V::BYTES;
    // SAFETY: forwarded from the caller.
    unsafe {
        if let Some(pos) = s.last2::<V>(base + 2 * w) {
            return Some(pos);
        }
        s.last2::<V>(base)
    }
}

/// Match mask (4 bits per byte, byte 0 of the slice in the low nibble) of a
/// one-input byte scan over `1 <= n < 16` bytes, from ONE 16-byte load.
///
/// The load covers the slice but extends past it: forwards when the 16 bytes
/// at the start stay inside the 4 KiB page, otherwise backwards from the end
/// of the slice (which then stays inside the page too). The extra bytes are
/// masked off. This is the page-safe over-read every libc uses; it goes
/// through an inline-asm load so the compiler never reasons about it.
/// Whether the 16 bytes at `p` lie inside one 4 KiB page, so that loading
/// them cannot fault when at least the first byte is readable.
#[cfg(all(target_arch = "aarch64", not(feature = "strict-bounds"), not(miri)))]
#[inline(always)]
pub(crate) fn page_has_16(p: *const u8) -> bool {
    (p as usize & 4095) <= 4096 - 16
}

/// Mask keeping the low `n` byte lanes (`1 <= n < 16`).
#[cfg(all(target_arch = "aarch64", not(feature = "strict-bounds"), not(miri)))]
#[inline(always)]
pub(crate) fn low_lanes(n: usize) -> u64 {
    u64::MAX >> (64 - 4 * n)
}

#[cfg(all(target_arch = "aarch64", not(feature = "strict-bounds"), not(miri)))]
#[inline(always)]
pub(crate) unsafe fn overread_mask<S: Scan>(s: S, n: usize) -> u64 {
    debug_assert!((1..16).contains(&n) && !S::TWO && S::UNIT == 1);
    // SAFETY: both loads stay inside the page(s) the slice occupies.
    unsafe {
        let p = s.a();
        if (p as usize & 4095) <= 4096 - 16 {
            let v = crate::arch::load_q_off::<0>(p);
            s.test::<V128>(v, v).mask() & (u64::MAX >> (64 - 4 * n))
        } else {
            crate::arch::out_of_line();
            let v = crate::arch::load_q_off::<0>(p.wrapping_sub(16 - n));
            s.test::<V128>(v, v).mask() >> (4 * (16 - n))
        }
    }
}

/// [`first`] for one-input scans on AArch64.
///
/// Laid out so that every size class is reached with at most one taken
/// branch: the classes sit out of line behind a fall-through chain of
/// length tests, and inside a class the expected outcome falls through.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn first_one_input<V: Vector, S: Scan>(s: S, n: usize) -> Option<usize> {
    // SAFETY: every block lies inside [0, n).
    unsafe {
        use crate::arch::out_of_line;
        // Each size class below 16 bytes is reached with one taken branch
        // from this fall-through chain (`small_first` is specialized per
        // call site by the range of `n`).
        #[cfg(all(not(feature = "strict-bounds"), not(miri)))]
        if S::UNIT == 1 && n < 16 {
            out_of_line();
            if n == 0 {
                return None;
            }
            let m = overread_mask(s, n);
            return (m != 0).then(|| m.first_byte());
        }
        if S::UNIT == 1 {
            if n < 4 {
                out_of_line();
                return s.small_first(n);
            }
            if n < 8 {
                out_of_line();
                return s.small_first(n);
            }
            if n < 16 {
                out_of_line();
                return s.small_first(n);
            }
        } else if n < 16 {
            return s.small_first(n);
        }
        // Check `[0..16)` first so early hits on any size (16B..1MiB) exit
        // without walking length-class branches.
        let m = s.block_mask::<V>(0);
        if !m.is_zero() {
            out_of_line();
            return Some(m.first_byte());
        }
        first_after_block0::<V, S>(s, n)
    }
}

/// [`first_one_input`] for `n >= 16` once `[0, 16)` is known to hold no
/// match.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn first_after_block0<V: Vector, S: Scan>(s: S, n: usize) -> Option<usize> {
    // SAFETY: every block lies inside [0, n).
    unsafe {
        use crate::arch::out_of_line;
        if n <= 32 {
            out_of_line();
            // `first_byte` of an empty mask is 16, so a miss lands on `n`.
            let m = s.block_mask::<V>(n - 16);
            let pos = n - 16 + m.first_byte();
            return (pos != n).then_some(pos);
        }
        if n <= 48 {
            out_of_line();
            return first2_umaxp::<V, S>(s, n - 32);
        }
        if n <= 80 {
            out_of_line();
            return first4_spread::<V, S>(s, n);
        }
        if n <= 272 {
            if S::HIT_LIKELY {
                // Sequential 64-byte checks from the front (the hit is
                // expected in the last one), entered so that every class
                // takes at most one branch.
                macro_rules! check4 {
                    ($base:expr) => {
                        let m = s.quad_mask_at::<V>($base);
                        if m != 0 {
                            out_of_line();
                            return Some(resolve_quad::<V, S>(s, $base, m));
                        }
                    };
                }
                check4!(16);
                if n > 144 {
                    check4!(80);
                    if n > 208 {
                        check4!(144);
                    }
                }
                return first4_umaxp::<V, S>(s, n - 64);
            }
            if n <= 144 {
                return first8_unpaired::<V, S>(s, 16, n - 64);
            }
            if let Some(pos) = first8_unpaired::<V, S>(s, 16, 80) {
                return Some(pos);
            }
            return first8_unpaired::<V, S>(s, n - 128, n - 64);
        }
        // Long inputs: `[0..16)` already checked; check `[16..32)` too so we
        // can align to 32 bytes (every `ldp q, q` in the 128B loop stays
        // inside a single 32B/64B/4K block and never triggers a page split).
        let m1 = s.block_mask::<V>(16);
        if !m1.is_zero() {
            return Some(16 + m1.first_byte());
        }
        let mut i = (32 - (s.a() as usize & 31)) & !(S::UNIT - 1);
        let last8 = n - 128;
        while i <= last8 {
            if s.any8::<V>(i) {
                return resolve8::<V, S>(s, i);
            }
            i += 128;
        }
        if i + 64 <= n {
            if let Some(pos) = first4_umaxp::<V, S>(s, i) {
                return Some(pos);
            }
            i += 64;
        }
        if i < n {
            return first4_umaxp::<V, S>(s, n - 64);
        }
        None
    }
}

/// [`first`] for two-input scans (comparisons) on AArch64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn first_two_inputs<V: Vector, S: Scan>(s: S, n: usize) -> Option<usize> {
    // SAFETY: every block lies inside [0, n).
    unsafe {
        if n < 16 {
            return s.small_first(n);
        }
        // Check `[0..16)` immediately after a single branch so early hits on
        // any size (16B..1MiB) exit without walking length-class branches.
        let m = s.block_mask::<V>(0);
        if !m.is_zero() {
            return Some(m.first_byte());
        }
        if n <= 32 {
            let m = s.block_mask::<V>(n - 16);
            return (!m.is_zero()).then(|| n - 16 + m.first_byte());
        }
        if n <= 48 {
            return first2_umaxp::<V, S>(s, n - 32);
        }
        if n < 64 {
            if let Some(pos) = first2_umaxp::<V, S>(s, 16) {
                return Some(pos);
            }
            let m = s.block_mask::<V>(n - 16);
            return (!m.is_zero()).then(|| n - 16 + m.first_byte());
        }
        if n <= 80 {
            return first4_umaxp::<V, S>(s, n - 64);
        }
        if S::HIT_LIKELY {
            if n <= 144 {
                if let Some(pos) = first4_umaxp::<V, S>(s, 16) {
                    return Some(pos);
                }
                return first4_umaxp::<V, S>(s, n - 64);
            }
        } else {
            if n <= 144 {
                return first8_unpaired::<V, S>(s, 16, n - 64);
            }
            if n <= 208 {
                if let Some(pos) = first8_unpaired::<V, S>(s, 16, 80) {
                    return Some(pos);
                }
                return first4_umaxp::<V, S>(s, n - 64);
            }
            if n <= 272 {
                if let Some(pos) = first8_unpaired::<V, S>(s, 16, 80) {
                    return Some(pos);
                }
                return first8_unpaired::<V, S>(s, n - 128, n - 64);
            }
        }
        // Long inputs: `[0..16)` already checked; check `[16..32)` too so we
        // can align to 32 bytes (every `ldp q, q` in the 128B loop stays
        // inside a single 32B/64B/4K block and never triggers a page split).
        let m1 = s.block_mask::<V>(16);
        if !m1.is_zero() {
            return Some(16 + m1.first_byte());
        }
        let mut i = (32 - (s.a() as usize & 31)) & !(S::UNIT - 1);
        let last8 = n - 128;
        while i <= last8 {
            if s.any8::<V>(i) {
                return resolve8::<V, S>(s, i);
            }
            i += 128;
        }
        if i + 64 <= n {
            if let Some(pos) = first4_umaxp::<V, S>(s, i) {
                return Some(pos);
            }
            i += 64;
        }
        if i < n {
            return first4_umaxp::<V, S>(s, n - 64);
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
    // SAFETY: every block lies inside [0, n).
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if S::TWO {
            first_two_inputs::<V, S>(s, n)
        } else {
            first_one_input::<V, S>(s, n)
        }
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let w = V::BYTES;
        if n < w {
            if V::BYTES == 32 && n >= 16 {
                let m = s.block_mask::<V128>(0);
                if !m.is_zero() {
                    return Some(m.first_byte());
                }
                let m = s.block_mask::<V128>(n - 16);
                return (!m.is_zero()).then(|| n - 16 + m.first_byte());
            }
            return s.small_first(n);
        }
        if n <= 2 * w {
            let m = s.block_mask::<V>(0);
            if m.is_zero() {
                let m = s.block_mask::<V>(n - w);
                return (!m.is_zero()).then(|| n - w + m.first_byte());
            }
            return Some(m.first_byte());
        }
        if n <= 9 * w {
            if n < 4 * w {
                let m = s.block_mask::<V>(0);
                if !m.is_zero() {
                    return Some(m.first_byte());
                }
                let m = s.block_mask::<V>(w);
                if !m.is_zero() {
                    return Some(w + m.first_byte());
                }
                if n <= 3 * w {
                    let m = s.block_mask::<V>(n - w);
                    return (!m.is_zero()).then(|| n - w + m.first_byte());
                }
                return s.first2::<V>(n - 2 * w);
            }
            if n < 8 * w {
                if s.any4::<V>(0) {
                    return resolve4::<V, S>(s, crate::arch::opaque_usize(0));
                }
                if n <= 5 * w {
                    if n > 4 * w {
                        let m = s.block_mask::<V>(n - w);
                        return (!m.is_zero()).then(|| n - w + m.first_byte());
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
                return (!m.is_zero()).then(|| n - w + m.first_byte());
            }
            return None;
        }
        // Long inputs (`n > 9 * w`): check `[0..w)` immediately for early
        // exits, then advance to the next `w`-byte boundary (never splitting
        // a 64 B cache line) and stream 8-vector chunks.
        let m = s.block_mask::<V>(0);
        if !m.is_zero() {
            return Some(m.first_byte());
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
                if !m.is_zero() {
                    return Some(n - w + m.first_byte());
                }
            } else if rem <= 2 * w {
                let m = s.block_mask::<V>(i);
                if !m.is_zero() {
                    return Some(i + m.first_byte());
                }
                let m = s.block_mask::<V>(n - w);
                if !m.is_zero() {
                    return Some(n - w + m.first_byte());
                }
            } else {
                if let Some(pos) = s.first2::<V>(i) {
                    return Some(pos);
                }
                if rem <= 3 * w {
                    let m = s.block_mask::<V>(n - w);
                    if !m.is_zero() {
                        return Some(n - w + m.first_byte());
                    }
                } else {
                    return s.first2::<V>(n - 2 * w);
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
        // As in `first_one_input`: each class below 16 bytes sits out of
        // line behind one taken branch and 16 bytes and up fall through.
        #[cfg(all(target_arch = "aarch64", not(feature = "strict-bounds"), not(miri)))]
        if u == 1 && !S::TWO && n < 16 {
            crate::arch::out_of_line();
            if n == 0 {
                return None;
            }
            let m = overread_mask(s, n);
            return (m != 0).then(|| m.last_elem(1));
        }
        #[cfg(target_arch = "aarch64")]
        if u == 1 {
            use crate::arch::out_of_line;
            if n < 4 {
                out_of_line();
                return s.small_last(n);
            }
            if n < 8 {
                out_of_line();
                return s.small_last(n);
            }
            if n < 16 {
                out_of_line();
                return s.small_last(n);
            }
        }
        if n < w {
            if V::BYTES == 32 && n >= 16 {
                let m = s.block_mask::<V128>(n - 16);
                if !m.is_zero() {
                    return Some(n - 16 + m.last_elem(u));
                }
                let m = s.block_mask::<V128>(0);
                return (!m.is_zero()).then(|| m.last_elem(u));
            }
            return s.small_last(n);
        }
        let m = s.block_mask::<V>(n - w);
        if !m.is_zero() {
            return Some(n - w + m.last_elem(u));
        }
        if n <= 2 * w {
            let m = s.block_mask::<V>(0);
            return (!m.is_zero()).then(|| m.last_elem(u));
        }
        if n <= 4 * w {
            let m = s.block_mask::<V>(n - 2 * w);
            if !m.is_zero() {
                return Some(n - 2 * w + m.last_elem(u));
            }
            return s.last2::<V>(0);
        }
        if n <= 8 * w {
            let hi = n - 4 * w;
            #[cfg(target_arch = "aarch64")]
            {
                if let Some(pos) = last4_umaxp::<V, S>(s, hi) {
                    return Some(pos);
                }
                return last4_umaxp::<V, S>(s, 0);
            }
            #[cfg(target_arch = "x86_64")]
            {
                if s.any4::<V>(hi) {
                    return resolve4_last::<V, S>(s, crate::arch::opaque_usize(hi));
                }
                if s.any4::<V>(0) {
                    return resolve4_last::<V, S>(s, crate::arch::opaque_usize(0));
                }
                return None;
            }
        }
        #[cfg(target_arch = "aarch64")]
        let mut i = {
            // `[n - 16 .. n)` already checked; check `[n - 32 .. n - 16)` and
            // align `s.a() + i` down to a 32-byte boundary so every `ldp q, q`
            // in the 128B reverse loop is 32B-aligned.
            let m = s.block_mask::<V>(n - 2 * w);
            if !m.is_zero() {
                return Some(n - 2 * w + m.last_elem(u));
            }
            (n - ((s.a() as usize + n) & (2 * w - 1))) & !(u - 1)
        };
        #[cfg(target_arch = "x86_64")]
        let mut i = {
            let mut i = n - w;
            if n >= ALIGN_MIN {
                // End the reverse loop on a 2w-byte boundary.
                let m = s.block_mask::<V>(n - 2 * w);
                if !m.is_zero() {
                    return Some(n - 2 * w + m.last_elem(u));
                }
                i = (n - ((s.a() as usize + n) & (2 * w - 1))) & !(u - 1);
            }
            i
        };
        while i >= 8 * w {
            let base = i - 8 * w;
            if s.any8::<V>(base) {
                #[cfg(target_arch = "aarch64")]
                {
                    if let Some(pos) = last4_umaxp::<V, S>(s, base + 4 * w) {
                        return Some(pos);
                    }
                    return last4_umaxp::<V, S>(s, base);
                }
                #[cfg(target_arch = "x86_64")]
                {
                    let base = crate::arch::opaque_usize(base);
                    if s.any4::<V>(base + 4 * w) {
                        return resolve4_last::<V, S>(s, base + 4 * w);
                    }
                    return resolve4_last::<V, S>(s, base);
                }
            }
            i -= 8 * w;
        }
        if i > 4 * w {
            let base = i - 4 * w;
            #[cfg(target_arch = "aarch64")]
            if let Some(pos) = last4_umaxp::<V, S>(s, base) {
                return Some(pos);
            }
            #[cfg(target_arch = "x86_64")]
            if s.any4::<V>(base) {
                return resolve4_last::<V, S>(s, crate::arch::opaque_usize(base));
            }
        }
        if i > 0 {
            #[cfg(target_arch = "aarch64")]
            return last4_umaxp::<V, S>(s, 0);
            #[cfg(target_arch = "x86_64")]
            if s.any4::<V>(0) {
                return resolve4_last::<V, S>(s, crate::arch::opaque_usize(0));
            }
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
    #[cfg(target_arch = "aarch64")]
    const HIT_LIKELY: bool = true;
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
        unsafe { self.min4::<V>(i).has_zero_u8() }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad_mask_at<V: Vector>(self, base: usize) -> u64 {
        use core::arch::aarch64::*;
        unsafe {
            let p = self.p.add(base);
            let p0 = vpminq_u8(
                crate::arch::load_q_off::<0>(p),
                crate::arch::load_q_off::<16>(p),
            );
            let p1 = vpminq_u8(
                crate::arch::load_q_off::<32>(p),
                crate::arch::load_q_off::<48>(p),
            );
            vceqzq_u8(vpminq_u8(p0, p1)).mask()
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad_mask_spread<V: Vector>(self, o1: usize, tail: usize) -> u64 {
        use core::arch::aarch64::*;
        unsafe {
            let p = self.p;
            let p0 = vpminq_u8(
                crate::arch::load_q_off::<16>(p),
                crate::arch::load_q_off::<0>(p.add(o1)),
            );
            let p1 = vpminq_u8(
                crate::arch::load_q_off::<0>(p.add(tail)),
                crate::arch::load_q_off::<16>(p.add(tail)),
            );
            vceqzq_u8(vpminq_u8(p0, p1)).mask()
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            self.min4::<V>(i)
                .min_u8(self.min4::<V>(i + 4 * w))
                .has_zero_u8()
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
        // Branch-free within each size class (two overlapping words, or
        // three bytes below 4).
        #[cfg(target_arch = "aarch64")]
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 4 {
                return small_pairs(self, n);
            }
            if n == 0 {
                return None;
            }
            let (mid, end) = (n >> 1, n - 1);
            let (h0, h1, h2) = (*p == c, *p.add(mid) == c, *p.add(end) == c);
            let late = if h1 { mid } else { end };
            (h0 | h1 | h2).then_some(if h0 { 0 } else { late })
        }
        #[cfg(target_arch = "x86_64")]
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
            let mid = n >> 1;
            if *p.add(mid) == c {
                return Some(mid);
            }
            if *p.add(n - 1) == c {
                return Some(n - 1);
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn small_last(self, n: usize) -> Option<usize> {
        let (p, c) = (self.p, self.c);
        // One vector test per size class (see `small_pairs`), so varying
        // small sizes leave few branches to mispredict.
        #[cfg(target_arch = "aarch64")]
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                let x = pair8(p, n);
                let m = self.test(x, x).mask();
                let i = (m | 1).last_elem(1);
                return (m != 0).then_some(if i >= 8 { i + n - 16 } else { i });
            }
            if n >= 4 {
                let x = pair4(p, n);
                let m = self.test(x, x).mask().low_bytes(8);
                let i = (m | 1).last_elem(1);
                return (m != 0).then_some(if i >= 4 { i + n - 8 } else { i });
            }
            if n == 0 {
                return None;
            }
            let (mid, end) = (n >> 1, n - 1);
            let (h0, h1, h2) = (*p == c, *p.add(mid) == c, *p.add(end) == c);
            let early = if h1 { mid } else { 0 };
            (h0 | h1 | h2).then_some(if h2 { end } else { early })
        }
        #[cfg(target_arch = "x86_64")]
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
            a.or(b).or(c.or(d)).any_nonzero()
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
    #[cfg(target_arch = "aarch64")]
    const HIT_LIKELY: bool = true;
    one_input!();
    #[inline(always)]
    unsafe fn test<V: Vector>(self, x: V, _: V) -> V {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            x.eq_or_nul(V::splat8(self.c))
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x.eq8(V::splat8(self.c)).or(x.eq8(V::splat8(0)))
        }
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
            if n == 0 {
                return None;
            }
            let b0 = *p;
            if b0 == 0 || b0 == c {
                return Some(0);
            }
            let mid = n >> 1;
            let b1 = *p.add(mid);
            if b1 == 0 || b1 == c {
                return Some(mid);
            }
            let b2 = *p.add(n - 1);
            if b2 == 0 || b2 == c {
                return Some(n - 1);
            }
            None
        }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe { self.min4::<V>(i).has_zero_u8() }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad_mask_at<V: Vector>(self, base: usize) -> u64 {
        use crate::arch::load_q_off;
        // SAFETY: forwarded from the caller.
        unsafe {
            let p = self.p.add(base);
            self.quad_min(
                load_q_off::<0>(p),
                load_q_off::<16>(p),
                load_q_off::<32>(p),
                load_q_off::<48>(p),
            )
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn quad_mask_spread<V: Vector>(self, o1: usize, tail: usize) -> u64 {
        use crate::arch::load_q_off;
        // SAFETY: forwarded from the caller.
        unsafe {
            let p = self.p;
            self.quad_min(
                load_q_off::<16>(p),
                load_q_off::<0>(p.add(o1)),
                load_q_off::<0>(p.add(tail)),
                load_q_off::<16>(p.add(tail)),
            )
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            self.min4::<V>(i)
                .min_u8(self.min4::<V>(i + 4 * w))
                .has_zero_u8()
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl EqOrNul {
    /// Quad mask of four blocks: `min(x, x ^ c)` is zero exactly where `x`
    /// is `c` or NUL, so one `cmeq` after the pairwise-min tree serves all.
    #[inline(always)]
    unsafe fn quad_min(self, v0: V128, v1: V128, v2: V128, v3: V128) -> u64 {
        use core::arch::aarch64::*;
        unsafe {
            let vc = vdupq_n_u8(self.c);
            let m0 = vminq_u8(v0, veorq_u8(v0, vc));
            let m1 = vminq_u8(v1, veorq_u8(v1, vc));
            let m2 = vminq_u8(v2, veorq_u8(v2, vc));
            let m3 = vminq_u8(v3, veorq_u8(v3, vc));
            let t = vpminq_u8(vpminq_u8(m0, m1), vpminq_u8(m2, m3));
            vceqzq_u8(t).mask()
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        unsafe {
            self.matched(V::load(self.p.add(i)))
                .mask()
                .invert(V::ALL_MASK)
        }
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
            !ok.all_ones()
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        unsafe {
            in_set4(V::load(self.p.add(i)), self.set)
                .mask()
                .invert(V::ALL_MASK)
        }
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
            !ok.all_ones()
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
                .eq8(load_unpaired::<V, 0>(b))
                .and(V::load(a.add(w)).eq8(load_unpaired::<V, 1>(b)));
            let e1 = V::load(a.add(2 * w))
                .eq8(load_unpaired::<V, 2>(b))
                .and(V::load(a.add(3 * w)).eq8(load_unpaired::<V, 3>(b)));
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        unsafe {
            V::load(self.a.add(i))
                .eq8(V::load(self.b.add(i)))
                .mask()
                .invert(V::ALL_MASK)
        }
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
        unsafe { !self.eq4::<V>(i).all_ones() }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe { !self.eq4::<V>(i).and(self.eq4::<V>(i + 4 * w)).all_ones() }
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
            let eq0 = x0
                .eq8(load_unpaired::<V, 0>(b))
                .and(x1.eq8(load_unpaired::<V, 1>(b)));
            let mn0 = x0.min_u8(x1);
            let x2 = V::load(a.add(2 * w));
            let x3 = V::load(a.add(3 * w));
            let eq = eq0.and(
                x2.eq8(load_unpaired::<V, 2>(b))
                    .and(x3.eq8(load_unpaired::<V, 3>(b))),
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
            let b0 = case_bad_diff(x0, load_unpaired::<V, 0>(b))
                .or(case_bad_diff(x1, load_unpaired::<V, 1>(b)));
            let mn0 = x0.min_u8(x1);
            let x2 = V::load(a.add(2 * w));
            let x3 = V::load(a.add(3 * w));
            let b1 = case_bad_diff(x2, load_unpaired::<V, 2>(b))
                .or(case_bad_diff(x3, load_unpaired::<V, 3>(b)));
            let mn1 = x2.min_u8(x3);
            (b0.or(b1), mn0.min_u8(mn1))
        }
    }
    /// Bitmask of lanes where `x` is NUL or differs from `y` (after optional ASCII folding).
    #[inline(always)]
    pub(crate) unsafe fn mismatch_mask<V: Vector>(x: V, y: V) -> V::Mask {
        unsafe {
            let zero = V::splat8(0);
            let eq = if FOLD {
                case_bad_diff(x, y).eq8(zero)
            } else {
                x.eq8(y)
            };
            x.eq8(zero).andnot(eq).mask().invert(V::ALL_MASK)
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        unsafe { Self::mismatch_mask(V::load(self.a.add(i)), V::load(self.b.add(i))) }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        let (a, b) = (self.a, self.b);
        // SAFETY: reads stay inside [0, n).
        unsafe {
            if n >= 8 {
                let m = Self::mismatch_mask(pair8(a, n), pair8(b, n));
                if !m.is_zero() {
                    let tz = m.first_byte();
                    return Some(if tz < 8 { tz } else { (n - 8) + (tz - 8) });
                }
                return None;
            }
            if n >= 4 {
                if FOLD {
                    let m = Self::mismatch_mask(pair4(a, n), pair4(b, n)).low_bytes(8);
                    if !m.is_zero() {
                        let tz = m.first_byte();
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
            if FOLD {
                let (bad, mn) = self.fold4_fold::<V>(i);
                Self::has_fold_hit(bad, mn)
            } else {
                let (eq, mn) = self.fold4_exact::<V>(i);
                Self::has_exact_hit(eq, mn)
            }
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            if FOLD {
                let (bad0, mn0) = self.fold4_fold::<V>(i);
                let (bad1, mn1) = self.fold4_fold::<V>(i + 4 * w);
                Self::has_fold_hit(bad0.or(bad1), mn0.min_u8(mn1))
            } else {
                let (eq0, mn0) = self.fold4_exact::<V>(i);
                let (eq1, mn1) = self.fold4_exact::<V>(i + 4 * w);
                Self::has_exact_hit(eq0.and(eq1), mn0.min_u8(mn1))
            }
        }
    }
}

impl<const FOLD: bool> StrMismatch<FOLD> {
    #[inline(always)]
    unsafe fn has_exact_hit<V: Vector>(eq: V, mn: V) -> bool {
        unsafe {
            #[cfg(target_arch = "aarch64")]
            {
                eq.min_u8(mn).has_zero_u8()
            }
            #[cfg(target_arch = "x86_64")]
            {
                // `opaque_x86` prevents LLVM from pushing `!= ALL_MASK` back into
                // vector IR and De-Morganing `vpand` into 4x/8x `vpxor` + `vpor`.
                mn.eq8(V::splat8(0)).andnot(eq).mask().opaque_x86() != V::ALL_MASK
            }
        }
    }

    #[inline(always)]
    unsafe fn has_fold_hit<V: Vector>(bad: V, mn: V) -> bool {
        unsafe {
            let zero = V::splat8(0);
            #[cfg(target_arch = "aarch64")]
            {
                mn.eq8(zero).or(bad).any_nonzero()
            }
            #[cfg(target_arch = "x86_64")]
            {
                mn.eq8(zero).andnot(bad.eq8(zero)).mask().opaque_x86() != V::ALL_MASK
            }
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

impl WideUnit for u32 {
    #[inline(always)]
    unsafe fn eq<V: Vector>(a: V, b: V) -> V {
        unsafe { a.eq32(b) }
    }
    #[inline(always)]
    unsafe fn splat<V: Vector>(x: Self) -> V {
        unsafe { V::splat32(x) }
    }
    #[inline(always)]
    fn pattern32(x: Self) -> u32 {
        x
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

/// Zero `wchar_t` scan (`wcslen`/`wcsnlen`), using `min_u32` reductions.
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        // SAFETY: forwarded from the caller.
        unsafe { self.block::<V>(i).mask().opaque_x86() }
    }
    #[inline(always)]
    unsafe fn small_first(self, n: usize) -> Option<usize> {
        unsafe { WEq::<false> { p: self.p, c: 0 }.small_first(n) }
    }
    #[inline(always)]
    unsafe fn any4<V: Vector>(self, i: usize) -> bool {
        // SAFETY: forwarded from the caller.
        unsafe {
            if V::HAS_MIN_U32 && Self::UNIT == 4 {
                self.min4_u32::<V>(i).has_zero_u32()
            } else {
                any_nonzero_opaque(self.or4::<V>(i))
            }
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            if V::HAS_MIN_U32 && Self::UNIT == 4 {
                self.min4_u32::<V>(i)
                    .min_u32(self.min4_u32::<V>(i + 4 * w))
                    .has_zero_u32()
            } else {
                self.any4::<V>(i) || self.any4::<V>(i + 4 * w)
            }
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        // SAFETY: forwarded from the caller.
        unsafe { self.block::<V>(i).mask().opaque_x86() }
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
            if NUL && V::HAS_MIN_U32 && Self::UNIT == 4 {
                self.min4_u32::<V>(i).has_zero_u32()
            } else {
                any_nonzero_opaque(self.or4::<V>(i))
            }
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            if NUL && V::HAS_MIN_U32 && Self::UNIT == 4 {
                self.min4_u32::<V>(i)
                    .min_u32(self.min4_u32::<V>(i + 4 * w))
                    .has_zero_u32()
            } else {
                any_nonzero_opaque(self.or4::<V>(i).or(self.or4::<V>(i + 4 * w)))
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
impl<const NUL: bool> WMismatch<NUL> {
    #[inline(always)]
    unsafe fn eq4<V: Vector>(self, i: usize) -> V {
        let w = V::BYTES;
        unsafe {
            let (a, b) = (self.a.add(i), self.b.add(i));
            let e0 = wide_eq(V::load(a), load_unpaired::<V, 0>(b))
                .and(wide_eq(V::load(a.add(w)), load_unpaired::<V, 1>(b)));
            let e1 = wide_eq(V::load(a.add(2 * w)), load_unpaired::<V, 2>(b))
                .and(wide_eq(V::load(a.add(3 * w)), load_unpaired::<V, 3>(b)));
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
            let eq0 =
                wide_eq(x0, load_unpaired::<V, 0>(b)).and(wide_eq(x1, load_unpaired::<V, 1>(b)));
            let mn0 = x0.min_u32(x1);
            let x2 = V::load(a.add(2 * w));
            let x3 = V::load(a.add(3 * w));
            let eq = eq0.and(
                wide_eq(x2, load_unpaired::<V, 2>(b)).and(wide_eq(x3, load_unpaired::<V, 3>(b))),
            );
            let mn = mn0.min_u32(x2.min_u32(x3));
            (eq, mn)
        }
    }
    #[inline(always)]
    unsafe fn has_hit_u32<V: Vector>(eq: V, mn: V) -> bool {
        unsafe {
            #[cfg(target_arch = "aarch64")]
            {
                eq.min_u32(mn).has_zero_u32()
            }
            #[cfg(target_arch = "x86_64")]
            {
                !all_ones_opaque(wide_eq(mn, V::splat8(0)).andnot(eq))
            }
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
    unsafe fn block_mask<V: Vector>(self, i: usize) -> V::Mask {
        unsafe {
            let x = V::load(self.a.add(i));
            let y = V::load(self.b.add(i));
            let eq = wide_eq(x, y);
            let m = if NUL {
                wide_eq(x, V::splat8(0)).andnot(eq).mask()
            } else {
                eq.mask()
            };
            m.opaque_x86().invert(V::ALL_MASK)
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
                return !all_ones_opaque(self.eq4::<V>(i));
            }
            if V::HAS_MIN_U32 && Self::UNIT == 4 {
                let (eq, mn) = self.fold4_u32::<V>(i);
                return Self::has_hit_u32(eq, mn);
            }
            any_nonzero_opaque(self.or4::<V>(i))
        }
    }
    #[inline(always)]
    unsafe fn any8<V: Vector>(self, i: usize) -> bool {
        let w = V::BYTES;
        // SAFETY: forwarded from the caller.
        unsafe {
            if !NUL {
                return !all_ones_opaque(self.eq4::<V>(i).and(self.eq4::<V>(i + 4 * w)));
            }
            if V::HAS_MIN_U32 && Self::UNIT == 4 {
                let (eq0, mn0) = self.fold4_u32::<V>(i);
                let (eq1, mn1) = self.fold4_u32::<V>(i + 4 * w);
                return Self::has_hit_u32(eq0.and(eq1), mn0.min_u32(mn1));
            }
            self.any4::<V>(i) || self.any4::<V>(i + 4 * w)
        }
    }
}
