//! Width-generic SIMD vector abstraction:
//! - x86-64: `__m128i` (SSE2) and `__m256i` (AVX2), 1-bit-per-byte `u32` mask.
//! - AArch64: `uint8x16_t` (NEON), 4-bit-per-byte `u64` nibble mask (`shrn #4`).
//!
//! Every method is `#[inline(always)]` and only ever instantiated inside a
//! function compiled with the matching target feature (see
//! [`crate::arch::simd_kernel`]), so the intrinsics inline into straight-line
//! vector code.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Baseline 128-bit SIMD register on the current target.
#[cfg(target_arch = "x86_64")]
pub(crate) type V128 = __m128i;
/// Baseline 128-bit SIMD register on the current target.
#[cfg(target_arch = "aarch64")]
pub(crate) type V128 = uint8x16_t;

/// Byte-lane match bitmask produced by [`Vector::mask`].
///
/// - On x86-64 (`u32`): 1 bit per byte (`vpmovmskb` / `pmovmskb`).
/// - On AArch64 (`u64`): 4 bits per byte (`shrn v.8b, v.8h, #4`), where each
///   matching byte has nibble `0xF` and each non-matching byte has `0x0`.
pub(crate) trait Mask: Copy + Eq {
    /// Empty mask (no byte lanes set).
    const ZERO: Self;
    /// Whether no byte lane is set.
    fn is_zero(self) -> bool;
    /// Byte index of the lowest matching lane (`!self.is_zero()`).
    fn first_byte(self) -> usize;
    /// Start byte index of the highest matching `unit`-byte element (`!self.is_zero()`).
    fn last_elem(self, unit: usize) -> usize;
    /// Retains only lanes at or above byte index `from`.
    fn starting_at(self, from: usize) -> Self;
    /// Retains only lanes strictly before the first matching lane in `stop` (`!stop.is_zero()`).
    fn before_first(self, stop: Self) -> Self;
    /// Retains only the low `n` byte lanes (`n` in `1..=8`).
    fn low_bytes(self, n: usize) -> Self;
    /// Maps a pair-load mask (`half` front bytes + `half` back bytes of an
    /// `n`-byte range) to byte positions in `[0, n)`.
    fn pair_positions(self, n: usize, half: usize) -> Self;
    /// Normalizes the mask so [`Mask::clear_first`] clears one byte match at a time.
    fn into_iter_bits(self) -> Self;
    /// Clears the lowest matching lane (after [`Mask::into_iter_bits`]).
    fn clear_first(self) -> Self;
    /// Inverts lanes within `all`.
    fn invert(self, all: Self) -> Self;
    /// Widens the mask to `u64` (used on x86-64 to combine two 32-bit masks).
    #[cfg(target_arch = "x86_64")]
    fn to_u64(self) -> u64;
    /// On x86-64, prevents LLVM lowering `vpmovmskb + test` into `vtestps`;
    /// identity on AArch64.
    fn opaque_x86(self) -> Self;
}

#[cfg(target_arch = "x86_64")]
impl Mask for u32 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }

    #[inline(always)]
    fn first_byte(self) -> usize {
        self.trailing_zeros() as usize
    }

    #[inline(always)]
    fn last_elem(self, unit: usize) -> usize {
        31 - self.leading_zeros() as usize - (unit - 1)
    }

    #[inline(always)]
    fn starting_at(self, from: usize) -> Self {
        if from >= 32 {
            0
        } else {
            self & (u32::MAX << from)
        }
    }

    #[inline(always)]
    fn before_first(self, stop: Self) -> Self {
        self & ((stop & stop.wrapping_neg()) - 1)
    }

    #[inline(always)]
    fn low_bytes(self, n: usize) -> Self {
        self & ((1u32 << n) - 1)
    }

    #[inline(always)]
    fn pair_positions(self, n: usize, half: usize) -> Self {
        (self & ((1u32 << half) - 1)) | ((self >> half) << (n - half))
    }

    #[inline(always)]
    fn into_iter_bits(self) -> Self {
        self
    }

    #[inline(always)]
    fn clear_first(self) -> Self {
        self & (self - 1)
    }

    #[inline(always)]
    fn invert(self, all: Self) -> Self {
        !self & all
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        self as u64
    }

    #[inline(always)]
    fn opaque_x86(self) -> Self {
        crate::arch::opaque_u32(self)
    }
}

#[cfg(target_arch = "aarch64")]
impl Mask for u64 {
    const ZERO: Self = 0;

    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }

    #[inline(always)]
    fn first_byte(self) -> usize {
        (self.trailing_zeros() >> 2) as usize
    }

    #[inline(always)]
    fn last_elem(self, unit: usize) -> usize {
        ((63 - self.leading_zeros() as usize) >> 2) - (unit - 1)
    }

    #[inline(always)]
    fn starting_at(self, from: usize) -> Self {
        if from >= 16 {
            0
        } else {
            self & (u64::MAX << (from * 4))
        }
    }

    #[inline(always)]
    fn before_first(self, stop: Self) -> Self {
        self & ((stop & stop.wrapping_neg()) - 1)
    }

    #[inline(always)]
    fn low_bytes(self, n: usize) -> Self {
        self & ((1u64 << (n * 4)) - 1)
    }

    #[inline(always)]
    fn pair_positions(self, n: usize, half: usize) -> Self {
        let h = half * 4;
        (self & ((1u64 << h) - 1)) | ((self >> h) << ((n - half) * 4))
    }

    #[inline(always)]
    fn into_iter_bits(self) -> Self {
        self & 0x1111_1111_1111_1111
    }

    #[inline(always)]
    fn clear_first(self) -> Self {
        self & (self - 1)
    }

    #[inline(always)]
    fn invert(self, all: Self) -> Self {
        !self & all
    }

    #[inline(always)]
    fn opaque_x86(self) -> Self {
        self
    }
}

/// A SIMD register of `BYTES` bytes.
///
/// # Safety
///
/// Every method is `unsafe`: on x86-64 the `__m256i` impl may only run in a
/// context with AVX2 enabled, and `load`/`store` dereference raw pointers.
/// Every vector passed to [`Vector::mask`] must have each byte lane equal to
/// either `0x00` or `0xFF` (as produced by comparisons and bitwise ops on
/// comparison results).
pub(crate) trait Vector: Copy {
    type Mask: Mask;
    const BYTES: usize;
    /// All-ones byte mask (`0xffff` for SSE2, `0xffff_ffff` for AVX2, `u64::MAX` for NEON).
    const ALL_MASK: Self::Mask;
    /// Whether `min_u32` is supported natively (AVX2 / NEON).
    const HAS_MIN_U32: bool;
    unsafe fn splat8(b: u8) -> Self;
    unsafe fn splat16(x: u16) -> Self;
    unsafe fn splat32(x: u32) -> Self;
    unsafe fn load(p: *const u8) -> Self;
    /// Loads 16 bytes at `p + OFF` without allowing LLVM to pair adjacent
    /// loads into a page-straddling `ldp q, q`.
    #[cfg(target_arch = "aarch64")]
    unsafe fn load_off<const OFF: usize>(p: *const u8) -> Self;
    unsafe fn store(self, p: *mut u8);
    unsafe fn eq8(self, o: Self) -> Self;
    unsafe fn eq16(self, o: Self) -> Self;
    unsafe fn eq32(self, o: Self) -> Self;
    /// Bytewise `self == vc || self == 0` in two NEON instructions (`cmeq` + `cmhs`).
    #[cfg(target_arch = "aarch64")]
    unsafe fn eq_or_nul(self, vc: Self) -> Self;
    unsafe fn gt_i8(self, o: Self) -> Self;
    unsafe fn or(self, o: Self) -> Self;
    unsafe fn and(self, o: Self) -> Self;
    /// `(!self) & o` (`andnps` / `vpandn` / `bic`).
    unsafe fn andnot(self, o: Self) -> Self;
    unsafe fn xor(self, o: Self) -> Self;
    unsafe fn min_u8(self, o: Self) -> Self;
    unsafe fn min_u32(self, o: Self) -> Self;
    unsafe fn sub8(self, o: Self) -> Self;
    /// Byte-lane match mask (requires every byte lane to be `0x00` or `0xFF`).
    unsafe fn mask(self) -> Self::Mask;
    /// Whether any lane in a `0x00`/`0xFF` mask vector is nonzero.
    unsafe fn any_nonzero(self) -> bool;
    /// Whether all lanes in a `0x00`/`0xFF` mask vector are `0xFF`.
    unsafe fn all_ones(self) -> bool;
    /// Whether any byte lane is zero.
    unsafe fn has_zero_u8(self) -> bool;
    /// Whether any 32-bit lane is zero.
    unsafe fn has_zero_u32(self) -> bool;
    /// Compresses two `0x00`/`0xFF` match vectors (32 bytes) into a single
    /// 64-bit mask (low 32 bits = 8 pairs of `self`, high 32 bits = 8 pairs of `b`).
    #[cfg(target_arch = "aarch64")]
    unsafe fn pair_mask(self, b: Self) -> u64;
    /// Compresses four `0x00`/`0xFF` match vectors (64 bytes) into a single
    /// 64-bit mask (16 bits per vector, 4 bits per 4-byte quad).
    #[cfg(target_arch = "aarch64")]
    unsafe fn quad_mask(self, b: Self, c: Self, d: Self) -> u64;
    /// `memcpy` kernel of this width (`n` any size, ranges disjoint).
    unsafe fn copy(d: *mut u8, s: *const u8, n: usize);
    /// `memset` kernel of this width.
    unsafe fn fill(d: *mut u8, c: u8, n: usize);
    /// Fills `n >= Self::BYTES` bytes at `d` with a repeating 32-bit pattern.
    unsafe fn fill_u32(d: *mut u8, pattern32: u32, n: usize);
}

#[cfg(target_arch = "x86_64")]
macro_rules! impl_vector_x86 {
    ($ty:ty, $bytes:expr, $all_mask:expr, $has_min_u32:expr,
     $set1_8:ident, $set1_16:ident, $set1_32:ident,
     $load:ident, $store:ident, $eq8:ident, $eq16:ident, $eq32:ident, $gt8:ident,
     $or:ident, $and:ident, $andnot:ident, $xor:ident, $min8:ident, $min32:path, $sub:ident,
     $mask:ident, $copy:path, $fill:path, $fill_u32:path) => {
        impl Vector for $ty {
            type Mask = u32;
            const BYTES: usize = $bytes;
            const ALL_MASK: u32 = $all_mask;
            const HAS_MIN_U32: bool = $has_min_u32;
            #[inline(always)]
            unsafe fn splat8(b: u8) -> Self {
                unsafe { $set1_8(b as i8) }
            }
            #[inline(always)]
            unsafe fn splat16(x: u16) -> Self {
                unsafe { $set1_16(x as i16) }
            }
            #[inline(always)]
            unsafe fn splat32(x: u32) -> Self {
                unsafe { $set1_32(x as i32) }
            }
            #[inline(always)]
            unsafe fn load(p: *const u8) -> Self {
                unsafe { $load(p.cast()) }
            }
            #[inline(always)]
            unsafe fn store(self, p: *mut u8) {
                unsafe { $store(p.cast(), self) }
            }
            #[inline(always)]
            unsafe fn eq8(self, o: Self) -> Self {
                unsafe { $eq8(self, o) }
            }
            #[inline(always)]
            unsafe fn eq16(self, o: Self) -> Self {
                unsafe { $eq16(self, o) }
            }
            #[inline(always)]
            unsafe fn eq32(self, o: Self) -> Self {
                unsafe { $eq32(self, o) }
            }
            #[inline(always)]
            unsafe fn gt_i8(self, o: Self) -> Self {
                unsafe { $gt8(self, o) }
            }
            #[inline(always)]
            unsafe fn or(self, o: Self) -> Self {
                unsafe { $or(self, o) }
            }
            #[inline(always)]
            unsafe fn and(self, o: Self) -> Self {
                unsafe { $and(self, o) }
            }
            #[inline(always)]
            unsafe fn andnot(self, o: Self) -> Self {
                unsafe { $andnot(self, o) }
            }
            #[inline(always)]
            unsafe fn xor(self, o: Self) -> Self {
                unsafe { $xor(self, o) }
            }
            #[inline(always)]
            unsafe fn min_u8(self, o: Self) -> Self {
                unsafe { $min8(self, o) }
            }
            #[inline(always)]
            unsafe fn min_u32(self, o: Self) -> Self {
                unsafe { $min32(self, o) }
            }
            #[inline(always)]
            unsafe fn sub8(self, o: Self) -> Self {
                unsafe { $sub(self, o) }
            }
            #[inline(always)]
            unsafe fn mask(self) -> u32 {
                unsafe { $mask(self) as u32 }
            }
            #[inline(always)]
            unsafe fn any_nonzero(self) -> bool {
                unsafe { self.mask() != 0 }
            }
            #[inline(always)]
            unsafe fn all_ones(self) -> bool {
                unsafe { self.mask() == Self::ALL_MASK }
            }
            #[inline(always)]
            unsafe fn has_zero_u8(self) -> bool {
                unsafe { self.eq8(Self::splat8(0)).mask() != 0 }
            }
            #[inline(always)]
            unsafe fn has_zero_u32(self) -> bool {
                unsafe { crate::arch::opaque_u32(self.eq32(Self::splat8(0)).mask()) != 0 }
            }
            #[inline(always)]
            unsafe fn copy(d: *mut u8, s: *const u8, n: usize) {
                unsafe { $copy(d, s, n) };
            }
            #[inline(always)]
            unsafe fn fill(d: *mut u8, c: u8, n: usize) {
                unsafe { $fill(d, c, n) };
            }
            #[inline(always)]
            unsafe fn fill_u32(d: *mut u8, pattern32: u32, n: usize) {
                unsafe { $fill_u32(d, pattern32, n) };
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
impl_vector_x86!(
    __m128i,
    16,
    0xffff,
    false,
    _mm_set1_epi8,
    _mm_set1_epi16,
    _mm_set1_epi32,
    _mm_loadu_si128,
    _mm_storeu_si128,
    _mm_cmpeq_epi8,
    _mm_cmpeq_epi16,
    _mm_cmpeq_epi32,
    _mm_cmpgt_epi8,
    _mm_or_si128,
    _mm_and_si128,
    _mm_andnot_si128,
    _mm_xor_si128,
    _mm_min_epu8,
    min_u32_sse2_unused,
    _mm_sub_epi8,
    _mm_movemask_epi8,
    crate::memcpy::memcpy_sse2,
    crate::memset::memset_sse2,
    crate::memset::fill_u32_sse2
);

#[cfg(target_arch = "x86_64")]
impl_vector_x86!(
    __m256i,
    32,
    u32::MAX,
    true,
    _mm256_set1_epi8,
    _mm256_set1_epi16,
    _mm256_set1_epi32,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    _mm256_cmpeq_epi8,
    _mm256_cmpeq_epi16,
    _mm256_cmpeq_epi32,
    _mm256_cmpgt_epi8,
    _mm256_or_si256,
    _mm256_and_si256,
    _mm256_andnot_si256,
    _mm256_xor_si256,
    _mm256_min_epu8,
    _mm256_min_epu32,
    _mm256_sub_epi8,
    _mm256_movemask_epi8,
    crate::memcpy::memcpy_avx2,
    crate::memset::memset_avx2,
    crate::memset::fill_u32_avx2
);

#[cfg(target_arch = "aarch64")]
impl Vector for uint8x16_t {
    type Mask = u64;
    const BYTES: usize = 16;
    const ALL_MASK: u64 = u64::MAX;
    const HAS_MIN_U32: bool = true;

    #[inline(always)]
    unsafe fn splat8(b: u8) -> Self {
        unsafe { vdupq_n_u8(b) }
    }

    #[inline(always)]
    unsafe fn splat16(x: u16) -> Self {
        unsafe { vreinterpretq_u8_u16(vdupq_n_u16(x)) }
    }

    #[inline(always)]
    unsafe fn splat32(x: u32) -> Self {
        unsafe { vreinterpretq_u8_u32(vdupq_n_u32(x)) }
    }

    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        unsafe { vld1q_u8(p) }
    }

    #[inline(always)]
    unsafe fn load_off<const OFF: usize>(p: *const u8) -> Self {
        unsafe { crate::arch::load_q_off::<OFF>(p) }
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut u8) {
        unsafe { vst1q_u8(p, self) }
    }

    #[inline(always)]
    unsafe fn eq8(self, o: Self) -> Self {
        unsafe { vceqq_u8(self, o) }
    }

    #[inline(always)]
    unsafe fn eq16(self, o: Self) -> Self {
        unsafe {
            vreinterpretq_u8_u16(vceqq_u16(
                vreinterpretq_u16_u8(self),
                vreinterpretq_u16_u8(o),
            ))
        }
    }

    #[inline(always)]
    unsafe fn eq32(self, o: Self) -> Self {
        unsafe {
            vreinterpretq_u8_u32(vceqq_u32(
                vreinterpretq_u32_u8(self),
                vreinterpretq_u32_u8(o),
            ))
        }
    }

    #[inline(always)]
    unsafe fn eq_or_nul(self, vc: Self) -> Self {
        // `cmhs(cmeq(x, vc), x)`: if `x == vc` then `0xFF >=u x` is true;
        // if `x == 0` then `>=u 0` is true; otherwise `0x00 >=u x` is false.
        // The barrier keeps LLVM from rewriting this as `cmeq` + `cmeq` +
        // `orr`.
        unsafe { vcgeq_u8(crate::arch::opaque_v128(vceqq_u8(self, vc)), self) }
    }

    #[inline(always)]
    unsafe fn gt_i8(self, o: Self) -> Self {
        unsafe { vcgtq_s8(vreinterpretq_s8_u8(self), vreinterpretq_s8_u8(o)) }
    }

    #[inline(always)]
    unsafe fn or(self, o: Self) -> Self {
        unsafe { vorrq_u8(self, o) }
    }

    #[inline(always)]
    unsafe fn and(self, o: Self) -> Self {
        unsafe { vandq_u8(self, o) }
    }

    #[inline(always)]
    unsafe fn andnot(self, o: Self) -> Self {
        // `vbicq_u8(o, self)` computes `o & (!self)`.
        unsafe { vbicq_u8(o, self) }
    }

    #[inline(always)]
    unsafe fn xor(self, o: Self) -> Self {
        unsafe { veorq_u8(self, o) }
    }

    #[inline(always)]
    unsafe fn min_u8(self, o: Self) -> Self {
        unsafe { vminq_u8(self, o) }
    }

    #[inline(always)]
    unsafe fn min_u32(self, o: Self) -> Self {
        unsafe {
            vreinterpretq_u8_u32(vminq_u32(
                vreinterpretq_u32_u8(self),
                vreinterpretq_u32_u8(o),
            ))
        }
    }

    #[inline(always)]
    unsafe fn sub8(self, o: Self) -> Self {
        unsafe { vsubq_u8(self, o) }
    }

    #[inline(always)]
    unsafe fn mask(self) -> u64 {
        // Single `shrn v.8b, v.8h, #4` compresses each 0x00/0xFF byte lane
        // into a 4-bit nibble (0x0/0xF) in a 64-bit GPR.
        unsafe {
            let narrowed = vshrn_n_u16(vreinterpretq_u16_u8(self), 4);
            vget_lane_u64(vreinterpret_u64_u8(narrowed), 0)
        }
    }

    #[inline(always)]
    unsafe fn any_nonzero(self) -> bool {
        // Pairwise max `umaxp` folds 4x u32 -> 2x u32 in d-reg (lower latency
        // and higher throughput than across-vector `umaxv` on Apple/Arm cores).
        unsafe {
            let v32 = vreinterpretq_u32_u8(self);
            let p = vpmaxq_u32(v32, v32);
            vgetq_lane_u64(vreinterpretq_u64_u32(p), 0) != 0
        }
    }

    #[inline(always)]
    unsafe fn all_ones(self) -> bool {
        unsafe {
            let v32 = vreinterpretq_u32_u8(self);
            let p = vpminq_u32(v32, v32);
            vgetq_lane_u64(vreinterpretq_u64_u32(p), 0) == u64::MAX
        }
    }

    #[inline(always)]
    unsafe fn has_zero_u8(self) -> bool {
        unsafe { vminvq_u8(self) == 0 }
    }

    #[inline(always)]
    unsafe fn has_zero_u32(self) -> bool {
        unsafe { vminvq_u32(vreinterpretq_u32_u8(self)) == 0 }
    }

    #[inline(always)]
    unsafe fn pair_mask(self, b: Self) -> u64 {
        unsafe { vpmaxq_u8(self, b).mask() }
    }

    #[inline(always)]
    unsafe fn quad_mask(self, b: Self, c: Self, d: Self) -> u64 {
        unsafe { vpmaxq_u8(self, b).pair_mask(vpmaxq_u8(c, d)) }
    }

    #[inline(always)]
    unsafe fn copy(d: *mut u8, s: *const u8, n: usize) {
        unsafe { crate::memcpy::memcpy(d, s, n) };
    }

    #[inline(always)]
    unsafe fn fill(d: *mut u8, c: u8, n: usize) {
        unsafe { crate::raw::memset(d, c, n) };
    }

    #[inline(always)]
    unsafe fn fill_u32(d: *mut u8, pattern32: u32, n: usize) {
        unsafe { crate::memset::fill_u32_neon(d, pattern32, n) };
    }
}

/// Lower-cases ASCII `A`-`Z` in every byte lane (C-locale `tolower`).
#[inline(always)]
pub(crate) unsafe fn to_lower<V: Vector>(v: V) -> V {
    unsafe {
        // Map 'A'..='Z' (0x41..=0x5a) to -128..=-103 (i8), i.e. signed < -102.
        let rel = v.sub8(V::splat8(b'A' ^ 0x80));
        let upper = V::splat8((-102i8) as u8).gt_i8(rel);
        v.or(upper.and(V::splat8(0x20)))
    }
}

/// Whether any lane in a `0x00`/`0xFF` mask vector is nonzero, using
/// `opaque_x86` on x86-64 to keep 32-bit lane masks out of `vtestps`.
#[inline(always)]
pub(crate) unsafe fn any_nonzero_opaque<V: Vector>(v: V) -> bool {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        v.any_nonzero()
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        !v.mask().opaque_x86().is_zero()
    }
}

/// Whether all lanes in a `0x00`/`0xFF` mask vector are `0xFF`, using
/// `opaque_x86` on x86-64 to keep 32-bit lane masks out of `vtestps`.
#[inline(always)]
pub(crate) unsafe fn all_ones_opaque<V: Vector>(v: V) -> bool {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        v.all_ones()
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        v.mask().opaque_x86() == V::ALL_MASK
    }
}

/// SSE2 has no `pminud`; never called (guarded by `V::HAS_MIN_U32`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn min_u32_sse2_unused(a: __m128i, _b: __m128i) -> __m128i {
    a
}
