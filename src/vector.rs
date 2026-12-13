//! Width-generic SIMD vector abstraction (`__m128i` for SSE2, `__m256i` for
//! AVX2).
//!
//! Every method is `#[inline(always)]` and only ever instantiated inside a
//! function compiled with the matching target feature (see
//! [`crate::arch::simd_kernel`]), so the intrinsics inline into straight-line
//! vector code.

use core::arch::x86_64::*;

/// A SIMD register of `BYTES` bytes.
///
/// # Safety
///
/// Every method is `unsafe`: the `__m256i` impl may only run in a context
/// with AVX2 enabled, and `load`/`store` dereference raw pointers.
pub(crate) trait Vector: Copy {
    const BYTES: usize;
    /// All-ones byte mask (`0xffff` for 16-byte vectors, `0xffff_ffff` for 32-byte).
    const ALL_MASK: u32;
    /// Whether `min_u32` is supported natively (AVX2 / SSE4.1).
    const HAS_MIN_U32: bool;
    unsafe fn splat8(b: u8) -> Self;
    unsafe fn splat16(x: u16) -> Self;
    unsafe fn splat32(x: u32) -> Self;
    unsafe fn load(p: *const u8) -> Self;
    unsafe fn store(self, p: *mut u8);
    unsafe fn eq8(self, o: Self) -> Self;
    unsafe fn eq16(self, o: Self) -> Self;
    unsafe fn eq32(self, o: Self) -> Self;
    unsafe fn gt_i8(self, o: Self) -> Self;
    unsafe fn or(self, o: Self) -> Self;
    unsafe fn and(self, o: Self) -> Self;
    /// `(!self) & o` (`andnps` / `vpandn`).
    unsafe fn andnot(self, o: Self) -> Self;
    unsafe fn xor(self, o: Self) -> Self;
    unsafe fn min_u8(self, o: Self) -> Self;
    unsafe fn min_u32(self, o: Self) -> Self;
    unsafe fn sub8(self, o: Self) -> Self;
    /// One bit per byte (the byte's top bit).
    unsafe fn mask(self) -> u32;
    /// `memcpy` kernel of this width (`n` any size, ranges disjoint).
    unsafe fn copy(d: *mut u8, s: *const u8, n: usize);
    /// `memset` kernel of this width.
    unsafe fn fill(d: *mut u8, c: u8, n: usize);
    /// Fills `n >= Self::BYTES` bytes at `d` with a repeating 32-bit pattern.
    unsafe fn fill_u32(d: *mut u8, pattern32: u32, n: usize);
}

macro_rules! impl_vector {
    ($ty:ty, $bytes:expr, $all_mask:expr, $has_min_u32:expr,
     $set1_8:ident, $set1_16:ident, $set1_32:ident,
     $load:ident, $store:ident, $eq8:ident, $eq16:ident, $eq32:ident, $gt8:ident,
     $or:ident, $and:ident, $andnot:ident, $xor:ident, $min8:ident, $min32:path, $sub:ident,
     $mask:ident, $copy:path, $fill:path, $fill_u32:path) => {
        impl Vector for $ty {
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

impl_vector!(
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
impl_vector!(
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

/// Bytes of `mask` (one bit per byte) at or above byte index `from`.
#[inline(always)]
pub(crate) fn mask_from(mask: u32, from: usize) -> u32 {
    if from >= 32 {
        0
    } else {
        mask & (u32::MAX << from)
    }
}

/// SSE2 has no `pminud`; never called (guarded by `V::HAS_MIN_U32`).
#[inline(always)]
unsafe fn min_u32_sse2_unused(a: __m128i, _b: __m128i) -> __m128i {
    a
}
