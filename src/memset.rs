//! `memset` kernels: GPR/SIMD overlapping stores for small fills, wide vector
//! streaming loops for medium/large fills, non-temporal stores for huge fills
//! on x86-64, and an SSE2 fallback for x86-64 CPUs without AVX2.

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
pub(crate) use aarch64::*;

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use core::arch::x86_64::*;

    use crate::arch::dispatch;

    /// Sets `n` bytes at `dest` to `value`.
    ///
    /// # Safety
    ///
    /// `dest` must be valid for writes of `n` bytes.
    #[inline(always)]
    pub(crate) unsafe fn memset(dest: *mut u8, value: u8, n: usize) -> *mut u8 {
        dispatch!(memset_avx2, memset_sse2; dest, value, n)
    }

    /// SSE2 fallback (correctness path).
    #[inline(never)]
    pub(crate) unsafe fn memset_sse2(dest: *mut u8, value: u8, n: usize) -> *mut u8 {
        // SAFETY: forwarded from the caller; all stores lie in [0, n).
        unsafe {
            if n <= 64 {
                if n > 0 {
                    memset_sse_small(dest, value, n);
                }
            } else {
                fill_vec_sse2(dest, _mm_set1_epi8(value as i8), n);
            }
        }
        crate::arch::opaque(dest)
    }

    /// Fills `n >= 16` bytes at `dest` with repeating 16-byte vector `v` (SSE2).
    #[inline(always)]
    unsafe fn fill_vec_sse2(dest: *mut u8, v: __m128i, n: usize) {
        debug_assert!(n >= 16);
        // SAFETY: forwarded from the caller; all stores lie in [0, n).
        unsafe {
            let v = crate::arch::opaque_m128(v);
            let mut i = 0;
            while i + 16 < n {
                _mm_storeu_si128(dest.add(i).cast(), v);
                i += 16;
            }
            _mm_storeu_si128(dest.add(n - 16).cast(), v);
        }
    }

    /// Fills `n >= 16` bytes at `dest` with repeating 32-bit `pattern32` (SSE2).
    #[inline(always)]
    pub(crate) unsafe fn fill_u32_sse2(dest: *mut u8, pattern32: u32, n: usize) {
        // SAFETY: forwarded from the caller.
        unsafe { fill_vec_sse2(dest, _mm_set1_epi32(pattern32 as i32), n) };
    }

    // =============================================================================
    // SMALL PATH: SSE2 Implementation (0-64 bytes)
    // =============================================================================

    #[inline(always)]
    unsafe fn memset_sse_small(dest: *mut u8, value: u8, n: usize) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            if n < 8 {
                if n >= 4 {
                    let v32 = (value as u32) * 0x0101_0101;
                    core::ptr::write_unaligned(dest as *mut u32, v32);
                    core::ptr::write_unaligned(dest.add(n - 4) as *mut u32, v32);
                } else if n >= 2 {
                    let v16 = (value as u16) | ((value as u16) << 8);
                    core::ptr::write_unaligned(dest as *mut u16, v16);
                    core::ptr::write_unaligned(dest.add(n - 2) as *mut u16, v16);
                } else if n == 1 {
                    *dest = value;
                }
                return;
            }

            if n < 32 {
                let v64 = (value as u64) * 0x0101_0101_0101_0101;
                core::ptr::write_unaligned(dest as *mut u64, v64);
                core::ptr::write_unaligned(dest.add(n - 8) as *mut u64, v64);
                if n > 16 {
                    core::ptr::write_unaligned(dest.add(8) as *mut u64, v64);
                    core::ptr::write_unaligned(dest.add(n - 16) as *mut u64, v64);
                }
                return;
            }

            // 32-64 bytes: use SSE 16-byte stores
            let v = _mm_set1_epi8(value as i8);
            _mm_storeu_si128(dest as *mut __m128i, v);
            _mm_storeu_si128(dest.add(16) as *mut __m128i, v);
            _mm_storeu_si128(dest.add(n - 32) as *mut __m128i, v);
            _mm_storeu_si128(dest.add(n - 16) as *mut __m128i, v);
        }
    }

    #[inline(always)]
    unsafe fn store_128u_avx2(dest: *mut u8, v: __m256i) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            _mm256_storeu_si256(dest as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(32) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(64) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(96) as *mut __m256i, v);
        }
    }

    #[inline(always)]
    unsafe fn store_128a_avx2(dest: *mut u8, v: __m256i) {
        // SAFETY: the caller guarantees `dest` is 32-byte aligned and valid for 128 bytes.
        unsafe {
            _mm256_store_si256(dest as *mut __m256i, v);
            _mm256_store_si256(dest.add(32) as *mut __m256i, v);
            _mm256_store_si256(dest.add(64) as *mut __m256i, v);
            _mm256_store_si256(dest.add(96) as *mut __m256i, v);
        }
    }

    #[inline(always)]
    unsafe fn memset_store_256_avx2(dest: *mut u8, v: __m256i) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            store_128u_avx2(dest, v);
            store_128u_avx2(dest.add(128), v);
        }
    }

    // =============================================================================
    // AVX DISPATCHER: Centralizes AVX state and manages VZEROUPPER
    // =============================================================================

    // Avoid NT transition cliffs around 256 KiB on post-2020 cores. Keep memset on
    // cached AVX2 stores for small/medium/large buffers in benchmarked ranges.
    const NT_THRESHOLD: usize = 2 * 1024 * 1024; // 2 MiB

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn memset_avx2(dest: *mut u8, value: u8, n: usize) -> *mut u8 {
        // SAFETY: forwarded from the caller.
        unsafe {
            if n < 32 {
                memset_sse_small(dest, value, n);
                return crate::arch::opaque(dest);
            }
            fill_vec_avx2(
                dest,
                _mm256_set1_epi8(value as i8),
                crate::scan::splat32(value),
                n,
            )
        }
    }

    /// Fills `n >= 32` bytes at `dest` with repeating 32-bit `pattern32` (AVX2).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn fill_u32_avx2(dest: *mut u8, pattern32: u32, n: usize) {
        // SAFETY: forwarded from the caller.
        unsafe { fill_vec_avx2(dest, _mm256_set1_epi32(pattern32 as i32), pattern32, n) };
    }

    // =============================================================================
    // MEDIUM/LARGE PATH: AVX2 vector fill (n >= 32, shared by `memset` & `wmemset`)
    // =============================================================================

    /// Fills `n >= 32` bytes at `dest` with repeating 32-byte vector `v` (AVX2)
    /// and returns `opaque(dest)`.
    ///
    /// `pattern32` carries the repeating 4-byte pattern in a GPR so the cold NT
    /// path can be tail-called without spilling `__m256i` onto the stack (which
    /// would otherwise force a 32-byte stack realignment prologue on small fills).
    ///
    /// # Safety
    ///
    /// Must be called on an AVX2 CPU with `dest` valid for writes of `n >= 32` bytes.
    #[inline(always)]
    unsafe fn fill_vec_avx2(dest: *mut u8, v: __m256i, pattern32: u32, n: usize) -> *mut u8 {
        debug_assert!(n >= 32);
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            if n <= 64 {
                _mm256_storeu_si256(dest as *mut __m256i, v);
                _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, v);
                return crate::arch::opaque(dest);
            }

            if n >= NT_THRESHOLD {
                return fill_vec_avx2_nt(dest, pattern32, n);
            }

            if n <= 128 {
                _mm256_storeu_si256(dest as *mut __m256i, v);
                _mm256_storeu_si256(dest.add(32) as *mut __m256i, v);
                _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, v);
                _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, v);
                return crate::arch::opaque(dest);
            }

            if n <= 256 {
                store_128u_avx2(dest, v);
                store_128u_avx2(dest.add(n - 128), v);
                return crate::arch::opaque(dest);
            }

            if n <= 384 {
                memset_store_256_avx2(dest, v);
                store_128u_avx2(dest.add(n - 128), v);
                return crate::arch::opaque(dest);
            }

            if n <= 512 {
                memset_store_256_avx2(dest, v);
                memset_store_256_avx2(dest.add(n - 256), v);
                return crate::arch::opaque(dest);
            }

            // Large blocks (>512): align once and stream 256-byte (8×YMM) chunks.
            let v = crate::arch::opaque_m256(v);
            _mm256_storeu_si256(dest as *mut __m256i, v);
            let advance = 32 - ((dest as usize) & 31);
            let mut ptr = dest.add(advance);
            let mut rem = n - advance;

            while rem >= 256 {
                store_128a_avx2(ptr, v);
                store_128a_avx2(ptr.add(128), v);
                ptr = ptr.add(256);
                rem -= 256;
            }

            if rem >= 128 {
                store_128a_avx2(ptr, v);
                rem -= 128;
            }

            if rem > 0 {
                store_128u_avx2(dest.add(n - 128), v);
            }

            crate::arch::opaque(dest)
        }
    }

    // =============================================================================
    // LARGE PATH: non-temporal stores (>= NT_THRESHOLD)
    // =============================================================================

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn fill_vec_avx2_nt(dest: *mut u8, pattern32: u32, n: usize) -> *mut u8 {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            let v = crate::arch::opaque_m256(_mm256_set1_epi32(pattern32 as i32));

            // Alignment prologue
            let mut ptr = dest;
            let mut rem = n;
            let misalign = (ptr as usize) & 31;
            if misalign != 0 {
                let advance = 32 - misalign;
                _mm256_storeu_si256(ptr as *mut __m256i, v);
                ptr = ptr.add(advance);
                rem -= advance;
            }

            // Main loop: non-temporal stores (bypass cache)
            while rem >= 128 {
                _mm256_stream_si256(ptr as *mut __m256i, v);
                _mm256_stream_si256(ptr.add(32) as *mut __m256i, v);
                _mm256_stream_si256(ptr.add(64) as *mut __m256i, v);
                _mm256_stream_si256(ptr.add(96) as *mut __m256i, v);
                ptr = ptr.add(128);
                rem -= 128;
            }

            // REQUIRED: fence ensures NT stores are visible before function returns
            _mm_sfence();

            if rem > 0 {
                // n > 256: finish with four overlapping stores ending at n (no
                // scalar tail loop, which LLVM could turn back into a memset call).
                store_128u_avx2(dest.add(n - 128), v);
            }

            crate::arch::opaque(dest)
        }
    }
} // mod x86_64

#[cfg(target_arch = "x86_64")]
pub(crate) use x86_64::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memset_optimized_0_to_1024() {
        let mut dst = [0u8; 1024];

        for n in 0..=1024 {
            dst.fill(0xFF);
            unsafe {
                memset(dst.as_mut_ptr(), 0x42, n);
            }
            for (i, &byte) in dst[..n].iter().enumerate() {
                assert_eq!(byte, 0x42, "Failed at size {} index {}", n, i);
            }
            if n < 1024 {
                assert_eq!(dst[n], 0xFF, "Overwrote at size {} (index {})", n, n);
            }
        }
    }

    #[test]
    fn test_memset_optimized_alignment() {
        let mut dst_full = [0u8; 1100];

        // Test various alignments
        for dst_off in 0..32 {
            for n in [
                0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
                1024,
            ] {
                dst_full.fill(0xFF);
                unsafe {
                    memset(dst_full.as_mut_ptr().add(dst_off), 0x42, n);
                }
                for (i, &byte) in dst_full[dst_off..dst_off + n].iter().enumerate() {
                    assert_eq!(
                        byte, 0x42,
                        "Failed at size {} with dst_off {} index {}",
                        n, dst_off, i
                    );
                }
            }
        }
    }

    #[test]
    fn test_memset_zero() {
        let mut dst = [0xFFu8; 256];
        unsafe {
            memset(dst.as_mut_ptr(), 0, 256);
        }
        assert!(dst.iter().all(|&b| b == 0));
    }
}
