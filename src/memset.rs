//! `memset` kernels: SSE2/GPR overlapping stores up to 64 bytes, AVX2
//! above that with non-temporal stores for huge fills, and
//! an SSE2 fallback for CPUs without AVX2.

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

/// SSE2 fallback for `n > 64` (correctness path).
#[inline(never)]
pub(crate) unsafe fn memset_sse2(dest: *mut u8, value: u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe { memset_sse2_body(dest, value, n) };
    crate::arch::opaque(dest)
}

#[inline(always)]
unsafe fn memset_sse2_body(dest: *mut u8, value: u8, n: usize) {
    // SAFETY: forwarded from the caller; all stores lie in [0, n).
    unsafe {
        if n <= 64 {
            if n > 0 {
                memset_sse_small(dest, value, n);
            }
            return;
        }
        let v = crate::arch::opaque_vec(_mm_set1_epi8(value as i8));
        let mut i = 0;
        while i + 16 < n {
            _mm_storeu_si128(dest.add(i).cast(), v);
            i += 16;
        }
        _mm_storeu_si128(dest.add(n - 16).cast(), v);
    }
}

// =============================================================================
// SMALL PATH: SSE2 Implementation (0-64 bytes)
// =============================================================================

#[inline(always)]
unsafe fn memset_sse_small(dest: *mut u8, value: u8, n: usize) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        if n >= 32 {
            // 32-64 bytes: use SSE 16-byte stores
            let v = _mm_set1_epi8(value as i8);
            _mm_storeu_si128(dest as *mut __m128i, v);
            _mm_storeu_si128(dest.add(16) as *mut __m128i, v);
            _mm_storeu_si128(dest.add(n - 32) as *mut __m128i, v);
            _mm_storeu_si128(dest.add(n - 16) as *mut __m128i, v);
            return;
        }

        if n >= 16 {
            let v64 = (value as u64) * 0x0101010101010101;
            core::ptr::write_unaligned(dest as *mut u64, v64);
            core::ptr::write_unaligned(dest.add(8) as *mut u64, v64);
            core::ptr::write_unaligned(dest.add(n - 16) as *mut u64, v64);
            core::ptr::write_unaligned(dest.add(n - 8) as *mut u64, v64);
            return;
        }

        if n >= 8 {
            let v64 = (value as u64) * 0x0101010101010101;
            core::ptr::write_unaligned(dest as *mut u64, v64);
            core::ptr::write_unaligned(dest.add(n - 8) as *mut u64, v64);
            return;
        }

        if n >= 4 {
            let v32 = (value as u32) * 0x01010101;
            core::ptr::write_unaligned(dest as *mut u32, v32);
            core::ptr::write_unaligned(dest.add(n - 4) as *mut u32, v32);
            return;
        }

        if n >= 2 {
            let v16 = (value as u16) | ((value as u16) << 8);
            core::ptr::write_unaligned(dest as *mut u16, v16);
            core::ptr::write_unaligned(dest.add(n - 2) as *mut u16, v16);
            return;
        }

        if n == 1 {
            *dest = value;
        }
    }
}

#[inline(always)]
unsafe fn memset_store_256_avx2(dest: *mut u8, v: __m256i) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        _mm256_storeu_si256(dest as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(64) as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(96) as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(128) as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(160) as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(192) as *mut __m256i, v);
        _mm256_storeu_si256(dest.add(224) as *mut __m256i, v);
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
    unsafe { memset_avx2_body(dest, value, n) };
    crate::arch::opaque(dest)
}

#[inline(always)]
unsafe fn memset_avx2_body(dest: *mut u8, value: u8, n: usize) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        if n <= 64 {
            if n > 0 {
                memset_sse_small(dest, value, n);
            }
            return;
        }
        if n < NT_THRESHOLD {
            optimized_memset_avx2(dest, value, n);
        } else {
            optimized_memset_avx2_nt(dest, value, n);
        }
    }
}

// =============================================================================
// MEDIUM PATH: AVX2 (65 B up to the NT threshold)
// =============================================================================

#[inline(always)]
unsafe fn optimized_memset_avx2(dest: *mut u8, value: u8, n: usize) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v = _mm256_set1_epi8(value as i8);

        if n <= 128 {
            _mm256_storeu_si256(dest as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(32) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, v);
            return;
        }

        if n <= 256 {
            _mm256_storeu_si256(dest as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(32) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(64) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(96) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(n - 128) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(n - 96) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, v);
            _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, v);
            return;
        }

        if (480..=512).contains(&n) {
            // Copy both ends to avoid loop/tail overhead near the 512-byte cliff.
            memset_store_256_avx2(dest, v);
            memset_store_256_avx2(dest.add(n - 256), v);
            return;
        }

        // Large blocks (>256): align once and stream through 128-byte chunks.
        let v = crate::arch::opaque_vec(v);
        let mut ptr = dest;
        let mut rem = n;
        let misalign = (ptr as usize) & 31;
        if misalign != 0 {
            let advance = 32 - misalign;
            _mm256_storeu_si256(ptr as *mut __m256i, v);
            ptr = ptr.add(advance);
            rem -= advance;
        }

        while rem >= 128 {
            _mm256_store_si256(ptr as *mut __m256i, v);
            _mm256_store_si256(ptr.add(32) as *mut __m256i, v);
            _mm256_store_si256(ptr.add(64) as *mut __m256i, v);
            _mm256_store_si256(ptr.add(96) as *mut __m256i, v);
            ptr = ptr.add(128);
            rem -= 128;
        }

        if rem > 0 {
            // n > 256: finish with four overlapping stores ending at n (no
            // scalar tail loop, which LLVM could turn back into a memset call).
            let end = dest.add(n - 128);
            _mm256_storeu_si256(end as *mut __m256i, v);
            _mm256_storeu_si256(end.add(32) as *mut __m256i, v);
            _mm256_storeu_si256(end.add(64) as *mut __m256i, v);
            _mm256_storeu_si256(end.add(96) as *mut __m256i, v);
        }
    }
}

// =============================================================================
// LARGE PATH: non-temporal stores (>= NT_THRESHOLD)
// =============================================================================

#[target_feature(enable = "avx2")]
unsafe fn optimized_memset_avx2_nt(dest: *mut u8, value: u8, n: usize) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v = crate::arch::opaque_vec(_mm256_set1_epi8(value as i8));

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
            let end = dest.add(n - 128);
            _mm256_storeu_si256(end as *mut __m256i, v);
            _mm256_storeu_si256(end.add(32) as *mut __m256i, v);
            _mm256_storeu_si256(end.add(64) as *mut __m256i, v);
            _mm256_storeu_si256(end.add(96) as *mut __m256i, v);
        }
    }
}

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
