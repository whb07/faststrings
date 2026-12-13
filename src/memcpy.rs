//! `memcpy` kernels: tuned AVX2/NEON size classes, non-temporal stores for
//! huge copies on x86-64, and a compact SSE2 fallback for CPUs without AVX2.

use crate::vector::{V128, Vector};

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "aarch64")]
pub(crate) use aarch64::*;

/// Copies `n < 32` bytes with two overlapping loads and stores per size
/// class. All loads precede all stores, so overlapping ranges are fine.
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n` bytes.
#[inline(always)]
pub(crate) unsafe fn copy_tiny(dest: *mut u8, src: *const u8, n: usize) {
    debug_assert!(n < 32);
    // SAFETY: unaligned loads/stores inside [0, n), all loads first.
    unsafe {
        if n >= 16 {
            let v0 = V128::load(src);
            let v1 = V128::load(src.add(n - 16));
            v0.store(dest);
            v1.store(dest.add(n - 16));
            return;
        }
        if n >= 8 {
            let a = core::ptr::read_unaligned(src.cast::<u64>());
            let b = core::ptr::read_unaligned(src.add(n - 8).cast::<u64>());
            core::ptr::write_unaligned(dest.cast::<u64>(), a);
            core::ptr::write_unaligned(dest.add(n - 8).cast::<u64>(), b);
            return;
        }
        if n >= 4 {
            let a = core::ptr::read_unaligned(src.cast::<u32>());
            let b = core::ptr::read_unaligned(src.add(n - 4).cast::<u32>());
            core::ptr::write_unaligned(dest.cast::<u32>(), a);
            core::ptr::write_unaligned(dest.add(n - 4).cast::<u32>(), b);
            return;
        }
        if n >= 2 {
            let a = core::ptr::read_unaligned(src.cast::<u16>());
            let b = core::ptr::read_unaligned(src.add(n - 2).cast::<u16>());
            core::ptr::write_unaligned(dest.cast::<u16>(), a);
            core::ptr::write_unaligned(dest.add(n - 2).cast::<u16>(), b);
            return;
        }
        if n == 1 {
            *dest = *src;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use core::arch::x86_64::*;

    use super::copy_tiny;
    use crate::arch::dispatch;

    /// Copies `n` bytes from `src` to `dest` and returns `dest`.
    ///
    /// Dispatch (AVX2):
    /// - `0..32`: GPR / SSE2 overlapping ladder
    /// - `32..128`: overlapping YMM
    /// - exact `128` / `256` / `512` / `1024`: branch-free leaves
    /// - otherwise 256-byte blocks with a sized remainder; dest-aligned loop
    ///   above 1280 bytes, source prefetch above 512 KiB, and non-temporal
    ///   stores at or above [`NT_THRESHOLD`]
    ///
    /// # Safety
    ///
    /// `src` must be valid for reads and `dest` for writes of `n` bytes, and the
    /// two ranges must not overlap.
    #[inline(always)]
    pub(crate) unsafe fn memcpy(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        dispatch!(memcpy_avx2, memcpy_sse2; dest, src, n)
    }

    /// AVX2 entry (any `n`); the size-class leaves below inline into it.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(crate) unsafe fn memcpy_avx2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        // SAFETY: forwarded from the caller.
        unsafe {
            if n < 32 {
                copy_tiny(dest, src, n);
            } else if n <= 128 {
                optimized_memcpy_avx2_small(dest, src, n);
            } else if n <= 256 {
                optimized_memcpy_avx2_overlap_129_256(dest, src, n);
            } else if n <= 512 {
                optimized_memcpy_avx2_blocks_257_512(dest, src, n);
            } else if n < 1024 {
                optimized_memcpy_avx2_blocks_513_1023(dest, src, n);
            } else if n == 1024 {
                optimized_memcpy_avx2_exact_1024(dest, src);
            } else if n < NT_THRESHOLD {
                return optimized_memcpy_avx2_large(dest, src, n);
            } else {
                return optimized_memcpy_avx2_nt(dest, src, n);
            }
        }
        crate::arch::opaque(dest)
    }

    /// SSE2 fallback (any `n`) for CPUs without AVX2 (correctness path).
    ///
    /// Every load in a step happens before its stores, so this is also safe for
    /// overlapping ranges when `dest <= src` (forward copy).
    #[inline(never)]
    pub(crate) unsafe fn memcpy_sse2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        // SAFETY: forwarded from the caller; all accesses lie in [0, n).
        unsafe {
            if n < 32 {
                copy_tiny(dest, src, n);
            } else if n <= 64 {
                let a = _mm_loadu_si128(src.cast());
                let b = _mm_loadu_si128(src.add(16).cast());
                let c = _mm_loadu_si128(src.add(n - 32).cast());
                let d = _mm_loadu_si128(src.add(n - 16).cast());
                _mm_storeu_si128(dest.cast(), a);
                _mm_storeu_si128(dest.add(16).cast(), b);
                _mm_storeu_si128(dest.add(n - 32).cast(), c);
                _mm_storeu_si128(dest.add(n - 16).cast(), d);
            } else {
                let tail = _mm_loadu_si128(src.add(n - 16).cast());
                let mut i = 0;
                while i + 16 < n {
                    let v = _mm_loadu_si128(src.add(i).cast());
                    _mm_storeu_si128(dest.add(i).cast(), v);
                    i += 16;
                }
                _mm_storeu_si128(dest.add(n - 16).cast(), tail);
            }
        }
        crate::arch::opaque(dest)
    }

    /// AVX2 overlapping copy for `32 <= n <= 128` (exact 64/128 are naturally
    /// non-overlapping with zero extra branches; all loads precede stores).
    #[inline(always)]
    pub(crate) unsafe fn optimized_memcpy_avx2_small(dest: *mut u8, src: *const u8, n: usize) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            if n <= 64 {
                // 32-64: two overlapping YMM (exact 64 is two sequential YMM).
                let v0 = _mm256_loadu_si256(src as *const __m256i);
                let v1 = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);
                _mm256_storeu_si256(dest as *mut __m256i, v0);
                _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, v1);
                return;
            }

            // 65-128: four overlapping YMM (exact 128 is four sequential YMM).
            let h0 = _mm256_loadu_si256(src as *const __m256i);
            let h1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
            let t0 = _mm256_loadu_si256(src.add(n - 64) as *const __m256i);
            let t1 = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);
            _mm256_storeu_si256(dest as *mut __m256i, h0);
            _mm256_storeu_si256(dest.add(32) as *mut __m256i, h1);
            _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, t0);
            _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, t1);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn copy_128_avx2(d: *mut u8, s: *const u8) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            let v0 = _mm256_loadu_si256(s as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
            _mm256_storeu_si256(d as *mut __m256i, v0);
            _mm256_storeu_si256(d.add(32) as *mut __m256i, v1);
            _mm256_storeu_si256(d.add(64) as *mut __m256i, v2);
            _mm256_storeu_si256(d.add(96) as *mut __m256i, v3);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn copy_64_avx2(d: *mut u8, s: *const u8) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            let v0 = _mm256_loadu_si256(s as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            _mm256_storeu_si256(d as *mut __m256i, v0);
            _mm256_storeu_si256(d.add(32) as *mut __m256i, v1);
        }
    }

    #[inline(always)]
    pub(crate) unsafe fn copy_256_avx2(d: *mut u8, s: *const u8) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            let v0 = _mm256_loadu_si256(s as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
            let v4 = _mm256_loadu_si256(s.add(128) as *const __m256i);
            let v5 = _mm256_loadu_si256(s.add(160) as *const __m256i);
            let v6 = _mm256_loadu_si256(s.add(192) as *const __m256i);
            let v7 = _mm256_loadu_si256(s.add(224) as *const __m256i);
            _mm256_storeu_si256(d as *mut __m256i, v0);
            _mm256_storeu_si256(d.add(32) as *mut __m256i, v1);
            _mm256_storeu_si256(d.add(64) as *mut __m256i, v2);
            _mm256_storeu_si256(d.add(96) as *mut __m256i, v3);
            _mm256_storeu_si256(d.add(128) as *mut __m256i, v4);
            _mm256_storeu_si256(d.add(160) as *mut __m256i, v5);
            _mm256_storeu_si256(d.add(192) as *mut __m256i, v6);
            _mm256_storeu_si256(d.add(224) as *mut __m256i, v7);
        }
    }

    #[inline(always)]
    unsafe fn copy_256_aligned_avx2(d: *mut u8, s: *const u8) {
        // SAFETY: caller guarantees `d` is 32-byte aligned and both ranges are valid for 256 bytes.
        unsafe {
            let a0 = _mm256_loadu_si256(s as *const __m256i);
            let a1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            let a2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
            let a3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
            let a4 = _mm256_loadu_si256(s.add(128) as *const __m256i);
            let a5 = _mm256_loadu_si256(s.add(160) as *const __m256i);
            let a6 = _mm256_loadu_si256(s.add(192) as *const __m256i);
            let a7 = _mm256_loadu_si256(s.add(224) as *const __m256i);
            _mm256_store_si256(d as *mut __m256i, a0);
            _mm256_store_si256(d.add(32) as *mut __m256i, a1);
            _mm256_store_si256(d.add(64) as *mut __m256i, a2);
            _mm256_store_si256(d.add(96) as *mut __m256i, a3);
            _mm256_store_si256(d.add(128) as *mut __m256i, a4);
            _mm256_store_si256(d.add(160) as *mut __m256i, a5);
            _mm256_store_si256(d.add(192) as *mut __m256i, a6);
            _mm256_store_si256(d.add(224) as *mut __m256i, a7);
        }
    }

    /// Copy `rem` (`<= 256`) bytes with overlapping AVX2 vectors sized to the remainder.
    ///
    /// For `rem < 32`, overlaps into the previous 32 bytes of `d`/`s`. Callers must
    /// have already copied at least 32 bytes immediately before `d`/`s`.
    #[inline(always)]
    unsafe fn copy_remainder_avx2(d: *mut u8, s: *const u8, rem: usize) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            if rem == 0 {
                return;
            }

            // SAFETY: Unaligned AVX loads/stores are valid for any alignment; caller
            // guarantees `s`/`d` are valid for `rem` bytes (and `rem < 32` may read/write
            // 32 - rem bytes before those pointers from a prior bulk copy).
            if rem < 32 {
                let v = _mm256_loadu_si256(s.add(rem).sub(32) as *const __m256i);
                _mm256_storeu_si256(d.add(rem).sub(32) as *mut __m256i, v);
                return;
            }

            if rem <= 64 {
                let v0 = _mm256_loadu_si256(s as *const __m256i);
                let v1 = _mm256_loadu_si256(s.add(rem - 32) as *const __m256i);
                _mm256_storeu_si256(d as *mut __m256i, v0);
                _mm256_storeu_si256(d.add(rem - 32) as *mut __m256i, v1);
                return;
            }

            if rem <= 96 {
                copy_64_avx2(d, s);
                let t = _mm256_loadu_si256(s.add(rem - 32) as *const __m256i);
                _mm256_storeu_si256(d.add(rem - 32) as *mut __m256i, t);
                return;
            }

            if rem <= 128 {
                copy_64_avx2(d, s);
                copy_64_avx2(d.add(rem - 64), s.add(rem - 64));
                return;
            }

            if rem <= 192 {
                copy_128_avx2(d, s);
                copy_64_avx2(d.add(rem - 64), s.add(rem - 64));
                return;
            }

            // 193-256: overlapping 128B head/tail (exact 256 has no overlap).
            copy_128_avx2(d, s);
            copy_128_avx2(d.add(rem - 128), s.add(rem - 128));
        }
    }

    // =============================================================================
    // AVX PATHS
    // =============================================================================

    // Switch to non-temporal stores once a single copy would thrash a typical
    // post-2020 L3 *slice* (Zen 2/3 CCD ≈ 16–32 MiB shared by 4–8 cores).
    // On this class of CPU (e.g. 5950X: 2×32 MiB L3), ~3/4 of one CCD's L3
    // (~24 MiB) is the streaming crossover; below that, cached stores win for
    // hot reused destinations. Compile-time constant — no runtime LLC probe.
    const NT_THRESHOLD: usize = 24 * 1024 * 1024;

    /// Branch-free 1024B AVX2 leaf: four sequential 256B blocks.
    #[inline(always)]
    unsafe fn optimized_memcpy_avx2_exact_1024(dest: *mut u8, src: *const u8) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            copy_256_avx2(dest, src);
            copy_256_avx2(dest.add(256), src.add(256));
            copy_256_avx2(dest.add(512), src.add(512));
            copy_256_avx2(dest.add(768), src.add(768));
        }
    }

    /// Overlapping AVX2 copy for `129 <= n <= 256` (exact 256 is 8 sequential YMM;
    /// all loads precede stores, so overlap-safe for `memmove`).
    #[inline(always)]
    pub(crate) unsafe fn optimized_memcpy_avx2_overlap_129_256(
        dest: *mut u8,
        src: *const u8,
        n: usize,
    ) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            if n > 192 {
                // 193–256: 128B head + 128B overlapping tail (exact 256 has no overlap).
                let v0 = _mm256_loadu_si256(src as *const __m256i);
                let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
                let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
                let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
                let t0 = _mm256_loadu_si256(src.add(n - 128) as *const __m256i);
                let t1 = _mm256_loadu_si256(src.add(n - 96) as *const __m256i);
                let t2 = _mm256_loadu_si256(src.add(n - 64) as *const __m256i);
                let t3 = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);
                _mm256_storeu_si256(dest as *mut __m256i, v0);
                _mm256_storeu_si256(dest.add(32) as *mut __m256i, v1);
                _mm256_storeu_si256(dest.add(64) as *mut __m256i, v2);
                _mm256_storeu_si256(dest.add(96) as *mut __m256i, v3);
                _mm256_storeu_si256(dest.add(n - 128) as *mut __m256i, t0);
                _mm256_storeu_si256(dest.add(n - 96) as *mut __m256i, t1);
                _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, t2);
                _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, t3);
                return;
            }

            // 129–192: 128B head + 64B overlapping tail (6×YMM).
            let v0 = _mm256_loadu_si256(src as *const __m256i);
            let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
            let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
            let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
            let t0 = _mm256_loadu_si256(src.add(n - 64) as *const __m256i);
            let t1 = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);
            _mm256_storeu_si256(dest as *mut __m256i, v0);
            _mm256_storeu_si256(dest.add(32) as *mut __m256i, v1);
            _mm256_storeu_si256(dest.add(64) as *mut __m256i, v2);
            _mm256_storeu_si256(dest.add(96) as *mut __m256i, v3);
            _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, t0);
            _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, t1);
        }
    }

    /// `257 <= n <= 512`: one 256B block + sized remainder; upper band overlaps
    /// (exact 512 is two sequential 256B blocks).
    #[inline(always)]
    unsafe fn optimized_memcpy_avx2_blocks_257_512(dest: *mut u8, src: *const u8, n: usize) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            if n > 384 {
                copy_256_avx2(dest, src);
                copy_256_avx2(dest.add(n - 256), src.add(n - 256));
                return;
            }
            copy_256_avx2(dest, src);
            copy_remainder_avx2(dest.add(256), src.add(256), n - 256);
        }
    }

    /// `513 <= n <= 1023`: straight 256B blocks + sized remainder (no while).
    #[inline(always)]
    unsafe fn optimized_memcpy_avx2_blocks_513_1023(dest: *mut u8, src: *const u8, n: usize) {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            // SAFETY: caller guarantees valid non-overlapping `n` bytes.
            copy_256_avx2(dest, src);
            copy_256_avx2(dest.add(256), src.add(256));
            if n <= 768 {
                copy_remainder_avx2(dest.add(512), src.add(512), n - 512);
                return;
            }

            // 769–1023: third block + remainder (exact 1024 peeled upstream).
            copy_256_avx2(dest.add(512), src.add(512));
            copy_remainder_avx2(dest.add(768), src.add(768), n - 768);
        }
    }

    /// `n >= 1025`, below NT: dest-aligned main loop + sized remainder.
    #[target_feature(enable = "avx2")]
    unsafe fn optimized_memcpy_avx2_large(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            // SAFETY: Unaligned AVX loads/stores are valid for any alignment; caller
            // guarantees `src`/`dest` are valid for `n` bytes and non-overlapping.
            let mut d = dest;
            let mut s = src;
            let mut rem = n;

            // Keep 1025–1280 off the align prologue: four unaligned blocks + rem.
            if n <= 1280 {
                while rem >= 256 {
                    copy_256_avx2(d, s);
                    d = d.add(256);
                    s = s.add(256);
                    rem -= 256;
                }
                copy_remainder_avx2(d, s, rem);
                return crate::arch::opaque(dest);
            }

            let misalign = (d as usize) & 31;
            if misalign != 0 {
                let advance = 32 - misalign;
                let first_v = _mm256_loadu_si256(s as *const __m256i);
                _mm256_storeu_si256(d as *mut __m256i, first_v);
                d = d.add(advance);
                s = s.add(advance);
                rem -= advance;
            }

            // Prefetch pays off only once the copy clearly spills L2. At 256KiB the
            // src+dst working set already equals a 512KiB L2 and prefetch just adds
            // contention, so gate above it; smaller copies keep the plain loop.
            if n > 512 * 1024 {
                while rem >= 256 {
                    // ~3 iterations ahead into L1 (T0). Prefetches never fault;
                    // `wrapping_add` keeps the out-of-range address computation defined.
                    _mm_prefetch(s.wrapping_add(768) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(s.wrapping_add(832) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(s.wrapping_add(896) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(s.wrapping_add(960) as *const i8, _MM_HINT_T0);
                    copy_256_aligned_avx2(d, s);
                    d = d.add(256);
                    s = s.add(256);
                    rem -= 256;
                }
            } else {
                while rem >= 256 {
                    copy_256_aligned_avx2(d, s);
                    d = d.add(256);
                    s = s.add(256);
                    rem -= 256;
                }
            }

            copy_remainder_avx2(d, s, rem);
            crate::arch::opaque(dest)
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn optimized_memcpy_avx2_nt(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        // SAFETY: the caller upholds this function's pointer contract.
        unsafe {
            let mut d = dest;
            let mut s = src;
            let mut rem = n;

            // Alignment prologue (NT stores require 32-byte alignment)
            let misalign = (d as usize) & 31;
            if misalign != 0 {
                let advance = 32 - misalign;
                // SAFETY: Unaligned load/store are valid for any alignment; caller
                // guarantees `src`/`dest` are valid for `n` bytes.
                let v = _mm256_loadu_si256(s as *const __m256i);
                _mm256_storeu_si256(d as *mut __m256i, v);
                d = d.add(advance);
                s = s.add(advance);
                rem -= advance;
            }

            // Main loop: non-temporal stores (bypass cache) + source prefetch.
            // 256B/iter matches the cached large path so we stay bandwidth-limited.
            while rem >= 256 {
                // Prefetch source ahead; dest is intentionally not cached (NT).
                _mm_prefetch(s.wrapping_add(768) as *const i8, _MM_HINT_T0);
                _mm_prefetch(s.wrapping_add(832) as *const i8, _MM_HINT_T0);
                _mm_prefetch(s.wrapping_add(896) as *const i8, _MM_HINT_T0);
                _mm_prefetch(s.wrapping_add(960) as *const i8, _MM_HINT_T0);

                // SAFETY: Unaligned loads are valid for any alignment; caller guarantees
                // `src` is readable for the loop span.
                let a0 = _mm256_loadu_si256(s as *const __m256i);
                let a1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
                let a2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
                let a3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
                let a4 = _mm256_loadu_si256(s.add(128) as *const __m256i);
                let a5 = _mm256_loadu_si256(s.add(160) as *const __m256i);
                let a6 = _mm256_loadu_si256(s.add(192) as *const __m256i);
                let a7 = _mm256_loadu_si256(s.add(224) as *const __m256i);

                // SAFETY: Non-temporal stores require 32-byte alignment; `d` is aligned
                // by the prologue and advances in 32-byte multiples.
                _mm256_stream_si256(d as *mut __m256i, a0);
                _mm256_stream_si256(d.add(32) as *mut __m256i, a1);
                _mm256_stream_si256(d.add(64) as *mut __m256i, a2);
                _mm256_stream_si256(d.add(96) as *mut __m256i, a3);
                _mm256_stream_si256(d.add(128) as *mut __m256i, a4);
                _mm256_stream_si256(d.add(160) as *mut __m256i, a5);
                _mm256_stream_si256(d.add(192) as *mut __m256i, a6);
                _mm256_stream_si256(d.add(224) as *mut __m256i, a7);

                d = d.add(256);
                s = s.add(256);
                rem -= 256;
            }

            // Tail with regular stores; rem < 256 and prior loop/prologue copied >= 32 bytes.
            copy_remainder_avx2(d, s, rem);

            // REQUIRED: fence ensures NT stores are visible before function returns
            // SAFETY: SFENCE orders prior non-temporal stores; required for correctness
            // before returning to callers that may observe the memory.
            _mm_sfence();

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
    fn test_memcpy_optimized_0_to_1024() {
        let mut src = [0u8; 1024];
        let mut dst = [0u8; 1024];
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = (i % 251) as u8; // prime to avoid patterns
        }

        for n in 0..=1024 {
            dst.fill(0);
            unsafe {
                memcpy(dst.as_mut_ptr(), src.as_ptr(), n);
            }
            assert_eq!(&dst[..n], &src[..n], "Failed at size {}", n);
            if n < 1024 {
                assert_eq!(dst[n], 0, "Overwrote at size {} (index {})", n, n);
            }
        }
    }

    #[test]
    fn test_memcpy_optimized_alignment() {
        let mut src_full = [0u8; 1100];
        let mut dst_full = [0u8; 1100];
        for (i, byte) in src_full.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }

        // Test various alignments for src and dst
        for src_off in 0..32 {
            for dst_off in 0..32 {
                for n in [
                    0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512,
                    1024,
                ] {
                    dst_full.fill(0);
                    unsafe {
                        memcpy(
                            dst_full.as_mut_ptr().add(dst_off),
                            src_full.as_ptr().add(src_off),
                            n,
                        );
                    }
                    assert_eq!(
                        &dst_full[dst_off..dst_off + n],
                        &src_full[src_off..src_off + n],
                        "Failed at size {} with src_off {} dst_off {}",
                        n,
                        src_off,
                        dst_off
                    );
                }
            }
        }
    }
}
