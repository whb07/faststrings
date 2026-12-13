//! `memmove` kernels: load-all/store-all AVX2 leaves up to 257 bytes,
//! glibc-style forward/backward loops for larger overlaps, `memcpy` for
//! disjoint ranges, and an SSE2 fallback for CPUs without AVX2.

use core::arch::x86_64::*;

use crate::arch::dispatch;
use crate::memcpy::{copy_tiny, memcpy_avx2};

/// Copies `n` bytes from `src` to `dest`, allowing overlap; returns `dest`.
///
/// Dispatch (AVX2):
/// - `n < 32`: GPR / SSE2 load-all/store-all ladder
/// - `32..=128`, exact `256` and `257`: load-all/store-all leaves
/// - other `n <= 256`: `memcpy` leaves (all loads precede stores)
/// - disjoint ranges: `memcpy` (non-temporal stores for huge copies)
/// - overlapping `n > 257`: glibc-style head/tail + aligned 128-byte loop,
///   forward or backward
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n` bytes.
#[inline(always)]
pub(crate) unsafe fn memmove(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    dispatch!(memmove_avx2, memmove_sse2; dest, src, n)
}

#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn memmove_avx2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe { memmove_avx2_body(dest, src, n) };
    crate::arch::opaque(dest)
}

#[inline(always)]
unsafe fn memmove_avx2_body(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller. The leaves below load every byte
    // before storing any, so they are overlap-safe.
    unsafe {
        if n <= 256 {
            if n == 64 {
                return memmove_exact_64_avx2(dest, src);
            }
            if n < 32 {
                return copy_tiny(dest, src, n);
            }
            if n == 32 {
                return memmove_exact_32_avx2(dest, src);
            }
            if n <= 128 {
                if n == 128 {
                    return memmove_exact_128_avx2(dest, src);
                }
                if n < 64 {
                    return memmove_33_63_avx2(dest, src, n);
                }
                return memmove_65_127_avx2(dest, src, n);
            }
            if n == 256 {
                return memmove_exact_256_avx2(dest, src);
            }
            return memcpy_avx2(dest, src, n);
        }
        if n == 257 {
            return memmove_exact_257_avx2(dest, src);
        }
        if core::ptr::eq(dest as *const u8, src) {
            return dest;
        }
        memmove_large_avx2(dest, src, n)
    }
}

/// SSE2 fallback (correctness path).
#[cfg_attr(target_feature = "avx2", allow(dead_code))]
#[inline(never)]
pub(crate) unsafe fn memmove_sse2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe { memmove_sse2_body(dest, src, n) };
    crate::arch::opaque(dest)
}

#[inline(always)]
unsafe fn memmove_sse2_body(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller; all accesses lie in [0, n).
    unsafe {
        if n < 32 {
            return copy_tiny(dest, src, n);
        }
        let (d, s) = (dest as usize, src as usize);
        if d <= s || d >= s + n {
            // Disjoint, or a forward overlap that memcpy_sse2 handles.
            return crate::memcpy::memcpy_sse2(dest, src, n);
        }
        // Backward overlap: copy 16-byte blocks from the top down; the head
        // is loaded first because the last block may overwrite its source.
        let head = _mm_loadu_si128(src.cast());
        let mut j = n;
        while j >= 32 {
            j -= 16;
            let v = _mm_loadu_si128(src.add(j).cast());
            _mm_storeu_si128(dest.add(j).cast(), v);
        }
        let v = _mm_loadu_si128(src.add(j - 16).cast());
        _mm_storeu_si128(dest.add(j - 16).cast(), v);
        _mm_storeu_si128(dest.cast(), head);
        dest
    }
}

/// Exact 32-byte leaf. Memcpy's generic 32–63B shape performs overlapping
/// head/tail stores; at exactly one vector those stores are redundant.
#[inline(always)]
unsafe fn memmove_exact_32_avx2(dest: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let value = _mm256_loadu_si256(src as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, value);
        dest
    }
}

/// Overlap-safe 33–63B leaf using one vector from each end.
#[inline(always)]
unsafe fn memmove_33_63_avx2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let head = _mm256_loadu_si256(src as *const __m256i);
        let tail = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, head);
        _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, tail);
        dest
    }
}

/// Overlap-safe 65–127B leaf using two vectors from each end.
#[inline(always)]
unsafe fn memmove_65_127_avx2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let h0 = _mm256_loadu_si256(src as *const __m256i);
        let h1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let t0 = _mm256_loadu_si256(src.add(n - 64) as *const __m256i);
        let t1 = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, h0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, h1);
        _mm256_storeu_si256(dest.add(n - 64) as *mut __m256i, t0);
        _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, t1);
        dest
    }
}

/// Exact 128-byte load-all/store-all leaf.
#[inline(always)]
unsafe fn memmove_exact_128_avx2(dest: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v0 = _mm256_loadu_si256(src as *const __m256i);
        let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, v0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, v1);
        _mm256_storeu_si256(dest.add(64) as *mut __m256i, v2);
        _mm256_storeu_si256(dest.add(96) as *mut __m256i, v3);
        dest
    }
}

/// Exact 64-byte load-all/store-all leaf. This is overlap-safe and avoids
/// re-running memcpy's generic size ladder for a common cache-line move.
#[inline(always)]
unsafe fn memmove_exact_64_avx2(dest: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v0 = _mm256_loadu_si256(src as *const __m256i);
        let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, v0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, v1);
        dest
    }
}

/// Exact 256-byte load-all/store-all leaf. Keeping all eight vectors live
/// preserves memmove semantics for either overlap direction.
#[inline(always)]
unsafe fn memmove_exact_256_avx2(dest: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v0 = _mm256_loadu_si256(src as *const __m256i);
        let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
        let v4 = _mm256_loadu_si256(src.add(128) as *const __m256i);
        let v5 = _mm256_loadu_si256(src.add(160) as *const __m256i);
        let v6 = _mm256_loadu_si256(src.add(192) as *const __m256i);
        let v7 = _mm256_loadu_si256(src.add(224) as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, v0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, v1);
        _mm256_storeu_si256(dest.add(64) as *mut __m256i, v2);
        _mm256_storeu_si256(dest.add(96) as *mut __m256i, v3);
        _mm256_storeu_si256(dest.add(128) as *mut __m256i, v4);
        _mm256_storeu_si256(dest.add(160) as *mut __m256i, v5);
        _mm256_storeu_si256(dest.add(192) as *mut __m256i, v6);
        _mm256_storeu_si256(dest.add(224) as *mut __m256i, v7);
        dest
    }
}

/// Exact 257-byte load-all/store-all leaf. Eight YMM registers plus one GPR
/// fit without spills, avoiding the large overlap loop at this cliff edge.
#[inline(always)]
unsafe fn memmove_exact_257_avx2(dest: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v0 = _mm256_loadu_si256(src as *const __m256i);
        let v1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
        let v4 = _mm256_loadu_si256(src.add(128) as *const __m256i);
        let v5 = _mm256_loadu_si256(src.add(160) as *const __m256i);
        let v6 = _mm256_loadu_si256(src.add(192) as *const __m256i);
        let v7 = _mm256_loadu_si256(src.add(224) as *const __m256i);
        let tail = src.add(256).read();
        _mm256_storeu_si256(dest as *mut __m256i, v0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, v1);
        _mm256_storeu_si256(dest.add(64) as *mut __m256i, v2);
        _mm256_storeu_si256(dest.add(96) as *mut __m256i, v3);
        _mm256_storeu_si256(dest.add(128) as *mut __m256i, v4);
        _mm256_storeu_si256(dest.add(160) as *mut __m256i, v5);
        _mm256_storeu_si256(dest.add(192) as *mut __m256i, v6);
        _mm256_storeu_si256(dest.add(224) as *mut __m256i, v7);
        dest.add(256).write(tail);
        dest
    }
}

/// Exact 512-byte non-overlap leaf. Reusing eight registers per half avoids
/// the spills of a 16-register load-all implementation.
#[inline(always)]
unsafe fn memcpy_exact_512_avx2(dest: *mut u8, src: *const u8) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let a0 = _mm256_loadu_si256(src as *const __m256i);
        let a1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let a2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
        let a3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
        let a4 = _mm256_loadu_si256(src.add(128) as *const __m256i);
        let a5 = _mm256_loadu_si256(src.add(160) as *const __m256i);
        let a6 = _mm256_loadu_si256(src.add(192) as *const __m256i);
        let a7 = _mm256_loadu_si256(src.add(224) as *const __m256i);
        _mm256_storeu_si256(dest as *mut __m256i, a0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, a1);
        _mm256_storeu_si256(dest.add(64) as *mut __m256i, a2);
        _mm256_storeu_si256(dest.add(96) as *mut __m256i, a3);
        _mm256_storeu_si256(dest.add(128) as *mut __m256i, a4);
        _mm256_storeu_si256(dest.add(160) as *mut __m256i, a5);
        _mm256_storeu_si256(dest.add(192) as *mut __m256i, a6);
        _mm256_storeu_si256(dest.add(224) as *mut __m256i, a7);

        let b0 = _mm256_loadu_si256(src.add(256) as *const __m256i);
        let b1 = _mm256_loadu_si256(src.add(288) as *const __m256i);
        let b2 = _mm256_loadu_si256(src.add(320) as *const __m256i);
        let b3 = _mm256_loadu_si256(src.add(352) as *const __m256i);
        let b4 = _mm256_loadu_si256(src.add(384) as *const __m256i);
        let b5 = _mm256_loadu_si256(src.add(416) as *const __m256i);
        let b6 = _mm256_loadu_si256(src.add(448) as *const __m256i);
        let b7 = _mm256_loadu_si256(src.add(480) as *const __m256i);
        _mm256_storeu_si256(dest.add(256) as *mut __m256i, b0);
        _mm256_storeu_si256(dest.add(288) as *mut __m256i, b1);
        _mm256_storeu_si256(dest.add(320) as *mut __m256i, b2);
        _mm256_storeu_si256(dest.add(352) as *mut __m256i, b3);
        _mm256_storeu_si256(dest.add(384) as *mut __m256i, b4);
        _mm256_storeu_si256(dest.add(416) as *mut __m256i, b5);
        _mm256_storeu_si256(dest.add(448) as *mut __m256i, b6);
        _mm256_storeu_si256(dest.add(480) as *mut __m256i, b7);
        dest
    }
}

#[target_feature(enable = "avx2")]
unsafe fn memmove_large_avx2(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let d = dest as usize;
        let s = src as usize;

        if d < s {
            let delta = s - d;
            if delta >= n {
                if n == 512 {
                    return memcpy_exact_512_avx2(dest, src);
                }
                return memcpy_avx2(dest, src, n);
            }
            memmove_forward_avx2(dest, src, n);
            return dest;
        }

        let delta = d - s;
        if delta >= n {
            if n == 512 {
                return memcpy_exact_512_avx2(dest, src);
            }
            return memcpy_avx2(dest, src, n);
        }
        memmove_backward_avx2(dest, src, n);
        dest
    }
}

#[inline(always)]
unsafe fn copy_128_a(d: *mut u8, s: *const u8) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        let v0 = _mm256_loadu_si256(s as *const __m256i);
        let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
        let v2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
        let v3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
        // SAFETY: caller guarantees `d` is 32-byte aligned.
        _mm256_store_si256(d as *mut __m256i, v0);
        _mm256_store_si256(d.add(32) as *mut __m256i, v1);
        _mm256_store_si256(d.add(64) as *mut __m256i, v2);
        _mm256_store_si256(d.add(96) as *mut __m256i, v3);
    }
}

/// Glibc-style forward memmove: save 32B head + 128B tail, dest-align, 128B
/// aligned body, then write tail and head. Safe for any forward overlap.
#[target_feature(enable = "avx2")]
unsafe fn memmove_forward_avx2(dest: *mut u8, src: *const u8, n: usize) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        debug_assert!(n > 256);

        // First VEC + last 4 VECs (glibc more_8x_vec_forward).
        let head = _mm256_loadu_si256(src as *const __m256i);
        let t0 = _mm256_loadu_si256(src.add(n - 128) as *const __m256i);
        let t1 = _mm256_loadu_si256(src.add(n - 96) as *const __m256i);
        let t2 = _mm256_loadu_si256(src.add(n - 64) as *const __m256i);
        let t3 = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);

        let dst0 = dest;
        // Align dest up to 32B; adjust src by the same byte delta.
        let align = 32 - ((dest as usize) & 31);
        let mut d = dest.add(align);
        let mut s = src.add(align);
        // End pointer: last store address for the 128B tail window (glibc rdx).
        let end = dest.add(n - 128);

        while d < end {
            copy_128_a(d, s);
            d = d.add(128);
            s = s.add(128);
        }

        _mm256_storeu_si256(dst0.add(n - 128) as *mut __m256i, t0);
        _mm256_storeu_si256(dst0.add(n - 96) as *mut __m256i, t1);
        _mm256_storeu_si256(dst0.add(n - 64) as *mut __m256i, t2);
        _mm256_storeu_si256(dst0.add(n - 32) as *mut __m256i, t3);
        _mm256_storeu_si256(dst0 as *mut __m256i, head);
    }
}

/// Glibc-style backward memmove: save 128B head + 32B tail, align the last
/// 128B block start down, copy high→low while block_start > dest, then write
/// head and tail. Matches `more_8x_vec_backward` loop geometry.
#[target_feature(enable = "avx2")]
unsafe fn memmove_backward_avx2(dest: *mut u8, src: *const u8, n: usize) {
    // SAFETY: the caller upholds this function's pointer contract.
    unsafe {
        debug_assert!(n > 256);

        let h0 = _mm256_loadu_si256(src as *const __m256i);
        let h1 = _mm256_loadu_si256(src.add(32) as *const __m256i);
        let h2 = _mm256_loadu_si256(src.add(64) as *const __m256i);
        let h3 = _mm256_loadu_si256(src.add(96) as *const __m256i);
        let tail = _mm256_loadu_si256(src.add(n - 32) as *const __m256i);

        // glibc: lea -129(dst,n), and $-32 → start of last aligned 128B block.
        let mut d = (((dest as usize) + n - 129) & !31) as *mut u8;
        let mut s = src.add(d as usize - dest as usize);

        while (d as usize) > (dest as usize) {
            // High→low within the block (glibc `loop_4x_vec_backward`).
            let v3 = _mm256_loadu_si256(s.add(96) as *const __m256i);
            let v2 = _mm256_loadu_si256(s.add(64) as *const __m256i);
            let v1 = _mm256_loadu_si256(s.add(32) as *const __m256i);
            let v0 = _mm256_loadu_si256(s as *const __m256i);
            _mm256_store_si256(d.add(96) as *mut __m256i, v3);
            _mm256_store_si256(d.add(64) as *mut __m256i, v2);
            _mm256_store_si256(d.add(32) as *mut __m256i, v1);
            _mm256_store_si256(d as *mut __m256i, v0);
            d = d.sub(128);
            s = s.sub(128);
        }

        _mm256_storeu_si256(dest as *mut __m256i, h0);
        _mm256_storeu_si256(dest.add(32) as *mut __m256i, h1);
        _mm256_storeu_si256(dest.add(64) as *mut __m256i, h2);
        _mm256_storeu_si256(dest.add(96) as *mut __m256i, h3);
        _mm256_storeu_si256(dest.add(n - 32) as *mut __m256i, tail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_buf(len: usize) -> std::vec::Vec<u8> {
        let mut buf = std::vec![0u8; len];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        buf
    }

    fn check_case(buf_len: usize, src_off: usize, dst_off: usize, n: usize) {
        assert!(src_off + n <= buf_len);
        assert!(dst_off + n <= buf_len);
        let mut got = make_buf(buf_len);
        let mut expected = got.clone();

        unsafe {
            memmove(got.as_mut_ptr().add(dst_off), got.as_ptr().add(src_off), n);
            core::ptr::copy(
                expected.as_ptr().add(src_off),
                expected.as_mut_ptr().add(dst_off),
                n,
            );
        }

        assert_eq!(
            got, expected,
            "mismatch src_off={src_off} dst_off={dst_off} n={n}"
        );
    }

    #[test]
    fn test_memmove_non_overlap() {
        for n in [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            511, 512, 513, 1023, 1024, 4096,
        ] {
            check_case(n + 4096 + 64, 0, 4096, n);
            check_case(n + 4200 + 64, 17, 4200, n);
        }
    }

    #[test]
    fn test_memmove_overlap_forward() {
        for n in [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            511, 512, 513, 1023, 1024, 4096,
        ] {
            check_case(8192, 1, 0, n);
            check_case(8192, 7, 0, n);
            check_case(8192, 31, 0, n);
            check_case(8192, 32, 0, n);
            check_case(8192, 128, 0, n);
        }
    }

    #[test]
    fn test_memmove_overlap_backward() {
        for n in [
            0usize, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            511, 512, 513, 1023, 1024, 4096,
        ] {
            check_case(8192, 0, 1, n);
            check_case(8192, 0, 7, n);
            check_case(8192, 0, 31, n);
            check_case(8192, 0, 32, n);
            check_case(8192, 0, 128, n);
        }
    }

    #[test]
    fn test_memmove_fwd_memcpy_safe_delta() {
        for &(delta, n) in &[
            (32usize, 257usize),
            (32, 4096),
            (32, 65536),
            (64, 1024),
            (128, 65536),
        ] {
            check_case(delta + n + 64, delta, 0, n);
        }
    }

    #[test]
    fn test_memmove_large_overlap_unaligned() {
        for &(src_off, dst_off, n) in &[
            (1usize, 0usize, 257usize),
            (1, 0, 513),
            (17, 0, 1024),
            (0, 1, 257),
            (0, 17, 1024),
            (3, 19, 4096),
            (19, 3, 4096),
            (1, 0, 65536),
            (0, 1, 65536),
        ] {
            let buf_len = src_off.max(dst_off) + n + 64;
            check_case(buf_len, src_off, dst_off, n);
        }
    }

    #[test]
    fn test_memmove_same_pointer() {
        for &n in &[0usize, 1, 64, 256, 257, 4096] {
            let mut buf = make_buf(n.max(1) + 16);
            let expected = buf.clone();
            unsafe {
                memmove(buf.as_mut_ptr(), buf.as_ptr(), n);
            }
            assert_eq!(&buf[..n.max(1) + 16], &expected[..n.max(1) + 16]);
        }
    }
}
