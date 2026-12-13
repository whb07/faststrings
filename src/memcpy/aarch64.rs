//! Tuned AArch64 NEON `memcpy` kernels.
//!
//! Uses 16-byte `vld1q_u8`/`vst1q_u8` operations (which LLVM pairs into
//! 32-byte `ldp q`/`stp q` instructions): overlapping load-all/store-all
//! leaves up to 128 bytes, a write-once 64-byte pipelined loop with
//! 16-byte-aligned stores up to 1024 bytes, and a 32-byte dest-aligned
//! 128-byte streaming loop for larger buffers. Leaves up to 128 bytes
//! perform every load before every store, so `memmove` reuses `copy_tiny`
//! and `copy_small_32_128` directly.

use core::arch::aarch64::*;

use super::copy_tiny;

/// Copies `n` bytes from `src` to `dest` and returns `opaque(dest)`.
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n` bytes, and the
/// two ranges must not overlap.
#[inline]
pub(crate) unsafe fn memcpy(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe {
        if n < 32 {
            copy_tiny(dest, src, n);
        } else if n <= 128 {
            copy_small_32_128(dest, src, n);
        } else if n <= 1024 {
            copy_fwd_long(dest, src, n);
        } else {
            return copy_large(dest, src, n);
        }
    }
    crate::arch::opaque(dest)
}

/// Exact 64-byte copy (load-all/store-all).
#[inline(always)]
unsafe fn copy_64(d: *mut u8, s: *const u8) {
    unsafe {
        let v0 = vld1q_u8(s);
        let v1 = vld1q_u8(s.add(16));
        let v2 = vld1q_u8(s.add(32));
        let v3 = vld1q_u8(s.add(48));
        vst1q_u8(d, v0);
        vst1q_u8(d.add(16), v1);
        vst1q_u8(d.add(32), v2);
        vst1q_u8(d.add(48), v3);
    }
}

/// Exact 128-byte copy (load-all/store-all).
#[inline(always)]
unsafe fn copy_128(d: *mut u8, s: *const u8) {
    unsafe {
        let v0 = vld1q_u8(s);
        let v1 = vld1q_u8(s.add(16));
        let v2 = vld1q_u8(s.add(32));
        let v3 = vld1q_u8(s.add(48));
        let v4 = vld1q_u8(s.add(64));
        let v5 = vld1q_u8(s.add(80));
        let v6 = vld1q_u8(s.add(96));
        let v7 = vld1q_u8(s.add(112));
        vst1q_u8(d, v0);
        vst1q_u8(d.add(16), v1);
        vst1q_u8(d.add(32), v2);
        vst1q_u8(d.add(48), v3);
        vst1q_u8(d.add(64), v4);
        vst1q_u8(d.add(80), v5);
        vst1q_u8(d.add(96), v6);
        vst1q_u8(d.add(112), v7);
    }
}

/// Overlapping copy for `32 <= n <= 128` (all loads precede stores).
#[inline(always)]
pub(crate) unsafe fn copy_small_32_128(dest: *mut u8, src: *const u8, n: usize) {
    unsafe {
        if n <= 64 {
            let v0 = vld1q_u8(src);
            let v1 = vld1q_u8(src.add(16));
            let t0 = vld1q_u8(src.add(n - 32));
            let t1 = vld1q_u8(src.add(n - 16));
            vst1q_u8(dest, v0);
            vst1q_u8(dest.add(16), v1);
            vst1q_u8(dest.add(n - 32), t0);
            vst1q_u8(dest.add(n - 16), t1);
            return;
        }
        let v0 = vld1q_u8(src);
        let v1 = vld1q_u8(src.add(16));
        let v2 = vld1q_u8(src.add(32));
        let v3 = vld1q_u8(src.add(48));
        let t0 = vld1q_u8(src.add(n - 64));
        let t1 = vld1q_u8(src.add(n - 48));
        let t2 = vld1q_u8(src.add(n - 32));
        let t3 = vld1q_u8(src.add(n - 16));
        vst1q_u8(dest, v0);
        vst1q_u8(dest.add(16), v1);
        vst1q_u8(dest.add(32), v2);
        vst1q_u8(dest.add(48), v3);
        vst1q_u8(dest.add(n - 64), t0);
        vst1q_u8(dest.add(n - 48), t1);
        vst1q_u8(dest.add(n - 32), t2);
        vst1q_u8(dest.add(n - 16), t3);
    }
}

/// Forward copy for `n > 128` that writes every byte about once: a 16-byte
/// head, then 64-byte blocks stored at 16-byte-aligned destinations (no
/// store straddles a cache line), then the last 64 bytes from the end.
///
/// Each block is loaded before the previous one is stored, and the tail is
/// loaded before the last block is stored, so this is also correct for
/// overlapping ranges with `dest <= src` (`memmove` uses it for those).
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n > 128` bytes,
/// and either the ranges are disjoint or `dest <= src`.
#[inline(always)]
pub(crate) unsafe fn copy_fwd_long(dest: *mut u8, src: *const u8, n: usize) {
    debug_assert!(n > 128);
    unsafe {
        let head = vld1q_u8(src);
        let t = dest.addr() & 15;
        // `d + 16` is the first 16-byte boundary after `dest`.
        let mut d = dest.sub(t);
        let mut s = src.sub(t);
        let mut a = vld1q_u8(s.add(16));
        let mut b = vld1q_u8(s.add(32));
        vst1q_u8(dest, head);
        let mut c = vld1q_u8(s.add(48));
        let mut e = vld1q_u8(s.add(64));
        // Bytes after the block held in `a..e`, less the 64-byte tail;
        // may be negative by < 16.
        let mut left = (n + t) as isize - 144;
        while left > 0 {
            vst1q_u8(d.add(16), a);
            vst1q_u8(d.add(32), b);
            a = vld1q_u8(s.add(80));
            b = vld1q_u8(s.add(96));
            vst1q_u8(d.add(48), c);
            vst1q_u8(d.add(64), e);
            c = vld1q_u8(s.add(112));
            e = vld1q_u8(s.add(128));
            d = d.add(64);
            s = s.add(64);
            left -= 64;
        }
        let (send, dend) = (src.add(n), dest.add(n));
        let t0 = vld1q_u8(send.sub(64));
        let t1 = vld1q_u8(send.sub(48));
        vst1q_u8(d.add(16), a);
        vst1q_u8(d.add(32), b);
        let t2 = vld1q_u8(send.sub(32));
        let t3 = vld1q_u8(send.sub(16));
        vst1q_u8(d.add(48), c);
        vst1q_u8(d.add(64), e);
        vst1q_u8(dend.sub(64), t0);
        vst1q_u8(dend.sub(48), t1);
        vst1q_u8(dend.sub(32), t2);
        vst1q_u8(dend.sub(16), t3);
    }
}

/// Disjoint copy for `n > 1024`: 32-byte dest-aligned 128-byte loop with
/// overlapping tail.
#[inline(never)]
unsafe fn copy_large(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe {
        // Align `d` up to 32 bytes with an overlapping 32B head copy so
        // paired `stp q, q` stores in the main loop never straddle a 32B/64B boundary.
        let h0 = vld1q_u8(src);
        let h1 = vld1q_u8(src.add(16));
        vst1q_u8(dest, h0);
        vst1q_u8(dest.add(16), h1);
        let advance = 32 - (dest.addr() & 31);
        let mut d = dest.add(advance);
        let mut s = src.add(advance);
        let mut rem = n - advance;

        while rem >= 128 {
            let v0 = crate::arch::opaque_v128(vld1q_u8(s));
            let v1 = vld1q_u8(s.add(16));
            let v2 = vld1q_u8(s.add(32));
            let v3 = vld1q_u8(s.add(48));
            let v4 = vld1q_u8(s.add(64));
            let v5 = vld1q_u8(s.add(80));
            let v6 = vld1q_u8(s.add(96));
            let v7 = vld1q_u8(s.add(112));
            vst1q_u8(d, v0);
            vst1q_u8(d.add(16), v1);
            vst1q_u8(d.add(32), v2);
            vst1q_u8(d.add(48), v3);
            vst1q_u8(d.add(64), v4);
            vst1q_u8(d.add(80), v5);
            vst1q_u8(d.add(96), v6);
            vst1q_u8(d.add(112), v7);
            d = d.add(128);
            s = s.add(128);
            rem -= 128;
        }

        if rem > 0 {
            if rem <= 64 {
                copy_64(dest.add(n - 64), src.add(n - 64));
            } else {
                copy_128(dest.add(n - 128), src.add(n - 128));
            }
        }

        crate::arch::opaque(dest)
    }
}
