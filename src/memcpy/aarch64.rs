//! Tuned AArch64 NEON `memcpy` kernels.
//!
//! Uses 16-byte `vld1q_u8`/`vst1q_u8` operations (which LLVM pairs into
//! 32-byte `ldp q`/`stp q` instructions) with branch-light overlapping size
//! classes up to 512 bytes and a 16-byte dest-aligned 128-byte streaming loop
//! for larger buffers. Leaves up to 128 bytes perform every load before every
//! store, so `memmove` reuses `copy_tiny` and `copy_small_32_128` directly.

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
        } else if n <= 256 {
            copy_129_256(dest, src, n);
        } else if n <= 512 {
            copy_257_512(dest, src, n);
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

/// Exact 256-byte disjoint copy (two 128-byte blocks, keeping live Q-regs at 8).
#[inline(always)]
unsafe fn copy_256(d: *mut u8, s: *const u8) {
    unsafe {
        copy_128(d, s);
        copy_128(d.add(128), s.add(128));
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

/// Disjoint copy for `129 <= n <= 256`: stores head while loading tail.
#[inline(always)]
unsafe fn copy_129_256(dest: *mut u8, src: *const u8, n: usize) {
    unsafe {
        copy_128(dest, src);
        if n <= 192 {
            copy_64(dest.add(n - 64), src.add(n - 64));
        } else {
            copy_128(dest.add(n - 128), src.add(n - 128));
        }
    }
}

/// Disjoint copy for `257 <= n <= 512`.
#[inline(always)]
unsafe fn copy_257_512(dest: *mut u8, src: *const u8, n: usize) {
    unsafe {
        copy_256(dest, src);
        if n <= 320 {
            copy_64(dest.add(n - 64), src.add(n - 64));
        } else if n <= 384 {
            copy_128(dest.add(n - 128), src.add(n - 128));
        } else {
            copy_256(dest.add(n - 256), src.add(n - 256));
        }
    }
}

/// Disjoint copy for `n > 512`: 32-byte dest-aligned 128-byte loop with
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
