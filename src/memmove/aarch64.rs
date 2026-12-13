//! Tuned AArch64 NEON `memmove` kernels.
//!
//! Up to 128 bytes every leaf loads all bytes into registers before storing
//! any, so overlapping regions need no direction check. From 129 to 1024
//! bytes a write-once 64-byte pipelined loop with 16-byte-aligned stores runs
//! forwards ([`copy_fwd_long`], shared with `memcpy`) or backwards
//! ([`copy_bwd_long`]). Above that, disjoint copies delegate to `memcpy` and
//! overlapping ones use 32-byte dest-aligned software-pipelined 128-byte
//! loops with unpaired `ldr q` loads on `src`.

use core::arch::aarch64::*;

use crate::arch::load_q_off;
use crate::memcpy::{copy_fwd_long, copy_small_32_128, copy_tiny, memcpy};

/// Mirror image of [`copy_fwd_long`]: a 16-byte tail, 64-byte blocks stored
/// downwards at 16-byte-aligned destinations, then the first 64 bytes.
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n > 128` bytes,
/// and either the ranges are disjoint or `dest >= src`.
#[inline(always)]
unsafe fn copy_bwd_long(dest: *mut u8, src: *const u8, n: usize) {
    debug_assert!(n > 128);
    unsafe {
        let (send, dend) = (src.add(n), dest.add(n));
        let tail = vld1q_u8(send.sub(16));
        let k = dend.addr().wrapping_neg() & 15;
        // `d - 16` is the last 16-byte boundary before `dend`.
        let mut d = dend.add(k);
        let mut s = send.add(k);
        let mut a = vld1q_u8(s.sub(32));
        let mut b = vld1q_u8(s.sub(48));
        vst1q_u8(dend.sub(16), tail);
        let mut c = vld1q_u8(s.sub(64));
        let mut e = vld1q_u8(s.sub(80));
        // Bytes before the block held in `a..e`, less the 64-byte head;
        // may be negative by < 16.
        let mut left = (n + k) as isize - 144;
        while left > 0 {
            vst1q_u8(d.sub(32), a);
            vst1q_u8(d.sub(48), b);
            a = vld1q_u8(s.sub(96));
            b = vld1q_u8(s.sub(112));
            vst1q_u8(d.sub(64), c);
            vst1q_u8(d.sub(80), e);
            c = vld1q_u8(s.sub(128));
            e = vld1q_u8(s.sub(144));
            d = d.sub(64);
            s = s.sub(64);
            left -= 64;
        }
        // The block in `a, b` lies above `dest + 32 >= src + 32`, so the
        // lower half of the head may still be loaded after storing it; the
        // upper half must be loaded first.
        let h2 = vld1q_u8(src.add(32));
        let h3 = vld1q_u8(src.add(48));
        vst1q_u8(d.sub(32), a);
        vst1q_u8(d.sub(48), b);
        let h0 = vld1q_u8(src);
        let h1 = vld1q_u8(src.add(16));
        vst1q_u8(d.sub(64), c);
        vst1q_u8(d.sub(80), e);
        vst1q_u8(dest, h0);
        vst1q_u8(dest.add(16), h1);
        vst1q_u8(dest.add(32), h2);
        vst1q_u8(dest.add(48), h3);
    }
}

/// Copies `n` bytes from `src` to `dest`, allowing overlap; returns `dest`.
///
/// # Safety
///
/// `src` must be valid for reads and `dest` for writes of `n` bytes.
#[inline]
pub(crate) unsafe fn memmove(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe {
        if n <= 128 {
            if n < 32 {
                copy_tiny(dest, src, n);
            } else {
                copy_small_32_128(dest, src, n);
            }
            return crate::arch::opaque(dest);
        }
        let d = dest.addr();
        let s = src.addr();
        // `d - s >= n` (wrapping) covers disjoint ranges and `dest < src`.
        let forward = d.wrapping_sub(s) >= n;
        if n <= 1024 {
            if forward {
                copy_fwd_long(dest, src, n);
            } else {
                copy_bwd_long(dest, src, n);
            }
            return crate::arch::opaque(dest);
        }
        if d.abs_diff(s) >= n {
            return memcpy(dest, src, n);
        }
        if d == s {
            return crate::arch::opaque(dest);
        }
        if forward {
            memmove_forward_128(dest, src, n)
        } else {
            memmove_backward_128(dest, src, n)
        }
    }
}

/// Fixed-size NEON register chunk (128B) for the pipelined overlap loops.
trait Chunk: Copy {
    const BYTES: usize;
    unsafe fn load(s: *const u8) -> Self;
    unsafe fn store(self, d: *mut u8);
    unsafe fn store_rev(self, d: *mut u8);
    unsafe fn opaque_first(self) -> Self;
}

impl Chunk for [uint8x16_t; 8] {
    const BYTES: usize = 128;

    #[inline(always)]
    unsafe fn load(s: *const u8) -> Self {
        unsafe {
            [
                load_q_off::<0>(s),
                load_q_off::<16>(s),
                load_q_off::<32>(s),
                load_q_off::<48>(s),
                load_q_off::<64>(s),
                load_q_off::<80>(s),
                load_q_off::<96>(s),
                load_q_off::<112>(s),
            ]
        }
    }

    #[inline(always)]
    unsafe fn store(self, d: *mut u8) {
        unsafe {
            vst1q_u8(d, self[0]);
            vst1q_u8(d.add(16), self[1]);
            vst1q_u8(d.add(32), self[2]);
            vst1q_u8(d.add(48), self[3]);
            vst1q_u8(d.add(64), self[4]);
            vst1q_u8(d.add(80), self[5]);
            vst1q_u8(d.add(96), self[6]);
            vst1q_u8(d.add(112), self[7]);
        }
    }

    #[inline(always)]
    unsafe fn store_rev(self, d: *mut u8) {
        unsafe {
            vst1q_u8(d.add(112), self[7]);
            vst1q_u8(d.add(96), self[6]);
            vst1q_u8(d.add(80), self[5]);
            vst1q_u8(d.add(64), self[4]);
            vst1q_u8(d.add(48), self[3]);
            vst1q_u8(d.add(32), self[2]);
            vst1q_u8(d.add(16), self[1]);
            vst1q_u8(d, self[0]);
        }
    }

    #[inline(always)]
    unsafe fn opaque_first(mut self) -> Self {
        self[0] = unsafe { crate::arch::opaque_v128(self[0]) };
        self
    }
}

/// Forward overlap (`dest < src`, `n > 2 * C::BYTES`): save 32B head, align `d`
/// up to 32B so `stp q, q` is always 32B-aligned, software-pipelined `C::BYTES`
/// loop with zero-branch overlapping tail.
#[inline(always)]
unsafe fn memmove_forward_g<C: Chunk>(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe {
        debug_assert!(n > 2 * C::BYTES);
        let head0 = vld1q_u8(src);
        let head1 = vld1q_u8(src.add(16));
        let align = 32 - (dest.addr() & 31);
        let mut s = src.add(align);
        let mut d = dest.add(align);
        let mut rem = n - align;

        let mut cur = C::load(s);
        s = s.add(C::BYTES);
        rem -= C::BYTES;

        while rem > C::BYTES {
            cur.opaque_first().store(d);
            d = d.add(C::BYTES);
            cur = C::load(s);
            s = s.add(C::BYTES);
            rem -= C::BYTES;
        }

        // Load final tail BEFORE storing the buffered chunk so overlap is safe.
        let tail = C::load(src.add(n - C::BYTES));
        cur.store(d);
        tail.store(dest.add(n - C::BYTES));
        vst1q_u8(dest, head0);
        vst1q_u8(dest.add(16), head1);
        crate::arch::opaque(dest)
    }
}

/// Backward overlap (`dest > src`, `n > 2 * C::BYTES`): save 32B tail, align
/// `dest + n` down to 32B so `stp q, q` is always 32B-aligned, software-pipelined
/// `C::BYTES` loop with zero-branch overlapping head.
#[inline(always)]
unsafe fn memmove_backward_g<C: Chunk>(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe {
        debug_assert!(n > 2 * C::BYTES);
        let d_end = dest.add(n);
        let s_end = src.add(n);
        let tail0 = vld1q_u8(s_end.sub(32));
        let tail1 = vld1q_u8(s_end.sub(16));
        let back = {
            let r = d_end.addr() & 31;
            if r == 0 { 32 } else { r }
        };
        let mut s = s_end.sub(back + C::BYTES);
        let mut d = d_end.sub(back);
        let mut rem = n - back - C::BYTES;

        let mut cur = C::load(s);

        while rem > C::BYTES {
            d = d.sub(C::BYTES);
            cur.opaque_first().store_rev(d);
            s = s.sub(C::BYTES);
            rem -= C::BYTES;
            cur = C::load(s);
        }

        // Load final head BEFORE storing the buffered chunk so overlap is safe.
        let head = C::load(src);
        cur.store_rev(d.sub(C::BYTES));
        head.store(dest);
        vst1q_u8(d_end.sub(32), tail0);
        vst1q_u8(d_end.sub(16), tail1);
        crate::arch::opaque(dest)
    }
}

#[inline(never)]
unsafe fn memmove_forward_128(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe { memmove_forward_g::<[uint8x16_t; 8]>(dest, src, n) }
}

#[inline(never)]
unsafe fn memmove_backward_128(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe { memmove_backward_g::<[uint8x16_t; 8]>(dest, src, n) }
}
