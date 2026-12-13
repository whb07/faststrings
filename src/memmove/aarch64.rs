//! Tuned AArch64 NEON `memmove` kernels.
//!
//! Up to 256 bytes every leaf loads all bytes into caller-saved NEON registers
//! (`v0..v7`, `v16..v23`) before storing any, so overlapping regions need no
//! direction check or loop. Larger disjoint copies delegate directly to
//! `memcpy`; overlapping regions use 32-byte dest-aligned software-pipelined
//! 64-byte (`257..=1024`) and 128-byte (`> 1024`) loops with unpaired `ldr q`
//! loads on `src` (preventing backward/unaligned `ldp q, q` stalls) and
//! zero-branch overlapping tails.

use core::arch::aarch64::*;

use crate::arch::load_q_off;
use crate::memcpy::{copy_small_32_128, copy_tiny, memcpy};

/// Overlap-safe copy for `129 <= n <= 256`: loads all bytes into caller-saved
/// NEON registers before storing any, so forward/backward overlap needs no
/// direction branch or loop.
#[inline(always)]
unsafe fn copy_overlap_129_256(dest: *mut u8, src: *const u8, n: usize) {
    unsafe {
        if n <= 192 {
            let a0 = load_q_off::<0>(src);
            let a1 = load_q_off::<16>(src);
            let a2 = load_q_off::<32>(src);
            let a3 = load_q_off::<48>(src);
            let b0 = load_q_off::<64>(src);
            let b1 = load_q_off::<80>(src);
            let b2 = load_q_off::<96>(src);
            let b3 = load_q_off::<112>(src);
            let ts = src.add(n - 64);
            let t0 = load_q_off::<0>(ts);
            let t1 = load_q_off::<16>(ts);
            let t2 = load_q_off::<32>(ts);
            let t3 = load_q_off::<48>(ts);
            vst1q_u8(dest, a0);
            vst1q_u8(dest.add(16), a1);
            vst1q_u8(dest.add(32), a2);
            vst1q_u8(dest.add(48), a3);
            vst1q_u8(dest.add(64), b0);
            vst1q_u8(dest.add(80), b1);
            vst1q_u8(dest.add(96), b2);
            vst1q_u8(dest.add(112), b3);
            let td = dest.add(n - 64);
            vst1q_u8(td, t0);
            vst1q_u8(td.add(16), t1);
            vst1q_u8(td.add(32), t2);
            vst1q_u8(td.add(48), t3);
            return;
        }
        let a0 = load_q_off::<0>(src);
        let a1 = load_q_off::<16>(src);
        let a2 = load_q_off::<32>(src);
        let a3 = load_q_off::<48>(src);
        let a4 = load_q_off::<64>(src);
        let a5 = load_q_off::<80>(src);
        let a6 = load_q_off::<96>(src);
        let a7 = load_q_off::<112>(src);
        let ts = src.add(n - 128);
        let t0 = load_q_off::<0>(ts);
        let t1 = load_q_off::<16>(ts);
        let t2 = load_q_off::<32>(ts);
        let t3 = load_q_off::<48>(ts);
        let t4 = load_q_off::<64>(ts);
        let t5 = load_q_off::<80>(ts);
        let t6 = load_q_off::<96>(ts);
        let t7 = load_q_off::<112>(ts);
        vst1q_u8(dest, a0);
        vst1q_u8(dest.add(16), a1);
        vst1q_u8(dest.add(32), a2);
        vst1q_u8(dest.add(48), a3);
        vst1q_u8(dest.add(64), a4);
        vst1q_u8(dest.add(80), a5);
        vst1q_u8(dest.add(96), a6);
        vst1q_u8(dest.add(112), a7);
        let td = dest.add(n - 128);
        vst1q_u8(td, t0);
        vst1q_u8(td.add(16), t1);
        vst1q_u8(td.add(32), t2);
        vst1q_u8(td.add(48), t3);
        vst1q_u8(td.add(64), t4);
        vst1q_u8(td.add(80), t5);
        vst1q_u8(td.add(96), t6);
        vst1q_u8(td.add(112), t7);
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
        if n <= 256 {
            copy_overlap_129_256(dest, src, n);
            return crate::arch::opaque(dest);
        }
        let d = dest.addr();
        let s = src.addr();
        if d.abs_diff(s) >= n {
            return memcpy(dest, src, n);
        }
        if d == s {
            return crate::arch::opaque(dest);
        }
        if d < s {
            if n <= 1024 {
                memmove_forward_64(dest, src, n)
            } else {
                memmove_forward_128(dest, src, n)
            }
        } else if n <= 1024 {
            memmove_backward_64(dest, src, n)
        } else {
            memmove_backward_128(dest, src, n)
        }
    }
}

/// Fixed-size NEON register chunk (64B or 128B) for pipelined overlap loops.
trait Chunk: Copy {
    const BYTES: usize;
    unsafe fn load(s: *const u8) -> Self;
    unsafe fn store(self, d: *mut u8);
    unsafe fn store_rev(self, d: *mut u8);
    unsafe fn opaque_first(self) -> Self;
}

impl Chunk for [uint8x16_t; 4] {
    const BYTES: usize = 64;

    #[inline(always)]
    unsafe fn load(s: *const u8) -> Self {
        unsafe {
            [
                load_q_off::<0>(s),
                load_q_off::<16>(s),
                load_q_off::<32>(s),
                load_q_off::<48>(s),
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
        }
    }

    #[inline(always)]
    unsafe fn store_rev(self, d: *mut u8) {
        unsafe {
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

#[inline(always)]
unsafe fn memmove_forward_64(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe { memmove_forward_g::<[uint8x16_t; 4]>(dest, src, n) }
}

#[inline(always)]
unsafe fn memmove_backward_64(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe { memmove_backward_g::<[uint8x16_t; 4]>(dest, src, n) }
}

#[inline(never)]
unsafe fn memmove_forward_128(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe { memmove_forward_g::<[uint8x16_t; 8]>(dest, src, n) }
}

#[inline(never)]
unsafe fn memmove_backward_128(dest: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    unsafe { memmove_backward_g::<[uint8x16_t; 8]>(dest, src, n) }
}
