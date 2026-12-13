//! Tuned AArch64 NEON `memset` and `fill_u32` kernels.
//!
//! Uses GPR overlapping stores for `< 16` bytes, branch-light NEON `stp q`
//! overlapping leaves up to 256 bytes, and a 32-byte-aligned 128-byte
//! streaming loop above that. Stores pass through `opaque_v128` so LLVM
//! cannot recognize the loop and lower it to a libc `memset` call.

use core::arch::aarch64::*;

/// Sets `n` bytes at `dest` to `value` and returns `dest`.
///
/// Always inlined into its one out-of-line instance, [`crate::raw::memset`],
/// so that a call through that public symbol is not a jump to a second one.
///
/// # Safety
///
/// `dest` must be valid for writes of `n` bytes.
#[inline(always)]
pub(crate) unsafe fn memset(dest: *mut u8, value: u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe {
        if n < 16 {
            memset_tiny(dest, value, n);
            return dest;
        }
        fill_vec_neon(dest, vdupq_n_u8(value), n)
    }
}

/// Fills `n >= 16` bytes at `dest` with repeating 32-bit `pattern32` (NEON).
///
/// # Safety
///
/// `dest` must be valid for writes of `n >= 16` bytes and aligned to the
/// repeating pattern period (4 bytes for 32-bit `wchar_t`, 2 bytes for 16-bit
/// `wchar_t` where both halves of `pattern32` are equal).
#[inline]
pub(crate) unsafe fn fill_u32_neon(dest: *mut u8, pattern32: u32, n: usize) {
    // SAFETY: forwarded from the caller.
    unsafe {
        fill_vec_neon(dest, vreinterpretq_u8_u32(vdupq_n_u32(pattern32)), n);
    }
}

/// `n < 16` in two size classes, so that a caller with unpredictable small
/// sizes has few branches to mispredict: `4..=15` is four overlapping 4-byte
/// stores whose offsets are clamped into the buffer, `1..=3` is three byte
/// stores.
#[inline(always)]
unsafe fn memset_tiny(dest: *mut u8, value: u8, n: usize) {
    debug_assert!(n < 16);
    // SAFETY: every store lies inside [0, n).
    unsafe {
        if n >= 4 {
            let v32 = crate::scan::splat32(value);
            // 0, min(4, n - 4), max(n - 8, 0), n - 4 cover [0, n) for 4..=16.
            let o1 = if n >= 8 { 4 } else { n - 4 };
            let o2 = n.saturating_sub(8);
            core::ptr::write_unaligned(dest.cast::<u32>(), v32);
            core::ptr::write_unaligned(dest.add(o1).cast::<u32>(), v32);
            core::ptr::write_unaligned(dest.add(o2).cast::<u32>(), v32);
            core::ptr::write_unaligned(dest.add(n - 4).cast::<u32>(), v32);
            return;
        }
        if n != 0 {
            *dest = value;
            *dest.add(n >> 1) = value;
            *dest.add(n - 1) = value;
        }
    }
}

#[inline(always)]
unsafe fn store_64(d: *mut u8, v: uint8x16_t) {
    unsafe {
        vst1q_u8(d, v);
        vst1q_u8(d.add(16), v);
        vst1q_u8(d.add(32), v);
        vst1q_u8(d.add(48), v);
    }
}

#[inline(always)]
unsafe fn store_128(d: *mut u8, v: uint8x16_t) {
    unsafe {
        store_64(d, v);
        store_64(d.add(64), v);
    }
}

#[inline(always)]
unsafe fn fill_vec_neon(dest: *mut u8, v: uint8x16_t, n: usize) -> *mut u8 {
    debug_assert!(n >= 16);
    unsafe {
        if n <= 64 {
            // One class for 16..=64: 0, min(16, n - 16), max(n - 32, 0) and
            // n - 16 cover [0, n) for every such n.
            let o1 = if n >= 32 { 16 } else { n - 16 };
            let o2 = n.saturating_sub(32);
            vst1q_u8(dest, v);
            vst1q_u8(dest.add(o1), v);
            vst1q_u8(dest.add(o2), v);
            vst1q_u8(dest.add(n - 16), v);
            return dest;
        }
        if n <= 128 {
            store_64(dest, v);
            store_64(dest.add(n - 64), v);
            return dest;
        }
        if n <= 256 {
            // Stores are what this size range costs, so do not write the
            // middle twice when a 64-byte tail reaches it.
            store_128(dest, v);
            if n <= 192 {
                store_64(dest.add(n - 64), v);
            } else {
                store_128(dest.add(n - 128), v);
            }
            return dest;
        }

        // Large fill (> 256 bytes): hide `v` from LLVM's idiom recognizer,
        // align to 32 bytes for paired `stp q, q` stores, and stream 128-byte chunks.
        let v = crate::arch::opaque_v128(v);
        vst1q_u8(dest, v);
        vst1q_u8(dest.add(16), v);
        let advance = 32 - (dest.addr() & 31);
        let mut ptr = dest.add(advance);
        let mut rem = n - advance;

        while rem >= 128 {
            store_128(ptr, v);
            ptr = ptr.add(128);
            rem -= 128;
        }
        if rem >= 64 {
            store_64(ptr, v);
            rem -= 64;
        }
        if rem > 0 {
            store_64(dest.add(n - 64), v);
        }
        crate::arch::opaque(dest)
    }
}
