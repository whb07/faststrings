//! Tuned AArch64 NEON `memset` and `fill_u32` kernels.
//!
//! Uses GPR overlapping stores for `< 16` bytes, branch-light NEON `stp q`
//! overlapping leaves up to 256 bytes, and a 32-byte-aligned 128-byte
//! streaming loop above that. Stores pass through `opaque_v128` so LLVM
//! cannot recognize the loop and lower it to a libc `memset` call.

use core::arch::aarch64::*;

/// Sets `n` bytes at `dest` to `value` and returns `opaque(dest)`.
///
/// # Safety
///
/// `dest` must be valid for writes of `n` bytes.
#[inline]
pub(crate) unsafe fn memset(dest: *mut u8, value: u8, n: usize) -> *mut u8 {
    // SAFETY: forwarded from the caller.
    unsafe {
        if n < 16 {
            memset_tiny(dest, value, n);
            return crate::arch::opaque(dest);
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

#[inline(always)]
unsafe fn memset_tiny(dest: *mut u8, value: u8, n: usize) {
    debug_assert!(n < 16);
    unsafe {
        if n >= 8 {
            let v64 = crate::scan::splat64(value);
            core::ptr::write_unaligned(dest.cast::<u64>(), v64);
            core::ptr::write_unaligned(dest.add(n - 8).cast::<u64>(), v64);
            return;
        }
        if n >= 4 {
            let v32 = crate::scan::splat32(value);
            core::ptr::write_unaligned(dest.cast::<u32>(), v32);
            core::ptr::write_unaligned(dest.add(n - 4).cast::<u32>(), v32);
            return;
        }
        if n >= 2 {
            let v16 = (value as u16) | ((value as u16) << 8);
            core::ptr::write_unaligned(dest.cast::<u16>(), v16);
            core::ptr::write_unaligned(dest.add(n - 2).cast::<u16>(), v16);
            return;
        }
        if n == 1 {
            *dest = value;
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
        if n <= 32 {
            vst1q_u8(dest, v);
            vst1q_u8(dest.add(n - 16), v);
            return crate::arch::opaque(dest);
        }
        if n <= 64 {
            vst1q_u8(dest, v);
            vst1q_u8(dest.add(16), v);
            vst1q_u8(dest.add(n - 32), v);
            vst1q_u8(dest.add(n - 16), v);
            return crate::arch::opaque(dest);
        }
        if n <= 128 {
            store_64(dest, v);
            store_64(dest.add(n - 64), v);
            return crate::arch::opaque(dest);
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
            return crate::arch::opaque(dest);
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
