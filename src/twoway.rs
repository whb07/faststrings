//! `#![no_std]`, zero-allocation Crochemore–Perrin Two-Way substring search (`O(n + m)` worst-case).
//!
//! Used both by [`crate::portable`] and as the cold anti-quadratic fallback invoked from
//! SIMD `memmem` / `strstr` kernels once adversarial/periodic inputs let the anti-quadratic
//! debt pointer ([`DEBT_SLACK`]) catch up with the scan.
//!
//! All byte reads use `ptr::read_volatile` so LLVM cannot lower equality loops into
//! implicit `memcmp`/`bcmp` calls to libc (preserving `scripts/check_no_libc.sh`).

use core::ptr;

/// Initial slack (bytes) of the anti-quadratic debt pointer in every SIMD `strstr`/`memmem`
/// kernel. The pointer starts this far behind the haystack start and advances by
/// [`DEBT_CHARGE`] per prefilter false positive, plus the mismatch depth of a long verify; once
/// it passes the scan position the kernel tail-calls Two-Way. So that a single deep near-match
/// never hands off on its own, kernels that know `nlen` (`memmem`, `AArch64` `strstr`) start with
/// `DEBT_SLACK + nlen` of slack, and the `strstr` kernels that do not (x86, `AArch64` `mte-safe`)
/// charge `min(depth, deepest so far)` instead of the depth: the excess over the running maximum
/// sums to at most `nlen`. Either way total verify work stays `O(n + m)`.
#[allow(
    dead_code,
    reason = "used by the SIMD kernels; unused on portable-only targets"
)]
pub(crate) const DEBT_SLACK: usize = 4096;
/// Debt charged per prefilter false positive (see [`DEBT_SLACK`]): the SIMD scan hands off to
/// Two-Way once false positives come more often than one per `DEBT_CHARGE` bytes. At `64`, a
/// benign small-alphabet haystack (DNA: a 2-byte prefilter hit every 16 bytes) handed off after
/// ~1.4 KiB and ran 4-14x slower than glibc (16 MiB: 26-61 ms vs 3.5-12 ms on Zen 3, Emerald
/// Rapids and Neoverse N3); at `8` those scans stay in SIMD (4.5-9 ms) while adversarial
/// periodic inputs (a false positive per byte) still hand off within ~600 bytes.
#[allow(
    dead_code,
    reason = "used by the SIMD kernels; unused on portable-only targets"
)]
pub(crate) const DEBT_CHARGE: usize = 8;

/// Computes the maximal suffix `(pos, period)` of `needle[0..len]` under `<` (`reverse == false`)
/// or `>` (`reverse == true`).
///
/// # Safety
///
/// `needle` must be valid for reads of `len` bytes (`len >= 2`).
#[inline]
unsafe fn maximal_suffix(needle: *const u8, len: usize, reverse: bool) -> (usize, usize) {
    let mut ms: usize = usize::MAX; // represents -1
    let mut pos: usize = 0;
    let mut off: usize = 1;
    let mut period: usize = 1;
    while pos + off < len {
        // SAFETY: `pos + off < len` and `ms.wrapping_add(off) < pos + off < len` (since `ms < pos`).
        let (lhs, rhs) = unsafe {
            (
                ptr::read_volatile(needle.add(pos + off)),
                ptr::read_volatile(needle.add(ms.wrapping_add(off))),
            )
        };
        let lt = if reverse { lhs > rhs } else { lhs < rhs };
        if lt {
            pos += off;
            off = 1;
            period = pos.wrapping_sub(ms);
        } else if lhs == rhs {
            if off == period {
                pos += period;
                off = 1;
            } else {
                off += 1;
            }
        } else {
            ms = pos;
            pos = ms.wrapping_add(1);
            off = 1;
            period = 1;
        }
    }
    (ms.wrapping_add(1), period)
}

/// Checks byte equality of `lhs[0..len]` and `rhs[0..len]` without emitting libc `memcmp`/`bcmp`.
#[inline]
unsafe fn bytes_eq(lhs: *const u8, rhs: *const u8, len: usize) -> bool {
    let mut idx = 0;
    while idx < len {
        // SAFETY: Caller guarantees both `lhs` and `rhs` are valid for `len` byte reads.
        let (left, right) = unsafe {
            (
                ptr::read_volatile(lhs.add(idx)),
                ptr::read_volatile(rhs.add(idx)),
            )
        };
        if left != right {
            return false;
        }
        idx += 1;
    }
    true
}

/// Critical factorization `(ell, period, is_periodic)` of `needle[0..len]` (`len >= 2`).
#[inline]
unsafe fn factorize(needle: *const u8, len: usize) -> (usize, usize, bool) {
    // SAFETY: Caller guarantees `needle` is valid for `len >= 2` bytes.
    let (l1, p1) = unsafe { maximal_suffix(needle, len, false) };
    // SAFETY: Same valid range.
    let (l2, p2) = unsafe { maximal_suffix(needle, len, true) };
    let (ell, period) = if l1 >= l2 { (l1, p1) } else { (l2, p2) };
    // SAFETY: `ell + period <= len` holds whenever checked (and `ell == 0` short-circuits).
    let is_periodic =
        ell == 0 || (ell + period <= len && unsafe { bytes_eq(needle, needle.add(period), ell) });
    if is_periodic {
        (ell, period, true)
    } else {
        (ell, ell.max(len - ell) + 1, false)
    }
}

/// Single Crochemore–Perrin window probe at `cur[0..nlen]` against `needle[0..nlen]`.
///
/// Returns `0` on an exact match, or a positive advance `step` (`1 <= step <= nlen`) while
/// updating `memory` when `PERIODIC` is true.
///
/// # Safety
///
/// Both `cur` and `needle` must be valid for `nlen` byte reads (`nlen >= 2`).
#[inline]
unsafe fn twoway_step<const PERIODIC: bool>(
    cur: *const u8,
    needle: *const u8,
    nlen: usize,
    ell: usize,
    period: usize,
    memory: &mut usize,
) -> usize {
    let mem = if PERIODIC { *memory } else { 0 };
    let mut idx = if PERIODIC { ell.max(mem) } else { ell };
    // SAFETY: `idx < nlen`, and both `cur` and `needle` are valid for `nlen` byte reads.
    while idx < nlen
        && unsafe { ptr::read_volatile(cur.add(idx)) == ptr::read_volatile(needle.add(idx)) }
    {
        idx += 1;
    }
    if idx >= nlen {
        let mut left = ell;
        // SAFETY: `left - 1 < ell < nlen`.
        while left > mem
            && unsafe {
                ptr::read_volatile(cur.add(left - 1)) == ptr::read_volatile(needle.add(left - 1))
            }
        {
            left -= 1;
        }
        if left <= mem {
            return 0;
        }
        if PERIODIC {
            *memory = nlen - period;
        }
        period
    } else {
        if PERIODIC {
            *memory = 0;
        }
        idx - ell + 1
    }
}

#[inline]
unsafe fn memmem_loop<const PERIODIC: bool>(
    hay: *const u8,
    limit: usize,
    needle: *const u8,
    nlen: usize,
    ell: usize,
    period: usize,
) -> *const u8 {
    let mut offset: usize = 0;
    let mut memory: usize = 0;
    while offset <= limit {
        // SAFETY: `offset <= hlen - nlen`, so `hay.add(offset)` is valid for `nlen` bytes.
        let cur = unsafe { hay.add(offset) };
        // SAFETY: Both `cur` and `needle` are valid for `nlen` bytes.
        let step = unsafe { twoway_step::<PERIODIC>(cur, needle, nlen, ell, period, &mut memory) };
        if step == 0 {
            return cur;
        }
        offset += step;
    }
    ptr::null()
}

#[inline]
unsafe fn strstr_loop<const PERIODIC: bool>(
    hay: *const u8,
    needle: *const u8,
    nlen: usize,
    ell: usize,
    period: usize,
) -> *const u8 {
    let mut cur = hay;
    let mut avail: usize = 0;
    let mut memory: usize = 0;
    loop {
        if avail < nlen {
            let need = (nlen - avail).max(256);
            // SAFETY: `cur.add(avail)` points inside NUL-terminated `hay` (`avail` preceding
            // bytes are verified non-NUL).
            avail += unsafe { crate::arch::strnlen(cur.add(avail), need) };
            if avail < nlen {
                return ptr::null();
            }
        }
        // SAFETY: `avail >= nlen`, so `cur[0..nlen]` is valid and non-NUL.
        let step = unsafe { twoway_step::<PERIODIC>(cur, needle, nlen, ell, period, &mut memory) };
        if step == 0 {
            return cur;
        }
        // SAFETY: `step <= nlen <= avail` always holds (when `!PERIODIC`, `1 <= ell <= nlen - 1`,
        // so `period = ell.max(nlen - ell) + 1 <= nlen <= avail`).
        cur = unsafe { cur.add(step) };
        avail -= step;
    }
}

/// Exact `O(hlen + nlen)` Two-Way search for `needle[0..nlen]` inside `hay[0..hlen]`.
///
/// Called directly from [`crate::portable::memmem`], and via `extern "C"` tail-call from the SSE2
/// `memmem` (always) and the other SIMD kernels (once their debt pointer catches up with the scan,
/// see [`DEBT_SLACK`]).
///
/// # Safety
///
/// - When `nlen > 0` and `hlen >= nlen`, `hay` must be valid for `hlen` byte reads and
///   `needle` must be valid for `nlen` byte reads.
#[must_use]
pub unsafe extern "C" fn memmem_twoway(
    hay: *const u8,
    hlen: usize,
    needle: *const u8,
    nlen: usize,
) -> *const u8 {
    if nlen == 0 {
        return hay;
    }
    if nlen > hlen {
        return ptr::null();
    }
    if nlen == 1 {
        // SAFETY: `nlen == 1 <= hlen`, so `needle[0]` and `hay[..hlen]` are readable.
        let target = unsafe { ptr::read_volatile(needle) };
        // SAFETY: `hay` is valid for `hlen` byte reads.
        return unsafe { crate::arch::memchr(hay, i32::from(target), hlen) };
    }

    // SAFETY: `nlen >= 2` and `needle` is valid for `nlen` bytes.
    let (ell, period, is_periodic) = unsafe { factorize(needle, nlen) };
    let limit = hlen - nlen;
    if is_periodic {
        // SAFETY: `limit + nlen == hlen` and both buffers are valid.
        unsafe { memmem_loop::<true>(hay, limit, needle, nlen, ell, period) }
    } else {
        // SAFETY: `limit + nlen == hlen` and both buffers are valid.
        unsafe { memmem_loop::<false>(hay, limit, needle, nlen, ell, period) }
    }
}

/// Exact `O(strlen(hay) + strlen(needle))` Two-Way search for NUL-terminated `needle` inside
/// NUL-terminated `hay`, using incremental `strnlen` chunks so it never scans the entire
/// haystack upfront and never reads past a 4 KiB page boundary beyond the terminating NUL.
///
/// # Safety
///
/// Both `hay` and `needle` must point to valid NUL-terminated strings in mapped memory.
#[must_use]
pub unsafe extern "C" fn strstr_twoway(hay: *const u8, needle: *const u8) -> *const u8 {
    // SAFETY: Caller guarantees `needle` is NUL-terminated.
    let n0 = unsafe { ptr::read_volatile(needle) };
    if n0 == 0 {
        return hay;
    }
    // SAFETY: `needle[0] != 0`, so `needle[1]` is in-bounds of the NUL-terminated string.
    let n1 = unsafe { ptr::read_volatile(needle.add(1)) };
    if n1 == 0 {
        // SAFETY: `hay` is NUL-terminated.
        return unsafe { crate::arch::strchr(hay, i32::from(n0)) };
    }

    // SAFETY: `needle` is NUL-terminated; `nlen >= 2`.
    let nlen = unsafe { crate::arch::strlen(needle) };
    // SAFETY: `needle` is valid for `nlen >= 2` bytes.
    let (ell, period, is_periodic) = unsafe { factorize(needle, nlen) };
    if is_periodic {
        // SAFETY: Both `hay` and `needle` are valid NUL-terminated strings.
        unsafe { strstr_loop::<true>(hay, needle, nlen, ell, period) }
    } else {
        // SAFETY: Both `hay` and `needle` are valid NUL-terminated strings.
        unsafe { strstr_loop::<false>(hay, needle, nlen, ell, period) }
    }
}
