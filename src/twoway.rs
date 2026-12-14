//! `#![no_std]`, zero-allocation Crochemore–Perrin Two-Way substring search (`O(n + m)` worst-case).
//!
//! Used both by [`crate::portable`] and as the cold anti-quadratic fallback invoked from
//! SIMD `memmem` / `strstr` kernels when adversarial/periodic inputs exhaust the SIMD
//! false-positive budget.
//!
//! All byte reads use `ptr::read_volatile` so LLVM cannot lower equality loops into
//! implicit `memcmp`/`bcmp` calls to libc (preserving `scripts/check_no_libc.sh`).

use core::ptr;

/// Computes the maximal suffix `(pos, period)` of `needle[0..m]` under `<` (`reverse == false`)
/// or `>` (`reverse == true`).
///
/// # Safety
///
/// `needle` must be valid for reads of `m` bytes (`m >= 2`).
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

/// Critical factorization `(ell, period, is_periodic)` of `needle[0..m]` (`m >= 2`).
#[inline]
unsafe fn factorize(needle: *const u8, m: usize) -> (usize, usize, bool) {
    // SAFETY: Caller guarantees `needle` is valid for `m >= 2` bytes.
    let (l1, p1) = unsafe { maximal_suffix(needle, m, false) };
    // SAFETY: Same valid range.
    let (l2, p2) = unsafe { maximal_suffix(needle, m, true) };
    let (ell, p) = if l1 >= l2 { (l1, p1) } else { (l2, p2) };
    // SAFETY: `ell + p <= m` holds whenever `ell < p` (and `ell == 0` short-circuits).
    let is_periodic = ell == 0 || (ell + p <= m && unsafe { bytes_eq(needle, needle.add(p), ell) });
    if is_periodic {
        (ell, p, true)
    } else {
        (ell, ell.max(m - ell) + 1, false)
    }
}

/// Exact `O(hlen + nlen)` Two-Way search for `needle[0..nlen]` inside `hay[0..hlen]`.
///
/// Called both directly from [`crate::portable::memmem`] and via `extern "C"` tail-call
/// from SIMD kernels when the false-positive budget is exhausted.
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
    let (ell, p, is_periodic) = unsafe { factorize(needle, nlen) };
    let limit = hlen - nlen;
    let mut j: usize = 0;

    if is_periodic {
        let mut memory: usize = 0;
        while j <= limit {
            let mut i = ell.max(memory);
            // SAFETY: `j + i < hlen` and `i < nlen`.
            while i < nlen
                && unsafe {
                    ptr::read_volatile(hay.add(j + i)) == ptr::read_volatile(needle.add(i))
                }
            {
                i += 1;
            }
            if i >= nlen {
                let mut i = ell;
                // SAFETY: `j + i - 1 < hlen` and `i - 1 < nlen`.
                while i > memory
                    && unsafe {
                        ptr::read_volatile(hay.add(j + i - 1))
                            == ptr::read_volatile(needle.add(i - 1))
                    }
                {
                    i -= 1;
                }
                if i <= memory {
                    // SAFETY: `j <= hlen - nlen < hlen`.
                    return unsafe { hay.add(j) };
                }
                j += p;
                memory = nlen - p;
            } else {
                j += i - ell + 1;
                memory = 0;
            }
        }
    } else {
        while j <= limit {
            let mut i = ell;
            // SAFETY: `j + i < hlen` and `i < nlen`.
            while i < nlen
                && unsafe {
                    ptr::read_volatile(hay.add(j + i)) == ptr::read_volatile(needle.add(i))
                }
            {
                i += 1;
            }
            if i >= nlen {
                let mut i = ell;
                // SAFETY: `j + i - 1 < hlen` and `i - 1 < nlen`.
                while i > 0
                    && unsafe {
                        ptr::read_volatile(hay.add(j + i - 1))
                            == ptr::read_volatile(needle.add(i - 1))
                    }
                {
                    i -= 1;
                }
                if i == 0 {
                    // SAFETY: `j <= hlen - nlen < hlen`.
                    return unsafe { hay.add(j) };
                }
                j += p;
            } else {
                j += i - ell + 1;
            }
        }
    }

    ptr::null()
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
    let (ell, p, is_periodic) = unsafe { factorize(needle, nlen) };

    let mut cur = hay;
    let mut avail: usize = 0;

    if is_periodic {
        let mut memory: usize = 0;
        loop {
            if avail < nlen {
                let need = (nlen - avail).max(256);
                // SAFETY: `cur.add(avail)` points inside the NUL-terminated `hay` string
                // (all `avail` bytes before it are non-NUL).
                let extra = unsafe { crate::arch::strnlen(cur.add(avail), need) };
                avail += extra;
                if avail < nlen {
                    return ptr::null();
                }
            }
            let mut i = ell.max(memory);
            // SAFETY: `avail >= nlen`, so `cur[0..nlen]` is valid and non-NUL.
            while i < nlen
                && unsafe { ptr::read_volatile(cur.add(i)) == ptr::read_volatile(needle.add(i)) }
            {
                i += 1;
            }
            if i >= nlen {
                let mut i = ell;
                // SAFETY: `i - 1 < ell < nlen <= avail`.
                while i > memory
                    && unsafe {
                        ptr::read_volatile(cur.add(i - 1)) == ptr::read_volatile(needle.add(i - 1))
                    }
                {
                    i -= 1;
                }
                if i <= memory {
                    return cur;
                }
                // SAFETY: `p <= nlen <= avail`, so `cur.add(p)` stays within `hay`.
                cur = unsafe { cur.add(p) };
                avail -= p;
                memory = nlen - p;
            } else {
                let step = i - ell + 1;
                // SAFETY: `step <= nlen - ell <= nlen <= avail`.
                cur = unsafe { cur.add(step) };
                avail -= step;
                memory = 0;
            }
        }
    } else {
        loop {
            if avail < nlen {
                let need = (nlen - avail).max(256);
                // SAFETY: `cur.add(avail)` points inside the NUL-terminated `hay` string.
                let extra = unsafe { crate::arch::strnlen(cur.add(avail), need) };
                avail += extra;
                if avail < nlen {
                    return ptr::null();
                }
            }
            let mut i = ell;
            // SAFETY: `avail >= nlen`, so `cur[0..nlen]` is valid and non-NUL.
            while i < nlen
                && unsafe { ptr::read_volatile(cur.add(i)) == ptr::read_volatile(needle.add(i)) }
            {
                i += 1;
            }
            if i >= nlen {
                let mut i = ell;
                // SAFETY: `i - 1 < ell < nlen <= avail`.
                while i > 0
                    && unsafe {
                        ptr::read_volatile(cur.add(i - 1)) == ptr::read_volatile(needle.add(i - 1))
                    }
                {
                    i -= 1;
                }
                if i == 0 {
                    return cur;
                }
                // SAFETY: `p <= nlen <= avail`? Wait: `p = max(ell, nlen - ell) + 1` can equal `nlen`!
                // Wait: if `ell == 0`, `p = nlen + 1` -> `p` can exceed `avail` when `avail == nlen`!
                // Clamp step safely using `avail`: if `p > avail`, skip `avail` bytes first, then
                // verify the remaining `p - avail` bytes do not hit NUL!
                if p <= avail {
                    // SAFETY: `p <= avail`, so `cur.add(p)` stays within `hay`.
                    cur = unsafe { cur.add(p) };
                    avail -= p;
                } else {
                    let skip_more = p - avail;
                    // SAFETY: `cur.add(avail)` is inside `hay` (preceded by non-NUL bytes).
                    cur = unsafe { cur.add(avail) };
                    avail = 0;
                    // SAFETY: `cur` is inside NUL-terminated `hay`.
                    let checked = unsafe { crate::arch::strnlen(cur, skip_more) };
                    if checked < skip_more {
                        return ptr::null();
                    }
                    // SAFETY: All `skip_more` bytes were verified non-NUL.
                    cur = unsafe { cur.add(skip_more) };
                }
            } else {
                let step = i - ell + 1;
                // SAFETY: `step <= nlen - ell <= nlen <= avail`.
                cur = unsafe { cur.add(step) };
                avail -= step;
            }
        }
    }
}
