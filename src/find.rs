//! Substring search (`memmem`, `strstr`, `strcasestr`, `wcsstr`).
//!
//! The fast path is a SIMD "packed pair" prefilter: positions where both the
//! needle's first and last byte match are verified with the SIMD mismatch
//! kernel. Verification work is charged against a budget proportional to the
//! haystack scanned so far; inputs that exhaust it (periodic, low-entropy, or
//! adversarial text) continue with Two-Way, so every search is O(n + m).

use core::arch::x86_64::{__m128i, __m256i};

use crate::scan::{Eq, InSet2OrNul, Mismatch, StrMismatch, WEq, WMismatch, first};
use crate::types::wchar_t;
use crate::vector::{Vector, to_lower};

/// Verification work allowed per haystack byte before switching to Two-Way.
const BUDGET_PER_BYTE: usize = 16;
/// Verification work allowed up front.
const BUDGET_BASE: usize = 4096;

#[inline(always)]
fn over_budget(work: usize, pos: usize) -> bool {
    work > BUDGET_PER_BYTE * pos + BUDGET_BASE
}

// ---------------------------------------------------------------------------
// Two-Way (Crochemore-Perrin), ported from glibc's str-two-way.h
// ---------------------------------------------------------------------------

fn max_suffix<T: Copy + Ord>(n: &[T], canon: impl Fn(T) -> T, reverse: bool) -> (usize, usize) {
    let mut ms = usize::MAX; // "-1"
    let (mut j, mut k, mut p) = (0usize, 1usize, 1usize);
    while j + k < n.len() {
        let a = canon(n[j + k]);
        let b = canon(n[ms.wrapping_add(k)]);
        let ord = if reverse { b.cmp(&a) } else { a.cmp(&b) };
        match ord {
            core::cmp::Ordering::Less => {
                j += k;
                k = 1;
                p = j.wrapping_sub(ms);
            }
            core::cmp::Ordering::Equal => {
                if k != p {
                    k += 1;
                } else {
                    j += p;
                    k = 1;
                }
            }
            core::cmp::Ordering::Greater => {
                ms = j;
                j += 1;
                k = 1;
                p = 1;
            }
        }
    }
    (ms, p)
}

/// Crochemore-Perrin critical factorization: returns `(suffix, period, periodic)`.
#[inline(always)]
fn critical_factorization<T: Copy + Ord>(
    needle: &[T],
    canon: impl Fn(T) -> T + Copy,
) -> (usize, usize, bool) {
    let (ms, p) = max_suffix(needle, canon, false);
    let (msr, pr) = max_suffix(needle, canon, true);
    let (suffix, period) = if msr.wrapping_add(1) < ms.wrapping_add(1) {
        (ms.wrapping_add(1), p)
    } else {
        (msr.wrapping_add(1), pr)
    };
    let periodic = suffix + period <= needle.len()
        && (0..suffix).all(|i| canon(needle[i]) == canon(needle[i + period]));
    (suffix, period, periodic)
}

/// Index of the first element of `needle` in `hay` under `canon`, in
/// O(len(hay) + len(needle)) time and O(1) space.
pub(crate) fn two_way<T: Copy + Ord>(
    hay: &[T],
    needle: &[T],
    canon: impl Fn(T) -> T + Copy,
) -> Option<usize> {
    let (hl, m) = (hay.len(), needle.len());
    if m == 0 {
        return Some(0);
    }
    if m > hl {
        return None;
    }
    let (suffix, period, periodic) = critical_factorization(needle, canon);
    let eq = |i: usize, j: usize| canon(needle[i]) == canon(hay[i + j]);

    let mut j = 0;
    if periodic {
        // A mismatch in the left half only advances by the period; remember
        // how much of the right half is already known to match.
        let mut memory = 0;
        while j + m <= hl {
            let mut i = suffix.max(memory);
            while i < m && eq(i, j) {
                i += 1;
            }
            if i >= m {
                let mut i = suffix.wrapping_sub(1);
                while memory < i.wrapping_add(1) && eq(i, j) {
                    i = i.wrapping_sub(1);
                }
                if i.wrapping_add(1) < memory + 1 {
                    return Some(j);
                }
                j += period;
                memory = m - period;
            } else {
                j += i - suffix + 1;
                memory = 0;
            }
        }
    } else {
        let shift = suffix.max(m - suffix) + 1;
        while j + m <= hl {
            let mut i = suffix;
            while i < m && eq(i, j) {
                i += 1;
            }
            if i >= m {
                let mut i = suffix.wrapping_sub(1);
                while i != usize::MAX && eq(i, j) {
                    i = i.wrapping_sub(1);
                }
                if i == usize::MAX {
                    return Some(j);
                }
                j += shift;
            } else {
                j += i - suffix + 1;
            }
        }
    }
    None
}

/// Offset of the first byte in `p[..rem]` matching `ns` (or `ns_up` when
/// `FOLD`, on NUL-free C-string haystacks).
#[inline(always)]
unsafe fn skip_to_suffix<V: Vector, const FOLD: bool>(
    p: *const u8,
    rem: usize,
    ns: u8,
    ns_up: u8,
) -> Option<usize> {
    // SAFETY: forwarded; `p` is readable for `rem` bytes.
    unsafe {
        if !FOLD || ns == ns_up {
            first::<V, _>(Eq { p, c: ns }, rem)
        } else {
            first::<V, _>(
                InSet2OrNul {
                    p,
                    c0: ns,
                    c1: ns_up,
                },
                rem,
            )
        }
    }
}

#[target_feature(enable = "avx2")]
#[cold]
#[inline(never)]
unsafe fn two_way_bytes_avx2<const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    two_way_bytes_impl::<__m256i, FOLD>(hay, needle)
}

#[cold]
#[inline(never)]
fn two_way_bytes_sse2<const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    two_way_bytes_impl::<__m128i, FOLD>(hay, needle)
}

/// Out-of-line SIMD-accelerated Two-Way search for byte slices: keeps the
/// fallback path and its stack frame out of the hot short-needle entry points.
#[inline(always)]
fn two_way_bytes<V: Vector, const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if V::BYTES == 32 {
        // SAFETY: only reached from the AVX2 instantiation.
        unsafe { two_way_bytes_avx2::<FOLD>(hay, needle) }
    } else {
        two_way_bytes_sse2::<FOLD>(hay, needle)
    }
}

/// SIMD-accelerated Two-Way search for byte slices: skips non-matching runs
/// of `needle[suffix]` via `scan::first` while remaining strictly O(n + m).
/// When `FOLD` is true, `hay` must not contain NUL bytes.
#[inline(always)]
fn two_way_bytes_impl<V: Vector, const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let (hl, m) = (hay.len(), needle.len());
    if m == 0 {
        return Some(0);
    }
    if m > hl {
        return None;
    }
    let canon = |b: u8| fold(b, FOLD);
    let (suffix, period, periodic) = critical_factorization(needle, canon);

    let (hp, np) = (hay.as_ptr(), needle.as_ptr());
    let ns = canon(needle[suffix]);
    let ns_up = ns.to_ascii_uppercase();
    let max_j = hl - m;

    // SAFETY: all accesses satisfy `j <= max_j` and `i < m`, so `j + i < hl`.
    unsafe {
        let mut j = 0usize;
        if periodic {
            let mut memory = 0usize;
            while j <= max_j {
                if memory <= suffix && canon(*hp.add(j + suffix)) != ns {
                    j += skip_to_suffix::<V, FOLD>(hp.add(j + suffix), max_j - j + 1, ns, ns_up)?;
                    memory = 0;
                }
                let mut i = suffix.max(memory);
                while i < m && canon(*np.add(i)) == canon(*hp.add(j + i)) {
                    i += 1;
                }
                if i >= m {
                    let mut i = suffix.wrapping_sub(1);
                    while memory < i.wrapping_add(1) && canon(*np.add(i)) == canon(*hp.add(j + i)) {
                        i = i.wrapping_sub(1);
                    }
                    if i.wrapping_add(1) < memory + 1 {
                        return Some(j);
                    }
                    j += period;
                    memory = m - period;
                } else {
                    j += i - suffix + 1;
                    memory = 0;
                }
            }
        } else {
            let shift = suffix.max(m - suffix) + 1;
            while j <= max_j {
                if canon(*hp.add(j + suffix)) != ns {
                    j += skip_to_suffix::<V, FOLD>(hp.add(j + suffix), max_j - j + 1, ns, ns_up)?;
                }
                let mut i = suffix + 1;
                while i < m && canon(*np.add(i)) == canon(*hp.add(j + i)) {
                    i += 1;
                }
                if i >= m {
                    let mut i = suffix.wrapping_sub(1);
                    while i != usize::MAX && canon(*np.add(i)) == canon(*hp.add(j + i)) {
                        i = i.wrapping_sub(1);
                    }
                    if i == usize::MAX {
                        return Some(j);
                    }
                    j += shift;
                } else {
                    j += i - suffix + 1;
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Byte search
// ---------------------------------------------------------------------------

/// Needles at least this long use the hashed skip loop instead of the
/// packed-pair scan: on ordinary text it advances by about the needle length
/// per step.
const LONG: usize = 32;
/// Longer needles go straight to Two-Way (the skip table holds `u8` shifts).
const SKIP_MAX: usize = 256;

/// Outcome of the packed-pair prefilter.
#[derive(Clone, Copy)]
enum Pre {
    Found(usize),
    Missing,
    /// Budget exhausted; resume with Two-Way at this offset.
    Fallback(usize),
}

#[inline(always)]
fn fold(b: u8, on: bool) -> u8 {
    if on { b.to_ascii_lowercase() } else { b }
}

/// Bytes compared before the first mismatch of `h[..len]` against
/// `needle[..len]`, or `None` if equal (ignoring ASCII case with `FOLD`).
#[inline(always)]
unsafe fn verify<V: Vector, const FOLD: bool>(
    h: *const u8,
    needle: *const u8,
    len: usize,
) -> Option<usize> {
    // SAFETY: the caller guarantees both ranges are readable. A NUL in the
    // haystack never equals a needle byte, so the folding scan may stop
    // there.
    unsafe {
        if FOLD {
            first::<V, _>(StrMismatch::<true> { a: h, b: needle }, len)
        } else {
            first::<V, _>(Mismatch { a: h, b: needle }, len)
        }
    }
}

/// Packed-pair scan of `h[..hn]` for `needle[..m]` (`2 <= m`, no NUL in the
/// needle). With `NUL`, the haystack also ends at its first NUL byte.
#[inline(always)]
unsafe fn prefilter<V: Vector, const FOLD: bool, const NUL: bool>(
    h: *const u8,
    hn: usize,
    nd: *const u8,
    m: usize,
) -> Pre {
    let last = m - 1;
    let w = V::BYTES;
    // SAFETY: every load below lies in h[..hn] or nd[..m].
    unsafe {
        let f = fold(*nd, FOLD);
        let l = fold(*nd.add(last), FOLD);
        let (vf, vl, zero) = (V::splat8(f), V::splat8(l), V::splat8(0));
        let mut work = 0usize;
        let mut i = 0usize;
        while i + last + w <= hn {
            let a = V::load(h.add(i));
            let b = V::load(h.add(i + last));
            let (fa, fb) = if FOLD {
                (to_lower(a), to_lower(b))
            } else {
                (a, b)
            };
            let mut cand = fa.eq8(vf).and(fb.eq8(vl)).mask();
            let z = if NUL { a.eq8(zero).mask() } else { 0 };
            if z != 0 {
                cand &= (z & z.wrapping_neg()) - 1;
            }
            while cand != 0 {
                let j = i + cand.trailing_zeros() as usize;
                match verify::<V, FOLD>(h.add(j + 1), nd.add(1), m - 2) {
                    None => return Pre::Found(j),
                    Some(k) => work += k + 1,
                }
                if over_budget(work, j) {
                    return Pre::Fallback(j);
                }
                cand &= cand - 1;
            }
            if z != 0 {
                return Pre::Missing;
            }
            i += w;
        }
        // Fewer than one vector of candidates remain.
        let mut j = i;
        while j + m <= hn {
            let c = *h.add(j);
            if NUL && c == 0 {
                return Pre::Missing;
            }
            if fold(c, FOLD) == f
                && fold(*h.add(j + last), FOLD) == l
                && verify::<V, FOLD>(h.add(j + 1), nd.add(1), m - 2).is_none()
            {
                return Pre::Found(j);
            }
            j += 1;
        }
        Pre::Missing
    }
}

/// The part of a haystack known to lie inside the string. With `NUL`
/// semantics the terminator is found lazily, a chunk at a time, so work
/// stays proportional to the part of the string actually searched.
struct Window<'a> {
    hay: &'a [u8],
    avail: usize,
    ended: bool,
}

impl<'a> Window<'a> {
    fn new(hay: &'a [u8], nul: bool) -> Self {
        Window {
            hay,
            avail: if nul { 0 } else { hay.len() },
            ended: !nul,
        }
    }

    /// Whether `hay[..need]` is all inside the string.
    #[inline(always)]
    fn covers<V: Vector>(&mut self, need: usize) -> bool {
        while need > self.avail {
            if self.ended {
                return false;
            }
            let want = need.max(self.avail + 4096).min(self.hay.len());
            match crate::str::find_nul_g::<V>(&self.hay[self.avail..want]) {
                Some(z) => {
                    self.avail += z;
                    self.ended = true;
                }
                None => {
                    self.avail = want;
                    self.ended = want == self.hay.len();
                }
            }
        }
        true
    }

    /// The string's full length.
    fn len<V: Vector>(&mut self) -> usize {
        if !self.ended {
            self.avail += crate::str::strlen_g::<V>(&self.hay[self.avail..]);
            self.ended = true;
        }
        self.avail
    }
}

/// 10-bit hash of a byte pair: collision-free across lowercase ASCII pairs
/// and mixes all bits of both bytes.
#[inline(always)]
fn hash2<const FOLD: bool>(prev: u8, cur: u8) -> usize {
    let p = fold(prev, FOLD) as usize;
    let c = fold(cur, FOLD) as usize;
    (((p ^ (p >> 5)) << 5) ^ c) & 1023
}

#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn skip_search_avx2<const FOLD: bool, const NUL: bool>(
    hay: &[u8],
    needle: &[u8],
) -> Option<usize> {
    skip_search_impl::<__m256i, FOLD, NUL>(hay, needle)
}

#[cold]
#[inline(never)]
fn skip_search_sse2<const FOLD: bool, const NUL: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    skip_search_impl::<__m128i, FOLD, NUL>(hay, needle)
}

/// Out-of-line long-needle skip search: keeps the 1 KiB shift table off the
/// short-needle `strstr`/`memmem` stack frame.
#[inline(always)]
fn skip_search<V: Vector, const FOLD: bool, const NUL: bool>(
    hay: &[u8],
    needle: &[u8],
) -> Option<usize> {
    if V::BYTES == 32 {
        // SAFETY: only reached from the AVX2 instantiation.
        unsafe { skip_search_avx2::<FOLD, NUL>(hay, needle) }
    } else {
        skip_search_sse2::<FOLD, NUL>(hay, needle)
    }
}

/// Long-needle search after glibc's `string/memmem.c`: a 1024-entry shift
/// table indexed by a hash of the haystack byte pair under the needle's end
/// skips close to a needle length per step with very low false-positive rate.
/// Verification work is budgeted; Two-Way takes over if it runs out.
#[inline(always)]
fn skip_search_impl<V: Vector, const FOLD: bool, const NUL: bool>(
    hay: &[u8],
    needle: &[u8],
) -> Option<usize> {
    let m = needle.len();
    let m1 = m - 1;
    debug_assert!((3..=256).contains(&m));

    // Zero via our own vector fill kernel so LLVM cannot emit a libc `memset`.
    let mut shift_uninit = core::mem::MaybeUninit::<[u8; 1024]>::uninit();
    let sp = shift_uninit.as_mut_ptr().cast::<u8>();
    // SAFETY: `shift_uninit` is 1024 writable bytes.
    unsafe { V::fill(sp, 0, 1024) };
    let np = needle.as_ptr();
    // SAFETY: `i < m1 < m == needle.len()`, hashes lie in `0..1024`.
    let shift1 = unsafe {
        for i in 1..m1 {
            *sp.add(hash2::<FOLD>(*np.add(i - 1), *np.add(i))) = i as u8;
        }
        let end_hash = hash2::<FOLD>(*np.add(m1 - 1), *np.add(m1));
        let s1 = m1 - *sp.add(end_hash) as usize;
        *sp.add(end_hash) = m1 as u8;
        s1
    };

    let hp = hay.as_ptr();
    let mut win = Window::new(hay, NUL);
    let (mut p, mut work) = (0usize, 0usize);
    while win.covers::<V>(p + m) {
        // SAFETY: `win.avail <= hay.len()`, so all indices `< win.avail` are
        // in-bounds for `hp`.
        unsafe {
            let chunk_limit = win.avail - m;
            // Fast raw-pointer skip loop within the known-valid window.
            let step2 = 2 * m1;
            let mut tmp = 0usize;
            while p + step2 <= chunk_limit {
                let p1 = p + m1;
                let t1 = *sp.add(hash2::<FOLD>(*hp.add(p1 - 1), *hp.add(p1))) as usize;
                let p2 = p + step2;
                let t2 = *sp.add(hash2::<FOLD>(*hp.add(p2 - 1), *hp.add(p2))) as usize;
                if (t1 | t2) != 0 {
                    if t1 != 0 {
                        p = p1;
                        tmp = t1;
                    } else {
                        p = p2;
                        tmp = t2;
                    }
                    break;
                }
                p = p2;
            }
            if tmp == 0 {
                while p <= chunk_limit {
                    p += m1;
                    let t = *sp.add(hash2::<FOLD>(*hp.add(p - 1), *hp.add(p))) as usize;
                    if t != 0 {
                        tmp = t;
                        break;
                    }
                }
            }
            if tmp == 0 {
                // Reached the end of this chunk; let `win.covers` extend it.
                // Step back by `m1` only if `p` overshot `chunk_limit` with a
                // non-matching end pair; `p` now points past `chunk_limit` and
                // we still need to test `p` once more bytes are available.
                continue;
            }
            p -= tmp;
            if tmp < m1 {
                continue;
            }
            // The end pair hashed to `m1`; verify `p + m <= win.avail` (since
            // `p + tmp <= chunk_limit + m1 = win.avail - 1`, `p + m <= win.avail`).
            match verify::<V, FOLD>(hp.add(p), np, m) {
                None => return Some(p),
                Some(k) => work += k + 1,
            }
            if over_budget(work, p) {
                let end = win.len::<V>();
                return two_way_bytes::<V, FOLD>(&hay[p..end], needle).map(|i| i + p);
            }
            p += shift1;
        }
    }
    None
}

/// `memmem`: first occurrence of `needle` in `hay`.
#[inline(always)]
pub(crate) fn memmem<V: Vector>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    match m {
        0 => return Some(0),
        _ if m > hay.len() => return None,
        1 => return crate::mem::memchr_g::<V>(hay, needle[0]),
        _ if m > SKIP_MAX => return two_way_bytes::<V, false>(hay, needle),
        _ if m >= LONG => return skip_search::<V, false, false>(hay, needle),
        _ => {}
    }
    // SAFETY: both slices are readable for their lengths; m >= 2.
    match unsafe { prefilter::<V, false, false>(hay.as_ptr(), hay.len(), needle.as_ptr(), m) } {
        Pre::Found(i) => Some(i),
        Pre::Missing => None,
        Pre::Fallback(j) => two_way_bytes::<V, false>(&hay[j..], needle).map(|i| i + j),
    }
}

/// `strstr`/`strcasestr` on C strings: `needle` holds no NUL and has at
/// least two bytes; `hay` ends at its first NUL or slice end.
#[inline(always)]
pub(crate) fn strstr<V: Vector, const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    debug_assert!(m >= 2);
    if m > SKIP_MAX {
        let end = crate::str::strlen_g::<V>(hay);
        return two_way_bytes::<V, FOLD>(&hay[..end], needle);
    }
    if m >= LONG {
        return skip_search::<V, FOLD, true>(hay, needle);
    }
    // SAFETY: slices are readable for their lengths; m >= 2.
    match unsafe { prefilter::<V, FOLD, true>(hay.as_ptr(), hay.len(), needle.as_ptr(), m) } {
        Pre::Found(i) => Some(i),
        Pre::Missing => None,
        Pre::Fallback(j) => {
            let rest = &hay[j..];
            let end = crate::str::strlen_g::<V>(rest);
            two_way_bytes::<V, FOLD>(&rest[..end], needle).map(|i| i + j)
        }
    }
}

/// `wcsstr`: `needle` is non-empty and holds no 0; `hay` ends at its first
/// 0 or slice end.
#[inline(always)]
pub(crate) fn wcsstr<V: Vector>(hay: &[wchar_t], needle: &[wchar_t]) -> Option<usize> {
    const U: usize = core::mem::size_of::<wchar_t>();
    let (hl, m) = (hay.len(), needle.len());
    let (h, n) = (hay.as_ptr().cast::<u8>(), needle.as_ptr().cast::<u8>());
    let (mut j, mut work) = (0usize, 0usize);
    while j + m <= hl {
        // SAFETY: every range lies inside `hay` or `needle`.
        unsafe {
            let c = needle[0];
            j += first::<V, _>(WEq::<true> { p: h.add(j * U), c }, (hl - j) * U)? / U;
            if hay[j] == 0 || j + m > hl {
                return None;
            }
            match first::<V, _>(
                WMismatch::<true> {
                    a: h.add((j + 1) * U),
                    b: n.add(U),
                },
                (m - 1) * U,
            ) {
                None => return Some(j),
                Some(k) => work += k / U + 1,
            }
        }
        if over_budget(work, j) {
            let rest = &hay[j..];
            let end = crate::wide::wcslen_g::<V>(rest);
            return two_way(&rest[..end], needle, |c| c).map(|i| i + j);
        }
        j += 1;
    }
    None
}
