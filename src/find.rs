//! Substring search (`memmem`, `strstr`, `strcasestr`, `wcsstr`).
//!
//! The fast path is a SIMD "packed pair" prefilter: positions where both the
//! needle's first and last byte match are verified with the SIMD mismatch
//! kernel. Verification work is charged against a budget proportional to the
//! haystack scanned so far; inputs that exhaust it (periodic, low-entropy, or
//! adversarial text) continue with Two-Way, so every search is O(n + m).

use crate::scan::{EqOrNul, InSetOrNul, Mismatch, StrMismatch, WEq, WMismatch, first};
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
    let (ms, p) = max_suffix(needle, canon, false);
    let (msr, pr) = max_suffix(needle, canon, true);
    let (suffix, period) = if msr.wrapping_add(1) < ms.wrapping_add(1) {
        (ms.wrapping_add(1), p)
    } else {
        (msr.wrapping_add(1), pr)
    };
    let eq = |i: usize, j: usize| canon(needle[i]) == canon(hay[i + j]);

    let periodic =
        suffix + period <= m && (0..suffix).all(|i| canon(needle[i]) == canon(needle[i + period]));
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
            match crate::mem::memchr_g::<V>(&self.hay[self.avail..want], 0) {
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

/// Long-needle search after glibc's `string/memmem.c`: the shift table is
/// indexed by a hash of the haystack byte pair under the needle's end, which
/// skips close to a needle length per step even on small alphabets.
/// Verification work is budgeted; Two-Way takes over if it runs out.
#[inline(always)]
fn skip_search<V: Vector, const FOLD: bool, const NUL: bool>(
    hay: &[u8],
    needle: &[u8],
) -> Option<usize> {
    let m = needle.len();
    let m1 = m - 1;
    let canon = |b: u8| fold(b, FOLD);
    let hash =
        |prev: u8, cur: u8| (canon(cur) as usize).wrapping_sub((canon(prev) as usize) << 3) & 255;
    debug_assert!((3..=256).contains(&m));
    let mut shift = [0u8; 256];
    for i in 1..m1 {
        shift[hash(needle[i - 1], needle[i])] = i as u8;
    }
    let end_hash = hash(needle[m1 - 1], needle[m1]);
    let shift1 = m1 - shift[end_hash] as usize;
    shift[end_hash] = m1 as u8;

    let mut win = Window::new(hay, NUL);
    let (mut p, mut work) = (0usize, 0usize);
    while win.covers::<V>(p + m) {
        // Skip ahead until the pair under the needle's end hashes like a
        // pair in the needle.
        let tmp = loop {
            p += m1;
            let t = shift[hash(hay[p - 1], hay[p])] as usize;
            if t != 0 || !win.covers::<V>(p + m) {
                break t;
            }
        };
        p -= tmp;
        if tmp < m1 {
            continue;
        }
        // The end pair matches; equal leading bytes imply an equal last byte.
        // SAFETY: p + m <= win.avail <= hay.len().
        match unsafe { verify::<V, FOLD>(hay.as_ptr().add(p), needle.as_ptr(), m1) } {
            None => return Some(p),
            Some(k) => work += k + 1,
        }
        if over_budget(work, p) {
            let end = win.len::<V>();
            return two_way(&hay[p..end], needle, canon).map(|i| i + p);
        }
        p += shift1;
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
        _ if m > SKIP_MAX => return two_way(hay, needle, |b| b),
        _ if m >= LONG => return skip_search::<V, false, false>(hay, needle),
        _ => {}
    }
    // SAFETY: both slices are readable for their lengths; m >= 2.
    match unsafe { prefilter::<V, false, false>(hay.as_ptr(), hay.len(), needle.as_ptr(), m) } {
        Pre::Found(i) => Some(i),
        Pre::Missing => None,
        Pre::Fallback(j) => two_way(&hay[j..], needle, |b| b).map(|i| i + j),
    }
}

/// `strstr`/`strcasestr` on C strings: `needle` holds no NUL and has at
/// least one byte; `hay` ends at its first NUL or slice end.
#[inline(always)]
pub(crate) fn strstr<V: Vector, const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    debug_assert!(m >= 1);
    if m == 1 {
        let c = needle[0];
        let p = hay.as_ptr();
        // SAFETY: the slice is readable for its length.
        let hit = unsafe {
            if FOLD {
                let (lo, up) = (c.to_ascii_lowercase(), c.to_ascii_uppercase());
                first::<V, _>(
                    InSetOrNul {
                        p,
                        set: [lo, up, lo, up],
                    },
                    hay.len(),
                )
            } else {
                first::<V, _>(EqOrNul { p, c }, hay.len())
            }
        };
        return hit.filter(|&i| hay[i] != 0);
    }
    if m > SKIP_MAX {
        let end = crate::str::strlen_g::<V>(hay);
        return two_way(&hay[..end], needle, |b| fold(b, FOLD));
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
            two_way(&rest[..end], needle, |b| fold(b, FOLD)).map(|i| i + j)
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
