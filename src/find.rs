//! Substring search (`memmem`, `strstr`, `strcasestr`, `wcsstr`).
//!
//! The fast path is a SIMD "packed pair" prefilter: positions where both the
//! needle's first and last byte match are verified with the SIMD mismatch
//! kernel. Verification work is charged against a budget proportional to the
//! haystack scanned so far; inputs that exhaust it (periodic, low-entropy, or
//! adversarial text) continue with Two-Way, so every search is O(n + m).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::uint8x16_t;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128i, __m256i};

use crate::scan::{Eq, InSet2OrNul, Mismatch, StrMismatch, WEq, WMismatch, first};
use crate::types::wchar_t;
use crate::vector::{Mask, Vector, to_lower};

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

/// Offset of the first byte in `p[..rem]` matching `ns` (or its ASCII
/// uppercase when `FOLD`, on NUL-free C-string haystacks).
#[inline(always)]
unsafe fn skip_to_suffix<V: Vector, const FOLD: bool>(
    p: *const u8,
    rem: usize,
    ns: u8,
) -> Option<usize> {
    let ns_up = ns.to_ascii_uppercase();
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

/// Defines out-of-line SIMD entry points (`*_avx2`, `*_sse2`, `*_neon`) and an
/// `#[inline(always)]` width-dispatching wrapper around `$impl_fn`.
macro_rules! outline_simd {
    (
        $(#[doc = $doc:expr])*
        fn $name:ident <V $(, const $c:ident : $cty:ty)*> ($hay:ident : $hty:ty, $needle:ident : $nty:ty) -> Option<usize>
            = $impl_fn:ident [$avx2:ident, $sse2:ident, $neon:ident];
    ) => {
        outline_simd!(@emit
            [$(doc = $doc)*]
            []
            fn $name <V $(, const $c : $cty)*> ($hay : $hty, $needle : $nty) -> Option<usize>
                = $impl_fn [$avx2, $sse2, $neon];
        );
    };
    (
        $(#[doc = $doc:expr])*
        cold fn $name:ident <V $(, const $c:ident : $cty:ty)*> ($hay:ident : $hty:ty, $needle:ident : $nty:ty) -> Option<usize>
            = $impl_fn:ident [$avx2:ident, $sse2:ident, $neon:ident];
    ) => {
        outline_simd!(@emit
            [$(doc = $doc)*]
            [cold]
            fn $name <V $(, const $c : $cty)*> ($hay : $hty, $needle : $nty) -> Option<usize>
                = $impl_fn [$avx2, $sse2, $neon];
        );
    };
    (@emit
        [$($doc:meta)*]
        [$($cold:meta)*]
        fn $name:ident <V $(, const $c:ident : $cty:ty)*> ($hay:ident : $hty:ty, $needle:ident : $nty:ty) -> Option<usize>
            = $impl_fn:ident [$avx2:ident, $sse2:ident, $neon:ident];
    ) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        $(#[$cold])*
        #[inline(never)]
        unsafe fn $avx2<$(const $c: $cty),*>($hay: $hty, $needle: $nty) -> Option<usize> {
            $impl_fn::<__m256i $(, $c)*>($hay, $needle)
        }

        #[cfg(target_arch = "x86_64")]
        #[cold]
        #[inline(never)]
        fn $sse2<$(const $c: $cty),*>($hay: $hty, $needle: $nty) -> Option<usize> {
            $impl_fn::<__m128i $(, $c)*>($hay, $needle)
        }

        #[cfg(target_arch = "aarch64")]
        $(#[$cold])*
        #[inline(never)]
        fn $neon<$(const $c: $cty),*>($hay: $hty, $needle: $nty) -> Option<usize> {
            $impl_fn::<uint8x16_t $(, $c)*>($hay, $needle)
        }

        $(#[$doc])*
        #[inline(always)]
        fn $name<V: Vector $(, const $c: $cty)*>($hay: $hty, $needle: $nty) -> Option<usize> {
            #[cfg(target_arch = "x86_64")]
            {
                if V::BYTES == 32 {
                    // SAFETY: only reached from the AVX2 instantiation.
                    unsafe { $avx2::<$($c),*>($hay, $needle) }
                } else {
                    $sse2::<$($c),*>($hay, $needle)
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                $neon::<$($c),*>($hay, $needle)
            }
        }
    };
}

outline_simd! {
    /// Out-of-line SIMD-accelerated Two-Way search for byte slices: keeps the
    /// fallback path and its stack frame out of the hot short-needle entry points.
    cold fn two_way_bytes<V, const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize>
        = two_way_bytes_impl [two_way_bytes_avx2, two_way_bytes_sse2, two_way_bytes_neon];
}

/// Per-element behavior for `two_way_impl`, parameterized via a zero-sized
/// trait rather than closures so `skip` can carry `#[inline(always)]` and
/// stay inside the caller's `#[target_feature(enable = "avx2")]` body.
trait TwoWaySpec {
    type Elem: Copy + Ord;

    fn canon(c: Self::Elem) -> Self::Elem;

    /// Offset of the first element in `p[..rem]` whose canonical value matches `ns`.
    ///
    /// # Safety
    /// `p` must be readable for `rem` elements.
    unsafe fn skip(p: *const Self::Elem, rem: usize, ns: Self::Elem) -> Option<usize>;
}

struct BytesSpec<V, const FOLD: bool>(core::marker::PhantomData<V>);

impl<V: Vector, const FOLD: bool> TwoWaySpec for BytesSpec<V, FOLD> {
    type Elem = u8;

    #[inline(always)]
    fn canon(b: u8) -> u8 {
        fold(b, FOLD)
    }

    #[inline(always)]
    unsafe fn skip(p: *const u8, rem: usize, ns: u8) -> Option<usize> {
        // SAFETY: forwarded from caller.
        unsafe { skip_to_suffix::<V, FOLD>(p, rem, ns) }
    }
}

struct WideSpec<V>(core::marker::PhantomData<V>);

impl<V: Vector> TwoWaySpec for WideSpec<V> {
    type Elem = wchar_t;

    #[inline(always)]
    fn canon(c: wchar_t) -> wchar_t {
        c
    }

    #[inline(always)]
    unsafe fn skip(p: *const wchar_t, rem: usize, ns: wchar_t) -> Option<usize> {
        const U: usize = core::mem::size_of::<wchar_t>();
        // SAFETY: `p` is readable for `rem` wide characters (`rem * U` bytes).
        unsafe { first::<V, _>(WEq::<false> { p: p.cast(), c: ns }, rem * U).map(|off| off / U) }
    }
}

/// Generic SIMD-accelerated Two-Way search (Crochemore-Perrin): skips
/// non-matching runs of `needle[suffix]` via `S::skip` while remaining O(n + m).
#[inline(always)]
fn two_way_impl<S: TwoWaySpec>(hay: &[S::Elem], needle: &[S::Elem]) -> Option<usize> {
    let (hl, m) = (hay.len(), needle.len());
    if m == 0 {
        return Some(0);
    }
    if m > hl {
        return None;
    }
    let (suffix, period, periodic) = critical_factorization(needle, S::canon);

    let (hp, np) = (hay.as_ptr(), needle.as_ptr());
    let ns = S::canon(needle[suffix]);
    let max_j = hl - m;

    // SAFETY: all accesses satisfy `j <= max_j` and `i < m`, so `j + i < hl`.
    unsafe {
        let mut j = 0usize;
        if periodic {
            let mut memory = 0usize;
            while j <= max_j {
                if memory <= suffix && S::canon(*hp.add(j + suffix)) != ns {
                    j += S::skip(hp.add(j + suffix), max_j - j + 1, ns)?;
                    memory = 0;
                }
                let mut i = suffix.max(memory);
                while i < m && S::canon(*np.add(i)) == S::canon(*hp.add(j + i)) {
                    i += 1;
                }
                if i >= m {
                    let mut i = suffix.wrapping_sub(1);
                    while memory < i.wrapping_add(1)
                        && S::canon(*np.add(i)) == S::canon(*hp.add(j + i))
                    {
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
                if S::canon(*hp.add(j + suffix)) != ns {
                    j += S::skip(hp.add(j + suffix), max_j - j + 1, ns)?;
                }
                let mut i = suffix + 1;
                while i < m && S::canon(*np.add(i)) == S::canon(*hp.add(j + i)) {
                    i += 1;
                }
                if i >= m {
                    let mut i = suffix.wrapping_sub(1);
                    while i != usize::MAX && S::canon(*np.add(i)) == S::canon(*hp.add(j + i)) {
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

/// SIMD-accelerated Two-Way search for byte slices.
/// When `FOLD` is true, `hay` must not contain NUL bytes.
#[inline(always)]
fn two_way_bytes_impl<V: Vector, const FOLD: bool>(hay: &[u8], needle: &[u8]) -> Option<usize> {
    two_way_impl::<BytesSpec<V, FOLD>>(hay, needle)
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

/// Verifies candidate positions in one prefilter vector `a` (`cv` holds
/// first+last byte matches) starting at offset `i`, respecting NUL termination
/// when `NUL` is true. Returns `Some(Pre)` to terminate search, or `None` to
/// continue scanning.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn prefilter_check_vec<V: Vector, const FOLD: bool, const NUL: bool>(
    h: *const u8,
    nd: *const u8,
    m: usize,
    i: usize,
    work: &mut usize,
    a: V,
    cv: V,
    zero: V,
) -> Option<Pre> {
    // SAFETY: every load lies in `h[..hn]` or `nd[..m]` per caller's invariant.
    unsafe {
        let mut cand = cv.mask();
        let z = if NUL {
            a.eq8(zero).mask()
        } else {
            V::Mask::ZERO
        };
        if !z.is_zero() {
            cand = cand.before_first(z);
        }
        if !cand.is_zero() {
            let mut bits = cand.into_iter_bits();
            while !bits.is_zero() {
                let j = i + bits.first_byte();
                match verify::<V, FOLD>(h.add(j + 1), nd.add(1), m - 2) {
                    None => return Some(Pre::Found(j)),
                    Some(k) => *work += k + 1,
                }
                if over_budget(*work, j) {
                    return Some(Pre::Fallback(j));
                }
                bits = bits.clear_first();
            }
        }
        if !z.is_zero() {
            return Some(Pre::Missing);
        }
        None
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
        // On AArch64, `mask()` crosses NEON -> GPR (`shrn + fmov`), so scan
        // 32 bytes at a time with unpaired loads and a single combined
        // `any_nonzero()` (`umaxp + fmov`) check, only materializing masks on
        // a candidate match or NUL byte.
        #[cfg(target_arch = "aarch64")]
        while i + last + 2 * w <= hn {
            let p0 = h.add(i);
            let p1 = h.add(i + last);
            let a0 = V::load_off::<0>(p0);
            let a1 = V::load_off::<16>(p0);
            let b0 = V::load_off::<0>(p1);
            let b1 = V::load_off::<16>(p1);
            let (fa0, fb0, fa1, fb1) = if FOLD {
                (to_lower(a0), to_lower(b0), to_lower(a1), to_lower(b1))
            } else {
                (a0, b0, a1, b1)
            };
            let c0 = fa0.eq8(vf).and(fb0.eq8(vl));
            let c1 = fa1.eq8(vf).and(fb1.eq8(vl));
            let mut hit = c0.or(c1);
            if NUL {
                hit = hit.or(a0.eq8(zero).or(a1.eq8(zero)));
            }
            if !hit.any_nonzero() {
                i += 2 * w;
                continue;
            }
            if let Some(res) =
                prefilter_check_vec::<V, FOLD, NUL>(h, nd, m, i, &mut work, a0, c0, zero)
            {
                return res;
            }
            if let Some(res) =
                prefilter_check_vec::<V, FOLD, NUL>(h, nd, m, i + w, &mut work, a1, c1, zero)
            {
                return res;
            }
            i += 2 * w;
        }
        while i + last + w <= hn {
            let a = V::load(h.add(i));
            let b = V::load(h.add(i + last));
            let (fa, fb) = if FOLD {
                (to_lower(a), to_lower(b))
            } else {
                (a, b)
            };
            let cv = fa.eq8(vf).and(fb.eq8(vl));
            #[cfg(target_arch = "aarch64")]
            if NUL && !cv.or(a.eq8(zero)).any_nonzero() {
                i += w;
                continue;
            }
            if let Some(res) =
                prefilter_check_vec::<V, FOLD, NUL>(h, nd, m, i, &mut work, a, cv, zero)
            {
                return res;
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
    #[inline(always)]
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

outline_simd! {
    /// Out-of-line long-needle skip search: keeps the 1 KiB shift table off the
    /// short-needle `strstr`/`memmem` stack frame.
    fn skip_search<V, const FOLD: bool, const NUL: bool>(hay: &[u8], needle: &[u8]) -> Option<usize>
        = skip_search_impl [skip_search_avx2, skip_search_sse2, skip_search_neon];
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

outline_simd! {
    cold fn two_way_wide<V>(hay: &[wchar_t], needle: &[wchar_t]) -> Option<usize>
        = two_way_wide_impl [two_way_wide_avx2, two_way_wide_sse2, two_way_wide_neon];
}

/// SIMD-accelerated Two-Way search for `wchar_t` slices.
#[inline(always)]
fn two_way_wide_impl<V: Vector>(hay: &[wchar_t], needle: &[wchar_t]) -> Option<usize> {
    two_way_impl::<WideSpec<V>>(hay, needle)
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
            return two_way_wide::<V>(&rest[..end], needle).map(|i| i + j);
        }
        j += 1;
    }
    None
}
