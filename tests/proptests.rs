//! Property-based tests comparing every public API against independent
//! pure-Rust reference oracles across arbitrary sizes, subslice alignments,
//! embedded NULs, unterminated slices, overlaps, and edge-case alphabets.
//!
//! Because every oracle is pure Rust, this entire suite also runs under Miri
//! (both AVX2 and SSE2) and AddressSanitizer.

use core::cmp::Ordering;
use core::ops::Deref;
use faststrings as fs;
use faststrings::types::wchar_t;
use proptest::prelude::*;

/// Keep Miri fast while giving normal / ASan runs thorough randomized coverage.
fn cfg() -> ProptestConfig {
    let cases = if cfg!(miri) { 6 } else { 96 };
    ProptestConfig {
        cases,
        max_shrink_iters: if cfg!(miri) { 0 } else { 512 },
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

/// Non-NUL bytes biased toward ASCII case-folding boundaries (`@`, `A`, `Z`,
/// `[`, `` ` ``, `a`, `z`, `{`), digits, delimiters, and high bytes.
fn non_nul_byte() -> impl Strategy<Value = u8> {
    prop_oneof![
        6 => prop::sample::select(vec![
            b'@', b'A', b'B', b'Z', b'[', b'`', b'a', b'b', b'z', b'{',
            b'0', b'1', b'9', b',', b' ', 0x7f, 0x80, 0xfe, 0xff,
        ]),
        4 => 1u8..=255,
    ]
}

fn rich_byte() -> impl Strategy<Value = u8> {
    prop_oneof![
        1 => Just(0u8),
        9 => non_nul_byte(),
    ]
}

/// Sizes spanning scalar, SSE2, AVX2 1x/4x/8x, alignment, and tail boundaries.
fn interesting_len() -> impl Strategy<Value = usize> {
    #[cfg(miri)]
    {
        prop_oneof![
            4 => 0usize..=72,
            2 => 125usize..=135,
            2 => 252usize..=292,
            1 => 380usize..=390,
        ]
    }
    #[cfg(not(miri))]
    {
        prop_oneof![
            4 => 0usize..=80,
            3 => 81usize..=300,
            2 => 301usize..=600,
            1 => 601usize..=1200,
        ]
    }
}

fn byte_vec() -> impl Strategy<Value = Vec<u8>> {
    interesting_len().prop_flat_map(|n| prop::collection::vec(rich_byte(), n))
}

fn non_nul_vec() -> impl Strategy<Value = Vec<u8>> {
    interesting_len().prop_flat_map(|n| prop::collection::vec(non_nul_byte(), n))
}

/// C-string buffer: long non-NUL body of `interesting_len()` (so SIMD 4x/8x
/// loops are truly exercised), optionally followed by a NUL terminator and
/// non-NUL trailing junk (to verify stop-at-NUL semantics).
fn cstr_vec() -> impl Strategy<Value = Vec<u8>> {
    (
        non_nul_vec(),
        any::<bool>(),
        prop::collection::vec(non_nul_byte(), 0..=40),
    )
        .prop_map(|(mut body, terminate, junk)| {
            if terminate {
                body.push(0);
                body.extend_from_slice(&junk);
            }
            body
        })
}

fn non_nul_wchar() -> impl Strategy<Value = wchar_t> {
    let sign_bit: wchar_t = (1 as wchar_t) << (wchar_t::BITS - 1);
    let samples = vec![
        b'@' as wchar_t,
        b'A' as wchar_t,
        b'Z' as wchar_t,
        b'a' as wchar_t,
        b'z' as wchar_t,
        b'0' as wchar_t,
        0x7f as wchar_t,
        0x80 as wchar_t,
        0x3b1 as wchar_t,
        0x1_0042u32 as wchar_t,
        (-1i32) as wchar_t,
        (-128i32) as wchar_t,
        sign_bit,
        wchar_t::MAX,
    ];
    assert!(samples.iter().all(|&w| w != 0));
    prop_oneof![
        6 => prop::sample::select(samples),
        3 => any::<wchar_t>().prop_map(|w| if w == 0 { 1 } else { w }),
    ]
}

fn rich_wchar() -> impl Strategy<Value = wchar_t> {
    prop_oneof![
        1 => Just(0 as wchar_t),
        9 => non_nul_wchar(),
    ]
}

fn wide_len() -> impl Strategy<Value = usize> {
    #[cfg(miri)]
    {
        prop_oneof![4 => 0usize..=20, 2 => 28usize..=40, 1 => 62usize..=76]
    }
    #[cfg(not(miri))]
    {
        prop_oneof![4 => 0usize..=40, 3 => 41usize..=160, 1 => 161usize..=340]
    }
}

/// Wide-string buffer with a long non-zero body and optional 0 + trailing junk.
fn wcstr_vec() -> impl Strategy<Value = Vec<wchar_t>> {
    (
        wide_len().prop_flat_map(|n| prop::collection::vec(non_nul_wchar(), n)),
        any::<bool>(),
        prop::collection::vec(non_nul_wchar(), 0..=16),
    )
        .prop_map(|(mut body, terminate, junk)| {
            if terminate {
                body.push(0);
                body.extend_from_slice(&junk);
            }
            body
        })
}

/// Owns a slice shifted by `off` elements inside sentinel-padded storage to
/// exercise arbitrary pointer alignment.
struct Aligned<T> {
    buf: Vec<T>,
    off: usize,
    len: usize,
}

impl<T: Copy> Aligned<T> {
    fn new(data: &[T], off: usize, sentinel: T) -> Self {
        let mut buf = vec![sentinel; off + data.len() + 33];
        buf[off..off + data.len()].copy_from_slice(data);
        Self {
            buf,
            off,
            len: data.len(),
        }
    }
}

impl<T> Deref for Aligned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.buf[self.off..self.off + self.len]
    }
}

// ---------------------------------------------------------------------------
// Pure-Rust reference models
// ---------------------------------------------------------------------------

fn ref_cstr(s: &[u8]) -> &[u8] {
    match s.iter().position(|&b| b == 0) {
        Some(i) => &s[..i],
        None => s,
    }
}

fn ref_wcstr(s: &[wchar_t]) -> &[wchar_t] {
    match s.iter().position(|&c| c == 0) {
        Some(i) => &s[..i],
        None => s,
    }
}

fn ref_strcmp(a: &[u8], b: &[u8], n: usize, fold: bool) -> Ordering {
    let norm = |c: u8| if fold { c.to_ascii_lowercase() } else { c };
    ref_cstr(a)
        .iter()
        .copied()
        .chain(Some(0))
        .take(n)
        .map(norm)
        .cmp(ref_cstr(b).iter().copied().chain(Some(0)).take(n).map(norm))
}

fn ref_wlower(c: wchar_t) -> wchar_t {
    if (b'A' as wchar_t..=b'Z' as wchar_t).contains(&c) {
        c + 32
    } else {
        c
    }
}

fn ref_wcscmp(a: &[wchar_t], b: &[wchar_t], n: usize, fold: bool) -> Ordering {
    let norm = |c: wchar_t| if fold { ref_wlower(c) } else { c };
    ref_wcstr(a)
        .iter()
        .copied()
        .chain(Some(0))
        .take(n)
        .map(norm)
        .cmp(
            ref_wcstr(b)
                .iter()
                .copied()
                .chain(Some(0))
                .take(n)
                .map(norm),
        )
}

fn ref_find<T: PartialEq>(h: &[T], n: &[T]) -> Option<usize> {
    if n.is_empty() {
        return Some(0);
    }
    h.windows(n.len()).position(|w| w == n)
}

// ---------------------------------------------------------------------------
// Memory & raw kernel properties
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(cfg())]

    #[test]
    fn prop_raw_memcpy_and_memset(
        src_data in byte_vec(),
        so in 0usize..64,
        doff in 0usize..64,
        fill_byte in any::<u8>(),
    ) {
        let n = src_data.len();
        let src = Aligned::new(&src_data, so, 0xA5);
        let mut dst_buf = vec![0xE7u8; doff + n + 64];

        let ret = unsafe {
            fs::raw::memcpy(dst_buf.as_mut_ptr().add(doff), src.as_ptr(), n)
        };
        prop_assert_eq!(ret, unsafe { dst_buf.as_mut_ptr().add(doff) });
        prop_assert_eq!(&dst_buf[doff..doff + n], &*src);
        prop_assert!(dst_buf[..doff].iter().all(|&b| b == 0xE7));
        prop_assert!(dst_buf[doff + n..].iter().all(|&b| b == 0xE7));

        let ret = unsafe { fs::raw::memset(dst_buf.as_mut_ptr().add(doff), fill_byte, n) };
        prop_assert_eq!(ret, unsafe { dst_buf.as_mut_ptr().add(doff) });
        prop_assert!(dst_buf[doff..doff + n].iter().all(|&b| b == fill_byte));
        prop_assert!(dst_buf[..doff].iter().all(|&b| b == 0xE7));
        prop_assert!(dst_buf[doff + n..].iter().all(|&b| b == 0xE7));
    }

    #[test]
    fn prop_raw_memmove_all_overlaps(
        init in byte_vec(),
        n_frac in 0usize..=100,
        src_frac in 0usize..=100,
        dst_frac in 0usize..=100,
    ) {
        let cap = init.len();
        let n = cap * n_frac / 100;
        let slack = cap - n;
        let so = slack * src_frac / 100;
        let d0 = slack * dst_frac / 100;

        let mut got = init.clone();
        let mut expected = init;
        expected.copy_within(so..so + n, d0);

        let ret = unsafe {
            fs::raw::memmove(got.as_mut_ptr().add(d0), got.as_ptr().add(so), n)
        };
        prop_assert_eq!(ret, unsafe { got.as_mut_ptr().add(d0) });
        prop_assert_eq!(got, expected);
    }

    #[test]
    fn prop_mem_slice_ops(
        a_raw in byte_vec(),
        b_raw in byte_vec(),
        oa in 0usize..32,
        ob in 0usize..32,
        c in rich_byte(),
        n_lim in 0usize..=640,
    ) {
        let a = Aligned::new(&a_raw, oa, 0xA5);
        let b = Aligned::new(&b_raw, ob, 0xA5);

        prop_assert_eq!(fs::mem::memchr(&a, c), a.iter().position(|&x| x == c));
        prop_assert_eq!(fs::mem::memrchr(&a, c), a.iter().rposition(|&x| x == c));

        prop_assert_eq!(fs::mem::memcmp(&a, &b).cmp(&0), (*a).cmp(&*b));
        prop_assert_eq!(fs::mem::bcmp(&a, &b) == 0, *a == *b);
        let k = a.len().min(b.len()).min(n_lim);
        prop_assert_eq!(fs::mem::memcmp_n(&a, &b, n_lim).cmp(&0), a[..k].cmp(&b[..k]));

        let mut dst = vec![0xDDu8; b.len()];
        let expected_mc = a[..a.len().min(b.len())].iter().position(|&x| x == c);
        let got_mc = fs::mem::memccpy(&mut dst, &a, c);
        match expected_mc {
            Some(pos) => {
                prop_assert_eq!(got_mc, Some(pos + 1));
                prop_assert_eq!(&dst[..=pos], &a[..=pos]);
                prop_assert!(dst[pos + 1..].iter().all(|&x| x == 0xDD));
            }
            None => {
                let m = a.len().min(b.len());
                prop_assert_eq!(got_mc, None);
                prop_assert_eq!(&dst[..m], &a[..m]);
                prop_assert!(dst[m..].iter().all(|&x| x == 0xDD));
            }
        }

        let mut d2 = vec![0xCCu8; b.len()];
        let copied = fs::mem::memcpy(&mut d2, &a);
        prop_assert_eq!(copied, a.len().min(b.len()));
        prop_assert_eq!(&d2[..copied], &a[..copied]);

        let mut d3 = vec![0xBBu8; b.len()];
        prop_assert_eq!(fs::bcopy::bcopy(&a, &mut d3), copied);
        prop_assert_eq!(&d3[..copied], &a[..copied]);

        fs::mem::bzero(&mut d3);
        prop_assert!(d3.iter().all(|&x| x == 0));
        d3.fill(0x55);
        fs::mem::explicit_bzero(&mut d3);
        prop_assert!(d3.iter().all(|&x| x == 0));
    }

    #[test]
    fn prop_memmem_and_strstr(
        h_raw in cstr_vec(),
        n_len in 0usize..=64,
        n_slice_off in 0usize..=64,
        from_haystack in any::<bool>(),
        oh in 0usize..32,
        on in 0usize..32,
    ) {
        let needle_data: Vec<u8> = if from_haystack && !h_raw.is_empty() {
            let start = n_slice_off % h_raw.len();
            let end = (start + n_len).min(h_raw.len());
            h_raw[start..end].to_vec()
        } else {
            (0..n_len).map(|i| [b'a', b'A', b'b', b'B', 0][i % 5]).collect()
        };
        let h = Aligned::new(&h_raw, oh, 0xA5);
        let needle = Aligned::new(&needle_data, on, 0xA5);

        prop_assert_eq!(fs::mem::memmem(&h, &needle), ref_find(&h, &needle));

        let hc = ref_cstr(&h);
        let nc = ref_cstr(&needle);
        prop_assert_eq!(fs::search::strstr(&h, &needle), ref_find(hc, nc));

        let h_lo: Vec<u8> = hc.iter().map(|b| b.to_ascii_lowercase()).collect();
        let n_lo: Vec<u8> = nc.iter().map(|b| b.to_ascii_lowercase()).collect();
        prop_assert_eq!(fs::search::strcasestr(&h, &needle), ref_find(&h_lo, &n_lo));
    }

    #[test]
    fn prop_str_lengths_and_comparisons(
        a_raw in cstr_vec(),
        b_raw in cstr_vec(),
        same_prefix in any::<bool>(),
        flip_case in any::<bool>(),
        oa in 0usize..32,
        ob in 0usize..32,
        n_lim in 0usize..=1200,
    ) {
        // When `same_prefix` is true, build `b_mod` identical to `a_raw` (optionally
        // case-flipped) with a single mutation near the end of the C-string body
        // so deep SIMD scan paths are always stressed.
        let b_mod = if same_prefix {
            let mut v: Vec<u8> = a_raw
                .iter()
                .map(|&c| {
                    if flip_case && c.is_ascii_alphabetic() {
                        c ^ 0x20
                    } else {
                        c
                    }
                })
                .collect();
            let body_len = ref_cstr(&v).len();
            if body_len > 0
                && let Some(&first) = b_raw.first()
            {
                v[body_len - 1] = first;
            }
            v
        } else {
            b_raw
        };

        let a = Aligned::new(&a_raw, oa, 0xA5);
        let b = Aligned::new(&b_mod, ob, 0xA5);

        let sa = ref_cstr(&a);
        prop_assert_eq!(fs::str::strlen(&a), sa.len());
        prop_assert_eq!(fs::str::strnlen(&a, n_lim), sa.len().min(n_lim));

        prop_assert_eq!(fs::str::strcmp(&a, &b).cmp(&0), ref_strcmp(&a, &b, usize::MAX, false));
        prop_assert_eq!(fs::str::strcoll(&a, &b).cmp(&0), ref_strcmp(&a, &b, usize::MAX, false));
        prop_assert_eq!(fs::str::strncmp(&a, &b, n_lim).cmp(&0), ref_strcmp(&a, &b, n_lim, false));
        prop_assert_eq!(fs::str::strcasecmp(&a, &b).cmp(&0), ref_strcmp(&a, &b, usize::MAX, true));
        prop_assert_eq!(
            fs::str::strncasecmp(&a, &b, n_lim).cmp(&0),
            ref_strcmp(&a, &b, n_lim, true)
        );

        prop_assert_eq!(fs::str::strverscmp(&a, &a), 0);
        prop_assert_eq!(fs::str::strverscmp(&a, &b).signum(), -fs::str::strverscmp(&b, &a).signum());
    }

    #[test]
    fn prop_str_copies_and_concats(
        src_raw in cstr_vec(),
        dest_len in interesting_len(),
        n_lim in 0usize..=1200,
        os in 0usize..32,
        od in 0usize..32,
        prefix_raw in non_nul_vec(),
    ) {
        let src = Aligned::new(&src_raw, os, 0xA5);
        let slen = ref_cstr(&src).len();

        let mut bd = vec![0xEEu8; od + dest_len + 33];
        let dst = &mut bd[od..od + dest_len];
        let r_cpy = fs::str::strcpy(dst, &src);
        let m = dest_len.min(src.len());
        let has_nul_in_m = slen < m;
        let expected_written = if has_nul_in_m { slen + 1 } else { m };
        prop_assert_eq!(r_cpy, expected_written);
        prop_assert_eq!(&dst[..expected_written], &src[..expected_written]);
        prop_assert!(dst[expected_written..].iter().all(|&b| b == 0xEE));
        prop_assert!(bd[..od].iter().all(|&b| b == 0xEE));
        prop_assert!(bd[od + dest_len..].iter().all(|&b| b == 0xEE));

        let mut dst2 = vec![0xEEu8; dest_len];
        let r_stp = fs::str::stpcpy(&mut dst2, &src);
        let expected_stp = if has_nul_in_m { slen } else { m };
        prop_assert_eq!(r_stp, expected_stp);
        prop_assert_eq!(&dst2[..expected_written], &src[..expected_written]);
        prop_assert!(dst2[expected_written..].iter().all(|&b| b == 0xEE));

        let limit = dest_len.min(n_lim);
        let copy_n = slen.min(limit);
        let mut dst3 = vec![0xEEu8; dest_len];
        prop_assert_eq!(fs::str::strncpy(&mut dst3, &src, n_lim), limit);
        prop_assert_eq!(&dst3[..copy_n], &src[..copy_n]);
        prop_assert!(dst3[copy_n..limit].iter().all(|&b| b == 0));
        prop_assert!(dst3[limit..].iter().all(|&b| b == 0xEE));

        let mut dst4 = vec![0xEEu8; dest_len];
        prop_assert_eq!(fs::stpncpy::stpncpy(&mut dst4, &src, n_lim), copy_n);
        prop_assert_eq!(dst4, dst3);

        let mut dst5 = vec![0xEEu8; dest_len];
        prop_assert_eq!(fs::str::strlcpy(&mut dst5, &src), slen);
        if dest_len > 0 {
            let k = slen.min(dest_len - 1);
            prop_assert_eq!(&dst5[..k], &src[..k]);
            prop_assert_eq!(dst5[k], 0);
            prop_assert!(dst5[k + 1..].iter().all(|&b| b == 0xEE));
        }
        let mut dst6 = vec![0xEEu8; dest_len];
        prop_assert_eq!(fs::strxfrm::strxfrm(&mut dst6, &src), slen);

        let dup = fs::strdup::strdup(&src);
        prop_assert_eq!(&dup[..slen], &src[..slen]);
        prop_assert_eq!(dup[slen], 0);
        prop_assert_eq!(dup.len(), slen + 1);

        let ndup = fs::strndup::strndup(&src, n_lim);
        let nlen = slen.min(n_lim);
        prop_assert_eq!(&ndup[..nlen], &src[..nlen]);
        prop_assert_eq!(ndup[nlen], 0);
        prop_assert_eq!(ndup.len(), nlen + 1);

        if dest_len > 0 {
            let p_len = prefix_raw.len().min(dest_len - 1);
            let mut cat_buf = vec![0xEEu8; dest_len];
            cat_buf[..p_len].copy_from_slice(&prefix_raw[..p_len]);
            cat_buf[p_len] = 0;

            let room = dest_len - p_len - 1;
            let app = slen.min(room);
            prop_assert_eq!(fs::str::strcat(&mut cat_buf, &src), p_len + app);
            prop_assert_eq!(&cat_buf[..p_len], &prefix_raw[..p_len]);
            prop_assert_eq!(&cat_buf[p_len..p_len + app], &src[..app]);
            prop_assert_eq!(cat_buf[p_len + app], 0);

            cat_buf.fill(0xEE);
            cat_buf[..p_len].copy_from_slice(&prefix_raw[..p_len]);
            cat_buf[p_len] = 0;
            let app_n = slen.min(n_lim).min(room);
            prop_assert_eq!(fs::str::strncat(&mut cat_buf, &src, n_lim), p_len + app_n);
            prop_assert_eq!(&cat_buf[p_len..p_len + app_n], &src[..app_n]);
            prop_assert_eq!(cat_buf[p_len + app_n], 0);

            cat_buf.fill(0xEE);
            cat_buf[..p_len].copy_from_slice(&prefix_raw[..p_len]);
            cat_buf[p_len] = 0;
            prop_assert_eq!(fs::str::strlcat(&mut cat_buf, &src), p_len + slen);
            prop_assert_eq!(&cat_buf[p_len..p_len + app], &src[..app]);
            prop_assert_eq!(cat_buf[p_len + app], 0);
        }
    }

    #[test]
    fn prop_search_and_tokens(
        s_raw in cstr_vec(),
        set_raw in prop::collection::vec(rich_byte(), 0..=48),
        c in rich_byte(),
        os in 0usize..32,
    ) {
        let s = Aligned::new(&s_raw, os, 0xA5);
        let cs = ref_cstr(&s);
        let has_nul = cs.len() < s.len();

        let exp_chr = if c == 0 {
            has_nul.then_some(cs.len())
        } else {
            cs.iter().position(|&b| b == c)
        };
        let exp_rchr = if c == 0 {
            has_nul.then_some(cs.len())
        } else {
            cs.iter().rposition(|&b| b == c)
        };
        prop_assert_eq!(fs::search::strchr(&s, c), exp_chr);
        prop_assert_eq!(fs::search::index(&s, c), exp_chr);
        prop_assert_eq!(fs::search::strchrnul(&s, c), exp_chr.unwrap_or(cs.len()));
        prop_assert_eq!(fs::search::strrchr(&s, c), exp_rchr);
        prop_assert_eq!(fs::search::rindex(&s, c), exp_rchr);

        let set = ref_cstr(&set_raw);
        let exp_spn = cs.iter().take_while(|b| set.contains(b)).count();
        let exp_cspn = cs.iter().take_while(|b| !set.contains(b)).count();
        let exp_pbrk = cs.iter().position(|b| set.contains(b));
        prop_assert_eq!(fs::search::strspn(&s, &set_raw), exp_spn);
        prop_assert_eq!(fs::search::strcspn(&s, &set_raw), exp_cspn);
        prop_assert_eq!(fs::search::strpbrk(&s, &set_raw), exp_pbrk);

        let exp_toks: Vec<&[u8]> = cs
            .split(|b| set.contains(b))
            .filter(|t| !t.is_empty())
            .collect();
        let mut got_toks = Vec::new();
        let mut save = 0usize;
        while let Some(tok) = fs::strtok_r::strtok_r(&s, &set_raw, &mut save) {
            got_toks.push(tok);
        }
        prop_assert_eq!(&got_toks, &exp_toks);

        let mut got_tok2 = Vec::new();
        let mut st = 0usize;
        while let Some(tok) = fs::strtok::strtok(&s, &set_raw, &mut st) {
            got_tok2.push(tok);
        }
        prop_assert_eq!(&got_tok2, &exp_toks);

        let iter_toks: Vec<&[u8]> = fs::token::strtok_iter(&s, &set_raw).collect();
        prop_assert_eq!(&iter_toks, &exp_toks);

        let exp_split: Vec<&[u8]> = cs.split(|b| set.contains(b)).collect();
        let got_split: Vec<&[u8]> = fs::token::strsep_iter(&s, &set_raw).collect();
        prop_assert_eq!(&got_split, &exp_split);
    }

    #[test]
    fn prop_wide_and_wmem(
        a_raw in wcstr_vec(),
        b_raw in wcstr_vec(),
        same_prefix in any::<bool>(),
        c in rich_wchar(),
        n_lim in 0usize..=360,
        oa in 0usize..16,
        ob in 0usize..16,
    ) {
        let b_mod = if same_prefix {
            let mut v = a_raw.clone();
            let body_len = ref_wcstr(&v).len();
            if body_len > 0
                && let Some(&first) = b_raw.first()
            {
                v[body_len - 1] = first;
            }
            v
        } else {
            b_raw
        };

        let a = Aligned::new(&a_raw, oa, 77);
        let b = Aligned::new(&b_mod, ob, 88);

        prop_assert_eq!(fs::wmem::wmemchr(&a, c), a.iter().position(|&x| x == c));
        prop_assert_eq!(fs::wmem::wmemrchr(&a, c), a.iter().rposition(|&x| x == c));
        prop_assert_eq!(fs::wmem::wmemcmp(&a, &b).cmp(&0), (*a).cmp(&*b));

        let mut wd = vec![(-99i32) as wchar_t; b.len()];
        let copied = fs::wmem::wmemcpy(&mut wd, &a);
        prop_assert_eq!(copied, a.len().min(b.len()));
        prop_assert_eq!(&wd[..copied], &a[..copied]);
        prop_assert_eq!(fs::wmem::wmemset(&mut wd, c), b.len());
        prop_assert!(wd.iter().all(|&x| x == c));

        let wa = ref_wcstr(&a);
        let has_nul = wa.len() < a.len();
        prop_assert_eq!(fs::wide::wcslen(&a), wa.len());
        prop_assert_eq!(fs::wide::wcsnlen(&a, n_lim), wa.len().min(n_lim));
        prop_assert_eq!(fs::wide::wcscmp(&a, &b).cmp(&0), ref_wcscmp(&a, &b, usize::MAX, false));
        prop_assert_eq!(fs::wide::wcscoll(&a, &b).cmp(&0), ref_wcscmp(&a, &b, usize::MAX, false));
        prop_assert_eq!(fs::wide::wcsncmp(&a, &b, n_lim).cmp(&0), ref_wcscmp(&a, &b, n_lim, false));
        prop_assert_eq!(fs::wide::wcscasecmp(&a, &b).cmp(&0), ref_wcscmp(&a, &b, usize::MAX, true));
        prop_assert_eq!(
            fs::wide::wcsncasecmp(&a, &b, n_lim).cmp(&0),
            ref_wcscmp(&a, &b, n_lim, true)
        );

        let exp_wchr = if c == 0 {
            has_nul.then_some(wa.len())
        } else {
            wa.iter().position(|&x| x == c)
        };
        let exp_wrchr = if c == 0 {
            has_nul.then_some(wa.len())
        } else {
            wa.iter().rposition(|&x| x == c)
        };
        prop_assert_eq!(fs::wide::wcschr(&a, c), exp_wchr);
        prop_assert_eq!(fs::wide::wcschrnul(&a, c), exp_wchr.unwrap_or(wa.len()));
        prop_assert_eq!(fs::wide::wcsrchr(&a, c), exp_wrchr);

        let wb = ref_wcstr(&b);
        prop_assert_eq!(fs::wide::wcsstr(&a, &b), ref_find(wa, wb));

        let exp_wspn = wa.iter().take_while(|x| wb.contains(x)).count();
        let exp_wcspn = wa.iter().take_while(|x| !wb.contains(x)).count();
        let exp_wpbrk = wa.iter().position(|x| wb.contains(x));
        prop_assert_eq!(fs::wide::wcsspn(&a, &b), exp_wspn);
        prop_assert_eq!(fs::wide::wcscspn(&a, &b), exp_wcspn);
        prop_assert_eq!(fs::wide::wcspbrk(&a, &b), exp_wpbrk);

        const FILL: wchar_t = (-77i32) as wchar_t;
        let m = b.len().min(a.len());
        let has_nul_in_m = wa.len() < m;
        let exp_written = if has_nul_in_m { wa.len() + 1 } else { m };
        let mut d1 = vec![FILL; b.len()];
        prop_assert_eq!(fs::wide::wcscpy(&mut d1, &a), exp_written);
        prop_assert_eq!(&d1[..exp_written], &a[..exp_written]);
        prop_assert!(d1[exp_written..].iter().all(|&x| x == FILL));

        let lim = b.len().min(n_lim);
        let cn = wa.len().min(lim);
        let mut d2 = vec![FILL; b.len()];
        prop_assert_eq!(fs::wide::wcsncpy(&mut d2, &a, n_lim), lim);
        prop_assert_eq!(&d2[..cn], &a[..cn]);
        prop_assert!(d2[cn..lim].iter().all(|&x| x == 0));
        prop_assert!(d2[lim..].iter().all(|&x| x == FILL));

        let mut d3 = vec![FILL; b.len()];
        prop_assert_eq!(fs::wide::wcpncpy(&mut d3, &a, n_lim), cn);
        prop_assert_eq!(d3, d2);

        let mut d4 = vec![FILL; b.len()];
        prop_assert_eq!(fs::wide::wcslcpy(&mut d4, &a), wa.len());
        if !b.is_empty() {
            let k = wa.len().min(b.len() - 1);
            prop_assert_eq!(&d4[..k], &a[..k]);
            prop_assert_eq!(d4[k], 0);
        }

        let wdup = fs::wcsdup::wcsdup(&a);
        prop_assert_eq!(&wdup[..wa.len()], &a[..wa.len()]);
        prop_assert_eq!(wdup[wa.len()], 0);

        let mut d5 = vec![FILL; b.len()];
        prop_assert_eq!(fs::wcsxfrm::wcsxfrm(&mut d5, &a), wa.len());

        let exp_wtoks: Vec<&[wchar_t]> = wa
            .split(|x| wb.contains(x))
            .filter(|t| !t.is_empty())
            .collect();
        let mut got_wtoks = Vec::new();
        let mut wsave = 0usize;
        while let Some(t) = fs::wcstok::wcstok(&a, &b, &mut wsave) {
            got_wtoks.push(t);
        }
        prop_assert_eq!(got_wtoks, exp_wtoks);
    }

    #[test]
    fn prop_ffs_and_strerror(x in any::<i32>(), err in -5i32..160, buflen in 0usize..96) {
        let exp_ffs = if x == 0 {
            0
        } else {
            x.trailing_zeros() as i32 + 1
        };
        prop_assert_eq!(fs::ffs::ffs(x), exp_ffs);

        let msg = fs::strerror::strerror(err);
        prop_assert!(!msg.is_empty());
        prop_assert_eq!(*msg.last().unwrap(), 0);

        let mut buf = vec![0xAAu8; buflen];
        let rc = fs::strerror_r::strerror_r(err, &mut buf);
        let unknown = msg.starts_with(b"Unknown error");
        if unknown {
            prop_assert_eq!(rc, fs::strerror_r::EINVAL);
            if buflen > 0 {
                let prefix = format!("Unknown error {err}");
                let k = prefix.len().min(buflen - 1);
                prop_assert_eq!(&buf[..k], &prefix.as_bytes()[..k]);
                prop_assert_eq!(buf[k], 0);
            }
        } else if buflen >= msg.len() {
            prop_assert_eq!(rc, 0);
            prop_assert_eq!(&buf[..msg.len()], msg);
        } else {
            prop_assert_eq!(rc, fs::strerror_r::ERANGE);
            if buflen > 0 {
                prop_assert_eq!(&buf[..buflen - 1], &msg[..buflen - 1]);
                prop_assert_eq!(buf[buflen - 1], 0);
            }
        }
    }
}
