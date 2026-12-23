//! Tests with buffers flush against an inaccessible page (`mmap` + `mprotect(PROT_NONE)`, or their
//! Windows equivalents), where a stray access crashes.

use super::{assert_span_ops_eq, ref_impl};
use core::ffi::c_void;

#[cfg(not(windows))]
mod os {
    use core::ffi::{c_int, c_void};

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: isize,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn sysconf(name: c_int) -> isize;
    }

    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "linux")]
    const MAP_ANON: c_int = 0x20;
    #[cfg(target_os = "macos")]
    const MAP_ANON: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const SC_PAGESIZE: c_int = 30;
    #[cfg(target_os = "macos")]
    const SC_PAGESIZE: c_int = 29;

    pub fn page_size() -> usize {
        unsafe { sysconf(SC_PAGESIZE) as usize }
    }
    /// Maps `len` readable and writable bytes.
    pub fn map(len: usize) -> *mut c_void {
        let prot = PROT_READ | PROT_WRITE;
        let flags = MAP_PRIVATE | MAP_ANON;
        let base = unsafe { mmap(core::ptr::null_mut(), len, prot, flags, -1, 0) };
        assert_ne!(base, usize::MAX as *mut c_void, "mmap failed");
        base
    }
    pub unsafe fn protect(addr: *mut c_void, len: usize) -> bool {
        unsafe { mprotect(addr, len, PROT_NONE) == 0 }
    }
    pub unsafe fn unmap(addr: *mut c_void, len: usize) -> bool {
        unsafe { munmap(addr, len) == 0 }
    }
}

#[cfg(windows)]
mod os {
    use core::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut c_void, len: usize, kind: u32, prot: u32) -> *mut c_void;
        fn VirtualProtect(addr: *mut c_void, len: usize, prot: u32, old: *mut u32) -> i32;
        fn VirtualFree(addr: *mut c_void, len: usize, kind: u32) -> i32;
    }

    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_READWRITE: u32 = 0x04;

    /// Windows uses 4 KiB pages on every architecture it supports.
    pub fn page_size() -> usize {
        4096
    }
    /// Maps `len` readable and writable bytes.
    pub fn map(len: usize) -> *mut c_void {
        let base = unsafe {
            VirtualAlloc(
                core::ptr::null_mut(),
                len,
                MEM_COMMIT_RESERVE,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null(), "VirtualAlloc failed");
        base
    }
    pub unsafe fn protect(addr: *mut c_void, len: usize) -> bool {
        unsafe { VirtualProtect(addr, len, PAGE_NOACCESS, &mut 0) != 0 }
    }
    pub unsafe fn unmap(addr: *mut c_void, _len: usize) -> bool {
        unsafe { VirtualFree(addr, 0, MEM_RELEASE) != 0 }
    }
}

/// Owns a mapping `[PROT_NONE left] [RW] x rw_pages [PROT_NONE right]` and unmaps it on
/// drop (including on test failure unwind). The default 3 RW pages (`>= 12 KiB`) keep
/// flush-left and flush-right regions completely disjoint through `len = 4096`.
pub(super) struct GuardPages {
    base: *mut c_void,
    total: usize,
    rw_pages: usize,
    pub(super) page: usize,
}

impl GuardPages {
    pub(super) fn new() -> Self {
        Self::with_rw_bytes(0)
    }

    /// Like [`GuardPages::new`], with at least `min_rw` bytes (and 3 pages) between guards.
    pub(super) fn with_rw_bytes(min_rw: usize) -> Self {
        let page = os::page_size();
        assert!(page >= 4096 && page.is_power_of_two());
        let rw_pages = min_rw.div_ceil(page).max(3);
        let total = page * (rw_pages + 2);
        let base = os::map(total);
        let guard = Self {
            base,
            total,
            rw_pages,
            page,
        };
        assert!(
            unsafe { os::protect(guard.base, page) },
            "protecting the left guard failed"
        );
        assert!(
            unsafe { os::protect(guard.right_guard().cast(), page) },
            "protecting the right guard failed"
        );
        guard
    }

    pub(super) fn rw_start(&self) -> *mut u8 {
        unsafe { self.base.cast::<u8>().add(self.page) }
    }

    pub(super) fn right_guard(&self) -> *mut u8 {
        unsafe { self.base.cast::<u8>().add(self.page * (self.rw_pages + 1)) }
    }
}

impl Drop for GuardPages {
    fn drop(&mut self) {
        let unmapped = unsafe { os::unmap(self.base, self.total) };
        if !std::thread::panicking() {
            assert!(unmapped, "unmap failed");
        }
    }
}

unsafe fn check_memchr_oversized(
    s: *const u8,
    c: i32,
    mapped_len: usize,
    expect: *const u8,
    ctx: &str,
) {
    for &bound in &[
        mapped_len,
        mapped_len + 1,
        mapped_len + 32,
        mapped_len + 64,
        mapped_len + 128,
        mapped_len + 256,
        mapped_len + 4096,
        isize::MAX as usize,
        usize::MAX,
    ] {
        assert_eq!(
            unsafe { faststrings::memchr(s, c, bound) },
            expect,
            "guard memchr ({ctx}) mapped_len={mapped_len} bound={bound}"
        );
    }
}

unsafe fn check_guard_string(s: *const u8, len: usize, side: &str) {
    assert_eq!(
        unsafe { faststrings::strlen(s) },
        len,
        "{side} guard strlen len={len}"
    );
    for &c in &[
        0i32,
        i32::from(b'/'),
        0xFF,
        0x1200 | i32::from(b'/'),
        i32::from(b'Z'),
    ] {
        assert_eq!(
            unsafe { faststrings::strchr(s, c) },
            unsafe { ref_impl::strchr(s, c) },
            "{side} guard strchr len={len} c={c:#x}"
        );
        assert_eq!(
            unsafe { faststrings::strchrnul(s, c) },
            unsafe { ref_impl::strchrnul(s, c) },
            "{side} guard strchrnul len={len} c={c:#x}"
        );
        assert_eq!(
            unsafe { faststrings::strrchr(s, c) },
            unsafe { ref_impl::strrchr(s, c) },
            "{side} guard strrchr len={len} c={c:#x}"
        );
    }
    for &bound in &[0, 1, len / 2, len, len + 1, len + 64, usize::MAX] {
        assert_eq!(
            unsafe { faststrings::strnlen(s, bound) },
            len.min(bound),
            "{side} guard strnlen len={len} bound={bound}"
        );
    }
    // C11 §7.24.5.1: `memchr` must stop at the terminating NUL without touching a right PROT_NONE
    // guard page even when `bound` extends well past the allocation (including `usize::MAX`).
    unsafe {
        check_memchr_oversized(s, 0, len + 1, s.add(len), side);
    }
}

fn guard_test_lengths() -> Vec<usize> {
    let mut lens: Vec<usize> = (0..=300).collect();
    lens.extend_from_slice(&[
        320, 383, 384, 385, 511, 512, 513, 768, 1023, 1024, 1025, 2048, 4095, 4096,
    ]);
    lens
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_page_boundary_guard_no_sigsegv() {
    // Two independent 5-page mappings `[PROT_NONE] [RW] [RW] [RW] [PROT_NONE]` so `src`
    // and `dst` can simultaneously touch left and right guard pages without overlapping.
    let src_map = GuardPages::new();
    let dst_map = GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    for &len in &guard_test_lengths() {
        // Fill a flush-right string ending on the exact last mapped byte `s_end - 1`.
        let s_right = unsafe { s_end.sub(len + 1) };
        for i in 0..len {
            let ch = match i % 17 {
                3 => b'/',
                11 => 0xFF,
                _ => b'a' + (i % 26) as u8,
            };
            unsafe {
                *s_right.add(i) = ch;
            }
        }
        unsafe {
            *s_right.add(len) = 0;
            check_guard_string(s_right, len, "right");

            // strcpy & stpcpy: all 4 combinations of (src left/right) x (dst left/right) against PROT_NONE.
            let d_right_str = d_end.sub(len + 1);
            assert_eq!(faststrings::strcpy(d_left, s_right), d_left);
            assert_eq!(
                faststrings::memcmp(d_left, s_right, len + 1),
                0,
                "guard strcpy R->L len={len}"
            );
            check_guard_string(d_left, len, "left");

            assert_eq!(
                faststrings::stpcpy(d_right_str, s_right),
                d_right_str.add(len)
            );
            assert_eq!(
                faststrings::memcmp(d_right_str, s_right, len + 1),
                0,
                "guard stpcpy R->R len={len}"
            );

            assert_eq!(faststrings::stpcpy(s_left, d_left), s_left.add(len));
            faststrings::strcpy(d_right_str, s_left);
            assert_eq!(
                faststrings::memcmp(d_right_str, s_left, len + 1),
                0,
                "guard strcpy L->R len={len}"
            );

            // strcmp & strncmp on NUL-terminated strings across guard combinations.
            assert_eq!(faststrings::strcmp(s_right, d_right_str), 0);
            assert_eq!(faststrings::strcmp(s_right, d_left), 0);
            assert_eq!(faststrings::strcmp(d_left, s_right), 0);
            assert_eq!(faststrings::strncmp(s_right, d_right_str, usize::MAX), 0);
            assert_eq!(faststrings::strncmp(s_right, d_left, usize::MAX), 0);
            if len > 0 {
                let orig = *d_right_str.add(len - 1);
                *d_right_str.add(len - 1) = orig ^ 0x80;
                assert_eq!(
                    faststrings::strcmp(s_right, d_right_str).signum(),
                    ref_impl::strcmp(s_right, d_right_str).signum()
                );
                assert_eq!(
                    faststrings::strncmp(s_right, d_right_str, len).signum(),
                    ref_impl::strncmp(s_right, d_right_str, len).signum()
                );
                *d_right_str.add(len - 1) = orig;
            }

            // strstr on flush-right haystack & flush-right needle against PROT_NONE (including nlen > 32).
            assert_eq!(faststrings::strstr(s_right, d_right_str), s_right);
            for &nlen in &[0usize, 1, 2, 3, 7, 16, 32, 33, 64, 128] {
                if nlen <= len {
                    let tail_n = d_end.sub(nlen + 1);
                    faststrings::memcpy(tail_n, s_right.add(len - nlen), nlen + 1);
                    assert_eq!(
                        faststrings::strstr(s_right, tail_n),
                        ref_impl::strstr(s_right, tail_n),
                        "guard strstr tail len={len} nlen={nlen}"
                    );
                }
            }
            let miss_n = d_end.sub(4);
            faststrings::memcpy(miss_n, c"ZZZ".as_ptr().cast(), 4);
            assert!(faststrings::strstr(s_right, miss_n).is_null());

            // strspn, strcspn, strpbrk with flush-right `s_right` AND flush-right charset against PROT_NONE.
            let guard_sets: &[&[u8]] = &[
                b"\0",
                b"Z\0",
                b"/\0",
                b"ZY\0",
                b"Z/\0",
                b"ZYX\0",
                b"ZYXW\0",
                b"ZYXWVUT!\0",
                b"abcdefghijklm/\0",
                b"abcdefghijklmnopqrstuvwxyz/\0",
            ];
            for &gset in guard_sets {
                let set_r = d_end.sub(gset.len());
                faststrings::memcpy(set_r, gset.as_ptr(), gset.len());
                assert_span_ops_eq(
                    s_right,
                    set_r,
                    format_args!("guard len={len} setlen={}", gset.len() - 1),
                );
            }

            // strncpy & stpncpy on NUL-terminated flush-right src with pad > len + 1 (must NOT read past NUL!).
            let pad_n = len + 64;
            let d_pad = d_end.sub(pad_n);
            assert_eq!(faststrings::strncpy(d_pad, s_right, pad_n), d_pad);
            assert_eq!(faststrings::memcmp(d_pad, s_right, len + 1), 0);
            for z in (len + 1)..pad_n {
                assert_eq!(*d_pad.add(z), 0);
            }
            assert_eq!(faststrings::stpncpy(d_pad, s_right, pad_n), d_pad.add(len));

            // memcpy, memset, memcmp across BOTH flush-left and flush-right guard pages.
            let src_r = s_end.sub(len);
            let dst_r = d_end.sub(len);
            for &(dst_p, src_p, tag) in &[
                (d_left, src_r, "R->L"),
                (dst_r, src_r, "R->R"),
                (dst_r, s_left, "L->R"),
                (d_left, s_left, "L->L"),
            ] {
                faststrings::memcpy(dst_p, src_p, len);
                assert_eq!(
                    faststrings::memcmp(dst_p, src_p, len),
                    0,
                    "guard memcpy/memcmp {tag} len={len}"
                );
                if len > 0 {
                    // Verify memcmp with mismatches at both edges next to PROT_NONE.
                    for &pos in &[0, len - 1] {
                        let orig = *dst_p.add(pos);
                        *dst_p.add(pos) = orig ^ 0x80;
                        assert_eq!(
                            faststrings::memcmp(dst_p, src_p, len).signum(),
                            ref_impl::memcmp(dst_p, src_p, len).signum(),
                            "guard memcmp diff {tag} len={len} pos={pos}"
                        );
                        *dst_p.add(pos) = orig;
                    }
                }
            }

            // memset flush-left AND flush-right against PROT_NONE.
            for &dst_p in &[d_left, dst_r] {
                faststrings::memset(dst_p, 0x3C, len);
                if len > 0 {
                    assert_eq!(*dst_p, 0x3C);
                    assert_eq!(*dst_p.add(len / 2), 0x3C);
                    assert_eq!(*dst_p.add(len - 1), 0x3C);
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_bounded_and_memmove_guard_pages_no_sigsegv() {
    let src_map = GuardPages::new();
    let dst_map = GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    for &len in &guard_test_lengths() {
        unsafe {
            // Bounded ops on NON-NUL-terminated buffers flush-right & flush-left against PROT_NONE.
            let s_r = s_end.sub(len);
            let d_r = d_end.sub(len);
            for i in 0..len {
                let ch = if i % 19 == 5 {
                    b'/'
                } else {
                    b'a' + (i % 26) as u8
                };
                *s_r.add(i) = ch;
                *s_left.add(i) = ch;
            }
            // strnlen, strncmp, strncpy, stpncpy MUST stop at `len` without reading into `PROT_NONE` (no NUL present!).
            assert_eq!(faststrings::strnlen(s_r, len), len);
            assert_eq!(faststrings::strnlen(s_left, len), len);
            assert_eq!(faststrings::strncmp(s_r, s_left, len), 0);
            assert_eq!(faststrings::strncmp(s_left, s_r, len), 0);
            assert_eq!(faststrings::strncpy(d_r, s_r, len), d_r);
            assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
            assert_eq!(faststrings::stpncpy(d_left, s_r, len), d_left.add(len));
            assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);

            // memccpy flush-right & flush-left (miss strictly in-bounds; hit with oversized `n`
            // AND tight flush-right `dst` so any read/write past `c` faults on `PROT_NONE`!).
            assert!(faststrings::memccpy(d_r, s_r, i32::from(b'Z'), len).is_null());
            assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
            assert!(faststrings::memccpy(d_left, s_r, i32::from(b'Z'), len).is_null());
            assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);
            if len > 5 {
                let tight_d = d_end.sub(6);
                assert_eq!(
                    faststrings::memccpy(tight_d, s_r, i32::from(b'/'), usize::MAX),
                    tight_d.add(6)
                );
                assert_eq!(faststrings::memcmp(tight_d, s_r, 6), 0);
            }
            if len > 0 {
                let saved = *s_r.add(len - 1);
                *s_r.add(len - 1) = b'!';
                assert_eq!(
                    faststrings::memccpy(d_r, s_r, i32::from(b'!'), usize::MAX),
                    d_r.add(len)
                );
                assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
                *s_r.add(len - 1) = saved;
            }

            // memmem flush-right/left haystack x flush-right needle (hit & miss, strictly in-bounds!).
            for &nlen in &[0usize, 1, 2, 3, 8, 17, 33] {
                if nlen <= len {
                    let n_r = d_end.sub(nlen);
                    if nlen > 0 {
                        faststrings::memcpy(n_r, s_r.add(len - nlen), nlen);
                    }
                    assert_eq!(
                        faststrings::memmem(s_r, len, n_r, nlen),
                        ref_impl::memmem(s_r, len, n_r, nlen),
                        "guard memmem hit len={len} nlen={nlen}"
                    );
                    if nlen > 0 {
                        faststrings::memset(n_r, i32::from(b'Z'), nlen);
                        assert!(faststrings::memmem(s_r, len, n_r, nlen).is_null());
                        assert!(faststrings::memmem(s_left, len, n_r, nlen).is_null());
                    }
                }
            }

            // memchr & memrchr strictly in-bounds flush-right & flush-left (hit & miss).
            for &p in &[s_r, s_left] {
                for &c in &[i32::from(b'/'), i32::from(b'Z')] {
                    assert_eq!(faststrings::memchr(p, c, len), ref_impl::memchr(p, c, len));
                    assert_eq!(
                        faststrings::memrchr(p, c, len),
                        ref_impl::memrchr(p, c, len)
                    );
                }
            }
            // C11 sequential-stop right against PROT_NONE: oversized `n` (including `usize::MAX`)
            // must find an earlier match or last-byte match without faulting on `s_end`.
            if len > 5 {
                check_memchr_oversized(s_r, i32::from(b'/'), len, s_r.add(5), "early hit");
            }
            if len > 0 {
                let saved = *s_r.add(len - 1);
                *s_r.add(len - 1) = b'!';
                check_memchr_oversized(
                    s_r,
                    i32::from(b'!'),
                    len,
                    s_r.add(len - 1),
                    "last-byte hit",
                );
                *s_r.add(len - 1) = saved;
            }

            // memmove flush-left & flush-right (disjoint + in-place forward/backward overlap).
            faststrings::memmove(d_r, s_r, len);
            assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
            faststrings::memmove(d_left, s_r, len);
            assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);
            if len >= 2 {
                // Backward overlap ending flush-right (`dst = d_end - len`, `src = dst - 1`).
                let ov_src = d_end.sub(len + 1);
                faststrings::memcpy(ov_src, s_r, len);
                faststrings::memmove(d_r, ov_src, len);
                assert_eq!(faststrings::memcmp(d_r, s_r, len), 0);
                // Forward overlap starting flush-left (`dst = d_left`, `src = d_left + 1`).
                faststrings::memcpy(d_left.add(1), s_r, len);
                faststrings::memmove(d_left, d_left.add(1), len);
                assert_eq!(faststrings::memcmp(d_left, s_r, len), 0);
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_page_cross_handoff_no_sigsegv() {
    let src_map = GuardPages::new();
    let dst_map = GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_end = dst_map.right_guard();

    // Cold page-cross handoff (`(s & 0xfff) > 0xfc0` crossing a 4 KiB boundary into RW page 2):
    // exercises `80:` -> Tier 3 State 1 / State 2 handoffs with matches before, after, both, or none.
    let mid = unsafe { s_left.add(src_map.page) };
    for start_back in 1..=64usize {
        for &tail in &[0usize, 1, 15, 16, 31, 32, 63, 64, 127, 128, 192, 256, 320] {
            let total_len = start_back + tail;
            unsafe {
                let s = mid.sub(start_back);
                faststrings::memset(s, i32::from(b'm'), total_len);
                *s.add(total_len) = 0;

                // Case 1: no match (miss) across page-cross handoff.
                assert_eq!(faststrings::strlen(s), total_len);
                assert_eq!(faststrings::strnlen(s, total_len + 64), total_len);
                assert_eq!(faststrings::strnlen(s, start_back), start_back);
                assert_eq!(faststrings::memchr(s, 0, total_len + 1), s.add(total_len));
                assert_eq!(faststrings::memchr(s, 0, usize::MAX), s.add(total_len));
                assert!(faststrings::memchr(s, 0, total_len).is_null());
                assert!(faststrings::memchr(s, i32::from(b'!'), total_len + 1).is_null());
                assert!(faststrings::strchr(s, i32::from(b'!')).is_null());
                assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(total_len));
                assert!(faststrings::strrchr(s, i32::from(b'!')).is_null());

                // Case 2: match ONLY before the page boundary (tests `strrchr` 80: -> State 2 handoff).
                let pre = start_back / 2;
                *s.add(pre) = b'!';
                assert_eq!(
                    faststrings::memchr(s, i32::from(b'!'), usize::MAX),
                    s.add(pre)
                );
                assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(pre));
                assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(pre));
                assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(pre));

                // Case 3: matches BOTH before and after the page boundary.
                if tail > 0 {
                    let post = start_back + tail - 1;
                    *s.add(post) = b'!';
                    assert_eq!(
                        faststrings::memchr(s, i32::from(b'!'), usize::MAX),
                        s.add(pre)
                    );
                    assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(pre));
                    assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(pre));
                    assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(post));

                    // Case 4: match ONLY after the page boundary (tests `strrchr` 80: -> State 1 handoff).
                    *s.add(pre) = b'm';
                    assert_eq!(
                        faststrings::memchr(s, i32::from(b'!'), usize::MAX),
                        s.add(post)
                    );
                    assert!(faststrings::memchr(s, i32::from(b'!'), post).is_null());
                    assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(post));
                    assert_eq!(faststrings::strchrnul(s, i32::from(b'!')), s.add(post));
                    assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(post));
                }

                // strcpy + stpcpy + strncpy + stpncpy + strcmp/strncmp/strstr from cold page-cross source.
                let d_right = d_end.sub(total_len + 1);
                faststrings::memset(d_right, 0xCC, total_len + 1);
                assert_eq!(faststrings::strcpy(d_right, s), d_right);
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                faststrings::memset(d_right, 0xDD, total_len + 1);
                assert_eq!(faststrings::stpcpy(d_right, s), d_right.add(total_len));
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                assert_eq!(faststrings::strcmp(d_right, s), 0);
                assert_eq!(faststrings::strncmp(d_right, s, total_len + 64), 0);
                assert_eq!(faststrings::strstr(s, d_right), s);
                assert!(faststrings::strstr(s, c"ZZZ".as_ptr().cast()).is_null());

                for &n in &[start_back, total_len, total_len + 1, total_len + 64] {
                    let dn = d_end.sub(n);
                    assert_eq!(faststrings::strncpy(dn, s, n), dn);
                    let copy_n = n.min(total_len + 1);
                    assert_eq!(faststrings::memcmp(dn, s, copy_n), 0);
                    for z in copy_n..n {
                        assert_eq!(*dn.add(z), 0);
                    }
                    assert_eq!(faststrings::stpncpy(dn, s, n), dn.add(n.min(total_len)));
                }

                // memccpy + strspn/strcspn/strpbrk across cold page-cross handoff (`(s & 0xfff) > 0xfc0`).
                assert_eq!(
                    faststrings::memccpy(d_right, s, 0, total_len + 64),
                    d_right.add(total_len + 1)
                );
                assert_eq!(faststrings::memcmp(d_right, s, total_len + 1), 0);
                for &gset in &[
                    b"\0".as_slice(),
                    b"m\0",
                    b"!\0",
                    b"m!\0",
                    b"?!\0",
                    b"m!x\0",
                    b"m!xy\0",
                    b"m!xyz123\0",
                    b"?!xyz123\0",
                ] {
                    assert_span_ops_eq(
                        s,
                        gset.as_ptr(),
                        format_args!("page-cross start_back={start_back} tail={tail}"),
                    );
                }
            }
        }
    }

    // Long strings (~4 KiB / ~16 KiB) crossing a full OS page boundary and ending right at `s_end - 1`.
    for start_back in 1..=96usize {
        let len = src_map.page + start_back - 1;
        unsafe {
            let s = s_end.sub(len + 1);
            faststrings::memset(s, i32::from(b'm'), len);
            *s.add(len) = 0;
            *s.add(5) = b'!';
            *s.add(len - 3) = b'!';
            assert_eq!(faststrings::strlen(s), len);
            assert_eq!(faststrings::strchr(s, i32::from(b'!')), s.add(5));
            assert_eq!(faststrings::strrchr(s, i32::from(b'!')), s.add(len - 3));
            assert!(faststrings::strchr(s, i32::from(b'?')).is_null());
            assert!(faststrings::strrchr(s, i32::from(b'?')).is_null());
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_extra_guard_page_edge_cases_no_sigsegv() {
    let src_map = GuardPages::new();
    let dst_map = GuardPages::new();
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    // 1. Adversarial periodic `strstr` & `memmem` running the amortized debt into the Two-Way fallback
    //    flush-right AND flush-left against `PROT_NONE` (both haystack and needle flush-right).
    let periodic_needles: &[Vec<u8>] = &[
        [vec![b'a'; 19], vec![b'b'], vec![b'a'; 19]].concat(),
        [vec![b'a'; 31], vec![b'b'], vec![b'a'; 31]].concat(),
        [vec![b'a'; 40], vec![b'b']].concat(),
        [vec![b'a'; 64], vec![b'b']].concat(),
    ];
    for &hlen in &[256usize, 512, 1024] {
        for ndl in periodic_needles {
            let nlen = ndl.len();
            unsafe {
                let h_r = s_end.sub(hlen + 1);
                let h_bin_r = s_end.sub(hlen);
                let n_r = d_end.sub(nlen + 1);
                let n_bin_r = d_end.sub(nlen);

                // Miss (all `'a'`), flush-right & flush-left haystack against flush-right needle.
                faststrings::memset(h_r, i32::from(b'a'), hlen);
                *h_r.add(hlen) = 0;
                faststrings::memcpy(n_r, ndl.as_ptr(), nlen);
                *n_r.add(nlen) = 0;
                assert!(faststrings::strstr(h_r, n_r).is_null());
                faststrings::memcpy(s_left, h_r, hlen + 1);
                assert!(faststrings::strstr(s_left, n_r).is_null());

                // Plant hit at the very end flush-right against `PROT_NONE`.
                let plant = hlen - nlen;
                faststrings::memcpy(h_r.add(plant), ndl.as_ptr(), nlen);
                assert_eq!(faststrings::strstr(h_r, n_r), h_r.add(plant));
                faststrings::memcpy(s_left, h_r, hlen + 1);
                assert_eq!(faststrings::strstr(s_left, n_r), s_left.add(plant));

                // Same for `memmem` strictly in-bounds (no trailing NUL before `PROT_NONE`).
                faststrings::memset(h_bin_r, i32::from(b'a'), hlen);
                faststrings::memcpy(n_bin_r, ndl.as_ptr(), nlen);
                assert!(faststrings::memmem(h_bin_r, hlen, n_bin_r, nlen).is_null());
                faststrings::memcpy(s_left, h_bin_r, hlen);
                assert!(faststrings::memmem(s_left, hlen, n_bin_r, nlen).is_null());

                faststrings::memcpy(h_bin_r.add(plant), ndl.as_ptr(), nlen);
                assert_eq!(
                    faststrings::memmem(h_bin_r, hlen, n_bin_r, nlen),
                    h_bin_r.add(plant)
                );
                faststrings::memcpy(s_left, h_bin_r, hlen);
                assert_eq!(
                    faststrings::memmem(s_left, hlen, n_bin_r, nlen),
                    s_left.add(plant)
                );
            }
        }
    }

    // 2. Asymmetric `strcmp` / `strncmp` against `PROT_NONE`: short flush-right string vs long string.
    let long_len = 512usize;
    unsafe {
        faststrings::memset(d_left, i32::from(b'k'), long_len);
        *d_left.add(long_len) = 0;
        for short_len in (0..=96).chain([127, 128, 129, 192, 256]) {
            let short_r = s_end.sub(short_len + 1);
            faststrings::memset(short_r, i32::from(b'k'), short_len);
            *short_r.add(short_len) = 0;

            assert!(faststrings::strcmp(short_r, d_left) < 0);
            assert!(faststrings::strcmp(d_left, short_r) > 0);
            for &bound in &[short_len, short_len + 1, short_len + 64, usize::MAX] {
                let want = if bound <= short_len { 0 } else { -1 };
                assert_eq!(
                    faststrings::strncmp(short_r, d_left, bound).signum(),
                    want,
                    "asym strncmp S-vs-L short_len={short_len} bound={bound}"
                );
                assert_eq!(
                    faststrings::strncmp(d_left, short_r, bound).signum(),
                    -want,
                    "asym strncmp L-vs-S short_len={short_len} bound={bound}"
                );
            }
        }
    }

    // 3. `memrchr` backward page-cross (`s < mid < s + n` with `((s + n - 1) & 0xfff) < 31`).
    let mid = unsafe { s_left.add(src_map.page) };
    for end_past in 1..=32usize {
        for &pre in &[1usize, 2, 7, 15, 16, 17, 31, 32, 33, 64, 128, 260] {
            let n = pre + end_past;
            unsafe {
                let s = mid.sub(pre);
                faststrings::memset(s, i32::from(b'r'), n);
                assert!(faststrings::memrchr(s, i32::from(b'!'), n).is_null());

                // Match ONLY before page boundary.
                let pre_pos = pre / 2;
                *s.add(pre_pos) = b'!';
                assert_eq!(
                    faststrings::memrchr(s, i32::from(b'!'), n),
                    s.add(pre_pos),
                    "memrchr page-cross pre-only pre={pre} end_past={end_past}"
                );

                // Match on BOTH sides -> must pick the one after `mid`.
                let post_pos = pre + end_past - 1;
                *s.add(post_pos) = b'!';
                assert_eq!(
                    faststrings::memrchr(s, i32::from(b'!'), n),
                    s.add(post_pos),
                    "memrchr page-cross both pre={pre} end_past={end_past}"
                );

                // Match ONLY after page boundary.
                *s.add(pre_pos) = b'r';
                assert_eq!(
                    faststrings::memrchr(s, i32::from(b'!'), n),
                    s.add(post_pos),
                    "memrchr page-cross post-only pre={pre} end_past={end_past}"
                );
            }
        }
    }

    // 4. `strspn` / `strcspn` / `strpbrk`: flush-right exact 16B charset (tests `rsi + 16` NUL
    //    check at page edge) AND `> 1024B` strings triggering `vpcmpistri -> vpshufb` upgrade
    //    flush-right and flush-left against `PROT_NONE`.
    let set16 = b"abcdefghijklmnop\0";
    let set17 = b"abcdefghijklmnopq\0";
    let set8 = b"abcdefgh\0";
    for &gset in &[set8.as_slice(), set16.as_slice(), set17.as_slice()] {
        unsafe {
            let set_r = d_end.sub(gset.len());
            faststrings::memcpy(set_r, gset.as_ptr(), gset.len());
            // Also align `set_r` to `page_end - 16` (16B charset ending its NUL on the next page)
            // via `mid.sub(16)` so `esi & 0xfff == 0xff0` is explicitly exercised!
            let set_edge = d_left.add(dst_map.page).sub(16);
            faststrings::memcpy(set_edge, gset.as_ptr(), gset.len());

            for &slen in &[0usize, 15, 16, 17, 512, 1024, 1088, 1200, 2048] {
                let s_r = s_end.sub(slen + 1);
                // All-in-set (`strspn` scans all `slen` bytes and upgrades `vpcmpistri -> vpshufb`).
                faststrings::memset(s_r, i32::from(b'a'), slen);
                *s_r.add(slen) = 0;
                faststrings::memcpy(s_left, s_r, slen + 1);
                for &(sp, tp) in &[(s_r, set_r), (s_left, set_r), (s_r, set_edge)] {
                    assert_span_ops_eq(
                        sp,
                        tp,
                        format_args!("extra guard all-in slen={slen} setlen={}", gset.len() - 1),
                    );
                }

                // All-out-of-set (`strcspn` / `strpbrk` scan all `slen` bytes and upgrade).
                faststrings::memset(s_r, i32::from(b'Z'), slen);
                *s_r.add(slen) = 0;
                faststrings::memcpy(s_left, s_r, slen + 1);
                for &(sp, tp) in &[(s_r, set_r), (s_left, set_r), (s_r, set_edge)] {
                    assert_span_ops_eq(
                        sp,
                        tp,
                        format_args!("extra guard all-out slen={slen} setlen={}", gset.len() - 1),
                    );
                }
            }
        }
    }

    // 5. `strstr` flush-right candidate-match-before-NUL against `PROT_NONE`:
    //    `hay = "...aba\0"` right at page end with needles whose `needle[0]` and `needle[off]`
    //    both match `"aba"`, exercising the scalar candidate verify without crossing `PROT_NONE`.
    for &prefix in &[0usize, 1, 15, 60, 61, 64, 192, 256] {
        unsafe {
            let total = prefix + 3; // prefix + "aba" + NUL
            let h_r = s_end.sub(total + 1);
            faststrings::memset(h_r, i32::from(b'x'), prefix);
            faststrings::memcpy(h_r.add(prefix), c"aba".to_bytes_with_nul().as_ptr(), 4);
            for &needle in &[
                b"abada\0".as_slice(),
                b"abac\0".as_slice(),
                b"abacdefghijklmnop\0".as_slice(),
                b"aba\0".as_slice(),
            ] {
                let n_r = d_end.sub(needle.len());
                faststrings::memcpy(n_r, needle.as_ptr(), needle.len());
                let got = faststrings::strstr(h_r, n_r);
                let want = if needle == b"aba\0" {
                    h_r.add(prefix)
                } else {
                    core::ptr::null()
                };
                assert_eq!(
                    got,
                    want,
                    "strstr flush-right candidate prefix={prefix} nlen={}",
                    needle.len() - 1
                );
            }
        }
    }

    // 6. `memmem` `span <= 64 && nlen > 64` flush-right & flush-left against `PROT_NONE`:
    //    covers both exact hit and full 64-candidate false-positive exhaustion.
    for &nlen in &[65usize, 96, 128, 129] {
        for &span in &[1usize, 2, 16, 63, 64] {
            let hlen = nlen + span - 1;
            unsafe {
                let h_r = s_end.sub(hlen);
                let n_r = d_end.sub(nlen);
                // All `'a'` haystack vs needle `"aaZaaa..."` (`ndl[0] == ndl[1] == ndl[nlen/2] == ndl[nlen-1] == 'a'`,
                // mismatching byte at offset 2 forces ALL `span` (up to 64) candidates through the long-needle verify loop).
                faststrings::memset(h_r, i32::from(b'a'), hlen);
                faststrings::memset(n_r, i32::from(b'a'), nlen);
                *n_r.add(2) = b'Z';
                assert!(
                    faststrings::memmem(h_r, hlen, n_r, nlen).is_null(),
                    "memmem flush-right fp-exhaustion nlen={nlen} span={span}"
                );
                faststrings::memcpy(s_left, h_r, hlen);
                assert!(
                    faststrings::memmem(s_left, hlen, n_r, nlen).is_null(),
                    "memmem flush-left fp-exhaustion nlen={nlen} span={span}"
                );

                // Exact hit at last valid start offset `span - 1` (flush against `PROT_NONE`).
                *h_r.add(span - 1 + 2) = b'Z';
                assert_eq!(
                    faststrings::memmem(h_r, hlen, n_r, nlen),
                    h_r.add(span - 1),
                    "memmem flush-right hit-last nlen={nlen} span={span}"
                );
                // Exact hit at offset 0.
                *h_r.add(span - 1 + 2) = b'a';
                *h_r.add(2) = b'Z';
                assert_eq!(
                    faststrings::memmem(h_r, hlen, n_r, nlen),
                    h_r,
                    "memmem flush-right hit-first nlen={nlen} span={span}"
                );
            }
        }
    }
}

#[test]
fn test_strcpy_cold_page_cross_start_then_vector_tiers() {
    // Strings starting within 64 bytes of a page end that continue onto the next page take the
    // cold byte loop, then re-enter the vector tiers at the page boundary. NULs at every position
    // through ~320 bytes past the boundary cover each tier transition and tail copy (the x86_64
    // AVX-512 tails copy up to 64 bytes ending at the NUL, so they must never start before `src`).
    // `dst` ends flush against `PROT_NONE` with a canary before it.
    type CopyFn = unsafe extern "C" fn(*mut u8, *const u8) -> *mut u8;
    let src_map = GuardPages::new();
    let dst_map = GuardPages::new();
    let page = src_map.page;
    for back in 1..=64usize {
        let s = unsafe { src_map.rw_start().add(page - back) };
        for i in 0..back + 320 {
            unsafe { *s.add(i) = b'a' + (i % 26) as u8 };
        }
        for len in 0..=back + 320 {
            let saved = unsafe { *s.add(len) };
            unsafe { *s.add(len) = 0 };
            for (name, f, ret_off) in [
                ("strcpy", faststrings::strcpy as CopyFn, 0),
                ("stpcpy", faststrings::stpcpy as CopyFn, len),
            ] {
                unsafe {
                    let d = dst_map.right_guard().sub(len + 1);
                    *d.sub(1) = 0xA5;
                    faststrings::memset(d, 0x5A, len + 1);
                    assert_eq!(f(d, s), d.add(ret_off), "{name} ret back={back} len={len}");
                    assert_eq!(
                        core::slice::from_raw_parts(d, len + 1),
                        core::slice::from_raw_parts(s, len + 1),
                        "{name} bytes back={back} len={len}"
                    );
                    assert_eq!(*d.sub(1), 0xA5, "{name} underflow back={back} len={len}");
                }
            }
            unsafe { *s.add(len) = saved };
        }
    }
}

#[test]
fn test_strstr_dense_run_across_page_edge() {
    // A haystack made of `needle[0]` crossing a page boundary, with the only match planted at
    // every position around the boundary (including matches whose second probe byte is on the
    // next page), plus all-miss haystacks that end flush against `PROT_NONE`. Guards the
    // page-edge second-probe filter (it must neither drop such matches nor touch the next page).
    let map = GuardPages::new();
    let page = map.page;
    let needles: [&[u8]; 5] = [
        b"ab\0",
        b"aab\0",
        b"aaaaaaab\0",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab\0",
        b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab\0",
    ];
    let hay_len = 400usize;
    for &back in &[1usize, 17, 63, 64, 65, 127, 128, 200, 300] {
        let h = unsafe { map.rw_start().add(page - back) };
        for needle in needles {
            let nlen = needle.len() - 1;
            for b_pos in 0..hay_len {
                unsafe {
                    faststrings::memset(h, i32::from(b'a'), hay_len);
                    *h.add(hay_len) = 0;
                    *h.add(b_pos) = b'b';
                    let got = faststrings::strstr(h, needle.as_ptr());
                    let want = ref_impl::strstr(h, needle.as_ptr());
                    assert_eq!(got, want, "strstr back={back} nlen={nlen} b_pos={b_pos}");
                    if b_pos + 1 >= nlen {
                        assert_eq!(
                            got,
                            h.add(b_pos + 1 - nlen),
                            "strstr hit back={back} nlen={nlen}"
                        );
                    }
                }
            }
        }
    }
    // All-miss dense haystacks whose NUL is the last byte before `PROT_NONE`.
    for len in 0..=300usize {
        unsafe {
            let h = map.right_guard().sub(len + 1);
            faststrings::memset(h, i32::from(b'a'), len);
            *h.add(len) = 0;
            for needle in needles {
                assert!(
                    faststrings::strstr(h, needle.as_ptr()).is_null(),
                    "strstr miss len={len}"
                );
            }
        }
    }
}

type CopyN = unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8;

/// Checks `memset(d, fill, len)` for a zero, a masked-zero (`0x100`) and a non-zero `fill`, then
/// the `strncpy`/`stpncpy(d, src, len)` copy + zero-pad (`src` is NUL-terminated and shorter than
/// `len`). `[d, d + len)` is poisoned with `0x77` before every call so each one has to write all
/// of it; `check_bounds(name)` runs after every call (e.g. to verify bytes outside the range).
unsafe fn assert_fill_and_zero_pad(
    d: *mut u8,
    len: usize,
    src: &[u8],
    ctx: core::fmt::Arguments<'_>,
    check_bounds: &dyn Fn(&str),
) {
    let slen = src.len() - 1;
    let poison = || unsafe { core::ptr::write_bytes(d, 0x77, len) };
    let written = || unsafe { core::slice::from_raw_parts(d, len) };
    for fill in [0i32, 0x100, 0x5A] {
        poison();
        assert_eq!(unsafe { faststrings::memset(d, fill, len) }, d);
        let expected = (fill & 0xff) as u8;
        assert!(
            written().iter().all(|&b| b == expected),
            "memset fill={fill:#x} {ctx}"
        );
        check_bounds("memset");
    }
    for (name, f, ret_off) in [
        ("strncpy", faststrings::strncpy as CopyN, 0usize),
        ("stpncpy", faststrings::stpncpy as CopyN, slen),
    ] {
        poison();
        assert_eq!(
            unsafe { f(d, src.as_ptr(), len) },
            d.wrapping_add(ret_off),
            "{name} ret {ctx}"
        );
        assert_eq!(&written()[..slen], &src[..slen], "{name} copy {ctx}");
        assert!(
            written()[slen..].iter().all(|&b| b == 0),
            "{name} zero-pad {ctx}"
        );
        check_bounds(name);
    }
}

/// Zero-fills straddling the `AArch64` `dc zva` floor (Apple targets: `>= 16 KiB`, 64B blocks;
/// elsewhere every zero-fill `> 256B` takes `dc zva`, so this still covers its phases) flush against
/// `PROT_NONE` on both edges, at every 64B phase of the head and tail: `memset` with `0`,
/// `0x100` (zero low byte) and non-zero fills, and `strncpy`/`stpncpy` zero-pad tails whose
/// pad length lands on either side of the floor.
#[test]
fn test_zero_fill_dc_zva_threshold_guard_pages() {
    const FLOOR: usize = 16 * 1024;

    let map = GuardPages::with_rw_bytes(2 * FLOOR + 4096);
    let left = map.rw_start();
    let end = map.right_guard();
    let rw_len = end as usize - left as usize;
    // Every byte of the RW region outside `[d, d + len)` must still hold `0xCC`.
    let cc = vec![0xCCu8; rw_len];
    unsafe { core::ptr::write_bytes(left, 0xCC, rw_len) };
    for base_len in [FLOOR - 64, FLOOR, FLOOR + 256, 2 * FLOOR] {
        for phase in [0usize, 1, 15, 16, 31, 32, 47, 63, 64, 65] {
            let len = base_len + phase;
            for d in unsafe { [left, left.add(phase), end.sub(len)] } {
                let off = d as usize - left as usize;
                let check_bounds = |name: &str| {
                    let rw = unsafe { core::slice::from_raw_parts(left, rw_len) };
                    assert!(
                        rw[..off] == cc[..off] && rw[off + len..] == cc[off + len..],
                        "{name} len={len} phase={phase} wrote out of bounds"
                    );
                };
                unsafe {
                    assert_fill_and_zero_pad(
                        d,
                        len,
                        b"faststrings\0",
                        format_args!("len={len} phase={phase}"),
                        &check_bounds,
                    );
                    core::ptr::write_bytes(d, 0xCC, len);
                }
            }
        }
    }
}

#[test]
fn test_large_dc_zva_copy_and_memmem_guard_pages_no_sigsegv() {
    // Verifies strict `[ptr, ptr + n)` bounds against `PROT_NONE` on BOTH left and right edges
    // for large `memset` (`0` / `0x100` / non-zero -> AArch64 `dc zva`), `memcpy`, `memmove`,
    // `strncpy`/`stpncpy` zero-pad, and long-needle short-span `memmem` Two-Way fallback.
    let src_map = GuardPages::new();
    let dst_map = GuardPages::new();
    let page = src_map.page;
    let s_left = src_map.rw_start();
    let s_end = src_map.right_guard();
    let d_left = dst_map.rw_start();
    let d_end = dst_map.right_guard();

    let lens = [
        257usize,
        319,
        320,
        321,
        384,
        511,
        512,
        513,
        640,
        1023,
        1024,
        1025,
        page - 1,
        page,
        page + 1,
        page + 63,
        2 * page - 1,
        2 * page,
        2 * page + 63,
    ];

    // Populate all 3 RW pages of `src_map` once before read-only copy/pad sweeps.
    unsafe {
        for i in 0..3 * page {
            *s_left.add(i) = b'a' + (i % 23) as u8;
        }
    }

    for &len in &lens {
        unsafe {
            // `memset` (including `0` and `0x100` for `dc zva`) and `strncpy`/`stpncpy` zero-pad,
            // flush-left and flush-right against `PROT_NONE`.
            for d in [d_left, d_end.sub(len)] {
                assert_fill_and_zero_pad(d, len, b"hi\0", format_args!("guard len={len}"), &|_| {});
            }

            // `memcpy` & disjoint `memmove` flush-left/right and unaligned-against-guard.
            for &(s, d) in &[
                (s_left, d_end.sub(len)),
                (s_end.sub(len), d_left),
                (s_end.sub(len), d_end.sub(len)),
            ] {
                for (name, f, poison) in [
                    ("memcpy", faststrings::memcpy as CopyN, 0x33),
                    ("memmove", faststrings::memmove as CopyN, 0x44),
                ] {
                    faststrings::memset(d, poison, len);
                    assert_eq!(f(d, s, len), d);
                    assert_eq!(
                        core::slice::from_raw_parts(d, len),
                        core::slice::from_raw_parts(s, len),
                        "guard {name} len={len}"
                    );
                }
            }
        }
    }

    // `memmem` short-span (`1..=64`) with long adversarial needle (`nlen = 1024`) flush-right
    // against `PROT_NONE`: trips amortized Two-Way fallback and must NOT read past `s_end`.
    let long_m = 1024usize;
    unsafe {
        let n_r = d_end.sub(long_m);
        faststrings::memset(n_r, i32::from(b'a'), long_m);
        *n_r.add(long_m - 2) = b'Z';
        for &span in &[1usize, 3, 7, 8, 15, 16, 17, 31, 32, 63, 64] {
            let hlen = long_m + span - 1;
            let h_r = s_end.sub(hlen);
            faststrings::memset(h_r, i32::from(b'a'), hlen);
            assert!(
                faststrings::memmem(h_r, hlen, n_r, long_m).is_null(),
                "guard long-ndl short-span memmem miss span={span}"
            );
            *h_r.add(span - 1 + long_m - 2) = b'Z';
            assert_eq!(
                faststrings::memmem(h_r, hlen, n_r, long_m),
                h_r.add(span - 1),
                "guard long-ndl short-span memmem hit span={span}"
            );
        }

        // `memmem` cold one-shot prefilter (`1 <= span <= 64`) with `hay` flush against LEFT
        // `PROT_NONE` and `p2 + span` flush against RIGHT `PROT_NONE` (or 4 KiB page end):
        // verifies neither operand ever reaches backward onto `P - 1` or forward onto `P + 1`.
        for hlen in [4096usize, 3 * page] {
            for &span in &[1usize, 10, 32, 63, 64] {
                let nlen = hlen - span + 1;
                let n_buf = d_end.sub(nlen);
                faststrings::memset(s_left, i32::from(b'a'), hlen);
                faststrings::memset(n_buf, i32::from(b'a'), nlen);
                *n_buf.add(nlen - 1) = b'Z';
                assert!(
                    faststrings::memmem(s_left, hlen, n_buf, nlen).is_null(),
                    "guard dual-edge memmem miss hlen={hlen} span={span}"
                );
                *s_left.add(span - 1 + nlen - 1) = b'Z';
                assert_eq!(
                    faststrings::memmem(s_left, hlen, n_buf, nlen),
                    s_left.add(span - 1),
                    "guard dual-edge memmem hit hlen={hlen} span={span}"
                );
            }
        }
    }
}

/// Strings and buffers that start at every distance up to 400 bytes from the right guard, so that
/// every check made before a loop has to stop short of it, and reverse scans down to the left guard.
#[test]
fn test_scan_starts_near_guard_pages() {
    let map = GuardPages::new();
    let hay_map = GuardPages::new();
    let (start, end) = (map.rw_start(), map.right_guard());
    unsafe {
        core::ptr::write_bytes(start, b'a', 3 * map.page);
        for len in 1..=400usize {
            let s = end.sub(len);
            assert!(
                faststrings::memchr(s, i32::from(b'z'), len).is_null(),
                "memchr miss len={len}"
            );
            *end.sub(1) = 0;
            check_guard_string(s, len - 1, "right");
            *end.sub(1) = b'a';
        }
        for n in 1..=400usize {
            assert!(
                faststrings::memrchr(start, i32::from(b'z'), n).is_null(),
                "memrchr miss n={n}"
            );
            for i in 0..n {
                *start.add(i) = b'z';
                assert_eq!(
                    faststrings::memrchr(start, i32::from(b'z'), n),
                    start.add(i).cast_const(),
                    "memrchr n={n} i={i}"
                );
                *start.add(i) = b'a';
            }
        }
        // Needles that end at the guard, in a haystack that has all of the needle but its last byte.
        let hay = hay_map.rw_start();
        core::ptr::write_bytes(hay, b'a', 600);
        *end.sub(1) = 0;
        for nlen in 1..=130usize {
            let needle = end.sub(nlen + 1);
            *end.sub(2) = b'b';
            assert!(
                faststrings::strstr(hay, needle).is_null(),
                "strstr miss nlen={nlen}"
            );
            *end.sub(2) = b'a';
        }
    }
}

/// Compares two strings of which one ends at the right guard, `after` bytes past the point where the
/// other crosses into its next page. Whichever pointer is closer to the end of its page has to limit
/// the next block.
#[test]
fn test_compare_with_page_ends_out_of_step() {
    let x_map = GuardPages::new();
    let y_map = GuardPages::new();
    let page = x_map.page;
    unsafe {
        core::ptr::write_bytes(x_map.rw_start(), b'a', 3 * page);
        core::ptr::write_bytes(y_map.rw_start(), b'a', 3 * page);
        for before in [33usize, 257, 300, 321, 511, 700] {
            for after in 1..=600usize {
                let len = before + after;
                let x = x_map.right_guard().sub(len);
                let y = y_map.rw_start().add(page - before);
                let ctx = format!("before={before} after={after}");
                // Without a NUL: only `n` keeps the comparison away from the guard.
                assert_eq!(faststrings::strncmp(x, y, len), 0, "strncmp {ctx}");
                assert_eq!(faststrings::strncmp(y, x, len), 0, "strncmp swapped {ctx}");
                assert_eq!(faststrings::memcmp(x, y, len), 0, "memcmp {ctx}");
                *x.add(len - 1) = 0;
                *y.add(len - 1) = 0;
                assert_eq!(faststrings::strcmp(x, y), 0, "strcmp {ctx}");
                assert_eq!(faststrings::strcmp(y, x), 0, "strcmp swapped {ctx}");
                assert_eq!(faststrings::strncmp(x, y, usize::MAX), 0, "max {ctx}");
                *y.add(len - 1) = b'b';
                assert!(faststrings::strcmp(x, y) < 0, "strcmp less {ctx}");
                assert!(faststrings::strcmp(y, x) > 0, "strcmp greater {ctx}");
                assert!(faststrings::strncmp(x, y, len) < 0, "strncmp less {ctx}");
                assert_eq!(faststrings::strncmp(x, y, len - 1), 0, "short {ctx}");
                *x.add(len - 1) = b'a';
                *y.add(len - 1) = b'a';
            }
        }
    }
}
