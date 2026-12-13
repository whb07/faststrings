//! Hardware guard-page boundary tests (Linux).
//!
//! Maps a read/write region flanked immediately by `PROT_NONE` guard pages on
//! BOTH sides. Placing inputs flush against the right guard page (ending on
//! the last valid byte before `PROT_NONE`) and flush against the left guard
//! page (starting on the first valid byte after `PROT_NONE`) turns even a
//! 1-byte SIMD over-read or over-write into an immediate SIGSEGV.

#![cfg(all(any(target_os = "linux", target_os = "macos"), not(miri)))]

use core::ffi::{c_int, c_long, c_void};
use faststrings as fs;
use faststrings::types::wchar_t;

const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 0x02;
#[cfg(target_os = "linux")]
const MAP_ANONYMOUS: c_int = 0x20;
#[cfg(target_os = "macos")]
const MAP_ANONYMOUS: c_int = 0x1000;
#[cfg(target_os = "linux")]
const SC_PAGESIZE: c_int = 30;
#[cfg(target_os = "macos")]
const SC_PAGESIZE: c_int = 29;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: isize,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}

#[derive(Clone, Copy)]
enum Edge {
    Left,
    Right,
}

const EDGES: [Edge; 2] = [Edge::Left, Edge::Right];

struct GuardRegion {
    base: *mut u8,
    total_len: usize,
    page: usize,
    data_len: usize,
}

impl GuardRegion {
    fn new(min_bytes: usize) -> Self {
        let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
        assert!(page >= 4096 && page.is_power_of_two());
        let data_pages = min_bytes.div_ceil(page).max(1);
        let data_len = data_pages * page;
        let total_len = data_len + 2 * page;

        // SAFETY: anonymous private mapping, verified against MAP_FAILED.
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                total_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(raw, !0usize as *mut c_void, "mmap failed");

        // SAFETY: first and last pages are page-aligned subregions of `raw`.
        unsafe {
            assert_eq!(mprotect(raw, page, PROT_NONE), 0, "left mprotect failed");
            assert_eq!(
                mprotect(
                    raw.cast::<u8>().add(page + data_len).cast(),
                    page,
                    PROT_NONE
                ),
                0,
                "right mprotect failed"
            );
        }

        Self {
            base: raw.cast(),
            total_len,
            page,
            data_len,
        }
    }

    fn ptr_at(&self, byte_len: usize, edge: Edge) -> *mut u8 {
        assert!(byte_len <= self.data_len);
        let off = match edge {
            Edge::Left => 0,
            Edge::Right => self.data_len - byte_len,
        };
        // SAFETY: `[page + off, page + off + byte_len)` lies inside the RW region.
        unsafe { self.base.add(self.page + off) }
    }

    /// Slice of `len` bytes flush against the left or right guard page.
    fn bytes(&mut self, len: usize, edge: Edge) -> &mut [u8] {
        let p = self.ptr_at(len, edge);
        // SAFETY: `p` points to `len` uniquely-borrowed RW bytes.
        unsafe { core::slice::from_raw_parts_mut(p, len) }
    }

    /// Slice of `len` `wchar_t`s flush against the left or right guard page.
    fn wide(&mut self, len: usize, edge: Edge) -> &mut [wchar_t] {
        let bytes = len * size_of::<wchar_t>();
        let p = self.ptr_at(bytes, edge);
        // SAFETY: `data_len` is a page multiple and `bytes` is a `wchar_t` multiple,
        // so `p` is aligned for `wchar_t` and uniquely borrowed.
        unsafe { core::slice::from_raw_parts_mut(p.cast(), len) }
    }
}

impl Drop for GuardRegion {
    fn drop(&mut self) {
        // SAFETY: `base` and `total_len` came from `mmap`.
        unsafe {
            let rc = munmap(self.base.cast(), self.total_len);
            debug_assert_eq!(rc, 0);
        }
    }
}

fn cliff_lengths(dense_max: usize, centers: &[usize], radius: isize, cap: usize) -> Vec<usize> {
    let mut lens: Vec<usize> = (0..=dense_max.min(cap)).collect();
    for &center in centers {
        for delta in -radius..=radius {
            if let Some(n) = center.checked_add_signed(delta)
                && n <= cap
            {
                lens.push(n);
            }
        }
    }
    lens.sort_unstable();
    lens.dedup();
    lens
}

fn byte_cliff_lengths() -> Vec<usize> {
    cliff_lengths(
        135,
        &[160, 192, 256, 288, 384, 512, 768, 1024, 1536, 2048, 4096],
        4,
        4096,
    )
}

fn fill_pattern(buf: &mut [u8], seed: u8) {
    for (i, b) in buf.iter_mut().enumerate() {
        // Non-zero bytes covering ASCII letters, digits, punctuation, high bytes.
        *b = ((i.wrapping_mul(37) ^ seed as usize) % 255) as u8 + 1;
    }
}

fn fill_wpattern(buf: &mut [wchar_t], seed: i32) {
    for (i, w) in buf.iter_mut().enumerate() {
        let v = ((i as i32).wrapping_mul(31) ^ seed).wrapping_rem(1000);
        *w = if v == 0 { 1 } else { v as wchar_t };
    }
}

#[test]
fn raw_mem_kernels_never_cross_guard_pages() {
    let mut a = GuardRegion::new(4096);
    let mut b = GuardRegion::new(4096);
    let mut orig = Vec::with_capacity(4096);

    for n in byte_cliff_lengths() {
        for src_edge in EDGES {
            for dst_edge in EDGES {
                let s = a.bytes(n, src_edge);
                fill_pattern(s, 0x11);
                let d = b.bytes(n, dst_edge);
                d.fill(0xCC);

                unsafe { fs::raw::memcpy(d.as_mut_ptr(), s.as_ptr(), n) };
                assert_eq!(d, s, "memcpy mismatch n={n}");

                unsafe { fs::raw::memset(d.as_mut_ptr(), 0x5A, n) };
                assert!(d.iter().all(|&x| x == 0x5A), "memset mismatch n={n}");

                unsafe { fs::raw::memmove(d.as_mut_ptr(), s.as_ptr(), n) };
                assert_eq!(d, s, "memmove disjoint mismatch n={n}");
            }
        }

        // Overlapping raw::memmove flush against both left and right guard pages.
        for shift in [0usize, 1, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 128, 255] {
            if n + shift > 4096 {
                continue;
            }
            for edge in EDGES {
                let buf = a.bytes(n + shift, edge);
                fill_pattern(buf, 0x33);
                orig.clear();
                orig.extend_from_slice(buf);

                // Forward overlap: dst < src (dst = 0, src = shift)
                unsafe {
                    fs::raw::memmove(buf.as_mut_ptr(), buf.as_ptr().add(shift), n);
                }
                assert_eq!(
                    &buf[..n],
                    &orig[shift..shift + n],
                    "fwd n={n} shift={shift}"
                );

                // Backward overlap: dst > src (src = 0, dst = shift)
                buf.copy_from_slice(&orig);
                unsafe {
                    fs::raw::memmove(buf.as_mut_ptr().add(shift), buf.as_ptr(), n);
                }
                assert_eq!(
                    &buf[shift..shift + n],
                    &orig[..n],
                    "bwd n={n} shift={shift}"
                );
            }
        }
    }
}

#[test]
fn large_nt_kernels_never_cross_guard_pages() {
    // Exercise prefetch (> 512 KiB) and non-temporal store thresholds
    // (`memset` >= 2 MiB, `memcpy` >= 24 MiB) flush against guard pages at
    // unaligned sizes.
    let cap = 3 * 1024 * 1024;
    let mut a = GuardRegion::new(cap);
    let mut b = GuardRegion::new(cap);

    for &n in &[
        512 * 1024 + 17,
        2 * 1024 * 1024 - 1,
        2 * 1024 * 1024,
        2 * 1024 * 1024 + 33,
        cap - 31,
        cap,
    ] {
        for edge in EDGES {
            let s = a.bytes(n, edge);
            s[..64].fill(0xA5);
            s[n - 64..].fill(0x5A);
            let d = b.bytes(n, edge);

            unsafe { fs::raw::memset(d.as_mut_ptr(), 0x77, n) };
            assert_eq!(d[0], 0x77);
            assert_eq!(d[n / 2], 0x77);
            assert_eq!(d[n - 1], 0x77);

            unsafe { fs::raw::memcpy(d.as_mut_ptr(), s.as_ptr(), n) };
            assert_eq!(d[0], 0xA5);
            assert_eq!(d[n - 1], 0x5A);

            if n + 19 <= cap {
                let ov = a.bytes(n + 19, edge);
                ov[0] = 0x11;
                ov[n - 1] = 0x22;
                ov[19] = 0x33;
                ov[n + 18] = 0x44;
                unsafe { fs::raw::memmove(ov.as_mut_ptr().add(19), ov.as_ptr(), n) };
                assert_eq!(ov[19], 0x11);
                assert_eq!(ov[n + 18], 0x22);
                unsafe { fs::raw::memmove(ov.as_mut_ptr(), ov.as_ptr().add(19), n) };
                assert_eq!(ov[0], 0x11);
                assert_eq!(ov[n - 1], 0x22);
            }
        }
    }

    // Exercise non-temporal `memcpy` (>= 24 MiB) right against both guard pages.
    let nt_n = 24 * 1024 * 1024 + 37;
    let mut nt_src = GuardRegion::new(nt_n);
    let mut nt_dst = GuardRegion::new(nt_n);
    for edge in EDGES {
        let s = nt_src.bytes(nt_n, edge);
        s[..64].fill(0x3C);
        s[nt_n - 64..].fill(0xC3);
        let d = nt_dst.bytes(nt_n, edge);
        unsafe { fs::raw::memcpy(d.as_mut_ptr(), s.as_ptr(), nt_n) };
        assert_eq!(d[0], 0x3C);
        assert_eq!(d[nt_n - 1], 0xC3);
    }
}

#[test]
fn byte_and_string_scans_never_cross_guard_pages() {
    let mut a = GuardRegion::new(4096);
    let mut b = GuardRegion::new(4096);
    let mut c = GuardRegion::new(4096);

    for n in byte_cliff_lengths() {
        for edge in EDGES {
            let s1 = a.bytes(n, edge);
            let s2 = b.bytes(n, edge);
            let dst = c.bytes(n, edge);

            // Unterminated buffers (no NUL at all): forces every scanner to
            // scan right up to the final byte touching the guard page.
            fill_pattern(s1, 0x21);
            s2.copy_from_slice(s1);
            assert_eq!(fs::mem::memchr(s1, 0), None);
            assert_eq!(fs::mem::memrchr(s1, 0), None);
            assert_eq!(fs::mem::memcmp(s1, s2), 0);
            assert_eq!(fs::mem::memcmp_n(s1, s2, n), 0);
            assert_eq!(fs::str::strlen(s1), n);
            assert_eq!(fs::str::strnlen(s1, n.saturating_add(17)), n);
            assert_eq!(fs::str::strcmp(s1, s2), 0);
            assert_eq!(fs::str::strncmp(s1, s2, n), 0);
            assert_eq!(fs::str::strcasecmp(s1, s2), 0);
            assert_eq!(fs::str::strncasecmp(s1, s2, n), 0);
            assert_eq!(fs::str::strverscmp(s1, s2), 0);
            assert_eq!(fs::search::strchr(s1, 0), None);
            assert_eq!(fs::search::strchrnul(s1, 0), n);
            assert_eq!(fs::search::strrchr(s1, 0), None);
            assert_eq!(
                fs::search::strchr(s1, b'a'),
                s1.iter().position(|&b| b == b'a')
            );
            assert_eq!(
                fs::search::strchrnul(s1, b'a'),
                s1.iter().position(|&b| b == b'a').unwrap_or(n)
            );
            assert_eq!(
                fs::search::strrchr(s1, b'a'),
                s1.iter().rposition(|&b| b == b'a')
            );
            assert_eq!(fs::search::strspn(s1, b"Zz"), 0);
            assert_eq!(fs::search::strcspn(s1, b"\0"), n);
            assert_eq!(fs::search::strpbrk(s1, b"\0"), None);

            // Copy/fill operations right up to the guard page.
            assert_eq!(fs::mem::memcpy(dst, s1), n);
            assert_eq!(dst, s1);
            assert_eq!(fs::mem::memccpy(dst, s1, 0), None);
            assert_eq!(fs::str::strcpy(dst, s1), n);
            assert_eq!(fs::str::stpcpy(dst, s1), n);
            assert_eq!(fs::str::strncpy(dst, s1, n), n);
            assert_eq!(fs::stpncpy::stpncpy(dst, s1, n), n);
            assert_eq!(fs::str::strlcpy(dst, s1), n);
            assert_eq!(fs::mem::memset(dst, 0xAB), n);
            // Non-NUL full-scan miss and final-byte hit right against guard pages.
            assert_eq!(fs::search::strchr(dst, 0xCD), None);
            assert_eq!(fs::search::strchrnul(dst, 0xCD), n);
            assert_eq!(fs::search::strrchr(dst, 0xCD), None);
            assert_eq!(fs::search::strrchr(dst, 0xAB), n.checked_sub(1));

            if n > 0 {
                dst[0] = 0;
                let _ = fs::str::strcat(dst, s1);
                dst[n / 2] = 0;
                let _ = fs::str::strncat(dst, s1, n);
                dst[n / 2] = 0;
                let _ = fs::str::strlcat(dst, s1);

                // Place differing case-fold / NUL on the very last byte.
                s1[n - 1] = b'a';
                s2[n - 1] = b'A';
                assert_eq!(fs::str::strcasecmp(s1, s2), 0);
                assert_ne!(fs::str::strcmp(s1, s2), 0);
                assert_ne!(fs::mem::memcmp(s1, s2), 0);

                s1[n - 1] = 0;
                s2[n - 1] = 0;
                assert_eq!(fs::str::strlen(s1), n - 1);
                assert_eq!(fs::mem::memchr(s1, 0), Some(n - 1));
                assert_eq!(fs::mem::memrchr(s1, 0), Some(n - 1));
                assert_eq!(fs::search::strchr(s1, 0), Some(n - 1));
                assert_eq!(fs::search::strrchr(s1, 0), Some(n - 1));
                assert_eq!(
                    fs::search::strrchr(s1, b'a'),
                    s1[..n - 1].iter().rposition(|&b| b == b'a')
                );
                fs::mem::memset(dst, 0xAB);
                dst[n - 1] = 0;
                assert_eq!(fs::search::strrchr(dst, 0xCD), None);
                assert_eq!(fs::search::strrchr(dst, 0xAB), n.checked_sub(2));
                assert_eq!(fs::str::strcmp(s1, s2), 0);
                assert_eq!(fs::str::strcasecmp(s1, s2), 0);
                assert_eq!(fs::str::strcpy(dst, s1), n);
                assert_eq!(fs::str::stpcpy(dst, s1), n - 1);
                assert_eq!(fs::mem::memccpy(dst, s1, 0), Some(n));
            }
        }
    }
}

#[test]
fn substring_and_span_scans_never_cross_guard_pages() {
    let mut h_reg = GuardRegion::new(4096);
    let mut n_reg = GuardRegion::new(4096);

    for &hlen in &[
        0usize, 1, 2, 7, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255, 256, 513, 1024,
    ] {
        for &nlen in &[0usize, 1, 2, 3, 4, 8, 16, 32, 33, 64, 100] {
            for edge in EDGES {
                let h = h_reg.bytes(hlen, edge);
                let needle = n_reg.bytes(nlen, edge);
                h.fill(b'a');
                needle.fill(b'a');
                if nlen > 0 {
                    needle[nlen - 1] = b'b';
                }
                if hlen >= nlen && nlen > 0 {
                    h[hlen - 1] = b'b';
                }

                let expected = if nlen == 0 {
                    Some(0)
                } else if hlen >= nlen {
                    Some(hlen - nlen)
                } else {
                    None
                };
                assert_eq!(fs::mem::memmem(h, needle), expected);
                assert_eq!(fs::search::strstr(h, needle), expected);
                if nlen > 0 {
                    needle[nlen - 1] = b'B';
                }
                assert_eq!(fs::search::strcasestr(h, needle), expected);

                if hlen > 0 {
                    h[hlen - 1] = b'a';
                }
                let miss = if nlen == 0 { Some(0) } else { None };
                assert_eq!(fs::mem::memmem(h, needle), miss);
                assert_eq!(fs::search::strstr(h, needle), miss);
                assert_eq!(fs::search::strcasestr(h, needle), miss);

                let _ = fs::search::strspn(h, needle);
                let _ = fs::search::strcspn(h, needle);
                let _ = fs::search::strpbrk(h, needle);
            }
        }
    }
}

#[test]
fn wide_kernels_never_cross_guard_pages() {
    let mut a = GuardRegion::new(4096);
    let mut b = GuardRegion::new(4096);
    let mut c = GuardRegion::new(4096);

    let max_w = 4096 / size_of::<wchar_t>();
    let wlens = cliff_lengths(40, &[48, 64, 72, 96, 128, 192, 256, 512, 1024], 2, max_w);

    for n in wlens {
        for edge in EDGES {
            let s1 = a.wide(n, edge);
            let s2 = b.wide(n, edge);
            let dst = c.wide(n, edge);

            fill_wpattern(s1, 17);
            s2.copy_from_slice(s1);

            assert_eq!(fs::wide::wcslen(s1), n);
            assert_eq!(fs::wide::wcsnlen(s1, n + 5), n);
            assert_eq!(fs::wide::wcscmp(s1, s2), 0);
            assert_eq!(fs::wide::wcsncmp(s1, s2, n), 0);
            assert_eq!(fs::wide::wcscasecmp(s1, s2), 0);
            assert_eq!(fs::wide::wcsncasecmp(s1, s2, n), 0);
            assert_eq!(fs::wide::wcschr(s1, 0), None);
            assert_eq!(fs::wide::wcschrnul(s1, 0), n);
            assert_eq!(fs::wide::wcsrchr(s1, 0), None);
            assert_eq!(fs::wmem::wmemchr(s1, 0), None);
            assert_eq!(fs::wmem::wmemrchr(s1, 0), None);
            assert_eq!(fs::wmem::wmemcmp(s1, s2), 0);
            assert_eq!(fs::wmem::wmemcpy(dst, s1), n);
            assert_eq!(dst, s1);
            assert_eq!(fs::wmem::wmemset(dst, (-42i32) as wchar_t), n);
            assert!(dst.iter().all(|&x| x == (-42i32) as wchar_t));
            // Non-NUL wide miss and hit scans right against guard pages.
            assert_eq!(fs::wide::wcschr(dst, 77), None);
            assert_eq!(fs::wide::wcschrnul(dst, 77), n);
            assert_eq!(fs::wide::wcsrchr(dst, 77), None);
            assert_eq!(fs::wmem::wmemchr(dst, 77), None);
            assert_eq!(fs::wmem::wmemrchr(dst, 77), None);
            assert_eq!(
                fs::wide::wcschr(dst, (-42i32) as wchar_t),
                (n > 0).then_some(0)
            );
            assert_eq!(
                fs::wide::wcsrchr(dst, (-42i32) as wchar_t),
                n.checked_sub(1)
            );
            assert_eq!(fs::wide::wcscpy(dst, s1), n);
            assert_eq!(fs::wide::wcsncpy(dst, s1, n), n);
            assert_eq!(fs::wide::wcpcpy(dst, s1), n.saturating_sub(1));
            assert_eq!(fs::wide::wcpncpy(dst, s1, n), n);
            assert_eq!(fs::wide::wcslcpy(dst, s1), n);
            if n > 0 {
                dst[0] = 0;
                let _ = fs::wide::wcscat(dst, s1);
                dst[n / 2] = 0;
                let _ = fs::wide::wcsncat(dst, s1, n);
                dst[n / 2] = 0;
                let _ = fs::wide::wcslcat(dst, s1);
                s1[n - 1] = 0;
                s2[n - 1] = 0;
                assert_eq!(fs::wide::wcslen(s1), n - 1);
                assert_eq!(fs::wide::wcscmp(s1, s2), 0);
                assert_eq!(fs::wide::wcschr(s1, 0), Some(n - 1));
                assert_eq!(fs::wide::wcsrchr(s1, 0), Some(n - 1));
                fs::wmem::wmemset(dst, (-42i32) as wchar_t);
                dst[n - 1] = 0;
                assert_eq!(fs::wide::wcschr(dst, 77), None);
                assert_eq!(fs::wide::wcschrnul(dst, 77), n - 1);
                assert_eq!(fs::wide::wcsrchr(dst, 77), None);
                assert_eq!(
                    fs::wide::wcsrchr(dst, (-42i32) as wchar_t),
                    n.checked_sub(2)
                );
                assert_eq!(fs::wide::wcscpy(dst, s1), n);
                let needle = [s1[0], 0];
                let _ = fs::wide::wcsstr(s1, &needle);
                let _ = fs::wide::wcsspn(s1, &needle);
                let _ = fs::wide::wcscspn(s1, &needle);
                let _ = fs::wide::wcspbrk(s1, &needle);
            }
        }
    }
}
