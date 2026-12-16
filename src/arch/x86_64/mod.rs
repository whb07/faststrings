//! `x86_64` System V ABI straight-assembly implementations (AVX-512 + AVX2 + SSE2 fallback).
//!
//! Dispatch strategy:
//! - When compiled with AVX-512 (`-C target-cpu=x86-64-v4` or `native`) and
//!   `not(faststrings_force_sse2)`: exports AVX-512 kernels directly (and AVX2 for functions
//!   without a dedicated AVX-512 kernel) with zero runtime dispatch overhead.
//! - When compiled with AVX2 + SSE4.2 (`-C target-cpu=x86-64-v3`) without compile-time AVX-512
//!   and `not(faststrings_force_sse2)`: exports the AVX2 naked-assembly kernels directly
//!   with zero runtime dispatch overhead.
//! - When compiled with `--cfg faststrings_force_sse2`: exports the baseline SSE2
//!   naked-assembly kernels directly (used to verify the fallback path in CI/tests).
//! - Generic `x86_64` builds: detect AVX-512 (`x86-64-v4`) and AVX2 + SSE4.2 + OSXSAVE/XGETBV
//!   once via CPUID, cache the tier in a relaxed `AtomicI8` (`2` = AVX-512, `1` = AVX2,
//!   `-1` = SSE2), and dispatch via a 3-instruction `#[unsafe(naked)]` tail-jump stub with zero
//!   stack frame on the hot path and 32-byte section alignment.

// Centralize native `target_feature` tier predicates so compile-time gating tracks `rustc`'s
// actual enabled features (including `cargo rustc -- -C target-feature=...` and non-Cargo builds).
macro_rules! cfg_x86_tier {
    (mod_avx2 => $($item:item)*) => {
        $(
            #[cfg(not(faststrings_force_sse2))]
            #[cfg_attr(
                all(
                    not(test),
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512dq",
                    target_feature = "bmi1",
                    target_feature = "bmi2",
                    target_feature = "avx2",
                    target_feature = "sse4.2",
                ),
                allow(dead_code, unused_imports)
            )]
            $item
        )*
    };
    (avx512 => $($item:item)*) => {
        $(
            #[cfg(all(
                not(faststrings_force_sse2),
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vl",
                target_feature = "avx512dq",
                target_feature = "bmi1",
                target_feature = "bmi2",
                target_feature = "avx2",
                target_feature = "sse4.2",
            ))]
            $item
        )*
    };
    (avx2_only => $($item:item)*) => {
        $(
            #[cfg(all(
                not(faststrings_force_sse2),
                target_feature = "avx2",
                target_feature = "sse4.2",
                not(all(
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    target_feature = "avx512vl",
                    target_feature = "avx512dq",
                    target_feature = "bmi1",
                    target_feature = "bmi2",
                )),
            ))]
            $item
        )*
    };
    (generic => $($item:item)*) => {
        $(
            #[cfg(all(
                not(faststrings_force_sse2),
                not(all(target_feature = "avx2", target_feature = "sse4.2")),
            ))]
            $item
        )*
    };
    (has_avx512 => $($item:item)*) => {
        $(
            #[cfg(all(
                not(faststrings_force_sse2),
                any(
                    not(all(target_feature = "avx2", target_feature = "sse4.2")),
                    all(
                        target_feature = "avx512f",
                        target_feature = "avx512bw",
                        target_feature = "avx512vl",
                        target_feature = "avx512dq",
                        target_feature = "bmi1",
                        target_feature = "bmi2",
                    ),
                ),
            ))]
            $item
        )*
    };
    (has_sse2 => $($item:item)*) => {
        $(
            #[cfg(any(
                faststrings_force_sse2,
                not(all(target_feature = "avx2", target_feature = "sse4.2")),
            ))]
            $item
        )*
    };
}

cfg_x86_tier! { mod_avx2 => mod avx2; }
cfg_x86_tier! { has_avx512 => mod avx512; }
cfg_x86_tier! { has_sse2 => mod sse2; }

cfg_x86_tier! { avx512 => use avx512 as backend; }
cfg_x86_tier! { avx2_only => use avx2 as backend; }
#[cfg(faststrings_force_sse2)]
use sse2 as backend;
cfg_x86_tier! { generic => use dispatch as backend; }

pub use backend::{
    memccpy, memchr, memcmp, memcpy, memmem, memmove, memrchr, memset, stpcpy, stpncpy, strchr,
    strchrnul, strcmp, strcpy, strcspn, strlen, strncmp, strncpy, strnlen, strpbrk, strrchr,
    strspn, strstr,
};

cfg_x86_tier! {
generic =>
mod dispatch {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    use core::arch::{asm, naked_asm};
    use core::sync::atomic::{AtomicI8, Ordering};

    use super::{avx2, avx512, sse2};

    /// `0` = uninitialized, `2` = AVX-512 (`x86-64-v4`) + OS ZMM/opmask state,
    /// `1` = AVX2 + SSE4.2 + OS YMM state, `-1` = SSE2 fallback.
    static CPU_TIER: AtomicI8 = AtomicI8::new(0);

    #[cold]
    #[inline(never)]
    #[allow(unused_unsafe)]
    pub(super) fn probe_cpu_tier() -> i8 {
        // ECX bit 20 = SSE4.2 (`vpcmpistri`), bit 27 = OSXSAVE, bit 28 = AVX.
        const SSE42_OSXSAVE_AVX: u32 = (1 << 20) | (1 << 27) | (1 << 28);
        const XCR0_SSE_AVX: u32 = 0x6;
        // XMM (1) + YMM (2) + opmask (5) + ZMM_Hi256 (6) + Hi16_ZMM (7).
        const XCR0_AVX512: u32 = 0xE6;
        const AVX2_BIT: u32 = 1 << 5;
        // BMI1 (3) + AVX2 (5) + BMI2 (8) + AVX512F (16) + AVX512DQ (17) + AVX512BW (30) + AVX512VL (31).
        const AVX512_V4_EBX: u32 =
            (1 << 3) | (1 << 5) | (1 << 8) | (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31);

        // SAFETY: CPUID is architecturally guaranteed on all x86_64 CPUs.
        if unsafe { __cpuid(0) }.eax < 7 {
            return -1;
        }
        if (unsafe { __cpuid(1) }.ecx & SSE42_OSXSAVE_AVX) != SSE42_OSXSAVE_AVX {
            return -1;
        }
        // XGETBV(0): verify OS saves XMM/YMM (and optionally opmask/ZMM) state.
        let xcr0_lo: u32;
        // SAFETY: OSXSAVE is set in CPUID.1:ECX[27], so XGETBV(0) is valid.
        unsafe {
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                lateout("eax") xcr0_lo,
                lateout("edx") _,
                options(nomem, nostack, preserves_flags),
            );
        }
        if (xcr0_lo & XCR0_SSE_AVX) != XCR0_SSE_AVX {
            return -1;
        }
        let ebx7 = unsafe { __cpuid_count(7, 0) }.ebx;
        if (ebx7 & AVX2_BIT) == 0 {
            return -1;
        }
        if (xcr0_lo & XCR0_AVX512) == XCR0_AVX512 && (ebx7 & AVX512_V4_EBX) == AVX512_V4_EBX {
            2
        } else {
            1
        }
    }

    #[cold]
    #[inline(never)]
    extern "C" fn detect_cpu_tier() -> i8 {
        let tier = probe_cpu_tier();
        CPU_TIER.store(tier, Ordering::Relaxed);
        tier
    }

    #[cfg(test)]
    pub(super) fn set_cpu_tier(tier: i8) {
        CPU_TIER.store(tier, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn get_cpu_tier() -> i8 {
        CPU_TIER.load(Ordering::Relaxed)
    }

    // Zero-frame runtime dispatch stubs (all <= 64B, fitting in one cache line).
    // - `@tier2` (AVX2 / SSE2): `cmp state, 0; jg avx2; jl sse2` (matches both tier 1 & tier 2).
    // - `@tier3` (AVX-512 / AVX2 / SSE2): `cmp state, 1; jg avx512; je avx2; jae sse2`:
    //   a single byte compare separates all four states (`2` -> `jg`, `1` -> `je`, `-1`/`0xff` ->
    //   `jae` since unsigned `255 >= 1`, `0` -> falls through with `CF=1` to one-time `detect`).
    macro_rules! dispatch_stub {
        (@tier2 $(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
            dispatch_stub!(@emit
                $(#[$meta])* $name($($arg: $ty),+) -> $ret;
                cmp_imm = "0",
                branches = "jg {avx2_fn}\njl {sse2_fn}",
                extra_syms = []
            );
        };
        (@tier3 $(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
            dispatch_stub!(@emit
                $(#[$meta])* $name($($arg: $ty),+) -> $ret;
                cmp_imm = "1",
                branches = "jg {avx512_fn}\nje {avx2_fn}\njae {sse2_fn}",
                extra_syms = [avx512_fn = sym avx512::$name,]
            );
        };
        (@emit
            $(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty;
            cmp_imm = $imm:literal,
            branches = $branches:literal,
            extra_syms = [$($extra:tt)*]
        ) => {
            $(#[$meta])*
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
                naked_asm!(
                    "endbr64",
                    "0:",
                    concat!("cmp byte ptr [rip + {state}], ", $imm),
                    $branches,
                    "push rdi",
                    "push rsi",
                    "push rdx",
                    "push rcx",
                    "sub rsp, 8",
                    "call {detect}",
                    "add rsp, 8",
                    "pop rcx",
                    "pop rdx",
                    "pop rsi",
                    "pop rdi",
                    "jmp 0b",
                    ".p2align 5",
                    state = sym CPU_TIER,
                    $($extra)*
                    avx2_fn = sym avx2::$name,
                    sse2_fn = sym sse2::$name,
                    detect = sym detect_cpu_tier,
                )
            }
        };
    }

    dispatch_stub!(@tier3 memcpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(@tier3 memccpy(_dst: *mut u8, _src: *const u8, _c: i32, _n: usize) -> *mut u8);
    dispatch_stub!(@tier3 memmove(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(@tier3 memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8);
    dispatch_stub!(@tier3 #[must_use] memcmp(_a: *const u8, _b: *const u8, _n: usize) -> i32);
    dispatch_stub!(@tier3 #[must_use] memchr(_s: *const u8, _c: i32, _n: usize) -> *const u8);
    dispatch_stub!(@tier2 #[must_use] memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8);
    dispatch_stub!(@tier3 #[must_use] memmem(_haystack: *const u8, _hlen: usize, _needle: *const u8, _nlen: usize) -> *const u8);
    dispatch_stub!(@tier3 #[must_use] strlen(_s: *const u8) -> usize);
    dispatch_stub!(@tier3 #[must_use] strnlen(_s: *const u8, _maxlen: usize) -> usize);
    dispatch_stub!(@tier3 #[must_use] strchr(_s: *const u8, _c: i32) -> *const u8);
    dispatch_stub!(@tier2 #[must_use] strchrnul(_s: *const u8, _c: i32) -> *const u8);
    dispatch_stub!(@tier3 #[must_use] strrchr(_s: *const u8, _c: i32) -> *const u8);
    dispatch_stub!(@tier3 #[must_use] strstr(_haystack: *const u8, _needle: *const u8) -> *const u8);
    dispatch_stub!(@tier3 #[must_use] strcmp(_a: *const u8, _b: *const u8) -> i32);
    dispatch_stub!(@tier3 #[must_use] strncmp(_a: *const u8, _b: *const u8, _n: usize) -> i32);
    dispatch_stub!(@tier3 strcpy(_dst: *mut u8, _src: *const u8) -> *mut u8);
    dispatch_stub!(@tier3 stpcpy(_dst: *mut u8, _src: *const u8) -> *mut u8);
    dispatch_stub!(@tier3 strncpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(@tier3 stpncpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(@tier3 #[must_use] strspn(_s: *const u8, _accept: *const u8) -> usize);
    dispatch_stub!(@tier3 #[must_use] strcspn(_s: *const u8, _reject: *const u8) -> usize);
    dispatch_stub!(@tier3 #[must_use] strpbrk(_s: *const u8, _accept: *const u8) -> *const u8);
}
}

#[cfg(test)]
mod tests {
    use crate::portable;

    const CANARY: u8 = 0xA5;
    const BUF: usize = 1024;
    const GUARD: usize = 16;
    const LENS: &[usize] = &[
        0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 127, 128, 129, 192, 193,
        255, 256, 257, 319, 320, 321, 512, 577,
    ];
    const ALIGNS: &[usize] = &[0, 1, 7, 15, 16, 31, 63];

    struct Backend {
        name: &'static str,
        memcpy: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8,
        memccpy: unsafe extern "C" fn(*mut u8, *const u8, i32, usize) -> *mut u8,
        memmove: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8,
        memset: unsafe extern "C" fn(*mut u8, i32, usize) -> *mut u8,
        memcmp: unsafe extern "C" fn(*const u8, *const u8, usize) -> i32,
        memchr: unsafe extern "C" fn(*const u8, i32, usize) -> *const u8,
        memrchr: unsafe extern "C" fn(*const u8, i32, usize) -> *const u8,
        memmem: unsafe extern "C" fn(*const u8, usize, *const u8, usize) -> *const u8,
        strlen: unsafe extern "C" fn(*const u8) -> usize,
        strnlen: unsafe extern "C" fn(*const u8, usize) -> usize,
        strchr: unsafe extern "C" fn(*const u8, i32) -> *const u8,
        strchrnul: unsafe extern "C" fn(*const u8, i32) -> *const u8,
        strrchr: unsafe extern "C" fn(*const u8, i32) -> *const u8,
        strstr: unsafe extern "C" fn(*const u8, *const u8) -> *const u8,
        strcmp: unsafe extern "C" fn(*const u8, *const u8) -> i32,
        strncmp: unsafe extern "C" fn(*const u8, *const u8, usize) -> i32,
        strcpy: unsafe extern "C" fn(*mut u8, *const u8) -> *mut u8,
        stpcpy: unsafe extern "C" fn(*mut u8, *const u8) -> *mut u8,
        strncpy: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8,
        stpncpy: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8,
        strspn: unsafe extern "C" fn(*const u8, *const u8) -> usize,
        strcspn: unsafe extern "C" fn(*const u8, *const u8) -> usize,
        strpbrk: unsafe extern "C" fn(*const u8, *const u8) -> *const u8,
    }

    macro_rules! backend_table {
        ($mod:ident) => {
            Backend {
                name: stringify!($mod),
                memcpy: super::$mod::memcpy,
                memccpy: super::$mod::memccpy,
                memmove: super::$mod::memmove,
                memset: super::$mod::memset,
                memcmp: super::$mod::memcmp,
                memchr: super::$mod::memchr,
                memrchr: super::$mod::memrchr,
                memmem: super::$mod::memmem,
                strlen: super::$mod::strlen,
                strnlen: super::$mod::strnlen,
                strchr: super::$mod::strchr,
                strchrnul: super::$mod::strchrnul,
                strrchr: super::$mod::strrchr,
                strstr: super::$mod::strstr,
                strcmp: super::$mod::strcmp,
                strncmp: super::$mod::strncmp,
                strcpy: super::$mod::strcpy,
                stpcpy: super::$mod::stpcpy,
                strncpy: super::$mod::strncpy,
                stpncpy: super::$mod::stpncpy,
                strspn: super::$mod::strspn,
                strcspn: super::$mod::strcspn,
                strpbrk: super::$mod::strpbrk,
            }
        };
    }

    fn check_write(
        da: usize,
        write_len: usize,
        label: &str,
        mut run_got: impl FnMut(*mut u8) -> *mut u8,
        mut run_ref: impl FnMut(*mut u8) -> *mut u8,
    ) {
        let total = GUARD + da + write_len + GUARD;
        let mut got = [CANARY; BUF];
        let mut exp = [CANARY; BUF];
        let dg = unsafe { got.as_mut_ptr().add(GUARD + da) };
        let de = unsafe { exp.as_mut_ptr().add(GUARD + da) };
        let rg = run_got(dg);
        let re = run_ref(de);
        let og = (!rg.is_null()).then(|| rg as usize - dg as usize);
        let oe = (!re.is_null()).then(|| re as usize - de as usize);
        assert_eq!(og, oe, "{label} return offset mismatch");
        assert_eq!(got[..total], exp[..total], "{label} bytes/canary mismatch");
    }

    fn sweep_memory(b: &Backend) {
        let mut src = [0u8; BUF];
        let mut alt = [0u8; BUF];
        for &len in LENS {
            for &al in ALIGNS {
                let da = (al * 3) & 31;
                for i in 0..len {
                    src[al + i] = b'a' + (i % 23) as u8;
                }
                src[al + len..al + len + 32].fill(b'Z');
                let s = unsafe { src.as_ptr().add(al) };

                check_write(
                    da,
                    len,
                    b.name,
                    |d| unsafe { (b.memcpy)(d, s, len) },
                    |d| unsafe { portable::memcpy(d, s, len) },
                );
                check_write(
                    da,
                    len,
                    b.name,
                    |d| unsafe { (b.memset)(d, 0x3A5, len) },
                    |d| unsafe { portable::memset(d, 0x3A5, len) },
                );

                // memmove: forward overlap, backward overlap, and disjoint.
                for shift in [-17isize, -1, 0, 1, 17] {
                    let mut got = [CANARY; BUF];
                    let mut exp = [CANARY; BUF];
                    let src_off = 32 + al;
                    let dst_off = src_off.wrapping_add_signed(shift);
                    got[src_off..src_off + len].copy_from_slice(&src[al..al + len]);
                    exp[src_off..src_off + len].copy_from_slice(&src[al..al + len]);
                    let dg = unsafe { got.as_mut_ptr().add(dst_off) };
                    let de = unsafe { exp.as_mut_ptr().add(dst_off) };
                    assert_eq!(
                        unsafe { (b.memmove)(dg, got.as_ptr().add(src_off), len) },
                        dg,
                        "{} memmove ret",
                        b.name
                    );
                    unsafe { portable::memmove(de, exp.as_ptr().add(src_off), len) };
                    assert_eq!(got, exp, "{} memmove len={len} shift={shift}", b.name);
                }

                // memcmp: equal + leftmost/high-bit diff.
                alt[da..da + len].copy_from_slice(&src[al..al + len]);
                let p2 = unsafe { alt.as_ptr().add(da) };
                assert_eq!(
                    unsafe { (b.memcmp)(s, p2, len) },
                    0,
                    "{} memcmp eq",
                    b.name
                );
                if len > 0 {
                    for &pos in &[0, len / 2, len - 1] {
                        alt[da + pos] ^= 0x80;
                        let p2 = unsafe { alt.as_ptr().add(da) };
                        assert_eq!(
                            unsafe { (b.memcmp)(s, p2, len) }.signum(),
                            unsafe { portable::memcmp(s, p2, len) }.signum(),
                            "{} memcmp diff len={len} pos={pos}",
                            b.name
                        );
                        alt[da + pos] = src[al + pos];
                    }
                }

                // memchr / memrchr / memccpy: miss + hits at edges & middle.
                let check_byte_ops = |ptr: *const u8, c: i32| {
                    assert_eq!(unsafe { (b.memchr)(ptr, c, len) }, unsafe {
                        portable::memchr(ptr, c, len)
                    });
                    assert_eq!(unsafe { (b.memrchr)(ptr, c, len) }, unsafe {
                        portable::memrchr(ptr, c, len)
                    });
                    check_write(
                        da,
                        len,
                        b.name,
                        |d| unsafe { (b.memccpy)(d, ptr, c, len) },
                        |d| unsafe { portable::memccpy(d, ptr, c, len) },
                    );
                };
                for &c in &[i32::from(b'Z'), 0x100 | i32::from(b'Z'), 0] {
                    check_byte_ops(s, c);
                }
                if len > 0 {
                    for &pos in &[0, len / 2, len - 1] {
                        let orig = src[al + pos];
                        src[al + pos] = 0xFE;
                        check_byte_ops(unsafe { src.as_ptr().add(al) }, 0x1FE);
                        src[al + pos] = orig;
                    }
                }
            }
        }
    }

    fn sweep_strings(b: &Backend) {
        let mut src = [0u8; BUF];
        let mut alt = [0u8; BUF];
        for &len in LENS {
            for &al in ALIGNS {
                let da = (al * 5) & 31;
                for i in 0..len {
                    src[al + i] = b'a' + (i % 23) as u8;
                }
                src[al + len] = 0;
                src[al + len + 1..al + len + 33].fill(b'X');
                let s = unsafe { src.as_ptr().add(al) };

                assert_eq!(unsafe { (b.strlen)(s) }, len, "{} strlen", b.name);
                for &max in &[0, len / 2, len, len + 1, len + 33] {
                    assert_eq!(
                        unsafe { (b.strnlen)(s, max) },
                        unsafe { portable::strnlen(s, max) },
                        "{} strnlen",
                        b.name
                    );
                }

                // strchr / strchrnul / strrchr: miss, NUL, and single/multi hits.
                for &c in &[0, i32::from(b'Z'), 0x100 | i32::from(b'a')] {
                    assert_eq!(unsafe { (b.strchr)(s, c) }, unsafe {
                        portable::strchr(s, c)
                    });
                    assert_eq!(unsafe { (b.strchrnul)(s, c) }, unsafe {
                        portable::strchrnul(s, c)
                    });
                    assert_eq!(unsafe { (b.strrchr)(s, c) }, unsafe {
                        portable::strrchr(s, c)
                    });
                }

                // strcmp / strncmp: equal + high-bit diff before/at/after bound.
                alt[da..=da + len].copy_from_slice(&src[al..=al + len]);
                let p2 = unsafe { alt.as_ptr().add(da) };
                assert_eq!(unsafe { (b.strcmp)(s, p2) }, 0);
                assert_eq!(unsafe { (b.strncmp)(s, p2, len + 16) }, 0);
                if len > 0 {
                    let pos = len / 2;
                    alt[da + pos] = 0xFE;
                    let p2 = unsafe { alt.as_ptr().add(da) };
                    assert_eq!(
                        unsafe { (b.strcmp)(s, p2) }.signum(),
                        unsafe { portable::strcmp(s, p2) }.signum()
                    );
                    for &n in &[0, pos, pos + 1, len + 8] {
                        assert_eq!(
                            unsafe { (b.strncmp)(s, p2, n) }.signum(),
                            unsafe { portable::strncmp(s, p2, n) }.signum()
                        );
                    }
                }

                // strcpy / stpcpy / strncpy / stpncpy.
                check_write(
                    da,
                    len + 1,
                    b.name,
                    |d| unsafe { (b.strcpy)(d, s) },
                    |d| unsafe { portable::strcpy(d, s) },
                );
                check_write(
                    da,
                    len + 1,
                    b.name,
                    |d| unsafe { (b.stpcpy)(d, s) },
                    |d| unsafe { portable::stpcpy(d, s) },
                );
                for &n in &[0, 1, len / 2, len, len + 1, len + 33, len + 65] {
                    check_write(
                        da,
                        n,
                        b.name,
                        |d| unsafe { (b.strncpy)(d, s, n) },
                        |d| unsafe { portable::strncpy(d, s, n) },
                    );
                    check_write(
                        da,
                        n,
                        b.name,
                        |d| unsafe { (b.stpncpy)(d, s, n) },
                        |d| unsafe { portable::stpncpy(d, s, n) },
                    );
                }
            }
        }
    }

    fn sweep_search_and_span(b: &Backend) {
        let mut hay = [0u8; BUF];
        let mut ndl = [0u8; 96];
        for &hlen in &[0usize, 1, 2, 7, 15, 16, 31, 32, 33, 64, 129, 257, 385, 577] {
            for &al in &[0usize, 1, 15, 31, 63] {
                for i in 0..hlen {
                    hay[al + i] = b'a' + (i % 13) as u8;
                }
                hay[al + hlen] = 0;
                hay[al + hlen + 1..al + hlen + 33].fill(b'Q');
                let h = unsafe { hay.as_ptr().add(al) };

                for &nlen in &[0usize, 1, 2, 5, 16, 17, 33] {
                    ndl[..nlen].fill(b'Q');
                    ndl[nlen] = 0;
                    assert_eq!(
                        unsafe { (b.strstr)(h, ndl.as_ptr()) },
                        unsafe { portable::strstr(h, ndl.as_ptr()) }
                    );
                    assert_eq!(
                        unsafe { (b.memmem)(h, hlen, ndl.as_ptr(), nlen) },
                        unsafe { portable::memmem(h, hlen, ndl.as_ptr(), nlen) }
                    );
                    if nlen > 0 && nlen <= hlen {
                        for &pos in &[0, (hlen - nlen) / 2, hlen - nlen] {
                            ndl[..nlen].copy_from_slice(&hay[al + pos..al + pos + nlen]);
                            ndl[nlen] = 0;
                            assert_eq!(
                                unsafe { (b.strstr)(h, ndl.as_ptr()) },
                                unsafe { portable::strstr(h, ndl.as_ptr()) }
                            );
                            assert_eq!(
                                unsafe { (b.memmem)(h, hlen, ndl.as_ptr(), nlen) },
                                unsafe { portable::memmem(h, hlen, ndl.as_ptr(), nlen) }
                            );
                        }
                    }
                }

                // strspn / strcspn / strpbrk across every charset tier (all-in, partial, all-out).
                let sets: &[&[u8]] = &[
                    b"\0",
                    b"a\0",
                    b"Z\0",
                    b"ab\0",
                    b"abcd\0",
                    b"ZYXW\0",
                    b"abcdefgh\0",
                    b"ZYXWVUTSRQPO\0",
                    b"0123456789abcdef\0",
                    b"abcdefghijklmnopqrstuvwxyz\x80\xff\0",
                ];
                for &set in sets {
                    assert_eq!(
                        unsafe { (b.strspn)(h, set.as_ptr()) },
                        unsafe { portable::strspn(h, set.as_ptr()) }
                    );
                    assert_eq!(
                        unsafe { (b.strcspn)(h, set.as_ptr()) },
                        unsafe { portable::strcspn(h, set.as_ptr()) }
                    );
                    assert_eq!(
                        unsafe { (b.strpbrk)(h, set.as_ptr()) },
                        unsafe { portable::strpbrk(h, set.as_ptr()) }
                    );
                }
            }
        }
        // Embedded NUL bytes in memmem (must not stop at NUL).
        let bin_h = b"ab\x00cd\x00\x80\xffneedle\x00z";
        let bin_n = b"\x00\x80\xffneedle";
        assert_eq!(
            unsafe { (b.memmem)(bin_h.as_ptr(), bin_h.len(), bin_n.as_ptr(), bin_n.len()) },
            unsafe { portable::memmem(bin_h.as_ptr(), bin_h.len(), bin_n.as_ptr(), bin_n.len()) }
        );
    }

    /// Serializes the backend sweeps against `dispatch_stubs_all_tiers_and_cold_init`. The
    /// sweeps reach the generic dispatch stubs indirectly (the Two-Way fallback calls
    /// `crate::arch::{memchr, strchr, strlen, strnlen}`), so without this a sweep thread can run
    /// `detect_cpu_tier` while the dispatch test has `CPU_TIER` reset to 0 and overwrite the
    /// tier that test forces next.
    static TIER_LOCK: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

    struct TierLock;

    impl TierLock {
        fn acquire() -> Self {
            use core::sync::atomic::Ordering::{Acquire, Relaxed};
            while TIER_LOCK
                .compare_exchange_weak(false, true, Acquire, Relaxed)
                .is_err()
            {
                core::hint::spin_loop();
            }
            TierLock
        }
    }

    impl Drop for TierLock {
        fn drop(&mut self) {
            TIER_LOCK.store(false, core::sync::atomic::Ordering::Release);
        }
    }

    fn verify_backend(b: &Backend) {
        let _lock = TierLock::acquire();
        sweep_memory(b);
        sweep_strings(b);
        sweep_search_and_span(b);
    }

    cfg_x86_tier! {
        generic =>
        fn host_tier() -> i8 {
            super::dispatch::probe_cpu_tier()
        }
    }
    cfg_x86_tier! {
        avx2_only =>
        fn host_tier() -> i8 {
            1
        }
    }
    cfg_x86_tier! {
        avx512 =>
        fn host_tier() -> i8 {
            2
        }
    }

    cfg_x86_tier! {
        has_avx512 =>
        #[test]
        fn avx512_backend_matches_portable() {
            if host_tier() < 2 {
                return;
            }
            verify_backend(&backend_table!(avx512));
        }
    }

    #[cfg(not(faststrings_force_sse2))]
    #[test]
    fn avx2_backend_matches_portable() {
        if host_tier() < 1 {
            return;
        }
        verify_backend(&backend_table!(avx2));
    }

    cfg_x86_tier! {
        has_sse2 =>
        #[test]
        fn sse2_backend_matches_portable() {
            verify_backend(&backend_table!(sse2));
        }
    }

    cfg_x86_tier! {
        generic =>
        /// Exercises every `dispatch::*` stub across cold `CPU_TIER == 0` init (including the
        /// 4-argument `memccpy` and `memmem` stubs where `rcx` must survive `detect_cpu_tier`)
        /// as well as every reachable steady-state tier (`-1`, `1`, `2`), verifying both exact
        /// results and that steady-state calls never re-enter `detect_cpu_tier`.
        #[test]
        #[allow(clippy::too_many_lines)]
        fn dispatch_stubs_all_tiers_and_cold_init() {
            struct TierGuard(i8);
            impl Drop for TierGuard {
                fn drop(&mut self) {
                    super::dispatch::set_cpu_tier(self.0);
                }
            }

            let _lock = TierLock::acquire();
            let real_tier = super::dispatch::probe_cpu_tier();
            assert!(matches!(real_tier, -1 | 1 | 2), "unexpected tier {real_tier}");
            let _guard = TierGuard(real_tier);

            let check_all_23 = |reset_cold: bool, expected_tier: i8| {
                let prep = || {
                    super::dispatch::set_cpu_tier(if reset_cold { 0 } else { expected_tier });
                };
                let check_tier = |name: &str| {
                    assert_eq!(
                        super::dispatch::get_cpu_tier(),
                        expected_tier,
                        "{name} tier mismatch (reset_cold={reset_cold})"
                    );
                };

                let src = b"hello_world_0123456789_abcdef_XYZ\0";
                let mut dst = [0xA5u8; 64];
                let mut ref_dst = [0xA5u8; 64];

                // 1. memcpy
                prep();
                let r = unsafe { super::dispatch::memcpy(dst.as_mut_ptr(), src.as_ptr(), 33) };
                let e = unsafe { portable::memcpy(ref_dst.as_mut_ptr(), src.as_ptr(), 33) };
                assert_eq!(r.addr() - dst.as_ptr().addr(), e.addr() - ref_dst.as_ptr().addr());
                assert_eq!(dst, ref_dst);
                check_tier("memcpy");

                // 2. memccpy (4-arg: checks `rcx` preservation across cold detect)
                dst.fill(0xA5);
                ref_dst.fill(0xA5);
                prep();
                let r = unsafe {
                    super::dispatch::memccpy(dst.as_mut_ptr(), src.as_ptr(), i32::from(b'9'), 33)
                };
                let e = unsafe {
                    portable::memccpy(ref_dst.as_mut_ptr(), src.as_ptr(), i32::from(b'9'), 33)
                };
                assert_eq!(r.addr() - dst.as_ptr().addr(), e.addr() - ref_dst.as_ptr().addr());
                assert_eq!(dst, ref_dst);
                check_tier("memccpy");

                // 3. memmove (overlapping)
                dst[..34].copy_from_slice(src);
                ref_dst[..34].copy_from_slice(src);
                prep();
                let _ = unsafe { super::dispatch::memmove(dst.as_mut_ptr().add(5), dst.as_ptr(), 25) };
                let _ = unsafe { portable::memmove(ref_dst.as_mut_ptr().add(5), ref_dst.as_ptr(), 25) };
                assert_eq!(dst, ref_dst);
                check_tier("memmove");

                // 4. memset
                dst.fill(0xA5);
                ref_dst.fill(0xA5);
                prep();
                let _ = unsafe { super::dispatch::memset(dst.as_mut_ptr(), 0x5C, 37) };
                let _ = unsafe { portable::memset(ref_dst.as_mut_ptr(), 0x5C, 37) };
                assert_eq!(dst, ref_dst);
                check_tier("memset");

                // 5. memcmp
                let other = b"hello_world_0123456789_abcdeZ_XYZ\0";
                prep();
                assert_eq!(
                    unsafe { super::dispatch::memcmp(src.as_ptr(), other.as_ptr(), 33) }.signum(),
                    unsafe { portable::memcmp(src.as_ptr(), other.as_ptr(), 33) }.signum()
                );
                check_tier("memcmp");

                // 6. memchr
                prep();
                assert_eq!(
                    unsafe { super::dispatch::memchr(src.as_ptr(), i32::from(b'f'), 33) },
                    unsafe { portable::memchr(src.as_ptr(), i32::from(b'f'), 33) }
                );
                check_tier("memchr");

                // 7. memrchr (`@tier2` stub)
                prep();
                assert_eq!(
                    unsafe { super::dispatch::memrchr(src.as_ptr(), i32::from(b'_'), 33) },
                    unsafe { portable::memrchr(src.as_ptr(), i32::from(b'_'), 33) }
                );
                check_tier("memrchr");

                // 8. memmem (4-arg: checks `rcx` preservation across cold detect)
                let ndl = b"abcdef";
                prep();
                assert_eq!(
                    unsafe { super::dispatch::memmem(src.as_ptr(), 33, ndl.as_ptr(), ndl.len()) },
                    unsafe { portable::memmem(src.as_ptr(), 33, ndl.as_ptr(), ndl.len()) }
                );
                check_tier("memmem");

                // 9. strlen
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strlen(src.as_ptr()) },
                    unsafe { portable::strlen(src.as_ptr()) }
                );
                check_tier("strlen");

                // 10. strnlen
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strnlen(src.as_ptr(), 20) },
                    unsafe { portable::strnlen(src.as_ptr(), 20) }
                );
                check_tier("strnlen");

                // 11. strchr
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strchr(src.as_ptr(), i32::from(b'X')) },
                    unsafe { portable::strchr(src.as_ptr(), i32::from(b'X')) }
                );
                check_tier("strchr");

                // 12. strchrnul (`@tier2` stub)
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strchrnul(src.as_ptr(), i32::from(b'!')) },
                    unsafe { portable::strchrnul(src.as_ptr(), i32::from(b'!')) }
                );
                check_tier("strchrnul");

                // 13. strrchr
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strrchr(src.as_ptr(), i32::from(b'_')) },
                    unsafe { portable::strrchr(src.as_ptr(), i32::from(b'_')) }
                );
                check_tier("strrchr");

                // 14. strstr
                let ndl_c = b"abcdef\0";
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strstr(src.as_ptr(), ndl_c.as_ptr()) },
                    unsafe { portable::strstr(src.as_ptr(), ndl_c.as_ptr()) }
                );
                check_tier("strstr");

                // 15. strcmp
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strcmp(src.as_ptr(), other.as_ptr()) }.signum(),
                    unsafe { portable::strcmp(src.as_ptr(), other.as_ptr()) }.signum()
                );
                check_tier("strcmp");

                // 16. strncmp
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strncmp(src.as_ptr(), other.as_ptr(), 30) }.signum(),
                    unsafe { portable::strncmp(src.as_ptr(), other.as_ptr(), 30) }.signum()
                );
                check_tier("strncmp");

                // 17. strcpy
                dst.fill(0xA5);
                ref_dst.fill(0xA5);
                prep();
                let r = unsafe { super::dispatch::strcpy(dst.as_mut_ptr(), src.as_ptr()) };
                let e = unsafe { portable::strcpy(ref_dst.as_mut_ptr(), src.as_ptr()) };
                assert_eq!(r.addr() - dst.as_ptr().addr(), e.addr() - ref_dst.as_ptr().addr());
                assert_eq!(dst, ref_dst);
                check_tier("strcpy");

                // 18. stpcpy
                dst.fill(0xA5);
                ref_dst.fill(0xA5);
                prep();
                let r = unsafe { super::dispatch::stpcpy(dst.as_mut_ptr(), src.as_ptr()) };
                let e = unsafe { portable::stpcpy(ref_dst.as_mut_ptr(), src.as_ptr()) };
                assert_eq!(r.addr() - dst.as_ptr().addr(), e.addr() - ref_dst.as_ptr().addr());
                assert_eq!(dst, ref_dst);
                check_tier("stpcpy");

                // 19. strncpy
                dst.fill(0xA5);
                ref_dst.fill(0xA5);
                prep();
                let r = unsafe { super::dispatch::strncpy(dst.as_mut_ptr(), src.as_ptr(), 45) };
                let e = unsafe { portable::strncpy(ref_dst.as_mut_ptr(), src.as_ptr(), 45) };
                assert_eq!(r.addr() - dst.as_ptr().addr(), e.addr() - ref_dst.as_ptr().addr());
                assert_eq!(dst, ref_dst);
                check_tier("strncpy");

                // 20. stpncpy
                dst.fill(0xA5);
                ref_dst.fill(0xA5);
                prep();
                let r = unsafe { super::dispatch::stpncpy(dst.as_mut_ptr(), src.as_ptr(), 45) };
                let e = unsafe { portable::stpncpy(ref_dst.as_mut_ptr(), src.as_ptr(), 45) };
                assert_eq!(r.addr() - dst.as_ptr().addr(), e.addr() - ref_dst.as_ptr().addr());
                assert_eq!(dst, ref_dst);
                check_tier("stpncpy");

                // 21. strspn
                let accept = b"helo_wrd\0";
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strspn(src.as_ptr(), accept.as_ptr()) },
                    unsafe { portable::strspn(src.as_ptr(), accept.as_ptr()) }
                );
                check_tier("strspn");

                // 22. strcspn
                let reject = b"XYZ\0";
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strcspn(src.as_ptr(), reject.as_ptr()) },
                    unsafe { portable::strcspn(src.as_ptr(), reject.as_ptr()) }
                );
                check_tier("strcspn");

                // 23. strpbrk
                prep();
                assert_eq!(
                    unsafe { super::dispatch::strpbrk(src.as_ptr(), reject.as_ptr()) },
                    unsafe { portable::strpbrk(src.as_ptr(), reject.as_ptr()) }
                );
                check_tier("strpbrk");
            };

            // Cold-init path (`CPU_TIER == 0`) on all 23 stubs individually.
            check_all_23(true, real_tier);
            // Steady-state SSE2 (`-1`) path on all 23 stubs.
            check_all_23(false, -1);
            // Steady-state AVX2 (`1`) path on all 23 stubs (when host supports AVX2).
            if real_tier >= 1 {
                check_all_23(false, 1);
            }
            // Steady-state AVX-512 (`2`) path on all 23 stubs (when host supports AVX-512).
            if real_tier >= 2 {
                check_all_23(false, 2);
            }
        }
    }
}
