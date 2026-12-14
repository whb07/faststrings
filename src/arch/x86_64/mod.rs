//! `x86_64` System V ABI straight-assembly implementations (AVX2 + SSE2 fallback).
//!
//! Dispatch strategy:
//! - When compiled with AVX2 enabled (`-C target-cpu=x86-64-v3` or `native`) and
//!   `not(faststrings_force_sse2)`: exports the AVX2 naked-assembly kernels directly
//!   with zero runtime dispatch overhead.
//! - When compiled with `--cfg faststrings_force_sse2`: exports the baseline SSE2
//!   naked-assembly kernels directly (used to verify the fallback path in CI/tests).
//! - Generic `x86_64` builds: detect AVX2 + OSXSAVE/XGETBV once via CPUID, cache the
//!   result in a relaxed `AtomicI8`, and dispatch via a 3-instruction `#[unsafe(naked)]`
//!   tail-jump stub (`endbr64; cmp byte ptr [rip + state], 0; jg avx2_fn`) with zero
//!   stack frame on the hot path and 32-byte section alignment so `jg` never straddles a
//!   32B/64B fetch boundary.

#[cfg(not(faststrings_force_sse2))]
mod avx2;

#[cfg(any(
    not(all(target_feature = "avx2", target_feature = "sse4.2")),
    faststrings_force_sse2
))]
mod sse2;

#[cfg(all(
    target_feature = "avx2",
    target_feature = "sse4.2",
    not(faststrings_force_sse2)
))]
use avx2 as backend;

#[cfg(faststrings_force_sse2)]
use sse2 as backend;

#[cfg(all(
    not(all(target_feature = "avx2", target_feature = "sse4.2")),
    not(faststrings_force_sse2)
))]
use dispatch as backend;

pub use backend::{
    memccpy, memchr, memcmp, memcpy, memmem, memmove, memrchr, memset, stpcpy, stpncpy, strchr,
    strchrnul, strcmp, strcpy, strcspn, strlen, strncmp, strncpy, strnlen, strpbrk, strrchr,
    strspn, strstr,
};

#[cfg(all(
    not(all(target_feature = "avx2", target_feature = "sse4.2")),
    not(faststrings_force_sse2)
))]
mod dispatch {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    use core::arch::{asm, naked_asm};
    use core::sync::atomic::{AtomicI8, Ordering};

    use super::{avx2, sse2};

    /// `0` = uninitialized, `1` = AVX2 + OS YMM state available, `-1` = SSE2 fallback.
    static AVX2_STATE: AtomicI8 = AtomicI8::new(0);

    #[cold]
    #[inline(never)]
    #[allow(unused_unsafe)]
    extern "C" fn detect_avx2() -> u8 {
        // ECX bit 20 = SSE4.2 (`vpcmpistri`), bit 27 = OSXSAVE, bit 28 = AVX.
        const SSE42_OSXSAVE_AVX: u32 = (1 << 20) | (1 << 27) | (1 << 28);
        const XCR0_SSE_AVX: u32 = 0x6;
        const AVX2_BIT: u32 = 1 << 5;

        let has = 'probe: {
            // SAFETY: CPUID is architecturally guaranteed on all x86_64 CPUs.
            if unsafe { __cpuid(0) }.eax < 7 {
                break 'probe false;
            }
            if (unsafe { __cpuid(1) }.ecx & SSE42_OSXSAVE_AVX) != SSE42_OSXSAVE_AVX {
                break 'probe false;
            }
            // XGETBV(0): verify OS saves XMM (bit 1) and YMM (bit 2) registers.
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
                break 'probe false;
            }
            // EBX bit 5 = AVX2.
            (unsafe { __cpuid_count(7, 0) }.ebx & AVX2_BIT) != 0
        };

        AVX2_STATE.store(if has { 1 } else { -1 }, Ordering::Relaxed);
        u8::from(has)
    }

    // Generates a 3-instruction zero-frame tail-jump dispatch stub with Intel CET
    // `endbr64` at +0. Trailing `.p2align 5` raises the function section alignment to
    // 32B without inserting padding before `endbr64`, keeping `endbr64; cmp; jg` (17B)
    // strictly inside a single 32B/64B fetch window. Pushing all three System V integer
    // argument registers on the cold one-time probe path keeps `rsp` 16-byte aligned.
    macro_rules! dispatch_stub {
        ($(#[$meta:meta])* $name:ident($a1:ident: $t1:ty, $a2:ident: $t2:ty, $a3:ident: $t3:ty, $a4:ident: $t4:ty) -> $ret:ty) => {
            $(#[$meta])*
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name($a1: $t1, $a2: $t2, $a3: $t3, $a4: $t4) -> $ret {
                naked_asm!(
                    "endbr64",
                    "cmp byte ptr [rip + {state}], 0",
                    "jg {avx2_fn}",
                    "jl {sse2_fn}",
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
                    "test al, al",
                    "jne {avx2_fn}",
                    "jmp {sse2_fn}",
                    ".p2align 5",
                    state = sym AVX2_STATE,
                    avx2_fn = sym avx2::$name,
                    sse2_fn = sym sse2::$name,
                    detect = sym detect_avx2,
                )
            }
        };
        ($(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
            $(#[$meta])*
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
                naked_asm!(
                    "endbr64",
                    "cmp byte ptr [rip + {state}], 0",
                    "jg {avx2_fn}",
                    "jl {sse2_fn}",
                    "push rdi",
                    "push rsi",
                    "push rdx",
                    "call {detect}",
                    "pop rdx",
                    "pop rsi",
                    "pop rdi",
                    "test al, al",
                    "jne {avx2_fn}",
                    "jmp {sse2_fn}",
                    ".p2align 5",
                    state = sym AVX2_STATE,
                    avx2_fn = sym avx2::$name,
                    sse2_fn = sym sse2::$name,
                    detect = sym detect_avx2,
                )
            }
        };
    }

    dispatch_stub!(memcpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(memccpy(_dst: *mut u8, _src: *const u8, _c: i32, _n: usize) -> *mut u8);
    dispatch_stub!(memmove(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8);
    dispatch_stub!(#[must_use] memcmp(_a: *const u8, _b: *const u8, _n: usize) -> i32);
    dispatch_stub!(#[must_use] memchr(_s: *const u8, _c: i32, _n: usize) -> *const u8);
    dispatch_stub!(#[must_use] memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8);
    dispatch_stub!(#[must_use] memmem(_haystack: *const u8, _hlen: usize, _needle: *const u8, _nlen: usize) -> *const u8);
    dispatch_stub!(#[must_use] strlen(_s: *const u8) -> usize);
    dispatch_stub!(#[must_use] strnlen(_s: *const u8, _maxlen: usize) -> usize);
    dispatch_stub!(#[must_use] strchr(_s: *const u8, _c: i32) -> *const u8);
    dispatch_stub!(#[must_use] strchrnul(_s: *const u8, _c: i32) -> *const u8);
    dispatch_stub!(#[must_use] strrchr(_s: *const u8, _c: i32) -> *const u8);
    dispatch_stub!(#[must_use] strstr(_haystack: *const u8, _needle: *const u8) -> *const u8);
    dispatch_stub!(#[must_use] strcmp(_a: *const u8, _b: *const u8) -> i32);
    dispatch_stub!(#[must_use] strncmp(_a: *const u8, _b: *const u8, _n: usize) -> i32);
    dispatch_stub!(strcpy(_dst: *mut u8, _src: *const u8) -> *mut u8);
    dispatch_stub!(stpcpy(_dst: *mut u8, _src: *const u8) -> *mut u8);
    dispatch_stub!(strncpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(stpncpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
    dispatch_stub!(#[must_use] strspn(_s: *const u8, _accept: *const u8) -> usize);
    dispatch_stub!(#[must_use] strcspn(_s: *const u8, _reject: *const u8) -> usize);
    dispatch_stub!(#[must_use] strpbrk(_s: *const u8, _accept: *const u8) -> *const u8);
}
