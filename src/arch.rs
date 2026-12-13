//! CPU feature selection.
//!
//! - **x86-64**: Builds that enable AVX2 at compile time
//!   (`-C target-cpu=x86-64-v3`, `-C target-cpu=native`, or
//!   `-C target-feature=+avx2`) call the AVX2 kernels directly, so they inline
//!   into callers with no dispatch. Generic x86-64 builds detect AVX2 once
//!   with CPUID/XGETBV and cache the answer in an atomic; CPUs without AVX2
//!   get an SSE2 fallback.
//! - **AArch64**: NEON (AdvSIMD) is part of the AArch64 baseline, so NEON
//!   kernels are compiled directly with zero runtime dispatch.

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("faststrings currently supports x86_64 and aarch64 only");
#[cfg(not(target_endian = "little"))]
compile_error!("faststrings requires a little-endian target");
#[cfg(not(target_pointer_width = "64"))]
compile_error!("faststrings requires a 64-bit target");
#[cfg(all(target_arch = "x86_64", not(target_feature = "sse2")))]
compile_error!("faststrings needs SSE2 (part of the x86-64 baseline)");
#[cfg(all(target_arch = "aarch64", not(target_feature = "neon")))]
compile_error!("faststrings needs NEON (part of the aarch64 baseline)");

// `--cfg faststrings_force_sse2` (in RUSTFLAGS) disables the AVX2 kernels on
// x86_64 so the SSE2 fallback can be tested on AVX2 machines.

#[cfg(all(
    target_arch = "x86_64",
    not(target_feature = "avx2"),
    not(faststrings_force_sse2),
    not(miri)
))]
mod detect {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicI8, Ordering};

    const SSE2_ONLY: i8 = -1;
    const AVX2: i8 = 1;

    static STATE: AtomicI8 = AtomicI8::new(0);

    #[cold]
    #[inline(never)]
    fn probe() -> i8 {
        // `__cpuid` is a safe fn on newer toolchains, hence the allow.
        #[allow(unused_unsafe)]
        // SAFETY: CPUID is always available on x86_64.
        let (max_leaf, leaf1) = unsafe { (__cpuid(0).eax, __cpuid(1)) };
        let osxsave = leaf1.ecx & (1 << 27) != 0;
        let avx = leaf1.ecx & (1 << 28) != 0;
        if max_leaf >= 7 && osxsave && avx {
            // SAFETY: OSXSAVE is set, so XGETBV is supported.
            let xcr0 = unsafe { _xgetbv(0) };
            // The OS must save both XMM (bit 1) and YMM (bit 2) state.
            #[allow(unused_unsafe)]
            // SAFETY: CPUID leaf 7 exists (max_leaf >= 7).
            let leaf7 = unsafe { __cpuid_count(7, 0) };
            if xcr0 & 0b110 == 0b110 && leaf7.ebx & (1 << 5) != 0 {
                return AVX2;
            }
        }
        SSE2_ONLY
    }

    #[cold]
    #[inline(never)]
    fn has_avx2_slow() -> bool {
        let mut state = STATE.load(Ordering::Relaxed);
        if state == 0 {
            state = probe();
            STATE.store(state, Ordering::Relaxed);
        }
        state > 0
    }

    /// Cached run-time AVX2 check. Fast path is a single load + branch.
    #[inline(always)]
    pub(crate) fn has_avx2() -> bool {
        if STATE.load(Ordering::Relaxed) > 0 {
            true
        } else {
            has_avx2_slow()
        }
    }
}

/// Whether the AVX2 kernels may run on this CPU (`false` on non-x86_64).
#[inline(always)]
pub fn has_avx2() -> bool {
    #[cfg(any(
        not(target_arch = "x86_64"),
        faststrings_force_sse2,
        all(not(target_feature = "avx2"), miri)
    ))]
    {
        false
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(faststrings_force_sse2)
    ))]
    {
        true
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        not(faststrings_force_sse2),
        not(miri)
    ))]
    {
        detect::has_avx2()
    }
}

/// Calls `$avx2(args)` when AVX2 is usable and `$sse2(args)` otherwise.
///
/// Both callees are `unsafe fn`s with the same signature; `$avx2` must be
/// `#[target_feature(enable = "avx2")]`. With AVX2 enabled at compile time
/// `$sse2` is never referenced.
#[cfg(target_arch = "x86_64")]
macro_rules! dispatch {
    ($avx2:path, $sse2:path; $($arg:expr),* $(,)?) => {{
        #[cfg(all(target_feature = "avx2", not(faststrings_force_sse2)))]
        {
            // SAFETY: AVX2 is enabled for the whole build; the caller upholds
            // the kernel's pointer contract.
            unsafe { $avx2($($arg),*) }
        }
        #[cfg(any(not(target_feature = "avx2"), faststrings_force_sse2))]
        {
            if $crate::arch::has_avx2() {
                // SAFETY: AVX2 was detected at run time; the caller upholds
                // the kernel's pointer contract.
                unsafe { $avx2($($arg),*) }
            } else {
                // SAFETY: SSE2 is part of the x86-64 baseline.
                unsafe { $sse2($($arg),*) }
            }
        }
    }};
}

/// Defines `unsafe fn $name(args) -> ret` that runs the width-generic kernel
/// `$generic::<V>` with the platform's SIMD vector type (`__m256i`/`__m128i`
/// on x86_64, `uint8x16_t` on aarch64).
#[cfg(target_arch = "x86_64")]
macro_rules! simd_kernel {
    ($(
        $(#[$meta:meta])*
        $vis:vis unsafe fn $name:ident$(<$($lt:lifetime),*>)?($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $generic:ident;
    )*) => {$(
        $(#[$meta])*
        #[inline(always)]
        $vis unsafe fn $name$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn avx2$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
                // SAFETY: forwarded from the caller.
                unsafe { $generic::<core::arch::x86_64::__m256i>($($arg),*) }
            }
            #[cfg(any(not(target_feature = "avx2"), faststrings_force_sse2))]
            #[inline(never)]
            unsafe fn sse2$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
                // SAFETY: forwarded from the caller.
                unsafe { $generic::<core::arch::x86_64::__m128i>($($arg),*) }
            }
            $crate::arch::dispatch!(avx2, sse2; $($arg),*)
        }
    )*};
}

/// Defines `unsafe fn $name(args) -> ret` running `$generic::<uint8x16_t>`
/// directly on AArch64 NEON (no runtime dispatch).
#[cfg(target_arch = "aarch64")]
macro_rules! simd_kernel {
    ($(
        $(#[$meta:meta])*
        $vis:vis unsafe fn $name:ident$(<$($lt:lifetime),*>)?($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $generic:ident;
    )*) => {$(
        $(#[$meta])*
        #[inline(always)]
        $vis unsafe fn $name$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
            // SAFETY: forwarded from the caller.
            unsafe { $generic::<core::arch::aarch64::uint8x16_t>($($arg),*) }
        }
    )*};
}

/// Defines a safe `fn $name(args) -> ret` whose whole body, `$generic::<V>`,
/// is instantiated for the platform's SIMD vector type(s).
#[cfg(target_arch = "x86_64")]
macro_rules! simd_api {
    ($(
        $(#[$meta:meta])*
        $vis:vis fn $name:ident$(<$($lt:lifetime),*>)?($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $generic:ident;
    )*) => {$(
        $(#[$meta])*
        #[inline]
        $vis fn $name$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn avx2$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
                $generic::<core::arch::x86_64::__m256i>($($arg),*)
            }
            #[cfg(any(not(target_feature = "avx2"), faststrings_force_sse2))]
            #[inline(never)]
            unsafe fn sse2$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
                $generic::<core::arch::x86_64::__m128i>($($arg),*)
            }
            $crate::arch::dispatch!(avx2, sse2; $($arg),*)
        }
    )*};
}

/// Defines a safe `fn $name(args) -> ret` running `$generic::<uint8x16_t>`
/// directly on AArch64 NEON (no runtime dispatch).
#[cfg(target_arch = "aarch64")]
macro_rules! simd_api {
    ($(
        $(#[$meta:meta])*
        $vis:vis fn $name:ident$(<$($lt:lifetime),*>)?($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $generic:ident;
    )*) => {$(
        $(#[$meta])*
        #[inline]
        $vis fn $name$(<$($lt),*>)?($($arg: $ty),*) -> $ret {
            $generic::<core::arch::aarch64::uint8x16_t>($($arg),*)
        }
    )*};
}

/// Returns `p` unchanged, hiding that from the optimizer (the asm emits no
/// instructions). Kernels return their destination through this so callers
/// tail-call them instead of keeping the pointer alive across the call.
#[inline(always)]
pub(crate) fn opaque(p: *mut u8) -> *mut u8 {
    #[cfg(miri)]
    {
        p
    }
    #[cfg(not(miri))]
    {
        p.with_addr(opaque_usize(p.addr()))
    }
}

/// Returns `v` unchanged, hiding its value from the optimizer in an XMM
/// register (zero instructions, zero stack spill). Fill kernels store through
/// this so LLVM cannot recognize a store loop and lower it to libc `memset`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn opaque_m128(
    #[allow(unused_mut)] mut v: core::arch::x86_64::__m128i,
) -> core::arch::x86_64::__m128i {
    #[cfg(not(miri))]
    // SAFETY: empty asm hiding `v` in an XMM register.
    unsafe {
        core::arch::asm!(
            "/* {0} */",
            inout(xmm_reg) v,
            options(nomem, nostack, preserves_flags),
        );
    }
    v
}

/// Returns `v` unchanged, hiding its value from the optimizer in a YMM
/// register (zero instructions, zero stack spill).
///
/// # Safety
///
/// Must be called from a context with AVX enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
pub(crate) unsafe fn opaque_m256(
    #[allow(unused_mut)] mut v: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    #[cfg(not(miri))]
    // SAFETY: empty asm hiding `v` in a YMM register.
    unsafe {
        core::arch::asm!(
            "/* {0} */",
            inout(ymm_reg) v,
            options(nomem, nostack, preserves_flags),
        );
    }
    v
}

/// Returns `v` unchanged, hiding its value from the optimizer in a NEON V
/// register (zero instructions, zero stack spill). Fill kernels store through
/// this so LLVM cannot recognize a store loop and lower it to libc `memset`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn opaque_v128(
    #[allow(unused_mut)] mut v: core::arch::aarch64::uint8x16_t,
) -> core::arch::aarch64::uint8x16_t {
    #[cfg(not(miri))]
    // SAFETY: empty asm hiding `v` in a NEON vector register.
    unsafe {
        core::arch::asm!(
            "/* {0:q} */",
            inout(vreg) v,
            options(nomem, nostack, preserves_flags),
        );
    }
    v
}

/// Loads 16 bytes from `p + OFF` via a single `ldr q` instruction that LLVM
/// will not fuse into a 32-byte `ldp q, q`. On Apple Silicon / Arm64, an
/// unaligned `ldp q, q` straddling a 4 KiB/16 KiB page boundary incurs a large
/// hardware replay penalty, whereas individual `ldr q` loads avoid it.
///
/// # Safety
///
/// `p.add(OFF)` must be valid for reads of 16 bytes, and `OFF` must be a
/// multiple of 16 less than 65536.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn load_q_off<const OFF: usize>(p: *const u8) -> core::arch::aarch64::uint8x16_t {
    #[cfg(miri)]
    unsafe {
        core::arch::aarch64::vld1q_u8(p.add(OFF))
    }
    #[cfg(not(miri))]
    unsafe {
        let v: core::arch::aarch64::uint8x16_t;
        core::arch::asm!(
            "ldr {v:q}, [{p}, #{off}]",
            p = in(reg) p,
            off = const OFF,
            v = lateout(vreg) v,
            options(pure, readonly, nostack, preserves_flags),
        );
        v
    }
}

/// Marks the enclosing block as rarely taken *for code layout only*: the
/// block is moved out of line, so the path that skips it falls through
/// without a taken branch. (Stable stand-in for `core::hint::cold_path`.)
///
/// The AArch64 size-class ladders use this to control which class pays the
/// taken branch: on current cores every taken branch costs about a cycle of
/// front-end throughput, which is the whole budget of a short call.
#[cfg(target_arch = "aarch64")]
#[cold]
#[inline]
pub(crate) fn out_of_line() {}

/// Returns `x` unchanged, hiding its value from the optimizer (no
/// instructions). Scan loops pass their exit index through this before
/// re-reading the block that matched, so LLVM does not keep the loop's
/// vectors alive to reuse them.
#[inline(always)]
pub(crate) fn opaque_usize(#[allow(unused_mut)] mut x: usize) -> usize {
    #[cfg(not(miri))]
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

/// Returns `x` unchanged (no instructions) at a fixed point of the control
/// flow: unlike [`opaque_usize`] this barrier is not `pure`, so LLVM cannot
/// move it, or the load that feeds it, behind a branch. Branch-free selects
/// between loaded values use it to stay selects.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn pin(#[allow(unused_mut)] mut x: u64) -> u64 {
    #[cfg(not(miri))]
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) x, options(nomem, nostack, preserves_flags))
    };
    x
}

/// Prevents LLVM from lowering `vpmovmskb + test` on 32-bit lane masks into
/// `vtestps` (which crosses into the FP domain and cannot macro-fuse).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn opaque_u32(#[allow(unused_mut)] mut x: u32) -> u32 {
    #[cfg(not(miri))]
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0:e} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

#[cfg(target_arch = "x86_64")]
pub(crate) use dispatch;
pub(crate) use {simd_api, simd_kernel};
