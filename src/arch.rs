//! CPU feature selection.
//!
//! Builds that enable AVX2 at compile time (`-C target-cpu=x86-64-v3`,
//! `-C target-cpu=native`, or `-C target-feature=+avx2`) call the AVX2
//! kernels directly, so they inline into callers with no dispatch.
//!
//! Generic x86-64 builds (what a downstream crate gets by default) detect
//! AVX2 once with CPUID/XGETBV and cache the answer in an atomic. Each public
//! entry point then costs one relaxed load and a predictable branch before
//! calling an out-of-line `#[target_feature(enable = "avx2")]` kernel. CPUs
//! without AVX2 get a plain SSE2 kernel (SSE2 is part of the x86-64
//! baseline). That path exists for correctness only and is not tuned.

#[cfg(not(target_arch = "x86_64"))]
compile_error!("faststrings currently supports x86_64 only");
#[cfg(all(target_arch = "x86_64", not(target_feature = "sse2")))]
compile_error!("faststrings needs SSE2 (part of the x86-64 baseline)");

// `--cfg faststrings_force_sse2` (in RUSTFLAGS) disables the AVX2 kernels so
// the SSE2 fallback can be tested on AVX2 machines.

#[cfg(all(not(target_feature = "avx2"), not(faststrings_force_sse2), not(miri)))]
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

/// Whether the AVX2 kernels may run on this CPU.
#[inline(always)]
pub fn has_avx2() -> bool {
    #[cfg(faststrings_force_sse2)]
    {
        false
    }
    #[cfg(all(target_feature = "avx2", not(faststrings_force_sse2)))]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), not(faststrings_force_sse2), not(miri)))]
    {
        detect::has_avx2()
    }
    #[cfg(all(not(target_feature = "avx2"), not(faststrings_force_sse2), miri))]
    {
        false
    }
}

/// Calls `$avx2(args)` when AVX2 is usable and `$sse2(args)` otherwise.
///
/// Both callees are `unsafe fn`s with the same signature; `$avx2` must be
/// `#[target_feature(enable = "avx2")]`. With AVX2 enabled at compile time
/// `$sse2` is never referenced.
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
/// `$generic::<V>` with `V = __m256i` (AVX2) or `V = __m128i` (SSE2).
///
/// The AVX2 instantiation is a `#[target_feature(enable = "avx2")]` function,
/// so every vector operation inside it inlines; generic builds pick it at run
/// time through [`dispatch!`].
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

/// Defines a safe `fn $name(args) -> ret` whose whole body, `$generic::<V>`,
/// is instantiated for AVX2 (`__m256i`) and SSE2 (`__m128i`) and picked once
/// per call (the same role glibc's IFUNC plays).
///
/// The AVX2 instance is compiled with AVX2 enabled throughout, so every
/// kernel it reaches, including memcpy and small-size paths, inlines into it.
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

/// Returns `x` unchanged, hiding its value from the optimizer (no
/// instructions). Scan loops pass their exit index through this before
/// re-reading the block that matched, so LLVM does not keep the loop's
/// vectors alive to reuse them (which would stop it folding the loads into
/// the compare instructions).
#[inline(always)]
pub(crate) fn opaque_usize(#[allow(unused_mut)] mut x: usize) -> usize {
    #[cfg(not(miri))]
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

/// Prevents LLVM from lowering `vpmovmskb + test` on 32-bit lane masks into
/// `vtestps` (which crosses into the FP domain and cannot macro-fuse).
#[inline(always)]
pub(crate) fn opaque_u32(#[allow(unused_mut)] mut x: u32) -> u32 {
    #[cfg(not(miri))]
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0:e} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

pub(crate) use {dispatch, simd_api, simd_kernel};
