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

#[cfg(all(not(target_feature = "avx2"), not(faststrings_force_sse2)))]
mod detect {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    use core::sync::atomic::{AtomicU8, Ordering};

    const INIT: u8 = 1 << 0;
    const AVX2: u8 = 1 << 1;

    #[cold]
    #[inline(never)]
    fn probe() -> u8 {
        let mut flags = INIT;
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
                flags |= AVX2;
            }
        }
        flags
    }

    /// Cached run-time AVX2 check. Racing first calls just probe twice.
    #[inline(always)]
    pub(crate) fn has_avx2() -> bool {
        static STATE: AtomicU8 = AtomicU8::new(0);
        let mut state = STATE.load(Ordering::Relaxed);
        if state == 0 {
            state = probe();
            STATE.store(state, Ordering::Relaxed);
        }
        state & AVX2 != 0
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
    #[cfg(all(not(target_feature = "avx2"), not(faststrings_force_sse2)))]
    {
        detect::has_avx2()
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
        $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $generic:ident;
    )*) => {$(
        $(#[$meta])*
        #[inline]
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn avx2($($arg: $ty),*) -> $ret {
                $generic::<core::arch::x86_64::__m256i>($($arg),*)
            }
            #[cfg(any(not(target_feature = "avx2"), faststrings_force_sse2))]
            #[inline(never)]
            unsafe fn sse2($($arg: $ty),*) -> $ret {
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
    let mut addr = p.addr();
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) addr, options(pure, nomem, nostack, preserves_flags));
    }
    p.with_addr(addr)
}

/// Returns `v` unchanged, hiding its value from the optimizer (no
/// instructions). Fill kernels store through this so LLVM cannot recognize
/// a store loop of a known byte pattern and replace it with a call to the
/// system `memset`.
#[inline(always)]
pub(crate) fn opaque_vec<T: Copy>(mut v: T) -> T {
    // SAFETY: the asm is empty; it only claims to read and modify `v`, which
    // lives on the stack or in a register.
    unsafe {
        core::arch::asm!("/* {0} */", in(reg) &raw mut v, options(nostack, preserves_flags));
    }
    v
}

/// Returns `x` unchanged, hiding its value from the optimizer (no
/// instructions). Scan loops pass their exit index through this before
/// re-reading the block that matched, so LLVM does not keep the loop's
/// vectors alive to reuse them (which would stop it folding the loads into
/// the compare instructions).
#[inline(always)]
pub(crate) fn opaque_usize(mut x: usize) -> usize {
    // SAFETY: the asm is empty.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

pub(crate) use {dispatch, simd_api, simd_kernel};
