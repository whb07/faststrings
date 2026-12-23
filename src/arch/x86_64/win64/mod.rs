//! Windows (Win64 ABI) entry points for the `x86_64` kernels.
//!
//! The kernels in [`super::avx512`], [`super::avx2`] and [`super::sse2`] use the System V register
//! convention. Win64 passes arguments in `rcx`, `rdx`, `r8`, `r9` instead, and lets a callee clobber
//! only `rax`, `rcx`, `rdx`, `r8..r11`, `xmm0..5`, `zmm16..31` and `k0..7`: `rdi`, `rsi` and
//! `xmm6..15` must be preserved. So here:
//!
//! - **Bridges** (`bridge!`) save what Win64 wants preserved, move the arguments and `call` the
//!   System V kernel. They work for any kernel but cost 1 to 2 ns per call on Zen 3, and 0.4 ns for
//!   the AVX-512 kernels on Emerald Rapids.
//! - **Native kernels** (one file each in [`avx2`] and [`avx512`]) handle the sizes most calls have
//!   without saving anything, and tail-jump to the bridge for the rest. `memmem`, `strspn`, `strcspn`
//!   and `strpbrk` have none.
//!
//! On the fleet benchmarks (39 workloads) the geometric mean against the MSVC CRT, and some of them in
//! ns, for AVX2 on a Ryzen 9 5950X (Windows 11) and AVX-512 on a Xeon 8581C VM (Windows Server 2025):
//!
//! | | AVX2, bridged -> native | AVX-512, bridged -> native |
//! |---|---|---|
//! | against the CRT | 2.33x -> 2.61x | 2.92x -> 3.17x |
//! | `memcpy` | 7.00 -> 5.79 | 7.29 -> 6.55 |
//! | `memset` | 6.43 -> 5.56 | 5.09 -> 4.71 |
//! | `memcmp` equal | 8.04 -> 6.24 | 6.36 -> 5.74 |
//! | `memchr` hit | 3.06 -> 2.03 | 2.63 -> 2.44 |
//! | `memccpy` hit | 7.52 -> 5.61 | 7.16 -> 6.67 |
//! | `strlen` | 8.95 -> 8.07 | 9.65 -> 9.03 |
//! | `strchr` hit | 3.15 -> 1.89 | 2.40 -> 1.95 |
//! | `strrchr` hit | 12.96 -> 10.81 | 9.55 -> 9.00 |
//! | `strstr` hit | 10.05 -> 8.11 | 10.55 -> 9.41 |
//! | `strcmp` equal | 14.66 -> 13.44 | 12.46 -> 12.27 |
//! | `strcpy` | 13.70 -> 11.74 | 12.52 -> 11.84 |
//! | `strncpy` pad | 14.12 -> 11.21 | 13.13 -> 12.76 |
//!
//! For comparison, the portable Rust fallback reaches 0.64x on the Ryzen, and the native AVX2 kernels
//! 2.86x on the Xeon.
//!
//! Every exported routine starts with the CPU check itself (`entry_asm!`): one never-taken branch
//! when the CPU has AVX2, cheaper than the jump stubs of `super::dispatch`. Every other CPU goes to the
//! [`avx512`] routine, whose own check (`entry_asm_avx512!`) sends those without AVX-512 on to the
//! probe or the SSE2 kernels. On the Xeon a build without any checks is 1% faster.
//!
//! # Rules that fail silently
//!
//! - The kernels are declared `extern "C"`, which on Windows is the wrong ABI for them. Never call
//!   one from Rust; only reach it through a bridge.
//! - A kernel that starts using another `xmm` register from 6 up needs its count in `saved_xmm`
//!   raised. `test_win64_callee_saved_registers` in `tests/correctness.rs` checks this.
//! - Code in [`avx512`] must not jump to a routine in [`avx2`]: the CPU check there sends it back, for
//!   ever. Jump to the bridge instead.
//! - Code that moves `rsp` or overwrites a preserved register needs unwind data (`.seh_*`), or an
//!   access violation inside it unwinds with garbage registers. Code that does neither is a leaf
//!   and needs none, which is why `.seh_proc` need not start at the entry. To only move `rsp`, use
//!   `stack_alloc!` and `stack_free!`. `test_win64_unwind_from_access_violation` checks this.

/// Defines `$name` as a bridge to the System V kernel `$kernel`, which uses `$xmm` callee-saved
/// vector registers (`xmm6` and up), tail calls to other kernels included. `$entry` is the macro that
/// starts the routine: `plain_asm`, or `entry_asm_avx512` for an exported routine.
macro_rules! bridge {
    ($entry:ident, $kernel:path, xmm = $xmm:expr, $(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
        $(#[$meta])*
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
            $entry!(
                $name;
                ".seh_proc {this}",
                "push rdi",
                ".seh_pushreg rdi",
                "push rsi",
                ".seh_pushreg rsi",
                "sub rsp, 8 + 16 * {xmm}",
                ".seh_stackalloc 8 + 16 * {xmm}",
                // `movaps`, not `vmovaps`: the SSE2 tier shares this, and the kernels have run
                // `vzeroupper` by the time the registers are restored.
                ".irp r, 6,7,8,9,10,11,12,13,14,15",
                ".if \\r < 6 + {xmm}",
                "movaps xmmword ptr [rsp + 16 * \\r - 96], xmm\\r",
                ".seh_savexmm xmm\\r, 16 * \\r - 96",
                ".endif",
                ".endr",
                ".seh_endprologue",
                "mov rdi, rcx",
                "mov rsi, rdx",
                "mov rdx, r8",
                "mov rcx, r9",
                "call {kernel}",
                ".irp r, 6,7,8,9,10,11,12,13,14,15",
                ".if \\r < 6 + {xmm}",
                "movaps xmm\\r, xmmword ptr [rsp + 16 * \\r - 96]",
                ".endif",
                ".endr",
                "add rsp, 8 + 16 * {xmm}",
                "pop rsi",
                "pop rdi",
                "ret",
                ".seh_endproc",
                kernel_section_align!(),
                this = sym $name,
                kernel = sym $kernel,
                xmm = const $xmm,
            )
        }
    };
}

/// `naked_asm!` for a routine that needs no CPU check.
macro_rules! plain_asm {
    ($name:ident; $($body:tt)*) => { core::arch::naked_asm!("endbr64", $($body)*) };
}

cfg_x86_tier! {
    generic =>
    /// `naked_asm!` for the exported routine `$name`, which runs only on CPUs of tier `1`: starts with
    /// `endbr64` and a check of the cached CPU tier that sends every other CPU to `avx512::$name`.
    macro_rules! entry_asm {
        ($name:ident; $($body:tt)*) => {
            core::arch::naked_asm!(
                "endbr64",
                "cmp byte ptr [rip + {cpu_tier}], 1",
                "jne {avx512}",
                $($body)*
                cpu_tier = sym $crate::arch::backend::win64::CPU_TIER,
                avx512 = sym $crate::arch::backend::win64::avx512::$name,
            )
        };
    }
    /// `naked_asm!` for the AVX-512 version of the exported routine `$name`. Only `entry_asm!` may jump
    /// here: it needs the flags of `cmp CPU_TIER, 1`, which are "less" for every tier except `2`.
    macro_rules! entry_asm_avx512 {
        ($name:ident; $($body:tt)*) => {
            core::arch::naked_asm!(
                "endbr64",
                "jl {cold}",
                $($body)*
                cold = sym $crate::arch::backend::win64::cold::$name,
            )
        };
    }
}
cfg_x86_tier! {
    avx2_only =>
    macro_rules! entry_asm {
        ($name:ident; $($body:tt)*) => { core::arch::naked_asm!("endbr64", $($body)*) };
    }
}
cfg_x86_tier! {
    avx512 =>
    macro_rules! entry_asm {
        ($name:ident; $($body:tt)*) => { core::arch::naked_asm!("endbr64", $($body)*) };
    }
    macro_rules! entry_asm_avx512 {
        ($name:ident; $($body:tt)*) => { core::arch::naked_asm!("endbr64", $($body)*) };
    }
}

/// `eax` = the larger page offset of `rcx` and `rdx`.
#[cfg(not(faststrings_force_sse2))]
macro_rules! max_page_offset {
    ($tmp:literal) => {
        concat!(
            "mov eax, ecx\n",
            "mov ", $tmp, ", edx\n",
            "and eax, 0xfff\n",
            "and ", $tmp, ", 0xfff\n",
            "cmp eax, ", $tmp, "\n",
            "cmovb eax, ", $tmp, "\n",
        )
    };
}

/// Expands `$define` like `routines!`, for the routines without a native kernel in any tier.
#[cfg(not(faststrings_force_sse2))]
macro_rules! bridged_routines {
    ($define:ident) => {
        $define!(#[must_use] memmem(_haystack: *const u8, _hlen: usize, _needle: *const u8, _nlen: usize) -> *const u8);
        $define!(#[must_use] strspn(_s: *const u8, _accept: *const u8) -> usize);
        $define!(#[must_use] strcspn(_s: *const u8, _reject: *const u8) -> usize);
        $define!(#[must_use] strpbrk(_s: *const u8, _accept: *const u8) -> *const u8);
    };
}

cfg_x86_tier! { mod_avx2 => pub(super) mod avx2; }
cfg_x86_tier! { has_avx512 => pub(super) mod avx512; }

// The exported routines: those for AVX2 unless the build rules it in or out. In a generic build they
// check the CPU and jump to the others.
cfg_x86_tier! { generic => pub use avx2::*; }
cfg_x86_tier! { avx2_only => pub use avx2::*; }
cfg_x86_tier! { avx512 => pub use avx512::*; }
#[cfg(faststrings_force_sse2)]
pub use sse2::*;

cfg_x86_tier! {
    has_sse2 =>
    /// Bridges to the SSE2 kernels.
    pub(super) mod sse2 {
        const fn saved_xmm(name: &str) -> usize {
            match name.as_bytes() {
                b"memmove" => 3,
                _ => 0,
            }
        }

        macro_rules! define {
            ($(#[$meta:meta])* $name:ident $($sig:tt)+) => {
                bridge! {
                    plain_asm, super::super::sse2::$name, xmm = saved_xmm(stringify!($name)),
                    $(#[$meta])* $name $($sig)+
                }
            };
        }
        routines!(define);
    }
}

cfg_x86_tier! {
    generic =>
    /// `0` = not probed yet, else the tier from [`super::cpu::probe_cpu_tier`].
    static CPU_TIER: core::sync::atomic::AtomicI8 = core::sync::atomic::AtomicI8::new(0);

    #[cfg(test)]
    pub(super) fn set_tier(tier: i8) {
        CPU_TIER.store(tier, core::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(test)]
    pub(super) fn tier() -> i8 {
        CPU_TIER.load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Where the entry checks of a routine lead when `CPU_TIER` is neither `1` nor `2`.
    mod cold {
        use core::arch::naked_asm;

        use super::super::cpu::probe_cpu_tier;
        use super::CPU_TIER;

        macro_rules! define {
            ($(#[$meta:meta])* $name:ident $($sig:tt)+) => {
                /// Entered with the arguments of `$name` and the flags of `cmp CPU_TIER, 1`: below
                /// (unsigned) only if it is `0`.
                #[unsafe(naked)]
                pub unsafe extern "C" fn $name() {
                    naked_asm!(
                        "endbr64",
                        "jae {sse2}",
                        "lea r11, [rip + {entry}]",
                        "jmp {probe}",
                        sse2 = sym super::sse2::$name,
                        entry = sym super::$name,
                        probe = sym probe_and_retry,
                    )
                }
            };
        }
        routines!(define);

        /// Detects and caches the CPU tier, then restarts the routine at `r11` with its arguments.
        #[unsafe(naked)]
        unsafe extern "C" fn probe_and_retry() {
            naked_asm!(
                "endbr64",
                stack_alloc!("sub rsp, 40", 40),
                "mov qword ptr [rsp], rcx",
                "mov qword ptr [rsp + 8], rdx",
                "mov qword ptr [rsp + 16], r8",
                "mov qword ptr [rsp + 24], r9",
                "call {probe}",
                "mov byte ptr [rip + {cpu_tier}], al",
                "mov rcx, qword ptr [rsp]",
                "mov rdx, qword ptr [rsp + 8]",
                "mov r8, qword ptr [rsp + 16]",
                "mov r9, qword ptr [rsp + 24]",
                stack_free!("add rsp, 40"),
                "jmp r11",
                probe = sym probe_cpu_tier,
                cpu_tier = sym CPU_TIER,
            )
        }
    }
}

/// The Two-Way fallbacks for the System V kernels that tail-call them: the inverse of `bridge!`. In
/// assembly, because a Rust `extern "sysv64"` wrapper that inlined them would be free to clobber
/// `xmm` registers the bridge did not save.
pub(super) mod twoway {
    macro_rules! callout {
        ($name:ident) => {
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name() {
                core::arch::naked_asm!(
                    "endbr64",
                    stack_alloc!("sub rsp, 40", 40),
                    "mov r9, rcx",
                    "mov r8, rdx",
                    "mov rdx, rsi",
                    "mov rcx, rdi",
                    "call {target}",
                    stack_free!("add rsp, 40"),
                    "ret",
                    target = sym crate::twoway::$name,
                )
            }
        };
    }
    callout!(memmem_twoway);
    callout!(strstr_twoway);
}
