//! `x86_64` straight-assembly implementations (AVX-512 + AVX2 + SSE2 fallback).
//!
//! The kernels use the System V ABI. On Windows, `win64` puts its own entry points in front of them
//! and replaces the dispatch below.
//!
//! Dispatch strategy elsewhere:
//! - When compiled with AVX-512 (`-C target-cpu=x86-64-v4` or `native`) and
//!   `not(faststrings_force_sse2)`: exports all 23 AVX-512 kernels directly with zero
//!   runtime dispatch overhead.
//! - When compiled with AVX2 + SSE4.2 + BMI1 + LZCNT (`-C target-cpu=x86-64-v3`) without
//!   compile-time AVX-512 and `not(faststrings_force_sse2)`: exports the AVX2 naked-assembly
//!   kernels directly with zero runtime dispatch overhead.
//! - When compiled with `--cfg faststrings_force_sse2`: exports the baseline SSE2
//!   naked-assembly kernels directly (used to test the fallback path).
//! - Generic `x86_64` builds: detect AVX-512 (`x86-64-v4`) and AVX2 + SSE4.2 + BMI1 + LZCNT (with
//!   OSXSAVE/XGETBV) once via CPUID and cache the tier in a byte (`2` = AVX-512, `1` = AVX2,
//!   `-1` = SSE2):
//!   - Linux with glibc: every routine is an ELF IFUNC, bound to its kernel once by the loader, so
//!     calls carry no dispatch cost.
//!   - Elsewhere (musl has no IFUNC support), or with `--cfg faststrings_force_stubs`: every routine
//!     is a zero-frame `#[unsafe(naked)]` tail-jump stub (one byte compare plus up to three
//!     conditional jumps).

// Centralize native `target_feature` tier predicates so compile-time gating tracks `rustc`'s
// actual enabled features (including `cargo rustc -- -C target-feature=...` and non-Cargo builds).
// Tiers are cumulative: the first list is the AVX2 tier, the second what the AVX-512 tier
// (`x86-64-v4`) adds to it. Each list is spelled once here and threaded through the `@arm` rules;
// `cpu::probe_cpu_tier` checks the same two sets at run time.
macro_rules! cfg_x86_tier {
    ($tier:ident => $($item:item)*) => {
        cfg_x86_tier!(@arm $tier (
            target_feature = "avx2",
            target_feature = "sse4.2",
            target_feature = "bmi1",
            target_feature = "lzcnt"
        ) (
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            target_feature = "avx512dq",
            target_feature = "bmi2"
        ) $($item)*);
    };
    (@arm mod_avx2 $avx2:tt $avx512:tt $($item:item)*) => {
        $(
            #[cfg(not(faststrings_force_sse2))]
            #[cfg_attr(all(not(test), all $avx2, all $avx512), allow(dead_code, unused_imports))]
            $item
        )*
    };
    (@arm avx512 $avx2:tt $avx512:tt $($item:item)*) => {
        $(#[cfg(all(not(faststrings_force_sse2), all $avx2, all $avx512))] $item)*
    };
    (@arm avx2_only $avx2:tt $avx512:tt $($item:item)*) => {
        $(
            #[cfg(all(not(faststrings_force_sse2), all $avx2, not(all $avx512)))]
            $item
        )*
    };
    (@arm generic $avx2:tt $avx512:tt $($item:item)*) => {
        $(
            #[cfg(all(
                not(faststrings_force_sse2),
                not(all $avx2),
            ))]
            $item
        )*
    };
    (@arm has_avx512 $avx2:tt $avx512:tt $($item:item)*) => {
        $(
            #[cfg(all(
                not(faststrings_force_sse2),
                any(not(all $avx2), all $avx512),
            ))]
            $item
        )*
    };
    // Builds that generate entry points from `routines!`: run-time dispatch, and all of Windows.
    (@arm uses_routines $avx2:tt $avx512:tt $($item:item)*) => {
        $(
            #[cfg(any(
                windows,
                all(not(faststrings_force_sse2), not(all $avx2)),
            ))]
            $item
        )*
    };
    (@arm has_sse2 $avx2:tt $avx512:tt $($item:item)*) => {
        $(
            #[cfg(any(
                faststrings_force_sse2,
                not(all $avx2),
            ))]
            $item
        )*
    };
}

/// Assembly text that only Windows builds get.
#[cfg(windows)]
macro_rules! windows_only { ($($directive:literal),+) => { concat!($($directive),+) }; }
#[cfg(not(windows))]
macro_rules! windows_only { ($($directive:literal),+) => { "" }; }

/// Cold one-time non-temporal threshold initialization shared by every AVX2 / AVX-512 kernel
/// with an NT path (its label `79:`, reached when the cached threshold still reads `0`).
///
/// Saves the three live registers `save` (three pushes also re-align the stack to 16B for the
/// call), calls `{init_nt}` (the kernel supplies `init_nt = sym cache::init_nt_thresholds`),
/// restores them, re-materializes what the Rust call may have clobbered (`reload`: the return
/// value in `rax`, broadcast vectors), then jumps back to the kernel's own threshold check at
/// `retry`, which now reads a non-zero threshold and takes the temporal or NT path exactly as a
/// warm call would. Clobbers `rcx` and every caller-saved vector register.
#[cfg(not(faststrings_force_sse2))]
macro_rules! nt_cold_init {
    (save = [$a:literal, $b:literal, $c:literal], reload = $reload:expr, retry = $retry:literal $(,)?) => {
        concat!(
            "push ", $a, "\n",
            "push ", $b, "\n",
            "push ", $c, "\n",
            windows_only!("sub rsp, 32\n"), // the home space a Win64 callee may write to
            "call {init_nt}\n",
            windows_only!("add rsp, 32\n"),
            "pop ", $c, "\n",
            "pop ", $b, "\n",
            "pop ", $a, "\n",
            $reload,
            "jmp ", $retry, "\n",
        )
    };
}

/// Long-verify false-positive charge for the `strstr` kernels, which do not know `nlen`: adds
/// `DEBT_CHARGE + min(depth, deepest so far)` to the debt pointer `r11` (mismatch depth in `rcx`,
/// the deepest so far kept in vector register `deepest`; clobbers `rax`/`rcx`) and tail-calls
/// Two-Way at `90f` once the debt passes the scan position `rdi`. The excess over the running
/// maximum sums to at most `nlen`, so a deep near-match never hands off on its own and total work
/// stays `O(n + m)` (see [`crate::twoway::DEBT_SLACK`]). `skip` is a free local label.
#[cfg(not(faststrings_force_sse2))]
macro_rules! strstr_charge_depth {
    (deepest = $reg:literal, skip = $skip:literal $(,)?) => {
        concat!(
            "vmovq rax, ", $reg, "\n",
            "cmp rcx, rax\n",
            "jbe ", $skip, "f\n",
            "vmovq ", $reg, ", rcx\n",
            "mov rcx, rax\n",
            $skip, ":\n",
            "lea r11, [r11 + rcx + {charge}]\n",
            "cmp rdi, r11\n",
            "js 90f\n",
        )
    };
}

/// The instruction `$move` by which a kernel lowers `rsp` by `$bytes`; [`stack_free!`] raises it
/// again. On Windows the code from one to the other gets unwind data: without it, an access violation
/// there (a bad string pointer) could not be unwound. Everything else in a kernel is a leaf and needs
/// none. `nt_cold_init!` does without: it runs once and touches no caller memory.
macro_rules! stack_alloc {
    ($move:literal, $bytes:literal) => {
        concat!(
            // `.seh_proc` wants a symbol but does not use it on x86-64.
            windows_only!(".seh_proc .Lkernel_stack\n"),
            $move,
            "\n",
            windows_only!(".seh_stackalloc ", $bytes, "\n.seh_endprologue\n"),
        )
    };
}
macro_rules! stack_free {
    ($move:literal) => {
        concat!($move, "\n", windows_only!(".seh_endproc\n"))
    };
}
cfg_x86_tier! {
uses_routines =>
/// Expands `$define` once per exported routine, with `$arg;` in front of its signature if given.
macro_rules! routines {
    ($define:ident $(, $arg:path)?) => {
        $define!($($arg;)? memcpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
        $define!($($arg;)? memccpy(_dst: *mut u8, _src: *const u8, _c: i32, _n: usize) -> *mut u8);
        $define!($($arg;)? memmove(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
        $define!($($arg;)? memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8);
        $define!($($arg;)? #[must_use] memcmp(_a: *const u8, _b: *const u8, _n: usize) -> i32);
        $define!($($arg;)? #[must_use] memchr(_s: *const u8, _c: i32, _n: usize) -> *const u8);
        $define!($($arg;)? #[must_use] memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8);
        $define!($($arg;)? #[must_use] memmem(_haystack: *const u8, _hlen: usize, _needle: *const u8, _nlen: usize) -> *const u8);
        $define!($($arg;)? #[must_use] strlen(_s: *const u8) -> usize);
        $define!($($arg;)? #[must_use] strnlen(_s: *const u8, _maxlen: usize) -> usize);
        $define!($($arg;)? #[must_use] strchr(_s: *const u8, _c: i32) -> *const u8);
        $define!($($arg;)? #[must_use] strchrnul(_s: *const u8, _c: i32) -> *const u8);
        $define!($($arg;)? #[must_use] strrchr(_s: *const u8, _c: i32) -> *const u8);
        $define!($($arg;)? #[must_use] strstr(_haystack: *const u8, _needle: *const u8) -> *const u8);
        $define!($($arg;)? #[must_use] strcmp(_a: *const u8, _b: *const u8) -> i32);
        $define!($($arg;)? #[must_use] strncmp(_a: *const u8, _b: *const u8, _n: usize) -> i32);
        $define!($($arg;)? strcpy(_dst: *mut u8, _src: *const u8) -> *mut u8);
        $define!($($arg;)? stpcpy(_dst: *mut u8, _src: *const u8) -> *mut u8);
        $define!($($arg;)? strncpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
        $define!($($arg;)? stpncpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8);
        $define!($($arg;)? #[must_use] strspn(_s: *const u8, _accept: *const u8) -> usize);
        $define!($($arg;)? #[must_use] strcspn(_s: *const u8, _reject: *const u8) -> usize);
        $define!($($arg;)? #[must_use] strpbrk(_s: *const u8, _accept: *const u8) -> *const u8);
    };
}
}

cfg_x86_tier! { mod_avx2 => mod avx2; }
cfg_x86_tier! { has_avx512 => #[macro_use] mod avx512; }
cfg_x86_tier! { has_sse2 => mod sse2; }
#[cfg(windows)]
mod win64;

/// The Two-Way fallbacks, callable with System V registers from the kernels.
#[cfg(not(windows))]
use crate::twoway;
#[cfg(windows)]
use win64::twoway;

#[cfg(not(faststrings_force_sse2))]
mod cache {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    use core::sync::atomic::{AtomicUsize, Ordering};

    /// Minimum floor (512 KiB) so NT stores never activate on L1/L2-resident buffers even if
    /// CPUID reports a tiny or virtualized cache size.
    pub(super) const MIN_THRESHOLD: usize = 512 * 1024;
    /// Upper clamp (1 GiB) against malformed hypervisor CPUID values.
    pub(super) const MAX_THRESHOLD: usize = 1024 * 1024 * 1024;
    /// Fallback `memset` NT threshold if CPUID reports neither L3 nor L2 size (16 MiB).
    const DEFAULT_MEMSET_THRESHOLD: usize = 16 * 1024 * 1024;
    /// Fallback `memcpy` NT threshold if CPUID reports neither L3 nor L2 size (8 MiB).
    const DEFAULT_MEMCPY_THRESHOLD: usize = 8 * 1024 * 1024;

    /// Upper limits for Intel CPUs with AVX-512 on Windows, see [`compute_nt_thresholds`].
    const WINDOWS_MEMSET_CAP: usize = 32 * 1024 * 1024;
    const WINDOWS_MEMCPY_CAP: usize = 2 * 1024 * 1024;

    /// Non-temporal store threshold (in bytes) for `memset` and `strncpy`/`stpncpy` zero-pad.
    /// `0` means uninitialized (lazy-probed once on the first large call).
    pub(super) static NT_MEMSET_THRESHOLD: AtomicUsize = AtomicUsize::new(0);

    /// Non-temporal store threshold (in bytes) for `memcpy` and disjoint `memmove`.
    /// `0` means uninitialized (lazy-probed once on the first large call).
    pub(super) static NT_MEMCPY_THRESHOLD: AtomicUsize = AtomicUsize::new(0);

    /// Enumerates Intel deterministic cache leaf `0x04` or AMD extended topology leaf
    /// `0x8000_001D` to return `(l2_bytes, l3_bytes)` for the largest data/unified cache at
    /// levels 2 and 3.
    #[cold]
    #[inline(never)]
    #[allow(unused_unsafe)]
    fn probe_deterministic_caches(leaf: u32) -> (usize, usize) {
        let mut l2: usize = 0;
        let mut l3: usize = 0;
        // Cap subleaves at 32 so a broken hypervisor can never cause an unbounded loop.
        for subleaf in 0..32u32 {
            // SAFETY: Caller verified `leaf` is within the supported CPUID range.
            let res = unsafe { __cpuid_count(leaf, subleaf) };
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            // Only data (1) or unified (3) caches; skip instruction caches (2).
            if cache_type != 1 && cache_type != 3 {
                continue;
            }
            let level = (res.eax >> 5) & 0x07;
            let line_size = ((res.ebx & 0x0FFF) as usize) + 1;
            let partitions = (((res.ebx >> 12) & 0x03FF) as usize) + 1;
            let ways = (((res.ebx >> 22) & 0x03FF) as usize) + 1;
            let sets = (res.ecx as usize).saturating_add(1);
            let size = ways
                .saturating_mul(partitions)
                .saturating_mul(line_size)
                .saturating_mul(sets);
            match level {
                2 => l2 = l2.max(size),
                3 => l3 = l3.max(size),
                _ => {}
            }
        }
        (l2, l3)
    }

    /// Probes CPUID to compute `(nt_memset_threshold, nt_memcpy_threshold)`.
    ///
    /// Threshold policy (empirically validated on Intel Emerald Rapids and AMD Zen 4):
    /// - `memset` writes 1 stream: use `7/16 * L3` (with floor `max(512 KiB, 2 * L2)`), keeping
    ///   hot buffers under ~44% of L3 cache-resident while streaming `>= 1/2 * L3` buffers via NT
    ///   without thrashing a shared multi-core LLC.
    /// - `memcpy` / disjoint `memmove` streams 2 buffers (`src + dst = 2n`): use `3/8 * L3`
    ///   (with floor `max(512 KiB, L2)`).
    /// - When no L3 is reported, fall back to `4 * L2` / `2 * L2`, or `16 MiB` / `8 MiB`.
    /// - Windows on an Intel CPU with AVX-512: at most 32 MiB for `memset`, and 2 MiB (or the L2) for
    ///   `memcpy`, which is also where the MSVC CRT starts to stream. A VM sees the L3 of the whole
    ///   socket but shares it with others. Speed of non-temporal relative to temporal stores on a Xeon
    ///   8581C VM (260 MiB of L3), with the prefetches of `win64::avx512`:
    ///
    ///   | | just used | not cached | fresh pages |
    ///   |---|---|---|---|
    ///   | copy 4 MiB | 0.9x to 1.0x | 1.5x | 1.1x |
    ///   | copy 64 MiB | 1.4x | 1.7x | 1.1x |
    ///   | fill 4 MiB | 0.75x | 2.1x | 1.2x |
    ///   | fill 16 MiB | 0.6x | 2.1x | 1.25x |
    ///   | fill 64 MiB | 0.35x to 0.75x if still in the L3, else 2.8x | 2.1x | 1.25x |
    ///
    ///   "Fresh pages" is the first write to a new allocation. Copies of 2 to 16 MiB back and forth
    ///   between two buffers lose too, 0.7x to 0.9x, but still match the CRT. A 4 MiB limit for `memset`
    ///   would win on uncached fills of 4 to 32 MiB, but fills of cached buffers would then lose to the
    ///   CRT. Not measured on Linux or AMD.
    #[cold]
    #[inline(never)]
    #[allow(unused_unsafe)]
    fn compute_nt_thresholds() -> (usize, usize) {
        // SAFETY: CPUID is architecturally guaranteed on all x86_64 CPUs.
        let basic0 = unsafe { __cpuid(0) };
        let max_basic = basic0.eax;
        let is_amd_or_hygon = (basic0.ebx == u32::from_le_bytes(*b"Auth")
            && basic0.edx == u32::from_le_bytes(*b"enti")
            && basic0.ecx == u32::from_le_bytes(*b"cAMD"))
            || (basic0.ebx == u32::from_le_bytes(*b"Hygo")
                && basic0.edx == u32::from_le_bytes(*b"nGen")
                && basic0.ecx == u32::from_le_bytes(*b"uine"));

        let max_ext = unsafe { __cpuid(0x8000_0000) }.eax;

        let (mut l2, mut l3) = (0usize, 0usize);

        // AMD/Hygon: prefer extended deterministic cache parameters (0x8000_001D) when
        // TOPOEXT (CPUID.8000_0001h:ECX[22]) is present.
        if is_amd_or_hygon && max_ext >= 0x8000_001D {
            let ext1_ecx = unsafe { __cpuid(0x8000_0001) }.ecx;
            if (ext1_ecx & (1 << 22)) != 0 {
                (l2, l3) = probe_deterministic_caches(0x8000_001D);
            }
        }

        // Intel and generic x86_64: standard deterministic cache parameters (leaf 0x04).
        if l2 == 0 && l3 == 0 && max_basic >= 4 {
            (l2, l3) = probe_deterministic_caches(4);
        }

        // Fallback: extended L2/L3 leaf 0x8000_0006 (older AMD / minimal hypervisors).
        if l2 == 0 && l3 == 0 && max_ext >= 0x8000_0006 {
            let ext6 = unsafe { __cpuid(0x8000_0006) };
            if ((ext6.ecx >> 12) & 0xF) != 0 {
                let l2_kib = ((ext6.ecx >> 16) & 0xFFFF) as usize;
                l2 = l2_kib.saturating_mul(1024);
            }
            if ((ext6.edx >> 12) & 0xF) != 0 {
                let l3_512k = ((ext6.edx >> 18) & 0x3FFF) as usize;
                l3 = l3_512k.saturating_mul(512 * 1024);
            }
        }

        if l3 > 0 {
            let ms = (l3 / 16)
                .saturating_mul(7)
                .max(l2.saturating_mul(2))
                .clamp(MIN_THRESHOLD, MAX_THRESHOLD);
            let mc = (l3 / 8)
                .saturating_mul(3)
                .max(l2)
                .clamp(MIN_THRESHOLD, MAX_THRESHOLD);
            // CPUID.7.0:EBX[16] is AVX512F.
            if cfg!(windows)
                && !is_amd_or_hygon
                && max_basic >= 7
                && unsafe { __cpuid_count(7, 0) }.ebx & (1 << 16) != 0
            {
                (ms.min(WINDOWS_MEMSET_CAP), mc.min(l2.max(WINDOWS_MEMCPY_CAP)))
            } else {
                (ms, mc)
            }
        } else if l2 > 0 {
            let ms = l2.saturating_mul(4).clamp(MIN_THRESHOLD, MAX_THRESHOLD);
            let mc = l2.saturating_mul(2).clamp(MIN_THRESHOLD, MAX_THRESHOLD);
            (ms, mc)
        } else {
            (DEFAULT_MEMSET_THRESHOLD, DEFAULT_MEMCPY_THRESHOLD)
        }
    }

    /// One-time cold initializer invoked from AVX-512 / AVX2 large-buffer paths when a cached
    /// threshold reads as `0`. Always stores non-zero values in `[512 KiB, 1 GiB]`.
    #[cold]
    #[inline(never)]
    pub(super) extern "C" fn init_nt_thresholds() {
        let (memset_thresh, memcpy_thresh) = compute_nt_thresholds();
        NT_MEMSET_THRESHOLD.store(memset_thresh, Ordering::Relaxed);
        NT_MEMCPY_THRESHOLD.store(memcpy_thresh, Ordering::Relaxed);
    }
}

cfg_x86_tier! { avx512 => #[cfg(not(windows))] use avx512 as backend; }
cfg_x86_tier! { avx2_only => #[cfg(not(windows))] use avx2 as backend; }
#[cfg(all(faststrings_force_sse2, not(windows)))]
use sse2 as backend;
cfg_x86_tier! { generic => #[cfg(not(windows))] use dispatch as backend; }
#[cfg(windows)]
use win64 as backend;

pub use backend::{
    memccpy, memchr, memcmp, memcpy, memmem, memmove, memrchr, memset, stpcpy, stpncpy, strchr,
    strchrnul, strcmp, strcpy, strcspn, strlen, strncmp, strncpy, strnlen, strpbrk, strrchr,
    strspn, strstr,
};

cfg_x86_tier! {
generic =>
mod cpu {
    use core::arch::naked_asm;

    /// Detects the CPU tier via CPUID and XGETBV: `2` = AVX-512 (`x86-64-v4`) + OS ZMM/opmask state,
    /// `1` = AVX2 + SSE4.2 + BMI1 + LZCNT + OS YMM state, `-1` = SSE2 fallback.
    ///
    /// Assembly because IFUNC resolvers call it while the loader is still applying relocations (and,
    /// in static executables, before TLS exists), where compiler-inserted calls or stack-protector
    /// reads would crash. Clobbers only `rax`, `rcx`, `rdx`, `r8`, `r9`, `r10` and flags, which the
    /// dispatch stubs and `win64::cold` rely on, and needs no stack alignment.
    #[unsafe(naked)]
    pub(super) extern "C" fn probe_cpu_tier() -> i8 {
        naked_asm!(
            "endbr64",
            "mov r8, rbx", // CPUID overwrites callee-saved `rbx`.
            "xor eax, eax",
            "cpuid",
            "cmp eax, 7",
            "jb 8f",
            "mov eax, 1",
            "cpuid",
            "not ecx",
            "test ecx, {sse42_osxsave_avx}",
            "jnz 8f",
            // OSXSAVE is set, so XGETBV(0) is valid: which register state does the OS save?
            "xor ecx, ecx",
            "xgetbv",
            "mov r9d, eax",
            "not r9d",
            "test r9d, {xcr0_avx}",
            "jnz 8f",
            "mov eax, 7",
            "xor ecx, ecx",
            "cpuid",
            "mov r10d, ebx",
            "not r10d",
            "test r10d, {avx2_bmi1}",
            "jnz 8f",
            "mov eax, 0x80000000",
            "cpuid",
            "cmp eax, 0x80000001",
            "jb 8f",
            "mov eax, 0x80000001",
            "cpuid",
            "test ecx, {lzcnt}",
            "jz 8f",
            "mov eax, 1",
            "test r9d, {xcr0_avx512}",
            "jnz 9f",
            "test r10d, {avx512}",
            "jnz 9f",
            "mov eax, 2",
            "jmp 9f",
            "8:",
            "mov eax, -1",
            "9:",
            "mov rbx, r8",
            "ret",
            // CPUID.1:ECX: SSE4.2 (20, `vpcmpistri`), OSXSAVE (27), AVX (28).
            sse42_osxsave_avx = const (1u32 << 20) | (1 << 27) | (1 << 28),
            // XCR0: XMM (1) + YMM (2).
            xcr0_avx = const 0x6u32,
            // XCR0: the above + opmask (5) + ZMM_Hi256 (6) + Hi16_ZMM (7).
            xcr0_avx512 = const 0xE6u32,
            // CPUID.7.0:EBX: BMI1 (3) + AVX2 (5).
            avx2_bmi1 = const (1u32 << 3) | (1 << 5),
            // CPUID.7.0:EBX: BMI2 (8) + AVX512F (16) + AVX512DQ (17) + AVX512BW (30) + AVX512VL (31).
            avx512 = const (1u32 << 8) | (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31),
            // CPUID.8000_0001h:ECX: LZCNT (5). Without it `lzcnt` silently executes as `bsr`.
            lzcnt = const 1u32 << 5,
        )
    }
}
}

cfg_x86_tier! {
generic =>
#[cfg(not(windows))]
mod dispatch {
    use core::arch::naked_asm;
    use core::sync::atomic::AtomicI8;

    use super::cpu::probe_cpu_tier;
    use super::{avx2, avx512, sse2};

    /// `0` = uninitialized, else the tier from [`probe_cpu_tier`].
    static CPU_TIER: AtomicI8 = AtomicI8::new(0);

    /// Zero-frame runtime dispatch stub (<= 64B, within one cache line), bound to a tier byte.
    ///
    /// `cmp state, 1; jg avx512; je avx2; jae sse2`: a single byte compare separates all four
    /// states (`2` -> `jg`, `1` -> `je`, `-1`/`0xff` -> `jae` since unsigned `255 >= 1`, `0` ->
    /// falls through with `CF=1` to the one-time probe, which leaves `rdi` and `rsi` alone).
    #[cfg(any(test, faststrings_force_stubs, not(all(target_os = "linux", target_env = "gnu"))))]
    macro_rules! dispatch_stub {
        ($state:path; $(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
            $(#[$meta])*
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
                naked_asm!(
                    "endbr64",
                    "0:",
                    "cmp byte ptr [rip + {state}], 1",
                    "jg {avx512_fn}",
                    "je {avx2_fn}",
                    "jae {sse2_fn}",
                    "push rdx",
                    "push rcx",
                    "call {probe}",
                    "mov byte ptr [rip + {state}], al",
                    "pop rcx",
                    "pop rdx",
                    "jmp 0b",
                    ".p2align 5",
                    state = sym $state,
                    avx512_fn = sym avx512::$name,
                    avx2_fn = sym avx2::$name,
                    sse2_fn = sym sse2::$name,
                    probe = sym probe_cpu_tier,
                )
            }
        };
    }

    /// ELF IFUNC: the body is not the routine but its resolver, which the dynamic loader (or static
    /// glibc startup) runs once while applying relocations. It returns the kernel's address, and
    /// every call goes straight there. The first resolver to run probes the CPU for all of them.
    ///
    /// rustc emits `.type <symbol>, @function` for a naked function; the assembler merges the
    /// resolver's `.type` directive into `STT_GNU_IFUNC`. Only PC-relative addresses are allowed
    /// here, because other relocations may not have been applied yet.
    #[cfg(all(target_os = "linux", target_env = "gnu", not(faststrings_force_stubs)))]
    macro_rules! ifunc_resolver {
        ($state:path; $(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
            $(#[$meta])*
            #[unsafe(naked)]
            pub unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
                naked_asm!(
                    "endbr64",
                    ".type {this}, @gnu_indirect_function",
                    "mov al, byte ptr [rip + {state}]",
                    "test al, al",
                    "jnz 2f",
                    "call {probe}",
                    "mov byte ptr [rip + {state}], al",
                    "2:",
                    "cmp al, 1",
                    "lea rax, [rip + {sse2_fn}]",
                    "lea rcx, [rip + {avx2_fn}]",
                    "lea rdx, [rip + {avx512_fn}]",
                    "cmove rax, rcx",
                    "cmovg rax, rdx",
                    "ret",
                    this = sym $name,
                    state = sym $state,
                    avx512_fn = sym avx512::$name,
                    avx2_fn = sym avx2::$name,
                    sse2_fn = sym sse2::$name,
                    probe = sym probe_cpu_tier,
                )
            }
        };
    }

    #[cfg(all(target_os = "linux", target_env = "gnu", not(faststrings_force_stubs)))]
    routines!(ifunc_resolver, CPU_TIER);
    #[cfg(any(faststrings_force_stubs, not(all(target_os = "linux", target_env = "gnu"))))]
    routines!(dispatch_stub, CPU_TIER);

    /// Test-only stubs bound to their own tier byte, so tests can force every tier and cold init
    /// without touching the process-wide `CPU_TIER` (and cover the stubs in IFUNC builds too).
    #[cfg(test)]
    pub(super) mod test_stubs {
        use core::arch::naked_asm;
        use core::sync::atomic::{AtomicI8, Ordering};

        use super::{avx2, avx512, probe_cpu_tier, sse2};

        static TEST_TIER: AtomicI8 = AtomicI8::new(0);

        pub(crate) fn set_tier(tier: i8) {
            TEST_TIER.store(tier, Ordering::Relaxed);
        }

        pub(crate) fn tier() -> i8 {
            TEST_TIER.load(Ordering::Relaxed)
        }

        routines!(dispatch_stub, TEST_TIER);
    }
}
}

#[cfg(test)]
mod tests {
    extern crate std;

    use crate::portable;

    /// Held by every test that runs kernels, because some change process-wide state: the
    /// `NT_*_THRESHOLD` atomics and the CPU tier of the dispatch stubs.
    static SHARED_STATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A failing test must not cascade into `PoisonError`s in every other one.
    fn lock_shared_state() -> std::sync::MutexGuard<'static, ()> {
        SHARED_STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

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
        ($($seg:ident)::+) => {
            Backend {
                name: stringify!($($seg)::+),
                memcpy: super::$($seg)::+::memcpy,
                memccpy: super::$($seg)::+::memccpy,
                memmove: super::$($seg)::+::memmove,
                memset: super::$($seg)::+::memset,
                memcmp: super::$($seg)::+::memcmp,
                memchr: super::$($seg)::+::memchr,
                memrchr: super::$($seg)::+::memrchr,
                memmem: super::$($seg)::+::memmem,
                strlen: super::$($seg)::+::strlen,
                strnlen: super::$($seg)::+::strnlen,
                strchr: super::$($seg)::+::strchr,
                strchrnul: super::$($seg)::+::strchrnul,
                strrchr: super::$($seg)::+::strrchr,
                strstr: super::$($seg)::+::strstr,
                strcmp: super::$($seg)::+::strcmp,
                strncmp: super::$($seg)::+::strncmp,
                strcpy: super::$($seg)::+::strcpy,
                stpcpy: super::$($seg)::+::stpcpy,
                strncpy: super::$($seg)::+::strncpy,
                stpncpy: super::$($seg)::+::stpncpy,
                strspn: super::$($seg)::+::strspn,
                strcspn: super::$($seg)::+::strcspn,
                strpbrk: super::$($seg)::+::strpbrk,
            }
        };
    }

    /// One `memmove` of `src` from `got[src_off..]` to `got[src_off + shift..]` (overlapping
    /// forward/backward or disjoint) inside an all-`CANARY` buffer, checked byte-for-byte over
    /// the whole buffer against `portable::memmove` on a copy (`exp`).
    fn check_memmove_shift(
        memmove: unsafe extern "C" fn(*mut u8, *const u8, usize) -> *mut u8,
        got: &mut [u8],
        exp: &mut [u8],
        src: &[u8],
        src_off: usize,
        shift: isize,
        label: core::fmt::Arguments<'_>,
    ) {
        let len = src.len();
        let dst_off = src_off.wrapping_add_signed(shift);
        got.fill(CANARY);
        got[src_off..src_off + len].copy_from_slice(src);
        exp.copy_from_slice(got);
        let (g, e) = (got.as_mut_ptr(), exp.as_mut_ptr());
        unsafe {
            let dg = g.add(dst_off);
            assert_eq!(memmove(dg, g.add(src_off), len), dg, "{label} ret");
            portable::memmove(e.add(dst_off), e.add(src_off), len);
        }
        assert_eq!(got, exp, "{label}");
    }

    fn check_write_into(
        got: &mut [u8],
        exp: &mut [u8],
        da: usize,
        write_len: usize,
        label: core::fmt::Arguments<'_>,
        mut run_got: impl FnMut(*mut u8) -> *mut u8,
        mut run_ref: impl FnMut(*mut u8) -> *mut u8,
    ) {
        let total = GUARD + da + write_len + GUARD;
        got[..total].fill(CANARY);
        exp[..total].fill(CANARY);
        let dg = unsafe { got.as_mut_ptr().add(GUARD + da) };
        let de = unsafe { exp.as_mut_ptr().add(GUARD + da) };
        let rg = run_got(dg);
        let re = run_ref(de);
        let og = (!rg.is_null()).then(|| rg as usize - dg as usize);
        let oe = (!re.is_null()).then(|| re as usize - de as usize);
        assert_eq!(og, oe, "{label} return offset mismatch");
        assert_eq!(got[..total], exp[..total], "{label} bytes/canary mismatch");
    }

    fn check_write(
        da: usize,
        write_len: usize,
        label: &str,
        run_got: impl FnMut(*mut u8) -> *mut u8,
        run_ref: impl FnMut(*mut u8) -> *mut u8,
    ) {
        let mut got = [CANARY; BUF];
        let mut exp = [CANARY; BUF];
        check_write_into(
            &mut got,
            &mut exp,
            da,
            write_len,
            format_args!("{label}"),
            run_got,
            run_ref,
        );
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
                    check_memmove_shift(
                        b.memmove,
                        &mut [CANARY; BUF],
                        &mut [CANARY; BUF],
                        &src[al..al + len],
                        32 + al,
                        shift,
                        format_args!("{} memmove len={len} shift={shift}", b.name),
                    );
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

    fn sweep_all(b: &Backend) {
        sweep_memory(b);
        sweep_strings(b);
        sweep_search_and_span(b);
    }

    // Rust can call the kernels directly only where `extern "C"` is the System V ABI.
    #[cfg(windows)]
    use super::win64 as direct;
    #[cfg(not(windows))]
    use crate::arch::x86_64 as direct;

    cfg_x86_tier! {
        generic =>
        /// Calls `f` with every AVX backend the CPU can run, through the dispatch stubs. On Windows
        /// there is no other way in: the check of the CPU tier is part of the kernels.
        fn for_each_avx_backend(f: impl Fn(&Backend)) {
            let host_tier = super::cpu::probe_cpu_tier();
            for (tier, name) in [(1, "avx2"), (2, "avx512")] {
                if tier <= host_tier {
                    stubs::set_tier(tier);
                    f(&Backend { name, ..backend_table!(tests::stubs) });
                    assert_eq!(stubs::tier(), tier, "a call changed the tier");
                }
            }
        }
    }
    cfg_x86_tier! {
        avx2_only =>
        fn for_each_avx_backend(f: impl Fn(&Backend)) {
            f(&backend_table!(tests::direct::avx2));
        }
    }
    cfg_x86_tier! {
        avx512 =>
        fn for_each_avx_backend(f: impl Fn(&Backend)) {
            f(&backend_table!(tests::direct::avx2));
            f(&backend_table!(tests::direct::avx512));
        }
    }

    cfg_x86_tier! {
        has_avx512 =>
        /// Guards the "Short paths" rule in the `avx512` module docs, which no other test would
        /// notice breaking. Only reads code bytes, so it runs on any host.
        #[test]
        fn short_paths_fit_one_cache_line() {
            const RET: u8 = 0xC3;
            for (name, entry, ret_at) in [
                ("strchrnul", super::avx512::strchrnul as *const (), 63),
                ("memchr", super::avx512::memchr as *const (), 60),
                ("memrchr", super::avx512::memrchr as *const (), 62),
            ] {
                assert_eq!(entry.addr() % 64, 0, "{name} must start on a cache line");
                assert_eq!(
                    unsafe { entry.cast::<u8>().add(ret_at).read() },
                    RET,
                    "{name}: the short path's `ret` moved from byte {ret_at}; keep it below 64"
                );
            }
        }
    }

    #[cfg(not(faststrings_force_sse2))]
    #[test]
    fn avx_backends_match_portable() {
        let _guard = lock_shared_state();
        for_each_avx_backend(sweep_all);
    }

    cfg_x86_tier! {
        has_sse2 =>
        #[test]
        fn sse2_backend_matches_portable() {
            let _guard = lock_shared_state();
            sweep_all(&backend_table!(tests::direct::sse2));
        }
    }

    cfg_x86_tier! {
        generic =>
        #[cfg(not(windows))]
        use super::dispatch::test_stubs as stubs;
        /// The Win64 entry points have the check built in, so these are the real ones with the
        /// process-wide tier.
        #[cfg(windows)]
        use super::win64 as stubs;
    }

    cfg_x86_tier! {
        generic =>
        /// Cold-init wrappers around `stubs`: each call first resets the tier byte to `0`, so every
        /// call runs the one-time tier detection (including the 4-argument `memccpy` and `memmem`,
        /// whose last argument must survive it).
        mod cold {
            macro_rules! cold {
                ($(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty) => {
                    pub(super) unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
                        super::stubs::set_tier(0);
                        // SAFETY: forwards the caller's arguments unchanged.
                        unsafe { super::stubs::$name($($arg),+) }
                    }
                };
            }
            routines!(cold);
        }
    }

    cfg_x86_tier! {
        generic =>
        /// The hand-written probe must agree with `std`'s own CPUID + XGETBV detection.
        #[test]
        fn probe_matches_std_feature_detection() {
            use std::is_x86_feature_detected as has;

            let avx2 = has!("avx2") && has!("sse4.2") && has!("bmi1") && has!("lzcnt");
            let avx512 = avx2
                && has!("avx512f")
                && has!("avx512bw")
                && has!("avx512vl")
                && has!("avx512dq")
                && has!("bmi2");
            let expected = if avx512 { 2 } else if avx2 { 1 } else { -1 };
            assert_eq!(super::cpu::probe_cpu_tier(), expected);
        }

        /// The paths through the dispatch stubs that `avx_backends_match_portable` leaves out: the SSE2
        /// tier, then cold, where every call starts from an uninitialized tier and must detect the
        /// host's.
        #[test]
        fn dispatch_stubs_sse2_and_cold_init() {
            let _guard = lock_shared_state();
            stubs::set_tier(-1);
            sweep_all(&backend_table!(tests::stubs));
            assert_eq!(stubs::tier(), -1, "a call changed the tier");
            sweep_all(&backend_table!(tests::cold));
            let tier = super::cpu::probe_cpu_tier();
            assert_eq!(stubs::tier(), tier, "cold init detected the wrong tier");
        }
    }

    #[cfg(not(faststrings_force_sse2))]
    #[allow(clippy::too_many_lines)]
    fn verify_nt_backend(b: &Backend) {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use super::cache::{MIN_THRESHOLD, NT_MEMCPY_THRESHOLD, NT_MEMSET_THRESHOLD};

        type Run<'a> = &'a dyn Fn(*mut u8) -> *mut u8;
        const NT_LENS: &[usize] = &[
            257, 384, 511, 512, 513, 575, 576, 577, 639, 640, 641, 704, 767, 768, 769, 832, 960,
            1023, 1024, 1025, 1088, 1280, 1536, 2048, 2111, 2112, 2113, 4096, 4159,
        ];
        /// The `win64` AVX-512 kernels have a loop of their own from 24 KiB (copies) and 48 KiB (fills),
        /// and look at the thresholds only there. The lengths 65 bytes above those leave a remainder that
        /// only the stores after the loop cover, for some alignments all but 1 byte of it.
        const BULK_LENS: &[usize] = &[
            24575, 24576, 24577, 24641, 24831, 24832, 24833, 49151, 49152, 49153, 49217, 49407, 49408,
            49409, 52223,
        ];
        const NT_BUF: usize = 52224 + 1024;
        const COLD_LEN: usize = 49152 + 1024;

        fn check_cold(
            thresh: &AtomicUsize,
            got: &mut [u8],
            exp: &mut [u8],
            label: core::fmt::Arguments<'_>,
            run_got: &dyn Fn(*mut u8) -> *mut u8,
            run_ref: &dyn Fn(*mut u8) -> *mut u8,
        ) {
            // Reset `thresh` to 0 *after* `check_write_into` fills the canary buffers so
            // `--release --features c-abi` cannot pre-initialize it via `slice::fill -> memset`.
            check_write_into(
                got,
                exp,
                7,
                COLD_LEN,
                label,
                |d| {
                    thresh.store(0, Ordering::Relaxed);
                    let ret = run_got(d);
                    let probed = thresh.load(Ordering::Relaxed);
                    assert!(
                        probed >= MIN_THRESHOLD,
                        "cold init did not populate NT threshold ({probed})"
                    );
                    ret
                },
                run_ref,
            );
        }

        let mut src = std::vec![0u8; NT_BUF];
        let mut got = std::vec![CANARY; NT_BUF];
        let mut exp = std::vec![CANARY; NT_BUF];
        // Guarantees `dg % 64 == 0` (head-skip `je 71f`) and `(dg + len) % 64 == 0` (tail-skip
        // `je 76f`) regardless of where `got` lands.
        let align64 = (64 - ((got.as_ptr() as usize + GUARD) & 63)) & 63;
        let align64_p1 = (align64 + 1) & 63;
        let nt_aligns = [0, 1, 7, 15, 16, 31, 32, 33, 48, 63, 64, align64, align64_p1];

        for (i, byte) in src.iter_mut().enumerate() {
            *byte = b'a' + (i % 23) as u8;
        }
        let saved17 = src[17];
        src[17] = 0;

        // 1. Cold-init path (`79:` -> `nt_cold_init!` -> retry the threshold check) for every
        //    NT-capable routine on a call that then continues on the temporal path.
        let cold: [(&str, &AtomicUsize, Run<'_>, Run<'_>); 5] = [
            (
                "memset",
                &NT_MEMSET_THRESHOLD,
                &|d| unsafe { (b.memset)(d, 0x25B, COLD_LEN) },
                &|d| unsafe { portable::memset(d, 0x25B, COLD_LEN) },
            ),
            (
                "memcpy",
                &NT_MEMCPY_THRESHOLD,
                &|d| unsafe { (b.memcpy)(d, src.as_ptr().add(3), COLD_LEN) },
                &|d| unsafe { portable::memcpy(d, src.as_ptr().add(3), COLD_LEN) },
            ),
            (
                "memmove",
                &NT_MEMCPY_THRESHOLD,
                &|d| unsafe { (b.memmove)(d, src.as_ptr().add(3), COLD_LEN) },
                &|d| unsafe { portable::memmove(d, src.as_ptr().add(3), COLD_LEN) },
            ),
            (
                "strncpy",
                &NT_MEMSET_THRESHOLD,
                &|d| unsafe { (b.strncpy)(d, src.as_ptr(), COLD_LEN) },
                &|d| unsafe { portable::strncpy(d, src.as_ptr(), COLD_LEN) },
            ),
            (
                "stpncpy",
                &NT_MEMSET_THRESHOLD,
                &|d| unsafe { (b.stpncpy)(d, src.as_ptr(), COLD_LEN) },
                &|d| unsafe { portable::stpncpy(d, src.as_ptr(), COLD_LEN) },
            ),
        ];
        for (name, thresh, run_got, run_ref) in cold {
            check_cold(
                thresh,
                &mut got,
                &mut exp,
                format_args!("{} cold {name}", b.name),
                run_got,
                run_ref,
            );
        }

        src[17] = saved17;
        let mut sweep_lens = |lens: &[usize], path: &str| {
            for &len in lens {
                for &da in &nt_aligns {
                    let sa = (da * 3) & 63;
                    let s = unsafe { src.as_ptr().add(sa) };

                    // `memset` (zero and non-zero).
                    for &fill in &[0i32, 0x3A5] {
                        check_write_into(
                            &mut got,
                            &mut exp,
                            da,
                            len,
                            format_args!("{} {path} memset len={len} da={da} fill={fill:#x}", b.name),
                            |d| unsafe { (b.memset)(d, fill, len) },
                            |d| unsafe { portable::memset(d, fill, len) },
                        );
                    }

                    // `memcpy` and disjoint `memmove`.
                    check_write_into(
                        &mut got,
                        &mut exp,
                        da,
                        len,
                        format_args!("{} {path} memcpy len={len} da={da} sa={sa}", b.name),
                        |d| unsafe { (b.memcpy)(d, s, len) },
                        |d| unsafe { portable::memcpy(d, s, len) },
                    );
                    check_write_into(
                        &mut got,
                        &mut exp,
                        da,
                        len,
                        format_args!("{} {path} memmove disjoint len={len} da={da}", b.name),
                        |d| unsafe { (b.memmove)(d, s, len) },
                        |d| unsafe { portable::memmove(d, s, len) },
                    );
                }

                // `memmove` overlapping (both forward and backward) must NOT corrupt via NT.
                for &shift in &[-65isize, -64, -17, -1, 0, 1, 17, 64, 65] {
                    check_memmove_shift(
                        b.memmove,
                        &mut got,
                        &mut exp,
                        &src[..len],
                        128 + (len & 63),
                        shift,
                        format_args!("{} {path} memmove overlap len={len} shift={shift}", b.name),
                    );
                }
            }
        };

        // 2. The real thresholds: temporal copies and fills at bulk sizes.
        sweep_lens(BULK_LENS, "temporal");

        // 3. Force NT thresholds to 512B to exhaustively exercise every NT head/loop/drain/tail
        //    combination and verify strict in-bounds canary preservation.
        NT_MEMSET_THRESHOLD.store(512, Ordering::Relaxed);
        NT_MEMCPY_THRESHOLD.store(512, Ordering::Relaxed);
        sweep_lens(NT_LENS, "NT");
        sweep_lens(BULK_LENS, "NT");

        // `strncpy` & `stpncpy` NT zero-pad tails across string lengths and alignments.
        let mut str_buf = [0u8; 256];
        for &slen in &[0usize, 1, 17, 31, 32, 63, 64, 65, 130] {
            for (i, byte) in str_buf[..slen].iter_mut().enumerate() {
                *byte = b'a' + (i % 23) as u8;
            }
            str_buf[slen] = 0;
            for &n in &[512usize, 576, 640, 767, 768, 769, 1024, 1537, 2113] {
                for &da in &[0usize, 1, 15, 31, 32, 48, 63, 64, align64] {
                    check_write_into(
                        &mut got,
                        &mut exp,
                        da,
                        n,
                        format_args!("{} NT strncpy slen={slen} n={n} da={da}", b.name),
                        |d| unsafe { (b.strncpy)(d, str_buf.as_ptr(), n) },
                        |d| unsafe { portable::strncpy(d, str_buf.as_ptr(), n) },
                    );
                    check_write_into(
                        &mut got,
                        &mut exp,
                        da,
                        n,
                        format_args!("{} NT stpncpy slen={slen} n={n} da={da}", b.name),
                        |d| unsafe { (b.stpncpy)(d, str_buf.as_ptr(), n) },
                        |d| unsafe { portable::stpncpy(d, str_buf.as_ptr(), n) },
                    );
                }
            }
        }
        assert_eq!(NT_MEMSET_THRESHOLD.load(Ordering::Relaxed), 512);
        assert_eq!(NT_MEMCPY_THRESHOLD.load(Ordering::Relaxed), 512);
    }

    #[cfg(not(faststrings_force_sse2))]
    #[test]
    fn nt_thresholds_and_paths_match_portable() {
        use core::sync::atomic::Ordering;
        use super::cache::{
            MAX_THRESHOLD, MIN_THRESHOLD, NT_MEMCPY_THRESHOLD, NT_MEMSET_THRESHOLD,
            init_nt_thresholds,
        };

        struct RestoreThresholds(usize, usize);
        impl Drop for RestoreThresholds {
            fn drop(&mut self) {
                NT_MEMSET_THRESHOLD.store(self.0, Ordering::Relaxed);
                NT_MEMCPY_THRESHOLD.store(self.1, Ordering::Relaxed);
            }
        }

        let _guard = lock_shared_state();

        // First verify direct CPUID probing yields sane bounds.
        init_nt_thresholds();
        let probed_ms = NT_MEMSET_THRESHOLD.load(Ordering::Relaxed);
        let probed_mc = NT_MEMCPY_THRESHOLD.load(Ordering::Relaxed);
        assert!(
            (MIN_THRESHOLD..=MAX_THRESHOLD).contains(&probed_ms),
            "unexpected NT_MEMSET_THRESHOLD={probed_ms}"
        );
        assert!(
            (MIN_THRESHOLD..=MAX_THRESHOLD).contains(&probed_mc),
            "unexpected NT_MEMCPY_THRESHOLD={probed_mc}"
        );
        assert!(
            probed_ms >= probed_mc,
            "expected memset threshold ({probed_ms}) >= memcpy threshold ({probed_mc})"
        );
        let _restore = RestoreThresholds(probed_ms, probed_mc);

        for_each_avx_backend(verify_nt_backend);
    }
}
