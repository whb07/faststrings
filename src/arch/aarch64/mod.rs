//! `AArch64` (NEON) straight-assembly implementations tuned for small/medium fleet distributions.

#[cfg(not(feature = "mte-safe"))]
#[repr(C, align(64))]
struct ZeroMask([u8; 64]);

/// 64-byte masking table (`[0xFF; 32] ++ [0x00; 32]`) for branchless `strncpy` / `stpncpy`
/// copy + zero-pad: indexing at `&ZERO_MASK[32] - nul_idx` yields `nul_idx` `0xFF` lanes
/// followed by `0x00` lanes with zero data-dependent branches.
#[cfg(not(feature = "mte-safe"))]
static ZERO_MASK: ZeroMask = ZeroMask([
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
]);

/// Shared `AArch64` NEON `strcpy` / `stpcpy` kernel generator (default + `mte-safe`).
macro_rules! impl_strcpy_kernel {
    (
        fn_name = $fn_name:ident,
        ret_small = $ret_small:literal,
        ret_16_31 = $ret_16_31:literal,
        ret_32_47 = $ret_32_47:literal,
        ret_48_63 = $ret_48_63:literal,
        ret_loop_lo = $ret_loop_lo:literal,
        ret_loop_hi = $ret_loop_hi:literal,
        ret_cold = $ret_cold:literal,
        mte_ret_tail = $mte_ret_tail:literal,
    ) => {
        #[cfg(not(feature = "mte-safe"))]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8) -> *mut u8 {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "and x2, x1, #0xfff",
                "cmp x2, #0xfc0",
                "b.hi 80f",
                // Tier 1: One-shot parallel 32B unaligned NEON scan covering 0..31B in ONE combined check!
                "ldr q0, [x1]",
                "ldr q1, [x1, #16]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v1.16b, #0",
                "shrn v2.8b, v2.8h, #4",
                "shrn v3.8b, v3.8h, #4",
                "orr v4.8b, v2.8b, v3.8b",
                "fmov x2, d4",
                "cbz x2, 20f",
                "fmov x3, d2",
                "cbz x3, 10f",
                // Length 0..=15 (copying 1..=16 bytes — P50!).
                "rbit x3, x3",
                "clz x3, x3",
                "lsr x3, x3, #2",
                "cmp x3, #7",
                "b.cc 5f",
                "sub x4, x3, #7",
                "ldr x5, [x1]",
                "ldr x6, [x1, x4]",
                "str x5, [x0]",
                "str x6, [x0, x4]",
                $ret_small,
                "ret",
                "5:",
                "cmp x3, #3",
                "b.cc 6f",
                "sub x4, x3, #3",
                "ldr w5, [x1]",
                "ldr w6, [x1, x4]",
                "str w5, [x0]",
                "str w6, [x0, x4]",
                $ret_small,
                "ret",
                "6:",
                "cbz x3, 7f",
                "ldrh w5, [x1]",
                "strh w5, [x0]",
                "strb wzr, [x0, x3]",
                $ret_small,
                "ret",
                "7:",
                "strb wzr, [x0]",
                "ret",
                // Length 16..=31 (copying 17..=32 bytes — P80 / SSO strings!; `d3` ALREADY computed!).
                ".p2align 4",
                "10:",
                "fmov x3, d3",
                "rbit x3, x3",
                "clz x3, x3",
                "lsr x3, x3, #2",
                "add x4, x3, #1",
                "ldr q2, [x1, x4]",
                "str q0, [x0]",
                "str q2, [x0, x4]",
                $ret_16_31,
                "ret",
                // Tier 2: bytes 32..63 (P85 single cache line) — `umin` + `uminv` check!
                ".p2align 4",
                "20:",
                "str q0, [x0]",
                "str q1, [x0, #16]",
                "ldr q2, [x1, #32]",
                "ldr q3, [x1, #48]",
                "umin v4.16b, v2.16b, v3.16b",
                "uminv b4, v4.16b",
                "fmov w5, s4",
                "cbnz w5, 25f",
                // NUL in 32..63B: finish directly with overlapping 16B tail!
                "cmeq v4.16b, v2.16b, #0",
                "shrn v4.8b, v4.8h, #4",
                "fmov x5, d4",
                "cbz x5, 21f",
                "rbit x5, x5",
                "clz x5, x5",
                "lsr x5, x5, #2",
                "add x4, x5, #17", // 32 + idx - 15
                "ldr q4, [x1, x4]",
                "str q4, [x0, x4]",
                $ret_32_47,
                "ret",
                "21:",
                "str q2, [x0, #32]",
                "cmeq v5.16b, v3.16b, #0",
                "shrn v5.8b, v5.8h, #4",
                "fmov x5, d5",
                "rbit x5, x5",
                "clz x5, x5",
                "lsr x5, x5, #2",
                "add x4, x5, #33", // 48 + idx - 15
                "ldr q4, [x1, x4]",
                "str q4, [x0, x4]",
                $ret_48_63,
                "ret",
                // Tier 3: 64+ bytes — commit 32..63, align `src` directly to 64B,
                // and run software-pipelined 64B/iter `umin`+`uminv` NEON loop!
                ".p2align 4",
                "25:",
                "str q2, [x0, #32]",
                "str q3, [x0, #48]",
                "and x2, x1, #-64",
                "add x2, x2, #64", // s_ptr (64B aligned -> page-safe!)
                "sub x4, x2, x1",  // align_off = 64 - (src & 63) in 1..=64
                "add x3, x0, x4",  // d_ptr
                "30:",
                "ldr q0, [x2]",
                "ldr q1, [x2, #16]",
                "ldr q2, [x2, #32]",
                "ldr q3, [x2, #48]",
                "umin v4.16b, v0.16b, v1.16b",
                "umin v5.16b, v2.16b, v3.16b",
                "umin v6.16b, v4.16b, v5.16b",
                "uminv b6, v6.16b",
                "fmov w5, s6",
                "cbz w5, 35f",
                // The 16-instruction (64B) loop below fits one 64B fetch line only when 64B-aligned
                // (the at most 15 padding `nop`s run once per long string, never per iteration).
                ".p2align 6",
                "31:",
                "str q0, [x3]",
                "ldr q0, [x2, #64]",
                "str q1, [x3, #16]",
                "ldr q1, [x2, #80]",
                "str q2, [x3, #32]",
                "ldr q2, [x2, #96]",
                "str q3, [x3, #48]",
                "ldr q3, [x2, #112]",
                "add x2, x2, #64",
                "add x3, x3, #64",
                "umin v4.16b, v0.16b, v1.16b",
                "umin v5.16b, v2.16b, v3.16b",
                "umin v6.16b, v4.16b, v5.16b",
                "uminv b6, v6.16b",
                "fmov w5, s6",
                "cbnz w5, 31b",
                // Tight 64B exit: `uminv b4` picks first-32B vs second-32B, then `cmeq`+`shrn`!
                "35:",
                "uminv b4, v4.16b",
                "fmov w5, s4",
                "cbz w5, 36f",
                "str q0, [x3]",
                "str q1, [x3, #16]",
                "add x2, x2, #32",
                "add x3, x3, #32",
                "mov v0.16b, v2.16b",
                "mov v1.16b, v3.16b",
                "36:",
                "cmeq v4.16b, v0.16b, #0",
                "shrn v4.8b, v4.8h, #4",
                "fmov x5, d4",
                "cbz x5, 37f",
                "rbit x5, x5",
                "clz x5, x5",
                "lsr x5, x5, #2",
                "sub x4, x5, #15",
                "ldr q4, [x2, x4]",
                "str q4, [x3, x4]",
                $ret_loop_lo,
                "ret",
                "37:",
                "str q0, [x3]",
                "cmeq v5.16b, v1.16b, #0",
                "shrn v5.8b, v5.8h, #4",
                "fmov x5, d5",
                "rbit x5, x5",
                "clz x5, x5",
                "lsr x5, x5, #2",
                "add x4, x5, #1",
                "ldr q4, [x2, x4]",
                "str q4, [x3, x4]",
                $ret_loop_hi,
                "ret",
                // Cold page-cross path: `(src & 0xfff) > 0xfc0`.
                ".p2align 4",
                "80:",
                "mov x2, x1",
                "mov x3, x0",
                "mov x4, #0",
                "81:",
                "ldrb w5, [x2], #1",
                "strb w5, [x3], #1",
                "cbz w5, 89f",
                "add x4, x4, #1",
                "cmp x4, #16",
                "b.cc 81b",
                "tst x2, #63",
                "b.ne 81b",
                "b 30b",
                "89:",
                $ret_cold,
                "ret",
                kernel_section_align!(),
            )
        }

        #[cfg(feature = "mte-safe")]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8) -> *mut u8 {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "and x2, x1, #-16",
                "lsl x4, x1, #2", // (src & 15) * 4 mod 64
                "ldr q0, [x2]",
                "cmeq v1.16b, v0.16b, #0",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "lsr x3, x3, x4",
                "cbz x3, 10f",
                // NUL in first 16B granule at byte offset `x3` in 0..=15 (copying 1..=16 bytes).
                "rbit x3, x3",
                "clz x3, x3",
                "lsr x3, x3, #2",
                // Strictly in-bounds copy of `x3 + 1` bytes (`x3` in 0..=15) from `x1` to `x0`.
                "3:",
                "cmp x3, #7",
                "b.cc 5f",
                "sub x4, x3, #7",
                "ldr x5, [x1]",
                "ldr x6, [x1, x4]",
                "str x5, [x0]",
                "str x6, [x0, x4]",
                $ret_small,
                "ret",
                "5:",
                "cmp x3, #3",
                "b.cc 6f",
                "sub x4, x3, #3",
                "ldr w5, [x1]",
                "ldr w6, [x1, x4]",
                "str w5, [x0]",
                "str w6, [x0, x4]",
                $ret_small,
                "ret",
                "6:",
                "cbz x3, 7f",
                "ldrh w5, [x1]",
                "strh w5, [x0]",
                "strb wzr, [x0, x3]",
                $ret_small,
                "ret",
                "7:",
                "strb wzr, [x0]",
                "ret",
                // No NUL in first granule: copy head `[src, x2 + 16)` (`adv = 16 - (src & 15)` in 1..=16).
                ".p2align 4",
                "10:",
                "add x2, x2, #16", // next 16B-aligned granule
                "sub x4, x2, x1",  // adv = 16 - (src & 15) in 1..=16
                "add x3, x0, x4",  // dst_cur = dst + adv
                "cmp x4, #16",
                "b.ne 11f",
                "str q0, [x0]",
                "b 20f",
                // Copy `adv` in 1..=15 strictly in-bounds bytes from `[x1, x1 + adv)` to `[x0, x0 + adv)`.
                "11:",
                "cmp x4, #8",
                "b.cc 12f",
                "sub x5, x4, #8",
                "ldr x6, [x1]",
                "ldr x7, [x1, x5]",
                "str x6, [x0]",
                "str x7, [x0, x5]",
                "b 20f",
                "12:",
                "cmp x4, #4",
                "b.cc 13f",
                "sub x5, x4, #4",
                "ldr w6, [x1]",
                "ldr w7, [x1, x5]",
                "str w6, [x0]",
                "str w7, [x0, x5]",
                "b 20f",
                "13:",
                "lsr x5, x4, #1",
                "sub x6, x4, #1",
                "ldrb w7, [x1]",
                "ldrb w8, [x1, x5]",
                "ldrb w9, [x1, x6]",
                "strb w7, [x0]",
                "strb w8, [x0, x5]",
                "strb w9, [x0, x6]",
                // 16B-aligned granule-by-granule scan+copy loop.
                ".p2align 4",
                "20:",
                "ldr q0, [x2]",
                "uminv b1, v0.16b",
                "fmov w5, s1",
                "cbz w5, 25f",
                "str q0, [x3]",
                "add x2, x2, #16",
                "add x3, x3, #16",
                "b 20b",
                // NUL found in granule `[x2, x2 + 16)`.
                "25:",
                "cmeq v1.16b, v0.16b, #0",
                "shrn v1.8b, v1.8h, #4",
                "fmov x5, d1",
                "rbit x5, x5",
                "clz x5, x5",
                "lsr x5, x5, #2", // k = NUL offset in granule (0..=15)
                "sub x6, x2, x1", // bytes before this granule
                "add x6, x6, x5", // total_len = strlen(src)
                "cmp x6, #15",
                "b.cs 26f",
                // `total_len < 15`: delegate to strictly in-bounds 0..=14B copy (`x3 = total_len`).
                "mov x3, x6",
                "b 3b",
                // `total_len >= 15`: finish with one strictly in-bounds 16B tail copy ending at NUL.
                "26:",
                "sub x7, x6, #15",
                "ldr q4, [x1, x7]",
                "str q4, [x0, x7]",
                $mte_ret_tail,
                "ret",
                kernel_section_align!(),
            )
        }
    };
}

/// Compile-time microarchitecture selector for asm template pieces: `apple_else!(apple, other)`
/// expands to `apple` when `target_vendor = "apple"` (macOS / iOS, which only run on Apple cores)
/// and to `other` everywhere else (Linux / Android / Windows, i.e. Neoverse, Cortex, Ampere, ...).
/// Use it only where the two core families measurably disagree, and keep both arms benchmarked.
#[cfg(target_vendor = "apple")]
macro_rules! apple_else {
    ($apple:expr, $other:expr $(,)?) => {
        $apple
    };
}
#[cfg(not(target_vendor = "apple"))]
macro_rules! apple_else {
    ($apple:expr, $other:expr $(,)?) => {
        $other
    };
}

/// Branch-free `0..=32B` copy with two SVE predicated loads and stores, for `memcpy` / `memmove`
/// on SVE cores (`x0` = dst, `x1` = src, `x2` = n; returns).
///
/// Every length in `0..=32` runs the same instructions at any vector length, so unpredictable short
/// sizes cannot mispredict (Neoverse N3: 1.8 ns for a random `0..=32B`, NEON 4.1 ns). Inactive bytes
/// are never accessed: in-bounds, MTE-safe, and valid for null pointers with `n == 0`. The catch is
/// that predicated stores do not store-forward: reading a fresh short copy back takes ~11-13 ns
/// instead of ~4 ns.
///
/// Ends with never-executed padding that puts the next block at 32 mod 64, where the NEON path also
/// leaves it, so everything after it has one layout in both kernels.
#[cfg(not(target_vendor = "apple"))]
#[allow(unused_macros)] // unused in builds that compile only the other kernel
macro_rules! sve_copy_0_32 {
    () => {
        concat!(
            ".arch_extension sve\n",
            "cntb x6\n",
            "whilelo p0.b, xzr, x2\n",
            "whilelo p1.b, x6, x2\n",
            "ld1b {{z0.b}}, p0/z, [x1]\n",
            "ld1b {{z1.b}}, p1/z, [x1, #1, mul vl]\n",
            "st1b {{z0.b}}, p0, [x0]\n",
            "st1b {{z1.b}}, p1, [x0, #1, mul vl]\n",
            "ret\n",
            ".arch_extension nosve\n",
            ".p2align 6\n",
            ".rept 8\n",
            "nop\n",
            ".endr\n",
        )
    };
}

/// NEON `0..=32B` copy for `memcpy` / `memmove` (`x0` = dst, `x1` = src, `x2` = n; returns). Plain
/// stores, so a read of the fresh copy store-forwards, and all loads precede all stores.
///
/// `8..=32B` (~65% of fleet) has no size branch: 8B lanes at 0, k, n-8-k and n-8 with
/// k = (n >> 4) * 8, i.e. 0 below 16B, 8 for `16..=31B` and 16 at 32B (where the two middle lanes just
/// swap). Halfword lanes would merge `4..=7B` with `2..=3B`, but stall a 4B read of `dst`.
///
/// The argument picks the store order below 8B, as in the x86 AVX-512 `copy_33_512!`: `head_last` for
/// `memcpy`, `head_first` for `memmove`.
#[cfg(not(target_vendor = "apple"))]
#[allow(unused_macros)] // unused in builds that compile only the SVE kernel
macro_rules! neon_copy_0_32 {
    (head_last) => {
        neon_copy_0_32!(@
            "str w10, [x0, x4]\n",
            "str w9, [x0]\n";
            "strb w11, [x0, x4]\n",
            "strb w10, [x0, x6]\n",
            "strb w9, [x0]\n"
        )
    };
    (head_first) => {
        neon_copy_0_32!(@
            "str w9, [x0]\n",
            "str w10, [x0, x4]\n";
            "strb w9, [x0]\n",
            "strb w10, [x0, x6]\n",
            "strb w11, [x0, x4]\n"
        )
    };
    (@ $($store_w:literal),+; $($store_b:literal),+) => {
        concat!(
            "cmp x2, #8\n",
            "b.lo 11f\n",
            "lsr x6, x2, #4\n",
            "sub x4, x2, #8\n",
            "sub x5, x4, x6, lsl #3\n",
            "ldr x9, [x1]\n",
            "ldr x10, [x1, x6, lsl #3]\n",
            "ldr x11, [x1, x5]\n",
            "ldr x12, [x1, x4]\n",
            "str x12, [x0, x4]\n",
            "str x11, [x0, x5]\n",
            "str x10, [x0, x6, lsl #3]\n",
            "str x9, [x0]\n",
            "ret\n",
            // 4..=7 bytes.
            ".p2align 4\n",
            "11:\n",
            "tbz w2, #2, 12f\n",
            "sub x4, x2, #4\n",
            "ldr w9, [x1]\n",
            "ldr w10, [x1, x4]\n",
            $($store_w,)+
            "ret\n",
            // 0..=3 bytes.
            "12:\n",
            "cbz x2, 13f\n",
            "lsr x6, x2, #1\n",
            "sub x4, x2, #1\n",
            "ldrb w9, [x1]\n",
            "ldrb w10, [x1, x6]\n",
            "ldrb w11, [x1, x4]\n",
            $($store_b,)+
            "13:\n",
            "ret\n",
        )
    };
}

/// `33..=128B` copy without a size branch, for `memcpy` / `memmove` (label `20:`; `x0` = dst,
/// `x1` = src, `x2` = n; returns): 32B lanes at 0, k, n-32-k and n-32 with k = (n >> 1) & 0x60, i.e.
/// 0 below 64B, 32 for `64..=127B` and 64 at 128B. All loads precede all stores.
#[cfg(not(target_vendor = "apple"))]
macro_rules! neon_copy_33_128 {
    () => {
        concat!(
            ".p2align 4\n",
            "20:\n",
            "add x4, x1, x2\n",
            "add x5, x0, x2\n",
            "lsr x6, x2, #1\n",
            "and x6, x6, #0x60\n",
            "add x7, x1, x6\n",
            "add x8, x0, x6\n",
            "sub x9, x4, x6\n",
            "sub x10, x5, x6\n",
            "ldr q0, [x1]\n",
            "ldr q1, [x1, #16]\n",
            "ldr q2, [x7]\n",
            "ldr q3, [x7, #16]\n",
            "ldur q4, [x9, #-32]\n",
            "ldur q5, [x9, #-16]\n",
            "ldur q6, [x4, #-32]\n",
            "ldur q7, [x4, #-16]\n",
            "stp q6, q7, [x5, #-32]\n",
            "stp q4, q5, [x10, #-32]\n",
            "stp q2, q3, [x8]\n",
            "stp q0, q1, [x0]\n",
            "ret\n",
        )
    };
}

/// Emits items only in builds that choose their `memcpy` / `memmove` kernel this way (see
/// [`select_sve_or_neon!`]). Exactly one tier matches every build.
#[cfg(not(target_vendor = "apple"))]
macro_rules! cfg_sve_tier {
    (sve => $($item:item)*) => {
        $(
            #[cfg(all(target_feature = "sve", not(faststrings_force_neon)))]
            $item
        )*
    };
    (ifunc => $($item:item)*) => {
        $(
            #[cfg(all(
                target_os = "linux",
                target_env = "gnu",
                not(target_feature = "sve"),
                not(faststrings_force_neon)
            ))]
            $item
        )*
    };
    (neon => $($item:item)*) => {
        $(
            #[cfg(any(
                faststrings_force_neon,
                not(any(target_feature = "sve", all(target_os = "linux", target_env = "gnu")))
            ))]
            $item
        )*
    };
}

/// Defines a public routine that uses its SVE kernel where the CPU has SVE and its NEON kernel
/// elsewhere, without a per-call check:
/// - `target_feature = "sve"` at compile time: the SVE kernel is the routine.
/// - Linux with glibc: the routine is an ELF IFUNC. Its body is not a copy routine but the resolver
///   that the dynamic loader (or static glibc startup) runs once while applying relocations, with
///   `AT_HWCAP` in `x0`; it returns the kernel's address, and every call goes straight there.
/// - Anything else (musl has no IFUNC support), or `--cfg faststrings_force_neon`: the NEON kernel.
///
/// rustc emits `.type <symbol>, @function` for a naked function; the assembler merges the
/// resolver's `.type` directive into `STT_GNU_IFUNC`. The resolver may only use PC-relative
/// addresses, because other relocations may not have been applied yet.
#[cfg(not(target_vendor = "apple"))]
macro_rules! select_sve_or_neon {
    (
        $(#[$attr:meta])*
        fn $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty;
        kernel: $kernel:ident,
        neon: $neon:ident, $neon_store_order:ident,
        sve: $sve:ident,
    ) => {
        cfg_sve_tier! { sve =>
            $kernel! { $(#[$attr])* pub fn $name, sve_copy_0_32!() }
        }
        cfg_sve_tier! { neon =>
            $kernel! { $(#[$attr])* pub fn $name, neon_copy_0_32!($neon_store_order) }
        }
        cfg_sve_tier! { ifunc =>
            $kernel! { fn $sve, sve_copy_0_32!() }
            $kernel! { fn $neon, neon_copy_0_32!($neon_store_order) }

        $(#[$attr])*
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
            naked_asm!(
                "hint #34", // bti c
                ".type {this}, %gnu_indirect_function",
                "tbz x0, #22, 1f", // HWCAP_SVE
                "adrp x0, {sve}",
                "add x0, x0, #:lo12:{sve}",
                "ret",
                "1:",
                "adrp x0, {neon}",
                "add x0, x0, #:lo12:{neon}",
                "ret",
                ".p2align 5",
                this = sym $name,
                sve = sym $sve,
                neon = sym $neon,
            )
        }
        }
    };
}

/// Runtime-checked 64B `dc zva` 256B/iter zero-fill (`[$dst, $end)`), shared by `memset` and
/// both `impl_strncpy_body!` variants (default and `mte-safe`).
///
/// Preconditions: `$end - $dst > 256`, `v0` is all zeros, `x0` holds the return value. Branches
/// to `$fallback` (the caller's `stp q0, q0` loop) unless `DCZID_EL0 & 0x1f == 4` (`DZP == 0` and
/// 64B ZVA block) and, on Apple targets only, `$end - $dst >= 16 KiB`:
/// - Apple cores (M5): `dc zva` of a cache-resident buffer is 20-40% slower than `stp q` below
///   ~8 KiB and, when the same lines are zeroed repeatedly, intermittently costs ~90-210 ns per
///   call regardless of size; from ~16 KiB up it is up to 2x faster (Apple's own `memset` also
///   switches at ~16 KiB).
/// - Neoverse (N3): `dc zva` is a steady 25-31% faster than `stp q` from 512B up, so the
///   whole `> 256B` range uses it (zero `memset` 512B-8 KiB measured 1.7-1.9x faster than
///   `stp q`, with no intermittent stalls).
///
/// Uses local labels `901..=906`; clobbers `$cur` and `x5..x8`. Every access lies strictly within
/// `[$dst, $end)` (MTE-safe).
macro_rules! dc_zva_256 {
    (dst = $dst:literal, end = $end:literal, cur = $cur:literal, fallback = $fallback:literal) => {
        concat!(
            apple_else!(
                concat!(
                    "sub x5, ", $end, ", ", $dst, "\n",
                    "cmp x5, #4, lsl #12\n",
                    "b.lo ", $fallback, "\n",
                ),
                "",
            ),
            "mrs x5, dczid_el0\n",
            "and x5, x5, #0x1f\n",
            "cmp x5, #4\n",
            "b.ne ", $fallback, "\n",
            "mov ", $cur, ", ", $dst, "\n",
            "tst ", $dst, ", #63\n",
            "b.eq 901f\n",
            "stp q0, q0, [", $dst, "]\n",
            "stp q0, q0, [", $dst, ", #32]\n",
            "add ", $cur, ", ", $dst, ", #64\n",
            "and ", $cur, ", ", $cur, ", #-64\n",
            "901:\n",
            "sub x5, ", $end, ", #256\n",
            "cmp ", $cur, ", x5\n",
            "b.hi 903f\n",
            ".p2align 4\n",
            "902:\n",
            "dc zva, ", $cur, "\n",
            "add x6, ", $cur, ", #64\n",
            "dc zva, x6\n",
            "add x7, ", $cur, ", #128\n",
            "dc zva, x7\n",
            "add x8, ", $cur, ", #192\n",
            "dc zva, x8\n",
            "add ", $cur, ", ", $cur, ", #256\n",
            "cmp ", $cur, ", x5\n",
            "b.ls 902b\n",
            "903:\n",
            "sub x5, ", $end, ", #64\n",
            "cmp ", $cur, ", x5\n",
            "b.hi 905f\n",
            "904:\n",
            "dc zva, ", $cur, "\n",
            "add ", $cur, ", ", $cur, ", #64\n",
            "cmp ", $cur, ", x5\n",
            "b.ls 904b\n",
            "905:\n",
            "cmp ", $cur, ", ", $end, "\n",
            "b.eq 906f\n",
            "stp q0, q0, [", $end, ", #-64]\n",
            "stp q0, q0, [", $end, ", #-32]\n",
            "906:\n",
            "ret",
        )
    };
}

/// Shared `AArch64` NEON `strncpy` / `stpncpy` kernel generator (default + `mte-safe`).
macro_rules! impl_strncpy_body {
    (
        zmask_addr = $zmask_addr:literal,
        fn_name = $fn_name:ident,
        ret_trunc = $ret_trunc:literal,
        ret_nul = $ret_nul:literal,
        ret_end = $ret_end:literal,
        ret_cold_nul = $ret_cold_nul:literal,
    ) => {
        #[cfg(not(feature = "mte-safe"))]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "cbz x2, 18f",
                "mov x13, x0",
                "and x3, x1, #0xfff",
                "cmp x3, #0xfc0",
                "b.hi 80f",
                // Tier 1: one-shot 32B unaligned NEON scan (`[x1..x1+64)` proven page-safe).
                "ldr q0, [x1]",
                "ldr q1, [x1, #16]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v1.16b, #0",
                "shrn v2.8b, v2.8h, #4",
                "shrn v3.8b, v3.8h, #4",
                "orr v4.8b, v2.8b, v3.8b",
                "fmov x4, d4",
                "cmp x2, #32",
                "b.hi 20f",
                // `1 <= x2 <= 32`: fast-path truncated copies with zero `rbit`/`clz` dependency.
                "cbz x4, 1f",
                "0:",
                "fmov x5, d2",
                "fmov x6, d3",
                "cmp x5, #0",
                "csel x5, x6, x5, eq",
                "mov x7, #16",
                "csel x7, x7, xzr, eq",
                "rbit x5, x5",
                "clz x5, x5",
                "add x3, x7, x5, lsr #2",
                "cmp x3, x2",
                "b.cc 41f",
                // Truncated full non-NUL copy of `1 <= x2 <= 32` bytes (`q0` already loaded from `[x1]`).
                "1:",
                $ret_trunc,
                "cmp x2, #16",
                "b.cc 5f",
                "sub x7, x2, #16",
                "ldr q2, [x1, x7]",
                "str q0, [x13]",
                "str q2, [x13, x7]",
                "ret",
                ".p2align 4",
                "5:",
                "tbz w2, #3, 6f",
                "sub x7, x2, #8",
                "ldr x5, [x1]",
                "ldr x6, [x1, x7]",
                "str x5, [x13]",
                "str x6, [x13, x7]",
                "ret",
                "6:",
                "tbz w2, #2, 7f",
                "sub x7, x2, #4",
                "ldr w5, [x1]",
                "ldr w6, [x1, x7]",
                "str w5, [x13]",
                "str w6, [x13, x7]",
                "ret",
                "7:",
                "lsr x6, x2, #1",
                "sub x7, x2, #1",
                "ldrb w5, [x1]",
                "ldrb w8, [x1, x6]",
                "ldrb w9, [x1, x7]",
                "strb w5, [x13]",
                "strb w8, [x13, x6]",
                "strb w9, [x13, x7]",
                "18:",
                "ret",
                // Branchless `ZERO_MASK` copy + zero-pad for `0 <= x3 < x2 <= 32` (`q0` loaded).
                ".p2align 4",
                "41:",
                $ret_nul,
                $zmask_addr,
                "add x10, x10, #32",
                "sub x10, x10, x3",
                "cmp x2, #16",
                "b.cc 42f",
                "sub x7, x2, #16",
                "ldr q4, [x10]",
                "ldr q5, [x1, x7]",
                "ldr q6, [x10, x7]",
                "and v0.16b, v0.16b, v4.16b",
                "and v5.16b, v5.16b, v6.16b",
                "str q0, [x13]",
                "str q5, [x13, x7]",
                "ret",
                "42:",
                "tbz w2, #3, 43f",
                "sub x7, x2, #8",
                "ldr x5, [x1]",
                "ldr x6, [x10]",
                "ldr x8, [x1, x7]",
                "ldr x9, [x10, x7]",
                "and x5, x5, x6",
                "and x8, x8, x9",
                "str x5, [x13]",
                "str x8, [x13, x7]",
                "ret",
                "43:",
                "tbz w2, #2, 44f",
                "sub x7, x2, #4",
                "ldr w5, [x1]",
                "ldr w6, [x10]",
                "ldr w8, [x1, x7]",
                "ldr w9, [x10, x7]",
                "and w5, w5, w6",
                "and w8, w8, w9",
                "str w5, [x13]",
                "str w8, [x13, x7]",
                "ret",
                "44:",
                "lsr x6, x2, #1",
                "sub x7, x2, #1",
                "ldrb w5, [x1]",
                "ldrb w8, [x10]",
                "ldrb w9, [x1, x6]",
                "ldrb w11, [x10, x6]",
                "ldrb w12, [x1, x7]",
                "ldrb w14, [x10, x7]",
                "and w5, w5, w8",
                "and w9, w9, w11",
                "and w12, w12, w14",
                "strb w5, [x13]",
                "strb w9, [x13, x6]",
                "strb w12, [x13, x7]",
                "ret",
                // Tier 2 (`x2 > 32`): commit bytes 0..31 and scan bytes 32..63 (page-safe).
                ".p2align 4",
                "20:",
                "cbnz x4, 40f",
                "stp q0, q1, [x13]",
                "ldr q2, [x1, #32]",
                "ldr q3, [x1, #48]",
                "cmp x2, #64",
                "b.hi 25f",
                "cmeq v4.16b, v2.16b, #0",
                "cmeq v5.16b, v3.16b, #0",
                "shrn v4.8b, v4.8h, #4",
                "shrn v5.8b, v5.8h, #4",
                "orr v6.8b, v4.8b, v5.8b",
                "fmov x4, d6",
                "add x13, x13, #32",
                "add x1, x1, #32",
                "sub x2, x2, #32",
                "cbz x4, 22f",
                "fmov x5, d4",
                "fmov x6, d5",
                "cmp x5, #0",
                "csel x5, x6, x5, eq",
                "mov x7, #16",
                "csel x7, x7, xzr, eq",
                "rbit x5, x5",
                "clz x5, x5",
                "add x3, x7, x5, lsr #2",
                "cmp x3, x2",
                "b.cs 22f",
                "mov v0.16b, v2.16b",
                "b 41b",
                "22:",
                $ret_trunc,
                "add x7, x1, x2",
                "add x8, x13, x2",
                "ldur q2, [x7, #-32]",
                "ldur q3, [x7, #-16]",
                "stp q2, q3, [x8, #-32]",
                "ret",
                // `x2 > 64`: check bytes 32..63 with `umin`+`uminv`, commit, align `src` to 64B.
                ".p2align 4",
                "25:",
                "umin v4.16b, v2.16b, v3.16b",
                "uminv b4, v4.16b",
                "fmov w5, s4",
                "cbz w5, 26f",
                "stp q2, q3, [x13, #32]",
                "and x5, x1, #-64",
                "add x5, x5, #64",
                "sub x6, x5, x1",
                "mov x1, x5",
                "add x13, x13, x6",
                "sub x2, x2, x6",
                // 64B-aligned `x1`, `x13 = d_cur`, `x2 = rem >= 1` (also entered from cold `80:`).
                "28:",
                "cmp x2, #64",
                "b.cc 35f",
                ".p2align 4",
                "32:",
                "ldr q0, [x1]",
                "ldr q1, [x1, #16]",
                "ldr q2, [x1, #32]",
                "ldr q3, [x1, #48]",
                "umin v4.16b, v0.16b, v1.16b",
                "umin v5.16b, v2.16b, v3.16b",
                "umin v6.16b, v4.16b, v5.16b",
                "uminv b6, v6.16b",
                "fmov w5, s6",
                "cbz w5, 33f",
                "stp q0, q1, [x13]",
                "stp q2, q3, [x13, #32]",
                "add x1, x1, #64",
                "add x13, x13, #64",
                "sub x2, x2, #64",
                "cmp x2, #64",
                "b.cs 32b",
                // Remaining `0..=63` bytes at 64B-aligned `x1`.
                ".p2align 4",
                "35:",
                "cmp x2, #32",
                "b.cc 30f",
                "ldr q0, [x1]",
                "ldr q1, [x1, #16]",
                "umin v4.16b, v0.16b, v1.16b",
                "uminv b4, v4.16b",
                "fmov w5, s4",
                "cbz w5, 34f",
                "stp q0, q1, [x13]",
                "add x1, x1, #32",
                "add x13, x13, #32",
                "sub x2, x2, #32",
                // Remaining `0..=31` bytes at 32B-aligned `x1` (`[x1..x1+32)` guaranteed page-safe).
                "30:",
                "cbz x2, 31f",
                "ldr q0, [x1]",
                "ldr q1, [x1, #16]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v1.16b, #0",
                "shrn v2.8b, v2.8h, #4",
                "shrn v3.8b, v3.8h, #4",
                "orr v4.8b, v2.8b, v3.8b",
                "fmov x4, d4",
                "cbz x4, 1b",
                "b 0b",
                "31:",
                $ret_end,
                "ret",
                // Resolve NUL inside 64B loop block (`x2 >= 64`); `26:` shares the second-half handoff.
                ".p2align 4",
                "33:",
                "uminv b4, v4.16b",
                "fmov w5, s4",
                "cbz w5, 34f",
                "stp q0, q1, [x13]",
                "26:",
                "add x13, x13, #32",
                "sub x2, x2, #32",
                "mov v0.16b, v2.16b",
                "mov v1.16b, v3.16b",
                "34:",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v1.16b, #0",
                "shrn v2.8b, v2.8h, #4",
                "shrn v3.8b, v3.8h, #4",
                // NUL in `v0, v1` (`d2, d3` computed, `x2 >= 32`): mask 32B + zero-fill remainder.
                ".p2align 4",
                "40:",
                "fmov x5, d2",
                "fmov x6, d3",
                "cmp x5, #0",
                "csel x5, x6, x5, eq",
                "mov x7, #16",
                "csel x7, x7, xzr, eq",
                "rbit x5, x5",
                "clz x5, x5",
                "add x3, x7, x5, lsr #2",
                $ret_nul,
                $zmask_addr,
                "add x10, x10, #32",
                "sub x10, x10, x3",
                "ldr q4, [x10]",
                "ldr q5, [x10, #16]",
                "and v0.16b, v0.16b, v4.16b",
                "and v1.16b, v1.16b, v5.16b",
                "stp q0, q1, [x13]",
                "sub x2, x2, #32",
                "cbz x2, 59f",
                "add x13, x13, #32",
                // Fast NEON zero-fill of `x2 >= 1` bytes at `x13` (preserves `x0`).
                ".p2align 4",
                "55:",
                "movi v0.16b, #0",
                "add x14, x13, x2",
                "cmp x2, #32",
                "b.hi 56f",
                "cmp x2, #8",
                "b.cc 551f",
                "sub x5, x2, #1",
                "mov x6, #8",
                "and x5, x6, x5, lsr #1",
                "sub x6, x14, x5",
                "str d0, [x13]",
                "str d0, [x13, x5]",
                "stur d0, [x6, #-8]",
                "stur d0, [x14, #-8]",
                "ret",
                "551:",
                "tbz w2, #2, 552f",
                "str s0, [x13]",
                "stur s0, [x14, #-4]",
                "ret",
                "552:",
                "lsr x5, x2, #1",
                "strb wzr, [x13]",
                "strb wzr, [x13, x5]",
                "sturb wzr, [x14, #-1]",
                "ret",
                ".p2align 4",
                "56:",
                "cmp x2, #64",
                "b.hi 57f",
                "stp q0, q0, [x13]",
                "stp q0, q0, [x14, #-32]",
                "ret",
                "57:",
                "cmp x2, #128",
                "b.hi 58f",
                "stp q0, q0, [x13]",
                "stp q0, q0, [x13, #32]",
                "stp q0, q0, [x14, #-64]",
                "stp q0, q0, [x14, #-32]",
                "ret",
                "58:",
                "cmp x2, #256",
                "b.hi 580f",
                "stp q0, q0, [x13]",
                "stp q0, q0, [x13, #32]",
                "stp q0, q0, [x13, #64]",
                "stp q0, q0, [x14, #-96]",
                "stp q0, q0, [x14, #-64]",
                "stp q0, q0, [x14, #-32]",
                "cmp x2, #192",
                "b.ls 59f",
                "stp q0, q0, [x13, #96]",
                "stp q0, q0, [x14, #-128]",
                "ret",
                ".p2align 4",
                "580:",
                dc_zva_256!(dst = "x13", end = "x14", cur = "x15", fallback = "585f"),
                "585:",
                "stp q0, q0, [x13]",
                "add x15, x13, #31",
                "and x15, x15, #-32",
                "sub x5, x14, x15",
                "sub x5, x5, #128",
                ".p2align 4",
                "581:",
                "stp q0, q0, [x15]",
                "stp q0, q0, [x15, #32]",
                "stp q0, q0, [x15, #64]",
                "stp q0, q0, [x15, #96]",
                "add x15, x15, #128",
                "subs x5, x5, #128",
                "b.hi 581b",
                "adds x5, x5, #64",
                "b.le 582f",
                "stp q0, q0, [x15]",
                "stp q0, q0, [x15, #32]",
                "582:",
                "stp q0, q0, [x14, #-64]",
                "stp q0, q0, [x14, #-32]",
                "59:",
                "ret",
                // Cold page-cross path: `(src & 0xfff) > 0xfc0` (`x2 >= 1`).
                ".p2align 4",
                "80:",
                "ldrb w5, [x1], #1",
                "strb w5, [x13], #1",
                "sub x2, x2, #1",
                "cbz w5, 82f",
                "cbz x2, 84f",
                "tst x1, #63",
                "b.ne 80b",
                "b 28b",
                "82:",
                $ret_cold_nul,
                "cbnz x2, 55b",
                "ret",
                "84:",
                $ret_end,
                "ret",
                kernel_section_align!(),
                zmask = sym super::ZERO_MASK,
            )
        }

        #[cfg(feature = "mte-safe")]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "cbz x2, 18f",
                "mov x13, x0",
                // Scan first 16B-aligned granule without crossing past it.
                "and x4, x1, #-16",
                "lsl x5, x1, #2",
                "ldr q0, [x4]",
                "cmeq v1.16b, v0.16b, #0",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "lsr x3, x3, x5",
                "add x6, x4, #16",
                "sub x6, x6, x1", // adv = 16 - (src & 15) in 1..=16
                "cbz x3, 10f",
                "rbit x3, x3",
                "clz x3, x3",
                "lsr x3, x3, #2",
                "cmp x3, x2",
                "b.cc 26f",
                // Strictly in-bounds copy of `1 <= x2 <= 16` truncated bytes from `x1` to `x13`.
                "1:",
                $ret_trunc,
                "cmp x2, #16",
                "b.ne 2f",
                "ldr q0, [x1]",
                "str q0, [x13]",
                "ret",
                "2:",
                "tbz w2, #3, 3f",
                "sub x7, x2, #8",
                "ldr x5, [x1]",
                "ldr x6, [x1, x7]",
                "str x5, [x13]",
                "str x6, [x13, x7]",
                "ret",
                "3:",
                "tbz w2, #2, 4f",
                "sub x7, x2, #4",
                "ldr w5, [x1]",
                "ldr w6, [x1, x7]",
                "str w5, [x13]",
                "str w6, [x13, x7]",
                "ret",
                "4:",
                "lsr x6, x2, #1",
                "sub x7, x2, #1",
                "ldrb w5, [x1]",
                "ldrb w8, [x1, x6]",
                "ldrb w9, [x1, x7]",
                "strb w5, [x13]",
                "strb w8, [x13, x6]",
                "strb w9, [x13, x7]",
                "18:",
                "ret",
                "23:",
                $ret_end,
                "ret",
                // No NUL in first granule: finish if `x2 <= adv`, else copy `adv` head bytes.
                ".p2align 4",
                "10:",
                "cmp x2, x6",
                "b.ls 1b",
                "cmp x6, #16",
                "b.ne 11f",
                "str q0, [x13]",
                "b 15f",
                "11:",
                "tbz w6, #3, 12f",
                "sub x7, x6, #8",
                "ldr x5, [x1]",
                "ldr x8, [x1, x7]",
                "str x5, [x13]",
                "str x8, [x13, x7]",
                "b 15f",
                "12:",
                "tbz w6, #2, 13f",
                "sub x7, x6, #4",
                "ldr w5, [x1]",
                "ldr w8, [x1, x7]",
                "str w5, [x13]",
                "str w8, [x13, x7]",
                "b 15f",
                "13:",
                "lsr x7, x6, #1",
                "sub x8, x6, #1",
                "ldrb w5, [x1]",
                "ldrb w9, [x1, x7]",
                "ldrb w10, [x1, x8]",
                "strb w5, [x13]",
                "strb w9, [x13, x7]",
                "strb w10, [x13, x8]",
                "15:",
                "add x1, x1, x6",
                "add x13, x13, x6",
                "sub x2, x2, x6",
                // 16B-aligned granule-by-granule loop while `x2 >= 16`.
                ".p2align 4",
                "20:",
                "cmp x2, #16",
                "b.cc 22f",
                "ldr q0, [x1]",
                "uminv b1, v0.16b",
                "fmov w5, s1",
                "cbz w5, 25f",
                "str q0, [x13]",
                "add x1, x1, #16",
                "add x13, x13, #16",
                "sub x2, x2, #16",
                "b 20b",
                // Remaining `0..=15` bytes at 16B-aligned `x1` (`25:` shares NUL decode from `20:`).
                "22:",
                "cbz x2, 23b",
                "ldr q0, [x1]",
                "25:",
                "cmeq v1.16b, v0.16b, #0",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "cbz x3, 1b",
                "rbit x3, x3",
                "clz x3, x3",
                "lsr x3, x3, #2",
                "cmp x3, x2",
                "b.cs 1b",
                // Copy `0 <= x3 <= 15` non-NUL bytes (`x3 < x2`), then zero-fill `x2 - x3 >= 1` bytes.
                "26:",
                $ret_nul,
                "cbz x3, 55f",
                "tbz w3, #3, 27f",
                "sub x7, x3, #8",
                "ldr x5, [x1]",
                "ldr x8, [x1, x7]",
                "str x5, [x13]",
                "str x8, [x13, x7]",
                "b 29f",
                "27:",
                "tbz w3, #2, 28f",
                "sub x7, x3, #4",
                "ldr w5, [x1]",
                "ldr w8, [x1, x7]",
                "str w5, [x13]",
                "str w8, [x13, x7]",
                "b 29f",
                "28:",
                "lsr x7, x3, #1",
                "sub x8, x3, #1",
                "ldrb w5, [x1]",
                "ldrb w9, [x1, x7]",
                "ldrb w10, [x1, x8]",
                "strb w5, [x13]",
                "strb w9, [x13, x7]",
                "strb w10, [x13, x8]",
                "29:",
                "add x13, x13, x3",
                "sub x2, x2, x3",
                // Fast NEON zero-fill of `x2 >= 1` bytes strictly inside `[x13, x13 + x2)`.
                ".p2align 4",
                "55:",
                "movi v0.16b, #0",
                "add x14, x13, x2",
                "cmp x2, #32",
                "b.hi 56f",
                "cmp x2, #8",
                "b.cc 551f",
                "sub x5, x2, #1",
                "mov x6, #8",
                "and x5, x6, x5, lsr #1",
                "sub x6, x14, x5",
                "str d0, [x13]",
                "str d0, [x13, x5]",
                "stur d0, [x6, #-8]",
                "stur d0, [x14, #-8]",
                "ret",
                "551:",
                "tbz w2, #2, 552f",
                "str s0, [x13]",
                "stur s0, [x14, #-4]",
                "ret",
                "552:",
                "lsr x5, x2, #1",
                "strb wzr, [x13]",
                "strb wzr, [x13, x5]",
                "sturb wzr, [x14, #-1]",
                "ret",
                "56:",
                "cmp x2, #64",
                "b.hi 57f",
                "stp q0, q0, [x13]",
                "stp q0, q0, [x14, #-32]",
                "ret",
                "57:",
                "cmp x2, #256",
                "b.hi 580f",
                "575:",
                "stp q0, q0, [x13]",
                "add x15, x13, #31",
                "and x15, x15, #-32",
                "sub x5, x14, x15",
                "subs x5, x5, #64",
                "b.ls 58f",
                ".p2align 4",
                "571:",
                "stp q0, q0, [x15]",
                "stp q0, q0, [x15, #32]",
                "add x15, x15, #64",
                "subs x5, x5, #64",
                "b.hi 571b",
                "58:",
                "stp q0, q0, [x14, #-64]",
                "stp q0, q0, [x14, #-32]",
                "ret",
                ".p2align 4",
                "580:",
                dc_zva_256!(dst = "x13", end = "x14", cur = "x15", fallback = "575b"),
                kernel_section_align!(),
            )
        }
    };
}

#[cfg(target_vendor = "apple")]
macro_rules! impl_strncpy_kernel {
    ($($tt:tt)*) => {
        impl_strncpy_body!(
            zmask_addr = "adrp x10, {zmask}@PAGE\nadd x10, x10, {zmask}@PAGEOFF",
            $($tt)*
        );
    };
}

#[cfg(not(target_vendor = "apple"))]
macro_rules! impl_strncpy_kernel {
    ($($tt:tt)*) => {
        impl_strncpy_body!(
            zmask_addr = "adrp x10, {zmask}\nadd x10, x10, :lo12:{zmask}",
            $($tt)*
        );
    };
}

/// Shared `AArch64` NEON `strspn` / `strcspn` / `strpbrk` kernel generator (default + `mte-safe`).
///
/// All three routines share the exact same prologue classifier, 2x-unrolled ASCII-fast 4-GPR
/// bitset builder, 64B/iter 2-register NEON `tbl` + `cmtst` Tier 2 engine, `mte-safe` 16B-aligned
/// engine, and stop-mask exits (`strspn` inverts `{v16, v17}` once via `mvn` so bit 0 = NUL and
/// every non-accept byte yields `0xFF`, matching `strcspn`/`strpbrk` stop polarity!).
macro_rules! impl_spn_body {
    (
        fn_name = $fn_name:ident,
        ret_ty = $ret_ty:ty,
        empty_set = $empty_set:literal,
        bitset_init = $bitset_init:literal,
        bitset_inv = $bitset_inv:literal,
        pre_18 = $pre_18:literal,
        pre_92 = $pre_92:literal,
        ret_at_ptr = $ret_at_ptr:literal,
        ret_at_off = $ret_at_off:literal,
        syms = [$($sym_name:ident = sym $sym_path:path),* $(,)?],
        tier1 = [$($t1:literal),* $(,)?],
    ) => {
        #[cfg(not(feature = "mte-safe"))]
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, _set: *const u8) -> $ret_ty {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "ldrb w8, [x1]",
                "cbz w8, 98f",
                "ldrb w9, [x1, #1]",
                "cbz w9, 10f",
                "ldrb w10, [x1, #2]",
                "cbz w10, 11f",
                "ldrb w11, [x1, #3]",
                "cbz w11, 20f",
                "ldrb w12, [x1, #4]",
                "cbnz w12, 50f",
                "b 21f",
                "98:",
                $empty_set,
                // Routine-specific Tier 1a (`1..=2B`) and Tier 1b (`3..=4B`) fast paths.
                $($t1,)*
                // Shared stop-mask exits (`v2` = stop mask 0..15, `v4` = stop mask 16..31).
                $pre_18,
                "18:",
                "shrn v2.8b, v2.8h, #4",
                "shrn v4.8b, v4.8h, #4",
                "fmov x5, d2",
                "fmov x6, d4",
                "cmp x5, #0",
                "csel x5, x6, x5, eq",
                "add x7, x2, #16",
                "csel x2, x7, x2, eq",
                "rbit x5, x5",
                "clz x5, x5",
                "add x2, x2, x5, lsr #2",
                $ret_at_ptr,
                $pre_92,
                "92:",
                "shrn v2.8b, v2.8h, #4",
                "fmov x5, d2",
                "rbit x5, x5",
                "clz x5, x5",
                "add x2, x2, x5, lsr #2",
                $ret_at_ptr,
                "91:",
                "rbit x5, x5",
                "clz x5, x5",
                $ret_at_off,
                // === Tier 2: General 256-bit charset via 2x-unrolled ASCII-fast 4-GPR bitset + 64B/iter NEON `tbl` ===
                ".p2align 4",
                "50:",
                $bitset_init,
                "mov x10, #0",
                "mov x11, #0",
                "mov x12, #0",
                "mov x13, #1",
                "mov x2, x1",
                ".p2align 4",
                "501:",
                "tbnz w8, #7, 502f",
                "lsl x14, x13, x8",
                "tst x8, #64",
                "csel x16, x14, xzr, eq",
                "csel x17, x14, xzr, ne",
                "orr x9, x9, x16",
                "orr x10, x10, x17",
                "503:",
                "ldrb w3, [x2, #1]",
                "cbz w3, 505f",
                "tbnz w3, #7, 504f",
                "lsl x4, x13, x3",
                "tst x3, #64",
                "csel x5, x4, xzr, eq",
                "csel x6, x4, xzr, ne",
                "orr x9, x9, x5",
                "orr x10, x10, x6",
                "506:",
                "ldrb w8, [x2, #2]!",
                "cbnz w8, 501b",
                // Falls straight through on even-length ASCII sets with zero taken branch!
                "505:",
                "fmov d16, x9",
                "ins v16.d[1], x10",
                "fmov d17, x11",
                "ins v17.d[1], x12",
                "movz x14, #0x0201",
                "movk x14, #0x0804, lsl #16",
                "movk x14, #0x2010, lsl #32",
                "movk x14, #0x8040, lsl #48",
                "dup v18.2d, x14",
                $bitset_inv,
                "movi v19.16b, #7",
                "and x3, x0, #0xfff",
                "cmp x3, #0xfc0",
                "b.hi 55f",
                "mov x2, x0",
                "ldr q0, [x0]",
                "ldr q1, [x0, #16]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "ushr v4.16b, v1.16b, #3",
                "and v5.16b, v1.16b, v19.16b",
                "tbl v4.16b, {{v16.16b, v17.16b}}, v4.16b",
                "tbl v5.16b, {{v18.16b}}, v5.16b",
                "cmtst v4.16b, v4.16b, v5.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 18b",
                "ldr q0, [x0, #32]",
                "ldr q1, [x0, #48]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "ushr v4.16b, v1.16b, #3",
                "and v5.16b, v1.16b, v19.16b",
                "tbl v4.16b, {{v16.16b, v17.16b}}, v4.16b",
                "tbl v5.16b, {{v18.16b}}, v5.16b",
                "cmtst v4.16b, v4.16b, v5.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 519f",
                "and x2, x0, #-64",
                "add x2, x2, #64",
                ".p2align 4",
                "52:",
                "ldr q0, [x2]",
                "ldr q1, [x2, #16]",
                "ldr q20, [x2, #32]",
                "ldr q21, [x2, #48]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "ushr v4.16b, v1.16b, #3",
                "and v5.16b, v1.16b, v19.16b",
                "tbl v4.16b, {{v16.16b, v17.16b}}, v4.16b",
                "tbl v5.16b, {{v18.16b}}, v5.16b",
                "cmtst v4.16b, v4.16b, v5.16b",
                "ushr v22.16b, v20.16b, #3",
                "and v23.16b, v20.16b, v19.16b",
                "tbl v22.16b, {{v16.16b, v17.16b}}, v22.16b",
                "tbl v23.16b, {{v18.16b}}, v23.16b",
                "cmtst v22.16b, v22.16b, v23.16b",
                "ushr v24.16b, v21.16b, #3",
                "and v25.16b, v21.16b, v19.16b",
                "tbl v24.16b, {{v16.16b, v17.16b}}, v24.16b",
                "tbl v25.16b, {{v18.16b}}, v25.16b",
                "cmtst v24.16b, v24.16b, v25.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "orr v7.16b, v22.16b, v24.16b",
                "orr v26.16b, v6.16b, v7.16b",
                "addp d26, v26.2d",
                "fmov x4, d26",
                "cbnz x4, 53f",
                "add x2, x2, #64",
                "b 52b",
                "519:",
                "add x2, x0, #32",
                "b 18b",
                "53:",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 18b",
                "add x2, x2, #32",
                "mov v2.16b, v22.16b",
                "mov v4.16b, v24.16b",
                "b 18b",
                "55:",
                "and x2, x0, #-16",
                "lsl x4, x0, #2",
                "ldr q0, [x2]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "shrn v2.8b, v2.8h, #4",
                "fmov x5, d2",
                "lsr x5, x5, x4",
                "cbnz x5, 91b",
                "add x2, x2, #16",
                "551:",
                "tst x2, #63",
                "b.eq 52b",
                "ldr q0, [x2]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "addp d6, v2.2d",
                "fmov x4, d6",
                "cbnz x4, 92b",
                "add x2, x2, #16",
                "b 551b",
                // Cold non-ASCII (`>= 0x80`) bitset handlers kept out of the hot `501:` -> `505:` path.
                "502:",
                "lsl x14, x13, x8",
                "tst x8, #64",
                "csel x16, x14, xzr, eq",
                "csel x17, x14, xzr, ne",
                "orr x11, x11, x16",
                "orr x12, x12, x17",
                "b 503b",
                "504:",
                "lsl x4, x13, x3",
                "tst x3, #64",
                "csel x5, x4, xzr, eq",
                "csel x6, x4, xzr, ne",
                "orr x11, x11, x5",
                "orr x12, x12, x6",
                "b 506b",
                kernel_section_align!(),
                $($sym_name = sym $sym_path,)*
            )
        }

        #[cfg(feature = "mte-safe")]
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, _set: *const u8) -> $ret_ty {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "ldrb w8, [x1]",
                "cbz w8, 98f",
                $bitset_init,
                "mov x10, #0",
                "mov x11, #0",
                "mov x12, #0",
                "mov x13, #1",
                "mov x2, x1",
                "501:",
                "lsl x14, x13, x8",
                "lsr x15, x8, #6",
                "cmp x15, #1",
                "csel x16, x14, xzr, lo",
                "csel x17, x14, xzr, eq",
                "orr x9, x9, x16",
                "orr x10, x10, x17",
                "cmp x15, #2",
                "csel x16, x14, xzr, eq",
                "csel x17, x14, xzr, hi",
                "orr x11, x11, x16",
                "orr x12, x12, x17",
                "ldrb w8, [x2, #1]!",
                "cbnz w8, 501b",
                "fmov d16, x9",
                "ins v16.d[1], x10",
                "fmov d17, x11",
                "ins v17.d[1], x12",
                "movz x14, #0x0201",
                "movk x14, #0x0804, lsl #16",
                "movk x14, #0x2010, lsl #32",
                "movk x14, #0x8040, lsl #48",
                "dup v18.2d, x14",
                $bitset_inv,
                "movi v19.16b, #7",
                // Strictly 16B-aligned-only granule-by-granule NEON `tbl` scan.
                "and x2, x0, #-16",
                "lsl x4, x0, #2",
                "ldr q0, [x2]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "shrn v2.8b, v2.8h, #4",
                "fmov x5, d2",
                "lsr x5, x5, x4",
                "cbnz x5, 91f",
                ".p2align 4",
                "52:",
                "add x2, x2, #16",
                "ldr q0, [x2]",
                "ushr v2.16b, v0.16b, #3",
                "and v3.16b, v0.16b, v19.16b",
                "tbl v2.16b, {{v16.16b, v17.16b}}, v2.16b",
                "tbl v3.16b, {{v18.16b}}, v3.16b",
                "cmtst v2.16b, v2.16b, v3.16b",
                "addp d6, v2.2d",
                "fmov x4, d6",
                "cbz x4, 52b",
                "shrn v2.8b, v2.8h, #4",
                "fmov x5, d2",
                "rbit x5, x5",
                "clz x5, x5",
                "add x2, x2, x5, lsr #2",
                $ret_at_ptr,
                "91:",
                "rbit x5, x5",
                "clz x5, x5",
                $ret_at_off,
                "98:",
                $empty_set,
                kernel_section_align!(),
                $($sym_name = sym $sym_path,)*
            )
        }
    };
}

/// Shared `AArch64` NEON `strcspn` / `strpbrk` wrapper supplying stop-polarity Tier 1a/1b
/// (`1..=2B` `cmeq` and `3..=4B` `cmeq` + `cmhs`) to [`impl_spn_body!`].
macro_rules! impl_strcspn_kernel {
    (
        fn_name = $fn_name:ident,
        ret_ty = $ret_ty:ty,
        empty_set = $empty_set:literal,
        ret_at_ptr = $ret_at_ptr:literal,
        ret_at_off = $ret_at_off:literal,
        syms = [$($sym_name:ident = sym $sym_path:path),* $(,)?],
    ) => {
        impl_spn_body!(
            fn_name = $fn_name,
            ret_ty = $ret_ty,
            empty_set = $empty_set,
            bitset_init = "mov x9, #1",
            bitset_inv = "",
            pre_18 = "",
            pre_92 = "",
            ret_at_ptr = $ret_at_ptr,
            ret_at_off = $ret_at_off,
            syms = [$($sym_name = sym $sym_path),*],
            tier1 = [
                // === Tier 1a: 1..=2 byte reject/accept set (+ NUL) ===
                ".p2align 4",
                "10:",
                "mov w9, w8",
                "11:",
                "dup v16.16b, w8",
                "dup v17.16b, w9",
                "and x3, x0, #0xfff",
                "cmp x3, #0xfe0",
                "b.hi 15f",
                "mov x2, x0",
                "ldr q0, [x0]",
                "ldr q1, [x0, #16]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v0.16b, v16.16b",
                "cmeq v4.16b, v0.16b, v17.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "orr v2.16b, v2.16b, v4.16b",
                "cmeq v4.16b, v1.16b, #0",
                "cmeq v5.16b, v1.16b, v16.16b",
                "cmeq v6.16b, v1.16b, v17.16b",
                "orr v4.16b, v4.16b, v5.16b",
                "orr v4.16b, v4.16b, v6.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 18f",
                "and x2, x0, #-32",
                "add x2, x2, #32",
                ".p2align 4",
                "12:",
                "ldr q0, [x2]",
                "ldr q1, [x2, #16]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v0.16b, v16.16b",
                "cmeq v4.16b, v0.16b, v17.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "orr v2.16b, v2.16b, v4.16b",
                "cmeq v4.16b, v1.16b, #0",
                "cmeq v5.16b, v1.16b, v16.16b",
                "cmeq v6.16b, v1.16b, v17.16b",
                "orr v4.16b, v4.16b, v5.16b",
                "orr v4.16b, v4.16b, v6.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 18f",
                "add x2, x2, #32",
                "b 12b",
                "15:",
                "and x2, x0, #-16",
                "lsl x4, x0, #2",
                "ldr q0, [x2]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v0.16b, v16.16b",
                "cmeq v4.16b, v0.16b, v17.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "orr v2.16b, v2.16b, v4.16b",
                "shrn v2.8b, v2.8h, #4",
                "fmov x5, d2",
                "lsr x5, x5, x4",
                "cbnz x5, 91f",
                "add x2, x2, #16",
                "tst x2, #31",
                "b.eq 12b",
                "ldr q0, [x2]",
                "cmeq v2.16b, v0.16b, #0",
                "cmeq v3.16b, v0.16b, v16.16b",
                "cmeq v4.16b, v0.16b, v17.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "orr v2.16b, v2.16b, v4.16b",
                "addp d6, v2.2d",
                "fmov x4, d6",
                "cbnz x4, 92f",
                "add x2, x2, #16",
                "b 12b",
                // === Tier 1b: 3..=4 byte set (+ NUL via `cmhs(cmeq(v, c0), v)`) ===
                ".p2align 4",
                "20:",
                "mov w11, w10",
                "21:",
                "dup v16.16b, w8",
                "dup v17.16b, w9",
                "dup v18.16b, w10",
                "dup v19.16b, w11",
                "and x3, x0, #0xfff",
                "cmp x3, #0xfe0",
                "b.hi 25f",
                "mov x2, x0",
                "ldr q0, [x0]",
                "ldr q1, [x0, #16]",
                "cmeq v2.16b, v0.16b, v16.16b",
                "cmeq v3.16b, v0.16b, v17.16b",
                "cmeq v4.16b, v0.16b, v18.16b",
                "cmeq v5.16b, v0.16b, v19.16b",
                "cmhs v2.16b, v2.16b, v0.16b",
                "orr v3.16b, v3.16b, v4.16b",
                "orr v3.16b, v3.16b, v5.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "cmeq v4.16b, v1.16b, v16.16b",
                "cmeq v5.16b, v1.16b, v17.16b",
                "cmeq v6.16b, v1.16b, v18.16b",
                "cmeq v7.16b, v1.16b, v19.16b",
                "cmhs v4.16b, v4.16b, v1.16b",
                "orr v5.16b, v5.16b, v6.16b",
                "orr v5.16b, v5.16b, v7.16b",
                "orr v4.16b, v4.16b, v5.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 18f",
                "and x2, x0, #-32",
                "add x2, x2, #32",
                ".p2align 4",
                "22:",
                "ldr q0, [x2]",
                "ldr q1, [x2, #16]",
                "cmeq v2.16b, v0.16b, v16.16b",
                "cmeq v3.16b, v0.16b, v17.16b",
                "cmeq v4.16b, v0.16b, v18.16b",
                "cmeq v5.16b, v0.16b, v19.16b",
                "cmhs v2.16b, v2.16b, v0.16b",
                "orr v3.16b, v3.16b, v4.16b",
                "orr v3.16b, v3.16b, v5.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "cmeq v4.16b, v1.16b, v16.16b",
                "cmeq v5.16b, v1.16b, v17.16b",
                "cmeq v6.16b, v1.16b, v18.16b",
                "cmeq v7.16b, v1.16b, v19.16b",
                "cmhs v4.16b, v4.16b, v1.16b",
                "orr v5.16b, v5.16b, v6.16b",
                "orr v5.16b, v5.16b, v7.16b",
                "orr v4.16b, v4.16b, v5.16b",
                "orr v6.16b, v2.16b, v4.16b",
                "addp d6, v6.2d",
                "fmov x4, d6",
                "cbnz x4, 18f",
                "add x2, x2, #32",
                "b 22b",
                "25:",
                "and x2, x0, #-16",
                "lsl x4, x0, #2",
                "ldr q0, [x2]",
                "cmeq v2.16b, v0.16b, v16.16b",
                "cmeq v3.16b, v0.16b, v17.16b",
                "cmeq v4.16b, v0.16b, v18.16b",
                "cmeq v5.16b, v0.16b, v19.16b",
                "cmhs v2.16b, v2.16b, v0.16b",
                "orr v3.16b, v3.16b, v4.16b",
                "orr v3.16b, v3.16b, v5.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "shrn v2.8b, v2.8h, #4",
                "fmov x5, d2",
                "lsr x5, x5, x4",
                "cbnz x5, 91f",
                "add x2, x2, #16",
                "tst x2, #31",
                "b.eq 22b",
                "ldr q0, [x2]",
                "cmeq v2.16b, v0.16b, v16.16b",
                "cmeq v3.16b, v0.16b, v17.16b",
                "cmeq v4.16b, v0.16b, v18.16b",
                "cmeq v5.16b, v0.16b, v19.16b",
                "cmhs v2.16b, v2.16b, v0.16b",
                "orr v3.16b, v3.16b, v4.16b",
                "orr v3.16b, v3.16b, v5.16b",
                "orr v2.16b, v2.16b, v3.16b",
                "addp d6, v2.2d",
                "fmov x4, d6",
                "cbnz x4, 92f",
                "add x2, x2, #16",
                "b 22b",
            ],
        );
    };
}

/// Shared `AArch64` NEON `strchr` / `strchrnul` kernel generator (default + `mte-safe`).
///
/// `$resolve_hit` runs immediately before each `ret` with `x0` pointing at the first byte equal
/// to `(c as u8)` or NUL (`strchr` checks `[x0] == (w1 & 0xff)` and zeros `x0` on NUL mismatch;
/// `strchrnul` leaves `""` to return `x0` directly).
///
/// The first check differs by core and comes in as three pieces that belong together:
/// - `tier1`: scans from `x0`, branches to `10:` on a miss, and leaves the hit's 16B block in `x0` and
///   its nibble syndrome in `x3`. `cmhs(cmeq(b, c), b)` is 0xFF iff `(b == c) || (b == 0)`.
/// - `tier2_first` / `tier2_first_hit`: the `16..31B` step, for a 16B `tier1`.
macro_rules! impl_strchr_body {
    (
        fn_name = $fn_name:ident,
        resolve_hit = $resolve_hit:literal,
        tier1 = [$($tier1:literal),+ $(,)?],
        tier2_first = [$($tier2_first:literal),* $(,)?],
        tier2_first_hit = [$($tier2_first_hit:literal),* $(,)?],
    ) => {
        #[cfg(not(feature = "mte-safe"))]
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, _c: i32) -> *const u8 {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "dup v0.16b, w1",
                "and x2, x0, #0xfff",
                "cmp x2, #0xfc0",
                "b.hi 80f",
                // Tier 1.
                $($tier1,)+
                "rbit x3, x3",
                "clz x3, x3",
                "add x0, x0, x3, lsr #2",
                $resolve_hit,
                "ret",
                // Tier 2: the rest of bytes 16..63 (already verified page-safe by `0xfc0` check!) in
                // fall-through 16B steps into Tier 3 with zero taken branch on >= 64B strings.
                ".p2align 4",
                "10:",
                $($tier2_first,)*
                "ldr q1, [x0, #32]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "cbnz x3, 14f",
                "ldr q1, [x0, #48]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "cbnz x3, 15f",
                // Tier 3: 64+ bytes — cache-line-aligned 64B/iter NEON `cmeq` + `cmhs` loop (`umaxp`
                // preserves per-half non-zero in `d20` for instant exit half selection). 32B-aligned
                // loop start avoids Neoverse N3 16-mod-32 fetch-window stalls.
                "and x2, x0, #-64",
                "add x2, x2, #64",
                ".p2align 5",
                "21:",
                "ldr q1, [x2]",
                "ldr q2, [x2, #16]",
                "cmeq v5.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v5.16b, v1.16b",
                "cmeq v6.16b, v2.16b, v0.16b",
                "cmhs v2.16b, v6.16b, v2.16b",
                "ldr q3, [x2, #32]",
                "ldr q4, [x2, #48]",
                "cmeq v16.16b, v3.16b, v0.16b",
                "cmhs v3.16b, v16.16b, v3.16b",
                "cmeq v17.16b, v4.16b, v0.16b",
                "cmhs v4.16b, v17.16b, v4.16b",
                "orr v18.16b, v1.16b, v2.16b",
                "orr v19.16b, v3.16b, v4.16b",
                "umaxp v20.16b, v18.16b, v19.16b",
                "addp d21, v20.2d",
                "fmov x3, d21",
                "add x2, x2, #64",
                "cbz x3, 21b",
                // 64B exit: `d20` is non-zero iff hit/NUL is in first 32B (`v1, v2`).
                "sub x2, x2, #64",
                "fmov x4, d20",
                "cbnz x4, 22f",
                "mov v1.16b, v3.16b",
                "mov v2.16b, v4.16b",
                "add x2, x2, #32",
                "22:",
                "shrn v1.8b, v1.8h, #4",
                "shrn v2.8b, v2.8h, #4",
                "fmov x3, d1",
                "fmov x4, d2",
                "cmp x3, #0",
                "csel x3, x4, x3, eq",
                "add x5, x2, #16",
                "csel x2, x5, x2, eq",
                "23:",
                "rbit x3, x3",
                "clz x3, x3",
                "add x0, x2, x3, lsr #2",
                $resolve_hit,
                "ret",
                // Tier 2 hit/NUL:
                ".p2align 4",
                $($tier2_first_hit,)*
                "14:",
                "add x2, x0, #32",
                "b 23b",
                "15:",
                "add x2, x0, #48",
                "b 23b",
                // Cold page-cross path: `(s & 0xfff) > 0xfc0`.
                ".p2align 4",
                "80:",
                "and x2, x0, #-16",
                "lsl x4, x0, #2",
                "ldr q1, [x2]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "lsr x3, x3, x4",
                "cbz x3, 81f",
                "rbit x3, x3",
                "clz x3, x3",
                "add x0, x0, x3, lsr #2",
                $resolve_hit,
                "ret",
                "81:",
                "add x2, x2, #16",
                "tst x2, #63",
                "b.eq 21b",
                "ldr q1, [x2]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "cbz x3, 81b",
                "rbit x3, x3",
                "clz x3, x3",
                "add x0, x2, x3, lsr #2",
                $resolve_hit,
                "ret",
                kernel_section_align!(),
            )
        }

        #[cfg(feature = "mte-safe")]
        #[must_use]
        #[unsafe(naked)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, _c: i32) -> *const u8 {
            core::arch::naked_asm!(
                "hint #34", // bti c
                "dup v0.16b, w1",
                "and x2, x0, #-16",
                "lsl x4, x0, #2",
                "ldr q1, [x2]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "lsr x3, x3, x4",
                "cbz x3, 1f",
                "rbit x3, x3",
                "clz x3, x3",
                "add x0, x0, x3, lsr #2",
                $resolve_hit,
                "ret",
                ".p2align 4",
                "1:",
                "add x2, x2, #16",
                "ldr q1, [x2]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "addp d4, v1.2d",
                "fmov x3, d4",
                "cbz x3, 1b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "rbit x3, x3",
                "clz x3, x3",
                "add x0, x2, x3, lsr #2",
                $resolve_hit,
                "ret",
                kernel_section_align!(),
            )
        }
    };
}

/// Apple cores: 16B Tier 1 (5 vector ops), then a `16..31B` step.
#[cfg(target_vendor = "apple")]
macro_rules! impl_strchr_kernel {
    (fn_name = $fn_name:ident, resolve_hit = $resolve_hit:literal $(,)?) => {
        impl_strchr_body!(
            fn_name = $fn_name,
            resolve_hit = $resolve_hit,
            tier1 = [
                "ldr q1, [x0]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "cbz x3, 10f",
            ],
            tier2_first = [
                "ldr q1, [x0, #16]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "shrn v1.8b, v1.8h, #4",
                "fmov x3, d1",
                "cbnz x3, 13f",
            ],
            tier2_first_hit = ["13:", "add x2, x0, #16", "b 23b"],
        );
    };
}

/// Elsewhere: 32B Tier 1. Half of fleet strings end within 16B, so a branch there mispredicts on every
/// other miss (Neoverse N3 fleet miss 18.4 -> 13.5 ns, hit 2.8 -> 3.3 ns; glibc 18.4 and 7.2 ns).
#[cfg(not(target_vendor = "apple"))]
macro_rules! impl_strchr_kernel {
    (fn_name = $fn_name:ident, resolve_hit = $resolve_hit:literal $(,)?) => {
        impl_strchr_body!(
            fn_name = $fn_name,
            resolve_hit = $resolve_hit,
            tier1 = [
                "ldr q1, [x0]",
                "ldr q2, [x0, #16]",
                "cmeq v3.16b, v1.16b, v0.16b",
                "cmeq v4.16b, v2.16b, v0.16b",
                "cmhs v1.16b, v3.16b, v1.16b",
                "cmhs v2.16b, v4.16b, v2.16b",
                "shrn v1.8b, v1.8h, #4",
                "shrn v2.8b, v2.8h, #4",
                "fmov x3, d1",
                "fmov x4, d2",
                "orr x5, x3, x4",
                "cbz x5, 10f",
                "add x5, x0, #16",
                "cmp x3, #0",
                "csel x3, x4, x3, eq",
                "csel x0, x5, x0, eq",
            ],
            tier2_first = [],
            tier2_first_hit = [],
        );
    };
}

mod memccpy;
mod memchr;
mod memcmp;
mod memcpy;
mod memmem;
mod memmove;
mod memrchr;
mod memset;
mod stpcpy;
mod stpncpy;
mod strchr;
mod strchrnul;
mod strcmp;
mod strcpy;
mod strcspn;
mod strlen;
mod strncmp;
mod strncpy;
mod strnlen;
mod strpbrk;
mod strrchr;
mod strspn;
mod strstr;

pub use memccpy::memccpy;
pub use memchr::memchr;
pub use memcmp::memcmp;
pub use memcpy::memcpy;
pub use memmem::memmem;
pub use memmove::memmove;
pub use memrchr::memrchr;
pub use memset::memset;
pub use stpcpy::stpcpy;
pub use stpncpy::stpncpy;
pub use strchr::strchr;
pub use strchrnul::strchrnul;
pub use strcmp::strcmp;
pub use strcpy::strcpy;
pub use strcspn::strcspn;
pub use strlen::strlen;
pub use strncmp::strncmp;
pub use strncpy::strncpy;
pub use strnlen::strnlen;
pub use strpbrk::strpbrk;
pub use strrchr::strrchr;
pub use strspn::strspn;
pub use strstr::strstr;
