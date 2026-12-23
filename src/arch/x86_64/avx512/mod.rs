//! `x86_64` AVX-512 (`x86-64-v4`: AVX512F + AVX512BW + AVX512VL + AVX512DQ + BMI1 + BMI2 + LZCNT)
//! straight-assembly (`#[unsafe(naked)]`) kernels.
//!
//! All kernels avoid `ymm0..15`/`zmm0..15` entirely (using `xmm16..zmm31` and opmask registers
//! `k0..k7`, plus 128-bit `xmm1` for `vpcmpistri` in `strspn`/`strcspn`/`strpbrk`, which leaves
//! upper bits zero), so they require zero `vzeroupper` instructions on exit.
//!
//! Memory-access rules shared by every kernel here (measured on Sapphire Rapids and Zen 4):
//! - Masked-off lanes that touch an unmapped, untouched, or read-only page (e.g. copy-on-write after
//!   `fork`) take a ~100–160 ns microcode assist, and a masked store (`vmovdqu8 [mem]{k}`) cannot
//!   forward to the caller's later loads of `dst` (~5 ns per call). Only `memset` uses masked
//!   stores, where removing size-class mispredicts outweighs that (see its docs).
//! - Masked accesses only inside a window proven to stay on one 4 KiB page
//!   (`(p ^ (p + w - 1)) & 0x1000`), with an assist-free cold path otherwise; never with `k = 0`
//!   on a possibly-null pointer.
//! - Overlapping short stores in `memcpy` and the string copies run tail-first /
//!   head-last, so a caller's later load of `dst[0..8)` forwards from one store that covers it
//!   from offset 0. `memmove` stores head-first instead (see `copy_33_512!`).
//! - On Sapphire Rapids a 512-bit store forwards only to loads within its low 32 bytes (a 256-bit
//!   store forwards to any 8-byte-aligned load inside it), so reading bytes `32..64` of a fresh
//!   64B store takes ~10 ns instead of ~4.7 ns. Using 4x `ymm` stores for `65..=128B` copies avoids
//!   that but costs ~0.67 ns per call, so they stay `zmm`.
//!
//! Short paths: kernels start on a 64B cache line (`kernel_section_align!`), and on Zen 5 a short
//! path whose `ret` ends in a second line costs about a cycle per call. Two ways to save bytes:
//! `page_cross_stub!` (4 bytes), and `eax` for the page offset (`and`/`cmp` with an immediate are a
//! byte shorter). This fits `strchrnul`, `memchr` and `memrchr` in one line, which the
//! `short_paths_fit_one_cache_line` test checks. `strcmp` gained nothing from it and `strchr`
//! cannot fit. Not measured on Intel.
//!
//! Tried and rejected on Sapphire Rapids: VEX `ymm` short paths (with `vzeroupper`) in front of the
//! EVEX `zmm` loops, for `strchr`, `strchrnul`, `memrchr`, `strcmp` and `strncmp`. All five got
//! slower at `32..256B`.
//!
//! Not benchmarked on Skylake-SP, Cascade Lake or Ice Lake, which lower their clocks for 512-bit
//! code; generic builds still select these kernels there.

/// Jump to the cold path at `80:`, placed right after a kernel's short path under the same label.
/// Numeric labels bind to the nearest definition, so the kernel's page-cross branch to `80f` reaches
/// this stub in its 2-byte form instead of the far cold path in its 6-byte form.
macro_rules! page_cross_stub {
    () => {
        "80:\njmp 80f"
    };
}

/// 64B cache-line-aligned 256B/iter AVX-512 non-temporal fill (`zmm16` -> `[rdi, rdi + rdx)`),
/// shared by `memset` and `impl_strncpy_kernel!` (`strncpy`/`stpncpy` zero-pad).
///
/// Preconditions: `rdx > 256`, `zmm16` holds the replicated fill byte, `rax` holds the return
/// value. Uses local labels `71..=76`; clobbers `rdi`, `rcx`, `r8` (no `ymm0..15` touched).
macro_rules! nt_fill_zmm {
    () => {
        concat!(
            "lea r8, [rdi + rdx]\n",
            "test edi, 63\n",
            "je 71f\n",
            "vmovdqu64 zmmword ptr [rdi], zmm16\n",
            "add rdi, 64\n",
            "and rdi, -64\n",
            "71:\n",
            "lea rcx, [r8 - 256]\n",
            "cmp rdi, rcx\n",
            "ja 73f\n",
            ".p2align 5\n",
            "72:\n",
            "vmovntdq zmmword ptr [rdi], zmm16\n",
            "vmovntdq zmmword ptr [rdi + 64], zmm16\n",
            "vmovntdq zmmword ptr [rdi + 128], zmm16\n",
            "vmovntdq zmmword ptr [rdi + 192], zmm16\n",
            "add rdi, 256\n",
            "cmp rdi, rcx\n",
            "jbe 72b\n",
            "73:\n",
            "lea rcx, [r8 - 64]\n",
            "cmp rdi, rcx\n",
            "ja 75f\n",
            "74:\n",
            "vmovntdq zmmword ptr [rdi], zmm16\n",
            "add rdi, 64\n",
            "cmp rdi, rcx\n",
            "jbe 74b\n",
            "75:\n",
            "sfence\n",
            "cmp rdi, r8\n",
            "je 76f\n",
            "vmovdqu64 zmmword ptr [r8 - 64], zmm16\n",
            "76:\n",
            "ret",
        )
    };
}

/// Compares the 256 bytes at `$a` and `$b` for `strcmp` and `strncmp`: sets CF if all are equal and none
/// is NUL. Otherwise `k1..k4` = equal bytes per 64B, each meaningful only if the ones before are all
/// ones, and `zmm16..19` = the bytes at `$a`. Clobbers `zmm20`, `zmm21` and `k0`.
macro_rules! cmp_block_256 {
    ($a:literal, $b:literal) => {
        concat!(
            "vmovdqu64 zmm16, zmmword ptr [", $a, "]\n",
            "vmovdqu64 zmm17, zmmword ptr [", $a, " + 64]\n",
            "vmovdqu64 zmm18, zmmword ptr [", $a, " + 128]\n",
            "vmovdqu64 zmm19, zmmword ptr [", $a, " + 192]\n",
            "vpcmpeqb k1, zmm16, zmmword ptr [", $b, "]\n",
            "vpcmpeqb k2{{k1}}, zmm17, zmmword ptr [", $b, " + 64]\n",
            "vpcmpeqb k3{{k2}}, zmm18, zmmword ptr [", $b, " + 128]\n",
            "vpcmpeqb k4{{k3}}, zmm19, zmmword ptr [", $b, " + 192]\n",
            "vpminub zmm20, zmm16, zmm17\n",
            "vpminub zmm21, zmm18, zmm19\n",
            "vpminub zmm20, zmm20, zmm21\n",
            "vptestmb k0{{k4}}, zmm20, zmm20\n",
            "kortestq k0, k0\n",
        )
    };
}

/// Loads the 64B-aligned 256 bytes at `$at` and compares them with the zero in `zmm16`: `k1` = NULs in
/// either of the first two 64B, `k2` = in either of the last two. `zmm17` and `zmm19` = the first and third
/// 64B, from which the caller tells the halves apart. Clobbers `zmm18` and `zmm20`.
macro_rules! nul_block_256 {
    ($at:literal) => {
        concat!(
            "vmovdqa64 zmm17, zmmword ptr [", $at, "]\n",
            "vpminub zmm18, zmm17, zmmword ptr [", $at, " + 64]\n",
            "vmovdqa64 zmm19, zmmword ptr [", $at, " + 128]\n",
            "vpminub zmm20, zmm19, zmmword ptr [", $at, " + 192]\n",
            "vpcmpeqb k1, zmm16, zmm18\n",
            "vpcmpeqb k2, zmm16, zmm20\n",
        )
    };
}

/// XORs the 128 bytes at `$a` and `$b`, and at `$a2` and `$b2`, into the four lanes `zmm16..19` and clears
/// ZF if any byte differs. Clobbers `zmm20` and `k0`.
macro_rules! xor_lanes_256 {
    ($a:literal, $b:literal, $a2:literal, $b2:literal) => {
        concat!(
            "vmovdqu64 zmm16, zmmword ptr [", $a, "]\n",
            "vpxorq zmm16, zmm16, zmmword ptr [", $b, "]\n",
            "vmovdqu64 zmm17, zmmword ptr [", $a, " + 64]\n",
            "vpxorq zmm17, zmm17, zmmword ptr [", $b, " + 64]\n",
            "vmovdqu64 zmm18, zmmword ptr [", $a2, "]\n",
            "vpxorq zmm18, zmm18, zmmword ptr [", $b2, "]\n",
            "vmovdqu64 zmm19, zmmword ptr [", $a2, " + 64]\n",
            "vpxorq zmm19, zmm19, zmmword ptr [", $b2, " + 64]\n",
            "vporq zmm20, zmm16, zmm17\n",
            "vpternlogq zmm20, zmm18, zmm19, 0xfe\n",
            "vptestmq k0, zmm20, zmm20\n",
            "kortestw k0, k0\n",
        )
    };
}

/// Shared AVX-512 `strchr` / `strchrnul` kernel generator: scans for the first byte that is
/// `(c as u8)` or NUL. Uses `zmm16..24` and `k0..k4` only (zero `vzeroupper` needed).
///
/// - Tier 1 (`0..31B`, ~73% of fleet): one unaligned 32B EVEX check (a 64B one almost always splits
///   a cache line).
/// - Tier 2 (`32..287B`): one fused unaligned check resolved without branches. Stepping to a 256B
///   boundary first costs a mispredict per call, because the alignment of `s` is random.
/// - Tier 3 (`>= 288B`): 256B-aligned 256B/iter loop (`256 | 4096`, strictly page-safe) with a
///   branchless resolver.
///
/// `$ret_rdi` / `$ret_rcx` turn the hit offset `rax` from `rdi` / `rcx` into the return value: just
/// the pointer for `strchrnul`; `strchr` reads the byte back and returns null if it is not `c`.
///
/// `entry = one_line` (`strchrnul`) makes entry to `ret` exactly 64 bytes, one cache line (see the
/// module docs). At 70 bytes a fleet hit cost a cycle more on Zen 5 (2.04 vs 1.81 ns; glibc 1.81),
/// and the same code moved 16 bytes forward costs it again. In `vs_glibc`, both this and glibc's
/// version switch between two speeds from run to run: 1.58 -> 1.43 (glibc 1.42) in the fast one,
/// 2.07 -> 1.82 (glibc 1.82) in the slow one, so compare many runs. `entry = plain` is for `strchr`,
/// which needs 74 bytes; `one_line` only made its misses 0.1-0.2 ns slower.
macro_rules! impl_strchr_kernel {
    (
        fn_name = $fn_name:ident,
        entry = one_line,
        ret_rdi = $ret_rdi:literal,
        ret_rcx = $ret_rcx:literal,
    ) => {
        impl_strchr_kernel!(@ $fn_name, "eax", "ecx", page_cross_stub!(), $ret_rdi, $ret_rcx);
    };
    (
        fn_name = $fn_name:ident,
        entry = plain,
        ret_rdi = $ret_rdi:literal,
        ret_rcx = $ret_rcx:literal,
    ) => {
        impl_strchr_kernel!(@ $fn_name, "ecx", "eax", "", $ret_rdi, $ret_rcx);
    };
    (@ $fn_name:ident, $off:literal, $mask:literal, $stub:expr, $ret_rdi:literal, $ret_rcx:literal) => {
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, _c: i32) -> *const u8 {
            core::arch::naked_asm!(
                "endbr64",
                "vpbroadcastb zmm16, esi",
                concat!("mov ", $off, ", edi"),
                concat!("and ", $off, ", 0xfff"),
                concat!("cmp ", $off, ", 0xfe0"),
                "ja 80f",
                "vmovdqu64 ymm17, ymmword ptr [rdi]",
                "vpxorq ymm18, ymm16, ymm17",
                "vpminub ymm18, ymm17, ymm18",
                "vptestnmb k0, ymm18, ymm18",
                concat!("kmovd ", $mask, ", k0"),
                concat!("test ", $mask, ", ", $mask),
                "je 10f",
                "17:",
                concat!("tzcnt eax, ", $mask),
                $ret_rdi,
                "ret",
                $stub,
                // Tier 2: page-safe up to page offset `0xee0`.
                ".p2align 4",
                "10:",
                concat!("cmp ", $off, ", 0xee0"),
                "ja 82f",
                "vmovdqu64 zmm17, zmmword ptr [rdi + 32]",
                "vmovdqu64 zmm18, zmmword ptr [rdi + 96]",
                "vmovdqu64 zmm19, zmmword ptr [rdi + 160]",
                "vmovdqu64 zmm20, zmmword ptr [rdi + 224]",
                "vpxorq zmm21, zmm16, zmm17",
                "vpminub zmm21, zmm17, zmm21",
                "vptestnmb k0, zmm21, zmm21",
                "vpxorq zmm22, zmm16, zmm18",
                "vpminub zmm22, zmm18, zmm22",
                "vptestnmb k1, zmm22, zmm22",
                "vpxorq zmm23, zmm16, zmm19",
                "vpminub zmm23, zmm19, zmm23",
                "vptestnmb k2, zmm23, zmm23",
                "vpxorq zmm24, zmm16, zmm20",
                "vpminub zmm24, zmm20, zmm24",
                "vptestnmb k3, zmm24, zmm24",
                "kmovq rax, k0",
                "kmovq rcx, k1",
                "kmovq rdx, k2",
                "kmovq r9, k3",
                "mov r8, rax",
                "or r8, rcx",
                "or r8, rdx",
                "or r8, r9",
                "je 19f",
                "tzcnt r9, r9",
                "add r9d, 224",
                "tzcnt rdx, rdx",
                "lea edx, [rdx + 160]",
                "cmovc edx, r9d",
                "tzcnt rcx, rcx",
                "lea ecx, [rcx + 96]",
                "cmovc ecx, edx",
                "tzcnt rax, rax",
                "lea eax, [rax + 32]",
                "cmovc eax, ecx",
                $ret_rdi,
                "ret",
                "19:",
                "lea rcx, [rdi + 288]",
                "and rcx, -256",
                // Tier 3: P0/P5-balanced, zero `korq`.
                ".p2align 5",
                "20:",
                "vmovdqa64 zmm17, zmmword ptr [rcx]",
                "vmovdqa64 zmm18, zmmword ptr [rcx + 64]",
                "vmovdqa64 zmm19, zmmword ptr [rcx + 128]",
                "vmovdqa64 zmm20, zmmword ptr [rcx + 192]",
                "vpcmpneqb k1, zmm17, zmm16",
                "vpxorq zmm22, zmm16, zmm18",
                "vpxorq zmm23, zmm16, zmm19",
                "vpcmpneqb k4{{k1}}, zmm20, zmm16",
                "vpminub zmm18, zmm18, zmm17",
                "vpminub zmm19, zmm23, zmm19",
                "vpminub zmm18, zmm22, zmm18",
                "vpminub zmm20, zmm20, zmm19",
                "vpminub zmm20, zmm20, zmm18",
                "vptestmb k0{{k4}}, zmm20, zmm20",
                "kortestq k0, k0",
                "jnc 21f",
                "add rcx, 256",
                "jmp 20b",
                // First hit/NUL in the 256B block at `rcx` (zero re-loads).
                ".p2align 4",
                "21:",
                "vptestmb k2{{k1}}, zmm17, zmm17",
                "vptestnmb k1, zmm18, zmm18",
                "vptestnmb k3, zmm19, zmm19",
                "kmovq rax, k0",
                "not rax",
                "tzcnt rdx, rax",
                "add edx, 192",
                "kmovq rax, k3",
                "tzcnt rax, rax",
                "lea eax, [rax + 128]",
                "cmovc eax, edx",
                "kmovq rdx, k1",
                "tzcnt rdx, rdx",
                "lea edx, [rdx + 64]",
                "cmovc edx, eax",
                "kmovq rax, k2",
                "not rax",
                "tzcnt rax, rax",
                "cmovc eax, edx",
                $ret_rcx,
                "ret",
                // Cold: the Tier 1 window would cross a 4 KiB page.
                ".p2align 4",
                "80:",
                "mov r8, rdi",
                "and r8, -32",
                "mov ecx, edi",
                "and ecx, 31",
                "vmovdqa64 ymm17, ymmword ptr [r8]",
                "vpxorq ymm18, ymm16, ymm17",
                "vpminub ymm18, ymm17, ymm18",
                "vptestnmb k0, ymm18, ymm18",
                "kmovd eax, k0",
                concat!("shrx ", $mask, ", eax, ecx"),
                concat!("test ", $mask, ", ", $mask),
                "jne 17b",
                "lea rcx, [r8 + 32]",
                "jmp 20b",
                // Cold: the Tier 2 window would cross a 4 KiB page. Aligned steps until 256B-aligned.
                "82:",
                "lea rcx, [rdi + 32]",
                "and rcx, -32",
                "vmovdqa64 ymm17, ymmword ptr [rcx]",
                "vpxorq ymm18, ymm16, ymm17",
                "vpminub ymm18, ymm17, ymm18",
                "vptestnmb k0, ymm18, ymm18",
                "kmovd eax, k0",
                "test eax, eax",
                "jne 84f",
                "add rcx, 32",
                "and rcx, -64",
                "83:",
                "test cl, cl",
                "je 20b",
                "vmovdqa64 zmm17, zmmword ptr [rcx]",
                "vpxorq zmm18, zmm16, zmm17",
                "vpminub zmm18, zmm17, zmm18",
                "vptestnmb k0, zmm18, zmm18",
                "kmovq rax, k0",
                "add rcx, 64",
                "test rax, rax",
                "je 83b",
                "sub rcx, 64",
                "84:",
                "tzcnt rax, rax",
                $ret_rcx,
                "ret",
                kernel_section_align!(),
            )
        }
    };
}

/// 64B cache-line-aligned 256B/iter AVX-512 non-temporal copy (`[rsi, r9)` -> `[rdi, r8)`),
/// shared by `memcpy` and disjoint `memmove`.
///
/// Preconditions: buffers are strictly disjoint, `r8 = rdi + n`, `r9 = rsi + n`, `n > 512`,
/// `rax = orig_dst`. Uses local labels `71..=76`; clobbers `rdi`, `rsi`, `rcx`, `zmm16..19`.
macro_rules! nt_copy_zmm {
    () => {
        concat!(
            "test edi, 63\n",
            "je 71f\n",
            "vmovdqu64 zmm16, zmmword ptr [rsi]\n",
            "vmovdqu64 zmmword ptr [rdi], zmm16\n",
            "sub rsi, rdi\n",
            "add rdi, 64\n",
            "and rdi, -64\n",
            "add rsi, rdi\n",
            "71:\n",
            "lea rcx, [r8 - 256]\n",
            "cmp rdi, rcx\n",
            "ja 73f\n",
            ".p2align 5\n",
            "72:\n",
            "vmovdqu64 zmm16, zmmword ptr [rsi]\n",
            "vmovdqu64 zmm17, zmmword ptr [rsi + 64]\n",
            "vmovdqu64 zmm18, zmmword ptr [rsi + 128]\n",
            "vmovdqu64 zmm19, zmmword ptr [rsi + 192]\n",
            "vmovntdq zmmword ptr [rdi], zmm16\n",
            "vmovntdq zmmword ptr [rdi + 64], zmm17\n",
            "vmovntdq zmmword ptr [rdi + 128], zmm18\n",
            "vmovntdq zmmword ptr [rdi + 192], zmm19\n",
            "add rsi, 256\n",
            "add rdi, 256\n",
            "cmp rdi, rcx\n",
            "jbe 72b\n",
            "73:\n",
            "lea rcx, [r8 - 64]\n",
            "cmp rdi, rcx\n",
            "ja 75f\n",
            "74:\n",
            "vmovdqu64 zmm16, zmmword ptr [rsi]\n",
            "vmovntdq zmmword ptr [rdi], zmm16\n",
            "add rsi, 64\n",
            "add rdi, 64\n",
            "cmp rdi, rcx\n",
            "jbe 74b\n",
            "75:\n",
            "sfence\n",
            "cmp rdi, r8\n",
            "je 76f\n",
            "vmovdqu64 zmm16, zmmword ptr [r9 - 64]\n",
            "vmovdqu64 zmmword ptr [r8 - 64], zmm16\n",
            "76:\n",
            "ret",
        )
    };
}

/// `33..=512B` tiers shared by `memcpy` and `memmove`: entered at local label `20` with
/// `rdx > 32`, continuing at the caller's local label `50` for `rdx > 512`. Every tier loads all
/// its vectors before storing any (so overlapping `memmove` is safe), then stores head-first.
/// The argument orders only the two `33..=64B` stores: `head_last` (`memcpy`) stores the tail
/// first, so a caller's later load of `dst[0..8)` forwards from the one store that covers it
/// even when the tail store overlaps it (`n < 40`); `head_first` (`memmove`) keeps a following
/// call's loads of an overlapping `src` behind the earliest store, which measured faster in
/// tight overlapping loops on Zen 4 (head-last at every size was 1.1–1.35x slower for `64..=512B`).
macro_rules! copy_33_512 {
    (head_last) => {
        copy_33_512!(@
            "vmovdqu64 ymmword ptr [rdi + rdx - 32], ymm17\n",
            "vmovdqu64 ymmword ptr [rdi], ymm16\n"
        )
    };
    (head_first) => {
        copy_33_512!(@
            "vmovdqu64 ymmword ptr [rdi], ymm16\n",
            "vmovdqu64 ymmword ptr [rdi + rdx - 32], ymm17\n"
        )
    };
    (@ $ymm_store_1:literal, $ymm_store_2:literal) => {
        concat!(
            ".p2align 4\n",
            "20:\n",
            "cmp rdx, 64\n",
            "ja 30f\n",
            "vmovdqu64 ymm16, ymmword ptr [rsi]\n",
            "vmovdqu64 ymm17, ymmword ptr [rsi + rdx - 32]\n",
            $ymm_store_1,
            $ymm_store_2,
            "ret\n",
            ".p2align 4\n",
            "30:\n",
            "cmp rdx, 128\n",
            "ja 40f\n",
            "vmovdqu64 zmm16, zmmword ptr [rsi]\n",
            "vmovdqu64 zmm17, zmmword ptr [rsi + rdx - 64]\n",
            "vmovdqu64 zmmword ptr [rdi], zmm16\n",
            "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm17\n",
            "ret\n",
            ".p2align 6\n",
            "40:\n",
            "cmp rdx, 256\n",
            "ja 45f\n",
            "lea r8, [rdi + rdx]\n",
            "lea r9, [rsi + rdx]\n",
            "vmovdqu64 zmm16, zmmword ptr [rsi]\n",
            "vmovdqu64 zmm17, zmmword ptr [rsi + 64]\n",
            "vmovdqu64 zmm18, zmmword ptr [r9 - 128]\n",
            "vmovdqu64 zmm19, zmmword ptr [r9 - 64]\n",
            "vmovdqu64 zmmword ptr [rdi], zmm16\n",
            "vmovdqu64 zmmword ptr [rdi + 64], zmm17\n",
            "vmovdqu64 zmmword ptr [r8 - 128], zmm18\n",
            "vmovdqu64 zmmword ptr [r8 - 64], zmm19\n",
            "ret\n",
            ".p2align 4\n",
            "45:\n",
            "cmp rdx, 512\n",
            "ja 50f\n",
            "vmovdqu64 zmm16, zmmword ptr [rsi]\n",
            "vmovdqu64 zmm17, zmmword ptr [rsi + 64]\n",
            "vmovdqu64 zmm18, zmmword ptr [rsi + 128]\n",
            "vmovdqu64 zmm19, zmmword ptr [rsi + 192]\n",
            "vmovdqu64 zmm20, zmmword ptr [rsi + rdx - 256]\n",
            "vmovdqu64 zmm21, zmmword ptr [rsi + rdx - 192]\n",
            "vmovdqu64 zmm22, zmmword ptr [rsi + rdx - 128]\n",
            "vmovdqu64 zmm23, zmmword ptr [rsi + rdx - 64]\n",
            "vmovdqu64 zmmword ptr [rdi], zmm16\n",
            "vmovdqu64 zmmword ptr [rdi + 64], zmm17\n",
            "vmovdqu64 zmmword ptr [rdi + 128], zmm18\n",
            "vmovdqu64 zmmword ptr [rdi + 192], zmm19\n",
            "vmovdqu64 zmmword ptr [rdi + rdx - 256], zmm20\n",
            "vmovdqu64 zmmword ptr [rdi + rdx - 192], zmm21\n",
            "vmovdqu64 zmmword ptr [rdi + rdx - 128], zmm22\n",
            "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm23\n",
            "ret",
        )
    };
}

/// Exact-length copy of `rcx` bytes (`8..=32` falls through, `1..=7` via local labels `91`/`92`)
/// from `rsi` to `rdi`, emitted right after the caller's `cmp rcx, 8` (`rax` preserved; clobbers
/// `rcx`, `rdx`, `rsi`, `r8`..`r11`). `8..=32` is branchless with 4 overlapping qwords, stored
/// tail-first / head-last so a caller's later load of `dst[0..8)` forwards from one store.
macro_rules! copy_upto_32 {
    () => {
        concat!(
            "jb 91f\n",
            "lea r8, [rcx - 1]\n",
            "shr r8, 1\n",
            "and r8, 8\n",
            "lea r9, [rcx - 8]\n",
            "sub r9, r8\n",
            "mov rdx, qword ptr [rsi]\n",
            "mov r10, qword ptr [rsi + r8]\n",
            "mov r11, qword ptr [rsi + r9]\n",
            "mov rsi, qword ptr [rsi + rcx - 8]\n",
            "mov qword ptr [rdi + rcx - 8], rsi\n",
            "mov qword ptr [rdi + r9], r11\n",
            "mov qword ptr [rdi + r8], r10\n",
            "mov qword ptr [rdi], rdx\n",
            "ret\n",
            "91:\n",
            "cmp rcx, 4\n",
            "jb 92f\n",
            "mov edx, dword ptr [rsi]\n",
            "mov r8d, dword ptr [rsi + rcx - 4]\n",
            "mov dword ptr [rdi + rcx - 4], r8d\n",
            "mov dword ptr [rdi], edx\n",
            "ret\n",
            "92:\n",
            "mov r8, rcx\n",
            "shr r8, 1\n",
            "movzx edx, byte ptr [rsi]\n",
            "movzx r9d, byte ptr [rsi + r8]\n",
            "movzx r10d, byte ptr [rsi + rcx - 1]\n",
            "mov byte ptr [rdi + rcx - 1], r10b\n",
            "mov byte ptr [rdi + r8], r9b\n",
            "mov byte ptr [rdi], dl\n",
            "ret",
        )
    };
}

/// Shared AVX-512 `strcpy` / `stpcpy` kernel generator.
///
/// Uses Tier 1 (`0..31B`) one-shot unaligned 32B EVEX `ymm16` scan + exact-length copy of
/// `nul + 1` bytes (one size branch: branchless 4x GPR for `8..=32B`), Tier 2 (`32..~63B`) one
/// 32B-aligned block scan (relative to `src & -32`) + a 32B copy ending at the NUL, Tier 2.5 (`64..319B`) 4x
/// 64B-aligned scan+copy, Tier 3 (`>= 320B`) 256B/iter P0/P5-balanced fused scan+copy, and a
/// cold page-cross byte loop that re-enters Tier 1 at the next page boundary.
///
/// Tiers 2.5/3 finish with a plain copy ending at the NUL: 64B where at least 64 NUL-free string
/// bytes precede it, and two 32B pieces for Tier 2.5 block 0, which may sit only 33 bytes past
/// `src`.
macro_rules! impl_strcpy_kernel {
    (
        fn_name = $fn_name:ident,
        entry_ret = $entry_ret:literal,
        tier1_ret = $tier1_ret:literal,
        tier2_ret = $tier2_ret:literal,
        tail_ret = $tail_ret:literal,
        cold_ret = $cold_ret:literal,
    ) => {
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8) -> *mut u8 {
            core::arch::naked_asm!(
                "endbr64",
                $entry_ret,
                "mov ecx, esi",
                "and ecx, 0xfff",
                "cmp ecx, 0xfc0",
                "ja 80f",
                // Tier 1: bytes 0..31, also re-entered from the cold path at a
                // 4 KiB boundary, so Tiers 2..3 always start from a proven NUL-free 32B head.
                // `[rsi..rsi+64)` is proven within one 4 KiB page for Tiers 1 and 2.
                "5:",
                "vmovdqu64 ymm16, ymmword ptr [rsi]",
                "vptestnmb k0, ymm16, ymm16",
                "kmovd edx, k0",
                "test edx, edx",
                "je 7f",
                "tzcnt ecx, edx",
                $tier1_ret,
                "inc ecx",
                "cmp ecx, 8",
                copy_upto_32!(),
                // Tier 2: bytes 32..~63, scanned as the 32B-aligned block `[A+32, A+64)` with
                // `A = src & -32` (`r9`, kept for the Tier 2.5 block-0 tail) and `r8 = dst - src`.
                // The tail copies the 32 string bytes ending at the NUL, read relative to `A`
                // (>= 32 NUL-free bytes always precede it). Reading aligned blocks matters on
                // Zen 4: unaligned reads of `src` that share page offsets with the previous call's
                // `dst` stores are held behind those stores (4 KiB aliasing), which glibc's
                // aligned-block shape avoids. `[A+32, A+64)` is inside the page-safe window.
                ".p2align 4",
                "7:",
                "mov r8, rdi",
                "sub r8, rsi",
                "mov r9, rsi",
                "and r9, -32",
                "vmovdqa64 ymm17, ymmword ptr [r9 + 32]",
                "vmovdqu64 ymmword ptr [rdi], ymm16",
                "vptestnmb k0, ymm17, ymm17",
                "kmovd edx, k0",
                "test edx, edx",
                "je 8f",
                "tzcnt edx, edx",
                "lea rcx, [r9 + rdx + 1]",
                "vmovdqu64 ymm18, ymmword ptr [rcx]",
                "vmovdqu64 ymmword ptr [rcx + r8], ymm18",
                $tier2_ret,
                "ret",
                // Tier 2.5: no NUL in `[src, A+64)` (>= 33 bytes) and `dst` holds `[src, A+64)`.
                // Align `rsi` to 64B (`<= A+64`, so no gap; `64 | 4096`), then 4x sequential 64B
                // scan+copy. Blocks 1..3 (and all of Tier 3) have >= 64 NUL-free bytes before
                // their NUL; block 0 (`24:`) may have only 33, so it gets its own tail.
                ".p2align 4",
                "8:",
                "vmovdqu64 ymmword ptr [r9 + r8 + 32], ymm17",
                "add rsi, 64",
                "and rsi, -64",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 24f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqa64 zmm17, zmmword ptr [rsi + 64]",
                "vptestnmb k0, zmm17, zmm17",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 27f",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "vmovdqa64 zmm18, zmmword ptr [rsi + 128]",
                "vptestnmb k0, zmm18, zmm18",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 28f",
                "vmovdqu64 zmmword ptr [rsi + r8 + 128], zmm18",
                "vmovdqa64 zmm19, zmmword ptr [rsi + 192]",
                "vptestnmb k0, zmm19, zmm19",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 29f",
                "vmovdqu64 zmmword ptr [rsi + r8 + 192], zmm19",
                // Branchless 256B alignment (safe: `[rsi..rsi+256)` is already proven NUL-free).
                "add rsi, 256",
                "and rsi, -256",
                // Tier 3: 256B-aligned-source 256B/iter P0/P5-balanced fused scan+copy loop.
                ".p2align 5",
                "20:",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vmovdqa64 zmm17, zmmword ptr [rsi + 64]",
                "vmovdqa64 zmm18, zmmword ptr [rsi + 128]",
                "vmovdqa64 zmm19, zmmword ptr [rsi + 192]",
                "vpminub zmm20, zmm16, zmm17",
                "vpminub zmm21, zmm18, zmm19",
                "vptestnmb k1, zmm20, zmm20",
                "vptestnmb k2, zmm21, zmm21",
                "kortestq k1, k2",
                "jne 21f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "vmovdqu64 zmmword ptr [rsi + r8 + 128], zmm18",
                "vmovdqu64 zmmword ptr [rsi + r8 + 192], zmm19",
                "add rsi, 256",
                "jmp 20b",
                // Resolve NUL in 256B block at `rsi` (store the NUL-free chunks before it, then
                // the 64 string bytes ending at the NUL).
                ".p2align 4",
                "21:",
                "kmovq rcx, k1",
                "test rcx, rcx",
                "je 22f",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 26f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "mov rdx, rcx",
                // NUL in the 64B block at `rsi + K` (`rdx` = its NUL mask): copy the 64 string
                // bytes ending at the NUL with one plain load/store (`rcx` = source start).
                "27:",
                "tzcnt rdx, rdx",
                "lea rcx, [rsi + rdx + 1]",
                "vmovdqu64 zmm20, zmmword ptr [rcx]",
                "vmovdqu64 zmmword ptr [rcx + r8], zmm20",
                $tail_ret,
                "ret",
                "22:",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "vptestnmb k0, zmm18, zmm18",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 28f",
                "vmovdqu64 zmmword ptr [rsi + r8 + 128], zmm18",
                "kmovq rdx, k2",
                "29:",
                "tzcnt rdx, rdx",
                "lea rcx, [rsi + rdx + 129]",
                "vmovdqu64 zmm20, zmmword ptr [rcx]",
                "vmovdqu64 zmmword ptr [rcx + r8], zmm20",
                $tail_ret,
                "ret",
                "28:",
                "tzcnt rdx, rdx",
                "lea rcx, [rsi + rdx + 65]",
                "vmovdqu64 zmm20, zmmword ptr [rcx]",
                "vmovdqu64 zmmword ptr [rcx + r8], zmm20",
                $tail_ret,
                "ret",
                "26:",
                "tzcnt rdx, rdx",
                "lea rcx, [rsi + rdx - 63]",
                "vmovdqu64 zmm20, zmmword ptr [rcx]",
                "vmovdqu64 zmmword ptr [rcx + r8], zmm20",
                $tail_ret,
                "ret",
                // Tier 2.5 block 0 (`rdx` = its NUL mask), which may sit only 33 bytes past
                // `src`. Branchless: copy 32B ending at the NUL plus 32B starting at
                // `max(nul - 63, A + 32)`. Far from `src` that is the 64 bytes ending at the NUL;
                // close to it (64..95B strings) the second copy re-stores part of the
                // already-written `[A+32, A+64)`, and both reads stay inside the string.
                "24:",
                "tzcnt rdx, rdx",
                "lea rcx, [rsi + rdx - 31]",
                "lea r10, [rcx - 32]",
                "lea r11, [r9 + 32]",
                "cmp r10, r11",
                "cmovb r10, r11",
                "vmovdqu64 ymm20, ymmword ptr [r10]",
                "vmovdqu64 ymm21, ymmword ptr [rcx]",
                "vmovdqu64 ymmword ptr [r10 + r8], ymm20",
                "vmovdqu64 ymmword ptr [rcx + r8], ymm21",
                $tier2_ret,
                "ret",
                // Cold page-cross path: `(src & 0xfff) > 0xfc0`. The next 64B boundary is the
                // 4 KiB boundary, so re-enter Tier 1 there (its 64B window is page-safe).
                ".p2align 4",
                "80:",
                "mov cl, byte ptr [rsi]",
                "mov byte ptr [rdi], cl",
                "test cl, cl",
                "je 82f",
                "inc rsi",
                "inc rdi",
                "test esi, 63",
                "jne 80b",
                "jmp 5b",
                "82:",
                $cold_ret,
                "ret",
                kernel_section_align!(),
            )
        }
    };
}

/// Shared AVX-512 `strncpy` / `stpncpy` kernel generator.
///
/// Uses branchless `blsmsk` + zero-merging `vmovdqu8 zmm16{k1}{z}, zmm16` for all `1..=64B`
/// (both padded and truncated, zero `ZERO_MASK` lookup table), stored with two plain
/// overlapping stores per size class: the head from `zmm16` and the tail from a NUL-masked
/// *load* of the same page-safe source window shifted to `n - w` (`w` = 4/8/16/32). Longer
/// copies use a 256B/iter P0/P5-balanced fused scan+copy loop + 256B/iter zero-pad loop whose
/// `0..=64B` remainder is also plain size-class stores.
///
/// It uses no masked stores (see the module docs).
macro_rules! impl_strncpy_kernel {
    (
        fn_name = $fn_name:ident,
        entry_ret = $entry_ret:literal,
        ret_small = $ret_small:literal,
        ret_zero_n = $ret_zero_n:literal,
        ret_aligned_end = $ret_aligned_end:literal,
        ret_nul_wide = $ret_nul_wide:literal,
        ret_cold_nul = $ret_cold_nul:literal,
    ) => {
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            core::arch::naked_asm!(
                "endbr64",
                $entry_ret,
                "test rdx, rdx",
                "je 18f",
                "mov ecx, esi",
                "and ecx, 0xfff",
                "cmp ecx, 0xfc0",
                "ja 80f",
                // Tier 1: one-shot 64B scan (`[rsi..rsi+64)` is proven within one 4 KiB page).
                "vmovdqu64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "cmp rdx, 64",
                "ja 20f",
                // `1 <= rdx <= 64`: branchless copy + NUL-pad (handles BOTH padded & truncated).
                "blsmsk r8, rcx",
                "kmovq k1, r8",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                $ret_small,
                // Store `rdx` (`1..=64`) bytes of NUL-padded `zmm16` to `rdi` with plain stores.
                // `r8` = keep-mask (bits `0..=nul`), `rsi` = page-safe 64B source window. The tail
                // piece is re-read from `[rsi + rdx - w]` with keep-mask `r8 >> (rdx - w)`; stores
                // run tail-first / head-last for store forwarding.
                "90:",
                "cmp rdx, 32",
                "ja 93f",
                "cmp rdx, 16",
                "jae 94f",
                "cmp rdx, 8",
                "jae 95f",
                "cmp rdx, 4",
                "jae 96f",
                // 1..=3 bytes: bytes `rdx - 1`, `rdx / 2`, and `0` of `zmm16`.
                "vmovd ecx, xmm16",
                "lea r9d, [rdx * 8 - 8]",
                "shrx r10d, ecx, r9d",
                "mov r9, rdx",
                "shr r9, 1",
                "lea r11d, [r9 * 8]",
                "shrx r11d, ecx, r11d",
                "mov byte ptr [rdi + rdx - 1], r10b",
                "mov byte ptr [rdi + r9], r11b",
                "mov byte ptr [rdi], cl",
                "ret",
                "96:",
                "lea r9, [rdx - 4]",
                "shrx r10, r8, r9",
                "kmovq k3, r10",
                "vmovdqu8 xmm17{{k3}}{{z}}, xmmword ptr [rsi + rdx - 4]",
                "vmovd dword ptr [rdi + rdx - 4], xmm17",
                "vmovd dword ptr [rdi], xmm16",
                "ret",
                "95:",
                "lea r9, [rdx - 8]",
                "shrx r10, r8, r9",
                "kmovq k3, r10",
                "vmovdqu8 xmm17{{k3}}{{z}}, xmmword ptr [rsi + rdx - 8]",
                "vmovq qword ptr [rdi + rdx - 8], xmm17",
                "vmovq qword ptr [rdi], xmm16",
                "ret",
                "94:",
                "lea r9, [rdx - 16]",
                "shrx r10, r8, r9",
                "kmovq k3, r10",
                "vmovdqu8 xmm17{{k3}}{{z}}, xmmword ptr [rsi + rdx - 16]",
                "vmovdqu64 xmmword ptr [rdi + rdx - 16], xmm17",
                "vmovdqu64 xmmword ptr [rdi], xmm16",
                "ret",
                "93:",
                "lea r9, [rdx - 32]",
                "shrx r10, r8, r9",
                "kmovq k3, r10",
                "vmovdqu8 ymm17{{k3}}{{z}}, ymmword ptr [rsi + rdx - 32]",
                "vmovdqu64 ymmword ptr [rdi + rdx - 32], ymm17",
                "vmovdqu64 ymmword ptr [rdi], ymm16",
                "ret",
                "18:",
                $ret_zero_n,
                "ret",
                // `rdx > 64`: check first 64B NUL, store `[rdi]`, align `rsi` to 64B (`64 | 4096`).
                ".p2align 4",
                "20:",
                "test rcx, rcx",
                "jne 40f",
                "vmovdqu64 zmmword ptr [rdi], zmm16",
                "mov r8, rdi",
                "sub r8, rsi",
                "mov ecx, esi",
                "and ecx, 63",
                "add rsi, 64",
                "and rsi, -64",
                "lea rdx, [rdx + rcx - 64]",
                // 64B-aligned `rsi`, `rdx >= 1`, `r8 = dst - src` (also entered from cold `80:`).
                "28:",
                "cmp rdx, 64",
                "jbe 30f",
                "cmp rdx, 256",
                "ja 29f",
                // Straight-line Tier 2..2.5 (`65 <= rdx <= 256`, 64B-aligned `rsi`, zero loop jumps!).
                "35:",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 64",
                "jbe 30f",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 64",
                "jbe 30f",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                // Fall-through (`1 <= rdx <= 64`, 64B-aligned `rsi`): branchless copy + NUL-pad!
                ".p2align 4",
                "30:",
                "lea rdi, [rsi + r8]",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "blsmsk r8, rcx",
                "kmovq k1, r8",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                $ret_small,
                "jmp 90b",
                "31:",
                $ret_aligned_end,
                "ret",
                // Align `rsi` to 256B with up to 3x 64B fused scan+copy (`rdx > 256`).
                ".p2align 4",
                "29:",
                "test sil, sil",
                "je 32f",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 256",
                "jbe 35b",
                "jmp 29b",
                // Tier 3: 256B-aligned-source 256B/iter P0/P5-balanced fused scan+copy loop (`256 | 4096`).
                ".p2align 5",
                "32:",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vmovdqa64 zmm17, zmmword ptr [rsi + 64]",
                "vmovdqa64 zmm18, zmmword ptr [rsi + 128]",
                "vmovdqa64 zmm19, zmmword ptr [rsi + 192]",
                "vpminub zmm20, zmm16, zmm17",
                "vpminub zmm21, zmm18, zmm19",
                "vptestnmb k1, zmm20, zmm20",
                "vptestnmb k2, zmm21, zmm21",
                "kortestq k1, k2",
                "jne 33f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "vmovdqu64 zmmword ptr [rsi + r8 + 128], zmm18",
                "vmovdqu64 zmmword ptr [rsi + r8 + 192], zmm19",
                "add rsi, 256",
                "sub rdx, 256",
                "cmp rdx, 256",
                "jae 32b",
                "test rdx, rdx",
                "je 31b",
                "cmp rdx, 64",
                "jbe 30b",
                "jmp 35b",
                // Resolve NUL inside 256B `vpminub` block at `rsi`.
                ".p2align 4",
                "33:",
                "kmovq r9, k1",
                "test r9, r9",
                "je 36f",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "vmovdqa64 zmm16, zmm17",
                "mov rcx, r9",
                "jmp 34f",
                "36:",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "add rsi, 128",
                "sub rdx, 128",
                "vptestnmb k0, zmm18, zmm18",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 37f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm18",
                "add rsi, 64",
                "sub rdx, 64",
                "vmovdqa64 zmm16, zmm19",
                "kmovq rcx, k2",
                "jmp 34f",
                "37:",
                "vmovdqa64 zmm16, zmm18",
                "34:",
                "lea rdi, [rsi + r8]",
                // NUL found in `zmm16` (`rcx != 0`) with `rdx >= 64` and valid `rdi`.
                ".p2align 4",
                "40:",
                "blsmsk r9, rcx",
                "kmovq k1, r9",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                $ret_nul_wide,
                "vmovdqu64 zmmword ptr [rdi], zmm16",
                "lea r8, [rdi + 64]",
                "lea r9, [rdx - 64]",
                // Zero-fill `r9 >= 0` bytes at `r8` (`0..=64B` with plain size-class stores).
                "55:",
                "vpxorq xmm22, xmm22, xmm22",
                "cmp r9, 64",
                "ja 56f",
                "cmp r9, 32",
                "ja 61f",
                "xor r10d, r10d",
                "cmp r9, 8",
                "jb 62f",
                "lea r11, [r9 - 1]",
                "shr r11, 1",
                "and r11, 8",
                "lea rcx, [r9 - 8]",
                "sub rcx, r11",
                "mov qword ptr [r8 + r9 - 8], r10",
                "mov qword ptr [r8 + rcx], r10",
                "mov qword ptr [r8 + r11], r10",
                "mov qword ptr [r8], r10",
                "ret",
                "62:",
                "cmp r9, 4",
                "jb 63f",
                "mov dword ptr [r8 + r9 - 4], r10d",
                "mov dword ptr [r8], r10d",
                "ret",
                "63:",
                "test r9, r9",
                "je 64f",
                "mov r11, r9",
                "shr r11, 1",
                "mov byte ptr [r8 + r9 - 1], r10b",
                "mov byte ptr [r8 + r11], r10b",
                "mov byte ptr [r8], r10b",
                "64:",
                "ret",
                "61:",
                "vmovdqu64 ymmword ptr [r8 + r9 - 32], ymm22",
                "vmovdqu64 ymmword ptr [r8], ymm22",
                "ret",
                "56:",
                "cmp r9, 128",
                "ja 57f",
                "vmovdqu64 zmmword ptr [r8], zmm22",
                "vmovdqu64 zmmword ptr [r8 + r9 - 64], zmm22",
                "ret",
                "57:",
                "cmp r9, 256",
                "ja 58f",
                "vmovdqu64 zmmword ptr [r8], zmm22",
                "vmovdqu64 zmmword ptr [r8 + 64], zmm22",
                "vmovdqu64 zmmword ptr [r8 + r9 - 128], zmm22",
                "vmovdqu64 zmmword ptr [r8 + r9 - 64], zmm22",
                "ret",
                "58:",
                "mov rcx, qword ptr [rip + {nt_thresh}]",
                "cmp r9, rcx",
                "jae 70f",
                "54:",
                "vmovdqu64 zmmword ptr [r8], zmm22",
                "lea r10, [r8 + r9]",
                "add r8, 64",
                "and r8, -64",
                "lea r11, [r10 - 256]",
                "cmp r8, r11",
                "ja 60f",
                ".p2align 5",
                "59:",
                "vmovdqa64 zmmword ptr [r8], zmm22",
                "vmovdqa64 zmmword ptr [r8 + 64], zmm22",
                "vmovdqa64 zmmword ptr [r8 + 128], zmm22",
                "vmovdqa64 zmmword ptr [r8 + 192], zmm22",
                "add r8, 256",
                "cmp r8, r11",
                "jbe 59b",
                "60:",
                "vmovdqu64 zmmword ptr [r10 - 256], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 192], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 128], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 64], zmm22",
                "ret",
                // Non-temporal zero-pad (`r9 >= NT_MEMSET_THRESHOLD`, or `rcx == 0` cold init).
                ".p2align 4",
                "70:",
                "test rcx, rcx",
                "je 79f",
                "mov rdi, r8",
                "mov rdx, r9",
                "vpxorq xmm16, xmm16, xmm16",
                nt_fill_zmm!(),
                // Cold one-time NT threshold init (`nt_cold_init!`), then retry the threshold check.
                ".p2align 4",
                "79:",
                nt_cold_init!(
                    save = ["rax", "r8", "r9"],
                    reload = "vpxorq xmm22, xmm22, xmm22\n",
                    retry = "58b",
                ),
                // Cold page-cross path: `(src & 0xfff) > 0xfc0` (`rdx >= 1`).
                ".p2align 4",
                "80:",
                "mov cl, byte ptr [rsi]",
                "mov byte ptr [rdi], cl",
                "inc rdi",
                "test cl, cl",
                "je 82f",
                "dec rdx",
                "je 18b",
                "inc rsi",
                "test esi, 63",
                "jne 80b",
                "mov r8, rdi",
                "sub r8, rsi",
                "jmp 28b",
                "82:",
                $ret_cold_nul,
                "mov r8, rdi",
                "lea r9, [rdx - 1]",
                "jmp 55b",
                kernel_section_align!(),
                nt_thresh = sym super::super::cache::NT_MEMSET_THRESHOLD,
                init_nt = sym super::super::cache::init_nt_thresholds,
            )
        }
    };
}

/// Nibble-LUT `vpshufb` + `vpternlogq(0xF8)` classification of the 64 bytes in `zmm17` into
/// `$dst` (LUT halves in `zmm20`/`zmm21`/`zmm23`/`zmm24`, low-nibble mask in `zmm22`; clobbers
/// `zmm18`, `zmm19`, `zmm26`, `zmm27`). Shared by every `impl_spn_body!` LUT loop.
macro_rules! spn_lut {
    ($dst:literal) => {
        concat!(
            "vpandq zmm18, zmm17, zmm22\n",
            "vpsrlw zmm19, zmm17, 4\n",
            "vpandq zmm19, zmm19, zmm22\n",
            "vpshufb ", $dst, ", zmm20, zmm18\n",
            "vpshufb zmm26, zmm21, zmm18\n",
            "vpshufb zmm27, zmm23, zmm19\n",
            "vpshufb zmm19, zmm24, zmm19\n",
            "vpandq ", $dst, ", ", $dst, ", zmm27\n",
            "vpternlogq ", $dst, ", zmm26, zmm19, 0xf8",
        )
    };
}

/// Shared AVX-512 `strspn` / `strcspn` / `strpbrk` engine body.
///
/// Shares the `0..=4` classifier prologue, 2x-unrolled `vpcmpistri` (128-bit `xmm1`, first 256B),
/// `-mno-red-zone`-safe 32-byte stack nibble-LUT builder (BMI2 `shlx`), and 128B/iter ZMM
/// `vpshufb` + `vpternlogq(0xF8)` engine (including cold page-cross) across all three routines.
macro_rules! impl_spn_body {
    (
        fn_name = $fn_name:ident,
        set_arg = $set_arg:ident,
        ret_ty = $ret_ty:ty,
        empty_target = $empty_target:literal,
        vpcmp_imm = $vpcmp_imm:literal,
        vpcmp_jz_first = $vpcmp_jz_first:literal,
        vpcmp_jz_loop = $vpcmp_jz_loop:literal,
        vpcmp_exits = $vpcmp_exits:expr,
        lut_nul_init = $lut_nul_init:literal,
        vptest_op = $vptest_op:literal,
        combine_128 = $combine_128:literal,
        exit_53_59 = $exit_53_59:expr,
        tier1 = [$($tier1:literal),* $(,)?],
        extra_syms = [$($extra_syms:tt)*],
    ) => {
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, $set_arg: *const u8) -> $ret_ty {
            core::arch::naked_asm!(
                "endbr64",
                "movzx r8d, byte ptr [rsi]",
                "test r8d, r8d",
                concat!("je ", $empty_target),
                "movzx r9d, byte ptr [rsi + 1]",
                "test r9d, r9d",
                "je 10f",
                "movzx r10d, byte ptr [rsi + 2]",
                "test r10d, r10d",
                "je 20f",
                "movzx r11d, byte ptr [rsi + 3]",
                "test r11d, r11d",
                "je 30f",
                "cmp byte ptr [rsi + 4], 0",
                "je 31f",
                // === `len(set) >= 5`: try zero-setup `vpcmpistri` when `len(set) <= 16` ===
                // `vpcmpistri` uses legacy VEX 128-bit `xmm1` (upper bits zero -> zero `vzeroupper`).
                "mov eax, esi",
                "and eax, 0xfff",
                "cmp eax, 0xff0",
                "ja 50f",
                "mov eax, edi",
                "and eax, 0xfff",
                "cmp eax, 0xff0",
                "ja 50f",
                "vmovdqu xmm1, xmmword ptr [rsi]",
                "vptestnmb k0, xmm1, xmm1",
                "kortestw k0, k0",
                "jne 40f",
                "cmp byte ptr [rsi + 16], 0",
                "jne 50f",
                // `5 <= len(set) <= 16`: 128-bit `vpcmpistri` for first 256B, then 128B/iter ZMM!
                ".p2align 4",
                "40:",
                concat!("vpcmpistri xmm1, xmmword ptr [rdi], ", $vpcmp_imm),
                "jc 49f",
                $vpcmp_jz_first,
                "lea rax, [rdi + 16]",
                "and rax, -16",
                "mov r8d, 8",
                ".p2align 4",
                "42:",
                concat!("vpcmpistri xmm1, xmmword ptr [rax], ", $vpcmp_imm),
                "jc 43f",
                $vpcmp_jz_loop,
                "add rax, 16",
                concat!("vpcmpistri xmm1, xmmword ptr [rax], ", $vpcmp_imm),
                "jc 43f",
                $vpcmp_jz_loop,
                "add rax, 16",
                "dec r8d",
                "jne 42b",
                // Scanned >= 256B without stopping: upgrade to 128B/iter ZMM starting at `rax & -64`.
                "mov r10, rax",
                "and r10, -64",
                "jmp 500f",
                $vpcmp_exits,
                // === General 256-bit charset: 128B/iter ZMM `vpshufb` + `vpternlogq(0xF8)` ===
                ".p2align 4",
                "50:",
                "xor r10d, r10d",
                "500:",
                stack_alloc!("sub rsp, 32", 32),
                "vpxorq xmm16, xmm16, xmm16",
                "vmovdqu64 ymmword ptr [rsp], ymm16",
                $lut_nul_init,
                "mov r11d, 1",
                "movzx eax, byte ptr [rsi]",
                "501:",
                "mov ecx, eax",
                "and eax, 15",
                "shr ecx, 4",
                "mov r8d, ecx",
                "and r8d, 8",
                "lea eax, [rax + r8*2]",
                "and ecx, 7",
                "shlx r9d, r11d, ecx",
                "or byte ptr [rsp + rax], r9b",
                "inc rsi",
                "movzx eax, byte ptr [rsi]",
                "test eax, eax",
                "jne 501b",
                "lea rdx, [rip + {luts}]",
                "vbroadcasti32x4 zmm22, xmmword ptr [rdx]",
                "vbroadcasti32x4 zmm23, xmmword ptr [rdx + 16]",
                "vbroadcasti32x4 zmm24, xmmword ptr [rdx + 32]",
                "vbroadcasti32x4 zmm20, xmmword ptr [rsp]",
                "vbroadcasti32x4 zmm21, xmmword ptr [rsp + 16]",
                stack_free!("add rsp, 32"),
                "test r10, r10",
                "jne 520f",
                "mov eax, edi",
                "and eax, 0xfff",
                "cmp eax, 0xfc0",
                "ja 55f",
                // Fast unaligned first 64B chunk.
                "vmovdqu64 zmm17, zmmword ptr [rdi]",
                spn_lut!("zmm25"),
                concat!($vptest_op, " k0, zmm25, zmm25"),
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 59f",
                "lea rax, [rdi + 64]",
                "and rax, -64",
                // Align `rax` from 64 mod 128 to 128B (`128 | 4096`) before entering 128B/iter loop.
                "515:",
                "test al, 64",
                "je 52f",
                "vmovdqa64 zmm17, zmmword ptr [rax]",
                spn_lut!("zmm25"),
                concat!($vptest_op, " k0, zmm25, zmm25"),
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 53f",
                "add rax, 64",
                // 128B-aligned 128B/iter ZMM `vpshufb` + `vpternlogq(0xF8)` loop (`128 | 4096`).
                ".p2align 5",
                "52:",
                "vmovdqa64 zmm17, zmmword ptr [rax]",
                spn_lut!("zmm25"),
                "vmovdqa64 zmm17, zmmword ptr [rax + 64]",
                spn_lut!("zmm28"),
                concat!($combine_128, " zmm29, zmm25, zmm28"),
                concat!($vptest_op, " k0, zmm29, zmm29"),
                "kortestq k0, k0",
                "jne 54f",
                "add rax, 128",
                "jmp 52b",
                "54:",
                concat!($vptest_op, " k1, zmm25, zmm25"),
                "kmovq rdx, k1",
                "test rdx, rdx",
                "jne 53f",
                "add rax, 64",
                "kmovq rdx, k0",
                $exit_53_59,
                "520:",
                "mov rax, r10",
                "jmp 515b",
                // Cold page-cross for `vpshufb`.
                "55:",
                "mov rax, rdi",
                "and rax, -64",
                "mov ecx, edi",
                "and ecx, 63",
                "vmovdqa64 zmm17, zmmword ptr [rax]",
                spn_lut!("zmm25"),
                concat!($vptest_op, " k0, zmm25, zmm25"),
                "kmovq rdx, k0",
                "shrx rdx, rdx, rcx",
                "test rdx, rdx",
                "jne 59b",
                "add rax, 64",
                "jmp 515b",
                $($tier1,)*
                kernel_section_align!(),
                luts = sym super::super::avx2::SPN_LUTS,
                $($extra_syms)*
            )
        }
    };
}

/// Shared AVX-512 stop-polarity (`strcspn` / `strpbrk`) kernel generator wrapping [`impl_spn_body!`].
///
/// Supplies the stop-polarity `vpcmpistri` (`0x00`), NUL-bit LUT initialization, `vptestmb`/`vporq`
/// combine, and the shared `len == 2` (`20:`) and `len == 3..=4` (`30:`/`31:`) 64B/iter ZMM loops.
macro_rules! impl_strcspn_kernel {
    (
        fn_name = $fn_name:ident,
        set_arg = $set_arg:ident,
        ret_ty = $ret_ty:ty,
        empty_target = $empty_target:literal,
        vpcmp_jz_first = $vpcmp_jz_first:literal,
        vpcmp_jz_loop = $vpcmp_jz_loop:literal,
        vpcmp_exits = $vpcmp_exits:expr,
        exit_53_59 = $exit_53_59:expr,
        tier1_head = [$($tier1_head:literal),* $(,)?],
        extra_syms = [$($extra_syms:tt)*],
    ) => {
        impl_spn_body!(
            fn_name = $fn_name,
            set_arg = $set_arg,
            ret_ty = $ret_ty,
            empty_target = $empty_target,
            vpcmp_imm = "0x00",
            vpcmp_jz_first = $vpcmp_jz_first,
            vpcmp_jz_loop = $vpcmp_jz_loop,
            vpcmp_exits = $vpcmp_exits,
            lut_nul_init = "mov byte ptr [rsp], 1",
            vptest_op = "vptestmb",
            combine_128 = "vporq",
            exit_53_59 = $exit_53_59,
            tier1 = [
                $($tier1_head,)*
                // === `len(set) == 2` (`r8b = c0, r9b = c1`): 64B/iter ZMM scan ===
                ".p2align 4",
                "20:",
                "vpbroadcastb zmm17, r8d",
                "vpbroadcastb zmm18, r9d",
                "mov eax, edi",
                "and eax, 0xfff",
                "cmp eax, 0xfc0",
                "ja 25f",
                "vmovdqu64 zmm16, zmmword ptr [rdi]",
                "vptestnmb k0, zmm16, zmm16",
                "vpcmpeqb k1, zmm16, zmm17",
                "vpcmpeqb k2, zmm16, zmm18",
                "korq k1, k1, k2",
                "korq k0, k0, k1",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 59b",
                "lea rax, [rdi + 64]",
                "and rax, -64",
                ".p2align 5",
                "22:",
                "vmovdqa64 zmm16, zmmword ptr [rax]",
                "vptestnmb k0, zmm16, zmm16",
                "vpcmpeqb k1, zmm16, zmm17",
                "vpcmpeqb k2, zmm16, zmm18",
                "korq k1, k1, k2",
                "kortestq k0, k1",
                "jne 23f",
                "add rax, 64",
                "jmp 22b",
                "23:",
                "korq k0, k0, k1",
                "kmovq rdx, k0",
                "jmp 53b",
                "25:",
                "mov rax, rdi",
                "and rax, -64",
                "mov ecx, edi",
                "and ecx, 63",
                "vmovdqa64 zmm16, zmmword ptr [rax]",
                "vptestnmb k0, zmm16, zmm16",
                "vpcmpeqb k1, zmm16, zmm17",
                "vpcmpeqb k2, zmm16, zmm18",
                "korq k1, k1, k2",
                "korq k0, k0, k1",
                "kmovq rdx, k0",
                "shrx rdx, rdx, rcx",
                "test rdx, rdx",
                "jne 59b",
                "add rax, 64",
                "jmp 22b",
                // === `len(set) == 3..=4` (`r8b..r11b`): 64B/iter ZMM scan ===
                ".p2align 4",
                "30:",
                "mov r11d, r8d",
                "31:",
                "vpbroadcastb zmm17, r8d",
                "vpbroadcastb zmm18, r9d",
                "vpbroadcastb zmm19, r10d",
                "vpbroadcastb zmm20, r11d",
                "mov eax, edi",
                "and eax, 0xfff",
                "cmp eax, 0xfc0",
                "ja 35f",
                "vmovdqu64 zmm16, zmmword ptr [rdi]",
                "vptestnmb k0, zmm16, zmm16",
                "vpcmpeqb k1, zmm16, zmm17",
                "vpcmpeqb k2, zmm16, zmm18",
                "vpcmpeqb k3, zmm16, zmm19",
                "vpcmpeqb k4, zmm16, zmm20",
                "korq k1, k1, k2",
                "korq k3, k3, k4",
                "korq k0, k0, k1",
                "korq k0, k0, k3",
                "kmovq rdx, k0",
                "test rdx, rdx",
                "jne 59b",
                "lea rax, [rdi + 64]",
                "and rax, -64",
                ".p2align 5",
                "32:",
                "vmovdqa64 zmm16, zmmword ptr [rax]",
                "vptestnmb k0, zmm16, zmm16",
                "vpcmpeqb k1, zmm16, zmm17",
                "vpcmpeqb k2, zmm16, zmm18",
                "vpcmpeqb k3, zmm16, zmm19",
                "vpcmpeqb k4, zmm16, zmm20",
                "korq k1, k1, k2",
                "korq k3, k3, k4",
                "korq k1, k1, k3",
                "kortestq k0, k1",
                "jne 23b",
                "add rax, 64",
                "jmp 32b",
                "35:",
                "mov rax, rdi",
                "and rax, -64",
                "mov ecx, edi",
                "and ecx, 63",
                "vmovdqa64 zmm16, zmmword ptr [rax]",
                "vptestnmb k0, zmm16, zmm16",
                "vpcmpeqb k1, zmm16, zmm17",
                "vpcmpeqb k2, zmm16, zmm18",
                "vpcmpeqb k3, zmm16, zmm19",
                "vpcmpeqb k4, zmm16, zmm20",
                "korq k1, k1, k2",
                "korq k3, k3, k4",
                "korq k0, k0, k1",
                "korq k0, k0, k3",
                "kmovq rdx, k0",
                "shrx rdx, rdx, rcx",
                "test rdx, rdx",
                "jne 59b",
                "add rax, 64",
                "jmp 32b",
            ],
            extra_syms = [$($extra_syms)*],
        );
    };
}

mod memccpy;
mod memchr;
mod memcmp;
mod memcpy;
mod memmem;
mod memmove;
#[macro_use]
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
#[macro_use]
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
