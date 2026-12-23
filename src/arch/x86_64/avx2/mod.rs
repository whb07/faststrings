//! `x86_64` AVX2 straight-assembly (`#[unsafe(naked)]`) kernels.

/// 64B cache-line-aligned 128B/iter AVX2 non-temporal fill (`ymm0` -> `[rdi, rdi + rdx)`),
/// shared by `memset` and `impl_strncpy_kernel!` (`strncpy`/`stpncpy` zero-pad).
///
/// Preconditions: `rdx > 128`, `ymm0` holds the replicated fill byte, `rax` holds the return
/// value. Uses local labels `71..=76`; clobbers `rdi`, `rcx`, `r8`; executes `vzeroupper; ret`.
macro_rules! nt_fill_ymm {
    () => {
        concat!(
            "lea r8, [rdi + rdx]\n",
            "test edi, 63\n",
            "je 71f\n",
            "vmovdqu ymmword ptr [rdi], ymm0\n",
            "vmovdqu ymmword ptr [rdi + 32], ymm0\n",
            "add rdi, 64\n",
            "and rdi, -64\n",
            "71:\n",
            "lea rcx, [r8 - 128]\n",
            "cmp rdi, rcx\n",
            "ja 73f\n",
            ".p2align 5\n",
            "72:\n",
            "vmovntdq ymmword ptr [rdi], ymm0\n",
            "vmovntdq ymmword ptr [rdi + 32], ymm0\n",
            "vmovntdq ymmword ptr [rdi + 64], ymm0\n",
            "vmovntdq ymmword ptr [rdi + 96], ymm0\n",
            "add rdi, 128\n",
            "cmp rdi, rcx\n",
            "jbe 72b\n",
            "73:\n",
            "lea rcx, [r8 - 64]\n",
            "cmp rdi, rcx\n",
            "ja 75f\n",
            "vmovntdq ymmword ptr [rdi], ymm0\n",
            "vmovntdq ymmword ptr [rdi + 32], ymm0\n",
            "add rdi, 64\n",
            "75:\n",
            "sfence\n",
            "cmp rdi, r8\n",
            "je 76f\n",
            "vmovdqu ymmword ptr [r8 - 64], ymm0\n",
            "vmovdqu ymmword ptr [r8 - 32], ymm0\n",
            "76:\n",
            "vzeroupper\n",
            "ret",
        )
    };
}

/// 64B cache-line-aligned 128B/iter AVX2 non-temporal copy (`[rsi, r9)` -> `[rdi, r8)`),
/// shared by `memcpy` and disjoint `memmove`.
///
/// Preconditions: buffers are strictly disjoint, `r8 = rdi + n`, `r9 = rsi + n`, `n > 256`,
/// `rax = orig_dst`. Uses local labels `71..=76`; clobbers `rdi`, `rsi`, `rcx`, `ymm0..3`;
/// executes `vzeroupper; ret`.
macro_rules! nt_copy_ymm {
    () => {
        concat!(
            "test edi, 63\n",
            "je 71f\n",
            "vmovdqu ymm0, ymmword ptr [rsi]\n",
            "vmovdqu ymm1, ymmword ptr [rsi + 32]\n",
            "vmovdqu ymmword ptr [rdi], ymm0\n",
            "vmovdqu ymmword ptr [rdi + 32], ymm1\n",
            "sub rsi, rdi\n",
            "add rdi, 64\n",
            "and rdi, -64\n",
            "add rsi, rdi\n",
            "71:\n",
            "lea rcx, [r8 - 128]\n",
            "cmp rdi, rcx\n",
            "ja 73f\n",
            ".p2align 5\n",
            "72:\n",
            "vmovdqu ymm0, ymmword ptr [rsi]\n",
            "vmovdqu ymm1, ymmword ptr [rsi + 32]\n",
            "vmovdqu ymm2, ymmword ptr [rsi + 64]\n",
            "vmovdqu ymm3, ymmword ptr [rsi + 96]\n",
            "vmovntdq ymmword ptr [rdi], ymm0\n",
            "vmovntdq ymmword ptr [rdi + 32], ymm1\n",
            "vmovntdq ymmword ptr [rdi + 64], ymm2\n",
            "vmovntdq ymmword ptr [rdi + 96], ymm3\n",
            "add rsi, 128\n",
            "add rdi, 128\n",
            "cmp rdi, rcx\n",
            "jbe 72b\n",
            "73:\n",
            "lea rcx, [r8 - 64]\n",
            "cmp rdi, rcx\n",
            "ja 75f\n",
            "vmovdqu ymm0, ymmword ptr [rsi]\n",
            "vmovdqu ymm1, ymmword ptr [rsi + 32]\n",
            "vmovntdq ymmword ptr [rdi], ymm0\n",
            "vmovntdq ymmword ptr [rdi + 32], ymm1\n",
            "add rsi, 64\n",
            "add rdi, 64\n",
            "75:\n",
            "sfence\n",
            "cmp rdi, r8\n",
            "je 76f\n",
            "vmovdqu ymm0, ymmword ptr [r9 - 64]\n",
            "vmovdqu ymm1, ymmword ptr [r9 - 32]\n",
            "vmovdqu ymmword ptr [r8 - 64], ymm0\n",
            "vmovdqu ymmword ptr [r8 - 32], ymm1\n",
            "76:\n",
            "vzeroupper\n",
            "ret",
        )
    };
}

/// Shared AVX2 `strchr` / `strchrnul` kernel generator: scans for the first byte that is
/// `(c as u8)` or NUL.
///
/// - Tier 1 (`0..31B`, ~73% of fleet): one unaligned 32B check.
/// - Tier 2 (`32..127B`): one fused unaligned check resolved without branches (a branch per 32B
///   chunk mispredicts on mixed lengths).
/// - Tier 3 (`>= 128B`): 128B-aligned 128B/iter `vpminub` loop (`128 | 4096`, strictly page-safe)
///   with a branchless resolver.
///
/// `$ret_rdi` / `$ret_rcx` turn the hit offset `rax` from `rdi` / `rcx` into the return value: just
/// the pointer for `strchrnul`; `strchr` reads the byte back and returns null if it is not `c`.
macro_rules! impl_strchr_kernel {
    (
        fn_name = $fn_name:ident,
        ret_rdi = $ret_rdi:literal,
        ret_rcx = $ret_rcx:literal,
    ) => {
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_s: *const u8, _c: i32) -> *const u8 {
            core::arch::naked_asm!(
                "endbr64",
                "vmovd xmm0, esi",
                "vpbroadcastb ymm0, xmm0",
                "vpxor xmm1, xmm1, xmm1",
                "mov ecx, edi",
                "and ecx, 0xfff",
                "cmp ecx, 0xfe0",
                "ja 80f",
                // Tier 1: bytes 0..31.
                "vmovdqu ymm2, ymmword ptr [rdi]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb eax, ymm2",
                "test eax, eax",
                "je 10f",
                "17:",
                "tzcnt eax, eax",
                $ret_rdi,
                "vzeroupper",
                "ret",
                // Tier 2: bytes 32..127 in one check (page-safe up to page offset `0xf80`).
                ".p2align 4",
                "10:",
                "cmp ecx, 0xf80",
                "ja 80f",
                "vmovdqu ymm2, ymmword ptr [rdi + 32]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb eax, ymm2",
                "vmovdqu ymm4, ymmword ptr [rdi + 64]",
                "vpcmpeqb ymm5, ymm4, ymm0",
                "vpcmpeqb ymm4, ymm4, ymm1",
                "vpor ymm4, ymm4, ymm5",
                "vpmovmskb ecx, ymm4",
                "vmovdqu ymm6, ymmword ptr [rdi + 96]",
                "vpcmpeqb ymm7, ymm6, ymm0",
                "vpcmpeqb ymm6, ymm6, ymm1",
                "vpor ymm6, ymm6, ymm7",
                "vpmovmskb edx, ymm6",
                "shl rcx, 32",
                "or rax, rcx",
                "mov rcx, rax",
                "or rcx, rdx",
                "je 40f",
                "tzcnt rdx, rdx",
                "add edx, 96",
                "tzcnt rax, rax",
                "lea eax, [rax + 32]",
                "cmovc eax, edx",
                $ret_rdi,
                "vzeroupper",
                "ret",
                // Tier 3: everything before the aligned `rcx` is proven clear.
                ".p2align 4",
                "40:",
                "lea rcx, [rdi + 128]",
                "and rcx, -128",
                ".p2align 5",
                "41:",
                "vmovdqa ymm2, ymmword ptr [rcx]",
                "vmovdqa ymm3, ymmword ptr [rcx + 32]",
                "vmovdqa ymm4, ymmword ptr [rcx + 64]",
                "vmovdqa ymm5, ymmword ptr [rcx + 96]",
                "vpxor ymm6, ymm2, ymm0",
                "vpminub ymm2, ymm2, ymm6",
                "vpxor ymm7, ymm3, ymm0",
                "vpminub ymm3, ymm3, ymm7",
                "vpxor ymm8, ymm4, ymm0",
                "vpminub ymm4, ymm4, ymm8",
                "vpxor ymm9, ymm5, ymm0",
                "vpminub ymm5, ymm5, ymm9",
                "vpminub ymm3, ymm3, ymm2",
                "vpminub ymm5, ymm5, ymm4",
                "vpminub ymm6, ymm3, ymm5",
                "vpcmpeqb ymm6, ymm6, ymm1",
                "vpmovmskb edx, ymm6",
                "sub rcx, -128",
                "test edx, edx",
                "je 41b",
                // First hit in the 128B block at `rcx`. `edx` has the hits of all four vectors, so it is
                // exact for the last one when the first three are clear.
                "add rcx, -128",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpcmpeqb ymm3, ymm3, ymm1",
                "vpcmpeqb ymm4, ymm4, ymm1",
                "vpmovmskb eax, ymm2",
                "vpmovmskb r8d, ymm3",
                "vpmovmskb r10d, ymm4",
                "shl r8, 32",
                "or rax, r8",
                "shl rdx, 32",
                "or rdx, r10",
                "tzcnt r9, rdx",
                "add r9d, 64",
                "tzcnt rax, rax",
                "cmovc eax, r9d",
                $ret_rcx,
                "vzeroupper",
                "ret",
                // Cold: a window would cross a 4 KiB page. 32B-aligned steps until 128B-aligned.
                ".p2align 4",
                "80:",
                "mov r8, rdi",
                "and r8, -32",
                "mov ecx, edi",
                "and ecx, 31",
                "vmovdqu ymm2, ymmword ptr [r8]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb eax, ymm2",
                "shr eax, cl",
                "test eax, eax",
                "jne 17b",
                "mov rcx, r8",
                "81:",
                "add rcx, 32",
                "test cl, 127",
                "je 41b",
                "vmovdqu ymm2, ymmword ptr [rcx]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb eax, ymm2",
                "test eax, eax",
                "je 81b",
                "tzcnt eax, eax",
                $ret_rcx,
                "vzeroupper",
                "ret",
                kernel_section_align!(),
            )
        }
    };
}

/// Shared AVX2 `strncpy` / `stpncpy` kernel generator.
///
/// Both routines execute the exact same hybrid truncated / `ZERO_MASK` + 64B/128B `vpminub`
/// copy+pad algorithm, differing only in setting the return pointer `rax` (`dst` for `strncpy`,
/// first written NUL or `dst + n` for `stpncpy`).
macro_rules! impl_strncpy_kernel {
    (
        fn_name = $fn_name:ident,
        entry_ret = $entry_ret:literal,
        ret_trunc_small = $ret_trunc_small:literal,
        ret_zero_n = $ret_zero_n:literal,
        ret_masked_small = $ret_masked_small:literal,
        ret_tier2_trunc = $ret_tier2_trunc:literal,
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
                "vpxor xmm0, xmm0, xmm0",
                "mov ecx, esi",
                "and ecx, 0xfff",
                "cmp ecx, 0xfc0",
                "ja 80f",
                // Tier 1: one-shot 32B scan (`[rsi..rsi+64)` is proven within one 4 KiB page).
                "vmovdqu ymm1, ymmword ptr [rsi]",
                "vpcmpeqb ymm2, ymm1, ymm0",
                "vpmovmskb ecx, ymm2",
                "cmp rdx, 32",
                "ja 20f",
                "bts rcx, 32",
                "tzcnt rcx, rcx",
                "cmp rcx, rdx",
                "jb 41f",
                // Full non-NUL copy of `rdx` bytes (`1..=32`) from `rsi` to `rdi` (zero dep on `rcx`).
                "1:",
                $ret_trunc_small,
                "vzeroupper",
                "cmp rdx, 8",
                "jb 5f",
                // Branchless 8..=32 bytes (straddles P50 & P80 in ONE branch!).
                "lea r8, [rdx - 1]",
                "shr r8, 1",
                "and r8, 8",
                "lea r9, [rdx - 8]",
                "sub r9, r8",
                "mov rcx, qword ptr [rsi]",
                "mov r10, qword ptr [rsi + r8]",
                "mov r11, qword ptr [rsi + r9]",
                "mov rsi, qword ptr [rsi + rdx - 8]",
                "mov qword ptr [rdi], rcx",
                "mov qword ptr [rdi + r8], r10",
                "mov qword ptr [rdi + r9], r11",
                "mov qword ptr [rdi + rdx - 8], rsi",
                "ret",
                ".p2align 4",
                "5:",
                "cmp rdx, 4",
                "jb 6f",
                "mov ecx, dword ptr [rsi]",
                "mov r8d, dword ptr [rsi + rdx - 4]",
                "mov dword ptr [rdi], ecx",
                "mov dword ptr [rdi + rdx - 4], r8d",
                "ret",
                "6:",
                "mov r8, rdx",
                "shr r8, 1",
                "mov cl, byte ptr [rsi]",
                "mov r9b, byte ptr [rsi + r8]",
                "mov sil, byte ptr [rsi + rdx - 1]",
                "mov byte ptr [rdi], cl",
                "mov byte ptr [rdi + r8], r9b",
                "mov byte ptr [rdi + rdx - 1], sil",
                "ret",
                "18:",
                $ret_zero_n,
                "ret",
                // Branchless `ZERO_MASK` copy + zero-pad for `0 <= rcx < rdx <= 32`.
                ".p2align 4",
                "41:",
                $ret_masked_small,
                "lea r10, [rip + {zmask} + 32]",
                "sub r10, rcx",
                "cmp rdx, 16",
                "jb 42f",
                "vpand xmm1, xmm1, xmmword ptr [r10]",
                "vmovdqu xmm2, xmmword ptr [rsi + rdx - 16]",
                "lea r11, [r10 + rdx]",
                "vpand xmm2, xmm2, xmmword ptr [r11 - 16]",
                "vmovdqu xmmword ptr [rdi], xmm1",
                "vmovdqu xmmword ptr [rdi + rdx - 16], xmm2",
                "vzeroupper",
                "ret",
                "42:",
                "vzeroupper",
                "cmp rdx, 8",
                "jb 43f",
                "mov r8, qword ptr [rsi]",
                "and r8, qword ptr [r10]",
                "lea r11, [r10 + rdx]",
                "mov r9, qword ptr [rsi + rdx - 8]",
                "and r9, qword ptr [r11 - 8]",
                "mov qword ptr [rdi], r8",
                "mov qword ptr [rdi + rdx - 8], r9",
                "ret",
                "43:",
                "cmp rdx, 4",
                "jb 44f",
                "mov r8d, dword ptr [rsi]",
                "and r8d, dword ptr [r10]",
                "lea r11, [r10 + rdx]",
                "mov r9d, dword ptr [rsi + rdx - 4]",
                "and r9d, dword ptr [r11 - 4]",
                "mov dword ptr [rdi], r8d",
                "mov dword ptr [rdi + rdx - 4], r9d",
                "ret",
                "44:",
                "mov r9, rdx",
                "shr r9, 1",
                "mov r8b, byte ptr [rsi]",
                "and r8b, byte ptr [r10]",
                "mov r11b, byte ptr [rsi + r9]",
                "and r11b, byte ptr [r10 + r9]",
                "mov sil, byte ptr [rsi + rdx - 1]",
                "lea rcx, [r10 + rdx]",
                "and sil, byte ptr [rcx - 1]",
                "mov byte ptr [rdi], r8b",
                "mov byte ptr [rdi + r9], r11b",
                "mov byte ptr [rdi + rdx - 1], sil",
                "ret",
                // Tier 2 (`rdx > 32`): store bytes 0..32 and scan bytes 32..64 (page-safe).
                ".p2align 4",
                "20:",
                "test ecx, ecx",
                "jne 40f",
                "vmovdqu ymm2, ymmword ptr [rsi + 32]",
                "vmovdqu ymmword ptr [rdi], ymm1",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpmovmskb ecx, ymm3",
                "cmp rdx, 64",
                "ja 25f",
                "add rdi, 32",
                "add rsi, 32",
                "sub rdx, 32",
                "test ecx, ecx",
                "je 22f",
                "tzcnt ecx, ecx",
                "cmp rcx, rdx",
                "jae 22f",
                "vmovdqa ymm1, ymm2",
                "jmp 41b",
                "22:",
                $ret_tier2_trunc,
                "vmovdqu ymm2, ymmword ptr [rsi + rdx - 32]",
                "vmovdqu ymmword ptr [rdi + rdx - 32], ymm2",
                "vzeroupper",
                "ret",
                // `rdx > 64`: check bytes 32..64 for NUL, store, and align `rsi` to 64B (`64 | 4096`).
                ".p2align 4",
                "25:",
                "test ecx, ecx",
                "jne 26f",
                "vmovdqu ymmword ptr [rdi + 32], ymm2",
                "mov r8, rdi",
                "sub r8, rsi",
                "mov ecx, esi",
                "and ecx, 63",
                "add rsi, 64",
                "and rsi, -64",
                "lea rdx, [rdx + rcx - 64]",
                // 64B-aligned `rsi`, `rdx >= 1`, `r8 = dst - src` (also entered from cold `80:`).
                "28:",
                "cmp rdx, 128",
                "jb 35f",
                "test sil, 64",
                "je 32f",
                // Align `rsi` from 64 mod 128 to 128B with one 64B `vpminub` block.
                "vmovdqa ymm1, ymmword ptr [rsi]",
                "vmovdqa ymm2, ymmword ptr [rsi + 32]",
                "vpminub ymm5, ymm1, ymm2",
                "vpcmpeqb ymm5, ymm5, ymm0",
                "vpmovmskb ecx, ymm5",
                "test ecx, ecx",
                "jne 33f",
                "vmovdqu ymmword ptr [rsi + r8], ymm1",
                "vmovdqu ymmword ptr [rsi + r8 + 32], ymm2",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 128",
                "jb 36f",
                // Tier 3: 128B-aligned-source 128B/iter fused `vpminub` scan+copy loop (`128 | 4096`).
                ".p2align 5",
                "32:",
                "vmovdqa ymm1, ymmword ptr [rsi]",
                "vmovdqa ymm2, ymmword ptr [rsi + 32]",
                "vmovdqa ymm3, ymmword ptr [rsi + 64]",
                "vmovdqa ymm4, ymmword ptr [rsi + 96]",
                "vpminub ymm5, ymm1, ymm2",
                "vpminub ymm6, ymm3, ymm4",
                "vpminub ymm5, ymm5, ymm6",
                "vpcmpeqb ymm5, ymm5, ymm0",
                "vpmovmskb ecx, ymm5",
                "test ecx, ecx",
                "jne 33f",
                "vmovdqu ymmword ptr [rsi + r8], ymm1",
                "vmovdqu ymmword ptr [rsi + r8 + 32], ymm2",
                "vmovdqu ymmword ptr [rsi + r8 + 64], ymm3",
                "vmovdqu ymmword ptr [rsi + r8 + 96], ymm4",
                "add rsi, 128",
                "sub rdx, 128",
                "cmp rdx, 128",
                "jae 32b",
                // Remaining `0..=127` bytes at 64B-aligned `rsi` — loop-free 64B + 32B + tail!
                ".p2align 4",
                "35:",
                "cmp rdx, 64",
                "jb 37f",
                "36:",
                "vmovdqa ymm1, ymmword ptr [rsi]",
                "vmovdqa ymm2, ymmword ptr [rsi + 32]",
                "vpminub ymm5, ymm1, ymm2",
                "vpcmpeqb ymm5, ymm5, ymm0",
                "vpmovmskb ecx, ymm5",
                "test ecx, ecx",
                "jne 33f",
                "vmovdqu ymmword ptr [rsi + r8], ymm1",
                "vmovdqu ymmword ptr [rsi + r8 + 32], ymm2",
                "add rsi, 64",
                "sub rdx, 64",
                "37:",
                "cmp rdx, 32",
                "jb 30f",
                "vmovdqa ymm1, ymmword ptr [rsi]",
                "vpcmpeqb ymm2, ymm1, ymm0",
                "vpmovmskb ecx, ymm2",
                "test ecx, ecx",
                "jne 34f",
                "vmovdqu ymmword ptr [rsi + r8], ymm1",
                "add rsi, 32",
                "sub rdx, 32",
                "30:",
                "test rdx, rdx",
                "je 31f",
                "lea rdi, [rsi + r8]",
                "vmovdqa ymm1, ymmword ptr [rsi]",
                "vpcmpeqb ymm2, ymm1, ymm0",
                "vpmovmskb ecx, ymm2",
                "bts rcx, 32",
                "tzcnt rcx, rcx",
                "cmp rcx, rdx",
                "jb 41b",
                "jmp 1b",
                "31:",
                $ret_aligned_end,
                "vzeroupper",
                "ret",
                // Tier 2 NUL exit (`rdx > 64`, NUL in `32..63`).
                "26:",
                "add rdi, 32",
                "sub rdx, 32",
                "vmovdqa ymm1, ymm2",
                "jmp 40f",
                // Resolve NUL inside a 64B or 128B `vpminub` block (for 64B blocks, NUL is
                // guaranteed in `ymm1` or `ymm2`, so `ymm3`/`ymm4` are never inspected).
                ".p2align 4",
                "33:",
                "vpcmpeqb ymm5, ymm1, ymm0",
                "vpmovmskb ecx, ymm5",
                "test ecx, ecx",
                "jne 34f",
                "vmovdqu ymmword ptr [rsi + r8], ymm1",
                "add rsi, 32",
                "sub rdx, 32",
                "vpcmpeqb ymm5, ymm2, ymm0",
                "vpmovmskb ecx, ymm5",
                "test ecx, ecx",
                "jne 67f",
                "vmovdqu ymmword ptr [rsi + r8], ymm2",
                "add rsi, 32",
                "sub rdx, 32",
                "vpcmpeqb ymm5, ymm3, ymm0",
                "vpmovmskb ecx, ymm5",
                "test ecx, ecx",
                "jne 68f",
                "vmovdqu ymmword ptr [rsi + r8], ymm3",
                "add rsi, 32",
                "sub rdx, 32",
                "vpcmpeqb ymm5, ymm4, ymm0",
                "vpmovmskb ecx, ymm5",
                "vmovdqa ymm1, ymm4",
                "jmp 34f",
                "68:",
                "vmovdqa ymm1, ymm3",
                "jmp 34f",
                "67:",
                "vmovdqa ymm1, ymm2",
                "34:",
                "lea rdi, [rsi + r8]",
                // NUL found in `ymm1` (`ecx != 0`) with `rdx >= 32` and valid `rdi`.
                ".p2align 4",
                "40:",
                "tzcnt ecx, ecx",
                $ret_nul_wide,
                "lea r10, [rip + {zmask} + 32]",
                "sub r10, rcx",
                "vpand ymm1, ymm1, ymmword ptr [r10]",
                "cmp rdx, 64",
                "ja 45f",
                "vmovdqu ymmword ptr [rdi + rdx - 32], ymm0",
                "vmovdqu ymmword ptr [rdi], ymm1",
                "vzeroupper",
                "ret",
                "45:",
                "vmovdqu ymmword ptr [rdi], ymm1",
                "lea r8, [rdi + 32]",
                "lea r9, [rdx - 32]",
                // Zero-fill `r9 > 32` bytes at `r8` (`ymm0 == 0`).
                "55:",
                "cmp r9, 64",
                "ja 56f",
                "vmovdqu ymmword ptr [r8], ymm0",
                "vmovdqu ymmword ptr [r8 + r9 - 32], ymm0",
                "vzeroupper",
                "ret",
                "56:",
                "cmp r9, 128",
                "ja 57f",
                "vmovdqu ymmword ptr [r8], ymm0",
                "vmovdqu ymmword ptr [r8 + 32], ymm0",
                "vmovdqu ymmword ptr [r8 + r9 - 64], ymm0",
                "vmovdqu ymmword ptr [r8 + r9 - 32], ymm0",
                "vzeroupper",
                "ret",
                "57:",
                "mov rcx, qword ptr [rip + {nt_thresh}]",
                "cmp r9, rcx",
                "jae 70f",
                "54:",
                "vmovdqu ymmword ptr [r8], ymm0",
                "lea r10, [r8 + r9]",
                "add r8, 32",
                "and r8, -32",
                "lea r11, [r10 - 128]",
                "cmp r8, r11",
                "ja 59f",
                ".p2align 5",
                "58:",
                "vmovdqa ymmword ptr [r8], ymm0",
                "vmovdqa ymmword ptr [r8 + 32], ymm0",
                "vmovdqa ymmword ptr [r8 + 64], ymm0",
                "vmovdqa ymmword ptr [r8 + 96], ymm0",
                "add r8, 128",
                "cmp r8, r11",
                "jbe 58b",
                "59:",
                "vmovdqu ymmword ptr [r10 - 128], ymm0",
                "vmovdqu ymmword ptr [r10 - 96], ymm0",
                "vmovdqu ymmword ptr [r10 - 64], ymm0",
                "vmovdqu ymmword ptr [r10 - 32], ymm0",
                "vzeroupper",
                "ret",
                // Non-temporal zero-pad (`r9 >= NT_MEMSET_THRESHOLD`, or `rcx == 0` cold init).
                ".p2align 4",
                "70:",
                "test rcx, rcx",
                "je 79f",
                "mov rdi, r8",
                "mov rdx, r9",
                nt_fill_ymm!(),
                // Cold one-time NT threshold init (`nt_cold_init!`), then retry the threshold check.
                ".p2align 4",
                "79:",
                "vzeroupper",
                nt_cold_init!(
                    save = ["rax", "r8", "r9"],
                    reload = "vpxor xmm0, xmm0, xmm0\n",
                    retry = "57b",
                ),
                // Cold page-cross path: `(src & 0xfff) > 0xfc0` (`rdx >= 1`, no `ymm` touched yet).
                // Byte-copy strictly in-bounds until NUL, `rdx == 0`, or 64B alignment on next page.
                ".p2align 4",
                "80:",
                "mov cl, byte ptr [rsi]",
                "mov byte ptr [rdi], cl",
                "inc rdi",
                "dec rdx",
                "test cl, cl",
                "je 82f",
                "test rdx, rdx",
                "je 18b",
                "inc rsi",
                "test esi, 63",
                "jne 80b",
                "mov r8, rdi",
                "sub r8, rsi",
                "jmp 28b",
                "82:",
                $ret_cold_nul,
                "test rdx, rdx",
                "je 87f",
                "cmp rdx, 32",
                "jbe 83f",
                "mov r8, rdi",
                "mov r9, rdx",
                "jmp 55b",
                "83:",
                "mov byte ptr [rdi], 0",
                "inc rdi",
                "dec rdx",
                "jne 83b",
                "87:",
                "ret",
                kernel_section_align!(),
                zmask = sym super::ZERO_MASK,
                nt_thresh = sym super::super::cache::NT_MEMSET_THRESHOLD,
                init_nt = sym super::super::cache::init_nt_thresholds,
            )
        }
    };
}

mod memccpy;
mod memchr;
#[cfg(not(windows))] // `win64::memcmp` replaces it completely.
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
#[cfg(not(windows))]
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

/// 64-byte aligned mask table `[0xFF; 32] ++ [0x00; 32]` shared by `strncpy` and `stpncpy`.
///
/// Indexing at `&ZERO_MASK[32 - k]` (`k in 0..=32`) yields a mask with `k` leading `0xFF` bytes
/// followed by `0x00` bytes — merging copy and NUL-padding into a single branchless `vpand`/`and`.
#[repr(C, align(64))]
pub(super) struct ZeroMask([u8; 64]);

pub(super) static ZERO_MASK: ZeroMask = ZeroMask([
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
]);

/// Single-cache-line (48-byte) constant table for AVX2 `vpshufb` 256-bit byte-set membership
/// (`strspn`, `strcspn`, `strpbrk`), loaded via `vbroadcasti128`:
/// - `+0..+16`: `[0x0F; 16]` low-nibble mask
/// - `+16..+32`: `[1,2,4,8,16,32,64,128, 0..0]` (high nibbles 0..7)
/// - `+32..+48`: `[0..0, 1,2,4,8,16,32,64,128]` (high nibbles 8..15)
#[repr(C, align(64))]
pub(super) struct SpnLuts([u8; 48]);

pub(super) static SPN_LUTS: SpnLuts = SpnLuts([
    0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F,
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
]);
