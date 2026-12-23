//! Win64 AVX2 `strchr` and `strchrnul`: the tiers of `avx2::impl_strchr_kernel!` in the registers
//! Win64 lets a callee clobber. Strings that come close to the end of a page in their first 128
//! bytes take the System V kernel through the bridge.
//!
//! The 128B/iter loop has one vector register too few to keep both a zero and a scratch, so it makes
//! the zero anew in every iteration: `vpxor` of a register with itself needs no execution unit.

/// `$ret_rcx` / `$ret_r8` turn the hit offset `rax` from `rcx` / `r8` into the return value and may
/// clobber `r9`: just the pointer for `strchrnul`; `strchr` reads the byte back and returns null if
/// it is not `c` (`dl`).
macro_rules! impl_strchr {
    ($name:ident, ret_rcx = $ret_rcx:literal, ret_r8 = $ret_r8:literal) => {
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $name(_s: *const u8, _c: i32) -> *const u8 {
            entry_asm!(
                $name;
                "mov r8d, ecx",
                "vmovd xmm0, edx",
                "and r8d, 0xfff",
                "vpbroadcastb ymm0, xmm0",
                "vpxor xmm1, xmm1, xmm1",
                "cmp r8d, 0xfe0",
                "ja 90f",
                // Tier 1: bytes 0..31.
                "vmovdqu ymm2, ymmword ptr [rcx]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb eax, ymm2",
                "test eax, eax",
                "je 10f",
                "tzcnt eax, eax",
                $ret_rcx,
                "vzeroupper",
                "ret",
                // Tier 2: bytes 32..127 in one check (page-safe up to page offset `0xf80`).
                ".p2align 4",
                "10:",
                "cmp r8d, 0xf80",
                "ja 89f",
                "vmovdqu ymm2, ymmword ptr [rcx + 32]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb eax, ymm2",
                "vmovdqu ymm4, ymmword ptr [rcx + 64]",
                "vpcmpeqb ymm5, ymm4, ymm0",
                "vpcmpeqb ymm4, ymm4, ymm1",
                "vpor ymm4, ymm4, ymm5",
                "vpmovmskb r8d, ymm4",
                "vmovdqu ymm2, ymmword ptr [rcx + 96]",
                "vpcmpeqb ymm3, ymm2, ymm0",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpor ymm2, ymm2, ymm3",
                "vpmovmskb r9d, ymm2",
                "shl r8, 32",
                "or rax, r8",
                "mov r8, rax",
                "or r8, r9",
                "je 40f",
                "tzcnt r9, r9",
                "add r9d, 96",
                "tzcnt rax, rax",
                "lea eax, [rax + 32]",
                "cmovc eax, r9d",
                $ret_rcx,
                "vzeroupper",
                "ret",
                // Tier 3: 128B-aligned loop. Everything before the aligned `r8` is proven clear.
                ".p2align 4",
                "40:",
                "lea r8, [rcx + 128]",
                "and r8, -128",
                ".p2align 5",
                "41:",
                "vmovdqa ymm2, ymmword ptr [r8]",
                "vmovdqa ymm3, ymmword ptr [r8 + 32]",
                "vmovdqa ymm4, ymmword ptr [r8 + 64]",
                "vmovdqa ymm5, ymmword ptr [r8 + 96]",
                "vpxor ymm1, ymm2, ymm0",
                "vpminub ymm2, ymm2, ymm1",
                "vpxor ymm1, ymm3, ymm0",
                "vpminub ymm3, ymm3, ymm1",
                "vpxor ymm1, ymm4, ymm0",
                "vpminub ymm4, ymm4, ymm1",
                "vpxor ymm1, ymm5, ymm0",
                "vpminub ymm5, ymm5, ymm1",
                "vpminub ymm3, ymm3, ymm2",
                "vpminub ymm5, ymm5, ymm4",
                "vpminub ymm5, ymm5, ymm3",
                "vpxor xmm1, xmm1, xmm1",
                "vpcmpeqb ymm5, ymm5, ymm1",
                "vpmovmskb r9d, ymm5",
                "sub r8, -128",
                "test r9d, r9d",
                "je 41b",
                // First hit in the 128B block at `r8`. `r9d` has the hits of all four vectors, so it
                // is exact for the last one when the first three are clear.
                "add r8, -128",
                "vpcmpeqb ymm2, ymm2, ymm1",
                "vpcmpeqb ymm3, ymm3, ymm1",
                "vpcmpeqb ymm4, ymm4, ymm1",
                "vpmovmskb eax, ymm2",
                "vpmovmskb r10d, ymm3",
                "vpmovmskb r11d, ymm4",
                "shl r10, 32",
                "or rax, r10",
                "shl r9, 32",
                "or r9, r11",
                "tzcnt r10, r9",
                "add r10d, 64",
                "tzcnt rax, rax",
                "cmovc eax, r10d",
                $ret_r8,
                "vzeroupper",
                "ret",
                "89:",
                "add rcx, 32", // proven clear
                "90:",
                "vzeroupper",
                "jmp {bridge}",
                kernel_section_align!(),
                bridge = sym super::bridge::$name,
            )
        }
    };
}

impl_strchr!(
    strchr,
    ret_rcx = "lea r9, [rcx + rax]\nxor eax, eax\ncmp byte ptr [r9], dl\ncmove rax, r9",
    ret_r8 = "lea r9, [r8 + rax]\nxor eax, eax\ncmp byte ptr [r9], dl\ncmove rax, r9"
);
impl_strchr!(
    strchrnul,
    ret_rcx = "add rax, rcx",
    ret_r8 = "add rax, r8"
);
