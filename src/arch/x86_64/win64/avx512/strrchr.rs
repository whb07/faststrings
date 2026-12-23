//! Win64 AVX-512 `strrchr`: the tiers of `avx512::strrchr` in the registers Win64 lets a callee clobber.
//! Strings that start within 64 bytes of the end of a page take the System V kernel through the bridge.

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strrchr(_s: *const u8, _c: i32) -> *const u8 {
    entry_asm_avx512!(
        strrchr;
        "vpbroadcastb zmm16, edx",
        "vpxorq xmm22, xmm22, xmm22",
        "mov eax, ecx",
        "and eax, 0xfff",
        "cmp eax, 0xfc0",
        "ja {bridge}",
        // Tier 1: bytes 0..63.
        "vmovdqu64 zmm17, zmmword ptr [rcx]",
        "vpcmpeqb k2, zmm17, zmm16",
        "vpcmpeqb k1, zmm17, zmm22",
        "kmovq r8, k1",
        "kmovq rax, k2",
        "test r8, r8",
        "je 12f",
        "blsmsk r8, r8",
        "xor r9d, r9d",
        "and rax, r8",
        "bsr rax, rax",
        "lea rax, [rcx + rax]",
        "cmove rax, r9",
        "ret",
        // Tier 2.5: four 64B-aligned checks for the NUL only. `r10` = matches in tier 1, `r9` = the last
        // 256B block with a match (0: none yet), whose bytes are in `zmm24..27`.
        ".p2align 4",
        "12:",
        "xor r9d, r9d",
        "mov r10, rax",
        "lea r8, [rcx + 64]",
        strrchr_after_first_64!(at = "r8", nul = "r11", block = "r9", seen = "r10", s = "rcx"),
        kernel_section_align!(),
        bridge = sym super::bridge::strrchr,
    )
}
