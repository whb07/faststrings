//! Win64 AVX-512 `memrchr`: the tiers of `avx512::memrchr` in the registers Win64 lets a callee clobber.
//! Buffers that end within the first 32 bytes of a page take the System V kernel through the bridge.

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    entry_asm_avx512!(
        memrchr;
        "test r8, r8",
        "je 18f",
        "lea r9, [rcx + r8]",
        "vpbroadcastb zmm16, edx",
        "lea eax, [r9 - 1]",
        "test eax, 0xfe0",
        "je {bridge}",
        // Tier 1: the last 32 bytes, for any `n`. A match before `s` becomes null without a branch.
        "vpcmpeqb k0, ymm16, ymmword ptr [r9 - 32]",
        "kmovd eax, k0",
        "test eax, eax",
        "je 10f",
        "bsr edx, eax",
        "lea rax, [r9 + rdx - 32]",
        "xor edx, edx",
        "cmp rax, rcx",
        "cmovb rax, rdx",
        "ret",
        "18:",
        "xor eax, eax",
        "ret",
        ".p2align 4",
        memrchr_after_last_32!(s = "rcx", end = "r9", n = "r8", at = "r10", left = "r11"),
        kernel_section_align!(),
        bridge = sym super::bridge::memrchr,
    )
}
