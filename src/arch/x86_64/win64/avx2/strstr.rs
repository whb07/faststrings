//! Win64 AVX2 `strstr` for needles of 2 to 15 bytes, the method of `avx2::strstr` in the registers
//! Win64 lets a callee clobber.
//!
//! - Probes for the first needle byte and a distinct later one (`off <= 14` bytes further), 32
//!   positions at a time, and checks each candidate with one 16B compare. That bounds the work per
//!   haystack byte, so unlike the System V kernel it needs no debt counter to stay linear.
//! - A 1-byte needle is `strchr`.
//! - A longer needle, one close to the end of a page, or a haystack position within 64 bytes of the
//!   end of a page moves to the System V kernel through the bridge. Everything before that position
//!   is already ruled out, so the search continues there.

#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strstr(_haystack: *const u8, _needle: *const u8) -> *const u8 {
    entry_asm!(
        strstr;
        "movzx eax, byte ptr [rdx]",
        "test al, al",
        "je 18f",
        "cmp byte ptr [rdx + 1], 0",
        "je 19f",
        "mov r8d, edx",
        "and r8d, 0xfff",
        "cmp r8d, 0xff0",
        "ja {bridge}",
        "mov r8d, ecx",
        "and r8d, 0xfff",
        "cmp r8d, 0xfc0",
        "ja {bridge}",
        // `xmm5` = needle, `r10d` = `(1 << nlen) - 1`, `r8` = `nlen - 1`.
        "vpxor xmm0, xmm0, xmm0",
        "vmovdqu xmm5, xmmword ptr [rdx]",
        "vpcmpeqb xmm3, xmm5, xmm0",
        "vpmovmskb r10d, xmm3",
        "test r10d, r10d",
        "je {bridge}",
        "tzcnt r8d, r10d",
        "blsmsk r10d, r10d",
        "shr r10d, 1",
        "dec r8d",
        // Second probe byte: the last one, or the middle one if that equals the first.
        "movzx r9d, byte ptr [rdx + r8]",
        "cmp r9b, al",
        "je 16f",
        "17:",
        "vmovd xmm1, eax",
        "vpbroadcastb ymm1, xmm1",
        "vmovd xmm2, r9d",
        "vpbroadcastb ymm2, xmm2",
        // 32 positions from `rcx`, at most `0xfc0` into its page: `r9d` = candidates, `eax` = NULs.
        ".p2align 4",
        "20:",
        "vmovdqu ymm4, ymmword ptr [rcx]",
        "vpcmpeqb ymm3, ymm2, ymmword ptr [rcx + r8]",
        "vpand ymm3, ymm3, ymm4",
        "vpcmpeqb ymm3, ymm3, ymm1",
        "vpcmpeqb ymm4, ymm4, ymm0",
        "vpmovmskb r9d, ymm3",
        "vpmovmskb eax, ymm4",
        // Drop the candidates past the first NUL.
        "blsmsk r11d, eax",
        "and r9d, r11d",
        "jne 30f",
        "21:",
        "test eax, eax",
        "jne 28f",
        "add rcx, 32",
        "and rcx, -32",
        "mov r11d, ecx",
        "and r11d, 0xfff",
        "cmp r11d, 0xfc0",
        "jbe 20b",
        "vzeroupper",
        "jmp {bridge}",
        // Check each candidate.
        ".p2align 4",
        "30:",
        "tzcnt r11d, r9d",
        "vpcmpeqb xmm3, xmm5, xmmword ptr [rcx + r11]",
        "vpmovmskb r11d, xmm3",
        "not r11d",
        "test r11d, r10d",
        "je 31f",
        "blsr r9d, r9d",
        "jne 30b",
        "jmp 21b",
        "31:",
        "tzcnt eax, r9d",
        "add rax, rcx",
        "vzeroupper",
        "ret",
        "28:",
        "xor eax, eax",
        "vzeroupper",
        "ret",
        "16:",
        "shr r8d, 1",
        "movzx r9d, byte ptr [rdx + r8]",
        "jmp 17b",
        "18:",
        "mov rax, rcx",
        "ret",
        "19:",
        "mov edx, eax",
        "jmp {strchr}",
        kernel_section_align!(),
        bridge = sym super::bridge::strstr,
        strchr = sym super::strchr,
    )
}
