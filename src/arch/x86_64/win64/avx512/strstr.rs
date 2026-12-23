//! Win64 AVX-512 `strstr` for needles of 2 to 63 bytes, the method of `avx512::strstr` in the registers
//! Win64 lets a callee clobber.
//!
//! - Probes for the first needle byte and the last one (the middle one if those are equal), 64 positions
//!   at a time, and checks each candidate with one masked 64B compare. That bounds the work per haystack
//!   byte, so unlike the System V kernel it needs no debt counter to stay linear.
//! - A 1-byte needle is `strchr`.
//! - A longer needle, one within 64 bytes of the end of a page, or a haystack position within 128 bytes
//!   of the end of a page moves to the System V kernel through the bridge. Everything before that
//!   position is already ruled out, so the search continues there.

#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strstr(_haystack: *const u8, _needle: *const u8) -> *const u8 {
    entry_asm_avx512!(
        strstr;
        "movzx eax, byte ptr [rdx]",
        "test al, al",
        "je 18f",
        "cmp byte ptr [rdx + 1], 0",
        "je 19f",
        "mov r8d, edx",
        "and r8d, 0xfff",
        "cmp r8d, 0xfc0",
        "ja {bridge}",
        "mov r8d, ecx",
        "and r8d, 0xfff",
        "cmp r8d, 0xf80",
        "ja {bridge}",
        // `zmm24` = needle, `k7` = `(1 << nlen) - 1`, `r8` = `nlen - 1`.
        "vmovdqu64 zmm24, zmmword ptr [rdx]",
        "vptestnmb k0, zmm24, zmm24",
        "kmovq r10, k0",
        "test r10, r10",
        "je {bridge}",
        "tzcnt r8, r10",
        "blsmsk r10, r10",
        "shr r10, 1",
        "kmovq k7, r10",
        "dec r8d",
        // Second probe byte.
        "movzx r9d, byte ptr [rdx + r8]",
        "cmp r9b, al",
        "je 16f",
        "17:",
        "vpbroadcastb zmm16, eax",
        "vpbroadcastb zmm17, r9d",
        // 64 positions from `rcx`, at most `0xf80` into its page, so that every candidate's 64B window
        // stays on it too: `r9` = candidates, `rax` = NULs.
        ".p2align 4",
        "20:",
        "vmovdqu64 zmm18, zmmword ptr [rcx]",
        "vptestnmb k1, zmm18, zmm18",
        "vpcmpeqb k2, zmm18, zmm16",
        "vpcmpeqb k2{{k2}}, zmm17, zmmword ptr [rcx + r8]",
        "kmovq rax, k1",
        "kmovq r9, k2",
        // Drop the candidates past the first NUL.
        "blsmsk r11, rax",
        "and r9, r11",
        "jne 30f",
        "21:",
        "test rax, rax",
        "jne 28f",
        "add rcx, 64",
        "and rcx, -64",
        "mov r11d, ecx",
        "and r11d, 0xfff",
        "cmp r11d, 0xf80",
        "jbe 20b",
        "jmp {bridge}",
        // Check each candidate.
        ".p2align 4",
        "30:",
        "tzcnt r11, r9",
        "vpcmpneqb k3{{k7}}, zmm24, zmmword ptr [rcx + r11]",
        "kortestq k3, k3",
        "je 31f",
        "blsr r9, r9",
        "jne 30b",
        "jmp 21b",
        "31:",
        "lea rax, [rcx + r11]",
        "ret",
        "28:",
        "xor eax, eax",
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
        strchr = sym super::bridge::strchr,
    )
}
