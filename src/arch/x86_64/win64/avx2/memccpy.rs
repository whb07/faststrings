//! Win64 AVX2 `memccpy` for a stop byte or an `n` within the first 64 bytes: tiers 1 and 2 of
//! `avx2::memccpy` in the registers Win64 lets a callee clobber.
//!
//! The rest of a longer copy, and any copy that starts within 64 bytes of the end of a source page,
//! moves to the System V kernel through the bridge at the current pointers.

#[unsafe(naked)]
pub unsafe extern "C" fn memccpy(
    _dst: *mut u8,
    _src: *const u8,
    _c: i32,
    _n: usize,
) -> *mut u8 {
    entry_asm!(
        memccpy;
        "test r9, r9",
        "je 99f",
        "mov r10d, edx",
        "and r10d, 0xfff",
        "cmp r10d, 0xfc0",
        "ja {bridge}",
        "vmovd xmm0, r8d",
        "vpbroadcastb ymm0, xmm0",
        // Bytes 0..31.
        "vmovdqu ymm1, ymmword ptr [rdx]",
        "vpcmpeqb ymm2, ymm1, ymm0",
        "vpmovmskb r10d, ymm2",
        "cmp r9, 32",
        "ja 20f",
        "bts r10, 32",
        "tzcnt r10, r10",
        "cmp r10, r9",
        "jb 10f",
        // Not found in `n` bytes: copy them and return null.
        "mov r8, r9",
        "xor eax, eax",
        "1:",
        "vzeroupper",
        copy_1_to_32!(empty = ""),
        "99:",
        "xor eax, eax",
        "ret",
        // Found at `r10 <= 31`: copy through it and return the address after it.
        ".p2align 4",
        "10:",
        "lea r8, [r10 + 1]",
        "lea rax, [rcx + r8]",
        "jmp 1b",
        // `n > 32`.
        ".p2align 4",
        "20:",
        "test r10d, r10d",
        "jne 21f",
        "vmovdqu ymm2, ymmword ptr [rdx + 32]",
        "vmovdqu ymmword ptr [rcx], ymm1",
        "vpcmpeqb ymm3, ymm2, ymm0",
        "vpmovmskb r10d, ymm3",
        "tzcnt r10d, r10d", // 32 if there is none
        "lea r11, [r9 - 32]",
        "cmp r10, r11",
        "jae 23f",
        "cmp r10d, 32",
        "je 25f",
        // Found at `32 + r10`: overlapping 32B tail.
        "lea rax, [rcx + r10 + 33]",
        "vmovdqu ymm2, ymmword ptr [rdx + r10 + 1]",
        "vmovdqu ymmword ptr [rcx + r10 + 1], ymm2",
        "vzeroupper",
        "ret",
        // Not found and `33 <= n <= 64`.
        "23:",
        "vmovdqu ymm2, ymmword ptr [rdx + r9 - 32]",
        "vmovdqu ymmword ptr [rcx + r9 - 32], ymm2",
        "xor eax, eax",
        "vzeroupper",
        "ret",
        "21:",
        "tzcnt r10d, r10d",
        "jmp 10b",
        // `n > 64` and not in the first 64 bytes.
        ".p2align 4",
        "25:",
        "vmovdqu ymmword ptr [rcx + 32], ymm2",
        "add rcx, 64",
        "add rdx, 64",
        "sub r9, 64",
        "vzeroupper",
        "jmp {bridge}",
        kernel_section_align!(),
        bridge = sym super::bridge::memccpy,
    )
}
