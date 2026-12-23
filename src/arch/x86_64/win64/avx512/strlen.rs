//! Win64 AVX-512 `strlen`: tiers 1 and 3 of `avx512::strlen` in the registers Win64 lets a callee
//! clobber. Between them, bytes 64..255 take one check without branches, as in `avx512::strnlen`:
//! against the sequential checks of `avx512::strlen`, 8.75 -> 8.58 ns on the fleet mix (Xeon 8581C).
//!
//! When tier 1 or 2 would read across a page, the System V kernel takes over through the bridge.

#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strlen(_s: *const u8) -> usize {
    entry_asm_avx512!(
        strlen;
        "vpxorq xmm16, xmm16, xmm16",
        "mov r8d, ecx",
        "and r8d, 0xfff",
        "cmp r8d, 0xfc0",
        "ja {bridge}",
        // Tier 1: bytes 0..63.
        "vpcmpeqb k0, zmm16, zmmword ptr [rcx]",
        "kmovq rax, k0",
        "test rax, rax",
        "je 10f",
        "tzcnt rax, rax",
        "ret",
        ".p2align 4",
        "10:",
        "cmp r8d, 0xf00",
        "ja {bridge}",
        // Tier 2: bytes 64..255 in one check, resolved without branches.
        "vpcmpeqb k0, zmm16, zmmword ptr [rcx + 64]",
        "vpcmpeqb k1, zmm16, zmmword ptr [rcx + 128]",
        "vpcmpeqb k2, zmm16, zmmword ptr [rcx + 192]",
        "kmovq rax, k0",
        "kmovq r8, k1",
        "kmovq r9, k2",
        "mov r10, rax",
        "or r10, r8",
        "or r10, r9",
        "je 19f",
        "tzcnt r9, r9",
        "add r9d, 192",
        "tzcnt r8, r8",
        "lea r8d, [r8 + 128]",
        "cmovc r8d, r9d",
        "tzcnt rax, rax",
        "lea eax, [rax + 64]",
        "cmovc eax, r8d",
        "ret",
        "19:",
        "lea rdx, [rcx + 256]",
        "and rdx, -256",
        // Tier 3: 256B-aligned 256B/iter loop.
        ".p2align 5",
        "20:",
        nul_block_256!("rdx"),
        "kortestq k1, k2",
        "jne 21f",
        "add rdx, 256",
        "jmp 20b",
        // First NUL in the 256B block at `rdx`.
        ".p2align 4",
        "21:",
        "vpcmpeqb k0, zmm16, zmm17",
        "vpcmpeqb k3, zmm16, zmm19",
        "sub rdx, rcx",
        first_of_256!("k0", "k1", "k3", "k2", tmp = "r9"),
        "add rax, rdx",
        "ret",
        kernel_section_align!(),
        bridge = sym super::bridge::strlen,
    )
}
