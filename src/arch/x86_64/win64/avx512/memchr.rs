//! Win64 AVX-512 `memchr`: `avx512::memchr` in the registers Win64 lets a callee clobber, except that
//! bytes 64..319 take one check without branches. Against the sequential checks there, on the fleet mix
//! (Xeon 8581C): miss 6.92 -> 6.02 ns, hit unchanged (2.33 -> 2.31).
//!
//! When a check before the loop would read across a page, the System V kernel takes over through the
//! bridge.

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    entry_asm_avx512!(
        memchr;
        "test r8, r8",
        "je 18f",
        "vpbroadcastb zmm16, edx",
        "mov r9d, ecx",
        "and r9d, 0xfff",
        "cmp r9d, 0xfc0",
        "ja {bridge}",
        // Tier 1: bytes 0..31. A match at or past `n` becomes null without a branch.
        "vpcmpeqb k0, ymm16, ymmword ptr [rcx]",
        "kmovd eax, k0",
        "test eax, eax",
        "je 10f",
        "tzcnt eax, eax",
        "xor r9d, r9d",
        "cmp rax, r8",
        "lea rax, [rcx + rax]",
        "cmovae rax, r9",
        "ret",
        "18:",
        "xor eax, eax",
        "ret",
        // Tier 2: bytes 32..63.
        ".p2align 4",
        "10:",
        "vpcmpeqb k0, ymm16, ymmword ptr [rcx + 32]",
        "kmovd eax, k0",
        "test eax, eax",
        "jne 16f",
        "cmp r8, 64",
        "jbe 18b",
        "cmp r9d, 0xec0",
        "ja {bridge}",
        // Tier 2.5: bytes 64..319 in one check.
        "vpcmpeqb k1, zmm16, zmmword ptr [rcx + 64]",
        "vpcmpeqb k2, zmm16, zmmword ptr [rcx + 128]",
        "vpcmpeqb k3, zmm16, zmmword ptr [rcx + 192]",
        "vpcmpeqb k4, zmm16, zmmword ptr [rcx + 256]",
        "korq k5, k1, k2",
        "korq k6, k3, k4",
        "kortestq k5, k6",
        "jne 25f",
        "cmp r8, 320",
        "jbe 18b",
        // `r9` = 256B-aligned position in `[s + 65, s + 320]`, `r10` = bytes left there, `>= 1` (exact
        // mod 2^64 up to `n = usize::MAX`).
        "lea r9, [rcx + 320]",
        "and r9, -256",
        "lea r10, [rcx + r8]",
        "sub r10, r9",
        "jmp 22f",
        "25:",
        "lea r9, [rcx + 64]",
        "jmp 24f",
        // Tier 3: 256B-aligned 256B/iter loop.
        ".p2align 5",
        "20:",
        "add r9, 256",
        "sub r10, 256",
        "jbe 19f",
        "22:",
        "vpcmpeqb k1, zmm16, zmmword ptr [r9]",
        "vpcmpeqb k2, zmm16, zmmword ptr [r9 + 64]",
        "vpcmpeqb k3, zmm16, zmmword ptr [r9 + 128]",
        "vpcmpeqb k4, zmm16, zmmword ptr [r9 + 192]",
        "korq k5, k1, k2",
        "korq k6, k3, k4",
        "kortestq k5, k6",
        "je 20b",
        // Leftmost match in the 256 bytes at `r9`, if before `n`.
        "24:",
        first_of_256!("k1", "k2", "k3", "k4", tmp = "r10"),
        "add rax, r9",
        "mov rdx, rax",
        "sub rdx, rcx",
        "xor r9d, r9d",
        "cmp rdx, r8",
        "cmovae rax, r9",
        "ret",
        ".p2align 4",
        "19:",
        "xor eax, eax",
        "ret",
        // Match in bytes 32..63.
        ".p2align 4",
        "16:",
        "tzcnt eax, eax",
        "add eax, 32",
        "cmp rax, r8",
        "jae 19b",
        "add rax, rcx",
        "ret",
        kernel_section_align!(),
        bridge = sym super::bridge::memchr,
    )
}
