//! `x86_64` AVX-512 `strlen` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `zmm16..zmm20` and `k0..k2` only (zero `vzeroupper` needed):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Tier 1 (`0..63B`, ~82% of fleet): one-shot unaligned 64B `vpcmpeqb k0` + `tzcnt`.
//! - Tier 2.5 (`64..319B`, P85/P90): 64B-aligned 4x 64B direct checks (zero `vpminub` latency),
//!   then branchless 256B alignment.
//! - Tier 3 (`>= 320B`): 256B-aligned 256B/iter P0/P5-balanced folded-load `2x vpminub` +
//!   `2x vpcmpeqb k1/k2` + `kortestq k1, k2` loop (strictly page-safe since `256 | 4096`).

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strlen(_s: *const u8) -> usize {
    naked_asm!(
        "endbr64",
        "vpxorq xmm16, xmm16, xmm16",
        "mov eax, edi",
        "and eax, 0xfff",
        "cmp eax, 0xfc0",
        "ja 80f",
        // Tier 1: bytes 0..63 (~82% of fleet calls), zero `vzeroupper`.
        "vpcmpeqb k0, zmm16, zmmword ptr [rdi]",
        "kmovq rax, k0",
        "test rax, rax",
        "je 10f",
        "tzcnt rax, rax",
        "ret",
        // Tier 2.5: 4x sequential 64B-aligned checks (covers 64..319B with zero `vpminub` latency).
        ".p2align 4",
        "10:",
        "lea rcx, [rdi + 64]",
        "and rcx, -64",
        "vpcmpeqb k0, zmm16, zmmword ptr [rcx]",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 26f",
        "vpcmpeqb k0, zmm16, zmmword ptr [rcx + 64]",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 27f",
        "vpcmpeqb k0, zmm16, zmmword ptr [rcx + 128]",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 28f",
        "vpcmpeqb k0, zmm16, zmmword ptr [rcx + 192]",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 29f",
        // Branchless 256B alignment (safe: `[rcx..rcx+256)` is already proven NUL-free).
        "add rcx, 256",
        "and rcx, -256",
        // Tier 3: 256B-aligned 256B/iter P0/P5-balanced `vpminub` + `vpcmpeqb` + `kortestq` loop.
        ".p2align 5",
        "20:",
        "vmovdqa64 zmm17, zmmword ptr [rcx]",
        "vpminub zmm18, zmm17, zmmword ptr [rcx + 64]",
        "vmovdqa64 zmm19, zmmword ptr [rcx + 128]",
        "vpminub zmm20, zmm19, zmmword ptr [rcx + 192]",
        "vpcmpeqb k1, zmm16, zmm18",
        "vpcmpeqb k2, zmm16, zmm20",
        "kortestq k1, k2",
        "jne 21f",
        "add rcx, 256",
        "jmp 20b",
        // Resolve NUL in 256B block at `rcx` (zero re-loads: `k1` = [0..128), `k2` = [128..256)).
        ".p2align 4",
        "21:",
        "kmovq rdx, k1",
        "test rdx, rdx",
        "je 22f",
        "vpcmpeqb k0, zmm16, zmm17",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 26f",
        "mov rax, rdx",
        "jmp 27f",
        "22:",
        "vpcmpeqb k0, zmm16, zmm19",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 28f",
        "kmovq rax, k2",
        "29:",
        "add rcx, 192",
        "jmp 26f",
        "27:",
        "add rcx, 64",
        "jmp 26f",
        "28:",
        "add rcx, 128",
        "26:",
        "tzcnt rax, rax",
        "sub rcx, rdi",
        "add rax, rcx",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfc0`.
        ".p2align 4",
        "80:",
        "mov r8, rdi",
        "and r8, -64",
        "mov ecx, edi",
        "and ecx, 63",
        "vpcmpeqb k0, zmm16, zmmword ptr [r8]",
        "kmovq rax, k0",
        "shrx rax, rax, rcx",
        "test rax, rax",
        "jne 82f",
        // Since `(s & 0xfff) > 0xfc0`, `r8 & 0xfff == 0xfc0` so `r8 + 64` is 4 KiB-aligned (`256 | 4096`).
        "lea rcx, [r8 + 64]",
        "jmp 20b",
        "82:",
        "tzcnt rax, rax",
        "ret",
        kernel_section_align!(),
    )
}
