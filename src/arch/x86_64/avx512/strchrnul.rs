//! `x86_64` AVX-512 `strchrnul` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `ymm16..18`, `zmm16..23`, and `k0..k4` only (zero `vzeroupper`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Direct GPR `vpbroadcastb zmm16, esi` (populates both `ymm16` and `zmm16`).
//! - Tier 1 (`0..31B`, ~75-80% of fleet): one-shot unaligned 32B EVEX `vpxorq` + `vpminub` +
//!   `vptestnmb` + `kmovd` (avoids 64B cache-line splits on short hits).
//! - Tier 2 (`32..63B`): unconditional 32B-aligned check + branchless 64B alignment (eliminates
//!   the 50/50 `test cl, 32` branch misprediction).
//! - Tier 2.5 (`64..255B`): up to 3x 64B-aligned ZMM checks at `[rcx + 0/64/128]` (no serial
//!   pointer-add chain) aligning `rcx` to 256B with zero re-scan.
//! - Tier 3 (`>= 256B`): 256B-aligned 256B/iter P0/P5-balanced `vpcmpneqb` + `vpxorq` +
//!   `vpminub` + `vptestmb k0{k4}` + `kortestq` loop (zero `korq`, zero re-loads on exit).

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strchrnul(_s: *const u8, _c: i32) -> *const u8 {
    naked_asm!(
        "endbr64",
        "vpbroadcastb zmm16, esi",
        "mov eax, edi",
        "and eax, 0xfff",
        "cmp eax, 0xfe0",
        "ja 80f",
        // Tier 1: bytes 0..31 (~75-80% of fleet), 32B EVEX avoids 64B splits on short hits.
        "vmovdqu64 ymm17, ymmword ptr [rdi]",
        "vpxorq ymm18, ymm16, ymm17",
        "vpminub ymm18, ymm17, ymm18",
        "vptestnmb k0, ymm18, ymm18",
        "kmovd eax, k0",
        "test eax, eax",
        "je 10f",
        "17:",
        "tzcnt eax, eax",
        "add rax, rdi",
        "ret",
        // Tier 2: unconditional 32B-aligned check + branchless 64B alignment.
        ".p2align 4",
        "10:",
        "lea rcx, [rdi + 32]",
        "and rcx, -32",
        "vmovdqa64 ymm17, ymmword ptr [rcx]",
        "vpxorq ymm18, ymm16, ymm17",
        "vpminub ymm18, ymm17, ymm18",
        "vptestnmb k0, ymm18, ymm18",
        "kmovd eax, k0",
        "test eax, eax",
        "jne 26f",
        "add rcx, 32",
        "and rcx, -64",
        // Tier 2.5: align `rcx` up to 256B with at most 3x 64B checks (`cl` is in {0, 64, 128, 192})
        // using fixed displacements `[rcx + 0/64/128]` (no serial `add rcx` dependency).
        "test cl, cl",
        "je 20f",
        "vmovdqa64 zmm17, zmmword ptr [rcx]",
        "vpxorq zmm18, zmm16, zmm17",
        "vpminub zmm18, zmm17, zmm18",
        "vptestnmb k0, zmm18, zmm18",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 26f",
        "cmp cl, 192",
        "je 18f",
        "vmovdqa64 zmm17, zmmword ptr [rcx + 64]",
        "vpxorq zmm18, zmm16, zmm17",
        "vpminub zmm18, zmm17, zmm18",
        "vptestnmb k0, zmm18, zmm18",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 27f",
        "cmp cl, 128",
        "je 19f",
        "vmovdqa64 zmm17, zmmword ptr [rcx + 128]",
        "vpxorq zmm18, zmm16, zmm17",
        "vpminub zmm18, zmm17, zmm18",
        "vptestnmb k0, zmm18, zmm18",
        "kmovq rax, k0",
        "test rax, rax",
        "jne 28f",
        "add rcx, 192",
        "jmp 20f",
        "18:",
        "add rcx, 64",
        "jmp 20f",
        "19:",
        "add rcx, 128",
        // Tier 3: 256B-aligned 256B/iter P0/P5-balanced loop (`256 | 4096`, zero `korq`!).
        ".p2align 5",
        "20:",
        "vmovdqa64 zmm17, zmmword ptr [rcx]",
        "vmovdqa64 zmm18, zmmword ptr [rcx + 64]",
        "vmovdqa64 zmm19, zmmword ptr [rcx + 128]",
        "vmovdqa64 zmm20, zmmword ptr [rcx + 192]",
        "vpcmpneqb k1, zmm17, zmm16",
        "vpxorq zmm22, zmm16, zmm18",
        "vpxorq zmm23, zmm16, zmm19",
        "vpcmpneqb k4{{k1}}, zmm20, zmm16",
        "vpminub zmm18, zmm18, zmm17",
        "vpminub zmm19, zmm23, zmm19",
        "vpminub zmm18, zmm22, zmm18",
        "vpminub zmm20, zmm20, zmm19",
        "vpminub zmm20, zmm20, zmm18",
        "vptestmb k0{{k4}}, zmm20, zmm20",
        "kortestq k0, k0",
        "jnc 21f",
        "add rcx, 256",
        "jmp 20b",
        // Resolve hit/NUL in 256B block at `rcx` in strict left-to-right order (zero re-loads).
        ".p2align 4",
        "21:",
        "vptestmb k2{{k1}}, zmm17, zmm17",
        "kmovq rax, k2",
        "inc rax",
        "jne 26f",
        "vptestmb k2, zmm18, zmm18",
        "kmovq rax, k2",
        "inc rax",
        "jne 27f",
        "vptestmb k2, zmm19, zmm19",
        "kmovq rax, k2",
        "inc rax",
        "jne 28f",
        "kmovq rax, k0",
        "inc rax",
        "add rcx, 192",
        "jmp 26f",
        "27:",
        "add rcx, 64",
        "jmp 26f",
        "28:",
        "add rcx, 128",
        "26:",
        "tzcnt rax, rax",
        "add rax, rcx",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfe0`.
        ".p2align 4",
        "80:",
        "mov r8, rdi",
        "and r8, -32",
        "mov ecx, edi",
        "and ecx, 31",
        "vmovdqa64 ymm17, ymmword ptr [r8]",
        "vpxorq ymm18, ymm16, ymm17",
        "vpminub ymm18, ymm17, ymm18",
        "vptestnmb k0, ymm18, ymm18",
        "kmovd eax, k0",
        "shrx eax, eax, ecx",
        "test eax, eax",
        "jne 17b",
        // Since `(s & 0xfff) > 0xfe0`, `r8 & 0xfff == 0xfe0` so `r8 + 32` is 4 KiB-aligned (`256 | 4096`).
        "lea rcx, [r8 + 32]",
        "jmp 20b",
        kernel_section_align!(),
    )
}
