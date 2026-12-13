//! `x86_64` AVX2 `strlen` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]`:
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Tier 1 (`0..31B`, ~75-80% of fleet): one-shot unaligned 32B `vpcmpeqb` + `vpmovmskb`
//!   + `tzcnt` (no redundant pointer copy on the fast path).
//! - Tier 2 (`32..63B`): unaligned 32B `vpcmpeqb`.
//! - Tier 2.5 (`64..191B` P85): 64B-aligned 4x 32B direct checks (zero `vpminub` latency,
//!   zero 50/50 alignment branch), then branchless `and rcx, -128` into the 128B loop.
//! - Tier 3 (`>= 192B`): 128B-aligned 128B/iter `vpminub` loop (zero page-crossing risk).

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strlen(_s: *const u8) -> usize {
    naked_asm!(
        "endbr64",
        "vpxor xmm0, xmm0, xmm0",
        "mov eax, edi",
        "and eax, 0xfff",
        "cmp eax, 0xfc0",
        "ja 80f",
        // Tier 1: bytes 0..31 (~75-80% of fleet calls).
        "vpcmpeqb ymm1, ymm0, ymmword ptr [rdi]",
        "vpmovmskb eax, ymm1",
        "test eax, eax",
        "je 10f",
        "tzcnt eax, eax",
        "vzeroupper",
        "ret",
        // Tier 2: bytes 32..63 (falls straight through to Tier 2.5!).
        ".p2align 4",
        "10:",
        "vpcmpeqb ymm1, ymm0, ymmword ptr [rdi + 32]",
        "vpmovmskb eax, ymm1",
        "test eax, eax",
        "jne 11f",
        // Tier 2.5: 4x sequential 32B-aligned checks (covers 64..191B with zero `vpminub`
        // latency, zero 50/50 branch, and zero overlap when `rcx0` is 128B-aligned!).
        "lea rcx, [rdi + 64]",
        "and rcx, -64",
        "vpcmpeqb ymm1, ymm0, ymmword ptr [rcx]",
        "vpmovmskb eax, ymm1",
        "test eax, eax",
        "jne 26f",
        "vpcmpeqb ymm2, ymm0, ymmword ptr [rcx + 32]",
        "vpmovmskb eax, ymm2",
        "test eax, eax",
        "jne 27f",
        "vpcmpeqb ymm3, ymm0, ymmword ptr [rcx + 64]",
        "vpmovmskb eax, ymm3",
        "test eax, eax",
        "jne 28f",
        "vpcmpeqb ymm4, ymm0, ymmword ptr [rcx + 96]",
        "vpmovmskb eax, ymm4",
        "test eax, eax",
        "jne 29f",
        // Branchless 128B alignment (safe: `[rcx..rcx+128)` is already proven NUL-free).
        "sub rcx, -128",
        "and rcx, -128",
        // Tier 3: 128B-aligned 128B/iter `vpminub` loop.
        ".p2align 5",
        "20:",
        "vmovdqa ymm1, ymmword ptr [rcx]",
        "vmovdqa ymm2, ymmword ptr [rcx + 32]",
        "vmovdqa ymm3, ymmword ptr [rcx + 64]",
        "vmovdqa ymm4, ymmword ptr [rcx + 96]",
        "vpminub ymm5, ymm1, ymm2",
        "vpminub ymm6, ymm3, ymm4",
        "vpminub ymm5, ymm5, ymm6",
        "vpcmpeqb ymm5, ymm5, ymm0",
        "vpmovmskb eax, ymm5",
        "test eax, eax",
        "jne 21f",
        "add rcx, 128",
        "jmp 20b",
        // Resolve NUL in 128B block at `rcx`.
        ".p2align 4",
        "21:",
        "vpcmpeqb ymm1, ymm1, ymm0",
        "vpmovmskb eax, ymm1",
        "test eax, eax",
        "jne 26f",
        "vpcmpeqb ymm2, ymm2, ymm0",
        "vpmovmskb eax, ymm2",
        "test eax, eax",
        "jne 27f",
        "vpcmpeqb ymm3, ymm3, ymm0",
        "vpmovmskb eax, ymm3",
        "test eax, eax",
        "jne 28f",
        "vpcmpeqb ymm4, ymm4, ymm0",
        "vpmovmskb eax, ymm4",
        "29:",
        "add rcx, 96",
        "jmp 26f",
        "27:",
        "add rcx, 32",
        "jmp 26f",
        "28:",
        "add rcx, 64",
        "26:",
        "tzcnt eax, eax",
        "sub rcx, rdi",
        "add rax, rcx",
        "vzeroupper",
        "ret",
        // Tier 2 hit (`32..63B`).
        ".p2align 4",
        "11:",
        "tzcnt eax, eax",
        "add eax, 32",
        "vzeroupper",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfc0`.
        ".p2align 4",
        "80:",
        "mov r8, rdi",
        "and r8, -32",
        "mov ecx, edi",
        "and ecx, 31",
        "vpcmpeqb ymm1, ymm0, ymmword ptr [r8]",
        "vpmovmskb eax, ymm1",
        "shr eax, cl",
        "test eax, eax",
        "jne 82f",
        "mov rcx, r8",
        "81:",
        "add rcx, 32",
        "test cl, 127",
        "je 20b",
        "vpcmpeqb ymm1, ymm0, ymmword ptr [rcx]",
        "vpmovmskb eax, ymm1",
        "test eax, eax",
        "je 81b",
        "jmp 26b",
        "82:",
        "tzcnt eax, eax",
        "vzeroupper",
        "ret",
    )
}
