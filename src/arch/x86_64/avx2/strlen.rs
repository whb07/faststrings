//! `x86_64` AVX2 `strlen` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]`:
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Tier 1 (`0..63B`, ~79% of fleet): two 32B compares behind one branch. A 32B window is ~0.4 ns
//!   faster on repeated short lengths but mispredicts more on mixed ones (Zen 3 fleet: 8.5 vs
//!   8.3 ns).
//! - Tier 2 (`64..191B`): one fused unaligned check resolved without branches (a branch per 32B
//!   chunk mispredicts on mixed lengths).
//! - Tier 3 (`>= 192B`): 128B-aligned 128B/iter `vpminub` loop (`128 | 4096`, strictly page-safe)
//!   with a branchless resolver.

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strlen(_s: *const u8) -> usize {
    naked_asm!(
        "endbr64",
        "vpxor xmm0, xmm0, xmm0",
        "mov edx, edi",
        "and edx, 0xfff",
        "cmp edx, 0xfc0",
        "ja 80f",
        // Tier 1: bytes 0..63.
        "vpcmpeqb ymm1, ymm0, ymmword ptr [rdi]",
        "vpcmpeqb ymm2, ymm0, ymmword ptr [rdi + 32]",
        "vpmovmskb eax, ymm1",
        "vpmovmskb ecx, ymm2",
        "shl rcx, 32",
        "or rax, rcx",
        "je 10f",
        "17:",
        "tzcnt rax, rax",
        "vzeroupper",
        "ret",
        // Tier 2: bytes 64..191 in one check (page-safe up to page offset `0xf40`).
        ".p2align 4",
        "10:",
        "cmp edx, 0xf40",
        "ja 80f",
        "vpcmpeqb ymm1, ymm0, ymmword ptr [rdi + 64]",
        "vpcmpeqb ymm2, ymm0, ymmword ptr [rdi + 96]",
        "vpcmpeqb ymm3, ymm0, ymmword ptr [rdi + 128]",
        "vpcmpeqb ymm4, ymm0, ymmword ptr [rdi + 160]",
        "vpmovmskb eax, ymm1",
        "vpmovmskb ecx, ymm2",
        "vpmovmskb edx, ymm3",
        "vpmovmskb r8d, ymm4",
        "shl rcx, 32",
        "or rax, rcx",
        "shl r8, 32",
        "or rdx, r8",
        "mov rcx, rax",
        "or rcx, rdx",
        "je 40f",
        "tzcnt rdx, rdx",
        "add edx, 128",
        "tzcnt rax, rax",
        "lea eax, [rax + 64]",
        "cmovc eax, edx",
        "vzeroupper",
        "ret",
        // Tier 3: everything before the aligned `rcx` is proven clear.
        ".p2align 4",
        "40:",
        "lea rcx, [rdi + 192]",
        "and rcx, -128",
        ".p2align 5",
        "41:",
        "vmovdqa ymm1, ymmword ptr [rcx]",
        "vpminub ymm2, ymm1, ymmword ptr [rcx + 32]",
        "vmovdqa ymm3, ymmword ptr [rcx + 64]",
        "vpminub ymm4, ymm3, ymmword ptr [rcx + 96]",
        "vpminub ymm5, ymm2, ymm4",
        "vpcmpeqb ymm5, ymm5, ymm0",
        "vpmovmskb edx, ymm5",
        "sub rcx, -128",
        "test edx, edx",
        "je 41b",
        // First hit in the 128B block at `rcx`. `edx` has the hits of all four vectors, so it is
        // exact for the last one when the first three are clear.
        "add rcx, -128",
        "vpcmpeqb ymm1, ymm1, ymm0",
        "vpcmpeqb ymm2, ymm2, ymm0",
        "vpcmpeqb ymm3, ymm3, ymm0",
        "vpmovmskb eax, ymm1",
        "vpmovmskb r8d, ymm2",
        "vpmovmskb r10d, ymm3",
        "shl r8, 32",
        "or rax, r8",
        "shl rdx, 32",
        "or rdx, r10",
        "tzcnt r9, rdx",
        "add r9d, 64",
        "tzcnt rax, rax",
        "cmovc eax, r9d",
        "sub rcx, rdi",
        "add rax, rcx",
        "vzeroupper",
        "ret",
        // Cold: a window would cross a 4 KiB page. 32B-aligned steps until 128B-aligned.
        ".p2align 4",
        "80:",
        "mov r8, rdi",
        "and r8, -32",
        "mov ecx, edi",
        "and ecx, 31",
        "vpcmpeqb ymm2, ymm0, ymmword ptr [r8]",
        "vpmovmskb eax, ymm2",
        "shr eax, cl",
        "test eax, eax",
        "jne 17b",
        "mov rcx, r8",
        "81:",
        "add rcx, 32",
        "test cl, 127",
        "je 41b",
        "vpcmpeqb ymm2, ymm0, ymmword ptr [rcx]",
        "vpmovmskb eax, ymm2",
        "test eax, eax",
        "je 81b",
        "tzcnt eax, eax",
        "sub rcx, rdi",
        "add rax, rcx",
        "vzeroupper",
        "ret",
        kernel_section_align!(),
    )
}
