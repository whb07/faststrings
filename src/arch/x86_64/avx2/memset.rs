//! `x86_64` AVX2 `memset` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with pure GPR small fills and explicit AVX2 loops
//! (never `rep stosb`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `<= 32B` (~75% of fleet calls): 100% GPR (`imul` splat), branchless 4x 8-byte stores
//!   for `8..=32B`, zero SIMD / zero `vzeroupper`.
//! - `33..=64B`: 2x `vmovdqu ymm`.
//! - `65..=128B` (P85): 4x `vmovdqu ymm`.
//! - `129..=192B`: 6x `vmovdqu ymm`.
//! - `193..=256B` (P90): 8x `vmovdqu ymm`.
//! - `> 256B`: 64B-aligned 128B/iter `vmovdqa ymm` loop with a branchless 128B tail; for
//!   `n >= NT_MEMSET_THRESHOLD` (derived once from CPUID LLC size), switches to a 64B-aligned
//!   128B/iter `vmovntdq` + `sfence` streaming loop.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    naked_asm!(
        "endbr64",
        "mov rax, rdi",
        "cmp rdx, 32",
        "ja 20f",
        // <= 32 bytes (~75% of fleet calls): 100% GPR, zero YMM, zero `vzeroupper`.
        "movzx ecx, sil",
        "movabs r8, 0x0101010101010101",
        "imul rcx, r8",
        "cmp rdx, 8",
        "jb 10f",
        // Branchless 8..=32 bytes (zero internal branches across P50 & P80).
        "lea r8, [rdx - 1]",
        "shr r8, 1",
        "and r8, 8",
        "lea r9, [rdx - 8]",
        "sub r9, r8",
        "mov qword ptr [rdi], rcx",
        "mov qword ptr [rdi + r8], rcx",
        "mov qword ptr [rdi + r9], rcx",
        "mov qword ptr [rdi + rdx - 8], rcx",
        "ret",
        ".p2align 4",
        "10:",
        "cmp rdx, 4",
        "jb 11f",
        "mov dword ptr [rdi], ecx",
        "mov dword ptr [rdi + rdx - 4], ecx",
        "ret",
        "11:",
        "test rdx, rdx",
        "je 12f",
        "mov r8, rdx",
        "shr r8, 1",
        "mov byte ptr [rdi], cl",
        "mov byte ptr [rdi + r8], cl",
        "mov byte ptr [rdi + rdx - 1], cl",
        "12:",
        "ret",
        // > 32 bytes: AVX2 256-bit broadcast.
        ".p2align 4",
        "20:",
        "vmovd xmm0, esi",
        "vpbroadcastb ymm0, xmm0",
        "cmp rdx, 64",
        "ja 30f",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 32], ymm0",
        "vzeroupper",
        "ret",
        // 65..=128 bytes (P85).
        ".p2align 6", // keeps the whole P85 block (incl. `vzeroupper; ret`) in one 64B line
        "30:",
        "cmp rdx, 128",
        "ja 40f",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + 32], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 64], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 32], ymm0",
        "vzeroupper",
        "ret",
        // 129..=192 bytes: 6x `vmovdqu ymm`.
        ".p2align 4",
        "40:",
        "cmp rdx, 192",
        "ja 45f",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + 32], ymm0",
        "vmovdqu ymmword ptr [rdi + 64], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 96], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 64], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 32], ymm0",
        "vzeroupper",
        "ret",
        // 193..=256 bytes (P90): 8x `vmovdqu ymm`.
        ".p2align 4",
        "45:",
        "cmp rdx, 256",
        "ja 50f",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + 32], ymm0",
        "vmovdqu ymmword ptr [rdi + 64], ymm0",
        "vmovdqu ymmword ptr [rdi + 96], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 128], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 96], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 64], ymm0",
        "vmovdqu ymmword ptr [rdi + rdx - 32], ymm0",
        "vzeroupper",
        "ret",
        // > 256 bytes: check non-temporal threshold first (0 traps into lazy init at 70:).
        ".p2align 4",
        "50:",
        "mov rcx, qword ptr [rip + {nt_thresh}]",
        "cmp rdx, rcx",
        "jae 70f",
        "55:",
        "lea r8, [rdi + rdx]",
        "vmovdqu ymmword ptr [rdi], ymm0",
        "vmovdqu ymmword ptr [rdi + 32], ymm0",
        "add rdi, 64",
        "and rdi, -64",
        "mov rcx, r8",
        "sub rcx, rdi",
        "sub rcx, 128",
        ".p2align 5",
        "51:",
        "vmovdqa ymmword ptr [rdi], ymm0",
        "vmovdqa ymmword ptr [rdi + 32], ymm0",
        "vmovdqa ymmword ptr [rdi + 64], ymm0",
        "vmovdqa ymmword ptr [rdi + 96], ymm0",
        "add rdi, 128",
        "sub rcx, 128",
        "ja 51b",
        // 1..=128 bytes left: always store the last 128 bytes (in bounds, `n > 256`). Skipping
        // half of them when `<= 64` bytes are left is a 50/50 branch on mixed sizes.
        "vmovdqu ymmword ptr [r8 - 128], ymm0",
        "vmovdqu ymmword ptr [r8 - 96], ymm0",
        "vmovdqu ymmword ptr [r8 - 64], ymm0",
        "vmovdqu ymmword ptr [r8 - 32], ymm0",
        "vzeroupper",
        "ret",
        // Non-temporal path (`rdx >= NT_MEMSET_THRESHOLD`, or `rcx == 0` cold init).
        ".p2align 4",
        "70:",
        "test rcx, rcx",
        "je 79f",
        nt_fill_ymm!(),
        // Cold one-time NT threshold init (`nt_cold_init!`), then retry the threshold check.
        ".p2align 4",
        "79:",
        "vzeroupper",
        nt_cold_init!(
            save = ["rdi", "rsi", "rdx"],
            reload = concat!("mov rax, rdi\n", "vmovd xmm0, esi\n", "vpbroadcastb ymm0, xmm0\n"),
            retry = "50b",
        ),
        kernel_section_align!(),
        nt_thresh = sym super::super::cache::NT_MEMSET_THRESHOLD,
        init_nt = sym super::super::cache::init_nt_thresholds,
    )
}
