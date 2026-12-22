//! `x86_64` AVX-512 `memcpy`.
//!
//! Uses `#[unsafe(naked)]` with GPRs and `ymm16..zmm23` only (zero `vzeroupper` needed, never `rep movsb`):
//! - `n == 0` returns immediately without touching either pointer.
//! - `1..=32B` (~75% of fleet): branchless 4x 8-byte GPR copy for `8..=32B` (plus `1..=7B`
//!   size classes), stored tail-first / head-last.
//! - `33..=512B` (shared with `memmove` via `copy_33_512!`): 2x `ymm` for `33..=64B`, then 2x /
//!   4x / 8x `zmm` for `65..=128B` (P85) / `129..=256B` (P90) / `257..=512B`, with no loop.
//! - Plain stores only, short ones tail-first / head-last (see the module docs).
//! - `> 512B`: 64B-aligned-destination 256B/iter `vmovdqu64`/`vmovdqa64` loop with a branchless
//!   256B tail; for `n >= NT_MEMCPY_THRESHOLD` (derived once from CPUID LLC size), switches to a
//!   64B-aligned 256B/iter `vmovntdq` + `sfence` streaming loop.
//!
//! The bulk tail used to branch twice on how much was left, which mispredicts on mixed sizes.
//! `vs_glibc` "MIXED 257..=1024B", ns per call:
//!
//! | CPU            | Old   | New   | glibc 2.39 |
//! | -------------- | ----- | ----- | ---------- |
//! | Zen 5          | 12.95 | 10.54 | 10.53      |
//! | Emerald Rapids | 11.72 | 9.64  | 9.91       |
//! | Zen 4          | 16.34 | 14.94 | 15.20      |
//!
//! - Cost: when the branches are predictable, always storing four vectors is slower. Repeated fixed
//!   sizes above 512B lose 1-9% at most sizes. The worst is unaligned 576B: 4.85 -> 5.49 on Zen 5,
//!   4.88 -> 5.59 on Emerald Rapids and 8.10 -> 10.04 on Zen 4.
//! - Rejected: loading the last 256B after the loop. On the same trace it takes 10.69 on Zen 5, 9.61
//!   on Emerald Rapids and 15.47 on Zen 4.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memcpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
    naked_asm!(
        "endbr64",
        "mov rax, rdi",
        // `n == 0` returns before any other branch (one not-taken branch for every other size).
        "test rdx, rdx",
        "je 12f",
        "cmp rdx, 32",
        "ja 20f",
        "cmp rdx, 8",
        "jb 10f",
        // Branchless 8..=32 bytes (P50 & P80): 4 overlapping qwords. Stores run tail-first and
        // head-last so a caller's load at `dst` forwards from a single, fully covering store.
        "lea r8, [rdx - 1]",
        "shr r8, 1",
        "and r8, 8",
        "lea r9, [rdx - 8]",
        "sub r9, r8",
        "mov rcx, qword ptr [rsi]",
        "mov r10, qword ptr [rsi + r8]",
        "mov r11, qword ptr [rsi + r9]",
        "mov rsi, qword ptr [rsi + rdx - 8]",
        "mov qword ptr [rdi + rdx - 8], rsi",
        "mov qword ptr [rdi + r9], r11",
        "mov qword ptr [rdi + r8], r10",
        "mov qword ptr [rdi], rcx",
        "ret",
        ".p2align 4",
        "10:",
        "cmp rdx, 4",
        "jb 11f",
        "mov ecx, dword ptr [rsi]",
        "mov r8d, dword ptr [rsi + rdx - 4]",
        "mov dword ptr [rdi + rdx - 4], r8d",
        "mov dword ptr [rdi], ecx",
        "ret",
        "11:",
        // 1..=3 bytes.
        "mov r8, rdx",
        "shr r8, 1",
        "movzx ecx, byte ptr [rsi]",
        "movzx r9d, byte ptr [rsi + r8]",
        "movzx r10d, byte ptr [rsi + rdx - 1]",
        "mov byte ptr [rdi + rdx - 1], r10b",
        "mov byte ptr [rdi + r8], r9b",
        "mov byte ptr [rdi], cl",
        "12:",
        "ret",
        copy_33_512!(head_last),
        // > 512 bytes: check non-temporal threshold first (0 traps into lazy init at 70:).
        ".p2align 4",
        "50:",
        "mov rcx, qword ptr [rip + {nt_thresh}]",
        "cmp rdx, rcx",
        "jae 70f",
        "55:",
        "lea r8, [rdi + rdx]",
        "lea r9, [rsi + rdx]",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        // Load the last 256 bytes up front (in bounds, `n > 512`), as `memmove` does, so the tail
        // stores do not wait for loads issued only after the loop exit resolves.
        "vmovdqu64 zmm20, zmmword ptr [r9 - 256]",
        "vmovdqu64 zmm21, zmmword ptr [r9 - 192]",
        "vmovdqu64 zmm22, zmmword ptr [r9 - 128]",
        "vmovdqu64 zmm23, zmmword ptr [r9 - 64]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "sub rsi, rdi",
        "add rdi, 64",
        "and rdi, -64",
        "add rsi, rdi",
        "lea rcx, [r8 - 256]",
        "sub rcx, rdi",
        ".p2align 5",
        "51:",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm18, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmm19, zmmword ptr [rsi + 192]",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm17",
        "vmovdqa64 zmmword ptr [rdi + 128], zmm18",
        "vmovdqa64 zmmword ptr [rdi + 192], zmm19",
        "add rsi, 256",
        "add rdi, 256",
        "sub rcx, 256",
        "ja 51b",
        // 1..=256 bytes left: always store the last 256 bytes. Branching on how many of the four
        // vectors are needed mispredicts on mixed sizes.
        "vmovdqu64 zmmword ptr [r8 - 256], zmm20",
        "vmovdqu64 zmmword ptr [r8 - 192], zmm21",
        "vmovdqu64 zmmword ptr [r8 - 128], zmm22",
        "vmovdqu64 zmmword ptr [r8 - 64], zmm23",
        "ret",
        // Non-temporal path (`rdx >= NT_MEMCPY_THRESHOLD`, or `rcx == 0` cold init).
        ".p2align 4",
        "70:",
        "test rcx, rcx",
        "je 79f",
        "lea r8, [rdi + rdx]",
        "lea r9, [rsi + rdx]",
        nt_copy_zmm!(),
        // Cold one-time NT threshold init (`nt_cold_init!`), then retry the threshold check.
        ".p2align 4",
        "79:",
        nt_cold_init!(
            save = ["rdi", "rsi", "rdx"],
            reload = "mov rax, rdi\n",
            retry = "50b",
        ),
        kernel_section_align!(),
        nt_thresh = sym super::super::cache::NT_MEMCPY_THRESHOLD,
        init_nt = sym super::super::cache::init_nt_thresholds,
    )
}
