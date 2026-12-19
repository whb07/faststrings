//! `x86_64` AVX-512 `memcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with GPRs and `ymm16..zmm23` only (zero `vzeroupper` needed, never `rep movsb`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `n == 0` returns immediately without touching either pointer.
//! - `1..=32B` (~75% of fleet): branchless 4x 8-byte GPR copy for `8..=32B` (plus `1..=7B`
//!   size classes), stored tail-first / head-last.
//! - `33..=512B` (shared with `memmove` via `copy_33_512!`): 2x `ymm` for `33..=64B`, then 2x /
//!   4x / 8x `zmm` for `65..=128B` (P85) / `129..=256B` (P90) / `257..=512B`, with no loop.
//! - Plain stores only, short ones tail-first / head-last (see the module docs).
//! - `> 512B`: 64B-aligned-destination 256B/iter `vmovdqu64`/`vmovdqa64` loop with zero-overlap
//!   exact 128B+64B remainder for 1024B/4096B; for `n >= NT_MEMCPY_THRESHOLD` (derived once from
//!   CPUID LLC size), switches to a 64B-aligned 256B/iter `vmovntdq` + `sfence` streaming loop.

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
        // Remaining `rem = rcx + 256` in `1..=256` (`192` for aligned 1024/4096B -> zero overlap!).
        "add rcx, 128",
        "jle 53f",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rsi + 64]",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm17",
        "sub rcx, 64",
        "jle 54f",
        "53:",
        "vmovdqu64 zmm16, zmmword ptr [r9 - 128]",
        "vmovdqu64 zmmword ptr [r8 - 128], zmm16",
        "54:",
        "vmovdqu64 zmm17, zmmword ptr [r9 - 64]",
        "vmovdqu64 zmmword ptr [r8 - 64], zmm17",
        "ret",
        // Non-temporal path (`rdx >= NT_MEMCPY_THRESHOLD`, or `rcx == 0` cold init).
        ".p2align 4",
        "70:",
        "test rcx, rcx",
        "je 79f",
        "78:",
        "lea r8, [rdi + rdx]",
        "lea r9, [rsi + rdx]",
        nt_copy_zmm!(),
        // Cold one-time CPUID cache threshold probe (3 pushes -> 16B stack alignment).
        ".p2align 4",
        "79:",
        "push rdi",
        "push rsi",
        "push rdx",
        "call {init_nt}",
        "pop rdx",
        "pop rsi",
        "pop rdi",
        "mov rax, rdi",
        "cmp rdx, qword ptr [rip + {nt_thresh}]",
        "jb 55b",
        "jmp 78b",
        nt_thresh = sym super::super::cache::NT_MEMCPY_THRESHOLD,
        init_nt = sym super::super::cache::init_nt_thresholds,
    )
}
