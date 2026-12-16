//! `x86_64` AVX-512 `memcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with GPRs and `ymm16..zmm23` only (zero `vzeroupper` needed, never `rep movsb`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `n == 0` returns immediately without touching either pointer.
//! - `1..=32B` (~75% of fleet): branchless 4x 8-byte GPR copy for `8..=32B` (plus `1..=7B`
//!   size classes), stored tail-first / head-last.
//! - `33..=64B`: 2x overlapping EVEX `vmovdqu64 ymm16/ymm17`.
//! - No masked stores (`vmovdqu8 [mem]{k}`) on any path: a masked store cannot forward to a
//!   caller's later load of `dst` (~6 ns stall on Golden Cove), and masked-off lanes that touch
//!   an untouched, read-only, or unmapped page take a ~120 ns microcode assist.
//! - `65..=128B` (P85): 2x `vmovdqu64 zmm`.
//! - `129..=256B` (P90): 4x `vmovdqu64 zmm`.
//! - `257..=512B`: 8x `vmovdqu64 zmm` (zero loop).
//! - `> 512B`: 64B-aligned-destination 256B/iter `vmovdqu64`/`vmovdqa64` loop with zero-overlap
//!   exact 128B+64B remainder for 1024B/4096B.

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
        // 33..=64 bytes: 2x overlapping EVEX `ymm16/ymm17` (no `vzeroupper` needed).
        ".p2align 4",
        "20:",
        "cmp rdx, 64",
        "ja 30f",
        "vmovdqu64 ymm16, ymmword ptr [rsi]",
        "vmovdqu64 ymm17, ymmword ptr [rsi + rdx - 32]",
        "vmovdqu64 ymmword ptr [rdi + rdx - 32], ymm17",
        "vmovdqu64 ymmword ptr [rdi], ymm16",
        "ret",
        // 65..=128 bytes (P85): 2x `vmovdqu64 zmm`.
        ".p2align 4",
        "30:",
        "cmp rdx, 128",
        "ja 40f",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rsi + rdx - 64]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm17",
        "ret",
        // 129..=256 bytes (P90): 4x `vmovdqu64 zmm`.
        ".p2align 4",
        "40:",
        "cmp rdx, 256",
        "ja 45f",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm18, zmmword ptr [rsi + rdx - 128]",
        "vmovdqu64 zmm19, zmmword ptr [rsi + rdx - 64]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm17",
        "vmovdqu64 zmmword ptr [rdi + rdx - 128], zmm18",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm19",
        "ret",
        // 257..=512 bytes: 8x `vmovdqu64 zmm` (zero loop).
        ".p2align 4",
        "45:",
        "cmp rdx, 512",
        "ja 50f",
        "vmovdqu64 zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm18, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmm19, zmmword ptr [rsi + 192]",
        "vmovdqu64 zmm20, zmmword ptr [rsi + rdx - 256]",
        "vmovdqu64 zmm21, zmmword ptr [rsi + rdx - 192]",
        "vmovdqu64 zmm22, zmmword ptr [rsi + rdx - 128]",
        "vmovdqu64 zmm23, zmmword ptr [rsi + rdx - 64]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm17",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm18",
        "vmovdqu64 zmmword ptr [rdi + 192], zmm19",
        "vmovdqu64 zmmword ptr [rdi + rdx - 256], zmm20",
        "vmovdqu64 zmmword ptr [rdi + rdx - 192], zmm21",
        "vmovdqu64 zmmword ptr [rdi + rdx - 128], zmm22",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm23",
        "ret",
        // > 512 bytes: align destination to 64B and stream 256B/iter via ZMM.
        ".p2align 4",
        "50:",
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
    )
}
