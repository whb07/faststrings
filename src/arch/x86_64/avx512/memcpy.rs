//! `x86_64` AVX-512 `memcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `zmm16..zmm23` only (zero `vzeroupper` needed, never `rep movsb`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `0..=64B` (~82% of fleet): branchless `bzhi` + masked `vmovdqu8 zmm16{k1}{z}` (0 internal
//!   branches, fault-suppressed on masked-off bytes, C23 zero-length safe).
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
        "cmp rdx, 64",
        "ja 30f",
        // 0..=64 bytes (~82% of fleet): 100% branchless masked ZMM copy, zero `vzeroupper`.
        "mov rcx, -1",
        "bzhi rcx, rcx, rdx",
        "kmovq k1, rcx",
        "vmovdqu8 zmm16{{k1}}{{z}}, zmmword ptr [rsi]",
        "vmovdqu8 zmmword ptr [rdi]{{k1}}, zmm16",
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
        "mov rcx, r8",
        "sub rcx, rdi",
        "sub rcx, 256",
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
