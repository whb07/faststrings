//! `x86_64` AVX-512 `memset` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `zmm16` only (zero `vzeroupper` needed, never `rep stosb`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Direct GPR `vpbroadcastb zmm16, esi`.
//! - `0..=64B` (~82% of fleet): branchless `bzhi` + masked `vmovdqu8 [rdi]{k1}, zmm16`.
//! - `65..=128B` (P85): 2x `vmovdqu64 zmm16`.
//! - `129..=256B` (P90): 4x `vmovdqu64 zmm16`.
//! - `257..=512B`: 8x `vmovdqu64 zmm16` (zero loop).
//! - `> 512B`: 64B-aligned 256B/iter `vmovdqa64 zmm16` loop with zero-overlap exact 128B+64B
//!   remainder for 1024B/4096B.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    naked_asm!(
        "endbr64",
        "mov rax, rdi",
        "vpbroadcastb zmm16, esi",
        "cmp rdx, 64",
        "ja 30f",
        // 0..=64 bytes (~82% of fleet): 100% branchless masked ZMM store, zero `vzeroupper`.
        "mov rcx, -1",
        "bzhi rcx, rcx, rdx",
        "kmovq k1, rcx",
        "vmovdqu8 zmmword ptr [rdi]{{k1}}, zmm16",
        "ret",
        // 65..=128 bytes (P85): 2x `vmovdqu64 zmm16`.
        ".p2align 4",
        "30:",
        "cmp rdx, 128",
        "ja 40f",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm16",
        "ret",
        // 129..=256 bytes (P90): 4x `vmovdqu64 zmm16`.
        ".p2align 4",
        "40:",
        "cmp rdx, 256",
        "ja 45f",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 128], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm16",
        "ret",
        // 257..=512 bytes: 8x `vmovdqu64 zmm16` (zero loop, 2-component store AGUs).
        ".p2align 4",
        "45:",
        "cmp rdx, 512",
        "ja 50f",
        "lea r8, [rdi + rdx]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 128], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 192], zmm16",
        "vmovdqu64 zmmword ptr [r8 - 256], zmm16",
        "vmovdqu64 zmmword ptr [r8 - 192], zmm16",
        "vmovdqu64 zmmword ptr [r8 - 128], zmm16",
        "vmovdqu64 zmmword ptr [r8 - 64], zmm16",
        "ret",
        // > 512 bytes: 64B-aligned 256B/iter `vmovdqa64` loop.
        ".p2align 4",
        "50:",
        "lea r8, [rdi + rdx]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "add rdi, 64",
        "and rdi, -64",
        "mov rcx, r8",
        "sub rcx, rdi",
        "sub rcx, 256",
        ".p2align 5",
        "51:",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 128], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 192], zmm16",
        "add rdi, 256",
        "sub rcx, 256",
        "ja 51b",
        // Remaining `rem = rcx + 256` in `1..=256` (`192` for aligned 1024/4096B -> zero overlap!).
        "add rcx, 128",
        "jle 53f",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm16",
        "sub rcx, 64",
        "jle 54f",
        "53:",
        "vmovdqu64 zmmword ptr [r8 - 128], zmm16",
        "54:",
        "vmovdqu64 zmmword ptr [r8 - 64], zmm16",
        "ret",
    )
}
