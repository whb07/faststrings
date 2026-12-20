//! `x86_64` AVX-512 `memset` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with GPRs and `zmm16` only (zero `vzeroupper` needed, never `rep stosb`):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `n == 0` returns immediately without touching `dst`.
//! - `1..=32B` (~75% of fleet): `imul` byte splat + branchless 4x 8-byte GPR stores for
//!   `8..=32B` (plus `1..=7B` size classes), stored tail-first / head-last.
//! - `33..=64B`: direct GPR `vpbroadcastb zmm16, esi` + 2x overlapping EVEX `ymm16` stores.
//! - Plain stores only (see the module docs); short ones tail-first / head-last.
//! - `65..=128B` (P85): 2x `vmovdqu64 zmm16`.
//! - `129..=256B` (P90): 4x `vmovdqu64 zmm16`.
//! - `257..=512B`: 8x `vmovdqu64 zmm16` (zero loop).
//! - `> 512B`: 64B-aligned 256B/iter `vmovdqa64 zmm16` loop with zero-overlap exact 128B+64B
//!   remainder for 1024B/4096B; for `n >= NT_MEMSET_THRESHOLD` (derived once from CPUID LLC size),
//!   switches to a 64B-aligned 256B/iter `vmovntdq` + `sfence` streaming loop.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    naked_asm!(
        "endbr64",
        "mov rax, rdi",
        // `n == 0` returns before any other branch (one not-taken branch for every other size).
        "test rdx, rdx",
        "je 12f",
        "cmp rdx, 32",
        "ja 20f",
        "movzx ecx, sil",
        "movabs r8, 0x0101010101010101",
        "imul rcx, r8",
        "cmp rdx, 8",
        "jb 10f",
        // Branchless 8..=32 bytes (P50 & P80): 4 overlapping qwords, tail-first / head-last.
        "lea r8, [rdx - 1]",
        "shr r8, 1",
        "and r8, 8",
        "lea r9, [rdx - 8]",
        "sub r9, r8",
        "mov qword ptr [rdi + rdx - 8], rcx",
        "mov qword ptr [rdi + r9], rcx",
        "mov qword ptr [rdi + r8], rcx",
        "mov qword ptr [rdi], rcx",
        "ret",
        ".p2align 4",
        "10:",
        "cmp rdx, 4",
        "jb 11f",
        "mov dword ptr [rdi + rdx - 4], ecx",
        "mov dword ptr [rdi], ecx",
        "ret",
        "11:",
        // 1..=3 bytes.
        "mov r8, rdx",
        "shr r8, 1",
        "mov byte ptr [rdi + rdx - 1], cl",
        "mov byte ptr [rdi + r8], cl",
        "mov byte ptr [rdi], cl",
        "12:",
        "ret",
        // > 32 bytes: 64B-align `20:` after `12: ret` so `33..=64B` (`20:`) and `65..=128B` (`30:`)
        // share one 64B cache line (`0x80..0xbf`) and never straddle a 64B fetch boundary.
        ".p2align 6",
        "20:",
        "vpbroadcastb zmm16, esi",
        "cmp rdx, 64",
        "ja 30f",
        "vmovdqu64 ymmword ptr [rdi + rdx - 32], ymm16",
        "vmovdqu64 ymmword ptr [rdi], ymm16",
        "ret",
        // 65..=128 bytes (P85): 2x `vmovdqu64 zmm16`.
        ".p2align 4",
        "30:",
        "cmp rdx, 128",
        "ja 40f",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm16",
        "ret",
        // 129..=256 bytes (P90): 64B-align after `30:`'s `ret` so it stays inside one 64B line.
        ".p2align 6",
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
        // > 512 bytes: check non-temporal threshold first (0 traps into lazy init at 70:).
        ".p2align 4",
        "50:",
        "mov rcx, qword ptr [rip + {nt_thresh}]",
        "cmp rdx, rcx",
        "jae 70f",
        "55:",
        "lea r8, [rdi + rdx]",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "add rdi, 64",
        "and rdi, -64",
        "lea rcx, [r8 - 256]",
        "sub rcx, rdi",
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
        // Non-temporal path (`rdx >= NT_MEMSET_THRESHOLD`, or `rcx == 0` cold init).
        ".p2align 4",
        "70:",
        "test rcx, rcx",
        "je 79f",
        nt_fill_zmm!(),
        // Cold one-time NT threshold init (`nt_cold_init!`), then retry the threshold check.
        ".p2align 4",
        "79:",
        nt_cold_init!(
            save = ["rdi", "rsi", "rdx"],
            reload = concat!("mov rax, rdi\n", "vpbroadcastb zmm16, esi\n"),
            retry = "50b",
        ),
        kernel_section_align!(),
        nt_thresh = sym super::super::cache::NT_MEMSET_THRESHOLD,
        init_nt = sym super::super::cache::init_nt_thresholds,
    )
}
