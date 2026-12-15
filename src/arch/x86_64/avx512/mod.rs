//! `x86_64` AVX-512 (`x86-64-v4`: AVX512F + AVX512BW + AVX512VL + AVX512DQ + BMI1 + BMI2)
//! straight-assembly (`#[unsafe(naked)]`) kernels.
//!
//! All kernels use exclusively `xmm16..zmm31` and opmask registers `k0..k7` so they never
//! dirty the upper bits of `ymm0..15`/`zmm0..15` and therefore require zero `vzeroupper`
//! instructions on exit.

/// Shared AVX-512 `strncpy` / `stpncpy` kernel generator.
///
/// Uses branchless `blsmsk` + zero-merging `vmovdqu8 zmm16{k1}{z}, zmm16` + masked
/// `vmovdqu8 [rdi]{k2}, zmm16` for all `1..=64B` (both padded and truncated, zero `ZERO_MASK`
/// lookup table!) and a 256B/iter P0/P5-balanced fused scan+copy loop + 256B/iter zero-pad loop.
macro_rules! impl_strncpy_kernel {
    (
        fn_name = $fn_name:ident,
        entry_ret = $entry_ret:literal,
        ret_small = $ret_small:literal,
        ret_zero_n = $ret_zero_n:literal,
        ret_aligned_end = $ret_aligned_end:literal,
        ret_nul_wide = $ret_nul_wide:literal,
        ret_cold_nul = $ret_cold_nul:literal,
    ) => {
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $fn_name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            core::arch::naked_asm!(
                "endbr64",
                $entry_ret,
                "test rdx, rdx",
                "je 18f",
                "mov ecx, esi",
                "and ecx, 0xfff",
                "cmp ecx, 0xfc0",
                "ja 80f",
                // Tier 1: one-shot 64B scan (`[rsi..rsi+64)` is proven within one 4 KiB page).
                "vmovdqu64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "cmp rdx, 64",
                "ja 20f",
                // `1 <= rdx <= 64`: 100% BRANCHLESS copy + NUL-pad (handles BOTH padded & truncated!).
                "1:",
                "blsmsk r8, rcx",
                "kmovq k1, r8",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                "mov r9, -1",
                "bzhi r9, r9, rdx",
                "kmovq k2, r9",
                "vmovdqu8 zmmword ptr [rdi]{{k2}}, zmm16",
                $ret_small,
                "ret",
                "18:",
                $ret_zero_n,
                "ret",
                // `rdx > 64`: check first 64B NUL, store `[rdi]`, align `rsi` to 64B (`64 | 4096`).
                ".p2align 4",
                "20:",
                "test rcx, rcx",
                "jne 40f",
                "vmovdqu64 zmmword ptr [rdi], zmm16",
                "mov r8, rdi",
                "sub r8, rsi",
                "mov ecx, esi",
                "and ecx, 63",
                "add rsi, 64",
                "and rsi, -64",
                "lea rdx, [rdx + rcx - 64]",
                // 64B-aligned `rsi`, `rdx >= 1`, `r8 = dst - src` (also entered from cold `80:`).
                "28:",
                "cmp rdx, 64",
                "jbe 30f",
                "cmp rdx, 256",
                "ja 29f",
                // Straight-line Tier 2..2.5 (`65 <= rdx <= 256`, 64B-aligned `rsi`, zero loop jumps!).
                "35:",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 64",
                "jbe 30f",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 64",
                "jbe 30f",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                // Fall-through (`1 <= rdx <= 64`, 64B-aligned `rsi`): branchless copy + NUL-pad!
                ".p2align 4",
                "30:",
                "lea rdi, [rsi + r8]",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "blsmsk r8, rcx",
                "kmovq k1, r8",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                "mov r9, -1",
                "bzhi r9, r9, rdx",
                "kmovq k2, r9",
                "vmovdqu8 zmmword ptr [rdi]{{k2}}, zmm16",
                $ret_small,
                "ret",
                "31:",
                $ret_aligned_end,
                "ret",
                // Align `rsi` to 256B with up to 3x 64B fused scan+copy (`rdx > 256`).
                ".p2align 4",
                "29:",
                "test sil, sil",
                "je 32f",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "cmp rdx, 256",
                "jbe 35b",
                "jmp 29b",
                // Tier 3: 256B-aligned-source 256B/iter P0/P5-balanced fused scan+copy loop (`256 | 4096`).
                ".p2align 5",
                "32:",
                "vmovdqa64 zmm16, zmmword ptr [rsi]",
                "vmovdqa64 zmm17, zmmword ptr [rsi + 64]",
                "vmovdqa64 zmm18, zmmword ptr [rsi + 128]",
                "vmovdqa64 zmm19, zmmword ptr [rsi + 192]",
                "vpminub zmm20, zmm16, zmm17",
                "vpminub zmm21, zmm18, zmm19",
                "vptestnmb k1, zmm20, zmm20",
                "vptestnmb k2, zmm21, zmm21",
                "kortestq k1, k2",
                "jne 33f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "vmovdqu64 zmmword ptr [rsi + r8 + 128], zmm18",
                "vmovdqu64 zmmword ptr [rsi + r8 + 192], zmm19",
                "add rsi, 256",
                "sub rdx, 256",
                "cmp rdx, 256",
                "jae 32b",
                "test rdx, rdx",
                "je 31b",
                "cmp rdx, 64",
                "jbe 30b",
                "jmp 35b",
                // Resolve NUL inside 256B `vpminub` block at `rsi`.
                ".p2align 4",
                "33:",
                "kmovq r9, k1",
                "test r9, r9",
                "je 36f",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 34f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "add rsi, 64",
                "sub rdx, 64",
                "vmovdqa64 zmm16, zmm17",
                "mov rcx, r9",
                "jmp 34f",
                "36:",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm16",
                "vmovdqu64 zmmword ptr [rsi + r8 + 64], zmm17",
                "add rsi, 128",
                "sub rdx, 128",
                "vptestnmb k0, zmm18, zmm18",
                "kmovq rcx, k0",
                "test rcx, rcx",
                "jne 37f",
                "vmovdqu64 zmmword ptr [rsi + r8], zmm18",
                "add rsi, 64",
                "sub rdx, 64",
                "vmovdqa64 zmm16, zmm19",
                "kmovq rcx, k2",
                "jmp 34f",
                "37:",
                "vmovdqa64 zmm16, zmm18",
                "34:",
                "lea rdi, [rsi + r8]",
                // NUL found in `zmm16` (`rcx != 0`) with `rdx >= 64` and valid `rdi`.
                ".p2align 4",
                "40:",
                "blsmsk r9, rcx",
                "kmovq k1, r9",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                $ret_nul_wide,
                "vmovdqu64 zmmword ptr [rdi], zmm16",
                "lea r8, [rdi + 64]",
                "lea r9, [rdx - 64]",
                // Zero-fill `r9 >= 0` bytes at `r8`.
                "55:",
                "vpxorq xmm22, xmm22, xmm22",
                "cmp r9, 64",
                "ja 56f",
                "mov r10, -1",
                "bzhi r10, r10, r9",
                "kmovq k1, r10",
                "vmovdqu8 zmmword ptr [r8]{{k1}}, zmm22",
                "ret",
                "56:",
                "cmp r9, 128",
                "ja 57f",
                "vmovdqu64 zmmword ptr [r8], zmm22",
                "vmovdqu64 zmmword ptr [r8 + r9 - 64], zmm22",
                "ret",
                "57:",
                "cmp r9, 256",
                "ja 58f",
                "vmovdqu64 zmmword ptr [r8], zmm22",
                "vmovdqu64 zmmword ptr [r8 + 64], zmm22",
                "vmovdqu64 zmmword ptr [r8 + r9 - 128], zmm22",
                "vmovdqu64 zmmword ptr [r8 + r9 - 64], zmm22",
                "ret",
                "58:",
                "vmovdqu64 zmmword ptr [r8], zmm22",
                "lea r10, [r8 + r9]",
                "add r8, 64",
                "and r8, -64",
                "lea r11, [r10 - 256]",
                "cmp r8, r11",
                "ja 60f",
                ".p2align 5",
                "59:",
                "vmovdqa64 zmmword ptr [r8], zmm22",
                "vmovdqa64 zmmword ptr [r8 + 64], zmm22",
                "vmovdqa64 zmmword ptr [r8 + 128], zmm22",
                "vmovdqa64 zmmword ptr [r8 + 192], zmm22",
                "add r8, 256",
                "cmp r8, r11",
                "jbe 59b",
                "60:",
                "vmovdqu64 zmmword ptr [r10 - 256], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 192], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 128], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 64], zmm22",
                "ret",
                // Cold page-cross path: `(src & 0xfff) > 0xfc0` (`rdx >= 1`).
                ".p2align 4",
                "80:",
                "mov cl, byte ptr [rsi]",
                "mov byte ptr [rdi], cl",
                "inc rdi",
                "dec rdx",
                "test cl, cl",
                "je 82f",
                "test rdx, rdx",
                "je 18b",
                "inc rsi",
                "test esi, 63",
                "jne 80b",
                "mov r8, rdi",
                "sub r8, rsi",
                "jmp 28b",
                "82:",
                $ret_cold_nul,
                "mov r8, rdi",
                "mov r9, rdx",
                "jmp 55b",
            )
        }
    };
}

mod memccpy;
mod memchr;
mod memcmp;
mod memcpy;
mod memmem;
mod memmove;
mod memset;
mod stpcpy;
mod stpncpy;
mod strchr;
mod strcmp;
mod strcpy;
mod strcspn;
mod strlen;
mod strncmp;
mod strncpy;
mod strnlen;
mod strpbrk;
mod strrchr;
mod strspn;
mod strstr;

pub use memccpy::memccpy;
pub use memchr::memchr;
pub use memcmp::memcmp;
pub use memcpy::memcpy;
pub use memmem::memmem;
pub use memmove::memmove;
pub use memset::memset;
pub use stpcpy::stpcpy;
pub use stpncpy::stpncpy;
pub use strchr::strchr;
pub use strcmp::strcmp;
pub use strcpy::strcpy;
pub use strcspn::strcspn;
pub use strlen::strlen;
pub use strncmp::strncmp;
pub use strncpy::strncpy;
pub use strnlen::strnlen;
pub use strpbrk::strpbrk;
pub use strrchr::strrchr;
pub use strspn::strspn;
pub use strstr::strstr;

// Pruned back to AVX2: on Sapphire Rapids (Golden Cove), AVX2's 4-5 cycle VEX `vpcmpeqb` +
// `vpmovmskb` beats EVEX `vpcmpeqb k` + `kmovq` (6-8 cycle) on short/hit fleet traces, so
// `memrchr` and `strchrnul` delegate directly to the AVX2 kernels with zero overhead.
#[cfg(any(
    test,
    all(
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        target_feature = "avx512dq",
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "avx2",
        target_feature = "sse4.2",
    )
))]
pub use super::avx2::{memrchr, strchrnul};
