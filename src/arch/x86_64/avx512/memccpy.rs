//! `x86_64` AVX-512 single-pass `memccpy`.
//!
//! Uses `#[unsafe(naked)]` with `zmm16..zmm20` and `k0..k6` only (zero `vzeroupper` needed):
//! - `n == 0` returns null immediately without dereferencing `dst` or `src`.
//! - Direct GPR `vpbroadcastb zmm16, edx`.
//! - Tier 1 (one 64B scan) branches on whether `c` is anywhere in the 64B window, not on `n`:
//!   - Match in the window: branchless `tzcnt` + `cmovb` copy length `min(pos + 1, n)`.
//!   - No match: copies `n` bytes when `n <= 64` (~77% of fleet), else continues in Tier 2.5.
//!   - Either way an exact-length copy (branchless 4x GPR for `8..=32B`, 2x EVEX `ymm` for
//!     `33..=64B`) re-read from the page-safe source window.
//! - Tier 2.5 / 3 (`> 64B`): aligns `rsi` to 64B (`64 | 4096`), fuses 64B and 256B/iter
//!   `vpcmpeqb k1..k4` + `kortestq` scan+copy with the same exact-length hit termination.
//! - Plain stores only (see the module docs): no lane ever touches memory past `c`.
//!
//! Tier 1 used to test `n > 64` before looking for a match, which mispredicts when `n` varies but
//! the match is early. Mixed sizes, ns per call, old -> new:
//!
//! | Trace                                     | Zen 5        | Sapphire Rapids |
//! | ----------------------------------------- | ------------ | --------------- |
//! | match in the first 8B, `n = len + 32`     | 7.9 -> 6.1   | 11.1 -> 8.5     |
//! | no match                                  | 11.2 -> 10.4 | 14.9 -> 13.8    |
//! | NUL-terminated copy, 30% cut short by `n` | 16.5 -> 14.2 | 22.1 -> 19.0    |
//! | NUL-terminated copy, `n` fixed at 256     | 10.8 -> 10.6 | 14.5 -> 14.4    |
//! | NUL-terminated copy, `n = len + 32`       | 11.3 -> 12.3 | 15.0 -> 16.4    |
//!
//! - The last trace got slower because `n > 64` used to give the length class away.
//! - Fixed sizes: about 0.2 ns slower at some sizes in `64..=256B` (64B miss on Sapphire Rapids:
//!   2.8 -> 3.4), level elsewhere.
//! - Rejected: always computing `min(pos + 1, n)` and testing the result (`65` = keep scanning).
//!   Its size branches wait for the scan, so a miss costs 12.4 on Zen 5.
//! - Rejected: a 32B scan before the 64B one. It saves 0.25 on matches in the first 8B but loses
//!   0.2-0.4 on most other traces.
//! - Rejected: `eax` for the page offset. It keeps the first match branch in the first cache line,
//!   but most traces got 0.0-0.5 slower on Zen 5.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memccpy(
    _dst: *mut u8,
    _src: *const u8,
    _c: i32,
    _n: usize,
) -> *mut u8 {
    naked_asm!(
        "endbr64",
        "test rcx, rcx",
        "je 99f",
        "vpbroadcastb zmm16, edx",
        "mov r8d, esi",
        "and r8d, 0xfff",
        "cmp r8d, 0xfc0",
        "ja 80f",
        // Tier 1: one-shot 64B scan (`[rsi..rsi+64)` is proven within one 4 KiB page).
        "vmovdqu64 zmm17, zmmword ptr [rsi]",
        "vpcmpeqb k0, zmm17, zmm16",
        "kmovq r8, k0",
        "test r8, r8",
        "je 2f",
        // Match in the window, maybe past `n`: branchless `rcx = min(pos + 1, n)`. Also entered from
        // `30:` with `rcx <= 63` and any mask (`tzcnt` of 0 is 64, a miss).
        "1:",
        "tzcnt r9, r8",
        "lea r10, [r9 + 1]",
        "lea rax, [rdi + r10]",
        "xor r11d, r11d",
        "cmp r9, rcx",
        "cmovb rcx, r10",
        "cmovae rax, r11",
        // Exact-length copy of `rcx` (`1..=64`) bytes from the page-safe window at `rsi` to `rdi`
        // (`rax` preserved). Overlapping stores run tail-first / head-last for store forwarding.
        "90:",
        "cmp rcx, 32",
        "ja 93f",
        "cmp rcx, 8",
        copy_upto_32!(),
        "93:",
        "vmovdqu64 ymm18, ymmword ptr [rsi]",
        "vmovdqu64 ymm19, ymmword ptr [rsi + rcx - 32]",
        "vmovdqu64 ymmword ptr [rdi + rcx - 32], ymm19",
        "vmovdqu64 ymmword ptr [rdi], ymm18",
        "ret",
        "99:",
        "xor eax, eax",
        "ret",
        // No match in the window: these branches depend on `n` alone, so they resolve early.
        ".p2align 4",
        "2:",
        "xor eax, eax",
        "cmp rcx, 64",
        "jbe 90b",
        // `rcx > 64`: store the first 64B, align `rsi` to 64B (`64 | 4096`).
        "vmovdqu64 zmmword ptr [rdi], zmm17",
        "mov r9, rdi",
        "sub r9, rsi",
        "mov r8d, esi",
        "and r8d, 63",
        "add rsi, 64",
        "and rsi, -64",
        "lea rcx, [rcx + r8 - 64]",
        // 64B-aligned `rsi`, `rcx >= 1`, `r9 = dst - src` (also entered from cold `80:`).
        // Align `rsi` from 64/128/192 mod 256 to 256B with up to 3x 64B fused scan+copy.
        "28:",
        "cmp rcx, 256",
        "jb 35f",
        "test sil, sil",
        "je 32f",
        "vmovdqa64 zmm17, zmmword ptr [rsi]",
        "vpcmpeqb k0, zmm17, zmm16",
        "kmovq r8, k0",
        "test r8, r8",
        "jne 40f",
        "vmovdqu64 zmmword ptr [rsi + r9], zmm17",
        "add rsi, 64",
        "sub rcx, 64",
        "jmp 28b",
        // Tier 3: 256B-aligned-source 256B/iter fused scan+copy loop (`256 | 4096`).
        ".p2align 5",
        "32:",
        "vmovdqa64 zmm17, zmmword ptr [rsi]",
        "vmovdqa64 zmm18, zmmword ptr [rsi + 64]",
        "vmovdqa64 zmm19, zmmword ptr [rsi + 128]",
        "vmovdqa64 zmm20, zmmword ptr [rsi + 192]",
        "vpcmpeqb k1, zmm17, zmm16",
        "vpcmpeqb k2, zmm18, zmm16",
        "vpcmpeqb k3, zmm19, zmm16",
        "vpcmpeqb k4, zmm20, zmm16",
        "korq k5, k1, k2",
        "korq k6, k3, k4",
        "kortestq k5, k6",
        "jne 33f",
        "vmovdqu64 zmmword ptr [rsi + r9], zmm17",
        "vmovdqu64 zmmword ptr [rsi + r9 + 64], zmm18",
        "vmovdqu64 zmmword ptr [rsi + r9 + 128], zmm19",
        "vmovdqu64 zmmword ptr [rsi + r9 + 192], zmm20",
        "add rsi, 256",
        "sub rcx, 256",
        "cmp rcx, 256",
        "jae 32b",
        // Remaining `0..=255` bytes at 64B-aligned `rsi`: step 64B chunks, then branchless tail!
        ".p2align 4",
        "35:",
        "cmp rcx, 64",
        "jb 30f",
        "vmovdqa64 zmm17, zmmword ptr [rsi]",
        "vpcmpeqb k0, zmm17, zmm16",
        "kmovq r8, k0",
        "test r8, r8",
        "jne 40f",
        "vmovdqu64 zmmword ptr [rsi + r9], zmm17",
        "add rsi, 64",
        "sub rcx, 64",
        "jmp 35b",
        "30:",
        "test rcx, rcx",
        "je 31f",
        "lea rdi, [rsi + r9]",
        "vmovdqa64 zmm17, zmmword ptr [rsi]",
        "vpcmpeqb k0, zmm17, zmm16",
        "kmovq r8, k0",
        "jmp 1b",
        "31:",
        "xor eax, eax",
        "ret",
        // Resolve match inside 256B fused block (`k1..k4` already computed).
        ".p2align 4",
        "33:",
        "kmovq r8, k1",
        "test r8, r8",
        "jne 40f",
        "vmovdqu64 zmmword ptr [rsi + r9], zmm17",
        "add rsi, 64",
        "kmovq r8, k2",
        "test r8, r8",
        "jne 40f",
        "vmovdqu64 zmmword ptr [rsi + r9], zmm18",
        "add rsi, 64",
        "kmovq r8, k3",
        "test r8, r8",
        "jne 40f",
        "vmovdqu64 zmmword ptr [rsi + r9], zmm19",
        "add rsi, 64",
        "kmovq r8, k4",
        // Match at `tzcnt(r8)` in the 64B block at `rsi`: `90:` re-reads and copies `pos + 1` bytes.
        "40:",
        "lea rdi, [rsi + r9]",
        "tzcnt rcx, r8",
        "lea rax, [rdi + rcx + 1]",
        "inc rcx",
        "jmp 90b",
        // Cold page-cross path: `(src & 0xfff) > 0xfc0` (`rcx >= 1`, `dl = c as u8`).
        ".p2align 4",
        "80:",
        "mov al, byte ptr [rsi]",
        "mov byte ptr [rdi], al",
        "inc rdi",
        "cmp al, dl",
        "je 82f",
        "dec rcx",
        "je 31b",
        "inc rsi",
        "test esi, 63",
        "jne 80b",
        "mov r9, rdi",
        "sub r9, rsi",
        "jmp 28b",
        "82:",
        "mov rax, rdi",
        "ret",
        kernel_section_align!(),
    )
}
