//! `x86_64` AVX-512 `memrchr`.
//!
//! Uses `#[unsafe(naked)]` with `ymm16`, `zmm16`, and `k0..k6` only (zero `vzeroupper` needed):
//! - `n == 0` returns null immediately without dereferencing `s`.
//! - Tier 1 (last 32B): one-shot page-safe 32B EVEX reverse scan (`((s + n - 1) & 0xfe0) != 0`)
//!   with branchless `bsr` + `cmovb` bounds clamp — resolves ALL hits in the last 32 bytes
//!   regardless of `n` with zero size-class branches and zero 64B cache-line splits. Entry to `ret`
//!   is 63 bytes, one cache line (see the module docs). Against 67 bytes on Zen 5, averaged over six
//!   placements: hit 2.44 -> 2.20, miss level. In `vs_glibc`: hit 2.21 -> 2.17 (built for
//!   `x86-64-v4`: 2.36 -> 2.21).
//! - Tier 2 (`33..=256B`): strictly in-bounds 32B (`33..=64B`), parallel 2x 64B (`65..=128B`),
//!   and parallel 4x 64B (`129..=256B`) ZMM checks (no loop below 257B).
//! - Tier 3 (`> 256B`): 64B-aligned 256B/iter reverse 4x `vpcmpeqb k1..k4` + `2x korq` +
//!   `kortestq` loop + 64B remainder + in-bounds head check.
//! - Cold page-cross path (`((s + n - 1) & 0xfe0) == 0`) aligns down to 32B, uses BMI2 `bzhi` /
//!   `shrx`, and never crosses a 4 KiB page boundary before `s`.

use core::arch::naked_asm;

/// Tiers 2 and 3, shared with `win64::avx512::memrchr`, which has to use other registers. Entered at
/// local label `10` when the last 32 bytes before `$end = $s + $n` hold no match.
///
/// `$at` and `$left` are the position and byte count of the loop. `zmm16` holds `c` in every byte. Also
/// clobbers `rax` and `k0..k6`. Uses local labels `10..=37`: `26` takes a caller that has set `$at` (64B-aligned) and
/// `$left = $at - $s >= 64` itself. The caller returns null at `18`.
macro_rules! memrchr_after_last_32 {
    (s = $s:literal, end = $end:literal, n = $n:literal, at = $at:literal, left = $left:literal) => {
        concat!(
            "10:\n",
            "cmp ", $n, ", 32\n",
            "jbe 18b\n",
            "cmp ", $n, ", 64\n",
            "ja 20f\n",
            // 33..=64B: check strictly in-bounds head `[$s .. $s + 32)`.
            "vpcmpeqb k0, ymm16, ymmword ptr [", $s, "]\n",
            "kmovd eax, k0\n",
            "test eax, eax\n",
            "je 18b\n",
            "bsr eax, eax\n",
            "add rax, ", $s, "\n",
            "ret\n",
            // > 64B: parallel 2x 64B for `65..=128B`, parallel 4x 64B for `129..=256B`, else loop.
            ".p2align 4\n",
            "20:\n",
            "cmp ", $n, ", 128\n",
            "ja 21f\n",
            // 65..=128B: parallel check of `[$end - 64 .. $end)` and `[$s .. $s + 64)`.
            "vpcmpeqb k1, zmm16, zmmword ptr [", $end, " - 64]\n",
            "vpcmpeqb k2, zmm16, zmmword ptr [", $s, "]\n",
            "kortestq k1, k2\n",
            "je 18b\n",
            "kmovq rax, k1\n",
            "test rax, rax\n",
            "jne 31f\n",
            "kmovq rax, k2\n",
            "bsr rax, rax\n",
            "add rax, ", $s, "\n",
            "ret\n",
            ".p2align 4\n",
            "21:\n",
            "cmp ", $n, ", 256\n",
            "ja 22f\n",
            // 129..=256B: 4x overlapping 64B checks (`[$end-64]`, `[$end-128]`, `[$s+64]`, `[$s]`).
            // All four lie strictly inside `[$s .. $end)` since `$n >= 129` and cover `[$s .. $end)`
            // completely since `$n <= 256` (`$s + 128 >= $end - 128`).
            "vpcmpeqb k4, zmm16, zmmword ptr [", $end, " - 64]\n",
            "vpcmpeqb k3, zmm16, zmmword ptr [", $end, " - 128]\n",
            "vpcmpeqb k2, zmm16, zmmword ptr [", $s, " + 64]\n",
            "vpcmpeqb k1, zmm16, zmmword ptr [", $s, "]\n",
            "korq k5, k4, k3\n",
            "korq k6, k2, k1\n",
            "kortestq k5, k6\n",
            "je 18b\n",
            "kmovq rax, k4\n",
            "test rax, rax\n",
            "jne 31f\n",
            "kmovq rax, k3\n",
            "test rax, rax\n",
            "jne 32f\n",
            "kmovq rax, k2\n",
            "test rax, rax\n",
            "jne 33f\n",
            "kmovq rax, k1\n",
            "bsr rax, rax\n",
            "add rax, ", $s, "\n",
            "ret\n",
            // > 256B: check `[$end - 64 .. $end)`, then align exclusive end `$at = ($end - 1) & -64`
            // (guaranteed in `[$end - 64 .. $end - 1]`) and scan `[$s .. $at)` at 256B/iter.
            ".p2align 4\n",
            "22:\n",
            "vpcmpeqb k0, zmm16, zmmword ptr [", $end, " - 64]\n",
            "kmovq rax, k0\n",
            "test rax, rax\n",
            "jne 31f\n",
            "lea ", $at, ", [", $end, " - 1]\n",
            "and ", $at, ", -64\n",
            "mov ", $left, ", ", $at, "\n",
            "sub ", $left, ", ", $s, "\n",
            "26:\n",
            "cmp ", $left, ", 256\n",
            "jb 24f\n",
            ".p2align 5\n",
            "23:\n",
            "sub ", $at, ", 256\n",
            "vpcmpeqb k4, zmm16, zmmword ptr [", $at, " + 192]\n",
            "vpcmpeqb k3, zmm16, zmmword ptr [", $at, " + 128]\n",
            "vpcmpeqb k2, zmm16, zmmword ptr [", $at, " + 64]\n",
            "vpcmpeqb k1, zmm16, zmmword ptr [", $at, "]\n",
            "korq k5, k4, k3\n",
            "korq k6, k2, k1\n",
            "kortestq k5, k6\n",
            "jne 25f\n",
            "sub ", $left, ", 256\n",
            "cmp ", $left, ", 256\n",
            "jae 23b\n",
            // Remaining `$left` in `0..=255` in `[$s .. $at)` (`$n >= 64` always holds here).
            "24:\n",
            "cmp ", $left, ", 64\n",
            "jbe 29f\n",
            "sub ", $at, ", 64\n",
            "vpcmpeqb k0, zmm16, zmmword ptr [", $at, "]\n",
            "kmovq rax, k0\n",
            "test rax, rax\n",
            "jne 34f\n",
            "sub ", $left, ", 64\n",
            "jmp 24b\n",
            "29:\n",
            "test ", $left, ", ", $left, "\n",
            "je 18b\n",
            "vpcmpeqb k0, zmm16, zmmword ptr [", $s, "]\n",
            "kmovq rax, k0\n",
            "test rax, rax\n",
            "je 18b\n",
            "bsr rax, rax\n",
            "add rax, ", $s, "\n",
            "ret\n",
            // Resolve match inside 256B block at `$at` in strict right-to-left order.
            ".p2align 4\n",
            "25:\n",
            "kmovq rax, k4\n",
            "test rax, rax\n",
            "jne 37f\n",
            "kmovq rax, k3\n",
            "test rax, rax\n",
            "jne 36f\n",
            "kmovq rax, k2\n",
            "test rax, rax\n",
            "jne 35f\n",
            "kmovq rax, k1\n",
            "jmp 34f\n",
            "37:\n",
            "add ", $at, ", 192\n",
            "jmp 34f\n",
            "36:\n",
            "add ", $at, ", 128\n",
            "jmp 34f\n",
            "35:\n",
            "add ", $at, ", 64\n",
            "34:\n",
            "bsr rax, rax\n",
            "add rax, ", $at, "\n",
            "ret\n",
            "31:\n",
            "bsr rax, rax\n",
            "lea rax, [", $end, " + rax - 64]\n",
            "ret\n",
            "32:\n",
            "bsr rax, rax\n",
            "lea rax, [", $end, " + rax - 128]\n",
            "ret\n",
            "33:\n",
            "bsr rax, rax\n",
            "lea rax, [", $s, " + rax + 64]\n",
            "ret\n",
        )
    };
}

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    naked_asm!(
        "endbr64",
        "test rdx, rdx",
        "je 18f",
        "lea r8, [rdi + rdx]",
        "vpbroadcastb zmm16, esi",
        "lea eax, [r8 - 1]",
        "test eax, 0xfe0",
        "je 80f",
        // Tier 1: one-shot 32B reverse scan resolving EVERY hit in `[n - 32 .. n)` (any `n`)
        // with zero size-class branches and branchless `< s` clamp for `n < 32`.
        "vpcmpeqb k0, ymm16, ymmword ptr [r8 - 32]",
        "kmovd eax, k0",
        "test eax, eax",
        "je 10f",
        "bsr ecx, eax",
        "lea rax, [r8 + rcx - 32]",
        "xor ecx, ecx",
        "cmp rax, rdi",
        "cmovb rax, rcx",
        "ret",
        page_cross_stub!(),
        "18:",
        "xor eax, eax",
        "ret",
        // No match in `[r8 - 32 .. r8)`.
        ".p2align 4",
        memrchr_after_last_32!(s = "rdi", end = "r8", n = "rdx", at = "rcx", left = "r9"),
        // Cold page-cross path: `((r8 - 1) & 0xfe0) == 0` (`n >= 1`).
        // `r10 = (r8 - 1) & -32` is 4 KiB page-aligned and `r11 = r8 - r10` is in `1..=32`.
        ".p2align 4",
        "80:",
        "lea r10, [r8 - 1]",
        "and r10, -32",
        "vpcmpeqb k0, ymm16, ymmword ptr [r10]",
        "kmovd eax, k0",
        "mov r11, r8",
        "sub r11, r10",
        "bzhi eax, eax, r11d",
        "cmp rdx, r11",
        "jbe 82f",
        // Entire `[r10 .. r8)` lies inside `[rdi .. r8)`.
        "test eax, eax",
        "jne 83f",
        "mov rcx, r10",
        "mov r9, r10",
        "sub r9, rdi",
        "cmp r9, 64",
        "jae 26b",
        // Crossed page backward with `1 <= r9 <= 63`: `[r10 - 64 .. r10)` lies strictly on `rdi`'s page!
        "vpcmpeqb k0, zmm16, zmmword ptr [r10 - 64]",
        "kmovq rax, k0",
        "mov ecx, 64",
        "sub ecx, r9d",
        "shrx rax, rax, rcx",
        "test rax, rax",
        "je 18b",
        "bsr rax, rax",
        "add rax, rdi",
        "ret",
        "82:",
        "mov ecx, edi",
        "and ecx, 31",
        "shrx eax, eax, ecx",
        "test eax, eax",
        "je 18b",
        "bsr eax, eax",
        "add rax, rdi",
        "ret",
        "83:",
        "bsr eax, eax",
        "add rax, r10",
        "ret",
        kernel_section_align!(),
    )
}
