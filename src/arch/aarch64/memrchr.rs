//! `AArch64` `memrchr` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with single `ldr q` loads (avoiding the Apple Silicon 4 KiB
//! page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - `n == 0` returns null immediately without dereferencing `s`.
//!   - Tier 1 (last 16B): one-shot 16B reverse NEON scan of `[end - 16 .. end)` in 4 vector ops
//!     (`[end - 32 .. end)` is page-safe when `((s + n - 1) & 0xfe0) != 0`) using highest-bit
//!     `clz` + branchless `dist < n` clamp.
//!   - `<= 64B`: a second 16B step over `[end - 32 .. end - 16)` with a branchless `ptr >= s`
//!     clamp (`17..=32B`), then a parallel in-bounds 2x 16B head check (`33..=64B`). Per
//!     `apple_else!`, Apple cores take the second step for every Tier 1 miss (an `n <= 16`
//!     early-out is a 50/50 branch on fleet misses: 2.66 vs 2.42 ns on M5), while elsewhere
//!     `n <= 16` returns first (Neoverse N3: `<= 16B` misses 1.5 vs 1.9 ns, fleet 4.51 vs 4.66 ns).
//!   - `> 64B`: 16B-aligned 64B/iter reverse NEON `cmeq` + `orr` + `addp` loop + parallel tail.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned `ldr q` inside the
//!   `[s & -16 .. (s + n - 1) | 15]` granule span so scans never cross an Arm MTE granule.

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "cbz x2, 18f",
        "dup v0.16b, w1",
        "add x8, x0, x2",
        "sub x9, x8, #1",
        "tst x9, #0xfe0",
        "b.eq 80f",
        // Tier 1: one-shot 16B reverse unaligned NEON scan covering [end - 16 .. end) in just
        // 4 vector ops (dup + cmeq + shrn + fmov), 100% alignment-independent.
        "ldur q1, [x8, #-16]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "cbz x3, 20f",
        "clz x3, x3",
        "sub x7, x9, x3, lsr #2",
        "cmp x2, x3, lsr #2",
        "csel x0, x7, xzr, hi",
        "ret",
        // Keep the shared miss return on a fresh 16B block so it never lands at the very end of a
        // 64B fetch line on Neoverse N3.
        ".p2align 4",
        "18:",
        "mov x0, #0",
        "ret",
        // No match in `[end - 16 .. end)`. `> 64B` goes to the aligned loop; otherwise scan
        // `[end - 32 .. end - 16)` (page-safe, may start below `s`: `19:` clamps `ptr >= s`).
        // Apple cores do that even for `n <= 16` (no size branch); elsewhere `n <= 16` returns null.
        ".p2align 4",
        "20:",
        apple_else!("", "cmp x2, #16"),
        apple_else!("", "b.ls 18b"),
        "cmp x2, #64",
        "b.hi 22f",
        "ldur q1, [x8, #-32]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "cbnz x3, 19f",
        "cmp x2, #32",
        "b.ls 18b",
        // 33..=64 bytes: `[x0 .. x0 + 32)` is in bounds and covers `[x0 .. end - 32)` (any
        // overhang was already scanned without a match); `30:` resolves the highest hit.
        "ldr q2, [x0, #16]",
        "ldr q1, [x0]",
        "cmeq v2.16b, v2.16b, v0.16b",
        "cmeq v1.16b, v1.16b, v0.16b",
        "orr v5.16b, v1.16b, v2.16b",
        "addp d5, v5.2d",
        "fmov x4, d5",
        "cbnz x4, 30f",
        "mov x0, #0",
        "ret",
        // Hit in `[end - 32 .. end - 16)`: null if it lies below `s` (then nothing is in bounds).
        "19:",
        "clz x3, x3",
        "sub x7, x8, #17",
        "sub x7, x7, x3, lsr #2",
        "cmp x7, x0",
        "csel x0, x7, xzr, hs",
        "ret",
        "30:",
        "mov x7, x0",
        "b 27f",
        // > 64 bytes: align exclusive end `x7 = (end - 1) & -16` (always in `[end-16..end-1]`,
        // already scanned by Tier 1!) and stream 64B/iter backward with positive displacements.
        ".p2align 4",
        "22:",
        "and x7, x9, #-16",
        "sub x9, x7, x0",
        "26:",
        "subs x9, x9, #64",
        "b.lo 24f",
        ".p2align 5",
        "23:",
        "sub x7, x7, #64",
        "ldr q4, [x7, #48]",
        "ldr q3, [x7, #32]",
        "ldr q2, [x7, #16]",
        "ldr q1, [x7]",
        "cmeq v4.16b, v4.16b, v0.16b",
        "cmeq v3.16b, v3.16b, v0.16b",
        "cmeq v2.16b, v2.16b, v0.16b",
        "cmeq v1.16b, v1.16b, v0.16b",
        "orr v6.16b, v4.16b, v3.16b",
        "orr v5.16b, v2.16b, v1.16b",
        "orr v7.16b, v6.16b, v5.16b",
        "addp d7, v7.2d",
        "fmov x4, d7",
        "cbnz x4, 25f",
        "subs x9, x9, #64",
        "b.hs 23b",
        // Remaining `rem = x9 + 64` in `0..=63` bytes in `[x0 .. x7)` (`n >= 32` guaranteed).
        "24:",
        "adds x9, x9, #32", // > 0 iff 33..=63 remain; -32 iff 0 remain
        "b.le 29f",
        // `33..=63B` remain: scan `[x7-32..x7)` and `[x0..x0+32)` in one parallel 4-vector pass.
        "ldur q4, [x7, #-16]",
        "ldur q3, [x7, #-32]",
        "ldr q2, [x0, #16]",
        "ldr q1, [x0]",
        "cmeq v4.16b, v4.16b, v0.16b",
        "cmeq v3.16b, v3.16b, v0.16b",
        "cmeq v2.16b, v2.16b, v0.16b",
        "cmeq v1.16b, v1.16b, v0.16b",
        "orr v6.16b, v4.16b, v3.16b",
        "orr v5.16b, v2.16b, v1.16b",
        "orr v7.16b, v6.16b, v5.16b",
        "addp d7, v7.2d",
        "fmov x4, d7",
        "cbnz x4, 34f",
        "mov x0, #0",
        "ret",
        "34:",
        "addp d6, v6.2d",
        "fmov x4, d6",
        "cbz x4, 30b",
        "mov v1.16b, v3.16b",
        "mov v2.16b, v4.16b",
        "sub x7, x7, #32",
        "b 27f",
        // `[x0 .. x0 + 32)` covers the remaining `1..=32B` head (`n >= 32` guaranteed, and any
        // overhang `[x7 .. x0 + 32)` was already scanned and contains no match).
        "28:",
        "mov x7, x0",
        "ldr q1, [x0]",
        "ldr q2, [x0, #16]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "cmeq v2.16b, v2.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x5, d2",
        "orr x4, x3, x5",
        "cbnz x4, 32f",
        "mov x0, #0",
        "ret",
        "29:",
        "cmn x9, #32", // Z=1 iff rem == 0
        "b.ne 28b",
        "mov x0, #0",
        "ret",
        // Resolve match inside 64B block at `x7` in strict right-to-left order (32..63 vs 0..31).
        ".p2align 4",
        "25:",
        "addp d6, v6.2d",
        "fmov x4, d6",
        "cbz x4, 27f",
        "mov v1.16b, v3.16b",
        "mov v2.16b, v4.16b",
        "add x7, x7, #32",
        "27:",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x5, d2",
        "32:",
        "cmp x5, #0",
        "csel x6, x5, x3, ne",
        "add x10, x7, #31",
        "add x11, x7, #15",
        "csel x10, x10, x11, ne",
        "clz x6, x6",
        "sub x0, x10, x6, lsr #2",
        "ret",
        // Cold page-cross path: `((end - 1) & 0xfff) < 32` (`n >= 1`).
        ".p2align 4",
        "80:",
        "sub x7, x8, #1",
        "and x7, x7, #-16",
        "neg x5, x8, lsl #2", // ((16 - (end & 15)) & 15) * 4 mod 64 (arm64 shifts use low 6 bits)
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsl x3, x3, x5",
        "lsr x3, x3, x5", // mask off bytes at or past `end`
        "cbz x3, 81f",
        "83:",
        "clz x6, x3",
        "add x10, x7, #15",
        "sub x10, x10, x6, lsr #2",
        "cmp x10, x0",
        "csel x0, x10, xzr, hs",
        "ret",
        "81:",
        "cmp x7, x0",
        "b.ls 18b",
        "cmp x2, #32",
        "b.lo 82f",
        "sub x9, x7, x0",
        "b 26b",
        // Crossed page backward with `n < 32`: step 16B-aligned granules backward while `x7 > x0`.
        "82:",
        "sub x7, x7, #16",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "cbnz x3, 83b",
        "cmp x7, x0",
        "b.hi 82b",
        "mov x0, #0",
        "ret",
        kernel_section_align!(),
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn memrchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "cbz x2, 3f",
        "dup v0.16b, w1",
        "add x8, x0, x2",
        "sub x7, x8, #1",
        "and x7, x7, #-16",
        "neg x5, x8, lsl #2",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsl x3, x3, x5",
        "lsr x3, x3, x5",
        "cbz x3, 1f",
        "clz x6, x3",
        "add x10, x7, #15",
        "sub x10, x10, x6, lsr #2",
        "cmp x10, x0",
        "csel x0, x10, xzr, hs",
        "ret",
        ".p2align 4",
        "1:",
        "cmp x7, x0",
        "b.ls 3f",
        "sub x7, x7, #16",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "addp d2, v1.2d",
        "fmov x3, d2",
        "cbz x3, 1b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "clz x6, x3",
        "add x10, x7, #15",
        "sub x10, x10, x6, lsr #2",
        "cmp x10, x0",
        "csel x0, x10, xzr, hs",
        "ret",
        "3:",
        "mov x0, #0",
        "ret",
        kernel_section_align!(),
    )
}
