//! `AArch64` `memchr` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with single `ldr q` loads (avoiding the Apple Silicon 4 KiB
//! page-boundary `ldp q` replay cliff) and strictly forward, page-safe, remaining-budget
//! scanning (full C11 §7.24.5.1 / POSIX compliance: stops as soon as `c` is found without
//! faulting on unmapped pages past the match, and never wraps on huge `n` including
//! `usize::MAX`):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - `n == 0` returns null immediately without dereferencing `s`.
//!   - Tier 1 (`0..31B`, ~75-80% of fleet): one-shot unaligned 32B NEON scan with branchless
//!     `offset < n` clamp and zero taken branches on hit.
//!   - Tier 2 (`32..63B` P85): unaligned 32B NEON fast path (already verified page-safe!).
//!   - Tier 3 (`>= 64B`): 64B-aligned 64B/iter NEON `cmeq` + `orr` + `addp` loop
//!     (`64 | 4096`, strictly page-safe) with remaining-budget countdown and branchless clamp.
//!   - Cold page-cross path (`(s & 0xfff) > 0xfc0`) aligns down to 16B and steps 16B-aligned
//!     with remaining budget until 64B-aligned.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned `ldr q` and stops as
//!   soon as `c` or `n` is reached without loading the next 16B granule (wrap-free for all `n`).

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "cbz x2, 18f",
        "dup v0.16b, w1",
        "and x3, x0, #0xfff",
        "cmp x3, #0xfc0",
        "b.hi 80f",
        // Tier 1: one-shot 32B unaligned NEON scan covering ALL 0..31B (~75-80% of fleet).
        // Falls straight through on hit with ZERO taken branches!
        "ldr q1, [x0]",
        "ldr q2, [x0, #16]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "cmeq v2.16b, v2.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "orr v3.8b, v1.8b, v2.8b",
        "fmov x4, d3",
        "cbz x4, 10f",
        "fmov x3, d1",
        "fmov x5, d2",
        "cmp x3, #0",
        "csel x3, x5, x3, eq",
        "mov x6, #16",
        "csel x6, x6, xzr, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x6, x6, x3, lsr #2",
        "cmp x6, x2",
        "add x0, x0, x6",
        "csel x0, x0, xzr, lo",
        "ret",
        "18:",
        "mov x0, #0",
        "ret",
        // Tier 2: bytes 32..63 (already verified page-safe by `0xfc0` check!).
        // Misses fall straight through into Tier 3 with ZERO extra taken branch!
        ".p2align 4",
        "10:",
        "cmp x2, #32",
        "b.ls 18b",
        "ldr q1, [x0, #32]",
        "ldr q2, [x0, #48]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "cmeq v2.16b, v2.16b, v0.16b",
        "orr v3.16b, v1.16b, v2.16b",
        "addp d3, v3.2d",
        "fmov x4, d3",
        "cbnz x4, 11f",
        // Tier 3: >= 64 bytes — falls straight through into 64B-aligned 64B/iter loop
        // (`64 | 4096`, strictly page-safe) with wrap-free remaining-budget countdown.
        "cmp x2, #64",
        "b.ls 18b",
        "and x7, x0, #-64",
        "add x7, x7, #64", // 64B-aligned, strictly inside `[x0 + 1 .. x0 + 64]`
        "sub x8, x7, x0", // delta in `1..=64`
        "sub x9, x2, x8", // remaining budget `>= 1` (wrap-free for all `x2`, including `usize::MAX`)
        ".p2align 4",
        "21:",
        "ldr q1, [x7]",
        "ldr q2, [x7, #16]",
        "ldr q3, [x7, #32]",
        "ldr q4, [x7, #48]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "cmeq v2.16b, v2.16b, v0.16b",
        "cmeq v3.16b, v3.16b, v0.16b",
        "cmeq v4.16b, v4.16b, v0.16b",
        "orr v5.16b, v1.16b, v2.16b",
        "orr v6.16b, v3.16b, v4.16b",
        "orr v7.16b, v5.16b, v6.16b",
        "addp d7, v7.2d",
        "fmov x4, d7",
        "cbnz x4, 22f",
        "add x7, x7, #64",
        "subs x9, x9, #64",
        "b.hi 21b",
        "mov x0, #0",
        "ret",
        // Tier 2 hit (`32..63B`): resolve via `23:` with base offset `32`!
        ".p2align 4",
        "11:",
        "mov x6, #32",
        "b 23f",
        // Tight 64B exit: pick half (0..31 vs 32..63), resolve in ONE pair, clamp offset `< n`.
        "22:",
        "sub x6, x7, x0",
        "addp d5, v5.2d",
        "fmov x4, d5",
        "cbnz x4, 23f",
        "mov v1.16b, v3.16b",
        "mov v2.16b, v4.16b",
        "add x6, x6, #32",
        "23:",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x5, d2",
        "cmp x3, #0",
        "csel x3, x5, x3, eq",
        "add x7, x6, #16",
        "csel x6, x7, x6, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x6, x6, x3, lsr #2",
        "cmp x6, x2",
        "add x0, x0, x6",
        "csel x0, x0, xzr, lo",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfc0` (`n >= 1`).
        ".p2align 4",
        "80:",
        "and x7, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsr x3, x3, x4",
        "cbz x3, 81f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x6, x3, #2",
        "cmp x6, x2",
        "add x0, x0, x6",
        "csel x0, x0, xzr, lo",
        "ret",
        "81:",
        "and x5, x0, #15",
        "mov x6, #16",
        "sub x5, x6, x5", // bytes scanned in first granule (`1..=16`)
        "subs x9, x2, x5",
        "b.ls 18b",
        "82:",
        "add x7, x7, #16",
        "tst x7, #63",
        "b.eq 21b",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "addp d2, v1.2d",
        "fmov x3, d2",
        "cbnz x3, 83f",
        "subs x9, x9, #16",
        "b.hi 82b",
        "b 18b",
        "83:",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "sub x6, x7, x0",
        "rbit x3, x3",
        "clz x3, x3",
        "add x6, x6, x3, lsr #2",
        "cmp x6, x2",
        "add x0, x0, x6",
        "csel x0, x0, xzr, lo",
        "ret",
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn memchr(_s: *const u8, _c: i32, _n: usize) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "cbz x2, 3f",
        "dup v0.16b, w1",
        "and x7, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsr x3, x3, x4",
        "cbz x3, 1f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x6, x3, #2",
        "cmp x6, x2",
        "add x0, x0, x6",
        "csel x0, x0, xzr, lo",
        "ret",
        "1:",
        "and x5, x0, #15",
        "mov x6, #16",
        "sub x5, x6, x5", // bytes scanned in first 16B granule (`1..=16`)
        "subs x9, x2, x5",
        "b.ls 3f",
        ".p2align 4",
        "2:",
        "add x7, x7, #16",
        "ldr q1, [x7]",
        "cmeq v1.16b, v1.16b, v0.16b",
        "addp d2, v1.2d",
        "fmov x3, d2",
        "cbnz x3, 4f",
        "subs x9, x9, #16",
        "b.hi 2b",
        "3:",
        "mov x0, #0",
        "ret",
        "4:",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "sub x6, x7, x0",
        "rbit x3, x3",
        "clz x3, x3",
        "add x6, x6, x3, lsr #2",
        "cmp x6, x2",
        "add x0, x0, x6",
        "csel x0, x0, xzr, lo",
        "ret",
    )
}
