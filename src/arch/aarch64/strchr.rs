//! `AArch64` `strchr` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `cmeq` + `cmhs` ("== c or NUL") nibble syndromes, a scalar
//! `ldrb` read-back to tell a `c` hit from the NUL (default mode), and single `ldr q` loads
//! (avoiding the Apple Silicon 4 KiB page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - One-shot unaligned 32B NEON scan covers ALL `0..31B` (~75-80% of fleet calls).
//!   - Unaligned `32..63B` NEON fast path falls straight through into the 64B loop (zero taken
//!     branch to enter Tier 3!).
//!   - Cache-line-aligned 64B/iter NEON loop with 32B-half (`0..31` vs `32..63`) exit.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned `ldr q` and checks for
//!   match or NUL in each 16B granule before loading the next granule.

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strchr(_s: *const u8, _c: i32) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "dup v0.16b, w1",
        "and x2, x0, #0xfff",
        "cmp x2, #0xfc0",
        "b.hi 80f",
        // Tier 1: One-shot 32-byte unaligned NEON scan covering ALL 0..31B (~75-80% of fleet)
        // with no size branch. `cmhs` folds "== c or NUL" into one mask per 16B; both nibble
        // syndromes go to GPRs once (the "any hit" test is a GPR `orr`), and whether the first
        // hit is `c` or NUL is read back with `ldrb` (no vector op: N3 has two vector pipes).
        "ldr q1, [x0]",
        "ldr q2, [x0, #16]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "cmeq v4.16b, v2.16b, v0.16b",
        "cmhs v2.16b, v4.16b, v2.16b",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x4, d2",
        "orr x5, x3, x4",
        "cbz x5, 10f",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "add x5, x0, #16",
        "csel x0, x5, x0, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        // First hit is `c` or NUL: re-read that byte instead of tagging lanes with vector ops.
        "ldrb w6, [x0]",
        "cmp w6, w1, uxtb",
        "csel x0, x0, xzr, eq",
        "ret",
        // Tier 2: bytes 32..63 (P85 single cache line) — falls straight through into Tier 3!
        ".p2align 4",
        "10:",
        "ldr q1, [x0, #32]",
        "ldr q2, [x0, #48]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "cmeq v4.16b, v2.16b, v0.16b",
        "cmhs v2.16b, v4.16b, v2.16b",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x4, d2",
        "orr x5, x3, x4",
        "cbnz x5, 11f",
        // Tier 3: 64+ bytes — FALLS THROUGH with ZERO taken branch! The 19-instruction loop is
        // 32B-aligned (N3: 16 mod 32 measured 134.7 vs 126.6 ns at 4096B).
        "and x2, x0, #-64",
        "add x2, x2, #64",
        ".p2align 5",
        "21:",
        "ldr q1, [x2]",
        "ldr q2, [x2, #16]",
        "cmeq v5.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v5.16b, v1.16b",
        "cmeq v6.16b, v2.16b, v0.16b",
        "cmhs v2.16b, v6.16b, v2.16b",
        "ldr q3, [x2, #32]",
        "ldr q4, [x2, #48]",
        "cmeq v16.16b, v3.16b, v0.16b",
        "cmhs v3.16b, v16.16b, v3.16b",
        "cmeq v17.16b, v4.16b, v0.16b",
        "cmhs v4.16b, v17.16b, v4.16b",
        "orr v18.16b, v1.16b, v2.16b",
        "orr v19.16b, v3.16b, v4.16b",
        "orr v20.16b, v18.16b, v19.16b",
        "addp d20, v20.2d",
        "fmov x3, d20",
        "add x2, x2, #64",
        "cbz x3, 21b",
        // 64B exit: syndromes of the first 32B pair, else of the second pair.
        "sub x2, x2, #64",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x4, d2",
        "orr x5, x3, x4",
        "cbnz x5, 22f",
        "shrn v3.8b, v3.8h, #4",
        "shrn v4.8b, v4.8h, #4",
        "fmov x3, d3",
        "fmov x4, d4",
        "add x2, x2, #32",
        "22:",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "add x5, x2, #16",
        "csel x2, x5, x2, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x2, x3, lsr #2",
        // First hit is `c` or NUL: re-read that byte instead of tagging lanes with vector ops.
        "ldrb w6, [x0]",
        "cmp w6, w1, uxtb",
        "csel x0, x0, xzr, eq",
        "ret",
        // Tier 2 hit exit (`32..63B`):
        ".p2align 4",
        "11:",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "add x5, x0, #48",
        "add x6, x0, #32",
        "csel x2, x5, x6, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x2, x3, lsr #2",
        // First hit is `c` or NUL: re-read that byte instead of tagging lanes with vector ops.
        "ldrb w6, [x0]",
        "cmp w6, w1, uxtb",
        "csel x0, x0, xzr, eq",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfc0`.
        ".p2align 4",
        "80:",
        "and x2, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q1, [x2]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsr x3, x3, x4",
        "cbz x3, 81f",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        // First hit is `c` or NUL: re-read that byte instead of tagging lanes with vector ops.
        "ldrb w6, [x0]",
        "cmp w6, w1, uxtb",
        "csel x0, x0, xzr, eq",
        "ret",
        "81:",
        "add x2, x2, #16",
        "tst x2, #63",
        "b.eq 21b",
        "ldr q1, [x2]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "cbz x3, 81b",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x2, x3, lsr #2",
        // First hit is `c` or NUL: re-read that byte instead of tagging lanes with vector ops.
        "ldrb w6, [x0]",
        "cmp w6, w1, uxtb",
        "csel x0, x0, xzr, eq",
        "ret",
        kernel_section_align!(),
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strchr(_s: *const u8, _c: i32) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "dup v0.16b, w1",
        "movi v7.16b, #0x33",
        "and x2, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q1, [x2]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "bit v1.16b, v3.16b, v7.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsr x3, x3, x4",
        "cbz x3, 1f",
        "rbit x3, x3",
        "clz x3, x3",
        "tst x3, #2",
        "add x0, x0, x3, lsr #2",
        "csel x0, x0, xzr, eq",
        "ret",
        ".p2align 4",
        "1:",
        "add x2, x2, #16",
        "ldr q1, [x2]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "addp d4, v1.2d",
        "fmov x3, d4",
        "cbz x3, 1b",
        "bit v1.16b, v3.16b, v7.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "rbit x3, x3",
        "clz x3, x3",
        "tst x3, #2",
        "add x0, x2, x3, lsr #2",
        "csel x0, x0, xzr, eq",
        "ret",
        kernel_section_align!(),
    )
}
