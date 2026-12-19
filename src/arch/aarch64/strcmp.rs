//! `AArch64` `strcmp` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with single `ldr q` loads (avoiding the Apple Silicon 4 KiB
//! page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - Exact `max(a & 0xfff, b & 0xfff) <= 0xfc0` entry check (0% false positives vs `a | b`),
//!     proving all 64 bytes `[0..64)` page-safe up front.
//!   - Tier 1 (`0..31B`, ~75-80% of fleet): fall-through one-shot 32B NEON `cmeq` + `orn` scan
//!     (2-cycle NEON critical path, zero taken branches on diff/NUL).
//!   - Tier 2 (`32..63B`): unaligned 32B NEON check falling straight through into Tier 3.
//!   - Tier 3 (`>= 64B`): aligns `a` forward to 64B (`64 | 4096`), streams 64B/iter via
//!     `cmeq` + `and` + `umin` + `uminv` budgeted to `b`'s remaining page bytes, and handles
//!     `1..=15B` page-edge remainders in one overlapping 16B vector check.
//! - `mte-safe` feature: uses strictly 16B-aligned loads when `(a & 15) == (b & 15)` and a
//!   strict byte loop otherwise, never crossing a 16B MTE granule past NUL or mismatch.

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strcmp(_a: *const u8, _b: *const u8) -> i32 {
    naked_asm!(
        "hint #34", // bti c
        "1:",
        "and x2, x0, #0xfff",
        "and x3, x1, #0xfff",
        "cmp x2, x3",
        "csel x4, x3, x2, lo", // max(a & 0xfff, b & 0xfff)
        "cmp x4, #0xfc0",
        "b.hi 80f",
        // Tier 1: one-shot 32B unaligned NEON scan covering ALL 0..31B (~75-80% of fleet) —
        // falls straight through on diff/NUL!
        // `orn(cmeq(a, 0), cmeq(a, b))` == `(a == 0) | (a != b)` in 2 NEON cycles!
        "ldr q0, [x0]",
        "ldr q1, [x1]",
        "ldr q4, [x0, #16]",
        "ldr q5, [x1, #16]",
        "cmeq v2.16b, v0.16b, v1.16b",
        "cmeq v3.16b, v0.16b, #0",
        "cmeq v6.16b, v4.16b, v5.16b",
        "cmeq v7.16b, v4.16b, #0",
        "orn v2.16b, v3.16b, v2.16b",
        "orn v6.16b, v7.16b, v6.16b",
        "shrn v2.8b, v2.8h, #4",
        "shrn v6.8b, v6.8h, #4",
        // Both syndromes to GPRs once; the "any diff/NUL" test is a GPR `orr` (see `strlen`).
        "fmov x3, d2",
        "fmov x4, d6",
        "orr x2, x3, x4",
        "cbz x2, 10f",
        "42:",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "mov x5, #16",
        "csel x5, x5, xzr, eq",
        "41:",
        "rbit x3, x3",
        "clz x3, x3",
        "add x5, x5, x3, lsr #2",
        "ldrb w2, [x0, x5]",
        "ldrb w3, [x1, x5]",
        "sub w0, w2, w3",
        "ret",
        // Tier 2: bytes 32..63 (already verified page-safe by `0xfc0` check!) — falls straight into Tier 3!
        ".p2align 4",
        "10:",
        "ldr q0, [x0, #32]",
        "ldr q1, [x1, #32]",
        "ldr q4, [x0, #48]",
        "ldr q5, [x1, #48]",
        "cmeq v2.16b, v0.16b, v1.16b",
        "cmeq v3.16b, v0.16b, #0",
        "cmeq v6.16b, v4.16b, v5.16b",
        "cmeq v7.16b, v4.16b, #0",
        "orn v2.16b, v3.16b, v2.16b",
        "orn v6.16b, v7.16b, v6.16b",
        "orr v3.16b, v2.16b, v6.16b",
        "addp d3, v3.2d",
        "fmov x2, d3",
        "cbnz x2, 11f",
        // Tier 3: align `x0` forward to 64B inside `[old_x0 + 1 .. old_x0 + 64]` (verified equal & non-NUL).
        // Because `64 | 4096`, `x0` cannot cross a 4 KiB page inside the 64B loop; only `x1` can!
        // Falls straight through into Tier 3 page-budget entry `16:` with ZERO taken branch.
        "sub x1, x1, x0",
        "and x0, x0, #-64",
        "add x0, x0, #64",
        "add x1, x1, x0",
        "and x4, x1, #0xfff",
        "16:",
        "mov x6, #4032", // 4096 - 64
        "subs x6, x6, x4",
        "b.lo 71f",
        ".p2align 4",
        "20:",
        "ldr q0, [x0]",
        "ldr q4, [x1]",
        "ldr q1, [x0, #16]",
        "ldr q5, [x1, #16]",
        "ldr q2, [x0, #32]",
        "ldr q6, [x1, #32]",
        "ldr q3, [x0, #48]",
        "ldr q7, [x1, #48]",
        "cmeq v16.16b, v0.16b, v4.16b",
        "cmeq v17.16b, v1.16b, v5.16b",
        "cmeq v18.16b, v2.16b, v6.16b",
        "cmeq v19.16b, v3.16b, v7.16b",
        // `(a == b) & a` is 0 in lane `i` iff `a[i] != b[i] || a[i] == 0`.
        "and v16.16b, v16.16b, v0.16b",
        "and v17.16b, v17.16b, v1.16b",
        "and v18.16b, v18.16b, v2.16b",
        "and v19.16b, v19.16b, v3.16b",
        "umin v20.16b, v16.16b, v17.16b",
        "umin v21.16b, v18.16b, v19.16b",
        "umin v22.16b, v20.16b, v21.16b",
        "uminv b22, v22.16b",
        "fmov w3, s22",
        "cbz w3, 30f",
        "add x0, x0, #64",
        "add x1, x1, #64",
        "subs x6, x6, #64",
        "b.hs 20b",
        // Fewer than 64 bytes left before a 4 KiB page edge: step 16B, folding any `1..=15B`
        // remainder into one overlapping 16B check (`>= 64B` already verified equal & non-NUL!).
        "71:",
        "adds x6, x6, #64",
        "b.eq 15f",
        "mov x5, #0",
        "72:",
        "cmp x6, #16",
        "b.hs 73f",
        "sub x6, x6, #16",
        "add x0, x0, x6",
        "add x1, x1, x6",
        "mov x6, #16",
        "73:",
        "ldr q0, [x0]",
        "ldr q1, [x1]",
        "cmeq v2.16b, v0.16b, v1.16b",
        "cmeq v3.16b, v0.16b, #0",
        "orn v2.16b, v3.16b, v2.16b",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d2",
        "cbnz x3, 41b",
        "add x0, x0, #16",
        "add x1, x1, #16",
        "subs x6, x6, #16",
        "b.ne 72b",
        "15:",
        "and x2, x0, #0xfff",
        "and x3, x1, #0xfff",
        "cmp x2, x3",
        "csel x4, x3, x2, lo",
        "b 16b",
        // Resolve diff/NUL in 64B loop block at `(x0, x1)` (first 32B vs second 32B).
        ".p2align 4",
        "30:",
        "uminv b20, v20.16b",
        "fmov w3, s20",
        "cbz w3, 31f",
        "mov v16.16b, v18.16b",
        "mov v17.16b, v19.16b",
        "add x0, x0, #32",
        "add x1, x1, #32",
        "31:",
        "cmeq v2.16b, v16.16b, #0",
        "cmeq v6.16b, v17.16b, #0",
        "shrn v2.8b, v2.8h, #4",
        "shrn v6.8b, v6.8h, #4",
        "fmov x3, d2",
        "fmov x4, d6",
        "b 42b",
        // Tier 2 mismatch/NUL exit (`32..63B`).
        ".p2align 4",
        "11:",
        "add x0, x0, #32",
        "add x1, x1, #32",
        "shrn v2.8b, v2.8h, #4",
        "shrn v6.8b, v6.8h, #4",
        "fmov x3, d2",
        "fmov x4, d6",
        "b 42b",
        // Cold page-cross entry: `max(a & 0xfff, b & 0xfff) > 0xfc0`.
        // If `<= 0xff0` (75% of cold calls), still finish short strings in one 16B vector!
        ".p2align 4",
        "80:",
        "cmp x4, #0xff0",
        "b.hi 84f",
        "mov x5, #0",
        "ldr q0, [x0]",
        "ldr q1, [x1]",
        "cmeq v2.16b, v0.16b, v1.16b",
        "cmeq v3.16b, v0.16b, #0",
        "orn v2.16b, v3.16b, v2.16b",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d2",
        "cbnz x3, 41b",
        "add x0, x0, #16",
        "add x1, x1, #16",
        "b 1b",
        // `< 16` bytes before initial 4 KiB page edge: scalar step across edge, then re-enter `1:`.
        "84:",
        "mov x6, #4096",
        "sub x6, x6, x4",
        "85:",
        "ldrb w2, [x0], #1",
        "ldrb w3, [x1], #1",
        "cmp w2, w3",
        "ccmp w2, #0, #4, eq",
        "b.eq 86f",
        "subs x6, x6, #1",
        "b.ne 85b",
        "b 1b",
        "86:",
        "sub w0, w2, w3",
        "ret",
        kernel_section_align!(),
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strcmp(_a: *const u8, _b: *const u8) -> i32 {
    naked_asm!(
        "hint #34", // bti c
        "eor x2, x0, x1",
        "tst x2, #15",
        "b.ne 90f",
        // Equal 16B alignment: strictly 16B-aligned-only NEON loads on both pointers.
        "and x4, x0, #-16",
        "and x5, x1, #-16",
        "lsl x6, x0, #2",
        "ldr q0, [x4]",
        "ldr q1, [x5]",
        "cmeq v2.16b, v0.16b, v1.16b",
        "cmeq v3.16b, v0.16b, #0",
        "orn v2.16b, v3.16b, v2.16b",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d2",
        "lsr x3, x3, x6",
        "cbz x3, 1f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x7, x3, #2",
        "ldrb w2, [x0, x7]",
        "ldrb w3, [x1, x7]",
        "sub w0, w2, w3",
        "ret",
        ".p2align 4",
        "1:",
        "ldr q0, [x4, #16]!",
        "ldr q1, [x5, #16]!",
        "cmeq v2.16b, v0.16b, v1.16b",
        "and v2.16b, v2.16b, v0.16b",
        "uminv b3, v2.16b",
        "fmov w3, s3",
        "cbnz w3, 1b",
        "cmeq v2.16b, v2.16b, #0",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d2",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x7, x3, #2",
        "ldrb w2, [x4, x7]",
        "ldrb w3, [x5, x7]",
        "sub w0, w2, w3",
        "ret",
        // Misaligned MTE-safe byte loop: never crosses a 16B MTE granule past NUL/mismatch.
        ".p2align 4",
        "90:",
        "ldrb w2, [x0], #1",
        "ldrb w3, [x1], #1",
        "cmp w2, w3",
        "ccmp w2, #0, #4, eq",
        "b.ne 90b",
        "sub w0, w2, w3",
        "ret",
        kernel_section_align!(),
    )
}
