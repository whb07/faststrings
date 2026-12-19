//! `AArch64` `strchrnul` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `cmeq` + `cmhs` (computing `(byte == c) || (byte == 0)` in
//! 2 NEON ops with no `bit #0x33` needed) and single `ldr q` loads (avoiding the Apple Silicon
//! 4 KiB page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - Tier 1 (`0..31B`, ~75-80% of fleet): one-shot unaligned 32B NEON scan (`cmeq` + `cmhs`).
//!   - Tier 2 (`32..63B` P85): unaligned 32B NEON fast path falling straight into Tier 3.
//!   - Tier 3 (`>= 64B`): cache-line-aligned 64B/iter NEON `eor` + `umin`/`uminv` loop
//!     (avoids compare-pipe saturation on 64B/iter scans) with direct first-half exit.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned `ldr q` and checks for
//!   match or NUL in each 16B granule before loading the next granule.

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strchrnul(_s: *const u8, _c: i32) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "dup v0.16b, w1",
        "and x2, x0, #0xfff",
        "cmp x2, #0xfc0",
        "b.hi 80f",
        // Tier 1: one-shot 32B unaligned NEON scan covering ALL 0..31B (~75-80% of fleet).
        // `cmhs(cmeq(b, c), b)` is 0xFF iff `(b == c) || (b == 0)`!
        "ldr q1, [x0]",
        "ldr q2, [x0, #16]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "cmeq v4.16b, v2.16b, v0.16b",
        "cmhs v2.16b, v4.16b, v2.16b",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "orr v5.8b, v1.8b, v2.8b",
        "fmov x2, d5",
        "cbz x2, 10f",
        "fmov x3, d1",
        "fmov x4, d2",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "add x5, x0, #16",
        "csel x0, x5, x0, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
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
        "orr v5.16b, v1.16b, v2.16b",
        "addp d5, v5.2d",
        "fmov x2, d5",
        "cbnz x2, 11f",
        // Tier 3: 64+ bytes — falls straight through with ZERO taken branch!
        "and x2, x0, #-64",
        "add x2, x2, #64",
        ".p2align 4",
        "21:",
        "ldr q1, [x2]",
        "ldr q2, [x2, #16]",
        "ldr q3, [x2, #32]",
        "ldr q4, [x2, #48]",
        "eor v5.16b, v1.16b, v0.16b",
        "eor v6.16b, v2.16b, v0.16b",
        "eor v16.16b, v3.16b, v0.16b",
        "eor v17.16b, v4.16b, v0.16b",
        "umin v1.16b, v1.16b, v5.16b",
        "umin v2.16b, v2.16b, v6.16b",
        "umin v3.16b, v3.16b, v16.16b",
        "umin v4.16b, v4.16b, v17.16b",
        "umin v18.16b, v1.16b, v2.16b",
        "umin v19.16b, v3.16b, v4.16b",
        "umin v20.16b, v18.16b, v19.16b",
        "uminv b20, v20.16b",
        "fmov w3, s20",
        "add x2, x2, #64",
        "cbnz w3, 21b",
        // Tight 64B exit: resolve first 32B directly (avoids a second `uminv` -> `fmov` stall!).
        "sub x2, x2, #64",
        "cmeq v1.16b, v1.16b, #0",
        "cmeq v2.16b, v2.16b, #0",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "fmov x3, d1",
        "fmov x4, d2",
        "orr x5, x3, x4",
        "cbnz x5, 23f",
        "cmeq v1.16b, v3.16b, #0",
        "cmeq v2.16b, v4.16b, #0",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "add x2, x2, #32",
        "fmov x3, d1",
        "fmov x4, d2",
        "23:",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "add x5, x2, #16",
        "csel x0, x5, x2, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        "ret",
        // Tier 2 hit/NUL (`32..63B`).
        ".p2align 4",
        "11:",
        "shrn v1.8b, v1.8h, #4",
        "shrn v2.8b, v2.8h, #4",
        "add x2, x0, #32",
        "fmov x3, d1",
        "fmov x4, d2",
        "b 23b",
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
        "ret",
        "81:",
        "add x2, x2, #16",
        "tst x2, #63",
        "b.eq 21b",
        "ldr q1, [x2]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "addp d4, v1.2d",
        "fmov x3, d4",
        "cbz x3, 81b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x2, x3, lsr #2",
        "ret",
        kernel_section_align!(),
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strchrnul(_s: *const u8, _c: i32) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "dup v0.16b, w1",
        "and x2, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q1, [x2]",
        "cmeq v3.16b, v1.16b, v0.16b",
        "cmhs v1.16b, v3.16b, v1.16b",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "lsr x3, x3, x4",
        "cbz x3, 1f",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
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
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d1",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x2, x3, lsr #2",
        "ret",
        kernel_section_align!(),
    )
}
