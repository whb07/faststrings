//! `AArch64` `strlen` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` for zero stack frame, zero trampoline, and single `ldr q` loads
//! (avoiding the Apple Silicon 4 KiB page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - One-shot unaligned 32B NEON scan covers ALL `0..31B` (~75-80% of fleet calls)
//!     with zero internal branch between `0..15` and `16..31`.
//!   - Unaligned `32..63B` NEON fast path covers P85 without entering the loop.
//!   - Cache-line-aligned 64B/iter NEON `ldr q` + `umin` tree + `uminv` loop.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned `ldr q` and checks for
//!   NUL in each 16B granule before loading the next granule.

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strlen(_s: *const u8) -> usize {
    naked_asm!(
        "hint #34", // bti c
        "and x2, x0, #0xfff",
        "cmp x2, #0xfc0",
        "b.hi 80f",
        // Tier 1: One-shot 32-byte unaligned NEON scan covering ALL 0..31B (~75-80% of fleet)
        // with ZERO internal branches between 0..15 and 16..31.
        "ldr q0, [x0]",
        "ldr q1, [x0, #16]",
        "cmeq v2.16b, v0.16b, #0",
        "cmeq v3.16b, v1.16b, #0",
        "shrn v2.8b, v2.8h, #4",
        "shrn v3.8b, v3.8h, #4",
        // Both syndromes go to GPRs once; the "any NUL in 32B" test is a GPR `orr` (N3 has two
        // vector pipes, so a vector `orr` + extra `fmov` cost more than the scalar test).
        "fmov x3, d2",
        "fmov x4, d3",
        "orr x2, x3, x4",
        "cbz x2, 10f",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "mov x5, #16",
        "csel x5, x5, xzr, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x5, x3, lsr #2",
        "ret",
        // Tier 2: bytes 32..63 (P85 single cache line) — already verified page-safe!
        ".p2align 4",
        "10:",
        "ldr q0, [x0, #32]",
        "ldr q1, [x0, #48]",
        "umin v2.16b, v0.16b, v1.16b",
        "uminv b2, v2.16b",
        "fmov w3, s2",
        "cbnz w3, 20f",
        "cmeq v0.16b, v0.16b, #0",
        "cmeq v1.16b, v1.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d0",
        "fmov x4, d1",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "mov x5, #48",
        "mov x6, #32",
        "csel x5, x5, x6, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x5, x3, lsr #2",
        "ret",
        // Tier 3: 64+ bytes — cache-line-aligned 64B/iter NEON `ldr q` + `umin`/`uminv` loop.
        ".p2align 4",
        "20:",
        "and x1, x0, #-64",
        "add x1, x1, #64",
        ".p2align 4",
        "21:",
        "ldr q0, [x1]",
        "ldr q1, [x1, #16]",
        "ldr q2, [x1, #32]",
        "ldr q3, [x1, #48]",
        "umin v4.16b, v0.16b, v1.16b",
        "umin v5.16b, v2.16b, v3.16b",
        "umin v6.16b, v4.16b, v5.16b",
        "uminv b6, v6.16b",
        "fmov w3, s6",
        "add x1, x1, #64",
        "cbnz w3, 21b",
        // Tight 64B exit: pick half (0..31 vs 32..63), then resolve in ONE pair of `cmeq`+`shrn`!
        "sub x1, x1, #64",
        "sub x0, x1, x0",
        "uminv b4, v4.16b",
        "fmov w3, s4",
        "cbz w3, 22f",
        "mov v0.16b, v2.16b",
        "mov v1.16b, v3.16b",
        "add x0, x0, #32",
        "22:",
        "cmeq v0.16b, v0.16b, #0",
        "cmeq v1.16b, v1.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "shrn v1.8b, v1.8h, #4",
        "fmov x3, d0",
        "fmov x4, d1",
        "cmp x3, #0",
        "csel x3, x4, x3, eq",
        "add x5, x0, #16",
        "csel x0, x5, x0, eq",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfc0`.
        // Aligned 16B loads never cross a 4KB page boundary.
        ".p2align 4",
        "80:",
        "and x1, x0, #-16",
        "lsl x4, x0, #2", // (s & 15) * 4 mod 64 (arm64 lsr uses low 6 bits!)
        "ldr q0, [x1]",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "lsr x3, x3, x4",
        "cbz x3, 81f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x0, x3, #2",
        "ret",
        "81:",
        "add x1, x1, #16",
        "tst x1, #63",
        "b.eq 21b",
        "ldr q0, [x1]",
        "uminv b1, v0.16b",
        "fmov w3, s1",
        "cbnz w3, 81b",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "sub x0, x1, x0",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        "ret",
        kernel_section_align!(),
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strlen(_s: *const u8) -> usize {
    naked_asm!(
        "hint #34", // bti c
        "and x1, x0, #-16",
        "lsl x4, x0, #2", // (s & 15) * 4 mod 64
        "ldr q0, [x1]",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "lsr x3, x3, x4",
        "cbz x3, 1f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x0, x3, #2",
        "ret",
        ".p2align 4",
        "1:",
        "add x1, x1, #16",
        "ldr q0, [x1]",
        "uminv b1, v0.16b",
        "fmov w3, s1",
        "cbnz w3, 1b",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "sub x0, x1, x0",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        "ret",
        kernel_section_align!(),
    )
}
