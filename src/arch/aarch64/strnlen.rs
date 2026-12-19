//! `AArch64` `strnlen` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with single `ldr q` loads (avoiding the Apple Silicon 4 KiB
//! page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - Default mode:
//!   - `maxlen == 0` returns `0` immediately without dereferencing `s`.
//!   - Tier 1 (`0..31B`, ~75-80% of fleet): one-shot unaligned 32B NEON scan with branchless
//!     `min(nul_idx, maxlen)` clamp and zero internal branch between `0..15` and `16..31`.
//!   - Tier 2 (`32..63B` P85): unaligned 32B NEON fast path (already verified page-safe!).
//!   - Tier 3 (`>= 64B`): cache-line-aligned 64B/iter NEON `ldr q` + `umin`/`uminv` loop
//!     (`64 | 4096`, strictly page-safe).
//! - `mte-safe` feature: restricts every load to a single 16B-aligned `ldr q` and stops as
//!   soon as NUL or `maxlen` is reached without loading the next 16B granule.

use core::arch::naked_asm;

#[cfg(not(feature = "mte-safe"))]
#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strnlen(_s: *const u8, _maxlen: usize) -> usize {
    naked_asm!(
        "hint #34", // bti c
        "cbz x1, 19f",
        "and x2, x0, #0xfff",
        "cmp x2, #0xfc0",
        "b.hi 80f",
        // Tier 1: one-shot 32B unaligned NEON scan covering ALL 0..31B (~75-80% of fleet).
        "ldr q0, [x0]",
        "ldr q1, [x0, #16]",
        "cmeq v2.16b, v0.16b, #0",
        "cmeq v3.16b, v1.16b, #0",
        "shrn v2.8b, v2.8h, #4",
        "shrn v3.8b, v3.8h, #4",
        // Both syndromes to GPRs once; the "any NUL" test is a GPR `orr` (see `strlen`).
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
        "cmp x0, x1",
        "csel x0, x0, x1, lo",
        "ret",
        // Tier 2: bytes 32..63 (already verified page-safe by `0xfc0` check!).
        ".p2align 4",
        "10:",
        "cmp x1, #32",
        "b.ls 19f",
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
        "cmp x0, x1",
        "csel x0, x0, x1, lo",
        "ret",
        // Tier 3: >= 64 bytes — 64B-aligned 64B/iter NEON `ldr q` + `umin`/`uminv` loop.
        // Loop placement (`apple_else!`): Apple keeps the 16B-aligned loop start; elsewhere `20:` is
        // 32B-aligned (padding after a `ret`, never executed) so the 6-instruction preheader puts
        // `21:` at 24 mod 32 with no executed padding. That splits the loop's `cbz` and `b.hi` into
        // different 32B fetch windows: on Neoverse N3 a start at 0 mod 32 (both branches in one
        // window) measured 75.8 ns vs 66.3 ns for 4096B. `tests::loop_placement` checks the
        // assembled offset (an assemble-time `.if` on `21b - 20b` is not portable: it fails with
        // `codegen-units > 1` and LTO builds).
        apple_else!(".p2align 4", ".p2align 5"),
        "20:",
        "cmp x1, #64",
        "b.ls 19f",
        "and x2, x0, #-64",
        "add x2, x2, #64", // strictly inside `[x0 + 1 .. x0 + 64]`
        "add x8, x0, x1",
        "sub x9, x8, x2", // remaining budget `>= 1` (exact mod 2^64 even for `usize::MAX`)
        apple_else!(".p2align 4", ""),
        "21:",
        "ldr q0, [x2]",
        "ldr q1, [x2, #16]",
        "ldr q2, [x2, #32]",
        "ldr q3, [x2, #48]",
        "umin v4.16b, v0.16b, v1.16b",
        "umin v5.16b, v2.16b, v3.16b",
        "umin v6.16b, v4.16b, v5.16b",
        "uminv b6, v6.16b",
        "fmov w3, s6",
        "cbz w3, 22f",
        "add x2, x2, #64",
        "subs x9, x9, #64",
        "b.hi 21b",
        "19:",
        "mov x0, x1",
        "ret",
        // Tight 64B exit: pick half (0..31 vs 32..63), resolve in ONE pair, clamp to `maxlen` (`x1`).
        "22:",
        "sub x0, x2, x0",
        "uminv b4, v4.16b",
        "fmov w3, s4",
        "cbz w3, 23f",
        "mov v0.16b, v2.16b",
        "mov v1.16b, v3.16b",
        "add x0, x0, #32",
        "23:",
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
        "24:",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        "cmp x0, x1",
        "csel x0, x0, x1, lo",
        "ret",
        // Cold page-cross path: `(s & 0xfff) > 0xfc0` (`maxlen >= 1`).
        ".p2align 4",
        "80:",
        "and x2, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q0, [x2]",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "lsr x3, x3, x4",
        "cbz x3, 81f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x0, x3, #2",
        "cmp x0, x1",
        "csel x0, x0, x1, lo",
        "ret",
        "81:",
        "add x2, x2, #16",
        "sub x5, x2, x0", // bytes scanned in first granule (1..=16)
        "subs x9, x1, x5",
        "b.ls 19b",
        "82:",
        "tst x2, #63",
        "b.eq 21b",
        "ldr q0, [x2]",
        "uminv b1, v0.16b",
        "fmov w3, s1",
        "cbz w3, 83f",
        "add x2, x2, #16",
        "subs x9, x9, #16",
        "b.hi 82b",
        "b 19b",
        "83:",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "sub x0, x2, x0",
        "b 24b",
        kernel_section_align!(),
    )
}

#[cfg(feature = "mte-safe")]
#[must_use]
#[unsafe(naked)]
pub unsafe extern "C" fn strnlen(_s: *const u8, _maxlen: usize) -> usize {
    naked_asm!(
        "hint #34", // bti c
        "cbz x1, 4f",
        "and x2, x0, #-16",
        "lsl x4, x0, #2",
        "ldr q0, [x2]",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "lsr x3, x3, x4",
        "cbz x3, 1f",
        "rbit x3, x3",
        "clz x3, x3",
        "lsr x0, x3, #2",
        "cmp x0, x1",
        "csel x0, x0, x1, lo",
        "ret",
        "1:",
        "add x2, x2, #16",
        "sub x5, x2, x0",
        "subs x9, x1, x5",
        "b.ls 4f",
        ".p2align 4",
        "2:",
        "ldr q0, [x2]",
        "uminv b1, v0.16b",
        "fmov w3, s1",
        "cbz w3, 5f",
        "add x2, x2, #16",
        "subs x9, x9, #16",
        "b.hi 2b",
        "4:",
        "mov x0, x1",
        "ret",
        "5:",
        "cmeq v0.16b, v0.16b, #0",
        "shrn v0.8b, v0.8h, #4",
        "fmov x3, d0",
        "sub x0, x2, x0",
        "rbit x3, x3",
        "clz x3, x3",
        "add x0, x0, x3, lsr #2",
        "cmp x0, x1",
        "csel x0, x0, x1, lo",
        "ret",
        kernel_section_align!(),
    )
}

#[cfg(all(test, not(feature = "mte-safe"), not(target_vendor = "apple")))]
mod tests {
    /// The non-Apple Tier 3 loop must start at 24 mod 32 (see the `20:` comment above); its first
    /// instruction, `ldr q0, [x2]`, is the first such word after the entry.
    #[test]
    fn loop_placement() {
        const LDR_Q0_X2: u32 = 0x3dc0_0040;
        let entry = super::strnlen as unsafe extern "C" fn(*const u8, usize) -> usize as usize;
        let at = (0..0x200)
            .step_by(4)
            .map(|off| entry + off)
            .find(|&a| unsafe { core::ptr::read_volatile(a as *const u32) } == LDR_Q0_X2)
            .expect("strnlen Tier 3 loop (`ldr q0, [x2]`) not found");
        assert_eq!(at % 32, 24, "strnlen Tier 3 loop at {:#x} (entry {entry:#x})", at - entry);
    }
}
