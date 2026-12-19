//! `AArch64` `memmem` tuned for P50..P90 fleet distributions and large scans.
//!
//! Uses `#[unsafe(naked)]` with single `ldr q` loads (zero `ldp q` Apple Silicon cliff)
//! and strictly in-bounds reads (`[haystack, haystack + hlen)`, inherently MTE-safe):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - `nlen == 0` returns `haystack` immediately; `hlen < nlen` returns null; `nlen == 1`
//!   tail-calls [`super::memchr`].
//! - `nlen >= 2`:
//!   - `1 <= rem <= 7` (`rem = hlen - nlen + 1`): fused 2-byte `ccmp` scalar prefilter.
//!   - `8 <= rem <= 15`: 1-shot parallel 2x8B NEON prefilter (`d0..d3`).
//!   - `rem >= 16`: 32B/iter NEON first+last byte SIMD prefilter (`cmeq` + `and` + `orr` +
//!     `addp`) with parallel 2x16B / 16B tail, shared inline verification (`2B..=32B`
//!     branchless, `> 32B` NEON `eor` + `umaxp`), and an amortized anti-quadratic debt pointer
//!     (`orig_hay - 4096`) that tail-calls [`crate::twoway::memmem_twoway`] for $O(n + m)$
//!     worst-case behavior without false fallbacks on multi-MiB benign haystacks.

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memmem(
    _haystack: *const u8,
    _hlen: usize,
    _needle: *const u8,
    _nlen: usize,
) -> *const u8 {
    naked_asm!(
        "hint #34", // bti c
        "cbz x3, 99f",
        "cmp x1, x3",
        "b.cc 98f",
        "cmp x3, #1",
        "b.ne 1f",
        // `nlen == 1`: tail-call `memchr(haystack, needle[0], hlen)`.
        "mov x4, x1",
        "ldrb w1, [x2]",
        "mov x2, x4",
        "b {memchr}",
        "1:",
        // `nlen >= 2`, `hlen >= nlen`.
        "sub x4, x3, #1",     // span = nlen - 1 (>= 1)
        "sub x5, x1, x4",     // rem = hlen - nlen + 1 (>= 1)
        "ldrb w6, [x2]",      // first = needle[0]
        "ldrb w7, [x2, x4]",  // last = needle[span]
        "sub x15, x0, #{slack}", // amortized anti-quadratic debt pointer (4 KiB initial slack)
        "sub x15, x15, x3",      // + nlen: a single near-match verify (`<= nlen`) never hands off
        "add x14, x0, x5",    // cand_end = haystack + rem (`cand_end + span == haystack + hlen`)
        "cmp x5, #16",
        "b.cs 15f",
        "cmp x5, #8",
        "b.cs 14f",
        // Tiny candidate range (`1 <= rem <= 7`): fused 2-byte scalar prefilter sharing `325:`.
        "mov x1, x5",
        ".p2align 4",
        "10:",
        "ldrb w8, [x0]",
        "ldrb w9, [x0, x4]",
        "cmp w8, w6",
        "ccmp w9, w7, #0, eq",
        "b.eq 12f",
        "11:",
        "add x0, x0, #1",
        "subs x1, x1, #1",
        "b.ne 10b",
        "98:",
        "mov x0, #0",
        "99:",
        "ret",
        "12:",
        "mov x17, x0",
        "mov x10, #0",
        "mov x11, #0",
        "mov x16, #1",        // resume mode 1 -> 11b
        "b 325f",
        // === 8B NEON prefilter for `8 <= rem <= 15` (strictly in-bounds, 2 overlapping 8B checks) ===
        ".p2align 4",
        "14:",
        "dup v16.16b, w6",
        "dup v17.16b, w7",
        "sub x13, x14, #8",   // last_8 = cand_end - 8
        "ldr d0, [x0]",
        "ldr d2, [x0, x4]",
        "ldr d1, [x13]",
        "ldr d3, [x13, x4]",
        "cmeq v0.8b, v0.8b, v16.8b",
        "cmeq v2.8b, v2.8b, v17.8b",
        "cmeq v1.8b, v1.8b, v16.8b",
        "cmeq v3.8b, v3.8b, v17.8b",
        "and v0.8b, v0.8b, v2.8b",
        "and v1.8b, v1.8b, v3.8b",
        "orr v4.8b, v0.8b, v1.8b",
        "fmov x9, d4",
        "cbz x9, 98b",
        "mov x1, x13",        // second-window base
        "mov x16, #2",        // resume mode 2 -> return NULL
        "b 305f",
        // === NEON 2-byte SIMD prefilter (`rem >= 16`) ===
        ".p2align 4",
        "15:",
        "dup v16.16b, w6",
        "dup v17.16b, w7",
        "cmp x5, #32",
        "b.cc 251f",
        "sub x13, x14, #32",  // limit32 = cand_end - 32
        // Main 32B/iter NEON prefilter loop (`[x0..x0+32)` and `[x0+span..x0+span+32)` strictly in-bounds).
        ".p2align 4",
        "20:",
        "ldr q0, [x0]",
        "ldr q1, [x0, #16]",
        "add x8, x0, x4",
        "ldr q2, [x8]",
        "ldr q3, [x8, #16]",
        "cmeq v0.16b, v0.16b, v16.16b",
        "cmeq v2.16b, v2.16b, v17.16b",
        "cmeq v1.16b, v1.16b, v16.16b",
        "cmeq v3.16b, v3.16b, v17.16b",
        "and v0.16b, v0.16b, v2.16b",
        "and v1.16b, v1.16b, v3.16b",
        "orr v4.16b, v0.16b, v1.16b",
        "addp d4, v4.2d",
        "fmov x9, d4",
        "cbnz x9, 30f",
        "21:",
        "add x0, x0, #32",
        "cmp x0, x13",
        "b.ls 20b",
        // Remaining `0..=31` candidates (`x0 <= cand_end`, `rem >= 16` so `cand_end - 16 >= orig_h`).
        ".p2align 4",
        "25:",
        "cmp x0, x14",
        "b.cs 98b",
        "251:",
        "sub x13, x14, #16",  // last_16 = cand_end - 16
        "cmp x0, x13",
        "b.cs 27f",
        // `17..=31` remaining: one parallel 2x16B NEON prefilter at `x0` and `cand_end - 16`.
        "ldr q0, [x0]",
        "ldr q2, [x0, x4]",
        "ldr q1, [x13]",
        "ldr q3, [x13, x4]",
        "cmeq v0.16b, v0.16b, v16.16b",
        "cmeq v2.16b, v2.16b, v17.16b",
        "cmeq v1.16b, v1.16b, v16.16b",
        "cmeq v3.16b, v3.16b, v17.16b",
        "and v0.16b, v0.16b, v2.16b",
        "and v1.16b, v1.16b, v3.16b",
        "orr v4.16b, v0.16b, v1.16b",
        "addp d4, v4.2d",
        "fmov x9, d4",
        "cbz x9, 98b",
        "mov x1, x13",        // second-window base
        "mov x16, #2",        // resume mode 2 -> return NULL
        "b 305f",
        "27:",
        "ldr q0, [x13]",
        "ldr q2, [x13, x4]",
        "cmeq v0.16b, v0.16b, v16.16b",
        "cmeq v2.16b, v2.16b, v17.16b",
        "and v0.16b, v0.16b, v2.16b",
        "shrn v0.8b, v0.8h, #4",
        "fmov x10, d0",
        "cbz x10, 98b",
        "mov x0, x13",        // keep `x0` valid for `90:` Two-Way tail
        "mov x12, x13",
        "mov x11, #0",
        "mov x16, #2",
        "b 32f",
        // Candidate(s) found inside 2-window NEON block (`v0` at `x0`, `v1` at `x1`).
        ".p2align 4",
        "30:",
        "add x1, x0, #16",
        "mov x16, #0",        // resume mode 0 -> jump to 21b after draining x10 & x11
        "305:",
        "shrn v0.8b, v0.8h, #4",
        "shrn v1.8b, v1.8h, #4",
        "fmov x10, d0",
        "fmov x11, d1",
        "cmp x10, #0",
        "csel x12, x1, x0, eq",
        "csel x10, x11, x10, eq",
        "csel x11, xzr, x11, eq",
        // Drain set nibbles in `x10` relative to base `x12`.
        "32:",
        "rbit x8, x10",
        "clz x8, x8",         // bitpos = 4 * idx (0, 4, ..., 60)
        "mov x9, #0xf",
        "lsl x9, x9, x8",
        "bic x10, x10, x9",   // clear this nibble
        "add x17, x12, x8, lsr #2", // candidate pointer
        "325:",
        "cmp x3, #2",
        "b.eq 39f",
        "cmp x3, #4",
        "b.cs 33f",
        // `nlen == 3`.
        "ldrb w8, [x17, #1]",
        "ldrb w9, [x2, #1]",
        "cmp w8, w9",
        "b.eq 39f",
        "b 37f",
        "33:",
        "cmp x3, #8",
        "b.hi 34f",
        // `4 <= nlen <= 8`.
        "sub x8, x3, #4",
        "ldr w5, [x17]",
        "ldr w9, [x2]",
        "eor w5, w5, w9",
        "ldr w9, [x17, x8]",
        "ldr w8, [x2, x8]",
        "eor w9, w9, w8",
        "orr w5, w5, w9",
        "cbz w5, 39f",
        "b 37f",
        "34:",
        "cmp x3, #16",
        "b.hi 35f",
        // `9 <= nlen <= 16`.
        "sub x8, x3, #8",
        "ldr x5, [x17]",
        "ldr x9, [x2]",
        "eor x5, x5, x9",
        "ldr x9, [x17, x8]",
        "ldr x8, [x2, x8]",
        "eor x9, x9, x8",
        "orr x5, x5, x9",
        "cbz x5, 39f",
        "b 37f",
        "35:",
        "cmp x3, #32",
        "b.hi 36f",
        // `17 <= nlen <= 32` (`umaxp` avoids modulo-2^64 `addp` wrap on raw `eor` bytes!).
        "sub x8, x3, #16",
        "ldr q4, [x17]",
        "ldr q5, [x2]",
        "ldr q6, [x17, x8]",
        "ldr q7, [x2, x8]",
        "eor v4.16b, v4.16b, v5.16b",
        "eor v6.16b, v6.16b, v7.16b",
        "orr v4.16b, v4.16b, v6.16b",
        "umaxp v4.16b, v4.16b, v4.16b",
        "fmov x5, d4",
        "cbz x5, 39f",
        "b 37f",
        "36:",
        // `nlen > 32`: 16B NEON loop + final overlapping 16B tail.
        "mov x8, #0",
        "sub x9, x3, #16",
        "361:",
        "ldr q4, [x17, x8]",
        "ldr q5, [x2, x8]",
        "eor v4.16b, v4.16b, v5.16b",
        "umaxp v4.16b, v4.16b, v4.16b",
        "fmov x5, d4",
        "cbnz x5, 365f",
        "add x8, x8, #16",
        "cmp x8, x9",
        "b.cc 361b",
        "ldr q4, [x17, x9]",
        "ldr q5, [x2, x9]",
        "eor v4.16b, v4.16b, v5.16b",
        "umaxp v4.16b, v4.16b, v4.16b",
        "fmov x5, d4",
        "cbz x5, 39f",
        // False positive: charge `{charge}` (`DEBT_CHARGE`) per candidate and check, then add the
        // mismatch depth of a long verify after the check, so one deep near-match never hands off.
        "365:",
        "add x15, x15, #{charge}",
        "cmp x0, x15",
        "b.mi 90f",
        "add x15, x15, x8",
        "b 371f",
        "37:",
        "add x15, x15, #{charge}",
        "cmp x0, x15",
        "b.mi 90f",
        "371:",
        "cbnz x10, 32b",
        "cbz x11, 38f",
        "mov x10, x11",
        "mov x11, #0",
        "mov x12, x1",
        "b 32b",
        "38:",
        "cbz x16, 21b",
        "cmp x16, #1",
        "b.eq 11b",
        "mov x0, #0",
        "ret",
        "39:",
        "mov x0, x17",
        "ret",
        // Debt caught up with the scan (adversarial periodic haystack): tail-call Two-Way from `x0`.
        ".p2align 4",
        "90:",
        "add x1, x14, x4", // orig_h + orig_hlen
        "sub x1, x1, x0",  // remaining hlen from `x0`
        "b {twoway}",
        kernel_section_align!(),
        memchr = sym super::memchr,
        twoway = sym crate::twoway::memmem_twoway,
        slack = const crate::twoway::DEBT_SLACK,
        charge = const crate::twoway::DEBT_CHARGE,
    )
}
