//! `AArch64` `memset` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with branch-entropy minimization, flat branch hierarchy, and
//! tail-first / head-last overlapping short stores (so a caller's read of `dst[0..8)` right
//! after `memset` forwards cleanly from one store on both Neoverse N3 and Apple Silicon):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - `8..=32B` (~65% of fleet calls): 0 taken branches, branchless 4x `str d0` (tail-first / head-last).
//! - `65..=128B` (P85): 1 taken branch, 4x `stp q0, q0` (tail-first / head-last).
//! - `33..=64B`: 2 taken branches, 4x `str q0` (`[end - 32]` first, the only store that can
//!   overlap `dst[0..8)`, then ascending; Neoverse N3: 64B unaligned 1.48 vs 1.77 ns head-last).
//! - `129..=192B` (P90): 3 taken branches, 6x `stp q0, q0`; `193..=256B`: 4 taken branches, 8x `stp q0, q0`.
//! - `> 256B`: exact 32B-aligned 128B/iter `stp q0, q0` loop with aligned 64B remainder + 64B
//!   tail; zero-fills instead use a runtime-checked 64B `dc zva` 256B/iter loop when
//!   `DCZID_EL0 == 4` (on Apple cores only from 16 KiB; see `dc_zva_256!`).
//! - All stores and `dc zva` blocks lie strictly within `[dst, dst + n)`, so this kernel is
//!   inherently MTE-safe.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    naked_asm!(
        "hint #34", // bti c
        "dup v0.16b, w1",
        "add x4, x0, x2",
        "cmp x2, #32",
        "b.hi 20f",
        // <= 32 bytes (~75% of all fleet calls).
        "cmp x2, #8",
        "b.cc 10f",
        // Branchless 8..=32 bytes (straddles P50 & P80 — ZERO internal branches!).
        // Keep `[x0]` last so a caller's read of `dst[0..8)` forwards cleanly from one store,
        // while keeping `[x0, x5]` separated from `[x0]` to avoid back-to-back same-address stalls.
        "sub x5, x2, #1",
        "mov x6, #8",
        "and x5, x6, x5, lsr #1", // 0 for 8..=16, 8 for 17..=32
        "sub x6, x4, x5",
        "str d0, [x0, x5]",
        "stur d0, [x6, #-8]",
        "stur d0, [x4, #-8]",
        "str d0, [x0]",
        "ret",
        ".p2align 4",
        "10:",
        "tbz w2, #2, 11f",
        // 4..=7 bytes: 2x `str s0`, tail-first / head-last.
        "stur s0, [x4, #-4]",
        "str s0, [x0]",
        "ret",
        "11:",
        "cbz x2, 12f",
        // 1..=3 bytes: 3x `strb`, tail-first / head-last.
        "lsr x5, x2, #1",
        "sturb w1, [x4, #-1]",
        "strb w1, [x0, x5]",
        "strb w1, [x0]",
        "12:",
        "ret",
        // > 32 bytes: 65..=128B (P85) fits in one 32B fetch block (8 insns, 1 taken branch!).
        ".p2align 5",
        "20:",
        "sub x5, x2, #65",
        "cmp x5, #63",
        "b.hi 25f",
        // 65..=128 bytes: 4x `stp q0, q0`, ascending tail with `[x0]` last for forwarding.
        "stp q0, q0, [x0, #32]",
        "stp q0, q0, [x4, #-64]",
        "stp q0, q0, [x4, #-32]",
        "stp q0, q0, [x0]",
        "ret",
        ".p2align 5",
        "25:",
        "cmp x2, #64",
        "b.hi 40f",
        // 33..=64 bytes: 4x `str q0`. `[x4 - 32]` is the only store that can overlap `dst[0..8)`
        // (`n < 40`), so it goes first and `[x0]` still forwards; the rest ascend.
        "stur q0, [x4, #-32]",
        "str q0, [x0]",
        "str q0, [x0, #16]",
        "stur q0, [x4, #-16]",
        "ret",
        // 129..=192 bytes: 6x `stp q0, q0` (ascending for write-combining; `[x0]` never overlaps tail).
        ".p2align 5",
        "40:",
        "cmp x2, #192",
        "b.hi 45f",
        "stp q0, q0, [x0]",
        "stp q0, q0, [x0, #32]",
        "stp q0, q0, [x0, #64]",
        "stp q0, q0, [x4, #-96]",
        "stp q0, q0, [x4, #-64]",
        "stp q0, q0, [x4, #-32]",
        "ret",
        // 193..=256 bytes: 8x `stp q0, q0`.
        ".p2align 5",
        "45:",
        "cmp x2, #256",
        "b.hi 50f",
        "stp q0, q0, [x0]",
        "stp q0, q0, [x0, #32]",
        "stp q0, q0, [x0, #64]",
        "stp q0, q0, [x0, #96]",
        "stp q0, q0, [x4, #-128]",
        "stp q0, q0, [x4, #-96]",
        "stp q0, q0, [x4, #-64]",
        "stp q0, q0, [x4, #-32]",
        "ret",
        // > 256 bytes: 32B-aligned 128B/iter `stp q0, q0`; zero-fills go to `dc_zva_256!` (`60:`),
        // which falls back here (`55:`) when `dc zva` is not used.
        ".p2align 4",
        "50:",
        "tst w1, #0xff",
        "b.eq 60f",
        "55:",
        "stp q0, q0, [x0]",
        "add x3, x0, #31",
        "and x3, x3, #-32",
        "sub x5, x4, x3",
        "sub x5, x5, #128",
        ".p2align 4",
        "51:",
        "stp q0, q0, [x3]",
        "stp q0, q0, [x3, #32]",
        "stp q0, q0, [x3, #64]",
        "stp q0, q0, [x3, #96]",
        "add x3, x3, #128",
        "subs x5, x5, #128",
        "b.hi 51b",
        "adds x5, x5, #64",
        "b.le 53f",
        "stp q0, q0, [x3]",
        "stp q0, q0, [x3, #32]",
        "53:",
        "stp q0, q0, [x4, #-64]",
        "stp q0, q0, [x4, #-32]",
        "ret",
        // Zero-fill `> 256B`: `dc zva` per `dc_zva_256!` (64B blocks; Apple size floor), else `55:`.
        ".p2align 4",
        "60:",
        dc_zva_256!(dst = "x0", end = "x4", cur = "x3", fallback = "55b"),
        kernel_section_align!(),
    )
}
