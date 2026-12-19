//! `AArch64` `memmove` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with zero `ldp q` loads (avoiding the Apple Silicon 4 KiB
//! page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - `0..=256B` (~90% of fleet calls): loads ALL source bytes into caller-saved registers
//!   (`x9..x11`, `v0..v7`, `v16..v23`) BEFORE issuing any store — 100% overlap-safe with
//!   ZERO direction/overlap branch!
//! - `> 256B`: unsigned `(dst - src) < n` overlap check selects either an aligned 128B/iter
//!   forward loop or an aligned 128B/iter backward loop, pre-loading the opposite 64B end
//!   (`v24..v27`) and optional unaligned edge (`v20..v21`) before writing any byte, plus an
//!   optional 64B tail/head step for exact 0-waste aligned copies. Per `apple_else!` (same
//!   measurements as `memcpy`), the loops align the destination to 32B on Apple cores (32B edge
//!   `v20..v21`) and the source to 16B elsewhere (16B edge `v20`; Neoverse N3: destination
//!   alignment measured 11-25% slower on 0.5-4 KiB overlapping moves).
//! - All loads and stores lie strictly within `[src, src + n)` and `[dst, dst + n)`,
//!   so this kernel is inherently MTE-safe.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memmove(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
    naked_asm!(
        "hint #34", // bti c
        "cmp x2, #32",
        "b.hi 20f",
        // <= 32 bytes (~75% of all fleet calls) — all loads precede all stores!
        "cmp x2, #16",
        "b.cc 10f",
        // 16..=32 bytes (P80 SSO): 2x `ldr q` + 2x `str q`, ZERO taken branches!
        "sub x4, x2, #16",
        "ldr q0, [x1]",
        "ldr q1, [x1, x4]",
        "str q0, [x0]",
        "str q1, [x0, x4]",
        "ret",
        ".p2align 4",
        "10:",
        "tbz w2, #3, 11f",
        // 8..=15 bytes (P50 heart): 2x `ldr x` + 2x `str x`.
        "sub x4, x2, #8",
        "ldr x9, [x1]",
        "ldr x10, [x1, x4]",
        "str x9, [x0]",
        "str x10, [x0, x4]",
        "ret",
        "11:",
        "tbz w2, #2, 12f",
        "sub x4, x2, #4",
        "ldr w9, [x1]",
        "ldr w10, [x1, x4]",
        "str w9, [x0]",
        "str w10, [x0, x4]",
        "ret",
        "12:",
        "cbz x2, 13f",
        "lsr x6, x2, #1",
        "sub x4, x2, #1",
        "ldrb w9, [x1]",
        "ldrb w10, [x1, x6]",
        "ldrb w11, [x1, x4]",
        "strb w9, [x0]",
        "strb w10, [x0, x6]",
        "strb w11, [x0, x4]",
        "13:",
        "ret",
        // > 32 bytes: `33..=128B` loads all vectors before any store (zero overlap branch!).
        ".p2align 4",
        "20:",
        "add x4, x1, x2",
        "add x5, x0, x2",
        "cmp x2, #128",
        "b.hi 40f",
        "ldr q0, [x1]",
        "ldr q1, [x1, #16]",
        "ldur q2, [x4, #-32]",
        "ldur q3, [x4, #-16]",
        "cmp x2, #64",
        "b.hi 30f",
        "stp q0, q1, [x0]",
        "stp q2, q3, [x5, #-32]",
        "ret",
        // 65..=128 bytes (P85): load middle vectors before ANY store (overlap-safe!).
        "30:",
        "ldr q4, [x1, #32]",
        "ldr q5, [x1, #48]",
        "cmp x2, #96",
        "b.ls 31f",
        "ldur q6, [x4, #-64]",
        "ldur q7, [x4, #-48]",
        "stp q6, q7, [x5, #-64]",
        "31:",
        "stp q0, q1, [x0]",
        "stp q4, q5, [x0, #32]",
        "stp q2, q3, [x5, #-32]",
        "ret",
        // > 128 bytes: `129..=256B` (P90) loads ALL vectors into `v0..v7` + `v16..v23` before
        // ANY store (zero overlap branch all the way through 256B!).
        ".p2align 4",
        "40:",
        "cmp x2, #256",
        "b.hi 50f",
        "ldr q0, [x1]",
        "ldr q1, [x1, #16]",
        "ldr q2, [x1, #32]",
        "ldr q3, [x1, #48]",
        "ldr q4, [x1, #64]",
        "ldr q5, [x1, #80]",
        "ldr q6, [x1, #96]",
        "ldr q7, [x1, #112]",
        "ldur q16, [x4, #-64]",
        "ldur q17, [x4, #-48]",
        "ldur q18, [x4, #-32]",
        "ldur q19, [x4, #-16]",
        "cmp x2, #192",
        "b.ls 45f",
        "ldur q20, [x4, #-128]",
        "ldur q21, [x4, #-112]",
        "ldur q22, [x4, #-96]",
        "ldur q23, [x4, #-80]",
        "stp q20, q21, [x5, #-128]",
        "stp q22, q23, [x5, #-96]",
        "45:",
        "stp q0, q1, [x0]",
        "stp q2, q3, [x0, #32]",
        "stp q4, q5, [x0, #64]",
        "stp q6, q7, [x0, #96]",
        "stp q16, q17, [x5, #-64]",
        "stp q18, q19, [x5, #-32]",
        "ret",
        // > 256 bytes: check unsigned `(dst - src) < n` -> backward copy when overlapping `dst >= src`.
        ".p2align 4",
        "50:",
        "sub x6, x0, x1",
        "cmp x6, x2",
        "b.lo 60f",
        // Forward copy (`dst < src` or disjoint): pre-load 64B tail (`q24..q27`) and, if `dst`
        // (Apple) / `src` (elsewhere) is not aligned, the 32B (`q20..q21`) / 16B (`q20`) head before
        // any store so overlapping `dst < src` never clobbers unread bytes.
        "ldur q24, [x4, #-64]",
        "ldur q25, [x4, #-48]",
        "ldur q26, [x4, #-32]",
        "ldur q27, [x4, #-16]",
        // adv = (32 - (dst & 31)) & 31 in 0..=31 (Apple) or (16 - (src & 15)) & 15 in 0..=15.
        apple_else!("neg x10, x0", "neg x10, x1"),
        apple_else!("and x10, x10, #31", "and x10, x10, #15"),
        "add x8, x0, x10", // d_cur = dst + adv (32B aligned on Apple)
        "add x7, x1, x10", // s_cur = src + adv (16B aligned elsewhere)
        "sub x9, x2, x10", // rem = n - adv >= 226 > 128
        "cbz x10, 51f",
        "ldr q20, [x1]",
        apple_else!("ldr q21, [x1, #16]", ""),
        "51:",
        "sub x9, x9, #128",
        ".p2align 4",
        "52:",
        "ldr q0, [x7]",
        "ldr q1, [x7, #16]",
        "ldr q2, [x7, #32]",
        "ldr q3, [x7, #48]",
        "stp q0, q1, [x8]",
        "stp q2, q3, [x8, #32]",
        "ldr q4, [x7, #64]",
        "ldr q5, [x7, #80]",
        "ldr q6, [x7, #96]",
        "ldr q7, [x7, #112]",
        "stp q4, q5, [x8, #64]",
        "stp q6, q7, [x8, #96]",
        "add x7, x7, #128",
        "add x8, x8, #128",
        "subs x9, x9, #128",
        "b.hi 52b",
        "adds x9, x9, #64", // > 0 iff 65..=128 bytes remain in `[x8 .. x5)`
        "b.le 54f",
        "ldr q0, [x7]",
        "ldr q1, [x7, #16]",
        "ldr q2, [x7, #32]",
        "ldr q3, [x7, #48]",
        "stp q0, q1, [x8]",
        "stp q2, q3, [x8, #32]",
        "54:",
        "stp q24, q25, [x5, #-64]",
        "stp q26, q27, [x5, #-32]",
        "cbz x10, 59f",
        apple_else!("stp q20, q21, [x0]", "str q20, [x0]"),
        "59:",
        "ret",
        // Backward copy (`src <= dst < src + n`, `n > 256`): pre-load 64B head (`q24..q27`) and,
        // if `dst + n` (Apple) / `src + n` (elsewhere) is not aligned, the 32B (`q20..q21`) / 16B
        // (`q20`) tail before any store, then stream 128B/iter backward.
        ".p2align 4",
        "60:",
        "cbz x6, 69f", // dst == src: no-op
        "ldr q24, [x1]",
        "ldr q25, [x1, #16]",
        "ldr q26, [x1, #32]",
        "ldr q27, [x1, #48]",
        // tail_adv = (dst + n) & 31 in 0..=31 (Apple) or (src + n) & 15 in 0..=15.
        apple_else!("and x10, x5, #31", "and x10, x4, #15"),
        "sub x8, x5, x10", // d_cur = dst + n - tail_adv (32B aligned on Apple)
        "sub x7, x4, x10", // s_cur = src + n - tail_adv (16B aligned elsewhere)
        "sub x9, x2, x10", // rem = n - tail_adv >= 226 > 128
        "cbz x10, 61f",
        apple_else!("ldur q20, [x4, #-32]", "ldur q20, [x4, #-16]"),
        apple_else!("ldur q21, [x4, #-16]", ""),
        "61:",
        "sub x9, x9, #128",
        ".p2align 4",
        "62:",
        "ldur q0, [x7, #-64]",
        "ldur q1, [x7, #-48]",
        "ldur q2, [x7, #-32]",
        "ldur q3, [x7, #-16]",
        "stp q0, q1, [x8, #-64]",
        "stp q2, q3, [x8, #-32]",
        "ldur q4, [x7, #-128]",
        "ldur q5, [x7, #-112]",
        "ldur q6, [x7, #-96]",
        "ldur q7, [x7, #-80]",
        "stp q4, q5, [x8, #-128]",
        "stp q6, q7, [x8, #-96]",
        "sub x7, x7, #128",
        "sub x8, x8, #128",
        "subs x9, x9, #128",
        "b.hi 62b",
        "adds x9, x9, #64", // > 0 iff 65..=128 bytes remain in `[x0 .. x8)`
        "b.le 64f",
        "ldur q0, [x7, #-64]",
        "ldur q1, [x7, #-48]",
        "ldur q2, [x7, #-32]",
        "ldur q3, [x7, #-16]",
        "stp q0, q1, [x8, #-64]",
        "stp q2, q3, [x8, #-32]",
        "64:",
        "stp q24, q25, [x0]",
        "stp q26, q27, [x0, #32]",
        "cbz x10, 69f",
        apple_else!("stp q20, q21, [x5, #-32]", "stur q20, [x5, #-16]"),
        "69:",
        "ret",
        kernel_section_align!(),
    )
}
