//! `AArch64` `memcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` for direct `ret` on every tier and zero `ldp q` loads
//! (avoiding the Apple Silicon 4 KiB page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - `<= 32B` (~75% of fleet) falls through with ZERO taken branch on `16..=32B` and
//!   1 taken branch on `<= 15B`.
//! - `33..=128B` (P85): 1 taken branch (`33..=64B`: 4x `ldr q` + 2x `stp q`; `65..=128B`: 3x/4x).
//! - `129..=256B` (P90): straight-line 128B head + 64B/128B tail (zero loop overhead).
//! - `> 256B`: streams 128B/iter via 8x single `ldr q` + 4x `stp q` after aligning, per
//!   `apple_else!`, the destination to 32B on Apple cores (line-crossing `stp q` stores cost more
//!   than line-crossing loads there: source alignment measured 10-30% slower at 1-8 KiB on M5) or
//!   the source to 16B elsewhere (Neoverse N3: destination alignment measured 10-20% slower on
//!   misaligned 1-4 KiB copies).
//! - All loads and stores lie strictly within `[src, src + n)` and `[dst, dst + n)`,
//!   so this kernel is inherently MTE-safe.

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memcpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
    naked_asm!(
        "hint #34", // bti c
        "cmp x2, #32",
        "b.hi 20f",
        // <= 32 bytes (~75% of all fleet calls).
        "cmp x2, #16",
        "b.cc 10f",
        // 16..=32 bytes (P80 SSO): 2x `ldr q` + 2x `str q`, ZERO taken branches!
        "sub x4, x2, #16",
        "ldr q0, [x1]",
        "ldr q1, [x1, x4]",
        "str q0, [x0]",
        "str q1, [x0, x4]",
        "ret",
        // 32B-aligned so the P50 `8..=15B` block below never straddles a 64B fetch line (the
        // entry is 64B-aligned, so this lands it at the start of the second line).
        ".p2align 5",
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
        // > 32 bytes (1 taken branch from entry!).
        ".p2align 4",
        "20:",
        "add x4, x1, x2",
        "add x5, x0, x2",
        "cmp x2, #128",
        "b.hi 40f",
        // 33..=64 bytes: 4x single `ldr q` + 2x `stp q`.
        "ldr q0, [x1]",
        "ldr q1, [x1, #16]",
        "ldur q2, [x4, #-32]",
        "ldur q3, [x4, #-16]",
        "cmp x2, #64",
        "b.hi 30f",
        "stp q0, q1, [x0]",
        "stp q2, q3, [x5, #-32]",
        "ret",
        // 65..=128 bytes (P85): 3x for 65..=96, 4x for 97..=128.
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
        // > 128 bytes: straight-line 129..=256B (P90), 128B/iter aligned loop above 256B.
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
        "stp q0, q1, [x0]",
        "stp q2, q3, [x0, #32]",
        "stp q4, q5, [x0, #64]",
        "stp q6, q7, [x0, #96]",
        "cmp x2, #192",
        "b.ls 45f",
        "ldur q0, [x4, #-128]",
        "ldur q1, [x4, #-112]",
        "ldur q2, [x4, #-96]",
        "ldur q3, [x4, #-80]",
        "stp q0, q1, [x5, #-128]",
        "stp q2, q3, [x5, #-96]",
        "45:",
        "ldur q4, [x4, #-64]",
        "ldur q5, [x4, #-48]",
        "ldur q6, [x4, #-32]",
        "ldur q7, [x4, #-16]",
        "stp q4, q5, [x5, #-64]",
        "stp q6, q7, [x5, #-32]",
        "ret",
        // > 256 bytes: align the destination to 32B (Apple) or the source to 16B (elsewhere), then
        // stream 128B/iter via 8x single `ldr q` + 4x `stp q`.
        ".p2align 4",
        "50:",
        // adv = (32 - (d & 31)) & 31 in 0..=31 (Apple) or (16 - (s & 15)) & 15 in 0..=15.
        apple_else!("neg x6, x0", "neg x6, x1"),
        apple_else!("and x6, x6, #31", "and x6, x6, #15"),
        "mov x7, x1",
        "mov x8, x0",
        "mov x9, x2",
        "cbz x6, 51f",
        "ldr q4, [x1]",
        apple_else!("ldr q5, [x1, #16]", ""),
        "add x7, x1, x6", // s_cur = s + adv (16B aligned elsewhere)
        "add x8, x0, x6", // d_cur = d + adv (32B aligned on Apple)
        "sub x9, x2, x6", // rem = n - adv (>= 226)
        "str q4, [x0]",
        apple_else!("str q5, [x0, #16]", ""),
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
        "adds x9, x9, #64", // > 0 iff > 64 bytes remain
        "b.le 54f",
        "ldur q0, [x4, #-128]",
        "ldur q1, [x4, #-112]",
        "ldur q2, [x4, #-96]",
        "ldur q3, [x4, #-80]",
        "stp q0, q1, [x5, #-128]",
        "stp q2, q3, [x5, #-96]",
        "54:",
        "ldur q0, [x4, #-64]",
        "ldur q1, [x4, #-48]",
        "ldur q2, [x4, #-32]",
        "ldur q3, [x4, #-16]",
        "stp q0, q1, [x5, #-64]",
        "stp q2, q3, [x5, #-32]",
        "ret",
        kernel_section_align!(),
    )
}
