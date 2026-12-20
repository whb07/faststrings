//! `AArch64` `memcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` for direct `ret` on every tier, tail-first / head-last overlapping
//! short stores (clean store-to-load forwarding on subsequent reads of `dst[0..8)`), and zero
//! `ldp q` loads (avoiding the Apple Silicon 4 KiB page-boundary `ldp q` replay cliff):
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility.
//! - `<= 32B` (~75% of fleet) falls through with ZERO taken branch on `16..=32B` and
//!   1 taken branch on `<= 15B`.
//! - `33..=128B` (P85): 1 taken branch (`33..=64B`: 4x `ldr q` + 2x `stp q`; `65..=128B`: 3x/4x).
//! - `> 128B`: aligns the destination to 32B on Apple cores or the source to 16B elsewhere
//!   when misaligned (per `apple_else!`), then streams 128B/iter via a software-pipelined
//!   8x single `ldr q` + 4x back-to-back `stp q` loop with an optional 64B step and 64B tail.
//!   Outside Apple cores, `129..=256B` (P90) with an already 16B-aligned source instead takes a
//!   straight-line 128B head + 64B/128B tail (Neoverse N3: 192B aligned 3.95 vs 4.2 ns and 256B
//!   aligned 5.4 vs 5.7-7.1 ns through the loop path, which stays ~7% faster for a misaligned
//!   source; M5 prefers the loop path either way).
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
        // 16..=32 bytes (P80 SSO): 2x `ldr q` + 2x `str q` (tail-first / head-last for forwarding).
        "sub x4, x2, #16",
        "ldr q0, [x1]",
        "ldr q1, [x1, x4]",
        "str q1, [x0, x4]",
        "str q0, [x0]",
        "ret",
        // 32B-aligned so the P50 `8..=15B` block below never straddles a 64B fetch line (the
        // entry is 64B-aligned, so this lands it at the start of the second line).
        ".p2align 5",
        "10:",
        "tbz w2, #3, 11f",
        // 8..=15 bytes (P50 heart): 2x `ldr x` + 2x `str x`, tail-first / head-last.
        "sub x4, x2, #8",
        "ldr x9, [x1]",
        "ldr x10, [x1, x4]",
        "str x10, [x0, x4]",
        "str x9, [x0]",
        "ret",
        "11:",
        "tbz w2, #2, 12f",
        "sub x4, x2, #4",
        "ldr w9, [x1]",
        "ldr w10, [x1, x4]",
        "str w10, [x0, x4]",
        "str w9, [x0]",
        "ret",
        "12:",
        "cbz x2, 13f",
        "lsr x6, x2, #1",
        "sub x4, x2, #1",
        "ldrb w9, [x1]",
        "ldrb w10, [x1, x6]",
        "ldrb w11, [x1, x4]",
        "strb w11, [x0, x4]",
        "strb w10, [x0, x6]",
        "strb w9, [x0]",
        "13:",
        "ret",
        // > 32 bytes (1 taken branch from entry!).
        ".p2align 4",
        "20:",
        "add x4, x1, x2",
        "add x5, x0, x2",
        "cmp x2, #128",
        "b.hi 50f",
        // 33..=64 bytes: 4x single `ldr q` + 2x `stp q` (tail-first / head-last).
        "ldr q0, [x1]",
        "ldr q1, [x1, #16]",
        "ldur q2, [x4, #-32]",
        "ldur q3, [x4, #-16]",
        "cmp x2, #64",
        "b.hi 30f",
        "stp q2, q3, [x5, #-32]",
        "stp q0, q1, [x0]",
        "ret",
        // 65..=128 bytes (P85): 3x for 65..=96, 4x for 97..=128, tail-first / head-last.
        "30:",
        "ldr q4, [x1, #32]",
        "ldr q5, [x1, #48]",
        "cmp x2, #96",
        "b.ls 31f",
        "ldur q6, [x4, #-64]",
        "ldur q7, [x4, #-48]",
        "stp q6, q7, [x5, #-64]",
        "31:",
        "stp q2, q3, [x5, #-32]",
        "stp q4, q5, [x0, #32]",
        "stp q0, q1, [x0]",
        "ret",
        // > 128 bytes: align destination to 32B (Apple) or source to 16B (elsewhere) only when
        // misaligned (keeping aligned `dst` 64B-aligned so `stp q, q` never splits cache lines),
        // then stream 128B/iter via a software-pipelined 8x single `ldr q` + 4x `stp q` loop with
        // an optional 64B step and 64B overlapping tail.
        ".p2align 4",
        "50:",
        apple_else!("neg x6, x0", "neg x6, x1"),
        apple_else!("and x6, x6, #31", "and x6, x6, #15"),
        "mov x7, x1",
        "mov x8, x0",
        "mov x9, x2",
        apple_else!("cbz x6, 51f", "cbz x6, 48f"),
        "ldr q4, [x1]",
        apple_else!("ldr q5, [x1, #16]", ""),
        "add x7, x1, x6",
        "add x8, x0, x6",
        "sub x9, x2, x6", // rem = n - adv >= 98 (Apple) or >= 114 (other)
        "str q4, [x0]",
        apple_else!("str q5, [x0, #16]", ""),
        "51:",
        "ldr q0, [x7]",
        "ldr q1, [x7, #16]",
        "ldr q2, [x7, #32]",
        "ldr q3, [x7, #48]",
        "subs x9, x9, #192",
        "b.ls 53f",
        ".p2align 5",
        "52:",
        "ldr q4, [x7, #64]",
        "ldr q5, [x7, #80]",
        "ldr q6, [x7, #96]",
        "ldr q7, [x7, #112]",
        "stp q0, q1, [x8]",
        "stp q2, q3, [x8, #32]",
        "ldr q0, [x7, #128]",
        "ldr q1, [x7, #144]",
        "ldr q2, [x7, #160]",
        "ldr q3, [x7, #176]",
        "stp q4, q5, [x8, #64]",
        "stp q6, q7, [x8, #96]",
        "add x7, x7, #128",
        "add x8, x8, #128",
        "subs x9, x9, #128",
        "b.hi 52b",
        "53:",
        "adds x9, x9, #64", // > 0 iff 129..=192 bytes remain in `[x7 .. x4)`
        "b.le 54f",
        "ldr q4, [x7, #64]",
        "ldr q5, [x7, #80]",
        "ldr q6, [x7, #96]",
        "ldr q7, [x7, #112]",
        "stp q0, q1, [x8]",
        "stp q2, q3, [x8, #32]",
        "ldur q0, [x4, #-64]",
        "ldur q1, [x4, #-48]",
        "ldur q2, [x4, #-32]",
        "ldur q3, [x4, #-16]",
        "stp q4, q5, [x8, #64]",
        "stp q6, q7, [x8, #96]",
        "stp q0, q1, [x5, #-64]",
        "stp q2, q3, [x5, #-32]",
        "ret",
        "54:",
        "ldur q4, [x4, #-64]",
        "ldur q5, [x4, #-48]",
        "ldur q6, [x4, #-32]",
        "ldur q7, [x4, #-16]",
        "stp q0, q1, [x8]",
        "stp q2, q3, [x8, #32]",
        "stp q4, q5, [x5, #-64]",
        "stp q6, q7, [x5, #-32]",
        "ret",
        // Non-Apple only: `129..=256B` with a 16B-aligned source (`x6 == 0`), straight-line.
        apple_else!(
            "",
            concat!(
                ".p2align 4\n",
                "48:\n",
                "cmp x2, #256\n",
                "b.hi 51b\n",
                "ldr q0, [x1]\n",
                "ldr q1, [x1, #16]\n",
                "ldr q2, [x1, #32]\n",
                "ldr q3, [x1, #48]\n",
                "ldr q4, [x1, #64]\n",
                "ldr q5, [x1, #80]\n",
                "ldr q6, [x1, #96]\n",
                "ldr q7, [x1, #112]\n",
                "stp q0, q1, [x0]\n",
                "stp q2, q3, [x0, #32]\n",
                "stp q4, q5, [x0, #64]\n",
                "stp q6, q7, [x0, #96]\n",
                "cmp x2, #192\n",
                "b.ls 49f\n",
                "ldur q0, [x4, #-128]\n",
                "ldur q1, [x4, #-112]\n",
                "ldur q2, [x4, #-96]\n",
                "ldur q3, [x4, #-80]\n",
                "stp q0, q1, [x5, #-128]\n",
                "stp q2, q3, [x5, #-96]\n",
                "49:\n",
                "ldur q4, [x4, #-64]\n",
                "ldur q5, [x4, #-48]\n",
                "ldur q6, [x4, #-32]\n",
                "ldur q7, [x4, #-16]\n",
                "stp q4, q5, [x5, #-64]\n",
                "stp q6, q7, [x5, #-32]\n",
                "ret\n",
            )
        ),
        kernel_section_align!(),
    )
}
