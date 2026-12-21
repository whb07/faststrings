//! `AArch64` `memcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` for direct `ret` on every tier, tail-first / head-last overlapping
//! short stores (clean store-to-load forwarding on subsequent reads of `dst[0..8)`), and zero
//! `ldp q` loads (avoiding the Apple Silicon 4 KiB page-boundary `ldp q` replay cliff). Starts
//! with `hint #34` (`bti c`) for Linux BTI compatibility.
//!
//! Two kernels, because the cores disagree on what a size-class branch costs:
//! - **Outside Apple cores** (tuned on Neoverse N3, where one mispredict costs ~6 ns, more than a
//!   whole 128B copy): the common classes have no size branch inside them. `n > 128` is tested
//!   first, `8..=32B` is four overlapping 8B lanes, `33..=128B` is four overlapping 32B lanes, and
//!   `> 128B` always copies the last 128B after a source-aligned 128B/iter loop. Repeating one
//!   size costs up to ~1 ns more at 8..=64B (~2 ns at 192B) than an exact size class would;
//!   unpredictable sizes gain 2-3.5 ns.
//!   On cores with SVE, `0..=32B` instead uses two predicated loads and stores, which have no size
//!   branch at all (`select_sve_or_neon!` picks the kernel once, at build or load time).
//! - **Apple cores** (tuned on M5): exact size classes up to 128B, then a destination-aligned
//!   128B/iter software-pipelined loop with an optional 64B step and 64B tail.
//!
//! All loads and stores lie strictly within `[src, src + n)` and `[dst, dst + n)`, so both kernels
//! are inherently MTE-safe.

use core::arch::naked_asm;

/// Neoverse / generic kernel, taking its `0..=32B` path as `$small`.
#[cfg(not(target_vendor = "apple"))]
macro_rules! memcpy_kernel {
    ($(#[$attr:meta])* $vis:vis fn $name:ident, [$($small:expr),+ $(,)?]) => {
        $(#[$attr])*
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        $vis unsafe extern "C" fn $name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            naked_asm!(
                "hint #34", // bti c
                // Rarest class first: each mispredict costs more than a short copy, and testing `> 32`
                // first would mispredict on both the 33..=128B and the larger calls.
                "cmp x2, #128",
                "b.hi 50f",
                "cmp x2, #32",
                "b.hi 20f",
                $($small,)+
                // 33..=128 bytes: 32B lanes at 0, k, n-32-k and n-32 with k = (n >> 1) & 0x60, i.e. 0 below
                // 64B, 32 for 64..=127B and 64 at 128B.
                ".p2align 4",
                "20:",
                "add x4, x1, x2",
                "add x5, x0, x2",
                "lsr x6, x2, #1",
                "and x6, x6, #0x60",
                "add x7, x1, x6",
                "add x8, x0, x6",
                "sub x9, x4, x6",
                "sub x10, x5, x6",
                "ldr q0, [x1]",
                "ldr q1, [x1, #16]",
                "ldr q2, [x7]",
                "ldr q3, [x7, #16]",
                "ldur q4, [x9, #-32]",
                "ldur q5, [x9, #-16]",
                "ldur q6, [x4, #-32]",
                "ldur q7, [x4, #-16]",
                "stp q6, q7, [x5, #-32]",
                "stp q4, q5, [x10, #-32]",
                "stp q2, q3, [x8]",
                "stp q0, q1, [x0]",
                "ret",
                // > 128 bytes: 16B head, 128B/iter from the first 16B-aligned source address (offset 0 if
                // already aligned, so aligned copies never split lines), then always the last 128B instead
                // of branching on what is left. The loop runs while more than 128B is left, so a misaligned
                // `129..=143B` can skip it. Starting right after the `ret` above puts the loop on a 32B
                // boundary with no executed padding; recheck with `objdump` when anything above changes size.
                "50:",
                "add x4, x1, x2",
                "add x5, x0, x2",
                "neg x6, x1",
                "ldr q24, [x1]",
                "and x6, x6, #15",
                "add x7, x1, x6",
                "add x8, x0, x6",
                "sub x9, x4, #128",
                "str q24, [x0]",
                "cmp x7, x9",
                "b.hs 53f",
                ".p2align 5",
                "52:",
                "ldr q0, [x7]",
                "ldr q1, [x7, #16]",
                "ldr q2, [x7, #32]",
                "ldr q3, [x7, #48]",
                "ldr q4, [x7, #64]",
                "ldr q5, [x7, #80]",
                "ldr q6, [x7, #96]",
                "ldr q7, [x7, #112]",
                "stp q0, q1, [x8]",
                "stp q2, q3, [x8, #32]",
                "stp q4, q5, [x8, #64]",
                "stp q6, q7, [x8, #96]",
                "add x7, x7, #128",
                "add x8, x8, #128",
                "cmp x7, x9",
                "b.lo 52b",
                "53:",
                "ldur q16, [x4, #-128]",
                "ldur q17, [x4, #-112]",
                "ldur q18, [x4, #-96]",
                "ldur q19, [x4, #-80]",
                "ldur q20, [x4, #-64]",
                "ldur q21, [x4, #-48]",
                "ldur q22, [x4, #-32]",
                "ldur q23, [x4, #-16]",
                "stp q16, q17, [x5, #-128]",
                "stp q18, q19, [x5, #-96]",
                "stp q20, q21, [x5, #-64]",
                "stp q22, q23, [x5, #-32]",
                "ret",
                kernel_section_align!(),
            )
        }
    };
}

/// NEON `memcpy`: no predicated stores, so a read of a fresh short copy still store-forwards.
#[cfg(not(target_vendor = "apple"))]
#[allow(unused_macros)] // unused in builds that compile only the other kernel
macro_rules! memcpy_neon {
    ($vis:vis fn $name:ident) => {
        memcpy_kernel!(
            $vis fn $name,
            [
                // 8..=32 bytes (~65% of fleet): 8B lanes at 0, k, n-8-k and n-8 with k = (n >> 4) * 8, i.e.
                // 0 below 16B, 8 for 16..=31B and 16 at 32B (where the two middle lanes just swap).
                "cmp x2, #8",
                "b.lo 11f",
                "lsr x6, x2, #4",
                "sub x4, x2, #8",
                "sub x5, x4, x6, lsl #3",
                "ldr x9, [x1]",
                "ldr x10, [x1, x6, lsl #3]",
                "ldr x11, [x1, x5]",
                "ldr x12, [x1, x4]",
                "str x12, [x0, x4]",
                "str x11, [x0, x5]",
                "str x10, [x0, x6, lsl #3]",
                "str x9, [x0]",
                "ret",
                ".p2align 4",
                "11:",
                // 4..=7 bytes. (Halfword lanes would merge this with 2..=3B, but stall a 4B read of `dst`.)
                "tbz w2, #2, 12f",
                "sub x4, x2, #4",
                "ldr w9, [x1]",
                "ldr w10, [x1, x4]",
                "str w10, [x0, x4]",
                "str w9, [x0]",
                "ret",
                "12:",
                // 0..=3 bytes.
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
            ]
        );
    };
}

#[cfg(not(target_vendor = "apple"))]
select_sve_or_neon! {
    /// `memcpy`: SVE `0..=32B` path where available, NEON otherwise (see `select_sve_or_neon!`).
    fn memcpy(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8;
    neon: memcpy_neon => memcpy_neon,
    sve: memcpy_kernel => memcpy_sve,
}

/// Apple Silicon kernel.
#[cfg(target_vendor = "apple")]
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
        "neg x6, x0",
        "and x6, x6, #31",
        "mov x7, x1",
        "mov x8, x0",
        "mov x9, x2",
        "cbz x6, 51f",
        "ldr q4, [x1]",
        "ldr q5, [x1, #16]",
        "add x7, x1, x6",
        "add x8, x0, x6",
        "sub x9, x2, x6", // rem = n - adv >= 98 (Apple) or >= 114 (other)
        "str q4, [x0]",
        "str q5, [x0, #16]",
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
        kernel_section_align!(),
    )
}
