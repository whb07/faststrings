//! `AArch64` `strpbrk` tuned for small charsets (`0..=4B`) and arbitrary 256-bit charsets.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strcspn_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Empty accept set returns null immediately.
//! - Returns pointer to the first matching byte, or null if NUL is reached first.
//! - Supports both default page-safe NEON and `--features mte-safe` 16B-aligned-only loads.

impl_strcspn_kernel!(
    fn_name = strpbrk,
    ret_ty = *const u8,
    empty_set = "mov x0, #0\nret",
    ret_at_ptr = "ldrb w3, [x2]\ncmp w3, #0\ncsel x0, xzr, x2, eq\nret",
    ret_at_off = "add x2, x0, x5, lsr #2\nldrb w3, [x2]\ncmp w3, #0\ncsel x0, xzr, x2, eq\nret",
    syms = [],
);
