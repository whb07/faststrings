//! `AArch64` `strcspn` tuned for small charsets (`0..=4B`) and arbitrary 256-bit charsets.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strcspn_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Empty reject set tail-calls [`super::strlen`].
//! - Supports both default page-safe NEON and `--features mte-safe` 16B-aligned-only loads.

impl_strcspn_kernel!(
    fn_name = strcspn,
    ret_ty = usize,
    empty_set = "b {strlen}",
    ret_at_ptr = "sub x0, x2, x0\nret",
    ret_at_off = "lsr x0, x5, #2\nret",
    syms = [strlen = sym super::strlen],
);
