//! `AArch64` `strpbrk` — delegates to shared `super::impl_strcspn_kernel!`.

impl_strcspn_kernel!(
    fn_name = strpbrk,
    ret_ty = *const u8,
    empty_set = "mov x0, #0\nret",
    ret_at_ptr = "ldrb w3, [x2]\ncmp w3, #0\ncsel x0, xzr, x2, eq\nret",
    ret_at_off = "add x2, x0, x5, lsr #2\nldrb w3, [x2]\ncmp w3, #0\ncsel x0, xzr, x2, eq\nret",
    syms = [],
);
