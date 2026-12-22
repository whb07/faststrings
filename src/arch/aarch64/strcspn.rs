//! `AArch64` `strcspn` — delegates to shared `super::impl_strcspn_kernel!`.

impl_strcspn_kernel!(
    fn_name = strcspn,
    ret_ty = usize,
    empty_set = "b {strlen}",
    ret_at_ptr = "sub x0, x2, x0\nret",
    ret_at_off = "lsr x0, x5, #2\nret",
    syms = [strlen = sym super::strlen],
);
