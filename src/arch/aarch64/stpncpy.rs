//! `AArch64` `stpncpy` — delegates to shared `super::impl_strncpy_kernel!`.

impl_strncpy_kernel!(
    fn_name = stpncpy,
    ret_trunc = "add x0, x13, x2",
    ret_nul = "add x0, x13, x3",
    ret_end = "mov x0, x13",
    ret_cold_nul = "sub x0, x13, #1",
);
