//! `AArch64` `strncpy` — delegates to shared `super::impl_strncpy_kernel!`.

impl_strncpy_kernel!(
    fn_name = strncpy,
    ret_trunc = "",
    ret_nul = "",
    ret_end = "",
    ret_cold_nul = "",
);
