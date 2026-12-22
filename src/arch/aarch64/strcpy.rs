//! `AArch64` `strcpy` — delegates to shared `super::impl_strcpy_kernel!`.

impl_strcpy_kernel!(
    fn_name = strcpy,
    ret_small = "",
    ret_16_31 = "",
    ret_32_47 = "",
    ret_48_63 = "",
    ret_loop_lo = "",
    ret_loop_hi = "",
    ret_cold = "",
    mte_ret_tail = "",
);
