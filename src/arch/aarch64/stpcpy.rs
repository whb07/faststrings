//! `AArch64` `stpcpy` — delegates to shared `super::impl_strcpy_kernel!`.

impl_strcpy_kernel!(
    fn_name = stpcpy,
    ret_small = "add x0, x0, x3",
    ret_16_31 = "add x3, x3, #16\nadd x0, x0, x3",
    ret_32_47 = "add x5, x5, #32\nadd x0, x0, x5",
    ret_48_63 = "add x5, x5, #48\nadd x0, x0, x5",
    ret_loop_lo = "add x0, x3, x5",
    ret_loop_hi = "add x5, x5, #16\nadd x0, x3, x5",
    ret_cold = "sub x0, x3, #1",
    mte_ret_tail = "add x0, x0, x6",
);
