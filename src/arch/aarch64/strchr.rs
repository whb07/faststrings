//! `AArch64` `strchr` — delegates to shared `super::impl_strchr_kernel!`.

impl_strchr_kernel!(
    fn_name = strchr,
    resolve_hit = "ldrb w6, [x0]\ncmp w6, w1, uxtb\ncsel x0, x0, xzr, eq",
);
