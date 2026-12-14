//! `AArch64` `stpcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strcpy_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Returns a pointer to the terminating NUL byte written to `dst`.
//! - Supports both default page-safe NEON and `--features mte-safe` 16B-aligned-only loads.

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
