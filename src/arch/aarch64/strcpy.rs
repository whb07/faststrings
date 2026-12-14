//! `AArch64` `strcpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strcpy_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Returns original `dst` (`x0`).
//! - Supports both default page-safe NEON and `--features mte-safe` 16B-aligned-only loads.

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
