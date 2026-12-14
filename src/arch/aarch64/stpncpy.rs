//! `AArch64` `stpncpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strncpy_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Returns pointer to the first written NUL byte, or `dst + n` if truncated.
//! - Supports both default page-safe NEON and `--features mte-safe` 16B-aligned-only loads.

impl_strncpy_kernel!(
    fn_name = stpncpy,
    ret_trunc_small = "add x0, x13, x2",
    ret_masked_small = "add x0, x13, x3",
    ret_tier2_trunc = "add x0, x13, x2",
    ret_aligned_end = "mov x0, x13",
    ret_nul_wide = "add x0, x13, x3",
    ret_cold_nul = "sub x0, x13, #1",
    ret_cold_trunc = "mov x0, x13",
    mte_ret_nul = "add x0, x13, x3",
    mte_ret_trunc = "add x0, x13, x2",
);
