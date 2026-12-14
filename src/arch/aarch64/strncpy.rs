//! `AArch64` `strncpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strncpy_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Returns original `dst` (`x0`).
//! - Supports both default page-safe NEON and `--features mte-safe` 16B-aligned-only loads.

impl_strncpy_kernel!(
    fn_name = strncpy,
    ret_trunc_small = "",
    ret_masked_small = "",
    ret_tier2_trunc = "",
    ret_aligned_end = "",
    ret_nul_wide = "",
    ret_cold_nul = "",
    ret_cold_trunc = "",
    mte_ret_nul = "",
    mte_ret_trunc = "",
);
