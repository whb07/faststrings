//! `AArch64` `strchr` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strchr_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Default mode: unaligned Tier 1 (32B, on Apple cores 16B) + fall-through 16B steps up to 63B +
//!   cache-line-aligned 64B/iter `cmeq` + `cmhs` + `umaxp` loop, using scalar `ldrb` read-back
//!   to distinguish a `c` match from the terminating NUL.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned granule.

impl_strchr_kernel!(
    fn_name = strchr,
    resolve_hit = "ldrb w6, [x0]\ncmp w6, w1, uxtb\ncsel x0, x0, xzr, eq",
);
