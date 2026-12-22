//! `AArch64` `strchrnul` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via [`super::impl_strchr_kernel!`]:
//! - Starts with `hint #34` (`bti c`) for Linux BTI compatibility and uses zero `ldp q` loads.
//! - Default mode: unaligned Tier 1 (32B, on Apple cores 16B) + fall-through 16B steps up to 63B +
//!   cache-line-aligned 64B/iter `cmeq` + `cmhs` + `umaxp` loop, returning the first hit or NUL.
//! - `mte-safe` feature: restricts every load to a single 16B-aligned granule.

impl_strchr_kernel!(fn_name = strchrnul, resolve_hit = "",);
