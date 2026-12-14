//! `x86_64` AVX2 `strncpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]`:
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `n == 0` returns `dst` immediately without dereferencing `dst` or `src`.
//! - Tier 1 (`1..=32B`, ~75% of fleet): one-shot page-safe 32B scan splitting on `first_nul < n`:
//!   - Truncated (`first_nul >= n`): zero-dependency branchless `8..=32B` 4x GPR copy.
//!   - NUL + pad (`first_nul < n`): branchless `ZERO_MASK` (`[0xFF; 32] ++ [0x00; 32]`) 2-store
//!     masked copy+zero-pad with zero branches on NUL position or pad length.
//! - Tier 2 (`33..=64B`): straight-line 32B store + second 32B scan.
//! - Tier 2.5 / 3 (`> 64B`): aligns `rsi` to 64B (`64 | 4096`), uses 64B fused `vpminub` for
//!   128B alignment (zero redundant copies!) and `64..=127B` tails, and a 128B-aligned 128B/iter
//!   fused `vpminub` scan+copy loop for `>= 128B` remaining.
//! - Strictly page-safe on `src` (never crosses a 4 KiB guard page past NUL or past `n`)
//!   and strictly in-bounds on `dst` (`[dst, dst + n)`).

impl_strncpy_kernel! {
    fn_name = strncpy,
    entry_ret = "mov rax, rdi",
    ret_trunc_small = "",
    ret_zero_n = "",
    ret_masked_small = "",
    ret_tier2_trunc = "",
    ret_aligned_end = "",
    ret_nul_wide = "",
    ret_cold_nul = "",
}
