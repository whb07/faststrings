//! `x86_64` AVX2 `stpncpy` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Identical hybrid truncated / `ZERO_MASK` + 64B/128B `vpminub` architecture to
//! [`super::strncpy`], returning a pointer to the first written NUL byte (or `dst + n` if no
//! NUL was encountered within `n` bytes):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `n == 0` returns `dst` immediately without dereferencing `dst` or `src`.
//! - Strictly page-safe on `src` (never crosses a 4 KiB guard page past NUL or past `n`)
//!   and strictly in-bounds on `dst` (`[dst, dst + n)`).

impl_strncpy_kernel! {
    fn_name = stpncpy,
    entry_ret = "",
    ret_trunc_small = "lea rax, [rdi + rdx]",
    ret_zero_n = "mov rax, rdi",
    ret_masked_small = "lea rax, [rdi + rcx]",
    ret_tier2_trunc = "lea rax, [rdi + rdx]",
    ret_aligned_end = "lea rax, [rsi + r8]",
    ret_nul_wide = "lea rax, [rdi + rcx]",
    ret_cold_nul = "lea rax, [rdi - 1]",
}
