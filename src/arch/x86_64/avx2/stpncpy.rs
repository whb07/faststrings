//! `x86_64` AVX2 `stpncpy` — delegates to shared `super::impl_strncpy_kernel!` (tiers: see `strncpy.rs`).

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
