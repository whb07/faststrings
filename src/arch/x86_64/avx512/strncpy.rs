//! `x86_64` AVX-512 `strncpy` — delegates to shared [`super::impl_strncpy_kernel!`].

impl_strncpy_kernel!(
    fn_name = strncpy,
    entry_ret = "mov rax, rdi",
    ret_small = "",
    ret_zero_n = "",
    ret_aligned_end = "",
    ret_nul_wide = "",
    ret_cold_nul = "",
);
