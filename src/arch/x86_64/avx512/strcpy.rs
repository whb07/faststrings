//! `x86_64` AVX-512 `strcpy` — delegates to shared [`super::impl_strcpy_kernel!`].

impl_strcpy_kernel!(
    fn_name = strcpy,
    entry_ret = "mov rax, rdi",
    tier1_ret = "",
    tier2_ret = "",
    tail_ret = "",
    cold_ret = "",
);
