//! `x86_64` AVX-512 `stpcpy` — delegates to shared [`super::impl_strcpy_kernel!`].

impl_strcpy_kernel!(
    fn_name = stpcpy,
    entry_ret = "",
    tier1_ret = "lea rax, [rdi + rcx]",
    tier2_ret = "lea rax, [rdi + rcx + 32]",
    tail_ret = "lea rax, [rcx + r8 + 63]",
    cold_ret = "mov rax, rdi",
);
