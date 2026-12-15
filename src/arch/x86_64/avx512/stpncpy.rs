//! `x86_64` AVX-512 `stpncpy` — delegates to shared [`super::impl_strncpy_kernel!`].

impl_strncpy_kernel!(
    fn_name = stpncpy,
    entry_ret = "",
    ret_small = "tzcnt rcx, rcx\ncmp rcx, rdx\ncmova rcx, rdx\nlea rax, [rdi + rcx]",
    ret_zero_n = "mov rax, rdi",
    ret_aligned_end = "lea rax, [rsi + r8]",
    ret_nul_wide = "tzcnt rcx, rcx\nlea rax, [rdi + rcx]",
    ret_cold_nul = "lea rax, [rdi - 1]",
);
