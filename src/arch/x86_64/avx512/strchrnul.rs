//! `x86_64` AVX-512 `strchrnul` — delegates to shared `super::impl_strchr_kernel!`.

impl_strchr_kernel!(
    fn_name = strchrnul,
    entry = one_line,
    ret_rdi = "add rax, rdi",
    ret_rcx = "add rax, rcx",
);
