//! `x86_64` AVX2 `strchrnul` — delegates to shared `super::impl_strchr_kernel!`.

impl_strchr_kernel!(
    fn_name = strchrnul,
    ret_rdi = "add rax, rdi",
    ret_rcx = "add rax, rcx",
);
