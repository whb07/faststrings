//! `x86_64` AVX-512 `strchrnul` — delegates to shared `super::impl_strchr_kernel!`.

impl_strchr_kernel!(
    fn_name = strchrnul,
    off = "eax",
    mask = "ecx",
    page_cross = "16f",
    page_cross_stub = "16:\njmp 80f",
    ret_rdi = "add rax, rdi",
    ret_rcx = "add rax, rcx",
);
