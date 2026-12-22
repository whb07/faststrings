//! `x86_64` AVX-512 `strchr` — delegates to shared `super::impl_strchr_kernel!`.

impl_strchr_kernel!(
    fn_name = strchr,
    off = "ecx",
    mask = "eax",
    page_cross = "80f",
    page_cross_stub = "",
    ret_rdi = "lea r8, [rdi + rax]\nxor eax, eax\ncmp byte ptr [r8], sil\ncmove rax, r8",
    ret_rcx = "lea r8, [rcx + rax]\nxor eax, eax\ncmp byte ptr [r8], sil\ncmove rax, r8",
);
