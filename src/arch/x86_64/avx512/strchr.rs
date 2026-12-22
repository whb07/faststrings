//! `x86_64` AVX-512 `strchr` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via the shared `impl_strchr_kernel!` generator in `avx512/mod.rs`.

impl_strchr_kernel!(
    fn_name = strchr,
    ret_rdi = "lea r8, [rdi + rax]\nxor eax, eax\ncmp byte ptr [r8], sil\ncmove rax, r8",
    ret_rcx = "lea r8, [rcx + rax]\nxor eax, eax\ncmp byte ptr [r8], sil\ncmove rax, r8",
);
