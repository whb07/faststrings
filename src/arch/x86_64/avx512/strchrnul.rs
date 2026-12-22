//! `x86_64` AVX-512 `strchrnul` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` via the shared `impl_strchr_kernel!` generator in `avx512/mod.rs`.

impl_strchr_kernel!(
    fn_name = strchrnul,
    ret_rdi = "add rax, rdi",
    ret_rcx = "add rax, rcx",
);
