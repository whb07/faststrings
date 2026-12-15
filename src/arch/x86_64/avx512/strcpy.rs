//! `x86_64` AVX-512 `strcpy` — delegates to shared [`super::impl_strcpy_kernel!`].

impl_strcpy_kernel!(
    fn_name = strcpy,
    entry_ret = "mov rax, rdi",
    tier1_tail = "blsmsk rcx, rdx\nkmovq k1, rcx\nvmovdqu8 zmmword ptr [rdi]{{k1}}, zmm16",
    tail_26 = "blsmsk rcx, rdx\nkmovq k1, rcx\nvmovdqu8 zmmword ptr [rsi + r8]{{k1}}, zmm16",
    tail_27 = "blsmsk rcx, rdx\nkmovq k1, rcx\nvmovdqu8 zmmword ptr [rsi + r8 + 64]{{k1}}, zmm17",
    tail_28 = "blsmsk rcx, rdx\nkmovq k1, rcx\nvmovdqu8 zmmword ptr [rsi + r8 + 128]{{k1}}, zmm18",
    tail_29 = "blsmsk rcx, rdx\nkmovq k1, rcx\nvmovdqu8 zmmword ptr [rsi + r8 + 192]{{k1}}, zmm19",
    cold_ret = "",
);
