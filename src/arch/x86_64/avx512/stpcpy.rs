//! `x86_64` AVX-512 `stpcpy` — delegates to shared [`super::impl_strcpy_kernel!`].

impl_strcpy_kernel!(
    fn_name = stpcpy,
    entry_ret = "",
    tier1_tail = "blsmsk rcx, rdx\ntzcnt rdx, rdx\nkmovq k1, rcx\nvmovdqu8 zmmword ptr [rdi]{{k1}}, zmm16\nlea rax, [rdi + rdx]",
    tail_26 = "blsmsk rcx, rdx\ntzcnt rdx, rdx\nkmovq k1, rcx\nadd r8, rsi\nvmovdqu8 zmmword ptr [r8]{{k1}}, zmm16\nlea rax, [r8 + rdx]",
    tail_27 = "blsmsk rcx, rdx\ntzcnt rdx, rdx\nkmovq k1, rcx\nadd r8, rsi\nvmovdqu8 zmmword ptr [r8 + 64]{{k1}}, zmm17\nlea rax, [r8 + rdx + 64]",
    tail_28 = "blsmsk rcx, rdx\ntzcnt rdx, rdx\nkmovq k1, rcx\nadd r8, rsi\nvmovdqu8 zmmword ptr [r8 + 128]{{k1}}, zmm18\nlea rax, [r8 + rdx + 128]",
    tail_29 = "blsmsk rcx, rdx\ntzcnt rdx, rdx\nkmovq k1, rcx\nadd r8, rsi\nvmovdqu8 zmmword ptr [r8 + 192]{{k1}}, zmm19\nlea rax, [r8 + rdx + 192]",
    cold_ret = "mov rax, rdi",
);
