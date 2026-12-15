//! `x86_64` AVX-512 `strpbrk` — delegates shared stop-polarity `vpcmpistri`, ZMM nibble-LUT,
//! and 2..=4-byte ZMM engines to [`super::impl_strcspn_kernel!`].
//!
//! Uses `xmm1` (128-bit `vpcmpistri`, upper bits zero), `xmm16..zmm29`, and `k0..k4`
//! (zero `vzeroupper` needed).

use super::strchr;

impl_strcspn_kernel!(
    fn_name = strpbrk,
    set_arg = _accept,
    ret_ty = *const u8,
    empty_target = "99f",
    vpcmp_jz_first = "jz 99f",
    vpcmp_jz_loop = "jz 99f",
    vpcmp_exits = "43:\nadd rax, rcx\nret\n49:\nlea rax, [rdi + rcx]\nret",
    exit_53_59 = concat!(
        "53:\n",
        "tzcnt rdx, rdx\n",
        "add rax, rdx\n",
        "xor ecx, ecx\n",
        "cmp byte ptr [rax], 0\n",
        "cmove rax, rcx\n",
        "ret\n",
        "59:\n",
        "tzcnt rdx, rdx\n",
        "lea rax, [rdi + rdx]\n",
        "xor ecx, ecx\n",
        "cmp byte ptr [rax], 0\n",
        "cmove rax, rcx\n",
        "ret",
    ),
    tier1_head = [
        // === Empty accept ===
        "99:",
        "xor eax, eax",
        "ret",
        // === `len(accept) == 1` (`r8b = c0 != 0`): direct tail-jump to `avx512::strchr` ===
        "10:",
        "mov esi, r8d",
        "jmp {strchr_fn}",
    ],
    extra_syms = [strchr_fn = sym strchr,],
);
