//! Win64 AVX2 `strncpy` and `stpncpy` for `n <= 64`: tiers 1 and 2 of `avx2::impl_strncpy_kernel!`
//! in the registers Win64 lets a callee clobber. A larger `n`, or a string that starts within 64
//! bytes of the end of a page, takes the System V kernel through the bridge.

/// `$entry`, `$full` and `$nul` set the return value `rax`: `strncpy` returns `dst` and needs only the
/// first. `stpncpy` returns `dst + n` if there is no NUL (`$full`: `rcx + r8`), otherwise the address
/// of the first NUL it wrote (`$nul`: `rcx + r9`).
macro_rules! impl_strncpy {
    ($name:ident, entry = $entry:literal, full = $full:literal, nul = $nul:literal) => {
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            entry_asm!(
                $name;
                "mov r9d, edx",
                "and r9d, 0xfff",
                "cmp r9d, 0xfc0",
                "ja {bridge}",
                "cmp r8, 64",
                "ja {bridge}",
                "test r8d, r8d",
                "je 18f",
                $entry,
                "vpxor xmm0, xmm0, xmm0",
                "vmovdqu ymm1, ymmword ptr [rdx]",
                "vpcmpeqb ymm2, ymm1, ymm0",
                "vpmovmskb r9d, ymm2",
                "cmp r8d, 32",
                "ja 20f",
                // 1..=32 bytes left: `r9` = offset of the first NUL, 32 if none.
                "2:",
                "bts r9, 32",
                "tzcnt r9, r9",
                "cmp r9d, r8d",
                "jb 41f",
                $full,
                "vzeroupper",
                copy_1_to_32!(empty = ""),
                "18:",
                "mov rax, rcx",
                "ret",
                // NUL at `r9 < r8 <= 32`: and the source with `r9` bytes of ones followed by zeros,
                // which copies and pads at once.
                ".p2align 4",
                "41:",
                $nul,
                "lea r10, [rip + {zmask} + 32]",
                "sub r10, r9",
                "lea r11, [r10 + r8]",
                "vpand xmm1, xmm1, xmmword ptr [r10]",
                "cmp r8d, 16",
                "jb 42f",
                "vmovdqu xmm2, xmmword ptr [rdx + r8 - 16]",
                "vpand xmm2, xmm2, xmmword ptr [r11 - 16]",
                "vmovdqu xmmword ptr [rcx], xmm1",
                "vmovdqu xmmword ptr [rcx + r8 - 16], xmm2",
                "vzeroupper",
                "ret",
                "42:",
                "cmp r8d, 8",
                "jb 43f",
                "mov r9, qword ptr [rdx + r8 - 8]",
                "and r9, qword ptr [r11 - 8]",
                "vmovq qword ptr [rcx], xmm1",
                "mov qword ptr [rcx + r8 - 8], r9",
                "vzeroupper",
                "ret",
                "43:",
                "cmp r8d, 4",
                "jb 44f",
                "mov r9d, dword ptr [rdx + r8 - 4]",
                "and r9d, dword ptr [r11 - 4]",
                "vmovd dword ptr [rcx], xmm1",
                "mov dword ptr [rcx + r8 - 4], r9d",
                "vzeroupper",
                "ret",
                // 1..=3 bytes: at `0`, `n / 2` and `n - 1`.
                "44:",
                "mov r9d, r8d",
                "shr r9d, 1",
                "movzx r11d, byte ptr [r11 - 1]",
                "and r11b, byte ptr [rdx + r8 - 1]",
                "movzx r10d, byte ptr [r10 + r9]",
                "and r10b, byte ptr [rdx + r9]",
                "vpextrb byte ptr [rcx], xmm1, 0",
                "mov byte ptr [rcx + r9], r10b",
                "mov byte ptr [rcx + r8 - 1], r11b",
                "vzeroupper",
                "ret",
                // 33..=64 bytes.
                ".p2align 4",
                "20:",
                "test r9d, r9d",
                "jne 40f",
                // No NUL in the first 32: copy them and handle the rest.
                "vmovdqu ymmword ptr [rcx], ymm1",
                "vmovdqu ymm1, ymmword ptr [rdx + 32]",
                "vpcmpeqb ymm2, ymm1, ymm0",
                "vpmovmskb r9d, ymm2",
                "test r9d, r9d",
                "jne 21f",
                "vmovdqu ymm1, ymmword ptr [rdx + r8 - 32]",
                "vmovdqu ymmword ptr [rcx + r8 - 32], ymm1",
                $full,
                "vzeroupper",
                "ret",
                "21:",
                "add rcx, 32",
                "add rdx, 32",
                "sub r8d, 32",
                "jmp 2b",
                // NUL in the first 32.
                ".p2align 4",
                "40:",
                "tzcnt r9d, r9d",
                $nul,
                "lea r10, [rip + {zmask} + 32]",
                "sub r10, r9",
                "vpand ymm1, ymm1, ymmword ptr [r10]",
                "vmovdqu ymmword ptr [rcx + r8 - 32], ymm0",
                "vmovdqu ymmword ptr [rcx], ymm1",
                "vzeroupper",
                "ret",
                kernel_section_align!(),
                bridge = sym super::bridge::$name,
                zmask = sym super::super::super::avx2::ZERO_MASK,
            )
        }
    };
}

impl_strncpy!(strncpy, entry = "mov rax, rcx", full = "", nul = "");
impl_strncpy!(
    stpncpy,
    entry = "",
    full = "lea rax, [rcx + r8]",
    nul = "lea rax, [rcx + r9]"
);
