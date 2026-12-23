//! Win64 AVX2 `memcpy` and `memmove`: one kernel, without the backward loop for `memcpy`.
//!
//! The tiers of `avx2::memmove`, in the seven scratch GPRs and six scratch vector registers of
//! Win64:
//! - `0..=192B`: loads everything before the first store, so overlap needs no branch.
//! - `193..=256B`: the same, but needs eight vectors, so it saves `xmm6` and `xmm7`.
//! - `> 256B`: the 128B/iter loops copy through a single vector register instead of four. Renaming
//!   makes that equally fast, and it leaves five for the head and tail loaded up front.
//! - `>= NT_MEMCPY_THRESHOLD` (or the threshold not probed yet), except for the backward loop: the
//!   System V kernel through the bridge.

/// The backward loop of `memmove` (`src <= dst < src + n`): tail in `ymm1`, head in `ymm2..5`.
macro_rules! backward_loop {
    () => {
        concat!(
            ".p2align 4\n",
            "60:\n",
            "test r9, r9\n",
            "je 62f\n",
            "vmovdqu ymm1, ymmword ptr [r11 - 32]\n",
            "vmovdqu ymm2, ymmword ptr [rdx]\n",
            "vmovdqu ymm3, ymmword ptr [rdx + 32]\n",
            "vmovdqu ymm4, ymmword ptr [rdx + 64]\n",
            "vmovdqu ymm5, ymmword ptr [rdx + 96]\n",
            "lea rcx, [r10 - 1]\n",
            "and rcx, -32\n",
            "mov rdx, rcx\n",
            "sub rdx, r9\n",
            "mov r8, rcx\n",
            "sub r8, rax\n",
            "sub r8, 128\n",
            ".p2align 5\n",
            "61:\n",
            "vmovdqu ymm0, ymmword ptr [rdx - 32]\n",
            "vmovdqa ymmword ptr [rcx - 32], ymm0\n",
            "vmovdqu ymm0, ymmword ptr [rdx - 64]\n",
            "vmovdqa ymmword ptr [rcx - 64], ymm0\n",
            "vmovdqu ymm0, ymmword ptr [rdx - 96]\n",
            "vmovdqa ymmword ptr [rcx - 96], ymm0\n",
            "vmovdqu ymm0, ymmword ptr [rdx - 128]\n",
            "vmovdqa ymmword ptr [rcx - 128], ymm0\n",
            "add rdx, -128\n",
            "add rcx, -128\n",
            "sub r8, 128\n",
            "ja 61b\n",
            "vmovdqu ymmword ptr [r10 - 32], ymm1\n",
            "vmovdqu ymmword ptr [rax], ymm2\n",
            "vmovdqu ymmword ptr [rax + 32], ymm3\n",
            "vmovdqu ymmword ptr [rax + 64], ymm4\n",
            "vmovdqu ymmword ptr [rax + 96], ymm5\n",
            "vzeroupper\n",
            "62:\n",
            "ret\n",
        )
    };
}

/// `$overlap` goes to `60:` (in `$backward`) when the ranges overlap and need the backward loop. It
/// gets `r9 = dst - src`.
macro_rules! impl_memmove {
    ($name:ident, overlap = $overlap:literal, backward = $backward:expr) => {
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            entry_asm!(
                $name;
                "mov rax, rcx",
                "cmp r8, 32",
                "ja 20f",
                copy_1_to_32!(empty = "test r8d, r8d\nje 12f\n"),
                "12:",
                "ret",
                // 33..=64 bytes.
                ".p2align 4",
                "20:",
                "cmp r8, 64",
                "ja 30f",
                "vmovdqu ymm0, ymmword ptr [rdx]",
                "vmovdqu ymm1, ymmword ptr [rdx + r8 - 32]",
                "vmovdqu ymmword ptr [rcx], ymm0",
                "vmovdqu ymmword ptr [rcx + r8 - 32], ymm1",
                "vzeroupper",
                "ret",
                // 65..=128 bytes.
                ".p2align 4",
                "30:",
                "cmp r8, 128",
                "ja 40f",
                "vmovdqu ymm0, ymmword ptr [rdx]",
                "vmovdqu ymm1, ymmword ptr [rdx + 32]",
                "vmovdqu ymm2, ymmword ptr [rdx + r8 - 64]",
                "vmovdqu ymm3, ymmword ptr [rdx + r8 - 32]",
                "vmovdqu ymmword ptr [rcx], ymm0",
                "vmovdqu ymmword ptr [rcx + 32], ymm1",
                "vmovdqu ymmword ptr [rcx + r8 - 64], ymm2",
                "vmovdqu ymmword ptr [rcx + r8 - 32], ymm3",
                "vzeroupper",
                "ret",
                // 129..=192 bytes.
                ".p2align 4",
                "40:",
                "cmp r8, 256",
                "ja 50f",
                "vmovdqu ymm0, ymmword ptr [rdx]",
                "vmovdqu ymm1, ymmword ptr [rdx + 32]",
                "vmovdqu ymm2, ymmword ptr [rdx + 64]",
                "vmovdqu ymm3, ymmword ptr [rdx + r8 - 96]",
                "vmovdqu ymm4, ymmword ptr [rdx + r8 - 64]",
                "vmovdqu ymm5, ymmword ptr [rdx + r8 - 32]",
                "cmp r8, 192",
                "ja 45f",
                "vmovdqu ymmword ptr [rcx], ymm0",
                "vmovdqu ymmword ptr [rcx + 32], ymm1",
                "vmovdqu ymmword ptr [rcx + 64], ymm2",
                "vmovdqu ymmword ptr [rcx + r8 - 96], ymm3",
                "vmovdqu ymmword ptr [rcx + r8 - 64], ymm4",
                "vmovdqu ymmword ptr [rcx + r8 - 32], ymm5",
                "vzeroupper",
                "ret",
                // 193..=256 bytes.
                ".p2align 4",
                "45:",
                ".seh_proc {this}",
                "sub rsp, 40",
                ".seh_stackalloc 40",
                "vmovaps xmmword ptr [rsp], xmm6",
                ".seh_savexmm xmm6, 0",
                "vmovaps xmmword ptr [rsp + 16], xmm7",
                ".seh_savexmm xmm7, 16",
                ".seh_endprologue",
                "vmovdqu ymm6, ymmword ptr [rdx + 96]",
                "vmovdqu ymm7, ymmword ptr [rdx + r8 - 128]",
                "vmovdqu ymmword ptr [rcx], ymm0",
                "vmovdqu ymmword ptr [rcx + 32], ymm1",
                "vmovdqu ymmword ptr [rcx + 64], ymm2",
                "vmovdqu ymmword ptr [rcx + 96], ymm6",
                "vmovdqu ymmword ptr [rcx + r8 - 128], ymm7",
                "vmovdqu ymmword ptr [rcx + r8 - 96], ymm3",
                "vmovdqu ymmword ptr [rcx + r8 - 64], ymm4",
                "vmovdqu ymmword ptr [rcx + r8 - 32], ymm5",
                "vzeroupper",
                "vmovaps xmm6, xmmword ptr [rsp]",
                "vmovaps xmm7, xmmword ptr [rsp + 16]",
                "add rsp, 40",
                "ret",
                ".seh_endproc",
                // > 256 bytes.
                ".p2align 4",
                "50:",
                "lea r10, [rcx + r8]",
                "lea r11, [rdx + r8]",
                "mov r9, rcx",
                "sub r9, rdx",
                $overlap,
                "cmp r8, qword ptr [rip + {nt_thresh}]",
                "jae {bridge}",
                // Forward: head in `ymm1`, tail in `ymm2..5`.
                "vmovdqu ymm1, ymmword ptr [rdx]",
                "vmovdqu ymm2, ymmword ptr [r11 - 128]",
                "vmovdqu ymm3, ymmword ptr [r11 - 96]",
                "vmovdqu ymm4, ymmword ptr [r11 - 64]",
                "vmovdqu ymm5, ymmword ptr [r11 - 32]",
                "add rcx, 32",
                "and rcx, -32",
                "mov rdx, rcx",
                "sub rdx, r9",
                "mov r8, r10",
                "sub r8, rcx",
                "sub r8, 128",
                ".p2align 5",
                "51:",
                "vmovdqu ymm0, ymmword ptr [rdx]",
                "vmovdqa ymmword ptr [rcx], ymm0",
                "vmovdqu ymm0, ymmword ptr [rdx + 32]",
                "vmovdqa ymmword ptr [rcx + 32], ymm0",
                "vmovdqu ymm0, ymmword ptr [rdx + 64]",
                "vmovdqa ymmword ptr [rcx + 64], ymm0",
                "vmovdqu ymm0, ymmword ptr [rdx + 96]",
                "vmovdqa ymmword ptr [rcx + 96], ymm0",
                "sub rdx, -128",
                "sub rcx, -128",
                "sub r8, 128",
                "ja 51b",
                "vmovdqu ymmword ptr [rax], ymm1",
                "vmovdqu ymmword ptr [r10 - 128], ymm2",
                "vmovdqu ymmword ptr [r10 - 96], ymm3",
                "vmovdqu ymmword ptr [r10 - 64], ymm4",
                "vmovdqu ymmword ptr [r10 - 32], ymm5",
                "vzeroupper",
                "ret",
                $backward,
                kernel_section_align!(),
                this = sym $name,
                bridge = sym super::bridge::$name,
                nt_thresh = sym super::super::super::cache::NT_MEMCPY_THRESHOLD,
            )
        }
    };
}

impl_memmove!(memcpy, overlap = "", backward = "");
// Unsigned `dst - src < n`.
impl_memmove!(memmove, overlap = "cmp r9, r8\njb 60f", backward = backward_loop!());
