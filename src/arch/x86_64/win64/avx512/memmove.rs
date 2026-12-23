//! Win64 AVX-512 `memcpy` and `memmove`: one kernel, without the backward loop for `memcpy`.
//!
//! - `0..=512B`: the tiers of `avx512::memcpy` in the registers Win64 lets a callee clobber. Loads
//!   everything before the first store, so overlap needs no branch. Merging `33..=128B` and
//!   `129..=512B` into one branchless class each gained nothing.
//! - `> 512B`: 64B-aligned 256B/iter loops, with the head and tail loaded up front.
//! - `>= BULK`, forward: the same loop with prefetches. While both buffers fit the L1D they cost 20%.
//! - `>= NT_MEMCPY_THRESHOLD`, unless the ranges overlap: non-temporal stores. The first call to get
//!   there finds the threshold not probed yet and takes the System V kernel through the bridge.
//!
//! GB/s for 64 KiB to 64 MiB on a Xeon 8581C VM with Windows Server 2025:
//!
//! | | in the L2 | not cached |
//! |---|---|---|
//! | temporal loop | 50 | 6.9 to 7.6 |
//! | with prefetches 768B ahead | 53 to 56 | 8.1 to 8.7 |
//! | non-temporal loop | | 9.4 to 10.5 |
//! | with prefetches 1 KiB and 4 KiB ahead | | 13.5 to 14.2 |
//! | `rep movsb` | 53 to 56 | 7.2 to 7.8 |
//!
//! `rep movsb` in place of the non-temporal loop takes 1.9x as long for 4 to 128 MiB that are not
//! cached, 1.0x to 2.0x on buffers just used, and 1.1x to 1.2x into fresh pages. Its one win is 12%
//! for 4 MiB copied back and forth.

/// Where the bulk path starts: twice this no longer fits the 48 KiB L1D.
pub(super) const BULK: usize = 24 << 10;

/// Copies 256 bytes from `rdx` to the 64B-aligned `rcx`, advances both and takes them off `r8`, whose
/// flags the caller branches on.
macro_rules! copy_256 {
    ($store:literal) => {
        concat!(
            "vmovdqu64 zmm16, zmmword ptr [rdx]\n",
            "vmovdqu64 zmm17, zmmword ptr [rdx + 64]\n",
            "vmovdqu64 zmm18, zmmword ptr [rdx + 128]\n",
            "vmovdqu64 zmm19, zmmword ptr [rdx + 192]\n",
            $store, " zmmword ptr [rcx], zmm16\n",
            $store, " zmmword ptr [rcx + 64], zmm17\n",
            $store, " zmmword ptr [rcx + 128], zmm18\n",
            $store, " zmmword ptr [rcx + 192], zmm19\n",
            "add rdx, 256\n",
            "add rcx, 256\n",
            "sub r8, 256\n",
        )
    };
}

/// The backward loop of `memmove` (`src <= dst < src + n`): head in `zmm20..23`, tail in `zmm24`.
macro_rules! backward_loop {
    () => {
        concat!(
            ".p2align 4\n",
            "60:\n",
            "test r9, r9\n",
            "je 62f\n",
            "vmovdqu64 zmm20, zmmword ptr [rdx]\n",
            "vmovdqu64 zmm21, zmmword ptr [rdx + 64]\n",
            "vmovdqu64 zmm22, zmmword ptr [rdx + 128]\n",
            "vmovdqu64 zmm23, zmmword ptr [rdx + 192]\n",
            "vmovdqu64 zmm24, zmmword ptr [r11 - 64]\n",
            "lea rcx, [r10 - 1]\n",
            "and rcx, -64\n",
            "mov rdx, rcx\n",
            "sub rdx, r9\n",
            "lea r8, [rcx - 256]\n",
            "sub r8, rax\n",
            ".p2align 6\n",
            "61:\n",
            "vmovdqu64 zmm16, zmmword ptr [rdx - 256]\n",
            "vmovdqu64 zmm17, zmmword ptr [rdx - 192]\n",
            "vmovdqu64 zmm18, zmmword ptr [rdx - 128]\n",
            "vmovdqu64 zmm19, zmmword ptr [rdx - 64]\n",
            "vmovdqa64 zmmword ptr [rcx - 256], zmm16\n",
            "vmovdqa64 zmmword ptr [rcx - 192], zmm17\n",
            "vmovdqa64 zmmword ptr [rcx - 128], zmm18\n",
            "vmovdqa64 zmmword ptr [rcx - 64], zmm19\n",
            "sub rdx, 256\n",
            "sub rcx, 256\n",
            "sub r8, 256\n",
            "ja 61b\n",
            "vmovdqu64 zmmword ptr [r10 - 64], zmm24\n",
            "vmovdqu64 zmmword ptr [rax], zmm20\n",
            "vmovdqu64 zmmword ptr [rax + 64], zmm21\n",
            "vmovdqu64 zmmword ptr [rax + 128], zmm22\n",
            "vmovdqu64 zmmword ptr [rax + 192], zmm23\n",
            "62:\n",
            "ret\n",
        )
    };
}

/// `$overlap` goes to `60:` (in `$backward`) when the ranges overlap and need the backward loop, and
/// `$nt_overlap` to `71:` when they overlap at all. Both get `r9 = dst - src`. `$first` and `$second`
/// are the stores for `33..=64B`; see `copy_33_512!` in `avx512` for their order.
macro_rules! impl_memmove {
    ($name:ident, stores = [$first:literal, $second:literal], overlap = $overlap:literal, nt_overlap = $nt_overlap:literal, backward = $backward:expr) => {
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            entry_asm_avx512!(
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
                "vmovdqu64 ymm16, ymmword ptr [rdx]",
                "vmovdqu64 ymm17, ymmword ptr [rdx + r8 - 32]",
                $first,
                $second,
                "ret",
                // 65..=128 bytes.
                ".p2align 4",
                "30:",
                "cmp r8, 128",
                "ja 40f",
                "vmovdqu64 zmm16, zmmword ptr [rdx]",
                "vmovdqu64 zmm17, zmmword ptr [rdx + r8 - 64]",
                "vmovdqu64 zmmword ptr [rcx], zmm16",
                "vmovdqu64 zmmword ptr [rcx + r8 - 64], zmm17",
                "ret",
                // 129..=256 bytes.
                ".p2align 4",
                "40:",
                "cmp r8, 256",
                "ja 45f",
                "vmovdqu64 zmm16, zmmword ptr [rdx]",
                "vmovdqu64 zmm17, zmmword ptr [rdx + 64]",
                "vmovdqu64 zmm18, zmmword ptr [rdx + r8 - 128]",
                "vmovdqu64 zmm19, zmmword ptr [rdx + r8 - 64]",
                "vmovdqu64 zmmword ptr [rcx], zmm16",
                "vmovdqu64 zmmword ptr [rcx + 64], zmm17",
                "vmovdqu64 zmmword ptr [rcx + r8 - 128], zmm18",
                "vmovdqu64 zmmword ptr [rcx + r8 - 64], zmm19",
                "ret",
                // 257..=512 bytes.
                ".p2align 4",
                "45:",
                "cmp r8, 512",
                "ja 50f",
                "vmovdqu64 zmm16, zmmword ptr [rdx]",
                "vmovdqu64 zmm17, zmmword ptr [rdx + 64]",
                "vmovdqu64 zmm18, zmmword ptr [rdx + 128]",
                "vmovdqu64 zmm19, zmmword ptr [rdx + 192]",
                "vmovdqu64 zmm20, zmmword ptr [rdx + r8 - 256]",
                "vmovdqu64 zmm21, zmmword ptr [rdx + r8 - 192]",
                "vmovdqu64 zmm22, zmmword ptr [rdx + r8 - 128]",
                "vmovdqu64 zmm23, zmmword ptr [rdx + r8 - 64]",
                "vmovdqu64 zmmword ptr [rcx], zmm16",
                "vmovdqu64 zmmword ptr [rcx + 64], zmm17",
                "vmovdqu64 zmmword ptr [rcx + 128], zmm18",
                "vmovdqu64 zmmword ptr [rcx + 192], zmm19",
                "vmovdqu64 zmmword ptr [rcx + r8 - 256], zmm20",
                "vmovdqu64 zmmword ptr [rcx + r8 - 192], zmm21",
                "vmovdqu64 zmmword ptr [rcx + r8 - 128], zmm22",
                "vmovdqu64 zmmword ptr [rcx + r8 - 64], zmm23",
                "ret",
                // > 512 bytes: head in `zmm20` and tail in `zmm21..24`, the rest from the 64B-aligned `rcx`.
                ".p2align 4",
                "50:",
                "lea r10, [rcx + r8]",
                "lea r11, [rdx + r8]",
                "mov r9, rcx",
                "sub r9, rdx",
                $overlap,
                "vmovdqu64 zmm20, zmmword ptr [rdx]",
                "vmovdqu64 zmm21, zmmword ptr [r11 - 256]",
                "vmovdqu64 zmm22, zmmword ptr [r11 - 192]",
                "vmovdqu64 zmm23, zmmword ptr [r11 - 128]",
                "vmovdqu64 zmm24, zmmword ptr [r11 - 64]",
                "add rcx, 64",
                "and rcx, -64",
                "mov rdx, rcx",
                "sub rdx, r9",
                "cmp r8, {bulk}",
                "jae 70f",
                "lea r8, [r10 - 256]",
                "sub r8, rcx",
                ".p2align 5",
                "51:",
                copy_256!("vmovdqa64"),
                "ja 51b",
                "52:",
                "vmovdqu64 zmmword ptr [rax], zmm20",
                "vmovdqu64 zmmword ptr [r10 - 256], zmm21",
                "vmovdqu64 zmmword ptr [r10 - 192], zmm22",
                "vmovdqu64 zmmword ptr [r10 - 128], zmm23",
                "vmovdqu64 zmmword ptr [r10 - 64], zmm24",
                "ret",
                // Bulk: the same loop with prefetches, for as long as they stay inside the buffers.
                ".p2align 4",
                "70:",
                "mov r11, qword ptr [rip + {nt_thresh}]",
                "cmp r8, r11",
                "jae 72f",
                "71:",
                "lea r8, [r10 - 256 - 768]",
                "sub r8, rcx",
                ".p2align 6",
                "73:",
                prefetch_256!("prefetcht0", "rdx + 768"),
                prefetch_256!("prefetchw", "rcx + 768"),
                copy_256!("vmovdqa64"),
                "ja 73b",
                "add r8, 768",
                "jmp 51b",
                // Non-temporal.
                ".p2align 4",
                "72:",
                "test r11, r11",
                "je 79f",
                $nt_overlap,
                "lea r8, [r10 - 256 - 4096]",
                "sub r8, rcx",
                ".p2align 6",
                "74:",
                prefetch_256!("prefetcht0", "rdx + 1024"),
                prefetch_256!("prefetcht1", "rdx + 4096"),
                copy_256!("vmovntdq"),
                "ja 74b",
                "add r8, 4096",
                ".p2align 5",
                "75:",
                copy_256!("vmovntdq"),
                "ja 75b",
                "sfence",
                "jmp 52b",
                // The threshold is not probed yet: the System V kernel does that.
                "79:",
                "mov rcx, rax",
                "mov rdx, rax",
                "sub rdx, r9",
                "jmp {bridge}",
                $backward,
                kernel_section_align!(),
                bridge = sym super::bridge::$name,
                bulk = const BULK,
                nt_thresh = sym super::super::super::cache::NT_MEMCPY_THRESHOLD,
            )
        }
    };
}

impl_memmove!(
    memcpy,
    stores = [
        "vmovdqu64 ymmword ptr [rcx + r8 - 32], ymm17",
        "vmovdqu64 ymmword ptr [rcx], ymm16"
    ],
    overlap = "",
    nt_overlap = "",
    backward = ""
);
impl_memmove!(
    memmove,
    stores = [
        "vmovdqu64 ymmword ptr [rcx], ymm16",
        "vmovdqu64 ymmword ptr [rcx + r8 - 32], ymm17"
    ],
    // Unsigned `dst - src < n`.
    overlap = "cmp r9, r8\njb 60f",
    nt_overlap = "mov r11, r9\nneg r11\ncmp r11, r8\njb 71b",
    backward = backward_loop!()
);
