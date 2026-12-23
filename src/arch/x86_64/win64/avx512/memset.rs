//! Win64 AVX-512 `memset`: the tiers of `avx512::memset` in the registers Win64 lets a callee clobber,
//! with two additions, and the System V kernel for the rest.
//!
//! - `1..=128B`: masked stores do not forward to a load, so the first 8 bytes are stored again without
//!   a mask. On the fleet mix that costs 0.16 ns, and reading `dst` back takes 5.6 instead of 8.1 ns.
//! - `>= BULK`: the loop prefetches 4 KiB ahead, for 11.4 instead of 9.3 GB/s when the buffer is not
//!   cached (Xeon 8581C VM, Windows Server 2025).
//! - The System V kernel takes over through the bridge for `1..=128B` when the 64 bytes at `dst` cross
//!   a page, and from `NT_MEMSET_THRESHOLD` up (or with the threshold not probed yet).
//!
//! `rep stosb` in place of the non-temporal loop takes 2.2x as long for 64 MiB and more that are not
//! cached, and 1.3x to 2.0x for 128 MiB and more just written. It is up to 2.9x faster for 64 MiB that
//! are still in the L3, but so is any temporal fill: see `compute_nt_thresholds`.

/// Where the bulk path starts: more than this does not fit the 48 KiB L1D.
pub(super) const BULK: usize = 48 << 10;

#[unsafe(naked)]
pub unsafe extern "C" fn memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    entry_asm_avx512!(
        memset;
        "mov rax, rcx",
        "vpbroadcastb zmm16, edx",
        // `n - 1 > 127` (unsigned) sends both `n > 128` and `n == 0` away with one branch.
        "lea r9, [r8 - 1]",
        "cmp r9, 127",
        "ja 30f",
        "mov r10d, ecx",
        "and r10d, 0xfff",
        "cmp r10d, 0xfc0",
        "ja {bridge}",
        // 1..=128 bytes: masked stores of `min(n, 64)` bytes at `dst + max(n - 64, 0)` and `dst`.
        "mov r11, -1",
        "bzhi r11, r11, r8",
        "kmovq k1, r11",
        "xor r10d, r10d",
        "sub r9, 63",
        "cmovb r9, r10",
        "vmovdqu8 zmmword ptr [rcx + r9]{{k1}}, zmm16",
        "vmovdqu8 zmmword ptr [rcx]{{k1}}, zmm16",
        // Masked stores do not forward: repeat the first 8 bytes with a plain store, into the caller's
        // home space for `n < 8`.
        "lea r10, [rsp + 8]",
        "cmp r8d, 8",
        "cmovae r10, rcx",
        "vmovq qword ptr [r10], xmm16",
        "ret",
        // 0 or > 128 bytes.
        ".p2align 5",
        "30:",
        "test r8, r8",
        "je 31f",
        "cmp r8, 256",
        "ja 50f",
        // 129..=256 bytes.
        "vmovdqu64 zmmword ptr [rcx + r8 - 128], zmm16",
        "vmovdqu64 zmmword ptr [rcx + r8 - 64], zmm16",
        "vmovdqu64 zmmword ptr [rcx + 64], zmm16",
        "vmovdqu64 zmmword ptr [rcx], zmm16",
        "31:",
        "ret",
        // > 256 bytes.
        ".p2align 6",
        "50:",
        "cmp r8, {bulk}",
        "jae 70f",
        "lea r8, [rcx + r8 - 64]", // last 64B
        "vmovdqu64 zmmword ptr [rcx], zmm16",
        "add rcx, 64",
        "and rcx, -64",
        "lea rdx, [r8 - 192]", // loop while more than 256B remain
        "cmp rcx, rdx",
        "jae 53f",
        ".p2align 5",
        "51:",
        "vmovdqa64 zmmword ptr [rcx], zmm16",
        "vmovdqa64 zmmword ptr [rcx + 64], zmm16",
        "vmovdqa64 zmmword ptr [rcx + 128], zmm16",
        "vmovdqa64 zmmword ptr [rcx + 192], zmm16",
        "add rcx, 256",
        "cmp rcx, rdx",
        "jb 51b",
        // Last `1..=256` bytes from the aligned `rcx`: a branch on what is left would mispredict.
        "53:",
        "lea r9, [rcx + 64]",
        "lea r10, [rcx + 128]",
        "cmp rcx, r8",
        "cmova rcx, r8",
        "cmp r9, r8",
        "cmova r9, r8",
        "cmp r10, r8",
        "cmova r10, r8",
        "vmovdqu64 zmmword ptr [rcx], zmm16",
        "vmovdqu64 zmmword ptr [r9], zmm16",
        "vmovdqu64 zmmword ptr [r10], zmm16",
        "vmovdqu64 zmmword ptr [r8], zmm16",
        "ret",
        // Bulk: the same loop with prefetches, for as long as they stay inside the buffer.
        ".p2align 4",
        "70:",
        "cmp r8, qword ptr [rip + {nt_thresh}]",
        "jae {bridge}",
        "lea r8, [rcx + r8 - 64]",
        "vmovdqu64 zmmword ptr [rcx], zmm16",
        "add rcx, 64",
        "and rcx, -64",
        "lea rdx, [r8 - 192 - 4096]",
        ".p2align 6",
        "71:",
        prefetch_256!("prefetchw", "rcx + 4096"),
        "vmovdqa64 zmmword ptr [rcx], zmm16",
        "vmovdqa64 zmmword ptr [rcx + 64], zmm16",
        "vmovdqa64 zmmword ptr [rcx + 128], zmm16",
        "vmovdqa64 zmmword ptr [rcx + 192], zmm16",
        "add rcx, 256",
        "cmp rcx, rdx",
        "jb 71b",
        "add rdx, 4096",
        "jmp 51b",
        kernel_section_align!(),
        bridge = sym super::bridge::memset,
        bulk = const BULK,
        nt_thresh = sym super::super::super::cache::NT_MEMSET_THRESHOLD,
    )
}
