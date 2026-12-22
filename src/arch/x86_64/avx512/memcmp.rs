//! `x86_64` AVX-512 `memcmp` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with `zmm16..zmm20` and `k0..k3` only (zero `vzeroupper` needed):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `1..=128B` (~85% of fleet): two masked, fault-suppressed 64B lanes over the first and last
//!   `min(n, 64)` bytes. No size branch and no equal/diff branch: a mispredict costs ~9 ns on Emerald
//!   Rapids, several times the compare itself. If either 64B head window crosses a 4 KiB page, it
//!   tail-calls the mask-free `avx2::memcmp`.
//! - `n == 0` shares the `> 128B` branch and returns 0 without touching either pointer (C23
//!   zero-length safe, including null).
//! - `> 128B`: 256B/iter `vpxorq` + `vpternlogq(0xFE)` loop, then one fused check of the last
//!   `1..=256B` in four in-bounds lanes, resolved without branches.

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memcmp(_a: *const u8, _b: *const u8, _n: usize) -> i32 {
    naked_asm!(
        "endbr64",
        // `n - 1 > 127` (unsigned) sends both `n > 128` and `n == 0` away with one branch.
        "lea r8, [rdx - 1]",
        "cmp r8, 127",
        "ja 30f",
        "lea eax, [rdi + 63]",
        "xor eax, edi",
        "lea ecx, [rsi + 63]",
        "xor ecx, esi",
        "or eax, ecx",
        "test eax, 0x1000",
        "jne 60f",
        // `k1` = low `min(n, 64)` bits. Tail lane at `r8 = max(n - 64, 0)`.
        "mov rax, -1",
        "bzhi rax, rax, rdx",
        "kmovq k1, rax",
        "xor r9d, r9d",
        "sub r8, 63",
        "cmovb r8, r9",
        "vmovdqu8 zmm16{{k1}}{{z}}, zmmword ptr [rdi]",
        "vmovdqu8 zmm17{{k1}}{{z}}, zmmword ptr [rdi + r8]",
        "vpcmpneqb k2{{k1}}, zmm16, zmmword ptr [rsi]",
        "vpcmpneqb k3{{k1}}, zmm17, zmmword ptr [rsi + r8]",
        // Offset of the first difference: head lane, else tail lane, else `r8` (an equal byte).
        "kmovq rcx, k3",
        "kmovq rax, k2",
        "tzcnt rcx, rcx",
        "cmovc rcx, r9",
        "add rcx, r8",
        "tzcnt rax, rax",
        "cmovc rax, rcx",
        "41:",
        "movzx ecx, byte ptr [rsi + rax]",
        "movzx eax, byte ptr [rdi + rax]",
        "sub eax, ecx",
        "ret",
        // Cold: a 64B head window crosses a 4 KiB page.
        "60:",
        "jmp {avx2_memcmp}",
        ".p2align 6",
        "30:",
        "test rdx, rdx",
        "je 39f",
        "lea r8, [rdi + rdx - 128]",
        "lea r9, [rsi + rdx - 128]",
        "lea r10, [r8 - 128]",
        "cmp rdi, r10",
        "jae 35f",
        ".p2align 5",
        "31:",
        "vmovdqu64 zmm16, zmmword ptr [rdi]",
        "vpxorq zmm16, zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rdi + 64]",
        "vpxorq zmm17, zmm17, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm18, zmmword ptr [rdi + 128]",
        "vpxorq zmm18, zmm18, zmmword ptr [rsi + 128]",
        "vmovdqu64 zmm19, zmmword ptr [rdi + 192]",
        "vpxorq zmm19, zmm19, zmmword ptr [rsi + 192]",
        "vporq zmm20, zmm16, zmm17",
        "vpternlogq zmm20, zmm18, zmm19, 0xfe",
        "vptestmq k0, zmm20, zmm20",
        "kortestw k0, k0",
        "jne 45f",
        "add rdi, 256",
        "add rsi, 256",
        "cmp rdi, r10",
        "jb 31b",
        "35:",
        // `1..=256` bytes left: lanes at `rdi` (at most `end - 128`), `+64`, `end - 128`, `end - 64`.
        "cmp rdi, r8",
        "cmova rdi, r8",
        "cmova rsi, r9",
        "vmovdqu64 zmm16, zmmword ptr [rdi]",
        "vpxorq zmm16, zmm16, zmmword ptr [rsi]",
        "vmovdqu64 zmm17, zmmword ptr [rdi + 64]",
        "vpxorq zmm17, zmm17, zmmword ptr [rsi + 64]",
        "vmovdqu64 zmm18, zmmword ptr [r8]",
        "vpxorq zmm18, zmm18, zmmword ptr [r9]",
        "vmovdqu64 zmm19, zmmword ptr [r8 + 64]",
        "vpxorq zmm19, zmm19, zmmword ptr [r9 + 64]",
        "vporq zmm20, zmm16, zmm17",
        "vpternlogq zmm20, zmm18, zmm19, 0xfe",
        "vptestmq k0, zmm20, zmm20",
        "kortestw k0, k0",
        "jne 46f",
        "39:",
        "xor eax, eax",
        "ret",
        // First difference among the lanes at `rdi`, `rdi + 64`, `r8`, `r8 + 64`, in that order.
        ".p2align 4",
        "45:",
        "lea r8, [rdi + 128]",
        "46:",
        "vptestmb k0, zmm19, zmm19",
        "vptestmb k1, zmm18, zmm18",
        "vptestmb k2, zmm17, zmm17",
        "vptestmb k3, zmm16, zmm16",
        "sub r8, rdi",
        "kmovq rax, k0",
        "tzcnt rcx, rax",
        "add ecx, 64",
        "kmovq rax, k1",
        "tzcnt rax, rax",
        "cmovc rax, rcx",
        "lea rcx, [r8 + rax]",
        "kmovq rax, k2",
        "tzcnt rax, rax",
        "lea rax, [rax + 64]",
        "cmovc rax, rcx",
        "kmovq rdx, k3",
        "tzcnt rdx, rdx",
        "cmovnc rax, rdx",
        "jmp 41b",
        kernel_section_align!(),
        avx2_memcmp = sym super::super::avx2::memcmp,
    )
}
