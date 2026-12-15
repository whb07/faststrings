//! `x86_64` AVX-512 `memmem` tuned for short/medium/long needles with `O(n + m)` worst-case.
//!
//! Uses `#[unsafe(naked)]` with `zmm16..zmm17`, `zmm20`, `zmm24`, and `k1..k4`, `k7` only (zero `vzeroupper` needed):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - `nlen == 0` returns `haystack` without dereferencing; `nlen > hlen` returns null.
//! - `nlen == 1` tail-jumps directly to [`super::memchr`].
//! - `nlen <= 64`: preloads needle into `zmm24` with fault-suppressed `vmovdqu8 zmm24{k7}{z}`
//!   for 1-instruction `vpcmpnequb k4{k7}` verification (zero size branches, strictly in-bounds!).
//! - `span <= 64`: 100% fault-suppressed masked ZMM 2-byte prefilter (eliminates scalar loop
//!   for all tiny `span` `1..=64`!).
//! - `span > 64`: 64B/iter ZMM `vpcmpeqb` + masked `vpcmpeqb` prefilter + overlapping final 64B
//!   vector, with a 64-mismatch anti-quadratic budget into [`crate::twoway::memmem_twoway`].

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memmem(
    _haystack: *const u8,
    _hlen: usize,
    _needle: *const u8,
    _nlen: usize,
) -> *const u8 {
    naked_asm!(
        "endbr64",
        "test rcx, rcx",
        "je 10f",
        "cmp rcx, rsi",
        "ja 11f",
        "cmp rcx, 1",
        "je 12f",
        // `2 <= nlen <= hlen`: compute `span = hlen - nlen + 1 >= 1` in `rsi`.
        "sub rsi, rcx",
        "inc rsi",
        // Pick two probe bytes: `b0 = needle[0]` (`al`), `b1 = needle[off]` (`r9b`).
        "movzx eax, byte ptr [rdx]",
        "lea r8, [rcx - 1]",
        "movzx r9d, byte ptr [rdx + r8]",
        "cmp r9b, al",
        "jne 15f",
        "cmp rcx, 2",
        "je 15f",
        "mov r10, rcx",
        "shr r10, 1",
        "movzx r11d, byte ptr [rdx + r10]",
        "cmp r11b, al",
        "je 14f",
        "mov r8, r10",
        "mov r9d, r11d",
        "jmp 15f",
        "14:",
        "movzx r11d, byte ptr [rdx + 1]",
        "cmp r11b, al",
        "je 15f",
        "mov r8d, 1",
        "mov r9d, r11d",
        "15:",
        "add r8, rdi", // `r8 = p2 = hay + off`
        "vpbroadcastb zmm16, eax",
        "vpbroadcastb zmm17, r9d",
        // Preload `needle` into `zmm24` + `k7` if `nlen <= 64` (strictly in-bounds, fault-suppressed!).
        "cmp rcx, 64",
        "ja 16f",
        "mov r10, -1",
        "bzhi r10, r10, rcx",
        "kmovq k7, r10",
        "vmovdqu8 zmm24{{k7}}{{z}}, zmmword ptr [rdx]",
        "16:",
        "mov r11d, 64", // anti-quadratic false-positive budget
        "cmp rsi, 64",
        "ja 30f",
        // `1 <= span <= 64`: one-shot fault-suppressed masked ZMM 2-byte prefilter!
        "mov r10, -1",
        "bzhi r10, r10, rsi",
        "kmovq k1, r10",
        "vpcmpeqb k2{{k1}}, zmm16, zmmword ptr [rdi]",
        "vpcmpeqb k3{{k1}}, zmm17, zmmword ptr [r8]",
        "kandq k3, k2, k3",
        "kmovq r9, k3",
        "test r9, r9",
        "je 11f",
        "cmp rcx, 2",
        "je 49f",
        "cmp rcx, 64",
        "ja 25f",
        "21:",
        "tzcnt rax, r9",
        "add rax, rdi",
        "vpcmpnequb k4{{k7}}, zmm24, zmmword ptr [rax]",
        "kortestq k4, k4",
        "je 48f",
        "blsr r9, r9",
        "jne 21b",
        "11:",
        "xor eax, eax",
        "ret",
        "10:",
        "mov rax, rdi",
        "ret",
        "12:",
        "movzx eax, byte ptr [rdx]",
        "mov rdx, rsi",
        "mov esi, eax",
        "jmp {memchr_fn}",
        // `span <= 64` with `nlen > 64`: reuse `45:` ZMM verify loop (`r11d = 65` cannot trip `50:`
        // on <= 64 candidates; exhaustion enters `31:` where `sub rsi, 64` hits 0 -> NULL).
        "25:",
        "mov esi, 64",
        "mov r11d, 65",
        "jmp 45f",
        // Hot path `span > 64`: 64B/iter ZMM 2-byte prefilter + overlapping final 64B vector.
        // 64B alignment keeps the 37B loop inside a single 64B cache line / DSB window.
        ".p2align 6",
        "30:",
        "vpcmpeqb k1, zmm16, zmmword ptr [rdi]",
        "vpcmpeqb k2{{k1}}, zmm17, zmmword ptr [r8]",
        "kortestq k2, k2",
        "jne 40f",
        "31:",
        "add rdi, 64",
        "add r8, 64",
        "sub rsi, 64",
        "cmp rsi, 64",
        "jae 30b",
        "test rsi, rsi",
        "je 11b",
        // Final overlapping 64B vector covering remaining `1..=63` start positions (strictly in-bounds).
        "lea r10, [rsi - 64]",
        "add rdi, r10",
        "add r8, r10",
        "mov esi, 64",
        "jmp 30b",
        // Candidate verification (`k2 != 0`, preserves `rdi, rsi, rdx, rcx, r8, r11`).
        ".p2align 4",
        "40:",
        "kmovq r9, k2",
        "cmp rcx, 2",
        "je 49f",
        "cmp rcx, 64",
        "ja 45f",
        // `3 <= nlen <= 64`: 1-instruction fault-suppressed `vpcmpnequb k4{k7}` verification!
        "41:",
        "tzcnt rax, r9",
        "add rax, rdi",
        "vpcmpnequb k4{{k7}}, zmm24, zmmword ptr [rax]",
        "kortestq k4, k4",
        "je 48f",
        "dec r11",
        "je 50f",
        "blsr r9, r9",
        "jne 41b",
        "jmp 31b",
        // `nlen > 64`: 64B/iter ZMM verification loop.
        "45:",
        "tzcnt rax, r9",
        "add rax, rdi",
        "xor r10d, r10d",
        "sub rcx, 64",
        "46:",
        "vmovdqu64 zmm20, zmmword ptr [rax + r10]",
        "vpcmpneqb k4, zmm20, zmmword ptr [rdx + r10]",
        "kortestq k4, k4",
        "jne 47f",
        "add r10, 64",
        "cmp r10, rcx",
        "jb 46b",
        "vmovdqu64 zmm20, zmmword ptr [rax + rcx]",
        "vpcmpneqb k4, zmm20, zmmword ptr [rdx + rcx]",
        "kortestq k4, k4",
        "jne 47f",
        "ret",
        "47:",
        "add rcx, 64",
        "dec r11",
        "je 50f",
        "blsr r9, r9",
        "jne 45b",
        "jmp 31b",
        "49:",
        "tzcnt rax, r9",
        "add rax, rdi",
        "48:",
        "ret",
        // Anti-quadratic Two-Way fallback (`O(n + m)`): tail-call `memmem_twoway(p, rem + nlen - 1, needle, nlen)`.
        ".p2align 4",
        "50:",
        "lea rsi, [rsi + rcx - 1]",
        "jmp {twoway_fn}",
        memchr_fn = sym super::memchr,
        twoway_fn = sym crate::twoway::memmem_twoway,
    )
}
