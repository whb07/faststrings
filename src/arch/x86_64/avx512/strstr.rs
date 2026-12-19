//! `x86_64` AVX-512 `strstr` tuned for zero upfront `strlen(haystack)`, 1-op short-needle
//! verification, and `O(n + m)` worst-case.
//!
//! Uses `#[unsafe(naked)]` with `zmm16..zmm18`, `zmm24`, and `k0..k4`, `k7` only (zero `vzeroupper` needed):
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Empty needle returns `haystack`; 1-byte needle tail-jumps to [`super::strchr`].
//! - Multi-byte needle (`nlen >= 2`): preloads `needle[0..nlen]` into `zmm24` with exact
//!   `k7 = bzhi(-1, nlen)` verify mask when `nlen <= 63` (page-safe), and picks two distinct
//!   probe bytes `(b0, b1)` at `(0, off)` with `off <= 63`.
//! - Runs a page-budgeted 64B/iter ZMM loop checking `NUL || (b0 && b1)` with `vpcmpeqb` +
//!   `vptestnmb` + `kortestq` across `(p & 0xfff) <= 0xf80` (proving `[p..p+64)`, `[p+off..p+off+64)`,
//!   and `[cand..cand+nlen)` all stay strictly inside the same 4 KiB page!).
//! - The page-edge chunk (`(p & 0xfff) == 0xfc0`) and the cold page-cross entry apply the second
//!   probe from the block's own `b1` mask shifted down by `off` (top `off` lanes, whose `b1` byte
//!   lies in the next block, count as candidates), so a run of `needle[0]` at a page edge no
//!   no longer charges a false positive per lane, and no load ever touches the next page.
//! - Candidate verification for `nlen <= 63` executes a single fault-suppressed `vpcmpnequb k3{k7}`
//!   when the candidate's whole 64B window stays on its page (else a scalar loop, so masked-off
//!   lanes never touch a neighbouring page), with an amortized anti-quadratic debt pointer
//!   (`orig_hay - DEBT_SLACK`, charged `DEBT_CHARGE` per false positive, plus the mismatch
//!   depth after the check) into
//!   [`crate::twoway::strstr_twoway`] for strict `O(n + m)` worst-case without false fallbacks on
//!   multi-MiB benign haystacks.

use core::arch::naked_asm;

#[must_use]
#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn strstr(_haystack: *const u8, _needle: *const u8) -> *const u8 {
    naked_asm!(
        "endbr64",
        "movzx eax, byte ptr [rsi]",
        "test al, al",
        "je 10f",
        "movzx ecx, byte ptr [rsi + 1]",
        "test cl, cl",
        "je 11f",
        // Inspect up to 64 bytes of `needle` (page-safe) to get `nlen` (`r10d`), preload `zmm24`
        // + `k7` for 1-instruction verification when `nlen <= 63`, and select `b1` at `off <= 63`.
        // `r10d = nlen` in `2..=63` (or `64` for a longer needle, whose first 64 bytes `zmm24`
        // holds) if `zmm24`/`k7` vector verify is active, else `0`.
        "xor r10d, r10d",
        "mov edx, esi",
        "and edx, 0xfff",
        "cmp edx, 0xfc0",
        "ja 12f",
        "13:",
        "vmovdqu64 zmm24, zmmword ptr [rsi]",
        "vptestnmb k0, zmm24, zmm24",
        "kmovq rdx, k0",
        "mov r8d, 63",
        "test rdx, rdx",
        "je 16f",
        "tzcnt r10, rdx", // `nlen` in `2..=63`
        "mov r9, -1",
        "bzhi r9, r9, r10",
        "kmovq k7, r9",
        "lea r8d, [r10 - 1]",
        "14:",
        "movzx ecx, byte ptr [rsi + r8]",
        "cmp cl, al",
        "jne 15f",
        "mov edx, r8d",
        "shr edx, 1",
        "movzx r9d, byte ptr [rsi + rdx]",
        "cmp r9b, al",
        "je 15f",
        "mov r8d, edx",
        "mov ecx, r9d",
        "15:",
        "vpbroadcastb zmm16, eax",
        "vpbroadcastb zmm17, ecx",
        "lea r11, [rdi - {slack}]", // amortized anti-quadratic debt pointer (4 KiB initial slack)
        "vpxorq xmm25, xmm25, xmm25", // deepest scalar-verify mismatch so far (see `439:`)
        "mov eax, edi",
        "and eax, 0xfff",
        "cmp eax, 0xf80",
        "ja 80f",
        // Tier 1: initial unaligned 64B check (`(hay & 0xfff) <= 0xf80` + `off <= 63` proves
        // `[hay..hay+64)`, `[hay+off..hay+off+64)`, and `[cand..cand+nlen)` stay on one page!).
        "vmovdqu64 zmm18, zmmword ptr [rdi]",
        "vptestnmb k1, zmm18, zmm18",
        "vpcmpeqb k2, zmm18, zmm16",
        "vpcmpeqb k2{{k2}}, zmm17, zmmword ptr [rdi + r8]",
        "kortestq k1, k2",
        "jne 25f",
        // No hit and no NUL in `[hay..hay+64)`: align `rdi` forward to 64B and enter main loop.
        "20:",
        "add rdi, 64",
        "and rdi, -64",
        "add r8, rdi", // `r8 = p2 = p + off`
        "mov eax, edi",
        "and eax, 0xfff",
        "mov edx, 0xfc0",
        "sub edx, eax", // `page_rem` in `0..=0xfc0` (multiples of 64)
        "je 60f",
        // Main 64B-aligned page-safe loop: `(p & 0xfff) <= 0xf80`, `edx >= 64`.
        ".p2align 5",
        "30:",
        "vmovdqa64 zmm18, zmmword ptr [rdi]",
        "vptestnmb k1, zmm18, zmm18",
        "vpcmpeqb k2, zmm18, zmm16",
        "vpcmpeqb k2{{k2}}, zmm17, zmmword ptr [r8]",
        "kortestq k1, k2",
        "jne 40f",
        "31:",
        "add rdi, 64",
        "add r8, 64",
        "sub edx, 64",
        "ja 30b",
        // Page-edge 64B chunk (`(p & 0xfff) == 0xfc0`, `edx == 0`): load ONLY `[rdi]`! Lane `i`
        // needs `b1` at byte `i + off`: take it from this block's `b1` mask shifted down by
        // `off`, counting the top `off` lanes (their `b1` byte is on the next page) as matches.
        "60:",
        "vmovdqa64 zmm18, zmmword ptr [rdi]",
        "vptestnmb k1, zmm18, zmm18",
        "vpcmpeqb k2, zmm18, zmm16",
        "vpcmpeqb k3, zmm18, zmm17",
        "kmovq r9, k3",
        "mov rcx, r8",
        "sub rcx, rdi",
        "shrx r9, r9, rcx",
        "mov rax, -1",
        "shrx rax, rax, rcx",
        "not rax",
        "or r9, rax",
        "kmovq k3, r9",
        "kandq k2, k2, k3",
        // Shared hit/NUL handler for both `30:` (`edx != 0`) and `60:` (`edx == 0`).
        "40:",
        "kmovq r9, k2",
        "kmovq rcx, k1",
        // Mask candidate bits before first NUL (`blsmsk` yields `-1` if `rcx == 0`; bit `first_nul`
        // is guaranteed 0 in `r9` because `needle[0] != 0`).
        "blsmsk rax, rcx",
        "and r9, rax",
        "je 45f",
        // Verify each candidate in `r9`: 1-instruction `vpcmpnequb` if `nlen <= 63` & page-safe!
        "42:",
        "tzcnt rax, r9",
        "add rax, rdi",
        "test r10d, r10d",
        "je 430f",
        "cmp r10d, 64",
        "je 427f", // needle longer than 63 bytes (`427:`); shorter ones match in one compare
        "test edx, edx",
        "je 425f",
        "422:",
        "vpcmpnequb k3{{k7}}, zmm24, zmmword ptr [rax]",
        "kortestq k3, k3",
        "je 49f",
        "44:",
        "add r11, {charge}",
        "cmp rdi, r11",
        "js 90f",
        "441:",
        "blsr r9, r9",
        "jne 42b",
        "45:",
        "kortestq k1, k1",
        "jne 39f",
        "test edx, edx",
        "jne 31b",
        // Crossed cleanly from `0xfc0..0x1000` (no NUL) into next 4 KiB page at `0x000`!
        "add rdi, 64",
        "add r8, 64",
        "mov edx, 0xfc0",
        "jmp 30b",
        // Vector verify only if the whole 64B window `[cand, cand + 64)` stays on its page.
        "425:",
        "mov ecx, eax",
        "and ecx, 0xfff",
        "add ecx, 64",
        "cmp ecx, 4096",
        "jbe 422b",
        // Cold scalar verify (needle page-edge preload skipped, or candidate window straddling a
        // 4 KiB page boundary).
        "430:",
        "kmovq k4, r9",
        "mov ecx, 1",
        "43:",
        "movzx r9d, byte ptr [rsi + rcx]",
        "test r9b, r9b",
        "je 49f",
        "cmp byte ptr [rax + rcx], r9b",
        "jne 439f",
        "inc rcx",
        "jmp 43b",
        "439:",
        "kmovq r9, k4",
        "add r11, {charge}",
        "cmp rdi, r11",
        "js 90f",
        // Charge `min(depth, deepest so far)` and keep the deepest in `xmm25`: the excess over the
        // running maximum sums to at most `nlen`, so work stays `O(n + m)`, and a near-match
        // leaves no debt ahead of the scan.
        "vmovq rax, xmm25",
        "cmp rcx, rax",
        "jbe 438f",
        "vmovq xmm25, rcx",
        "mov rcx, rax",
        "438:",
        "add r11, rcx",
        "jmp 441b",
        // Needle longer than 63 bytes: compare its first 64 bytes (all lanes of `k7`) if the
        // candidate window stays on its page, then verify the rest from byte 64.
        "427:",
        "mov ecx, eax",
        "and ecx, 0xfff",
        "add ecx, 64",
        "cmp ecx, 4096",
        "ja 430b",
        "vpcmpnequb k3{{k7}}, zmm24, zmmword ptr [rax]",
        "kortestq k3, k3",
        "jne 44b",
        "kmovq k4, r9",
        "mov ecx, 64",
        "jmp 43b",
        "49:",
        "ret",
        "39:",
        "xor eax, eax",
        "ret",
        "10:",
        "mov rax, rdi",
        "ret",
        "11:",
        "mov esi, eax",
        "jmp {strchr_fn}",
        // Tier 1 (and cold page-cross `80:`) hit/NUL handler (`[hay..hay+64)`).
        ".p2align 4",
        "25:",
        "kmovq r9, k2",
        "kmovq rdx, k1",
        "250:",
        "blsmsk rax, rdx",
        "and r9, rax",
        "je 29f",
        "27:",
        "tzcnt rax, r9",
        "add rax, rdi",
        "test r10d, r10d",
        "je 270f",
        "mov ecx, eax",
        "and ecx, 0xfff",
        "add ecx, 64",
        "cmp ecx, 4096",
        "ja 270f",
        "cmp r10d, 64",
        "je 277f", // needle longer than 63 bytes (`277:`)
        "vpcmpnequb k3{{k7}}, zmm24, zmmword ptr [rax]",
        "kortestq k3, k3",
        "je 49b",
        "28:",
        "add r11, {charge}",
        "cmp rdi, r11",
        "js 90f",
        "281:",
        "blsr r9, r9",
        "jne 27b",
        "29:",
        "test rdx, rdx",
        "jne 39b",
        "jmp 20b",
        "277:",
        "vpcmpnequb k3{{k7}}, zmm24, zmmword ptr [rax]",
        "kortestq k3, k3",
        "jne 28b",
        "kmovq k4, r9",
        "mov ecx, 64",
        "jmp 271f",
        "270:",
        "kmovq k4, r9",
        "mov ecx, 1",
        "271:",
        "movzx r9d, byte ptr [rsi + rcx]",
        "test r9b, r9b",
        "je 49b",
        "cmp byte ptr [rax + rcx], r9b",
        "jne 279f",
        "inc rcx",
        "jmp 271b",
        "279:",
        "kmovq r9, k4",
        "add r11, {charge}",
        "cmp rdi, r11",
        "js 90f",
        // Charge `min(depth, deepest so far)` and keep the deepest in `xmm25`: the excess over the
        // running maximum sums to at most `nlen`, so work stays `O(n + m)`, and a near-match
        // leaves no debt ahead of the scan.
        "vmovq rax, xmm25",
        "cmp rcx, rax",
        "jbe 278f",
        "vmovq xmm25, rcx",
        "mov rcx, rax",
        "278:",
        "add r11, rcx",
        "jmp 281b",
        // Long needle (no NUL in `needle[0..64)`): verify each candidate's first 64 bytes with
        // `zmm24` (all lanes), then the rest in the scalar loop.
        "16:",
        "mov r10d, 64",
        "kxnorq k7, k7, k7",
        "jmp 14b",
        // Cold page-edge needle (`(needle & 0xfff) > 0xfc0`): align down to 64B (strictly page-safe!).
        // - If a NUL appears before page end (`rdx != 0`): the whole needle is on this page. Skip
        //   the `zmm24` preload (a masked load there would touch the next page) and verify every
        //   candidate with the scalar loop (`r10d = 0`).
        // - If no NUL before page end (`rdx == 0`): next page is guaranteed mapped, so `[rsi..rsi+64)` is safe!
        ".p2align 4",
        "12:",
        "mov r9, rsi",
        "and r9, -64",
        "mov ecx, esi",
        "and ecx, 63",
        "vmovdqa64 zmm24, zmmword ptr [r9]",
        "vptestnmb k0, zmm24, zmm24",
        "kmovq rdx, k0",
        "shrx rdx, rdx, rcx",
        "test rdx, rdx",
        "je 13b",
        "tzcnt r10, rdx", // `nlen` in `2..=62`
        "lea r8d, [r10 - 1]",
        "xor r10d, r10d",
        "jmp 14b",
        // Cold page-cross entry: `(hay & 0xfff) > 0xf80`.
        ".p2align 4",
        "80:",
        "mov rax, rdi",
        "and rax, -64",
        "mov ecx, edi",
        "and ecx, 63",
        "vmovdqa64 zmm18, zmmword ptr [rax]",
        "vptestnmb k1, zmm18, zmm18",
        "vpcmpeqb k2, zmm18, zmm16",
        "vpcmpeqb k3, zmm18, zmm17",
        "kmovq r9, k2",
        // Second probe from this block's own `b1` mask (`r8 = off` here; top `off` lanes count
        // as matches), then shift both masks down to `hay`.
        "kmovq rax, k3",
        "shrx rax, rax, r8",
        "mov rdx, -1",
        "shrx rdx, rdx, r8",
        "not rdx",
        "or rax, rdx",
        "and r9, rax",
        "kmovq rdx, k1",
        "shrx r9, r9, rcx",
        "shrx rdx, rdx, rcx",
        "jmp 250b",
        // Anti-quadratic Two-Way fallback (`O(n + m)`): tail-call `strstr_twoway(p, needle)`.
        ".p2align 4",
        "90:",
        "jmp {twoway_fn}",
        kernel_section_align!(),
        strchr_fn = sym super::strchr,
        twoway_fn = sym crate::twoway::strstr_twoway,
        slack = const crate::twoway::DEBT_SLACK,
        charge = const crate::twoway::DEBT_CHARGE,
    )
}
