//! `x86_64` AVX2 `strstr` tuned for zero upfront `strlen(haystack)`, 1-op short-needle
//! verification, and `O(n + m)` worst-case.
//!
//! Uses `#[unsafe(naked)]`:
//! - Starts with `endbr64` for Intel CET IBT compatibility.
//! - Empty needle (`needle[0] == 0`) returns `haystack` immediately; 1-byte needle tail-jumps
//!   directly to [`super::strchr`].
//! - Multi-byte needle (`nlen >= 2`): selects `b0 = needle[0]` and a distinct second byte `b1`
//!   at `off` in `1..=15` (if one exists within the first 16 bytes of `needle`).
//! - When `needle[0..16)` is page-safe and contains the terminating NUL (`nlen` in `2..=15`),
//!   preloads `needle[0..16)` into `xmm8` and its exact mask `(1 << nlen) - 1` into `xmm10`,
//!   verifying every page-safe candidate in a single 16B `vpcmpeqb` + `vpmovmskb` (no scalar loop).
//! - Runs a page-budgeted 32B/iter AVX2 loop checking `NUL || (b0 && b1)` with ONE `vpmovmskb`
//!   per 32 bytes across 127 out of every 128 aligned chunks per 4 KiB page (`(p & 0xfff) <= 0xfc0`,
//!   proving `[p..p+32)`, `[p+off..p+off+32)`, and `[cand..cand+16)` stay strictly on one page).
//! - At the final 32B chunk of a 4 KiB page (`0xfe0..0x1000`), loads only `[p]` (strictly page-safe),
//!   never reading across a 4 KiB guard page past the terminating NUL.
//! - For longer needles (`nlen >= 16`), lazily checks whether `needle[0..32)` is page-safe and
//!   NUL-free on the first main-loop candidate and compares 32 bytes in one `vpcmpeqb` when so;
//!   otherwise a scalar loop verifies. An amortized anti-quadratic debt pointer
//!   (`orig_hay - DEBT_SLACK`, see [`crate::twoway::DEBT_SLACK`]) tail-calls
//!   [`crate::twoway::strstr_twoway`] (`O(n + m)`).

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
        // Select probe byte `b1` (`cl`) at `off = min(nlen - 1, 15)` (last byte of `needle[..16]`),
        // falling back to `off / 2` if `needle[off] == needle[0]`. Keeping `off <= 15` guarantees
        // `[p + off .. p + off + 32)` stays on the same 4 KiB page whenever `(p & 0xfff) <= 0xfc0`.
        // `xmm10` encodes the candidate verify mode:
        //   `2..=0x7fff`: short-needle 16B `xmm8` exact bitmask `(1 << nlen) - 1` (`nlen` in `2..=15`)
        //   `0`: long needle (`nlen >= 16`), lazy 32B vector-verify check not yet run (`415:`)
        //   `1`: vector verify off (scalar loop)
        //   `-1`: 32B `ymm8` vector verify on (`needle[0..32)` page-safe and NUL-free)
        "vpxor xmm0, xmm0, xmm0",
        "vpxor xmm10, xmm10, xmm10",
        "mov edx, esi",
        "and edx, 0xfff",
        "cmp edx, 0xff0",
        "ja 12f",
        "vmovdqu xmm8, xmmword ptr [rsi]",
        "vpcmpeqb xmm3, xmm8, xmm0",
        "vpmovmskb edx, xmm3",
        "mov r8d, 15",
        "test edx, edx",
        "je 14f",
        // `nlen = tzcnt(edx)` in `2..=15`; `(edx & -edx) - 1` == `(1 << nlen) - 1` in `0x3..=0x7fff`!
        "mov ecx, edx",
        "neg ecx",
        "and ecx, edx",
        "dec ecx",
        "vmovd xmm10, ecx",
        "tzcnt r8d, edx",
        "dec r8d",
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
        "vmovd xmm1, eax",
        "vpbroadcastb ymm1, xmm1",
        "vmovd xmm2, ecx",
        "vpbroadcastb ymm2, xmm2",
        "lea r11, [rdi - {slack}]", // amortized anti-quadratic debt pointer (4 KiB initial slack)
        "mov eax, edi",
        "and eax, 0xfff",
        "cmp eax, 0xfd0",
        "ja 80f",
        // Tier 1: initial unaligned 32B check (`(hay & 0xfff) <= 0xfd0` + `off <= 15` proves
        // `[hay..hay+32)`, `[hay+off..hay+off+32)`, and `[cand..cand+16)` stay on one page!).
        "vmovdqu ymm3, ymmword ptr [rdi]",
        "vpcmpeqb ymm4, ymm3, ymm0",
        "vpcmpeqb ymm5, ymm3, ymm1",
        "vpcmpeqb ymm6, ymm2, ymmword ptr [rdi + r8]",
        "vpand ymm5, ymm5, ymm6",
        "vpor ymm7, ymm4, ymm5",
        "vpmovmskb eax, ymm7",
        "test eax, eax",
        "jne 25f",
        // No hit and no NUL in `[hay..hay+32)`: align `rdi` forward to 32B and enter main loop.
        "20:",
        "vpxor xmm11, xmm11, xmm11",
        "add rdi, 32",
        "and rdi, -32",
        "add r8, rdi", // `r8 = p2 = p + off`
        "mov eax, edi",
        "and eax, 0xfff",
        "mov edx, 0xfe0",
        "sub edx, eax", // `page_rem` in `0..=0xfe0` (multiples of 32)
        "je 60f",
        // Main 32B-aligned page-safe loop: `(p & 0xfff) <= 0xfc0`, `edx >= 32`.
        ".p2align 5",
        "30:",
        "vmovdqa ymm3, ymmword ptr [rdi]",
        "vpcmpeqb ymm4, ymm3, ymm0",
        "vpcmpeqb ymm5, ymm3, ymm1",
        "vpcmpeqb ymm6, ymm2, ymmword ptr [r8]",
        "vpand ymm5, ymm5, ymm6",
        "vpor ymm7, ymm4, ymm5",
        "vpmovmskb eax, ymm7",
        "test eax, eax",
        "jne 40f",
        "31:",
        "add rdi, 32",
        "add r8, 32",
        "sub edx, 32",
        "ja 30b",
        // Page-edge 32B chunk (`(p & 0xfff) == 0xfe0`, `edx == 0`): load ONLY `[rdi]`!
        "60:",
        "vmovdqa ymm3, ymmword ptr [rdi]",
        "vpcmpeqb ymm4, ymm3, ymm0",
        "vpcmpeqb ymm5, ymm3, ymm1",
        // Shared hit/NUL handler for both `30:` (`edx != 0`) and `60:` (`edx == 0`).
        "40:",
        "vpmovmskb r9d, ymm5",
        "vpmovmskb r10d, ymm4",
        // Branchlessly mask candidate bits to strictly before the first NUL
        // (`(0 & -0) - 1 == 0xFFFF_FFFF` leaves `r9d` untouched when no NUL is present).
        "mov eax, r10d",
        "neg eax",
        "and eax, r10d",
        "dec eax",
        "and r9d, eax",
        "je 45f",
        // Verify each candidate in `r9d`, strictly stopping at first NUL or mismatch.
        "42:",
        "tzcnt eax, r9d",
        "add rax, rdi",
        "vmovd ecx, xmm10",
        "cmp ecx, 1",
        "jle 414f", // `0` (undecided), `1` (scalar), or `-1` (32B vector verify)
        // Short needle (`2..=15B`): `ecx = (1 << nlen) - 1`, `xmm8 = needle[0..16)`.
        // When `edx != 0`, `(rdi & 0xfff) <= 0xfc0`, so `[rax..rax+16)` is strictly page-safe.
        "test edx, edx",
        "je 430f",
        "vpcmpeqb xmm7, xmm8, xmmword ptr [rax]",
        "vpmovmskb r10d, xmm7",
        "not r10d",
        "test r10d, ecx",
        "je 49f",
        "add r11, {charge}",
        "cmp rdi, r11",
        "js 90f",
        "lea eax, [r9 - 1]",
        "and r9d, eax",
        "jne 42b",
        "jmp 45f",
        "414:",
        "je 430f", // `1`: vector verify off -> scalar loop
        "test ecx, ecx",
        "je 415f", // `0`: not yet decided (once per call for `nlen >= 16`)
        "416:",
        "test edx, edx",
        "je 430f", // page-edge chunk (`60:`): a candidate window may cross the page
        // `edx != 0`: the block sits at `<= 0xfc0`, so `[cand..cand+32)` is page-safe, and
        // `needle[0..32)` has no NUL: compare the window in one op.
        "vpcmpeqb ymm7, ymm8, ymmword ptr [rax]",
        "vpmovmskb r10d, ymm7",
        "inc r10d",
        "je 447f", // all 32 bytes equal (rare): verify the rest from byte 32
        "add r11, {charge}", // mismatch in the vector window: O(1) verify, constant charge
        "cmp rdi, r11",
        "js 90f",
        "lea eax, [r9 - 1]",
        "and r9d, eax",
        "jne 42b",
        "jmp 45f",
        "447:",
        "mov ecx, 32",
        "jmp 43f",
        // Lazy 32B vector-verify decision (once per call for `nlen >= 16`).
        "415:",
        "mov ecx, 1",
        "vmovd xmm10, ecx", // off, unless `needle[0..32)` is page-safe and NUL-free
        "mov ecx, esi",
        "and ecx, 0xfff",
        "cmp ecx, 0xfe0",
        "ja 430f",
        "vmovdqu ymm8, ymmword ptr [rsi]",
        "vpcmpeqb ymm9, ymm8, ymm0",
        "vptest ymm9, ymm9",
        "jne 430f", // NUL in `needle[0..32)`: the scalar loop exits early enough
        "vpcmpeqd xmm10, xmm10, xmm10", // on (`-1`)
        "jmp 416b",
        // The ~22-byte scalar verify loops (`43:`, `271:`) sit inside one 32B window so they never
        // straddle a 64B fetch line.
        ".p2align 5",
        "430:",
        "mov ecx, 1",
        "43:",
        "movzx r10d, byte ptr [rsi + rcx]",
        "test r10b, r10b",
        "je 49f",
        "cmp byte ptr [rax + rcx], r10b",
        "jne 44f",
        "inc rcx",
        "jmp 43b",
        "44:",
        strstr_charge_depth!(deepest = "xmm11", skip = "448"),
        "lea eax, [r9 - 1]",
        "and r9d, eax",
        "jne 42b",
        "45:",
        "vpmovmskb eax, ymm4",
        "test eax, eax",
        "jne 39f",
        "test edx, edx",
        "jne 31b",
        // Crossed cleanly from `0xfe0..0x1000` (no NUL) into next 4 KiB page at `0x000`!
        "add rdi, 32",
        "add r8, 32",
        "mov edx, 0xfe0",
        "jmp 30b",
        "49:",
        "vzeroupper",
        "ret",
        "39:",
        "xor eax, eax",
        "vzeroupper",
        "ret",
        "10:",
        "mov rax, rdi",
        "ret",
        "11:",
        "mov esi, eax",
        "jmp {strchr_fn}",
        // Tier 1 (and cold page-cross `80:`) hit/NUL handler (`[hay..hay+32)`).
        ".p2align 4",
        "25:",
        "vpmovmskb r9d, ymm5",
        "vpmovmskb edx, ymm4",
        "250:",
        "mov eax, edx",
        "neg eax",
        "and eax, edx",
        "dec eax",
        "and r9d, eax",
        "je 29f",
        "vpxor xmm11, xmm11, xmm11",
        "27:",
        "tzcnt eax, r9d",
        "add rax, rdi",
        // Fast 1-op 16B verify for short needles (`2..=15B`) when `[rax..rax+16)` is page-safe.
        "vmovd ecx, xmm10",
        "cmp ecx, 1",
        "jle 270f",
        "mov r10d, eax",
        "and r10d, 0xfff",
        "cmp r10d, 0xff0",
        "ja 270f",
        "vpcmpeqb xmm7, xmm8, xmmword ptr [rax]",
        "vpmovmskb r10d, xmm7",
        "not r10d",
        "test r10d, ecx",
        "je 49b",
        "add r11, {charge}",
        "cmp rdi, r11",
        "js 90f",
        "lea eax, [r9 - 1]",
        "and r9d, eax",
        "jne 27b",
        "jmp 29f",
        "270:",
        "mov ecx, 1",
        ".p2align 5",
        "271:",
        "movzx r10d, byte ptr [rsi + rcx]",
        "test r10b, r10b",
        "je 49b",
        "cmp byte ptr [rax + rcx], r10b",
        "jne 28f",
        "inc rcx",
        "jmp 271b",
        "28:",
        strstr_charge_depth!(deepest = "xmm11", skip = "288"),
        "lea eax, [r9 - 1]",
        "and r9d, eax",
        "jne 27b",
        "29:",
        "test edx, edx",
        "jne 39b",
        "jmp 20b",
        // Cold page-edge needle: scan byte-by-byte up to `min(nlen - 1, 15)`.
        ".p2align 4",
        "12:",
        "mov r8d, 1",
        "121:",
        "movzx edx, byte ptr [rsi + r8 + 1]",
        "test dl, dl",
        "je 14b",
        "inc r8d",
        "cmp r8d, 15",
        "jb 121b",
        "jmp 14b",
        // Cold page-cross entry: `(hay & 0xfff) > 0xfd0`.
        // Load only the 32B-aligned chunk containing `hay` (strictly same page!), shift masks,
        // and reuse Tier 1's shared handler at `250:`.
        ".p2align 4",
        "80:",
        "mov r10, rdi",
        "and r10, -32",
        "mov ecx, edi",
        "and ecx, 31",
        "vmovdqa ymm3, ymmword ptr [r10]",
        "vpcmpeqb ymm4, ymm3, ymm0",
        "vpcmpeqb ymm5, ymm3, ymm1",
        "vpmovmskb r9d, ymm5",
        "vpmovmskb edx, ymm4",
        "shr r9d, cl",
        "shr edx, cl",
        "jmp 250b",
        // Anti-quadratic Two-Way fallback (`O(n + m)`): tail-call `strstr_twoway(p, needle)`.
        ".p2align 4",
        "90:",
        "vzeroupper",
        "jmp {twoway_fn}",
        kernel_section_align!(),
        strchr_fn = sym super::strchr,
        twoway_fn = sym crate::twoway::strstr_twoway,
        slack = const crate::twoway::DEBT_SLACK,
        charge = const crate::twoway::DEBT_CHARGE,
    )
}
