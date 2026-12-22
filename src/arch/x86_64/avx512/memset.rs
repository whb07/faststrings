//! `x86_64` AVX-512 `memset` tuned for P50=8..16B, P80=24..32B, P85=64..128B, P90=128..256B.
//!
//! Uses `#[unsafe(naked)]` with GPRs, `k1` and `zmm16` only (zero `vzeroupper` needed, never
//! `rep stosb`). Starts with `endbr64` for Intel CET IBT compatibility.
//!
//! A mispredicted size class costs ~9 ns on Emerald Rapids, several times a short fill, so the
//! classes are few and have no size branch inside them:
//! - `1..=128B` (~85% of fleet): two masked `zmm16` stores of the first and last `min(n, 64)` bytes.
//!   The first `min(n, 64)` bytes and `dst` share a page here (checked), so masked-off lanes never
//!   touch another page and cannot take a microcode assist. Near a page end it tail-calls
//!   `avx2::memset`, which has no masked stores.
//! - `n == 0` shares the `> 128B` branch and returns without touching `dst`.
//! - `129..=256B`: 4x overlapping `vmovdqu64 zmm16`.
//! - `> 256B`: 64B head, 64B-aligned 256B/iter loop, then always four 64B stores for the last
//!   `1..=256B`, clamped to `end - 64` so that at most the clamped ones split a cache line.
//! - `n >= NT_MEMSET_THRESHOLD` (derived once from CPUID LLC size): 64B-aligned 256B/iter
//!   `vmovntdq` + `sfence` streaming loop.
//!
//! The cost of masked stores is that they do not store-forward: reading back a fresh `<= 64B` fill
//! takes ~10 ns instead of ~4.5 ns (glibc's `memset` has the same property).

use core::arch::naked_asm;

#[unsafe(naked)]
#[allow(clippy::too_many_lines)]
pub unsafe extern "C" fn memset(_dst: *mut u8, _c: i32, _n: usize) -> *mut u8 {
    naked_asm!(
        "endbr64",
        "mov rax, rdi",
        "vpbroadcastb zmm16, esi",
        // `n - 1 > 127` (unsigned) sends both `n > 128` and `n == 0` away with one branch.
        "lea r8, [rdx - 1]",
        "cmp r8, 127",
        "ja 30f",
        // The 64B window at `dst` must stay on one 4 KiB page.
        "mov ecx, edi",
        "and ecx, 0xfff",
        "cmp ecx, 0xfc0",
        "ja 60f",
        // 1..=128 bytes: `k1` = low `min(n, 64)` bits (`bzhi` keeps all 64 bits for an index >= 64).
        // Tail lane at `max(n - 64, 0)`, which repeats the head lane for `n <= 64`.
        "mov r9, -1",
        "bzhi r9, r9, rdx",
        "kmovq k1, r9",
        "xor ecx, ecx",
        "sub r8, 63",
        "cmovb r8, rcx",
        "vmovdqu8 zmmword ptr [rdi + r8]{{k1}}, zmm16",
        "vmovdqu8 zmmword ptr [rdi]{{k1}}, zmm16",
        "ret",
        // Cold: the 64B window at `dst` crosses a 4 KiB page.
        "60:",
        "jmp {avx2_memset}",
        // 0 or > 128 bytes.
        ".p2align 6",
        "30:",
        "test rdx, rdx",
        "je 31f",
        "cmp rdx, 256",
        "ja 50f",
        // 129..=256 bytes (P90).
        "vmovdqu64 zmmword ptr [rdi + rdx - 128], zmm16",
        "vmovdqu64 zmmword ptr [rdi + rdx - 64], zmm16",
        "vmovdqu64 zmmword ptr [rdi + 64], zmm16",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "31:",
        "ret",
        // > 256 bytes: check non-temporal threshold first (0 traps into lazy init at 70:).
        ".p2align 6",
        "50:",
        "mov rcx, qword ptr [rip + {nt_thresh}]",
        "cmp rdx, rcx",
        "jae 70f",
        "lea r8, [rdi + rdx - 64]", // last 64B
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "add rdi, 64",
        "and rdi, -64",
        "lea rcx, [r8 - 192]", // loop while more than 256B remain
        "cmp rdi, rcx",
        "jae 53f",
        ".p2align 5",
        "51:",
        "vmovdqa64 zmmword ptr [rdi], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 64], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 128], zmm16",
        "vmovdqa64 zmmword ptr [rdi + 192], zmm16",
        "add rdi, 256",
        "cmp rdi, rcx",
        "jb 51b",
        // Last `1..=256` bytes from the aligned `rdi`: a branch on what is left would mispredict.
        "53:",
        "lea r9, [rdi + 64]",
        "lea r10, [rdi + 128]",
        "cmp rdi, r8",
        "cmova rdi, r8",
        "cmp r9, r8",
        "cmova r9, r8",
        "cmp r10, r8",
        "cmova r10, r8",
        "vmovdqu64 zmmword ptr [rdi], zmm16",
        "vmovdqu64 zmmword ptr [r9], zmm16",
        "vmovdqu64 zmmword ptr [r10], zmm16",
        "vmovdqu64 zmmword ptr [r8], zmm16",
        "ret",
        // Non-temporal path (`rdx >= NT_MEMSET_THRESHOLD`, or `rcx == 0` cold init).
        ".p2align 4",
        "70:",
        "test rcx, rcx",
        "je 79f",
        nt_fill_zmm!(),
        // Cold one-time NT threshold init (`nt_cold_init!`), then retry the threshold check.
        ".p2align 4",
        "79:",
        nt_cold_init!(
            save = ["rdi", "rsi", "rdx"],
            reload = concat!("mov rax, rdi\n", "vpbroadcastb zmm16, esi\n"),
            retry = "50b",
        ),
        kernel_section_align!(),
        avx2_memset = sym super::super::avx2::memset,
        nt_thresh = sym super::super::cache::NT_MEMSET_THRESHOLD,
        init_nt = sym super::super::cache::init_nt_thresholds,
    )
}
