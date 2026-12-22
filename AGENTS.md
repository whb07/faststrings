# Repository Guidelines

## Project Scope & Performance Bar
- This crate is a `#![no_std]`, zero-dependency systems library implementing 23 ISO C `<string.h>` / POSIX / GNU memory and NUL-terminated string routines (`memcpy`, `memccpy`, `memmove`, `memset`, `memcmp`, `memchr`, `memrchr`, `memmem`, `strlen`, `strnlen`, `strchr`, `strchrnul`, `strrchr`, `strstr`, `strspn`, `strcspn`, `strpbrk`, `strcmp`, `strncmp`, `strcpy`, `stpcpy`, `strncpy`, `stpncpy`) in hand-tuned straight assembly (`#[unsafe(naked)]` + `naked_asm!`), plus safe Rust slice / `CStr` wrappers and an optional `c-abi` drop-in symbol export.
- Contributions must preserve strict C/POSIX semantics while prioritizing high-performance implementations tuned for production fleet size distributions (P50 = 8–16B, P80 = 24–32B, P85 = 64–128B, P90 = 128–256B, plus large buffers up to 4 KiB+).
- Acceptance criteria for each implemented function: decisive wins over glibc across fleet-mix workloads and strong throughput across fixed-size sweeps (`0..=4096B`, aligned and unaligned).
- When adding or changing hot-path code, include benchmark evidence and methodology in the PR notes.

## CPU Baseline, Straight Assembly & Dispatch (see `src/arch/mod.rs`)
- Performance targets are 64-bit little-endian `aarch64` (NEON) and `x86_64` System V ABI (AVX-512 + AVX2 + SSE2 fallback). Other targets, soft-float kernel targets without `sse2`/`neon`, Windows `x86_64`, Miri, and sanitizer builds route automatically to `src/portable.rs`.
- **Implementation Strategy**: Write performance kernels directly in `#[unsafe(naked)]` `extern "C"` functions using `core::arch::naked_asm!`, one function per file. Do not rely on compiler auto-vectorization or Rust SIMD intrinsics wrappers on the hot path.
- **64B kernel alignment**: rustc emits only `.p2align 2` before a naked symbol, so every naked kernel ends its template list with `kernel_section_align!()` (`src/arch/mod.rs`, a trailing `.p2align 6` that raises the function section's alignment) so the entry lands on a 64B line in every build. Tune internal `.p2align` against that 64B-aligned entry; without it, entry alignment (and every short-call timing) drifts between builds. Dispatch stubs keep their trailing `.p2align 5`.
- **aarch64** (`src/arch/aarch64/`):
  - NEON (AdvSIMD) is baseline on AArch64, so NEON naked-assembly kernels are compiled directly with no kernel selection. The one exception is `memcpy` / `memmove` outside Apple (`select_sve_or_neon!` in `src/arch/aarch64/mod.rs`), which use an SVE `0..=32B` path where the CPU has SVE, still with no per-call check: directly in builds with `target_feature = "sve"` (`-C target-cpu=neoverse-n3`), and through an ELF IFUNC resolved once by the loader on Linux with glibc. musl and other targets, and `--cfg faststrings_force_neon`, use the NEON kernel.
  - **SVE predicated stores do not store-forward (measured on Neoverse N3)**: reading back a fresh `8..=32B` copy takes ~11–13 ns after `st1b` vs 3.6 ns after GPR stores; in exchange a random `0..=32B` copy takes 1.8 vs 4.1 ns. Fleet `memcpy` vs glibc: SVE 1.05x and 1.30x with `dst` read back, NEON 0.87x and 1.79x. Weigh both traces before using SVE stores elsewhere.
  - **BTI hardening**: Every AArch64 naked function MUST begin at offset `+0` with `"hint #34"` (`bti c`, opcode `d503245f`) for Linux BTI compatibility (a free NOP on Apple Silicon / ARMv8.0–8.4). Never place `.p2align` before `"hint #34"`.
  - **Apple Silicon `ldp q` cliff**: Never use `ldp q` in AArch64 read paths; on Apple Silicon, `ldp q` incurs a 4–5 ns replay stall whenever `addr & 4095` is in `0..47` or `4064..4095` (including every 4 KiB-aligned buffer). Use unpaired `ldr q` loads instead (`stp q` stores do not stall).
  - **Apple vs Neoverse tuning (`apple_else!`)**: where Apple cores and Neoverse measurably disagree, a template piece is selected at compile time with `apple_else!(apple, other)` (`src/arch/aarch64/mod.rs`; `target_vendor = "apple"`, i.e. macOS/iOS, vs everything else). Keep both arms benchmarked (M5 natively on macOS; Neoverse N3 on GCP `n4a`), and verify with `objdump` that each arm assembles to what was measured. Current splits:
    - `memcpy` / `memmove` are two separate kernels per file (`#[cfg(target_vendor = "apple")]` and its negation), not `apple_else!` pieces. Outside Apple, `> 128` is tested first and the common classes have no size branch inside them (`8..=32B` four 8B lanes, `33..=128B` four 32B lanes, bulk loops always copy a full last 128B), because an N3 mispredict costs ~6 ns: random `8..=32B` 3.8 to 2.0 ns, `33..=128B` 6.1 to 2.6 ns, at ~0.7–1 ns more per call when one size of `8..=64B` repeats (~2 ns at 192B). Apple keeps exact size classes; the branchless kernel is unmeasured on M5.
    - `memcpy` / `memmove` bulk loops: Apple aligns the *destination* to 32B (line-crossing `stp q` stores cost more than line-crossing loads; source alignment measured 10–30% slower at 1–8 KiB on M5); elsewhere the *source* is aligned to 16B (destination alignment measured 10–25% slower on misaligned 0.5–4 KiB copies/moves on N3).
    - `dc zva` zero-fill (`dc_zva_256!`): Apple only uses it for `>= 16 KiB` (below that it is 20–40% slower than `stp q` and intermittently costs ~90–210 ns per call when the same lines are zeroed repeatedly; Apple's `memset` also switches at ~16 KiB); elsewhere it is used for every zero fill `> 256B` (N3: steady 25–31% faster than `stp q` from 512B, zero `memset` 512B–8 KiB 1.7–1.9x faster).
    - `strnlen` 64B/iter loop placement (N3 is ~13% slower at 4 KiB when the loop's `cbz` and back-edge `b.hi` share one 32B fetch window).
    - `strchr`/`strchrnul` tier 1 (two `impl_strchr_kernel!` wrappers, not `apple_else!`): 16B on Apple, 32B elsewhere, because half of fleet strings end within 16B and N3 mispredicts that branch (repeated `<= 15B` strings pay ~0.6 ns for it).
    - `memchr`/`memrchr` tier 2 after a 16B tier-1 miss: Apple takes the second 16B step unconditionally and clamps the hit (an `n <= 16` early-out is a 50/50 branch on fleet misses: M5 `memchr` 2.78 vs 2.52 ns, `memrchr` 2.66 vs 2.42 ns); elsewhere `n <= 16` returns first (N3: `<= 16B` misses 1.47 vs 1.77 ns, `memrchr` fleet miss 4.51 vs 4.66 ns).
  - **Neoverse N3 front end**: keep a hot loop's exit branch and back-edge branch in different 32B windows, and do not let a short tail block (e.g. a shared `mov x0, #0; ret` miss return) start in the last bytes of a 64B line; pad only after a `ret`/unconditional branch so no path executes the padding. Pin hot loops' alignment explicitly (`strchr`'s 64B/iter loop measured 6% slower at 4 KiB when it drifted to 16 mod 32).
  - **Neoverse N3 vector budget**: N3 has two vector pipes, so short paths are bound by their vector-op count (a per-call count predicted the measured `strchr` gap to glibc). Keep the branchless 32B tier-1 window for `strlen`/`strnlen`/`strcmp` (moving both nibble syndromes to GPRs once and testing with a GPR `orr`); for `memchr`/`memrchr` (where fleet hits cluster within 16B), a 16B unaligned tier-1 scan (4–5 vector ops, alignment-independent) followed by 16B tier-2 steps beats 32B tier-1 on N3 fleet hits by 19–28% with misses equal or better, and on M5 fleet hits by 3–22%; a size-branch-free tier 2 keeps M5 `memchr`/`memrchr` misses at the 32B level. Resolve `strchr` "first hit is `c` or NUL" with a scalar `ldrb` + `cmp w, w1, uxtb` read-back instead of `movi`/`bit` lane tagging. Measure every such change on the M5 too.
- **x86_64** (`src/arch/x86_64/`):
  - AVX2 (`src/arch/x86_64/avx2/`) and AVX-512 (`src/arch/x86_64/avx512/`, `x86-64-v4`) are the performance targets; post-2020 hardware is assumed. All 23 routines have dedicated AVX-512 kernels (`memchr`, `memrchr`, `strchr`, `strchrnul`, `strcmp`, and `strncmp` use 32B EVEX `ymm16..31` on Tier 1 to avoid 64B cache-line splits on short hits while scaling to 256B/iter ZMM loops).
  - Builds with all of `avx512f`/`avx512bw`/`avx512vl`/`avx512dq`/`bmi1`/`bmi2`/`lzcnt`/`avx2`/`sse4.2` enabled at compile time (`-C target-cpu=x86-64-v4`/`native` on AVX-512 hardware) export the AVX-512 kernels directly; builds with AVX2 + SSE4.2 + BMI1 + LZCNT but not the full AVX-512 set (`-C target-cpu=x86-64-v3`) export the AVX2 kernels directly (both without `faststrings_force_sse2`, zero runtime dispatch overhead). The `cfg_x86_tier!` macro in `src/arch/x86_64/mod.rs` owns these predicates, and `dispatch::probe_cpu_tier` checks the same sets at run time: change both together. "AVX2 tier" and "AVX-512 tier" below mean these two sets.
  - Generic builds (what downstream crates get) probe CPUID + XGETBV once (tier `2` = AVX-512 with OS opmask/ZMM state `XCR0 & 0xE6`, `1` = AVX2 tier, `-1` = SSE2; cached in an `AtomicI8`), then:
    - Linux with glibc (`ifunc_resolver!`): every routine is an ELF IFUNC, bound to its kernel once by the loader, so there is no per-call check (fleet geomean 2% faster than the stubs on Zen 3 and Emerald Rapids, repeated sub-3 ns calls 9–12%; within 1% on Zen 5, where tiny fixed-size cases move by up to ~0.7 ns between builds in either direction).
    - Elsewhere (`dispatch_stub!`: musl, macOS, BSD), or with `--cfg faststrings_force_stubs`: a zero-frame `#[unsafe(naked)]` stub, `endbr64; cmp byte ptr [rip + state], 1; jg avx512_fn; je avx2_fn; jae sse2_fn`, all within one 64B cache line. Static Linux glibc-target binaries without glibc's startup code need this cfg: nothing applies their IFUNC relocations.
    - Resolvers run while the loader is still applying relocations (in static executables before TLS exists), so they and `probe_cpu_tier` must stay self-contained assembly with PC-relative addresses only: no Rust, libc or `std` calls.
  - CPUs below the AVX2 tier (and builds with `--cfg faststrings_force_sse2`) run baseline SSE2 naked-assembly kernels (`src/arch/x86_64/sse2.rs`). Do not micro-tune SSE2, but keep it 100% correct and in the test matrix (unit tests in `src/arch/x86_64/mod.rs` also sweep `avx512::*` (on AVX-512 hosts), `avx2::*`, and `sse2::*` directly against `portable.rs` on every `cargo test`).
  - **Intel CET hardening**: Every `x86_64` naked function (IFUNC resolvers, dispatch stubs, the CPU probe, AVX-512 and AVX2 kernels, and SSE2 fallbacks) MUST begin at offset `+0` with `"endbr64"` (`f3 0f 1e fa`). Never place `.p2align` before `"endbr64"`.
  - **AVX-SSE / YMM hygiene**: Every exit path of an AVX2 kernel that executed any 256-bit `ymm` instruction MUST execute `"vzeroupper"` before `"ret"`. Keep tiny-size paths (`<= 32B` in `memcpy`/`memset`/`memcmp`) off `ymm` so they need no `vzeroupper`. AVX-512 kernels instead use only `xmm16..31`/`ymm16..31`/`zmm16..31` and `k0..k7` (plus the 128-bit VEX `xmm1` for `vpcmpistri` in `strspn`/`strcspn`/`strpbrk`), so they need no `vzeroupper` at all; never touch `ymm0..15`/`zmm0..15` there.
  - **AVX-512 masked loads/compares**: Masked-off lanes take a ~100–160 ns microcode assist when they touch a page that is unmapped, never touched, or read-only (including copy-on-write after `fork`), so use masked loads/compares only where the whole vector window is proven to stay on one 4 KiB page (check exactly with `(p ^ (p + w - 1)) & 0x1000`, not with `(a | b) & 0xfff`), with a cold fallback otherwise, and never with `k = 0` on a possibly-null pointer (handle `n == 0` first).
  - **Golden Cove store forwarding (measured on Sapphire Rapids)**: a 512-bit store forwards only to loads within its low 32 bytes; a 256-bit store forwards to any 8-byte-aligned load inside it; a load overlapping two stores never forwards. For overlapping short stores, write tail-first / head-last so a read of `dst[0..8]` hits one covering store (`memmove` is the exception: it stores head-first, which measured faster in tight overlapping loops).
  - **Emerald Rapids front end (measured on Xeon 8581C, GCP `n4`)**: a short size-class block (`ret`-terminated, <= ~40B) that straddles a 64B line costs ~0.3–0.6 ns per call relative to a line-contained one; with the 64B-pinned entry, check each short block's offset with `objdump` and move it with padding after a preceding `ret` rather than shrinking unrelated blocks (shifting shared `copy_33_512!` blocks cascades into P85 regressions).
  - **Zen 4 (measured on EPYC 9B14)**: integer-register stores forward to a following load in ~2.7 ns of dependent latency, vector stores in ~6 ns. Unaligned vector reads of `src` whose page offset matches the previous call's `dst` stores (4 KiB aliasing) get held behind those stores; scanning `src` as aligned blocks relative to `src & -32` (glibc's `__strcpy_evex` shape) avoids it. Applied to AVX-512 `strcpy`/`stpcpy`; `strncpy`/`stpncpy`/`memccpy` and the AVX2 kernels still scan unaligned and are unmeasured on Zen 4. Benchmark copy kernels on both Sapphire Rapids and Zen 4 (`c3d-*`).
  - **AVX-512 ISA**: Stay within the AVX-512 tier's features. No VBMI/VBMI2/BITALG/VPOPCNTDQ/GFNI: Skylake-SP/Cascade Lake lack them and would fault. `blsmsk`/`blsr`/`bzhi`/`shrx` are fine in AVX-512 kernels (BMI1/BMI2 are required for that tier).
  - **Mispredicts dominate fleet traces (~4–6 ns on Zen 3, ~9 ns on Emerald Rapids)**: avoid short-path branches that split common sizes. Test for a hit before any size check and turn an out-of-range match into null with `cmov`; check several vectors with one fused branch, then find the position with a `tzcnt` + `cmovc` chain instead of a branch per vector; never step to an alignment boundary with a branch that depends on the pointer. The price is slower repeated fixed sizes, so report both. On Zen 3 use `lzcnt`, not `bsr` (0.12 vs 0.93 ns).
  - **System V ABI, Kernel `-mno-red-zone` & Baseline ISA**: Preserve all callee-saved registers (`rbx`, `rbp`, `r12`–`r15`), and NEVER use the red zone (`[rsp - ...]`) so all kernels remain safe in `-mno-red-zone` kernel/interrupt contexts (explicitly `sub rsp, N` / `add rsp, N` if stack scratch space is needed). `blsmsk` and `lzcnt` are fine in AVX2 and AVX-512 kernels but never in SSE2 kernels: without LZCNT, `lzcnt` silently runs as `bsr` and returns a different result (`tzcnt` is safe on strictly non-zero inputs because it decodes as `bsf` on non-BMI1 CPUs). Avoid 3-component indexed memory operands on ALU ops (`vpcmpeqb ymm, ymm, [base + index + disp]`) inside hot loops due to Zen 3 AGU penalties.

## no_std, Features & Sanitizer Routing
- The library is `#![no_std]` with zero dependencies (`rust-version = "1.88"`, Rust 2024 edition). Tests and benchmarks may use `std`.
- Cargo features (`Cargo.toml`):
  - `c-abi`: exports `#[no_mangle] pub unsafe extern "C"` drop-in symbols in `src/c_abi.rs`.
  - `mte-safe`: on `aarch64`, switches all NUL-terminated and sequential-stop scans (`memchr`, `memrchr`, `memccpy`, `strlen`, `strnlen`, `strchr`, `strchrnul`, `strrchr`, `strstr`, `strspn`, `strcspn`, `strpbrk`, `strcmp`, `strncmp`, `strcpy`, `stpcpy`, `strncpy`, `stpncpy`) to strictly 16-byte-aligned-only loads so scans never cross an Arm MTE 16-byte memory tagging granule past the terminating NUL or stop byte. (`memcpy`, `memmove`, `memset`, `memcmp`, and `memmem` are strictly in-bounds and inherently MTE-safe.)
- **Miri & Sanitizers** (`build.rs`, `src/arch/mod.rs`):
  - `#[cfg(miri)]` and sanitizer builds (`-Zsanitizer=address`, `hwaddress`, `memory` — detected from `CARGO_ENCODED_RUSTFLAGS` by `build.rs` as `cfg(faststrings_sanitizer)` so stable Rust requires no unstable `cfg_sanitize`) route automatically to `src/portable.rs`.

## CRITICAL: Intrinsics and libc Call-Through
- Do not default to compiler/standard-library memory intrinsics as the core implementation strategy for libc-style APIs.
- Never use `copy_from_slice`, `fill`, `ptr::copy*`, `[0; N]` on large arrays, or plain non-volatile byte copy/fill loops in library code (`portable.rs` included): they lower to (or are idiom-recognized into) `memcpy`/`memset` calls into glibc. Use volatile byte operations in `portable.rs` and explicit assembly in `src/arch/`.
- Keep `[profile.release]` free of `lto` (LTO is enabled on `[profile.bench]` instead) so `libfaststrings.rlib` contains native ELF/Mach-O object files inspectable by `nm`.
- `scripts/check_no_libc.sh` must pass (it fails on any C library symbol referenced by the library, in generic and tuned CPU builds; pass `FASTSTRINGS_TARGET=<triple>` to verify cross targets). `#![no_builtins]` is not an option: it breaks downstream LTO builds.
- The purpose of this library is to provide independent, high-performance implementations that beat glibc, not wrappers that may delegate back to glibc.

## `rep movsb` / `rep stosb` Is Not a Performance Strategy
- Do not describe or recommend `rep movsb` / `rep stosb` (ERMS/FSRM) as a performant implementation strategy for this project.
- It has already been benchmarked on the target hardware and rejected because it performs poorly relative to explicit SIMD implementations.
- Do not propose retesting, adding, or dispatching to `rep movsb` / `rep stosb` unless the user explicitly asks for that investigation.
- Prefer explicit SSE2/AVX2/AVX-512 and NEON implementations and optimize their size thresholds, alignment handling, unrolling, branch entropy, and cache behavior using benchmark evidence.

## Project Structure & Module Organization
- `build.rs`: detects sanitizer rustflags (`cfg(faststrings_sanitizer)`) and registers custom check-cfgs (`faststrings_sanitizer`, `faststrings_force_sse2`, `faststrings_force_stubs`, `faststrings_force_neon`).
- `src/lib.rs`: `#![no_std]` root re-exporting all 23 raw `extern "C"` functions plus 19 safe slice / `CStr` helpers (`copy_bytes`, `copy_within_bytes`, `copy_until_byte`, `fill_bytes`, `compare_bytes`, `find_byte`, `rfind_byte`, `find_bytes`, `cstr_len`, `cstr_len_bounded`, `cstr_find_byte`, `cstr_find_byte_or_end`, `cstr_rfind_byte`, `cstr_find_substr`, `cstr_span`, `cstr_cspan`, `cstr_find_any`, `cstr_compare`, `cstr_compare_n`).
- `src/c_abi.rs`: optional `#[no_mangle]` C ABI exports for all 23 functions (`c-abi` feature).
- `src/portable.rs`: strict-bounds, volatile-safe portable Rust fallbacks for unsupported targets, Miri, and sanitizers.
- `src/twoway.rs`: `#![no_std]` volatile-safe Crochemore–Perrin Two-Way $O(n + m)$ search: the whole `strstr`/`memmem` for `portable.rs` and SSE2, and the fallback the AVX2, AVX-512, and NEON kernels tail-call when their amortized anti-quadratic debt pointer catches up with the scan. Its `DEBT_SLACK` / `DEBT_CHARGE` constants (`const` asm operands in every kernel) and their doc comments define that hand-off policy; keep new kernels within it, and when changing it benchmark DNA (small alphabet), deep near-match (last-byte and middle mismatch) and adversarial periodic inputs against glibc on all three architectures.
- `src/arch/mod.rs`: architecture and Miri/sanitizer dispatch.
- `src/arch/aarch64/`: `mod.rs` (including shared `impl_strcpy_kernel!`, `impl_strncpy_kernel!`, `impl_strchr_kernel!`, and `impl_strcspn_kernel!` macros) + one standalone naked-assembly file per function for all 23 routines, with `#[cfg(feature = "mte-safe")]` 16B-aligned-only variants for all 18 scanning/copy-until routines.
- `src/arch/x86_64/`:
  - `mod.rs`: `cfg_x86_tier!` compile-time AVX-512 / AVX2 / forced SSE2 / generic 3-tier CPUID+XGETBV selection (`mod dispatch`: IFUNC resolvers or naked-asm stubs), plus `#[cfg(test)]` triple-backend (`avx512` + `avx2` + `sse2` vs `portable`) sweep across all 23 routines and a dispatch-stub test across cold init and every tier.
  - `avx512/`: `mod.rs` (shared `impl_strcpy_kernel!`, `impl_strncpy_kernel!`, `impl_strchr_kernel!`, and `strspn`/`strcspn`/`strpbrk` engine macros) + one naked-assembly file per function for all 23 routines.
  - `avx2/`: `mod.rs` (including `ZERO_MASK`, `SPN_LUTS`, `impl_strchr_kernel!`, and `impl_strncpy_kernel!`) + one standalone naked-assembly file per function for all 23 routines.
  - `sse2.rs`: baseline SSE2 naked-assembly fallback kernels for all 23 functions.
- **Memory-safety invariants**:
  - `memcpy`, `memmove`, `memset`, `memcmp`, and `memmem` NEVER read or write a single byte outside `[ptr, ptr + n)`.
  - `memrchr` NEVER reads past `ptr + n` and NEVER crosses a 4 KiB page boundary below `ptr` (and under `--features mte-safe` on AArch64 uses strictly 16B-aligned loads within mapped granules).
  - `memchr` and `memccpy` follow C11/POSIX sequential-stop semantics: wrap-free remaining-budget arithmetic (safe even for `n = usize::MAX`), NEVER faulting on unmapped pages past the stop byte `c` and NEVER writing past `c` (`memccpy`).
  - `strlen`, `strnlen`, `strchr`, `strchrnul`, `strrchr`, `strstr`, `strspn`, `strcspn`, `strpbrk`, `strcmp`, `strncmp`, `strcpy`, `stpcpy`, `strncpy`, and `stpncpy` NEVER write outside their destination bounds and NEVER read across a 4 KiB page boundary before verifying the string continues past the boundary (cold page-cross paths align down and mask off leading bytes). Under `--features mte-safe` on AArch64, every scan load is strictly 16B-aligned.
- Document all public APIs with rustdoc (`missing_docs = "warn"` and `RUSTDOCFLAGS="-D warnings"`).

## Benchmarking & Function Layout
- Keep hot-path function implementations isolated: one primary API per standalone source file under `src/arch/<arch>/`.
- Benchmarks must cover both realistic mixed-size fleet traces (which defeat branch predictors) and fixed-size sweeps (`0..=4096B`, aligned and unaligned, hit and miss, equal and mismatch).
- Explicitly benchmark cliff zones (threshold edges, 16B/32B/64B/128B alignment boundaries, 4 KiB page boundaries, short/medium/large transitions).
- Compare against system glibc with identical workload shape; both sides are called through `black_box`ed `extern "C"` function pointers with interleaved measurements.
- The benchmark is `benches/vs_glibc.rs` (no Criterion; ~6s full suite, ~2s `--fleet`). Keep it fast; do not add slow benchmark suites.
  - `taskset -c <core> cargo bench --bench vs_glibc [-- <filter>]` measures the generic build (IFUNC-selected kernels on `x86_64` Linux with glibc; direct NEON on `aarch64`, with SVE `memcpy` / `memmove` on SVE hosts with glibc).
  - Add `RUSTFLAGS="-C target-cpu=x86-64-v3"` on `x86_64` to measure compile-time AVX2, or `-C target-cpu=x86-64-v4` (on AVX-512 hardware) for compile-time AVX-512.
  - Copying functions also run a "+ read dst" fleet trace (the next call's address depends on a load from the previous `dst`), and the full run ends with page-edge cases (buffers flush against `PROT_NONE`, null with `n == 0`). Back-to-back call loops hide store-forwarding stalls and microcode assists; keep these cases when tuning.
  - Comparing two different bench binaries: code layout alone moves glibc's own timings by up to ~30% on sub-3 ns workloads, so compare raw `faststrings` ns between builds, not the `faststrings/libc` ratios.
  - `-- --fleet` runs only the empirical fleet-distribution workloads (P50=8–16B, P80=24–32B, P85=64–128B, P90=128–256B, 10% tail to 4 KiB). Fixed-size cases predict every size-class branch perfectly; fleet traces do not. Tune against both and prioritize fleet wins when they trade off.
  - Iterate traces with `replay()`, never in a fixed order: Zen 3 memorizes any repeating sequence up to 8192 calls (~0.002 mispredicts per call instead of ~0.7), which hides the cost of size-class branches.
  - The full `memcpy` / `memset` runs also time a "MIXED 257..=1024B" trace (random sizes). Size-dependent loop-exit and tail branches cost nothing in fixed-size cases and are diluted to ~10% of calls in fleet traces; judge bulk-loop tail changes on this trace as well.
  - Check that the machine is idle (`uptime`) and pin to a dedicated core (`taskset -c <core>`) before trusting measurements.

## Build, Test, and Development Commands
- Exhaustive correctness & guard-page suite lives in `tests/correctness.rs` (all sizes, alignments, canary guards, SWAR borrow regressions, safe helpers, and left+right `PROT_NONE` OS guard pages; differential-checked against system libc, or a pure-Rust reference under Miri / `c-abi`).
- Run the test matrix across dispatch and hardening modes before merging assembly changes:
  - **x86_64 generic**: `cargo test --release`, and with `RUSTFLAGS="--cfg faststrings_force_stubs"` (the dispatch musl, macOS and BSD builds use). When changing `mod dispatch`, also run it with `-C target-feature=+crt-static` and `-C relocation-model=static` (both with `--target`), and preload a `c-abi` shared library into a few programs.
  - **x86_64 AVX-512 compile-time** (AVX-512 host): `RUSTFLAGS="-C target-cpu=x86-64-v4" cargo test --release`
  - **x86_64 AVX2 compile-time**: `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release`
  - **x86_64 SSE2 fallback**: `RUSTFLAGS="--cfg faststrings_force_sse2" cargo test --release`
  - **aarch64 single kernel** (on an SVE host the default build only exercises the SVE `memcpy` / `memmove`): `RUSTFLAGS="--cfg faststrings_force_neon" cargo test --release` and `RUSTFLAGS="-C target-cpu=neoverse-n3" cargo test --release`
  - **aarch64 NEON**: `cargo test --release`, `cargo test --release --features mte-safe`, and `cargo test --release --all-features`
  - **Debug**: `cargo test`
  - **Miri**: `cargo +nightly miri test`
  - **AddressSanitizer**: `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --target <host-triple>`
- Lints, docs, formatting, and symbol checks:
  - `cargo clippy --all-targets -- -D warnings` (plus `--features mte-safe`, `--all-features`, `--lib --no-default-features`, and on `x86_64` with `-C target-cpu=x86-64-v4`, `-C target-cpu=x86-64-v3`, and `--cfg faststrings_force_sse2`)
  - `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
  - `cargo fmt --all -- --check`
  - `scripts/check_no_libc.sh` (generic, `x86-64-v3`, and `x86-64-v4`, each with and without `c-abi`)
  - Verify entry-point hardening with `objdump`: `bti c` (`d503245f`) at `+0` on all 23 AArch64 functions plus the separate SVE and NEON `memcpy` / `memmove` kernels in Linux glibc builds (default + `mte-safe`, plus zero `ldp q` on read paths), and `endbr64` (`f3 0f 1e fa`) at `+0` on all 93 `x86_64` functions in a generic build (23 resolvers or stubs, the CPU probe, 69 kernels) (23 in compile-time `x86-64-v3`, 25 in `x86-64-v4` builds, where `memcmp` / `memset` keep their AVX2 versions as a page-edge fallback); with `nm`, every kernel symbol (not the resolvers, dispatch stubs, CPU probe or Rust helpers) is 64B-aligned.

## Coding Style & Naming Conventions
- Follow Rust 2024 defaults: 4-space indentation and standard rustfmt layout.
- Clippy pedantic (`clippy::pedantic = "warn"`) and `unsafe_op_in_unsafe_fn = "deny"` are enforced in `Cargo.toml`.
- Naming:
  - `snake_case` for functions/modules.
  - `CamelCase` for types/traits.
  - `SCREAMING_SNAKE_CASE` for constants.
- Explain safety preconditions in `# Safety` sections on all `unsafe` functions and document invariants on `unsafe` blocks.
- Keep C-style behavior and null/length edge cases explicit in rustdoc.

## Testing Guidelines
- Add regression tests to `tests/correctness.rs` for every bug fix, covering boundary lengths, alignments (`0..64`), NUL placement, high-bit/unsigned byte comparisons, non-ASCII bytes, and left/right `PROT_NONE` guard pages.
- Never construct overlapping `&`/`&mut` slices in tests or library code.
- Ensure all tests pass under both real libc differential verification and `--features c-abi` / Miri reference verification.

## Commit & Pull Request Guidelines
- Use concise imperative commit subjects with optional scope (example: `x86_64: optimize strrchr tier 2.5 NUL scan`).
- PRs should include:
  - What changed and why.
  - How it was validated (`cargo test` across dispatch/feature modes, `cargo clippy`, `scripts/check_no_libc.sh`, Miri/ASan, BTI/`endbr64` checks).
  - Benchmark numbers (`vs_glibc` fleet + fixed sweep) when touching assembly or dispatch paths.
