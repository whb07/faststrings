# Repository Guidelines

## Project Scope & Performance Bar
- This crate is intended to be a systems library focused on ISO C standard library functions and widely used POSIX string/memory routines.
- Contributions should preserve C/POSIX-compatible behavior while prioritizing high-performance implementations.
- Acceptance criteria for each implemented function: it should thoroughly outperform the corresponding glibc function in throughput under representative benchmarks.
- When adding or changing hot-path code, include benchmark evidence and methodology in the PR notes.

## CPU Baseline & Dispatch (see `src/arch.rs`)
- Little-endian 64-bit `x86_64` and `aarch64` only (enforced by `compile_error!`).
- **x86_64**: AVX2 is the performance target; post-2020 hardware is assumed.
  - Builds with AVX2 enabled at compile time (`-C target-cpu=x86-64-v3`/`native`) call the AVX2 code directly and inline it.
  - Generic builds (what downstream crates get) detect AVX2 once (CPUID + XGETBV, cached in an `AtomicI8`) and dispatch per call with one relaxed load, a branch, and a tail jump.
  - CPUs without AVX2 get SSE2 code (x86-64 baseline). It exists only so a generic build is never undefined behavior on such CPUs; do not tune it, but keep it correct (it is in the test matrix).
- **aarch64**: NEON (AdvSIMD) is part of the AArch64 baseline, so NEON kernels are compiled directly with zero runtime dispatch.
- Write kernels once, generic over `vector::Vector` (`__m128i`/`__m256i` on `x86_64`, `uint8x16_t` on `aarch64`), and instantiate them with `simd_api!` (safe slice APIs) or `simd_kernel!` (raw pointer APIs). On `x86_64`, every function that uses 256-bit intrinsics must be either `#[target_feature(enable = "avx2")]` or `#[inline(always)]` and reachable only from such functions; otherwise each intrinsic becomes an out-of-line call.

## no_std
- The library is `#![no_std]` with no dependencies. `strdup`/`strndup`/`wcsdup` sit behind the default `alloc` feature. The `strict-bounds` feature turns off the aarch64 page-safe over-read (see slice semantics below).
- Tests and benchmarks may use `std`.

## CRITICAL: Intrinsics and libc Call-Through
- Do not default to compiler/standard-library memory intrinsics as the core implementation strategy for libc-style APIs.
- Never use `copy_from_slice`, `fill`, `ptr::copy*`, `[0; N]` on large arrays, or plain byte copy/fill loops in library code: they lower to (or are idiom-recognized into) `memcpy`/`memset` calls into glibc. Use `raw::memcpy`/`raw::memset` or the width-generic `copy_g`/`fill_g` helpers.
- `scripts/check_no_libc.sh` must pass (it fails on any C library symbol referenced by the library, in generic and tuned CPU builds; pass `FASTSTRINGS_TARGET=<triple>` to verify cross targets). `#![no_builtins]` is not an option: it breaks downstream LTO builds.
- The purpose of this library is to provide independent, high-performance implementations that beat glibc, not wrappers that may delegate back to glibc.

## `rep movsb` Is Not a Performance Strategy
- Do not describe or recommend `rep movsb` (ERMS/FSRM) as a performant implementation strategy for this project.
- It has already been benchmarked on the target hardware and rejected because it performs poorly relative to the explicit SIMD implementations required by this crate.
- Do not propose retesting, adding, or dispatching to `rep movsb` unless the user explicitly asks for that investigation.
- Prefer explicit SSE/AVX implementations and optimize their size thresholds, alignment handling, unrolling, and cache behavior using benchmark evidence.

## Project Structure & Module Organization
- Public, safe slice APIs: `mem.rs`, `str.rs`, `search.rs`, `wide.rs`, `wmem.rs`, `token.rs`, plus one-function modules (`strtok_r.rs`, `stpncpy.rs`, `strerror_r.rs`, ...). `raw.rs` exposes the raw-pointer memory kernels.
- Slice semantics: a C string ends at its first NUL or the slice end. Functions never **write** outside their slices and never read across a page boundary they do not own.
  - On `aarch64`, read-only scans of fewer than 16 bytes (`strlen`, `strnlen`, `memchr`, `memrchr`, `strchr`, `strcmp`/`strncmp`, small-set `strspn`/`strcspn`) load one whole 16-byte vector that may extend past the slice, but only when it stays inside the slice's 4 KiB page (`scan::overread_mask`, `scan::page_has_16`); the bytes outside the slice are masked off before use. This removes the per-size-class branches below 16 bytes and measured faster on the size-mix benchmarks.
  - Such loads must go through `arch::load_q_off` (inline asm), never a Rust-level read, and must keep an in-bounds fallback: Miri uses it, and so does the `strict-bounds` cargo feature (for Arm MTE, Valgrind, HWASan).
  - Everything else, and all of `x86_64`, still reads strictly inside the slice. `tests/guard_pages.rs` must pass in both configurations.
- Internals:
  - `arch.rs`: feature detection, `dispatch!`/`simd_api!`/`simd_kernel!`, optimizer barriers (`opaque*`).
  - `vector.rs`: the `Vector` trait over `__m128i`/`__m256i` (`x86_64`) and `uint8x16_t` (`aarch64`).
  - `scan.rs`: the shared scanning engine (`first`/`last`/`last_before_nul` drivers plus small `Scan` predicates). Searches and comparisons are predicates plugged into it.
  - `find.rs`: substring search (SIMD packed-pair prefilter, glibc-style hashed skip for long needles, Two-Way fallback under a work budget, so every search is linear in the worst case).
  - `memcpy/`, `memmove/`, `memset/`: tuned AVX2 + SSE2 (`x86_64`) and NEON (`aarch64`) copy/fill kernels.
- Document public APIs with rustdoc, including how slice semantics differ from C.

## Benchmarking & Function Layout
- Keep function implementations isolated and focused; prefer one primary API per standalone source file when adding new libc-style functions.
- Every performance-sensitive function should have a benchmark plan before optimization work starts.
- Benchmarks must cover multiple data sizes and value distributions, not only a single representative input.
- Do not benchmark only happy paths; include adversarial and boundary scenarios.
- Explicitly benchmark potential cliff zones (threshold edges, alignment boundaries, short/medium/large transitions, overlap/non-overlap cases where relevant).
- Compare against glibc baselines with identical workload shape and report methodology in PR notes.
- A function should only be marked performance-complete after benchmark evidence shows consistent wins over glibc across target scenarios.
- The benchmark is `benches/vs_glibc.rs` (no Criterion). A full run takes a few seconds; keep it that way. Do not add slow benchmark suites.
  - `taskset -c 2 cargo bench --bench vs_glibc [-- <filter>]` measures the generic build (run-time dispatch).
  - Add `RUSTFLAGS="-C target-cpu=x86-64-v3"` to measure a compile-time AVX2 build.
  - `-- --small` runs only the "mix" cases: one per commonly used function, with the size (and offset, hit or mismatch position) changing on every call, drawn from small-skewed distributions like production profiles. Fixed-size cases predict every size-class branch perfectly; the mixes do not. Tune against both and prefer the mixes when they disagree.
  - Both sides are called through function pointers. Each case takes interleaved samples and reports the median ratio with its IQR. `FASTSTRINGS_MAX_RATIO=<r>` exits non-zero when any ratio exceeds `r`.
  - Results move about ±10% between builds because of code layout; compare ratios from the same binary, and check that the machine is idle (`uptime`) before trusting them.

## Build, Test, and Development Commands
- `cargo test --release`: unit tests, doc tests, and `tests/glibc_diff.rs`, a differential fuzzer that checks every function against glibc. `FASTSTRINGS_FUZZ_ITERS=<n>` sets its iteration count (default 3000).
- Run the test suite across dispatch modes before merging SIMD changes:
  - x86_64 generic: `cargo test --release`
  - x86_64 AVX2 at compile time: `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release`
  - x86_64 SSE2 fallback: `RUSTFLAGS="--cfg faststrings_force_sse2" cargo test --release`
  - aarch64 NEON: `cargo test --release` (and `--lib --no-default-features`, and `--features strict-bounds`)
- `cargo test` (debug) also runs with overflow checks.
- `cargo clippy --all-targets --all-features -- -D warnings` (also with the two `RUSTFLAGS` above, and `--lib --no-default-features`).
- `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
- `cargo fmt --all`
- `scripts/check_no_libc.sh`

## Coding Style & Naming Conventions
- Follow Rust 2024 defaults: 4-space indentation and standard rustfmt layout.
- Naming:
  - `snake_case` for functions/modules.
  - `CamelCase` for types/traits.
  - `SCREAMING_SNAKE_CASE` for constants.
- Prefer safe Rust first. If `unsafe` is required (SIMD or raw-pointer code), keep blocks small and explain invariants in a `# Safety` section.
- Keep C-style behavior explicit in docs for compatibility-oriented APIs (`memcpy`, `strncpy`, etc.).

## Testing Guidelines
- Keep tests close to code using `mod tests` inside each module file; cross-checks against glibc go in `tests/glibc_diff.rs`.
- Cover edge cases: empty buffers, null terminators, overlap semantics (via `raw::memmove`; never build overlapping `&`/`&mut` slices, which is undefined behavior), and threshold and alignment boundaries.
- Add a regression test with every bug fix.
- No formal coverage gate is configured yet; new behavior should ship with direct tests.

## Commit & Pull Request Guidelines
- Git history is currently minimal (`initial`), so no strict message format is established.
- Use concise imperative commit subjects with optional scope (example: `search: fix null-terminator scan`).
- PRs should include:
  - What changed and why.
  - How it was validated (`cargo test`, `cargo clippy`).
  - Performance notes when touching SIMD/unsafe paths.
