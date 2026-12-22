# faststrings

A `#![no_std]`, zero-dependency Rust library implementing 23 ISO C `<string.h>`, POSIX, and GNU memory and NUL-terminated string routines in hand-tuned straight assembly (`#[unsafe(naked)]` + `naked_asm!`).

## Implemented Functions

- **Memory:** `memcpy`, `memmove`, `memccpy`, `memset`, `memcmp`, `memchr`, `memrchr`, `memmem`
- **C Strings:** `strlen`, `strnlen`, `strchr`, `strchrnul`, `strrchr`, `strstr`, `strspn`, `strcspn`, `strpbrk`, `strcmp`, `strncmp`, `strcpy`, `stpcpy`, `strncpy`, `stpncpy`

Safe Rust slice / `CStr` wrappers are provided alongside the raw `extern "C"` entry points, and enabling the `c-abi` feature exports all 23 functions as drop-in `#[no_mangle]` C ABI symbols.

### Architecture & Dispatch

- **`x86_64` (System V ABI):** Hand-tuned AVX-512 (`x86-64-v4`: AVX512F/BW/VL/DQ + BMI1/BMI2 + LZCNT) and AVX2 (+ SSE4.2, BMI1, LZCNT) kernels with a baseline SSE2 fallback. Generic builds probe CPUID + XGETBV once (including OS opmask/ZMM state). On Linux with glibc every routine is an ELF IFUNC that the loader binds to its kernel at startup, so calls carry no dispatch cost; elsewhere (musl, macOS, BSD) they go through a zero-frame tail-jump stub (`cmp` + up to three `jcc`, one cache line). Compiling with `-C target-cpu=x86-64-v4` exports the AVX-512 kernels directly, and `-C target-cpu=x86-64-v3` the AVX2 kernels (`native` picks whichever the build machine supports), with zero dispatch overhead. The AVX-512 kernels use only `xmm16`–`zmm31` (no `vzeroupper`), and only use masked loads, and masked stores in `memset`, inside a single page.
- **`aarch64`:** Hand-tuned NEON kernels compiled directly with zero runtime dispatch (avoiding Apple Silicon's `ldp q` page-boundary replay cliff). On CPUs with SVE, `memcpy` and `memmove` use an SVE path for `0..=32B`, chosen at build time or, on Linux with glibc, once by the loader (ELF IFUNC), so there is no per-call check. Optional `mte-safe` feature restricts scanning loads to strictly 16-byte-aligned granules for Arm MTE systems.
- **Portable fallback:** Other architectures, Windows `x86_64`, soft-float kernel targets (`-sse2` / `-neon`), Miri, and sanitizer builds automatically route to volatile-safe portable Rust implementations with zero libc calls.

## Performance

Kernels are tuned primarily for **mixed-size production fleet traces** (P50 = 8–16B, P80 = 24–32B, P85 = 64–128B, P90 = 128–256B, 10% tail up to 4 KiB) where branch predictors cannot memorize a single size class, while keeping high throughput on large buffers.

Measured with `benches/vs_glibc.rs` (`--fleet`, interleaved calls through `black_box`ed `extern "C"` function pointers). The Sapphire Rapids and Ryzen rows use the current 50-workload fleet set, which adds "+ read dst" traces for the copying functions; the other rows predate those workloads (43 workloads).

| Platform | Baseline | Fleet Win / Tie / Loss | Fleet Geomean | Notable Fleet Wins |
| --- | --- | --- | --- | --- |
| Linux `x86_64` (Xeon 8481C Sapphire Rapids, `-C target-cpu=x86-64-v4`) | glibc 2.39 | **34–38W / 5–9T / 7L** | **1.40–1.41x** | `memmem` miss 10.3x, `strspn` 2B 3.0x, `strcspn`/`strpbrk` 4B 2.8x, `strstr` miss 2.4x, `memccpy` 1.8–2.2x, `memset` + read 1.9x |
| Linux `x86_64` (Xeon 8481C Sapphire Rapids, generic runtime dispatch) | glibc 2.39 | **30–31W / 8–9T / 10–12L** | **1.32–1.33x** | `memmem` miss 9.9x, `strspn` 2B 2.9x, `strcspn`/`strpbrk` 4B 2.7x, `strstr` miss 2.1x, `memccpy` 1.9–2.1x |
| Linux `x86_64` (Ryzen 9 5950X, `-C target-cpu=x86-64-v3`) | glibc 2.39 | **40W / 9T / 1L** | **1.39x** | `strstr` miss 4.7x, `strcspn` 2B 3.8x, `memmem` miss 3.3x, `strpbrk` 2B 3.3x, `memchr`/`memrchr` hit 2.1x, `memcpy`/`memset` 1.45x |
| Linux `x86_64` (Ryzen 9 5950X, generic build) | glibc 2.39 | **40W / 10T / 0L** | **1.40x** | `strstr` miss 4.7x, `strcspn` 2B 4.0x, `strpbrk` 2B 3.5x, `memmem` miss 3.3x, `memchr`/`memrchr` hit 2.1–2.2x, `memcpy`/`memset` 1.4–1.5x |
| Linux `aarch64` | glibc 2.41 | **41W / 2T / 0L** | **1.87x** | `strspn` 2B 7.2x, `strstr` miss 6.7x, `memmem` miss 6.1x, `strpbrk` 3.8–4.6x, `strcmp`/`strncmp` 2.3–2.6x |
| macOS `arm64` (Apple M5) | libSystem | **39W / 0T / 0L** | **3.47x** | `strpbrk` 12B 65x, `memmem` miss 19x, `strrchr` 12–13x, `strstr` miss 11x, `strcpy`/`stpcpy` 2.7–2.8x |

Run the benchmark suite yourself (~2s for `--fleet`, ~6s for the full sweep):

```sh
cargo bench --bench vs_glibc -- --fleet
# On x86_64 with the AVX2 or AVX-512 kernels chosen at compile time:
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo bench --bench vs_glibc -- --fleet
RUSTFLAGS="-C target-cpu=x86-64-v4" cargo bench --bench vs_glibc -- --fleet
```

## Correctness & Safety Assurance

Because hand-written SIMD assembly bypasses Rust's borrow checker, the test suite (`tests/correctness.rs` and `src/arch/x86_64/mod.rs`) enforces strict C/POSIX memory-safety contracts:

- **Differential & canary testing:** Sweeps sizes `0..=4096B`, all relevant alignments (`0..64`), post-NUL decoy bytes, unsigned/high-bit comparisons (`0x7F` vs `0x80`/`0xFF`), non-u8 `int c` truncation (`-1`, `0x100`), overlapping `memmove` shifts, and adversarial periodic inputs that force the $O(n + m)$ Crochemore–Perrin Two-Way fallback in `strstr`/`memmem`. Write operations check surrounding canary bytes on every call.
- **OS guard pages (`mmap` + `mprotect(PROT_NONE)`):** Places buffers flush-left and flush-right against unmapped `PROT_NONE` pages on both source and destination simultaneously, exercising:
  - Strictly in-bounds routines (`memcpy`, `memmove`, `memset`, `memcmp`, `memmem`).
  - Page-safe NUL/stop-byte scans, cold page-cross handoffs, backward page-cross (`memrchr`), asymmetric `strcmp`/`strncmp`, and Two-Way fallback flush against guard pages.
  - C11/POSIX sequential-stop semantics with oversized bounds up to `usize::MAX` (`memchr`, `memccpy`, `strnlen`, `strncmp`) and C23 zero-length `NULL` / dangling-pointer no-deref guarantees across all 12 bounded routines.
- **Triple-backend `x86_64` coverage:** Every `cargo test` run directly sweeps the `avx512` (on AVX-512 hosts), `avx2`, and `sse2` kernels against `portable.rs` and exercises every dispatch stub across cold init and each tier, supplemented by dedicated `--cfg faststrings_force_stubs`, `--cfg faststrings_force_sse2`, `-C target-cpu=x86-64-v3`, and `-C target-cpu=x86-64-v4` test passes.
- **Miri & Sanitizers:** Under `cargo +nightly miri test` and `-Zsanitizer=address` / `hwaddress` / `memory` (detected automatically in `build.rs`), all calls route cleanly to `src/portable.rs`.
- **Hardening & kernel compatibility:**
  - Every `x86_64` entry point starts with `endbr64` (Intel CET IBT). AVX2 kernels execute `vzeroupper` on every exit that touches `ymm`; AVX-512 kernels never touch `ymm0`–`ymm15`/`zmm0`–`zmm15`, so they need none.
  - Every `aarch64` entry point starts with `bti c` (`hint #34`) and never spills `x30` (PAC-RET compatible).
  - Zero `x86_64` red-zone usage (`-mno-red-zone`-safe for kernel/interrupt contexts) and automatic portable fallback when `sse2`/`neon` are disabled.
  - Zero libc symbol call-through, verified in release builds by `scripts/check_no_libc.sh`.

```sh
cargo test --release
cargo test --release --features mte-safe   # AArch64 16B-aligned-only scans
cargo test --release --all-features        # Verifies c-abi exports
scripts/check_no_libc.sh                   # Fails on any libc symbol reference
```

## Usage from Rust

Add `faststrings` to your `Cargo.toml`:

```toml
[dependencies]
faststrings = { git = "https://github.com/whb07/faststrings" }
```

Use either the safe slice/`CStr` helpers or the raw `extern "C"` routines:

```rust
use core::ffi::CStr;

let mut buf = [0u8; 16];
faststrings::fill_bytes(&mut buf, b'a');

let hay: &CStr = c"hello/faststrings";
assert_eq!(faststrings::cstr_len(hay), 17);
assert_eq!(faststrings::cstr_find_substr(hay, c"fast"), Some(6));
```

## Using from C

With `--features c-abi`, `faststrings` compiles into a self-contained native object inside `libfaststrings.rlib` with **zero external or libc symbol dependencies**, exporting all 23 standard `<string.h>` / POSIX / GNU names directly (no custom header is required — standard `<string.h>` declarations match).

### Build a static library (`.a`) or `LD_PRELOAD` shared library (`.so`)

```sh
# 1. Build with C ABI exports
#    Optional flags:
#      x86_64 AVX-512 only (no CPU detection): RUSTFLAGS="-C target-cpu=x86-64-v4"
#      x86_64 AVX2 only (no CPU detection): RUSTFLAGS="-C target-cpu=x86-64-v3"
#      AArch64 Arm MTE granule safety:    --features c-abi,mte-safe
cargo build --release --lib --features c-abi

# 2. Extract the self-contained object file from the rlib
mkdir -p target/c-abi
(cd target/c-abi && ar x ../release/libfaststrings.rlib)

# 3a. Package as a static library and link into a C program
ar rcs target/c-abi/libfaststrings.a target/c-abi/*.o
cc -O2 main.c target/c-abi/libfaststrings.a -o main

# 3b. Or build a shared library for LD_PRELOAD interposition (Linux)
cc -shared -o target/c-abi/libfaststrings.so target/c-abi/*.o
LD_PRELOAD=./target/c-abi/libfaststrings.so ./your_binary
```

Note: When calling standard functions like `memcpy`/`strlen` from C with `-O2`, compilers may inline constant-size calls as builtins; link-time calls (variable sizes, or with `-fno-builtin`) resolve to `faststrings`.

## License

Dual-licensed under either MIT or Apache-2.0, at your option.
