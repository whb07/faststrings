# faststrings

**Faster `memcpy`, `strlen`, `strstr` and 20 other C memory and string functions, for Rust and C.**

faststrings is a Rust library that replaces 23 functions from C's `<string.h>` with hand-written assembly. In our benchmarks it averages **1.4 to 1.8 times the speed of glibc on Linux**, across Intel, AMD, Arm server and Apple processors, and **2.6 to 3.2 times the speed of the system's own library on macOS and Windows**.

## Why use it

- **It is fast on the sizes programs really use.** Most calls handle only a few bytes. faststrings is tuned for that mix, not only for large buffers.
- **You can adopt it without rewriting your code.** Turn on one feature and add one line, and it replaces the standard functions across your whole Rust program. C programs can link to it, or load it with `LD_PRELOAD`.
- **It picks the best code for the CPU.** One x86-64 build runs on any x86-64 machine and uses AVX2 or AVX-512 when they are available.
- **It has no dependencies.** It is `no_std` and never calls libc, so it also works in kernels and other bare-metal code.
- **It is tested hard.** Tests check results against your system's C library, and place buffers against protected memory pages so that a stray read or write into one crashes the test.

## Is it right for you?

| Your platform | What you get |
| --- | --- |
| x86-64 Linux, Windows, macOS or BSD | AVX-512, AVX2 or SSE2 assembly |
| 64-bit Arm (`aarch64`) | NEON assembly, plus SVE for small copies |
| x86-64 UEFI, and other CPUs | Portable Rust code: correct, but not tuned for speed |

You need Rust 1.90 or later. Nightly is not required.

## Get started in Rust

Add the library to `Cargo.toml`:

```toml
[dependencies]
faststrings = "0.1"
```

Then use it in one of three ways.

**1. Call the safe functions.** They take slices and `CStr`, so you need no `unsafe`:

```rust
let mut buf = [0u8; 16];
faststrings::fill_bytes(&mut buf, b'a');

let path = c"hello/faststrings";
assert_eq!(faststrings::cstr_len(path), 17);
assert_eq!(faststrings::cstr_find_substr(path, c"fast"), Some(6));
assert_eq!(faststrings::find_bytes(b"key=value", b"="), Some(3));
```

**2. Speed up your whole program.** Turn on the `c-abi` feature:

```toml
faststrings = { version = "0.1", features = ["c-abi"] }
```

Then add this line to `main.rs`:

```rust
use faststrings as _;
```

Your code, the standard library and your Rust dependencies now use faststrings for `memcpy`, `strlen` and the rest.

**3. Call the C-style functions.** All 23 are available with their usual names and pointer arguments, such as `faststrings::memcpy(dst, src, n)`. These are `unsafe`, with the same rules as in C.

## Get started in C

You need no new header, because the functions match the standard `<string.h>` declarations.

Build the library:

```sh
cargo build --release --lib --features c-abi
mkdir -p target/c-abi
(cd target/c-abi && ar x ../release/libfaststrings.rlib)
```

Then link it into your program:

```sh
ar rcs target/c-abi/libfaststrings.a target/c-abi/*.o
cc -O2 main.c target/c-abi/libfaststrings.a -o main
```

Or, on Linux, use it with a program you have already built:

```sh
cc -shared -o target/c-abi/libfaststrings.so target/c-abi/*.o
LD_PRELOAD=./target/c-abi/libfaststrings.so ./your_binary
```

C compilers often replace small, fixed-size calls with their own inline code. Those calls do not reach faststrings unless you compile with `-fno-builtin`.

## Functions

| C function | Safe Rust function | | C function | Safe Rust function |
| --- | --- | --- | --- | --- |
| `memcpy` | `copy_bytes` | | `strrchr` | `cstr_rfind_byte` |
| `memmove` | `copy_within_bytes` | | `strstr` | `cstr_find_substr` |
| `memccpy` | `copy_until_byte` | | `strspn` | `cstr_span` |
| `memset` | `fill_bytes` | | `strcspn` | `cstr_cspan` |
| `memcmp` | `compare_bytes` | | `strpbrk` | `cstr_find_any` |
| `memchr` | `find_byte` | | `strcmp` | `cstr_compare` |
| `memrchr` | `rfind_byte` | | `strncmp` | `cstr_compare_n` |
| `memmem` | `find_bytes` | | `strcpy` | C-style only |
| `strlen` | `cstr_len` | | `stpcpy` | C-style only |
| `strnlen` | `cstr_len_bounded` | | `strncpy` | C-style only |
| `strchr` | `cstr_find_byte` | | `stpncpy` | C-style only |
| `strchrnul` | `cstr_find_byte_or_end` | | | |

## Performance

Each benchmark workload calls one function with a changing mix of sizes, modelled on production use: half the calls are 16 bytes or less, and 10% are larger than 256 bytes. A win means at least 5% faster than the system library, and a loss means more than 2% slower.

| Machine | Compared with | Average speed | Wins | Ties | Losses |
| --- | --- | --- | --- | --- | --- |
| Intel Xeon 8581C server (AVX-512), Windows Server 2025 | Microsoft C runtime | **3.17x** | 39 | 0 | 0 |
| Apple M5 Pro, macOS | Apple libSystem | **2.61x** | 45 | 1 | 0 |
| AMD Ryzen 9 5950X (AVX2), Windows 11 | Microsoft C runtime | **2.61x** | 39 | 0 | 0 |
| Apple M5 Pro, Linux in Docker | glibc 2.41 | **1.81x** | 49 | 1 | 0 |
| Arm Neoverse N3 server, Linux | glibc 2.39 | **1.60x** | 46 | 4 | 0 |
| Intel Xeon 8481C server (AVX-512), Linux | glibc 2.39 | **1.46x** | 44 | 6 | 0 |
| AMD EPYC 9B45 server (AVX-512), Linux | glibc 2.39 | **1.43x** | 41 | 8 | 1 |
| AMD Ryzen 9 5950X (AVX2), Linux | glibc 2.39 | **1.40x** | 40 | 10 | 0 |

Some examples, as a multiple of the system library's speed:

| Workload | Xeon 8581C, Windows | M5 Pro, macOS | Ryzen 5950X, Windows | M5 Pro, Linux | Neoverse N3 | Xeon 8481C, Linux | EPYC 9B45, Linux | Ryzen 5950X, Linux |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `memmem`, no match | – | 8.4x | – | 3.9x | 3.4x | 7.5x | 7.2x | 3.3x |
| `strstr`, no match | 2.5x | 6.4x | 1.9x | 5.1x | 4.0x | 2.1x | 2.0x | 4.7x |
| `memchr`, match found | 4.2x | 3.4x | 3.8x | 3.7x | 3.0x | 1.4x | 1.3x | 2.1–2.2x |
| `memset` | 2.4–2.8x | 2.2x | 1.6–1.9x | 1.3x | 1.3x | 1.2x | 1.1x | 1.4–1.5x |
| `memcpy` | 2.0–2.1x | 1.6x | 1.5–1.9x | 1.4x | 1.0x | 1.4x | 1.3x | 1.4–1.5x |

Searches gain the most. Some simple functions only match glibc on some machines, such as `memcpy` on the Neoverse N3.

There is one loss in these mixes: on the EPYC, `memset` is about 5% slower than glibc when the program reads the memory straight afterwards.

<details>
<summary>How we measured</summary>

- The averages are geometric means across 50 workloads. On macOS there are 46, because the benchmark compares `memrchr` and `strchrnul` only on Linux. On Windows there are 39, because its C runtime has no `memmem`, `memrchr`, `strchrnul`, `stpcpy` or `stpncpy`.
- The Windows figures are medians of three runs in a virtual machine, pinned to one core.
  - On the Ryzen, when one size repeats in a loop, the Microsoft runtime won 18 of 411 cases, by at most 2.7 ns and mostly on inputs of 64 bytes or less. In a single run with large buffers it was also up to 1.7x faster at copying and filling 1 MiB to 4 MiB that was not in the cache, and 1.4x to 4.4x slower when it was.
  - On the Xeon it won 36 of 411 such cases, by at most 2.1 ns, all but one on inputs of 96 bytes or less. With large buffers (16 KiB to 256 MiB, medians of five runs) faststrings won 50 of 83 cases and lost 9, by at most 12%. One case can be much slower: filling 64 MiB that is still in the L3 cache took 1.3x to 2.9x as long as writing through the cache would. On this processor faststrings bypasses the cache for fills from 32 MiB up, which is about twice as fast when the memory is not cached.
- All figures are for the default build, which chooses its x86-64 code when the program starts.
- Except on Windows and on the Ryzen, the figures are medians of seven runs. One of the seven runs in Docker was noisy and recorded four losses, all in `strcmp` and `strncmp`. The other six recorded none.
- On the EPYC, `strchrnul` ties when it finds a match, but single runs ranged from 0.78x to 1.27x: both libraries switch between two speeds from run to run.
- The Xeon, EPYC and Neoverse machines are Google Cloud virtual machines (`c3` for the 8481C, `c4` for the 8581C, `c4d` and `n4a`), with the benchmark pinned to one core.
- The Xeon 8481C figures were taken just before small changes to the AVX-512 `strchrnul`, `memchr` and `memrchr`.
- The Xeon 8481C and EPYC figures predate version 0.1.1, which made the AVX-512 `memcpy` about 2% faster on this mix.
- Building for one CPU level made little difference to the average: 1.43x on the EPYC with `x86-64-v4`, and 1.39x on the Ryzen with `x86-64-v3`.
- On Windows we have not measured the AVX-512 code on AMD processors.
- We have not yet measured the current code on older Intel servers (Skylake to Ice Lake), or on Intel chips without AVX-512.

</details>

Measure it on your own machine:

```sh
cargo bench --bench vs_glibc -- --fleet   # mixed sizes, about 4 seconds
cargo bench --bench vs_glibc              # adds fixed sizes, about 15 seconds
```

## Build options

| Option | Use it to |
| --- | --- |
| `--features c-abi` | Export all 23 functions under their standard C names |
| `--features mte-safe` | Run on Arm systems that use the Memory Tagging Extension (MTE) |
| `RUSTFLAGS="-C target-cpu=x86-64-v3"` | Always use AVX2, with no CPU check. The CPU must support it |
| `RUSTFLAGS="-C target-cpu=x86-64-v4"` | Always use AVX-512, with no CPU check. The CPU must support AVX-512 |

## Safety and testing

Rust cannot check assembly for memory errors, so the tests do that work:

- **Correct results:** every function is compared with the system C library, or with a simple reference version, across many sizes, alignments and random inputs.
- **No stray access:** buffers sit against protected memory pages, and marker bytes around each destination reveal writes outside it.
- **No worst-case slowdown:** `strstr` and `memmem` switch to a linear-time search when the input is hostile.
- **No hidden libc calls:** `scripts/check_no_libc.sh` fails if a release build refers to any C library function.

Miri and the address, hardware-address and memory sanitizers work without setup. Under these tools, faststrings switches to its portable Rust code.

Run the checks yourself:

```sh
cargo test --release
cargo test --release --features mte-safe
cargo test --release --all-features
scripts/check_no_libc.sh
```

## Technical details

**Choosing the code for the CPU**

- **Linux with glibc:** the loader picks the best x86-64 version of each function once, at startup (ELF IFUNC). Calls then carry no extra dispatch cost. SVE copies on Arm are chosen the same way.
- **Windows:** each function checks the CPU itself, with one compare and one or two predictable branches. A bad pointer raises an ordinary access violation.
- **Other x86-64 systems:** a short jump picks the version on each call.
- **Kernel targets without SSE2 or NEON:** the portable Rust code is used.

**Security and kernel use**

- Every assembly function starts with a valid branch target: `endbr64` for Intel CET, or `bti c` for Arm BTI.
- The x86-64 code does not use the red zone, so it works in kernels built with `-mno-red-zone`. As with any SIMD code, a kernel must save the vector registers first.
- `memcpy`, `memmove`, `memset`, `memcmp` and `memmem` never touch a byte outside their buffers. The other functions may read past the end of a string, but never into a memory page that the C rules do not already allow them to reach.

The reasons behind each design choice, with measurements, are in comments beside the code in `src/arch`.

## License

Use faststrings under either the [MIT](LICENSE-MIT) or the [Apache-2.0](LICENSE-APACHE) license, whichever you prefer.
