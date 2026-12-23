# faststrings

23 `<string.h>` routines in hand-written assembly, `no_std` with no dependencies. The goal is to beat glibc on realistic mixed sizes (mostly under 32B, tail to 4 KiB). When mixed-size and fixed-size results conflict, mixed wins.

Tuning rationale and measurements live in comments beside the kernels. Read them before changing a kernel, and record new findings there, not here.

## Settled decisions
- Never call libc, even indirectly: plain byte loops, `ptr::copy*` and `fill` compile to `memcpy`/`memset`. Use assembly, or volatile accesses in `portable.rs`. `scripts/check_no_libc.sh` checks this and needs `[profile.release]` without LTO.
- Don't use `#![no_builtins]`: it breaks downstream LTO.
- `rep movsb`/`rep stosb` were benchmarked and rejected.

## Kernel rules that fail silently
- Start with `hint #34` (aarch64) or `endbr64` (x86_64), nothing before it; end with `kernel_section_align!()`.
- `memcpy`, `memmove`, `memset`, `memcmp` and `memmem` never touch a byte outside their buffers. The other routines may over-read, but never into a 4 KiB page the C semantics don't reach, and never write out of bounds. With `mte-safe`, their scans use only 16B-aligned loads.
- aarch64: no `ldp q` loads (stalls on Apple). Apple and Neoverse often want different code; measure both.
- x86_64: no red zone. AVX2: `vzeroupper` before `ret` if `ymm` was used. AVX-512: only vector registers 16–31 (plus `xmm1` for `vpcmpistri`), no VBMI or later, masked accesses only within one page. SSE2: no `lzcnt`.
- Windows: the x86_64 kernels keep the System V ABI and are reached through `src/arch/x86_64/win64/`. Read its module docs before changing any x86_64 kernel: a new `xmm6`+ register or `rsp` change needs a matching edit there or `stack_alloc!`.
- IFUNC resolvers run before relocation finishes: self-contained assembly only.

## Testing
There is no CI. For assembly changes run `cargo test --release` in each mode the host supports:
- x86_64 `RUSTFLAGS`: none, `--cfg faststrings_force_stubs`, `--cfg faststrings_force_sse2`, `-C target-cpu=x86-64-v3`, `-C target-cpu=x86-64-v4`; for dispatch changes also `-C target-feature=+crt-static` with `--target`
- aarch64: default, `--features mte-safe`, `--all-features`; on SVE also `--cfg faststrings_force_neon` and `-C target-cpu=neoverse-n3`

Also run `cargo +nightly miri test`, `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check` and `scripts/check_no_libc.sh`. Bug fixes get a regression test in `tests/correctness.rs`.

## Benchmarking
`cargo bench --bench vs_glibc [-- --fleet | <function>]`, on an idle machine and pinned to a core on Linux and Windows. Across builds compare raw ns, not ratios to libc: code layout shifts libc's timings too. Include before/after numbers with hot-path changes.
