# AVX-512 (`x86-64-v4`) Implementation & Benchmark Report

## 0a. Follow-up: all 23 routines on AVX-512 (2026-12-19)

This supersedes the "kept 21 / pruned 2" outcome described in sections 1, 3 and 5 below, which are kept as the record of the original submission:

- `memrchr` and `strchrnul` now have dedicated AVX-512 kernels (`src/arch/x86_64/avx512/{memrchr,strchrnul}.rs`): a 32B EVEX `ymm16..31` tier 1 (no 64B line splits on short hits) scaling to 256B/iter `zmm` loops. All 23 dispatch stubs use the one three-way shape (`cmp byte ptr [rip + state], 1; jg avx512; je avx2; jae sse2`), the `@tier2` stub is gone, and a generic build has 92 naked `x86_64` functions (23 dispatch + 23 AVX-512 + 23 AVX2 + 23 SSE2), all starting with `endbr64`.
- `strcmp`/`strncmp` tier 1 moved from a 64B `zmm` window to a 32B `ymm16` window with a single-mask `vptestmb` + `vpcmpeqb{k}` + `inc` exit, and `memcmp` `33..=64B` uses two unmasked in-bounds 32B compares instead of a masked 64B load.

Measured on a Xeon 8581C (Emerald Rapids, GCP `n4`), glibc 2.39, pinned core, interleaved A/B of the same `vs_glibc` harness (9–15 rounds, medians; `x86-64-v4` build, generic dispatch within a few percent of it):

| Routine | Fleet trace, new vs previous | Fixed sizes |
|---|---|---|
| `memrchr` (was AVX2) | hit −8%, miss −11% | `>= 192B` 15–43% faster |
| `strchrnul` (was AVX2) | hit −5%, miss −16% | `>= 512B` 13–28% faster |
| `strcmp` | equal −4%, mixed −7 to −11% | equal strings `32..48B` 30–40% slower, `64..512B` 8–17% slower |
| `strncmp` | equal −8%, mixed −6 to −7% | `<= 24B` 5–10% faster, `32..48B` 30–38% slower, `64..256B` 5–10% slower |
| `memcmp` | equal 0%, mixed −4% | `12..32B` up to 9% faster |

The `strcmp`/`strncmp` trade is deliberate (fleet first): every equal string of 32B or more pays for the second step. Two alternatives were measured and rejected: inlining the `+32` exit as the fall-through (`32..48B` −7%, but `64..96B` +15–28%, fleet flat), and removing the page-check dependency of the `memcmp` `1..=32B` load mask (`xor eax, eax; dec eax` instead of `or eax, -1`: no difference in a dependent-chain harness, 7.2–7.6 ns either way).

## 0. Post-Review Revision

A pre-merge review found no correctness bugs (full test matrix, ~545M guard-page differential fuzz cases vs glibc, three independent kernel reviews with hardware reproducers) but two performance cliffs that the back-to-back `vs_glibc` loops could not see, both caused by unconditional 64B *masked* memory accesses in the short paths:

1. **Masked stores break store-to-load forwarding for the caller.** After `memcpy`/`memset`/`strcpy`/`stpcpy`/`strncpy`/`stpncpy`/`memccpy` wrote `<= 64B` with `vmovdqu8 [mem]{k}`, a dependent read of `dst` took ~9.7 ns instead of ~4.7 ns (AVX2 and glibc ~4.7 ns).
2. **Masked-off lanes on another page take a microcode assist.** When the 64B window ran into a page that was unmapped, never touched, or read-only (e.g. copy-on-write after `fork`), each call cost 90–280 ns: `memcpy`/`memset` n=8/24 next to such a page 105–160 ns (AVX2 kernels ~2 ns), `memcpy(NULL, NULL, 0)` 135–147 ns, `memmem` with a short haystack 230–280 ns, `memcmp` 235–270 ns. (glibc 2.39 takes the same assist in `memcmp` next to such a page, 231–262 ns, and in `memset(NULL, 0, 0)` / `memmem` with a page-edge needle, 111–263 ns.)

The revision (same branch):

- Removes **every** masked store. `memcpy`/`memset <= 64B` use branchless overlapping GPR stores (`8..=32B`) and EVEX `ymm16`/`ymm17` (`33..=64B`); `memccpy` and `strcpy`/`stpcpy` short copies use the same exact-length copy; `strcpy`/`stpcpy` tiers 2.5/3 finish with one plain 64B copy ending at the NUL (at least 64 string bytes always precede it; the cold page-cross path now re-enters Tier 1); `strncpy`/`stpncpy <= 64B` store the head from the NUL-padded register and the tail from a NUL-masked *load* of the same page-safe window, and pad with plain size-class stores. Short overlapping stores go tail-first / head-last so a read at `dst` always forwards from one store (this also removes the n=12 stall that AVX2 and glibc both have).
- Guards every masked load with an exact page-window check (`(p ^ (p + w - 1)) & 0x1000`) and an assist-free cold path: `memcmp` (plus an `n == 0` early return) tail-calls the AVX2 kernel, which uses no masks; `memmem` loads a page-edge needle from its aligned 64B block and shifts it into place in registers (two `vpermw` + a word shift; no VBMI, no stack round trip), runs its one-shot prefilter on windows ending at `hay + span`, and verifies page-edge candidates with a scalar loop; `strstr` verifies page-edge candidates (and page-edge needles) with its scalar loop.
- `memcpy`/`memset` return for `n == 0` before any other branch (also 4% faster on a fleet-shaped `<= 64B` mix in a same-binary A/B: the old layout took three taken branches for `n == 0`).
- Fixes a `strstr` regression: the page-edge chunk and the cold page-cross entry checked only `needle[0]`, so one 64B run of `needle[0]` at a page boundary spent the whole false-positive budget (1,000-byte run of spaces at offset `0xfc0`, needle `" x"`: 2,653 ns vs AVX2 59 ns). Both now apply the second probe byte from the block's own match mask shifted by `off` (top `off` lanes count as candidates), without touching the next page.
- Fixes a flaky unit test: backend sweeps reach the dispatch stubs through the Two-Way fallback and raced `dispatch_stubs_all_tiers_and_cold_init`, which mutated the process-wide `CPU_TIER`. The test now sweeps test-only copies of the stubs bound to their own tier byte (warm at every reachable tier, then cold), so production state is never touched.
- `memcpy`/`memmove` share one `33..=512B` block (`copy_33_512!`), which keeps each kernel's measured store order: `memcpy` stores the `33..=64B` tail first, `memmove` stores head-first (head-last stores at every size made tight overlapping `memmove` loops 1.1–1.35x slower at `64..=512B` on Zen 4). `memcmp`'s cold page-cross path for `<= 64B` now tail-calls the AVX2 kernel (+0.7 ns on that path on Zen 4, still ~90x faster than glibc's 275 ns there).
- Adds the missing cases to `vs_glibc`: "+ read dst" fleet traces for the copying functions and page-edge / null `n == 0` fixed cases.

Revised results (`vs_glibc`, new 50-workload / 595-case harness, Xeon 8481C, glibc 2.39, pinned core, interleaved runs):

| Build | Fleet geomean vs glibc | Fixed geomean | Full W / T / L |
|---|---:|---:|---:|
| `x86-64-v4`, revised | **1.40–1.41x** | **1.54–1.55x** | 470–475 / 79–87 / 38–41 |
| `x86-64-v4`, before revision | 1.34–1.35x | 1.54x | 510–512 / 51–52 / 32–33 |
| generic dispatch, revised | **1.32–1.33x** | **1.45x** | 406–413 / 96–104 / 85–86 |
| generic dispatch, before revision | 1.26–1.28x | 1.41x | 443–444 / 77–80 / 72–74 |
| master `x86-64-v3` (AVX2) | 1.25–1.27x | 1.35x | 395–400 / 64–76 / 124–131 |

- Every "+ read dst" workload went from a loss vs glibc to a win (e.g. `memcpy` 9.55 -> 5.33 ns, glibc 7.47; `strcpy` 9.88 -> 5.70 ns, glibc 5.91), and every page-edge / null case dropped to 1.7–2.6 ns (`memmem` 4.5–9.5 ns). glibc in the same cases: 2.9–3.8 ns for `memcpy`/`memset` and `memcpy(NULL, NULL, 0)`, 23 ns for `memmem` with a page-edge haystack, and 111–263 ns for `memset(NULL, 0, 0)`, `memcmp`, and `memmem` with a page-edge needle (all measured with `black_box`ed function pointers; an earlier harness let LLVM delete the libc call for `n == 0`).
- The cost is plain back-to-back short copies: e.g. `memset` fleet 2.25 -> 2.63 ns and `memccpy` hit 2.99 -> 3.55 ns, still ahead of AVX2 (3.08 / 4.13 ns) and glibc (2.91 / 8.10 ns). `strcpy`/`stpcpy` were restructured to a 32B-first scan (one size branch for `<= 31B`) to stay ahead of AVX2 and glibc (4.33 / 4.51 ns vs AVX2 4.46 / 4.80 ns, glibc 4.47 / 4.76 ns).
- Remaining fleet losses vs glibc are all in functions this revision did not touch and were already marginal: `strcmp`/`strncmp` (0.97–0.98x), and `memrchr`/`strchrnul`, which run AVX2 by design. Comparing different bench binaries, code layout alone moves sub-3 ns workloads (glibc's included) by up to ~30%, so compare raw `faststrings` ns across builds.
- Golden Cove store forwarding, measured: a 512-bit store forwards only to loads within its low 32 bytes, while a 256-bit store forwards to any 8-byte-aligned load inside it. So reads of bytes 32..63 of any 64B store issued right after `memcpy`/`memset` of `65B+` wait for the store to commit (~10 ns dependent latency vs ~4.7 ns). glibc 2.39 (`zmm` stores) behaves the same; the AVX2 kernels (`ymm` stores) do not. Switching the `65..=128B` path to 4x `ymm` stores removes it but costs ~0.67 ns (~25%) per back-to-back call in that size class, so it is left as a tuning decision.
- Zen 4 (EPYC 9B14) follow-up: copy-then-read of 33–256B strings was 0.6–1.3 ns behind glibc because unaligned reads of `src` sharing page offsets with the previous call's `dst` stores were held behind those stores (4 KiB aliasing). `strcpy`/`stpcpy` now scan bytes 32..63 as a 32B-aligned block relative to `src & -32` (glibc's shape) and finish the first 64B block with two 32B copies: 40–256B dependent read 7.1–7.5 -> 5.7–6.7 ns on Zen 4 (glibc 6.0–7.0), unchanged on Sapphire Rapids (4.7 ns). The fleet copy-then-read workload on Zen 4 still trails glibc by ~5% (`strcpy` 7.9 vs 7.5 ns); that remainder comes from the long-string tail, not this path.
- A `memmem` needle that ends within 64B of a page end costs ~1–4 ns extra per call (register shift); and the AVX-512 tier is selected on any CPU with the required features. It has been benchmarked on Sapphire Rapids and Zen 4 (EPYC 9B14: `x86-64-v4` fleet 1.41x vs glibc against 1.33x for AVX2), but not on Skylake-SP/Cascade Lake/Ice Lake, which lower clocks for 512-bit code.

---

## 1. Executive Summary

We designed, implemented, microarchitecturally tuned, and audited hand-written `#[unsafe(naked)]` AVX-512 assembly kernels for `faststrings` on branch `avx512`, evaluated on a dedicated GCP Intel Sapphire Rapids (Golden Cove) host against both our existing AVX2 (`x86-64-v3`) kernels and Ubuntu GLIBC 2.39 (whose IFUNCs already deploy 512-bit ZMM for `memcpy`/`memmove`/`memset` and 256-bit EVEX for string/search routines).

Following the strict acceptance bar — **keep an AVX-512 kernel if and only if it clearly trounces the existing AVX2 implementation across realistic mixed-size fleet traces and fixed-size sweeps (`0..=4096B`)** — we evaluated all 23 routines, **kept 21**, and **pruned 2 (`memrchr`, `strchrnul`)** back to zero-overhead AVX2 dispatch.

### Headline Results (original submission, pre-revision: 43-workload / 577-case harness, masked-store kernels)

| Build Mode | Wins / Ties / Losses (577 cases) | Fleet Geomean vs glibc (3x stability) | Fixed Geomean vs glibc |
|---|---:|---:|---:|
| **Baseline AVX2** (`-C target-cpu=x86-64-v3`) | 386W / 77T / 114L | **1.29x** (`1.28x`, `1.29x`, `1.28x`) | **1.34x** |
| **New AVX-512** (`-C target-cpu=x86-64-v4`) | **495W / 52T / 30L** | **1.49x** (`1.49x`, `1.48x`, `1.49x`) | **1.63x** |
| **Baseline Generic** (runtime dispatch → AVX2) | 310W / 101T / 166L | **1.22x** | **1.24x** |
| **New Generic** (runtime dispatch → AVX-512/AVX2) | **436W / 80T / 61L** | **1.41x** (`1.41x`, `1.41x`, `1.40x`) | **1.51x** |

- Compile-time `x86-64-v4` eliminated **84 losses** vs glibc (`114L -> 30L`, where 16 of the remaining 30 losses belong to the two deliberately pruned AVX2 functions `memrchr` and `strchrnul`) and lifted overall fleet speedup from **1.29x → 1.49x** and fixed-sweep speedup from **1.34x → 1.63x**.
- Even **generic** `x86_64` builds (zero `-C target-cpu` flags, what downstream crates receive by default) jump from **1.22x / 1.24x** to **1.41x / 1.51x** — decisively outperforming compile-time `x86-64-v3` AVX2.
- All **21 kept AVX-512 kernels** avoid `ymm0..15`/`zmm0..15` entirely (operating in `xmm16..zmm31` and opmask registers `k0..k7`, with only 128-bit `xmm1` used by `vpcmpistri` in `strspn`/`strcspn`/`strpbrk`, which leaves upper bits zero and requires **zero `vzeroupper` instructions**), start with Intel CET `endbr64` at offset `+0`, never access the red zone, never clobber callee-saved registers, never use `rep movsb`/`rep stosb`, and reference zero C library symbols.

---

## 2. Test Environment & Methodology

- **Host:** GCP `c3-standard-8` spot VM.
- **CPU:** Intel Xeon Platinum 8481C @ 2.70 GHz (Sapphire Rapids / Golden Cove, Model 143, 4 physical cores / 8 vCPUs, 48 KiB L1d/core, 2 MiB L2/core, 105 MiB L3; steady ~3.00 GHz = `0.333 ns/cycle` under single-core load).
- **ISA Baseline Required (`x86-64-v4`):** `AVX512F + AVX512BW + AVX512VL + AVX512DQ + BMI1 + BMI2 + AVX2 + SSE4.2` (plus OS `XCR0` opmask + ZMM state bits `0xE6`).
- **System libc:** Ubuntu GLIBC 2.39 (`Linux 7.0.0-1021-gcp`, Ubuntu 24.04).
- **Toolchain:** `rustc 1.100.1` / `cargo 1.100.1`.
- **Benchmarking Harness:** `benches/vs_glibc.rs` pinned to idle physical core 2 (`taskset -c 2`), interleaved 7-sample medians through `black_box`ed `extern "C"` function pointers, covering:
  - Empirical mixed-size fleet traces (43 fleet workloads in the original harness, 50 after the revision added "+ read dst" traces; P50 = 8–16B, P80 = 24–32B, P85 = 64–128B, P90 = 128–256B, 10% tail to 4 KiB) that defeat size-class branch predictors.
  - Fixed-size sweeps `0..=4096B` (aligned & unaligned, hit & miss, equal & mismatch, overlapping & disjoint, short & long needles/charsets).
  - Final fleet metrics verified across **3 consecutive runs** per mode (`v4`, `v3`, `generic`), showing `<= 0.01x` run-to-run variance.

---

## 3. 3-Tier `x86_64` Dispatch Architecture

(As submitted. `src/arch/x86_64/mod.rs` is the reference for the current feature sets and dispatch.)

In `src/arch/x86_64/mod.rs`, compilation and runtime dispatch support four cleanly separated modes:

1. **Compile-time `x86-64-v4`** (native `target_feature` gate via `cfg_x86_tier!` when `avx512f + avx512bw + avx512vl + avx512dq + bmi1 + bmi2 + avx2 + sse4.2` are enabled, without `faststrings_force_sse2`): exports `avx512::*` directly (with `memrchr` and `strchrnul` re-exported directly from `avx2::*`) — **zero runtime dispatch overhead**.
2. **Compile-time `x86-64-v3`** (native `avx2 + sse4.2` without all AVX-512 features, without `faststrings_force_sse2`): exports `avx2::*` directly — zero overhead and clean A/B baseline.
3. **Forced SSE2** (`--cfg faststrings_force_sse2`): exports `sse2::*` directly for CI/fallback verification.
4. **Generic `x86_64` (default):** probes CPUID + `XGETBV` (`XCR0 & 0xE6 == 0xE6` for ZMM/opmask OS state, `CPUID(7,0).EBX` for `BMI1 | AVX2 | BMI2 | AVX512F | AVX512DQ | AVX512BW | AVX512VL`) once and caches `CPU_TIER: AtomicI8` (`2` = AVX-512 v4, `1` = AVX2+SSE4.2, `-1` = SSE2).
   - **21 AVX-512 functions** use `dispatch_stub!(@tier3)`: `endbr64; cmp byte ptr [rip + CPU_TIER], 1; jg avx512_fn; je avx2_fn; jae sse2_fn` (3-instruction, 17-byte zero-frame hot path on AVX-512 CPUs; single memory compare across all 4 states, fitting the entire stub inside a single 64-byte cache line).
   - **2 pruned functions (`memrchr`, `strchrnul`)** use `dispatch_stub!(@tier2)`: `endbr64; cmp byte ptr [rip + CPU_TIER], 0; jg avx2_fn; jl sse2_fn` (matches both tier 1 and tier 2 with zero extra branch overhead).

---

## 4. Microarchitectural Discoveries & Rejected Approaches

Tuning on real Sapphire Rapids silicon surfaced six high-impact findings that directly shaped the final kernels:

1. **Zero-`vzeroupper` via `xmm16..zmm31` + `k0..k7`:**
   - Every kept AVX-512 kernel avoids `ymm0..15`/`zmm0..15` entirely (the 128-bit `vpcmpistri` in `strspn`/`strcspn`/`strpbrk` uses only `xmm1`, which leaves upper bits zero). This completely eliminates `vzeroupper` on all exit paths.
   - We A/B-tested **hybrid VEX-short (`ymm0..4`, `vpmovmskb`) + EVEX-wide (`zmm16..23`)** kernels on `strchr`, `strchrnul`, `memrchr`, `strcmp`, and `strncmp`. On Sapphire Rapids, mixing VEX + EVEX + `vzeroupper` inside one function degraded `32B..256B` throughput across all 5 functions (`strchrnul` dropped from `19W/4T/2L` to `6W/13T/6L`; `memrchr` dropped from `24W/1T/0L` to `16W/6T/3L`; overall `v4` fell from `522W/15L` to `486W/19L`). Pure EVEX `zmm16..31` won decisively everywhere it was kept.
2. **Golden Cove Masked-Store STLF Trap (`memmove`):**
   - Masked `vmovdqu8 [rdi]{k1}, zmm16` cannot store-to-load forward to a subsequent overlapping load, causing a ~24-cycle (`8.10 ns`) replay stall in overlapping `memmove` loops even at `n = 0`.
   - The original kernels used masked stores for all other (disjoint) writes; that was reversed in the revision (section 0), because the same stall hits the caller whenever it reads `dst` after the call. `memmove` keeps non-masked load-all-then-store-all tiers (`GPR` `0..15B`, 2x `xmm16/17` `16..32B`, 2x `ymm16/17` `33..64B`, 2x/4x/8x `zmm16..23` `65..512B`, 256B/iter ZMM loops `> 512B`), which removed all 7 of its AVX2 losses (`11W/14T/0L`).
3. **512-bit Port 0 vs. Port 5 Balancing:**
   - On Golden Cove, 512-bit `vpminub`, `korq`, `kortestq`, and `kmovq` contend on Port 0, while `vpcmpeqb k` and `vptestmb`/`vptestnmb` execute on Port 5; `vmovdqa64 reg, reg` is 0-cycle renamer-eliminated.
   - Balancing P0/P5 unlocked +30–60% 4 KiB throughput gains:
     - `strlen` / `strnlen`: folded `2x vpminub` + `2x vpcmpeqb` + `kortestq k1, k2` (20.5 ns @ 4 KiB vs 30.8 ns AVX2).
     - `strchr`: zero-`korq` 256B/iter loop using `vpcmpneqb k1`, `vpcmpneqb k4{k1}`, `2x vpxorq`, `5x vpminub`, `vptestmb k0{k4}`, `kortestq` + zero-rescan 256B alignment (24W/1T/0L, 38.9 ns @ 4 KiB vs 54.1 ns AVX2).
     - `strcmp` / `strncmp`: zero-`kandq` chained `vpcmpeqb k2{k1}/k3{k2}/k4{k3}` + `3x vpminub` + `vptestmb k0{k4}` + `kortestq` (38.5 / 37.3 ns @ 4 KiB vs 68.9 / 69.2 ns AVX2 — **1.79x–1.85x faster**).
     - `strrchr`: replacing `4x kmovq` (P0 saturation, 62.5 ns @ 4 KiB) with 0-cycle renamer `vmovdqa64 zmm24..27` in State 2 dropped 4 KiB path scan to **36.97 ns** (**2.35x vs glibc**, 1.55x vs AVX2).
4. **Fault-Suppressed Masked Loads/Compares & Cache-Line Splits (`memcmp`):**
   - Both `vmovdqu8 reg{k}{z}, [mem]` and `vpcmpnequb k{k1}, reg, [mem]` suppress page faults on masked-off lanes (including `k = 0` on null/dangling pointers and flush against `PROT_NONE` guard pages). Suppression is correct but not free: when masked-off lanes touch a page that is unmapped, never touched, or read-only, the access takes a ~100–270 ns microcode assist (see section 0), so the revision guards every masked access with an exact page-window check.
   - For `memcmp`, using 256-bit EVEX `ymm16` for `0..=32B` (48% cache-line split rate vs 98% for 64B ZMM) + masked 64B ZMM for `33..=64B` + `vpternlogq(0xFE)` 256B/iter loop flipped `memcmp` from **5W/1T/14L** (AVX2) to **19W/0T/1L** (+34% fleet equal, +57% fixed geomean vs AVX2).
   - Rejected: branchless `tzcnt+cmovc+2x movzx` on `0..=32B` (hurt equal calls by +9 cycles) and `(a | b) & 0xfff` page checks (caused 13–25% false-positive page-edge mispredicts on independent buffer alignments).
5. **Cold Needle Page-Edge Vectorization (`strstr`):**
   - Stack-allocated short needles occasionally land at `(needle & 0xfff) > 0xfc0`; a scalar needle-length loop caused 8–12 ns regressions. Replacing it with a 64B aligned-down load (the revision then verifies those needles' candidates with the scalar loop instead of a masked preload, see section 0) turned `strstr` from **18W/5T/11L** (AVX2) into **33W/1T/0L** (+42.5% fleet hit vs AVX2, 1.73x fixed vs glibc).
6. **`strspn`/`strcspn`/`strpbrk` `vpcmpistri` → ZMM LUT Crossover:**
   - Upgrading from `vpcmpistri` to the 32B stack nibble-LUT at 128B caused a regression at 256B (`29.2 ns` vs `17.5 ns`) due to scalar LUT-build + partial-store-to-128-bit-load STLF stall (~16 ns) plus an 80B backtrack from `-128` alignment. Raising the upgrade threshold to 256B, aligning to `-64` (at most 48B backtrack; 16B on 64B-aligned inputs), using BMI2 `shlx` in LUT construction, and `kortestq` in the 2..4-byte ZMM loops eliminated the 256B dip completely (`strcspn` and `strpbrk` both **27W/0T/0L**; `strspn` **+55.3% fleet small-set**, **6.11x @ 4 KiB**).

---

## 5. Complete Per-Function Results (Kept vs. Pruned)

**Pre-revision numbers** (original submission, 43-workload harness, masked-store kernels; see section 0 for the revised kernels). Fleet metrics are 3-run medians (`--fleet`); fixed metrics and W/T/L counts are from the full 577-case sweep (`0..=4096B`) on idle core 2. `v4 / v3` columns report direct `ns(v3) / ns(v4)` geometric means (note: on `<= 24B` micro-cases, binary layout differences between the `v4` and `v3` benchmark harnesses can shift both `faststrings` and `libc` by ±1 cycle, so `strlen` and pruned `strchrnul` also note their libc-normalized ratio).

| Function | Decision | `v4` W/T/L | `v3` W/T/L | `v4` Fleet vs libc | `v3` Fleet vs libc | `v4 / v3` Fleet | `v4` Fixed vs libc | `v3` Fixed vs libc | `v4 / v3` Fixed | Generic Fleet vs libc | `v4` 4 KiB (ns) | `v3` 4 KiB (ns) | glibc 4 KiB (ns) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `memcpy` | **KEPT** | 16/6/2 | 12/3/9 | 1.26x | 1.19x | **1.14x** | 1.38x | 1.15x | **1.22x** | 1.14x | **22.73** | 26.93 | 25.25 |
| `memset` | **KEPT** | 20/3/1 | 14/4/6 | 1.27x | 1.00x | **1.29x** | 1.34x | 1.10x | **1.18x** | 1.14x | **22.14** | 24.69 | 24.31 |
| `memmove` | **KEPT** | 11/14/0 | 10/8/7 | 1.18x | 1.15x | **1.03x** | 1.07x | 1.00x | **1.09x** | 0.98x | **29.00** | 38.73 | 31.14 |
| `memcmp` | **KEPT** | 19/0/1 | 5/1/14 | 1.02x | 0.86x | **1.21x** | 1.53x | 0.97x | **1.57x** | 0.98x | **30.46** | 48.45 | 45.90 |
| `memchr` | **KEPT** | 24/0/1 | 17/3/5 | 1.15x | 1.10x | **1.05x** | 1.30x | 1.20x | **1.07x** | 1.18x | **27.58** | 39.77 | 34.87 |
| `memrchr` | **PRUNED** | 9/6/10 | 10/4/11 | 1.06x | 1.04x | 1.01x *(AVX2)* | 1.03x | 1.05x | 0.99x *(AVX2)* | 1.02x | 40.38 | 40.09 | 34.89 |
| `memccpy` | **KEPT** | 25/0/0 | 25/0/0 | 2.37x | 1.87x | **1.31x** | 2.18x | 1.73x | **1.26x** | 2.18x | **26.07** | 50.04 | 73.55 |
| `memmem` | **KEPT** | 33/0/0 | 33/0/0 | 7.28x | 4.15x | **1.81x** | 9.46x | 6.45x | **1.47x** | 6.91x | **52.91** | 97.53 | 3231.52 |
| `strlen` | **KEPT** | 24/0/0 | 20/1/3 | 1.02x | 1.06x | 0.95x | 1.47x | 1.25x | **1.00x** *(1.18x norm)* | 1.02x | **20.52** | 30.82 | 28.17 |
| `strnlen` | **KEPT** | 24/1/0 | 13/9/3 | 1.32x | 1.04x | **1.08x** | 1.33x | 1.08x | **1.34x** | 1.12x | **20.97** | 33.08 | 30.94 |
| `strchr` | **KEPT** | 24/1/0 | 18/2/5 | 1.10x | 1.09x | **1.01x** | 1.41x | 1.21x | **1.17x** | 1.16x | **38.91** | 54.13 | 47.43 |
| `strchrnul` | **PRUNED** | 15/4/6 | 17/2/6 | 1.00x | 1.01x | 0.98x *(AVX2)* | 1.08x | 1.13x | 1.11x *(AVX2; 0.95x norm)* | 1.09x | 53.56 | 53.83 | 47.19 |
| `strrchr` | **KEPT** | 23/0/2 | 19/1/5 | 1.30x | 1.16x | **1.12x** | 1.27x | 1.17x | **1.07x** | 1.26x | **36.97** | 57.20 | 86.92 |
| `strstr` | **KEPT** | 33/1/0 | 18/5/11 | 1.63x | 1.29x | **1.24x** | 1.73x | 1.19x | **1.36x** | 1.53x | **77.19** | 114.79 | 79.95 |
| `strspn` | **KEPT** | 20/3/3 | 18/5/3 | 2.01x | 1.51x | **1.32x** | 1.77x | 1.37x | **1.28x** | 1.85x | **45.08** | 88.99 | 275.59 |
| `strcspn` | **KEPT** | 27/0/0 | 27/0/0 | 2.28x | 1.99x | **1.12x** | 2.42x | 2.02x | **1.20x** | 2.14x | **66.22** | 96.15 | 351.88 |
| `strpbrk` | **KEPT** | 27/0/0 | 27/0/0 | 2.32x | 1.78x | **1.12x** | 2.09x | 1.80x | **1.17x** | 2.23x | **66.24** | 96.26 | 350.20 |
| `strcmp` | **KEPT** | 18/0/2 | 12/1/7 | 0.97x | 0.95x | **1.03x** | 1.48x | 1.14x | **1.41x** | 1.00x | **38.50** | 68.87 | 59.63 |
| `strncmp` | **KEPT** | 9/10/1 | 13/0/7 | 0.98x | 0.98x | **1.03x** | 1.20x | 1.07x | **1.21x** | 0.97x | **37.33** | 69.20 | 60.75 |
| `strcpy` | **KEPT** | 24/0/0 | 11/11/2 | 1.19x | 0.97x | **1.11x** | 1.37x | 1.05x | **1.22x** | 1.08x | **26.46** | 41.03 | 40.67 |
| `stpcpy` | **KEPT** | 23/1/0 | 11/12/1 | 1.13x | 0.97x | **1.07x** | 1.35x | 1.10x | **1.15x** | 1.02x | **27.29** | 41.42 | 40.80 |
| `strncpy` | **KEPT** | 24/0/1 | 18/2/5 | 1.42x | 1.12x | **1.31x** | 1.49x | 1.20x | **1.28x** | 1.20x | **26.32** | 42.66 | 41.98 |
| `stpncpy` | **KEPT** | 23/2/0 | 18/3/4 | 1.36x | 1.16x | **1.17x** | 1.41x | 1.18x | **1.22x** | 1.19x | **26.82** | 42.73 | 41.97 |

### Why `memrchr` and `strchrnul` Were Pruned

Both functions were prototyped and tuned across multiple designs (pure EVEX 64B, masked fault-suppressed `vpcmpeqb k0{k1}`, and hybrid VEX-short + EVEX-wide) before being rejected:

- **`strchrnul`**:
  - Pure EVEX 64B regressed `FLEET hit ('/')` by **-20%** (`2.35 ns` vs AVX2 `1.88 ns`) and overall fleet geomean (`0.96x v4`, `0.90x generic`, turning generic hit into a -24% loss vs glibc `2.11 ns`). The root cause is latency: EVEX `vpxorq + vpminub + vptestnmb + kmovq` is 8 cycles vs AVX2's 5-cycle `vpcmpeqb + vpor + vpmovmskb`, compounded by 64B cache-line splits on short hits.
  - Hybrid VEX-short + EVEX-wide fixed `FLEET hit` (`1.99 ns`) but regressed `32B..192B` (`6W/13T/6L`) due to VEX-to-EVEX transition overhead.
- **`memrchr`**:
  - Pure EVEX 64B regressed every `1..=64B` fixed size (`2.34–2.67 ns` vs AVX2 `2.00 ns`, -14% to -25%) and regressed `FLEET hit ('/')` (`2.13–2.16 ns` vs `2.07 ns`; `2.84 ns` vs `2.62 ns` in generic, turning generic hit into a -23.5% loss vs glibc). EVEX `vpcmpeqb k + kmovq` (6 cycles) is 2 cycles slower than AVX2 `vpcmpeqb + vpmovmskb` (4 cycles), and hybrid VEX+EVEX dropped `FLEET hit` to `2.48 ns` (`0.88x` loss). Overall `v4/v3` geomean was `1.01x` fleet / `0.99x` fixed.

Routing both directly to `avx2::{memrchr, strchrnul}` via `dispatch_stub!(@tier2)` preserves peak fleet/short latency with zero code bloat or dispatch overhead.

---

## 6. Selected Fleet Trace Highlights (3-Run Medians, ns; pre-revision)

| Workload | `v4` AVX-512 | `v3` AVX2 | Generic Dispatch | glibc 2.39 | `v4` vs `v3` | `v4` vs glibc |
|---|---:|---:|---:|---:|---:|---:|
| `memcpy` FLEET | **2.84** | 3.24 | 3.16 | 3.56 | **+14.1%** | **1.25x** |
| `memset` FLEET | **2.25** | 2.90 | 2.54 | 2.86 | **+28.9%** | **1.27x** |
| `memcmp` FLEET equal | **3.09** | 4.14 | 3.46 | 3.35 | **+34.0%** | **1.08x** |
| `memcmp` FLEET mixed | **3.90** | 4.26 | 3.96 | 3.75 | **+9.2%** | 0.96x |
| `memmove` FLEET overlap | **3.15** | 3.40 | 3.78 | 3.67 | **+7.9%** | **1.17x** |
| `memchr` FLEET miss | **2.94** | 3.37 | 3.29 | 3.54 | **+14.6%** | **1.20x** |
| `memccpy` FLEET hit | **3.02** | 4.69 | 3.66 | 8.21 | **+55.3%** | **2.72x** |
| `memmem` FLEET hit | **4.68** | 8.77 | 5.08 | 23.45 | **+87.4%** | **5.01x** |
| `memmem` FLEET miss | **6.27** | 10.93 | 6.35 | 66.05 | **+74.3%** | **10.53x** |
| `strnlen` FLEET bounded | **2.78** | 3.05 | 2.80 | 3.67 | **+9.7%** | **1.32x** |
| `strchr` FLEET miss | **3.56** | 3.95 | 3.69 | 4.22 | **+11.0%** | **1.19x** |
| `strrchr` FLEET multi-hit | **3.44** | 3.96 | 3.61 | 4.37 | **+15.1%** | **1.27x** |
| `strstr` FLEET hit | **5.77** | 8.22 | 6.12 | 6.65 | **+42.5%** | **1.15x** |
| `strstr` FLEET miss | **7.03** | 7.60 | 7.24 | 16.20 | **+8.1%** | **2.30x** |
| `strspn` FLEET small (2B) | **3.94** | 6.12 | 4.20 | 11.73 | **+55.3%** | **2.98x** |
| `strcspn` FLEET 4B miss | **7.71** | 10.07 | 7.27 | 20.33 | **+30.6%** | **2.64x** |
| `strpbrk` FLEET 4B miss | **6.95** | 8.72 | 7.20 | 19.40 | **+25.5%** | **2.79x** |
| `strcpy` FLEET | **3.87** | 4.28 | 4.11 | 4.57 | **+10.6%** | **1.18x** |
| `strncpy` FLEET (NUL+pad) | **4.23** | 5.39 | 4.73 | 5.75 | **+27.4%** | **1.36x** |
| `strncpy` FLEET (trunc) | **3.18** | 4.31 | 3.71 | 4.71 | **+35.5%** | **1.48x** |
| `stpncpy` FLEET (trunc) | **3.50** | 4.18 | 3.76 | 4.85 | **+19.4%** | **1.39x** |

---

## 7. Verification & Hardening Matrix (original submission)

Test counts below are from the original submission; the revision's verification is summarized in section 0. All checks passed with zero failures and zero warnings:

| Check | Scope / Command | Result |
|---|---|---|
| `x86_64` debug tests | `cargo test` (triple-backend + dispatch-stub unit sweep + 23 correctness/guard-page tests) | **PASS** (5/5 + 23/23) |
| `x86_64` generic release | `cargo test --release` (runtime dispatch → AVX-512/AVX2 + tier transition tests) | **PASS** (5/5 + 23/23) |
| `x86_64` compile-time `v4` | `RUSTFLAGS="-C target-cpu=x86-64-v4" cargo test --release` | **PASS** (3/3 + 23/23) |
| `x86_64` compile-time `v3` | `RUSTFLAGS="-C target-cpu=x86-64-v3" cargo test --release` | **PASS** (2/2 + 23/23) |
| `x86_64` forced SSE2 | `RUSTFLAGS="--cfg faststrings_force_sse2" cargo test --release` | **PASS** (2/2 + 23/23) |
| `x86_64` features | `cargo test --release --features c-abi` & `--all-features` | **PASS** (5/5 + 23/23 each) |
| Clippy pedantic (`-D warnings`) | All 6 modes (`generic`, `--all-features`, `--lib --no-default-features`, `v4`, `v3`, `sse2`) | **PASS** (0 warnings) |
| Rustdoc (`-D warnings`) | `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps` | **PASS** (0 warnings) |
| Formatting | `cargo fmt --all -- --check` | **PASS** |
| Zero libc symbols | `scripts/check_no_libc.sh` (`generic`, `x86-64-v3`, `x86-64-v4`, both `default` and `c-abi`) | **PASS** (0 foreign symbols) |
| `objdump` CET + Hygiene Audit | All 90 `x86_64` naked fns (23 dispatch + 21 AVX-512 + 23 AVX2 + 23 SSE2) | **PASS**: 90/90 `endbr64` (`f3 0f 1e fa`) at `+0`; 23/23 dispatch stubs `<= 64B`; 21/21 AVX-512 zero `ymm0..15`/`zmm0..15`, zero red-zone `[rsp-...]`, zero callee-saved clobbers, zero `rep movs`/`rep stos` |
| `aarch64` macOS sanity | `cargo test --release`, `--features mte-safe`, `cargo clippy --all-targets -- -D warnings` | **PASS** |
| AddressSanitizer | `RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --target aarch64-apple-darwin` | **PASS** (1/1 + 23/23) |
| Miri | `cargo +nightly miri test` | **PASS** (1/1 + 19/19) |
