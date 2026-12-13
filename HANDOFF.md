# Handoff: aarch64 tuning against glibc

Status as of 2026-12-13, branch `no-std-dispatch-cleanup`. Read `AGENTS.md`
first; this file records where the performance work stands, how to continue
it, and what was learned.

## Where things stand

Measured on aarch64 Linux (Docker on an Apple M5, glibc 2.41), 7-run medians,
ratio = faststrings / glibc (below 1 is faster).

| | Start of this work | Now |
|---|---|---|
| Fixed-size cases, geomean | 0.744 | 0.696 |
| Fixed-size cases slower than glibc (>1.05) | 98 of 420 | 64 of 420 |
| Size mixes, geomean | 0.942 | about 0.80 |
| Size mixes slower than glibc | 10 of 18 | 2 of 18 |

Size mixes (the realistic case: size changes on every call):

| Mix | Start | Now |
|---|---|---|
| `strlen` | 1.14 | 0.83 |
| `strnlen` | 1.13 | 0.83 |
| `memchr` | 1.18 | 1.00 |
| `memrchr` | 1.23 | 1.05 |
| `strchr` | 1.47 | **1.12** (still behind) |
| `strrchr` | 1.23 | 0.81 |
| `strcpy` | 1.23 | 0.97 |
| `strcmp` / `strncmp` | 0.89 / 0.78 | 0.84 / 0.70 |
| `memcmp` | 1.20 | 0.97 |
| `memset` | 1.26 | 1.00 |
| `memcpy` | 1.10 | **1.07** (still behind) |
| `memmove` | 0.96 | 0.99 |

Fixed sizes, geomean per function (and cases slower than glibc):

| Function | Start | Now |
|---|---|---|
| `memcpy` | 0.94 (4) | 0.93 (0 of 49) |
| `memmove` | 1.00 (15) | 0.96 (7 of 47) |
| `memset` | 1.00 (2) | 0.99 (3 of 30) |
| `memcmp` | 1.08 (16) | 1.03 (12 of 31) |
| `memchr` | 0.96 (9) | 0.84 (5 of 28) |
| `memrchr` | 0.80 (3) | 0.57 (0 of 12) |
| `strlen` | 0.97 (10) | 0.76 (6 of 32) |
| `strcmp` | 0.76 (4) | 0.72 (4 of 24) |
| `strcpy` | 1.05 (15) | 1.00 (12 of 22) |
| `strcat` | 1.03 (3) | 1.07 (3 of 8) |
| `strchr` | 1.05 (6) | 0.92 (3 of 14) |
| `strrchr` | 0.84 (6) | 0.73 (4 of 12) |

x86_64 has **not** been tuned in this work (the owner's instruction: finish
aarch64 first). All new code paths are aarch64-gated; x86_64 passes its test
matrix. One mix run on a Ryzen 9 5950X (glibc 2.39) shows 12 of 18 mixes
behind glibc, geomean 1.10 — that is the next big piece of work.

## What changed

- **Scan driver** (`src/scan.rs`, `first_one_input`): every size class is
  reached with at most one taken branch; classes are branch-free where the
  expected outcome allows. Two-input scans keep the older ladder
  (`first_two_inputs`).
- **Page-safe over-read** (new rule, see `AGENTS.md`): read-only scans under
  16 bytes load one 16-byte vector that may extend past the slice inside its
  4 KiB page (`scan::overread_mask`, `scan::page_has_16`). Used by `strlen`,
  `strnlen`, `memchr`, `memrchr`, `strchr`, `strcmp`/`strncmp`, small-set
  `strspn`/`strcspn`. Off under Miri and under the `strict-bounds` feature.
  Tried and dropped for `memcmp` (small fixed sizes got slower).
- **`memcmp`** (`src/raw.rs`): first 16 bytes (then bytes 16..32) are compared
  before the size ladder; equal inputs fall through in every class.
- **`memcpy`/`memmove` 129..1024 bytes**: a write-once 64-byte pipelined loop
  with 16-byte-aligned stores, forwards (`copy_fwd_long`) and backwards
  (`copy_bwd_long`).
- **`memset`**: one class for 16..=64 and one for 4..=15 (clamped overlapping
  stores); `raw::memset` is no longer a jump to a second symbol.
- **`strcpy` family** (`src/str.rs`): 17..=144 bytes is one class per 16 bytes
  with a single combined NUL check and stores at length-derived addresses.
- **`strchr`/`strrchr`** (`src/search.rs`): `strchr` scans the body so a miss
  lands on the last byte; `strrchr` up to 128 bytes does one NUL test then a
  reverse search.
- **Benchmark**: `benches/vs_glibc.rs` gained the size mixes (`-- --small`).
- **Tests**: per-class/per-position tests for `memmove`, `memcmp`, `strlen`,
  `strchr`, `strrchr`, `strcmp`, `strcpy`. A real overlap bug in the first
  backward `memmove` kernel was caught by `tests/glibc_diff.rs` and has a
  dedicated regression test.

## Still behind glibc (aarch64)

- **`strchr` mix (1.12x)** and `strchr/1`, `/8`, `/64`.
- **`memcpy` mix (1.07x)**: generated code matches glibc's shape; cause not
  found. Merging 16..=64 into one class did not help and cost fixed sizes.
- **Fixed tiny sizes** (one cycle behind, 0.9 vs 1.1-1.2 ns): `strlen/0..8`,
  `memchr/1..15`, `strcmp/1,3,7`, `strrchr/1..31`. For `strlen`/`memchr` this
  is the price of the over-read layout (the under-16 path is the taken
  branch); it buys the mid sizes and the mixes.
- **`memcmp`** at 16..48 (1.05-1.25x), 65, 257..512, and `4096 differ@16`.
- **`strcpy`** at 8..65 bytes, about half a cycle each; glibc already does the
  minimum number of stores. `strcpy/32,33` regressed a cycle in the rewrite.
- **`strcat/256 + 256` (about 2x) and `strcat/1024 + 64`, `strlcpy/1024 into
  64`**: not understood. They swing by several ns with buffer addresses;
  suspected store-forwarding stall on the freshly written NUL in
  `find_dest_end`. Not fixed.
- **Known regressions accepted in merges**: `strncmp/1024 equal, n=64`
  2.1 -> 2.6 ns (still 0.76x), `memrchr/8`, `memcmp` with slices of different
  lengths pays one extra taken branch.

## How to work on it

Fast loop (seconds per experiment), in `scripts/devloop/`:

```
scripts/devloop/fsloop.sh up main 4                      # container fs-main, benches on core 4
LABEL=base scripts/devloop/fsloop.sh bench main 7 --wide # medians -> target/devloop/main.base.med
# ...edit...
LABEL=try scripts/devloop/fsloop.sh bench main 7 --wide
scripts/devloop/fsloop.sh cmp target/devloop/main.base.med target/devloop/main.try.med '^strchr'
scripts/devloop/fsloop.sh asm main faststrings::search::strchr 300
scripts/devloop/fsloop.sh test main    # quick correctness
scripts/devloop/fsloop.sh full main    # full aarch64 validation, only before committing
```

- Needs Docker with the `rust:1-trixie` image (glibc 2.41) and the
  `faststrings-cargo-cache` volume. Independent experiments can run in
  parallel in separate git worktrees with their own container name and core.
- Before a commit also run: `cargo test --release --features strict-bounds`,
  clippy (`--all-targets`, `--all-targets --all-features`,
  `--lib --no-default-features`, and `--target x86_64-unknown-linux-gnu`),
  `cargo doc`, and the x86_64 test matrix from `AGENTS.md`.
- x86_64 box used for checks: `ssh wbright@100.103.18.44` (scratch copy at
  `~/.cache/faststrings-claude-check`).

## What was learned (cost model on this core)

- **Fixed-size cases** are perfectly predicted: cost is about 3 cycles plus
  one per *taken* branch plus instructions/8. Not-taken branches are not
  free either (a 12-step ladder cost the fall-through class 0.4 ns).
- **Layout tools**: `arch::out_of_line()` moves a block out of line so the
  other path falls through. LLVM merges identical epilogues behind a jump; an
  `opaque_usize` barrier (or the `unmerged!` macro in `src/str.rs`) keeps
  them apart. LLVM turns selects back into branches when one arm needs a
  load; `arch::pin` (a non-`pure` barrier) keeps the load unconditional.
  Out-of-line slow *functions* force a stack frame on every path; keep slow
  paths as inlined cold blocks.
- **Mixes**: below about 32 bytes the mix gap is mostly the fixed-size gap
  plus a mixing cost (about 0.6-0.7 ns) both libraries pay. An early-exit
  branch must resolve fast: a mispredict costs the latency of its condition.
  Checking the first vector before dispatching on length is the pattern that
  worked.
- **Stores**: short copies and fills cost about one cycle per 16-byte store;
  do not write bytes twice. A store whose *address* depends on loaded data
  stalls later loads of the destination (`strcat` got 1.5-2 ns slower).
- **glibc** (Arm Optimized Routines) starts every routine with an aligned
  16-byte load; that is what the page-safe over-read answers. Its `strcmp`
  is scalar and its loops are not unrolled, which is where the large-size
  wins come from.
- **Noise**: tiny cases flicker by one cycle (0.2 ns) between builds from
  code layout. Buffers that straddle a page cost about 8 ns per unaligned
  load in the Docker VM (both libraries; such rows show both columns at
  8-20 ns — ignore them). A name filter changes the heap layout and with it
  the `strcat`/`strlcpy` numbers; compare full `--wide` runs from one
  session.
- **x86_64, one experiment only**: routing 33..128-byte scans through XMM
  instead of YMM was slower on Zen 3 (wide geomean 0.90 -> 0.94-0.95).

## Suggested next steps

1. x86_64: run the mixes there and apply the same playbook (first-block
   check before the size ladder, one taken branch per class, class merging
   for `memset`). The over-read would need a separate decision for x86_64.
2. aarch64 `strcat`: find out what `find_dest_end` stalls on.
3. aarch64 `strchr` mix and `memcpy` mix.
4. Rework `first_two_inputs` the way `first_one_input` was (every class is
   still behind several taken branches; likely explains `strncmp n=64`).
