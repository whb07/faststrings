#!/bin/bash
# Fast aarch64-Linux dev loop for faststrings: Docker container with glibc, run from the checkout (or worktree) root.
#
#   fsloop.sh up    <name> <core>          start container fs-<name> for $PWD (own target dir), pin benches to <core>
#   fsloop.sh bench <name> <runs> [args]   rebuild bench, run it <runs> times, print per-case medians
#                                          args go to the bench: e.g. --small | --wide | --small strchr | --wide memcmp
#                                          medians are also saved to target/devloop/<name>.<label>.med (label = $LABEL or "last"); FS_FEATURES="--features x" adds cargo flags
#   fsloop.sh cmp   <a.med> <b.med> [re]   compare two saved median files
#   fsloop.sh test  <name>                 quick correctness: lib tests + glibc differential fuzzer + guard pages
#   fsloop.sh full  <name>                 full aarch64 validation (only before committing)
#   fsloop.sh asm   <name> <symbol> [n]    disassemble a function of the last bench build (e.g. faststrings::search::strchr)
#   fsloop.sh down  <name>                 remove the container
set -e
S="$(cd "$(dirname "$0")" && pwd)"
OUT="${FSLOOP_OUT:-$PWD/target/devloop}"; mkdir -p "$OUT"
cmd=$1; name=$2; c=fs-$name
bin='$(ls -t /target/release/build/faststrings/*/out/vs_glibc-* | grep -v "\.d$" | head -1)'
case $cmd in
up)
  docker rm -f $c >/dev/null 2>&1 || true
  docker run -d --name $c -e FS_CORE=$3 -v "$PWD":/work -w /work \
    -v faststrings-cargo-cache:/usr/local/cargo/registry -v fs-target-$name:/target \
    -e CARGO_TARGET_DIR=/target rust:1-trixie sleep infinity >/dev/null
  echo "container $c up, core $3";;
bench)
  runs=$3; shift 3
  docker exec $c bash -c "cd /work && touch src/lib.rs benches/vs_glibc.rs && cargo bench --bench vs_glibc --no-run $FS_FEATURES >/tmp/build.log 2>&1 || { grep -E '^(warning|error)' -A12 /tmp/build.log | head -60; exit 1; }
    BIN=$bin; rm -f /tmp/r.*.txt; for i in \$(seq $runs); do taskset -c \$FS_CORE \$BIN --bench $* > /tmp/r.\$i.txt; done; cat /tmp/r.*.txt" > $OUT/$name.raw
  python3 $S/agg.py $OUT/$name.raw
  cp $OUT/$name.raw.med $OUT/$name.${LABEL:-last}.med
  awk '{r=$(NF-1); f=(r+0>1.05)?"LOSS":((r+0<0.95)?"win":""); printf "%-56s glibc %8s fast %8s %7s %s\n", substr($0,1,52), $(NF-3), $(NF-2), r, f}' $OUT/$name.raw.med;;
cmp) python3 $S/cmp.py "$2" "$3" ${4:+"$4"} | cut -c1-116;;
test)
  docker exec $c bash -c 'cd /work && touch src/lib.rs && cargo test --release --lib --test glibc_diff --test guard_pages 2>&1 | grep -E "^(warning|error)|test result|FAILED|panicked|e\.g\." -A6 | head -40';;
full)
  docker exec $c bash -c 'cd /work && touch src/lib.rs && FASTSTRINGS_FUZZ_ITERS=30000 cargo test --release 2>&1 | grep -E "^(warning|error)|test result|FAILED|panicked|e\.g\." -A6; cargo test 2>&1 | grep -E "^(warning|error)|test result|FAILED|panicked"; cargo test --release --lib --no-default-features 2>&1 | grep -E "test result|FAILED"; scripts/check_no_libc.sh 2>&1 | tail -2';;
asm)
  docker exec $c bash -c "objdump -d --no-show-raw-insn -C $bin" > $OUT/$name.asm
  $S/fn.sh $OUT/$name.asm "$3" "${4:-200}" | cut -f2-;;
down) docker rm -f $c >/dev/null && echo removed;;
*) sed -n 2,14p "$0";;
esac
