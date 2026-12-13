#!/usr/bin/env bash
# Fails if the faststrings library references any C library symbol.
# Checks the generic build and an AVX2 (x86-64-v3) build.
set -euo pipefail
cd "$(dirname "$0")/.."
status=0
for mode in generic x86-64-v3; do
    flags=""
    [ "$mode" != generic ] && flags="-C target-cpu=$mode"
    dir="target/no-libc-$mode"
    RUSTFLAGS="$flags" CARGO_TARGET_DIR="$dir" cargo build --release --lib --quiet
    tmp=$(mktemp -d)
    (cd "$tmp" && ar x "$OLDPWD/$dir/release/libfaststrings.rlib")
    # Anything undefined that is not Rust-mangled (_R...) or an LLVM-internal
    # constant is a foreign (libc) symbol.
    foreign=$(nm -u "$tmp"/*.o | awk 'NF==2{print $2}' | grep -vE '^(_R|anon\.)' | sort -u || true)
    rm -rf "$tmp"
    if [ -n "$foreign" ]; then
        echo "[$mode] references foreign symbols:"; echo "$foreign"; status=1
    else
        echo "[$mode] no C library symbols referenced"
    fi
done
exit $status
