#!/usr/bin/env bash
# Fails if the faststrings library references any C library symbol.
# Checks generic + tuned CPU builds for the host architecture (or FASTSTRINGS_TARGET).
set -euo pipefail
cd "$(dirname "$0")/.."

target="${FASTSTRINGS_TARGET:-}"
if [ -n "$target" ]; then
    arch="${target%%-*}"
    target_args=(--target "$target")
    release_sub="$target/release"
else
    arch="$(uname -m)"
    target_args=()
    release_sub="release"
fi

is_apple=0
case "${target:-$(uname -s)}" in
    *-apple-*|Darwin) is_apple=1 ;;
esac

case "$arch" in
    x86_64|amd64)
        modes=(generic x86-64-v3 x86-64-v4)
        ;;
    aarch64|arm64)
        if [ -z "$target" ]; then
            modes=(generic native)
        else
            modes=(generic)
        fi
        ;;
    *)
        modes=(generic)
        ;;
esac

tmp=""
cleanup() {
    if [ -n "$tmp" ]; then
        rm -rf "$tmp"
    fi
}
trap cleanup EXIT

status=0
for mode in "${modes[@]}"; do
    flags=""
    [ "$mode" != generic ] && flags="-C target-cpu=$mode"
    for variant in default c-abi; do
        feat_args=()
        [ "$variant" = c-abi ] && feat_args=(--features c-abi)
        dir="target/no-libc-${arch}-${mode}-${variant}"
        RUSTFLAGS="$flags" CARGO_TARGET_DIR="$dir" cargo build --release --lib --quiet ${feat_args[@]+"${feat_args[@]}"} ${target_args[@]+"${target_args[@]}"}
        tmp=$(mktemp -d)
        (cd "$tmp" && ar x "$OLDPWD/$dir/$release_sub/libfaststrings.rlib")
        # Capture undefined symbols first so `nm` errors fail the script under `set -e`.
        syms=$(nm -u "$tmp"/*.o)
        rm -rf "$tmp"
        tmp=""
        # Extract symbol names across GNU nm (`U sym`) and BSD/macOS nm (`_sym`),
        # stripping one Mach-O leading `_` on Apple targets, then ignore Rust-mangled
        # (`_R`), LLVM internal (`anon.`), and Rust runtime/allocator (`__rust_`/`rust_`) symbols.
        parsed=$(printf '%s\n' "$syms" | awk 'NF==2{print $2} NF==1 && $1 !~ /:$/{print $1}')
        if [ "$is_apple" -eq 1 ]; then
            parsed=$(printf '%s\n' "$parsed" | sed 's/^_//')
        fi
        foreign=$(printf '%s\n' "$parsed" \
            | grep -vE '^($|_?R|anon\.|__rust_|rust_)' \
            | sort -u || true)
        if [ -n "$foreign" ]; then
            echo "[$arch/$mode/$variant] references foreign symbols:"; echo "$foreign"; status=1
        else
            echo "[$arch/$mode/$variant] no C library symbols referenced"
        fi
    done
done
exit $status
