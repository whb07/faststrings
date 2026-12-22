//! Build script that detects sanitizer builds (`-Zsanitizer=address`, `hwaddress`, `memory`,
//! as well as built-in sanitizer targets such as `*-gnuasan` / `*-gnumsan`) on stable and
//! nightly toolchains without requiring unstable `#![feature(cfg_sanitize)]`.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo::rustc-check-cfg=cfg(faststrings_sanitizer)");
    println!("cargo::rustc-check-cfg=cfg(faststrings_force_sse2)");
    println!("cargo::rustc-check-cfg=cfg(faststrings_force_neon)");
    println!("cargo::rustc-check-cfg=cfg(faststrings_force_stubs)");

    let flag_sanitizer = std::env::var("CARGO_ENCODED_RUSTFLAGS").is_ok_and(|flags| {
        flags.split('\x1f').any(|arg| {
            arg.contains("sanitizer=address")
                || arg.contains("sanitizer=hwaddress")
                || arg.contains("sanitizer=memory")
        })
    });
    let target_sanitizer = std::env::var("TARGET").is_ok_and(|target| {
        target.ends_with("gnuasan") || target.ends_with("gnumsan") || target.ends_with("gnuhwasan")
    });
    if flag_sanitizer || target_sanitizer {
        println!("cargo::rustc-cfg=faststrings_sanitizer");
    }
}
