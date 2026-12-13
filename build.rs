//! Build script that detects sanitizer builds (`-Zsanitizer=address`, `hwaddress`, `memory`)
//! on stable and nightly toolchains without requiring unstable `#![feature(cfg_sanitize)]`.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo::rustc-check-cfg=cfg(faststrings_sanitizer)");
    println!("cargo::rustc-check-cfg=cfg(faststrings_force_sse2)");

    if let Ok(flags) = std::env::var("CARGO_ENCODED_RUSTFLAGS") {
        let has_mem_sanitizer = flags.split('\x1f').any(|arg| {
            arg.contains("sanitizer=address")
                || arg.contains("sanitizer=hwaddress")
                || arg.contains("sanitizer=memory")
        });
        if has_mem_sanitizer {
            println!("cargo::rustc-cfg=faststrings_sanitizer");
        }
    }
}
