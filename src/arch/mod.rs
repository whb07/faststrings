//! Architecture dispatch.
//!
//! Routes `#[cfg(miri)]` and sanitizer builds (`-Zsanitizer=address`/`hwaddress`/`memory`,
//! detected by `build.rs` as `cfg(faststrings_sanitizer)`) to [`crate::portable`] so Miri
//! and `ASan` work cleanly out of the box on both stable and nightly Rust.
//!
//! "Fleet" percentages and P50/P80/P85/P90 in kernel comments refer to the size distribution of
//! `sample_fleet_size` in `benches/vs_glibc.rs`.

/// Final template piece of every naked kernel: raises the alignment of the kernel's own
/// function section (`.text.<symbol>`) to 64 bytes, so its entry instruction (`endbr64` /
/// `bti c`, always at `+0`) starts a cache line wherever the linker places it.
///
/// rustc emits only `.p2align 2` before a naked function's symbol, so without this the entry
/// alignment follows the largest internal `.p2align` (16 or 32 bytes) and moves between builds,
/// shifting every short-call timing by a cycle or two (glibc pins its string kernels to 64B
/// for the same reason). The padding this emits lies after the final instruction and is never
/// executed; nothing may follow it except operands.
macro_rules! kernel_section_align {
    () => {
        ".p2align 6"
    };
}

macro_rules! arch_backend {
    (
        $( #[cfg($meta:meta)] mod $name:ident; )+
        else => $fallback:path;
    ) => {
        $(
            #[cfg($meta)]
            mod $name;
            #[cfg($meta)]
            use $name as backend;
        )+
        #[cfg(not(any($($meta),+)))]
        use $fallback as backend;
    };
}

arch_backend! {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_pointer_width = "64",
        target_feature = "neon",
        not(miri),
        not(faststrings_sanitizer)
    ))]
    mod aarch64;

    #[cfg(all(
        target_arch = "x86_64",
        target_endian = "little",
        target_pointer_width = "64",
        target_feature = "sse2",
        not(any(
            windows,
            target_os = "cygwin",
            target_os = "uefi",
            target_env = "sgx"
        )),
        not(miri),
        not(faststrings_sanitizer)
    ))]
    mod x86_64;

    else => crate::portable;
}

pub use backend::{
    memccpy, memchr, memcmp, memcpy, memmem, memmove, memrchr, memset, stpcpy, stpncpy, strchr,
    strchrnul, strcmp, strcpy, strcspn, strlen, strncmp, strncpy, strnlen, strpbrk, strrchr,
    strspn, strstr,
};
