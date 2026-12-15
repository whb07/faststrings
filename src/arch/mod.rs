//! Architecture dispatch.
//!
//! Routes `#[cfg(miri)]` and sanitizer builds (`-Zsanitizer=address`/`hwaddress`/`memory`,
//! detected by `build.rs` as `cfg(faststrings_sanitizer)`) to [`crate::portable`] so Miri
//! and `ASan` work cleanly out of the box on both stable and nightly Rust.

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
