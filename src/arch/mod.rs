//! Architecture dispatch.
//!
//! Routes `#[cfg(miri)]` and sanitizer builds (`-Zsanitizer=address`/`hwaddress`/`memory`,
//! detected by `build.rs` as `cfg(faststrings_sanitizer)`) to [`crate::portable`] so Miri
//! and `ASan` work cleanly out of the box on both stable and nightly Rust.

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    not(miri),
    not(faststrings_sanitizer)
))]
mod aarch64;

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_pointer_width = "64",
    not(miri),
    not(faststrings_sanitizer)
))]
pub use aarch64::{
    memchr, memcmp, memcpy, memmove, memrchr, memset, strchr, strchrnul, strcmp, strcpy, strlen,
    strncmp, strnlen, strrchr,
};

#[cfg(all(
    target_arch = "x86_64",
    target_endian = "little",
    target_pointer_width = "64",
    not(windows),
    not(miri),
    not(faststrings_sanitizer)
))]
mod x86_64;

#[cfg(all(
    target_arch = "x86_64",
    target_endian = "little",
    target_pointer_width = "64",
    not(windows),
    not(miri),
    not(faststrings_sanitizer)
))]
pub use x86_64::{
    memchr, memcmp, memcpy, memmove, memrchr, memset, strchr, strchrnul, strcmp, strcpy, strlen,
    strncmp, strnlen, strrchr,
};

#[cfg(any(
    not(all(
        target_endian = "little",
        target_pointer_width = "64",
        any(target_arch = "aarch64", all(target_arch = "x86_64", not(windows)))
    )),
    miri,
    faststrings_sanitizer
))]
pub use crate::portable::{
    memchr, memcmp, memcpy, memmove, memrchr, memset, strchr, strchrnul, strcmp, strcpy, strlen,
    strncmp, strnlen, strrchr,
};
