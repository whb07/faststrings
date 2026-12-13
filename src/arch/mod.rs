//! Architecture dispatch.
//!
//! Routes `#[cfg(miri)]` and sanitizer builds (`-Zsanitizer=address`/`hwaddress`/`memory`,
//! detected by `build.rs` as `cfg(faststrings_sanitizer)`) to [`crate::portable`] so Miri
//! and `ASan` work cleanly out of the box on both stable and nightly Rust.

#[cfg(all(target_arch = "aarch64", not(miri), not(faststrings_sanitizer)))]
mod aarch64;

#[cfg(all(target_arch = "aarch64", not(miri), not(faststrings_sanitizer)))]
pub use aarch64::{memcmp, memcpy, memset, strchr, strcpy, strlen, strrchr};

#[cfg(all(
    target_arch = "x86_64",
    not(windows),
    not(miri),
    not(faststrings_sanitizer)
))]
mod x86_64;

#[cfg(all(
    target_arch = "x86_64",
    not(windows),
    not(miri),
    not(faststrings_sanitizer)
))]
pub use x86_64::{memcmp, memcpy, memset, strchr, strcpy, strlen, strrchr};

#[cfg(any(
    not(any(target_arch = "aarch64", all(target_arch = "x86_64", not(windows)))),
    miri,
    faststrings_sanitizer
))]
pub use crate::portable::{memcmp, memcpy, memset, strchr, strcpy, strlen, strrchr};
