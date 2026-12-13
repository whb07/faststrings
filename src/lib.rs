//! `no_std`, SIMD-accelerated implementations of the ISO C and POSIX string
//! and memory routines (`<string.h>`, `<strings.h>`, `<wchar.h>`).
//!
//! The code never calls the system C library: every routine, including the
//! copies inside `strcpy` or `strdup`, runs this crate's own kernels.
//!
//! # Strings are slices
//!
//! The safe API takes slices instead of raw pointers. A C string is the
//! bytes of the slice up to its first NUL, or the whole slice when it has
//! none, so a missing terminator can never cause an out-of-bounds read.
//! Functions that write (`strcpy`, `strcat`, ...) never write past the end of
//! the destination slice; where C would overflow, they truncate.
//! [`raw`] exposes the length-bounded memory kernels on raw pointers.
//!
//! # CPU features
//!
//! - **x86-64**: Builds with AVX2 enabled at compile time
//!   (`-C target-cpu=x86-64-v3` or `native`) call the AVX2 kernels directly so
//!   they inline. Generic x86-64 builds detect AVX2 once at run time; see
//!   [`has_avx2`].
//! - **AArch64**: NEON (AdvSIMD) is part of the AArch64 baseline, so all NEON
//!   kernels are called directly and inlined with no runtime dispatch.
//!
//! # Features
//!
//! - `alloc` (default): `strdup`, `strndup` and `wcsdup`, which return owned
//!   buffers.

#![no_std]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(test)]
extern crate std;

mod arch;
mod find;
mod memcpy;
mod memmove;
mod memset;
mod scan;
mod vector;

pub mod bcopy;
pub mod ffs;
pub mod mem;
pub mod raw;
pub mod search;
pub mod stpncpy;
pub mod str;
#[cfg(feature = "alloc")]
pub mod strdup;
pub mod strerror;
pub mod strerror_r;
#[cfg(feature = "alloc")]
pub mod strndup;
pub mod strtok;
pub mod strtok_r;
pub mod strxfrm;
pub mod token;
pub mod types;
#[cfg(feature = "alloc")]
pub mod wcsdup;
pub mod wcstok;
pub mod wcsxfrm;
pub mod wide;
pub mod wmem;

pub use arch::has_avx2;
