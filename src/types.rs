//! C-compatible type aliases used by this crate.

#![allow(non_camel_case_types)]

/// C `wchar_t` equivalent.
///
/// Windows uses 16-bit UTF-16 code units, AAPCS64 Unix targets (Linux,
/// Android, FreeBSD) use unsigned 32-bit `u32`, and other Unix targets
/// (x86-64 Unix, Apple, OpenBSD, NetBSD) use signed 32-bit `i32`.
#[cfg(target_os = "windows")]
pub type wchar_t = u16;

/// C `wchar_t` equivalent on AAPCS64 targets with unsigned `wchar_t` (Linux,
/// Android, FreeBSD).
#[cfg(all(
    not(target_os = "windows"),
    target_arch = "aarch64",
    not(target_vendor = "apple"),
    not(target_os = "openbsd"),
    not(target_os = "netbsd")
))]
pub type wchar_t = u32;

/// C `wchar_t` equivalent on x86-64 Unix, Apple, OpenBSD, and NetBSD targets
/// (signed 32-bit).
#[cfg(all(
    not(target_os = "windows"),
    not(all(
        target_arch = "aarch64",
        not(target_vendor = "apple"),
        not(target_os = "openbsd"),
        not(target_os = "netbsd")
    ))
))]
pub type wchar_t = i32;
