//! POSIX (XSI) `strerror_r`.

use crate::strerror::lookup_error_message;

/// POSIX `EINVAL`.
pub const EINVAL: i32 = 22;
/// POSIX `ERANGE`.
pub const ERANGE: i32 = 34;

/// POSIX `strerror_r`: writes the NUL-terminated message for `errnum` into
/// `buf` (glibc's text, including `"Unknown error N"` for unknown values).
///
/// Returns `0` on success, `EINVAL` for an unknown `errnum` (the message is
/// still written, possibly truncated), or `ERANGE` when `buf` is too small for
/// a known message (truncated but NUL-terminated when `buf` is not empty).
pub fn strerror_r(errnum: i32, buf: &mut [u8]) -> i32 {
    let mut scratch = [0u8; 32];
    let (msg, status) = match lookup_error_message(errnum) {
        Some(msg) => (msg, 0),
        None => (unknown_message(errnum, &mut scratch), EINVAL),
    };
    // `msg` is always NUL-terminated with no interior NULs.
    let len = msg.len() - 1;
    if let Some(cap) = buf.len().checked_sub(1) {
        let k = crate::mem::memcpy(buf, &msg[..len.min(cap)]);
        buf[k] = 0;
    }
    // As in glibc, an unknown `errnum` reports EINVAL even when truncated.
    if status != 0 || len < buf.len() {
        status
    } else {
        ERANGE
    }
}

/// Formats `"Unknown error N\0"` into `out`.
fn unknown_message(errnum: i32, out: &mut [u8; 32]) -> &[u8] {
    const PREFIX: &[u8] = b"Unknown error ";
    crate::mem::memcpy(&mut out[..], PREFIX);
    let mut digits = [0u8; 11];
    let mut v = errnum.unsigned_abs();
    let mut k = digits.len();
    loop {
        k -= 1;
        digits[k] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let mut n = PREFIX.len();
    if errnum < 0 {
        out[n] = b'-';
        n += 1;
    }
    let d = &digits[k..];
    crate::mem::memcpy(&mut out[n..], d);
    n += d.len();
    out[n] = 0;
    &out[..=n]
}

#[cfg(test)]
mod tests {
    use super::{EINVAL, ERANGE, strerror_r};

    #[test]
    fn known_unknown_and_truncation() {
        let mut buf = [0u8; 64];
        assert_eq!(strerror_r(22, &mut buf), 0);
        assert_eq!(&buf[..17], b"Invalid argument\0");
        assert_eq!(strerror_r(99_999, &mut buf), EINVAL);
        assert_eq!(&buf[..20], b"Unknown error 99999\0");
        assert_eq!(strerror_r(-7, &mut buf), EINVAL);
        assert_eq!(&buf[..17], b"Unknown error -7\0");
        assert_eq!(strerror_r(i32::MIN, &mut buf), EINVAL);
        assert_eq!(&buf[..26], b"Unknown error -2147483648\0");
        let mut small = [0xAAu8; 8];
        assert_eq!(strerror_r(2, &mut small), ERANGE);
        assert_eq!(&small, b"No such\0");
        assert_eq!(strerror_r(2, &mut []), ERANGE);
    }
}
