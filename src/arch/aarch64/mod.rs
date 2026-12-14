//! `AArch64` (NEON) straight-assembly implementations tuned for small/medium fleet distributions.

mod memchr;
mod memcmp;
mod memcpy;
mod memmove;
mod memrchr;
mod memset;
mod strchr;
mod strchrnul;
mod strcmp;
mod strcpy;
mod strlen;
mod strncmp;
mod strnlen;
mod strrchr;

pub use crate::portable::{
    memccpy, memmem, stpcpy, stpncpy, strcspn, strncpy, strpbrk, strspn, strstr,
};
pub use memchr::memchr;
pub use memcmp::memcmp;
pub use memcpy::memcpy;
pub use memmove::memmove;
pub use memrchr::memrchr;
pub use memset::memset;
pub use strchr::strchr;
pub use strchrnul::strchrnul;
pub use strcmp::strcmp;
pub use strcpy::strcpy;
pub use strlen::strlen;
pub use strncmp::strncmp;
pub use strnlen::strnlen;
pub use strrchr::strrchr;
