//! `AArch64` (NEON) straight-assembly implementations tuned for small/medium fleet distributions.

mod memcmp;
mod memcpy;
mod memset;
mod strchr;
mod strcpy;
mod strlen;
mod strrchr;

pub use memcmp::memcmp;
pub use memcpy::memcpy;
pub use memset::memset;
pub use strchr::strchr;
pub use strcpy::strcpy;
pub use strlen::strlen;
pub use strrchr::strrchr;

// Temporarily routed to portable fallbacks until dedicated AArch64 NEON kernels land.
pub use crate::portable::{memchr, memmove, memrchr, strchrnul, strcmp, strncmp, strnlen};
