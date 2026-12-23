//! The Win64 routines for CPUs with AVX-512: native kernels, and bridges to the System V kernels in
//! [`super::super::avx512`]. See the [module above](super) for the rules both follow.
//!
//! None needs a preserved register, so none saves anything. Their rare cases, mostly a window that
//! would cross a page, tail-jump to the bridge.

/// Copies `r8` bytes (`1..=32`) from `rdx` to `rcx`, all loads before the first store, and returns
/// with `rax` untouched. `empty` runs for `r8 < 4` and may jump out when `r8` is 0.
///
/// The `avx512::memcpy` lanes, stored tail-first / head-last like there. Two of them go through vector
/// registers because Win64 leaves no fourth scratch GPR.
macro_rules! copy_1_to_32 {
    (empty = $empty:literal) => {
        concat!(
            "cmp r8d, 8\n",
            "jb 5f\n",
            "lea r9d, [r8 - 1]\n",
            "shr r9d, 1\n",
            "and r9d, 8\n",
            "lea r10, [r8 - 8]\n",
            "sub r10, r9\n",
            "mov r11, qword ptr [rdx]\n",
            "vmovq xmm16, qword ptr [rdx + r9]\n",
            "vmovq xmm17, qword ptr [rdx + r10]\n",
            "mov rdx, qword ptr [rdx + r8 - 8]\n",
            "mov qword ptr [rcx + r8 - 8], rdx\n",
            "vmovq qword ptr [rcx + r10], xmm17\n",
            "vmovq qword ptr [rcx + r9], xmm16\n",
            "mov qword ptr [rcx], r11\n",
            "ret\n",
            ".p2align 4\n",
            "5:\n",
            "cmp r8d, 4\n",
            "jb 6f\n",
            "mov r9d, dword ptr [rdx]\n",
            "mov r10d, dword ptr [rdx + r8 - 4]\n",
            "mov dword ptr [rcx + r8 - 4], r10d\n",
            "mov dword ptr [rcx], r9d\n",
            "ret\n",
            "6:\n",
            $empty,
            "mov r9d, r8d\n",
            "shr r9d, 1\n",
            "movzx r10d, byte ptr [rdx]\n",
            "movzx r11d, byte ptr [rdx + r9]\n",
            "movzx edx, byte ptr [rdx + r8 - 1]\n",
            "mov byte ptr [rcx + r8 - 1], dl\n",
            "mov byte ptr [rcx + r9], r11b\n",
            "mov byte ptr [rcx], r10b\n",
            "ret\n",
        )
    };
}

/// `eax` = position of the first match in 256 bytes, whose matches per 64B are in `$k0..$k3`; 256 if there
/// is none. Without branches, because the position is random.
macro_rules! first_of_256 {
    ($k0:literal, $k1:literal, $k2:literal, $k3:literal, tmp = $tmp:literal) => {
        concat!(
            "kmovq rax, ", $k3, "\n",
            "tzcnt ", $tmp, ", rax\n",
            "add ", $tmp, "d", ", 192\n",
            "kmovq rax, ", $k2, "\n",
            "tzcnt rax, rax\n",
            "lea eax, [rax + 128]\n",
            "cmovc eax, ", $tmp, "d", "\n",
            "kmovq ", $tmp, ", ", $k1, "\n",
            "tzcnt ", $tmp, ", ", $tmp, "\n",
            "lea ", $tmp, "d", ", [", $tmp, " + 64]\n",
            "cmovc ", $tmp, "d", ", eax\n",
            "kmovq rax, ", $k0, "\n",
            "tzcnt rax, rax\n",
            "cmovc eax, ", $tmp, "d", "\n",
        )
    };
}

/// Compares `$width` bytes at `rcx + $at` and `rdx + $at`. Clears ZF if any differ or are NUL; the trailing
/// zeros of `$eq` then count the bytes before the first of those. Clobbers `zmm16`, `k1` and `k2`.
macro_rules! cmp_vec {
    (32, $at:literal, $eq:literal) => { cmp_vec!(@ "ymm", "kmovd ", $at, $eq) };
    (64, $at:literal, $eq:literal) => { cmp_vec!(@ "zmm", "kmovq ", $at, $eq) };
    (@ $v:literal, $kmov:literal, $at:literal, $eq:literal) => {
        concat!(
            "vmovdqu64 ", $v, "16, ", $v, "word ptr [rcx + ", $at, "]\n",
            "vptestmb k2, ", $v, "16, ", $v, "16\n",
            "vpcmpeqb k1{{k2}}, ", $v, "16, ", $v, "word ptr [rdx + ", $at, "]\n",
            $kmov, $eq, ", k1\n",
            "inc ", $eq, "\n",
        )
    };
}

/// Jumps to the bridge if `rcx` or `rdx` plus `$last`, the last byte of a window, is on another page.
/// Clobbers `eax` and `$tmp`.
macro_rules! bridge_if_crossing {
    (last = $last:literal, tmp = $tmp:literal) => {
        concat!(
            "lea eax, [rcx + ", $last, "]\n",
            "xor eax, ecx\n",
            "lea ", $tmp, ", [rdx + ", $last, "]\n",
            "xor ", $tmp, ", edx\n",
            "or eax, ", $tmp, "\n",
            "test eax, 0x1000\n",
            "jne {bridge}\n",
        )
    };
}

/// Prefetches the four cache lines at `$at`.
macro_rules! prefetch_256 {
    ($op:literal, $at:literal) => {
        concat!(
            $op, " byte ptr [", $at, "]\n",
            $op, " byte ptr [", $at, " + 64]\n",
            $op, " byte ptr [", $at, " + 128]\n",
            $op, " byte ptr [", $at, " + 192]\n",
        )
    };
}

// `BULK_LENS` in the unit tests is built around these.
#[cfg(test)]
const _: () = assert!(memmove::BULK == 24 << 10 && memset::BULK == 48 << 10);

mod memccpy;
mod memchr;
mod memcmp;
mod memmove;
mod memrchr;
mod memset;
mod strchr;
mod strcmp;
mod strcpy;
mod strlen;
mod strncmp;
mod strncpy;
mod strnlen;
mod strrchr;
mod strstr;

pub use memccpy::memccpy;
pub use memchr::memchr;
pub use memcmp::memcmp;
pub use memmove::{memcpy, memmove};
pub use memrchr::memrchr;
pub use memset::memset;
pub use strchr::{strchr, strchrnul};
pub use strcmp::strcmp;
pub use strcpy::{stpcpy, strcpy};
pub use strlen::strlen;
pub use strncmp::strncmp;
pub use strncpy::{stpncpy, strncpy};
pub use strnlen::strnlen;
pub use strrchr::strrchr;
pub use strstr::strstr;

/// Bridges to the System V kernels, which use no callee-saved vector register. (Near the end of a page
/// `memset` and `memcmp` continue in the AVX2 kernels, but only up to 128 bytes, where those use none
/// either.)
#[allow(dead_code)] // Those of `bridged_routines!` are part of the entry.
mod bridge {
    macro_rules! define {
        ($(#[$meta:meta])* $name:ident $($sig:tt)+) => {
            bridge! {
                plain_asm, super::super::super::avx512::$name, xmm = 0,
                $(#[$meta])* $name $($sig)+
            }
        };
    }
    routines!(define);
}

// Routines without a native kernel: the bridge itself is the entry.
macro_rules! define {
    ($(#[$meta:meta])* $name:ident $($sig:tt)+) => {
        bridge! {
            entry_asm_avx512, super::super::avx512::$name, xmm = 0,
            $(#[$meta])* $name $($sig)+
        }
    };
}
bridged_routines!(define);
