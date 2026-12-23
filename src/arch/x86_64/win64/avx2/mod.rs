//! The exported Win64 routines for CPUs with AVX2: native kernels, and bridges to the System V kernels
//! in [`super::super::avx2`]. See the [module above](super) for the rules both follow.

/// Copies `r8` bytes (`1..=32`) from `rdx` to `rcx`, all loads before the first store, and returns
/// with `rax` untouched. `empty` runs for `r8 < 4` and may jump out when `r8` is 0.
///
/// `8..=32` is one path: 8-byte lanes at `0`, `r9`, `r8 - 8 - r9` and `r8 - 8`, with `r9` = 0
/// (`<= 16B`) or 8. Two lanes go through vector registers because Win64 leaves no fourth scratch GPR.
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
            "vmovq xmm0, qword ptr [rdx]\n",
            "mov r11, qword ptr [rdx + r9]\n",
            "vmovq xmm1, qword ptr [rdx + r10]\n",
            "mov rdx, qword ptr [rdx + r8 - 8]\n",
            "vmovq qword ptr [rcx], xmm0\n",
            "mov qword ptr [rcx + r9], r11\n",
            "vmovq qword ptr [rcx + r10], xmm1\n",
            "mov qword ptr [rcx + r8 - 8], rdx\n",
            "ret\n",
            ".p2align 4\n",
            "5:\n",
            "cmp r8d, 4\n",
            "jb 6f\n",
            "mov r9d, dword ptr [rdx]\n",
            "mov r10d, dword ptr [rdx + r8 - 4]\n",
            "mov dword ptr [rcx], r9d\n",
            "mov dword ptr [rcx + r8 - 4], r10d\n",
            "ret\n",
            "6:\n",
            $empty,
            "mov r9d, r8d\n",
            "shr r9d, 1\n",
            "movzx r10d, byte ptr [rdx]\n",
            "movzx r11d, byte ptr [rdx + r9]\n",
            "movzx edx, byte ptr [rdx + r8 - 1]\n",
            "mov byte ptr [rcx], r10b\n",
            "mov byte ptr [rcx + r9], r11b\n",
            "mov byte ptr [rcx + r8 - 1], dl\n",
            "ret\n",
        )
    };
}

/// Compares 32 bytes at `rcx + $at` and `rdx + $at` for `strcmp` and `strncmp`. `eax` is 0 iff the
/// strings are equal and do not end there, else its lowest set bit is the first byte where they differ
/// or end. Sets ZF for `eax`. Needs `ymm0` = 0 and leaves nothing else of use.
macro_rules! cmp_32 {
    ($at:literal) => {
        concat!(
            "vmovdqu ymm1, ymmword ptr [rcx + ", $at, "]\n",
            "vpcmpeqb ymm2, ymm1, ymmword ptr [rdx + ", $at, "]\n",
            "vpcmpeqb ymm3, ymm1, ymm0\n",
            "vpandn ymm2, ymm3, ymm2\n",
            "vpmovmskb eax, ymm2\n",
            "inc eax\n",
        )
    };
}

/// Compares 128 bytes at `rcx` and `rdx` for `strcmp` and `strncmp`: afterwards a byte of `ymm1`,
/// `ymm2` (also covers `ymm1`), `ymm3` is 0 iff the strings differ or end there. `ymm4` has 0xff in
/// each byte where any of the four vectors did. Needs `ymm0` = 0 and clobbers `ymm5`.
macro_rules! cmp_block_128 {
    () => {
        concat!(
            "vmovdqu ymm5, ymmword ptr [rcx]\n",
            "vpcmpeqb ymm1, ymm5, ymmword ptr [rdx]\n",
            "vpand ymm1, ymm1, ymm5\n",
            "vmovdqu ymm5, ymmword ptr [rcx + 32]\n",
            "vpcmpeqb ymm2, ymm5, ymmword ptr [rdx + 32]\n",
            "vpand ymm2, ymm2, ymm5\n",
            "vmovdqu ymm5, ymmword ptr [rcx + 64]\n",
            "vpcmpeqb ymm3, ymm5, ymmword ptr [rdx + 64]\n",
            "vpand ymm3, ymm3, ymm5\n",
            "vmovdqu ymm5, ymmword ptr [rcx + 96]\n",
            "vpcmpeqb ymm4, ymm5, ymmword ptr [rdx + 96]\n",
            "vpand ymm4, ymm4, ymm5\n",
            "vpminub ymm2, ymm2, ymm1\n",
            "vpminub ymm4, ymm4, ymm3\n",
            "vpminub ymm4, ymm4, ymm2\n",
            "vpcmpeqb ymm4, ymm4, ymm0\n",
        )
    };
}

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
pub use strcpy::{strcpy, stpcpy};
pub use strlen::strlen;
pub use strncmp::strncmp;
pub use strncpy::{stpncpy, strncpy};
pub use strnlen::strnlen;
pub use strrchr::strrchr;
pub use strstr::strstr;

/// Bridges to the System V kernels.
mod bridge {
    /// How many callee-saved vector registers each kernel uses; see `bridge!`.
    const fn saved_xmm(name: &str) -> usize {
        match name.as_bytes() {
            b"memset" | b"strlen" | b"strnlen" => 0,
            b"memchr" | b"memrchr" | b"memmem" | b"strcpy" | b"stpcpy" | b"strncpy"
            | b"stpncpy" => 1,
            b"strcmp" | b"strncmp" => 3,
            b"strchr" | b"strchrnul" => 4,
            b"memccpy" => 5,
            b"strstr" => 6,
            b"strspn" | b"strcspn" | b"strpbrk" => 9,
            // `memcpy` and `memmove` use 2 and 3, but only on the first large call and for huge
            // overlapping moves, which no test can check. Save all of them.
            _ => 10,
        }
    }

    macro_rules! define {
        // The native kernel handles every case itself.
        ($(#[$meta:meta])* memcmp $($sig:tt)+) => {};
        ($(#[$meta:meta])* $name:ident $($sig:tt)+) => {
            bridge! {
                super::super::super::avx2::$name, xmm = saved_xmm(stringify!($name)),
                $(#[$meta])* $name $($sig)+
            }
        };
    }
    routines!(define);
}

/// Exported routines without a native kernel: the CPU check, then the bridge.
///
/// For sets of up to 2 bytes the span functions need far fewer registers saved than for long ones. A
/// second bridge for those was measured: 3.67 -> 3.21 ns for `strcspn` 2B hits, no change for longer
/// sets. Not worth another set of bridges.
macro_rules! bridged {
    ($($(#[$meta:meta])* $name:ident($($arg:ident: $ty:ty),+) -> $ret:ty;)*) => {$(
        $(#[$meta])*
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name($($arg: $ty),+) -> $ret {
            entry_asm!($name; "jmp {bridge}", kernel_section_align!(), bridge = sym bridge::$name,)
        }
    )*};
}
bridged! {
    #[must_use] memmem(_haystack: *const u8, _hlen: usize, _needle: *const u8, _nlen: usize) -> *const u8;
    #[must_use] strspn(_s: *const u8, _accept: *const u8) -> usize;
    #[must_use] strcspn(_s: *const u8, _reject: *const u8) -> usize;
    #[must_use] strpbrk(_s: *const u8, _accept: *const u8) -> *const u8;
}
