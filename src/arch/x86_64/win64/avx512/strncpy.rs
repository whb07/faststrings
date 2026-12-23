//! Win64 AVX-512 `strncpy` and `stpncpy` for `n <= 64`: that tier of `avx512::strncpy` in the registers
//! Win64 lets a callee clobber. Larger `n`, and strings that start within 64 bytes of the end of a page,
//! take the System V kernel through the bridge.

/// Loads the last `$width` of the `r8` bytes to store and stores them, then stores the first `$width`.
/// The tail is re-read from `src` with the NUL padding applied by the mask `r9` (keep up to the NUL).
macro_rules! store_ends {
    ($width:literal, $reg:literal, $ptr:literal, $store:literal) => {
        concat!(
            "lea r10, [r8 - ", $width, "]\n",
            "shrx r11, r9, r10\n",
            "kmovq k2, r11\n",
            "vmovdqu8 ", $reg, "17{{k2}}{{z}}, ", $ptr, " ptr [rdx + r10]\n",
            $store, " ptr [rcx + r10], ", $reg, "17\n",
            $store, " ptr [rcx], ", $reg, "16\n",
            "ret\n",
        )
    };
}

/// `$entry`, `$empty` and `$small` set the return value `rax`: `strncpy` returns `dst` and needs only the
/// first, `stpncpy` the address of the first NUL it wrote or of the end. `$small` gets the NULs of the
/// first 64 bytes in `r9`.
macro_rules! impl_strncpy {
    ($name:ident, entry = $entry:literal, empty = $empty:literal, small = $small:literal) => {
        #[unsafe(naked)]
        pub unsafe extern "C" fn $name(_dst: *mut u8, _src: *const u8, _n: usize) -> *mut u8 {
            entry_asm_avx512!(
                $name;
                $entry,
                // `n - 1 > 63` (unsigned) sends both `n > 64` and `n == 0` away with one branch.
                "lea r9, [r8 - 1]",
                "cmp r9, 63",
                "ja 20f",
                "mov r9d, edx",
                "and r9d, 0xfff",
                "cmp r9d, 0xfc0",
                "ja {bridge}",
                // `zmm16` = the first 64 bytes, zeroed from the NUL on.
                "vmovdqu64 zmm16, zmmword ptr [rdx]",
                "vptestnmb k0, zmm16, zmm16",
                "kmovq r9, k0",
                $small,
                "blsmsk r9, r9",
                "kmovq k1, r9",
                "vmovdqu8 zmm16{{k1}}{{z}}, zmm16",
                "cmp r8d, 32",
                "ja 32f",
                "cmp r8d, 16",
                "jae 16f",
                "cmp r8d, 8",
                "jae 8f",
                "cmp r8d, 4",
                "jae 4f",
                // 1..=3 bytes: those at `n - 1`, `n / 2` and 0.
                "vmovd r9d, xmm16",
                "lea r10d, [r8 * 8 - 8]",
                "shrx r10d, r9d, r10d",
                "mov edx, r8d",
                "shr edx, 1",
                "lea r11d, [rdx * 8]",
                "shrx r11d, r9d, r11d",
                "mov byte ptr [rcx + r8 - 1], r10b",
                "mov byte ptr [rcx + rdx], r11b",
                "mov byte ptr [rcx], r9b",
                "ret",
                "4:",
                store_ends!("4", "xmm", "xmmword", "vmovd dword"),
                "8:",
                store_ends!("8", "xmm", "xmmword", "vmovq qword"),
                "16:",
                store_ends!("16", "xmm", "xmmword", "vmovdqu64 xmmword"),
                "32:",
                store_ends!("32", "ymm", "ymmword", "vmovdqu64 ymmword"),
                // 0 or > 64 bytes.
                ".p2align 4",
                "20:",
                "test r8, r8",
                "jne {bridge}",
                $empty,
                "ret",
                kernel_section_align!(),
                bridge = sym super::bridge::$name,
            )
        }
    };
}

impl_strncpy!(strncpy, entry = "mov rax, rcx", empty = "", small = "");
impl_strncpy!(
    stpncpy,
    entry = "",
    empty = "mov rax, rcx",
    small = "tzcnt rax, r9\ncmp rax, r8\ncmova rax, r8\nadd rax, rcx"
);
