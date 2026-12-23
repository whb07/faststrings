//! Win64 AVX-512 `strchr` and `strchrnul`: the tiers of `avx512::strchr` in the registers Win64 lets a
//! callee clobber. The System V kernel takes over through the bridge when tier 1 or 2 would read across
//! a page.

/// `$found_s` and `$found_r8` turn the offset `rax` of the hit from `rcx` or `r8` into the return value.
macro_rules! impl_strchr {
    ($name:ident, found_s = $found_s:literal, found_r8 = $found_r8:literal) => {
        #[must_use]
        #[unsafe(naked)]
        #[allow(clippy::too_many_lines)]
        pub unsafe extern "C" fn $name(_s: *const u8, _c: i32) -> *const u8 {
            entry_asm_avx512!(
                $name;
                "vpbroadcastb zmm16, edx",
                "mov r8d, ecx",
                "and r8d, 0xfff",
                "cmp r8d, 0xfe0",
                "ja {bridge}",
                // Tier 1: bytes 0..31.
                "vmovdqu64 ymm17, ymmword ptr [rcx]",
                "vpxorq ymm18, ymm16, ymm17",
                "vpminub ymm18, ymm17, ymm18",
                "vptestnmb k0, ymm18, ymm18",
                "kmovd eax, k0",
                "test eax, eax",
                "je 10f",
                "tzcnt eax, eax",
                $found_s,
                "ret",
                // Tier 2: bytes 32..287 in one check, resolved without branches.
                ".p2align 4",
                "10:",
                "cmp r8d, 0xee0",
                "ja {bridge}",
                "vmovdqu64 zmm17, zmmword ptr [rcx + 32]",
                "vmovdqu64 zmm18, zmmword ptr [rcx + 96]",
                "vmovdqu64 zmm19, zmmword ptr [rcx + 160]",
                "vmovdqu64 zmm20, zmmword ptr [rcx + 224]",
                "vpxorq zmm21, zmm16, zmm17",
                "vpminub zmm21, zmm17, zmm21",
                "vptestnmb k0, zmm21, zmm21",
                "vpxorq zmm22, zmm16, zmm18",
                "vpminub zmm22, zmm18, zmm22",
                "vptestnmb k1, zmm22, zmm22",
                "vpxorq zmm23, zmm16, zmm19",
                "vpminub zmm23, zmm19, zmm23",
                "vptestnmb k2, zmm23, zmm23",
                "vpxorq zmm24, zmm16, zmm20",
                "vpminub zmm24, zmm20, zmm24",
                "vptestnmb k3, zmm24, zmm24",
                "kmovq rax, k0",
                "kmovq r8, k1",
                "kmovq r9, k2",
                "kmovq r11, k3",
                "mov r10, rax",
                "or r10, r8",
                "or r10, r9",
                "or r10, r11",
                "je 19f",
                "tzcnt r11, r11",
                "add r11d, 224",
                "tzcnt r9, r9",
                "lea r9d, [r9 + 160]",
                "cmovc r9d, r11d",
                "tzcnt r8, r8",
                "lea r8d, [r8 + 96]",
                "cmovc r8d, r9d",
                "tzcnt rax, rax",
                "lea eax, [rax + 32]",
                "cmovc eax, r8d",
                $found_s,
                "ret",
                // Tier 3: 256B-aligned 256B/iter loop.
                "19:",
                "lea r8, [rcx + 288]",
                "and r8, -256",
                ".p2align 5",
                "20:",
                "vmovdqa64 zmm17, zmmword ptr [r8]",
                "vmovdqa64 zmm18, zmmword ptr [r8 + 64]",
                "vmovdqa64 zmm19, zmmword ptr [r8 + 128]",
                "vmovdqa64 zmm20, zmmword ptr [r8 + 192]",
                "vpcmpneqb k1, zmm17, zmm16",
                "vpxorq zmm22, zmm16, zmm18",
                "vpxorq zmm23, zmm16, zmm19",
                "vpcmpneqb k4{{k1}}, zmm20, zmm16",
                "vpminub zmm18, zmm18, zmm17",
                "vpminub zmm19, zmm23, zmm19",
                "vpminub zmm18, zmm22, zmm18",
                "vpminub zmm20, zmm20, zmm19",
                "vpminub zmm20, zmm20, zmm18",
                "vptestmb k0{{k4}}, zmm20, zmm20",
                "kortestq k0, k0",
                "jnc 21f",
                "add r8, 256",
                "jmp 20b",
                // First hit or NUL in the 256B block at `r8`.
                ".p2align 4",
                "21:",
                "vptestmb k2{{k1}}, zmm17, zmm17",
                "vptestnmb k1, zmm18, zmm18",
                "vptestnmb k3, zmm19, zmm19",
                "kmovq rax, k0",
                "not rax",
                "tzcnt r9, rax",
                "add r9d, 192",
                "kmovq rax, k3",
                "tzcnt rax, rax",
                "lea eax, [rax + 128]",
                "cmovc eax, r9d",
                "kmovq r9, k1",
                "tzcnt r9, r9",
                "lea r9d, [r9 + 64]",
                "cmovc r9d, eax",
                "kmovq rax, k2",
                "not rax",
                "tzcnt rax, rax",
                "cmovc eax, r9d",
                $found_r8,
                "ret",
                kernel_section_align!(),
                bridge = sym super::bridge::$name,
            )
        }
    };
}

// A NUL found before `c` reads back as a byte other than `c`, unless `c` is 0.
impl_strchr!(
    strchr,
    found_s = "lea r10, [rcx + rax]\nxor eax, eax\ncmp byte ptr [r10], dl\ncmove rax, r10",
    found_r8 = "lea r10, [r8 + rax]\nxor eax, eax\ncmp byte ptr [r10], dl\ncmove rax, r10"
);
impl_strchr!(strchrnul, found_s = "add rax, rcx", found_r8 = "add rax, r8");
