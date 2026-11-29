//! x86-64 kernels for the GF(2^16) matrix multiply-accumulate.
//!
//! Like the NEON kernels, every function here is a safe
//! `#[target_feature]` function with no `unsafe` in its body; the `unsafe`
//! needed to enter one after runtime feature detection is the single block in
//! `Kernel::muladd_rows`.
//!
//! Multiplication by a constant is linear over GF(2), which gives two ways to
//! do it 16 to 64 bytes at a time:
//!
//! - **Affine (GFNI)**: the map is four 8x8 bit matrices, and
//!   `GF2P8AFFINEQB` applies one matrix to every byte of a vector. Four
//!   instructions multiply a vector of low bytes and a vector of high bytes.
//! - **Shuffle**: the product of a symbol is the XOR of the products of its
//!   four nibbles, looked up with `PSHUFB` in eight 16-entry tables.
//!
//! Both produce fully reduced results, so sources are simply accumulated.
//! Both want the low and high bytes of the symbols in separate vectors, so
//! each source is split into that "planar" form once and then reused for
//! every destination row.
//!
//! The same code is instantiated at 128, 256 and 512 bits by the macros
//! below. The byte-shuffling instructions involved (`PACKUSWB`, `PUNPCK*BW`,
//! `PSHUFB`) all work within 128-bit lanes, so splitting and re-interleaving
//! are exact inverses at every width.

use super::core::{affine_matrices, nibble_products};
use super::Rows;
use core::arch::x86_64::*;
use std::sync::OnceLock;

/// Sources folded into the destination per pass over a tile. Keeps the number
/// of concurrent read streams within what hardware prefetchers follow.
const GROUP: usize = 8;

/// `u64` words of prepared operand per coefficient: four bit matrices.
const AFFINE_STRIDE: usize = 4;
/// `u64` words of prepared operand per coefficient: eight 16-byte tables.
const SHUFFLE_STRIDE: usize = 16;

/// A multiply kernel, fastest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kernel {
    /// GFNI on 512-bit vectors.
    Affine512,
    /// GFNI on 256-bit vectors.
    Affine256,
    /// `PSHUFB` on 512-bit vectors.
    Shuffle512,
    /// `PSHUFB` on 256-bit vectors.
    Shuffle256,
    /// `PSHUFB` on 128-bit vectors.
    Shuffle128,
    /// No usable SIMD: every byte goes through the shared scalar loop.
    Scalar,
}

impl Kernel {
    const ALL: [Kernel; 6] = [
        Kernel::Affine512,
        Kernel::Affine256,
        Kernel::Shuffle512,
        Kernel::Shuffle256,
        Kernel::Shuffle128,
        Kernel::Scalar,
    ];

    fn name(self) -> &'static str {
        match self {
            Kernel::Affine512 => "gfni-avx512",
            Kernel::Affine256 => "gfni-avx2",
            Kernel::Shuffle512 => "shuffle-avx512",
            Kernel::Shuffle256 => "shuffle-avx2",
            Kernel::Shuffle128 => "shuffle-ssse3",
            Kernel::Scalar => "scalar",
        }
    }

    /// Whether the running CPU can execute this kernel.
    fn supported(self) -> bool {
        let avx512 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
        let avx2 = is_x86_feature_detected!("avx2");
        let gfni = is_x86_feature_detected!("gfni");
        match self {
            Kernel::Affine512 => avx512 && gfni,
            Kernel::Affine256 => avx2 && gfni,
            Kernel::Shuffle512 => avx512,
            Kernel::Shuffle256 => avx2,
            Kernel::Shuffle128 => is_x86_feature_detected!("ssse3"),
            Kernel::Scalar => true,
        }
    }

    /// The kernels this CPU can run, fastest first.
    fn available() -> impl Iterator<Item = Kernel> {
        Kernel::ALL.into_iter().filter(|k| k.supported())
    }

    /// Bytes per vector step; blocks are processed in whole steps.
    fn step(self) -> usize {
        match self {
            Kernel::Affine512 | Kernel::Shuffle512 => 128,
            Kernel::Affine256 | Kernel::Shuffle256 => 64,
            Kernel::Shuffle128 => 32,
            Kernel::Scalar => 0,
        }
    }

    /// `u64` words of prepared operand per coefficient.
    fn stride(self) -> usize {
        match self {
            Kernel::Affine512 | Kernel::Affine256 => AFFINE_STRIDE,
            Kernel::Shuffle512 | Kernel::Shuffle256 | Kernel::Shuffle128 => SHUFFLE_STRIDE,
            Kernel::Scalar => 0,
        }
    }

    /// Convert coefficients into the operands this kernel multiplies with.
    fn prepare(self, coeffs: &[u16], out: &mut [u64]) {
        match self.stride() {
            AFFINE_STRIDE => {
                for (&c, words) in coeffs.iter().zip(out.as_chunks_mut::<AFFINE_STRIDE>().0) {
                    *words = affine_matrices(c);
                }
            }
            SHUFFLE_STRIDE => {
                for (&c, words) in coeffs.iter().zip(out.as_chunks_mut::<SHUFFLE_STRIDE>().0) {
                    // Eight 16-byte tables: low result byte for each of the four
                    // nibbles, then high result byte for each of the four nibbles.
                    let bytes: &mut [u8] = bytemuck::cast_slice_mut(words.as_mut_slice());
                    for (nibble, table) in nibble_products(c).iter().enumerate() {
                        for (v, &p) in table.iter().enumerate() {
                            bytes[16 * nibble + v] = p as u8;
                            bytes[16 * (4 + nibble) + v] = (p >> 8) as u8;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// `dsts[r] ^= Σ operand[r·n + j] · srcs[j]` over the first `body` bytes
    /// (whole steps) of every block.
    fn muladd_rows(
        self,
        dsts: &mut [&mut [u8]],
        srcs: &[&[u8]],
        operands: &[u64],
        body: usize,
        scratch: &mut Vec<u8>,
    ) {
        debug_assert!(self.supported() && body.is_multiple_of(self.step().max(1)));
        // SAFETY: a `Kernel` is only obtained from `Kernel::available`, which
        // yields kernels whose CPU features were detected at runtime; those
        // features are the one requirement of these functions.
        unsafe {
            match self {
                Kernel::Affine512 => affine512::muladd_rows(dsts, srcs, operands, body, scratch),
                Kernel::Affine256 => affine256::muladd_rows(dsts, srcs, operands, body, scratch),
                Kernel::Shuffle512 => shuffle512::muladd_rows(dsts, srcs, operands, body, scratch),
                Kernel::Shuffle256 => shuffle256::muladd_rows(dsts, srcs, operands, body, scratch),
                Kernel::Shuffle128 => shuffle128::muladd_rows(dsts, srcs, operands, body, scratch),
                Kernel::Scalar => {}
            }
        }
    }
}

/// The fastest kernel the CPU supports. `PAR2_X86_KERNEL` (a name from
/// [`Kernel::name`]) selects a specific one for testing and benchmarking.
fn kernel() -> Kernel {
    static KERNEL: OnceLock<Kernel> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        let fastest = Kernel::available()
            .next()
            .expect("scalar is always available");
        let chosen = match std::env::var("PAR2_X86_KERNEL") {
            Ok(name) => Kernel::available()
                .find(|k| k.name() == name)
                .unwrap_or_else(|| {
                    tracing::warn!(
                        requested = %name,
                        using = fastest.name(),
                        "PAR2_X86_KERNEL names a kernel this CPU cannot run"
                    );
                    fastest
                }),
            Err(_) => fastest,
        };
        tracing::debug!(kernel = chosen.name(), "Selected x86 GF(2^16) kernel");
        chosen
    })
}

// The kernel interface used by `crate::galois::muladd_rows`.

pub(crate) fn step() -> usize {
    kernel().step()
}

pub(crate) fn stride() -> usize {
    kernel().stride()
}

pub(crate) fn prepare(coeffs: &[u16], out: &mut [u64]) {
    kernel().prepare(coeffs, out);
}

pub(crate) fn muladd_rows(
    dsts: &mut [&mut [u8]],
    srcs: &[&[u8]],
    rows: Rows<'_>,
    body: usize,
    scratch: &mut Vec<u8>,
) {
    kernel().muladd_rows(dsts, srcs, rows.operands, body, scratch);
}

/// Everything about a kernel that does not depend on how it multiplies:
/// vector load/store, splitting sources into planes, and the driver that
/// walks rows, source groups and steps.
macro_rules! kernel_module {
    (
        $(#[$doc:meta])*
        $name:ident, features = $features:literal, bytes = $bytes:literal, vector = $vector:ty,
        stride = $stride:expr,
        zero = $zero:ident, set1_epi16 = $set1_epi16:ident, and = $and:ident, xor = $xor:ident,
        srli_epi16 = $srli_epi16:ident, packus = $packus:ident,
        unpacklo = $unpacklo:ident, unpackhi = $unpackhi:ident,
        accumulate = |$acc_lo:ident, $acc_hi:ident, $low:ident, $high:ident, $operand:ident| $accumulate:block
    ) => {
        $(#[$doc])*
        mod $name {
            use super::*;

            /// Bytes per vector.
            const V: usize = $bytes;
            /// Source and destination bytes per step: one vector of low bytes
            /// and one of high bytes.
            const STEP: usize = 2 * V;
            /// `u64` words of prepared operand per coefficient.
            const STRIDE: usize = $stride;

            #[inline]
            #[target_feature(enable = $features)]
            fn load(bytes: &[u8]) -> $vector {
                let array: [u8; V] = bytes.try_into().expect("one vector");
                bytemuck::cast(array)
            }

            #[inline]
            #[target_feature(enable = $features)]
            fn store(bytes: &mut [u8], v: $vector) {
                bytes.copy_from_slice(&bytemuck::cast::<_, [u8; V]>(v));
            }

            /// Rewrite whole steps of interleaved symbols as a vector of low
            /// bytes followed by a vector of high bytes.
            #[inline]
            #[target_feature(enable = $features)]
            fn to_planar(src: &[u8], out: &mut [u8]) {
                let low_byte = $set1_epi16(0x00ff);
                for (s, o) in src.chunks_exact(STEP).zip(out.chunks_exact_mut(STEP)) {
                    let (x0, x1) = (load(&s[..V]), load(&s[V..]));
                    let low = $packus($and(x0, low_byte), $and(x1, low_byte));
                    let high = $packus($srli_epi16::<8>(x0), $srli_epi16::<8>(x1));
                    store(&mut o[..V], low);
                    store(&mut o[V..], high);
                }
            }

            /// `dst ^= Σ operand[j] · planar[j]` over whole steps for one group
            /// of sources.
            #[inline]
            #[target_feature(enable = $features)]
            fn muladd_group(dst: &mut [u8], planar: &[&[u8]], operands: &[u64]) {
                for (i, d) in dst.chunks_exact_mut(STEP).enumerate() {
                    let mut $acc_lo = $zero();
                    let mut $acc_hi = $zero();
                    for (source, $operand) in planar.iter().zip(operands.chunks_exact(STRIDE)) {
                        let step = &source[i * STEP..(i + 1) * STEP];
                        let $low = load(&step[..V]);
                        let $high = load(&step[V..]);
                        $accumulate
                    }
                    // Back to interleaved symbols, then into the destination.
                    let out0 = $unpacklo($acc_lo, $acc_hi);
                    let out1 = $unpackhi($acc_lo, $acc_hi);
                    let (d0, d1) = d.split_at_mut(V);
                    store(d0, $xor(load(d0), out0));
                    store(d1, $xor(load(d1), out1));
                }
            }

            /// Split every source into planes once, then fold them into each
            /// row a group at a time. See [`Kernel::muladd_rows`].
            #[target_feature(enable = $features)]
            pub(super) fn muladd_rows(
                dsts: &mut [&mut [u8]],
                srcs: &[&[u8]],
                operands: &[u64],
                body: usize,
                scratch: &mut Vec<u8>,
            ) {
                let n = srcs.len();
                // Every byte is overwritten, so only resize on a shape change.
                if scratch.len() != n * body {
                    scratch.resize(n * body, 0);
                }
                for (src, out) in srcs.iter().zip(scratch.chunks_exact_mut(body)) {
                    to_planar(&src[..body], out);
                }
                let planar: Vec<&[u8]> = scratch.chunks_exact(body).collect();

                for (dst, row) in dsts.iter_mut().zip(operands.chunks_exact(n * STRIDE)) {
                    for (group, group_operands) in
                        planar.chunks(GROUP).zip(row.chunks(GROUP * STRIDE))
                    {
                        muladd_group(&mut dst[..body], group, group_operands);
                    }
                }
            }
        }
    };
}

/// A shuffle kernel: `tables` are the eight 16-entry nibble tables of one
/// coefficient, broadcast to every 128-bit lane with `$broadcast`.
macro_rules! shuffle_kernel {
    (
        $name:ident, features = $features:literal, bytes = $bytes:literal, vector = $vector:ty,
        zero = $zero:ident, set1_epi8 = $set1_epi8:ident, set1_epi16 = $set1_epi16:ident,
        and = $and:ident, xor = $xor:ident, srli_epi16 = $srli_epi16:ident,
        shuffle = $shuffle:ident, packus = $packus:ident,
        unpacklo = $unpacklo:ident, unpackhi = $unpackhi:ident, broadcast = $broadcast:path
    ) => {
        kernel_module! {
            /// Nibble-table (`PSHUFB`) kernel.
            $name, features = $features, bytes = $bytes, vector = $vector,
            stride = SHUFFLE_STRIDE,
            zero = $zero, set1_epi16 = $set1_epi16, and = $and, xor = $xor,
            srli_epi16 = $srli_epi16, packus = $packus,
            unpacklo = $unpacklo, unpackhi = $unpackhi,
            accumulate = |acc_lo, acc_hi, low, high, tables| {
                let table = |index: usize| {
                    let words: [u64; 2] = [tables[2 * index], tables[2 * index + 1]];
                    $broadcast(bytemuck::cast::<_, __m128i>(words))
                };
                let nibble = $set1_epi8(0x0f);
                let n = [
                    $and(low, nibble),
                    $and($srli_epi16::<4>(low), nibble),
                    $and(high, nibble),
                    $and($srli_epi16::<4>(high), nibble),
                ];
                acc_lo = $xor(
                    $xor(acc_lo, $xor($shuffle(table(0), n[0]), $shuffle(table(1), n[1]))),
                    $xor($shuffle(table(2), n[2]), $shuffle(table(3), n[3])),
                );
                acc_hi = $xor(
                    $xor(acc_hi, $xor($shuffle(table(4), n[0]), $shuffle(table(5), n[1]))),
                    $xor($shuffle(table(6), n[2]), $shuffle(table(7), n[3])),
                );
            }
        }
    };
}

/// An affine kernel: `matrices` are the four `GF2P8AFFINEQB` operands of one
/// coefficient (see [`affine_matrices`]).
macro_rules! affine_kernel {
    (
        $name:ident, features = $features:literal, bytes = $bytes:literal, vector = $vector:ty,
        zero = $zero:ident, set1_epi16 = $set1_epi16:ident, set1_epi64 = $set1_epi64:ident,
        and = $and:ident, xor = $xor:ident, srli_epi16 = $srli_epi16:ident,
        affine = $affine:ident, packus = $packus:ident,
        unpacklo = $unpacklo:ident, unpackhi = $unpackhi:ident
    ) => {
        kernel_module! {
            /// Bit-matrix (`GF2P8AFFINEQB`) kernel.
            $name, features = $features, bytes = $bytes, vector = $vector,
            stride = AFFINE_STRIDE,
            zero = $zero, set1_epi16 = $set1_epi16, and = $and, xor = $xor,
            srli_epi16 = $srli_epi16, packus = $packus,
            unpacklo = $unpacklo, unpackhi = $unpackhi,
            accumulate = |acc_lo, acc_hi, low, high, matrices| {
                let matrix = |index: usize| $set1_epi64(matrices[index] as i64);
                acc_lo = $xor(
                    acc_lo,
                    $xor($affine::<0>(low, matrix(0)), $affine::<0>(high, matrix(1))),
                );
                acc_hi = $xor(
                    acc_hi,
                    $xor($affine::<0>(low, matrix(2)), $affine::<0>(high, matrix(3))),
                );
            }
        }
    };
}

shuffle_kernel! {
    shuffle128, features = "ssse3", bytes = 16, vector = __m128i,
    zero = _mm_setzero_si128, set1_epi8 = _mm_set1_epi8, set1_epi16 = _mm_set1_epi16,
    and = _mm_and_si128, xor = _mm_xor_si128, srli_epi16 = _mm_srli_epi16,
    shuffle = _mm_shuffle_epi8, packus = _mm_packus_epi16,
    unpacklo = _mm_unpacklo_epi8, unpackhi = _mm_unpackhi_epi8,
    broadcast = core::convert::identity
}

shuffle_kernel! {
    shuffle256, features = "avx2", bytes = 32, vector = __m256i,
    zero = _mm256_setzero_si256, set1_epi8 = _mm256_set1_epi8, set1_epi16 = _mm256_set1_epi16,
    and = _mm256_and_si256, xor = _mm256_xor_si256, srli_epi16 = _mm256_srli_epi16,
    shuffle = _mm256_shuffle_epi8, packus = _mm256_packus_epi16,
    unpacklo = _mm256_unpacklo_epi8, unpackhi = _mm256_unpackhi_epi8,
    broadcast = _mm256_broadcastsi128_si256
}

shuffle_kernel! {
    shuffle512, features = "avx512f,avx512bw", bytes = 64, vector = __m512i,
    zero = _mm512_setzero_si512, set1_epi8 = _mm512_set1_epi8, set1_epi16 = _mm512_set1_epi16,
    and = _mm512_and_si512, xor = _mm512_xor_si512, srli_epi16 = _mm512_srli_epi16,
    shuffle = _mm512_shuffle_epi8, packus = _mm512_packus_epi16,
    unpacklo = _mm512_unpacklo_epi8, unpackhi = _mm512_unpackhi_epi8,
    broadcast = _mm512_broadcast_i32x4
}

affine_kernel! {
    affine256, features = "avx2,gfni", bytes = 32, vector = __m256i,
    zero = _mm256_setzero_si256, set1_epi16 = _mm256_set1_epi16, set1_epi64 = _mm256_set1_epi64x,
    and = _mm256_and_si256, xor = _mm256_xor_si256, srli_epi16 = _mm256_srli_epi16,
    affine = _mm256_gf2p8affine_epi64_epi8, packus = _mm256_packus_epi16,
    unpacklo = _mm256_unpacklo_epi8, unpackhi = _mm256_unpackhi_epi8
}

affine_kernel! {
    affine512, features = "avx512f,avx512bw,gfni", bytes = 64, vector = __m512i,
    zero = _mm512_setzero_si512, set1_epi16 = _mm512_set1_epi16, set1_epi64 = _mm512_set1_epi64,
    and = _mm512_and_si512, xor = _mm512_xor_si512, srli_epi16 = _mm512_srli_epi16,
    affine = _mm512_gf2p8affine_epi64_epi8, packus = _mm512_packus_epi16,
    unpacklo = _mm512_unpacklo_epi8, unpackhi = _mm512_unpackhi_epi8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::galois::scalar::muladd_rows_bytes_from;
    use crate::test_util::pseudo_random_bytes;

    /// Every kernel this CPU can run must agree with the scalar definition on
    /// whole steps, with every group size.
    #[test]
    fn kernels_match_scalar() {
        let mut exercised = Vec::new();
        for kernel in Kernel::available().filter(|k| k.step() > 0) {
            exercised.push(kernel.name());
            for steps in [1usize, 2, 3, 33] {
                let len = steps * kernel.step();
                for (rows, n) in [(1usize, 1usize), (2, 3), (5, 8), (3, 9), (4, 17)] {
                    let srcs: Vec<Vec<u8>> = (0..n)
                        .map(|j| pseudo_random_bytes(len, (len + 31 * j) as u32))
                        .collect();
                    let src_refs: Vec<&[u8]> = srcs.iter().map(|s| s.as_slice()).collect();
                    let mut coeffs: Vec<u16> = (0..rows * n)
                        .map(|i| (i as u16).wrapping_mul(0x9E37) ^ 0x1234)
                        .collect();
                    coeffs[0] = 0;
                    let initial: Vec<Vec<u8>> = (0..rows)
                        .map(|r| pseudo_random_bytes(len, 7919 * (r as u32 + 1)))
                        .collect();

                    let mut expected = initial.clone();
                    let mut expected_refs: Vec<&mut [u8]> =
                        expected.iter_mut().map(|d| d.as_mut_slice()).collect();
                    muladd_rows_bytes_from(&mut expected_refs, &src_refs, &coeffs, 0);

                    let mut operands = vec![0u64; coeffs.len() * kernel.stride()];
                    kernel.prepare(&coeffs, &mut operands);
                    let mut got = initial.clone();
                    let mut got_refs: Vec<&mut [u8]> =
                        got.iter_mut().map(|d| d.as_mut_slice()).collect();
                    kernel.muladd_rows(&mut got_refs, &src_refs, &operands, len, &mut Vec::new());
                    assert_eq!(
                        got,
                        expected,
                        "{} len {len} rows {rows} sources {n}",
                        kernel.name()
                    );
                }
            }
        }
        println!("x86 kernels exercised: {}", exercised.join(", "));
    }
}
