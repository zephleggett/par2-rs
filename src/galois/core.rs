//! Core GF(2^16) Galois Field operations
//!
//! This module contains the fundamental Galois Field arithmetic operations including:
//! - Table initialization
//! - Scalar multiplication, division, and exponentiation
//! - Constants and lookup tables

use std::sync::OnceLock;

/// PAR2 uses primitive polynomial 0x1100B for GF(2^16)
/// This is x^16 + x^12 + x^3 + x + 1
pub(crate) const PRIMITIVE_POLY: u32 = 0x1100B;

/// GF(2^16) field size
pub(crate) const GF_SIZE: usize = 65536;

/// Precomputed logarithm table for GF(2^16)
/// log_table[i] = log_α(i) where α is the generator (2)
pub(crate) static LOG_TABLE: OnceLock<Box<[u16; GF_SIZE]>> = OnceLock::new();

/// Precomputed exponential table for GF(2^16)
/// exp_table[i] = α^i where α is the generator (2)
/// Doubled in size for wrap-around to simplify modulo operations
pub(crate) static EXP_TABLE: OnceLock<Box<[u16; GF_SIZE * 2]>> = OnceLock::new();

/// SIMD multiplication lookup table for AVX2/SSSE3/NEON engines
/// Contains precomputed products for nibble-based SIMD multiplication
///
/// Uses nibble-based lookup approach for efficient table-driven GF multiplication
#[derive(Clone, Debug)]
#[allow(dead_code)]
pub(crate) struct Multiply128Lut {
    /// Lower byte of products
    pub lo: [u128; 4],
    /// Upper byte of products
    pub hi: [u128; 4],
}

/// SIMD lookup table: one entry per possible logarithm value
/// Lazily initialized only on platforms that need it (x86_64 primarily)
#[allow(dead_code)]
pub(crate) static MUL128_TABLE: OnceLock<Box<[Multiply128Lut; GF_SIZE]>> = OnceLock::new();

/// Initialize lookup tables for GF(2^16) arithmetic.
///
/// This function can be called multiple times safely; initialization
/// only happens once. Thread-safe using `OnceLock`.
#[inline]
pub fn init_tables() {
    // Initialize LOG_TABLE
    LOG_TABLE.get_or_init(|| {
        let mut log_table = Box::new([0u16; GF_SIZE]);
        let mut exp_table_temp = vec![0u16; GF_SIZE - 1];

        let mut b: u32 = 1;
        for (log, exp_entry) in exp_table_temp.iter_mut().enumerate().take(GF_SIZE - 1) {
            *exp_entry = b as u16;
            log_table[b as usize] = log as u16;

            // Multiply by α (generator=2) in GF(2^16)
            b <<= 1;
            if (b & 0x10000) != 0 {
                b ^= PRIMITIVE_POLY;
            }
        }

        // log(0) is undefined, but set to 0 for convenience
        log_table[0] = 0;

        log_table
    });

    // Initialize EXP_TABLE
    EXP_TABLE.get_or_init(|| {
        let mut exp_table = Box::new([0u16; GF_SIZE * 2]);
        let mut b: u32 = 1;

        for log in 0..GF_SIZE - 1 {
            exp_table[log] = b as u16;
            exp_table[log + GF_SIZE - 1] = b as u16; // Wrap-around for modulo

            // Multiply by α (generator=2) in GF(2^16)
            b <<= 1;
            if (b & 0x10000) != 0 {
                b ^= PRIMITIVE_POLY;
            }
        }

        exp_table
    });
}

/// `c · x^k` for `k` in `0..16`: where multiplication by `c` sends each bit of
/// a symbol. Multiplication by a constant is linear over GF(2), so these 16
/// values describe it completely; every SIMD kernel derives its tables or
/// matrices from them.
pub(crate) fn mul_basis(c: u16) -> [u16; 16] {
    let mut basis = [0u16; 16];
    let mut value = c;
    for b in &mut basis {
        *b = value;
        value = (value << 1)
            ^ if value & 0x8000 != 0 {
                PRIMITIVE_POLY as u16
            } else {
                0
            };
    }
    basis
}

/// `products[n][v] = c · (v << 4n)`: the product of every value of every
/// nibble of a symbol. A symbol's product is the XOR of its four entries.
pub(crate) fn nibble_products(c: u16) -> [[u16; 16]; 4] {
    let basis = mul_basis(c);
    let mut products = [[0u16; 16]; 4];
    for (nibble, table) in products.iter_mut().enumerate() {
        // Each entry extends the one with its lowest set bit cleared.
        for v in 1..16usize {
            table[v] = table[v & (v - 1)] ^ basis[4 * nibble + v.trailing_zeros() as usize];
        }
    }
    products
}

/// Transpose an 8x8 bit matrix stored one row per byte.
#[cfg(any(test, target_arch = "x86_64"))]
fn transpose8(mut m: u64) -> u64 {
    let mut swap = |shift: u32, mask: u64| {
        let t = (m ^ (m >> shift)) & mask;
        m ^= t ^ (t << shift);
    };
    swap(7, 0x00AA_00AA_00AA_00AA);
    swap(14, 0x0000_CCCC_0000_CCCC);
    swap(28, 0x0000_0000_F0F0_F0F0);
    m
}

/// Multiplication by `c` as four 8x8 bit matrices in `GF2P8AFFINEQB` operand
/// form: `[low->low, high->low, low->high, high->high]`, where "low" and
/// "high" are the bytes of a symbol. The product's low byte is
/// `affine(low, m[0]) ^ affine(high, m[1])` and its high byte is
/// `affine(low, m[2]) ^ affine(high, m[3])`.
///
/// The instruction computes result bit `i` as the parity of the input byte
/// ANDed with matrix byte `7 - i`, so row `i` of each matrix is stored in
/// byte `7 - i`.
#[cfg(any(test, target_arch = "x86_64"))]
pub(crate) fn affine_matrices(c: u16) -> [u64; 4] {
    let basis = mul_basis(c);
    let mut matrices = [0u64; 4];
    for (m, (input_byte, output_byte)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
        // Byte j holds, for input bit j, the output byte it contributes.
        let mut columns = 0u64;
        for j in 0..8 {
            let image = (basis[8 * input_byte + j] >> (8 * output_byte)) as u8;
            columns |= (image as u64) << (8 * j);
        }
        // Rows instead of columns, then row 0 into the top byte.
        matrices[m] = transpose8(columns).swap_bytes();
    }
    matrices
}

/// Debug assertion helper to verify tables are initialized
///
/// In debug builds, this panics if tables aren't initialized.
/// In release builds, this is a no-op (stripped by compiler).
///
/// Use this in SIMD code paths to catch initialization bugs during development.
#[inline(always)]
pub fn debug_assert_tables_initialized() {
    debug_assert!(
        LOG_TABLE.get().is_some(),
        "BUG: LOG_TABLE not initialized - call galois::init_tables() first"
    );
    debug_assert!(
        EXP_TABLE.get().is_some(),
        "BUG: EXP_TABLE not initialized - call galois::init_tables() first"
    );
}

/// Initialize the SIMD multiplication lookup table
///
/// Precomputes nibble-based lookup tables for efficient SIMD multiplication
/// using PAR2's primitive polynomial 0x1100B.
#[allow(dead_code)]
pub(crate) fn initialize_mul128_table() {
    MUL128_TABLE.get_or_init(|| {
        // Ensure LOG/EXP tables are initialized first
        init_tables();

        let log_table = LOG_TABLE.get().expect("LOG_TABLE not initialized");
        let exp_table = EXP_TABLE.get().expect("EXP_TABLE not initialized");

        let mut mul128 = Vec::with_capacity(GF_SIZE);

        for log_m in 0..GF_SIZE {
            let mut lut = Multiply128Lut {
                lo: [0; 4],
                hi: [0; 4],
            };

            // For each of 4 nibble positions (0, 4, 8, 12 bits)
            for i in 0..4 {
                let mut prod_lo = [0u8; 16];
                let mut prod_hi = [0u8; 16];

                // For each possible nibble value (0-15)
                for x in 0..16 {
                    let val = (x << (i * 4)) as u16;

                    // Multiply using logarithms: log(val * m) = log(val) + log_m
                    let prod = if val == 0 {
                        0
                    } else {
                        let log_val = log_table[val as usize] as usize;
                        let log_result = (log_val + log_m) % (GF_SIZE - 1);
                        exp_table[log_result]
                    };

                    prod_lo[x] = prod as u8;
                    prod_hi[x] = (prod >> 8) as u8;
                }

                lut.lo[i] = u128::from_le_bytes(prod_lo);
                lut.hi[i] = u128::from_le_bytes(prod_hi);
            }

            mul128.push(lut);
        }

        mul128.into_boxed_slice().try_into().unwrap()
    });
}

/// Multiply two elements in GF(2^16).
///
/// Uses logarithm tables: log(a*b) = log(a) + log(b)
///
/// # Examples
/// ```ignore
/// assert_eq!(gf_mul(1, 5), 5);
/// assert_eq!(gf_mul(0, 5), 0);
/// ```
#[inline]
pub fn gf_mul(a: u16, b: u16) -> u16 {
    init_tables(); // Ensure tables are initialized

    if a == 0 || b == 0 {
        return 0;
    }

    let log_table = LOG_TABLE.get().expect("LOG_TABLE not initialized");
    let exp_table = EXP_TABLE.get().expect("EXP_TABLE not initialized");

    let log_a = log_table[a as usize] as usize;
    let log_b = log_table[b as usize] as usize;
    let log_result = log_a + log_b;
    exp_table[log_result]
}

/// Divide two elements in GF(2^16).
///
/// Uses logarithm tables: log(a/b) = log(a) - log(b)
///
/// # Returns
/// - `Some(result)` if division is valid
/// - `None` if `b == 0` (division by zero)
///
/// # Examples
/// ```ignore
/// assert_eq!(gf_div(10, 2), Some(gf_mul(10, gf_pow(2, GF_SIZE - 2))));
/// assert_eq!(gf_div(5, 0), None); // Division by zero
/// ```
#[inline]
pub fn gf_div(a: u16, b: u16) -> Option<u16> {
    init_tables(); // Ensure tables are initialized

    // Check division by zero first (0/0 is also undefined)
    if b == 0 {
        return None;
    }
    if a == 0 {
        return Some(0);
    }

    let log_table = LOG_TABLE.get().expect("LOG_TABLE not initialized");
    let exp_table = EXP_TABLE.get().expect("EXP_TABLE not initialized");

    let log_a = log_table[a as usize] as usize;
    let log_b = log_table[b as usize] as usize;

    // Compute log(a/b) = log(a) - log(b) mod (GF_SIZE - 1)
    let log_result = if log_a >= log_b {
        log_a - log_b
    } else {
        log_a + (GF_SIZE - 1) - log_b
    };

    Some(exp_table[log_result])
}

/// Raise element to a power in GF(2^16).
///
/// Uses logarithm tables: log(a^n) = n * log(a)
///
/// # Examples
/// ```ignore
/// assert_eq!(gf_pow(2, 0), 1);
/// assert_eq!(gf_pow(2, 1), 2);
/// ```
#[inline]
pub fn gf_pow(a: u16, n: usize) -> u16 {
    init_tables(); // Ensure tables are initialized

    if a == 0 {
        return if n == 0 { 1 } else { 0 };
    }
    if n == 0 {
        return 1;
    }

    let log_table = LOG_TABLE.get().expect("LOG_TABLE not initialized");
    let exp_table = EXP_TABLE.get().expect("EXP_TABLE not initialized");

    let log_a = log_table[a as usize] as usize;
    let log_result = (log_a * n) % (GF_SIZE - 1);
    exp_table[log_result]
}

#[cfg(test)]
mod kernel_operand_tests {
    use super::*;

    /// `GF2P8AFFINEQB` on one byte, as specified: result bit `i` is the parity
    /// of the input ANDed with matrix byte `7 - i` (the constant term is zero).
    fn gf2p8affine(matrix: u64, x: u8) -> u8 {
        (0..8).fold(0, |result, i| {
            let row = (matrix >> (8 * (7 - i))) as u8;
            result | ((((row & x).count_ones() & 1) as u8) << i)
        })
    }

    fn coefficients() -> impl Iterator<Item = u16> {
        [0u16, 1, 2, 0x100B, 0x8000, 0xFFFF]
            .into_iter()
            .chain((0..200u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u16))
    }

    #[test]
    fn nibble_products_multiply() {
        for c in coefficients() {
            let products = nibble_products(c);
            for x in (0..=u16::MAX).step_by(37) {
                let via_tables = (0..4).fold(0u16, |acc, nibble| {
                    acc ^ products[nibble][((x >> (4 * nibble)) & 0xf) as usize]
                });
                assert_eq!(via_tables, gf_mul(x, c), "c={c:#x} x={x:#x}");
            }
        }
    }

    #[test]
    fn affine_matrices_multiply() {
        for c in coefficients() {
            let m = affine_matrices(c);
            for x in (0..=u16::MAX).step_by(37) {
                let (low, high) = (x as u8, (x >> 8) as u8);
                let product_low = gf2p8affine(m[0], low) ^ gf2p8affine(m[1], high);
                let product_high = gf2p8affine(m[2], low) ^ gf2p8affine(m[3], high);
                let product = u16::from_le_bytes([product_low, product_high]);
                assert_eq!(product, gf_mul(x, c), "c={c:#x} x={x:#x}");
            }
        }
    }
}
