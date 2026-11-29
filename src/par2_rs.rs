//! PAR2-specific Reed-Solomon implementation
//!
//! Uses GF(2^16) with primitive polynomial 0x1100B (x^16 + x^12 + x^3 + x + 1)
//! as specified in the PAR2 standard. Implements Vandermonde matrix construction
//! for encoding and Gaussian elimination for decoding/repair.
//!
//! # Key Types
//!
//! - [`Par2ReedSolomon`] - Main encoder/decoder with matrix operations

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use crate::galois::gf_muladd;
use crate::galois::{self, gf_pow};
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use rayon::prelude::*;

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
mod legacy;
#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
pub(crate) use legacy::{ReconstructionTransform, StreamingEncoder};

/// Generate PAR2 constants - powers of 2 with special exponents
/// PAR2 spec: "the first constant is the first power of two that has order 65535"
/// Valid exponents n satisfy: n%3 != 0 && n%5 != 0 && n%17 != 0 && n%257 != 0
fn generate_par2_constants(count: usize) -> Vec<u16> {
    // Per spec: use powers of 2 whose exponent has order 65535
    // i.e. n % 3 != 0 && n % 5 != 0 && n % 17 != 0 && n % 257 != 0
    let mut constants = Vec::with_capacity(count);
    let mut n: u32 = 1; // Start from 1, not 0 (0^n would be invalid)
    while constants.len() < count {
        if !n.is_multiple_of(3)
            && !n.is_multiple_of(5)
            && !n.is_multiple_of(17)
            && !n.is_multiple_of(257)
        {
            constants.push(gf_pow(2, n as usize));
        }
        n += 1;
    }
    constants
}

/// Coefficients mapping every available block to every missing block.
///
/// Row `r` reconstructs missing block `r`; column `j` is the coefficient of
/// source `j`, where sources are the present data blocks followed by the
/// recovery blocks in use. See [`Par2ReedSolomon::compute_decode_matrix`].
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) struct DecodeMatrix {
    cols: usize,
    coeffs: Vec<u16>,
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
impl DecodeMatrix {
    /// Coefficients of `count` consecutive sources starting at column `first`,
    /// row-major: the layout `encoder::muladd_matrix` takes.
    pub(crate) fn columns(&self, first: usize, count: usize) -> Vec<u16> {
        self.coeffs
            .chunks_exact(self.cols)
            .flat_map(|row| &row[first..first + count])
            .copied()
            .collect()
    }
}

/// PAR2 Reed-Solomon decoder
pub struct Par2ReedSolomon {
    data_blocks: usize,
    constants: Vec<u16>,
}

impl Par2ReedSolomon {
    /// Create a new PAR2 Reed-Solomon codec
    pub fn new(data_blocks: usize, _recovery_blocks: usize) -> Self {
        galois::init_tables();
        let constants = generate_par2_constants(data_blocks);

        // Debug: Log first few constants to verify they match the spec
        if data_blocks > 0 {
            tracing::debug!(
                constants = ?&constants[0..constants.len().min(10)],
                "Generated PAR2 constants"
            );
        }

        Self {
            data_blocks,
            constants,
        }
    }

    /// PAR2 base constant of every data block (the Vandermonde row generators).
    #[cfg(any(test, all(target_arch = "aarch64", target_endian = "little")))]
    pub(crate) fn constants(&self) -> &[u16] {
        &self.constants
    }

    /// Build the matrix that maps every available block straight to every
    /// missing block.
    ///
    /// With `A` the Vandermonde matrix of the missing blocks and `V` that of the
    /// present data blocks (both over the chosen recovery exponents), the
    /// missing data is `A⁻¹ · (R ⊕ V·D)`. Multiplying that out once gives
    /// `[A⁻¹V | A⁻¹]`: one coefficient per (missing block, source block), where
    /// the sources are the present data blocks followed by the recovery blocks.
    /// Reconstruction then needs no elimination phase at all: every missing
    /// block is a single multi-source multiply-accumulate.
    ///
    /// The inversion and the product use the SIMD row kernels and the thread
    /// pool, so the setup stays negligible even with thousands of missing blocks.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    pub(crate) fn compute_decode_matrix(
        &self,
        missing_indices: &[usize],
        present_data_indices: &[usize],
        present_recovery_indices: &[usize],
        recovery_exponents: &[u32],
    ) -> Result<DecodeMatrix, String> {
        let m = missing_indices.len();
        if m == 0 {
            return Err("No missing blocks to reconstruct".into());
        }
        if present_recovery_indices.len() < m {
            return Err(format!(
                "Need {} recovery blocks, have {}",
                m,
                present_recovery_indices.len()
            ));
        }
        let n = present_data_indices.len();
        let exponents: Vec<usize> = present_recovery_indices
            .iter()
            .take(m)
            .map(|&rec_idx| recovery_exponents[rec_idx - self.data_blocks] as usize)
            .collect();

        // Gauss-Jordan on [A | I]; each row is 2m symbols.
        let mut rows: Vec<Vec<u16>> = exponents
            .par_iter()
            .enumerate()
            .map(|(row, &exponent)| {
                let mut r = vec![0u16; 2 * m];
                for (col, &miss_idx) in missing_indices.iter().enumerate() {
                    r[col] = gf_pow(self.constants[miss_idx], exponent);
                }
                r[m + row] = 1;
                r
            })
            .collect();

        for k in 0..m {
            let pivot_row = (k..m)
                .find(|&r| rows[r][k] != 0)
                .ok_or_else(|| "Singular matrix".to_string())?;
            rows.swap(k, pivot_row);

            let pivot = rows[k][k];
            if pivot != 1 {
                let inverse = galois::gf_div(1, pivot).ok_or("Singular matrix")?;
                galois::gf_mul_slice(inverse, &mut rows[k]);
            }

            let pivot_values = rows[k].clone();
            let eliminate = |(r, row): (usize, &mut Vec<u16>)| {
                if r != k && row[k] != 0 {
                    let factor = row[k];
                    gf_muladd(row, &pivot_values, factor);
                }
            };
            if m >= 64 {
                rows.par_iter_mut().enumerate().for_each(eliminate);
            } else {
                rows.iter_mut().enumerate().for_each(eliminate);
            }
        }

        // V[row][i] = constant(present_i) ^ exponent(row)
        let vandermonde: Vec<Vec<u16>> = exponents
            .par_iter()
            .map(|&exponent| {
                present_data_indices
                    .iter()
                    .map(|&data_idx| gf_pow(self.constants[data_idx], exponent))
                    .collect()
            })
            .collect();
        let vandermonde_rows: Vec<&[u16]> = vandermonde.iter().map(|v| v.as_slice()).collect();

        let cols = n + m;
        let mut coeffs = vec![0u16; m * cols];
        coeffs
            .par_chunks_mut(cols)
            .zip(rows.par_iter())
            .for_each(|(out, row)| {
                let inverse_row = &row[m..];
                let (data_part, recovery_part) = out.split_at_mut(n);
                galois::gf_muladd_multi(data_part, &vandermonde_rows, inverse_row);
                recovery_part.copy_from_slice(inverse_row);
            });

        Ok(DecodeMatrix { cols, coeffs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::RecoveryEncoder;
    use crate::galois::gf_mul;

    /// Deterministic pseudo-random little-endian symbols.
    fn symbols(count: usize, seed: u32) -> Vec<u16> {
        let mut x = seed.wrapping_mul(2_654_435_761) | 1;
        (0..count)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 8) as u16
            })
            .collect()
    }

    /// Recovery block `exponent` computed symbol by symbol from the definition.
    fn reference_recovery(rs: &Par2ReedSolomon, data: &[Vec<u16>], exponent: usize) -> Vec<u8> {
        let symbols = data[0].len();
        let mut out = vec![0u16; symbols];
        for (block, &base) in data.iter().zip(rs.constants()) {
            let coeff = gf_pow(base, exponent);
            for (o, &raw) in out.iter_mut().zip(block) {
                *o ^= gf_mul(u16::from_le(raw), coeff);
            }
        }
        out.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn test_encoder_matches_definition() {
        // Block sizes straddle the SIMD step and the cache tile; batch splits
        // exercise every source-group size of the multi-source kernel.
        for (data_blocks, recovery_blocks, block_size) in [
            (1usize, 1usize, 4usize),
            (3, 2, 8),
            (5, 3, 36),
            (9, 4, 2048),
            (20, 7, 8 * 1024 + 36),
            (70, 5, 1024),
        ] {
            let rs = Par2ReedSolomon::new(data_blocks, recovery_blocks);
            let data: Vec<Vec<u16>> = (0..data_blocks)
                .map(|i| symbols(block_size / 2, (i * 7919 + block_size) as u32))
                .collect();

            for split in [data_blocks, 1, 3, 8] {
                let mut encoder = RecoveryEncoder::new(&rs, recovery_blocks, block_size).unwrap();
                for (batch_idx, batch) in data.chunks(split).enumerate() {
                    let words: Vec<u16> = batch.concat();
                    encoder.encode_batch(batch_idx * split, &words);
                }
                let recovery = encoder.finalize();

                assert_eq!(recovery.len(), recovery_blocks);
                for (exponent, bytes) in recovery {
                    assert_eq!(
                        bytes,
                        reference_recovery(&rs, &data, exponent as usize),
                        "{data_blocks} data blocks, block size {block_size}, split {split}, exponent {exponent}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_encoder_rejects_odd_block_size() {
        let rs = Par2ReedSolomon::new(2, 1);
        assert!(RecoveryEncoder::new(&rs, 1, 3).is_err());
        assert!(RecoveryEncoder::new(&rs, 1, 0).is_err());
    }
}
