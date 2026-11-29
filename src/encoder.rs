//! Batch-oriented Reed-Solomon recovery block encoder
//!
//! [`RecoveryEncoder`] consumes batches of consecutive data blocks and
//! accumulates every recovery block, using the matrix engine in
//! [`crate::matrix`] with the PAR2 encoding coefficients.

use crate::galois::gf_mul;
use crate::matrix::{batch_blocks, muladd_matrix};
use crate::par2_rs::Par2ReedSolomon;

/// Reed-Solomon encoder fed with batches of consecutive data blocks.
pub(crate) struct RecoveryEncoder {
    block_size: usize,
    /// PAR2 base constant of every data block.
    constants: Vec<u16>,
    /// Recovery block accumulators, in on-disk byte order.
    recovery: Vec<Vec<u8>>,
}

impl RecoveryEncoder {
    /// Create an encoder producing `recovery_blocks` blocks (exponents `0..n`).
    pub(crate) fn new(
        rs: &Par2ReedSolomon,
        recovery_blocks: usize,
        block_size: usize,
    ) -> Result<Self, String> {
        if block_size == 0 || !block_size.is_multiple_of(2) {
            return Err("Block size must be a non-zero multiple of 2".to_string());
        }
        Ok(Self {
            block_size,
            constants: rs.constants().to_vec(),
            recovery: (0..recovery_blocks)
                .map(|_| vec![0u8; block_size])
                .collect(),
        })
    }

    /// Number of data blocks callers should hand over per batch.
    pub(crate) fn batch_blocks(&self) -> usize {
        batch_blocks(self.block_size)
    }

    /// Fold a batch of data blocks into every recovery block.
    ///
    /// `words` holds whole blocks of little-endian symbols exactly as read from
    /// disk; the first one is data block number `first_block`.
    pub(crate) fn encode_batch(&mut self, first_block: usize, words: &[u16]) {
        let data: &[u8] = bytemuck::cast_slice(words);
        debug_assert!(data.len().is_multiple_of(self.block_size));
        let blocks: Vec<&[u8]> = data.chunks_exact(self.block_size).collect();
        let batch = blocks.len();

        // coeffs[row * batch + k] = constant(first_block + k) ^ row
        let bases = &self.constants[first_block..first_block + batch];
        let mut coeffs = vec![0u16; self.recovery.len() * batch];
        let mut power = vec![1u16; batch];
        for row in coeffs.chunks_exact_mut(batch.max(1)) {
            row.copy_from_slice(&power);
            for (p, &base) in power.iter_mut().zip(bases) {
                *p = gf_mul(*p, base);
            }
        }

        muladd_matrix(&mut self.recovery, &blocks, &coeffs);
    }

    /// Return the finished recovery blocks as `(exponent, bytes)`.
    pub(crate) fn finalize(self) -> Vec<(u32, Vec<u8>)> {
        self.recovery
            .into_iter()
            .enumerate()
            .map(|(exponent, data)| (exponent as u32, data))
            .collect()
    }
}
