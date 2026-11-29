//! Batch-oriented Reed-Solomon recovery block encoder
//!
//! [`RecoveryEncoder`] consumes batches of consecutive data blocks and
//! accumulates every recovery block. Two implementations sit behind it:
//!
//! - **AArch64 (NEON)**: a cache-tiled matrix engine (`muladd_matrix`) built
//!   on the multi-source deferred-reduction kernel. Repair uses the very same
//!   engine with a decode matrix in place of the encoding coefficients.
//! - **Everything else**: the original column-wise [`StreamingEncoder`], which
//!   keeps its platform-specific SIMD paths (shuffle2x on AVX2, ...).

use crate::par2_rs::Par2ReedSolomon;

/// Upper bound on the bytes of input buffered per batch.
const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Upper bound on the number of data blocks per batch.
const MAX_BATCH_BLOCKS: usize = 64;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub(crate) use imp::muladd_matrix;

/// Number of whole blocks to buffer per batch for blocks of `block_size` bytes.
pub(crate) fn batch_blocks(block_size: usize) -> usize {
    (MAX_BATCH_BYTES / block_size.max(1)).clamp(1, MAX_BATCH_BLOCKS)
}

/// Reed-Solomon encoder fed with batches of consecutive data blocks.
pub(crate) struct RecoveryEncoder {
    block_size: usize,
    imp: imp::Encoder,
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
            imp: imp::Encoder::new(rs, recovery_blocks, block_size)?,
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
        debug_assert_eq!(words.len() % (self.block_size / 2), 0);
        self.imp.encode_batch(first_block, words);
    }

    /// Return the finished recovery blocks as `(exponent, bytes)`.
    pub(crate) fn finalize(self) -> Vec<(u32, Vec<u8>)> {
        self.imp.finalize()
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod imp {
    use crate::galois::{gf_mul, muladd_rows};
    use crate::par2_rs::Par2ReedSolomon;
    use rayon::prelude::*;

    /// Bytes of every block handled per cache tile.
    const TILE_BYTES: usize = 8 * 1024;

    /// Recovery blocks handled per parallel task within one tile.
    const ROWS_PER_TASK: usize = 16;

    /// `rows[r] ^= Σ_k coeffs[r * sources.len() + k] · sources[k]`
    ///
    /// The one matrix-times-blocks operation behind both encoding (rows are
    /// recovery blocks) and decoding (rows are missing data blocks). Every row
    /// and source is a whole block of the same length.
    ///
    /// Blocks are cut into tiles of [`TILE_BYTES`]. Inside a tile a row absorbs
    /// *all* sources (eight per reduction) before the next row is touched, so
    /// the destination tile stays in L1 and the source tiles stay in L2 while
    /// they are reused for every row. Tasks are ordered tile-major, so workers
    /// running side by side share the same source tiles.
    pub(crate) fn muladd_matrix(rows: &mut [Vec<u8>], sources: &[&[u8]], coeffs: &[u16]) {
        let batch = sources.len();
        if batch == 0 || rows.is_empty() {
            return;
        }
        let block_size = rows[0].len();
        assert_eq!(
            coeffs.len(),
            rows.len() * batch,
            "one coefficient per (row, source)"
        );

        let tiles = block_size.div_ceil(TILE_BYTES);
        let mut row_tiles: Vec<_> = rows
            .iter_mut()
            .map(|row| row.chunks_mut(TILE_BYTES))
            .collect();
        let mut tasks: Vec<(usize, usize, Vec<&mut [u8]>)> =
            Vec::with_capacity(tiles * row_tiles.len().div_ceil(ROWS_PER_TASK));
        for tile in 0..tiles {
            let mut row_slices = row_tiles
                .iter_mut()
                .map(|chunks| chunks.next().expect("every row has every tile"));
            let mut first_row = 0;
            loop {
                let group: Vec<&mut [u8]> = row_slices.by_ref().take(ROWS_PER_TASK).collect();
                if group.is_empty() {
                    break;
                }
                let taken = group.len();
                tasks.push((tile, first_row, group));
                first_row += taken;
            }
        }

        tasks
            .into_par_iter()
            .for_each_init(Vec::new, |scratch, (tile, first_row, mut dsts)| {
                let start = tile * TILE_BYTES;
                let end = (start + TILE_BYTES).min(block_size);
                let tile_sources: Vec<&[u8]> = sources.iter().map(|b| &b[start..end]).collect();
                let rows = first_row..first_row + dsts.len();
                muladd_rows(
                    &mut dsts,
                    &tile_sources,
                    &coeffs[rows.start * batch..rows.end * batch],
                    scratch,
                );
            });
    }

    pub(super) struct Encoder {
        block_size: usize,
        /// PAR2 base constant of every data block.
        constants: Vec<u16>,
        /// Recovery block accumulators, in on-disk byte order.
        recovery: Vec<Vec<u8>>,
    }

    impl Encoder {
        pub(super) fn new(
            rs: &Par2ReedSolomon,
            recovery_blocks: usize,
            block_size: usize,
        ) -> Result<Self, String> {
            Ok(Self {
                block_size,
                constants: rs.constants().to_vec(),
                recovery: (0..recovery_blocks)
                    .map(|_| vec![0u8; block_size])
                    .collect(),
            })
        }

        pub(super) fn encode_batch(&mut self, first_block: usize, words: &[u16]) {
            let data: &[u8] = bytemuck::cast_slice(words);
            let blocks: Vec<&[u8]> = data.chunks_exact(self.block_size).collect();
            let batch = blocks.len();
            let rows = self.recovery.len();
            if batch == 0 || rows == 0 {
                return;
            }

            // coeffs[row * batch + k] = constant(first_block + k) ^ row
            let bases = &self.constants[first_block..first_block + batch];
            let mut coeffs = vec![0u16; rows * batch];
            let mut power = vec![1u16; batch];
            for row in coeffs.chunks_exact_mut(batch) {
                row.copy_from_slice(&power);
                for (p, &base) in power.iter_mut().zip(bases) {
                    *p = gf_mul(*p, base);
                }
            }

            muladd_matrix(&mut self.recovery, &blocks, &coeffs);
        }

        pub(super) fn finalize(self) -> Vec<(u32, Vec<u8>)> {
            self.recovery
                .into_iter()
                .enumerate()
                .map(|(exponent, data)| (exponent as u32, data))
                .collect()
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
mod imp {
    use crate::par2_rs::{Par2ReedSolomon, StreamingEncoder};

    pub(super) struct Encoder {
        symbols_per_block: usize,
        inner: StreamingEncoder,
        /// Native-endian copy of one block; only used on big-endian targets.
        #[cfg(target_endian = "big")]
        scratch: Vec<u16>,
    }

    impl Encoder {
        pub(super) fn new(
            rs: &Par2ReedSolomon,
            recovery_blocks: usize,
            block_size: usize,
        ) -> Result<Self, String> {
            let chunk_size = 100_000.min(block_size);
            Ok(Self {
                symbols_per_block: block_size / 2,
                inner: rs.create_streaming_encoder(recovery_blocks, block_size, chunk_size)?,
                #[cfg(target_endian = "big")]
                scratch: vec![0u16; block_size / 2],
            })
        }

        pub(super) fn encode_batch(&mut self, first_block: usize, words: &[u16]) {
            for (i, block) in words.chunks_exact(self.symbols_per_block).enumerate() {
                #[cfg(target_endian = "little")]
                self.inner.process_block(first_block + i, block);

                #[cfg(target_endian = "big")]
                {
                    for (native, &raw) in self.scratch.iter_mut().zip(block) {
                        *native = u16::from_le(raw);
                    }
                    self.inner.process_block(first_block + i, &self.scratch);
                }
            }
        }

        pub(super) fn finalize(self) -> Vec<(u32, Vec<u8>)> {
            self.inner.finalize()
        }
    }
}
