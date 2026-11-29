//! The cache-tiled matrix engine behind both encoding and repair
//!
//! Reed-Solomon encoding and decoding are the same operation with different
//! coefficients: every output block is a GF(2^16) linear combination of input
//! blocks. [`muladd_matrix`] performs it for whole blocks on every target;
//! only the multiply kernel underneath differs (see [`crate::galois`]).

use crate::galois::{muladd_rows, Prepared};
use rayon::prelude::*;

/// Upper bound on the bytes of input buffered per batch.
const MAX_BATCH_BYTES: usize = 16 * 1024 * 1024;

/// Upper bound on the number of input blocks per batch.
const MAX_BATCH_BLOCKS: usize = 64;

/// Bytes of every block handled per cache tile.
const TILE_BYTES: usize = 8 * 1024;

/// Parallel tasks to aim for per worker thread, so uneven cores stay busy.
const TASKS_PER_THREAD: usize = 4;

/// Number of whole blocks to feed [`muladd_matrix`] per call for blocks of
/// `block_size` bytes.
pub(crate) fn batch_blocks(block_size: usize) -> usize {
    (MAX_BATCH_BYTES / block_size.max(1)).clamp(1, MAX_BATCH_BLOCKS)
}

/// `rows[r] ^= Σ_k coeffs[r * sources.len() + k] · sources[k]`
///
/// When encoding, the rows are recovery blocks; when decoding, they are the
/// missing data blocks. Every row and source is a whole block of the same
/// length.
///
/// Blocks are cut into tiles of [`TILE_BYTES`], and a task is one tile for a
/// group of rows. Inside a task each row absorbs *all* sources before the next
/// row is touched, so the destination tile stays in L1 and the source tiles
/// stay in L2 while they are reused for every row. The kernel converts a
/// task's source tiles to its working form once, so a task takes every row
/// unless the blocks are too short to give each thread a few tiles of its own.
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
    let prepared = Prepared::new(coeffs);

    let tiles = block_size.div_ceil(TILE_BYTES);
    let wanted_tasks = rayon::current_num_threads() * TASKS_PER_THREAD;
    let rows_per_task = rows
        .len()
        .div_ceil(wanted_tasks.div_ceil(tiles.max(1)))
        .max(1);

    // One task per (tile, group of rows): (tile index, first row, row tiles).
    let mut row_tiles: Vec<_> = rows
        .iter_mut()
        .map(|row| row.chunks_mut(TILE_BYTES))
        .collect();
    let mut tasks: Vec<(usize, usize, Vec<&mut [u8]>)> = Vec::new();
    for tile in 0..tiles {
        let mut row_slices = row_tiles
            .iter_mut()
            .map(|chunks| chunks.next().expect("every row has every tile"));
        let mut first_row = 0;
        loop {
            let group: Vec<&mut [u8]> = row_slices.by_ref().take(rows_per_task).collect();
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
            let task_rows = prepared.rows(first_row * batch..(first_row + dsts.len()) * batch);
            muladd_rows(&mut dsts, &tile_sources, task_rows, scratch);
        });
}
