//! PAR2 file creation module
//!
//! Creates PAR2 protection files for a set of input files using Reed-Solomon
//! error correction over GF(2^16). Supports configurable redundancy levels
//! and block sizes with automatic optimization for typical use cases.
//!
//! # Main Entry Point
//!
//! - [`Par2Creator`] - Create PAR2 files from a set of input files

use crate::encoder::RecoveryEncoder;
use crate::error::{Par2Error, Result};
use crate::hash::{block_checksums, md5, Md5, BLOCK_GROUP};
use crate::par2_rs::Par2ReedSolomon;
use crate::parser::{FileHash, FileInfo, SliceChecksum};
use crate::volumes::{split_into_volumes, VolumeInfo, VolumeScheme};
use crate::writer::{self, compute_file_id, compute_recovery_set_id};
use rayon::prelude::*;
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::mpsc;

/// Calculate optimal block size based on total file size
/// Optimal block size calculation: target ~2000 blocks with 4MB default cap,
/// but allow larger blocks if needed to stay within GF(2^16) limits.
///
/// This provides good balance between:
/// - Recovery granularity (smaller blocks = finer repair control)
/// - Encoding performance (with SIMD parallelization, more blocks is acceptable)
/// - Memory usage (4MB default cap, but may be exceeded for huge sets)
fn calculate_block_size(total_size: u64) -> u64 {
    const MIN_BLOCK_SIZE: u64 = 2048; // 2KB
    const MAX_BLOCK_SIZE: u64 = 4 * 1024 * 1024; // 4MB
    const TARGET_BLOCKS: u64 = 2000; // Optimal for performance and memory usage
    const MAX_BLOCKS: u64 = 65_535; // GF(2^16) limit

    if total_size == 0 {
        return MIN_BLOCK_SIZE;
    }

    let mut block_size = total_size / TARGET_BLOCKS;
    let min_for_field = total_size.div_ceil(MAX_BLOCKS);

    // Round up to multiple of 4
    if !block_size.is_multiple_of(4) {
        block_size = ((block_size / 4) + 1) * 4;
    }

    // Ensure we don't exceed the GF(2^16) block count limit
    let mut min_block = min_for_field.max(MIN_BLOCK_SIZE);
    if !min_block.is_multiple_of(4) {
        min_block = ((min_block / 4) + 1) * 4;
    }

    if min_block > MAX_BLOCK_SIZE {
        // For very large data sets, allow block sizes larger than the usual cap
        block_size = min_block;
    } else {
        // Clamp to default range
        block_size = block_size.clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE);
        block_size = block_size.max(min_block);
    }

    // Ensure it's a multiple of 4
    assert_eq!(block_size % 4, 0);

    block_size
}

/// An input file as seen by the cheap pre-pass: everything needed to assign
/// its PAR2 File ID (and therefore its position in the block numbering) before
/// any bulk data is read.
struct InputFile {
    path: PathBuf,
    name: String,
    length: u64,
    hash_16k: [u8; 16],
    file_id: FileHash,
}

/// Number of bytes covered by the PAR2 "first 16k" hash.
const HASH_16K_LEN: u64 = 16 * 1024;

/// Read the size and first 16 KiB of every input in parallel.
fn scan_inputs(input_files: &[PathBuf]) -> Result<Vec<InputFile>> {
    input_files
        .par_iter()
        .map(|path| {
            let file = File::open(path).map_err(|e| {
                Par2Error::Io(std::io::Error::new(
                    e.kind(),
                    format!("Failed to open {}: {}", path.display(), e),
                ))
            })?;
            let length = file.metadata()?.len();

            let mut head = Vec::with_capacity(HASH_16K_LEN.min(length) as usize);
            file.take(HASH_16K_LEN).read_to_end(&mut head)?;
            let hash_16k = md5(&head);

            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| Par2Error::InvalidFormat("Invalid filename".to_string()))?
                .to_string();
            let file_id = compute_file_id(&hash_16k, length, &name);

            Ok(InputFile {
                path: path.clone(),
                name,
                length,
                hash_16k,
                file_id,
            })
        })
        .collect()
}

/// A run of real (unpadded) file bytes inside a batch buffer.
struct Span {
    /// Index of the file in canonical order.
    file: usize,
    /// Byte offset of the run inside the batch.
    start: usize,
    /// Number of file bytes in the run.
    len: usize,
    /// Whether the run reaches the end of the file.
    last: bool,
}

/// A group of consecutive data blocks travelling through the pipeline.
///
/// The storage is `u16` so the Reed-Solomon encoder gets aligned symbols, while
/// file I/O and hashing use the same memory as bytes: no conversion pass.
struct Batch {
    words: Vec<u16>,
    /// Number of whole blocks currently held.
    blocks: usize,
    /// Global index of the first block.
    first_block: usize,
    spans: Vec<Span>,
}

/// Output of the single streaming pass over the input data.
struct PassResult {
    /// Full-file MD5 of every input, in canonical order.
    file_hashes: Vec<[u8; 16]>,
    /// MD5 + CRC32 of every data block, in global block order.
    checksums: Vec<SliceChecksum>,
}

/// Stage 1: read the inputs sequentially into recycled batch buffers.
fn read_stage(
    files: &[InputFile],
    block_size: usize,
    batch_blocks: usize,
    free: &mpsc::Receiver<Batch>,
    out: &mpsc::SyncSender<Result<Batch>>,
) -> Result<()> {
    // `Ok(None)` means the consumer side has gone away (it failed); stop quietly.
    let next_batch = |first_block: usize| -> Option<Batch> {
        let mut batch = free.recv().ok()?;
        batch.blocks = 0;
        batch.first_block = first_block;
        batch.spans.clear();
        Some(batch)
    };

    let mut next_block = 0usize;
    let mut current: Option<Batch> = None;

    for (file_idx, input) in files.iter().enumerate() {
        if input.length == 0 {
            continue;
        }
        let mut file = File::open(&input.path)?;
        let mut remaining = input.length;

        while remaining > 0 {
            let mut batch = match current.take() {
                Some(batch) => batch,
                None => match next_batch(next_block) {
                    Some(batch) => batch,
                    None => return Ok(()),
                },
            };

            let room = (batch_blocks - batch.blocks) * block_size;
            let take = remaining.min(room as u64) as usize;
            let start = batch.blocks * block_size;
            let padded = take.div_ceil(block_size) * block_size;

            let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut batch.words);
            file.read_exact(&mut bytes[start..start + take])?;
            // The final block of a file is zero-padded (buffers are recycled).
            bytes[start + take..start + padded].fill(0);

            remaining -= take as u64;
            batch.spans.push(Span {
                file: file_idx,
                start,
                len: take,
                last: remaining == 0,
            });
            batch.blocks += padded / block_size;
            next_block += padded / block_size;

            if batch.blocks == batch_blocks {
                if out.send(Ok(batch)).is_err() {
                    return Ok(());
                }
            } else {
                current = Some(batch);
            }
        }
    }

    if let Some(batch) = current {
        let _ = out.send(Ok(batch));
    }
    Ok(())
}

/// Stage 2: the whole-file MD5s. Each is one serial dependency chain, so this
/// stage sets the pace of the pipeline and gets a thread of its own.
fn hash_stage(
    file_count: usize,
    input: mpsc::Receiver<Result<Batch>>,
    out: mpsc::SyncSender<Result<Batch>>,
) -> Vec<[u8; 16]> {
    let mut hashes = vec![md5(&[]); file_count];
    let mut hasher = Md5::new();

    for message in input {
        let batch = match message {
            Ok(batch) => batch,
            Err(e) => {
                let _ = out.send(Err(e));
                break;
            }
        };
        let bytes: &[u8] = bytemuck::cast_slice(&batch.words);
        for span in &batch.spans {
            hasher.update(&bytes[span.start..span.start + span.len]);
            if span.last {
                hashes[span.file] = std::mem::take(&mut hasher).finalize();
            }
        }
        if out.send(Ok(batch)).is_err() {
            break;
        }
    }
    hashes
}

/// MD5 + CRC32 of every block in `bytes`, computed across the thread pool with
/// several blocks interleaved per core.
fn hash_blocks(bytes: &[u8], block_size: usize) -> Vec<SliceChecksum> {
    bytes
        .par_chunks(block_size * BLOCK_GROUP)
        .flat_map_iter(|group| {
            let mut sums = Vec::with_capacity(BLOCK_GROUP);
            block_checksums(group, block_size, &mut sums);
            sums.into_iter()
                .map(|(md5, crc32)| SliceChecksum { md5, crc32 })
        })
        .collect()
}

/// Read every input exactly once, producing file hashes, block checksums and
/// recovery data concurrently.
///
/// ```text
/// reader thread ──► file-MD5 thread ──► this thread + rayon pool
///   sequential I/O    serial chain        block MD5/CRC32 ∥ Reed-Solomon
/// ```
///
/// Batches are owned buffers handed from stage to stage and recycled, so the
/// stages overlap in time without sharing mutable state.
fn streaming_pass(
    files: &[InputFile],
    block_size: usize,
    total_blocks: usize,
    encoder: &mut RecoveryEncoder,
    progress: Option<&crate::ProgressCallback>,
) -> Result<PassResult> {
    let total = total_blocks as u64;
    if let Some(cb) = progress {
        cb(crate::Par2Operation::Repairing, 0, total);
    }
    if total_blocks == 0 {
        return Ok(PassResult {
            file_hashes: vec![md5(&[]); files.len()],
            checksums: Vec::new(),
        });
    }

    let batch_blocks = encoder.batch_blocks().min(total_blocks);
    // One buffer per stage is enough for all three to run at once.
    let buffers = total_blocks.div_ceil(batch_blocks).min(3);

    let (free_tx, free_rx) = mpsc::channel::<Batch>();
    for _ in 0..buffers {
        let batch = Batch {
            words: vec![0u16; batch_blocks * block_size / 2],
            blocks: 0,
            first_block: 0,
            spans: Vec::new(),
        };
        free_tx.send(batch).expect("receiver is alive");
    }
    let (read_tx, read_rx) = mpsc::sync_channel::<Result<Batch>>(1);
    let (hash_tx, hash_rx) = mpsc::sync_channel::<Result<Batch>>(1);

    // The reader and the file-MD5 thread run alongside the pool. On machines
    // with many cores the MD5 chain paces the whole pass, so the pool leaves two
    // cores free for them rather than competing with the one thread that cannot
    // be parallelised. With few cores the Reed-Solomon work dominates instead
    // and those two threads are mostly idle, so the pool keeps (nearly) all cores.
    let cpus = crate::repair::get_effective_cpus();
    let workers = cpus.saturating_sub(2).max((cpus * 3).div_ceil(4)).max(1);
    // If a dedicated pool cannot be started the global one still works.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .ok();

    std::thread::scope(|scope| {
        scope.spawn(move || {
            if let Err(e) = read_stage(files, block_size, batch_blocks, &free_rx, &read_tx) {
                let _ = read_tx.send(Err(e));
            }
        });
        let hasher = scope.spawn(move || hash_stage(files.len(), read_rx, hash_tx));

        let mut checksums = Vec::with_capacity(total_blocks);
        let mut failure = None;
        // Dropping `hash_rx` (when this loop ends) and `free_tx` unblocks the
        // other stages on every path, including errors.
        for message in hash_rx {
            let batch = match message {
                Ok(batch) => batch,
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            };

            let words = &batch.words[..batch.blocks * block_size / 2];
            let bytes: &[u8] = bytemuck::cast_slice(words);
            let mut process = || {
                rayon::join(
                    || hash_blocks(bytes, block_size),
                    || encoder.encode_batch(batch.first_block, words),
                )
            };
            let (sums, ()) = match &pool {
                Some(pool) => pool.install(process),
                None => process(),
            };
            checksums.extend(sums);

            if let Some(cb) = progress {
                let done = batch.first_block as u64;
                for i in 1..=batch.blocks as u64 {
                    cb(crate::Par2Operation::Repairing, done + i, total);
                }
            }
            let _ = free_tx.send(batch);
        }
        drop(free_tx);

        let file_hashes = hasher
            .join()
            .map_err(|_| Par2Error::RepairFailed("File hashing thread panicked".to_string()))?;
        if let Some(e) = failure {
            return Err(e);
        }
        if checksums.len() != total_blocks {
            return Err(Par2Error::RepairFailed(format!(
                "Read {} data blocks but expected {}",
                checksums.len(),
                total_blocks
            )));
        }
        Ok(PassResult {
            file_hashes,
            checksums,
        })
    })
}

/// PAR2 file creator
pub struct Par2Creator {
    input_files: Vec<PathBuf>,
    output_path: PathBuf,
    block_size: Option<u64>,
    redundancy_percent: f32,
    volume_scheme: VolumeScheme,
    progress_callback: Option<crate::ProgressCallback>,
    message_callback: Option<crate::MessageCallback>,
}

impl Par2Creator {
    /// Create a new PAR2 creator for the given input files
    ///
    /// Defaults:
    /// - 5% redundancy (standard default)
    /// - Automatic block size (2000-4000 blocks target)
    /// - Exponential volume scheme
    /// - Output path derived from first input file
    pub fn new(input_files: Vec<PathBuf>) -> Result<Self> {
        if input_files.is_empty() {
            return Err(Par2Error::InvalidFormat("No input files".to_string()));
        }

        // Validate that all input files exist
        for file in &input_files {
            if !file.exists() {
                return Err(Par2Error::InvalidFormat(format!(
                    "Input file does not exist: {}",
                    file.display()
                )));
            }
        }

        let output_path = input_files[0].with_extension("").with_extension("par2");

        Ok(Self {
            input_files,
            output_path,
            block_size: None,
            redundancy_percent: 5.0,
            volume_scheme: VolumeScheme::Exponential,
            progress_callback: None,
            message_callback: None,
        })
    }

    /// Set explicit block size (must be multiple of 4 and at least MIN_BLOCK_SIZE)
    pub fn with_block_size(mut self, size: u64) -> Result<Self> {
        const MIN_BLOCK_SIZE: u64 = 2048; // 2KB minimum

        if size == 0 {
            return Err(Par2Error::InvalidFormat(
                "Block size cannot be zero".to_string(),
            ));
        }
        if size > (usize::MAX as u64) {
            return Err(Par2Error::InvalidFormat(
                "Block size exceeds platform limits".to_string(),
            ));
        }
        if size < MIN_BLOCK_SIZE {
            return Err(Par2Error::InvalidFormat(format!(
                "Block size must be at least {} bytes (got {})",
                MIN_BLOCK_SIZE, size
            )));
        }
        if !size.is_multiple_of(4) {
            return Err(Par2Error::InvalidFormat(
                "Block size must be multiple of 4".to_string(),
            ));
        }
        self.block_size = Some(size);
        Ok(self)
    }

    /// Set redundancy percentage (default: 5.0)
    ///
    /// Must be a finite, non-negative value (e.g., 0.0 for verification-only,
    /// 5.0 for 5% redundancy, 100.0 for full redundancy).
    pub fn with_redundancy(mut self, percent: f32) -> Result<Self> {
        if percent.is_nan() || percent.is_infinite() {
            return Err(Par2Error::InvalidFormat(
                "Redundancy percentage must be a finite number".to_string(),
            ));
        }
        if percent < 0.0 {
            return Err(Par2Error::InvalidFormat(format!(
                "Redundancy percentage cannot be negative (got {})",
                percent
            )));
        }
        self.redundancy_percent = percent;
        Ok(self)
    }

    /// Set output path (default: first_file.par2)
    pub fn with_output_path(mut self, path: PathBuf) -> Self {
        self.output_path = path;
        self
    }

    /// Set volume splitting scheme
    pub fn with_volume_scheme(mut self, scheme: VolumeScheme) -> Self {
        self.volume_scheme = scheme;
        self
    }

    /// Set progress callback for creation progress
    ///
    /// The callback receives (operation, current, total) where operation is
    /// `Par2Operation::Loading` during hashing and `Par2Operation::Repairing` during encoding.
    pub fn with_progress_callback(mut self, callback: crate::ProgressCallback) -> Self {
        self.progress_callback = Some(callback);
        self
    }

    /// Set message callback for status messages during creation
    pub fn with_message_callback(mut self, callback: crate::MessageCallback) -> Self {
        self.message_callback = Some(callback);
        self
    }

    /// Create PAR2 files using streaming (memory-efficient)
    pub fn create(&self) -> Result<Vec<PathBuf>> {
        const MAX_BLOCKS: usize = 65_535;

        tracing::info!(
            input_files = self.input_files.len(),
            redundancy = self.redundancy_percent,
            "Creating PAR2 files (streaming mode)"
        );

        // Step 1: Cheap pre-pass. The PAR2 File ID depends only on the first
        // 16 KiB, the length and the name, so the canonical block numbering can
        // be fixed before any bulk data is read.
        let mut files = scan_inputs(&self.input_files)?;
        let total_size: u64 = files.iter().map(|f| f.length).sum();

        // Establish the canonical PAR2 input-block ordering BEFORE numbering any
        // blocks. par2cmdline numbers input blocks in File ID order, comparing the
        // 16-byte File ID as a LITTLE-ENDIAN value (byte 15 first). We must use the
        // same order for (a) block numbering -> Reed-Solomon constant assignment and
        // (b) the Main packet File ID list, so that our own output round-trips and
        // is interoperable with par2cmdline. Sorting here keeps the creator
        // self-consistent regardless of the order files were supplied in.
        files.sort_by(|a, b| crate::parser::cmp_file_id_par2(&a.file_id, &b.file_id));

        let block_size = self
            .block_size
            .unwrap_or_else(|| calculate_block_size(total_size));
        if block_size == 0 {
            return Err(Par2Error::InvalidFormat(
                "Block size cannot be zero".to_string(),
            ));
        }
        if block_size > (usize::MAX as u64) {
            return Err(Par2Error::InvalidFormat(
                "Block size exceeds platform limits".to_string(),
            ));
        }
        tracing::info!(block_size, total_size, "Calculated block size");

        // Count total blocks across all files
        let mut num_data_blocks = 0usize;
        let mut file_block_counts = Vec::new();
        for meta in &files {
            let blocks_u64 = meta.length.div_ceil(block_size);
            let blocks = usize::try_from(blocks_u64).map_err(|_| {
                Par2Error::InvalidFormat(format!("File requires too many blocks: {}", meta.name))
            })?;
            file_block_counts.push(blocks);
            num_data_blocks = num_data_blocks
                .checked_add(blocks)
                .ok_or_else(|| Par2Error::InvalidFormat("Too many total blocks".to_string()))?;
        }
        if num_data_blocks > MAX_BLOCKS {
            return Err(Par2Error::InvalidFormat(format!(
                "Total data blocks ({}) exceed GF(2^16) limit ({})",
                num_data_blocks, MAX_BLOCKS
            )));
        }

        // Step 2: Calculate number of recovery blocks
        let data_bytes = (num_data_blocks as u64)
            .checked_mul(block_size)
            .ok_or_else(|| Par2Error::InvalidFormat("Data size overflow".to_string()))?;
        let recovery_bytes =
            ((data_bytes as f64) * (self.redundancy_percent as f64 / 100.0)) as u64;
        let num_recovery_blocks_u64 = recovery_bytes.div_ceil(block_size);
        let num_recovery_blocks = usize::try_from(num_recovery_blocks_u64)
            .map_err(|_| Par2Error::InvalidFormat("Too many recovery blocks".to_string()))?;
        if num_recovery_blocks > MAX_BLOCKS {
            return Err(Par2Error::InvalidFormat(format!(
                "Recovery blocks ({}) exceed GF(2^16) limit ({})",
                num_recovery_blocks, MAX_BLOCKS
            )));
        }
        if num_data_blocks
            .checked_add(num_recovery_blocks)
            .ok_or_else(|| Par2Error::InvalidFormat("Block count overflow".to_string()))?
            > MAX_BLOCKS
        {
            return Err(Par2Error::InvalidFormat(format!(
                "Total blocks (data + recovery) exceed GF(2^16) limit ({})",
                MAX_BLOCKS
            )));
        }

        tracing::info!(
            data_blocks = num_data_blocks,
            recovery_blocks = num_recovery_blocks,
            recovery_bytes,
            "Calculated block counts"
        );

        // Step 3: One streaming pass over the data. File hashes, block
        // checksums and recovery blocks are all produced from the same read.
        let rs = Par2ReedSolomon::new(num_data_blocks, num_recovery_blocks);
        let mut encoder = RecoveryEncoder::new(&rs, num_recovery_blocks, block_size as usize)
            .map_err(|e| Par2Error::RepairFailed(format!("Failed to create encoder: {}", e)))?;

        tracing::info!("Hashing and encoding input data");
        let pass = streaming_pass(
            &files,
            block_size as usize,
            num_data_blocks,
            &mut encoder,
            self.progress_callback.as_ref(),
        )?;

        // Step 4: Assemble per-file metadata from the pass results.
        let mut file_infos = Vec::with_capacity(files.len());
        let mut slice_checksums_map = std::collections::HashMap::new();
        let mut checksums = pass.checksums.into_iter();
        for ((input, &blocks), full_hash) in
            files.iter().zip(&file_block_counts).zip(pass.file_hashes)
        {
            file_infos.push(FileInfo {
                file_id: input.file_id,
                hash: full_hash,
                hash_16k: input.hash_16k,
                length: input.length,
                name: input.name.clone(),
            });
            let block_checksums: Vec<SliceChecksum> = checksums.by_ref().take(blocks).collect();
            slice_checksums_map.insert(input.file_id, block_checksums);
        }

        // Step 5: Finalize encoding and get recovery blocks
        tracing::info!("Finalizing recovery blocks");
        let recovery_result = encoder.finalize();

        // Step 6: Build main packet body and compute recovery set ID.
        // Use the SAME canonical Main packet body builder that write_main_packet
        // uses, so the recovery_set_id (MD5 of the body) matches the bytes actually
        // written, and the File ID ordering is the canonical par2cmdline order.
        let file_ids: Vec<FileHash> = file_infos.iter().map(|f| f.file_id).collect();
        let main_body = writer::build_main_packet_body(block_size, &file_ids)?;
        let recovery_set_id = compute_recovery_set_id(&main_body);

        // Step 7: Split recovery blocks into volumes
        let mut volumes =
            split_into_volumes(recovery_result, self.volume_scheme, &self.output_path)?;

        // For Single scheme, put all recovery blocks in the main file
        // For other schemes, create a separate main .par2 index file
        if matches!(self.volume_scheme, VolumeScheme::Single) {
            // Single scheme: put everything in the main file
            volumes[0].path = self.output_path.clone();
        } else {
            // Multiple volumes: create a main .par2 index file (with just metadata, no recovery data)
            let main_volume = VolumeInfo {
                path: self.output_path.clone(),
                exponent_start: 0,
                exponent_end: 0,
                recovery_blocks: vec![],
            };
            volumes.insert(0, main_volume);
        }

        tracing::info!(volumes = volumes.len(), "Split into volumes");

        // Step 8: Write volumes. Every volume starts with the same metadata
        // packets, so they are serialized once; the volumes themselves are
        // independent files and are written (and their packets hashed) in parallel.
        let mut common = Vec::new();
        writer::write_creator_packet(
            &mut common,
            &recovery_set_id,
            "par2-rs v0.1.0 https://github.com/zephleggett/par2-rs",
        )?;
        writer::write_main_packet(&mut common, &recovery_set_id, block_size, &file_ids)?;
        for file_info in &file_infos {
            writer::write_file_desc_packet(&mut common, &recovery_set_id, file_info)?;
        }
        for file_info in &file_infos {
            if let Some(checksums) = slice_checksums_map.get(&file_info.file_id) {
                writer::write_ifsc_packet(
                    &mut common,
                    &recovery_set_id,
                    &file_info.file_id,
                    checksums,
                )?;
            }
        }

        let created_files = volumes
            .par_iter()
            .map(|volume| -> Result<PathBuf> {
                tracing::info!(
                    path = ?volume.path,
                    blocks = volume.recovery_blocks.len(),
                    "Writing volume"
                );

                let mut file = File::create(&volume.path)?;
                file.write_all(&common)?;
                for recovery_block in &volume.recovery_blocks {
                    writer::write_recovery_slice_packet(
                        &mut file,
                        &recovery_set_id,
                        recovery_block,
                    )?;
                }
                file.flush()?;
                Ok(volume.path.clone())
            })
            .collect::<Result<Vec<_>>>()?;

        tracing::info!(files = created_files.len(), "PAR2 creation complete");

        Ok(created_files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_calculate_block_size() {
        assert_eq!(calculate_block_size(0), 2048);
        assert_eq!(calculate_block_size(1_000_000), 2048); // 1MB -> 2KB min
        assert_eq!(calculate_block_size(10_000_000), 5000); // 10MB -> 5KB
        assert_eq!(calculate_block_size(1_000_000_000), 500_000); // 1GB -> 500KB

        // Verify all results are multiples of 4 and stay within GF(2^16) block limit
        for size in [0, 1000, 1_000_000, 100_000_000, 10_000_000_000u64] {
            let block_size = calculate_block_size(size);
            assert_eq!(block_size % 4, 0, "Block size must be multiple of 4");
            assert!(block_size >= 2048, "Block size must be at least 2KB");
            // For normal sizes (<=260GB), block size should be at most 4MB
            // For very large data sets, block sizes can exceed 4MB to stay within GF(2^16) limits
            if size <= 260_000_000_000 {
                assert!(
                    block_size <= 4 * 1024 * 1024,
                    "Block size should be at most 4MB for data size {}, got {}",
                    size,
                    block_size
                );
            }
            // Always verify we stay within GF(2^16) block count limit
            if size > 0 {
                let num_blocks = size.div_ceil(block_size);
                assert!(
                    num_blocks <= 65_535,
                    "Block count {} exceeds GF(2^16) limit for data size {} with block size {}",
                    num_blocks,
                    size,
                    block_size
                );
            }
        }

        // Test very large data sets that require block sizes > 4MB
        let huge_size = 500_000_000_000u64; // 500GB
        let block_size = calculate_block_size(huge_size);
        assert_eq!(block_size % 4, 0, "Block size must be multiple of 4");
        assert!(block_size >= 2048, "Block size must be at least 2KB");
        let num_blocks = huge_size.div_ceil(block_size);
        assert!(
            num_blocks <= 65_535,
            "500GB should produce at most 65535 blocks, got {}",
            num_blocks
        );
    }

    #[test]
    fn test_creator_new_empty_files() {
        let result = Par2Creator::new(vec![]);
        assert!(result.is_err(), "Should fail with empty file list");
    }

    #[test]
    fn test_creator_invalid_block_size() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("test.bin");
        File::create(&file_path).unwrap();

        let creator = Par2Creator::new(vec![file_path]).unwrap();
        let result = creator.with_block_size(2047); // Not multiple of 4

        assert!(result.is_err(), "Should fail with invalid block size");
    }
}
