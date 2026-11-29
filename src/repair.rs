//! Parallel PAR2 file repair using Reed-Solomon reconstruction
//!
//! Repair never modifies the protected files in place: every damaged file is
//! rebuilt as a sibling `<name>.par2tmp`, verified against the PAR2 checksums,
//! and only then renamed over the original.
//!
//! A decode matrix (every available block -> every missing block) is computed
//! once, and whole blocks are pushed through the same cache-tiled matrix
//! engine the encoder uses ([`crate::matrix`]), reading the next batch of
//! source blocks while the current one is processed.
//!
//! Source blocks are read with positioned reads, so all workers share one set
//! of file handles.
//!
//! # Related Modules
//!
//! - [`crate::verify`]: Identifies damaged blocks before repair
//! - [`crate::par2_rs`]: Reed-Solomon codec implementation
//! - [`crate::galois`]: GF(2^16) arithmetic for reconstruction

use super::parser::{FileHash, Par2File};
use super::verify::VerificationResult;
use super::{MessageCallback, MessageLevel, Par2Operation, ProgressCallback};
use crate::error::{Par2Error, Result};
use crate::par2_rs::Par2ReedSolomon;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;
use std::sync::Once;

static RAYON_INIT: Once = Once::new();
const MAX_BLOCKS: usize = 65_535;

/// Suffix used for sibling temp files during repair. Reconstruction writes here
/// first; only after the full result is computed and verified do we atomically
/// rename temp -> final, so a cancellation or crash never corrupts originals.
const TMP_SUFFIX: &str = ".par2tmp";

/// Returns `true` if a cancellation flag is set.
#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false)
}

/// Build the sibling temp path for a final output path: `<final>.par2tmp`.
fn temp_path_for(final_path: &Path) -> PathBuf {
    let mut s = final_path.as_os_str().to_os_string();
    s.push(TMP_SUFFIX);
    PathBuf::from(s)
}

/// Best-effort cleanup: remove any temp files left behind on abort/error.
fn cleanup_temp_files(temp_paths: &[PathBuf]) {
    for p in temp_paths {
        if let Err(e) = std::fs::remove_file(p) {
            if e.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(path = %p.display(), error = %e, "Failed to remove temp file");
            }
        }
    }
}

/// Copy up to `target_len` bytes of `original_path` into `tmp_file` starting at
/// offset 0. This seeds a damaged-file temp with its surviving (good) blocks;
/// reconstruction later overwrites only the damaged block ranges. The temp file
/// must already be sized to the final target length (so any region beyond the
/// original's length stays zero-filled).
fn copy_original_into_temp(
    original_path: &Path,
    tmp_file: &mut File,
    target_len: u64,
) -> Result<()> {
    use std::io::{BufReader, Read};

    let original = File::open(original_path)?;
    let original_len = original.metadata()?.len();
    let to_copy = original_len.min(target_len);

    tmp_file.seek(SeekFrom::Start(0))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, original);
    let mut buffer = vec![0u8; 1024 * 1024];
    let mut copied = 0u64;
    while copied < to_copy {
        let want = ((to_copy - copied) as usize).min(buffer.len());
        let read_now = reader.read(&mut buffer[..want])?;
        if read_now == 0 {
            break;
        }
        tmp_file.write_all(&buffer[..read_now])?;
        copied += read_now as u64;
    }
    Ok(())
}

/// Create `<final>.par2tmp` holding the original's bytes, sized to `target_len`.
///
/// The copy is delegated to [`std::fs::copy`], which uses the platform's
/// in-kernel fast path: an O(1) copy-on-write clone on APFS, `copy_file_range`
/// (reflink where supported) on Linux, `CopyFileEx` on Windows. Reconstruction
/// only rewrites the damaged blocks, so on a cloning filesystem the bulk of a
/// large file is never physically copied. If that is not possible the bytes are
/// copied by hand as before.
///
/// The temp path is recorded in `created` before anything is written so every
/// failure path cleans it up. Returns the temp path and a read+write handle.
fn seed_temp_from_original(
    final_path: &Path,
    target_len: u64,
    created: &mut Vec<PathBuf>,
) -> Result<(PathBuf, File)> {
    let tmp = temp_path_for(final_path);
    created.push(tmp.clone());

    // A stale temp from an earlier aborted run would defeat the clone fast path.
    if let Err(e) = std::fs::remove_file(&tmp) {
        if e.kind() != std::io::ErrorKind::NotFound {
            return Err(e.into());
        }
    }

    // `fs::copy` carries permission bits over; a read-only original would leave
    // a temp we cannot write, so that case takes the manual path.
    let writable = !std::fs::metadata(final_path)?.permissions().readonly();
    let fast_copied = writable && std::fs::copy(final_path, &tmp).is_ok();

    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(!fast_copied)
        .open(&tmp)?;
    file.set_len(target_len)?;
    if !fast_copied {
        copy_original_into_temp(final_path, &mut file, target_len)?;
    }
    Ok((tmp, file))
}

/// Initialize rayon thread pool with container-aware CPU count
fn init_rayon_pool() {
    RAYON_INIT.call_once(|| {
        let cpus = get_effective_cpus_internal();
        if let Err(e) = rayon::ThreadPoolBuilder::new()
            .num_threads(cpus)
            .build_global()
        {
            // Pool already initialized, that's fine
            tracing::debug!("Rayon pool already initialized: {}", e);
        } else {
            tracing::debug!(cpus, "Initialized rayon thread pool");
        }
    });
}

/// Get effective CPU count, accounting for container limits (cgroups)
/// This is important for CI runners where available_parallelism() returns host CPUs
pub(crate) fn get_effective_cpus() -> usize {
    init_rayon_pool();
    get_effective_cpus_internal()
}

fn get_effective_cpus_internal() -> usize {
    // First try cgroups v2 (modern containers)
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/sys/fs/cgroup/cpu.max") {
            let parts: Vec<&str> = content.split_whitespace().collect();
            if parts.len() >= 2 {
                if let (Ok(quota), Ok(period)) = (parts[0].parse::<i64>(), parts[1].parse::<i64>())
                {
                    if quota > 0 && period > 0 {
                        let cpus = ((quota as f64) / (period as f64)).ceil() as usize;
                        if cpus > 0 {
                            tracing::debug!(quota, period, cpus, "Detected cgroups v2 CPU limit");
                            return cpus.max(1);
                        }
                    }
                }
            }
        }

        // Try cgroups v1 (older containers)
        if let (Ok(quota), Ok(period)) = (
            std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
            std::fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
        ) {
            if let (Ok(quota), Ok(period)) =
                (quota.trim().parse::<i64>(), period.trim().parse::<i64>())
            {
                if quota > 0 && period > 0 {
                    let cpus = ((quota as f64) / (period as f64)).ceil() as usize;
                    if cpus > 0 {
                        tracing::debug!(quota, period, cpus, "Detected cgroups v1 CPU limit");
                        return cpus.max(1);
                    }
                }
            }
        }
    }

    // Fall back to standard detection
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Everything needed to read any data or recovery block.
struct BlockReader<'a> {
    block_size: usize,
    total_blocks: usize,
    block_to_file: &'a HashMap<usize, (FileHash, usize)>,
    input_files: &'a HashMap<FileHash, File>,
    recovery_blocks: &'a [crate::parser::RecoveryBlock],
    recovery_file_handles: &'a HashMap<PathBuf, File>,
}

impl BlockReader<'_> {
    /// Fill `buf` with block `block_idx`, zero-padding past the end of the
    /// stored data. Positioned reads need no shared file cursor, so every
    /// worker reads through the same handles.
    fn read_into(&self, block_idx: usize, buf: &mut [u8]) -> std::result::Result<(), String> {
        let stored = if block_idx < self.total_blocks {
            let &(file_id, block_in_file) = self
                .block_to_file
                .get(&block_idx)
                .ok_or_else(|| format!("Block {} not found in block_to_file map", block_idx))?;
            let file = self
                .input_files
                .get(&file_id)
                .ok_or_else(|| "Input file handle not found".to_string())?;
            let position = (block_in_file as u64) * (self.block_size as u64);
            crate::verify::read_full_at(file, buf, position)
                .map_err(|err| format!("Read failed: {}", err))?
        } else {
            let rec_idx = block_idx - self.total_blocks;
            let rec_block = self
                .recovery_blocks
                .get(rec_idx)
                .ok_or_else(|| format!("Recovery block {} out of range", rec_idx))?;
            let available = buf.len().min(rec_block.data_length as usize);
            match (
                &rec_block.data,
                self.recovery_file_handles.get(&rec_block.file_path),
            ) {
                (Some(data), _) => {
                    let stored = data.len().min(buf.len());
                    buf[..stored].copy_from_slice(&data[..stored]);
                    stored
                }
                (None, Some(file)) => {
                    crate::verify::read_full_at(file, &mut buf[..available], rec_block.data_offset)
                        .map_err(|err| format!("Recovery read failed: {}", err))?
                }
                (None, None) => {
                    let block = rec_block
                        .read_chunk(0, buf.len())
                        .map_err(|err| format!("Recovery block read failed: {}", err))?;
                    buf[..block.len()].copy_from_slice(&block);
                    block.len()
                }
            }
        };
        buf[stored..].fill(0);
        Ok(())
    }
}

/// Reconstruct every damaged block in full, in the order of the decode
/// matrix's rows.
///
/// Decoding is a matrix-times-blocks product, exactly like encoding, so it
/// runs on the same engine: whole source blocks are read a batch at a time
/// (in parallel, with large positioned reads) and folded into every output.
/// `on_progress` receives the number of source blocks consumed so far.
fn reconstruct_blocks(
    reader: &BlockReader<'_>,
    plan: &crate::par2_rs::DecodeMatrix,
    damaged_blocks: usize,
    sources: &[usize],
    cancel: Option<&AtomicBool>,
    on_progress: impl Fn(u64),
) -> Result<Vec<Vec<u8>>> {
    let block_size = reader.block_size;
    let batch = crate::matrix::batch_blocks(block_size)
        .min(sources.len())
        .max(1);
    let mut outputs: Vec<Vec<u8>> = (0..damaged_blocks).map(|_| vec![0u8; block_size]).collect();

    let read_batch = |blocks: &[usize], buffer: &mut [u8]| -> Result<()> {
        buffer[..blocks.len() * block_size]
            .par_chunks_mut(block_size)
            .zip(blocks.par_iter())
            .try_for_each(|(slot, &block)| reader.read_into(block, slot))
            .map_err(|e| Par2Error::RepairFailed(format!("Reading source blocks failed: {}", e)))
    };

    // Two buffers: while one batch is being folded into the outputs, the next
    // one is already being read.
    let mut current = vec![0u8; batch * block_size];
    let mut upcoming = vec![
        0u8;
        if sources.len() > batch {
            batch * block_size
        } else {
            0
        }
    ];
    let mut rounds = sources.chunks(batch).peekable();
    if let Some(first) = rounds.peek() {
        read_batch(first, &mut current)?;
    }

    let mut done = 0usize;
    while let Some(blocks) = rounds.next() {
        if is_cancelled(cancel) {
            return Err(Par2Error::Cancelled);
        }
        let batch_sources: Vec<&[u8]> = current[..blocks.len() * block_size]
            .chunks_exact(block_size)
            .collect();
        let coeffs = plan.columns(done, blocks.len());
        let next = rounds.peek().copied();
        let ((), next_read) = rayon::join(
            || crate::matrix::muladd_matrix(&mut outputs, &batch_sources, &coeffs),
            || next.map_or(Ok(()), |blocks| read_batch(blocks, &mut upcoming)),
        );
        next_read?;
        std::mem::swap(&mut current, &mut upcoming);

        done += blocks.len();
        on_progress(done as u64);
    }
    Ok(outputs)
}

/// Parallel repair with message callback
///
/// # Cancellation and temp-file safety
///
/// Reconstructed data is written to sibling `<final>.par2tmp` files; the real
/// output files are never mutated until the full reconstruction has been
/// computed. If `cancel` is set (or any error occurs) before the final rename
/// step, all temp files are deleted and every original byte is left untouched,
/// returning [`Par2Error::Cancelled`]. On success, each temp file is atomically
/// renamed over its final path.
#[allow(clippy::too_many_arguments)]
pub fn repair_files_with_messages(
    par2_data: &Par2File,
    verification_result: &VerificationResult,
    base_path: &Path,
    progress_callback: Option<ProgressCallback>,
    message_callback: Option<MessageCallback>,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    if par2_data.block_size == 0 {
        return Err(Par2Error::InvalidFormat(
            "Invalid PAR2 data: block size is zero".to_string(),
        ));
    }
    if !par2_data.block_size.is_multiple_of(4) || !par2_data.block_size.is_multiple_of(2) {
        return Err(Par2Error::InvalidFormat(
            "Invalid PAR2 data: block size not aligned".to_string(),
        ));
    }
    if par2_data.block_size > (usize::MAX as u64) {
        return Err(Par2Error::InvalidFormat(
            "Invalid PAR2 data: block size exceeds platform limits".to_string(),
        ));
    }
    let block_size = par2_data.block_size as usize;
    let file_map = &par2_data.files;

    // Build file_id -> (start_block, num_blocks) map
    let mut total_blocks = 0usize;
    let mut file_block_map: HashMap<FileHash, (usize, usize)> = HashMap::new();

    for file_info in &par2_data.files_in_order {
        let num_blocks_u64 = file_info.length.div_ceil(par2_data.block_size);
        let num_blocks = usize::try_from(num_blocks_u64).map_err(|_| {
            Par2Error::InvalidFormat(format!("File requires too many blocks: {}", file_info.name))
        })?;
        file_block_map.insert(file_info.file_id, (total_blocks, num_blocks));
        total_blocks = total_blocks
            .checked_add(num_blocks)
            .ok_or_else(|| Par2Error::InvalidFormat("Too many total blocks".to_string()))?;
    }
    if total_blocks > MAX_BLOCKS {
        return Err(Par2Error::InvalidFormat(format!(
            "Total data blocks ({}) exceed GF(2^16) limit ({})",
            total_blocks, MAX_BLOCKS
        )));
    }
    let total_recovery_count = par2_data.recovery_blocks.len();
    if total_recovery_count > MAX_BLOCKS {
        return Err(Par2Error::InvalidFormat(format!(
            "Recovery blocks ({}) exceed GF(2^16) limit ({})",
            total_recovery_count, MAX_BLOCKS
        )));
    }
    if total_blocks
        .checked_add(total_recovery_count)
        .ok_or_else(|| Par2Error::InvalidFormat("Block count overflow".to_string()))?
        > MAX_BLOCKS
    {
        return Err(Par2Error::InvalidFormat(format!(
            "Total blocks (data + recovery) exceed GF(2^16) limit ({})",
            MAX_BLOCKS
        )));
    }

    // Identify damaged blocks
    let mut damaged_block_indices: Vec<usize> = Vec::new();

    for file_id in &verification_result.missing_files {
        if let Some(&(start_block, num_blocks)) = file_block_map.get(file_id) {
            for block_idx in 0..num_blocks {
                damaged_block_indices.push(start_block + block_idx);
            }
        }
    }

    for file_id in &verification_result.damaged_files {
        if let Some(block_damage) = verification_result.block_damages.get(file_id) {
            if let Some(&(start_block, _num_blocks)) = file_block_map.get(file_id) {
                for &block_idx in &block_damage.damaged_block_indices {
                    damaged_block_indices.push(start_block + block_idx);
                }
            }
        } else if let Some(&(start_block, num_blocks)) = file_block_map.get(file_id) {
            for block_idx in 0..num_blocks {
                damaged_block_indices.push(start_block + block_idx);
            }
        }
    }

    if damaged_block_indices.is_empty() {
        return Ok(());
    }

    if damaged_block_indices.len() > par2_data.recovery_blocks.len() {
        return Err(Par2Error::InsufficientRecovery {
            needed: damaged_block_indices.len(),
            available: par2_data.recovery_blocks.len(),
        });
    }

    if let Some(ref msg_cb) = message_callback {
        msg_cb(
            MessageLevel::Info,
            &format!("Repairing {} damaged blocks", damaged_block_indices.len()),
        );
    }
    tracing::info!(
        damaged_blocks = damaged_block_indices.len(),
        total_blocks,
        "Starting parallel repair"
    );

    // Sort recovery blocks by exponent
    let mut recovery_indices: Vec<usize> = (0..par2_data.recovery_blocks.len()).collect();
    recovery_indices.sort_by_key(|&i| par2_data.recovery_blocks[i].exponent);

    // Only use as many recovery blocks as we have damaged blocks
    let num_recovery_needed = damaged_block_indices.len();
    let recovery_exponents: Vec<u32> = recovery_indices
        .iter()
        .take(num_recovery_needed)
        .map(|&i| par2_data.recovery_blocks[i].exponent)
        .collect();

    // Store metadata for recovery blocks we need (no data pre-loading!)
    // We'll read the data on-demand during reconstruction
    let recovery_blocks: Vec<crate::parser::RecoveryBlock> = recovery_indices
        .iter()
        .take(num_recovery_needed)
        .map(|&idx| par2_data.recovery_blocks[idx].clone())
        .collect();

    // Pre-open file handles for recovery blocks (eliminates 20K+ file opens during repair)
    // Group recovery blocks by file path and open one handle per unique file
    let mut recovery_file_handles: HashMap<PathBuf, File> = HashMap::new();
    for rec_block in recovery_blocks.iter() {
        if !rec_block.file_path.as_os_str().is_empty()
            && !recovery_file_handles.contains_key(&rec_block.file_path)
        {
            match OpenOptions::new().read(true).open(&rec_block.file_path) {
                Ok(file) => {
                    recovery_file_handles.insert(rec_block.file_path.clone(), file);
                }
                Err(e) => {
                    tracing::debug!(
                        path = ?rec_block.file_path,
                        error = %e,
                        "Failed to pre-open recovery file, will fall back to per-read open"
                    );
                }
            }
        }
    }
    tracing::debug!(
        num_handles = recovery_file_handles.len(),
        "Pre-opened recovery file handles"
    );

    // Create Reed-Solomon codec with full recovery count for proper matrix dimensions
    let rs = Par2ReedSolomon::new(total_blocks, total_recovery_count);

    // Also sizes the thread pool from container CPU limits.
    let num_cpus = get_effective_cpus();

    // Identify ALL good block indices
    // Reed-Solomon reconstruction needs ALL present blocks for correct math
    let damaged_set: std::collections::HashSet<usize> =
        damaged_block_indices.iter().copied().collect();
    let good_indices: Vec<usize> = (0..total_blocks)
        .filter(|idx| !damaged_set.contains(idx))
        .collect();

    tracing::debug!(
        good_blocks = good_indices.len(),
        damaged_blocks = damaged_block_indices.len(),
        recovery_blocks = num_recovery_needed,
        "Block allocation"
    );

    // Build reverse map: block_idx -> (file_id, block_in_file)
    let mut block_to_file: HashMap<usize, (FileHash, usize)> = HashMap::new();
    for (file_id, &(start_block, num_blocks)) in &file_block_map {
        for local_idx in 0..num_blocks {
            block_to_file.insert(start_block + local_idx, (*file_id, local_idx));
        }
    }

    // Build file paths map
    // Include both verified files AND damaged files (we need to read good blocks from damaged files!)
    let mut file_paths: HashMap<FileHash, PathBuf> = verification_result
        .verified_files
        .iter()
        .map(|(id, path)| (*id, path.clone()))
        .collect();

    // Add damaged files (they're on disk, just have some bad blocks)
    for file_id in &verification_result.damaged_files {
        if let Some(file_info) = file_map.get(file_id) {
            let file_path = base_path.join(&file_info.name);
            file_paths.insert(*file_id, file_path);
        }
    }

    // TEMP-FILE SAFETY: we never mutate the real output files during repair.
    // Reconstructed data is written into sibling `<final>.par2tmp` files. The
    // originals are only read (good blocks) during reconstruction, and are only
    // replaced via an atomic rename AFTER the whole reconstruction succeeds.
    //
    // `output_files`  -> write handles on the TEMP files (keyed by file_id)
    // `input_files`   -> read-only handles on the ORIGINAL files (for good blocks)
    // `temp_to_final` -> (temp_path, final_path) pairs for rename/cleanup
    let mut output_files: HashMap<FileHash, File> = HashMap::new();
    let mut input_files: HashMap<FileHash, File> = HashMap::new();
    let mut temp_to_final: HashMap<FileHash, (PathBuf, PathBuf)> = HashMap::new();

    // Helper to create a temp output file with a given length, with cleanup on error.
    // Returns a read+write handle positioned anywhere (callers seek/write_at).
    let open_temp =
        |final_path: &Path, length: u64, created: &mut Vec<PathBuf>| -> Result<(PathBuf, File)> {
            let tmp = temp_path_for(final_path);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp)?;
            // Recorded before sizing so a failure there still gets cleaned up.
            created.push(tmp.clone());
            file.set_len(length)?;
            Ok((tmp, file))
        };

    // Track every temp file we create so we can clean up on any failure.
    let mut created_temps: Vec<PathBuf> = Vec::new();

    let mut phase = std::time::Instant::now();
    // Log how long each phase took (debug level) and restart the clock.
    let mut lap = |name: &str| {
        tracing::debug!(
            phase = name,
            elapsed_secs = phase.elapsed().as_secs_f64(),
            "Repair phase"
        );
        phase = std::time::Instant::now();
    };

    // Wrap setup so we can clean up temp files on any early error.
    let setup_result: Result<()> = (|| {
        // Missing files: create a fresh temp of the target length (no original to copy).
        for file_id in &verification_result.missing_files {
            if let Some(file_info) = file_map.get(file_id) {
                let final_path = base_path.join(&file_info.name);
                let (tmp, file) = open_temp(&final_path, file_info.length, &mut created_temps)?;
                output_files.insert(*file_id, file);
                temp_to_final.insert(*file_id, (tmp, final_path));
                // No input handle: a missing file has no surviving blocks to read.
            }
        }

        // Damaged files: copy ALL surviving bytes from the original into the temp,
        // then reconstruction overwrites just the damaged block ranges. We read
        // good blocks from a read-only handle on the ORIGINAL (left untouched).
        for file_id in &verification_result.damaged_files {
            if let Some(file_info) = file_map.get(file_id) {
                let final_path = base_path.join(&file_info.name);

                // Read-only handle on the original for good-block reads during reconstruction.
                let original_ro = OpenOptions::new().read(true).open(&final_path)?;

                // Create the temp and seed it with the original's contents.
                let (tmp, tmp_file) =
                    seed_temp_from_original(&final_path, file_info.length, &mut created_temps)?;

                output_files.insert(*file_id, tmp_file);
                input_files.insert(*file_id, original_ro);
                temp_to_final.insert(*file_id, (tmp, final_path));
            }
        }
        Ok(())
    })();

    if let Err(e) = setup_result {
        cleanup_temp_files(&created_temps);
        return Err(e);
    }

    lap("seed temp files");

    // Abort early (after setup) if cancellation was requested. No originals
    // touched yet, only temp files exist -> safe to delete and bail.
    if is_cancelled(cancel) {
        cleanup_temp_files(&created_temps);
        return Err(Par2Error::Cancelled);
    }

    // For verified (good) files, open read-only handles on the ORIGINALS.
    for (file_id, path) in &file_paths {
        if !input_files.contains_key(file_id) {
            if let Ok(ro) = OpenOptions::new().read(true).open(path) {
                input_files.insert(*file_id, ro);
            }
        }
    }

    tracing::info!(
        num_cpus,
        damaged_blocks = damaged_block_indices.len(),
        recovery_blocks = recovery_blocks.len(),
        "Parallel repair configuration"
    );

    // The decode matrix depends only on which blocks are missing, so it is
    // computed once. Any failure from here on (temp files exist) cleans them up
    // and leaves the originals untouched.
    let plan = match rs.compute_decode_matrix(
        &damaged_block_indices,
        &good_indices,
        &recovery_exponents,
    ) {
        Ok(plan) => plan,
        Err(e) => {
            cleanup_temp_files(&created_temps);
            return Err(Par2Error::RepairFailed(format!(
                "Failed to compute transformation: {}",
                e
            )));
        }
    };

    lap("decode matrix");

    // Sources, in decode-matrix column order: every good data block, then the
    // recovery blocks in use (numbered after the data blocks).
    let sources: Vec<usize> = good_indices
        .iter()
        .copied()
        .chain(total_blocks..total_blocks + recovery_blocks.len())
        .collect();
    let total_sources = sources.len() as u64;
    if let Some(ref cb) = progress_callback {
        cb(Par2Operation::Repairing, 0, total_sources);
    }

    let reader = BlockReader {
        block_size,
        total_blocks,
        block_to_file: &block_to_file,
        input_files: &input_files,
        recovery_blocks: &recovery_blocks,
        recovery_file_handles: &recovery_file_handles,
    };
    // Reconstruction only reads the originals and fills memory, so an error or
    // a cancellation here leaves every original byte-identical.
    let outputs = match reconstruct_blocks(
        &reader,
        &plan,
        damaged_block_indices.len(),
        &sources,
        cancel,
        |done| {
            if let Some(ref cb) = progress_callback {
                cb(Par2Operation::Repairing, done, total_sources);
            }
        },
    ) {
        Ok(outputs) => outputs,
        Err(e) => {
            cleanup_temp_files(&created_temps);
            return Err(e);
        }
    };
    lap("reconstruct");

    // Write every reconstructed block into its TEMP file, clipped to the
    // file's length (the last block of a file is usually partial). Any error
    // cleans up the temp files and leaves the originals untouched.
    let write_phase: Result<()> = (|| {
        for (block_idx, data) in damaged_block_indices.iter().zip(&outputs) {
            let Some(&(file_id, block_in_file)) = block_to_file.get(block_idx) else {
                continue;
            };
            let (Some(file), Some(file_info)) =
                (output_files.get_mut(&file_id), file_map.get(&file_id))
            else {
                continue;
            };
            let offset = (block_in_file as u64) * (block_size as u64);
            let len = (data.len() as u64).min(file_info.length.saturating_sub(offset)) as usize;
            if len > 0 {
                file.seek(SeekFrom::Start(offset))?;
                file.write_all(&data[..len])?;
            }
        }
        for file in output_files.values_mut() {
            file.flush()?;
        }
        Ok(())
    })();
    drop(outputs);

    if let Err(e) = write_phase {
        cleanup_temp_files(&created_temps);
        return Err(e);
    }

    lap("write");

    // Final, last-chance cancellation check. Still safe: only temp files exist.
    if is_cancelled(cancel) {
        cleanup_temp_files(&created_temps);
        return Err(Par2Error::Cancelled);
    }

    // Drop write/read handles before verifying & renaming. Flushing happened in
    // the write phase, but dropping the write handles guarantees the data is
    // visible to fresh read handles and lets Windows rename the temp files.
    drop(output_files);
    drop(input_files);

    // PRE-RENAME VERIFICATION (critical correctness gate).
    //
    // Verify every reconstructed TEMP file against the PAR2 checksums BEFORE any
    // atomic rename. If reconstruction produced wrong bytes (as the historical
    // FileID-ordering bug did), we must NOT clobber the user's data. On any temp
    // file failing verification we delete all temps and return the standard
    // "verification failed" error, leaving every original byte-identical.
    let verify_phase: Result<()> = (|| {
        for (file_id, (tmp, final_path)) in temp_to_final.iter() {
            // Cancellation is still safe here: only temp files exist.
            if is_cancelled(cancel) {
                return Err(Par2Error::Cancelled);
            }
            let Some(file_info) = file_map.get(file_id) else {
                continue;
            };
            let slice_checksums = par2_data.slice_checksums.get(file_id).map(|v| v.as_slice());
            let ok = crate::verify::verify_reconstructed_file(
                tmp,
                file_info,
                slice_checksums,
                par2_data.block_size,
            )?;
            if !ok {
                tracing::error!(
                    tmp = %tmp.display(),
                    final_path = %final_path.display(),
                    "Reconstructed temp file failed verification; refusing to commit"
                );
                return Err(Par2Error::RepairFailed(
                    "Repair completed but verification failed - files may still be damaged"
                        .to_string(),
                ));
            }
        }
        Ok(())
    })();

    if let Err(e) = verify_phase {
        cleanup_temp_files(&created_temps);
        return Err(e);
    }

    lap("verify temp files");

    // COMMIT: reconstruction fully computed and VERIFIED in temp files. Atomically
    // rename each temp over its final path. From here on the originals are replaced
    // one-by-one; this is the only point at which user data is modified, and only
    // with data that has already passed checksum verification.

    let mut commit_err: Option<Par2Error> = None;
    let mut remaining_temps: Vec<PathBuf> = Vec::new();
    for (tmp, final_path) in temp_to_final.values() {
        if commit_err.is_some() {
            remaining_temps.push(tmp.clone());
            continue;
        }
        if let Err(e) = std::fs::rename(tmp, final_path) {
            tracing::error!(
                tmp = %tmp.display(),
                final_path = %final_path.display(),
                error = %e,
                "Failed to rename temp file into place"
            );
            commit_err = Some(Par2Error::Io(e));
            remaining_temps.push(tmp.clone());
        }
    }
    if let Some(e) = commit_err {
        // Best-effort: remove temp files that were not renamed.
        cleanup_temp_files(&remaining_temps);
        return Err(e);
    }

    lap("commit");

    tracing::info!(
        repaired_blocks = damaged_block_indices.len(),
        "Parallel repair complete"
    );

    if let Some(ref cb) = progress_callback {
        cb(Par2Operation::Repairing, total_sources, total_sources);
    }

    Ok(())
}
