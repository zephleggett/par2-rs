//! PAR2 file verification with IFSC-first strategy
//!
//! This module verifies protected files against PAR2 checksums using an optimized
//! two-phase approach:
//!
//! 1. **IFSC-first**: Check block-level CRC32/MD5 checksums when available
//! 2. **Full MD5 fallback**: Only compute full-file MD5 when IFSC data is missing
//!
//! This strategy is significantly faster for intact files since IFSC verification
//! can skip expensive full-file MD5 computation.
//!
//! # Block-Level Verification
//!
//! For damaged files, the module identifies exactly which blocks are corrupted,
//! enabling minimal repair (only damaged blocks are reconstructed).
//!
//! # Obfuscated Filename Support
//!
//! Files can be matched by hash even when filenames don't match (common on Usenet),
//! and are automatically renamed to their correct names.
//!
//! # Related Modules
//!
//! - [`crate::repair`]: Uses verification results to identify blocks needing repair
//! - [`crate::parser`]: Provides IFSC checksum data

use super::parser::{FileHash, FileInfo, Par2File};
use super::{MessageCallback, MessageLevel, Par2Operation, ProgressCallback};
use crate::error::{Par2Error, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};

/// Approximate byte interval between cancellation checks inside large per-file
/// loops, so that aborting a single huge file is reasonably prompt.
const CANCEL_CHECK_BYTES: u64 = 4 * 1024 * 1024;

/// Returns `true` if a cancellation flag is set.
#[inline]
fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.map(|c| c.load(Ordering::Relaxed)).unwrap_or(false)
}

/// Block-level damage information for a file
#[derive(Debug, Clone)]
pub struct BlockDamage {
    pub file_id: FileHash,
    pub damaged_block_indices: Vec<usize>,
}

/// Result of file verification
#[derive(Debug)]
pub struct VerificationResult {
    pub all_verified: bool,
    pub verified_files: HashMap<FileHash, PathBuf>,
    pub missing_files: Vec<FileHash>,
    pub damaged_files: Vec<FileHash>,
    pub block_damages: HashMap<FileHash, BlockDamage>, // Block-level damage details
}

/// Verify files against PAR2 data with message callback
#[allow(clippy::too_many_arguments)]
pub fn verify_files_with_messages(
    par2_data: &Par2File,
    extra_files: &[PathBuf],
    base_path: &Path,
    progress_callback: Option<ProgressCallback>,
    message_callback: Option<MessageCallback>,
    cancel: Option<&AtomicBool>,
) -> Result<VerificationResult> {
    // Shared flag set whenever a parallel closure observes cancellation.
    // Because rayon's `par_iter().for_each(...)` swallows inner Results, we use
    // this to detect cancellation after each parallel phase and return early.
    let observed_cancel = Arc::new(AtomicBool::new(false));
    // Calculate total bytes for byte-level progress
    let total_bytes: u64 = par2_data.files.values().map(|f| f.length).sum();
    let bytes_verified = Arc::new(AtomicU64::new(0));

    tracing::info!(
        files = par2_data.files.len(),
        total_bytes = total_bytes,
        block_size = par2_data.block_size,
        "Starting verification"
    );

    // Use Arc<Mutex> for thread-safe collections
    let verified_files = Arc::new(Mutex::new(HashMap::new()));
    let damaged_files = Arc::new(Mutex::new(Vec::new()));
    // Damaged block indices found while checking a file by name, keyed by file.
    // Kept so block-level damage analysis does not have to read the file again.
    let known_damage: Mutex<HashMap<FileHash, Vec<usize>>> = Mutex::new(HashMap::new());

    let mut renamed_files = Vec::new();

    // First pass: Try to match files by name (parallel)
    // OPTIMIZATION: Use IFSC block-level checksums when available to skip expensive full-file MD5
    let files_vec: Vec<_> = par2_data.files.iter().collect();

    files_vec.par_iter().for_each(|(file_id, file_info)| {
        // Skip work entirely if cancellation has been requested.
        if is_cancelled(cancel) {
            observed_cancel.store(true, Ordering::Relaxed);
            return;
        }

        let expected_path = base_path.join(&file_info.name);

        if expected_path.exists() {
            // Try IFSC-first verification if available
            let slice_checksums = par2_data
                .slice_checksums
                .get(*file_id)
                .map(|v| v.as_slice());

            // Create intra-file progress callback that updates as bytes are read
            let bytes_verified_ref = &bytes_verified;
            let progress_callback_ref = &progress_callback;
            let intra_progress = |bytes: u64| {
                let done = bytes_verified_ref.fetch_add(bytes, Ordering::Relaxed) + bytes;
                if let Some(ref cb) = progress_callback_ref {
                    cb(Par2Operation::Verifying, done.min(total_bytes), total_bytes);
                }
            };

            match verify_file_detailed(
                &expected_path,
                file_info,
                slice_checksums,
                par2_data.block_size,
                Some(&intra_progress),
                cancel,
            ) {
                Ok((true, _)) => {
                    tracing::debug!(
                        path = %expected_path.display(),
                        length = file_info.length,
                        used_ifsc = slice_checksums.is_some(),
                        "File OK by name"
                    );
                    if let Ok(mut files) = verified_files.lock() {
                        files.insert(**file_id, expected_path);
                    }
                }
                Ok((false, damaged_blocks)) => {
                    if let (Some(blocks), Ok(mut known)) = (damaged_blocks, known_damage.lock()) {
                        known.insert(**file_id, blocks);
                    }
                    tracing::warn!(path = %expected_path.display(), "File damaged");
                    if let Some(ref msg_cb) = message_callback {
                        msg_cb(
                            MessageLevel::Warning,
                            &format!("File damaged: {}", expected_path.display()),
                        );
                    }
                    // Store path so repair can find it
                    if let Ok(mut files) = verified_files.lock() {
                        files.insert(**file_id, expected_path);
                    }
                    if let Ok(mut files) = damaged_files.lock() {
                        files.push(**file_id);
                    }
                }
                Err(Par2Error::SizeMismatch {
                    file: _,
                    expected: _,
                    actual: _,
                }) => {
                    tracing::warn!(path = %expected_path.display(), "File size mismatch");
                    if let Some(ref msg_cb) = message_callback {
                        msg_cb(
                            MessageLevel::Warning,
                            &format!("File size mismatch: {}", expected_path.display()),
                        );
                    }
                    // Account for this file's bytes in progress (file wasn't read but we're done with it)
                    let done = bytes_verified_ref.fetch_add(file_info.length, Ordering::Relaxed)
                        + file_info.length;
                    if let Some(ref cb) = progress_callback_ref {
                        cb(Par2Operation::Verifying, done.min(total_bytes), total_bytes);
                    }
                    // Treat size mismatch as damaged so repair can reuse good blocks
                    if let Ok(mut files) = verified_files.lock() {
                        files.insert(**file_id, expected_path);
                    }
                    if let Ok(mut files) = damaged_files.lock() {
                        files.push(**file_id);
                    }
                }
                Err(Par2Error::Cancelled) => {
                    // Record cancellation so the post-for_each check returns Cancelled.
                    observed_cancel.store(true, Ordering::Relaxed);
                }
                Err(_) => {
                    tracing::debug!(
                        path = %expected_path.display(),
                        "Error reading file by name"
                    );
                    // Account for this file's bytes in progress even on error
                    let done = bytes_verified_ref.fetch_add(file_info.length, Ordering::Relaxed)
                        + file_info.length;
                    if let Some(ref cb) = progress_callback_ref {
                        cb(Par2Operation::Verifying, done.min(total_bytes), total_bytes);
                    }
                }
            }
        }
    });

    // The for_each above swallows inner Results, so check the shared flag now.
    if observed_cancel.load(Ordering::Relaxed) || is_cancelled(cancel) {
        return Err(Par2Error::Cancelled);
    }

    // Convert Arc<Mutex<T>> back to owned values
    let mut verified_files = Arc::try_unwrap(verified_files)
        .map_err(|_| Par2Error::RepairFailed("Failed to unwrap verified_files Arc".to_string()))?
        .into_inner()
        .map_err(|_| Par2Error::RepairFailed("Mutex poisoned: verified_files".to_string()))?;
    let damaged_files = Arc::try_unwrap(damaged_files)
        .map_err(|_| Par2Error::RepairFailed("Failed to unwrap damaged_files Arc".to_string()))?
        .into_inner()
        .map_err(|_| Par2Error::RepairFailed("Mutex poisoned: damaged_files".to_string()))?;
    let mut missing_files = Vec::new();

    // Second pass: Try to match remaining files by hash (for obfuscated names)
    // OPTIMIZATION: Build a size-based index for fast filtering (most files have unique sizes)
    let unmatched_file_ids: Vec<_> = par2_data
        .files
        .keys()
        .filter(|&&id| !verified_files.contains_key(&id) && !damaged_files.iter().any(|d| d == &id))
        .copied()
        .collect();

    if !unmatched_file_ids.is_empty() {
        // Build size -> file_ids map for O(1) size filtering
        let mut size_to_file_ids: HashMap<u64, Vec<FileHash>> = HashMap::new();
        for file_id in &unmatched_file_ids {
            if let Some(file_info) = par2_data.files.get(file_id) {
                size_to_file_ids
                    .entry(file_info.length)
                    .or_default()
                    .push(*file_id);
            }
        }

        // Filter extra_files to only those not already matched and get their sizes
        let extra_files_filtered: Vec<_> = extra_files
            .iter()
            .filter(|p| !verified_files.values().any(|v| v == *p))
            .filter_map(|p| std::fs::metadata(p).ok().map(|m| (p.clone(), m.len())))
            .collect();

        // Process extra files in parallel for faster obfuscated file detection
        // Note: We pass None for progress here since we're just matching, not doing final verification
        // Progress will be updated after a match is found
        let matches: Vec<_> = extra_files_filtered
            .par_iter()
            .filter_map(|(extra_path, extra_size)| {
                // Skip work entirely if cancellation has been requested.
                if is_cancelled(cancel) {
                    observed_cancel.store(true, Ordering::Relaxed);
                    return None;
                }

                // Quick filter: only check file_ids with matching size
                let candidate_ids = size_to_file_ids.get(extra_size)?;

                // Create intra-file progress callback
                let bytes_verified_ref = &bytes_verified;
                let progress_callback_ref = &progress_callback;
                let intra_progress = |bytes: u64| {
                    let done = bytes_verified_ref.fetch_add(bytes, Ordering::Relaxed) + bytes;
                    if let Some(ref cb) = progress_callback_ref {
                        cb(Par2Operation::Verifying, done.min(total_bytes), total_bytes);
                    }
                };

                for file_id in candidate_ids {
                    if let Some(file_info) = par2_data.files.get(file_id) {
                        let slice_checksums =
                            par2_data.slice_checksums.get(file_id).map(|v| v.as_slice());
                        if let Ok(true) = verify_file_smart(
                            extra_path,
                            file_info,
                            slice_checksums,
                            par2_data.block_size,
                            Some(&intra_progress),
                            cancel,
                        ) {
                            return Some((*file_id, extra_path.clone(), file_info.name.clone()));
                        }
                    }
                }
                None
            })
            .collect();

        // The filter_map above swallows cancellation; check the shared flag now.
        if observed_cancel.load(Ordering::Relaxed) || is_cancelled(cancel) {
            return Err(Par2Error::Cancelled);
        }

        // Apply matches (need to dedupe in case multiple files matched same file_id)
        let mut matched_file_ids: std::collections::HashSet<FileHash> =
            std::collections::HashSet::new();
        for (file_id, extra_path, correct_name) in matches {
            if matched_file_ids.insert(file_id) {
                verified_files.insert(file_id, extra_path.clone());
                renamed_files.push((extra_path.clone(), correct_name.clone()));
                tracing::info!(
                    current = %extra_path.display(),
                    correct = %correct_name,
                    "Found obfuscated file"
                );
                if let Some(ref msg_cb) = message_callback {
                    msg_cb(
                        MessageLevel::Info,
                        &format!(
                            "Found obfuscated file: {} -> {}",
                            extra_path.file_name().unwrap_or_default().to_string_lossy(),
                            correct_name
                        ),
                    );
                }
            }
        }
    }

    // Rename obfuscated files to their correct names
    for (current_path, correct_name) in &renamed_files {
        let target_path = base_path.join(correct_name);

        // Only rename if target doesn't already exist
        if !target_path.exists() {
            if let Err(e) = std::fs::rename(current_path, &target_path) {
                tracing::warn!(
                    "Failed to rename {} to {}: {}",
                    current_path.display(),
                    correct_name,
                    e
                );
                if let Some(ref msg_cb) = message_callback {
                    msg_cb(
                        MessageLevel::Warning,
                        &format!(
                            "Failed to rename {} to {}: {}",
                            current_path.display(),
                            correct_name,
                            e
                        ),
                    );
                }
            } else {
                tracing::debug!("Renamed {} to {}", current_path.display(), correct_name);
            }
        }
    }

    // Third pass: Identify truly missing files
    for file_id in par2_data.files.keys() {
        if !verified_files.contains_key(file_id) && !damaged_files.iter().any(|id| id == file_id) {
            missing_files.push(*file_id);
            // Account for missing file's bytes in progress (nothing to read)
            if let Some(file_info) = par2_data.files.get(file_id) {
                let done = bytes_verified.fetch_add(file_info.length, Ordering::Relaxed)
                    + file_info.length;
                if let Some(ref cb) = progress_callback {
                    cb(Par2Operation::Verifying, done.min(total_bytes), total_bytes);
                }
            }
        }
    }

    // Check cancellation before block-level damage analysis.
    if is_cancelled(cancel) {
        return Err(Par2Error::Cancelled);
    }

    // Fourth pass: For damaged files, perform block-level verification if IFSC data available
    let mut block_damages = HashMap::new();
    let mut known_damage = known_damage
        .into_inner()
        .map_err(|_| Par2Error::RepairFailed("Mutex poisoned: known_damage".to_string()))?;

    for file_id in &damaged_files {
        // Check if IFSC data exists for this file
        if let Some(slice_checksums) = par2_data.slice_checksums.get(file_id) {
            if let Some(file_info) = par2_data.files.get(file_id) {
                // Find the file path (check both verified_files and base_path)
                let file_path = verified_files.get(file_id).cloned().or_else(|| {
                    let path = base_path.join(&file_info.name);
                    if path.exists() {
                        Some(path)
                    } else {
                        None
                    }
                });

                if let Some(path) = file_path {
                    // Reuse the block-level result from the first pass when this
                    // exact file was already checked there; otherwise read it now
                    // (no progress callback needed here).
                    let already_known = if path == base_path.join(&file_info.name) {
                        known_damage.remove(file_id)
                    } else {
                        None
                    };
                    let block_result = match already_known {
                        Some(blocks) => Ok(blocks),
                        None => verify_file_blocks(
                            &path,
                            file_info,
                            slice_checksums,
                            par2_data.block_size,
                            None,
                            cancel,
                        ),
                    };
                    match block_result {
                        Ok(damaged_block_indices) => {
                            let total_blocks = slice_checksums.len();

                            if !damaged_block_indices.is_empty() {
                                tracing::info!(
                                    file = %file_info.name,
                                    damaged = damaged_block_indices.len(),
                                    total = total_blocks,
                                    "Block-level damage"
                                );
                                if let Some(ref msg_cb) = message_callback {
                                    msg_cb(
                                        MessageLevel::Info,
                                        &format!(
                                            "{}: {}/{} blocks damaged",
                                            file_info.name,
                                            damaged_block_indices.len(),
                                            total_blocks
                                        ),
                                    );
                                }

                                let block_damage = BlockDamage {
                                    file_id: *file_id,
                                    damaged_block_indices,
                                };
                                // Validate consistency: file_id should match the map key
                                debug_assert_eq!(
                                    block_damage.file_id, *file_id,
                                    "BlockDamage file_id must match HashMap key"
                                );
                                block_damages.insert(*file_id, block_damage);

                                // Store the path in verified_files so repair can read good blocks
                                verified_files.insert(*file_id, path);
                            }
                        }
                        Err(Par2Error::Cancelled) => {
                            return Err(Par2Error::Cancelled);
                        }
                        Err(e) => {
                            tracing::warn!(file = %file_info.name, error = %e, "Block verification failed");
                            if let Some(ref msg_cb) = message_callback {
                                msg_cb(
                                    MessageLevel::Warning,
                                    &format!(
                                        "Block verification failed for {}: {}",
                                        file_info.name, e
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let all_verified = damaged_files.is_empty() && missing_files.is_empty();

    // Report missing files via message callback
    if !missing_files.is_empty() {
        if let Some(ref msg_cb) = message_callback {
            for file_id in &missing_files {
                if let Some(file_info) = par2_data.files.get(file_id) {
                    msg_cb(MessageLevel::Error, &format!("Missing: {}", file_info.name));
                }
            }
        }
    }

    tracing::info!(
        verified = verified_files.len(),
        damaged = damaged_files.len(),
        missing = missing_files.len(),
        block_level_damages = block_damages.len(),
        "Verification summary"
    );

    if let Some(ref cb) = progress_callback {
        cb(Par2Operation::Verifying, total_bytes, total_bytes);
    }

    Ok(VerificationResult {
        all_verified,
        verified_files,
        missing_files,
        damaged_files,
        block_damages,
    })
}

/// Verify a single reconstructed file on disk against its PAR2 metadata.
///
/// Used by repair to validate freshly-reconstructed TEMP files *before* they are
/// atomically renamed over the user's originals, so an incorrect reconstruction
/// can never clobber good (or even merely-damaged) data.
///
/// Verification prefers IFSC block-level checksums (fast, precise) and falls back
/// to the full-file MD5 when no slice checksums are available. Returns `Ok(true)`
/// only if the file's size and all checksums match.
pub(crate) fn verify_reconstructed_file(
    path: &Path,
    file_info: &FileInfo,
    slice_checksums: Option<&[crate::parser::SliceChecksum]>,
    block_size: u64,
) -> Result<bool> {
    match verify_file_smart(path, file_info, slice_checksums, block_size, None, None) {
        Ok(ok) => Ok(ok),
        // A size mismatch means the reconstruction is the wrong length: treat as
        // a verification failure rather than propagating an error, so the caller
        // uniformly rejects the temp file and leaves the original untouched.
        Err(Par2Error::SizeMismatch { .. }) => Ok(false),
        Err(e) => Err(e),
    }
}

/// Progress callback for intra-file progress reporting
type ByteProgressCallback<'a> = Option<&'a (dyn Fn(u64) + Sync)>;

/// Read into `buf` at `offset` until it is full or the file ends, without
/// touching any shared file cursor. Returns the number of bytes read.
pub(crate) fn read_full_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    let mut done = 0usize;
    while done < buf.len() {
        let position = offset + done as u64;

        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(file, &mut buf[done..], position);
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], position);
        #[cfg(not(any(unix, windows)))]
        let read = {
            // No positioned read: serialize seek + read on the shared cursor.
            static CURSOR: Mutex<()> = Mutex::new(());
            let _guard = CURSOR.lock().unwrap_or_else(|e| e.into_inner());
            let mut handle = file;
            handle
                .seek(SeekFrom::Start(position))
                .and_then(|_| handle.read(&mut buf[done..]))
        };

        match read {
            Ok(0) => break,
            Ok(n) => done += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(done)
}

/// Verify individual blocks of a file using IFSC checksums
/// Returns: Vec of damaged block indices (empty = all blocks are good)
///
/// The file is cut into small groups of blocks. Each worker reads its group
/// with a positioned read into a buffer it keeps for the whole job, then
/// checksums the group with the MD5 chains of its blocks interleaved (see
/// [`crate::hash`]). There is no serial read phase and no per-batch allocation;
/// memory use is one group per worker regardless of file size.
fn verify_file_blocks(
    path: &Path,
    file_info: &FileInfo,
    slice_checksums: &[crate::parser::SliceChecksum],
    block_size: u64,
    byte_progress: ByteProgressCallback<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<usize>> {
    use crate::hash::{block_checksums, BLOCK_GROUP};

    let block_len = block_size as usize;
    let num_blocks = slice_checksums.len();
    if num_blocks == 0 || block_len == 0 {
        return Ok(Vec::new());
    }

    let file = File::open(path)?;
    let groups = num_blocks.div_ceil(BLOCK_GROUP);

    let damaged: Vec<Vec<usize>> = (0..groups)
        .into_par_iter()
        .map_init(
            || (Vec::<u8>::new(), Vec::with_capacity(BLOCK_GROUP)),
            |(buffer, sums), group| -> Result<Vec<usize>> {
                // Each group is at most a few blocks, so this is a prompt abort point.
                if is_cancelled(cancel) {
                    return Err(Par2Error::Cancelled);
                }

                let first = group * BLOCK_GROUP;
                let count = BLOCK_GROUP.min(num_blocks - first);

                // Sizes come from an untrusted PAR2 file: fail cleanly instead of
                // overflowing or aborting on an absurd block size.
                let too_large =
                    || Par2Error::InvalidFormat("Block size too large to verify".to_string());
                let group_len = count.checked_mul(block_len).ok_or_else(too_large)?;
                let offset = (first as u64)
                    .checked_mul(block_size)
                    .ok_or_else(too_large)?;
                buffer.clear();
                buffer
                    .try_reserve_exact(group_len)
                    .map_err(|_| too_large())?;
                buffer.resize(group_len, 0);

                // Only the file's logical length is data; anything past it (a short
                // last block, or junk appended to an over-long file) is zero padding.
                let wanted = file_info
                    .length
                    .saturating_sub(offset)
                    .min(group_len as u64) as usize;
                let read = read_full_at(&file, &mut buffer[..wanted], offset)?;
                buffer[read..].fill(0);
                if let Some(cb) = byte_progress {
                    cb(read as u64);
                }

                sums.clear();
                block_checksums(buffer, block_len, sums);

                let mut bad = Vec::new();
                for (i, (md5, crc32)) in sums.iter().enumerate() {
                    let expected = &slice_checksums[first + i];
                    if *crc32 != expected.crc32 || *md5 != expected.md5 {
                        tracing::debug!(
                            file = %file_info.name,
                            block = first + i,
                            "Block damaged"
                        );
                        bad.push(first + i);
                    }
                }
                Ok(bad)
            },
        )
        .collect::<Result<Vec<_>>>()?;

    Ok(damaged.into_iter().flatten().collect())
}

/// Smart file verification: Use IFSC block-level checksums when available to avoid expensive full-file MD5
///
/// Returns:
/// - Ok(true) if file is valid
/// - Ok(false) if file exists but is damaged
/// - Err if file size doesn't match or can't be read
fn verify_file_smart(
    path: &Path,
    file_info: &FileInfo,
    slice_checksums: Option<&[crate::parser::SliceChecksum]>,
    block_size: u64,
    byte_progress: ByteProgressCallback<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool> {
    verify_file_detailed(
        path,
        file_info,
        slice_checksums,
        block_size,
        byte_progress,
        cancel,
    )
    .map(|(ok, _)| ok)
}

/// [`verify_file_smart`] that also returns the damaged block indices when the
/// check was done at block level, so callers never have to re-read the file
/// just to learn *which* blocks failed.
fn verify_file_detailed(
    path: &Path,
    file_info: &FileInfo,
    slice_checksums: Option<&[crate::parser::SliceChecksum]>,
    block_size: u64,
    byte_progress: ByteProgressCallback<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<(bool, Option<Vec<usize>>)> {
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;

    // Check file size first (quick check)
    if metadata.len() != file_info.length {
        // Report 0 bytes: the file wasn't actually read/verified
        // The caller is responsible for accounting for unverified bytes
        return Err(Par2Error::SizeMismatch {
            file: path.display().to_string(),
            expected: file_info.length,
            actual: metadata.len(),
        });
    }

    // OPTIMIZATION: If we have IFSC block-level checksums, use them instead of full-file MD5!
    // This is much faster: single pass verifying blocks vs two passes (16K + full MD5)
    // Block checksums are only usable if they cover the whole file; a list of
    // the wrong length (corrupt or hostile PAR2 data) would leave bytes unchecked.
    let slice_checksums = slice_checksums.filter(|checksums| {
        let usable =
            block_size > 0 && checksums.len() as u64 == file_info.length.div_ceil(block_size);
        if !usable {
            tracing::warn!(
                file = %path.display(),
                checksums = checksums.len(),
                "Block checksum list does not match the file's block count; using full-file MD5"
            );
        }
        usable
    });

    if let Some(checksums) = slice_checksums {
        tracing::trace!(
            file = %path.display(),
            blocks = checksums.len(),
            "Using IFSC block-level verification (skipping full MD5)"
        );

        let damaged_blocks = verify_file_blocks(
            path,
            file_info,
            checksums,
            block_size,
            byte_progress,
            cancel,
        )?;

        // If all blocks verified successfully, file is good!
        return Ok((damaged_blocks.is_empty(), Some(damaged_blocks)));
    }

    // No IFSC data available: fall back to traditional full-file MD5 verification
    tracing::trace!(
        file = %path.display(),
        "No IFSC data, using traditional MD5 verification"
    );

    // For small files (< 16KB), just do full hash
    if file_info.length < 16384 {
        let result = verify_full_hash(&mut file, &file_info.hash);
        if let Some(cb) = byte_progress {
            cb(file_info.length);
        }
        return result.map(|ok| (ok, None));
    }

    // Abort before starting an expensive full-file MD5 pass if cancelled.
    if is_cancelled(cancel) {
        return Err(Par2Error::Cancelled);
    }

    // For larger files, first check 16K hash (quick check)
    let hash_16k_matches = verify_16k_hash(&mut file, &file_info.hash_16k)?;
    if let Some(cb) = byte_progress {
        cb(16384); // Report 16K progress
    }

    if !hash_16k_matches {
        // Still report remaining bytes for progress
        if let Some(cb) = byte_progress {
            cb(file_info.length - 16384);
        }
        return Ok((false, None)); // File is damaged
    }

    // 16K hash matches, now verify full file hash
    file.seek(SeekFrom::Start(0))?;

    verify_full_hash_with_progress(&mut file, &file_info.hash, byte_progress, cancel)
        .map(|ok| (ok, None))
}

/// Verify first 16KB of file
fn verify_16k_hash(file: &mut File, expected_hash: &FileHash) -> Result<bool> {
    let mut hasher = crate::hash::Md5::new();
    let mut buffer = vec![0u8; 16384];
    // A single `read` may return short; fill the buffer or reach end of file.
    let bytes_read = read_full_at(file, &mut buffer, 0)?;

    hasher.update(&buffer[..bytes_read]);
    let hash: [u8; 16] = hasher.finalize();

    Ok(hash == *expected_hash)
}

/// Verify full file hash
fn verify_full_hash(file: &mut File, expected_hash: &FileHash) -> Result<bool> {
    verify_full_hash_with_progress(file, expected_hash, None, None)
}

/// Verify full file hash with progress reporting
fn verify_full_hash_with_progress(
    file: &mut File,
    expected_hash: &FileHash,
    byte_progress: ByteProgressCallback<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool> {
    file.seek(SeekFrom::Start(0))?;

    let mut hasher = crate::hash::Md5::new();
    let mut buffer = vec![0u8; 65536]; // 64KB buffer
    let mut bytes_since_report = 0u64;
    let mut bytes_since_cancel_check = 0u64;
    const REPORT_INTERVAL: u64 = 1024 * 1024; // Report every 1MB

    loop {
        let bytes_read = file.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);

        // Report progress periodically
        bytes_since_report += bytes_read as u64;
        if bytes_since_report >= REPORT_INTERVAL {
            if let Some(cb) = byte_progress {
                cb(bytes_since_report);
            }
            bytes_since_report = 0;
        }

        // Abort promptly on cancellation, roughly every CANCEL_CHECK_BYTES.
        bytes_since_cancel_check += bytes_read as u64;
        if bytes_since_cancel_check >= CANCEL_CHECK_BYTES {
            bytes_since_cancel_check = 0;
            if is_cancelled(cancel) {
                return Err(Par2Error::Cancelled);
            }
        }
    }

    // Report any remaining bytes
    if bytes_since_report > 0 {
        if let Some(cb) = byte_progress {
            cb(bytes_since_report);
        }
    }

    let hash: [u8; 16] = hasher.finalize();
    Ok(hash == *expected_hash)
}
