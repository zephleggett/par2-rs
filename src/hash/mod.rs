//! Hash functions for PAR2 creation and verification
//!
//! PAR2 needs three kinds of checksums, each with a different performance
//! profile, and this module provides a dedicated path for each:
//!
//! - **Whole-file MD5** is one long dependency chain that cannot be
//!   parallelised. [`Md5`] is a from-scratch implementation whose round
//!   functions keep that chain as short as the algorithm allows.
//! - **Per-block MD5** covers thousands of equal-length blocks. A single MD5
//!   chain uses only a fraction of a modern core, so [`block_checksums`]
//!   advances several blocks in lockstep on one core ("multi-buffer" hashing)
//!   in addition to spreading groups of blocks across cores.
//! - **Per-block CRC32** uses `crc32fast` (PCLMULQDQ / ARMv8 CRC). It is fused
//!   into the MD5 pass window by window so each byte is pulled into L1 once.

mod md5_mb;

pub use md5_mb::Md5;
pub(crate) use md5_mb::{md5, md5_with_prefix};

use md5_mb::{LaneHasher, LANES};

/// Bytes of each lane hashed per pass; `LANES` windows fit in L1 together.
const WINDOW: usize = 16 * 1024;

/// Compute MD5 and CRC32 of `data` in a single pass.
///
/// The data is walked once in cache-sized windows; each window is run through
/// CRC32 and then MD5 while it is still in L1.
pub fn compute_md5_crc32(data: &[u8]) -> ([u8; 16], u32) {
    let mut md5_hasher = Md5::new();
    let mut crc_hasher = crc32fast::Hasher::new();
    for chunk in data.chunks(WINDOW) {
        crc_hasher.update(chunk);
        md5_hasher.update(chunk);
    }
    (md5_hasher.finalize(), crc_hasher.finalize())
}

/// Compute MD5 hash only (for when CRC is already verified)
pub fn compute_md5(data: &[u8]) -> [u8; 16] {
    md5(data)
}

/// MD5 and CRC32 of each `block_len`-byte block of `data`, in order.
///
/// `data.len()` must be a multiple of `block_len`. Blocks are processed
/// [`LANES`] at a time with their MD5 chains interleaved; this runs on the
/// calling thread, so callers parallelise by splitting `data` into groups.
pub(crate) fn block_checksums(data: &[u8], block_len: usize, out: &mut Vec<([u8; 16], u32)>) {
    assert!(block_len > 0 && data.len().is_multiple_of(block_len));
    let whole = block_len & !63;

    let mut groups = data.chunks_exact(block_len * LANES);
    for group in &mut groups {
        let lanes: [&[u8]; LANES] =
            core::array::from_fn(|l| &group[l * block_len..(l + 1) * block_len]);
        let mut md5_hasher = LaneHasher::<LANES>::new();
        let mut crc_hashers: [crc32fast::Hasher; LANES] =
            core::array::from_fn(|_| crc32fast::Hasher::new());

        let mut offset = 0;
        while offset < whole {
            let end = (offset + WINDOW).min(whole);
            for (crc, lane) in crc_hashers.iter_mut().zip(lanes) {
                crc.update(&lane[offset..end]);
            }
            md5_hasher.update(lanes.map(|lane| &lane[offset..end]));
            offset = end;
        }
        for (crc, lane) in crc_hashers.iter_mut().zip(lanes) {
            crc.update(&lane[whole..]);
        }
        let digests = md5_hasher.finish(lanes.map(|lane| &lane[whole..]));
        out.extend(
            digests
                .into_iter()
                .zip(crc_hashers)
                .map(|(digest, crc)| (digest, crc.finalize())),
        );
    }
    for block in groups.remainder().chunks_exact(block_len) {
        out.push(compute_md5_crc32(block));
    }
}

/// Number of blocks [`block_checksums`] hashes in lockstep.
pub(crate) const BLOCK_GROUP: usize = LANES;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty_data() {
        let data = b"";
        let (md5, crc32) = compute_md5_crc32(data);

        // MD5 of empty string
        assert_eq!(
            md5,
            [
                0xd4, 0x1d, 0x8c, 0xd9, 0x8f, 0x00, 0xb2, 0x04, 0xe9, 0x80, 0x09, 0x98, 0xec, 0xf8,
                0x42, 0x7e
            ]
        );

        // CRC32 of empty string
        assert_eq!(crc32, 0);
    }

    #[test]
    fn test_abc() {
        let data = b"abc";
        let (md5, crc32) = compute_md5_crc32(data);

        // MD5("abc") from RFC 1321
        assert_eq!(
            md5,
            [
                0x90, 0x01, 0x50, 0x98, 0x3c, 0xd2, 0x4f, 0xb0, 0xd6, 0x96, 0x3f, 0x7d, 0x28, 0xe1,
                0x7f, 0x72
            ]
        );

        // CRC32("abc")
        assert_eq!(crc32, 0x352441c2);
    }

    #[test]
    fn test_long_message() {
        // MD5 test vector from RFC 1321: "message digest"
        let data = b"message digest";
        let (md5, crc32) = compute_md5_crc32(data);

        assert_eq!(
            md5,
            [
                0xf9, 0x6b, 0x69, 0x7d, 0x7c, 0xb7, 0x93, 0x8d, 0x52, 0x5a, 0x2f, 0x31, 0xaa, 0xf1,
                0x61, 0xd0
            ]
        );

        // Verify CRC32 is computed
        assert_ne!(crc32, 0);
    }

    #[test]
    fn test_compare_with_reference() {
        // Compare our implementation against md-5 and crc32fast crates
        use crc32fast::Hasher as Crc32Hasher;
        use md5::{Digest, Md5};

        let test_data = b"The quick brown fox jumps over the lazy dog";

        // Reference computation
        let mut md5_hasher = Md5::new();
        md5_hasher.update(test_data);
        let expected_md5: [u8; 16] = md5_hasher.finalize().into();

        let mut crc_hasher = Crc32Hasher::new();
        crc_hasher.update(test_data);
        let expected_crc = crc_hasher.finalize();

        // Our computation
        let (md5, crc32) = compute_md5_crc32(test_data);

        assert_eq!(md5, expected_md5);
        assert_eq!(crc32, expected_crc);
    }

    #[test]
    fn test_block_sized_data() {
        // Test with data that's exactly 64 bytes (one MD5 block)
        let data = vec![0x42u8; 64];

        use crc32fast::Hasher as Crc32Hasher;
        use md5::{Digest, Md5};

        let mut md5_hasher = Md5::new();
        md5_hasher.update(&data);
        let expected_md5: [u8; 16] = md5_hasher.finalize().into();

        let mut crc_hasher = Crc32Hasher::new();
        crc_hasher.update(&data);
        let expected_crc = crc_hasher.finalize();

        let (md5, crc32) = compute_md5_crc32(&data);

        assert_eq!(md5, expected_md5);
        assert_eq!(crc32, expected_crc);
    }

    #[test]
    fn test_large_data() {
        // Test with data larger than one MD5 block
        let data = vec![0x5au8; 512 * 1024]; // 512KB

        use crc32fast::Hasher as Crc32Hasher;
        use md5::{Digest, Md5};

        let mut md5_hasher = Md5::new();
        md5_hasher.update(&data);
        let expected_md5: [u8; 16] = md5_hasher.finalize().into();

        let mut crc_hasher = Crc32Hasher::new();
        crc_hasher.update(&data);
        let expected_crc = crc_hasher.finalize();

        let (md5, crc32) = compute_md5_crc32(&data);

        assert_eq!(md5, expected_md5);
        assert_eq!(crc32, expected_crc);
    }

    #[test]
    fn test_block_checksums_match_single_block_hashing() {
        for block_len in [4usize, 64, 100, 2048, 16 * 1024, 16 * 1024 + 4, 50_000] {
            for blocks in [1usize, 2, 3, 4, 5, 7, 8, 9] {
                let data: Vec<u8> = (0..block_len * blocks)
                    .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                    .collect();
                let mut got = Vec::new();
                block_checksums(&data, block_len, &mut got);
                let expected: Vec<([u8; 16], u32)> = data
                    .chunks_exact(block_len)
                    .map(|b| {
                        use md5::{Digest, Md5};
                        let md5: [u8; 16] = Md5::digest(b).into();
                        (md5, crc32fast::hash(b))
                    })
                    .collect();
                assert_eq!(got, expected, "block_len {block_len} blocks {blocks}");
            }
        }
    }
}
