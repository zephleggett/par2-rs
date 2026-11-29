//! From-scratch MD5 (RFC 1321) tuned for PAR2 workloads.
//!
//! Two things matter for PAR2 throughput and neither is offered by a generic
//! hashing crate:
//!
//! 1. **Single-stream latency.** MD5 is a strict dependency chain, so its speed
//!    is set by the number of operations between consecutive values of `b`.
//!    The round functions below are arranged so that everything that does not
//!    depend on the newest state word is computed off the critical path
//!    (`a + m + k`, `c ^ d`, `c & !d`, ...).
//!
//! 2. **Multi-buffer hashing.** PAR2 hashes thousands of equal-length blocks.
//!    A modern out-of-order core executes one MD5 chain at a small fraction of
//!    its width, so [`LaneHasher`] runs several independent chains in lockstep
//!    on one core. The lanes are plain `u32` arrays: no SIMD intrinsics and no
//!    `unsafe`, yet several times the throughput of hashing blocks one by one.

/// MD5 initial state.
const INIT: [u32; 4] = [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];

/// Sine-derived round constants.
const K: [u32; 64] = [
    0xd76a_a478,
    0xe8c7_b756,
    0x2420_70db,
    0xc1bd_ceee,
    0xf57c_0faf,
    0x4787_c62a,
    0xa830_4613,
    0xfd46_9501,
    0x6980_98d8,
    0x8b44_f7af,
    0xffff_5bb1,
    0x895c_d7be,
    0x6b90_1122,
    0xfd98_7193,
    0xa679_438e,
    0x49b4_0821,
    0xf61e_2562,
    0xc040_b340,
    0x265e_5a51,
    0xe9b6_c7aa,
    0xd62f_105d,
    0x0244_1453,
    0xd8a1_e681,
    0xe7d3_fbc8,
    0x21e1_cde6,
    0xc337_07d6,
    0xf4d5_0d87,
    0x455a_14ed,
    0xa9e3_e905,
    0xfcef_a3f8,
    0x676f_02d9,
    0x8d2a_4c8a,
    0xfffa_3942,
    0x8771_f681,
    0x6d9d_6122,
    0xfde5_380c,
    0xa4be_ea44,
    0x4bde_cfa9,
    0xf6bb_4b60,
    0xbebf_bc70,
    0x289b_7ec6,
    0xeaa1_27fa,
    0xd4ef_3085,
    0x0488_1d05,
    0xd9d4_d039,
    0xe6db_99e5,
    0x1fa2_7cf8,
    0xc4ac_5665,
    0xf429_2244,
    0x432a_ff97,
    0xab94_23a7,
    0xfc93_a039,
    0x655b_59c3,
    0x8f0c_cc92,
    0xffef_f47d,
    0x8584_5dd1,
    0x6fa8_7e4f,
    0xfe2c_e6e0,
    0xa301_4314,
    0x4e08_11a1,
    0xf753_7e82,
    0xbd3a_f235,
    0x2ad7_d2bb,
    0xeb86_d391,
];

/// Per-round rotation amounts (each row repeats four times within its round).
const S: [[u32; 4]; 4] = [
    [7, 12, 17, 22],
    [5, 9, 14, 20],
    [4, 11, 16, 23],
    [6, 10, 15, 21],
];

/// Number of independent MD5 chains run in lockstep by [`LaneHasher`].
///
/// AArch64 has 31 general-purpose registers, enough to keep four full states
/// live; x86-64 has 16, where two chains is the most that avoids spilling.
#[cfg(target_arch = "aarch64")]
pub(crate) const LANES: usize = 4;
#[cfg(not(target_arch = "aarch64"))]
pub(crate) const LANES: usize = 2;

/// One MD5 step applied to `N` independent lanes.
///
/// `t = a + m + k` is independent of `b`, so it is formed first; the round
/// function then adds the `b`-dependent term last, keeping the chain through
/// `b` as short as the round allows.
macro_rules! step {
    ($round:tt, $a:ident, $b:ident, $c:ident, $d:ident, $m:expr, $k:expr, $s:expr) => {
        for l in 0..N {
            let t = $a[l].wrapping_add($m[l]).wrapping_add($k);
            let t = round_fn!($round, t, $b[l], $c[l], $d[l]);
            $a[l] = t.rotate_left($s).wrapping_add($b[l]);
        }
    };
}

macro_rules! round_fn {
    // F = (b & c) | (!b & d) == d ^ (b & (c ^ d)); `c ^ d` is off the chain.
    (0, $t:ident, $b:expr, $c:expr, $d:expr) => {
        $t.wrapping_add($d ^ ($b & ($c ^ $d)))
    };
    // G = (b & d) | (c & !d). The two terms never share a set bit, so the OR
    // is an ADD, and `c & !d` can join `t` before `b` is available.
    (1, $t:ident, $b:expr, $c:expr, $d:expr) => {
        $t.wrapping_add($c & !$d).wrapping_add($b & $d)
    };
    // H = b ^ c ^ d; `c ^ d` is off the chain.
    (2, $t:ident, $b:expr, $c:expr, $d:expr) => {
        $t.wrapping_add(($c ^ $d) ^ $b)
    };
    // I = c ^ (b | !d)
    (3, $t:ident, $b:expr, $c:expr, $d:expr) => {
        $t.wrapping_add($c ^ ($b | !$d))
    };
}

/// Run the 64 MD5 steps over `N` lanes. `m[i][l]` is message word `i` of lane `l`.
#[inline(always)]
fn rounds<const N: usize>(state: &mut [[u32; N]; 4], m: &[[u32; N]; 16]) {
    let [mut a, mut b, mut c, mut d] = *state;

    macro_rules! quad {
        ($round:tt, $base:expr, $i0:expr, $i1:expr, $i2:expr, $i3:expr) => {
            step!($round, a, b, c, d, m[$i0], K[$base], S[$round][0]);
            step!($round, d, a, b, c, m[$i1], K[$base + 1], S[$round][1]);
            step!($round, c, d, a, b, m[$i2], K[$base + 2], S[$round][2]);
            step!($round, b, c, d, a, m[$i3], K[$base + 3], S[$round][3]);
        };
    }

    quad!(0, 0, 0, 1, 2, 3);
    quad!(0, 4, 4, 5, 6, 7);
    quad!(0, 8, 8, 9, 10, 11);
    quad!(0, 12, 12, 13, 14, 15);

    quad!(1, 16, 1, 6, 11, 0);
    quad!(1, 20, 5, 10, 15, 4);
    quad!(1, 24, 9, 14, 3, 8);
    quad!(1, 28, 13, 2, 7, 12);

    quad!(2, 32, 5, 8, 11, 14);
    quad!(2, 36, 1, 4, 7, 10);
    quad!(2, 40, 13, 0, 3, 6);
    quad!(2, 44, 9, 12, 15, 2);

    quad!(3, 48, 0, 7, 14, 5);
    quad!(3, 52, 12, 3, 10, 1);
    quad!(3, 56, 8, 15, 6, 13);
    quad!(3, 60, 4, 11, 2, 9);

    for l in 0..N {
        state[0][l] = state[0][l].wrapping_add(a[l]);
        state[1][l] = state[1][l].wrapping_add(b[l]);
        state[2][l] = state[2][l].wrapping_add(c[l]);
        state[3][l] = state[3][l].wrapping_add(d[l]);
    }
}

/// Decode one 64-byte block of every lane into the transposed word layout.
#[inline(always)]
fn load_words<const N: usize>(blocks: [&[u8; 64]; N]) -> [[u32; N]; 16] {
    let mut m = [[0u32; N]; 16];
    for (i, word) in m.iter_mut().enumerate() {
        for l in 0..N {
            let b = blocks[l];
            word[l] = u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        }
    }
    m
}

/// Compress whole 64-byte blocks of `N` equal-length inputs in lockstep.
#[inline(always)]
fn compress_lanes<const N: usize>(state: &mut [[u32; N]; 4], data: [&[u8]; N]) {
    let len = data[0].len();
    debug_assert!(len.is_multiple_of(64) && data.iter().all(|d| d.len() == len));
    let mut offset = 0;
    while offset + 64 <= len {
        let blocks: [&[u8; 64]; N] = core::array::from_fn(|l| {
            data[l][offset..offset + 64]
                .try_into()
                .expect("slice is exactly 64 bytes")
        });
        let m = load_words(blocks);
        rounds(state, &m);
        offset += 64;
    }
}

/// Compress whole 64-byte blocks of a single stream.
#[inline]
fn compress(state: &mut [u32; 4], data: &[u8]) {
    let mut lanes = [[state[0]], [state[1]], [state[2]], [state[3]]];
    compress_lanes::<1>(&mut lanes, [data]);
    *state = [lanes[0][0], lanes[1][0], lanes[2][0], lanes[3][0]];
}

/// Build the final padded block(s) for a message of `total_len` bytes whose
/// trailing partial block is `tail` (fewer than 64 bytes).
#[inline]
fn padding(tail: &[u8], total_len: u64) -> ([u8; 128], usize) {
    debug_assert!(tail.len() < 64);
    let mut buf = [0u8; 128];
    buf[..tail.len()].copy_from_slice(tail);
    buf[tail.len()] = 0x80;
    let padded = if tail.len() < 56 { 64 } else { 128 };
    buf[padded - 8..padded].copy_from_slice(&total_len.wrapping_mul(8).to_le_bytes());
    (buf, padded)
}

#[inline]
fn digest_bytes(state: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for (chunk, word) in out.chunks_exact_mut(4).zip(state) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Streaming MD5 hasher.
#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}

impl Md5 {
    /// Create a hasher in the MD5 initial state.
    #[inline]
    pub fn new() -> Self {
        Self {
            state: INIT,
            buf: [0u8; 64],
            buf_len: 0,
            total: 0,
        }
    }

    /// Absorb `data`.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let block = self.buf;
            compress(&mut self.state, &block);
            self.buf_len = 0;
        }

        let whole = data.len() & !63;
        if whole > 0 {
            compress(&mut self.state, &data[..whole]);
        }
        let rest = &data[whole..];
        self.buf[..rest.len()].copy_from_slice(rest);
        self.buf_len = rest.len();
    }

    /// Finish and return the 16-byte digest.
    pub fn finalize(mut self) -> [u8; 16] {
        let (pad, pad_len) = padding(&self.buf[..self.buf_len], self.total);
        compress(&mut self.state, &pad[..pad_len]);
        digest_bytes(self.state)
    }
}

/// One-shot MD5 of `data`.
#[inline]
pub fn md5(data: &[u8]) -> [u8; 16] {
    md5_with_prefix(&[], data)
}

/// One-shot MD5 of `prefix || data` without concatenating the two.
pub(crate) fn md5_with_prefix(prefix: &[u8], data: &[u8]) -> [u8; 16] {
    let mut hasher = Md5::new();
    hasher.update(prefix);
    hasher.update(data);
    hasher.finalize()
}

/// `N` MD5 chains advanced in lockstep over equal-length inputs.
///
/// Feed whole 64-byte multiples with [`LaneHasher::update`], then pass the
/// trailing partial blocks to [`LaneHasher::finish`].
pub(crate) struct LaneHasher<const N: usize> {
    state: [[u32; N]; 4],
    total: u64,
}

impl<const N: usize> LaneHasher<N> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            state: [[INIT[0]; N], [INIT[1]; N], [INIT[2]; N], [INIT[3]; N]],
            total: 0,
        }
    }

    /// Absorb the same number of bytes (a multiple of 64) into every lane.
    #[inline]
    pub(crate) fn update(&mut self, data: [&[u8]; N]) {
        let len = data[0].len();
        assert!(len.is_multiple_of(64) && data.iter().all(|d| d.len() == len));
        self.total += len as u64;
        compress_lanes::<N>(&mut self.state, data);
    }

    /// Absorb the final partial block (fewer than 64 bytes) of every lane and
    /// return the digests.
    #[inline]
    pub(crate) fn finish(mut self, tails: [&[u8]; N]) -> [[u8; 16]; N] {
        let tail_len = tails[0].len();
        assert!(tail_len < 64 && tails.iter().all(|t| t.len() == tail_len));
        let total = self.total + tail_len as u64;
        // Equal lengths mean equal padding layout, so the tails stay in lockstep.
        let pads: [([u8; 128], usize); N] = core::array::from_fn(|l| padding(tails[l], total));
        let pad_len = pads[0].1;
        compress_lanes::<N>(
            &mut self.state,
            core::array::from_fn(|l| &pads[l].0[..pad_len]),
        );
        let s = self.state;
        core::array::from_fn(|l| digest_bytes([s[0][l], s[1][l], s[2][l], s[3][l]]))
    }
}

/// MD5 of every `block_len`-byte block of `data`, appended to `out` in order.
#[cfg(test)]
fn md5_blocks(data: &[u8], block_len: usize, out: &mut Vec<[u8; 16]>) {
    assert!(block_len > 0 && data.len().is_multiple_of(block_len));
    let whole = block_len & !63;
    let mut groups = data.chunks_exact(block_len * LANES);
    for group in &mut groups {
        let lanes: [&[u8]; LANES] =
            core::array::from_fn(|l| &group[l * block_len..(l + 1) * block_len]);
        let mut hasher = LaneHasher::<LANES>::new();
        hasher.update(lanes.map(|b| &b[..whole]));
        out.extend_from_slice(&hasher.finish(lanes.map(|b| &b[whole..])));
    }
    for block in groups.remainder().chunks_exact(block_len) {
        out.push(md5(block));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(d: [u8; 16]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn pattern(len: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn rfc1321_vectors() {
        let cases: [(&str, &str); 7] = [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            (
                "abcdefghijklmnopqrstuvwxyz",
                "c3fcd3d76192e4007dfb496cca67e13b",
            ),
            (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                "d174ab98d277d9f5a5611c2c9f419d9f",
            ),
            (
                "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
                "57edf4a22be3c955ac49da2e2107b67a",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(hex(md5(input.as_bytes())), expected, "input {input:?}");
        }
    }

    #[test]
    fn matches_reference_at_every_padding_boundary() {
        use ::md5::Digest;
        for len in (0..300).chain([511, 512, 513, 4095, 4096, 4097, 65_536, 100_003]) {
            let data = pattern(len, len as u32);
            let expected: [u8; 16] = ::md5::Md5::digest(&data).into();
            assert_eq!(md5(&data), expected, "one-shot len {len}");

            // Streaming with awkward split points must agree.
            for split in [1usize, 7, 63, 64, 65, 129] {
                let mut h = Md5::new();
                for chunk in data.chunks(split) {
                    h.update(chunk);
                }
                assert_eq!(h.finalize(), expected, "streaming len {len} split {split}");
            }
        }
    }

    #[test]
    fn prefix_hash_matches_concatenation() {
        let prefix = pattern(36, 1);
        let body = pattern(5000, 2);
        let mut joined = prefix.clone();
        joined.extend_from_slice(&body);
        assert_eq!(md5_with_prefix(&prefix, &body), md5(&joined));
    }

    #[test]
    fn multi_buffer_matches_single_stream() {
        for block_len in [4usize, 60, 64, 68, 120, 128, 2048, 5000] {
            for blocks in [1usize, 2, 3, 4, 5, 8, 9, 17] {
                let data = pattern(block_len * blocks, (block_len * 31 + blocks) as u32);
                let mut got = Vec::new();
                md5_blocks(&data, block_len, &mut got);
                let expected: Vec<[u8; 16]> = data.chunks_exact(block_len).map(md5).collect();
                assert_eq!(got, expected, "block_len {block_len} blocks {blocks}");
            }
        }
    }
}
