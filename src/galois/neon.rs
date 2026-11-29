//! NEON kernels for GF(2^16) multiply-accumulate, written without `unsafe`.
//!
//! Every function here is a safe `#[target_feature(enable = "neon")]` function:
//! the intrinsics it uses take and return vectors by value, and memory is only
//! touched through bounds-checked slices (vectors are loaded and stored by
//! value through `bytemuck`'s checked casts). The `unsafe` needed to enter
//! NEON code from ordinary code lives in the dispatch functions of
//! [`crate::galois`].
//!
//! # Deferred reduction
//!
//! A GF(2^16) product is computed as a carry-less (polynomial) multiplication
//! followed by reduction modulo `x^16 + x^12 + x^3 + x + 1`. Both steps are
//! linear over GF(2), so for `dst ^= Σ c_j · src_j` the reduction can be
//! applied **once to the XOR of all unreduced products** instead of once per
//! source. The kernel therefore spends six `PMULL`s and a handful of XORs per
//! source and pays for the comparatively expensive reduction a single time per
//! group of up to eight sources. This is what makes Reed-Solomon encoding and
//! decoding (thousands of sources per output) several times faster than
//! calling a single-source multiply-add in a loop.
//!
//! Two refinements sit on top of that:
//!
//! - When many rows consume the same sources ([`muladd_rows`], the shape of
//!   both encoding and decoding), each source is split into its low / high /
//!   low⊕high byte planes once, and every row multiplies the pre-split form.
//! - With a single source there is nothing to defer, so [`muladd_column`] and
//!   [`mul_slice`] use nibble lookup tables (`TBL`), whose results need no
//!   reduction at all.
//!
//! Symbols are little-endian `u16`s, so the kernels operate directly on the
//! bytes read from disk with no conversion pass.

use super::core::gf_mul;
use core::arch::aarch64::*;

/// Bytes handled per vector iteration (16 symbols).
const STEP: usize = 32;

/// Load 32 bytes as two vectors.
#[inline]
#[target_feature(enable = "neon")]
fn load2(c: &[u8; 32]) -> (uint8x16_t, uint8x16_t) {
    let (lo, hi) = c.split_at(16);
    let lo: [u8; 16] = lo.try_into().expect("16 bytes");
    let hi: [u8; 16] = hi.try_into().expect("16 bytes");
    (bytemuck::cast(lo), bytemuck::cast(hi))
}

/// Store two vectors as 32 bytes.
#[inline]
#[target_feature(enable = "neon")]
fn store2(c: &mut [u8; 32], v0: uint8x16_t, v1: uint8x16_t) {
    let (lo, hi) = c.split_at_mut(16);
    lo.copy_from_slice(&bytemuck::cast::<_, [u8; 16]>(v0));
    hi.copy_from_slice(&bytemuck::cast::<_, [u8; 16]>(v1));
}

/// 8x8 -> 16 bit carry-less multiply of the low eight byte lanes.
#[inline]
#[target_feature(enable = "neon")]
fn pmull_lo(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    vreinterpretq_u8_p16(vmull_p8(
        vget_low_p8(vreinterpretq_p8_u8(a)),
        vget_low_p8(vreinterpretq_p8_u8(b)),
    ))
}

/// 8x8 -> 16 bit carry-less multiply of the high eight byte lanes.
#[inline]
#[target_feature(enable = "neon")]
fn pmull_hi(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
    vreinterpretq_u8_p16(vmull_high_p8(
        vreinterpretq_p8_u8(a),
        vreinterpretq_p8_u8(b),
    ))
}

/// Broadcast forms of one coefficient: low byte, high byte, and their XOR
/// (the Karatsuba middle multiplier).
#[derive(Clone, Copy)]
struct Coeff {
    lo: uint8x16_t,
    hi: uint8x16_t,
    mid: uint8x16_t,
}

#[inline]
#[target_feature(enable = "neon")]
fn coeff(c: u16) -> Coeff {
    let lo = vdupq_n_u8(c as u8);
    let hi = vdupq_n_u8((c >> 8) as u8);
    Coeff {
        lo,
        hi,
        mid: veorq_u8(lo, hi),
    }
}

/// Unreduced Karatsuba partial products of 16 symbols: for each of the low,
/// middle and high terms, one vector for symbols 0..8 and one for 8..16.
#[derive(Clone, Copy)]
struct Partial {
    low: [uint8x16_t; 2],
    mid: [uint8x16_t; 2],
    high: [uint8x16_t; 2],
}

/// Split 16 interleaved symbols into a vector of low bytes, one of high bytes,
/// and their XOR (the Karatsuba middle operand).
#[inline]
#[target_feature(enable = "neon")]
fn split(src: &[u8; 32]) -> [uint8x16_t; 3] {
    let (v0, v1) = load2(src);
    let lo = vuzp1q_u8(v0, v1);
    let hi = vuzp2q_u8(v0, v1);
    [lo, hi, veorq_u8(lo, hi)]
}

/// XOR the unreduced product of 16 symbols (given as `[lo, hi, mid]` planes)
/// with `c` into `acc`.
#[inline]
#[target_feature(enable = "neon")]
fn accumulate(acc: &mut Partial, [lo, hi, mid]: [uint8x16_t; 3], c: Coeff) {
    acc.low[0] = veorq_u8(acc.low[0], pmull_lo(lo, c.lo));
    acc.low[1] = veorq_u8(acc.low[1], pmull_hi(lo, c.lo));
    acc.mid[0] = veorq_u8(acc.mid[0], pmull_lo(mid, c.mid));
    acc.mid[1] = veorq_u8(acc.mid[1], pmull_hi(mid, c.mid));
    acc.high[0] = veorq_u8(acc.high[0], pmull_lo(hi, c.hi));
    acc.high[1] = veorq_u8(acc.high[1], pmull_hi(hi, c.hi));
}

/// Reduce accumulated partial products modulo `0x1100B`.
///
/// Returns the 16 results in interleaved (on-disk) byte order.
#[inline]
#[target_feature(enable = "neon")]
fn reduce(p: Partial) -> (uint8x16_t, uint8x16_t) {
    // Separate each 16-bit partial product into its low and high byte planes.
    let low_lo = vuzp1q_u8(p.low[0], p.low[1]);
    let low_hi = vuzp2q_u8(p.low[0], p.low[1]);
    let mid_lo = vuzp1q_u8(p.mid[0], p.mid[1]);
    let mid_hi = vuzp2q_u8(p.mid[0], p.mid[1]);
    let high_lo = vuzp1q_u8(p.high[0], p.high[1]);
    let high_hi = vuzp2q_u8(p.high[0], p.high[1]);

    // Karatsuba recombination: the 32-bit product is
    //   byte0 = low_lo
    //   byte1 = low_hi ^ (low_lo ^ mid_lo ^ high_lo)
    //   byte2 = high_lo ^ (low_hi ^ mid_hi ^ high_hi)
    //   byte3 = high_hi
    let cross = veorq_u8(high_lo, low_hi);
    let byte1 = veorq_u8(veorq_u8(cross, low_lo), mid_lo);
    let byte2 = veorq_u8(veorq_u8(cross, high_hi), mid_hi);
    let byte3 = high_hi;

    // Fold bytes 2..4 (the part above x^16) back into the low 16 bits.
    let t0 = vsriq_n_u8::<4>(vshlq_n_u8::<4>(byte3), byte2);
    let t1 = veorq_u8(byte3, vshrq_n_u8::<4>(byte3));
    let t0 = veorq_u8(veorq_u8(t0, t1), byte2);
    let t0 = veorq_u8(t0, vshrq_n_u8::<5>(byte3));

    let t0_top3 = vshrq_n_u8::<5>(t0);
    let t0_top1 = vshrq_n_u8::<2>(t0_top3);
    let carry = vsliq_n_u8::<4>(t0_top3, t0);

    let poly_lo = vdupq_n_p8(0x0b);
    let t1 = vreinterpretq_u8_p8(vmulq_p8(vreinterpretq_p8_u8(t1), poly_lo));
    let t0 = vreinterpretq_u8_p8(vmulq_p8(vreinterpretq_p8_u8(t0), poly_lo));

    let out_lo = veorq_u8(low_lo, t0);
    let out_hi = veorq_u8(veorq_u8(carry, t0_top1), veorq_u8(t1, byte1));

    (vzip1q_u8(out_lo, out_hi), vzip2q_u8(out_lo, out_hi))
}

#[inline]
#[target_feature(enable = "neon")]
fn zero_partial() -> Partial {
    let z = vdupq_n_u8(0);
    Partial {
        low: [z; 2],
        mid: [z; 2],
        high: [z; 2],
    }
}

/// Bytes of pre-split ("planar") source per 32-byte step: `lo | hi | mid`.
const PLANAR_STEP: usize = 48;

/// Load the three planes of one pre-split step.
#[inline]
#[target_feature(enable = "neon")]
fn load_planar(p: &[u8; 48]) -> [uint8x16_t; 3] {
    let plane = |i: usize| -> uint8x16_t {
        let bytes: [u8; 16] = p[16 * i..16 * i + 16].try_into().expect("16 bytes");
        bytemuck::cast(bytes)
    };
    [plane(0), plane(1), plane(2)]
}

/// `dst ^= Σ coeffs[j] · srcs[j]` over whole 32-byte steps, one reduction per
/// step. `PLANAR` selects pre-split sources (48 bytes per step) over
/// interleaved ones (32 bytes per step).
#[inline]
#[target_feature(enable = "neon")]
fn muladd_group<const K: usize, const PLANAR: bool>(
    dst: &mut [u8],
    srcs: [&[u8]; K],
    coeffs: [u16; K],
) {
    let mut cv = [coeff(0); K];
    for j in 0..K {
        cv[j] = coeff(coeffs[j]);
    }

    for (i, d) in dst.chunks_exact_mut(STEP).enumerate() {
        let d: &mut [u8; 32] = d.try_into().expect("32 bytes");
        let mut acc = zero_partial();
        for j in 0..K {
            let planes = if PLANAR {
                let offset = i * PLANAR_STEP;
                load_planar(
                    srcs[j][offset..offset + PLANAR_STEP]
                        .try_into()
                        .expect("48 bytes"),
                )
            } else {
                let offset = i * STEP;
                split(srcs[j][offset..offset + STEP].try_into().expect("32 bytes"))
            };
            accumulate(&mut acc, planes, cv[j]);
        }
        let (r0, r1) = reduce(acc);
        let (d0, d1) = load2(d);
        store2(d, veorq_u8(d0, r0), veorq_u8(d1, r1));
    }
}

/// Length of the planar form of `len` source bytes: 48 bytes per whole
/// 32-byte step, followed by the leftover bytes unchanged.
#[inline]
fn planar_len(len: usize) -> usize {
    len / STEP * PLANAR_STEP + len % STEP
}

/// Write the planar form of `src` into `out` (`planar_len(src.len())` bytes).
#[inline]
#[target_feature(enable = "neon")]
fn to_planar(src: &[u8], out: &mut [u8]) {
    let steps = src.len() / STEP;
    let (body, tail) = src.split_at(steps * STEP);
    let (out_body, out_tail) = out.split_at_mut(steps * PLANAR_STEP);
    for (s, o) in body
        .chunks_exact(STEP)
        .zip(out_body.chunks_exact_mut(PLANAR_STEP))
    {
        let planes = split(s.try_into().expect("32 bytes"));
        for (plane, bytes) in planes.into_iter().zip(o.chunks_exact_mut(16)) {
            bytes.copy_from_slice(&bytemuck::cast::<_, [u8; 16]>(plane));
        }
    }
    out_tail.copy_from_slice(tail);
}

/// Lookup tables for multiplying by one fixed coefficient, a nibble at a time.
///
/// Multiplication by a constant is linear over GF(2), so the product of a
/// 16-bit symbol is the XOR of the products of its four nibbles. Each nibble
/// position gets a 16-entry table for the low result byte and one for the
/// high result byte, which `TBL` looks up for 16 symbols at once. The results
/// are already reduced, which makes this the fastest form for a *single*
/// source; with several sources the deferred-reduction kernel wins.
#[derive(Clone, Copy)]
struct NibbleTables {
    lo: [uint8x16_t; 4],
    hi: [uint8x16_t; 4],
}

#[inline]
#[target_feature(enable = "neon")]
fn nibble_tables(c: u16) -> NibbleTables {
    // basis[k] = c · x^k
    let mut basis = [0u16; 16];
    let mut value = c;
    for b in &mut basis {
        *b = value;
        value = (value << 1) ^ if value & 0x8000 != 0 { 0x100B } else { 0 };
    }

    let zero = vdupq_n_u8(0);
    let mut tables = NibbleTables {
        lo: [zero; 4],
        hi: [zero; 4],
    };
    for nibble in 0..4 {
        // products[x] = c · (x << 4·nibble), built from the entry with x's lowest bit cleared.
        let mut products = [0u16; 16];
        for x in 1..16usize {
            products[x] = products[x & (x - 1)] ^ basis[4 * nibble + x.trailing_zeros() as usize];
        }
        tables.lo[nibble] = bytemuck::cast(products.map(|p| p as u8));
        tables.hi[nibble] = bytemuck::cast(products.map(|p| (p >> 8) as u8));
    }
    tables
}

/// Split 16 symbols into their four nibble planes (shared by every coefficient
/// the symbols are multiplied with).
#[inline]
#[target_feature(enable = "neon")]
fn nibbles(src: &[u8; 32]) -> [uint8x16_t; 4] {
    let (v0, v1) = load2(src);
    let lo = vuzp1q_u8(v0, v1);
    let hi = vuzp2q_u8(v0, v1);
    let mask = vdupq_n_u8(0x0f);
    [
        vandq_u8(lo, mask),
        vshrq_n_u8::<4>(lo),
        vandq_u8(hi, mask),
        vshrq_n_u8::<4>(hi),
    ]
}

/// Multiply 16 symbols (as nibble planes) by the coefficient behind `t`;
/// returns interleaved bytes.
#[inline]
#[target_feature(enable = "neon")]
fn lookup(n: &[uint8x16_t; 4], t: &NibbleTables) -> (uint8x16_t, uint8x16_t) {
    let out_lo = veorq_u8(
        veorq_u8(vqtbl1q_u8(t.lo[0], n[0]), vqtbl1q_u8(t.lo[1], n[1])),
        veorq_u8(vqtbl1q_u8(t.lo[2], n[2]), vqtbl1q_u8(t.lo[3], n[3])),
    );
    let out_hi = veorq_u8(
        veorq_u8(vqtbl1q_u8(t.hi[0], n[0]), vqtbl1q_u8(t.hi[1], n[1])),
        veorq_u8(vqtbl1q_u8(t.hi[2], n[2]), vqtbl1q_u8(t.hi[3], n[3])),
    );
    (vzip1q_u8(out_lo, out_hi), vzip2q_u8(out_lo, out_hi))
}

/// `dsts[k] ^= coeffs[k] · src` for `K` destinations in one pass over whole
/// 32-byte steps of the source.
#[inline]
#[target_feature(enable = "neon")]
fn muladd_fanout<const K: usize>(mut dsts: [&mut [u8]; K], src: &[u8], coeffs: [u16; K]) {
    let mut tables = [nibble_tables(0); K];
    for k in 0..K {
        tables[k] = nibble_tables(coeffs[k]);
    }
    for (i, s) in src.chunks_exact(STEP).enumerate() {
        let n = nibbles(s.try_into().expect("32 bytes"));
        for (dst, table) in dsts.iter_mut().zip(&tables) {
            let d: &mut [u8; 32] = (&mut dst[i * STEP..(i + 1) * STEP])
                .try_into()
                .expect("32 bytes");
            let (r0, r1) = lookup(&n, table);
            let (d0, d1) = load2(d);
            store2(d, veorq_u8(d0, r0), veorq_u8(d1, r1));
        }
    }
}

/// `dst ^= c · src` over whole 32-byte steps.
#[inline]
#[target_feature(enable = "neon")]
fn muladd_single(dst: &mut [u8], src: &[u8], c: u16) {
    muladd_fanout::<1>([dst], src, [c]);
}

/// Column multiply-accumulate: `dsts[k] ^= coeffs[k] · src` for every `k`.
///
/// The source's nibble planes are computed once per step and reused for up to
/// four destinations. All slices must share one even length.
#[target_feature(enable = "neon")]
pub(crate) fn muladd_column(dsts: &mut [&mut [u8]], src: &[u8], coeffs: &[u16]) {
    let len = src.len();
    assert_eq!(dsts.len(), coeffs.len(), "one coefficient per destination");
    assert!(
        len.is_multiple_of(2),
        "length must be a whole number of symbols"
    );
    assert!(
        dsts.iter().all(|d| d.len() == len),
        "destinations must match source length"
    );

    let body = len - len % STEP;
    let src_body = &src[..body];
    for (group, c) in dsts.chunks_mut(4).zip(coeffs.chunks(4)) {
        match group {
            [d0, d1, d2, d3] => muladd_fanout::<4>(
                [
                    &mut d0[..body],
                    &mut d1[..body],
                    &mut d2[..body],
                    &mut d3[..body],
                ],
                src_body,
                [c[0], c[1], c[2], c[3]],
            ),
            rest => {
                for (d, &c) in rest.iter_mut().zip(c) {
                    muladd_single(&mut d[..body], src_body, c);
                }
            }
        }
    }
    if body < len {
        for (d, &c) in dsts.iter_mut().zip(coeffs) {
            muladd_tail(d, &[src], &[c], body);
        }
    }
}

/// Scalar multiply-accumulate for the bytes past the last whole vector step.
fn muladd_tail(dst: &mut [u8], srcs: &[&[u8]], coeffs: &[u16], from: usize) {
    for (src, &c) in srcs.iter().zip(coeffs) {
        if c == 0 {
            continue;
        }
        for (d, s) in dst[from..]
            .chunks_exact_mut(2)
            .zip(src[from..].chunks_exact(2))
        {
            let v = u16::from_le_bytes([d[0], d[1]]) ^ gf_mul(u16::from_le_bytes([s[0], s[1]]), c);
            d.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Run the deferred-reduction kernel over all sources in groups of 8/4/2/1.
/// `step` is the source bytes per 32 destination bytes (32, or 48 if planar).
#[inline]
#[target_feature(enable = "neon")]
fn muladd_groups<const PLANAR: bool>(dst_body: &mut [u8], srcs: &[&[u8]], coeffs: &[u16]) {
    let src_len = dst_body.len() / STEP * if PLANAR { PLANAR_STEP } else { STEP };
    let mut j = 0;
    macro_rules! groups {
        ($k:literal) => {
            while srcs.len() - j >= $k {
                let s: [&[u8]; $k] = core::array::from_fn(|i| &srcs[j + i][..src_len]);
                let c: [u16; $k] = core::array::from_fn(|i| coeffs[j + i]);
                muladd_group::<$k, PLANAR>(dst_body, s, c);
                j += $k;
            }
        };
    }
    groups!(8);
    groups!(4);
    groups!(2);
    groups!(1);
}

/// Multi-source multiply-accumulate: `dst ^= Σ coeffs[j] · srcs[j]`.
///
/// All slices must have the same even length. Symbols are little-endian `u16`.
#[target_feature(enable = "neon")]
pub(crate) fn muladd_multi(dst: &mut [u8], srcs: &[&[u8]], coeffs: &[u16]) {
    let len = dst.len();
    assert_eq!(srcs.len(), coeffs.len(), "one coefficient per source");
    assert!(
        len.is_multiple_of(2),
        "length must be a whole number of symbols"
    );
    assert!(
        srcs.iter().all(|s| s.len() == len),
        "sources must match destination length"
    );

    let body = len - len % STEP;
    if srcs.len() < 4 {
        // Too few sources to amortize a reduction: use the table kernel.
        for (src, &c) in srcs.iter().zip(coeffs) {
            muladd_single(&mut dst[..body], &src[..body], c);
        }
    } else {
        muladd_groups::<false>(&mut dst[..body], srcs, coeffs);
    }
    if body < len {
        muladd_tail(dst, srcs, coeffs, body);
    }
}

/// Matrix multiply-accumulate: `dsts[r] ^= Σ coeffs[r·n + j] · srcs[j]` for
/// every row `r`, with `n = srcs.len()`.
///
/// Every row consumes the same sources, so they are split into byte planes
/// once (into `scratch`, which callers keep and reuse) and each row then runs
/// the deferred-reduction kernel on the pre-split form. That removes the
/// de-interleaving from the per-(row, source) inner loop. With fewer than
/// four rows the split would not pay for itself and is skipped.
///
/// All slices must share one even length.
#[target_feature(enable = "neon")]
pub(crate) fn muladd_rows(
    dsts: &mut [&mut [u8]],
    srcs: &[&[u8]],
    coeffs: &[u16],
    scratch: &mut Vec<u8>,
) {
    let n = srcs.len();
    assert_eq!(
        coeffs.len(),
        dsts.len() * n,
        "one coefficient per (row, source)"
    );
    if n == 0 || dsts.is_empty() {
        return;
    }
    let len = srcs[0].len();
    assert!(
        len.is_multiple_of(2),
        "length must be a whole number of symbols"
    );
    assert!(
        srcs.iter().all(|s| s.len() == len) && dsts.iter().all(|d| d.len() == len),
        "all blocks must share one length"
    );

    // With only a few rows the split would not pay for itself.
    if dsts.len() < 4 {
        for (dst, row) in dsts.iter_mut().zip(coeffs.chunks_exact(n)) {
            muladd_multi(dst, srcs, row);
        }
        return;
    }

    let planar = planar_len(len);
    // Every byte is overwritten below, so only (re)size when the shape changes.
    if scratch.len() != n * planar {
        scratch.resize(n * planar, 0);
    }
    for (src, out) in srcs.iter().zip(scratch.chunks_exact_mut(planar)) {
        to_planar(src, out);
    }
    let planar_srcs: Vec<&[u8]> = scratch.chunks_exact(planar).collect();

    let body = len - len % STEP;
    for (dst, row) in dsts.iter_mut().zip(coeffs.chunks_exact(n)) {
        muladd_groups::<true>(&mut dst[..body], &planar_srcs, row);
        if body < len {
            muladd_tail(dst, srcs, row, body);
        }
    }
}

/// In-place scalar multiply: `data = c · data`.
#[target_feature(enable = "neon")]
pub(crate) fn mul_slice(c: u16, data: &mut [u8]) {
    assert!(
        data.len().is_multiple_of(2),
        "length must be a whole number of symbols"
    );
    let tables = nibble_tables(c);
    let mut chunks = data.chunks_exact_mut(STEP);
    for d in &mut chunks {
        let d: &mut [u8; 32] = d.try_into().expect("32 bytes");
        let (r0, r1) = lookup(&nibbles(d), &tables);
        store2(d, r0, r1);
    }
    for d in chunks.into_remainder().chunks_exact_mut(2) {
        let v = gf_mul(u16::from_le_bytes([d[0], d[1]]), c);
        d.copy_from_slice(&v.to_le_bytes());
    }
}
