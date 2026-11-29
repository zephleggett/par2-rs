//! GF(2^16) Galois Field arithmetic for PAR2
//!
//! This module implements finite field arithmetic over GF(2^16) using the primitive
//! polynomial 0x1100B (x^16 + x^12 + x^3 + x + 1) as specified in the PAR2 standard.
//!
//! The implementation uses precomputed logarithm and exponential tables for efficient
//! multiplication and division operations. Tables are initialized once on first use
//! and are thread-safe.
//!
//! # Kernels
//!
//! Encoding and repair run on [`muladd_rows`], a matrix multiply-accumulate
//! over raw symbol bytes, with one kernel per architecture behind it:
//!
//! - `neon`: AArch64. PMULL with one reduction per eight sources, and nibble
//!   tables for a single source.
//! - `x86`: x86-64. GFNI bit matrices or PSHUFB nibble tables at 128, 256 or
//!   512 bits, chosen at runtime.
//! - `scalar`: everything else, and the bytes that do not fill a vector step.
//!
//! The older `u16` slice functions ([`gf_mul_slice`], [`gf_muladd_column`] and
//! the [`simd`] strategy registry behind them on x86-64) are kept as public
//! API but are no longer used by the library's own pipelines.

// Submodules
pub(crate) mod core;
pub(crate) mod scalar;
pub mod simd;

// Safe NEON kernels with deferred reduction (the AArch64 hot path)
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use neon as kernel;

// Safe x86-64 kernels: GFNI affine and PSHUFB shuffle at 128/256/512 bits
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
use x86 as kernel;

// Everything else: no vector kernel, the shared scalar loop does all the work
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
)))]
use scalar::portable as kernel;

// Region-based processing
pub mod region;

#[cfg(test)]
mod tests;

// Re-export public API from core
pub use core::{debug_assert_tables_initialized, gf_div, gf_mul, gf_pow, init_tables};

use simd::get_registry;

// ======================================================================
// SIMD Batch Operations - Public Dispatch Functions
// ======================================================================

/// Multiply a slice of u16 values by a scalar in GF(2^16) using SIMD when available
///
/// This function automatically selects the best implementation based on runtime CPU feature detection.
/// The SIMD registry automatically selects the optimal strategy based on CPU features.
#[inline]
pub fn gf_mul_slice(scalar: u16, data: &mut [u16]) {
    init_tables(); // Ensure tables are initialized

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    // SAFETY: NEON is a mandatory feature of every AArch64 target Rust's std supports.
    unsafe {
        neon::mul_slice(scalar, bytemuck::cast_slice_mut(data));
    }

    // Use SIMD registry for other platforms
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let registry = get_registry();
        if let Some(strategy) = registry.get_selected() {
            unsafe {
                strategy.mul_slice(scalar, data);
            }
        } else {
            scalar::gf_mul_slice_scalar(scalar, data);
        }
    }
}

/// Multiply-accumulate in GF(2^16) using SIMD when available
///
/// Performs: dst[i] ^= src[i] * scalar for all i
///
/// Automatically selects the best implementation based on runtime CPU features.
#[inline]
pub fn gf_muladd(dst: &mut [u16], src: &[u16], scalar: u16) {
    let len = dst.len().min(src.len());

    #[cfg(target_endian = "little")]
    muladd_multi_bytes(
        bytemuck::cast_slice_mut(&mut dst[..len]),
        &[bytemuck::cast_slice(&src[..len])],
        &[scalar],
    );

    #[cfg(not(target_endian = "little"))]
    scalar::gf_muladd_scalar(&mut dst[..len], &src[..len], scalar);
}

/// A set of coefficients together with whatever the active kernel multiplies
/// with (affine matrices or nibble tables on x86-64; nothing extra elsewhere).
/// Built once per batch, because converting a coefficient costs about as much
/// as multiplying a few hundred bytes.
pub(crate) struct Prepared<'a> {
    coeffs: &'a [u16],
    operands: Vec<u64>,
    /// `u64` words of `operands` per coefficient.
    stride: usize,
}

/// The part of a [`Prepared`] set covering some rows of the coefficient matrix.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub(crate) coeffs: &'a [u16],
    /// Empty for kernels that multiply by the raw coefficients.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) operands: &'a [u64],
}

impl<'a> Prepared<'a> {
    pub(crate) fn new(coeffs: &'a [u16]) -> Self {
        use rayon::prelude::*;
        /// Coefficients converted per parallel task.
        const CHUNK: usize = 1024;

        let stride = kernel::stride();
        let mut operands = vec![0u64; coeffs.len() * stride];
        if stride > 0 {
            if coeffs.len() <= CHUNK {
                kernel::prepare(coeffs, &mut operands);
            } else {
                operands
                    .par_chunks_mut(CHUNK * stride)
                    .zip(coeffs.par_chunks(CHUNK))
                    .for_each(|(out, coeffs)| kernel::prepare(coeffs, out));
            }
        }
        Self {
            coeffs,
            operands,
            stride,
        }
    }

    /// The coefficients in `range`, which must cover whole rows.
    pub(crate) fn rows(&self, range: std::ops::Range<usize>) -> Rows<'_> {
        Rows {
            coeffs: &self.coeffs[range.clone()],
            operands: &self.operands[range.start * self.stride..range.end * self.stride],
        }
    }
}

/// Matrix multiply-accumulate over raw little-endian symbol bytes:
/// `dsts[r] ^= Σ rows[r·n + j] · sources[j]` with `n = sources.len()`.
///
/// This is the workhorse of both encoding and decoding. Every row consumes
/// the same sources, so the kernels split them into byte planes once and
/// reuse that for every row, and they read symbols straight from file bytes,
/// so callers need no `u8` <-> `u16` conversion pass. The kernel handles
/// whole vector steps and the scalar loop finishes whatever is left.
/// `scratch` is working memory the caller keeps between calls.
///
/// All slices must share one even length.
pub(crate) fn muladd_rows(
    dsts: &mut [&mut [u8]],
    sources: &[&[u8]],
    rows: Rows<'_>,
    scratch: &mut Vec<u8>,
) {
    let n = sources.len();
    assert_eq!(
        rows.coeffs.len(),
        dsts.len() * n,
        "one coefficient per (row, source)"
    );
    if n == 0 || dsts.is_empty() {
        return;
    }
    let len = sources[0].len();
    assert!(
        len.is_multiple_of(2),
        "length must be a whole number of symbols"
    );
    assert!(
        sources.iter().all(|s| s.len() == len) && dsts.iter().all(|d| d.len() == len),
        "all blocks must share one length"
    );
    init_tables();

    let body = match kernel::step() {
        0 => 0,
        step => len - len % step,
    };
    if body > 0 {
        kernel::muladd_rows(dsts, sources, rows, body, scratch);
    }
    if body < len {
        scalar::muladd_rows_bytes_from(dsts, sources, rows.coeffs, body);
    }
}

/// Multi-source multiply-accumulate over raw little-endian symbol bytes:
/// `dst ^= Σ coefficients[j] · sources[j]`.
#[cfg(target_endian = "little")]
fn muladd_multi_bytes(dst: &mut [u8], sources: &[&[u8]], coefficients: &[u16]) {
    let prepared = Prepared::new(coefficients);
    muladd_rows(
        &mut [dst],
        sources,
        prepared.rows(0..coefficients.len()),
        &mut Vec::new(),
    );
}

/// Column-wise multiply-accumulate
///
/// For each destination row i: dst[i] ^= source * coefficients[i]
#[inline]
pub fn gf_muladd_column(destinations: &mut [&mut [u16]], source: &[u16], coefficients: &[u16]) {
    init_tables();

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        let mut byte_destinations: Vec<&mut [u8]> = destinations
            .iter_mut()
            .map(|dst| bytemuck::cast_slice_mut::<u16, u8>(dst))
            .collect();
        // SAFETY: NEON is a mandatory feature of every AArch64 target Rust's std supports.
        unsafe {
            neon::muladd_column(
                &mut byte_destinations,
                bytemuck::cast_slice(source),
                coefficients,
            );
        }
    }

    // On x86, use SIMD muladd for each destination row
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let registry = get_registry();
        if let Some(strategy) = registry.get_selected() {
            for (dst, &coeff) in destinations.iter_mut().zip(coefficients.iter()) {
                if coeff != 0 {
                    unsafe {
                        strategy.muladd(dst, source, coeff);
                    }
                }
            }
        } else {
            scalar::gf_muladd_column_scalar(destinations, source, coefficients);
        }
    }
}

/// Multi-source multiply-accumulate
///
/// Accumulates contributions from multiple sources: dst ^= Σ(src[i] * coeff[i])
#[inline]
pub fn gf_muladd_multi(dst: &mut [u16], sources: &[&[u16]], coefficients: &[u16]) {
    assert_eq!(sources.len(), coefficients.len());

    #[cfg(target_endian = "little")]
    {
        let byte_sources: Vec<&[u8]> = sources.iter().map(|s| bytemuck::cast_slice(s)).collect();
        muladd_multi_bytes(bytemuck::cast_slice_mut(dst), &byte_sources, coefficients);
    }

    #[cfg(not(target_endian = "little"))]
    scalar::gf_muladd_multi_scalar(dst, sources, coefficients);
}

/// Convert bytes to u16 values using SIMD when available
///
/// Converts little-endian byte pairs to u16 values.
#[inline]
pub fn bytes_to_u16_simd(bytes: &[u8], output: &mut [u16]) {
    debug_assert_eq!(
        bytes.len(),
        output.len() * 2,
        "bytes.len() must be 2x output.len()"
    );

    // Scalar implementation is sufficient - byte conversion is not a bottleneck
    // compared to GF multiplication operations
    scalar::bytes_to_u16_scalar(bytes, output);
}

/// Convert bytes to u16 while checking if all zeros
///
/// Returns true if every input byte was zero.
pub fn bytes_to_u16_simd_with_zero_flag(bytes: &[u8], output: &mut [u16]) -> bool {
    debug_assert_eq!(
        bytes.len(),
        output.len() * 2,
        "bytes.len() must be 2x output.len()"
    );

    // Scalar implementation with zero check - adequate performance for this operation
    let mut all_zero = true;
    for (i, &pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let val = u16::from_le_bytes(pair);
        output[i] = val;
        if val != 0 {
            all_zero = false;
        }
    }
    all_zero
}

/// Convert u16 values to bytes using SIMD when available
#[inline]
pub fn u16_to_bytes_simd(input: &[u16], bytes: &mut [u8]) {
    debug_assert_eq!(
        bytes.len(),
        input.len() * 2,
        "bytes.len() must be 2x input.len()"
    );

    // For now, use scalar implementation
    scalar::u16_to_bytes_scalar(input, bytes);
}

// ======================================================================
// Configuration and Feature Detection
// ======================================================================

/// Initialize SIMD registry with environment configuration
pub fn configure_simd() {
    // Check for forced strategy from environment
    if let Ok(strategy) = std::env::var("PAR2_SIMD_STRATEGY") {
        simd::init_registry_with_config(Some(&strategy));
    }
}

/// Get list of available SIMD strategies
pub fn list_simd_strategies() -> Vec<(&'static str, simd::Priority)> {
    get_registry().list_available()
}

/// Get currently selected SIMD strategy name
pub fn get_selected_simd_strategy() -> Option<&'static str> {
    get_registry().get_selected().map(|s| s.name())
}

// ======================================================================
// Shuffle2x Format Support
// ======================================================================

/// Check if the current SIMD strategy supports native shuffle2x format
///
/// Shuffle2x format stores data with all low bytes in one half and all high
/// bytes in the other half. This allows more efficient table lookups on x86
/// AVX2, nearly doubling throughput compared to interleaved format.
pub fn supports_shuffle2x() -> bool {
    get_registry()
        .get_selected()
        .map(|s| s.supports_shuffle2x())
        .unwrap_or(false)
}

/// Convert interleaved u16 data to shuffle2x format in place
///
/// Shuffle2x format: within each 256-bit block, all low bytes are in the
/// first 128 bits and all high bytes are in the second 128 bits.
///
/// This should be called once before a sequence of muladd operations.
///
/// # Safety
///
/// This is safe to call on any slice, but the data will only be meaningful
/// if later processed with shuffle2x operations and then converted back.
#[inline]
pub fn prepare_shuffle2x(data: &mut [u16]) {
    if let Some(strategy) = get_registry().get_selected() {
        if strategy.supports_shuffle2x() {
            unsafe {
                strategy.prepare_shuffle2x(data);
            }
        }
    }
}

/// Convert shuffle2x format back to interleaved u16 data in place
///
/// This must be called after shuffle2x operations to restore data to
/// normal interleaved format for reading/writing.
#[inline]
pub fn finish_shuffle2x(data: &mut [u16]) {
    if let Some(strategy) = get_registry().get_selected() {
        if strategy.supports_shuffle2x() {
            unsafe {
                strategy.finish_shuffle2x(data);
            }
        }
    }
}

/// Multiply-accumulate on shuffle2x format data
///
/// Both dst and src must be in shuffle2x format. This is the high-performance
/// path that avoids per-operation format conversion overhead.
#[inline]
pub fn gf_muladd_shuffle2x(dst: &mut [u16], src: &[u16], scalar: u16) {
    init_tables();

    if let Some(strategy) = get_registry().get_selected() {
        if strategy.supports_shuffle2x() {
            unsafe {
                strategy.muladd_shuffle2x(dst, src, scalar);
            }
            return;
        }
    }
    // Fallback to regular muladd if shuffle2x not supported
    gf_muladd(dst, src, scalar);
}

/// Column-wise multiply-accumulate on shuffle2x format data
///
/// For each destination row i: dst[i] ^= source * coefficients[i]
/// Both destinations and source must be in shuffle2x format.
///
/// This is the high-performance path for creation encoding on x86 AVX2,
/// providing ~55% better throughput than the interleaved format.
#[inline]
pub fn gf_muladd_column_shuffle2x(
    destinations: &mut [&mut [u16]],
    source: &[u16],
    coefficients: &[u16],
) {
    init_tables();

    if let Some(strategy) = get_registry().get_selected() {
        if strategy.supports_shuffle2x() {
            for (dst, &coeff) in destinations.iter_mut().zip(coefficients.iter()) {
                if coeff != 0 {
                    unsafe {
                        strategy.muladd_shuffle2x(dst, source, coeff);
                    }
                }
            }
            return;
        }
    }
    // Fallback to regular column muladd if shuffle2x not supported
    gf_muladd_column(destinations, source, coefficients);
}
