//! Zero-copy CSR kernels for MAJEC v0.3 empirical coverage-profile junction priors:
//!   1. `fit_coverage_profile_rs`: alternating median fit of f(u), h5(d5), h3(d3)
//!   2. `calc_junction_completeness_rs`: profile-weighted, score-sorted completeness
//!   3. `calc_subset_penalties_rs`: profile-aware holistic subset penalties
//!
//! All input arrays are borrowed zero-copy via `pyo3::buffer::PyBuffer` (part of the
//! Python 3.11+ stable ABI). Output arrays are returned as raw `PyBytes` in native
//! endianness for `np.frombuffer` unpacking.
//!
//! Parity contract: every kernel performs the same IEEE-754 operations, in the same
//! order, as the NumPy reference in `majec/utils/junction_profile.py`, so the two
//! backends give bit-identical results. That means NumPy's pairwise summation for
//! `np.sum`, NumPy's linear-interpolation formulas for `np.percentile` and
//! `np.interp`, and the reference's grouping of every product. Change both sides
//! together; `tests/test_v03_coverage_profile.py` asserts exact equality.
//!
//! Inputs are validated before any work (lengths, CSR offsets, index ranges, bin
//! ranges, 1-D native-endian buffers), so malformed input raises `ValueError`
//! instead of panicking. A residual panic is converted to `RuntimeError`: PyO3's
//! `PanicException` derives from `BaseException`, which `multiprocessing.Pool`
//! does not catch, so a panicking worker would hang the run.
//!
//! The GIL is held for the duration of each kernel (they take well under a second
//! per sample), so no Python code can mutate an input buffer while it is read.

use std::panic::{catch_unwind, AssertUnwindSafe};

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

// ---------------------------------------------------------------------------
// Input handling and validation
// ---------------------------------------------------------------------------

/// Borrow a 1-D, C-contiguous, native-endian buffer as a slice, zero-copy.
fn as_slice<'a, T: Element>(buf: &'a PyBuffer<T>, name: &str) -> PyResult<&'a [T]> {
    if buf.dimensions() != 1 {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' must be 1-D, got {} dimensions",
            buf.dimensions()
        )));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' must be C-contiguous"
        )));
    }
    let order = buf.format().to_bytes().first().copied();
    let non_native = if cfg!(target_endian = "little") {
        matches!(order, Some(b'>') | Some(b'!'))
    } else {
        matches!(order, Some(b'<'))
    };
    if non_native && std::mem::size_of::<T>() > 1 {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' is not in native byte order"
        )));
    }
    let len = buf.item_count();
    if len == 0 {
        return Ok(&[]);
    }
    let ptr = buf.buf_ptr() as *const T;
    if (ptr as usize) % std::mem::align_of::<T>() != 0 {
        return Err(PyValueError::new_err(format!(
            "buffer '{name}' is not aligned for its element type"
        )));
    }
    // SAFETY: `PyBuffer<T>` holds the buffer export for `'a`, has verified that the
    // element format matches `T`, and we checked 1-D C-contiguity, byte order and
    // alignment above. The GIL is held while the slice is in use (see module docs).
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn check_len(name: &str, got: usize, want: usize) -> PyResult<()> {
    if got != want {
        return Err(PyValueError::new_err(format!(
            "'{name}' has length {got}, expected {want}"
        )));
    }
    Ok(())
}

/// A CSR offset array for `n_rows` rows over `nnz` entries: length n_rows + 1,
/// starts at 0, never decreases, ends at nnz.
fn check_ptr(name: &str, ptr: &[i32], n_rows: usize, nnz: usize) -> PyResult<()> {
    check_len(name, ptr.len(), n_rows + 1)?;
    if ptr[0] != 0 {
        return Err(PyValueError::new_err(format!("'{name}' must start at 0")));
    }
    for w in ptr.windows(2) {
        if w[1] < w[0] {
            return Err(PyValueError::new_err(format!(
                "'{name}' must be non-decreasing"
            )));
        }
    }
    if ptr[n_rows] as i64 != nnz as i64 {
        return Err(PyValueError::new_err(format!(
            "'{name}' ends at {}, expected {nnz}",
            ptr[n_rows]
        )));
    }
    Ok(())
}

/// Every value in [0, upper).
fn check_index(name: &str, idx: &[i32], upper: usize) -> PyResult<()> {
    if let Some(&v) = idx.iter().find(|&&v| v < 0 || (v as i64) >= upper as i64) {
        return Err(PyValueError::new_err(format!(
            "'{name}' contains {v}, outside [0, {upper})"
        )));
    }
    Ok(())
}

/// Every value < upper (negative allowed, meaning "none").
fn check_index_or_negative(name: &str, idx: &[i32], upper: usize) -> PyResult<()> {
    if let Some(&v) = idx.iter().find(|&&v| (v as i64) >= upper as i64) {
        return Err(PyValueError::new_err(format!(
            "'{name}' contains {v}, expected < {upper}"
        )));
    }
    Ok(())
}

fn check_bins(name: &str, bins: &[u8], n_bins: u8) -> PyResult<()> {
    if let Some(&v) = bins.iter().find(|&&v| v >= n_bins) {
        return Err(PyValueError::new_err(format!(
            "'{name}' contains bin {v}, expected < {n_bins}"
        )));
    }
    Ok(())
}

/// No NaN or infinity (they would make the backends disagree, or break the sorts).
fn check_finite(name: &str, v: &[f64]) -> PyResult<()> {
    if let Some(&x) = v.iter().find(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "'{name}' contains {x}; values must be finite"
        )));
    }
    Ok(())
}

/// A finite scalar parameter, >= 0 (or > 0 when `strict`).
fn check_param(name: &str, x: f64, strict: bool) -> PyResult<()> {
    let ok = x.is_finite() && if strict { x > 0.0 } else { x >= 0.0 };
    if !ok {
        let want = if strict { "> 0" } else { ">= 0" };
        return Err(PyValueError::new_err(format!(
            "'{name}' is {x}; it must be finite and {want}"
        )));
    }
    Ok(())
}

fn check_profile(u_centers: &[f64], f_u: &[f64], h5: &[f64], h3: &[f64]) -> PyResult<()> {
    check_len("u_centers", u_centers.len(), 10)?;
    check_len("f_u", f_u.len(), 10)?;
    check_len("h5", h5.len(), 4)?;
    check_len("h3", h3.len(), 4)?;
    check_finite("u_centers", u_centers)?;
    check_finite("f_u", f_u)?;
    check_finite("h5", h5)?;
    check_finite("h3", h3)?;
    if u_centers.windows(2).any(|w| !(w[1] > w[0])) {
        return Err(PyValueError::new_err(
            "'u_centers' must be strictly increasing",
        ));
    }
    Ok(())
}

/// Run a kernel body, turning a panic into `RuntimeError` (see module docs).
fn guarded<T>(name: &str, f: impl FnOnce() -> T) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        let msg = e
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| e.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown panic".to_string());
        PyRuntimeError::new_err(format!("majec_core {name} failed: {msg}"))
    })
}

/// Convert a slice of primitive scalars into a Python `bytes` object via one memcpy.
fn vec_to_pybytes<'py, T: Copy>(py: Python<'py>, v: &[T]) -> Bound<'py, PyBytes> {
    let byte_len = std::mem::size_of_val(v);
    let raw = if byte_len == 0 {
        &[][..]
    } else {
        // SAFETY: `T` is a plain numeric primitive (`f64`, `i32` or `u8`) with no padding.
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, byte_len) }
    };
    PyBytes::new(py, raw)
}

// ---------------------------------------------------------------------------
// NumPy-exact numerics
// ---------------------------------------------------------------------------

/// `np.sum` of a contiguous float64 array: NumPy's pairwise summation (blocks of
/// 128, eight interleaved accumulators, sequential below eight elements).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let lim = n - (n % 8);
        let mut i = 8;
        while i < lim {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `np.median`: middle value, or the mean of the two middle values. Sorts `buf`.
fn median_inplace(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    debug_assert!(n > 0);
    buf.sort_unstable_by(|a, b| a.total_cmp(b));
    let mid = n / 2;
    if n % 2 == 1 {
        buf[mid]
    } else {
        (buf[mid - 1] + buf[mid]) / 2.0
    }
}

/// `np.percentile(buf, 75)` with the default linear method, including NumPy's
/// two-sided `_lerp` (b - (b - a)(1 - t) for t >= 0.5). Sorts `buf`.
fn percentile75_inplace(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    debug_assert!(n > 0);
    buf.sort_unstable_by(|a, b| a.total_cmp(b));
    let v = ((n - 1) as f64) * 0.75;
    if v >= (n - 1) as f64 {
        return buf[n - 1];
    }
    let lo = v.floor() as usize;
    let t = v - (lo as f64);
    let (a, b) = (buf[lo], buf[lo + 1]);
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// `np.interp(x, xp, fp)` for finite, strictly increasing `xp`.
fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let last = xp.len() - 1;
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[last] {
        return fp[last];
    }
    let mut j = 0;
    while j + 1 < last && x >= xp[j + 1] {
        j += 1;
    }
    if x == xp[j] {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_g_edge(
    u: f64,
    d5b: u8,
    d3b: u8,
    u_centers: &[f64],
    f_u: &[f64],
    h5_eff: &[f64; 4],
    h3_eff: &[f64; 4],
    g_min: f64,
    cap_upper: bool,
) -> f64 {
    let mut g = interp(u, u_centers, f_u) * h5_eff[d5b as usize] * h3_eff[d3b as usize];
    if cap_upper && g > 1.0 {
        g = 1.0;
    }
    if g < g_min {
        g = g_min;
    }
    g
}

/// Exponent applied to a junction's count ratio as a function of its z-score.
#[inline]
fn z_to_exp(z: f64) -> f64 {
    if z >= -1.5 {
        0.2
    } else if z <= -6.0 {
        1.0
    } else {
        let t = (-z - 1.5) / 4.5;
        let v = 0.2 + 0.8 * t.powf(1.5);
        if v < 1.0 {
            v
        } else {
            1.0
        }
    }
}

#[inline]
fn combine_z(wzs: &[f64]) -> f64 {
    const WEIGHTS: [f64; 3] = [0.6, 0.3, 0.1];
    let wn = wzs.len().min(3);
    let mut wsum = 0.0;
    let mut dot = 0.0;
    let mut bad = 0usize;
    for i in 0..wn {
        wsum += WEIGHTS[i];
        dot += WEIGHTS[i] * wzs[i];
        if wzs[i] < -2.0 {
            bad += 1;
        }
    }
    let wz = dot / wsum;
    let adj = if bad <= 1 {
        wz
    } else {
        wz * (1.0 + ((bad - 1) as f64) * 0.15)
    };
    if wzs[0] < adj {
        wzs[0]
    } else {
        adj
    }
}

/// Effective (optionally capped) distance multipliers.
fn effective_h(h5: &[f64], h3: &[f64], cap_d: bool) -> ([f64; 4], [f64; 4]) {
    let mut h5_eff = [1.0f64; 4];
    let mut h3_eff = [1.0f64; 4];
    for i in 0..4 {
        h5_eff[i] = if cap_d && h5[i] > 1.0 { 1.0 } else { h5[i] };
        h3_eff[i] = if cap_d && h3[i] > 1.0 { 1.0 } else { h3[i] };
    }
    (h5_eff, h3_eff)
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/// Fit the separable empirical coverage profile (f_u[10], h5[4], h3[4]) from clean
/// calibration transcripts directly on CSR arrays.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fit_coverage_profile_rs<'py>(
    py: Python<'py>,
    tx_j_ptr_obj: PyBuffer<i32>,
    tx_j_idx_obj: PyBuffer<i32>,
    tx_j_u_bin_obj: PyBuffer<u8>,
    tx_j_d5_bin_obj: PyBuffer<u8>,
    tx_j_d3_bin_obj: PyBuffer<u8>,
    cal_tx_pos_obj: PyBuffer<i32>,
    j_counts_obj: PyBuffer<f64>,
    n_iter: usize,
    n_cal_min: usize,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    usize,
)> {
    let tx_j_ptr = as_slice(&tx_j_ptr_obj, "tx_j_ptr")?;
    let tx_j_idx = as_slice(&tx_j_idx_obj, "tx_j_idx")?;
    let tx_j_u_bin = as_slice(&tx_j_u_bin_obj, "tx_j_u_bin")?;
    let tx_j_d5_bin = as_slice(&tx_j_d5_bin_obj, "tx_j_d5_bin")?;
    let tx_j_d3_bin = as_slice(&tx_j_d3_bin_obj, "tx_j_d3_bin")?;
    let cal_tx_pos = as_slice(&cal_tx_pos_obj, "cal_tx_pos")?;
    let j_counts = as_slice(&j_counts_obj, "j_counts")?;

    if tx_j_ptr.is_empty() {
        return Err(PyValueError::new_err(
            "'tx_j_ptr' must have at least one entry",
        ));
    }
    let n_spliced = tx_j_ptr.len() - 1;
    let nnz = tx_j_idx.len();
    check_ptr("tx_j_ptr", tx_j_ptr, n_spliced, nnz)?;
    check_len("tx_j_u_bin", tx_j_u_bin.len(), nnz)?;
    check_len("tx_j_d5_bin", tx_j_d5_bin.len(), nnz)?;
    check_len("tx_j_d3_bin", tx_j_d3_bin.len(), nnz)?;
    check_index("tx_j_idx", tx_j_idx, j_counts.len())?;
    check_bins("tx_j_u_bin", tx_j_u_bin, 10)?;
    check_bins("tx_j_d5_bin", tx_j_d5_bin, 4)?;
    check_bins("tx_j_d3_bin", tx_j_d3_bin, 4)?;
    check_index("cal_tx_pos", cal_tx_pos, n_spliced)?;
    check_finite("j_counts", j_counts)?;

    let (f_u, h5, h3, n_cal) = guarded("fit_coverage_profile_rs", || {
        // Calibration transcripts with any count and p75(counts) >= 10.
        let mut active: Vec<(usize, usize, f64)> = Vec::new();
        let mut scratch: Vec<f64> = Vec::with_capacity(64);
        for &pos_i32 in cal_tx_pos {
            let pos = pos_i32 as usize;
            let s0 = tx_j_ptr[pos] as usize;
            let s1 = tx_j_ptr[pos + 1] as usize;
            if s1 <= s0 {
                continue;
            }
            scratch.clear();
            scratch.extend(tx_j_idx[s0..s1].iter().map(|&j| j_counts[j as usize]));
            if !scratch.iter().any(|&c| c > 0.0) {
                continue;
            }
            let sum_c = pairwise_sum(&scratch);
            if percentile75_inplace(&mut scratch) < 10.0 {
                continue;
            }
            active.push((s0, s1, sum_c));
        }

        let n_cal = active.len();
        let mut f_u = [1.0f64; 10];
        let mut h5 = [1.0f64; 4];
        let mut h3 = [1.0f64; 4];
        if n_cal < n_cal_min {
            return (f_u, h5, h3, n_cal);
        }

        let mut alphas = vec![0.0f64; n_cal];
        let mut by_u: [Vec<f64>; 10] = std::array::from_fn(|_| Vec::new());
        let mut by_d5: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
        let mut by_d3: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());

        for _ in 0..n_iter {
            // 1. Per-transcript baseline alpha_i = sum(c) / sum(g)
            for (i, &(s0, s1, sum_c)) in active.iter().enumerate() {
                scratch.clear();
                scratch.extend((s0..s1).map(|k| {
                    f_u[tx_j_u_bin[k] as usize]
                        * h5[tx_j_d5_bin[k] as usize]
                        * h3[tx_j_d3_bin[k] as usize]
                }));
                let den = pairwise_sum(&scratch);
                alphas[i] = if den > 0.0 { sum_c / den } else { 0.0 };
            }

            // 2. Update f_u[0..10]
            for v in &mut by_u {
                v.clear();
            }
            for (i, &(s0, s1, _)) in active.iter().enumerate() {
                let a = alphas[i];
                if a <= 0.0 {
                    continue;
                }
                for k in s0..s1 {
                    let c = j_counts[tx_j_idx[k] as usize];
                    let d5b = tx_j_d5_bin[k] as usize;
                    let d3b = tx_j_d3_bin[k] as usize;
                    by_u[tx_j_u_bin[k] as usize].push(c / (a * h5[d5b] * h3[d3b]));
                }
            }
            let mut new_fu = [1.0f64; 10];
            for bi in 0..10 {
                if by_u[bi].len() >= 5 {
                    new_fu[bi] = median_inplace(&mut by_u[bi]);
                }
            }
            let scale = (new_fu[3] + new_fu[4] + new_fu[5] + new_fu[6]) / 4.0;
            if scale > 0.0 {
                for v in &mut new_fu {
                    *v /= scale;
                }
            }
            for bi in 0..10 {
                f_u[bi] = new_fu[bi].clamp(0.01, 5.0);
            }

            // 3. Update h5[0..3] (pin h5[3] = 1.0)
            for v in &mut by_d5 {
                v.clear();
            }
            for (i, &(s0, s1, _)) in active.iter().enumerate() {
                let a = alphas[i];
                if a <= 0.0 {
                    continue;
                }
                for k in s0..s1 {
                    let c = j_counts[tx_j_idx[k] as usize];
                    let ub = tx_j_u_bin[k] as usize;
                    let d3b = tx_j_d3_bin[k] as usize;
                    by_d5[tx_j_d5_bin[k] as usize].push(c / (a * f_u[ub] * h3[d3b]));
                }
            }
            let mut ref5 = if by_d5[3].len() >= 10 {
                median_inplace(&mut by_d5[3])
            } else {
                1.0
            };
            if ref5 <= 0.0 {
                ref5 = 1.0;
            }
            for bi in 0..3 {
                if by_d5[bi].len() >= 10 {
                    h5[bi] = (median_inplace(&mut by_d5[bi]) / ref5).clamp(0.05, 1.5);
                }
            }
            h5[3] = 1.0;

            // 4. Update h3[0..3] (pin h3[3] = 1.0)
            for v in &mut by_d3 {
                v.clear();
            }
            for (i, &(s0, s1, _)) in active.iter().enumerate() {
                let a = alphas[i];
                if a <= 0.0 {
                    continue;
                }
                for k in s0..s1 {
                    let c = j_counts[tx_j_idx[k] as usize];
                    let ub = tx_j_u_bin[k] as usize;
                    let d5b = tx_j_d5_bin[k] as usize;
                    by_d3[tx_j_d3_bin[k] as usize].push(c / (a * f_u[ub] * h5[d5b]));
                }
            }
            let mut ref3 = if by_d3[3].len() >= 10 {
                median_inplace(&mut by_d3[3])
            } else {
                1.0
            };
            if ref3 <= 0.0 {
                ref3 = 1.0;
            }
            for bi in 0..3 {
                if by_d3[bi].len() >= 10 {
                    h3[bi] = (median_inplace(&mut by_d3[bi]) / ref3).clamp(0.05, 1.5);
                }
            }
            h3[3] = 1.0;
        }

        (f_u, h5, h3, n_cal)
    })?;

    Ok((
        vec_to_pybytes(py, &f_u),
        vec_to_pybytes(py, &h5),
        vec_to_pybytes(py, &h3),
        n_cal,
    ))
}

/// Per-transcript details for the prior-tracking reports, built only on request.
/// Three slots per transcript for the worst junctions (padded with -1).
struct CompletenessDetails {
    worst_idx: Vec<i32>,
    worst_z: Vec<f64>,
    worst_exp: Vec<f64>,
    base_cov: Vec<f64>,
    n_obs: Vec<i32>,
    n_comp_j: Vec<i32>,
    /// 1 = RMS baseline, 2 = splice competition used, 4 = no junction observed.
    flags: Vec<u8>,
}

impl CompletenessDetails {
    fn new(n: usize) -> Self {
        CompletenessDetails {
            worst_idx: vec![-1; 3 * n],
            worst_z: vec![f64::NAN; 3 * n],
            worst_exp: vec![f64::NAN; 3 * n],
            base_cov: vec![f64::NAN; n],
            n_obs: vec![0; n],
            n_comp_j: vec![0; n],
            flags: vec![0; n],
        }
    }
}

type DetailBytes<'py> = (
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

/// Compute profile-weighted, score-sorted junction completeness penalties for all
/// spliced transcripts in CSR form. With `with_details`, also return the arrays the
/// prior-tracking reports need (see `CompletenessDetails`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn calc_junction_completeness_rs<'py>(
    py: Python<'py>,
    tx_j_ptr_obj: PyBuffer<i32>,
    tx_j_idx_obj: PyBuffer<i32>,
    tx_has_geom_obj: PyBuffer<u8>,
    tx_j_u_obj: PyBuffer<f64>,
    tx_j_d5_bin_obj: PyBuffer<u8>,
    tx_j_d3_bin_obj: PyBuffer<u8>,
    j_counts_obj: PyBuffer<f64>,
    j_comp_ptr_obj: PyBuffer<i32>,
    j_comp_idx_obj: PyBuffer<i32>,
    j_has_comp_obj: PyBuffer<u8>,
    u_centers_obj: PyBuffer<f64>,
    f_u_obj: PyBuffer<f64>,
    h5_obj: PyBuffer<f64>,
    h3_obj: PyBuffer<f64>,
    min_penalty: f64,
    overdispersion: f64,
    pseudocount: f64,
    g_min: f64,
    cap_upper: bool,
    cap_d: bool,
    min_nj_profile: usize,
    with_details: bool,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    (usize, usize, usize, usize, usize, usize, usize, usize),
    Option<DetailBytes<'py>>,
)> {
    let tx_j_ptr = as_slice(&tx_j_ptr_obj, "tx_j_ptr")?;
    let tx_j_idx = as_slice(&tx_j_idx_obj, "tx_j_idx")?;
    let tx_has_geom = as_slice(&tx_has_geom_obj, "tx_has_geom")?;
    let tx_j_u = as_slice(&tx_j_u_obj, "tx_j_u")?;
    let tx_j_d5_bin = as_slice(&tx_j_d5_bin_obj, "tx_j_d5_bin")?;
    let tx_j_d3_bin = as_slice(&tx_j_d3_bin_obj, "tx_j_d3_bin")?;
    let j_counts = as_slice(&j_counts_obj, "j_counts")?;
    let j_comp_ptr = as_slice(&j_comp_ptr_obj, "j_comp_ptr")?;
    let j_comp_idx = as_slice(&j_comp_idx_obj, "j_comp_idx")?;
    let j_has_comp = as_slice(&j_has_comp_obj, "j_has_comp")?;
    let u_centers = as_slice(&u_centers_obj, "u_centers")?;
    let f_u = as_slice(&f_u_obj, "f_u")?;
    let h5 = as_slice(&h5_obj, "h5")?;
    let h3 = as_slice(&h3_obj, "h3")?;

    let n_spliced = tx_has_geom.len();
    let n_junc = j_counts.len();
    let nnz = tx_j_idx.len();
    check_ptr("tx_j_ptr", tx_j_ptr, n_spliced, nnz)?;
    check_len("tx_j_u", tx_j_u.len(), nnz)?;
    check_len("tx_j_d5_bin", tx_j_d5_bin.len(), nnz)?;
    check_len("tx_j_d3_bin", tx_j_d3_bin.len(), nnz)?;
    check_index("tx_j_idx", tx_j_idx, n_junc)?;
    check_bins("tx_j_d5_bin", tx_j_d5_bin, 4)?;
    check_bins("tx_j_d3_bin", tx_j_d3_bin, 4)?;
    check_ptr("j_comp_ptr", j_comp_ptr, n_junc, j_comp_idx.len())?;
    check_index("j_comp_idx", j_comp_idx, n_junc)?;
    check_len("j_has_comp", j_has_comp.len(), n_junc)?;
    check_profile(u_centers, f_u, h5, h3)?;
    check_finite("j_counts", j_counts)?;
    check_finite("tx_j_u", tx_j_u)?;
    check_param("min_penalty", min_penalty, false)?;
    check_param("overdispersion", overdispersion, false)?;
    check_param("pseudocount", pseudocount, false)?;
    check_param("g_min", g_min, true)?;

    let (penalties, z_scores, stats, det) = guarded("calc_junction_completeness_rs", || {
        let (h5_eff, h3_eff) = effective_h(h5, h3, cap_d);

        // Median of the non-zero competitor counts, once per junction.
        let mut comp_med = vec![-1.0f64; n_junc];
        let mut comp_buf: Vec<f64> = Vec::with_capacity(32);
        for jid in 0..n_junc {
            if j_has_comp[jid] == 0 {
                continue;
            }
            let c0 = j_comp_ptr[jid] as usize;
            let c1 = j_comp_ptr[jid + 1] as usize;
            comp_buf.clear();
            for k in c0..c1 {
                let v = j_counts[j_comp_idx[k] as usize];
                if v > 0.0 {
                    comp_buf.push(v);
                }
            }
            if !comp_buf.is_empty() {
                comp_med[jid] = median_inplace(&mut comp_buf);
            }
        }

        let mut penalties = vec![1.0f64; n_spliced];
        let mut z_scores = vec![0.0f64; n_spliced];

        let mut n_none = 0usize;
        let mut n_rms = 0usize;
        let mut n_comp = 0usize;
        let mut n_complete = 0usize;
        let mut n_partial = 0usize;
        let mut n_mild = 0usize;
        let mut n_mod = 0usize;
        let mut n_sev = 0usize;

        let mut counts_buf: Vec<f64> = Vec::with_capacity(64);
        let mut g_buf: Vec<f64> = Vec::with_capacity(64);
        let mut rates_good: Vec<f64> = Vec::with_capacity(64);
        let mut rates_all_nz: Vec<f64> = Vec::with_capacity(64);
        let mut sort_buf: Vec<f64> = Vec::with_capacity(64);
        let mut exp_buf: Vec<f64> = Vec::with_capacity(64);
        let mut z_buf: Vec<f64> = Vec::with_capacity(64);
        let mut score_buf: Vec<f64> = Vec::with_capacity(64);
        let mut idx_buf: Vec<usize> = Vec::with_capacity(64);
        let mut det = if with_details {
            Some(CompletenessDetails::new(n_spliced))
        } else {
            None
        };

        for pos in 0..n_spliced {
            let s0 = tx_j_ptr[pos] as usize;
            let s1 = tx_j_ptr[pos + 1] as usize;
            let n_exp = s1 - s0;
            if n_exp == 0 {
                // No annotated junctions: nothing to test (the CSR builder never emits
                // these; the reference skips them the same way).
                continue;
            }

            counts_buf.clear();
            counts_buf.extend(tx_j_idx[s0..s1].iter().map(|&j| j_counts[j as usize]));
            let n_obs = counts_buf.iter().filter(|&&c| c > 0.0).count();
            if n_obs == 0 {
                penalties[pos] = min_penalty;
                z_scores[pos] = -10.0;
                n_none += 1;
                n_sev += 1;
                if let Some(d) = det.as_mut() {
                    for t in 0..n_exp.min(3) {
                        d.worst_idx[3 * pos + t] = t as i32;
                    }
                    d.flags[pos] = 4;
                }
                continue;
            }

            let use_prof = tx_has_geom[pos] != 0 && n_exp >= min_nj_profile;
            g_buf.clear();
            rates_good.clear();
            rates_all_nz.clear();
            for i in 0..n_exp {
                let k = s0 + i;
                let g = if use_prof {
                    eval_g_edge(
                        tx_j_u[k],
                        tx_j_d5_bin[k],
                        tx_j_d3_bin[k],
                        u_centers,
                        f_u,
                        &h5_eff,
                        &h3_eff,
                        g_min,
                        cap_upper,
                    )
                } else {
                    1.0
                };
                g_buf.push(g);
                let c = counts_buf[i];
                if c > 0.0 {
                    let r = c / g;
                    rates_all_nz.push(r);
                    if g >= 0.25 {
                        rates_good.push(r);
                    }
                }
            }

            // Rates stay in junction order: the RMS below sums them in that order.
            let rates = if !rates_good.is_empty() {
                &rates_good
            } else {
                &rates_all_nz
            };
            sort_buf.clear();
            sort_buf.extend_from_slice(rates);
            let mut base_cov = median_inplace(&mut sort_buf);
            let max_rate = sort_buf[sort_buf.len() - 1];
            let used_rms = max_rate > 50.0 * base_cov;
            if used_rms {
                sort_buf.clear();
                sort_buf.extend(rates.iter().map(|&r| r * r));
                base_cov = (pairwise_sum(&sort_buf) / (rates.len() as f64)).sqrt();
                n_rms += 1;
            }

            exp_buf.clear();
            z_buf.clear();
            score_buf.clear();
            idx_buf.clear();

            let is_single = n_exp == 1;
            let mut used_comp = false;
            let mut n_comp_j = 0i32;
            for i in 0..n_exp {
                let jid = tx_j_idx[s0 + i] as usize;
                let mut exp = base_cov * g_buf[i];
                let has_c = j_has_comp[jid] != 0;
                if has_c {
                    n_comp_j += 1;
                    let cm = comp_med[jid];
                    if cm > 0.0 && (is_single || cm > exp) {
                        exp = cm;
                        used_comp = true;
                    }
                }
                let eff_od = if has_c {
                    overdispersion * 0.5
                } else {
                    overdispersion
                };
                let sd = (exp + eff_od * (exp * exp)).sqrt() + 1e-6;
                let c = counts_buf[i];
                let z = (c - exp) / sd;
                let pjs = if c < exp {
                    ((c + pseudocount) / (exp + pseudocount)).powf(z_to_exp(z))
                } else {
                    1.0
                };
                exp_buf.push(exp);
                z_buf.push(z);
                score_buf.push(pjs);
                idx_buf.push(i);
            }
            if used_comp {
                n_comp += 1;
            }

            // np.lexsort((z, score)): by score, then z, then position (stable). Equal
            // values compare equal (-0.0 == 0.0, so normalize the sign of zero), as in
            // NumPy; total_cmp is a total order, which sort_by requires (inputs are
            // finite, so it orders exactly as partial_cmp would).
            let cmp = |x: f64, y: f64| (x + 0.0).total_cmp(&(y + 0.0));
            idx_buf.sort_by(|&a, &b| {
                cmp(score_buf[a], score_buf[b])
                    .then_with(|| cmp(z_buf[a], z_buf[b]))
                    .then_with(|| a.cmp(&b))
            });

            let k_w = n_exp.min(3);
            let mut wzs = [0.0f64; 3];
            for t in 0..k_w {
                wzs[t] = z_buf[idx_buf[t]];
            }
            let comb_z = combine_z(&wzs[..k_w]);

            let i0 = idx_buf[0];
            let wc = counts_buf[i0];
            let we = exp_buf[i0];
            let score = if wc < we {
                ((wc + pseudocount) / (we + pseudocount)).powf(z_to_exp(comb_z))
            } else {
                1.0
            };
            penalties[pos] = if score > min_penalty {
                score
            } else {
                min_penalty
            };
            z_scores[pos] = comb_z;
            if let Some(d) = det.as_mut() {
                for t in 0..k_w {
                    let i = idx_buf[t];
                    d.worst_idx[3 * pos + t] = i as i32;
                    d.worst_z[3 * pos + t] = z_buf[i];
                    d.worst_exp[3 * pos + t] = exp_buf[i];
                }
                d.base_cov[pos] = base_cov;
                d.n_obs[pos] = n_obs as i32;
                d.n_comp_j[pos] = n_comp_j;
                d.flags[pos] = u8::from(used_rms) | (u8::from(used_comp) << 1);
            }

            if n_obs == n_exp && comb_z > -2.0 {
                n_complete += 1;
            } else {
                n_partial += 1;
            }
            if comb_z > -2.0 {
                n_mild += 1;
            } else if comb_z > -4.0 {
                n_mod += 1;
            } else {
                n_sev += 1;
            }
        }

        (
            penalties,
            z_scores,
            (
                n_none, n_rms, n_comp, n_complete, n_partial, n_mild, n_mod, n_sev,
            ),
            det,
        )
    })?;

    let det_bytes = det.map(|d| {
        (
            vec_to_pybytes(py, &d.worst_idx),
            vec_to_pybytes(py, &d.worst_z),
            vec_to_pybytes(py, &d.worst_exp),
            vec_to_pybytes(py, &d.base_cov),
            vec_to_pybytes(py, &d.n_obs),
            vec_to_pybytes(py, &d.n_comp_j),
            vec_to_pybytes(py, &d.flags),
        )
    });
    Ok((
        vec_to_pybytes(py, &penalties),
        vec_to_pybytes(py, &z_scores),
        stats,
        det_bytes,
    ))
}

/// Compute profile-aware holistic subset penalties, using stamp arrays instead of
/// per-subset hash sets.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn calc_subset_penalties_rs<'py>(
    py: Python<'py>,
    mod_counts_obj: PyBuffer<f64>,
    j_counts_obj: PyBuffer<f64>,
    sub_tx_id_obj: PyBuffer<i32>,
    sub_j_ptr_obj: PyBuffer<i32>,
    sub_j_idx_obj: PyBuffer<i32>,
    tid_to_spliced_obj: PyBuffer<i32>,
    tx_j_ptr_obj: PyBuffer<i32>,
    tx_j_idx_obj: PyBuffer<i32>,
    tx_has_geom_obj: PyBuffer<u8>,
    tx_j_u_obj: PyBuffer<f64>,
    tx_j_d5_bin_obj: PyBuffer<u8>,
    tx_j_d3_bin_obj: PyBuffer<u8>,
    j_tx_ptr_obj: PyBuffer<i32>,
    j_tx_idx_obj: PyBuffer<i32>,
    u_centers_obj: PyBuffer<f64>,
    f_u_obj: PyBuffer<f64>,
    h5_obj: PyBuffer<f64>,
    h3_obj: PyBuffer<f64>,
    min_penalty: f64,
    subset_evidence_threshold: f64,
    overdispersion: f64,
    confidence_threshold: f64,
    expression_scale_factor: f64,
    g_sub_min: f64,
    cap_upper: bool,
    cap_d: bool,
) -> PyResult<(
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
)> {
    let mod_counts = as_slice(&mod_counts_obj, "mod_counts")?;
    let j_counts = as_slice(&j_counts_obj, "j_counts")?;
    let sub_tx_id = as_slice(&sub_tx_id_obj, "sub_tx_id")?;
    let sub_j_ptr = as_slice(&sub_j_ptr_obj, "sub_j_ptr")?;
    let sub_j_idx = as_slice(&sub_j_idx_obj, "sub_j_idx")?;
    let tid_to_spliced = as_slice(&tid_to_spliced_obj, "tid_to_spliced")?;
    let tx_j_ptr = as_slice(&tx_j_ptr_obj, "tx_j_ptr")?;
    let tx_j_idx = as_slice(&tx_j_idx_obj, "tx_j_idx")?;
    let tx_has_geom = as_slice(&tx_has_geom_obj, "tx_has_geom")?;
    let tx_j_u = as_slice(&tx_j_u_obj, "tx_j_u")?;
    let tx_j_d5_bin = as_slice(&tx_j_d5_bin_obj, "tx_j_d5_bin")?;
    let tx_j_d3_bin = as_slice(&tx_j_d3_bin_obj, "tx_j_d3_bin")?;
    let j_tx_ptr = as_slice(&j_tx_ptr_obj, "j_tx_ptr")?;
    let j_tx_idx = as_slice(&j_tx_idx_obj, "j_tx_idx")?;
    let u_centers = as_slice(&u_centers_obj, "u_centers")?;
    let f_u = as_slice(&f_u_obj, "f_u")?;
    let h5 = as_slice(&h5_obj, "h5")?;
    let h3 = as_slice(&h3_obj, "h3")?;

    let n_total = mod_counts.len();
    let n_junc = j_counts.len();
    let n_spliced = tx_has_geom.len();
    let n_sub = sub_tx_id.len();
    let nnz = tx_j_idx.len();
    check_ptr("sub_j_ptr", sub_j_ptr, n_sub, sub_j_idx.len())?;
    check_index("sub_j_idx", sub_j_idx, n_junc)?;
    if tid_to_spliced.len() < n_total {
        return Err(PyValueError::new_err(format!(
            "'tid_to_spliced' has length {}, expected at least {n_total}",
            tid_to_spliced.len()
        )));
    }
    check_index_or_negative("tid_to_spliced", tid_to_spliced, n_spliced)?;
    check_ptr("tx_j_ptr", tx_j_ptr, n_spliced, nnz)?;
    check_len("tx_j_u", tx_j_u.len(), nnz)?;
    check_len("tx_j_d5_bin", tx_j_d5_bin.len(), nnz)?;
    check_len("tx_j_d3_bin", tx_j_d3_bin.len(), nnz)?;
    check_index("tx_j_idx", tx_j_idx, n_junc)?;
    check_bins("tx_j_d5_bin", tx_j_d5_bin, 4)?;
    check_bins("tx_j_d3_bin", tx_j_d3_bin, 4)?;
    // Transcript ids in j_tx_idx outside [0, n_total) are skipped, as in the reference.
    check_ptr("j_tx_ptr", j_tx_ptr, n_junc, j_tx_idx.len())?;
    check_profile(u_centers, f_u, h5, h3)?;
    check_finite("mod_counts", mod_counts)?;
    check_finite("j_counts", j_counts)?;
    check_finite("tx_j_u", tx_j_u)?;
    check_param("min_penalty", min_penalty, false)?;
    check_param(
        "subset_evidence_threshold",
        subset_evidence_threshold,
        false,
    )?;
    check_param("overdispersion", overdispersion, false)?;
    check_param("confidence_threshold", confidence_threshold, true)?;
    check_param("expression_scale_factor", expression_scale_factor, false)?;
    check_param("g_sub_min", g_sub_min, true)?;

    let (out_pen, out_z, out_eval) = guarded("calc_subset_penalties_rs", || {
        let mut out_pen = vec![1.0f64; n_sub];
        let mut out_z = vec![f64::NAN; n_sub];
        let mut out_eval = vec![0u8; n_sub];
        if n_sub == 0 {
            return (out_pen, out_z, out_eval);
        }

        let (h5_eff, h3_eff) = effective_h(h5, h3, cap_d);

        // g_sub on every transcript->junction edge (flat for < 2 junctions or no geometry).
        let mut g_sub_edges = vec![1.0f64; nnz];
        for sp in 0..n_spliced {
            let e0 = tx_j_ptr[sp] as usize;
            let e1 = tx_j_ptr[sp + 1] as usize;
            if tx_has_geom[sp] == 0 || (e1 - e0) < 2 {
                continue;
            }
            for e in e0..e1 {
                g_sub_edges[e] = eval_g_edge(
                    tx_j_u[e],
                    tx_j_d5_bin[e],
                    tx_j_d3_bin[e],
                    u_centers,
                    f_u,
                    &h5_eff,
                    &h3_eff,
                    g_sub_min,
                    cap_upper,
                );
            }
        }

        // j_cot[j] = j_counts[j] / sum_{t in T(j)} mod[t]; the sum is np.sum over the
        // junction's transcripts in order, with 0 for an out-of-range id.
        let mut j_cot = vec![0.0f64; n_junc];
        let mut seg_buf: Vec<f64> = Vec::with_capacity(64);
        for jid in 0..n_junc {
            let c = j_counts[jid];
            let jt0 = j_tx_ptr[jid] as usize;
            let jt1 = j_tx_ptr[jid + 1] as usize;
            if c <= 0.0 || jt1 == jt0 {
                continue;
            }
            seg_buf.clear();
            seg_buf.extend(j_tx_idx[jt0..jt1].iter().map(|&t| {
                if t >= 0 && (t as usize) < n_total {
                    mod_counts[t as usize]
                } else {
                    0.0
                }
            }));
            let tot = pairwise_sum(&seg_buf);
            if tot > 0.0 {
                j_cot[jid] = c / tot;
            }
        }

        let mut j_mark = vec![0u32; n_junc];
        let mut tx_mark = vec![0u32; n_total];
        let mut rate = vec![0.0f64; n_total];
        let mut has_rate = vec![0u32; n_total];
        let mut contribs: Vec<usize> = Vec::with_capacity(64);
        let mut stamp: u32 = 0;

        for si in 0..n_sub {
            let sub_i32 = sub_tx_id[si];
            if sub_i32 < 0 || (sub_i32 as usize) >= n_total {
                continue;
            }
            let sub_id = sub_i32 as usize;
            if mod_counts[sub_id] == 0.0 {
                continue;
            }
            let sj0 = sub_j_ptr[si] as usize;
            let sj1 = sub_j_ptr[si + 1] as usize;
            let n_sh = sj1 - sj0;
            if n_sh == 0 {
                continue;
            }

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                j_mark.fill(0);
                tx_mark.fill(0);
                has_rate.fill(0);
                stamp = 1;
            }

            // Contributors: every other transcript through a shared junction, in order.
            contribs.clear();
            tx_mark[sub_id] = stamp;
            for k in sj0..sj1 {
                let j = sub_j_idx[k] as usize;
                j_mark[j] = stamp;
                for m in (j_tx_ptr[j] as usize)..(j_tx_ptr[j + 1] as usize) {
                    let t = j_tx_idx[m];
                    if t >= 0 && (t as usize) < n_total && tx_mark[t as usize] != stamp {
                        tx_mark[t as usize] = stamp;
                        contribs.push(t as usize);
                    }
                }
            }
            if contribs.is_empty() {
                out_eval[si] = 1;
                out_pen[si] = 1.0;
                continue;
            }

            // Each contributor's debiased rate over its independent (unshared) junctions.
            let mut any_rate = false;
            for &tid in &contribs {
                let sp_i32 = tid_to_spliced[tid];
                if sp_i32 < 0 {
                    continue;
                }
                let sp = sp_i32 as usize;
                let target_expr = mod_counts[tid];
                let mut num = 0.0;
                let mut den = 0.0;
                let mut has_indep = false;
                for e in (tx_j_ptr[sp] as usize)..(tx_j_ptr[sp + 1] as usize) {
                    let j = tx_j_idx[e] as usize;
                    if j_mark[j] != stamp {
                        has_indep = true;
                        den += g_sub_edges[e];
                        let cot = j_cot[j];
                        if cot > 0.0 {
                            num += cot * target_expr;
                        }
                    }
                }
                if has_indep && den > 0.0 {
                    rate[tid] = num / den;
                    has_rate[tid] = stamp;
                    any_rate = true;
                }
            }
            if !any_rate {
                out_eval[si] = 1;
                out_pen[si] = 1.0;
                continue;
            }

            // Expected and actual evidence on the shared junctions, in the reference's
            // order: shared junction, then its transcripts.
            let mut tot_exp = 0.0;
            let mut act_tot = 0.0;
            for k in sj0..sj1 {
                let j = sub_j_idx[k] as usize;
                act_tot += j_counts[j];
                for m in (j_tx_ptr[j] as usize)..(j_tx_ptr[j + 1] as usize) {
                    let t = j_tx_idx[m];
                    if t < 0 || (t as usize) >= n_total || has_rate[t as usize] != stamp {
                        continue;
                    }
                    let tid = t as usize;
                    // g on this contributor's edge to j (the last one, should j repeat);
                    // 1.0 if it has none.
                    let sp = tid_to_spliced[tid] as usize;
                    let mut g = 1.0;
                    for e in (tx_j_ptr[sp] as usize)..(tx_j_ptr[sp + 1] as usize) {
                        if tx_j_idx[e] as usize == j {
                            g = g_sub_edges[e];
                        }
                    }
                    tot_exp += rate[tid] * g;
                }
            }

            tot_exp *= subset_evidence_threshold;
            let excess = act_tot - tot_exp;
            let z = if tot_exp <= 0.0 {
                if excess > 0.0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                let mb = tot_exp / (n_sh as f64);
                let eff_od = overdispersion * (1.0 + expression_scale_factor / (mb + 1e-6));
                let sd = (tot_exp + eff_od * (tot_exp * tot_exp)).sqrt();
                excess / (sd + 1e-6)
            };

            let pf = if z < 0.0 {
                min_penalty
            } else if z < confidence_threshold {
                min_penalty + (1.0 - min_penalty) * (z / confidence_threshold)
            } else {
                1.0
            };

            out_eval[si] = 1;
            out_pen[si] = pf;
            out_z[si] = z;
        }

        (out_pen, out_z, out_eval)
    })?;

    Ok((
        vec_to_pybytes(py, &out_pen),
        vec_to_pybytes(py, &out_z),
        vec_to_pybytes(py, &out_eval),
    ))
}
