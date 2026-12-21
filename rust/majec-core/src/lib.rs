//! majec-core: High-performance EqC builder & junction priors for MAJEC RNA-seq quantification.
//!
//! Replaces the pysam-based eqc_builder.py with a single-pass Rust BAM scanner
//! that builds junction-aware equivalence classes, plus zero-copy CSR kernels for
//! v0.3 empirical coverage-profile junction completeness and subset penalties.

mod bam_processing;
mod bam_processing_lr;
mod exon_index;
mod junction_metrics;
mod junction_priors;

use pyo3::prelude::*;

/// Python module entry point.
#[pymodule]
fn majec_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<exon_index::ExonIntervalIndex>()?;
    m.add_function(wrap_pyfunction!(bam_processing::process_bam, m)?)?;
    m.add_function(wrap_pyfunction!(
        bam_processing_lr::process_bam_long_read,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        junction_metrics::build_junction_metrics,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        junction_priors::fit_coverage_profile_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        junction_priors::calc_junction_completeness_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        junction_priors::calc_subset_penalties_rs,
        m
    )?)?;
    // What process_bam's "junction_counts" holds (since 0.3.0). The majec package
    // refuses a core without it: a 0.2.0 core returns per-record, unweighted counts
    // under the same key, which would otherwise be used and cached as 0.3.0 counts.
    m.add("JUNCTION_COUNT_RULE", "fragment_1/NH")?;
    // Capability marker for the v0.3 zero-copy CSR junction prior kernels. Python uses
    // them only on an exact match, and falls back to its own (bit-identical) NumPy
    // implementation otherwise, so change this whenever a kernel signature or result
    // changes: v2 = NumPy-exact arithmetic, input validation, u_centers argument;
    // v3 = completeness can return the prior-tracking details (with_details).
    m.add("JUNCTION_PRIORS_RULE", "profile_sep_v3")?;
    // Capability marker for the dedicated v0.3 long-read BAM scanner (`--long_read`).
    // lr_v2: filters and multiplicity over all alignments, checked grouping,
    // order-independent (bit-identical) accumulation.
    m.add("LONG_READ_RULE", "lr_v2")?;
    Ok(())
}
