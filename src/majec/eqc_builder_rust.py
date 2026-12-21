"""
Python wrapper for the Rust-based EqC builder (majec_core).

Drop-in replacement for eqc_builder.run_junction_eqc_builder().
Falls back to the pure-Python pysam implementation if the Rust module
is not installed.

Usage in pipeline.py:
    # Replace:
    #   from majec.eqc_builder import run_junction_eqc_builder
    # With:
    #   from majec.eqc_builder_rust import run_junction_eqc_builder
"""

import logging
import time

import numpy as np
import pandas as pd

try:
    import majec_core

    RUST_AVAILABLE = True
except ImportError:
    majec_core = None
    RUST_AVAILABLE = False

# The junction-count rule this version of majec needs from the compiled core
# (per fragment, weighted 1/NH; since 0.3.0). A majec-core older than 0.3.0
# counts per alignment record under the same result key and does not export the
# constant, so it is refused rather than silently used.
JUNCTION_COUNT_RULE = "fragment_1/NH"
LONG_READ_RULE = "lr_v2"

# The short-read scanner's no-NH mode predates --long_read, which supersedes it.
DERIVE_MULTIPLICITY_DEPRECATED = (
    "The short-read scanner's no-NH mode (multiplicity derived from read names, "
    "switched on for BAMs without NH tags or by --derive_multiplicity) is deprecated "
    "and will be removed in 0.4.0, together with --derive_multiplicity. BAMs without "
    "NH tags usually come from long-read aligners such as minimap2 or pbmm2: run "
    "them with --long_read."
)


def rust_long_read_available():
    """Return True if the installed majec_core exposes the v0.3 dedicated long-read scanner."""
    return (
        majec_core is not None
        and getattr(majec_core, "LONG_READ_RULE", None) == LONG_READ_RULE
    )


def core_incompatibility():
    """None if the installed majec_core is usable, else the reason it is not."""
    if majec_core is None:
        return None
    rule = getattr(majec_core, "JUNCTION_COUNT_RULE", None)
    if rule == JUNCTION_COUNT_RULE:
        return None
    return (
        f"the installed majec-core counts junctions as {rule or 'per alignment record (0.2.0 or older)'}, "
        f"but this version of majec needs '{JUNCTION_COUNT_RULE}'. Upgrade it with "
        f"`pip install -U majec-core` (or uninstall it to use the slower pure-Python builder)."
    )


def builder_provenance():
    """Describe the EqC builder this process will use, for the log and the run manifest.

    majec_core is a separately installed compiled distribution. It does not
    track the Python source, so the majec version alone cannot say which build
    produced a run. Record the distribution version and a hash of the loaded
    binary, or the pysam version when the pure-Python fallback is in use.
    """
    if not RUST_AVAILABLE:
        try:
            import pysam

            pysam_version = pysam.__version__
        except ImportError:
            pysam_version = None
        return {"builder": "python (pysam fallback)", "pysam_version": pysam_version}

    import glob
    import hashlib
    import os
    from importlib import metadata

    try:
        version = metadata.version("majec-core")
    except metadata.PackageNotFoundError:
        version = getattr(majec_core, "__version__", None)
    path = majec_core.__file__ or ""
    if path.endswith((".so", ".pyd")):
        binary = path
    else:
        pkg_dir = os.path.dirname(path)
        found = sorted(
            glob.glob(os.path.join(pkg_dir, "*.so"))
            + glob.glob(os.path.join(pkg_dir, "*.pyd"))
        )
        binary = found[0] if found else None
    digest = None
    if binary:
        h = hashlib.sha256()
        with open(binary, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
    return {
        "builder": "rust (majec_core)",
        "majec_core_version": version,
        "majec_core_binary": binary,
        "majec_core_sha256": digest,
    }


def _attach_gene_bodies(rust_index, gene_bodies, te_feature_mask, log_prefix):
    """Attach gene-body / gene-exon spans for the scan-time pre-mRNA / gDNA counters.

    The TE mask keeps TE features out of the gene-exon spans, so a read antisense to
    an intronic TE is counted as intronic antisense, not exonic antisense.
    """
    mask = (
        np.ascontiguousarray(te_feature_mask, dtype=np.uint8)
        if te_feature_mask is not None
        else None
    )
    rust_index.set_gene_bodies(gene_bodies, te_feature_mask=mask)
    logging.info(
        f"{log_prefix}  Rust gene-body QC index attached: {len(gene_bodies):,} genes"
        f"{'' if mask is not None else ' (no TE mask: every feature counts as a gene exon)'}"
    )


def ensure_rust_exon_index(
    exon_index, log_prefix="", gene_bodies=None, te_feature_mask=None
):
    """Convert Python ExonIntervalIndex to Rust once so forked workers share it."""
    if not RUST_AVAILABLE or exon_index is None:
        return exon_index
    if isinstance(exon_index, majec_core.ExonIntervalIndex):
        if (
            gene_bodies
            and hasattr(exon_index, "set_gene_bodies")
            and not getattr(exon_index, "has_gene_bodies", False)
        ):
            _attach_gene_bodies(exon_index, gene_bodies, te_feature_mask, log_prefix)
        return exon_index

    logging.info(f"{log_prefix}Converting Python ExonIntervalIndex to Rust...")
    exon_records = []
    for (chrom, strand_val), bin_map in exon_index.bins.items():
        strand = strand_val if isinstance(strand_val, str) else chr(strand_val)
        seen = set()
        for bin_idx, intervals in bin_map.items():
            for start, end, tx_int in intervals:
                key3 = (start, end, tx_int)
                if key3 not in seen:
                    seen.add(key3)
                    exon_records.append((tx_int, chrom, start, end, strand))
    rust_index = majec_core.ExonIntervalIndex.from_annotation(exon_records)
    logging.info(f"{log_prefix}  Rust exon index built: {rust_index.n_exons:,} exons")
    if gene_bodies and hasattr(rust_index, "set_gene_bodies"):
        _attach_gene_bodies(rust_index, gene_bodies, te_feature_mask, log_prefix)
    return rust_index


def prepare_junction_unstranded_for_rust(junction_unstranded):
    """Convert any set values in junction_unstranded to lists once for PyO3.

    Only when the compiled builder will run: the pure-Python builder needs the
    sets (set.intersection), so without majec_core the lookup is left as is."""
    if not RUST_AVAILABLE:
        return junction_unstranded
    if not junction_unstranded:
        return {}
    first_val = next(iter(junction_unstranded.values()))
    if isinstance(first_val, list):
        return junction_unstranded
    return {
        k: (list(v) if isinstance(v, set) else v)
        for k, v in junction_unstranded.items()
    }


# multiplicity by read name needs a whole-file alignment buffer and an AS filter
# that the pysam builder does not implement. Rather than accept the options and
# quietly return the pre-0.2.0 answer — every read unique, every secondary
# discarded — the fallback refuses them.
#
# 'off' and 'auto' pass through. 'off' is exactly what the pysam builder does,
# and 'auto' cannot probe from here, so it degrades to 'off'; the pysam scan
# warns on its own if the BAM turns out to carry no NH.
def _reject_lr_options(
    derive_multiplicity, lr_score_ratio, lr_min_mapq, long_read=False
):
    asked = []
    if long_read:
        asked.append("--long_read")
    if derive_multiplicity is True:
        asked.append("--derive_multiplicity on")
    if lr_score_ratio:
        asked.append(f"--lr_score_ratio {lr_score_ratio}")
    if lr_min_mapq:
        asked.append(f"--lr_min_mapq {lr_min_mapq}")
    if asked:
        raise RuntimeError(
            f"{', '.join(asked)} requires the compiled majec_core extension, "
            "which is not installed. The pure-Python (pysam) builder reads "
            "multiplicity off the NH tag only and cannot honour these options. "
            "Install majec_core, or drop them and accept that reads without NH "
            "will all be counted as unique mappers."
        )


def run_junction_eqc_builder(
    bam_path,
    exon_index,
    junction_unstranded,
    string_to_int,
    junction_map,
    junction_int_to_string,
    junction_string_to_int,
    strandedness=2,
    paired_end=True,
    min_mapq=30,
    sample_name=None,
    use_alignment_scoring=False,
    as_temperature=10.0,
    derive_multiplicity=None,
    lr_score_ratio=0.0,
    lr_min_mapq=None,
    long_read=False,
    lr_junc_slop=5,
    lr_term_slop=50,
    lr_indel_merge=20,
    lr_use_ts_strand=True,
    lr_fsm_prefer=False,
    lr_max_de_diff=None,
    lr_max_edit_diff=None,
    lr_te_min_frac=0.0,
    te_feature_mask=None,
    gene_bodies=None,
):
    """
    High-level entry point: BAM -> standard pipeline payload.

    Drop-in replacement for eqc_builder.run_junction_eqc_builder().
    If the Rust module is available and exon_index is a Rust ExonIntervalIndex,
    uses the fast Rust path. Otherwise falls back to pure Python.

    Returns:
        dict with keys matching the Python version:
            'unique_mapper_groups': {tuple: count}
            'initial_unique_counts': pd.Series
            'multimapper_classes': {frozenset: count}
            'initial_multimapper_counts': pd.Series
            'junction_metrics': dict
            'has_multimapper_data': True
            'stats': dict
    """
    # Fall back to Python if Rust not available
    if not RUST_AVAILABLE:
        _reject_lr_options(
            derive_multiplicity, lr_score_ratio, lr_min_mapq, long_read=long_read
        )
        logging.warning("majec_core not installed, falling back to Python eqc_builder")
        from majec.eqc_builder import run_junction_eqc_builder as _python_impl

        return _python_impl(
            bam_path,
            exon_index,
            junction_unstranded,
            string_to_int,
            junction_map,
            junction_int_to_string,
            junction_string_to_int,
            strandedness=strandedness,
            paired_end=paired_end,
            min_mapq=min_mapq,
            sample_name=sample_name,
            use_alignment_scoring=use_alignment_scoring,
            as_temperature=as_temperature,
        )

    log_prefix = f"[{sample_name}] " if sample_name else ""
    if long_read:
        if not rust_long_read_available():
            raise RuntimeError(
                "--long_read requires majec-core with long-read support "
                f"('{LONG_READ_RULE}'). Upgrade with `pip install -U majec-core`."
            )
        logging.info(
            f"{log_prefix}Starting Rust long-read junction-aware EqC builder on {bam_path}"
        )
    else:
        logging.info(
            f"{log_prefix}Starting Rust junction-aware EqC builder on {bam_path}"
        )
    if use_alignment_scoring:
        logging.info(
            f"{log_prefix}AS-weighted multimapper scoring enabled (tau={as_temperature})"
        )

    exon_index = ensure_rust_exon_index(
        exon_index,
        log_prefix=log_prefix,
        gene_bodies=gene_bodies,
        te_feature_mask=te_feature_mask,
    )
    junc_for_rust = prepare_junction_unstranded_for_rust(junction_unstranded)

    start_time = time.time()

    problem = core_incompatibility()
    if problem:
        raise RuntimeError(problem)

    te_mask_arr = (
        np.ascontiguousarray(te_feature_mask, dtype=np.uint8)
        if te_feature_mask is not None
        else None
    )

    # Dispatch cleanly: short reads stay on the untouched process_bam hot loop;
    # --long_read uses the dedicated process_bam_long_read scanner.
    if long_read:
        raw = majec_core.process_bam_long_read(
            bam_path,
            exon_index,
            junc_for_rust,
            strandedness=strandedness,
            min_mapq=min_mapq,
            use_alignment_scoring=use_alignment_scoring,
            as_temperature=as_temperature,
            lr_score_ratio=lr_score_ratio,
            lr_min_mapq=lr_min_mapq,
            lr_junc_slop=int(lr_junc_slop),
            lr_term_slop=int(lr_term_slop),
            lr_indel_merge=int(lr_indel_merge),
            lr_use_ts_strand=bool(lr_use_ts_strand),
            lr_fsm_prefer=bool(lr_fsm_prefer),
            lr_max_de_diff=lr_max_de_diff,
            lr_max_edit_diff=lr_max_edit_diff,
            lr_te_min_frac=float(lr_te_min_frac),
            te_feature_mask=te_mask_arr,
        )
    else:
        sr_kwargs = dict(
            strandedness=strandedness,
            paired_end=paired_end,
            min_mapq=min_mapq,
            use_alignment_scoring=use_alignment_scoring,
            as_temperature=as_temperature,
            derive_multiplicity=derive_multiplicity,
            lr_score_ratio=lr_score_ratio,
            lr_min_mapq=lr_min_mapq,
        )
        if hasattr(exon_index, "set_gene_bodies"):
            sr_kwargs["te_feature_mask"] = te_mask_arr
        raw = majec_core.process_bam(
            bam_path,
            exon_index,
            junc_for_rust,
            **sr_kwargs,
        )

    bam_elapsed = time.time() - start_time
    stats = raw["stats"]
    logging.info(
        f"{log_prefix}Rust BAM scan: {stats['total_reads']:,} reads in {bam_elapsed:.1f}s "
        f"({stats['total_reads']/max(bam_elapsed, 1e-6)/1000:.0f}K/s)"
    )

    # No-NH / long-read mode diagnostics.
    if stats.get("multiplicity_derived"):
        buffered = stats.get("lr_reads_buffered", 0)
        n_uniq = stats.get("lr_reads_unique", 0)
        n_multi = stats.get("lr_reads_multi", 0)
        dropped = stats.get("lr_alignments_dropped", 0)
        rescued = stats.get("lr_multi_rescued_low_mapq", 0)
        pct = lambda x: f"{x/buffered*100:.1f}%" if buffered else "n/a"
        as_note = (
            f"{dropped:,} alignments filtered"
            if (
                lr_score_ratio > 0
                or lr_max_de_diff is not None
                or lr_max_edit_diff is not None
            )
            else "alignment score/divergence filter off, every reported alignment kept"
        )
        logging.info(
            f"{log_prefix}Multiplicity derived by read name: "
            f"{buffered:,} reads — {n_uniq:,} unique ({pct(n_uniq)}), "
            f"{n_multi:,} multi ({pct(n_multi)}); {as_note}"
        )
        if not long_read:
            logging.warning(f"{log_prefix}{DERIVE_MULTIPLICITY_DEPRECATED}")
        if stats.get("long_read_mode"):
            logging.info(
                f"{log_prefix}  Long-read details: "
                f"junction_snapped={stats.get('lr_junc_snapped', 0):,}, "
                f"ts_strand={stats.get('lr_ts_strand_used', 0):,} "
                f"(fallback={stats.get('lr_ts_strand_fallback', 0):,}), "
                f"fsm_refined={stats.get('lr_fsm_refined', 0):,}, "
                f"te_filtered={stats.get('lr_te_filtered', 0):,}, "
                f"supplementary_skipped={stats.get('supplementary_skipped', 0):,}"
            )
            n_unann = stats.get("lr_unique_unannotated_loci", 0)
            if n_unann:
                logging.info(
                    f"{log_prefix}  {n_unann:,} unique reads also have equally good "
                    f"alignments to unannotated loci (e.g. alt-haplotype contigs); "
                    f"they count at their one annotated locus, with junctions weighted 1/NH"
                )
            logging.info(
                f"{log_prefix}  Junction counts for the priors are weighted 1/NH "
                f"across surviving alignments (matching short-read 0.3.0)."
            )
        else:
            logging.info(
                f"{log_prefix}  Junction counts for the priors are per alignment and "
                f"unweighted here (1/NH needs NH at scan time)"
            )
        if rescued:
            logging.info(
                f"{log_prefix}  {rescued:,} multireads ({pct(rescued)}) have every "
                f"alignment below MAPQ {min_mapq} — these reach the EM here, "
                f"and would have been deleted as low-MAPQ uniques otherwise"
            )
    spliced = stats.get("spliced_reads", 0)
    if spliced > 0:
        refined = stats.get("junction_refined", 0)
        novel = stats.get("junction_novel", 0)
        incompat = stats.get("junction_incompatible", 0)
        logging.info(
            f"{log_prefix}Junction stats: {spliced:,} spliced reads — "
            f"{refined:,} refined ({refined/spliced*100:.1f}%), "
            f"{novel:,} novel ({novel/spliced*100:.1f}%), "
            f"{incompat:,} incompatible ({incompat/spliced*100:.1f}%)"
        )

    # Exon containment stats (relative to all assigned reads = unique + multi)
    assigned = stats.get("unique_mapped", 0) + stats.get("multimapped", 0)
    exon_ref = stats.get("exon_refined", 0)
    exon_inc = stats.get("exon_incompatible", 0)
    if assigned > 0 and (exon_ref > 0 or exon_inc > 0):
        logging.info(
            f"{log_prefix}Containment stats: {assigned:,} assigned reads — "
            f"{exon_ref:,} refined ({exon_ref/assigned*100:.1f}%), "
            f"{exon_inc:,} incompatible ({exon_inc/assigned*100:.1f}%)"
        )

    if stats.get("has_gene_body_qc"):
        g_spl = stats.get("gene_assigned_spliced", 0)
        g_unspl = stats.get("gene_assigned_unspliced", 0)
        g_tot = g_spl + g_unspl
        g_spl_pct = f"{g_spl / g_tot * 100:.1f}%" if g_tot > 0 else "n/a"
        nf_is = stats.get("no_feature_intronic_sense", 0)
        nf_ia = stats.get("no_feature_intronic_antisense", 0)
        nf_ea = stats.get("no_feature_exonic_antisense", 0)
        nf_ig = stats.get("no_feature_intergenic", 0)
        logging.info(
            f"{log_prefix}Pre-mRNA/gDNA QC: gene_spliced={g_spl_pct} ({g_spl:,}/{g_tot:,}), "
            f"no_feature intronic_sense={nf_is:,}, intronic_antisense={nf_ia:,}, "
            f"exonic_antisense={nf_ea:,}, intergenic={nf_ig:,}"
        )

    # Fragment length distribution, measured in cDNA space during the same scan.
    # Replaces tools/fragment_lengths.py, which read TLEN off a genome BAM and so
    # counted intron length inside any pair whose mate straddled an intron.
    n_frag = stats.get("fragment_length_n", 0)
    if n_frag:
        logging.info(
            f"{log_prefix}Fragment length: n={n_frag:,.0f}, "
            f"mean={stats['fragment_length_mean']:.1f}, "
            f"sd={stats['fragment_length_sd']:.1f}, "
            f"median={stats['fragment_length_median']}, "
            f"p90={stats['fragment_length_p90']}, p99={stats['fragment_length_p99']}"
        )
        # The <=1000 bp view is the one comparable to Salmon's fld and RSEM's
        # .model, both of which stop at 1000.
        logging.info(
            f"{log_prefix}  capped at 1000bp: "
            f"mean={stats['fragment_length_capped_mean']:.1f}, "
            f"sd={stats['fragment_length_capped_sd']:.1f} "
            f"({n_frag - stats['fragment_length_capped_n']:,.0f} longer, "
            f"{stats.get('fragment_span_not_in_exons', 0):,} unique-pair spans "
            f"unplaceable in exons)"
        )

    n_features = len(string_to_int)
    unique_eqc = raw["unique_eqc"]
    unique_counts_dict = raw["unique_counts"]
    multi_eqc = raw["multi_eqc"]
    junction_counts = raw["junction_counts"]

    # Build junction_metrics (still in Python for now — runs once, not per-read)
    from majec.eqc_builder import build_junction_metrics_from_counts

    logging.info(f"{log_prefix}Building junction metrics...")
    junction_metrics = build_junction_metrics_from_counts(
        junction_counts, junction_map, junction_int_to_string, junction_string_to_int
    )

    # Initial counts: the same helpers (and loop order) as the pysam builder
    from majec.eqc_builder import build_initial_counts, build_multimapper_counts

    initial_unique_counts = build_initial_counts(unique_counts_dict, n_features)
    multimapper_classes = {frozenset(k): v for k, v in multi_eqc.items()}
    initial_multimapper_counts = build_multimapper_counts(
        multimapper_classes, n_features
    )

    logging.info(
        f"{log_prefix}EqC builder complete: "
        f"{len(unique_eqc):,} unique classes ({stats.get('total_unique_reads_in_eqc', 0):,} reads), "
        f"{len(multimapper_classes):,} multi classes ({stats.get('total_multi_reads_in_eqc', 0):,} reads), "
        f"{len(junction_metrics):,} transcripts with junction metrics"
    )

    return {
        "unique_mapper_groups": unique_eqc,
        "initial_unique_counts": initial_unique_counts,
        "multimapper_classes": multimapper_classes,
        "initial_multimapper_counts": initial_multimapper_counts,
        "junction_metrics": junction_metrics,
        "has_multimapper_data": True,
        "stats": stats,
    }
