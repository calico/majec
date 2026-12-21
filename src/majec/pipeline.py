#!/usr/bin/env python
# AF_TE_pipeline_v32_optimized.py - Integer ID mapping version
# Key optimization: Replace string transcript IDs with integers to reduce memory usage

import argparse
import pandas as pd
import os
import sys
import shutil
import tempfile
from collections import defaultdict
import multiprocessing
import time
import json
import numpy as np
import gc
import logging
import shlex
import importlib.util
import pickle
import traceback
import gzip
from pathlib import Path
from datetime import datetime, timezone

# --- Helper Functions ---

from majec.utils.confidence_utils import (
    build_locus_group_arrays,
    calculate_confidence_metrics,
    calculate_differential_confidence_parallel,
    calculate_entropy_confidence_streaming,
    track_assignment_entropy_parallel,
    process_and_save_sample_outputs,
    analyze_competition_patterns,
    decode_transcript_ids,
)
from majec.utils.group_confidence import (
    build_group_csr_index,
    compute_sample_group_confidence_df,
    run_group_confidence_from_pipeline_parallel_optimized,
    write_group_confidence_outputs,
)

from majec.utils.junctions import (
    calculate_junction_confidence_metrics_vectorized,
    calculate_junction_evidence_from_metrics,
    calculate_junction_completeness_position_aware_optimized,
    calculate_subset_penalties_holistic,
)
from majec.utils.junction_profile import (
    build_junction_csr,
    extract_junction_counts_array,
    fit_coverage_profile,
    calculate_completeness_profile,
    calculate_subset_penalties_profile,
    rust_junction_priors_available,
)

from majec import __version__ as MAJEC_VERSION
from majec.utils.cache import PipelineCache
from majec.eqc_builder_rust import (
    run_junction_eqc_builder,
    DERIVE_MULTIPLICITY_DEPRECATED,
    RUST_AVAILABLE,
    LONG_READ_RULE,
    rust_long_read_available,
    builder_provenance,
    core_incompatibility,
    ensure_rust_exon_index,
    prepare_junction_unstranded_for_rust,
)

from majec.utils.pipeline_utils import (
    setup_logging,
    encode_eqc_groups_for_em,
    standard_em_step,
    grouped_momentum_acceleration,
    adaptive_convergence_check,
    get_sample_name_from_bam,
    calculate_effective_length_distributional,
    calculate_effective_length_empirical,
    fragment_hist_moments,
    correct_transcript_lengths,
)
from majec.sample_qc import (
    TE_CTX_NAMES,
    build_and_write_sample_qc,
    build_gene_body_spans,
    classify_te_genomic_context,
    extract_scan_qc_stats,
)

# Global variables for multiprocessing workers
_int_to_string_map = None
_string_to_int_map = None
_junction_int_to_string_map = None
_junction_string_to_int_map = None
_junction_map = None
_transcript_junction_order = None
_transcript_info = None
_subset_relationships = None
_splice_competitor_map = None

_transcript_expected_junctions = None
_gene_map = None
_te_map = None
_exon_index = None
_junction_unstranded = None

# Precomputed read-only acceleration structures (shared via CoW on fork)
_transcript_lengths_arr = None
_locus_group_arrays = None
_group_csr = None
_gene_to_transcripts_map = None
_junction_csr = None
_te_feature_mask = None


def init_worker(
    int_to_string_map,
    string_to_int_map,
    junction_int_to_string_map,
    junction_string_to_int_map,
    junction_map,
    transcript_junction_order,
    transcript_info,
    subset_relationships,
    splice_competitor_map,
    transcript_expected_junctions,
    gene_map,
    te_map,
    exon_index,
    junction_unstranded,
    transcript_lengths_arr=None,
    locus_group_arrays=None,
    group_csr=None,
    gene_to_transcripts_map=None,
    junction_csr=None,
    te_feature_mask=None,
):
    """Initialize worker process with ALL read-only mappings."""
    global _int_to_string_map, _string_to_int_map
    global _junction_int_to_string_map, _junction_string_to_int_map
    global _junction_map, _transcript_junction_order, _transcript_info
    global _subset_relationships, _splice_competitor_map
    global _transcript_expected_junctions, _gene_map, _te_map
    global _exon_index, _junction_unstranded
    global _transcript_lengths_arr, _locus_group_arrays, _group_csr, _gene_to_transcripts_map
    global _junction_csr, _te_feature_mask

    _int_to_string_map = int_to_string_map
    _string_to_int_map = string_to_int_map
    _junction_int_to_string_map = junction_int_to_string_map
    _junction_string_to_int_map = junction_string_to_int_map
    _junction_map = junction_map
    _transcript_junction_order = transcript_junction_order
    _transcript_info = transcript_info
    _subset_relationships = subset_relationships
    _splice_competitor_map = splice_competitor_map
    _transcript_expected_junctions = transcript_expected_junctions
    _gene_map = gene_map
    _te_map = te_map
    if exon_index is not None:
        _exon_index = ensure_rust_exon_index(exon_index)
    else:
        _exon_index = None
    if junction_unstranded is not None:
        _junction_unstranded = prepare_junction_unstranded_for_rust(junction_unstranded)
    else:
        _junction_unstranded = None
    _transcript_lengths_arr = transcript_lengths_arr
    _locus_group_arrays = locus_group_arrays
    _group_csr = group_csr
    _gene_to_transcripts_map = gene_to_transcripts_map
    _junction_csr = junction_csr
    _te_feature_mask = te_feature_mask


def init_worker_downstream(
    int_to_string_map,
    string_to_int_map,
    gene_map,
    te_map,
    junction_int_to_string_map,
    transcript_info,
    transcript_lengths_arr=None,
    locus_group_arrays=None,
    group_csr=None,
    gene_to_transcripts_map=None,
):
    """Initialize worker with data for EM, confidence, and final report writing."""
    global _int_to_string_map, _string_to_int_map, _gene_map, _te_map
    global _junction_int_to_string_map, _transcript_info
    global _transcript_lengths_arr, _locus_group_arrays, _group_csr, _gene_to_transcripts_map

    _int_to_string_map = int_to_string_map
    _string_to_int_map = string_to_int_map
    _gene_map = gene_map
    _te_map = te_map
    _junction_int_to_string_map = junction_int_to_string_map
    _transcript_info = transcript_info
    _transcript_lengths_arr = transcript_lengths_arr
    _locus_group_arrays = locus_group_arrays
    _group_csr = group_csr
    _gene_to_transcripts_map = gene_to_transcripts_map


def _prepare_map_agg_plan(id_map, n_rows):
    """Build and cache (valid_loci, codes, uniques) for 0-ULP fast aggregation on 0..n_rows-1."""
    cached = id_map.attrs.get("_agg_plan")
    if cached is not None and cached[0] == n_rows:
        return cached[1], cached[2], cached[3]

    if id_map.empty:
        return None, None, None

    loci = id_map["LocusID"].to_numpy(dtype=np.int64, copy=False)
    agg = id_map["AggregateID"].to_numpy()
    valid = (loci >= 0) & (loci < n_rows)
    if not np.any(valid):
        id_map.attrs["_agg_plan"] = (n_rows, None, None, None)
        return None, None, None

    v_loci = loci[valid]
    v_agg = agg[valid]

    if len(v_loci) > 1 and not bool(np.all(np.diff(v_loci) > 0)):
        # Sort ascending and deduplicate keeping last to match df[mask] + set_index.to_dict()
        dedup = pd.DataFrame({"LocusID": v_loci, "AggregateID": v_agg}).drop_duplicates(
            subset="LocusID", keep="last"
        )
        dedup = dedup.sort_values("LocusID", kind="mergesort")
        v_loci = dedup["LocusID"].to_numpy(dtype=np.int64)
        v_agg = dedup["AggregateID"].to_numpy()

    codes, uniques = pd.factorize(v_agg, sort=True)
    uniques_idx = pd.Index(uniques)
    id_map.attrs["_agg_plan"] = (n_rows, v_loci, codes, uniques_idx)
    return v_loci, codes, uniques_idx


#####. string -> int & int -> string mapping functions #####
def _aggregate_by_map(df, id_map):
    """Aggregate a DataFrame's rows using a LocusID -> AggregateID mapping."""
    if df.empty or id_map is None or id_map.empty:
        return pd.DataFrame()

    idx = df.index
    n_rows = len(idx)
    if (
        n_rows > 0
        and idx.dtype in ["int64", "int32"]
        and idx[0] == 0
        and idx[-1] == n_rows - 1
        and (
            (isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1)
            or np.array_equal(idx.to_numpy(), np.arange(n_rows))
        )
    ):
        v_loci, codes, uniques_idx = _prepare_map_agg_plan(id_map, n_rows)
        if v_loci is None:
            return pd.DataFrame()
        res = df.iloc[v_loci].groupby(codes, sort=True).sum()
        res.index = uniques_idx
        return res

    mask = df.index.isin(id_map["LocusID"].values)
    if mask.sum() == 0:
        return pd.DataFrame()
    subset = df[mask].copy()
    locus_to_agg = id_map.set_index("LocusID")["AggregateID"].to_dict()
    subset.index = subset.index.map(locus_to_agg)
    return subset.groupby(level=0).sum()


def _aggregate_genes_and_tes(df, gene_map, te_map):
    """Aggregate a DataFrame by gene and TE maps, returning combined result."""
    genes_agg = (
        _aggregate_by_map(df, gene_map) if gene_map is not None else pd.DataFrame()
    )
    tes_agg = _aggregate_by_map(df, te_map) if te_map is not None else pd.DataFrame()

    parts = [p for p in [genes_agg, tes_agg] if not p.empty]
    if parts:
        return pd.concat(parts)
    return pd.DataFrame()


def write_te_locus_coordinates(
    transcript_info, int_to_string, te_map, prefix, te_context_codes=None
):
    """Write genomic coordinates for each individual TE locus.

    Produces {prefix}_TE_locus_coordinates.tsv with one row per TE locus
    (feature_type == 'te'), giving chr/start/end/strand, the composite
    name:family:class subfamily it aggregates into, and (when provided) its
    genomic context relative to annotated genes. Lets reviewers locate
    each individual TE in the genome. Returns the output path, or None if
    there are no TE loci.
    """
    if te_map is None or transcript_info is None:
        return None

    has_ctx = te_context_codes is not None and len(te_context_codes) > 0
    subfamily_by_locus = dict(zip(te_map["LocusID"], te_map["AggregateID"]))
    rows = []
    for tid_int, info in transcript_info.items():
        if info.get("feature_type") != "te":
            continue
        row = {
            "locus_id": int_to_string[tid_int],
            "chr": info.get("chr"),
            "start": info.get("start"),
            "end": info.get("end"),
            "strand": info.get("strand"),
            "subfamily": subfamily_by_locus.get(tid_int, ""),
        }
        if has_ctx:
            code = (
                int(te_context_codes[tid_int])
                if 0 <= tid_int < len(te_context_codes)
                else 0
            )
            row["genomic_context"] = TE_CTX_NAMES.get(code, "")
        rows.append(row)

    if not rows:
        return None

    path = f"{prefix}_TE_locus_coordinates.tsv"
    columns = ["locus_id", "chr", "start", "end", "strand", "subfamily"]
    if has_ctx:
        columns.append("genomic_context")
    coord_df = pd.DataFrame(rows, columns=columns)
    coord_df = coord_df.sort_values(["chr", "start", "end"]).reset_index(drop=True)
    coord_df.to_csv(path, sep="\t", index=False)
    logging.info(f"TE locus coordinates saved to: {path} ({len(coord_df)} loci)")
    return path


def _extract_per_junction_counts(junction_metrics):
    """Deduplicate per-junction counts across transcript junction_metrics."""
    per_junction = {}
    if junction_metrics:
        for m in junction_metrics.values():
            obs = m.get("observed_junctions")
            if obs:
                per_junction.update(obs)
    return per_junction


def write_junction_counts(cached_results, sample_names, junction_int_to_string, prefix):
    """Write {prefix}_junction_counts.tsv: annotated junction x sample.

    The values are the junction counts the priors used: once per fragment,
    weighted 1/NH (per alignment when multiplicity was derived from read names).
    Rows are the junctions observed in at least one sample, keyed by the
    annotation's junction ID, chrom:A-B:strand in the GTF's 1-based coordinates:
    A is the end of the exon on the left (lower coordinate) and B the start of the
    exon on the right, whatever the strand. Written by every run; majec_build_db
    loads it into the junction_counts table.
    """
    columns = {}
    for sample in sample_names:
        entry = cached_results.get(sample) or {}
        if "per_junction_counts" in entry:
            columns[sample] = entry["per_junction_counts"]
        else:
            columns[sample] = _extract_per_junction_counts(
                entry.get("junction_metrics")
            )
    df = pd.DataFrame(columns, columns=list(sample_names)).fillna(0.0)
    df.index = [junction_int_to_string[j] for j in df.index]
    df.index.name = "junction_id"
    path = f"{prefix}_junction_counts.tsv"
    df.sort_index().round(6).to_csv(path, sep="\t")
    logging.info(
        f"Junction counts saved to: {path} ({len(df):,} junctions x {df.shape[1]} samples)"
    )
    return path


FRAG_STATS_DIR_DEPRECATED = (
    "--frag_stats_dir is deprecated and will be removed in 0.4.0. For paired-end "
    "data the pipeline measures the fragment-length distribution during the BAM "
    "scan (drop the flag); for single-end data use --mean_fragment_length."
)


def _missing_eqc_builder():
    """None if a BAM can be scanned, else why not. The compiled builder
    (majec-core) or pysam is enough; majec-core needs no pysam. Checked at
    startup: otherwise a missing builder surfaces only after the annotation has
    loaded, as a per-sample failure."""
    if RUST_AVAILABLE or importlib.util.find_spec("pysam") is not None:
        return None
    return (
        "majec_run_pipeline needs an EqC builder to read BAMs, and neither is "
        "installed: install majec-core (pip install 'majec[rust]', the fast "
        "compiled builder) or pysam (mamba install -c bioconda pysam, or pip "
        "install pysam)."
    )


def _prior_tracking_enabled(args):
    """Prior tracking feeds only the prior-adjustment report, which is written with
    --output_confidence or --verbose_output. Since 0.3.0 tracking never changes the
    counts, so it is skipped whenever the report is not wanted."""
    return bool(
        getattr(args, "output_confidence", False)
        or getattr(args, "verbose_output", False)
    )


def _apply_bulk_updates(target_df, updates):
    """Apply a dict-of-dicts as bulk column updates to a DataFrame."""
    if not updates or not any(updates.values()):
        return
    all_tids = set()
    for values in updates.values():
        all_tids.update(values.keys())
    update_df = pd.DataFrame(index=list(all_tids))
    for col, values in updates.items():
        if values:
            update_df[col] = pd.Series(values)
    target_df.loc[update_df.index, update_df.columns] = update_df


# --- Core Functions ---
def load_preprocessed_annotations(annotation_file):
    """
    Load preprocessed annotation data from compressed pickle.
    Now includes TSL data and expected junctions.
    """
    logging.info(f"Loading preprocessed annotations from {annotation_file}")

    if not os.path.exists(annotation_file):
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    with gzip.open(annotation_file, "rb") as f:
        annotation_data = pickle.load(f)

    n_fixed, n_unfixed = correct_transcript_lengths(annotation_data)
    metadata = annotation_data["metadata"]
    logging.info(f"  Loaded annotations for {metadata['n_transcripts']:,} transcripts")
    if n_fixed:
        logging.info(
            f"  Transcript lengths: added one base per exon to {n_fixed:,} transcripts "
            "(annotation built before 0.3.0, which stored lengths one base short per "
            "exon; affects TPM only)"
        )
    if n_unfixed:
        logging.warning(
            f"  {n_unfixed:,} transcripts have no exon count; their lengths stay as stored"
        )
    logging.info(f"  Gene GTF: {os.path.basename(metadata['gene_gtf'])}")
    if metadata["te_gtf"]:
        logging.info(f"  TE GTF: {os.path.basename(metadata['te_gtf'])}")
    logging.info(f"  Created on: {metadata['creation_date']}")

    # Check for TSL data
    if metadata.get("has_tsl_data", False):
        logging.info(f"  TSL data available: {metadata.get('tsl_distribution', {})}")
    else:
        logging.info(f"  No TSL data in annotation")

    # Convert gene_map and te_map back to DataFrames
    gene_map = pd.DataFrame(
        {
            "LocusID": annotation_data["gene_map"]["LocusID"],
            "AggregateID": annotation_data["gene_map"]["AggregateID"],
        }
    )

    te_map = None
    if annotation_data["te_map"] is not None:
        te_map = pd.DataFrame(
            {
                "LocusID": annotation_data["te_map"]["LocusID"],
                "AggregateID": annotation_data["te_map"]["AggregateID"],
            }
        )
        if annotation_data.get("te_context_codes") is not None:
            te_map.attrs["te_context_codes"] = annotation_data["te_context_codes"]

    # Format junction map for compatibility
    junction_map = None
    if "junction_map" in annotation_data:
        junction_map = {
            "junction_map": annotation_data["junction_map"],
            "transcript_unique_junctions": annotation_data.get(
                "transcript_unique_junctions", {}
            ),
            "metadata": {
                "total_junctions": metadata.get("n_junctions", 0),
                "unique_junctions": metadata.get("n_unique_junctions", 0),
            },
        }
        logging.info(
            f"  Junction map loaded: {metadata['n_junctions']:,} junctions "
            f"({metadata['n_unique_junctions']:,} unique)"
        )

    # Load EqC builder data (precomputed exon index + junction lookup)
    exon_index = annotation_data.get("exon_index")
    junction_unstranded = annotation_data.get("junction_unstranded")

    if exon_index is None or junction_unstranded is None:
        logging.warning(
            "Annotation lacks precomputed EqC builder data (exon_index, junction_unstranded)."
        )
        logging.warning("Building from annotation data at runtime...")
        from majec.eqc_builder import (
            build_exon_index_from_annotation,
            build_junction_unstranded_lookup,
        )

        # Need transcript_to_exons which isn't stored — fall back to building from GTF
        if exon_index is None:
            logging.warning(
                "  ExonIntervalIndex not in annotation. "
                "Please regenerate annotation with majec_precompute_annotations to avoid GTF re-parsing."
            )
            # Build from GTF at runtime (slow fallback)
            from majec.eqc_builder import ExonIntervalIndex
            import gzip as gzip_mod

            gtf_path = metadata["gene_gtf"]
            logging.info(f"  Building exon index from GTF: {gtf_path}")
            exon_index = ExonIntervalIndex()
            string_to_int_local = annotation_data["string_to_int"]
            opener = gzip_mod.open if gtf_path.endswith(".gz") else open
            with opener(gtf_path, "rt") as f_gtf:
                for line in f_gtf:
                    if line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) < 9 or parts[2] != "exon":
                        continue
                    attrs = parts[8]
                    tid_start = attrs.find('transcript_id "')
                    if tid_start == -1:
                        continue
                    tid_start += 15
                    tid_end = attrs.find('"', tid_start)
                    transcript_id = attrs[tid_start:tid_end]
                    if transcript_id in string_to_int_local:
                        exon_index.add_exon(
                            parts[0],
                            int(parts[3]),
                            int(parts[4]),
                            parts[6],
                            string_to_int_local[transcript_id],
                        )
            # Also try TE GTF if present
            if metadata.get("te_gtf"):
                te_gtf_path = metadata["te_gtf"]
                logging.info(f"  Also building from TE GTF: {te_gtf_path}")
                te_opener = gzip_mod.open if te_gtf_path.endswith(".gz") else open
                with te_opener(te_gtf_path, "rt") as f_te:
                    for line in f_te:
                        if line.startswith("#"):
                            continue
                        parts = line.split("\t")
                        if len(parts) < 9 or parts[2] != "exon":
                            continue
                        attrs = parts[8]
                        tid_start = attrs.find('transcript_id "')
                        if tid_start == -1:
                            continue
                        tid_start += 15
                        tid_end = attrs.find('"', tid_start)
                        transcript_id = attrs[tid_start:tid_end]
                        if transcript_id in string_to_int_local:
                            exon_index.add_exon(
                                parts[0],
                                int(parts[3]),
                                int(parts[4]),
                                parts[6],
                                string_to_int_local[transcript_id],
                            )
            exon_index.finalize()
            logging.info(f"  Built exon index: {exon_index.n_exons:,} exons")

        if junction_unstranded is None:
            junction_unstranded = build_junction_unstranded_lookup(
                annotation_data["junction_map"],
                annotation_data["junction_int_to_string"],
            )

    return (
        annotation_data["string_to_int"],
        annotation_data["int_to_string"],
        annotation_data["junction_string_to_int"],
        annotation_data["junction_int_to_string"],
        gene_map,
        te_map,
        junction_map,
        annotation_data["transcript_junction_order"],
        annotation_data.get("transcript_info", {}),
        annotation_data.get("transcript_expected_junctions", {}),
        annotation_data.get("subset_relationships", {}),
        annotation_data.get("junction_competitors", {}),
        metadata,
        exon_index,
        junction_unstranded,
    )


def parse_cDNA_fragment_stats_json(stats_file_path):
    """
    Parses a JSON stats file created by get_cDNA_fragment_stats.py.
    Args:
        stats_file_path (str or Path): The path to the input JSON file.
    Returns:
        A tuple of (mean, std_dev) if successful, otherwise (None, None).
    """
    try:
        with open(stats_file_path, "r") as f:
            data = json.load(f)

        # Directly access the required keys from the parsed JSON dictionary
        mean = data["mean"]
        std_dev = data["std_dev"]

        return mean, std_dev

    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError) as e:
        # This robustly handles missing files, corrupted JSON, or missing keys.
        # We log a warning but don't crash the whole pipeline.
        logging.warning(f"Could not read or parse stats file '{stats_file_path}': {e}")
        return None, None


def prepare_length_vector(
    sample_name, bam_path, args, transcript_info, active_transcript_ids, frag_hist=None
):
    """
    Prepares the length normalization vector for a single sample,
    operating ONLY on the active set of transcripts.

    frag_hist is the {fragment length: weight} histogram the EqC builder
    measured in cDNA space during its BAM scan.  It is the preferred source;
    --frag_stats_dir and --mean_fragment_length remain as explicit overrides so
    older runs stay reproducible.
    """
    logging.info(f"[{sample_name}] getting transcript lengths.")
    active_arr = np.asarray(active_transcript_ids, dtype=np.int64)

    # In --long_read mode, full-length reads represent ~1 read per molecule
    # regardless of transcript length, so dividing by transcript length distorts
    # molar abundance. Return a uniform 1 kb effective length (TPM == CPM) unless
    # the user explicitly supplied a fragment-length override.
    if (
        getattr(args, "long_read", False)
        and not args.frag_stats_dir
        and not args.mean_fragment_length
    ):
        logging.info(
            f"[{sample_name}] Long-read mode: using uniform effective length for TPM "
            f"(1 read = 1 molecule, equivalent to CPM)."
        )
        return pd.Series(
            np.full(len(active_arr), 1000.0, dtype=np.float64), index=active_arr
        )
    if (
        _transcript_lengths_arr is not None
        and transcript_info is not None
        and len(transcript_info) == len(_transcript_lengths_arr)
        and (
            len(active_arr) == 0
            or (active_arr[0] >= 0 and active_arr[-1] < len(_transcript_lengths_arr))
        )
    ):
        logging.info(f"[{sample_name}] getting active lengths.")
        annotated_lengths = pd.Series(
            _transcript_lengths_arr[active_arr], index=active_arr
        )
    else:
        all_transcript_lengths = {
            tid: info.get("transcript_length", 1)
            for tid, info in transcript_info.items()
        }
        logging.info(f"[{sample_name}] getting active lengths.")
        active_lengths_map = {
            tid: all_transcript_lengths[tid]
            for tid in active_transcript_ids
            if tid in all_transcript_lengths
        }
        annotated_lengths = pd.Series(active_lengths_map)

    length_vector = annotated_lengths

    frag_mean, frag_sd = None, None
    if args.frag_stats_dir:
        if frag_hist:
            logging.warning(
                f"[{sample_name}] --frag_stats_dir overrides the fragment distribution "
                f"measured during the BAM scan. Those JSONs come from tools/"
                f"fragment_lengths.py, which reads genomic TLEN and so inflates the "
                f"spread of any library with introns; drop the flag to use the "
                f"measured distribution instead."
            )
        logging.info(f"[{sample_name}] getting accurate effective lengths...")
        bam_basename = os.path.basename(bam_path)
        stats_filename = f"{bam_basename.rsplit('.', 1)[0]}_cDNA_frag_stats.json"
        stats_file_path = os.path.join(args.frag_stats_dir, stats_filename)
        try:
            if not os.path.exists(stats_file_path):
                raise FileNotFoundError(f"Required file not found: {stats_file_path}")

            frag_mean, frag_sd = parse_cDNA_fragment_stats_json(stats_file_path)
        except FileNotFoundError as e:
            logging.error(f"ERROR: {e}")
            logging.warning(
                f"[{sample_name}] Could not find stats file. Falling back to "
                f"{'the measured fragment distribution' if frag_hist else 'annotated lengths'}."
            )

    elif args.mean_fragment_length:
        frag_mean = args.mean_fragment_length
        frag_sd = None

    if frag_mean is not None:
        if frag_sd is not None:
            logging.info(
                f"[{sample_name}] Using fragment dist (mean={frag_mean:.2f}, sd={frag_sd:.2f}) for effective lengths."
            )
        else:
            logging.info(
                f"[{sample_name}] Using fragment mean ({frag_mean:.2f}) for effective lengths."
            )

        length_vector = calculate_effective_length_distributional(
            annotated_lengths, frag_mean, frag_sd
        )
    elif frag_hist:
        n_frag, hist_mean, hist_sd = fragment_hist_moments(frag_hist)
        logging.info(
            f"[{sample_name}] Using measured fragment distribution "
            f"(n={n_frag:,.0f} pairs, mean={hist_mean:.2f}, sd={hist_sd:.2f}, "
            f"{len(frag_hist):,} bins) for effective lengths."
        )
        length_vector = calculate_effective_length_empirical(
            annotated_lengths, frag_hist
        )
    else:
        logging.info(
            f"[{sample_name}] No fragment length info found. Using annotated transcript lengths for normalization."
        )

    length_vector[length_vector <= 1] = 1
    return length_vector


def _build_pipeline_context(annotation_metadata):
    """Build pipeline context dict from global worker state."""
    return {
        "junction_map": _junction_map,
        "junction_string_to_int": _junction_string_to_int_map,
        "junction_int_to_string": _junction_int_to_string_map,
        "transcript_junction_order": _transcript_junction_order,
        "transcript_info": _transcript_info,
        "subset_relationships": _subset_relationships,
        "splice_competitor_map": _splice_competitor_map,
        "transcript_expected_junctions": _transcript_expected_junctions,
        "gene_map": _gene_map,
        "te_map": _te_map,
        "exon_index": _exon_index,
        "junction_unstranded": _junction_unstranded,
        "junction_csr": _junction_csr,
        "annotation_metadata": annotation_metadata,
    }


def _apply_priors_if_needed(
    sample_name,
    initial_counts,
    junction_evidence,
    junction_metrics,
    pipeline_context,
    special_feature_counts_series,
    args,
    return_summary=False,
):
    """Apply junction-informed priors if any evidence/penalty flags are active."""
    if (
        junction_evidence
        or args.use_tsl_penalty
        or args.use_junction_completeness
        or getattr(args, "use_subset_penalty", False)
    ):
        return create_junction_informed_priors_encoded_with_penalties(
            sample_name,
            initial_counts,
            junction_evidence,
            junction_metrics,
            pipeline_context,
            special_feature_counts_series,
            args,
            return_summary=return_summary,
        )
    return (initial_counts, None) if return_summary else initial_counts


# --derive_multiplicity is a tri-state, not a flag: "off" has to be expressible
# so a no-NH BAM can still be run the old way for comparison, and that is not the
# same statement as "decide for me".
_DERIVE_MULTIPLICITY = {"auto": None, "on": True, "off": False}


def _load_or_build_sample_eqc_and_priors(
    sample_name,
    bam_path,
    pipeline_context,
    cache_manager,
    annotation_metadata,
    args,
):
    """
    Unified Stage 1 sample loader/scanner + prior calculator (replaces diverging
    _process_sample_cached and _process_sample_fresh paths).
    """
    sample_start_time = time.time()
    cache_path = None
    raw_data = None

    if cache_manager and not args.rebuild_cache:
        valid, cand_cache_path, _ = cache_manager.is_cache_valid(
            sample_name, bam_path, annotation_metadata, args
        )
        if valid:
            try:
                raw_data = cache_manager.load_sample_cache(cand_cache_path)
                cache_path = cand_cache_path
                logging.info(f"[{sample_name}] Using cached EqC results")
            except Exception as e:
                logging.warning(f"[{sample_name}] Failed to load cache: {e}")
                traceback.print_exc()
                raw_data = None

    if raw_data is None:
        logging.info(f"  [{sample_name}] Starting EqC builder processing...")
        eqc_start = time.time()

        eqc_result = run_junction_eqc_builder(
            bam_path,
            exon_index=_exon_index,
            junction_unstranded=_junction_unstranded,
            string_to_int=_string_to_int_map,
            junction_map=_junction_map["junction_map"],
            junction_int_to_string=_junction_int_to_string_map,
            junction_string_to_int=_junction_string_to_int_map,
            strandedness=args.strandedness,
            paired_end=args.paired_end,
            min_mapq=30,
            sample_name=sample_name,
            use_alignment_scoring=getattr(args, "use_alignment_scoring", False),
            as_temperature=getattr(args, "as_temperature", 10.0),
            derive_multiplicity=_DERIVE_MULTIPLICITY[
                getattr(args, "derive_multiplicity", "auto")
            ],
            lr_score_ratio=getattr(args, "lr_score_ratio", 0.0),
            lr_min_mapq=getattr(args, "lr_min_mapq", None),
            long_read=getattr(args, "long_read", False),
            lr_junc_slop=getattr(args, "lr_junc_slop", 5),
            lr_term_slop=getattr(args, "lr_term_slop", 50),
            lr_indel_merge=getattr(args, "lr_indel_merge", 20),
            lr_use_ts_strand=not getattr(args, "no_lr_ts_strand", False),
            lr_fsm_prefer=getattr(args, "lr_fsm_prefer", False),
            lr_max_de_diff=getattr(args, "lr_max_de_diff", None),
            lr_max_edit_diff=(
                None
                if (
                    not getattr(args, "long_read", False)
                    or getattr(args, "lr_max_edit_diff", 3.0) is None
                    or getattr(args, "lr_max_edit_diff", 3.0) < 0
                )
                else float(getattr(args, "lr_max_edit_diff", 3.0))
            ),
            lr_te_min_frac=(
                getattr(args, "lr_te_min_frac", 0.25)
                if getattr(args, "long_read", False)
                else 0.0
            ),
            te_feature_mask=_te_feature_mask,
            gene_bodies=(
                build_gene_body_spans(_transcript_info)
                if (
                    RUST_AVAILABLE
                    and not getattr(_exon_index, "has_gene_bodies", False)
                )
                else None
            ),
        )

        stats = eqc_result.get("stats", {})
        median_read_length = stats.get("median_read_length", None)
        fragment_length_hist = stats.get("fragment_length_hist", None)
        scan_qc_stats = extract_scan_qc_stats(stats)

        eqc_elapsed = time.time() - eqc_start
        logging.info(f"  [{sample_name}] EqC builder completed in {eqc_elapsed:.1f}s")
        logging.info(
            f"  [{sample_name}] Found {len(eqc_result['unique_mapper_groups']):,} unique equivalence groups, "
            f"{len(eqc_result['multimapper_classes']):,} multi groups"
        )

        raw_data = {
            "initial_unique_counts": eqc_result["initial_unique_counts"],
            "unique_mapper_groups": eqc_result["unique_mapper_groups"],
            "junction_metrics": eqc_result["junction_metrics"],
            "has_multimapper_data": True,
            "multimapper_classes": eqc_result["multimapper_classes"],
            "initial_multimapper_counts": eqc_result["initial_multimapper_counts"],
            "median_read_length": median_read_length,
            "fragment_length_hist": fragment_length_hist,
            "scan_qc_stats": scan_qc_stats,
        }

        if not args.read_only_cache and cache_manager:
            cache_key, key_factors = cache_manager.get_cache_key(
                bam_path, annotation_metadata, args
            )
            cache_path = cache_manager.get_sample_cache_path(sample_name, cache_key)
            cache_manager.save_sample_cache(
                sample_name,
                cache_key,
                {
                    "initial_unique_counts": raw_data["initial_unique_counts"],
                    "unique_mapper_groups": raw_data["unique_mapper_groups"],
                    "special_feature_counts": {},
                    "junction_metrics": raw_data["junction_metrics"],
                    "has_multimapper_data": True,
                    "multimapper_classes": dict(raw_data["multimapper_classes"]),
                    "initial_multimapper_counts": raw_data[
                        "initial_multimapper_counts"
                    ],
                    "median_read_length": median_read_length,
                    "fragment_length_hist": fragment_length_hist,
                    "scan_qc_stats": scan_qc_stats,
                },
                key_factors,
            )

    initial_unique_counts = raw_data["initial_unique_counts"]
    junction_metrics = raw_data.get("junction_metrics", {})

    junction_evidence = {}
    if junction_metrics:
        junction_evidence = calculate_junction_evidence_from_metrics(
            junction_metrics,
            _junction_map["junction_map"],
            junction_weight=args.junction_weight,
            decay_exponent=args.junction_decay_exponent,
        )
        logging.info(
            f"[{sample_name}] Calculated evidence for {len(junction_evidence)} transcripts"
        )

    modified_unique_counts, prior_summary_stats = _apply_priors_if_needed(
        sample_name,
        initial_unique_counts,
        junction_evidence,
        junction_metrics,
        pipeline_context,
        None,
        args,
        return_summary=True,
    )

    sample_data = {
        "initial_unique_counts": initial_unique_counts,
        "modified_unique_counts": modified_unique_counts,
        "unique_mapper_groups": raw_data["unique_mapper_groups"],
        "junction_evidence": junction_evidence,
        "bam_path": bam_path,
        "junction_metrics": junction_metrics,
        "has_multimapper_data": raw_data.get("has_multimapper_data", False),
        "initial_multimapper_counts": raw_data.get("initial_multimapper_counts"),
        "multimapper_classes": raw_data.get("multimapper_classes"),
        "median_read_length": raw_data.get("median_read_length"),
        "fragment_length_hist": raw_data.get("fragment_length_hist"),
        "scan_qc_stats": raw_data.get("scan_qc_stats", {}),
    }

    total_elapsed = time.time() - sample_start_time
    logging.info(f"  [{sample_name}] Stage 1 processing: {total_elapsed:.1f}s")
    return sample_data, cache_path, prior_summary_stats


def _stage1_worker(args_tuple):
    """Stage 1 worker for multi-sample local-binning runs (no Manager IPC)."""
    sample_idx, bam_path, args, temp_dir, cache_manager, annotation_metadata = (
        args_tuple
    )
    sample_name = get_sample_name_from_bam(bam_path)
    pipeline_context = _build_pipeline_context(annotation_metadata)

    sample_data, cache_path, prior_summary_stats = _load_or_build_sample_eqc_and_priors(
        sample_name,
        bam_path,
        pipeline_context,
        cache_manager,
        annotation_metadata,
        args,
    )

    mod_arr = sample_data["modified_unique_counts"].to_numpy(
        dtype=np.float64, copy=False
    )
    expr_array = mod_arr[mod_arr > 0].copy()
    per_junction_counts = _extract_per_junction_counts(sample_data["junction_metrics"])
    scan_qc_stats = sample_data.get("scan_qc_stats", {})

    if cache_path and os.path.exists(cache_path):
        # Reuse existing EqC cache on disk; stage only the prior-adjusted delta
        delta_path = os.path.join(temp_dir, f"stage1_delta_{sample_idx}.pkl")
        with open(delta_path, "wb") as fh:
            pickle.dump(
                {
                    "modified_unique_counts": sample_data["modified_unique_counts"],
                    "junction_evidence": sample_data["junction_evidence"],
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        staging_info = ("cache_delta", cache_path, delta_path)
    else:
        full_path = os.path.join(temp_dir, f"stage1_full_{sample_idx}.pkl")
        with open(full_path, "wb") as fh:
            pickle.dump(sample_data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        staging_info = ("temp_full", full_path, None)

    del sample_data
    gc.collect()

    return (
        expr_array,
        sample_name,
        cache_path,
        staging_info,
        per_junction_counts,
        prior_summary_stats,
        scan_qc_stats,
    )


def _load_staged_sample_data(staging_info, cache_manager, bam_path):
    """Load Stage 1 staged sample data and immediately unlink temporary files."""
    mode = staging_info[0]
    if mode == "cache_delta":
        _, cache_path, delta_path = staging_info
        cache_data = (
            cache_manager.load_sample_cache(cache_path)
            if cache_manager
            else pickle.load(open(cache_path, "rb"))
        )
        with open(delta_path, "rb") as fh:
            delta = pickle.load(fh)
        try:
            os.unlink(delta_path)
        except OSError:
            pass
        return {
            "initial_unique_counts": cache_data["initial_unique_counts"],
            "modified_unique_counts": delta["modified_unique_counts"],
            "unique_mapper_groups": cache_data["unique_mapper_groups"],
            "junction_evidence": delta["junction_evidence"],
            "bam_path": bam_path,
            "junction_metrics": cache_data.get("junction_metrics", {}),
            "has_multimapper_data": cache_data.get("has_multimapper_data", False),
            "initial_multimapper_counts": cache_data.get("initial_multimapper_counts"),
            "multimapper_classes": cache_data.get("multimapper_classes"),
            "median_read_length": cache_data.get("median_read_length"),
            "fragment_length_hist": cache_data.get("fragment_length_hist"),
            "scan_qc_stats": cache_data.get("scan_qc_stats", {}),
        }
    else:
        _, full_path, _ = staging_info
        with open(full_path, "rb") as fh:
            sample_data = pickle.load(fh)
        try:
            os.unlink(full_path)
        except OSError:
            pass
        return sample_data


def _apply_junction_boosts(
    sample_name, modified_counts, prior_tracking, weighted_junction_evidence, args
):
    """Step 1: Apply weighted junction evidence as additive boosts to counts."""
    logging.info(f"    [{sample_name}] Calculating junction boosts....")

    evidence_series = pd.Series(weighted_junction_evidence)
    final_boost_series = evidence_series * args.junction_weight
    modified_counts += final_boost_series.reindex(modified_counts.index, fill_value=0)

    if prior_tracking is not None:
        common_indices = prior_tracking.index.intersection(evidence_series.index)
        if not common_indices.empty:
            prior_tracking.loc[common_indices, "junction_boost"] = (
                final_boost_series.loc[common_indices]
            )
            prior_tracking.loc[common_indices, "raw_junction_evidence"] = (
                evidence_series.loc[common_indices]
            )
            prior_tracking.loc[common_indices, "junction_weight"] = args.junction_weight
        prior_tracking["post_junction_count"] = modified_counts.loc[
            prior_tracking.index
        ]

    logging.info(
        f"    [{sample_name}] Transcripts with junction evidence: {sum(final_boost_series > 0)} transcripts"
    )


def _apply_tsl_penalties(
    sample_name, modified_counts, prior_tracking, pipeline_context, args
):
    """Step 2: Apply Transcript Support Level penalties."""
    transcript_info = pipeline_context.get("transcript_info")
    if not transcript_info:
        return

    tsl_penalty_dict = {"1": 1.0, "2": 0.9, "3": 0.7, "4": 0.5, "5": 0.3, "NA": 0.8}
    if args.tsl_penalty_values:
        tsl_penalty_dict.update(args.tsl_penalty_values)

    active_index = modified_counts[modified_counts > 0].index
    tracked = set(prior_tracking.index) if prior_tracking is not None else set()

    if prior_tracking is not None:
        prior_tracking["tsl"] = "NA"
        prior_tracking["tsl_penalty"] = 1.0

    ids, levels, penalties = [], [], []
    for transcript_int in active_index:
        if transcript_int in transcript_info:
            tsl = transcript_info[transcript_int].get("tsl", "NA")
            ids.append(transcript_int)
            levels.append(tsl)
            penalties.append(tsl_penalty_dict.get(tsl, tsl_penalty_dict.get("NA", 1.0)))
    penalties = np.array(penalties, dtype=float)

    if tracked and ids:
        keep = np.array([t in tracked for t in ids])
        rows = [t for t, k in zip(ids, keep) if k]
        prior_tracking.loc[rows, "tsl"] = [l for l, k in zip(levels, keep) if k]
        prior_tracking.loc[rows, "tsl_penalty"] = penalties[keep]

    hit = [t for t, p in zip(ids, penalties) if p < 1.0]
    penalized_count = len(hit)
    if hit:
        modified_counts.loc[hit] = (
            modified_counts.loc[hit].to_numpy() * penalties[penalties < 1.0]
        )

    if prior_tracking is not None:
        logging.info(
            f"    TSL penalties by level: {dict(prior_tracking['tsl'].value_counts().sort_index())}"
        )
    else:
        logging.info(
            f"    [{sample_name}] TSL penalties applied to {penalized_count} transcripts"
        )


def _build_completeness_updates(
    filtered_model_details, junction_metrics, pipeline_context
):
    """Build the bulk update dict from completeness model details."""
    updates = {
        k: {}
        for k in [
            "n_expected_junctions",
            "n_observed_junctions",
            "junction_observation_rate",
            "completeness_penalty",
            "completeness_model",
            "terminal_recovery_used",
            "RMS_used",
            "worst_junction_position",
            "z_score",
            "n_worst_junctions",
            "worst_junction_positions",
            "worst_junction_counts",
            "worst_junction_z_scores",
            "recovery_point",
            "worst_expected_vs_actual",
            "median_coverage",
            "pure_median_1pct",
            "used_splice_competition",
            "n_competing_junctions",
        ]
    }

    for transcript_int, details in filtered_model_details.items():
        if transcript_int in pipeline_context["transcript_junction_order"]:
            n_expected = len(
                pipeline_context["transcript_junction_order"][transcript_int]
            )
            updates["n_expected_junctions"][transcript_int] = n_expected
            n_observed = len(
                junction_metrics.get(transcript_int, {}).get("observed_junctions", {})
            )
            updates["n_observed_junctions"][transcript_int] = n_observed
            if n_expected > 0:
                updates["junction_observation_rate"][transcript_int] = (
                    n_observed / n_expected
                )

        updates["completeness_penalty"][transcript_int] = details.get("penalty", 1.0)
        updates["completeness_model"][transcript_int] = details.get("model", "none")
        updates["terminal_recovery_used"][transcript_int] = details.get(
            "terminal_recovery_used", False
        )
        updates["RMS_used"][transcript_int] = details.get("model", "none") == "RMS"
        updates["z_score"][transcript_int] = details.get("z_score", np.nan)

        if "worst_positions" in details:
            updates["worst_junction_position"][transcript_int] = details[
                "worst_positions"
            ][0]
            updates["n_worst_junctions"][transcript_int] = details.get(
                "n_worst_considered", 1
            )
            updates["worst_junction_positions"][transcript_int] = ",".join(
                map(str, details["worst_positions"])
            )
            updates["worst_junction_counts"][transcript_int] = ",".join(
                map(str, details["worst_counts"])
            )

        if "recovery_point" in details and details["recovery_point"] is not None:
            updates["recovery_point"][transcript_int] = details["recovery_point"]

        if "median_coverage" in details:
            updates["median_coverage"][transcript_int] = details["median_coverage"]

        updates["pure_median_1pct"][transcript_int] = details.get(
            "pure_median_1pct", False
        )
        updates["used_splice_competition"][transcript_int] = details.get(
            "used_splice_competition", False
        )
        updates["n_competing_junctions"][transcript_int] = details.get(
            "n_junctions_with_competitors", 0
        )

        if "worst_z_scores" in details:
            updates["worst_junction_z_scores"][transcript_int] = ",".join(
                f"{z:.2f}" for z in details["worst_z_scores"]
            )
            if "worst_expected_values" in details and "worst_actual_counts" in details:
                updates["worst_expected_vs_actual"][transcript_int] = ",".join(
                    f"{act:.0f}/{exp:.0f}"
                    for exp, act in zip(
                        details["worst_expected_values"], details["worst_actual_counts"]
                    )
                )

    return updates


def _is_dense_zero_index(series, n_total):
    """Return True if a Series is densely indexed 0..n_total-1 in order."""
    if len(series) != n_total or n_total == 0:
        return False
    idx = series.index
    if isinstance(idx, pd.RangeIndex):
        return idx.start == 0 and idx.step == 1 and idx.stop == n_total
    return bool(
        idx.is_monotonic_increasing
        and idx.is_unique
        and idx[0] == 0
        and idx[-1] == n_total - 1
    )


def _multiply_series_at_ids(series, tids, factors, n_total):
    """Multiply series values at unique integer transcript IDs by factors."""
    if len(tids) == 0:
        return
    if _is_dense_zero_index(series, n_total):
        arr = series.to_numpy(dtype=np.float64, copy=False)
        if arr.flags.writeable:
            arr[tids] *= factors
            return
    valid_mask = np.isin(tids, series.index.to_numpy())
    if np.any(valid_mask):
        v_ids = tids[valid_mask]
        series.loc[v_ids] = (
            series.loc[v_ids].to_numpy(dtype=np.float64) * factors[valid_mask]
        )


def _series_to_dense_array(series, n_total):
    """Return a float64[n_total] view (zero-copy if densely indexed 0..n_total-1)."""
    if _is_dense_zero_index(series, n_total):
        return series.to_numpy(dtype=np.float64, copy=False)
    arr = np.zeros(n_total, dtype=np.float64)
    idx = series.index.to_numpy()
    vals = series.to_numpy(dtype=np.float64, copy=False)
    valid = (idx >= 0) & (idx < n_total)
    arr[idx[valid]] = vals[valid]
    return arr


def _apply_completeness_penalties(
    sample_name,
    modified_counts,
    prior_tracking,
    junction_metrics,
    pipeline_context,
    args,
    jcsr=None,
    j_counts=None,
    coverage_profile=None,
):
    """Step 3: Calculate and apply junction completeness penalties.

    Returns (model_details, comp_pen_spliced) when called with coverage_profile,
    or model_details when called in legacy mode (for backward compatibility with
    external callers).
    """
    logging.info(f"[{sample_name}] Starting junction completeness calculations")

    if prior_tracking is not None:
        completeness_defaults = {
            "n_expected_junctions": 0,
            "n_observed_junctions": 0,
            "junction_observation_rate": 1.0,
            "completeness_penalty": 1.0,
            "completeness_model": "none",
            "terminal_recovery_used": False,
            "RMS_used": False,
            "worst_junction_position": -1,
            "z_score": np.nan,
            "n_worst_junctions": 1,
            "worst_junction_positions": "",
            "worst_junction_counts": "",
            "worst_junction_z_scores": "",
            "recovery_point": -1,
            "worst_expected_vs_actual": "",
            "median_coverage": np.nan,
            "pure_median_1pct": False,
            "used_splice_competition": False,
            "n_competing_junctions": 0,
        }
        for col, default in completeness_defaults.items():
            prior_tracking[col] = default

    if coverage_profile is not None and jcsr is not None and j_counts is not None:
        penalties, _z_scores, stats, model_details = calculate_completeness_profile(
            j_counts,
            jcsr,
            coverage_profile,
            min_penalty=args.junction_completeness_min_score,
            overdispersion=args.junction_completeness_overdispersion,
            pseudocount=0.1,
            track_details=(prior_tracking is not None),
            detail_tids=(
                prior_tracking.index.to_numpy() if prior_tracking is not None else None
            ),
        )

        pen_mask = penalties < 1.0
        n_penalized = int(pen_mask.sum())
        if n_penalized > 0:
            _multiply_series_at_ids(
                modified_counts,
                jcsr["tx_ids"][pen_mask],
                penalties[pen_mask],
                jcsr["n_total"],
            )

        if prior_tracking is not None:
            if args.verbose_output:
                stats_file = (
                    f"{args.prefix}_{sample_name}_junction_completeness_stats.json"
                )
                with open(stats_file, "w") as f:
                    json.dump(stats, f, indent=2)

            logging.info(
                f"[{sample_name}] Updating tracking data for {len(model_details)} transcripts..."
            )
            filtered_model_details = {
                k: model_details[k] for k in prior_tracking.index if k in model_details
            }
            updates = _build_completeness_updates(
                filtered_model_details, junction_metrics, pipeline_context
            )
            _apply_bulk_updates(prior_tracking, updates)
            logging.info(f"[{sample_name}] Tracking updates complete")

        logging.info(
            f"    [{sample_name}] Junction completeness penalties: "
            f"{n_penalized} transcripts"
        )
        logging.info(
            f"    [{sample_name}]   Model: empirical coverage profile (score-sorted)"
        )
        logging.info(
            f"    [{sample_name}]   Penalty severity - Mild: {stats['mild_penalty']}, "
            f"Moderate: {stats['moderate_penalty']}, Severe: {stats['severe_penalty']}"
        )

        if prior_tracking is not None:
            n_multi = sum(prior_tracking["n_worst_junctions"] > 1)
            if n_multi > 0:
                logging.info(
                    f"    [{sample_name}]   Multi-junction penalties: {n_multi} transcripts "
                    f"(considered up to {prior_tracking['n_worst_junctions'].max()} worst junctions)"
                )
            prior_tracking["post_completeness_count"] = modified_counts

        return model_details or {}, penalties

    completeness_scores, stats, model_details = (
        calculate_junction_completeness_position_aware_optimized(
            junction_metrics,
            pipeline_context["transcript_junction_order"],
            min_penalty=args.junction_completeness_min_score,
            overdispersion=args.junction_completeness_overdispersion,
            pseudocount=0.1,
            transcript_info=pipeline_context["transcript_info"],
            terminal_relax=args.terminal_relax,
            terminal_recovery_rate=args.terminal_recovery_rate,
            library_type=args.library_type,
            splice_competitor_map=pipeline_context.get("splice_competitor_map", {}),
            junction_map=pipeline_context["junction_map"]["junction_map"],
            track_details=(prior_tracking is not None),
        )
    )

    if stats["terminal_recovery_used"] > 0:
        pct_recovery = (
            100 * stats["terminal_recovery_used"] / stats["complex_analyzed"]
            if stats["complex_analyzed"] > 0
            else 0
        )
        logging.info(
            f"  Terminal recovery applied to {stats['terminal_recovery_used']} transcripts ({pct_recovery:.1f}% of complex)"
        )
        if args.library_type in ["dT", "polyA"]:
            logging.info(
                f"  Library type '{args.library_type}': 5' dropout recovery enabled"
            )
        elif args.library_type == "random":
            logging.info(f"  Library type 'random': 3' dropout recovery enabled")

    pen_ids = [t for t, d in model_details.items() if d.get("penalty", 1.0) < 1.0]
    if pen_ids:
        pen = np.array([model_details[t]["penalty"] for t in pen_ids])
        modified_counts.loc[pen_ids] = modified_counts.loc[pen_ids].to_numpy() * pen

    if prior_tracking is not None:
        if args.verbose_output:
            stats_file = f"{args.prefix}_{sample_name}_junction_completeness_stats.json"
            with open(stats_file, "w") as f:
                json.dump(stats, f, indent=2)

        logging.info(
            f"[{sample_name}] Updating tracking data for {len(model_details)} transcripts..."
        )
        filtered_model_details = {
            k: model_details[k] for k in prior_tracking.index if k in model_details
        }
        updates = _build_completeness_updates(
            filtered_model_details, junction_metrics, pipeline_context
        )
        _apply_bulk_updates(prior_tracking, updates)
        logging.info(f"[{sample_name}] Tracking updates complete")

    logging.info(
        f"    [{sample_name}] Junction completeness penalties: "
        f"{sum(score < 1.0 for score in completeness_scores.values())} transcripts"
    )
    logging.info(f"    [{sample_name}]   Model: median-based with terminal recovery")
    logging.info(
        f"    [{sample_name}]   Penalty severity - Mild: {stats['mild_penalty']}, "
        f"Moderate: {stats['moderate_penalty']}, Severe: {stats['severe_penalty']}"
    )

    if args.terminal_relax and stats["terminal_recovery_used"] > 0:
        logging.info(
            f"    [{sample_name}]   Terminal recovery: {stats['terminal_recovery_used']} transcripts "
            f"(rate={args.terminal_recovery_rate})"
        )

    if stats["pure_median_1pct"] > 0:
        logging.info(
            f"    [{sample_name}]   <1% rule triggered: {stats['pure_median_1pct']} transcripts"
        )

    if prior_tracking is not None:
        n_multi = sum(prior_tracking["n_worst_junctions"] > 1)
        if n_multi > 0:
            logging.info(
                f"    [{sample_name}]   Multi-junction penalties: {n_multi} transcripts "
                f"(considered up to {prior_tracking['n_worst_junctions'].max()} worst junctions)"
            )
        prior_tracking["post_completeness_count"] = modified_counts

    return model_details


def _combine_penalties(penalty_a, penalty_b):
    """Combine two penalty factors using min/multiplicative average."""
    return (min(penalty_a, penalty_b) + penalty_a * penalty_b) / 2


def _apply_subset_penalties(
    sample_name,
    modified_counts,
    prior_tracking,
    initial_counts,
    junction_metrics,
    model_details,
    special_feature_counts,
    pipeline_context,
    args,
    jcsr=None,
    j_counts=None,
    coverage_profile=None,
    comp_pen_spliced=None,
):
    """Step 4: Calculate and apply subset isoform penalties."""
    logging.info(f"    [{sample_name}] calculating subset penalties...")

    nonzero_counts = initial_counts[initial_counts > 0]
    expression_scale = (
        np.percentile(nonzero_counts, 25) if len(nonzero_counts) > 0 else 20
    )

    if prior_tracking is not None:
        for col, default in [
            ("is_subset", False),
            ("original_subset_penalty", 1.0),
            ("subset_z_score", np.nan),
            ("adjusted_subset_penalty", np.nan),
            ("subset_penalty", 1.0),
        ]:
            prior_tracking[col] = default

    if coverage_profile is not None and jcsr is not None and j_counts is not None:
        mod_arr = _series_to_dense_array(modified_counts, jcsr["n_total"])
        sub_pen, sub_z, sub_eval = calculate_subset_penalties_profile(
            mod_arr,
            j_counts,
            jcsr,
            coverage_profile,
            min_penalty=args.subset_penalty_min,
            subset_evidence_threshold=args.subset_evidence_threshold,
            overdispersion=args.subset_penalty_overdispersion,
            expression_scale_factor=float(expression_scale),
        )

        logging.info(
            f"    [{sample_name}] Applying combined subset penalties with penalty combination..."
        )

        eval_idx = np.flatnonzero(sub_eval)
        if len(eval_idx) > 0:
            eval_tids = jcsr["sub_tx_id"][eval_idx]
            p_sub = sub_pen[eval_idx]
            z_sub = sub_z[eval_idx]

            if comp_pen_spliced is not None:
                sp = jcsr["tid_to_spliced"][eval_tids]
                p_comp = np.where(sp >= 0, comp_pen_spliced[np.maximum(sp, 0)], 1.0)
            elif model_details:
                p_comp = np.array(
                    [
                        model_details.get(int(t), {}).get("penalty", 1.0)
                        for t in eval_tids
                    ],
                    dtype=np.float64,
                )
            else:
                p_comp = np.ones(len(eval_idx), dtype=np.float64)

            has_comp = p_comp < 1.0
            final_p = np.where(
                has_comp, (np.minimum(p_comp, p_sub) + p_comp * p_sub) * 0.5, p_sub
            )
            adj = np.where(p_comp > 0.0, final_p / p_comp, final_p)

            _multiply_series_at_ids(modified_counts, eval_tids, adj, jcsr["n_total"])

            if prior_tracking is not None:
                subset_updates = {
                    k: {}
                    for k in [
                        "is_subset",
                        "original_subset_penalty",
                        "subset_z_score",
                        "adjusted_subset_penalty",
                        "subset_penalty",
                        "penalty_combination_strategy",
                    ]
                }
                tracked = set(prior_tracking.index)
                for tid, ps, zs, fp, af, hc in zip(
                    eval_tids.tolist(),
                    p_sub.tolist(),
                    z_sub.tolist(),
                    final_p.tolist(),
                    adj.tolist(),
                    has_comp.tolist(),
                ):
                    if tid not in tracked:
                        continue
                    subset_updates["is_subset"][tid] = True
                    subset_updates["original_subset_penalty"][tid] = ps
                    if not np.isnan(zs):
                        subset_updates["subset_z_score"][tid] = zs
                    subset_updates["adjusted_subset_penalty"][tid] = fp
                    subset_updates["subset_penalty"][tid] = af
                    subset_updates["penalty_combination_strategy"][tid] = (
                        "comb_completeness_subset" if hc else "subset_only"
                    )

                logging.info(f"    [{sample_name}] Applying subset penalty updates...")
                _apply_bulk_updates(prior_tracking, subset_updates)
                if subset_updates["penalty_combination_strategy"]:
                    combo_counts = pd.Series(
                        subset_updates["penalty_combination_strategy"]
                    ).value_counts()
                    logging.info(f"    [{sample_name}] Penalty combination strategies:")
                    for strategy, count in combo_counts.items():
                        logging.info(f"      {strategy}: {count} transcripts")
            else:
                n_comb = int(has_comp.sum())
                n_sub_only = int(len(eval_idx) - n_comb)
                logging.info(
                    f"    [{sample_name}] Subset penalties applied to {len(eval_idx)} transcripts"
                )
                if n_comb:
                    logging.info(
                        f"      comb_completeness_subset: {n_comb} transcripts"
                    )
                if n_sub_only:
                    logging.info(f"      subset_only: {n_sub_only} transcripts")
        else:
            logging.info(
                f"    [{sample_name}] Subset penalties applied to 0 transcripts"
            )
        return

    subset_details = calculate_subset_penalties_holistic(
        modified_counts,
        pipeline_context["subset_relationships"],
        junction_metrics,
        pipeline_context["junction_map"]["junction_map"],
        pipeline_context["transcript_junction_order"],
        min_penalty=args.subset_penalty_min,
        subset_evidence_threshold=args.subset_evidence_threshold,
        overdispersion=args.subset_penalty_overdispersion,
        expression_scale_factor=expression_scale,
    )

    logging.info(
        f"    [{sample_name}] Applying combined subset penalties with penalty combination..."
    )

    strategy_counts = {} if prior_tracking is None else None
    subset_updates = None
    if prior_tracking is not None:
        subset_updates = {
            k: {}
            for k in [
                "is_subset",
                "original_subset_penalty",
                "subset_z_score",
                "adjusted_subset_penalty",
                "subset_penalty",
                "penalty_combination_strategy",
            ]
        }

    tracked = set(prior_tracking.index) if prior_tracking is not None else set()
    adjust_ids, adjust_factors = [], []

    for transcript_int, details in subset_details.items():
        initial_subset_penalty_value = details.get("penalty", 1.0)
        completeness_penalty = model_details.get(transcript_int, {}).get("penalty", 1.0)
        has_completeness = completeness_penalty < 1.0

        if has_completeness:
            final_penalty = _combine_penalties(
                completeness_penalty, initial_subset_penalty_value
            )
            penalty_strategy = "comb_completeness_subset"
        else:
            final_penalty = initial_subset_penalty_value
            penalty_strategy = "subset_only"

        adjustment_factor = (
            final_penalty / completeness_penalty
            if completeness_penalty > 0
            else final_penalty
        )
        adjust_ids.append(transcript_int)
        adjust_factors.append(adjustment_factor)

        if subset_updates is not None:
            if transcript_int not in tracked:
                continue
            subset_updates["is_subset"][transcript_int] = bool(details["is_subset"])
            subset_updates["original_subset_penalty"][
                transcript_int
            ] = initial_subset_penalty_value
            if "z_score" in details:
                subset_updates["subset_z_score"][transcript_int] = details["z_score"]
            subset_updates["adjusted_subset_penalty"][transcript_int] = final_penalty
            subset_updates["subset_penalty"][transcript_int] = adjustment_factor
            subset_updates["penalty_combination_strategy"][
                transcript_int
            ] = penalty_strategy
        else:
            strategy_counts[penalty_strategy] = (
                strategy_counts.get(penalty_strategy, 0) + 1
            )

    if adjust_ids:
        modified_counts.loc[adjust_ids] = modified_counts.loc[
            adjust_ids
        ].to_numpy() * np.array(adjust_factors)

    if subset_updates is not None:
        logging.info(f"    [{sample_name}] Applying subset penalty updates...")
        _apply_bulk_updates(prior_tracking, subset_updates)
        if subset_updates["penalty_combination_strategy"]:
            combo_counts = pd.Series(
                subset_updates["penalty_combination_strategy"]
            ).value_counts()
            logging.info(f"    [{sample_name}] Penalty combination strategies:")
            for strategy, count in combo_counts.items():
                logging.info(f"      {strategy}: {count} transcripts")
    else:
        logging.info(
            f"    [{sample_name}] Subset penalties applied to {len(subset_details)} transcripts"
        )
        for strategy, count in strategy_counts.items():
            logging.info(f"      {strategy}: {count} transcripts")


def _write_prior_tracking_report(sample_name, prior_tracking, args, write_summary=True):
    """Write verbose prior adjustment details and return/write summary stats."""
    logging.info(f"    [{sample_name}] Calculating final statistics...")

    prior_tracking["total_penalty"] = 1.0
    for col in ["tsl_penalty", "completeness_penalty", "subset_penalty"]:
        if col in prior_tracking.columns:
            prior_tracking["total_penalty"] *= prior_tracking[col]
        else:
            prior_tracking[col] = 1.0

    prior_tracking["total_prior_adjustment"] = (
        prior_tracking["final_count"] / prior_tracking["initial_count"]
    )
    prior_tracking.loc[
        prior_tracking["initial_count"] == 0, "total_prior_adjustment"
    ] = np.inf

    prior_tracking["had_junction_boost"] = prior_tracking["junction_boost"] > 0
    prior_tracking["had_penalty"] = prior_tracking["total_penalty"] < 1.0

    has_tsl = prior_tracking["tsl_penalty"] < 1.0
    has_comp = prior_tracking["completeness_penalty"] < 1.0
    has_subset = prior_tracking["subset_penalty"] < 1.0

    names = np.array(
        [
            "none",
            "subset",
            "completeness",
            "completeness_subset",
            "tsl",
            "tsl_subset",
            "tsl_completeness",
            "tsl_completeness_subset",
        ],
        dtype=object,
    )
    code = (
        has_tsl.to_numpy(dtype=int) * 4
        + has_comp.to_numpy(dtype=int) * 2
        + has_subset.to_numpy(dtype=int)
    )
    prior_tracking["penalty_types"] = names[code]

    prior_tracking_decoded = decode_transcript_ids(prior_tracking, _int_to_string_map)
    output_file = f"{args.prefix}_{sample_name}_prior_adjustments.tsv.gz"
    prior_tracking_decoded.to_csv(output_file, sep="\t", index=True, compression="gzip")
    del prior_tracking_decoded
    logging.info(f"    [{sample_name}] Wrote prior adjustment details to {output_file}")

    summary_stats = {
        "sample": sample_name,
        "transcripts_total": len(prior_tracking),
        "transcripts_with_reads": int((prior_tracking["initial_count"] > 0).sum()),
        "transcripts_boosted": int(prior_tracking["had_junction_boost"].sum()),
        "transcripts_penalized": int(prior_tracking["had_penalty"].sum()),
        "tsl_penalties": int((prior_tracking["tsl_penalty"] < 1.0).sum()),
        "completeness_penalties": int(
            (prior_tracking["completeness_penalty"] < 1.0).sum()
        ),
        "subset_penalties": int((prior_tracking["subset_penalty"] < 1.0).sum()),
        "total_initial_reads": prior_tracking["initial_count"].sum(),
        "total_final_reads": prior_tracking["final_count"].sum(),
        "median_boost": (
            prior_tracking.loc[
                prior_tracking["junction_boost"] > 0, "junction_boost"
            ].median()
            if (prior_tracking["junction_boost"] > 0).any()
            else 0
        ),
        "median_penalty": (
            prior_tracking.loc[
                prior_tracking["total_penalty"] < 1.0, "total_penalty"
            ].median()
            if (prior_tracking["total_penalty"] < 1.0).any()
            else 1.0
        ),
    }

    if write_summary:
        summary_file = f"{args.prefix}_prior_adjustment_summary.tsv"
        if not os.path.exists(summary_file):
            with open(summary_file, "w") as f:
                f.write("\t".join(summary_stats.keys()) + "\n")
        with open(summary_file, "a") as f:
            f.write("\t".join(str(v) for v in summary_stats.values()) + "\n")

    return summary_stats


def _write_prior_summary_rows(prefix, prior_summaries):
    """Write {prefix}_prior_adjustment_summary.tsv deterministically in sample order."""
    rows = [r for r in prior_summaries if r is not None]
    if not rows:
        return
    summary_file = f"{prefix}_prior_adjustment_summary.tsv"
    with open(summary_file, "w") as f:
        f.write("\t".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write("\t".join(str(v) for v in r.values()) + "\n")


def create_junction_informed_priors_encoded_with_penalties(
    sample_name,
    initial_counts,
    weighted_junction_evidence,
    junction_metrics,
    pipeline_context,
    special_feature_counts,
    args,
    return_summary=False,
):
    """Apply junction evidence, TSL penalties, completeness, and subset penalties to initial counts."""
    # A new float64 Series: astype copies by default in pandas 2, and under pandas 3's
    # copy-on-write later writes cannot reach initial_counts. (pandas 3 deprecates
    # astype's copy keyword.)
    modified_counts = initial_counts.astype(np.float64)

    if not _prior_tracking_enabled(args):
        prior_tracking = None
    else:
        prior_tracking = pd.DataFrame(index=initial_counts.index[initial_counts > 0])
        prior_tracking["initial_count"] = initial_counts

    _apply_junction_boosts(
        sample_name, modified_counts, prior_tracking, weighted_junction_evidence, args
    )

    if args.use_tsl_penalty:
        _apply_tsl_penalties(
            sample_name, modified_counts, prior_tracking, pipeline_context, args
        )

    use_profile = not getattr(args, "no_coverage_profile", False)
    jcsr = None
    j_counts = None
    coverage_profile = None

    if use_profile and (
        (args.use_junction_completeness and junction_metrics)
        or (args.use_subset_penalty and pipeline_context.get("subset_relationships"))
    ):
        jcsr = pipeline_context.get("junction_csr")
        if (
            jcsr is None
            and pipeline_context.get("transcript_junction_order")
            and pipeline_context.get("junction_int_to_string")
        ):
            jcsr = build_junction_csr(
                pipeline_context["transcript_junction_order"],
                pipeline_context.get("transcript_info"),
                pipeline_context.get("junction_map"),
                pipeline_context["junction_int_to_string"],
                splice_competitor_map=pipeline_context.get("splice_competitor_map"),
                subset_relationships=pipeline_context.get("subset_relationships"),
                n_total=len(modified_counts),
            )
        if jcsr is not None:
            j_counts = extract_junction_counts_array(junction_metrics, jcsr["n_junc"])
            coverage_profile = fit_coverage_profile(j_counts, jcsr)
            backend = "Rust" if rust_junction_priors_available() else "Python"
            if coverage_profile["used_fallback"]:
                logging.info(
                    f"    [{sample_name}] Coverage profile: n_cal={coverage_profile['n_cal']} < 20; "
                    f"using flat uniform profile fallback (backend={backend})"
                )
            else:
                f_u = coverage_profile["f_u"]
                h5 = coverage_profile["h5"]
                h3 = coverage_profile["h3"]
                logging.info(
                    f"    [{sample_name}] Coverage profile fitted "
                    f"(n_cal={coverage_profile['n_cal']}, backend={backend}): "
                    f"f_u[5'->3']={f_u[0]:.2f}..{float(np.mean(f_u[3:7])):.2f}..{f_u[9]:.2f}, "
                    f"h5[<150bp]={h5[0]:.2f}, h3[<150bp]={h3[0]:.2f}"
                )

    model_details = {}
    comp_pen_spliced = None
    if args.use_junction_completeness and junction_metrics:
        comp_res = _apply_completeness_penalties(
            sample_name,
            modified_counts,
            prior_tracking,
            junction_metrics,
            pipeline_context,
            args,
            jcsr=jcsr,
            j_counts=j_counts,
            coverage_profile=coverage_profile,
        )
        if coverage_profile is not None and jcsr is not None:
            model_details, comp_pen_spliced = comp_res
        else:
            model_details = comp_res

    if args.use_subset_penalty and pipeline_context.get("subset_relationships"):
        _apply_subset_penalties(
            sample_name,
            modified_counts,
            prior_tracking,
            initial_counts,
            junction_metrics,
            model_details,
            special_feature_counts,
            pipeline_context,
            args,
            jcsr=jcsr,
            j_counts=j_counts,
            coverage_profile=coverage_profile,
            comp_pen_spliced=comp_pen_spliced,
        )

    summary_stats = None
    if prior_tracking is not None:
        prior_tracking["final_count"] = modified_counts
        summary_stats = _write_prior_tracking_report(
            sample_name,
            prior_tracking,
            args,
            write_summary=not return_summary,
        )

    return (modified_counts, summary_stats) if return_summary else modified_counts


def _compute_thresholds_from_arrays(
    sample_expression_arrays, n_samples, percentile_thresholds=(25, 75)
):
    """Compute global low/high percentile thresholds from non-zero prior arrays."""
    non_empty = [a for a in sample_expression_arrays if a is not None and len(a) > 0]
    if not non_empty:
        return None
    all_expression_array = (
        np.concatenate(non_empty) if len(non_empty) > 1 else non_empty[0]
    )
    low_threshold = float(np.percentile(all_expression_array, percentile_thresholds[0]))
    high_threshold = float(
        np.percentile(all_expression_array, percentile_thresholds[1])
    )
    return {
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "total_values": int(len(all_expression_array)),
        "percentile_thresholds": list(percentile_thresholds),
        "samples_processed": int(n_samples),
        "optimization": "cached_results_with_integer_ids",
        "junction_aware": True,
    }


def _run_em_and_confidence_for_sample(
    sample_name,
    bam_path,
    sample_cache_data,
    global_thresholds,
    args,
    threads_per_worker,
):
    """
    Run 0-ULP Joint EM, in-worker streaming entropy + distinguishability + junction
    confidence, per-sample TSV report writing, and per-sample group confidence.
    Returns only compact sparse count arrays and summary frames.
    """
    global _string_to_int_map, _int_to_string_map, _transcript_info
    global _gene_map, _te_map, _junction_int_to_string_map
    global _locus_group_arrays, _group_csr, _gene_to_transcripts_map

    logging.info(
        f"[{sample_name}] Starting Joint EM process (1/4) Loading multi-mapper data..."
    )

    if sample_cache_data and sample_cache_data.get("has_multimapper_data", False):
        logging.info(f"[{sample_name}]  (1/4) Using cached multi-mapper results")
        initial_multimapper_counts = sample_cache_data.get(
            "initial_multimapper_counts", pd.Series(dtype=np.float64)
        )
        multimapper_classes = sample_cache_data.get("multimapper_classes", {})
    else:
        logging.error(
            f"[{sample_name}] No multimapper data in cache. "
            f"This cache was created with the old featureCounts pipeline. "
            f"Please rebuild with --rebuild_cache."
        )
        raise RuntimeError(
            f"Cache for {sample_name} lacks multimapper data. Rebuild with --rebuild_cache."
        )

    logging.info(f"[{sample_name}]  (2/4) Using unique mapper results ✨")
    if "modified_unique_counts" in sample_cache_data:
        initial_unique_counts = sample_cache_data["modified_unique_counts"]
        junction_evidence = sample_cache_data.get("junction_evidence", {})
    else:
        initial_unique_counts = sample_cache_data["initial_unique_counts"]
        junction_evidence = {}

    unique_mapper_groups = sample_cache_data["unique_mapper_groups"]
    if junction_evidence:
        logging.info(
            f"[{sample_name}]    -> Using junction-informed initial counts {len(junction_evidence)} transcripts with unique junction evidence"
        )

    if args.dump_em_classes:
        class_data = {
            "sample_name": sample_name,
            "initial_unique_counts": decode_transcript_ids(
                sample_cache_data["initial_unique_counts"], _int_to_string_map
            ).to_dict(),
            "unique_mapper_groups": decode_transcript_ids(
                unique_mapper_groups, _int_to_string_map
            ),
            "multimapper_classes": decode_transcript_ids(
                multimapper_classes, _int_to_string_map
            ),
            "boosted_unique_counts": decode_transcript_ids(
                initial_unique_counts, _int_to_string_map
            ).to_dict(),
            "initial_multimapper_counts": decode_transcript_ids(
                initial_multimapper_counts, _int_to_string_map
            ).to_dict(),
            "junction_evidence": decode_transcript_ids(
                junction_evidence, _int_to_string_map
            ),
            "junction_boosted_transcripts": [
                _int_to_string_map[i]
                for i in junction_evidence.keys()
                if 0 <= i < len(_int_to_string_map)
            ],
            "global_expression_thresholds": global_thresholds,
            "used_cached_results": True,
            "junction_aware": True,
        }
        dump_path = f"{args.prefix}_{sample_name}_em_classes.pkl"
        with open(dump_path, "wb") as f:
            pickle.dump(class_data, f)
        logging.info(f"[{sample_name}] Saved EM classes to {dump_path}")

    # Drop raw initial_unique_counts reference before EM
    sample_cache_data.pop("initial_unique_counts", None)

    logging.info(
        f"[{sample_name}]  (3/4) Initializing active features and starting EM iterations..."
    )
    n_total = len(_string_to_int_map)

    logging.info(f"[{sample_name}]  (3/4) Preparing length normalization vector...")

    # Fast boolean mask for active features (replaces Python set + 4.95M np.isin)
    active_mask = np.zeros(n_total, dtype=bool)
    u_arr_full = initial_unique_counts.to_numpy(dtype=np.float64, copy=False)
    if len(u_arr_full) == n_total:
        active_mask |= u_arr_full > 0
    else:
        pos_u = initial_unique_counts.index[initial_unique_counts > 0].to_numpy()
        active_mask[pos_u[(pos_u >= 0) & (pos_u < n_total)]] = True

    active_mv = memoryview(active_mask.view(np.uint8))
    for group in unique_mapper_groups.keys():
        for f in group:
            if 0 <= f < n_total:
                active_mv[f] = 1
    for feature_set in multimapper_classes.keys():
        for f in feature_set:
            if 0 <= f < n_total:
                active_mv[f] = 1

    active_features = np.flatnonzero(active_mask)
    del active_mv, active_mask
    n_active = len(active_features)

    logging.info(
        f"[{sample_name}] Processing {n_active:,} active features "
        f"({n_active/n_total*100:.1f}% of {n_total:,} total)"
    )

    if args.output_tpm:
        frag_hist = sample_cache_data.get("fragment_length_hist")
        if (
            not getattr(args, "long_read", False)
            and not frag_hist
            and not args.frag_stats_dir
            and not args.mean_fragment_length
        ):
            if not getattr(args, "paired_end", True):
                logging.warning(
                    f"[{sample_name}] Single-end library: fragment lengths are not "
                    f"measurable, so TPM uses annotated transcript lengths. Pass "
                    f"--mean_fragment_length to supply an effective length model."
                )
            else:
                logging.warning(
                    f"[{sample_name}] TPM requested but no fragment length histogram "
                    f"is attached to this sample. Caches written before the parser "
                    f"measured it have none - rerun with --rebuild_cache for empirical "
                    f"effective lengths. Falling back to annotated transcript lengths."
                )
        length_vector = prepare_length_vector(
            sample_name,
            bam_path,
            args,
            _transcript_info,
            active_features,
            frag_hist=frag_hist,
        )
    else:
        length_vector = None

    sample_cache_data.pop("fragment_length_hist", None)

    if len(u_arr_full) == n_total:
        active_unique_counts = pd.Series(
            u_arr_full[active_features].copy(), index=active_features, dtype=np.float64
        )
    else:
        active_unique_counts = initial_unique_counts.reindex(
            active_features, fill_value=0.0
        ).astype(np.float64)

    m_arr_full = initial_multimapper_counts.to_numpy(dtype=np.float64, copy=False)
    if len(m_arr_full) == n_total:
        active_initial_multi = pd.Series(
            m_arr_full[active_features].copy(), index=active_features, dtype=np.float64
        )
    elif len(m_arr_full) > 0:
        active_initial_multi = initial_multimapper_counts.reindex(
            active_features, fill_value=0.0
        ).astype(np.float64)
    else:
        active_initial_multi = pd.Series(0.0, index=active_features, dtype=np.float64)

    sample_cache_data.pop("modified_unique_counts", None)
    sample_cache_data.pop("initial_multimapper_counts", None)
    del initial_unique_counts, initial_multimapper_counts, u_arr_full, m_arr_full

    logging.info(
        f"[{sample_name}] Initializing priors & starting joint momentum-accelerated EM iterations..."
    )

    active_total_counts = active_unique_counts.add(active_initial_multi, fill_value=0)
    active_final_unique = active_unique_counts
    active_final_multi = active_initial_multi

    # Sparse pre-EM counts (only active features can ever be expressed post-EM)
    pre_em_total_counts = active_total_counts.copy() if args.output_confidence else None

    theta_history = [active_total_counts.copy()]
    momentum_start = getattr(args, "momentum_start", 5)
    momentum_failures = 0
    momentum_successes = 0

    # Compute unique-evidence floors if enabled
    em_floors = None
    if getattr(args, "use_unique_floor", False):
        floor_alpha_base = getattr(args, "unique_floor_alpha", 0.5)
        territory_alpha = getattr(args, "territory_floor_alpha", None)
        if territory_alpha is None:
            territory_alpha = floor_alpha_base
        junction_alpha = getattr(args, "junction_floor_alpha", None)
        if junction_alpha is None:
            junction_alpha = floor_alpha_base
        floor_min_territory = getattr(args, "unique_floor_min_territory", 50)

        min_overhang = 8
        read_length = getattr(args, "read_length", None)
        if read_length is None:
            read_length = sample_cache_data.get("median_read_length", None)
            if read_length is None:
                read_length = 150
            logging.info(
                f"  [{sample_name}] Read length for junction catchment: {read_length}bp"
            )
        is_paired = getattr(args, "paired_end", True)
        junction_catchment_per = (2 if is_paired else 1) * (read_length - min_overhang)

        unique_read_counts = defaultdict(int)
        for feature_tuple, read_count in unique_mapper_groups.items():
            if len(feature_tuple) == 1:
                unique_read_counts[feature_tuple[0]] += read_count

        sample_junction_metrics = sample_cache_data.get("junction_metrics", {})

        floor_dict = {}
        n_territory_floors = 0
        n_junction_floors = 0
        n_junction_rescues = 0
        for tid_int, k in unique_read_counts.items():
            if tid_int not in _transcript_info:
                continue
            info = _transcript_info[tid_int]
            L_eff = info.get("transcript_length", 0)
            if L_eff <= 0 or k <= 0:
                continue

            territory_floor = 0.0
            L_u = info.get("unique_territory_bp", 0)
            if L_u >= floor_min_territory:
                rate_t = k / L_u
                implied_t = rate_t * L_eff
                alpha_t = territory_alpha * min(1.0, (L_u / 500) ** 0.5)
                territory_floor = alpha_t * implied_t
                n_territory_floors += 1

            junction_floor = 0.0
            jm = sample_junction_metrics.get(tid_int, None)
            if jm:
                k_j = jm.get("unique_junction_reads", 0)
                n_uniq_j = jm.get("n_unique_junctions", 0)
                if k_j > 0 and n_uniq_j > 0:
                    catchment_j = n_uniq_j * junction_catchment_per
                    rate_j = k_j / catchment_j
                    implied_j = rate_j * L_eff
                    alpha_j = junction_alpha * min(1.0, (catchment_j / 500) ** 0.5)
                    junction_floor = alpha_j * implied_j
                    n_junction_floors += 1

            final_floor = max(territory_floor, junction_floor)
            if final_floor > 0:
                if territory_floor == 0 and junction_floor > 0:
                    n_junction_rescues += 1
                floor_dict[tid_int] = final_floor

        if floor_dict:
            em_floors = pd.Series(0.0, index=active_total_counts.index)
            overlap_f = em_floors.index.intersection(list(floor_dict.keys()))
            if len(overlap_f) > 0:
                em_floors.loc[overlap_f] = [floor_dict[t] for t in overlap_f]
            alpha_str = (
                f"territory_alpha={territory_alpha}, junction_alpha={junction_alpha}"
                if territory_alpha != junction_alpha
                else f"alpha={floor_alpha_base}"
            )
            logging.info(
                f"  [{sample_name}] Unique-evidence floors: {len(floor_dict)} transcripts "
                f"({alpha_str}, min_territory={floor_min_territory}bp)"
            )
            logging.info(
                f"  [{sample_name}]   Territory floors: {n_territory_floors}, "
                f"Junction floors: {n_junction_floors}, "
                f"Junction rescues (no territory): {n_junction_rescues}"
            )
        else:
            logging.info(
                f"  [{sample_name}] No unique-evidence floors computed (no qualifying transcripts)"
            )

    # Pre-encode EqCs onto 0..n_active-1 positions for 0-ULP fast EM steps
    feat_to_pos = np.full(n_total, -1, dtype=np.int64)
    feat_to_pos[active_features] = np.arange(n_active, dtype=np.int64)
    enc_unique_groups = encode_eqc_groups_for_em(unique_mapper_groups, feat_to_pos)
    enc_multi_groups = encode_eqc_groups_for_em(multimapper_classes, feat_to_pos)
    del feat_to_pos

    if not args.output_confidence and em_floors is None:
        sample_cache_data.pop("unique_mapper_groups", None)
        sample_cache_data.pop("multimapper_classes", None)
        del unique_mapper_groups, multimapper_classes

    total_reads_in_unique_groups = (
        sum(enc_item[2] for enc_item in enc_unique_groups[1])
        if enc_unique_groups[1]
        else 0
    )

    em_pipeline_context = {
        "global_thresholds": global_thresholds,
        "gene_map": _gene_map,
        "cached_results": {},
    }

    for i in range(args.em_iterations):
        previous_total = active_total_counts.copy()
        if i % 5 == 0:
            logging.info(
                f"[{sample_name}] Total reads in equivalence classes: {total_reads_in_unique_groups}"
            )
        if i < momentum_start:
            active_total_counts, active_final_unique, active_final_multi = (
                standard_em_step(
                    active_total_counts,
                    enc_unique_groups,
                    enc_multi_groups,
                    active_final_multi,
                )
            )
            active_total_counts.name = sample_name
            logging.info(f"     [{sample_name}] Standard EM Iteration {i + 1}")
        else:
            try:
                active_total_counts, active_final_unique, active_final_multi = (
                    grouped_momentum_acceleration(
                        em_pipeline_context,
                        theta_history,
                        enc_unique_groups,
                        enc_multi_groups,
                        active_final_multi,
                        momentum_scaling_values=args.momentum_scaling,
                    )
                )
                active_total_counts.name = sample_name
                momentum_successes += 1
                logging.info(
                    f"     [{sample_name}] Joint Momentum EM Iteration {i + 1}"
                )
            except Exception as e:
                logging.warning(
                    f"     [{sample_name}] Momentum failed ({e}), using standard EM"
                )
                active_total_counts, active_final_unique, active_final_multi = (
                    standard_em_step(
                        active_total_counts,
                        enc_unique_groups,
                        enc_multi_groups,
                        active_final_multi,
                    )
                )
                active_total_counts.name = sample_name
                momentum_failures += 1

        if em_floors is not None:
            active_total_counts = active_total_counts.clip(lower=em_floors)

        theta_history.append(active_total_counts.copy())
        if len(theta_history) > 5:
            theta_history.pop(0)

        if adaptive_convergence_check(active_total_counts, previous_total, i + 1):
            logging.info(f"[{sample_name}] Converged after {i + 1} iterations.")
            logging.info(
                f"[{sample_name}] Momentum stats: {momentum_successes} successes, {momentum_failures} failures"
            )
            break
        if i == args.em_iterations - 1:
            logging.warning(
                f"[{sample_name}] Did not converge after {args.em_iterations} iterations."
            )
            break

    del enc_unique_groups, enc_multi_groups, theta_history

    if em_floors is not None:
        actual_reads = sum(unique_mapper_groups.values()) + sum(
            multimapper_classes.values()
        )
        actual_excess = active_total_counts.values.sum() - actual_reads
        if actual_excess > 0:
            logging.info(
                f"  [{sample_name}] Floor inflation: {actual_excess:.0f} reads "
                f"({actual_excess/actual_reads*100:.2f}% of total)"
            )

    active_total_vals = active_total_counts.to_numpy(dtype=np.float64).copy()
    if args.verbose_output:
        active_unique_vals = active_final_unique.to_numpy(dtype=np.float64).copy()
        active_multi_vals = active_final_multi.to_numpy(dtype=np.float64).copy()
    else:
        active_unique_vals = None
        active_multi_vals = None

    del active_total_counts, active_final_unique, active_final_multi

    transcript_conf_summary_df = None
    sample_group_conf_df = None
    competition_dist = None

    if args.output_confidence:
        current_total_arr = np.zeros(n_total, dtype=np.float64)
        current_total_arr[active_features] = active_total_vals
        current_total_counts = pd.Series(
            current_total_arr, index=np.arange(n_total), name=sample_name
        )

        logging.info(
            f"[{sample_name}] Tracking assignment entropy for confidence scores..."
        )
        confidence_metrics = calculate_entropy_confidence_streaming(
            unique_mapper_groups,
            multimapper_classes,
            current_total_counts,
            min_expression=args.confidence_min_expression,
            sample_name=sample_name,
        )

        logging.info(f"[{sample_name}] Calculating distinguishability metrics...")
        expressed = np.flatnonzero(
            current_total_arr >= args.confidence_min_expression
        ).tolist()
        distinguishability_metrics = calculate_differential_confidence_parallel(
            unique_mapper_groups,
            multimapper_classes,
            current_total_counts,
            expressed,
            gene_map=_gene_map,
            te_map=_te_map,
            threads_per_sample=threads_per_worker,
            sample_name=sample_name,
            precomputed_group_arrays=_locus_group_arrays,
        )

        sample_cache_data.pop("unique_mapper_groups", None)
        sample_cache_data.pop("multimapper_classes", None)
        del unique_mapper_groups, multimapper_classes

        junction_metrics = sample_cache_data.get("junction_metrics", {})
        junction_confidence_metrics = {}
        if junction_metrics:
            junction_confidence_metrics = (
                calculate_junction_confidence_metrics_vectorized(
                    junction_evidence,
                    junction_metrics,
                    current_total_counts,
                )
            )
            logging.info(
                f"[{sample_name}] Calculated junction confidence for {len(junction_confidence_metrics)} transcripts"
            )

        gene_to_tx_map = _gene_to_transcripts_map
        if (
            args.verbose_output
            and junction_confidence_metrics
            and gene_to_tx_map is None
            and _gene_map is not None
        ):
            gene_to_tx_map = (
                _gene_map.groupby("AggregateID")["LocusID"].apply(list).to_dict()
            )

        transcript_conf_summary_df, _ = process_and_save_sample_outputs(
            (
                sample_name,
                current_total_counts,
                confidence_metrics,
                distinguishability_metrics,
                junction_confidence_metrics,
                junction_metrics,
                pre_em_total_counts,
                gene_to_tx_map,
                args.prefix,
                args.verbose_output,
                _int_to_string_map,
                _junction_int_to_string_map,
            )
        )

        if args.calculate_group_confidence and _group_csr is not None:
            sample_group_conf_df = compute_sample_group_confidence_df(
                sample=sample_name,
                counts_arr=current_total_arr,
                confidence_data=confidence_metrics,
                distinguishability_data=distinguishability_metrics,
                junction_data=junction_confidence_metrics,
                group_csr=_group_csr,
                log_weight=getattr(args, "group_confidence_log_weight", False),
                dominance_threshold=getattr(
                    args, "group_confidence_dominance_threshold", 0.5
                ),
                min_expression_threshold=getattr(
                    args, "confidence_min_expression", 1.0
                ),
                int_to_string=_int_to_string_map,
            )

        if getattr(args, "analyze_competition", False):
            competition_dist = {
                t: {
                    "my_gene": m.get("my_gene", "UNKNOWN"),
                    "competition_type": m["competition_type"],
                    "distinguishability_score": m["distinguishability_score"],
                    "hardest_competitor": m.get("hardest_competitor"),
                    "hardest_competitor_gene": m.get("hardest_competitor_gene"),
                }
                for t, m in distinguishability_metrics.items()
                if "competition_type" in m
            }

        del (
            confidence_metrics,
            distinguishability_metrics,
            junction_confidence_metrics,
            current_total_counts,
            current_total_arr,
            pre_em_total_counts,
        )

    sample_cache_data.clear()
    gc.collect()

    return {
        "sample_name": sample_name,
        "active_features": active_features,
        "active_total": active_total_vals,
        "active_unique": active_unique_vals,
        "active_multi": active_multi_vals,
        "length_vector": length_vector,
        "transcript_conf_summary_df": transcript_conf_summary_df,
        "sample_group_conf_df": sample_group_conf_df,
        "competition_dist": competition_dist,
    }


def _stage2_worker(args_tuple):
    """Stage 2 worker: load staged sample data, unlink temp file, run EM + confidence."""
    (
        staging_info,
        global_thresholds,
        bam_path,
        args,
        cache_manager,
        threads_per_worker,
    ) = args_tuple
    sample_name = get_sample_name_from_bam(bam_path)
    sample_data = _load_staged_sample_data(staging_info, cache_manager, bam_path)
    return _run_em_and_confidence_for_sample(
        sample_name,
        bam_path,
        sample_data,
        global_thresholds,
        args,
        threads_per_worker,
    )


def _single_pass_worker(args_tuple):
    """
    Single-pass worker for 1-BAM or --use_bins runs:
    BAM scan/cache -> Priors -> EM -> Confidence -> Sample outputs -> Group confidence
    in one pass with zero staging files and zero Manager IPC.
    """
    (
        bam_path,
        args,
        cache_manager,
        annotation_metadata,
        preset_thresholds,
        threads_per_worker,
    ) = args_tuple
    sample_name = get_sample_name_from_bam(bam_path)
    pipeline_context = _build_pipeline_context(annotation_metadata)

    sample_data, cache_path, prior_summary_stats = _load_or_build_sample_eqc_and_priors(
        sample_name,
        bam_path,
        pipeline_context,
        cache_manager,
        annotation_metadata,
        args,
    )

    mod_arr = sample_data["modified_unique_counts"].to_numpy(
        dtype=np.float64, copy=False
    )
    expr_array = mod_arr[mod_arr > 0]
    local_thresholds = _compute_thresholds_from_arrays([expr_array], 1)
    effective_thresholds = (
        preset_thresholds if preset_thresholds is not None else local_thresholds
    )
    if effective_thresholds is None:
        raise RuntimeError(
            f"Could not calculate expression thresholds for {sample_name}!"
        )

    per_junction_counts = _extract_per_junction_counts(sample_data["junction_metrics"])
    scan_qc_stats = sample_data.get("scan_qc_stats", {})

    em_res = _run_em_and_confidence_for_sample(
        sample_name,
        bam_path,
        sample_data,
        effective_thresholds,
        args,
        threads_per_worker,
    )
    em_res["cache_path"] = cache_path
    em_res["per_junction_counts"] = per_junction_counts
    em_res["prior_summary_stats"] = prior_summary_stats
    em_res["effective_thresholds"] = effective_thresholds
    em_res["scan_qc_stats"] = scan_qc_stats
    return em_res


def _mp_context():
    """fork on Linux, so workers share the static annotation arrays and the Rust
    exon index copy-on-write. Python 3.14 made forkserver the Linux default;
    that still works (the data then goes to each worker as initargs) but loses
    the sharing and was ~1.6x slower in testing. Elsewhere, the platform default."""
    if sys.platform.startswith("linux"):
        return multiprocessing.get_context("fork")
    return multiprocessing.get_context()


def _staging_parent(args):
    """Directory for the run's temporary directory: --tempdir, else the output
    directory (next to --prefix). Not the system temp dir: a multi-sample run
    stages every sample there at once between its two stages, which can be
    gigabytes, and /tmp is often small, RAM-backed, or not cleaned up after a
    killed job."""
    if getattr(args, "tempdir", None):
        return args.tempdir
    return os.path.dirname(os.path.abspath(args.prefix)) or "."


# Bytes staged per annotated feature per sample between the stages (the count
# vectors, each with its integer index), plus an allowance for the EqCs and
# junction data, which grow with depth. Calibrated on measured stage-1 peaks:
# 333 MB per sample for a 4.95M-feature gene+TE annotation without a cache (10%
# subsample of the simulation; estimate 387 MB), 32 MB per sample for 200k gene
# features (estimate 160 MB), and 6 MB per sample with --use_cache (estimate 23 MB).
_STAGE_BYTES_PER_FEATURE = {"full": 48, "delta": 16}
_STAGE_FIXED_BYTES = {"full": 150 * 2**20, "delta": 20 * 2**20}


def _check_staging_space(args, staging_parent, n_features):
    """Log the expected stage-1 staging size of a multi-sample run and warn when
    it exceeds the free space where it will be written. Single-pass runs (one
    BAM, or --use_bins) stage nothing."""
    n_samples = len(args.bams)
    if n_samples == 1 or getattr(args, "use_bins", None):
        return
    kind = "delta" if (args.use_cache or args.rebuild_cache) else "full"
    need = n_samples * (
        n_features * _STAGE_BYTES_PER_FEATURE[kind] + _STAGE_FIXED_BYTES[kind]
    )
    os.makedirs(staging_parent, exist_ok=True)
    free = shutil.disk_usage(staging_parent).free
    gb = lambda b: f"{b / 2**30:.1f} GB"  # noqa: E731
    logging.info(
        f"Stage-1 data for {n_samples} samples is staged in {staging_parent} "
        f"(estimated up to {gb(need)}; {gb(free)} free)"
    )
    if need > free:
        logging.warning(
            f"The run may need about {gb(need)} of temporary space in "
            f"{staging_parent}, which has {gb(free)} free. Point --tempdir at a "
            f"larger disk"
            + ("" if kind == "delta" else ", or use --use_cache (it stages far less)")
            + "."
        )


def run_joint_em_pipeline_encoded(
    pipeline_context,
    args,
    temp_dir,
    string_to_int,
    int_to_string,
    mp_ctx=None,
    pool_initargs=None,
):
    """Run unified Stage 1/2 quantification + confidence pipeline without Manager IPC."""
    if mp_ctx is None:
        mp_ctx = _mp_context()

    n_samples = len(args.bams)
    n_workers = min(args.threads, n_samples)
    threads_per_worker = max(1, args.threads // n_samples)
    cache_manager = pipeline_context.get("cache_manager")
    annotation_metadata = pipeline_context["annotation_metadata"]

    stale_summary = f"{args.prefix}_prior_adjustment_summary.tsv"
    if os.path.exists(stale_summary):
        os.remove(stale_summary)

    preset_thresholds = None
    if args.use_bins:
        logging.info(
            f"--- Overwriting local thresholds with global ones from: {args.use_bins} ---"
        )
        try:
            with open(args.use_bins, "r") as f:
                bin_data = json.load(f)
                preset_thresholds = bin_data["global_thresholds"]
            logging.info("  Global thresholds loaded and applied successfully.")
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            logging.error(
                f"FATAL: Failed to load or parse the binning JSON file. Error: {e}"
            )
            sys.exit(1)

    pool_kwargs = {"processes": n_workers}
    if pool_initargs is not None:
        pool_kwargs["initializer"] = init_worker
        pool_kwargs["initargs"] = pool_initargs

    single_pass = (n_samples == 1) or (preset_thresholds is not None)

    cache_path_map = {}
    junction_counts_by_sample = {}
    junction_totals_by_sample = {}
    sample_scan_stats = {}
    prior_summaries = []

    if single_pass:
        logging.info(
            f".  ->  Running single-pass pipeline for {n_samples} sample(s)..."
        )
        work_items = [
            (
                bam,
                args,
                cache_manager,
                annotation_metadata,
                preset_thresholds,
                threads_per_worker,
            )
            for bam in args.bams
        ]
        if n_workers == 1 and n_samples == 1 and pool_initargs is None:
            # Avoid fork/IPC overhead altogether on 1-BAM --threads 1
            em_outputs = [_single_pass_worker(work_items[0])]
        else:
            with mp_ctx.Pool(**pool_kwargs) as pool:
                em_outputs = pool.map(_single_pass_worker, work_items)

        for out in em_outputs:
            sname = out["sample_name"]
            if out.get("cache_path"):
                cache_path_map[sname] = out["cache_path"]
            pj_counts = out["per_junction_counts"]
            junction_counts_by_sample[sname] = {"per_junction_counts": pj_counts}
            junction_totals_by_sample[sname] = float(sum((pj_counts or {}).values()))
            sample_scan_stats[sname] = out.get("scan_qc_stats") or {}
            prior_summaries.append(out.get("prior_summary_stats"))

        if preset_thresholds is not None:
            pipeline_context["global_thresholds"] = preset_thresholds
        else:
            pipeline_context["global_thresholds"] = em_outputs[0][
                "effective_thresholds"
            ]
    else:
        logging.info(
            f".  ->  Processing {n_samples} samples to calculate thresholds AND stage results..."
        )
        s1_items = [
            (idx, bam, args, temp_dir, cache_manager, annotation_metadata)
            for idx, bam in enumerate(args.bams)
        ]
        with mp_ctx.Pool(**pool_kwargs) as pool:
            s1_results = pool.map(_stage1_worker, s1_items)

        expr_arrays = []
        staging_infos = []
        for (
            expr_arr,
            sname,
            cpath,
            sinfo,
            pj_counts,
            psummary,
            qc_stats,
        ) in s1_results:
            expr_arrays.append(expr_arr)
            staging_infos.append(sinfo)
            if cpath:
                cache_path_map[sname] = cpath
            junction_counts_by_sample[sname] = {"per_junction_counts": pj_counts}
            junction_totals_by_sample[sname] = float(sum((pj_counts or {}).values()))
            sample_scan_stats[sname] = qc_stats or {}
            prior_summaries.append(psummary)

        del s1_results

        pipeline_context["global_thresholds"] = _compute_thresholds_from_arrays(
            expr_arrays, n_samples
        )
        del expr_arrays

        if pipeline_context["global_thresholds"] is None:
            logging.error(
                "Failed to calculate or load global thresholds! Cannot proceed to EM."
            )
            sys.exit(1)

        logging.info(
            f"  Low threshold: {pipeline_context['global_thresholds']['low_threshold']:.2f}, "
            f"High threshold: {pipeline_context['global_thresholds']['high_threshold']:.2f}"
        )
        logging.info("----- Using locally-calculated -----")
        logging.info("\n=== Running EM Pipeline with Staged Results ===")
        logging.info(f"  -> Allocating {threads_per_worker} threads per sample")

        s2_items = [
            (
                sinfo,
                pipeline_context["global_thresholds"],
                bam,
                args,
                cache_manager,
                threads_per_worker,
            )
            for sinfo, bam in zip(staging_infos, args.bams)
        ]
        with mp_ctx.Pool(**pool_kwargs) as pool:
            em_outputs = pool.map(_stage2_worker, s2_items)

    pipeline_context["cache_path_manifest"] = cache_path_map
    pipeline_context["sample_scan_stats"] = sample_scan_stats
    pipeline_context["junction_totals_by_sample"] = junction_totals_by_sample
    _write_prior_summary_rows(args.prefix, prior_summaries)

    sample_names = [get_sample_name_from_bam(bam) for bam in args.bams]
    write_junction_counts(
        junction_counts_by_sample,
        sample_names,
        pipeline_context["junction_int_to_string"],
        args.prefix,
    )
    del junction_counts_by_sample

    logging.info("\n=== PROCESSING RESULTS ===")
    n_total = len(int_to_string)
    idx_int = np.arange(n_total)
    str_index = pd.Index(int_to_string)

    total_mat = np.zeros((n_total, n_samples), dtype=np.float64)
    sample_length_vectors = {}
    transcript_conf_summaries = []
    group_conf_dfs = []
    competition_results = []

    for col_idx, out in enumerate(em_outputs):
        sname = out["sample_name"]
        af = out["active_features"]
        total_mat[af, col_idx] = out["active_total"]
        sample_length_vectors[sname] = out["length_vector"]
        if out["transcript_conf_summary_df"] is not None:
            transcript_conf_summaries.append(out["transcript_conf_summary_df"])
        if out["sample_group_conf_df"] is not None:
            group_conf_dfs.append(out["sample_group_conf_df"])
        if out["competition_dist"] is not None:
            competition_results.append(out["competition_dist"])

    final_total_counts = pd.DataFrame(total_mat, index=idx_int, columns=sample_names)

    if args.verbose_output:
        uniq_mat = np.zeros((n_total, n_samples), dtype=np.float64)
        for col_idx, out in enumerate(em_outputs):
            uniq_mat[out["active_features"], col_idx] = out["active_unique"]
            out["active_unique"] = None
        pd.DataFrame(uniq_mat, index=str_index, columns=sample_names).to_csv(
            f"{args.prefix}_unique_mapper_EM_counts.tsv.gz",
            sep="\t",
            compression={"method": "gzip", "compresslevel": 1},
        )
        del uniq_mat

        multi_mat = np.zeros((n_total, n_samples), dtype=np.float64)
        for col_idx, out in enumerate(em_outputs):
            multi_mat[out["active_features"], col_idx] = out["active_multi"]
            out["active_multi"] = None
        pd.DataFrame(multi_mat, index=str_index, columns=sample_names).to_csv(
            f"{args.prefix}_multimapper_EM_counts.tsv.gz",
            sep="\t",
            compression={"method": "gzip", "compresslevel": 1},
        )
        del multi_mat

    del em_outputs
    gc.collect()

    pd.DataFrame(total_mat.round(6), index=str_index, columns=sample_names).to_csv(
        f"{args.prefix}_total_EM_counts.tsv", sep="\t"
    )

    threshold_info = {
        "global_thresholds": pipeline_context["global_thresholds"],
        "samples_processed": sample_names,
        "momentum_scaling": {
            "low": args.momentum_scaling[0],
            "medium": args.momentum_scaling[1],
            "high": args.momentum_scaling[2],
        },
        "convergence_threshold": 0.0001,
        "optimization_method": "cached_results_with_integer_ids",
        "cached_samples": n_samples,
        "junction_aware": True,
        "junction_weight": getattr(args, "junction_weight", 1.0),
        "junction_decay_exponent": getattr(args, "junction_decay_exponent", 1.0),
        "junction_metrics_tracked": True,
        "memory_optimized": True,
        "integer_id_mapping": True,
        "total_transcript_ids": n_total,
    }

    threshold_path = f"{args.prefix}_joint_binning_info.json"
    with open(threshold_path, "w") as f:
        json.dump(threshold_info, f, indent=2)

    logging.info("✅ Optimized pipeline complete")

    return (
        final_total_counts,
        sample_length_vectors,
        transcript_conf_summaries,
        group_conf_dfs,
        competition_results,
        str_index,
    )


def build_argument_parser():
    """Build and return the MAJEC pipeline argument parser."""
    parser = argparse.ArgumentParser(
        description="MAJEC - Momentum-Accelerated Junction-Enhanced Counting\n"
        "Requires a preprocessed annotation file created by majec_precompute_annotations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"MAJEC {MAJEC_VERSION}")

    # --- Group: Required I/O ---
    io_group = parser.add_argument_group("Required Input/Output")
    io_group.add_argument(
        "--annotation",
        help="Preprocessed annotation file (.pkl.gz) created by majec_precompute_annotations",
    )
    io_group.add_argument(
        "--bams", nargs="+", help="List of coordinate-sorted input BAM files"
    )
    io_group.add_argument(
        "--prefix",
        default="MAJEC_output",
        help="Output file prefix (default: MAJEC_output)",
    )

    # --- Group: Core Pipeline Settings ---
    core_group = parser.add_argument_group("Core Pipeline Settings")
    core_group.add_argument(
        "--strandedness",
        default=0,
        type=int,
        choices=[0, 1, 2],
        help="Strand specificity (default: 0)",
    )
    core_group.add_argument(
        "--threads",
        default=8,
        type=int,
        help="Total number of threads to use (default: 8)",
    )
    core_group.add_argument(
        "--paired_end", action="store_true", help="Data is paired-end"
    )
    core_group.add_argument(
        "--tempdir",
        help="Directory for the run's temporary files (default: the output "
        "directory, next to --prefix). A multi-sample run stages every sample "
        "here between its two stages: about 50 bytes per annotated feature per "
        "sample without --use_cache (roughly 350 MB per sample for a gene+TE "
        "annotation, more at high depth), much less with it",
    )
    core_group.add_argument(
        "--use_bins",
        type=str,
        default=None,
        help="Use pre-calculated expression thresholds from a specified JSON file for cohort processing.",
    )
    core_group.add_argument(
        "--config",
        help="Path to a JSON configuration file. Command-line options override file settings.",
    )

    # --- Group: EM Algorithm Parameters ---
    em_group = parser.add_argument_group("EM Algorithm Parameters")
    em_group.add_argument(
        "--em_iterations",
        default=150,
        type=int,
        help="Maximum iterations for EM (default: 150)",
    )
    em_group.add_argument(
        "--momentum_start",
        default=4,
        type=int,
        help="Iteration to start momentum acceleration (default: 4)",
    )
    em_group.add_argument(
        "--momentum_scaling",
        nargs=3,
        type=float,
        default=[1.5, 1.0, 0.7],
        metavar=("LOW", "MEDIUM", "HIGH"),
        help="Momentum scaling factors for expression groups (default: 1.5 1.0 0.7)",
    )
    # Experimental, kept working but hidden from --help (v2 release decision 6):
    # the unique-evidence floor family and AS-weighted multimapper scoring. Both
    # are off by default and neither improved accuracy in the v2 benchmarks.
    em_group.add_argument(
        "--use_unique_floor", action="store_true", help=argparse.SUPPRESS
    )  # unique-evidence abundance floor in EM
    em_group.add_argument(
        "--unique_floor_alpha", default=0.5, type=float, help=argparse.SUPPRESS
    )  # base shrinkage factor for the floor
    em_group.add_argument(
        "--territory_floor_alpha", default=None, type=float, help=argparse.SUPPRESS
    )  # override alpha for the territory floor
    em_group.add_argument(
        "--junction_floor_alpha", default=None, type=float, help=argparse.SUPPRESS
    )  # override alpha for the junction floor
    em_group.add_argument(
        "--unique_floor_min_territory", default=50, type=int, help=argparse.SUPPRESS
    )  # minimum unique territory (bp) for the floor
    em_group.add_argument(
        "--read_length", default=None, type=int, help=argparse.SUPPRESS
    )  # floor junction catchment; auto-detected from the BAM
    em_group.add_argument(
        "--use_alignment_scoring", action="store_true", help=argparse.SUPPRESS
    )  # AS-tag softmax weighting of multimapper classes
    em_group.add_argument(
        "--as_temperature", default=10.0, type=float, help=argparse.SUPPRESS
    )  # softmax temperature for AS weighting

    # --- Group: Long-read mode & no-NH aligners (minimap2 / pbmm2) ---
    lr_group = parser.add_argument_group(
        "Long-read RNA-seq & no-NH aligners (minimap2 / pbmm2)",
        "Pass --long_read to run MAJEC's dedicated long-read BAM scanner "
        "(merged indel blocks, fuzzy splice snapping, outer 5'/3' terminal "
        "containment tolerance, ts:A/XS:A splice-strand hint, 1/NH junction "
        "counting, queryname-streaming / compact buffering, and molecule-based "
        "TPM = CPM), separate from the short-read scanner. --long_read requires "
        'majec-core, the compiled Rust builder (pip install "majec[rust]"); '
        "there is no pure-Python long-read mode. The no-NH options "
        "(--derive_multiplicity on, --lr_score_ratio, --lr_min_mapq) need it too.",
    )
    lr_group.add_argument(
        "--long_read",
        action="store_true",
        help="Enable dedicated long-read mode (ONT dRNA/cDNA, PacBio Iso-Seq/Kinnex). "
        "Implies single-end processing, read-name multiplicity derivation, and "
        "molecule-count TPM (CPM, no length division). Requires majec-core "
        "(the compiled Rust builder).",
    )
    lr_group.add_argument(
        "--lr_junc_slop",
        default=5,
        type=int,
        help="With --long_read: splice-junction snapping window and internal exon "
        "containment tolerance in bp (default: 5)",
    )
    lr_group.add_argument(
        "--lr_term_slop",
        default=50,
        type=int,
        help="With --long_read: outer 5'/3' transcript end overhang tolerance in bp "
        "for exon containment (default: 50)",
    )
    lr_group.add_argument(
        "--lr_indel_merge",
        default=20,
        type=int,
        help="With --long_read: merge CIGAR aligned blocks separated by insertions "
        "or deletions up to this many bp (default: 20)",
    )
    lr_group.add_argument(
        "--no_lr_ts_strand",
        action="store_true",
        help="With --long_read and --strandedness 0: disable using minimap2 ts:A / "
        "XS:A splice-motif strand tags",
    )
    lr_group.add_argument(
        "--lr_fsm_prefer",
        action="store_true",
        help="With --long_read: prefer Full-Splice-Match transcripts when all "
        "read junctions match an annotated intron chain",
    )
    lr_group.add_argument(
        "--lr_max_de_diff",
        default=None,
        type=float,
        help="With --long_read: keep secondary alignments whose minimap2 gap-compressed "
        "divergence (de:f) is within this additive margin of the read's best alignment "
        "(e.g. 0.005 = within +0.5%% divergence; default: off)",
    )
    lr_group.add_argument(
        "--lr_max_edit_diff",
        default=3.0,
        type=float,
        help="With --long_read: keep secondary alignments within this many extra "
        "intron-free gap-compressed edits of the read's best alignment "
        "(E = de * L_max + 0.2 * max(0, 0.9*L_max - L_gc); default: 3.0; "
        "pass -1 to disable; 0 keeps exact ties only). "
        "Unlike raw AS, ignores splice-intron penalties (avoiding processed-pseudogene "
        "bias); unlike de:f alone, does not dilute diagnostic SNPs on long TEs such as "
        "6 kb L1HS. Skipped automatically if alignments lack de:f (e.g. pbmm2).",
    )
    lr_group.add_argument(
        "--lr_te_min_frac",
        default=0.25,
        type=float,
        help="With --long_read: minimum fraction of a read's aligned bases that must "
        "overlap a TE locus for that TE to remain a candidate (default: 0.25; "
        "pass 0 to disable; no-op on gene-only annotations). Prevents long "
        "intronic/UTR reads from spraying onto short embedded TEs while preserving "
        "autonomous short (e.g. Alu) and full-length TE transcripts",
    )
    lr_group.add_argument(
        "--derive_multiplicity",
        default="auto",
        choices=["auto", "on", "off"],
        help="Deprecated (removed in 0.4.0); run long-read BAMs with --long_read. "
        "Derive read multiplicity from read names instead of NH in the "
        "short-read scanner. 'auto' switches on only if none of the first 10,000 mapped "
        "records carries NH, so short-read runs are unaffected; "
        "'on' forces it; 'off' disables it (default: auto)",
    )
    lr_group.add_argument(
        "--lr_score_ratio",
        default=0.0,
        type=float,
        help="Keep only alignments scoring within this fraction of the read's "
        "best AS (default: 0, keep every reported alignment). Raising it "
        "assigns each read to whichever locus scores highest, which on "
        "noisy long reads can move reads between a gene and its pseudogene "
        "copies",
    )
    lr_group.add_argument(
        "--lr_min_mapq",
        default=None,
        type=int,
        help="MAPQ floor for reads that resolve as unique in derive mode "
        "(default: 0, off). minimap2 lowers MAPQ when near-equal "
        "alternatives exist, so a floor removes those reads instead of "
        "letting the EM resolve them",
    )

    # --- Group: Priors & Evidence Penalties ---
    priors_group = parser.add_argument_group("Evidence Priors & Penalties")
    priors_group.add_argument(
        "--junction_weight",
        default=3.0,
        type=float,
        help="Weight for unique junction evidence (default: 3.0)",
    )
    priors_group.add_argument(
        "--junction_decay_exponent",
        type=float,
        default=1.0,
        help="Exponent to penalize shared junctions (default: 1.0)",
    )
    priors_group.add_argument(
        "--use_tsl_penalty",
        action="store_true",
        help="Apply penalties based on Transcript Support Level (TSL)",
    )
    priors_group.add_argument(
        "--tsl_penalty_values",
        type=str,
        help='Custom TSL penalties as JSON string, e.g. \'{"1":1.0,"2":0.8}\'',
    )
    priors_group.add_argument(
        "--use_junction_completeness",
        action="store_true",
        help="Penalize transcripts with incomplete junction evidence",
    )
    priors_group.add_argument(
        "--junction_completeness_min_score",
        type=float,
        default=0.0001,
        help="Minimum completeness score to avoid zeroing transcripts (default: 0.0001)",
    )
    priors_group.add_argument(
        "--junction_completeness_overdispersion",
        type=float,
        default=0.05,
        help="Overdispersion parameter for junction variance model (default: 0.05)",
    )
    priors_group.add_argument(
        "--no_coverage_profile",
        action="store_true",
        help="Disable empirical per-sample coverage-profile adjustment for junction "
        "completeness and subset penalties, reverting to the pre-0.3 model "
        "(required to use legacy --terminal_relax with --library_type)",
    )
    priors_group.add_argument(
        "--library_type",
        choices=["dT", "polyA", "random", "none"],
        default="WARNING_UNSPECIFIED",
        help="Library preparation method; only required with --no_coverage_profile --terminal_relax",
    )
    priors_group.add_argument(
        "--terminal_relax",
        action="store_true",
        help="Legacy parametric terminal relaxation (requires --no_coverage_profile "
        "and --library_type; superseded by the default empirical coverage profile)",
    )
    priors_group.add_argument(
        "--terminal_recovery_rate",
        type=float,
        default=2,
        help="Controls recovery steepness for terminal relaxation (default: 2)",
    )
    priors_group.add_argument(
        "--use_subset_penalty",
        action="store_true",
        help="Penalize subset isoforms based on superset evidence",
    )
    priors_group.add_argument(
        "--subset_evidence_threshold",
        type=float,
        default=1.25,
        help="Factor to adjust evidence required to NOT penalize a subset isoform (default: 1.25)",
    )
    priors_group.add_argument(
        "--subset_penalty_min",
        type=float,
        default=0.001,
        help="Minimum penalty factor for subset isoforms (default: 0.001)",
    )
    priors_group.add_argument(
        "--subset_penalty_overdispersion",
        type=float,
        default=0.1,
        help="Overdispersion for subset penalty variance model (default: 0.1)",
    )

    # --- Group: Length Scaling & TPM ---
    length_group = parser.add_argument_group("Length Scaling & TPM Calculation")
    length_group.add_argument(
        "--output_tpm",
        action="store_true",
        help="Calculate and output TPM values in addition to counts. Effective "
        "lengths use the fragment length distribution measured during the "
        "BAM scan; neither option below is needed for paired-end data.",
    )
    length_group.add_argument(
        "--frag_stats_dir",
        type=str,
        default=None,
        help="Deprecated (removed in 0.4.0). Override: directory of JSON fragment "
        "length statistics from majec_calc_frag_len (estimated from genomic TLEN), "
        "used instead of the distribution measured during the scan",
    )
    length_group.add_argument(
        "--mean_fragment_length",
        type=float,
        default=None,
        help="Override: a single global mean fragment length for all samples. "
        "Useful for single-end data, where fragment lengths cannot be "
        "measured from the BAM.",
    )

    # --- Group: Confidence & Output Settings ---
    output_group = parser.add_argument_group("Confidence & Output Settings")
    output_group.add_argument(
        "--output_confidence",
        action="store_true",
        help="Write the per-sample confidence metrics, the prior-adjustment "
        "reports and gene/TE group confidence: everything majec_visualize and "
        "the confidence modes of majec_prepare_deseq2 need. majec_build_db "
        "loads them when present but does not require them",
    )
    output_group.add_argument(
        "--confidence_min_expression",
        type=float,
        default=1.0,
        help="Minimum expression level for confidence calculations (default: 1.0)",
    )
    output_group.add_argument(
        "--analyze_competition",
        action="store_true",
        help="Analyze and report transcript competition patterns",
    )
    output_group.add_argument(
        "--calculate_group_confidence",
        action="store_true",
        help="Accepted for compatibility; group confidence is now part of "
        "--output_confidence",
    )
    output_group.add_argument(
        "--verbose_output",
        action="store_true",
        help="Also write debugging detail: per-sample prior-adjustment reports "
        "(as with --output_confidence), completeness statistics, dense "
        "per-sample confidence tables (with --output_confidence) and the "
        "unique/multimapper split of the EM counts",
    )
    output_group.add_argument(
        "--dump_em_classes",
        action="store_true",
        help="Save EM equivalency classes for debugging",
    )
    output_group.add_argument(
        "--te_coordinates",
        action="store_true",
        help="Write {prefix}_TE_locus_coordinates.tsv mapping each individual TE "
        "locus to its chr/start/end/strand and subfamily. Off by default "
        "(this table has one row per TE locus, ~4.7M rows / ~260MB for hg38 rmsk).",
    )
    output_group.add_argument(
        "--light",
        action="store_true",
        help="Write only the count, TPM and junction-count tables and the "
        "manifest; turns off --output_confidence, --verbose_output and the other "
        "optional outputs. Counts are identical to a full run",
    )

    # --- Group: Caching ---
    cache_group = parser.add_argument_group("Caching")
    cache_group.add_argument(
        "--use_cache", action="store_true", help="Use cached EqC results if available"
    )
    cache_group.add_argument(
        "--cache_dir",
        default="pipeline_cache",
        help="Directory for cache files (default: pipeline_cache)",
    )
    cache_group.add_argument(
        "--rebuild_cache",
        action="store_true",
        help="Force rebuild of cache even if valid",
    )
    cache_group.add_argument(
        "--read_only_cache",
        action="store_true",
        help="Use cache in read-only mode; safer for batch parameter sweeps",
    )

    return parser


def parse_args_with_config(parser):
    """Parse arguments, applying config file defaults if provided."""
    partial_args, _ = parser.parse_known_args()

    if partial_args.config:
        try:
            with open(partial_args.config, "r") as f:
                config_values = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            parser.error(
                f"Error reading or parsing config file '{partial_args.config}': {e}"
            )
        parser.set_defaults(**config_values)

    args = parser.parse_args(sys.argv[1:])

    # Validate required args (deferred from argparse to allow --config to supply them)
    if not args.annotation:
        parser.error("--annotation is required (via command line or --config)")
    if not args.bams:
        parser.error("--bams is required (via command line or --config)")

    Path(args.prefix).parent.mkdir(parents=True, exist_ok=True)
    return args


def validate_args(args):
    """Validate argument combinations and resolve BAM paths. Exits on failure."""
    # Resolve BAM paths to absolute
    args.bams = [os.path.abspath(bam) for bam in args.bams]
    for bam_path in args.bams:
        if not os.path.exists(bam_path):
            logging.error(f"FATAL: BAM file not found: {bam_path}")
            sys.exit(1)

    if args.frag_stats_dir and args.mean_fragment_length:
        logging.error(
            "FATAL: --frag_stats_dir and --mean_fragment_length are mutually exclusive."
        )
        sys.exit(1)

    # --derive_multiplicity is deprecated with the no-NH mode it controls. When
    # that mode runs, the builder warns after the scan; warn here for the uses of
    # the flag that never switch it on.
    derive = getattr(args, "derive_multiplicity", "auto")
    if derive == "off" or (derive == "on" and getattr(args, "long_read", False)):
        logging.warning(DERIVE_MULTIPLICITY_DEPRECATED)

    # Long-read & no-NH options are implemented in the Rust core only. Caught here
    # as well as in the builder because this costs nothing and the alternative is
    # finding out after the annotation has been parsed.
    if not RUST_AVAILABLE:
        if getattr(args, "long_read", False):
            logging.error(
                "FATAL: --long_read requires majec-core, the compiled Rust builder, "
                "which is not installed. There is no pure-Python long-read mode. "
                'Install it with `pip install "majec[rust]"` (or `pip install '
                "majec-core` into an existing install)."
            )
            sys.exit(1)
        lr_asked = []
        if getattr(args, "derive_multiplicity", "auto") == "on":
            lr_asked.append("--derive_multiplicity on")
        if getattr(args, "lr_score_ratio", 0.0):
            lr_asked.append(f"--lr_score_ratio {args.lr_score_ratio}")
        if getattr(args, "lr_min_mapq", None):
            lr_asked.append(f"--lr_min_mapq {args.lr_min_mapq}")
        if getattr(args, "lr_max_de_diff", None) is not None:
            lr_asked.append(f"--lr_max_de_diff {args.lr_max_de_diff}")
        if lr_asked:
            logging.error(
                f"FATAL: {', '.join(lr_asked)} requires the compiled majec_core "
                "extension, which is not installed. The pure-Python fallback reads "
                "multiplicity off the NH tag only."
            )
            sys.exit(1)
    elif getattr(args, "long_read", False) and not rust_long_read_available():
        logging.error(
            f"FATAL: --long_read requires majec-core with long-read support "
            f"('{LONG_READ_RULE}'). Upgrade with `pip install -U majec-core`."
        )
        sys.exit(1)

    if getattr(args, "long_read", False):
        if args.paired_end:
            logging.warning("--long_read is single-end; ignoring --paired_end.")
            args.paired_end = False
        if args.lr_junc_slop < 0 or args.lr_term_slop < 0 or args.lr_indel_merge < 0:
            logging.error(
                "FATAL: --lr_junc_slop, --lr_term_slop, and --lr_indel_merge must be >= 0."
            )
            sys.exit(1)
        if not (0.0 <= args.lr_te_min_frac <= 1.0):
            logging.error("FATAL: --lr_te_min_frac must be between 0.0 and 1.0.")
            sys.exit(1)
        if args.lr_max_de_diff is not None and not args.lr_max_de_diff >= 0.0:
            logging.error(
                "FATAL: --lr_max_de_diff must be >= 0 (omit it to turn the filter off)."
            )
            sys.exit(1)

    if args.tsl_penalty_values:
        try:
            args.tsl_penalty_values = json.loads(args.tsl_penalty_values)
        except Exception:
            logging.error("Invalid JSON for --tsl_penalty_values")
            sys.exit(1)

    if getattr(args, "no_coverage_profile", False):
        if args.terminal_relax and args.library_type == "WARNING_UNSPECIFIED":
            logging.error(
                "--terminal_relax with --no_coverage_profile requires --library_type. "
                "Please specify --library_type or remove --terminal_relax"
            )
            sys.exit(1)
    else:
        ignored = [
            flag
            for flag, used in (
                ("--terminal_relax", args.terminal_relax),
                ("--library_type", args.library_type != "WARNING_UNSPECIFIED"),
            )
            if used
        ]
        if ignored:
            logging.warning(
                f"{' and '.join(ignored)} {'has' if len(ignored) == 1 else 'have'} no effect: "
                "the default empirical coverage profile supersedes legacy terminal "
                "relaxation. Pass --no_coverage_profile --terminal_relax --library_type "
                "<type> to use the legacy model."
            )

    # Group (gene/TE) confidence is part of --output_confidence since 0.3.0; the old
    # flag is still accepted so existing commands keep working.
    if args.output_confidence:
        args.calculate_group_confidence = True
    elif args.calculate_group_confidence:
        logging.warning(
            "--calculate_group_confidence is part of --output_confidence since 0.3.0; "
            "pass --output_confidence for group confidence. Continuing without it."
        )
        args.calculate_group_confidence = False

    if getattr(args, "analyze_competition", False) and not getattr(
        args, "output_confidence", False
    ):
        logging.warning(
            "--analyze_competition requires --output_confidence; disabling competition analysis"
        )
        args.analyze_competition = False

    if getattr(args, "light", False):
        overridden = []
        for flag in [
            "verbose_output",
            "output_confidence",
            "analyze_competition",
            "calculate_group_confidence",
            "dump_em_classes",
        ]:
            if getattr(args, flag, False):
                overridden.append(f"--{flag}")
                setattr(args, flag, False)
        if overridden:
            logging.warning(f"--light mode: disabling {', '.join(overridden)}")
        logging.info(
            "Light mode enabled: skipping prior tracking, confidence metrics, and verbose outputs"
        )

    if args.output_tpm:
        # The EqC builder measures the fragment distribution during its BAM scan,
        # so --frag_stats_dir is no longer the only source; the per-sample source
        # actually used is reported by prepare_length_vector.
        if args.frag_stats_dir:
            logging.warning(FRAG_STATS_DIR_DEPRECATED)
            logging.info(
                f"Using fragment length statistics from directory: {args.frag_stats_dir}"
            )
        elif args.mean_fragment_length:
            logging.info(
                f"Using fixed fragment length {args.mean_fragment_length} for normalization."
            )
        else:
            logging.info(
                "Effective lengths will use the fragment distribution measured "
                "during the BAM scan."
            )


def calculate_tpm(final_counts, sample_length_vectors):
    """Calculate TPM values from final EM counts and per-sample length vectors."""
    idx = final_counts.index
    n_rows = len(idx)
    is_identity = (
        n_rows > 0
        and idx.dtype in ["int64", "int32"]
        and idx[0] == 0
        and idx[-1] == n_rows - 1
        and (
            (isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1)
            or np.array_equal(idx.to_numpy(), np.arange(n_rows))
        )
    )

    if is_identity:
        n_cols = len(final_counts.columns)
        tpm_mat = np.zeros((n_rows, n_cols), dtype=np.float64)
        for col_idx, col_name in enumerate(final_counts.columns):
            lengths_s = sample_length_vectors[col_name]
            l_idx = lengths_s.index.to_numpy()
            if (
                len(l_idx) > 0
                and l_idx.dtype in ["int64", "int32"]
                and l_idx[0] >= 0
                and l_idx[-1] < n_rows
            ):
                rpk_arr = np.zeros(n_rows, dtype=np.float64)
                counts_col = final_counts[col_name].to_numpy(
                    dtype=np.float64, copy=False
                )
                lengths_kb = lengths_s.to_numpy(dtype=np.float64, copy=False) / 1000.0
                rpk_sub = counts_col[l_idx] / lengths_kb
                if not np.isfinite(rpk_sub).all():
                    np.nan_to_num(rpk_sub, copy=False, nan=0.0)
                rpk_arr[l_idx] = rpk_sub
                scaling_factor = pd.Series(rpk_arr).sum() / 1_000_000
                if scaling_factor > 0:
                    tpm_mat[:, col_idx] = rpk_arr / scaling_factor
            else:
                lengths_kb = lengths_s / 1000.0
                rpk = final_counts[col_name].div(lengths_kb).fillna(0)
                scaling_factor = rpk.sum() / 1_000_000
                if scaling_factor > 0:
                    tpm_mat[:, col_idx] = (rpk / scaling_factor).to_numpy()
        return pd.DataFrame(tpm_mat, index=idx, columns=final_counts.columns)

    tpm_df = pd.DataFrame(index=final_counts.index, dtype=float)
    for col_name in final_counts.columns:
        lengths_kb = sample_length_vectors[col_name] / 1000.0
        rpk = final_counts[col_name].div(lengths_kb).fillna(0)
        scaling_factor = rpk.sum() / 1_000_000
        tpm_df[col_name] = rpk / scaling_factor if scaling_factor > 0 else 0
    return tpm_df


def main():
    parser = build_argument_parser()
    args = parse_args_with_config(parser)
    setup_logging(args.prefix)

    start_time = time.time()
    command_string = " ".join([shlex.quote(arg) for arg in sys.argv])
    logging.info("==================================================")
    logging.info("              MAJEC Pipeline Started              ")
    logging.info("==================================================")
    logging.info(f" MAJEC version: {MAJEC_VERSION}")
    eqc_builder_info = builder_provenance()
    if RUST_AVAILABLE:
        logging.info(
            f" EqC builder: Rust majec_core {eqc_builder_info['majec_core_version']} "
            f"(sha256 {str(eqc_builder_info['majec_core_sha256'])[:16]})"
        )
        problem = core_incompatibility()
        if problem:
            logging.error(f"Cannot use the compiled EqC builder: {problem}")
            sys.exit(1)
    else:
        problem = _missing_eqc_builder()
        if problem:
            logging.error(problem)
            sys.exit(1)
        if not getattr(args, "long_read", False):  # --long_read stops in validate_args
            logging.warning(
                " EqC builder: pure-Python pysam fallback (majec_core not installed). "
                "Results are the same; the BAM scan is roughly 6x slower. "
                "Install majec-core for the compiled builder."
            )
    logging.info(f" Execution command:")
    logging.info(f"  {command_string}")
    logging.info(f"Processing {len(args.bams)} BAM files with {args.threads} threads.")
    logging.info(f"  -> Strand specificity: {args.strandedness}")
    logging.info(f"  -> Paired-end mode: {'Yes' if args.paired_end else 'No'}")
    logging.info(f"  -> Output prefix: {args.prefix}")

    validate_args(args)

    try:
        (
            string_to_int,
            int_to_string,
            junction_string_to_int,
            junction_int_to_string,
            gene_map,
            te_map,
            junction_map,
            transcript_junction_order,
            transcript_info,
            transcript_expected_junctions,
            subset_relationships,
            splice_competitor_map,
            metadata,
            exon_index,
            junction_unstranded,
        ) = load_preprocessed_annotations(args.annotation)
    except Exception as e:
        logging.error(f"Failed to load annotation file: {e}")
        sys.exit(1)

    logging.info("Annotation & Feature Status:")
    logging.info(f"  -> Loaded annotation: {os.path.basename(args.annotation)}")
    logging.info(f"  -> Total transcripts in annotation: {metadata['n_transcripts']:,}")

    if args.use_tsl_penalty and not metadata.get("has_tsl_data", False):
        logging.warning("--use_tsl_penalty specified but annotation has no TSL data")
        logging.warning("TSL penalties will not be applied")
        args.use_tsl_penalty = False

    cache_manager = None
    if args.use_cache or args.rebuild_cache:
        cache_manager = PipelineCache(args.cache_dir)
        logging.info(f"Cache manager initialized with directory: {args.cache_dir}")

    need_fresh_scan = True
    if cache_manager and not args.rebuild_cache:
        need_fresh_scan = not all(
            cache_manager.is_cache_valid(
                get_sample_name_from_bam(bam), bam, metadata, args
            )[0]
            for bam in args.bams
        )

    mp_ctx = _mp_context()
    use_fork_cow = mp_ctx.get_start_method() == "fork"

    n_total = len(int_to_string)

    te_context_codes = None
    if te_map is not None and len(te_map) > 0:
        cached_ctx = te_map.attrs.get("te_context_codes")
        if cached_ctx is not None and len(cached_ctx) == n_total:
            te_context_codes = cached_ctx
        else:
            ctx_t0 = time.time()
            te_context_codes = classify_te_genomic_context(
                transcript_info, n_total, exon_index=exon_index
            )
            logging.info(
                f"  -> Classified TE genomic contexts in {time.time() - ctx_t0:.2f}s"
            )

    # Built before the fork-path gene-body attach below: the TE mask keeps TE
    # features out of the gene-exon spans used by the scan-time QC counters.
    te_feature_mask = None
    if te_map is not None and len(te_map) > 0:
        te_feature_mask = np.zeros(n_total, dtype=np.uint8)
        te_ids = te_map["LocusID"].to_numpy(dtype=np.int64, copy=False)
        valid_te = te_ids[(te_ids >= 0) & (te_ids < n_total)]
        te_feature_mask[valid_te] = 1
        if (
            getattr(args, "long_read", False)
            and getattr(args, "lr_te_min_frac", 0.0) > 0.0
        ):
            logging.info(
                f"  -> Built long-read TE mask: {int(te_feature_mask.sum()):,} TE features "
                f"(min read-in-TE fraction={args.lr_te_min_frac:.2f})"
            )

    if not need_fresh_scan:
        exon_index = None
        junction_unstranded = None
    elif use_fork_cow:
        gene_bodies = build_gene_body_spans(transcript_info) if RUST_AVAILABLE else None
        exon_index = ensure_rust_exon_index(
            exon_index, gene_bodies=gene_bodies, te_feature_mask=te_feature_mask
        )
        junction_unstranded = prepare_junction_unstranded_for_rust(junction_unstranded)

    transcript_lengths_arr = None
    if args.output_tpm and transcript_info and len(transcript_info) == n_total:
        transcript_lengths_arr = np.ones(n_total, dtype=np.int64)
        for tid, info in transcript_info.items():
            if 0 <= tid < n_total:
                transcript_lengths_arr[tid] = info.get("transcript_length", 1)

    locus_group_arrays = (
        build_locus_group_arrays(gene_map, te_map, n_total)
        if args.output_confidence
        else None
    )
    group_csr = (
        build_group_csr_index(gene_map, te_map)
        if args.calculate_group_confidence
        else None
    )
    gene_to_transcripts_map = (
        gene_map.groupby("AggregateID")["LocusID"].apply(list).to_dict()
        if (
            args.output_confidence
            and args.verbose_output
            and junction_map
            and gene_map is not None
        )
        else None
    )

    if gene_map is not None:
        _prepare_map_agg_plan(gene_map, n_total)
    if te_map is not None:
        _prepare_map_agg_plan(te_map, n_total)

    active_tx_junc_order = (
        transcript_junction_order
        if (args.use_junction_completeness or args.use_subset_penalty)
        else None
    )

    use_coverage_profile = not getattr(args, "no_coverage_profile", False) and (
        args.use_junction_completeness or args.use_subset_penalty
    )
    junction_csr = None
    if use_coverage_profile and active_tx_junc_order and junction_int_to_string:
        jcsr_t0 = time.time()
        junction_csr = build_junction_csr(
            active_tx_junc_order,
            transcript_info,
            junction_map,
            junction_int_to_string,
            splice_competitor_map=splice_competitor_map,
            subset_relationships=subset_relationships,
            n_total=n_total,
        )
        if junction_csr is not None:
            backend = "Rust CSR" if rust_junction_priors_available() else "Python CSR"
            logging.info(
                f"  -> Built junction CSR index in {time.time() - jcsr_t0:.2f}s "
                f"({junction_csr['n_spliced']:,} spliced tx, "
                f"{len(junction_csr['cal_tx_pos']):,} calibration-eligible, "
                f"backend={backend})"
            )

    pipeline_context = {
        "junction_map": junction_map,
        "junction_string_to_int": junction_string_to_int,
        "junction_int_to_string": junction_int_to_string,
        "transcript_junction_order": active_tx_junc_order,
        "cached_results": {},
        "global_thresholds": None,
        "gene_map": gene_map,
        "te_map": te_map,
        "transcript_info": transcript_info,
        "transcript_expected_junctions": transcript_expected_junctions,
        "subset_relationships": subset_relationships,
        "splice_competitor_map": splice_competitor_map,
        "exon_index": exon_index,
        "junction_unstranded": junction_unstranded,
        "junction_csr": junction_csr,
        "annotation_metadata": metadata,
    }
    if cache_manager is not None:
        pipeline_context["cache_manager"] = cache_manager

    worker_init_tuple = (
        int_to_string,
        string_to_int,
        junction_int_to_string,
        junction_string_to_int,
        junction_map,
        active_tx_junc_order,
        transcript_info,
        subset_relationships,
        splice_competitor_map,
        transcript_expected_junctions,
        gene_map,
        te_map,
        exon_index,
        junction_unstranded,
        transcript_lengths_arr,
        locus_group_arrays,
        group_csr,
        gene_to_transcripts_map,
        junction_csr,
        te_feature_mask,
    )

    # Set globals in parent; under fork workers inherit them zero-copy via CoW
    init_worker(*worker_init_tuple)
    pool_initargs = None if use_fork_cow else worker_init_tuple

    if use_fork_cow:
        gc.collect()
        gc.freeze()

    try:
        staging_parent = _staging_parent(args)
        _check_staging_space(args, staging_parent, n_total)
        with tempfile.TemporaryDirectory(
            prefix=f"{os.path.basename(args.prefix) or 'majec'}_tmp_",
            dir=staging_parent,
        ) as temp_dir:
            logging.info(f"Using temporary directory: {temp_dir}")

            (
                final_total_counts,
                sample_length_vectors,
                transcript_conf_summaries,
                group_conf_dfs,
                competition_results,
                str_index,
            ) = run_joint_em_pipeline_encoded(
                pipeline_context,
                args,
                temp_dir,
                string_to_int,
                int_to_string,
                mp_ctx=mp_ctx,
                pool_initargs=pool_initargs,
            )

            if args.output_confidence:
                if transcript_conf_summaries:
                    transcript_summary = pd.concat(transcript_conf_summaries, axis=1)
                    transcript_summary = decode_transcript_ids(
                        transcript_summary, int_to_string
                    )
                    output_file = f"{args.prefix}_transcript_confidence_summary.tsv.gz"
                    transcript_summary.to_csv(
                        output_file,
                        sep="\t",
                        compression={"method": "gzip", "compresslevel": 1},
                    )
                    del transcript_summary
                    logging.info(
                        f"✅ Saved transcript confidence summary for {len(transcript_conf_summaries)} samples"
                    )
                del transcript_conf_summaries
            else:
                logging.info(
                    "Skipping confidence metrics output as --output_confidence is not set."
                )

            tpm_df = None
            if args.output_tpm:
                logging.info("Calculating TPM values from final counts...")
                tpm_df = calculate_tpm(final_total_counts, sample_length_vectors)
                tpm_filepath = f"{args.prefix}_total_EM_TPM.tsv"
                pd.DataFrame(
                    tpm_df.to_numpy().round(6),
                    index=str_index,
                    columns=tpm_df.columns,
                ).to_csv(tpm_filepath, sep="\t")
                logging.info(f"Final TPM estimates saved to: {tpm_filepath}")

            if args.analyze_competition and competition_results:
                analyze_competition_patterns(
                    competition_results,
                    args.prefix,
                    int_to_string=int_to_string,
                )
            del competition_results

            # --- AGGREGATION STEP ---
            logging.info("Aggregating final counts by gene symbol and TE subfamily...")
            if te_map is not None and args.te_coordinates:
                write_te_locus_coordinates(
                    transcript_info,
                    int_to_string,
                    te_map,
                    args.prefix,
                    te_context_codes=te_context_codes,
                )

            final_aggregated_counts = None
            sample_qc_warnings = []
            if gene_map is not None:
                final_aggregated_counts = _aggregate_genes_and_tes(
                    final_total_counts, gene_map, te_map
                )

                if not final_aggregated_counts.empty:
                    agg_filepath = f"{args.prefix}_total_EM_aggregated_counts.tsv"
                    final_aggregated_counts.to_csv(agg_filepath, sep="\t")
                    logging.info(
                        f"Final aggregated counts saved to: {agg_filepath} ({len(final_aggregated_counts)} groups)"
                    )
                else:
                    logging.error("No aggregated counts to save!")

                _, sample_qc_warnings, _ = build_and_write_sample_qc(
                    final_total_counts=final_total_counts,
                    final_aggregated_counts=final_aggregated_counts,
                    sample_scan_stats=pipeline_context.get("sample_scan_stats"),
                    junction_totals_by_sample=pipeline_context.get(
                        "junction_totals_by_sample"
                    ),
                    te_context_codes=te_context_codes,
                    gene_map=gene_map,
                    te_map=te_map,
                    strandedness=args.strandedness,
                    long_read=bool(getattr(args, "long_read", False)),
                    prefix=args.prefix,
                )

                if (
                    not final_aggregated_counts.empty
                    and args.output_tpm
                    and tpm_df is not None
                ):
                    logging.info("Aggregating TPMs by gene symbol and TE subfamily...")
                    final_aggregated_tpm = _aggregate_genes_and_tes(
                        tpm_df, gene_map, te_map
                    )
                    if not final_aggregated_tpm.empty:
                        agg_tpm_filepath = f"{args.prefix}_total_EM_aggregated_TPM.tsv"
                        final_aggregated_tpm.to_csv(agg_tpm_filepath, sep="\t")
                        logging.info(
                            f"Final aggregated TPMs saved to: {agg_tpm_filepath}"
                        )
                    del final_aggregated_tpm

                if (
                    args.calculate_group_confidence
                    and not final_aggregated_counts.empty
                    and group_csr is not None
                ):
                    logging.info("\n=== CALCULATING GROUP-LEVEL CONFIDENCE METRICS ===")
                    try:
                        gc_write_start = time.time()
                        if len(final_aggregated_counts) != len(group_csr["group_ids"]):
                            agg_set = set(final_aggregated_counts.index)
                            group_conf_dfs = [
                                d[d["group_id"].isin(agg_set)].reset_index(drop=True)
                                for d in group_conf_dfs
                            ]
                        strategy = (
                            "group-parallel"
                            if len(args.bams) == 1
                            else "sample-parallel"
                        )
                        write_group_confidence_outputs(
                            sample_dfs=group_conf_dfs,
                            total_groups=len(final_aggregated_counts),
                            n_gene_groups=group_csr["n_gene_groups"],
                            n_te_groups=group_csr["n_te_groups"],
                            n_samples=len(args.bams),
                            n_processes=args.threads,
                            processing_time=time.time() - gc_write_start,
                            output_prefix=args.prefix,
                            log_weight=getattr(
                                args, "group_confidence_log_weight", False
                            ),
                            dominance_threshold=getattr(
                                args, "group_confidence_dominance_threshold", 0.5
                            ),
                            min_expression_threshold=getattr(
                                args, "confidence_min_expression", 1.0
                            ),
                            compression_level=1,
                            strategy=strategy,
                        )
                    except Exception as e:
                        logging.error(
                            f"Failed to calculate group confidence metrics: {e}"
                        )
                        traceback.print_exc()
                del group_conf_dfs
            else:
                logging.error(
                    "Could not perform final aggregation due to GTF parsing errors."
                )
    finally:
        if use_fork_cow:
            gc.unfreeze()

    # Write the run manifest on every run. It records the version and the EqC
    # builder (provenance) as well as the files majec_build_db ingests. Without
    # caching, cache_files is empty and majec_build_db skips the junction tables.
    manifest_path = f"{args.prefix}_run_manifest.json"

    def _written(paths):
        """key -> absolute path, for the files this run actually wrote."""
        return {k: os.path.abspath(v) for k, v in paths.items() if os.path.exists(v)}

    summary_files = _written(
        {
            "transcript_counts": f"{args.prefix}_total_EM_counts.tsv",
            "transcript_tpm": f"{args.prefix}_total_EM_TPM.tsv",
            "aggregated_counts": f"{args.prefix}_total_EM_aggregated_counts.tsv",
            "aggregated_tpm": f"{args.prefix}_total_EM_aggregated_TPM.tsv",
            "junction_counts": f"{args.prefix}_junction_counts.tsv",
            "group_confidence": f"{args.prefix}_group_confidence_comprehensive.tsv.gz",
            "transcript_confidence_summary": f"{args.prefix}_transcript_confidence_summary.tsv.gz",
            "prior_adjustment_summary": f"{args.prefix}_prior_adjustment_summary.tsv",
            "te_locus_coordinates": f"{args.prefix}_TE_locus_coordinates.tsv",
            "sample_qc": f"{args.prefix}_sample_qc.tsv",
        }
    )
    # Built from the sample list, not from the confidence step, so prior-adjustment
    # reports from a --verbose_output run without --output_confidence are listed too.
    per_sample_files = {}
    for bam in args.bams:
        sample_name = get_sample_name_from_bam(bam)
        written = _written(
            {
                "priors": f"{args.prefix}_{sample_name}_prior_adjustments.tsv.gz",
                "metrics_sparse": f"{args.prefix}_{sample_name}_transcript_metrics_SPARSE.tsv.gz",
                "confidence_dense": f"{args.prefix}_{sample_name}_counts_with_confidence.tsv.gz",
                "high_confidence": f"{args.prefix}_{sample_name}_high_confidence_counts.tsv.gz",
            }
        )
        if written:
            per_sample_files[sample_name] = written

    def _jsonable(value):
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)

    manifest_data = {
        "run_prefix": args.prefix,
        "majec_version": MAJEC_VERSION,
        "eqc_builder": eqc_builder_info,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "annotation_file": os.path.abspath(args.annotation),
        "samples": [get_sample_name_from_bam(bam) for bam in args.bams],
        # what was written, so majec_build_db and majec_visualize can say which
        # flag a missing table needs
        "outputs": {
            "light": bool(getattr(args, "light", False)),
            "output_tpm": bool(args.output_tpm),
            "output_confidence": bool(args.output_confidence),
            "verbose_output": bool(args.verbose_output),
            "te_coordinates": bool(args.te_coordinates),
            "use_cache": bool(args.use_cache or args.rebuild_cache),
        },
        "junction_counts": "fragment_1/NH",
        "long_read": bool(getattr(args, "long_read", False)),
        "tpm_normalization": (
            "cpm_uniform_length"
            if (
                getattr(args, "long_read", False)
                and not args.frag_stats_dir
                and not args.mean_fragment_length
            )
            else "effective_length"
        ),
        "coverage_profile": (
            {
                "enabled": True,
                "backend": "rust" if rust_junction_priors_available() else "python",
            }
            if use_coverage_profile and junction_csr is not None
            # "none": neither completeness nor subset penalties ran.
            else {
                "enabled": False,
                "backend": (
                    "legacy"
                    if (args.use_junction_completeness or args.use_subset_penalty)
                    else "none"
                ),
            }
        ),
        "arguments": {k: _jsonable(v) for k, v in sorted(vars(args).items())},
        "cache_files": pipeline_context.get("cache_path_manifest") or {},
        "summary_files": summary_files,
        "per_sample_files": per_sample_files,
        "sample_qc_warnings": sample_qc_warnings,
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=4)  # Use indent=4 for better readability
    logging.info(f"✅ Saved COMPLETE run manifest to: {manifest_path}")

    elapsed_time = time.time() - start_time
    logging.info(f"\n=== PIPELINE COMPLETED IN {elapsed_time/60:.1f} minutes ===")
    logging.info(
        f"Junction-aware: {'Yes' if pipeline_context['junction_map'] else 'No'}"
    )
    logging.info(f"Annotation: {os.path.basename(args.annotation)}")
    logging.info(f"Transcripts: {len(int_to_string):,}")


if __name__ == "__main__":
    main()
