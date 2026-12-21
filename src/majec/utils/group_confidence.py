#!/usr/bin/env python
"""
Fixed version of group_confidence_metrics_parallel_integrated.py
Main change: Adaptive parallelization for single sample processing
"""

import pandas as pd
import numpy as np
import logging
import json
from collections import defaultdict, Counter
import multiprocessing
import time

GROUP_CONFIDENCE_COLUMN_ORDER = [
    "sample",
    "group_id",
    "aggregated_count",
    "n_expressed_transcripts",
    "n_total_transcripts",
    "weighted_unique_fraction",
    "weighted_dominant_reads_fraction",
    "weighted_shared_fraction",
    "strong_evidence_fraction",
    "weighted_confidence",
    "high_conf_fraction",
    "gini_coefficient",
    "effective_copies",
    "dominant_transcript",
    "dominant_fraction",
    "has_junction_validation",
    "group_type",
    "intra_group_competition",
    "inter_group_competition",
    "main_external_competitor",
    "ambiguous_fraction_group_distinguishability",
    "holistic_group_distinguishability",
    "holistic_group_external_distinguishability",
    "ambiguous_fraction_external_distinguishability",
    "is_dominated",
]


def build_group_csr_index(gene_map, te_map):
    """Pre-build flat CSR group -> LocusID arrays once for zero-copy sharing."""
    if gene_map is None or gene_map.empty:
        if te_map is None or te_map.empty:
            return None
        all_mappings = te_map
        gene_groups = set()
        te_groups = set(te_map["AggregateID"].unique())
    elif te_map is not None and not te_map.empty:
        all_mappings = pd.concat([gene_map, te_map], ignore_index=True)
        gene_groups = set(gene_map["AggregateID"].unique())
        te_groups = set(te_map["AggregateID"].unique())
    else:
        all_mappings = gene_map
        gene_groups = set(gene_map["AggregateID"].unique())
        te_groups = set()

    agg_vals = all_mappings["AggregateID"].to_numpy()
    loci_vals = all_mappings["LocusID"].to_numpy(dtype=np.int64, copy=False)

    codes, uniques = pd.factorize(agg_vals, sort=True)
    order = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order]
    group_loci = loci_vals[order]

    n_groups = len(uniques)
    counts_per_group = np.bincount(sorted_codes, minlength=n_groups)
    group_offsets = np.empty(n_groups + 1, dtype=np.int64)
    group_offsets[0] = 0
    np.cumsum(counts_per_group, out=group_offsets[1:])

    group_ids = uniques.tolist()
    group_types = ["gene" if gid in gene_groups else "te" for gid in group_ids]

    return {
        "group_ids": group_ids,
        "group_loci": group_loci,
        "group_offsets": group_offsets,
        "n_total_per_group": counts_per_group.astype(np.int64),
        "group_types": group_types,
        "n_gene_groups": len(gene_groups),
        "n_te_groups": len(te_groups),
    }


def compute_sample_group_confidence_df(
    sample,
    counts_arr,
    confidence_data,
    distinguishability_data,
    junction_data,
    group_csr,
    log_weight=False,
    dominance_threshold=0.5,
    min_expression_threshold=1.0,
    int_to_string=None,
    valid_group_mask=None,
    agg_counts_override=None,
):
    """Compute all group-level confidence metrics for one sample directly into a DataFrame."""
    group_ids = group_csr["group_ids"]
    group_loci = group_csr["group_loci"]
    group_offsets = group_csr["group_offsets"]
    n_total_arr = group_csr["n_total_per_group"]
    group_types = group_csr["group_types"]
    n_groups = len(group_ids)

    if n_groups == 0:
        return pd.DataFrame(columns=GROUP_CONFIDENCE_COLUMN_ORDER)

    n_counts = len(counts_arr)
    in_bounds = (group_loci >= 0) & (group_loci < n_counts)
    if in_bounds.all():
        loci_expr = counts_arr[group_loci]
    else:
        loci_expr = np.where(
            in_bounds, counts_arr[np.clip(group_loci, 0, max(n_counts - 1, 0))], 0.0
        )

    if agg_counts_override is not None:
        agg_counts_arr = agg_counts_override
    else:
        agg_counts_arr = np.add.reduceat(loci_expr, group_offsets[:-1])
    expr_mask = loci_expr >= min_expression_threshold
    n_expr_arr = np.add.reduceat(expr_mask.astype(np.int64), group_offsets[:-1])

    w_uniq_col = np.zeros(n_groups, dtype=np.float64)
    w_dom_col = np.zeros(n_groups, dtype=np.float64)
    w_shared_col = np.zeros(n_groups, dtype=np.float64)
    strong_ev_col = np.zeros(n_groups, dtype=np.float64)
    w_conf_col = np.zeros(n_groups, dtype=np.float64)
    hi_conf_col = np.zeros(n_groups, dtype=np.float64)
    gini_col = np.full(n_groups, np.nan, dtype=np.float64)
    eff_copies_col = np.zeros(n_groups, dtype=np.float64)
    dom_tx_col = [None] * n_groups
    dom_frac_col = np.zeros(n_groups, dtype=np.float64)
    has_junc_col = np.zeros(n_groups, dtype=bool)
    intra_col = np.zeros(n_groups, dtype=np.float64)
    inter_col = np.zeros(n_groups, dtype=np.float64)
    main_ext_col = [None] * n_groups
    amb_dist_col = np.full(n_groups, np.nan, dtype=np.float64)
    hol_dist_col = np.full(n_groups, np.nan, dtype=np.float64)
    hol_ext_col = np.full(n_groups, np.nan, dtype=np.float64)
    amb_ext_col = np.full(n_groups, np.nan, dtype=np.float64)
    is_dom_col = [None] * n_groups

    n_i2s = len(int_to_string) if int_to_string else 0
    expressed_group_indices = np.flatnonzero(n_expr_arr > 0)
    if valid_group_mask is not None:
        expressed_group_indices = expressed_group_indices[
            valid_group_mask[expressed_group_indices]
        ]

    for g in expressed_group_indices.tolist():
        s = group_offsets[g]
        e = group_offsets[g + 1]
        m = expr_mask[s:e]
        exp_t = group_loci[s:e][m]
        exp_v = loci_expr[s:e][m]
        n_exp = len(exp_v)
        sum_v = float(np.sum(exp_v))
        agg_c = agg_counts_arr[g]

        exp_t_list = exp_t.tolist()
        exp_v_list = exp_v.tolist()

        # Confidence weighted average
        conf_w = []
        conf_s = []
        u_sum = 0.0
        sh_sum = 0.0
        dom_reads_sum = 0.0
        dist_sum = 0.0
        intra_sum = 0.0
        inter_sum = 0.0
        abs_inter_sum = 0.0
        ext_votes = None
        has_junc = False

        for t_id, t_expr in zip(exp_t_list, exp_v_list):
            c_entry = confidence_data.get(t_id)
            if c_entry is not None:
                conf_w.append(t_expr)
                conf_s.append(c_entry["confidence_score"])
                u_sum += c_entry.get("unique_fraction", 0.0) * t_expr
                sh_sum += c_entry.get("shared_read_fraction", 0.0) * t_expr

            d_entry = distinguishability_data.get(t_id)
            if d_entry is not None:
                dom_reads_sum += d_entry.get("dominant_reads", 0.0)
                dist_sum += d_entry.get("distinguishability_score", 1.0) * t_expr
                intra_sum += d_entry.get("intra_gene_competition_frac", 0.0) * t_expr
                inter_sum += d_entry.get("inter_gene_competition_frac", 0.0) * t_expr
                abs_inter_sum += (
                    d_entry.get("ambiguous_fraction_abs_inter_dist", 1.0) * t_expr
                )
                strongest_ext = d_entry.get("strongest_external_competitor_gene")
                if strongest_ext is not None:
                    if ext_votes is None:
                        ext_votes = {strongest_ext: t_expr}
                    else:
                        ext_votes[strongest_ext] = (
                            ext_votes.get(strongest_ext, 0.0) + t_expr
                        )
            else:
                dist_sum += 1.0 * t_expr
                abs_inter_sum += 1.0 * t_expr

            if not has_junc:
                j_entry = junction_data.get(t_id)
                if j_entry is not None and j_entry.get(
                    "has_unique_junction_support", False
                ):
                    has_junc = True

        if conf_s:
            weights = np.array(conf_w, dtype=np.float64)
            scores = np.array(conf_s, dtype=np.float64)
            if log_weight:
                weights = np.log1p(weights)
            w_tot = float(np.sum(weights))
            if w_tot > 0.0:
                w_conf_col[g] = float(np.sum(scores * weights)) / w_tot
                hi_conf_col[g] = float(np.sum(weights[scores > 0.8])) / w_tot

        inv_sum_v = (1.0 / sum_v) if sum_v > 0.0 else 0.0
        g_uniq = u_sum * inv_sum_v
        g_shared = sh_sum * inv_sum_v
        g_dom_frac = (dom_reads_sum / agg_c) if agg_c > 0.0 else np.nan

        w_uniq_col[g] = g_uniq
        w_dom_col[g] = g_dom_frac
        w_shared_col[g] = g_shared
        strong_ev_col[g] = g_uniq + g_dom_frac

        g_intra = intra_sum * inv_sum_v
        g_inter = inter_sum * inv_sum_v
        g_dist = dist_sum * inv_sum_v
        g_abs_ext = abs_inter_sum * inv_sum_v

        intra_col[g] = g_intra
        inter_col[g] = g_inter
        amb_dist_col[g] = g_dist
        amb_ext_col[g] = g_abs_ext
        hol_dist_col[g] = (1.0 - g_shared) + (g_shared * g_dist)
        hol_ext_col[g] = (1.0 - g_shared) + (g_shared * g_abs_ext)

        if ext_votes is not None:
            main_ext_col[g] = max(ext_votes.items(), key=lambda item: item[1])[0]

        if n_exp == 1:
            if sum_v > 0.0:
                gini_col[g] = 0.0
                eff_copies_col[g] = float(2 ** (-np.log2(1.0 + 1e-10)))
            dom_t = exp_t_list[0]
            dom_f = 1.0 if sum_v > 0.0 else 0.0
        else:
            gini_col[g] = calculate_gini_coefficient(exp_v)
            eff_copies_col[g] = calculate_effective_copy_number(exp_v)
            dom_idx = int(np.argmax(exp_v))
            dom_t = exp_t_list[dom_idx]
            dom_f = (exp_v_list[dom_idx] * inv_sum_v) if sum_v > 0.0 else 0.0

        dom_tx_col[g] = (
            int_to_string[dom_t]
            if (int_to_string and 0 <= dom_t < n_i2s)
            else str(dom_t)
        )
        dom_frac_col[g] = dom_f
        is_dom_col[g] = bool(dom_f > dominance_threshold)
        has_junc_col[g] = has_junc

    df = pd.DataFrame(
        {
            "sample": [sample] * n_groups,
            "group_id": group_ids,
            "aggregated_count": agg_counts_arr,
            "n_expressed_transcripts": n_expr_arr,
            "n_total_transcripts": n_total_arr,
            "weighted_unique_fraction": w_uniq_col,
            "weighted_dominant_reads_fraction": w_dom_col,
            "weighted_shared_fraction": w_shared_col,
            "strong_evidence_fraction": strong_ev_col,
            "weighted_confidence": w_conf_col,
            "high_conf_fraction": hi_conf_col,
            "gini_coefficient": gini_col,
            "effective_copies": eff_copies_col,
            "dominant_transcript": dom_tx_col,
            "dominant_fraction": dom_frac_col,
            "has_junction_validation": has_junc_col,
            "group_type": group_types,
            "intra_group_competition": intra_col,
            "inter_group_competition": inter_col,
            "main_external_competitor": main_ext_col,
            "ambiguous_fraction_group_distinguishability": amb_dist_col,
            "holistic_group_distinguishability": hol_dist_col,
            "holistic_group_external_distinguishability": hol_ext_col,
            "ambiguous_fraction_external_distinguishability": amb_ext_col,
            "is_dominated": is_dom_col,
        },
        columns=GROUP_CONFIDENCE_COLUMN_ORDER,
    )
    if valid_group_mask is not None and not valid_group_mask.all():
        df = df.loc[valid_group_mask].reset_index(drop=True)
    return df


def write_group_confidence_outputs(
    sample_dfs,
    total_groups,
    n_gene_groups,
    n_te_groups,
    n_samples,
    n_processes,
    processing_time,
    output_prefix,
    log_weight=False,
    dominance_threshold=0.5,
    min_expression_threshold=1.0,
    compression_level=1,
    strategy="sample-parallel",
):
    """Write comprehensive group confidence TSV.gz and summary JSON directly from per-sample DataFrames."""
    io_start = time.time()
    logging.info("Creating output files with optimized DataFrame building...")
    logging.info("Preparing comprehensive report...")
    comprehensive_df = (
        pd.concat(sample_dfs, ignore_index=True)
        if sample_dfs
        else pd.DataFrame(columns=GROUP_CONFIDENCE_COLUMN_ORDER)
    )
    comprehensive_file = f"{output_prefix}_group_confidence_comprehensive.tsv.gz"
    comprehensive_df.to_csv(
        comprehensive_file,
        sep="\t",
        index=False,
        compression={"method": "gzip", "compresslevel": compression_level},
    )
    logging.info("Wrote comprehensive report")

    total_items = n_samples * total_groups
    items_per_sec = total_items / max(processing_time, 1e-6)
    summary_stats = {
        "total_groups": int(total_groups),
        "gene_groups": int(n_gene_groups),
        "te_groups": int(n_te_groups),
        "mode": "parallel_optimized_full",
        "parallelization": {
            "strategy": strategy,
            "n_processes": int(n_processes),
            "total_items": int(total_items),
            "processing_time": processing_time,
            "items_per_second": items_per_sec,
        },
        "parameters": {
            "log_weight": log_weight,
            "dominance_threshold": dominance_threshold,
            "min_expression_threshold": min_expression_threshold,
        },
    }
    summary_file = f"{output_prefix}_group_confidence_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary_stats, f, indent=2)
    return time.time() - io_start


def calculate_gini_coefficient(values):
    """
    Calculate Gini coefficient for expression dominance.
    0 = perfect equality, 1 = perfect inequality
    """
    if len(values) == 0 or np.sum(values) == 0:
        return np.nan

    # Sort values
    sorted_values = np.sort(values)
    n = len(values)

    # Calculate Gini
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_values)) / (n * np.sum(sorted_values)) - (
        n + 1
    ) / n


def calculate_effective_copy_number(expression_values):
    """
    Calculate effective copy number (perplexity of expression distribution).
    Indicates how many transcripts effectively contribute to expression.
    """
    if len(expression_values) == 0 or np.sum(expression_values) == 0:
        return 0

    # Normalize to probabilities
    probs = expression_values / np.sum(expression_values)

    # Calculate entropy
    entropy = -np.sum(probs * np.log2(probs + 1e-10))

    # Convert to effective number
    return 2**entropy


def process_sample_vectorized(args):
    """
    Process all groups for a sample using vectorized operations.
    Unchanged from original.
    """
    (
        sample,
        sample_data,
        group_to_transcripts,
        aggregated_counts,
        gene_groups,
        te_groups,
        params,
    ) = args

    # Extract data once
    transcript_data = sample_data.get("transcript_data", {})
    confidence_data = sample_data.get("confidence_data", {})
    distinguishability_data = sample_data.get("distinguishability_data", {})
    junction_data = sample_data.get("junction_data", {})

    int_to_string = params.get("int_to_string")

    # Pre-allocate results dictionary
    group_metrics = {}

    # Get all group IDs that exist in aggregated counts
    valid_groups = [
        gid for gid in group_to_transcripts.keys() if gid in aggregated_counts.index
    ]

    # Process all groups for this sample
    for group_id in valid_groups:
        transcripts = group_to_transcripts[group_id]
        aggregated_count = aggregated_counts.loc[group_id, sample]

        # Vectorized expression filtering
        expr_values = np.array([transcript_data.get(t, 0) for t in transcripts])
        mask = expr_values >= params["min_expression_threshold"]

        if not np.any(mask):
            # No expressed transcripts - use minimal metrics
            group_metrics[group_id] = {
                "aggregated_count": aggregated_count,
                "n_expressed_transcripts": 0,
                "n_total_transcripts": len(transcripts),
                "weighted_unique_fraction": 0.0,
                "weighted_dominant_reads_fraction": 0.0,
                "weighted_shared_fraction": 0.0,
                "strong_evidence_fraction": 0.0,
                "weighted_confidence": 0,
                "high_conf_fraction": 0,
                "gini_coefficient": np.nan,
                "effective_copies": 0,
                "dominant_transcript": None,
                "dominant_fraction": 0,
                "has_junction_validation": False,
                "group_type": "gene" if group_id in gene_groups else "te",
                "intra_group_competition": 0,
                "inter_group_competition": 0,
                "main_external_competitor": None,
            }
            continue

        # Work with expressed transcripts only
        expressed_transcripts = np.array(transcripts)[mask]
        expressed_values = expr_values[mask]

        # Vectorized confidence calculation
        conf_scores = []
        for t in expressed_transcripts:
            if t in confidence_data:
                conf_scores.append(
                    (transcript_data.get(t, 0), confidence_data[t]["confidence_score"])
                )

        if conf_scores:
            weights = np.array([x[0] for x in conf_scores])
            scores = np.array([x[1] for x in conf_scores])

            if params["log_weight"]:
                weights = np.log1p(weights)

            weighted_conf = np.average(scores, weights=weights)
            high_conf_mask = scores > 0.8
            high_conf_fraction = (
                np.sum(weights[high_conf_mask]) / np.sum(weights)
                if np.sum(weights) > 0
                else 0
            )
        else:
            weighted_conf = 0
            high_conf_fraction = 0

        # Get the 'unique_fraction' for each expressed transcript from confidence_data.
        unique_fraction_scores = np.array(
            [
                confidence_data.get(t, {}).get("unique_fraction", 0.0)
                for t in expressed_transcripts
            ]
        )
        shared_fraction_scores = np.array(
            [
                confidence_data.get(t, {}).get("shared_read_fraction", 0.0)
                for t in expressed_transcripts
            ]
        )

        # Take expression weighted average
        group_weighted_unique_fraction = np.average(
            unique_fraction_scores, weights=expressed_values
        )
        group_weighted_shared_fraction = np.average(
            shared_fraction_scores, weights=expressed_values
        )

        # Get the 'dominant_reads' count for each expressed transcript from distinguishability_data.
        # This is an absolute count, not a fraction.
        dominant_reads_counts = np.array(
            [
                distinguishability_data.get(t, {}).get("dominant_reads", 0.0)
                for t in expressed_transcripts
            ]
        )

        # Sum the absolute dominant reads from all expressed transcripts in the group.
        total_dominant_reads_in_group = np.sum(dominant_reads_counts)
        group_weighted_dominant_reads_fraction = (
            total_dominant_reads_in_group / aggregated_count
        )

        # Competition analysis
        dist_scores = []
        intra_fracs = []
        inter_fracs = []
        external_competitor_votes = []
        abs_intergene_dist = []

        for t_id, t_expr in zip(expressed_transcripts, expressed_values):
            t_metrics = distinguishability_data.get(t_id, {})

            # Aggregate the competition fractions
            dist_scores.append(t_metrics.get("distinguishability_score", 1.0))
            intra_fracs.append(t_metrics.get("intra_gene_competition_frac", 0.0))
            inter_fracs.append(t_metrics.get("inter_gene_competition_frac", 0.0))
            abs_intergene_dist.append(
                t_metrics.get("ambiguous_fraction_abs_inter_dist", 1.0)
            )
            strongest_external = t_metrics.get("strongest_external_competitor_gene")
            if strongest_external is not None:
                # Add a weighted vote to our list
                external_competitor_votes.append((strongest_external, t_expr))

        main_external_competitor = None
        if external_competitor_votes:
            # Sum the expression "votes" for each external gene
            weighted_counts = defaultdict(float)
            for competitor, weight in external_competitor_votes:
                weighted_counts[competitor] += weight

            # The winner is the one with the highest summed expression weight
            main_external_competitor = max(
                weighted_counts.items(), key=lambda item: item[1]
            )[0]

        group_intra_competition = np.average(intra_fracs, weights=expressed_values)
        group_inter_competition = np.average(inter_fracs, weights=expressed_values)
        group_total_distinguishability = np.average(
            dist_scores, weights=expressed_values
        )
        group_total_abs_intergene_dist = np.average(
            abs_intergene_dist, weights=expressed_values
        )

        # Distribution metrics - already optimized
        gini = calculate_gini_coefficient(expressed_values)
        eff_copies = calculate_effective_copy_number(expressed_values)

        # Dominance
        dominant_idx = np.argmax(expressed_values)
        dominant_transcript_int = expressed_transcripts[dominant_idx]

        # Decode the dominant transcript ID for output
        if int_to_string and 0 <= int(dominant_transcript_int) < len(int_to_string):
            dominant_transcript = int_to_string[int(dominant_transcript_int)]
        else:
            dominant_transcript = str(int(dominant_transcript_int))  # Fallback

        dominant_fraction = expressed_values[dominant_idx] / np.sum(expressed_values)

        # Junction validation - vectorized check
        has_junction = any(
            junction_data.get(t, {}).get("has_unique_junction_support", False)
            for t in expressed_transcripts
        )

        # Store results
        group_metrics[group_id] = {
            "aggregated_count": aggregated_count,
            "n_expressed_transcripts": len(expressed_values),
            "n_total_transcripts": len(transcripts),
            "weighted_unique_fraction": group_weighted_unique_fraction,
            "weighted_dominant_reads_fraction": group_weighted_dominant_reads_fraction,
            "weighted_shared_fraction": group_weighted_shared_fraction,
            "strong_evidence_fraction": group_weighted_unique_fraction
            + group_weighted_dominant_reads_fraction,
            "weighted_confidence": weighted_conf,
            "high_conf_fraction": high_conf_fraction,
            "ambiguous_fraction_group_distinguishability": group_total_distinguishability,
            "intra_group_competition": group_intra_competition,
            "inter_group_competition": group_inter_competition,
            "holistic_group_distinguishability": (1 - group_weighted_shared_fraction)
            + (group_weighted_shared_fraction * group_total_distinguishability),
            "holistic_group_external_distinguishability": (
                1 - group_weighted_shared_fraction
            )
            + (group_weighted_shared_fraction * group_total_abs_intergene_dist),
            "ambiguous_fraction_external_distinguishability": group_total_abs_intergene_dist,
            "main_external_competitor": main_external_competitor,
            "gini_coefficient": gini,
            "effective_copies": eff_copies,
            "dominant_transcript": dominant_transcript,
            "dominant_fraction": dominant_fraction,
            "is_dominated": dominant_fraction > params["dominance_threshold"],
            "has_junction_validation": has_junction,
            "group_type": "gene" if group_id in gene_groups else "te",
        }

    return sample, group_metrics


def process_group_chunk(args):
    """
    Process a chunk of groups instead of all groups for a sample.
    This enables parallelization when processing a single sample.
    """
    (
        chunk_id,
        group_chunk,
        sample,
        sample_data,
        aggregated_counts,
        gene_groups,
        te_groups,
        params,
    ) = args

    # Create a subset of group_to_transcripts for this chunk
    group_to_transcripts_chunk = dict(group_chunk)

    # Reuse the sample processing logic but with just this chunk
    _, group_metrics = process_sample_vectorized(
        (
            sample,
            sample_data,
            group_to_transcripts_chunk,
            aggregated_counts,
            gene_groups,
            te_groups,
            params,
        )
    )

    return chunk_id, group_metrics


def save_outputs_parallel_optimized(
    all_sample_metrics,
    aggregated_counts,
    samples,
    output_prefix,
    summary_stats,
    n_processes=4,
    compression_level=1,
):
    """
    Make output - just the comprehensive file.
    """
    logging.info("Creating output files with optimized DataFrame building...")
    total_start_time = time.time()

    # Flatten the nested structure into records
    records = []
    for sample, sample_data in all_sample_metrics.items():
        for group_id, metrics in sample_data.items():
            record = {"sample": sample, "group_id": group_id}
            record.update(metrics)
            records.append(record)

    # Create a single DataFrame with all data
    all_data = pd.DataFrame(records)

    # Prepare comprehensive report
    comp_start = time.time()
    logging.info("Preparing comprehensive report...")

    comprehensive_df = all_data.copy()

    # Reorder columns for better readability
    column_order = ["sample", "group_id"] + [
        col for col in comprehensive_df.columns if col not in ["sample", "group_id"]
    ]
    comprehensive_df = comprehensive_df[column_order]

    comprehensive_file = f"{output_prefix}_group_confidence_comprehensive.tsv.gz"
    comprehensive_df.to_csv(
        comprehensive_file,
        sep="\t",
        index=False,
        compression={"method": "gzip", "compresslevel": compression_level},
    )

    logging.info(f"Wrote comprehensive report")

    # Save summary stats
    summary_file = f"{output_prefix}_group_confidence_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary_stats, f, indent=2)

    total_elapsed = time.time() - total_start_time
    return total_elapsed


def _build_csr_from_group_dict(group_to_transcripts, gene_groups, te_groups):
    """Build CSR index from an existing group_to_transcripts dict."""
    group_ids = list(group_to_transcripts.keys())
    n_groups = len(group_ids)
    offsets = np.zeros(n_groups + 1, dtype=np.int64)
    flat_loci = []
    for idx, gid in enumerate(group_ids):
        txs = group_to_transcripts[gid]
        flat_loci.extend(txs)
        offsets[idx + 1] = len(flat_loci)
    gene_set = gene_groups or set()
    te_set = te_groups or set()
    group_types = ["gene" if gid in gene_set else "te" for gid in group_ids]
    return {
        "group_ids": group_ids,
        "group_loci": np.asarray(flat_loci, dtype=np.int64),
        "group_offsets": offsets,
        "n_total_per_group": np.diff(offsets),
        "group_types": group_types,
        "n_gene_groups": len(gene_set),
        "n_te_groups": len(te_set),
    }


def _extract_sample_counts_array(transcript_counts, sample_idx, sample_name):
    """Extract a dense 0..max_id counts array for one sample without dict conversion."""
    series_or_dict = None
    if isinstance(transcript_counts, pd.DataFrame):
        if sample_name in transcript_counts.columns:
            col = transcript_counts[sample_name]
            idx = col.index
            arr = col.to_numpy(dtype=np.float64, copy=False)
            n = len(arr)
            if (
                n > 0
                and idx.dtype in ["int64", "int32"]
                and idx[0] == 0
                and idx[-1] == n - 1
                and (
                    (
                        isinstance(idx, pd.RangeIndex)
                        and idx.start == 0
                        and idx.step == 1
                    )
                    or np.array_equal(idx.to_numpy(), np.arange(n))
                )
            ):
                return arr
            series_or_dict = col
    elif isinstance(transcript_counts, list) and sample_idx < len(transcript_counts):
        series_or_dict = transcript_counts[sample_idx]

    if isinstance(series_or_dict, pd.Series):
        idx = series_or_dict.index.to_numpy()
        vals = series_or_dict.to_numpy(dtype=np.float64, copy=False)
        if len(idx) == 0:
            return np.zeros(0, dtype=np.float64)
        max_id = int(np.max(idx))
        out = np.zeros(max_id + 1, dtype=np.float64)
        valid = idx >= 0
        out[idx[valid]] = vals[valid]
        return out
    elif isinstance(series_or_dict, dict) and series_or_dict:
        max_id = max(int(k) for k in series_or_dict.keys())
        out = np.zeros(max_id + 1, dtype=np.float64)
        for k, v in series_or_dict.items():
            if k >= 0:
                out[int(k)] = float(v)
        return out
    return np.zeros(0, dtype=np.float64)


def calculate_aggregated_confidence_metrics_parallel_optimized(
    aggregated_counts=None,
    transcript_counts=None,
    confidence_results=None,
    distinguishability_results=None,
    junction_confidence_results=None,
    group_to_transcripts=None,
    gene_groups=None,
    te_groups=None,
    output_prefix="group_confidence",
    log_weight=False,
    dominance_threshold=0.5,
    min_expression_threshold=1.0,
    n_processes=None,
    int_to_string=None,
    string_to_int=None,
    group_csr=None,
    return_dict=True,
    **kwargs,
):
    """
    Unified CSR-based group confidence calculation across 1 or many samples.
    """
    mode_str = "Full"
    logging.info(
        f"=== Calculating Group-Level Confidence Metrics (Parallel Optimized, {mode_str} Mode) ==="
    )

    if n_processes is None:
        n_processes = min(multiprocessing.cpu_count(), 8)

    if group_csr is None:
        group_csr = _build_csr_from_group_dict(
            group_to_transcripts or {}, gene_groups, te_groups
        )

    samples = aggregated_counts.columns.tolist()
    n_groups = len(group_csr["group_ids"])
    n_samples = len(samples)

    logging.info(
        f"Processing {n_samples} samples × {n_groups} groups = {n_samples * n_groups:,} combinations"
    )

    start_time = time.time()

    agg_index_set = set(aggregated_counts.index)
    valid_group_mask = np.array(
        [gid in agg_index_set for gid in group_csr["group_ids"]], dtype=bool
    )
    all_valid = bool(valid_group_mask.all())
    same_order = all_valid and list(aggregated_counts.index) == group_csr["group_ids"]

    sample_dfs = []
    for i, sample in enumerate(samples):
        counts_arr = _extract_sample_counts_array(transcript_counts, i, sample)

        if isinstance(confidence_results, list) and i < len(confidence_results):
            c_data = confidence_results[i]
        elif isinstance(confidence_results, dict):
            c_data = confidence_results.get(sample, {})
        else:
            c_data = {}

        if isinstance(distinguishability_results, list) and i < len(
            distinguishability_results
        ):
            d_data = distinguishability_results[i]
        elif isinstance(distinguishability_results, dict):
            d_data = distinguishability_results.get(sample, {})
        else:
            d_data = {}

        if isinstance(junction_confidence_results, list) and i < len(
            junction_confidence_results
        ):
            j_data = junction_confidence_results[i]
        elif isinstance(junction_confidence_results, dict):
            j_data = junction_confidence_results.get(sample, {})
        else:
            j_data = {}

        if same_order:
            agg_override = aggregated_counts[sample].to_numpy(
                dtype=np.float64, copy=False
            )
        else:
            agg_override = (
                aggregated_counts[sample]
                .reindex(group_csr["group_ids"], fill_value=0.0)
                .to_numpy(dtype=np.float64, copy=False)
            )

        df_s = compute_sample_group_confidence_df(
            sample=sample,
            counts_arr=counts_arr,
            confidence_data=c_data or {},
            distinguishability_data=d_data or {},
            junction_data=j_data or {},
            group_csr=group_csr,
            log_weight=log_weight,
            dominance_threshold=dominance_threshold,
            min_expression_threshold=min_expression_threshold,
            int_to_string=int_to_string,
            valid_group_mask=None if all_valid else valid_group_mask,
            agg_counts_override=agg_override,
        )
        sample_dfs.append(df_s)

    processing_time = time.time() - start_time
    items_per_sec = (n_samples * n_groups) / max(processing_time, 1e-6)
    logging.info(
        f"Processed {n_samples * n_groups:,} group-sample combinations in {processing_time:.1f}s "
        f"({items_per_sec:.0f} items/sec)"
    )

    n_gene = len(gene_groups) if gene_groups is not None else group_csr["n_gene_groups"]
    n_te = len(te_groups) if te_groups is not None else group_csr["n_te_groups"]
    strategy = "group-parallel" if n_samples == 1 else "sample-parallel"

    io_elapsed = write_group_confidence_outputs(
        sample_dfs=sample_dfs,
        total_groups=len(aggregated_counts),
        n_gene_groups=n_gene,
        n_te_groups=n_te,
        n_samples=n_samples,
        n_processes=n_processes,
        processing_time=processing_time,
        output_prefix=output_prefix,
        log_weight=log_weight,
        dominance_threshold=dominance_threshold,
        min_expression_threshold=min_expression_threshold,
        compression_level=1,
        strategy=strategy,
    )

    logging.info(
        f"Total time: {processing_time + io_elapsed:.1f}s "
        f"(processing: {processing_time:.1f}s, I/O: {io_elapsed:.1f}s)"
    )

    if not return_dict:
        return None

    metric_cols = [
        c for c in GROUP_CONFIDENCE_COLUMN_ORDER if c not in ("sample", "group_id")
    ]
    all_sample_metrics = {}
    for sample, df_s in zip(samples, sample_dfs):
        gids = df_s["group_id"].tolist()
        recs = df_s[metric_cols].to_dict(orient="records")
        all_sample_metrics[sample] = dict(zip(gids, recs))
    return all_sample_metrics


def run_group_confidence_from_pipeline_parallel_optimized(
    final_total_counts,
    final_aggregated_counts,
    confidence_results,
    distinguishability_results,
    junction_confidence_results,
    gene_map,
    te_map,
    args,
    int_to_string=None,
    string_to_int=None,
    group_csr=None,
):
    """
    Optimized pipeline integration function.
    """
    if group_csr is None:
        group_csr = build_group_csr_index(gene_map, te_map)
    if group_csr is None:
        return None

    n_processes = getattr(args, "threads", multiprocessing.cpu_count())

    return calculate_aggregated_confidence_metrics_parallel_optimized(
        aggregated_counts=final_aggregated_counts,
        transcript_counts=final_total_counts,
        confidence_results=confidence_results,
        distinguishability_results=distinguishability_results,
        junction_confidence_results=junction_confidence_results,
        output_prefix=args.prefix,
        log_weight=getattr(args, "group_confidence_log_weight", False),
        dominance_threshold=getattr(args, "group_confidence_dominance_threshold", 0.5),
        min_expression_threshold=getattr(args, "confidence_min_expression", 1.0),
        n_processes=n_processes,
        int_to_string=int_to_string,
        string_to_int=string_to_int,
        group_csr=group_csr,
        return_dict=False,
    )
