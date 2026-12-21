import math
import pandas as pd
from collections import defaultdict
import time
import numpy as np
import logging
import itertools
from collections import Counter


def decode_transcript_ids(data, int_to_string, copy=True):
    """
    Convert integer transcript IDs back to strings.

    Args:
        data: Can be DataFrame, Series, dict, or dict of dicts
        int_to_string: List mapping integer IDs to strings
        copy: Whether to copy the data structure

    Returns:
        Data structure with string IDs
    """
    if not int_to_string:
        if copy and isinstance(data, (pd.DataFrame, pd.Series)):
            return data.copy()
        return data

    n_map = len(int_to_string)

    if isinstance(data, pd.DataFrame):
        df = data.copy() if copy else data
        if df.index.dtype in ["int64", "int32"]:
            idx = df.index
            idx_name = idx.name
            if len(idx) == n_map and (
                (isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1)
                or (
                    n_map > 0
                    and idx[0] == 0
                    and idx[-1] == n_map - 1
                    and np.array_equal(idx.to_numpy(), np.arange(n_map))
                )
            ):
                df.index = pd.Index(int_to_string, name=idx_name)
            else:
                df.index = pd.Index(
                    [
                        int_to_string[x] if 0 <= x < n_map else "UNKNOWN"
                        for x in idx.tolist()
                    ],
                    name=idx_name,
                )
        return df

    elif isinstance(data, pd.Series):
        s = data.copy() if copy else data
        if s.index.dtype in ["int64", "int32"]:
            idx = s.index
            idx_name = idx.name
            if len(idx) == n_map and (
                (isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1)
                or (
                    n_map > 0
                    and idx[0] == 0
                    and idx[-1] == n_map - 1
                    and np.array_equal(idx.to_numpy(), np.arange(n_map))
                )
            ):
                s.index = pd.Index(int_to_string, name=idx_name)
            else:
                s.index = pd.Index(
                    [
                        int_to_string[x] if 0 <= x < n_map else "UNKNOWN"
                        for x in idx.tolist()
                    ],
                    name=idx_name,
                )
        s.name = data.name
        return s

    elif isinstance(data, dict):
        first_key = next(iter(data.keys())) if data else None

        if first_key and isinstance(first_key, tuple):
            decoded = {}
            for feature_tuple, value in data.items():
                decoded_tuple = tuple(
                    int_to_string[f] if 0 <= f < n_map else "UNKNOWN"
                    for f in feature_tuple
                )
                decoded[decoded_tuple] = value
            return decoded

        elif first_key and isinstance(first_key, frozenset):
            decoded = {}
            for feature_set, value in data.items():
                decoded_set = frozenset(
                    int_to_string[f] if 0 <= f < n_map else f"UNKNOWN_{f}"
                    for f in feature_set
                )
                decoded[decoded_set] = value
            return decoded

    return data


def decode_dataframe_columns(df, int_to_string_map, columns_to_decode):
    """
    Decodes integer IDs into strings for specified columns in a DataFrame.

    This is a general-purpose decoder that can handle:
    - single integers
    - lists, tuples, sets, or frozensets of integers
    - dictionaries where the keys are integers
    """
    if df.empty or not int_to_string_map:
        return df

    df_copy = df.copy()
    n_map = len(int_to_string_map)
    isnan = math.isnan

    def _decoder(item):
        """Helper function to decode various data structures."""
        if item is None:
            return item
        if isinstance(item, float):
            if isnan(item):
                return item
            if item.is_integer():
                item = int(item)
            else:
                return item

        if isinstance(item, (int, np.integer)):
            return (
                int_to_string_map[item] if 0 <= item < n_map else f"UNKNOWN_ID_{item}"
            )

        if isinstance(item, (list, tuple, set, frozenset)):
            return type(item)(
                (int_to_string_map[i] if 0 <= i < n_map else f"UNKNOWN_ID_{i}")
                for i in item
            )

        if isinstance(item, dict):
            return {
                (int_to_string_map[k] if 0 <= k < n_map else f"UNKNOWN_ID_{k}"): v
                for k, v in item.items()
            }

        return item

    for col in columns_to_decode:
        if col in df_copy.columns:
            df_copy[col] = [_decoder(x) for x in df_copy[col].tolist()]

    return df_copy


def generate_isoform_discrimination_report(
    junction_confidence_df,
    gene_to_transcripts_map,
    junction_metrics,
    prefix,
    sample_name,
    int_to_string=None,
    junction_int_to_string=None,
):
    """
    Generate reports showing which isoforms can be discriminated by junctions.

    Args:
        junction_confidence_df: Dict of junction confidence metrics per transcript
        gene_to_transcripts_map: Dict mapping gene_id -> list of transcript_ids
        junction_metrics: Dict of detailed junction metrics (includes observed_junctions)
        prefix: Output file prefix
        sample_name: Sample name for output files
    """
    discrimination_reports = []

    for gene_id, transcript_list in gene_to_transcripts_map.items():
        if len(transcript_list) < 2:
            continue  # Skip single-isoform genes

        # Only analyze transcripts that have junction data
        transcripts_with_junctions = [
            t
            for t in transcript_list
            if t in junction_confidence_df and t in junction_metrics
        ]

        if len(transcripts_with_junctions) < 2:
            continue

        report = analyze_gene_isoform_discrimination(
            gene_id, transcripts_with_junctions, junction_metrics
        )
        discrimination_reports.append(report)

    # Save detailed report if there's meaningful data
    if discrimination_reports:
        # Summary statistics
        summary_data = []
        for report in discrimination_reports:
            summary_data.append(
                {
                    "gene": report["gene"],
                    "n_isoforms": report["n_isoforms"],
                    "n_with_unique_junctions": report["n_with_unique_junctions"],
                    "n_discriminable_pairs": sum(
                        1 for p in report["isoform_pairs"] if p["can_discriminate"]
                    ),
                    "total_pairs": len(report["isoform_pairs"]),
                }
            )

        summary_df = decode_transcript_ids(pd.DataFrame(summary_data), int_to_string)
        summary_output = f"{prefix}_{sample_name}_isoform_discrimination_summary.tsv"
        decode_transcript_ids(summary_df, int_to_string).to_csv(
            summary_output, sep="\t", index=False
        )

        logging.info(
            f"[{sample_name}] Generated isoform discrimination report for {len(discrimination_reports)} genes"
        )

        # Optional: Save detailed pairwise comparisons for genes with many isoforms
        detailed_data = []
        for report in discrimination_reports:
            if len(report["isoform_pairs"]) > 1:  # Multi-isoform genes
                for pair in report["isoform_pairs"]:
                    pair_data = pair.copy()
                    pair_data["gene"] = report["gene"]
                    detailed_data.append(pair_data)

        if detailed_data:
            # 1. Decode the transcript columns (decode_transcript_ids converts only
            # the index, which here is just the row number)
            detailed_df = decode_dataframe_columns(
                pd.DataFrame(detailed_data),
                int_to_string,
                ["transcript1", "transcript2"],
            )

            # 2. Decode the junction sets using the newly passed map
            if junction_int_to_string:
                # First, ensure we are actually saving the sets and not just their lengths.
                # (We must have also modified analyze_gene_isoform_discrimination to save the integer sets)
                columns_to_decode = ["unique_to_t1", "unique_to_t2", "shared_junctions"]
                detailed_df = decode_dataframe_columns(
                    detailed_df, junction_int_to_string, columns_to_decode
                )

            # 3. Save the fully decoded DataFrame
            detailed_output = (
                f"{prefix}_{sample_name}_isoform_discrimination_detailed.tsv.gz"
            )
            detailed_df.to_csv(
                detailed_output,
                sep="\t",
                compression={"method": "gzip", "compresslevel": 1},
                index=False,
            )


def analyze_gene_isoform_discrimination(gene_id, transcript_list, junction_metrics):
    """
    Analyze junction-based discrimination for a single gene's isoforms.

    Args:
        gene_id: Gene identifier
        transcript_list: List of transcript IDs to compare
        junction_metrics: Dict with 'observed_junctions' sets per transcript
    """
    report = {
        "gene": gene_id,
        "n_isoforms": len(transcript_list),
        "n_with_unique_junctions": 0,
        "isoform_pairs": [],
    }

    # Count isoforms with unique junctions
    for transcript in transcript_list:
        if transcript in junction_metrics:
            n_unique = junction_metrics[transcript].get("n_unique_junctions", 0)
            if n_unique > 0:
                report["n_with_unique_junctions"] += 1

    # Pairwise comparison using pre-computed junction sets
    for t1, t2 in itertools.combinations(transcript_list, 2):
        # Get observed junctions for each transcript
        t1_junctions = junction_metrics.get(t1, {}).get("observed_junctions", {}).keys()
        t2_junctions = junction_metrics.get(t2, {}).get("observed_junctions", {}).keys()

        # Ensure they're sets
        if not isinstance(t1_junctions, set):
            t1_junctions = set(t1_junctions)
        if not isinstance(t2_junctions, set):
            t2_junctions = set(t2_junctions)

        # Calculate discrimination
        unique_to_t1 = t1_junctions - t2_junctions
        unique_to_t2 = t2_junctions - t1_junctions
        shared = t1_junctions & t2_junctions

        # Discrimination score
        discrimination_score = (len(unique_to_t1) + len(unique_to_t2)) / (
            len(shared) + 1
        )

        report["isoform_pairs"].append(
            {
                "transcript1": t1,
                "transcript2": t2,
                "unique_to_t1": len(unique_to_t1),
                "unique_to_t2": len(unique_to_t2),
                "shared_junctions": len(shared),
                "discrimination_score": discrimination_score,
                "can_discriminate": len(unique_to_t1) > 0 or len(unique_to_t2) > 0,
            }
        )

    return report


class _IdentityLookup:
    """feature -> position for a count vector indexed 0..n-1 (the identity),
    without building an n-entry dict (about 5M on a gene+TE annotation)."""

    def __init__(self, n):
        self.n = n

    def get(self, key, default=None):
        return key if 0 <= key < self.n else default

    def __getitem__(self, key):
        if 0 <= key < self.n:
            return key
        raise KeyError(key)


def _position_lookup(index_values):
    """Map index label -> position: the identity for MAJEC's 0..n-1 vectors,
    a dict for any other index."""
    n = len(index_values)
    if n and np.array_equal(index_values, np.arange(n)):
        return _IdentityLookup(n)
    return {idx: i for i, idx in enumerate(index_values)}


def track_assignment_entropy_vectorized(
    unique_groups, multi_groups, current_priors, min_expression=1.0, sample_name=None
):
    """
    Track assignment entropy using vectorized operations instead of parallel processing.
    More efficient for within-sample processing.
    """
    start_time = time.time()
    if sample_name is None:
        sample_name = (
            current_priors.name if hasattr(current_priors, "name") else "unknown"
        )

    # Pre-filter by expression level
    expressed_mask = current_priors >= min_expression
    expressed_transcripts = set(current_priors[expressed_mask].index)
    total_transcripts = len(current_priors)
    tracked_transcripts = len(expressed_transcripts)

    logging.info(
        f"[{sample_name}] Tracking entropy for {tracked_transcripts:,}/{total_transcripts:,} "
        f"transcripts with expression >= {min_expression} (vectorized)"
    )

    # Initialize assignment tracking
    transcript_assignments = defaultdict(lambda: defaultdict(float))

    # Convert priors to numpy array for faster access
    priors_array = current_priors.values
    priors_index = current_priors.index.values
    priors_lookup = _position_lookup(priors_index)

    # Process unique mapper groups
    for feature_tuple, read_count in unique_groups.items():
        if len(feature_tuple) == 1:
            transcript = feature_tuple[0]
            if transcript in expressed_transcripts:
                transcript_assignments[transcript]["unique_singleton"] += read_count
        else:
            # Vectorized weight calculation
            features = np.array(feature_tuple)
            feature_indices = np.array([priors_lookup.get(f, -1) for f in features])
            valid_mask = feature_indices >= 0

            if np.any(valid_mask):
                valid_indices = feature_indices[valid_mask]
                valid_features = features[valid_mask]

                # Check if any are expressed
                expressed_mask_local = np.array(
                    [f in expressed_transcripts for f in valid_features]
                )
                if np.any(expressed_mask_local):
                    weights = priors_array[valid_indices]
                    total_weight = np.sum(weights)

                    if total_weight > 0:
                        class_id = f"um_{hash(feature_tuple)}"
                        contributions = (weights / total_weight) * read_count

                        for feat, contrib, is_expr in zip(
                            valid_features, contributions, expressed_mask_local
                        ):
                            if is_expr:
                                transcript_assignments[feat][class_id] += contrib

    # Process multi-mapper groups
    for feature_set, read_count in multi_groups.items():
        if len(feature_set) == 1:
            transcript_id = next(iter(feature_set))
            transcript_assignments[transcript_id]["unique_multimapper"] += read_count
        else:
            # Similar vectorized processing
            features = np.array(list(feature_set))
            feature_indices = np.array([priors_lookup.get(f, -1) for f in features])
            valid_mask = feature_indices >= 0

            if np.any(valid_mask):
                valid_indices = feature_indices[valid_mask]
                valid_features = features[valid_mask]

                expressed_mask_local = np.array(
                    [f in expressed_transcripts for f in valid_features]
                )
                if np.any(expressed_mask_local):
                    weights = priors_array[valid_indices]
                    total_weight = np.sum(weights)

                    if total_weight > 0:
                        class_id = f"mm_{hash(frozenset(feature_set))}"
                        contributions = (weights / total_weight) * read_count

                        for feat, contrib, is_expr in zip(
                            valid_features, contributions, expressed_mask_local
                        ):
                            if is_expr:
                                transcript_assignments[feat][class_id] += contrib

    elapsed = time.time() - start_time
    logging.info(
        f"[{sample_name}] Entropy tracking completed in {elapsed:.1f} seconds (vectorized)"
    )

    return dict(transcript_assignments)


def calculate_confidence_metrics(
    transcript_assignments, total_counts, min_count_threshold=1.0  # shared_fractions,
):
    """
    Calculate entropy-based confidence metrics for each transcript.
    """
    confidence_metrics = {}

    for transcript, assignments in transcript_assignments.items():
        if (
            transcript not in total_counts
            or total_counts[transcript] < min_count_threshold
        ):
            continue

        # Calculate entropy across assignment sources
        total_assigned = sum(assignments.values())

        if total_assigned > 0:
            entropy = 0
            n_sources = len(assignments)

            # Calculate Shannon entropy
            for source, count in assignments.items():
                p = count / total_assigned
                if p > 0:
                    entropy -= p * np.log2(p)

            # Useful derived metrics
            unique_singleton_fraction = (
                assignments.get("unique_singleton", 0) / total_assigned
            )
            unique_multimapper_fraction = (
                assignments.get("unique_multimapper", 0) / total_assigned
            )
            # Derive the shared fraction. This is the only way to guarantee correctness.
            shared_frac = 1.0 - (
                unique_singleton_fraction + unique_multimapper_fraction
            )
            max_entropy = np.log2(n_sources) if n_sources > 1 else 0
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

            transcript_counts = float(total_counts[transcript])

            confidence_metrics[transcript] = {
                "entropy": entropy,
                "confidence_score": 1 / (1 + entropy),  # Simple transformation
                "n_sources": n_sources,
                "unique_fraction": unique_singleton_fraction,
                "normalized_entropy": normalized_entropy,
                "total_count": transcript_counts,
                "shared_read_fraction": shared_frac,
                "unique_multimapper_fraction": unique_multimapper_fraction,
            }

    return confidence_metrics


def calculate_entropy_confidence_streaming(
    unique_groups,
    multi_groups,
    current_priors,
    min_expression=1.0,
    min_count_threshold=1.0,
    sample_name=None,
):
    """
    Single-pass streaming entropy confidence calculator.

    Avoids materializing nested per-(transcript, EqC) assignment dicts by
    accumulating sum(c * log2(c)), total_assigned, n_sources, unique_singleton,
    and unique_multimapper directly onto compact expressed-slot arrays.
    """
    start_time = time.time()
    if sample_name is None:
        sample_name = (
            current_priors.name if hasattr(current_priors, "name") else "unknown"
        )

    priors_arr = current_priors.to_numpy(dtype=np.float64, copy=False)
    idx_arr = current_priors.index.to_numpy()
    total_transcripts = len(priors_arr)

    track_min = min(min_expression, min_count_threshold)
    cand_pos = np.flatnonzero(priors_arr >= track_min)
    cand_ids = idx_arr[cand_pos].tolist()
    cand_totals = priors_arr[cand_pos].tolist()
    n_slots = len(cand_ids)

    if min_expression <= min_count_threshold:
        expr_slot_map = {tid: s for s, tid in enumerate(cand_ids)}
        any_slot_map = expr_slot_map
    else:
        expr_slot_map = {
            tid: s
            for s, (tid, tot) in enumerate(zip(cand_ids, cand_totals))
            if tot >= min_expression
        }
        any_slot_map = {tid: s for s, tid in enumerate(cand_ids)}

    logging.info(
        f"[{sample_name}] Tracking entropy for {len(expr_slot_map):,}/{total_transcripts:,} "
        f"transcripts with expression >= {min_expression} (streaming)"
    )

    if n_slots == 0:
        return {}

    nz_pos = np.flatnonzero(priors_arr != 0.0)
    prior_nz = dict(zip(idx_arr[nz_pos].tolist(), priors_arr[nz_pos].tolist()))
    prior_get = prior_nz.get
    expr_get = expr_slot_map.get
    any_get = any_slot_map.get
    log2 = math.log2

    tot_shared = [0.0] * n_slots
    sum_clogc = [0.0] * n_slots
    n_shared = [0] * n_slots
    n_pos_shared = [0] * n_slots
    u_sing = [0.0] * n_slots
    has_u_sing = [False] * n_slots
    u_multi = [0.0] * n_slots
    has_u_multi = [False] * n_slots

    for feature_tuple, read_count in unique_groups.items():
        if len(feature_tuple) == 1:
            s = expr_get(feature_tuple[0])
            if s is not None:
                u_sing[s] += read_count
                has_u_sing[s] = True
        else:
            has_expr = False
            for f in feature_tuple:
                if f in expr_slot_map:
                    has_expr = True
                    break
            if not has_expr:
                continue

            total_weight = 0.0
            for f in feature_tuple:
                total_weight += prior_get(f, 0.0)
            if total_weight > 0.0:
                scale = read_count / total_weight
                for f in feature_tuple:
                    s = expr_get(f)
                    if s is not None:
                        c = prior_get(f, 0.0) * scale
                        n_shared[s] += 1
                        if c > 0.0:
                            n_pos_shared[s] += 1
                            tot_shared[s] += c
                            sum_clogc[s] += c * log2(c)

    for feature_set, read_count in multi_groups.items():
        if len(feature_set) == 1:
            s = any_get(next(iter(feature_set)))
            if s is not None:
                u_multi[s] += read_count
                has_u_multi[s] = True
        else:
            has_expr = False
            for f in feature_set:
                if f in expr_slot_map:
                    has_expr = True
                    break
            if not has_expr:
                continue

            total_weight = 0.0
            for f in feature_set:
                total_weight += prior_get(f, 0.0)
            if total_weight > 0.0:
                scale = read_count / total_weight
                for f in feature_set:
                    s = expr_get(f)
                    if s is not None:
                        c = prior_get(f, 0.0) * scale
                        n_shared[s] += 1
                        if c > 0.0:
                            n_pos_shared[s] += 1
                            tot_shared[s] += c
                            sum_clogc[s] += c * log2(c)

    confidence_metrics = {}
    for s, tid in enumerate(cand_ids):
        t_count = cand_totals[s]
        if t_count < min_count_threshold:
            continue

        us = u_sing[s]
        um = u_multi[s]
        total_assigned = tot_shared[s] + us + um
        if total_assigned <= 0.0:
            continue

        n_src = n_shared[s] + (1 if has_u_sing[s] else 0) + (1 if has_u_multi[s] else 0)
        n_pos = n_pos_shared[s] + (1 if us > 0.0 else 0) + (1 if um > 0.0 else 0)

        if n_src <= 1 or n_pos <= 1:
            entropy = 0.0
        else:
            clogc = sum_clogc[s]
            if us > 0.0:
                clogc += us * log2(us)
            if um > 0.0:
                clogc += um * log2(um)
            entropy = max(0.0, log2(total_assigned) - clogc / total_assigned)

        u_sing_frac = us / total_assigned
        u_multi_frac = um / total_assigned
        shared_frac = 1.0 - (u_sing_frac + u_multi_frac)
        max_entropy = log2(n_src) if n_src > 1 else 0
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0

        confidence_metrics[tid] = {
            "entropy": entropy,
            "confidence_score": 1.0 / (1.0 + entropy),
            "n_sources": n_src,
            "unique_fraction": u_sing_frac,
            "normalized_entropy": norm_entropy,
            "total_count": float(t_count),
            "shared_read_fraction": shared_frac,
            "unique_multimapper_fraction": u_multi_frac,
        }

    elapsed = time.time() - start_time
    logging.info(
        f"[{sample_name}] Entropy tracking completed in {elapsed:.1f} seconds (streaming)"
    )
    return confidence_metrics


_LOCUS_TYPE_NAMES = ("unknown", "gene", "TE")


def build_locus_group_arrays(gene_map, te_map, n_total, pos_map=None):
    """
    Build compact static arrays mapping feature position -> (group_id_int, type_code)
    and group_names list (0 -> 'UNKNOWN'). Shared across forked workers via CoW.
    """
    locus_group_id = np.zeros(n_total, dtype=np.int32)
    locus_type_code = np.zeros(n_total, dtype=np.uint8)

    has_gene = gene_map is not None and not gene_map.empty
    has_te = te_map is not None and not te_map.empty
    if not has_gene and not has_te:
        return locus_group_id, locus_type_code, ["UNKNOWN"]

    parts_agg = []
    if has_gene:
        g_agg = gene_map["AggregateID"].to_numpy()
        parts_agg.append(g_agg)
    if has_te:
        t_agg = te_map["AggregateID"].to_numpy()
        parts_agg.append(t_agg)

    combined_agg = np.concatenate(parts_agg) if len(parts_agg) > 1 else parts_agg[0]
    codes, uniques = pd.factorize(combined_agg, sort=False)
    group_names = ["UNKNOWN"] + uniques.tolist()

    offset = 0
    if has_gene:
        n_g = len(gene_map)
        g_codes = codes[offset : offset + n_g].astype(np.int32) + 1
        offset += n_g
        g_loci = gene_map["LocusID"].to_numpy()
        if pos_map is None:
            g_loci_i = g_loci.astype(np.int64, copy=False)
            valid = (g_loci_i >= 0) & (g_loci_i < n_total)
            vp = g_loci_i[valid]
            locus_group_id[vp] = g_codes[valid]
            locus_type_code[vp] = 1
        else:
            for lid, gc in zip(g_loci.tolist(), g_codes.tolist()):
                p = pos_map.get(lid, -1)
                if p >= 0:
                    locus_group_id[p] = gc
                    locus_type_code[p] = 1

    if has_te:
        n_t = len(te_map)
        t_codes = codes[offset : offset + n_t].astype(np.int32) + 1
        t_loci = te_map["LocusID"].to_numpy()
        if pos_map is None:
            t_loci_i = t_loci.astype(np.int64, copy=False)
            valid = (t_loci_i >= 0) & (t_loci_i < n_total)
            vp = t_loci_i[valid]
            locus_group_id[vp] = t_codes[valid]
            locus_type_code[vp] = 2
        else:
            for lid, tc in zip(t_loci.tolist(), t_codes.tolist()):
                p = pos_map.get(lid, -1)
                if p >= 0:
                    locus_group_id[p] = tc
                    locus_type_code[p] = 2

    return locus_group_id, locus_type_code, group_names


def calculate_differential_confidence_vectorized(
    unique_mapper_groups,
    multimapper_classes,
    current_priors,
    expressed_transcripts,
    gene_map=None,
    te_map=None,
    sample_name=None,
    dominance_threshold=0.5,
    precomputed_group_arrays=None,
):
    """
    Fast distinguishability calculation using zero-copy CoW group arrays,
    bytearray expression flags, scalar K==2 / K<=16 fast paths, and O(K log K)
    sorted prefix sums for large EqCs (K > 16).
    """
    start_time = time.time()
    if sample_name is None:
        sample_name = (
            current_priors.name if hasattr(current_priors, "name") else "unknown"
        )

    logging.info(
        f"[{sample_name}] Calculating distinguishability for {len(expressed_transcripts):,} "
        f"transcripts (vectorized)"
    )

    priors_arr = np.ascontiguousarray(
        current_priors.to_numpy(dtype=np.float64, copy=False)
    )
    idx_arr = current_priors.index.to_numpy()
    n_priors = len(priors_arr)
    is_identity = (
        n_priors > 0
        and idx_arr[0] == 0
        and idx_arr[-1] == n_priors - 1
        and np.array_equal(idx_arr, np.arange(n_priors))
    )

    pos_map = (
        None if is_identity else {idx: i for i, idx in enumerate(idx_arr.tolist())}
    )

    if (
        precomputed_group_arrays is not None
        and is_identity
        and len(precomputed_group_arrays[0]) == n_priors
    ):
        locus_group_id, locus_type_code, group_names = precomputed_group_arrays
    else:
        locus_group_id, locus_type_code, group_names = build_locus_group_arrays(
            gene_map, te_map, n_priors, pos_map=pos_map
        )

    # Extra fallback map only if a non-identity test passes expressed IDs absent from current_priors
    extra_gene = None
    extra_type = None
    if not is_identity:
        extra_gene = {}
        extra_type = {}
        if gene_map is not None and not gene_map.empty:
            gd = gene_map.set_index("LocusID")["AggregateID"].to_dict()
            extra_gene.update(gd)
            for t in gd:
                extra_type[t] = "gene"
        if te_map is not None and not te_map.empty:
            td = te_map.set_index("LocusID")["AggregateID"].to_dict()
            extra_gene.update(td)
            for t in td:
                extra_type[t] = "TE"

    priors_mv = memoryview(priors_arr)
    gid_mv = memoryview(locus_group_id)
    type_mv = memoryview(locus_type_code)

    expr_flags = bytearray(n_priors)
    if is_identity:
        for t in expressed_transcripts:
            ti = int(t)
            if 0 <= ti < n_priors:
                expr_flags[ti] = 1
    else:
        for t in expressed_transcripts:
            p = pos_map.get(t, -1)
            if p >= 0:
                expr_flags[p] = 1

    # [0]=total_class_weight, [1]=weighted_avg_dist_sum, [2]=weighted_min_dist_sum,
    # [3]=weighted_abs_inter_dist_sum, [4]=total_dom_reads, [5]=n_competitive_classes
    transcript_accum = {}
    all_transcript_competitors = defaultdict(dict)
    transcript_ext_gene_weights = defaultdict(dict)
    inv_one_minus_dom = 1.0 / (1.0 - dominance_threshold)

    def _process_one_group_type(groups_dict):
        for feature_set, read_count in groups_dict.items():
            if len(feature_set) < 2:
                continue

            if is_identity:
                has_expr = False
                for f in feature_set:
                    if 0 <= f < n_priors and expr_flags[f]:
                        has_expr = True
                        break
                if not has_expr:
                    continue

                valid_features = [f for f in feature_set if 0 <= f < n_priors]
                valid_positions = valid_features
            else:
                valid_features = []
                valid_positions = []
                has_expr = False
                for f in feature_set:
                    p = pos_map.get(f, -1)
                    if p >= 0:
                        valid_features.append(f)
                        valid_positions.append(p)
                        if expr_flags[p]:
                            has_expr = True
                if not has_expr:
                    continue

            K = len(valid_positions)
            if K < 2:
                continue

            weights = [priors_mv[p] for p in valid_positions]
            total_weight = sum(weights)
            if total_weight < 1e-9:
                continue

            inv_tw = 1.0 / total_weight
            allocs = [w * inv_tw for w in weights]
            rc = float(read_count)

            first_gid = 0
            is_inter_genic_class = False
            for p in valid_positions:
                g = gid_mv[p]
                if g > 0:
                    if first_gid == 0:
                        first_gid = g
                    elif g != first_gid:
                        is_inter_genic_class = True
                        break

            gene_allocations = None
            if is_inter_genic_class:
                gene_allocations = {}
                for p, a in zip(valid_positions, allocs):
                    gname = group_names[gid_mv[p]]
                    gene_allocations[gname] = gene_allocations.get(gname, 0.0) + a

            if K == 2:
                diff01 = abs(allocs[0] - allocs[1])
                for i in (0, 1):
                    p_i = valid_positions[i]
                    if not expr_flags[p_i]:
                        continue
                    t_i = valid_features[i]
                    my_alloc = allocs[i]
                    w_i = weights[i]
                    cw = (
                        (rc / w_i)
                        if w_i > 0.0
                        else (math.inf if rc > 0.0 else math.nan)
                    )
                    dom_r = (
                        ((my_alloc - dominance_threshold) * inv_one_minus_dom)
                        * my_alloc
                        * rc
                        if my_alloc > dominance_threshold
                        else 0.0
                    )

                    acc = transcript_accum.get(t_i)
                    if acc is None:
                        acc = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
                        transcript_accum[t_i] = acc
                    acc[0] += cw
                    dcw = diff01 * cw
                    acc[1] += dcw
                    acc[2] += dcw
                    acc[4] += dom_r
                    acc[5] += 1

                    if is_inter_genic_class:
                        target_gene = group_names[gid_mv[p_i]]
                        my_gene_tot = gene_allocations[target_gene]
                        acc[3] += abs(2.0 * my_gene_tot - 1.0) * cw
                        ext_d = transcript_ext_gene_weights[t_i]
                        for gname, ga in gene_allocations.items():
                            if gname != target_gene:
                                ext_d[gname] = ext_d.get(gname, 0.0) + cw * ga
                    else:
                        acc[3] += cw

                    other_f = valid_features[1 - i]
                    comp_d = all_transcript_competitors[t_i]
                    comp_d[other_f] = comp_d.get(other_f, 0.0) + cw

            elif K <= 16:
                inv_km1 = 1.0 / (K - 1)
                for i in range(K):
                    p_i = valid_positions[i]
                    if not expr_flags[p_i]:
                        continue
                    t_i = valid_features[i]
                    my_alloc = allocs[i]
                    w_i = weights[i]
                    cw = (
                        (rc / w_i)
                        if w_i > 0.0
                        else (math.inf if rc > 0.0 else math.nan)
                    )
                    dom_r = (
                        ((my_alloc - dominance_threshold) * inv_one_minus_dom)
                        * my_alloc
                        * rc
                        if my_alloc > dominance_threshold
                        else 0.0
                    )

                    s_diff = 0.0
                    m_diff = 2.0
                    comp_d = all_transcript_competitors[t_i]
                    for j in range(K):
                        if j != i:
                            dj = abs(my_alloc - allocs[j])
                            s_diff += dj
                            if dj < m_diff:
                                m_diff = dj
                            cf = valid_features[j]
                            comp_d[cf] = comp_d.get(cf, 0.0) + cw

                    acc = transcript_accum.get(t_i)
                    if acc is None:
                        acc = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
                        transcript_accum[t_i] = acc
                    acc[0] += cw
                    acc[1] += (s_diff * inv_km1) * cw
                    acc[2] += m_diff * cw
                    acc[4] += dom_r
                    acc[5] += 1

                    if is_inter_genic_class:
                        target_gene = group_names[gid_mv[p_i]]
                        my_gene_tot = gene_allocations[target_gene]
                        acc[3] += abs(2.0 * my_gene_tot - 1.0) * cw
                        ext_d = transcript_ext_gene_weights[t_i]
                        for gname, ga in gene_allocations.items():
                            if gname != target_gene:
                                ext_d[gname] = ext_d.get(gname, 0.0) + cw * ga
                    else:
                        acc[3] += cw

            else:
                # O(K log K) sorted prefix sums for avg_diff & min_diff while
                # iterating i in 0..K-1 to preserve competitor insertion order.
                inv_km1 = 1.0 / (K - 1)
                order = sorted(range(K), key=allocs.__getitem__)
                s_alloc = [allocs[idx] for idx in order]
                pref = [0.0] * (K + 1)
                running = 0.0
                rank_of = [0] * K
                for r, idx in enumerate(order):
                    rank_of[idx] = r
                    running += s_alloc[r]
                    pref[r + 1] = running
                total_a = running

                for i in range(K):
                    p_i = valid_positions[i]
                    if not expr_flags[p_i]:
                        continue
                    t_i = valid_features[i]
                    my_alloc = allocs[i]
                    w_i = weights[i]
                    cw = (
                        (rc / w_i)
                        if w_i > 0.0
                        else (math.inf if rc > 0.0 else math.nan)
                    )
                    dom_r = (
                        ((my_alloc - dominance_threshold) * inv_one_minus_dom)
                        * my_alloc
                        * rc
                        if my_alloc > dominance_threshold
                        else 0.0
                    )

                    r = rank_of[i]
                    s_diff = (r * my_alloc - pref[r]) + (
                        (total_a - pref[r + 1]) - (K - 1 - r) * my_alloc
                    )
                    if r == 0:
                        m_diff = s_alloc[1] - my_alloc
                    elif r == K - 1:
                        m_diff = my_alloc - s_alloc[K - 2]
                    else:
                        d_left = my_alloc - s_alloc[r - 1]
                        d_right = s_alloc[r + 1] - my_alloc
                        m_diff = d_left if d_left < d_right else d_right

                    acc = transcript_accum.get(t_i)
                    if acc is None:
                        acc = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
                        transcript_accum[t_i] = acc
                    acc[0] += cw
                    acc[1] += (s_diff * inv_km1) * cw
                    acc[2] += m_diff * cw
                    acc[4] += dom_r
                    acc[5] += 1

                    if is_inter_genic_class:
                        target_gene = group_names[gid_mv[p_i]]
                        my_gene_tot = gene_allocations[target_gene]
                        acc[3] += abs(2.0 * my_gene_tot - 1.0) * cw
                        ext_d = transcript_ext_gene_weights[t_i]
                        for gname, ga in gene_allocations.items():
                            if gname != target_gene:
                                ext_d[gname] = ext_d.get(gname, 0.0) + cw * ga
                    else:
                        acc[3] += cw

                    comp_d = all_transcript_competitors[t_i]
                    for j in range(K):
                        if j != i:
                            cf = valid_features[j]
                            comp_d[cf] = comp_d.get(cf, 0.0) + cw

    logging.info(
        f"[{sample_name}] Processing {len(unique_mapper_groups)} unique mapper groups for distinguishability..."
    )
    _process_one_group_type(unique_mapper_groups)

    logging.info(
        f"[{sample_name}] Processing {len(multimapper_classes)} multi-mapper groups for distinguishability..."
    )
    _process_one_group_type(multimapper_classes)

    final_scores = {}

    for transcript in expressed_transcripts:
        if is_identity:
            t_pos = int(transcript)
            in_b = 0 <= t_pos < n_priors
        else:
            t_pos = pos_map.get(transcript, -1)
            in_b = t_pos >= 0

        if in_b:
            my_gid = gid_mv[t_pos]
            my_gene = group_names[my_gid]
            my_type = _LOCUS_TYPE_NAMES[type_mv[t_pos]]
        elif extra_gene is not None:
            my_gid = 0
            my_gene = extra_gene.get(transcript, "UNKNOWN")
            my_type = extra_type.get(transcript, "unknown")
        else:
            my_gid = 0
            my_gene = "UNKNOWN"
            my_type = "unknown"

        acc = transcript_accum.get(transcript)

        if not acc:
            final_scores[transcript] = {
                "distinguishability_score": 1.0,
                "min_distinguishability": np.nan,
                "ambiguous_fraction_abs_inter_dist": np.nan,
                "n_competitive_classes": 0,
                "n_unique_competitors": 0,
                "hardest_competitor": None,
                "hardest_competitor_gene": None,
                "strongest_external_competitor_gene": None,
                "hardest_competitor_weight_frac": np.nan,
                "intra_gene_competition_frac": np.nan,
                "inter_gene_competition_frac": np.nan,
                "competition_type": "unique",
                "my_gene": my_gene,
                "transcript_type": my_type,
                "dominant_reads": 0.0,
            }
            continue

        total_class_weight = acc[0]
        weighted_avg = acc[1] / total_class_weight if total_class_weight > 0 else 1.0
        weighted_min = acc[2] / total_class_weight if total_class_weight > 0 else 1.0
        final_abs_inter_dist = (
            acc[3] / total_class_weight if total_class_weight > 0 else 1.0
        )

        competitor_weights = all_transcript_competitors.get(transcript, {})
        hardest_competitor_id, strongest_weight = (
            max(competitor_weights.items(), key=lambda item: item[1])
            if competitor_weights
            else (None, 0.0)
        )
        total_comp_weight = sum(competitor_weights.values())
        if my_gid > 0:
            if is_identity:
                intra_weight = sum(
                    w for c, w in competitor_weights.items() if gid_mv[c] == my_gid
                )
            else:
                intra_weight = sum(
                    w
                    for c, w in competitor_weights.items()
                    if gid_mv[pos_map[c]] == my_gid
                )
        else:
            intra_weight = 0.0

        frac_intra = intra_weight / total_comp_weight if total_comp_weight > 0 else 0.0
        frac_inter = 1.0 - frac_intra

        ext_genes = transcript_ext_gene_weights.get(transcript)
        strongest_external_gene = (
            max(ext_genes.items(), key=lambda item: item[1])[0] if ext_genes else None
        )

        if hardest_competitor_id is not None:
            c_pos = (
                hardest_competitor_id if is_identity else pos_map[hardest_competitor_id]
            )
            competitor_gene = group_names[gid_mv[c_pos]]
            competitor_type = _LOCUS_TYPE_NAMES[type_mv[c_pos]]
        else:
            competitor_gene = "UNKNOWN"
            competitor_type = "unknown"

        if my_gene == competitor_gene and my_gene != "UNKNOWN":
            competition_type = "intra-genic"
        elif my_type == "TE" and competitor_type == "gene":
            competition_type = "TE-to-gene"
        elif my_type == "gene" and competitor_type == "TE":
            competition_type = "gene-to-TE"
        elif my_type == "TE" and competitor_type == "TE":
            if my_gene != competitor_gene:
                competition_type = "inter-TE"
            else:
                competition_type = "intra-TE"
        elif my_type == "gene" and competitor_type == "gene":
            competition_type = "inter-genic"
        else:
            competition_type = "unknown"

        final_scores[transcript] = {
            "distinguishability_score": weighted_avg,
            "min_distinguishability": weighted_min,
            "ambiguous_fraction_abs_inter_dist": final_abs_inter_dist,
            "n_competitive_classes": acc[5],
            "n_unique_competitors": len(competitor_weights),
            "hardest_competitor": hardest_competitor_id,
            "hardest_competitor_gene": competitor_gene,
            "strongest_external_competitor_gene": strongest_external_gene,
            "hardest_competitor_weight_frac": (
                strongest_weight / total_comp_weight if total_comp_weight > 0 else 0.0
            ),
            "intra_gene_competition_frac": frac_intra,
            "inter_gene_competition_frac": frac_inter,
            "competition_type": competition_type,
            "my_gene": my_gene,
            "transcript_type": my_type,
            "dominant_reads": acc[4],
        }

    if final_scores:
        comp_types = Counter(
            score["competition_type"] for score in final_scores.values()
        )
        logging.info(f"[{sample_name}] Competition type breakdown:")
        for comp_type, count in sorted(comp_types.items()):
            logging.info(
                f"  - {comp_type}: {count} transcripts ({count/len(final_scores)*100:.1f}%)"
            )

    elapsed = time.time() - start_time
    logging.info(
        f"[{sample_name}] Distinguishability calculation completed in {elapsed:.1f} seconds (vectorized)"
    )

    return final_scores


def save_results_with_confidence(
    current_total_counts,
    confidence_metrics,
    distinguishability_metrics,
    junction_confidence_metrics,
    prefix,
    sample_name,
    sample_pre_em_total_counts,
    verbose_output=False,
    full_feature_set=None,
    int_to_string=None,
):
    """
    Optimized version that works with sparse data (only non-zero features).
    Expands some outputs to full set if provided.

    Args:
        current_total_counts: Series with counts (can be sparse - only non-zero)
        confidence_metrics: Dict of confidence metrics
        distinguishability_metrics: Dict of distinguishability metrics
        junction_confidence_metrics: Dict of junction metrics
        prefix: Output file prefix
        sample_name: Sample name
        verbose_output: Whether to save detailed outputs
        full_feature_set: Complete list of all features (for consistent output)
    """
    import time

    start_time = time.time()

    # Work only with expressed features
    expressed_mask = current_total_counts > 0
    expressed_counts = current_total_counts[expressed_mask]
    n_expressed = len(expressed_counts)
    n_total = (
        len(current_total_counts) if full_feature_set is None else len(full_feature_set)
    )

    logging.info(
        f"[{sample_name}] Processing confidence for {n_expressed:,} expressed features "
        f"(out of {n_total:,} total)"
    )

    # Create sparse output dataframe with only expressed features
    output_df_sparse = expressed_counts.to_frame("count")

    # Add confidence metrics (already sparse - only for expressed features)
    if confidence_metrics:
        conf_df = pd.DataFrame.from_dict(confidence_metrics, orient="index")
        # Only join on the features that exist in both
        output_df_sparse = output_df_sparse.join(conf_df, how="left")

        # Fill NaN only for expressed features
        for col, fill_value in [
            ("confidence_score", 0),
            ("entropy", np.inf),
            ("n_sources", 0),
            ("unique_fraction", 0),
        ]:
            if col in output_df_sparse.columns:
                output_df_sparse[col] = output_df_sparse[col].fillna(fill_value)

        if "n_sources" in output_df_sparse.columns:
            output_df_sparse["n_sources"] = output_df_sparse["n_sources"].astype(int)

    # Add distinguishability metrics
    if distinguishability_metrics:
        dist_df = pd.DataFrame.from_dict(distinguishability_metrics, orient="index")

        # Add key columns
        key_dist_cols = [
            "distinguishability_score",
            "n_unique_competitors",
            "min_distinguishability",
            "n_competitive_classes",
            "hardest_competitor",
            "competition_type",
            "hardest_competitor_gene",
            "dominant_reads",
            "hardest_competitor_weight_frac",
            "ambiguous_fraction_abs_inter_dist",
            "intra_gene_competition_frac",
            "inter_gene_competition_frac",
        ]

        for col in key_dist_cols:
            if col in dist_df.columns:
                output_df_sparse[col] = dist_df[col]

        # Handle unique mappers
        if (
            "confidence_score" in output_df_sparse.columns
            and "distinguishability_score" in output_df_sparse.columns
        ):
            unique_mappers = output_df_sparse["confidence_score"] == 1.0
            output_df_sparse.loc[unique_mappers, "distinguishability_score"] = (
                output_df_sparse.loc[unique_mappers, "distinguishability_score"].fillna(
                    2.0
                )
            )
            output_df_sparse["distinguishability_score"] = output_df_sparse[
                "distinguishability_score"
            ].fillna(-1)

        # Save detailed distinguishability (already sparse)
        if verbose_output and not dist_df.empty:
            # Only work with features that have distinguishability data
            dist_expressed = dist_df.index.intersection(expressed_counts.index)
            if len(dist_expressed) > 0:
                dist_output_df = dist_df.loc[dist_expressed].copy()
                dist_output_df["count"] = expressed_counts[dist_expressed]
                dist_output_df = dist_output_df.sort_values("count", ascending=False)
                dist_output_df = decode_transcript_ids(dist_output_df, int_to_string)
                if "hardest_competitor" in dist_output_df.columns:
                    dist_output_df = decode_dataframe_columns(
                        dist_output_df, int_to_string, ["hardest_competitor"]
                    )

                # Save sparse version
                output_file = (
                    f"{prefix}_{sample_name}_distinguishability_detailed.tsv.gz"
                )
                dist_output_df.to_csv(
                    output_file,
                    sep="\t",
                    compression={"method": "gzip", "compresslevel": 1},
                )
                logging.info(
                    f"[{sample_name}] Saved detailed distinguishability for "
                    f"{len(dist_output_df):,} features to {output_file}"
                )

    # Add junction confidence metrics
    if junction_confidence_metrics:
        junc_df = pd.DataFrame.from_dict(junction_confidence_metrics, orient="index")

        key_junction_cols = [
            "junction_evidence_fraction",
            "has_unique_junction_support",
            "junction_confidence_category",
        ]
        for col in key_junction_cols:
            if col in junc_df.columns:
                output_df_sparse[col] = junc_df[col]

        # Fill defaults
        if "junction_evidence_fraction" in output_df_sparse.columns:
            output_df_sparse["junction_evidence_fraction"] = output_df_sparse[
                "junction_evidence_fraction"
            ].fillna(0)
        if "has_unique_junction_support" in output_df_sparse.columns:
            output_df_sparse["has_unique_junction_support"] = junc_df[
                "has_unique_junction_support"
            ].astype("boolean")
            output_df_sparse["has_unique_junction_support"] = output_df_sparse[
                "has_unique_junction_support"
            ].fillna(False)
        if "junction_confidence_category" in output_df_sparse.columns:
            output_df_sparse["junction_confidence_category"] = output_df_sparse[
                "junction_confidence_category"
            ].fillna("no_junctions")

    # Add shared read fraction
    # output_df_sparse['share_read_fraction'] = add_shared_read_metrics(output_df_sparse, unique_groups=, multi_groups)

    # Add discord scores
    output_df_sparse["discord_score"] = calculate_junction_read_discord(
        sample_pre_em_total_counts,
        current_total_counts,
        transcripts=output_df_sparse.index,
    )

    # Add overall confidence category
    output_df_sparse["overall_confidence"] = categorize_overall_confidence(
        output_df_sparse
    )

    # Summary statistics on sparse data (MUCH faster)
    logging.info(f"[{sample_name}] Confidence summary:")
    logging.info(f"  - Total transcripts: {n_total:,}")
    logging.info(f"  - Expressed transcripts: {n_expressed:,}")

    if "confidence_score" in output_df_sparse.columns:
        high_conf_count = (output_df_sparse["confidence_score"] > 0.8).sum()
        logging.info(f"  - High entropy confidence (>0.8): {high_conf_count}")

    if "distinguishability_score" in output_df_sparse.columns:
        high_dist_count = (output_df_sparse["distinguishability_score"] > 0.8).sum()
        unique_count = (output_df_sparse["distinguishability_score"] == 2.0).sum()
        output_df_sparse["dominant_fraction"] = (
            output_df_sparse["dominant_reads"] / output_df_sparse["count"]
        )
        if "confidence_score" in output_df_sparse.columns:
            output_df_sparse["strong_evidence_fraction"] = (
                output_df_sparse["dominant_fraction"].fillna(0.0)
                + output_df_sparse["unique_fraction"].fillna(0.0)
                + output_df_sparse["unique_multimapper_fraction"].fillna(0.0)
            )
            output_df_sparse["strong_evidence_fraction"] = output_df_sparse[
                "strong_evidence_fraction"
            ].clip(0, 1)
        logging.info(f"  - High distinguishability (>0.8): {high_dist_count}")
        logging.info(f"  - Unique mappers (dist=2.0): {unique_count}")

    if "has_unique_junction_support" in output_df_sparse.columns:
        junction_count = output_df_sparse["has_unique_junction_support"].sum()
        logging.info(f"  - Junction validated: {junction_count}")

    if "entropy" in output_df_sparse.columns:
        finite_entropy = output_df_sparse["entropy"][
            output_df_sparse["entropy"] != np.inf
        ]
        if len(finite_entropy) > 0:
            logging.info(f"  - Mean entropy: {finite_entropy.mean():.3f}")

    # NOW expand to full feature set only for final outputs
    if full_feature_set is not None:
        logging.info(f"[{sample_name}] Expanding to full feature set for output...")

        # Create full output with zeros
        output_df_full = pd.DataFrame(index=full_feature_set)

        # Copy all columns from sparse to full, filling missing with defaults
        for col in output_df_sparse.columns:
            if col == "count":
                output_df_full[col] = 0.0
            elif col == "confidence_score":
                output_df_full[col] = 0.0
            elif col == "entropy":
                output_df_full[col] = np.inf
            elif col == "n_sources":
                output_df_full[col] = 0
            elif col == "unique_fraction":
                output_df_full[col] = 0.0
            elif col == "distinguishability_score":
                output_df_full[col] = -1.0
            elif col == "n_unique_competitors":
                output_df_full[col] = -1
            elif col == "competition_type":
                output_df_full[col] = "not_expressed"
            elif col == "has_unique_junction_support":
                output_df_full[col] = False
            elif col == "junction_confidence_category":
                output_df_full[col] = "no_junctions"
            elif col == "overall_confidence":
                output_df_full[col] = "not_expressed"
            elif col == "dominant_fraction":
                output_df_full[col] = 0.0
            elif col == "unique_multimapper_fraction":
                output_df_full[col] = 0.0
            elif col == "dominant_reads":
                output_df_full[col] = 0.0
            else:
                # Generic default
                output_df_full[col] = None

    # Create holistic distinguishability
    if "distinguishability_score" in output_df_sparse.columns:
        # Reassign rather than rename(inplace=True), which pandas 3 deprecates.
        output_df_sparse = output_df_sparse.rename(
            columns={
                "distinguishability_score": "ambiguous_fraction_distinguishability"
            }
        )
        if "shared_read_fraction" in output_df_sparse.columns:
            is_unique_only = output_df_sparse["shared_read_fraction"] == 0
            output_df_sparse.loc[
                is_unique_only, "ambiguous_fraction_distinguishability"
            ] = 1.0
            output_df_sparse["distinguishability_score"] = (
                1 - output_df_sparse["shared_read_fraction"]
            ) * 1.0 + (
                output_df_sparse["shared_read_fraction"]
                * output_df_sparse["ambiguous_fraction_distinguishability"]
            )
            if "ambiguous_fraction_abs_inter_dist" in output_df_sparse.columns:
                output_df_sparse["abs_inter_dist"] = (
                    1 - output_df_sparse["shared_read_fraction"]
                ) * 1.0 + (
                    output_df_sparse["shared_read_fraction"]
                    * output_df_sparse["ambiguous_fraction_abs_inter_dist"]
                )

    if full_feature_set is not None:
        # Update with actual values from sparse dataframe
        output_df_full.update(output_df_sparse)

        # Fix dtypes after update
        if "n_sources" in output_df_full.columns:
            output_df_full["n_sources"] = output_df_full["n_sources"].astype(int)
        if "has_unique_junction_support" in output_df_full.columns:
            output_df_full["has_unique_junction_support"] = output_df_full[
                "has_unique_junction_support"
            ].astype(bool)

        output_df = output_df_full
    else:
        output_df = output_df_sparse

    if not output_df_sparse.empty:
        metrics_file = f"{prefix}_{sample_name}_transcript_metrics_SPARSE.tsv.gz"  # Added SPARSP in name to be clear

        if "hardest_competitor" in output_df_sparse.columns:
            output_df_sparse = decode_dataframe_columns(
                output_df_sparse,
                int_to_string,
                ["hardest_competitor"],  # Just this one column needs decoding
            )

        # Decode and save.
        decode_transcript_ids(output_df_sparse, int_to_string).to_csv(
            metrics_file, compression={"method": "gzip", "compresslevel": 1}, sep="\t"
        )
        logging.info(
            f"[{sample_name}] Saved sparse metrics for DB ingestion to {metrics_file}"
        )

    # Save outputs
    if verbose_output:
        # Only sort the sparse version for speed
        output_df_sorted = decode_transcript_ids(
            output_df.sort_values("count", ascending=False), int_to_string
        )
        if "hardest_competitor" in output_df_sorted.columns:
            output_df_sorted = decode_dataframe_columns(
                output_df_sorted, int_to_string, ["hardest_competitor"]
            )
        output_df_sorted.to_csv(
            f"{prefix}_{sample_name}_counts_with_confidence.tsv.gz",
            compression={"method": "gzip", "compresslevel": 1},
            sep="\t",
        )

    # High confidence subset (work with sparse, then expand if needed)
    high_conf_mask = pd.Series(False, index=output_df_sparse.index)

    if "confidence_score" in output_df_sparse.columns:
        high_conf_mask |= output_df_sparse["confidence_score"] > 0.8
    if "distinguishability_score" in output_df_sparse.columns:
        high_conf_mask |= output_df_sparse["distinguishability_score"] > 0.8
    if "has_unique_junction_support" in output_df_sparse.columns:
        high_conf_mask |= output_df_sparse["has_unique_junction_support"] == True

    if high_conf_mask.any():
        # Directly create the high-confidence set from the already-filtered sparse data.
        # No need to ever look at the big 'output_df_full' again.
        high_conf_df = output_df_sparse[high_conf_mask]
    else:
        # If no transcripts meet the stringent confidence criteria,
        # fall back to a simple abundance filter. This is now an explicit choice.
        logging.warning(
            f"[{sample_name}] No transcripts met high-confidence criteria. "
            f"Falling back to top expressed transcripts for high_confidence_counts.tsv.gz file."
        )
        # Take the top 1000 expressed transcripts or all with count > 10, whichever is smaller
        abundant_transcripts = output_df_sparse[output_df_sparse["count"] > 10]
        if len(abundant_transcripts) > 1000:
            high_conf_df = output_df_sparse.nlargest(1000, "count")
        else:
            high_conf_df = abundant_transcripts

    if not high_conf_df.empty:
        decode_transcript_ids(high_conf_df.copy(), int_to_string).to_csv(
            f"{prefix}_{sample_name}_high_confidence_counts.tsv.gz",
            compression={"method": "gzip", "compresslevel": 1},
            sep="\t",
        )
    elapsed = time.time() - start_time
    logging.info(f"[{sample_name}] Confidence output saved in {elapsed:.1f}s")

    return output_df_sparse


def analyze_competition_patterns(
    distinguishability_results, output_prefix, int_to_string=None
):
    """
    Analyze and visualize competition patterns across samples.
    """
    # Collect all competition data
    all_data = []
    for sample_idx, sample_dist in enumerate(distinguishability_results):
        sample_name = f"Sample_{sample_idx}"
        for transcript, metrics in sample_dist.items():
            if "competition_type" in metrics:
                all_data.append(
                    {
                        "sample": sample_name,
                        "transcript": transcript,
                        "gene": metrics.get("my_gene", "UNKNOWN"),
                        "competition_type": metrics["competition_type"],
                        "distinguishability": metrics["distinguishability_score"],
                        "hardest_competitor": metrics.get("hardest_competitor"),
                        "competitor_gene": metrics.get("hardest_competitor_gene"),
                    }
                )

    df = pd.DataFrame(all_data)

    # Summary statistics
    summary = (
        df.groupby(["competition_type"])
        .agg({"distinguishability": ["mean", "median", "std", "count"]})
        .round(3)
    )

    decode_transcript_ids(summary, int_to_string).to_csv(
        f"{output_prefix}_competition_summary.tsv", sep="\t"
    )

    # Identify genes with complex competition
    gene_competition = (
        df.groupby("gene")["competition_type"].value_counts().unstack(fill_value=0)
    )
    complex_genes = gene_competition[gene_competition.sum(axis=1) > 10].sort_values(
        by="intra-genic", ascending=False
    )

    decode_transcript_ids(complex_genes, int_to_string).to_csv(
        f"{output_prefix}_complex_competition_genes.tsv", sep="\t"
    )

    logging.info(
        f"Competition analysis saved to {output_prefix}_competition_summary.tsv"
    )

    return summary, complex_genes


import numpy as np
import pandas as pd


def categorize_overall_confidence(df):
    """
    Create an overall confidence category based on all metrics.
    Now includes shared read fraction in the logic.
    Fixed to ensure all conditions are boolean Series with consistent types.
    """
    # Check which columns are available
    has_entropy = "confidence_score" in df.columns
    has_dist = "distinguishability_score" in df.columns
    has_junction = "has_unique_junction_support" in df.columns
    has_sharing = "shared_read_fraction" in df.columns

    # Build conditions based on available metrics
    conditions = []

    # Gold standard: high on multiple metrics AND low sharing
    if has_entropy and has_dist and has_junction and has_sharing:
        conditions.append(
            (df["confidence_score"] > 0.8)
            & (
                (df["distinguishability_score"] > 0.8)
                | (df["has_unique_junction_support"].astype(bool))
            )
            & (df["shared_read_fraction"] < 0.5)  # Require low sharing for gold
        )
    elif has_entropy and has_dist and has_junction:
        conditions.append(
            (df["confidence_score"] > 0.8)
            & (
                (df["distinguishability_score"] > 0.8)
                | (df["has_unique_junction_support"].astype(bool))
            )
        )

    # Good: decent metrics but allow more sharing
    good_parts = []
    if has_entropy:
        good_parts.append(df["confidence_score"] > 0.8)
    if has_dist:
        good_parts.append(df["distinguishability_score"] > 0.8)
    if has_junction:
        good_parts.append(df["has_unique_junction_support"].astype(bool))

    if good_parts:
        # Use logical OR across all good parts
        good_condition = good_parts[0].copy()
        for part in good_parts[1:]:
            good_condition = good_condition | part

        # Exclude extreme sharing from "good"
        if has_sharing:
            good_condition = good_condition & (df["shared_read_fraction"] < 0.9)
        conditions.append(good_condition)

    # Medium: moderate scores or high sharing
    medium_parts = []
    if has_entropy:
        medium_parts.append(df["confidence_score"] > 0.5)
    if has_dist:
        medium_parts.append(df["distinguishability_score"] > 0.5)
    if has_sharing:
        # High sharing automatically drops to medium
        medium_parts.append(df["shared_read_fraction"] > 0.9)

    if medium_parts:
        # Use logical OR across all medium parts
        medium_condition = medium_parts[0].copy()
        for part in medium_parts[1:]:
            medium_condition = medium_condition | part
        conditions.append(medium_condition)

    # Low: everything else - create a boolean Series of correct length
    conditions.append(pd.Series([True] * len(df), index=df.index))

    # Adjust choices based on number of conditions
    all_choices = ["gold_standard", "good", "medium", "low"]
    choices = all_choices[: len(conditions)]

    # Convert all conditions to numpy arrays of same dtype
    conditions_array = [cond.values.astype(bool) for cond in conditions]

    # Provide a string default value to match the dtype of choices
    return pd.Series(
        np.select(conditions_array, choices, default="low"), index=df.index
    )


def calculate_junction_read_discord(pre_em_counts, post_em_counts, transcripts=None):
    """
    Continuous discord score with smooth expression-based scaling.

    transcripts: score only these (the caller keeps only its expressed rows);
    default every transcript in pre_em_counts. Vectorized in NumPy.
    """
    if transcripts is None:
        valid_idx = pre_em_counts.index.intersection(post_em_counts.index, sort=False)
    else:
        cand_idx = pd.Index(transcripts)
        valid_mask = cand_idx.isin(pre_em_counts.index) & cand_idx.isin(
            post_em_counts.index
        )
        valid_idx = cand_idx if valid_mask.all() else cand_idx[valid_mask]

    if len(valid_idx) == 0:
        return {}

    pre = pre_em_counts.loc[valid_idx].to_numpy(dtype=np.float64, copy=False)
    post = post_em_counts.loc[valid_idx].to_numpy(dtype=np.float64, copy=False)

    discord = np.zeros(len(valid_idx), dtype=np.float64)
    pos_pre = pre > 0
    if np.any(pos_pre):
        pre_p = pre[pos_pre]
        red = pre_p / (post[pos_pre] + 1.0)
        gt1 = red > 1.0
        if np.any(gt1):
            raw_d = np.log10(red[gt1])
            expr_scale = 1.0 + np.log10(pre_p[gt1] + 10.0) / 4.0
            d_scaled = raw_d / expr_scale
            d_final = 4.0 * d_scaled / (1.0 + d_scaled)
            discord[np.flatnonzero(pos_pre)[gt1]] = d_final

    return dict(zip(valid_idx.tolist(), discord.tolist()))


def process_and_save_sample_outputs(args_tuple):
    """
    Worker function to save all outputs for a single sample.
    To be used with a multiprocessing Pool.
    """
    (
        sample_name,
        sample_counts,
        sample_confidence,
        sample_distinguishability,
        sample_junction_confidence,
        sample_junction_metrics,
        sample_pre_em_total_counts,
        gene_to_transcripts_map,
        prefix,
        verbose_output,
        int_to_string,
        junction_int_to_string,
    ) = args_tuple

    logging.info(
        f"[{sample_name}] Saving comprehensive confidence and junction reports..."
    )

    full_feature_set_for_sample = sample_counts.index

    # Save comprehensive results with all metrics
    output_df = save_results_with_confidence(
        sample_counts,
        sample_confidence,
        sample_distinguishability,
        sample_junction_confidence,
        prefix,
        sample_name,
        sample_pre_em_total_counts,
        verbose_output=verbose_output,
        # the full-size frame is only written as the verbose dense file
        full_feature_set=full_feature_set_for_sample if verbose_output else None,
        int_to_string=int_to_string,
    )

    # Generate isoform discrimination report if we have junction data
    if verbose_output and sample_junction_confidence and gene_to_transcripts_map:
        generate_isoform_discrimination_report(
            sample_junction_confidence,
            gene_to_transcripts_map,
            sample_junction_metrics,
            prefix,
            sample_name,
            int_to_string=int_to_string,  # Pass maps explicitly
            junction_int_to_string=junction_int_to_string,
        )

    # Create junction support score using the junction confidence data already passed in
    junction_support = pd.Series(0.0, index=output_df.index)

    if sample_junction_confidence:
        # Convert to DataFrame for vectorized operations
        junc_df = pd.DataFrame.from_dict(sample_junction_confidence, orient="index")
        # Align with output_df index
        junc_df = junc_df.reindex(output_df.index)

        # Vectorized scoring (with safe column checking)
        if "has_unique_junction_support" in junc_df.columns:
            unique_mask = junc_df["has_unique_junction_support"] == True
            junction_support[unique_mask] = 1.0

            if "junction_specificity_score" in junc_df.columns:
                specific_mask = (~unique_mask) & (
                    junc_df["junction_specificity_score"] > 0
                )
                junction_support[specific_mask] = 0.5 + (
                    0.4 * junc_df.loc[specific_mask, "junction_specificity_score"]
                )

                if "n_shared_junctions" in junc_df.columns:
                    ambiguous_mask = (
                        (~unique_mask)
                        & (junc_df["junction_specificity_score"] <= 0)
                        & (junc_df["n_shared_junctions"] > 0)
                    )
                    junction_support[ambiguous_mask] = 0.25

    # Create DataFrame with just the columns we want
    summary_data = {f"{sample_name}_count": output_df["count"]}
    if "confidence_score" in output_df.columns:
        summary_data[f"{sample_name}_confidence"] = output_df["confidence_score"]
    if "distinguishability_score" in output_df.columns:
        summary_data[f"{sample_name}_distinguishability"] = output_df[
            "distinguishability_score"
        ]
    if "junction_support" in locals():
        summary_data[f"{sample_name}_junction_support"] = junction_support

    return (pd.DataFrame(summary_data), sample_name)


# New wrapper functions that maintain the same interface but use vectorized implementations
def track_assignment_entropy_parallel(
    unique_groups,
    multi_groups,
    current_priors,
    min_expression=1.0,
    threads_per_sample=1,
    sample_name=None,
):
    """
    Wrapper that maintains the parallel interface but uses vectorized implementation.
    The threads_per_sample parameter is ignored since vectorization is more efficient.
    """
    if threads_per_sample > 1:
        logging.debug(
            f"Ignoring threads_per_sample={threads_per_sample}, using vectorized implementation"
        )

    return track_assignment_entropy_vectorized(
        unique_groups,
        multi_groups,
        current_priors,
        min_expression,
        sample_name=sample_name,
    )


def calculate_differential_confidence_parallel(
    unique_mapper_groups,
    multimapper_classes,
    current_priors,
    expressed_transcripts,
    gene_map=None,
    te_map=None,
    threads_per_sample=1,
    sample_name=None,
    dominance_threshold=0.5,
    precomputed_group_arrays=None,
):
    """
    Wrapper that maintains the parallel interface but uses vectorized implementation.
    The threads_per_sample parameter is ignored since vectorization is more efficient.
    """
    if threads_per_sample > 1:
        logging.debug(
            f"Ignoring threads_per_sample={threads_per_sample}, using vectorized implementation"
        )

    return calculate_differential_confidence_vectorized(
        unique_mapper_groups,
        multimapper_classes,
        current_priors,
        expressed_transcripts,
        gene_map,
        te_map,
        sample_name=sample_name,
        dominance_threshold=dominance_threshold,
        precomputed_group_arrays=precomputed_group_arrays,
    )
