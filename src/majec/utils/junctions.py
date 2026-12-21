#!/usr/bin/env python
"""
Modified junction_processing.py - Fixed threading version
Main changes:
1. Replace multiprocessing.Pool with ThreadPoolExecutor to avoid nested process issues
2. Allow parallel processing even when called from worker processes
3. Add more aggressive parallelization for large files
"""

import pandas as pd
import numpy as np
import logging


def apply_junction_evidence(
    key_string,
    count,
    junction_string_to_int,
    junction_uniqueness_map,
    weighted_junction_evidence,
    junction_metrics,
    decay_exponent,
):
    """
    Apply evidence to transcripts based on junction mapping.
    This is the core logic shared between all versions.

    Returns True if junction was found in map, False otherwise.
    """
    junction_id = junction_string_to_int.get(key_string, -1)

    if junction_id != -1 and junction_id in junction_uniqueness_map:
        info = junction_uniqueness_map[junction_id]

        n_transcripts = info.get("n_transcripts", 1)
        uniqueness_weight = (1.0 / n_transcripts) ** decay_exponent
        final_evidence_score = count * uniqueness_weight

        if final_evidence_score > 0:
            for transcript in info["transcripts"]:
                weighted_junction_evidence[transcript] += final_evidence_score
                metrics = junction_metrics[transcript]
                metrics["junction_read_count"] += count
                if n_transcripts == 1:
                    metrics["unique_junction_reads"] += count
                else:
                    metrics["shared_junction_reads"] += count
                if junction_id not in metrics["observed_junctions"]:
                    metrics["observed_junctions"][junction_id] = 0
                    if n_transcripts == 1:
                        metrics["n_unique_junctions"] += 1
                    else:
                        metrics["n_shared_junctions"] += 1

                metrics["observed_junctions"][junction_id] += count
        return True
    return False


def calculate_junction_evidence_from_metrics(
    junction_metrics, junction_map, junction_weight=1.0, decay_exponent=1.0
):
    """
    Calculate junction evidence from pre-computed junction metrics.

    Note: junction_weight is accepted for API compatibility but NOT applied here.
    It is applied downstream in _apply_junction_boosts, matching the fresh path.

    Args:
        junction_metrics: Dict of transcript -> junction statistics
        junction_map: The junction uniqueness map
        junction_weight: Unused (kept for API compatibility)
        decay_exponent: Penalty exponent for shared junctions

    Returns:
        Dict of transcript -> raw evidence score (before junction_weight)
    """
    weighted_junction_evidence = {}

    for transcript, metrics in junction_metrics.items():
        if not metrics.get("observed_junctions"):
            continue

        total_evidence = 0.0

        # observed_junctions is now a dict of junction_key -> read_count
        for junction_key, junction_read_count in metrics["observed_junctions"].items():
            if junction_key in junction_map:
                junction_info = junction_map[junction_key]

                # Get junction sharing info
                n_transcripts = junction_info.get("n_transcripts", 1)

                # Calculate uniqueness weight with decay exponent
                uniqueness_weight = (1.0 / n_transcripts) ** decay_exponent

                # Calculate evidence using actual read count
                junction_score = junction_read_count * uniqueness_weight
                total_evidence += junction_score

        # Do NOT apply junction_weight here - it is applied downstream
        # in _apply_junction_boosts to match the fresh path behavior
        if total_evidence > 0:
            weighted_junction_evidence[transcript] = total_evidence

    return weighted_junction_evidence


# Keep other functions unchanged
def calculate_junction_confidence_metrics_vectorized(
    junction_evidence, junction_metrics_from_parsing, total_counts
):
    """
    Post-process junction metrics without a slow DataFrame/dict round-trip.
    """
    if not junction_metrics_from_parsing:
        return {}

    counts_arr = total_counts.to_numpy(dtype=np.float64, copy=False)
    idx_arr = total_counts.index.to_numpy()
    n_counts = len(counts_arr)
    is_identity = (
        n_counts > 0
        and idx_arr[0] == 0
        and idx_arr[-1] == n_counts - 1
        and np.array_equal(idx_arr, np.arange(n_counts))
    )
    counts_map = None if is_identity else total_counts.to_dict()

    out = {}
    for tid, m in junction_metrics_from_parsing.items():
        if is_identity:
            tot_c = float(counts_arr[tid]) if 0 <= tid < n_counts else 0.0
        else:
            tot_c = float(counts_map.get(tid, 0.0))
        w_score = float(junction_evidence.get(tid, 0.0)) if junction_evidence else 0.0

        j_rc = m["junction_read_count"]
        u_rc = m["unique_junction_reads"]
        s_rc = m["shared_junction_reads"]
        n_u = m["n_unique_junctions"]
        n_s = m["n_shared_junctions"]

        j_ef = j_rc / (tot_c + 1.0)
        has_u = bool(n_u > 0)
        tot_jr = u_rc + s_rc
        spec = float(u_rc / tot_jr) if tot_jr > 0 else 0.0

        if has_u:
            cat = "unique_junction_validated"
        elif spec > 0.5:
            cat = "specific_shared_junctions"
        elif n_s > 0:
            cat = "ambiguous_shared_junctions"
        else:
            cat = "no_junctions"

        out[tid] = {
            "junction_read_count": j_rc,
            "unique_junction_reads": u_rc,
            "shared_junction_reads": s_rc,
            "observed_junctions": m["observed_junctions"],
            "n_unique_junctions": n_u,
            "n_shared_junctions": n_s,
            "total_count": tot_c,
            "weighted_junction_score": w_score,
            "junction_evidence_fraction": j_ef,
            "has_unique_junction_support": has_u,
            "junction_specificity_score": spec,
            "junction_confidence_category": cat,
            "is_junction_supported": bool(j_rc > 0),
            "is_highly_specific": bool(spec > 0.8),
        }

    return out


import numpy as np
import pandas as pd
import logging


def calculate_subset_penalties_holistic(
    modified_counts,
    subset_relationships,
    junction_metrics,
    junction_map,
    transcript_junction_order,
    min_penalty=0.1,
    subset_evidence_threshold=1.0,
    overdispersion=0.02,
    confidence_threshold=2.0,
    expression_scale_factor=20,
):
    """
    Apply penalties to subset isoforms based on a true baseline established
    from all other transcripts' independent evidence.
    """
    counts_arr = modified_counts.to_numpy(dtype=np.float64, copy=False)
    idx_arr = modified_counts.index.to_numpy()
    n_counts = len(counts_arr)
    is_identity = (
        n_counts > 0
        and idx_arr[0] == 0
        and idx_arr[-1] == n_counts - 1
        and np.array_equal(idx_arr, np.arange(n_counts))
    )
    counts_list = counts_arr.tolist() if is_identity else None
    counts_dict = None if is_identity else modified_counts.to_dict()
    junc_total_expr_cache = {}

    # Helper function to calculate the baseline for a single transcript
    def _calculate_attributed_baseline(
        transcript_id,
        junctions_to_exclude,
    ):
        """
        Calculates per-junction expression baseline for a single transcript.

        Instead of a simple mean, it calculates the *attributable* reads at each
        independent junction based on the transcript's relative expression (the prior).
        """
        # Start with all expected junctions to avoid issues with missing junctions from the observed set
        all_expected_junctions = transcript_junction_order.get(transcript_id, [])
        if not all_expected_junctions:
            return None

        # Find junctions that provide independent evidence (i.e., are not in the subset)
        independent_expected_junctions = [
            junc_key
            for junc_key in all_expected_junctions
            if junc_key not in junctions_to_exclude
        ]

        if not independent_expected_junctions:
            return None

        # Get the observed junctions
        jm = junction_metrics.get(transcript_id)
        observed_junctions = jm.get("observed_junctions") if jm else None
        if not observed_junctions:
            return np.float64(0.0)

        attributed_counts = []
        if is_identity:
            target_expr = (
                counts_list[transcript_id] if 0 <= transcript_id < n_counts else 0
            )
        else:
            target_expr = counts_dict.get(transcript_id, 0)

        for junc_key in independent_expected_junctions:
            # Get the observed count for this junction, defaulting to 0 if it was not seen.
            count = observed_junctions.get(junc_key, 0)
            if count == 0:
                attributed_counts.append(0.0)
                continue

            total_expr_at_junction = junc_total_expr_cache.get(junc_key)
            if total_expr_at_junction is None:
                j_info = junction_map.get(junc_key)
                sharing_transcripts = j_info.get("transcripts") if j_info else None
                if not sharing_transcripts:  # This should never happen
                    logging.error(
                        f"INTERNAL ANNOTATION INCONSISTENCY: Junction {junc_key} exists in the transcript's "
                        "expected junction list but has no associated transcripts in the global junction_map. "
                        "This may indicate a corrupted annotation file or a bug in preprocess.py."
                    )
                    continue
                if is_identity:
                    total_expr_at_junction = sum(
                        counts_list[tid] if 0 <= tid < n_counts else 0
                        for tid in sharing_transcripts
                    )
                else:
                    total_expr_at_junction = sum(
                        counts_dict.get(tid, 0) for tid in sharing_transcripts
                    )
                junc_total_expr_cache[junc_key] = total_expr_at_junction

            # Attribute reads based on relative expression
            attributed_count = (
                count * (target_expr / total_expr_at_junction)
                if total_expr_at_junction > 0
                else 0.0
            )
            attributed_counts.append(attributed_count)

        return np.mean(attributed_counts) if attributed_counts else None

    penalties_applied = 0
    penalty_details = {}

    for subset_id, details in subset_relationships.items():
        if is_identity:
            if not (0 <= subset_id < n_counts):
                continue
            original_count = counts_list[subset_id]
            if original_count == 0:
                continue
        else:
            if subset_id not in counts_dict:
                continue
            original_count = counts_dict[subset_id]
            if original_count == 0:
                continue

        subset_detail = {
            "is_subset": True,
            "penalty": 1.0,
            "had_evidence": False,
            "reason": "initial",
            "expected_from_others": 0,
            "actual_shared": 0,
            "z_score": np.nan,
        }

        # --- Stage 1: Define the canonical set of junctions for comparison ---
        # Get the GROUND TRUTH list of junctions this subset is supposed to share.
        expected_shared_junctions = details.get("shared_junctions", [])

        subset_junction_keys = set(expected_shared_junctions)
        subset_detail["had_evidence"] = True

        contributing_transcripts = set()
        for junc_key in subset_junction_keys:
            j_info = junction_map.get(junc_key)
            sharing = j_info.get("transcripts", []) if j_info else []
            contributing_transcripts.update(sharing)
        contributing_transcripts.discard(subset_id)

        if not contributing_transcripts:
            subset_detail["reason"] = "no_other_transcripts_share_junctions"
            penalty_details[subset_id] = subset_detail
            continue

        # 1. Calculate the attributed baseline rate for each contributing transcript
        baseline_rates = {}
        for tid in contributing_transcripts:
            rate = _calculate_attributed_baseline(tid, subset_junction_keys)
            if rate is not None:
                baseline_rates[tid] = rate

        if not baseline_rates:
            subset_detail["reason"] = "no_contributors_had_independent_evidence"
            penalty_details[subset_id] = subset_detail
            continue

        jm_sub = junction_metrics.get(subset_id)
        observed_subset_junctions = (
            jm_sub.get("observed_junctions", {}) if jm_sub else {}
        )
        # 2. Sum the baselines to create a total expected count
        total_expected_from_others = 0
        actual_shared_total = 0

        for junc_key in expected_shared_junctions:
            count = observed_subset_junctions.get(junc_key, 0.0)
            actual_shared_total += count
            j_info = junction_map.get(junc_key)
            supporters = j_info.get("transcripts", []) if j_info else []
            expected_at_this_junction = sum(
                baseline_rates[tid] for tid in supporters if tid in baseline_rates
            )
            total_expected_from_others += expected_at_this_junction

        subset_detail["expected_from_others"] = total_expected_from_others
        subset_detail["actual_shared"] = actual_shared_total
        subset_detail["n_baseline_contributors"] = len(baseline_rates)

        # modify expected by evidence threshold
        total_expected_from_others = (
            total_expected_from_others * subset_evidence_threshold
        )

        # 3. Compare and Penalize
        excess_reads = actual_shared_total - total_expected_from_others

        if total_expected_from_others <= 0:
            z_score = np.inf if excess_reads > 0 else -np.inf
        else:
            mean_baseline_per_junc = total_expected_from_others / len(
                expected_shared_junctions
            )
            effective_overdispersion = overdispersion * (
                1 + expression_scale_factor / (mean_baseline_per_junc + 1e-6)
            )
            expected_variance = (
                total_expected_from_others
                + effective_overdispersion * total_expected_from_others**2
            )
            expected_sd = np.sqrt(expected_variance)
            z_score = excess_reads / (expected_sd + 1e-6)

        subset_detail["z_score"] = z_score

        if z_score < 0:
            penalty_factor = min_penalty
        elif z_score < confidence_threshold:
            penalty_factor = min_penalty + (1 - min_penalty) * (
                z_score / confidence_threshold
            )
        else:
            penalty_factor = 1.0

        penalties_applied += 1

        subset_detail.update(
            {
                "penalty": penalty_factor,
                "reason": "penalty_applied",
                "original_count": original_count,
                "penalized_count": original_count,
            }
        )
        penalty_details[subset_id] = subset_detail

    logging.info(
        f"    Applied final subset penalties to {penalties_applied} transcripts"
    )
    return penalty_details


def calculate_junction_completeness_position_aware_optimized(
    junction_metrics,
    transcript_junction_order,
    min_penalty=0.1,
    overdispersion=0.02,
    pseudocount=1,
    transcript_info=None,
    terminal_relax=False,
    terminal_recovery_rate=False,
    library_type="None",
    splice_competitor_map=None,
    junction_map=None,
    all_junction_counts=None,
    track_details=True,
):
    """
    Enhanced with multi-junction penalty logic (no new parameters exposed)
    """
    if splice_competitor_map is not None:
        all_junction_counts = {}
        for tid, metrics in junction_metrics.items():
            observed = metrics.get("observed_junctions", {})
            for junction, count in observed.items():
                if count > all_junction_counts.get(junction, 0):
                    all_junction_counts[junction] = count

    competitor_median_cache = {}
    _MISSING = object()

    # Pre-compute all the helper functions once
    def z_to_exponent(z):
        """Map z-score to exponent for ratio penalty."""
        if z >= -1.5:
            return 0.2
        elif z <= -6:
            return 1.0
        else:
            t = (-z - 1.5) / 4.5
            exponent = 0.2 + 0.8 * t**1.5
            return min(1.0, exponent)

    def calculate_combined_z(z_scores, weights, n_worst=3):
        """
        Smart combination that considers multiple bad junctions
        Internal parameters hardcoded for now
        """
        severity_threshold = -2.0

        worst_n = min(n_worst, len(z_scores))
        worst_zs = z_scores[:worst_n]

        active_weights = weights[:worst_n]
        active_weights = np.array(active_weights) / np.sum(active_weights)

        weighted_z = sum(w * z for w, z in zip(active_weights, worst_zs))

        bad_junctions = sum(1 for z in worst_zs if z < severity_threshold)

        if bad_junctions <= 1:
            return min(z_scores[0], weighted_z)
        else:
            penalty_multiplier = 1 + (bad_junctions - 1) * 0.15
            adjusted_z = weighted_z * penalty_multiplier
            return min(z_scores[0], adjusted_z)

    def model_terminal_recovery(
        counts,
        nonzero_counts,
        median_coverage,
        strand,
        library_type,
        recovery_rate=2.0,
    ):
        """
        Model expected recovery pattern at terminal exons based on library type.
        """
        if library_type == "none" or len(nonzero_counts) == 0:
            return None, None

        normal_threshold = 0.8 * median_coverage

        if library_type in ["dT", "polyA"]:
            check_start = True
        elif library_type == "random":
            check_start = False
        else:
            return None, None

        recovery_point = None
        if check_start:
            for i in range(len(counts)):
                if counts[i] >= normal_threshold:
                    recovery_point = i
                    break
        else:
            for i in range(len(counts) - 1, -1, -1):
                if counts[i] >= normal_threshold:
                    recovery_point = i
                    break

        if recovery_point is None:
            return None, None

        if check_start and recovery_point == 0:
            return None, None
        if not check_start and recovery_point == len(counts) - 1:
            return None, None

        if check_start:
            dropout_zone = counts[:recovery_point]
            if len(dropout_zone) >= 2:
                first_half = dropout_zone[: len(dropout_zone) // 2]
                second_half = dropout_zone[len(dropout_zone) // 2 :]
                first_half_mean = (
                    np.mean(first_half[first_half > 0]) if np.any(first_half > 0) else 0
                )
                second_half_mean = (
                    np.mean(second_half[second_half > 0])
                    if np.any(second_half > 0)
                    else 0
                )
                if second_half_mean <= first_half_mean * 1.5:
                    return None, None
        else:
            dropout_zone = counts[recovery_point + 1 :]
            if len(dropout_zone) >= 2:
                first_half = dropout_zone[: len(dropout_zone) // 2]
                second_half = dropout_zone[len(dropout_zone) // 2 :]
                first_half_mean = (
                    np.mean(first_half[first_half > 0]) if np.any(first_half > 0) else 0
                )
                second_half_mean = (
                    np.mean(second_half[second_half > 0])
                    if np.any(second_half > 0)
                    else 0
                )
                if first_half_mean <= second_half_mean * 1.5:
                    return None, None

        expected_recovery = {}
        if check_start:
            for i in range(recovery_point):
                distance_from_recovery = recovery_point - i
                if recovery_rate > 0:
                    expected = median_coverage * (
                        1 - np.exp(-recovery_rate / distance_from_recovery)
                    )
                else:
                    expected = median_coverage
                expected_recovery[i] = max(1, expected)
        else:
            for i in range(recovery_point + 1, len(counts)):
                distance_from_recovery = i - recovery_point
                if recovery_rate > 0:
                    expected = median_coverage * (
                        1 - np.exp(-recovery_rate / distance_from_recovery)
                    )
                else:
                    expected = median_coverage
                expected_recovery[i] = max(1, expected)

        return recovery_point, expected_recovery

    weights_default = [0.6, 0.3, 0.1]

    def calculate_penalty_with_recovery(
        counts,
        nonzero_counts,
        worst_indices,
        overdispersion,
        pseudocount,
        min_penalty,
        strand,
        library_type,
        terminal_relax,
        terminal_recovery_rate,
        expected_junctions,
        splice_competitor_map,
        all_junction_counts,
        raw_median_baseline,
    ):
        """Calculate penalty using median model with optional terminal recovery"""
        if len(nonzero_counts) == 0:
            return min_penalty, -6.0, {"model": "no_data"}

        median_coverage = raw_median_baseline
        used_rms = False
        if np.max(nonzero_counts) > 50 * median_coverage:
            median_coverage = np.sqrt(np.mean(nonzero_counts**2))
            used_rms = True

        recovery_point = None
        expected_recovery = None
        if terminal_relax and library_type != "none" and len(counts) >= 3:
            recovery_point, expected_recovery = model_terminal_recovery(
                counts,
                nonzero_counts,
                raw_median_baseline,
                strand,
                library_type,
                terminal_recovery_rate,
            )

        expected_values = np.full(len(counts), median_coverage)
        competitor_positions = []

        if splice_competitor_map and all_junction_counts:
            is_single = len(counts) == 1
            for i, junction in enumerate(expected_junctions):
                comp_med = competitor_median_cache.get(junction, _MISSING)
                if comp_med is _MISSING:
                    competitors = splice_competitor_map.get(junction)
                    if competitors:
                        competitor_counts = [
                            all_junction_counts[cj]
                            for cj in competitors
                            if cj in all_junction_counts and all_junction_counts[cj] > 0
                        ]
                        comp_med = (
                            np.median(competitor_counts) if competitor_counts else None
                        )
                    else:
                        comp_med = None
                    competitor_median_cache[junction] = comp_med

                if comp_med is not None:
                    val = comp_med if is_single else max(median_coverage, comp_med)
                    expected_values[i] = val
                    if val != median_coverage:
                        competitor_positions.append(i)

        if expected_recovery is not None:
            # The recovery model replaces the expectation inside the dropout zone
            # only; elsewhere the splice-competition expectation above stands.
            # (Through 0.2.0 recovery switched splice competition off on the
            # whole transcript.)
            for pos, expected in expected_recovery.items():
                expected_values[pos] = expected
            competitor_positions = [
                i for i in competitor_positions if i not in expected_recovery
            ]
            model_used = f"terminal_recovery_{library_type}"
        elif competitor_positions:
            model_used = "median_with_competition"
        elif used_rms:
            model_used = "RMS"
        else:
            model_used = "median"

        z_scores = []
        for idx in worst_indices:
            count = counts[idx]
            expected = expected_values[idx]
            junction = (
                expected_junctions[idx] if idx < len(expected_junctions) else None
            )
            if junction and splice_competitor_map and junction in splice_competitor_map:
                effective_overdispersion = overdispersion * 0.5
            else:
                effective_overdispersion = overdispersion

            expected_sd = (
                np.sqrt(expected + effective_overdispersion * expected**2) + 1e-6
            )
            z_score = (count - expected) / expected_sd
            z_scores.append(z_score)

        combined_z = calculate_combined_z(z_scores, weights_default)

        worst_count = counts[worst_indices[0]]
        expected_worst = expected_values[worst_indices[0]]
        ratio = (worst_count + pseudocount) / (expected_worst + pseudocount)
        exponent = z_to_exponent(combined_z)
        if worst_count < expected_worst:
            score = ratio**exponent
        else:
            score = 1.0

        used_comp = len(competitor_positions) > 0
        if track_details:
            n_with_comp = (
                sum(
                    1
                    for j in expected_junctions
                    if j in splice_competitor_map and splice_competitor_map[j]
                )
                if splice_competitor_map
                else 0
            )
            penalty_info = {
                "model": model_used,
                "recovery_point": recovery_point,
                "worst_z_scores": z_scores,
                "worst_expected_values": [
                    expected_values[idx] for idx in worst_indices
                ],
                "worst_actual_counts": [counts[idx] for idx in worst_indices],
                "median_coverage": median_coverage,
                "terminal_recovery_used": recovery_point is not None,
                "used_splice_competition": used_comp,
                "competitor_adjusted_positions": competitor_positions,
                "n_junctions_with_competitors": n_with_comp,
            }
        else:
            penalty_info = {
                "model": model_used,
                "terminal_recovery_used": recovery_point is not None,
                "used_splice_competition": used_comp,
            }

        return score, combined_z, penalty_info

    stats = {
        "complete": 0,
        "partial": 0,
        "none": 0,
        "single_exon": 0,
        "mild_penalty": 0,
        "moderate_penalty": 0,
        "severe_penalty": 0,
        "simple_complete": 0,
        "complex_analyzed": 0,
        "terminal_recovery_used": 0,
        "pure_median_1pct": 0,
    }

    scores = {}
    model_details = {}
    n_worst_junctions = 3
    zero_worst_pos_cache = {}

    for tid, expected_junctions in transcript_junction_order.items():
        n_expected = len(expected_junctions)
        if n_expected == 0:
            stats["single_exon"] += 1
            scores[tid] = 1.0
            model_details[tid] = (
                {"model": "single_exon", "penalty": 1.0}
                if track_details
                else {"penalty": 1.0}
            )
            continue

        stats["complex_analyzed"] += 1
        jm = junction_metrics.get(tid)
        observed_junction_counts = jm.get("observed_junctions") if jm else None

        if not observed_junction_counts:
            scores[tid] = min_penalty
            stats["none"] += 1
            stats["severe_penalty"] += 1
            if track_details:
                w_pos = zero_worst_pos_cache.get(n_expected)
                if w_pos is None:
                    w_pos = np.argsort(np.zeros(n_expected, dtype=np.int64))[
                        : min(n_worst_junctions, n_expected)
                    ].tolist()
                    zero_worst_pos_cache[n_expected] = w_pos
                k_w = len(w_pos)
                t_info = transcript_info.get(tid) if transcript_info else None
                strand = t_info.get("strand", "+") if t_info else "+"
                model_details[tid] = {
                    "n_expected": n_expected,
                    "n_observed": 0,
                    "strand": strand,
                    "worst_positions": w_pos,
                    "worst_counts": [0] * k_w,
                    "n_worst_considered": k_w,
                    "model": "no_junctions",
                    "penalty": min_penalty,
                }
            else:
                model_details[tid] = {"penalty": min_penalty}
            continue

        counts = np.array(
            [observed_junction_counts.get(j, 0) for j in expected_junctions]
        )
        nonzero_counts = counts[counts > 0]
        n_observed = len(nonzero_counts)
        worst_indices = np.argsort(counts)[: min(n_worst_junctions, n_expected)]

        t_info = transcript_info.get(tid) if transcript_info else None
        strand = t_info.get("strand", "+") if t_info else "+"

        if n_observed == 0:
            scores[tid] = min_penalty
            stats["none"] += 1
            stats["severe_penalty"] += 1
            if track_details:
                model_details[tid] = {
                    "n_expected": n_expected,
                    "n_observed": 0,
                    "strand": strand,
                    "worst_positions": worst_indices.tolist(),
                    "worst_counts": counts[worst_indices].tolist(),
                    "n_worst_considered": len(worst_indices),
                    "model": "no_junctions",
                    "penalty": min_penalty,
                }
            else:
                model_details[tid] = {"penalty": min_penalty}
            continue

        raw_median_baseline = np.median(nonzero_counts)
        use_pure_median_1pct = bool(np.any(nonzero_counts < 0.01 * raw_median_baseline))
        if use_pure_median_1pct:
            stats["pure_median_1pct"] += 1

        penalty_score, z_score, penalty_info = calculate_penalty_with_recovery(
            counts,
            nonzero_counts,
            worst_indices,
            overdispersion,
            pseudocount,
            min_penalty,
            strand,
            library_type,
            terminal_relax,
            terminal_recovery_rate,
            expected_junctions,
            splice_competitor_map,
            all_junction_counts,
            raw_median_baseline,
        )

        final_score = max(penalty_score, min_penalty)
        scores[tid] = final_score

        if track_details:
            detail = {
                "n_expected": n_expected,
                "n_observed": n_observed,
                "strand": strand,
                "worst_positions": worst_indices.tolist(),
                "worst_counts": counts[worst_indices].tolist(),
                "n_worst_considered": len(worst_indices),
            }
            if use_pure_median_1pct:
                detail["pure_median_1pct"] = True
            detail.update(penalty_info)
            detail["penalty"] = final_score
            detail["z_score"] = z_score
            model_details[tid] = detail
        else:
            model_details[tid] = {"penalty": final_score}

        if penalty_info.get("terminal_recovery_used", False):
            stats["terminal_recovery_used"] += 1

        if penalty_info.get("used_splice_competition", False):
            stats["splice_competition_used"] = (
                stats.get("splice_competition_used", 0) + 1
            )

        if penalty_info.get("model") == "RMS":
            stats["rms_used"] = stats.get("rms_used", 0) + 1

        if n_observed == n_expected and z_score > -2:
            stats["complete"] += 1
        else:
            stats["partial"] += 1

        if z_score > -2:
            stats["mild_penalty"] += 1
        elif z_score > -4:
            stats["moderate_penalty"] += 1
        else:
            stats["severe_penalty"] += 1

    logging.info(f"Junction completeness calculated for {len(scores)} transcripts")
    logging.info(
        f"  Pre-filtered: {stats['simple_complete']} simple complete, "
        f"{stats['none']} no junctions, {stats['single_exon']} single-exon"
    )
    logging.info(f"  Complex analysis: {stats['complex_analyzed']} transcripts")
    logging.info(f"  Model: median with terminal recovery")
    if stats["terminal_recovery_used"] > 0:
        logging.info(
            f"  Terminal recovery applied: {stats['terminal_recovery_used']} transcripts"
        )
    if stats.get("rms_used", 0) > 0:
        logging.info(f"  RMS baseline used: {stats['rms_used']} transcripts")
    if "splice_competition_used" in stats:
        logging.info(
            f"  Splice competition applied: {stats['splice_competition_used']} transcripts"
        )
    if stats["pure_median_1pct"] > 0:
        logging.info(f"  <1% rule triggered: {stats['pure_median_1pct']} transcripts")
    logging.info(
        f"  Completeness: {stats['complete']} complete, {stats['partial']} partial"
    )

    return scores, stats, model_details
