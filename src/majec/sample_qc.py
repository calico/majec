"""Sample-level library composition, pre-mRNA / gDNA, and TE genomic-context QC.

Computes and writes `{prefix}_sample_qc.tsv` on every MAJEC run without altering
EM counts or TPM.

Scan meters (BAM level). Short reads are counted in primary-alignment units: every
class counter skips secondary alignments, and paired-end mates count separately. Long
reads are counted once per read, in the scanner's own `no_feature` unit: a read is
classified by its primary alignment if that survived MAJEC's secondary filters, else by
its best survivor, so a read rescued by an annotated secondary is a gene read. Reads
with no annotated feature are split by the gene-body index, using their aligned blocks,
into intronic sense, exonic antisense, intronic antisense and intergenic.
TE-overlapping reads are TE features, so every one of these meters is TE-free.

    spliced_frac_non_te          spliced gene reads / (gene reads + intronic-sense reads);
                                 the splice meter (shares intronic reads with the next one)
    gene_spliced_frac            spliced gene reads / gene reads; misses fully intronic
                                 reads, so weak in magnitude, but independent of them, so it
                                 is the cross-check for the coupling notice
    intronic_non_te_sense_ratio  intronic-sense reads / gene reads (pre-mRNA meter)
    no_feature_pct               featureless reads / primary reads
    intronic_antisense_ratio     intronic-antisense reads / gene reads (gDNA can explain)
    exonic_antisense_ratio       exon-antisense reads / gene reads (strand leak, antisense
                                 transcription; not gDNA evidence on its own)
    intergenic_non_te_ratio      intergenic reads / gene reads

Count meters (EM level): `te_pct_all` is every RepeatMasker feature over all assigned
counts (the usual whole-library TE share). `te_pct_canonical`, the per-class
`te_pct_*` and `te_intergenic_pct_of_lib` use gene + canonical-TE counts as the
denominator, so structural RNAs (7SL/srpRNA, tRNA, rRNA ...), satellites and simple
repeats cannot dilute them; those three are reported separately over all assigned
counts.
"""

import logging
import math
from collections import defaultdict

import numpy as np
import pandas as pd

# TE genomic-context codes stored in compact uint8 arrays (index aligned with int_to_string)
TE_CTX_GENE = 0
TE_CTX_EXONIC_SENSE = 1
TE_CTX_EXONIC_ANTISENSE = 2
TE_CTX_INTRONIC_SENSE = 3
TE_CTX_INTRONIC_ANTISENSE = 4
TE_CTX_NEAR_GENE = 5
TE_CTX_INTERGENIC = 6

TE_CTX_NAMES = {
    TE_CTX_GENE: "gene",
    TE_CTX_EXONIC_SENSE: "exonic_sense",
    TE_CTX_EXONIC_ANTISENSE: "exonic_antisense",
    TE_CTX_INTRONIC_SENSE: "intronic_sense",
    TE_CTX_INTRONIC_ANTISENSE: "intronic_antisense",
    TE_CTX_NEAR_GENE: "near_gene_5kb",
    TE_CTX_INTERGENIC: "intergenic_gt5kb",
}

# What every column of {prefix}_sample_qc.tsv holds. majec_build_db writes these into
# table_descriptions for its sample_qc table, so keep them in step with the rows below.
_CTX = "Canonical TE fragments on loci {}, % of te_frags_canonical."
_GENE_CAN = "% of gene + canonical-TE fragments."
SAMPLE_QC_COLUMNS = {
    "sample": "Sample name (TSV only; the database stores sample_id_int).",
    "mode": "'short_read', or 'long_read' for a --long_read run.",
    "strandedness": "--strandedness of the run: 0 unstranded, 1 forward, 2 reverse. "
    "The antisense meters are NULL for unstranded runs.",
    "total_assigned_frags": "Fragments (long reads: reads) the EM assigned, to genes "
    "and every RepeatMasker feature.",
    "gene_frags": "EM-assigned fragments on genes.",
    "te_frags_all": "EM-assigned fragments on every RepeatMasker feature, including "
    "satellites, structural RNAs and simple repeats.",
    "te_frags_canonical": "EM-assigned fragments on canonical TE classes (LINE, SINE, "
    "LTR, DNA, Retroposon, RC).",
    "n_primary_reads": "Mapped primary alignments in the BAM (paired-end mates count "
    "separately).",
    "n_gene_assigned": "Reads that reach a gene (non-TE) feature at the BAM scan. "
    "Short reads: per primary alignment. Long reads: per read, after MAJEC's "
    "secondary-alignment filters.",
    "n_no_feature": "Reads that reach no annotated feature, in the units of "
    "n_gene_assigned: intronic sense + intronic antisense + exonic antisense + "
    "intergenic.",
    "spliced_frac_non_te": "Spliced gene reads / (gene reads + intronic-sense reads): "
    "the splice meter. Shares intronic reads with intronic_non_te_sense_ratio.",
    "gene_spliced_frac": "Spliced gene reads / gene reads. Misses fully intronic "
    "reads but is independent of them, so it cross-checks the pre-mRNA notice.",
    "intronic_non_te_sense_ratio": "Intronic-sense reads (not on a TE) per gene read: "
    "the pre-mRNA meter.",
    "junctions_per_gene_frag": "Annotated junction counts (junction_counts) per EM "
    "gene fragment.",
    "no_feature_pct": "n_no_feature, % of n_primary_reads.",
    "no_feature_to_gene_ratio": "n_no_feature / n_gene_assigned.",
    "intronic_antisense_ratio": "Intronic reads antisense to the gene body, per gene "
    "read; gDNA puts reads here. NULL for unstranded runs.",
    "exonic_antisense_ratio": "Reads antisense to a gene exon, per gene read (strand "
    "leak, antisense transcription). Correctly stranded libraries sit near 0.02; "
    "about 1 or more means the --strandedness is wrong. NULL for unstranded runs.",
    "intronic_antisense_to_sense": "Intronic antisense / intronic sense reads: the "
    "gDNA meter. 0.20 or more is gDNA-level in every library prep tested. NULL for "
    "unstranded runs.",
    "intergenic_non_te_ratio": "Intergenic reads (outside every gene body, not on a "
    "TE) per gene read.",
    "te_pct_all": "Every RepeatMasker feature, % of total_assigned_frags (the usual "
    "whole-library TE share).",
    "te_pct_canonical": "Canonical TE classes, " + _GENE_CAN + " Structural RNAs, "
    "satellites and simple repeats cannot dilute it.",
    "te_pct_satellite": "Satellites, % of total_assigned_frags.",
    "rmsk_structural_rna_pct": "Structural RNAs (srpRNA/7SL, rRNA, tRNA, snRNA, "
    "scRNA), % of total_assigned_frags.",
    "rmsk_simple_low_pct": "Simple repeats and low-complexity sequence, % of "
    "total_assigned_frags.",
    "te_pct_LINE": "LINE, " + _GENE_CAN,
    "te_pct_SINE": "SINE, " + _GENE_CAN,
    "te_pct_LTR": "LTR, " + _GENE_CAN,
    "te_pct_DNA": "DNA transposons, " + _GENE_CAN,
    "top_rmsk_subfamily": "RepeatMasker subfamily with the most fragments.",
    "top_rmsk_share_of_repeats_pct": "That subfamily's share of te_frags_all (%).",
    "te_ctx_exonic_sense_pct": _CTX.format(
        "overlapping a gene exon on the same strand"
    ),
    "te_ctx_exonic_antisense_pct": _CTX.format(
        "overlapping a gene exon on the opposite strand only"
    ),
    "te_ctx_intronic_sense_pct": _CTX.format(
        "inside a gene body on the same strand, off its exons"
    ),
    "te_ctx_intronic_antisense_pct": _CTX.format(
        "inside a gene body on the opposite strand only"
    ),
    "te_ctx_near_gene_pct": _CTX.format("within 5 kb of a gene body"),
    "te_ctx_intergenic_pct": _CTX.format("more than 5 kb from any gene"),
    "te_intergenic_pct_of_lib": "Canonical TE fragments more than 5 kb from any gene, "
    + _GENE_CAN,
    "intergenic_to_intronic_te_ratio": "Intergenic (>5 kb) / intronic-sense canonical "
    "TE fragments. Pre-mRNA raises the intronic share; TEs expressed on their own "
    "need not.",
}

CANONICAL_TE_CLASSES = frozenset({"LINE", "SINE", "LTR", "DNA", "Retroposon", "RC"})
SATELLITE_CLASSES = frozenset({"Satellite"})
STRUCTURAL_RNA_CLASSES = frozenset({"srpRNA", "rRNA", "tRNA", "snRNA", "scRNA", "RNA"})
SIMPLE_REPEAT_CLASSES = frozenset({"Simple_repeat", "Low_complexity"})

# Keys preserved from Rust/Python BamStats into caches and sample QC (all small scalars)
SCAN_QC_STAT_KEYS = (
    "total_reads",
    "unique_mapped",
    "multimapped",
    "unmapped",
    "low_mapq_unique",
    "no_feature",
    "spliced_reads",
    "has_gene_body_qc",
    "no_feature_intronic_sense",
    "no_feature_intronic_antisense",
    "no_feature_exonic_antisense",
    "no_feature_intergenic",
    "gene_assigned_spliced",
    "gene_assigned_unspliced",
    "long_read_mode",
    "lr_te_filtered",
)


def extract_scan_qc_stats(stats):
    """Extract compact scalar QC fields from BamStats for caching and staging."""
    if not stats:
        return {}
    return {k: stats[k] for k in SCAN_QC_STAT_KEYS if k in stats}


def build_gene_body_spans(transcript_info):
    """Build per-gene genomic spans `(chrom, start, end, strand)` from transcript_info.

    Skips TE features (`feature_type == 'te'`). Passed once into Rust
    `ExonIntervalIndex.set_gene_bodies()` so `no_feature` alignments can be
    classified into non-TE intronic (sense/antisense) vs intergenic reads.
    """
    if not transcript_info:
        return []
    gene_bounds = {}
    for info in transcript_info.values():
        if info.get("feature_type") == "te":
            continue
        chrom = info.get("chr")
        strand = info.get("strand") or "+"
        start = info.get("start")
        end = info.get("end")
        if (
            not chrom
            or start is None
            or end is None
            or not math.isfinite(start)
            or not math.isfinite(end)
            or end < start
        ):
            continue
        s_i = int(start)
        e_i = int(end)
        key = (info.get("gene_id"), chrom, strand)
        prev = gene_bounds.get(key)
        if prev is None:
            gene_bounds[key] = [s_i, e_i]
        else:
            if s_i < prev[0]:
                prev[0] = s_i
            if e_i > prev[1]:
                prev[1] = e_i
    return [
        (chrom, b[0], b[1], strand) for (_, chrom, strand), b in gene_bounds.items()
    ]


def _merge_intervals(pairs):
    """Merge a list of (start, end) 1-based inclusive tuples into disjoint sorted arrays."""
    if not pairs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    pairs_sorted = sorted(pairs)
    ms = []
    me = []
    cur_s, cur_e = pairs_sorted[0]
    for s, e in pairs_sorted[1:]:
        if s <= cur_e + 1:
            if e > cur_e:
                cur_e = e
        else:
            ms.append(cur_s)
            me.append(cur_e)
            cur_s, cur_e = s, e
    ms.append(cur_s)
    me.append(cur_e)
    return np.asarray(ms, dtype=np.int64), np.asarray(me, dtype=np.int64)


def _overlaps_merged(starts, ends, q_starts, q_ends):
    """Vectorized overlap check against sorted disjoint intervals (1-based inclusive)."""
    n = len(q_starts)
    if n == 0 or len(starts) == 0:
        return np.zeros(n, dtype=bool)
    idx = np.searchsorted(starts, q_ends, side="right") - 1
    hit = np.zeros(n, dtype=bool)
    valid = idx >= 0
    hit[valid] = ends[idx[valid]] >= q_starts[valid]
    return hit


def classify_te_genomic_context(
    transcript_info, n_total, near_gene_bp=5000, exon_index=None
):
    """Classify every TE locus into a compact uint8 genomic-context array.

    Gene exons are read from `transcript_info[tid]["exons"]` when present (e.g.
    during `majec_precompute_annotations`), or extracted from Python
    `exon_index.bins` for existing `.pkl.gz` annotations that do not store per-
    transcript exon lists inside `transcript_info`.

    Codes:
        0 = gene (non-TE)
        1 = exonic_sense        (overlaps any gene exon on same strand)
        2 = exonic_antisense    (overlaps any gene exon on opposite strand only)
        3 = intronic_sense      (inside gene body on same strand, no exon overlap)
        4 = intronic_antisense  (inside gene body on opposite strand only)
        5 = near_gene_5kb       (within near_gene_bp of a gene body on either strand)
        6 = intergenic_gt5kb    (> near_gene_bp from any annotated gene)
    """
    ctx = np.zeros(n_total, dtype=np.uint8)
    if not transcript_info:
        return ctx

    exons_by_cs = defaultdict(list)
    genes_by_cs = defaultdict(list)
    te_by_cs = defaultdict(list)
    is_te_arr = np.zeros(n_total, dtype=bool)
    saw_info_exons = False

    for tid_int, info in transcript_info.items():
        if not (0 <= tid_int < n_total):
            continue
        chrom = info.get("chr")
        strand = info.get("strand") or "+"
        start = info.get("start")
        end = info.get("end")
        if (
            not chrom
            or start is None
            or end is None
            or not math.isfinite(start)
            or not math.isfinite(end)
            or end < start
        ):
            continue
        s_i = int(start)
        e_i = int(end)
        if info.get("feature_type") == "te":
            is_te_arr[tid_int] = True
            te_by_cs[(chrom, strand)].append((tid_int, s_i, e_i))
        else:
            genes_by_cs[(chrom, strand)].append((s_i, e_i))
            ex_list = info.get("exons")
            if ex_list:
                saw_info_exons = True
                for es, ee in ex_list:
                    if ee >= es:
                        exons_by_cs[(chrom, strand)].append((int(es), int(ee)))

    if not te_by_cs:
        return ctx

    if not saw_info_exons and exon_index is not None and hasattr(exon_index, "bins"):
        for (chrom, strand_val), bin_map in exon_index.bins.items():
            strand = strand_val if isinstance(strand_val, str) else chr(strand_val)
            seen = set()
            dst = exons_by_cs[(chrom, strand)]
            for intervals in bin_map.values():
                for es, ee, tx_int in intervals:
                    if 0 <= tx_int < n_total and not is_te_arr[tx_int]:
                        key = (es, ee)
                        if key not in seen:
                            seen.add(key)
                            dst.append(key)

    merged_exons = {k: _merge_intervals(v) for k, v in exons_by_cs.items()}
    merged_genes = {k: _merge_intervals(v) for k, v in genes_by_cs.items()}

    # Build strand-agnostic +-near_gene_bp padded gene envelopes per chromosome
    padded_by_chrom = defaultdict(list)
    for (chrom, _), (gs, ge) in merged_genes.items():
        for s_v, e_v in zip(gs.tolist(), ge.tolist()):
            padded_by_chrom[chrom].append(
                (max(1, s_v - near_gene_bp), e_v + near_gene_bp)
            )
    merged_near = {chrom: _merge_intervals(v) for chrom, v in padded_by_chrom.items()}

    empty = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64))
    for (chrom, strand), te_rows in te_by_cs.items():
        arr = np.asarray(te_rows, dtype=np.int64)
        tids = arr[:, 0]
        qs = arr[:, 1]
        qe = arr[:, 2]
        opp = "-" if strand == "+" else "+"

        es_s, ee_s = merged_exons.get((chrom, strand), empty)
        es_a, ee_a = merged_exons.get((chrom, opp), empty)
        gs_s, ge_s = merged_genes.get((chrom, strand), empty)
        gs_a, ge_a = merged_genes.get((chrom, opp), empty)
        ns, ne = merged_near.get(chrom, empty)

        c = np.full(len(tids), TE_CTX_INTERGENIC, dtype=np.uint8)
        m_near = _overlaps_merged(ns, ne, qs, qe)
        c[m_near] = TE_CTX_NEAR_GENE
        m_ia = _overlaps_merged(gs_a, ge_a, qs, qe)
        c[m_ia] = TE_CTX_INTRONIC_ANTISENSE
        m_is = _overlaps_merged(gs_s, ge_s, qs, qe)
        c[m_is] = TE_CTX_INTRONIC_SENSE
        m_ea = _overlaps_merged(es_a, ee_a, qs, qe)
        c[m_ea] = TE_CTX_EXONIC_ANTISENSE
        m_es = _overlaps_merged(es_s, ee_s, qs, qe)
        c[m_es] = TE_CTX_EXONIC_SENSE
        ctx[tids] = c

    return ctx


def _rmsk_class_from_agg_id(agg_id):
    """Parse RepeatMasker class from `name:family:class` (stripping trailing '?')."""
    s = str(agg_id)
    if ":" not in s:
        return None
    parts = s.split(":")
    raw = parts[-1].strip()
    if raw.endswith("?"):
        raw = raw[:-1]
    return raw or None


def _safe_div(num, den):
    if den is None or num is None or den <= 0:
        return np.nan
    return float(num) / float(den)


def _safe_pct(num, den):
    v = _safe_div(num, den)
    return v * 100.0 if not math.isnan(v) else np.nan


# Cohort coupling notice: minimum samples, correlation, leave-one-out floor, and the
# gene_spliced_frac correlation at or below which splicing corroborates a pre-mRNA
# reading. gene_spliced_frac is used rather than spliced_frac_non_te because the latter
# has intronic reads in its denominator and so falls whenever the driver rises.
MIN_COUPLING_SAMPLES = 6
COUPLING_MIN_R = 0.70
COUPLING_MIN_LOO_R = 0.50
SPLICE_CORROBORATION_MAX_R = -0.30

# gDNA notices. Calibrated on 40 SMARTer Stranded Pico libraries with an independent
# gene-desert gDNA estimate (0.4-73% of the library). Within that kit, intronic
# antisense/sense ranks with gDNA at Spearman 0.98, but its gDNA-free baseline differs
# between preps: 0.03-0.05 in Pico and mouse blood, 0.07-0.12 in tumour and cell-line
# libraries with no strand-balanced desert DNA. No gDNA-free library exceeded 0.125,
# so 0.20 is the floor that carries across preps; in the Pico set it flags libraries at
# about 20% gDNA or more. Milder contamination needs a strand-balanced desert estimate.
GDNA_MIN_ANTISENSE_TO_SENSE = 0.20
GDNA_MIN_INTRONIC_ANTISENSE_RATIO = 0.05
GDNA_MIN_INTERGENIC_RATIO = 0.15
GDNA_MIN_INTRONIC_READS = 50_000
# Canonical TE share following antisense/sense across samples is the strand-symmetric
# signature of gDNA: r +0.97 in the calibration cohort, against +0.14 in its gDNA-free
# libraries and -0.20 in pre-mRNA-driven tumours. When it holds and at least one sample
# reaches GDNA_MIN_ANTISENSE_TO_SENSE, the coupling notice reports gDNA instead of
# pre-mRNA. Below that amplitude the correlation alone cannot tell mild gDNA from
# antisense transcription that rises with TE derepression, so it is reported as such.
GDNA_COUPLING_MIN_R = 0.70
# ...and antisense/sense must actually vary: a 0.050-0.053 wobble can correlate with TE
# share by chance. 0.02 is about the spread among gDNA-free libraries of one prep.
COUPLING_MIN_ANTISENSE_SPAN = 0.02
# Strandedness mismatch: exon-antisense reads per gene read. Correctly stranded
# libraries sit at 0.01-0.03 and 71% gDNA reached 0.36; an unstranded library declared
# stranded gives about 1, a flipped one far more.
STRAND_MISMATCH_MIN_EXONIC_ANTISENSE_RATIO = 0.50
# Classified reads (gene + no-feature) a sample needs before that ratio is judged, so a
# failed or near-empty BAM cannot raise the alarm; any real or subsampled library clears it.
STRAND_MISMATCH_MIN_READS = 10_000


def _pearson_finite(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    xv = x[ok]
    yv = y[ok]
    if np.std(xv) == 0.0 or np.std(yv) == 0.0:
        return np.nan
    return float(np.corrcoef(xv, yv)[0, 1])


def _spearman_finite(x, y):
    x = pd.Series(np.asarray(x, dtype=np.float64))
    y = pd.Series(np.asarray(y, dtype=np.float64))
    ok = np.isfinite(x) & np.isfinite(y)
    return _pearson_finite(x[ok].rank(), y[ok].rank())


def _loo_min_pearson(x, y):
    """Smallest Pearson r after dropping any one sample (single-outlier robustness).

    NaN if any fold is undefined. A fold goes NaN when dropping one sample leaves a
    constant meter, meaning that sample alone made the correlation, which is exactly
    what this guards against, so it must fail the check rather than be skipped.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    vals = [_pearson_finite(np.delete(x, i), np.delete(y, i)) for i in range(len(x))]
    if not vals or any(math.isnan(v) for v in vals):
        return np.nan
    return min(vals)


def build_and_write_sample_qc(
    final_total_counts,
    final_aggregated_counts,
    sample_scan_stats,
    junction_totals_by_sample,
    te_context_codes,
    gene_map,
    te_map,
    strandedness,
    long_read,
    prefix,
):
    """Build `{prefix}_sample_qc.tsv`, log cohort QC notices, and return (df, warnings)."""
    samples = list(final_total_counts.columns)
    n_total = len(final_total_counts)
    count_mat = final_total_counts.to_numpy(dtype=np.float64, copy=False)

    # Identify gene vs TE locus indices (reuse precomputed _agg_plan when present)
    is_te = np.zeros(n_total, dtype=bool)
    te_loci = np.empty(0, dtype=np.int64)
    te_unique_aggs = None
    te_inv = None
    if te_map is not None and not te_map.empty:
        agg_plan = te_map.attrs.get("_agg_plan")
        if agg_plan is not None and agg_plan[0] == n_total and agg_plan[1] is not None:
            te_loci = agg_plan[1]
            te_inv = agg_plan[2]
            te_unique_aggs = agg_plan[3]
            is_te[te_loci] = True
        else:
            raw_ids = te_map["LocusID"].to_numpy(dtype=np.int64, copy=False)
            valid = (raw_ids >= 0) & (raw_ids < n_total)
            te_loci = raw_ids[valid]
            te_agg_ids = te_map["AggregateID"].to_numpy()[valid]
            is_te[te_loci] = True
            te_inv, uniques = pd.factorize(te_agg_ids, sort=True)
            te_unique_aggs = pd.Index(uniques)

    is_gene = ~is_te
    if gene_map is not None and not gene_map.empty:
        g_ids = gene_map["LocusID"].to_numpy(dtype=np.int64, copy=False)
        g_valid = g_ids[(g_ids >= 0) & (g_ids < n_total)]
        is_gene = np.zeros(n_total, dtype=bool)
        is_gene[g_valid] = True

    # Partition TE loci by RepeatMasker class
    has_te = len(te_loci) > 0
    is_canonical_te = np.zeros(n_total, dtype=bool)
    is_satellite = np.zeros(n_total, dtype=bool)
    is_struct_rna = np.zeros(n_total, dtype=bool)
    is_simple = np.zeros(n_total, dtype=bool)
    class_masks = {
        k: np.zeros(n_total, dtype=bool) for k in ("LINE", "SINE", "LTR", "DNA")
    }
    has_class_tags = False

    if has_te and te_unique_aggs is not None and te_inv is not None:
        # Map unique subfamily strings once (~1,200 entries instead of 4.7M)
        agg_cls = [_rmsk_class_from_agg_id(u) for u in te_unique_aggs]
        has_class_tags = any(c is not None for c in agg_cls)
        if has_class_tags:
            u_can = np.array([c in CANONICAL_TE_CLASSES for c in agg_cls], dtype=bool)
            u_sat = np.array([c in SATELLITE_CLASSES for c in agg_cls], dtype=bool)
            u_str = np.array([c in STRUCTURAL_RNA_CLASSES for c in agg_cls], dtype=bool)
            u_smp = np.array([c in SIMPLE_REPEAT_CLASSES for c in agg_cls], dtype=bool)
            is_canonical_te[te_loci] = u_can[te_inv]
            is_satellite[te_loci] = u_sat[te_inv]
            is_struct_rna[te_loci] = u_str[te_inv]
            is_simple[te_loci] = u_smp[te_inv]
            for cname in class_masks:
                u_m = np.array([c == cname for c in agg_cls], dtype=bool)
                class_masks[cname][te_loci] = u_m[te_inv]
        else:
            is_canonical_te[te_loci] = True

    # Precompute aggregated TE rows for top subfamily lookup
    te_agg_df = None
    if (
        has_te
        and final_aggregated_counts is not None
        and not final_aggregated_counts.empty
        and te_unique_aggs is not None
    ):
        present = final_aggregated_counts.index.intersection(te_unique_aggs)
        if len(present) > 0:
            te_agg_df = final_aggregated_counts.loc[present]

    # Per-sample sums across feature classes and contexts
    gene_sums = count_mat[is_gene].sum(axis=0)
    te_all_sums = count_mat[is_te].sum(axis=0) if has_te else np.zeros(len(samples))
    te_can_sums = (
        count_mat[is_canonical_te].sum(axis=0) if has_te else np.zeros(len(samples))
    )
    te_sat_sums = (
        count_mat[is_satellite].sum(axis=0) if has_te else np.zeros(len(samples))
    )
    te_str_sums = (
        count_mat[is_struct_rna].sum(axis=0) if has_te else np.zeros(len(samples))
    )
    te_smp_sums = count_mat[is_simple].sum(axis=0) if has_te else np.zeros(len(samples))
    cls_sums = {
        cname: (count_mat[mask].sum(axis=0) if has_te else np.zeros(len(samples)))
        for cname, mask in class_masks.items()
    }

    has_ctx = (
        has_te
        and te_context_codes is not None
        and len(te_context_codes) == n_total
        and np.any(te_context_codes > 0)
    )
    ctx_sums = {}
    if has_ctx:
        for code, name in TE_CTX_NAMES.items():
            if code == TE_CTX_GENE:
                continue
            m = is_canonical_te & (te_context_codes == code)
            ctx_sums[name] = count_mat[m].sum(axis=0)

    is_stranded_run = int(strandedness) in (1, 2)
    rows = []
    for i, sname in enumerate(samples):
        st = (sample_scan_stats or {}).get(sname) or {}
        g_frags = float(gene_sums[i])
        te_all = float(te_all_sums[i])
        te_can = float(te_can_sums[i])
        tot_assigned = g_frags + te_all

        gene_can = g_frags + te_can

        # BAM-level meters from the class counters, never the scanner's own
        # `no_feature`. Short reads: primary alignments only, while `no_feature` also
        # counts secondaries. Long reads: one count per read, and the classes sum to
        # `no_feature` exactly (both count reads left without an annotated survivor).
        # The gene counters share each mode's unit, so the ratios are consistent.
        tot_reads = st.get("total_reads")
        has_gb = bool(st.get("has_gene_body_qc", False))
        g_spl = st.get("gene_assigned_spliced")
        g_unspl = st.get("gene_assigned_unspliced")
        g_aln = (
            (g_spl + g_unspl) if (g_spl is not None and g_unspl is not None) else None
        )
        nf_is = st.get("no_feature_intronic_sense") if has_gb else None
        nf_ia = st.get("no_feature_intronic_antisense") if has_gb else None
        nf_ea = st.get("no_feature_exonic_antisense") if has_gb else None
        nf_ig = st.get("no_feature_intergenic") if has_gb else None
        # Scans from before the exon/intron antisense split folded exon-antisense
        # reads into intronic antisense: their total is still right, the split is not.
        antisense_split = is_stranded_run and nf_ia is not None and nf_ea is not None
        nf_total = (
            nf_is + nf_ia + (nf_ea or 0) + nf_ig
            if None not in (nf_is, nf_ia, nf_ig)
            else None
        )

        junc_total = (junction_totals_by_sample or {}).get(sname)

        # Top RepeatMasker subfamily driver
        top_subfam = ""
        top_subfam_share = np.nan
        if te_agg_df is not None and sname in te_agg_df.columns and te_all > 0:
            col = te_agg_df[sname]
            if len(col) > 0:
                top_idx = col.idxmax()
                top_val = float(col.loc[top_idx])
                if top_val > 0:
                    top_subfam = str(top_idx)
                    top_subfam_share = top_val / te_all * 100.0

        row = {
            "sample": sname,
            "mode": "long_read" if long_read else "short_read",
            "strandedness": int(strandedness),
            "total_assigned_frags": round(tot_assigned, 2),
            "gene_frags": round(g_frags, 2),
            "te_frags_all": round(te_all, 2),
            "te_frags_canonical": round(te_can, 2),
            # --- Scan counts (primary alignments; mates count separately) ---
            "n_primary_reads": tot_reads,
            "n_gene_assigned": g_aln,
            "n_no_feature": nf_total,
            # --- TE-free splicing / pre-mRNA meters ---
            "spliced_frac_non_te": _safe_div(
                g_spl,
                (g_aln + nf_is) if (g_aln is not None and nf_is is not None) else None,
            ),
            "gene_spliced_frac": _safe_div(g_spl, g_aln),
            "intronic_non_te_sense_ratio": _safe_div(nf_is, g_aln),
            "junctions_per_gene_frag": _safe_div(junc_total, g_frags),
            "no_feature_pct": _safe_pct(nf_total, tot_reads),
            "no_feature_to_gene_ratio": _safe_div(nf_total, g_aln),
            # --- Strand / gDNA meters (stranded runs only) ---
            "intronic_antisense_ratio": (
                _safe_div(nf_ia, g_aln) if antisense_split else np.nan
            ),
            "exonic_antisense_ratio": (
                _safe_div(nf_ea, g_aln) if antisense_split else np.nan
            ),
            "intronic_antisense_to_sense": (
                _safe_div(nf_ia, nf_is) if antisense_split else np.nan
            ),
            "intergenic_non_te_ratio": _safe_div(nf_ig, g_aln),
            # --- Repeat burden & RepeatMasker class breakdown ---
            # te_pct_all: % of all assigned counts. Canonical TE and per-class shares:
            # % of gene + canonical TE. Satellite / structural RNA / simple: % of all.
            "te_pct_all": _safe_pct(te_all, tot_assigned),
            "te_pct_canonical": _safe_pct(te_can, gene_can),
            "te_pct_satellite": _safe_pct(float(te_sat_sums[i]), tot_assigned),
            "rmsk_structural_rna_pct": _safe_pct(float(te_str_sums[i]), tot_assigned),
            "rmsk_simple_low_pct": _safe_pct(float(te_smp_sums[i]), tot_assigned),
            "te_pct_LINE": _safe_pct(float(cls_sums["LINE"][i]), gene_can),
            "te_pct_SINE": _safe_pct(float(cls_sums["SINE"][i]), gene_can),
            "te_pct_LTR": _safe_pct(float(cls_sums["LTR"][i]), gene_can),
            "te_pct_DNA": _safe_pct(float(cls_sums["DNA"][i]), gene_can),
            "top_rmsk_subfamily": top_subfam,
            "top_rmsk_share_of_repeats_pct": top_subfam_share,
        }

        # --- Genomic-context shares of canonical TE counts ---
        if has_ctx:
            c_es = float(ctx_sums["exonic_sense"][i])
            c_ea = float(ctx_sums["exonic_antisense"][i])
            c_is = float(ctx_sums["intronic_sense"][i])
            c_ia = float(ctx_sums["intronic_antisense"][i])
            c_ng = float(ctx_sums["near_gene_5kb"][i])
            c_ig = float(ctx_sums["intergenic_gt5kb"][i])
            row.update(
                {
                    "te_ctx_exonic_sense_pct": _safe_pct(c_es, te_can),
                    "te_ctx_exonic_antisense_pct": _safe_pct(c_ea, te_can),
                    "te_ctx_intronic_sense_pct": _safe_pct(c_is, te_can),
                    "te_ctx_intronic_antisense_pct": _safe_pct(c_ia, te_can),
                    "te_ctx_near_gene_pct": _safe_pct(c_ng, te_can),
                    "te_ctx_intergenic_pct": _safe_pct(c_ig, te_can),
                    "te_intergenic_pct_of_lib": _safe_pct(c_ig, gene_can),
                    "intergenic_to_intronic_te_ratio": _safe_div(c_ig, c_is),
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    out_path = f"{prefix}_sample_qc.tsv"
    df.to_csv(out_path, sep="\t", index=False, float_format="%.5f", na_rep="NA")
    logging.info(f"Sample QC summary saved to: {out_path} ({len(df)} samples)")

    warnings_list = cohort_qc_warnings(df, strandedness, long_read, out_path)
    return df, warnings_list, out_path


def _col(df, name):
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)


def _te_coupling_notice(df, is_stranded_run, long_read, out_path):
    """Canonical TE share tracking a TE-free library meter across samples.

    gDNA is tested first (stranded short reads only): TE share following intronic
    antisense/sense is the strand-symmetric gDNA signature, reported as gDNA when some
    sample reaches the gDNA amplitude floor. Otherwise, TE share following non-TE
    intronic-sense reads is reported as pre-mRNA, corroborated or not by
    gene_spliced_frac. Each test needs MIN_COUPLING_SAMPLES and a leave-one-out floor,
    so one sample cannot carry it, and runs on the samples that have both values, so a
    cohort mixing fresh scans with old caches (no scan meters) is judged on its TE
    range over those samples only.
    """
    te = _col(df, "te_pct_canonical")
    ok = np.isfinite(te)
    if ok.sum() < MIN_COUPLING_SAMPLES:
        return None

    def coupling(meter):
        y = _col(df, meter)
        m = ok & np.isfinite(y)
        n = int(m.sum())
        if n < MIN_COUPLING_SAMPLES:
            return None
        x, yy = te[m], y[m]
        te_min, te_max = float(np.min(x)), float(np.max(x))
        te_ratio = (te_max / te_min) if te_min > 0 else float("inf")
        if not (te_max - te_min >= 1.5 or te_ratio >= 1.25):
            return None
        r = _pearson_finite(x, yy)
        loo = _loo_min_pearson(x, yy)
        rho = _spearman_finite(x, yy)
        rho_txt = "n/a" if math.isnan(rho) else f"{rho:+.3f}"
        return {
            "mask": m,
            "y": yy,
            "passes_loo": loo >= COUPLING_MIN_LOO_R,
            "r": r,
            "te_txt": f"canonical TE share ({te_min:.1f}%–{te_max:.1f}%)",
            "txt": f"r={r:+.3f}, Spearman {rho_txt}, leave-one-out min r={loo:+.3f}",
            "fields": {
                "n_samples": n,
                "pearson_r": round(r, 4),
                "spearman_rho": None if math.isnan(rho) else round(rho, 4),
                "loo_min_r": round(loo, 4),
                "te_pct_canonical_range": [round(te_min, 2), round(te_max, 2)],
            },
        }

    # NaN r or NaN leave-one-out fail these comparisons, so they never pass.
    low_amp = None
    if is_stranded_run and not long_read:
        c = coupling("intronic_antisense_to_sense")
        if (
            c is not None
            and c["r"] >= GDNA_COUPLING_MIN_R
            and c["passes_loo"]
            and float(np.ptp(c["y"])) >= COUPLING_MIN_ANTISENSE_SPAN
        ):
            a2s_max = float(np.max(c["y"]))
            if a2s_max >= GDNA_MIN_ANTISENSE_TO_SENSE:
                msg = (
                    f"Across {c['fields']['n_samples']} samples, {c['te_txt']} tracks "
                    f"the intronic antisense/sense ratio ({c['txt']}; up to "
                    f"{a2s_max:.2f}), the strand-symmetric signature of genomic DNA. TE "
                    f"burden differences here are likely gDNA carryover, not pre-mRNA or "
                    f"TE derepression; see the per-sample gDNA meters in {out_path}."
                )
                return {
                    "code": "gdna_te_coupling",
                    "metric": "intronic_antisense_to_sense",
                    **c["fields"],
                    "antisense_to_sense_max": round(a2s_max, 4),
                    "message": msg,
                }
            low_amp = (c, a2s_max)

    low_amp_txt = ""
    if low_amp is not None:
        c, a2s_max = low_amp
        # Shared by the standalone notice and the caveat on the pre-mRNA notice
        low_amp_tail = (
            f"no sample reaches the gDNA level of {GDNA_MIN_ANTISENSE_TO_SENSE:.2f} "
            f"(max {a2s_max:.3f}): mild gDNA and antisense transcription rising with TE "
            f"derepression both fit, and these meters cannot tell them apart."
        )
        low_amp_txt = (
            f"TE share also tracks the intronic antisense/sense ratio "
            f"(r={c['r']:+.3f}), but " + low_amp_tail
        )

    c = coupling("intronic_non_te_sense_ratio")
    if c is None or not (c["r"] >= COUPLING_MIN_R and c["passes_loo"]):
        if low_amp is None:
            return None
        c, a2s_max = low_amp
        return {
            "code": "te_antisense_coupling",
            "metric": "intronic_antisense_to_sense",
            **c["fields"],
            "antisense_to_sense_max": round(a2s_max, 4),
            "message": (
                f"Across {c['fields']['n_samples']} samples, {c['te_txt']} tracks the "
                f"intronic antisense/sense ratio ({c['txt']}), but "
                + low_amp_tail
                + f" See {out_path} before interpreting global TE shifts."
            ),
        }
    r_spl = _pearson_finite(te[c["mask"]], _col(df, "gene_spliced_frac")[c["mask"]])
    corroborated = (not math.isnan(r_spl)) and r_spl <= SPLICE_CORROBORATION_MAX_R
    spl_txt = "n/a" if math.isnan(r_spl) else f"{r_spl:+.3f}"
    head = (
        f"Across {c['fields']['n_samples']} samples, {c['te_txt']} tracks non-TE "
        f"intronic reads ({c['txt']})"
    )
    if corroborated:
        msg = (
            f"{head}, and the spliced fraction of gene reads falls as it rises "
            f"(r={spl_txt}). Global TE burden may reflect pre-mRNA / unspliced RNA rather "
            f"than TE derepression; check within-group coupling and intergenic TEs in "
            f"{out_path} before interpreting global TE shifts."
        )
    else:
        msg = (
            f"{head}, but the spliced fraction of gene reads does not fall with it "
            f"(r={spl_txt}), so the shared driver may be library composition rather than "
            f"pre-mRNA; inspect {out_path} before interpreting global TE shifts."
        )
    if low_amp_txt:
        msg += " " + low_amp_txt
    if not is_stranded_run:
        msg += (
            " The run is unstranded, so genomic DNA, which also adds intronic reads, "
            "cannot be ruled out."
        )
    return {
        "code": "pre_mrna_te_coupling",
        "metric": "intronic_non_te_sense_ratio",
        **c["fields"],
        "gene_spliced_frac_r": None if math.isnan(r_spl) else round(r_spl, 4),
        "splice_corroborated": bool(corroborated),
        "message": msg,
    }


def _structural_rna_notice(df):
    """Structural RNAs (srpRNA/rRNA/tRNA/snRNA/scRNA) taking over the repeat counts."""
    share = _col(df, "rmsk_structural_rna_pct") / np.where(
        _col(df, "te_pct_all") > 0, _col(df, "te_pct_all"), np.nan
    )
    share = pd.Series(share * 100.0, index=df.index)
    high = share[share >= 25.0]
    if high.empty:
        return None
    max_pct = float(high.max())
    top_sub = df.loc[high.idxmax(), "top_rmsk_subfamily"]
    msg = (
        f"Non-TE structural RNAs (srpRNA/rRNA/tRNA/snRNA/scRNA) account for >=25% of "
        f"total RepeatMasker counts in {len(high)}/{len(df)} samples (up to "
        f"{max_pct:.1f}%; top subfamily: {top_sub}). Use te_pct_canonical / exclude "
        f"structural-RNA classes when computing TE denominators."
    )
    return {
        "code": "structural_rna_rmsk_dominance",
        "n_samples_flagged": int(len(high)),
        "max_pct_of_repeats": round(max_pct, 2),
        "top_subfamily": str(top_sub),
        "message": msg,
    }


def _gdna_notice(df):
    """Per-sample heavy gDNA (or strandedness mismatch), stranded short reads only.

    gDNA puts reads on both strands inside introns and between genes, so the evidence
    is antisense-INTRONIC and intergenic reads; exon-antisense reads are left out (strand
    leak from abundant mRNA and antisense transcription put them there without gDNA).
    """
    ia_r = _col(df, "intronic_antisense_ratio")
    a2s = _col(df, "intronic_antisense_to_sense")
    ig_r = _col(df, "intergenic_non_te_ratio")
    n_intronic = _col(df, "n_gene_assigned") * (
        _col(df, "intronic_non_te_sense_ratio") + ia_r
    )
    with np.errstate(invalid="ignore"):
        hit = (
            (n_intronic >= GDNA_MIN_INTRONIC_READS)
            & (ia_r >= GDNA_MIN_INTRONIC_ANTISENSE_RATIO)
            & (a2s >= GDNA_MIN_ANTISENSE_TO_SENSE)
            & (ig_r >= GDNA_MIN_INTERGENIC_RATIO)
        )
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return None
    samples = [str(df["sample"].iloc[i]) for i in idx]
    preview = ", ".join(
        f"{samples[k]} (as/s={a2s[i]:.2f}, intronic antisense/gene={ia_r[i]:.3f}, "
        f"intergenic/gene={ig_r[i]:.2f})"
        for k, i in enumerate(idx[:5])
    )
    msg = (
        f"{len(idx)}/{len(df)} sample(s) show strand-symmetric intronic and intergenic "
        f"reads ({preview}), consistent with heavy gDNA carryover or a strandedness "
        f"mismatch. The thresholds are set to hold across library preps: in calibration "
        f"they flagged libraries at about 20% gDNA or more, and milder contamination is "
        f"not detected."
    )
    return {
        "code": "potential_gdna_or_strand_mismatch",
        "n_samples_flagged": int(len(idx)),
        "samples": samples,
        "message": msg,
    }


def _strandedness_mismatch_notice(df):
    """Samples with more exon-antisense reads than a correctly stranded library allows.

    A flipped or unstranded library run with the wrong --strandedness sends most mRNA
    reads antisense to their own exons, where they find no feature.
    """
    ea_r = _col(df, "exonic_antisense_ratio")
    n_reads = _col(df, "n_gene_assigned") + _col(df, "n_no_feature")
    with np.errstate(invalid="ignore"):
        hit = (ea_r >= STRAND_MISMATCH_MIN_EXONIC_ANTISENSE_RATIO) & (
            n_reads >= STRAND_MISMATCH_MIN_READS
        )
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return None
    samples = [str(df["sample"].iloc[i]) for i in idx]
    preview = ", ".join(f"{samples[k]} ({ea_r[i]:.2f})" for k, i in enumerate(idx[:5]))
    msg = (
        f"{len(idx)}/{len(df)} sample(s) have at least "
        f"{STRAND_MISMATCH_MIN_EXONIC_ANTISENSE_RATIO:.2f} exon-antisense reads per gene "
        f"read ({preview}); correctly stranded libraries sit near 0.02. Check "
        f"--strandedness: a flipped library gives far more than 1, an unstranded one "
        f"about 1. Near-total gDNA also approaches 1, but then the gDNA meters are "
        f"extreme too. Counts from a mismatched run are not usable."
    )
    return {
        "code": "possible_strandedness_mismatch",
        "n_samples_flagged": int(len(idx)),
        "samples": samples,
        "message": msg,
    }


def cohort_qc_warnings(df, strandedness, long_read, out_path, log=True):
    """Cohort-level QC notices from a sample-QC table (the TSV this module writes).

    Needs only the table, so notices can be re-evaluated from a saved
    `{prefix}_sample_qc.tsv`. Each notice is logged (when `log=True`) and returned
    as a dict with a `code` and a `message`. The gDNA notice and the gDNA reading of TE
    coupling are skipped for long reads: MAJEC cannot tell direct RNA (which cannot
    contain gDNA) from cDNA, and SHP77 direct RNA had antisense/sense far above any
    short-read baseline without gDNA.
    """
    is_stranded_run = int(strandedness) in (1, 2)
    has_te = bool(np.nansum(_col(df, "te_pct_all")) > 0)
    notices = []
    if has_te:
        notices.append(_te_coupling_notice(df, is_stranded_run, long_read, out_path))
        notices.append(_structural_rna_notice(df))
    if is_stranded_run:
        notices.append(_strandedness_mismatch_notice(df))
    if is_stranded_run and not long_read:
        notices.append(_gdna_notice(df))
    notices = [n for n in notices if n]
    if log:
        for n in notices:
            logging.warning(f"[Sample QC] {n['message']}")
    return notices
