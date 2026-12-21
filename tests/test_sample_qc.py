"""Unit tests for sample-level pre-mRNA / gDNA / TE genomic-context QC."""

import numpy as np
import pandas as pd
import pytest

from majec.eqc_builder import ExonIntervalIndex
from majec.pipeline import write_te_locus_coordinates
from majec.sample_qc import (
    _loo_min_pearson,
    TE_CTX_EXONIC_ANTISENSE,
    TE_CTX_EXONIC_SENSE,
    TE_CTX_GENE,
    TE_CTX_INTERGENIC,
    TE_CTX_INTRONIC_ANTISENSE,
    TE_CTX_INTRONIC_SENSE,
    TE_CTX_NEAR_GENE,
    build_and_write_sample_qc,
    cohort_qc_warnings,
    build_gene_body_spans,
    classify_te_genomic_context,
)


def _make_bam(path, records, sort_order="coordinate"):
    pysam = pytest.importorskip("pysam")
    header = {
        "HD": {"VN": "1.6", "SO": sort_order},
        "SQ": [
            {"SN": "chr1", "LN": 100_000},
            {"SN": "chrUn", "LN": 50_000},
        ],
    }
    chrom_map = {"chr1": 0, "chrUn": 1}
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for rec in records:
            a = pysam.AlignedSegment(out.header)
            a.query_name = rec["name"]
            a.flag = rec.get("flag", 0)
            a.reference_id = chrom_map[rec.get("chrom", "chr1")]
            a.reference_start = rec["pos"] - 1
            a.mapping_quality = rec.get("mapq", 60)
            a.cigarstring = rec["cigar"]
            qlen = sum(length for op, length in a.cigartuples if op in (0, 1, 4, 7, 8))
            a.query_sequence = "A" * max(1, qlen)
            a.query_qualities = pysam.qualitystring_to_array("I" * max(1, qlen))
            for k, v in rec.get("tags", {}).items():
                a.set_tag(k, v)
            out.write(a)
    return str(path)


def _make_rust_qc_annotation():
    majec_core = pytest.importorskip("majec_core")
    # tx 0: geneA (+) exons (1000..1200), (1500..1700), (2000..2200) -> body 1000..2200
    # tx 1: geneB (-) exons (5000..5200), (5500..5700) -> body 5000..5700
    # tx 2: TE (+) inside geneA intron 1 (1300..1400)
    exon_records = [
        (0, "chr1", 1000, 1200, "+"),
        (0, "chr1", 1500, 1700, "+"),
        (0, "chr1", 2000, 2200, "+"),
        (1, "chr1", 5000, 5200, "-"),
        (1, "chr1", 5500, 5700, "-"),
        (2, "chr1", 1300, 1400, "+"),
    ]
    idx = majec_core.ExonIntervalIndex.from_annotation(exon_records)
    idx_plain = majec_core.ExonIntervalIndex.from_annotation(exon_records)
    transcript_info = {
        0: {
            "feature_type": "gene",
            "gene_id": "G1",
            "chr": "chr1",
            "start": 1000,
            "end": 2200,
            "strand": "+",
        },
        1: {
            "feature_type": "gene",
            "gene_id": "G2",
            "chr": "chr1",
            "start": 5000,
            "end": 5700,
            "strand": "-",
        },
        2: {
            "feature_type": "te",
            "gene_id": "TE1",
            "chr": "chr1",
            "start": 1300,
            "end": 1400,
            "strand": "+",
        },
    }
    te_mask = np.array([0, 0, 1], dtype=np.uint8)
    gene_bodies = build_gene_body_spans(transcript_info)
    assert len(gene_bodies) == 2
    # The TE mask keeps TE 1300..1400 out of the gene-exon spans.
    idx.set_gene_bodies(gene_bodies, te_feature_mask=te_mask)
    assert idx.has_gene_bodies is True
    assert idx_plain.has_gene_bodies is False

    junc_unstr = {
        "chr1:1200-1500": [0],
        "chr1:1700-2000": [0],
        "chr1:5200-5500": [1],
    }
    return idx, idx_plain, junc_unstr, te_mask, gene_bodies, exon_records


def test_rust_gene_body_qc_short_read_and_zero_count_drift(tmp_path):
    majec_core = pytest.importorskip("majec_core")
    idx, idx_plain, junc_unstr, te_mask, gene_bodies, exon_records = (
        _make_rust_qc_annotation()
    )

    # Strandedness=1 (forward): flag 0 => '+', flag 16 => '-'
    records = [
        # Spliced geneA read: 1101..1200 (100M) + 299N -> 1500..1599 (100M)
        {
            "name": "r_gene_spliced",
            "pos": 1101,
            "cigar": "100M299N100M",
            "flag": 0,
            "tags": {"NH": 1},
        },
        # Unspliced geneA exonic read
        {
            "name": "r_gene_unspliced",
            "pos": 1020,
            "cigar": "100M",
            "flag": 0,
            "tags": {"NH": 1},
        },
        # TE-only read inside geneA intron 1 (must NOT increment gene_assigned_*)
        {
            "name": "r_te_only",
            "pos": 1310,
            "cigar": "80M",
            "flag": 0,
            "tags": {"NH": 1},
        },
        # Non-TE sense intronic read in geneA intron 2 (1750..1849, '+')
        {
            "name": "r_intron_sense",
            "pos": 1750,
            "cigar": "100M",
            "flag": 0,
            "tags": {"NH": 1},
        },
        # Non-TE antisense intronic read in geneA intron 2 (1750..1849, '-')
        {
            "name": "r_intron_antisense",
            "pos": 1750,
            "cigar": "100M",
            "flag": 16,
            "tags": {"NH": 1},
        },
        # Antisense to geneA exon 1 (1020..1119, '-'): exon-antisense, not intronic
        {
            "name": "r_exon_antisense",
            "pos": 1020,
            "cigar": "100M",
            "flag": 16,
            "tags": {"NH": 1},
        },
        # Antisense to the intronic TE (1310..1389, '-'): the mask keeps the TE out of
        # the gene-exon spans, so this is intronic antisense
        {
            "name": "r_te_antisense",
            "pos": 1310,
            "cigar": "80M",
            "flag": 16,
            "tags": {"NH": 1},
        },
        # Intergenic read on annotated chrom
        {
            "name": "r_intergenic_chr1",
            "pos": 20000,
            "cigar": "100M",
            "flag": 0,
            "tags": {"NH": 1},
        },
        # Read on unannotated contig -> intergenic
        {
            "name": "r_intergenic_unann",
            "chrom": "chrUn",
            "pos": 100,
            "cigar": "100M",
            "flag": 0,
            "tags": {"NH": 1},
        },
    ]
    bam = _make_bam(tmp_path / "sr_qc.bam", records)

    res = majec_core.process_bam(
        bam,
        idx,
        junc_unstr,
        strandedness=1,
        paired_end=False,
        te_feature_mask=te_mask,
    )
    res_plain = majec_core.process_bam(
        bam,
        idx_plain,
        junc_unstr,
        strandedness=1,
        paired_end=False,
    )

    # Zero drift on quantification outputs
    assert res["unique_eqc"] == res_plain["unique_eqc"]
    assert res["unique_counts"] == res_plain["unique_counts"]
    assert res["multi_eqc"] == res_plain["multi_eqc"]
    assert res["junction_counts"] == res_plain["junction_counts"]

    st = res["stats"]
    assert st["has_gene_body_qc"] is True
    assert st["gene_assigned_spliced"] == 1
    assert st["gene_assigned_unspliced"] == 1
    assert st["no_feature_intronic_sense"] == 1
    assert st["no_feature_intronic_antisense"] == 2
    assert st["no_feature_exonic_antisense"] == 1
    assert st["no_feature_intergenic"] == 2
    assert st["no_feature"] == 6

    # Unstranded mode merges both intronic strands into no_feature_intronic_sense
    res_unstr = majec_core.process_bam(
        bam,
        idx,
        junc_unstr,
        strandedness=0,
        paired_end=False,
        te_feature_mask=te_mask,
    )
    stu = res_unstr["stats"]
    assert stu["no_feature_intronic_sense"] == 2
    assert stu["no_feature_intronic_antisense"] == 0
    assert stu["no_feature_exonic_antisense"] == 0
    assert stu["no_feature_intergenic"] == 2

    # Without a TE mask every indexed feature is a gene exon, so the read antisense
    # to the intronic TE moves from intronic antisense to exonic antisense.
    idx_nomask = majec_core.ExonIntervalIndex.from_annotation(exon_records)
    idx_nomask.set_gene_bodies(gene_bodies)
    st_nm = majec_core.process_bam(
        bam,
        idx_nomask,
        junc_unstr,
        strandedness=1,
        paired_end=False,
        te_feature_mask=te_mask,
    )["stats"]
    assert st_nm["no_feature_intronic_antisense"] == 1
    assert st_nm["no_feature_exonic_antisense"] == 2


def test_rust_gene_body_qc_long_read_and_zero_count_drift(tmp_path):
    majec_core = pytest.importorskip("majec_core")
    idx, idx_plain, junc_unstr, te_mask, gene_bodies, exon_records = (
        _make_rust_qc_annotation()
    )

    records = [
        # Spliced geneA long read
        {
            "name": "lr_gene_spl",
            "pos": 1000,
            "cigar": "201M299N201M",
            "flag": 0,
            "tags": {"AS": 400, "ts": "+"},
        },
        # Unspliced exonic geneA read
        {
            "name": "lr_gene_unspl",
            "pos": 1000,
            "cigar": "180M",
            "flag": 0,
            "tags": {"AS": 300, "ts": "+"},
        },
        # Autonomous TE read (>25% overlap with TE 1300..1400)
        {
            "name": "lr_te",
            "pos": 1300,
            "cigar": "101M",
            "flag": 0,
            "tags": {"AS": 200},
        },
        # Intronic read over TE 1300..1400: 1220..1479 has 101 of 260 bp in the TE
        # (38.8% >= 0.25), so the TE filter keeps it as a TE read (not no_feature).
        {
            "name": "lr_intronic_grazing_te",
            "pos": 1220,
            "cigar": "260M",
            "flag": 0,
            "tags": {"AS": 250},
        },
        # Antisense to geneA exon 1: exon-antisense
        {
            "name": "lr_exon_as",
            "pos": 1000,
            "cigar": "180M",
            "flag": 16,
            "tags": {"AS": 300},
        },
        # Pure antisense intronic read in geneA intron 2
        {
            "name": "lr_intron_as",
            "pos": 1750,
            "cigar": "150M",
            "flag": 16,
            "tags": {"AS": 200},
        },
        # Intergenic long read
        {
            "name": "lr_intergenic",
            "pos": 30000,
            "cigar": "500M",
            "flag": 0,
            "tags": {"AS": 500},
        },
    ]
    bam = _make_bam(tmp_path / "lr_qc.bam", records)

    res = majec_core.process_bam_long_read(
        bam,
        idx,
        junc_unstr,
        strandedness=1,
        lr_te_min_frac=0.25,
        te_feature_mask=te_mask,
    )
    res_plain = majec_core.process_bam_long_read(
        bam,
        idx_plain,
        junc_unstr,
        strandedness=1,
        lr_te_min_frac=0.25,
        te_feature_mask=te_mask,
    )

    # Zero drift on LR quantification
    assert res["unique_eqc"] == res_plain["unique_eqc"]
    assert res["unique_counts"] == res_plain["unique_counts"]
    assert res["multi_eqc"] == res_plain["multi_eqc"]
    assert res["junction_counts"] == res_plain["junction_counts"]

    st = res["stats"]
    assert st["has_gene_body_qc"] is True
    assert st["gene_assigned_spliced"] == 1
    assert st["gene_assigned_unspliced"] == 1
    assert st["no_feature_intronic_sense"] == 0  # the TE read above stays a TE read
    assert st["no_feature_intronic_antisense"] == 1
    assert st["no_feature_exonic_antisense"] == 1
    assert st["no_feature_intergenic"] == 1
    # Long-read classes are per read and partition the scanner's own no_feature
    assert st["no_feature"] == 3

    # A read the TE filter empties is classified by the gene-body index:
    # 1220..1489 has 101 of 270 bp in the TE (37.4%), filtered at 0.50 -> intronic sense.
    bam2 = _make_bam(
        tmp_path / "lr_qc_graze.bam",
        [
            {
                "name": "lr_graze_filtered",
                "pos": 1220,
                "cigar": "270M",
                "flag": 0,
                "tags": {"AS": 250},
            }
        ],
    )
    res_filt = majec_core.process_bam_long_read(
        bam2,
        idx,
        junc_unstr,
        strandedness=1,
        lr_te_min_frac=0.50,
        te_feature_mask=te_mask,
    )
    assert res_filt["stats"]["lr_te_filtered"] == 1
    assert res_filt["stats"]["no_feature_intronic_sense"] == 1


def _gap_records(extra_tags):
    # Spliced reads with no exon overlap whose N gap steps over annotation:
    #  - '-' read 1720..1769 + 480N + 2250..2299: the gap covers geneA (+) exon 3
    #    (2000..2200); the blocks touch geneA's intron 2 only -> intronic antisense.
    #  - '+' read 800..849 + 1450N + 2300..2349: the gap covers all of geneA (+); the
    #    blocks touch no gene body -> intergenic.
    return [
        {
            "name": "gap_over_exon",
            "pos": 1720,
            "cigar": "50M480N50M",
            "flag": 16,
            "tags": dict(extra_tags),
        },
        {
            "name": "gap_over_gene",
            "pos": 800,
            "cigar": "50M1450N50M",
            "flag": 0,
            "tags": dict(extra_tags),
        },
    ]


def test_rust_no_feature_classes_use_aligned_blocks(tmp_path):
    majec_core = pytest.importorskip("majec_core")
    idx, _, junc_unstr, te_mask, _, _ = _make_rust_qc_annotation()
    expected = {
        "no_feature_intronic_sense": 0,
        "no_feature_intronic_antisense": 1,
        "no_feature_exonic_antisense": 0,
        "no_feature_intergenic": 1,
    }
    sr = majec_core.process_bam(
        _make_bam(tmp_path / "gap_sr.bam", _gap_records({"NH": 1})),
        idx,
        junc_unstr,
        strandedness=1,
        paired_end=False,
        te_feature_mask=te_mask,
    )["stats"]
    lr = majec_core.process_bam_long_read(
        _make_bam(tmp_path / "gap_lr.bam", _gap_records({"AS": 100})),
        idx,
        junc_unstr,
        strandedness=1,
        te_feature_mask=te_mask,
    )["stats"]
    for st in (sr, lr):
        assert {k: st[k] for k in expected} == expected


def test_rust_long_read_unstranded_ignores_ts_hint_for_qc_classes(tmp_path):
    majec_core = pytest.importorskip("majec_core")
    idx, _, junc_unstr, te_mask, _, _ = _make_rust_qc_annotation()
    # Both reads sit in geneA (+) intron 2. ts:A '-' on a forward read says the
    # transcript is on '-', antisense to geneA: the hint steers feature lookup, but an
    # unstranded run must not split intronic reads by it.
    bam = _make_bam(
        tmp_path / "ts_unstr.bam",
        [
            {
                "name": "intron_ts_minus",
                "pos": 1750,
                "cigar": "100M",
                "flag": 0,
                "tags": {"AS": 200, "ts": "-"},
            },
            {
                "name": "intron_no_ts",
                "pos": 1760,
                "cigar": "100M",
                "flag": 0,
                "tags": {"AS": 200},
            },
        ],
    )
    st = majec_core.process_bam_long_read(
        bam, idx, junc_unstr, strandedness=0, te_feature_mask=te_mask
    )["stats"]
    assert st["lr_ts_strand_used"] == 1
    assert st["no_feature_intronic_sense"] == 2
    assert st["no_feature_intronic_antisense"] == 0
    assert st["no_feature_exonic_antisense"] == 0


def test_rust_long_read_qc_counts_reads_not_primary_records(tmp_path):
    majec_core = pytest.importorskip("majec_core")
    idx, _, junc_unstr, te_mask, _, _ = _make_rust_qc_annotation()
    bam = _make_bam(
        tmp_path / "lr_rescue.bam",
        [
            # Rescued: primary intergenic, equally good secondary on geneA exon 1.
            # MAJEC counts the read for geneA, so the QC counts a gene read.
            {
                "name": "rescued",
                "pos": 1000,
                "cigar": "180M",
                "flag": 256,
                "tags": {"AS": 300},
            },
            {
                "name": "rescued",
                "pos": 30000,
                "cigar": "180M",
                "flag": 0,
                "tags": {"AS": 300},
            },
            # Demoted: primary on geneA exon 1 fails the AS ratio against a secondary
            # in geneA intron 2 (sense). The read ends as no_feature, classed by that
            # secondary. (Counting primaries instead gives intergenic 1 + gene 1.)
            {
                "name": "demoted",
                "pos": 1010,
                "cigar": "180M",
                "flag": 0,
                "tags": {"AS": 100},
            },
            {
                "name": "demoted",
                "pos": 1750,
                "cigar": "180M",
                "flag": 256,
                "tags": {"AS": 400},
            },
        ],
    )
    st = majec_core.process_bam_long_read(
        bam,
        idx,
        junc_unstr,
        strandedness=1,
        lr_score_ratio=0.9,
        te_feature_mask=te_mask,
    )["stats"]
    assert st["lr_reads_buffered"] == 2
    assert st["no_feature"] == 1
    assert st["gene_assigned_unspliced"] == 1
    assert st["gene_assigned_spliced"] == 0
    assert st["no_feature_intronic_sense"] == 1
    assert st["no_feature_intergenic"] == 0
    assert (
        st["no_feature_intronic_sense"]
        + st["no_feature_intronic_antisense"]
        + st["no_feature_exonic_antisense"]
        + st["no_feature_intergenic"]
        == st["no_feature"]
    )


def test_classify_te_genomic_context_exons_and_exon_index_fallback():
    # Gene 0 on chr1 (+): body 10000..20000, exons (10000..10500), (19500..20000)
    base_info = {
        0: {
            "feature_type": "gene",
            "gene_id": "G1",
            "chr": "chr1",
            "start": 10000,
            "end": 20000,
            "strand": "+",
        },
        1: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 10100,
            "end": 10300,
            "strand": "+",
        },  # exonic_sense
        2: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 10100,
            "end": 10300,
            "strand": "-",
        },  # exonic_antisense
        3: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 12000,
            "end": 12300,
            "strand": "+",
        },  # intronic_sense
        4: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 12000,
            "end": 12300,
            "strand": "-",
        },  # intronic_antisense
        5: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 22000,
            "end": 22300,
            "strand": "+",
        },  # near_gene_5kb
        6: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 30000,
            "end": 30300,
            "strand": "+",
        },  # intergenic_gt5kb
    }
    info_with_exons = {k: dict(v) for k, v in base_info.items()}
    info_with_exons[0]["exons"] = [(10000, 10500), (19500, 20000)]

    # Path A: exons in transcript_info
    ctx_a = classify_te_genomic_context(info_with_exons, n_total=7)

    # Path B: exons only in ExonIntervalIndex.bins (existing .pkl.gz format)
    eidx = ExonIntervalIndex()
    eidx.add_exon("chr1", 10000, 10500, "+", 0)
    eidx.add_exon("chr1", 19500, 20000, "+", 0)
    for tid in range(1, 7):
        eidx.add_exon(
            "chr1",
            base_info[tid]["start"],
            base_info[tid]["end"],
            base_info[tid]["strand"],
            tid,
        )
    ctx_b = classify_te_genomic_context(base_info, n_total=7, exon_index=eidx)

    expected = np.array(
        [
            TE_CTX_GENE,
            TE_CTX_EXONIC_SENSE,
            TE_CTX_EXONIC_ANTISENSE,
            TE_CTX_INTRONIC_SENSE,
            TE_CTX_INTRONIC_ANTISENSE,
            TE_CTX_NEAR_GENE,
            TE_CTX_INTERGENIC,
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(ctx_a, expected)
    np.testing.assert_array_equal(ctx_b, expected)


# Features: 0=gene, 1=intronic LINE, 2=intergenic LTR, 3=7SLRNA:srpRNA
_AGG_IDX = ["GENE1", "L1PA2:L1:LINE", "ERV1:ERV1:LTR", "7SLRNA:srpRNA:srpRNA"]


def _qc_inputs():
    gene_map = pd.DataFrame({"LocusID": [0], "AggregateID": ["GENE1"]})
    te_map = pd.DataFrame({"LocusID": [1, 2, 3], "AggregateID": _AGG_IDX[1:]})
    te_ctx = np.array(
        [TE_CTX_GENE, TE_CTX_INTRONIC_SENSE, TE_CTX_INTERGENIC, TE_CTX_INTERGENIC],
        dtype=np.uint8,
    )
    return gene_map, te_map, te_ctx


def _scan(nf_is, g_spl, g_unspl, nf_ia=None, nf_ea=500, nf_ig=5_000, total=500_000):
    st = {
        "total_reads": total,
        "no_feature": 999_999,  # scanner's own counter: must NOT be used
        "spliced_reads": 1,
        "has_gene_body_qc": True,
        "no_feature_intronic_sense": nf_is,
        "no_feature_intronic_antisense": int(nf_is * 0.05) if nf_ia is None else nf_ia,
        "no_feature_intergenic": nf_ig,
        "gene_assigned_spliced": g_spl,
        "gene_assigned_unspliced": g_unspl,
    }
    if nf_ea is not None:
        st["no_feature_exonic_antisense"] = nf_ea
    return st


def _run_qc(
    tmp_path,
    name,
    line_counts,
    scan_stats,
    gene=None,
    long_read=False,
    struct=10.0,
    strandedness=1,
):
    gene_map, te_map, te_ctx = _qc_inputs()
    samples = list(scan_stats)
    gene = gene or [9000.0] * len(samples)
    counts = pd.DataFrame(
        {s: [gene[i], line_counts[i], 60.0, struct] for i, s in enumerate(samples)},
        index=[0, 1, 2, 3],
    )
    agg = pd.DataFrame(counts.values, index=_AGG_IDX, columns=samples)
    return build_and_write_sample_qc(
        final_total_counts=counts,
        final_aggregated_counts=agg,
        sample_scan_stats=scan_stats,
        junction_totals_by_sample={s: 2000.0 for s in samples},
        te_context_codes=te_ctx,
        gene_map=gene_map,
        te_map=te_map,
        strandedness=strandedness,
        long_read=long_read,
        prefix=str(tmp_path / name),
    )


_LINE_RISING = [200.0, 600.0, 1100.0, 1700.0, 2600.0, 3400.0]


def _coupled_stats(n, splice_falls=True, antisense_growth=0.0):
    out = {}
    for i in range(n):
        nf_is = 50_000 * (i + 1)  # rises with intronic TE
        d = -15_000 * i if splice_falls else 15_000 * i
        nf_ia = int(nf_is * (0.05 + antisense_growth * i))
        out[f"S{i}"] = _scan(nf_is, 220_000 + d, 100_000 - d, nf_ia=nf_ia)
    return out


def test_sample_qc_meters_use_class_counters_and_split_antisense(tmp_path):
    stats = {
        "A": _scan(
            nf_is=60_000,
            g_spl=150_000,
            g_unspl=50_000,
            nf_ia=20_000,
            nf_ea=30_000,
            nf_ig=10_000,
        )
    }
    df, _, out_path = _run_qc(tmp_path, "meters", [200.0], stats)
    r = df.loc[0]
    assert r["n_gene_assigned"] == 200_000
    assert (
        r["n_no_feature"] == 120_000
    )  # 60k + 20k + 30k + 10k; scanner no_feature ignored
    assert r["no_feature_pct"] == pytest.approx(24.0)
    assert r["no_feature_to_gene_ratio"] == pytest.approx(0.6)
    assert r["spliced_frac_non_te"] == pytest.approx(150_000 / 260_000)
    assert r["gene_spliced_frac"] == pytest.approx(0.75)
    assert r["intronic_non_te_sense_ratio"] == pytest.approx(0.3)
    assert r["intronic_antisense_ratio"] == pytest.approx(
        0.1
    )  # exon-antisense excluded
    assert r["exonic_antisense_ratio"] == pytest.approx(0.15)
    assert r["intronic_antisense_to_sense"] == pytest.approx(20_000 / 60_000)
    assert r["intergenic_non_te_ratio"] == pytest.approx(0.05)
    assert "spliced_read_frac" not in df.columns
    assert pd.read_csv(out_path, sep="\t").shape == df.shape


def test_sample_qc_old_antisense_format_leaves_split_na(tmp_path):
    # Scan stats from before the exon/intron antisense split (no exonic key)
    stats = {
        "A": _scan(
            nf_is=60_000,
            g_spl=150_000,
            g_unspl=50_000,
            nf_ia=20_000,
            nf_ea=None,
            nf_ig=10_000,
        )
    }
    df, _, _ = _run_qc(tmp_path, "oldsplit", [200.0], stats)
    r = df.loc[0]
    assert r["n_no_feature"] == 90_000
    assert pd.isna(r["intronic_antisense_ratio"])
    assert pd.isna(r["exonic_antisense_ratio"])
    assert pd.isna(r["intronic_antisense_to_sense"])
    assert r["intronic_non_te_sense_ratio"] == pytest.approx(0.3)


def test_coupling_warning_fires_when_corroborated(tmp_path):
    df, warnings, _ = _run_qc(tmp_path, "coupled", _LINE_RISING, _coupled_stats(6))
    w = [w for w in warnings if w["code"] == "pre_mrna_te_coupling"]
    assert len(w) == 1
    w = w[0]
    assert w["n_samples"] == 6
    assert w["splice_corroborated"] is True
    assert w["gene_spliced_frac_r"] < -0.3
    assert w["loo_min_r"] >= 0.5
    assert "falls as it rises" in w["message"]
    assert df.loc[5, "te_ctx_intronic_sense_pct"] > 90.0


def test_coupling_warning_needs_six_samples(tmp_path):
    _, warnings, _ = _run_qc(tmp_path, "five", _LINE_RISING[:5], _coupled_stats(5))
    assert "pre_mrna_te_coupling" not in {w["code"] for w in warnings}


def test_coupling_warning_ignores_single_outlier(tmp_path):
    # Five samples with no relation (TE high where intronic is low) plus one extreme
    # sample: overall r is high, leave-one-out r is not.
    line = [200.0, 260.0, 220.0, 240.0, 210.0, 2600.0]
    nf_is = [50_000, 40_000, 60_000, 45_000, 55_000, 300_000]
    stats = {f"S{i}": _scan(v, 200_000, 100_000) for i, v in enumerate(nf_is)}
    _, warnings, _ = _run_qc(tmp_path, "outlier", line, stats)
    assert "pre_mrna_te_coupling" not in {w["code"] for w in warnings}


def test_coupling_warning_flags_uncorroborated_splice_meter(tmp_path):
    _, warnings, _ = _run_qc(
        tmp_path, "uncorr", _LINE_RISING, _coupled_stats(6, splice_falls=False)
    )
    w = [w for w in warnings if w["code"] == "pre_mrna_te_coupling"]
    assert len(w) == 1
    assert w[0]["splice_corroborated"] is False
    assert "does not fall" in w[0]["message"]


def test_canonical_te_pct_excludes_structural_rna_from_denominator(tmp_path):
    stats = {"B0": _scan(60_000, 100_000, 100_000)}
    gene_map, te_map, te_ctx = _qc_inputs()
    df, warnings, _ = _run_qc(
        tmp_path, "blood", [200.0], stats, gene=[8000.0], struct=2000.0
    )
    r = df.loc[0]
    # canonical = LINE 200 + LTR 60 over gene 8000 + canonical 260
    assert r["te_pct_canonical"] == pytest.approx(260.0 / 8260.0 * 100.0)
    assert r["te_pct_LINE"] == pytest.approx(200.0 / 8260.0 * 100.0)
    # structural RNA and te_pct_all stay over all assigned counts
    assert r["rmsk_structural_rna_pct"] == pytest.approx(2000.0 / 10260.0 * 100.0)
    assert r["te_pct_all"] == pytest.approx(2260.0 / 10260.0 * 100.0)
    assert r["top_rmsk_subfamily"] == "7SLRNA:srpRNA:srpRNA"
    assert "structural_rna_rmsk_dominance" in {w["code"] for w in warnings}


def _gdna_stats(nf_ia, nf_ea):
    return {
        "G0": _scan(
            nf_is=60_000,
            g_spl=100_000,
            g_unspl=100_000,
            nf_ia=nf_ia,
            nf_ea=nf_ea,
            nf_ig=85_000,
        )
    }


def test_gdna_warning_short_read(tmp_path):
    _, warnings, _ = _run_qc(
        tmp_path, "gdna", [200.0], _gdna_stats(nf_ia=55_000, nf_ea=10_000)
    )
    assert "potential_gdna_or_strand_mismatch" in {w["code"] for w in warnings}


def test_gdna_warning_ignores_exon_antisense(tmp_path):
    # Same antisense total, but almost all of it antisense to exons (strand leak)
    _, warnings, _ = _run_qc(
        tmp_path, "leak", [200.0], _gdna_stats(nf_ia=5_000, nf_ea=60_000)
    )
    assert "potential_gdna_or_strand_mismatch" not in {w["code"] for w in warnings}


def test_gdna_warning_skipped_for_long_reads(tmp_path):
    _, warnings, _ = _run_qc(
        tmp_path, "lr", [200.0], _gdna_stats(nf_ia=55_000, nf_ea=10_000), long_read=True
    )
    assert "potential_gdna_or_strand_mismatch" not in {w["code"] for w in warnings}


def test_sample_qc_old_cache_without_scan_stats(tmp_path):
    df, warnings, _ = _run_qc(
        tmp_path, "oldcache", [200.0], {"B0": {}}, gene=[8000.0], struct=2000.0
    )
    r = df.loc[0]
    for col in (
        "intronic_non_te_sense_ratio",
        "spliced_frac_non_te",
        "no_feature_pct",
        "intronic_antisense_ratio",
    ):
        assert pd.isna(r[col]), col
    assert r["te_pct_canonical"] == pytest.approx(260.0 / 8260.0 * 100.0)
    assert "potential_gdna_or_strand_mismatch" not in {w["code"] for w in warnings}


def test_gdna_warning_floor_is_antisense_to_sense_020(tmp_path):
    # 0.25 is above the portable floor (0.20); 0.15 is within the range of gDNA-free
    # tumour and cell-line libraries (up to 0.125) plus margin
    def stats(nf_ia):
        return {
            "G0": _scan(
                nf_is=200_000,
                g_spl=100_000,
                g_unspl=100_000,
                nf_ia=nf_ia,
                nf_ea=5_000,
                nf_ig=85_000,
            )
        }

    _, w_hi, _ = _run_qc(tmp_path, "as025", [200.0], stats(50_000))
    _, w_lo, _ = _run_qc(tmp_path, "as015", [200.0], stats(30_000))
    assert "potential_gdna_or_strand_mismatch" in {w["code"] for w in w_hi}
    assert "potential_gdna_or_strand_mismatch" not in {w["code"] for w in w_lo}


def test_coupling_reports_gdna_when_te_tracks_antisense(tmp_path):
    stats = _coupled_stats(6, antisense_growth=0.08)  # a/s 0.05 -> 0.45 with TE share
    _, warnings, _ = _run_qc(tmp_path, "gdnacoup", _LINE_RISING, stats)
    codes = {w["code"] for w in warnings}
    assert "gdna_te_coupling" in codes
    assert "pre_mrna_te_coupling" not in codes
    w = [w for w in warnings if w["code"] == "gdna_te_coupling"][0]
    assert w["pearson_r"] >= 0.7 and w["loo_min_r"] >= 0.5
    assert "genomic DNA" in w["message"]


def test_coupling_unstranded_run_cannot_rule_out_gdna(tmp_path):
    _, warnings, _ = _run_qc(
        tmp_path, "unstr", _LINE_RISING, _coupled_stats(6), strandedness=0
    )
    w = [w for w in warnings if w["code"] == "pre_mrna_te_coupling"]
    assert len(w) == 1
    assert "unstranded" in w[0]["message"]
    assert "potential_gdna_or_strand_mismatch" not in {w["code"] for w in warnings}


def test_cohort_warnings_reproducible_from_saved_tsv(tmp_path):
    stats = _coupled_stats(6, antisense_growth=0.08)
    stats["S5"] = _scan(
        nf_is=60_000,
        g_spl=100_000,
        g_unspl=100_000,
        nf_ia=55_000,
        nf_ea=5_000,
        nf_ig=85_000,
    )
    _, warnings, out_path = _run_qc(tmp_path, "rt", _LINE_RISING, stats)
    again = cohort_qc_warnings(pd.read_csv(out_path, sep="\t"), 1, False, out_path)
    assert [w["code"] for w in again] == [w["code"] for w in warnings]
    assert "potential_gdna_or_strand_mismatch" in {w["code"] for w in again}


def test_loo_min_pearson_fails_closed_on_undefined_fold():
    # Dropping the last sample leaves x constant: that fold is undefined, and the
    # correlation exists only because of that sample.
    x = [1.0, 1.0, 1.0, 1.0, 1.0, 9.0]
    y = [1.0, 2.0, 1.5, 2.5, 1.2, 20.0]
    assert np.isnan(_loo_min_pearson(x, y))
    assert _loo_min_pearson([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 7]) > 0.9


def test_coupling_warning_fails_closed_when_one_sample_carries_te_range(tmp_path):
    # TE share identical in five samples and high in one; that sample also has the
    # most intronic reads. Every fold that keeps it has r near 1, and the fold
    # without it is undefined, which must not be skipped.
    line = [200.0] * 5 + [2600.0]
    nf_is = [50_000, 40_000, 60_000, 45_000, 55_000, 300_000]
    stats = {f"S{i}": _scan(v, 200_000, 100_000) for i, v in enumerate(nf_is)}
    _, warnings, _ = _run_qc(tmp_path, "onecarries", line, stats)
    assert "pre_mrna_te_coupling" not in {w["code"] for w in warnings}


def test_gdna_coupling_needs_gdna_level_antisense(tmp_path):
    # a/s 0.05 -> 0.15 rises with TE share but never reaches the 0.20 floor: report
    # pre-mRNA, with the antisense coupling as an unresolved caveat
    stats = _coupled_stats(6, antisense_growth=0.02)
    _, warnings, _ = _run_qc(tmp_path, "lowamp", _LINE_RISING, stats)
    codes = {w["code"] for w in warnings}
    assert "gdna_te_coupling" not in codes
    w = [w for w in warnings if w["code"] == "pre_mrna_te_coupling"]
    assert len(w) == 1
    assert "no sample reaches the gDNA level" in w[0]["message"]


def test_low_amplitude_antisense_coupling_reported_alone(tmp_path):
    # Intronic-sense reads flat, so no pre-mRNA coupling; TE share tracks a/s
    # 0.05 -> 0.15 only
    stats = {
        f"S{i}": _scan(100_000, 200_000, 100_000, nf_ia=5_000 + 2_000 * i)
        for i in range(6)
    }
    _, warnings, _ = _run_qc(tmp_path, "asonly", _LINE_RISING, stats)
    codes = {w["code"] for w in warnings}
    assert "te_antisense_coupling" in codes
    assert not codes & {"gdna_te_coupling", "pre_mrna_te_coupling"}
    w = [w for w in warnings if w["code"] == "te_antisense_coupling"][0]
    assert w["antisense_to_sense_max"] == pytest.approx(0.15)
    assert w["message"].count("antisense/sense ratio") == 1


def test_antisense_coupling_needs_antisense_span(tmp_path):
    # a/s 0.050 -> 0.053 tracks TE share perfectly but is a wobble, not a gradient
    stats = {
        f"S{i}": _scan(100_000, 200_000, 100_000, nf_ia=5_000 + 60 * i)
        for i in range(6)
    }
    _, warnings, _ = _run_qc(tmp_path, "aswobble", _LINE_RISING, stats)
    codes = {w["code"] for w in warnings}
    assert not codes & {"te_antisense_coupling", "gdna_te_coupling"}


def test_gdna_coupling_skipped_for_long_reads(tmp_path):
    stats = _coupled_stats(6, antisense_growth=0.08)
    _, warnings, _ = _run_qc(tmp_path, "lrcoup", _LINE_RISING, stats, long_read=True)
    codes = {w["code"] for w in warnings}
    assert "gdna_te_coupling" not in codes
    assert "te_antisense_coupling" not in codes
    w = [w for w in warnings if w["code"] == "pre_mrna_te_coupling"]
    assert len(w) == 1
    assert "antisense" not in w[0]["message"]


def test_coupling_te_range_is_per_meter_in_mixed_cache_cohorts(tmp_path):
    # Six fresh scans whose TE share spans only 2.8-3.1% (below the spread gate),
    # plus three old-cache samples with high TE share and no scan meters. The old
    # rows must not lend their TE range to the fresh ones.
    line = [200.0, 206.0, 212.0, 218.0, 224.0, 230.0, 2600.0, 2800.0, 3000.0]
    stats = _coupled_stats(6)
    for k in ("OLD0", "OLD1", "OLD2"):
        stats[k] = {}
    _, warnings, _ = _run_qc(tmp_path, "mixed", line, stats)
    codes = {w["code"] for w in warnings}
    assert not codes & {
        "pre_mrna_te_coupling",
        "gdna_te_coupling",
        "te_antisense_coupling",
    }


def test_strandedness_mismatch_notice(tmp_path):
    stats = {
        "OK": _scan(60_000, 100_000, 100_000, nf_ea=4_000),
        "FLIP": _scan(5_000, 10_000, 10_000, nf_ea=300_000),
    }
    _, warnings, _ = _run_qc(tmp_path, "flip", [200.0, 200.0], stats)
    w = [w for w in warnings if w["code"] == "possible_strandedness_mismatch"]
    assert len(w) == 1 and w[0]["samples"] == ["FLIP"]
    _, w_unstr, _ = _run_qc(tmp_path, "flipu", [200.0, 200.0], stats, strandedness=0)
    assert "possible_strandedness_mismatch" not in {w["code"] for w in w_unstr}
    # A near-empty BAM (1,260 classified reads) with a mismatched-looking ratio
    tiny = {"TINY": _scan(50, 100, 100, nf_ia=10, nf_ea=900, nf_ig=100, total=2_000)}
    _, w_tiny, _ = _run_qc(tmp_path, "tiny", [200.0], tiny)
    assert "possible_strandedness_mismatch" not in {w["code"] for w in w_tiny}


def test_write_te_locus_coordinates_with_genomic_context(tmp_path):
    ti = {
        0: {
            "feature_type": "gene",
            "chr": "chr1",
            "start": 100,
            "end": 500,
            "strand": "+",
        },
        1: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 200,
            "end": 300,
            "strand": "+",
        },
        2: {
            "feature_type": "te",
            "chr": "chr1",
            "start": 20000,
            "end": 20500,
            "strand": "-",
        },
    }
    i2s = ["G1", "TE_1", "TE_2"]
    te_map = pd.DataFrame(
        {"LocusID": [1, 2], "AggregateID": ["L1:L1:LINE", "ERV:ERV:LTR"]}
    )
    ctx = np.array(
        [TE_CTX_GENE, TE_CTX_INTRONIC_SENSE, TE_CTX_INTERGENIC], dtype=np.uint8
    )

    p_ctx = write_te_locus_coordinates(
        ti, i2s, te_map, str(tmp_path / "with_ctx"), te_context_codes=ctx
    )
    df_ctx = pd.read_csv(p_ctx, sep="\t")
    assert list(df_ctx.columns) == [
        "locus_id",
        "chr",
        "start",
        "end",
        "strand",
        "subfamily",
        "genomic_context",
    ]
    assert list(df_ctx["genomic_context"]) == ["intronic_sense", "intergenic_gt5kb"]

    p_plain = write_te_locus_coordinates(ti, i2s, te_map, str(tmp_path / "no_ctx"))
    df_plain = pd.read_csv(p_plain, sep="\t")
    assert list(df_plain.columns) == [
        "locus_id",
        "chr",
        "start",
        "end",
        "strand",
        "subfamily",
    ]


def test_single_pass_worker_preserves_scan_qc_stats(monkeypatch):
    """Ensure _single_pass_worker retains scan_qc_stats even when EM clears sample_data."""
    import majec.pipeline as pl

    fake_qc = {
        "total_reads": 1000,
        "has_gene_body_qc": True,
        "no_feature_intronic_sense": 120,
        "gene_assigned_spliced": 400,
        "gene_assigned_unspliced": 300,
    }

    def fake_load(*_a, **_kw):
        return (
            {
                "modified_unique_counts": pd.Series([10.0, 20.0]),
                "junction_metrics": {},
                "scan_qc_stats": dict(fake_qc),
            },
            None,
            None,
        )

    def fake_em(sample_name, bam_path, sample_data, *_a, **_kw):
        # Mirrors real _run_em_and_confidence_for_sample calling sample_cache_data.clear()
        sample_data.clear()
        return {"sample_name": sample_name}

    monkeypatch.setattr(pl, "_load_or_build_sample_eqc_and_priors", fake_load)
    monkeypatch.setattr(pl, "_run_em_and_confidence_for_sample", fake_em)

    res = pl._single_pass_worker(
        (
            "/tmp/sampleA.bam",
            None,
            None,
            {},
            {"low_threshold": 1.0, "high_threshold": 5.0},
            1,
        )
    )
    assert res["scan_qc_stats"] == fake_qc
