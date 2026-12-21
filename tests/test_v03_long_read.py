"""Unit tests for MAJEC v0.3 dedicated long-read mode (`--long_read`).

Covers:
  1. CIGAR indel block merging (`lr_indel_merge`)
  2. Fuzzy splice-junction snapping (`lr_junc_slop`) + snapped 1/NH junction tallying
  3. Asymmetric exon containment (`lr_term_slop` on outer 5'/3' ends vs strict internal)
  4. `ts:A` / `XS:A` splice-motif strand hint with unstranded fallback
  5. Exact parity between `SO:queryname` streaming and `SO:coordinate` compact buffer
  6. `de:f` gap-compressed divergence filtering (`lr_max_de_diff`) & `pbmm2` missing-tag safety
  7. Read-in-TE overlap fraction guard (`lr_te_min_frac`)
  8. Full-Splice-Match preference (`lr_fsm_prefer`)
  9. End-to-end molecule-count TPM == CPM in `--long_read` mode
 10. Zero short-read cache-key drift when `long_read=False`
"""

from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest

pysam = pytest.importorskip("pysam")
majec_core = pytest.importorskip("majec_core")


def _make_bam(path, records, sort_order="coordinate", hd_extra=None):
    """Write a minimal BAM with explicit header SO and records specified as dicts."""
    header = {
        "HD": {"VN": "1.6", "SO": sort_order, **(hd_extra or {})},
        "SQ": [{"SN": "chr1", "LN": 100_000}, {"SN": "chr2", "LN": 100_000}],
    }
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for rec in records:
            a = pysam.AlignedSegment(out.header)
            a.query_name = rec["name"]
            a.flag = rec.get("flag", 0)
            a.reference_id = 0 if rec.get("chrom", "chr1") == "chr1" else 1
            a.reference_start = rec["pos"] - 1  # convert 1-based to 0-based
            a.mapping_quality = rec.get("mapq", 60)
            a.cigarstring = rec["cigar"]
            qlen = sum(length for op, length in a.cigartuples if op in (0, 1, 4, 7, 8))
            a.query_sequence = "A" * max(1, qlen)
            a.query_qualities = pysam.qualitystring_to_array("I" * max(1, qlen))
            for k, v in rec.get("tags", {}).items():
                a.set_tag(k, v)
            out.write(a)
    return str(path)


def _build_toy_annotation():
    """
    chr1 (+):
      tx 0 (3-exon subset): exons (1000,1200), (1500,1700), (2000,2200)
          junctions: 1200-1500, 1700-2000
      tx 1 (4-exon superset): exons (1000,1200), (1500,1700), (2000,2200), (2500,2700)
          junctions: 1200-1500, 1700-2000, 2200-2500
      tx 2 (retained intron of 1200..1500): exons (1000,1700), (2000,2200)
          junction: 1700-2000
      tx 3 (antisense on '-', overlaps tx 0): exons (1000,1200), (1500,1700)
          junction: 1200-1500
      tx 4 (short embedded TE on '+', 200 bp): exon (5000,5199)
      tx 5 (long autonomous TE on '+', 2500 bp): exon (10000,12499)
    chr2 (+):
      tx 6 (paralog of tx 0): exons (1000,1200), (1500,1700)
          junction: 1200-1500
    """
    exon_records = [
        (0, "chr1", 1000, 1200, "+"),
        (0, "chr1", 1500, 1700, "+"),
        (0, "chr1", 2000, 2200, "+"),
        (1, "chr1", 1000, 1200, "+"),
        (1, "chr1", 1500, 1700, "+"),
        (1, "chr1", 2000, 2200, "+"),
        (1, "chr1", 2500, 2700, "+"),
        (2, "chr1", 1000, 1700, "+"),
        (2, "chr1", 2000, 2200, "+"),
        (3, "chr1", 1000, 1200, "-"),
        (3, "chr1", 1500, 1700, "-"),
        (4, "chr1", 5000, 5199, "+"),
        (5, "chr1", 10000, 12499, "+"),
        (6, "chr2", 1000, 1200, "+"),
        (6, "chr2", 1500, 1700, "+"),
    ]
    exon_index = majec_core.ExonIntervalIndex.from_annotation(exon_records)
    junction_unstranded = {
        "chr1:1200-1500": [0, 1, 3],
        "chr1:1700-2000": [0, 1, 2],
        "chr1:2200-2500": [1],
        "chr2:1200-1500": [6],
    }
    te_mask = np.array([0, 0, 0, 0, 1, 1, 0], dtype=np.uint8)
    return exon_index, junction_unstranded, te_mask


def test_indel_merge_fuzzy_junction_and_asymmetric_containment(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # Read 1: starts 30 bp upstream of tx0/1 TSS (pos 970), has small indels (3I, 5D),
    # jittered junction 1203-1502 (+3/+2 bp from 1200-1500), exact second junction 1700-2000,
    # ends 35 bp past tx0's outer 3' end (pos 2235).
    # Notice: 2235 is past tx0's outer end (within term_slop=50) AND past tx1's internal
    # exon-3 splice boundary (2200 -> 35 bp overhang > internal_slop=5!).
    # So asymmetric containment MUST admit tx0 and EXCLUDE tx1!
    records = [
        {
            "name": "r_term_fuzzy",
            "pos": 970,
            # 970..1069 (100M) + 3I + 1070..1119 (50M) + 5D (1120..1124) + 1125..1203 (79M) -> ends 1203
            # 298N -> acceptor 1502; 1502..1700 (199M); 299N -> acceptor 2000; 2000..2235 (236M)
            "cigar": "100M3I50M5D79M298N199M299N236M",
            "tags": {"AS": 500, "de": 0.02, "ts": "+"},
        },
        # Read 2: overhangs internal exon 1 into intron by 30 bp (1000..1230, unspliced) ->
        # must NOT pass containment for tx0/tx1 (internal boundary), ONLY tx2 (retained intron 1000..1700)
        {
            "name": "r_internal_overhang",
            "pos": 1000,
            "cigar": "231M",
            "tags": {"AS": 300, "de": 0.01, "ts": "+"},
        },
    ]
    bam = _make_bam(tmp_path / "lr_test.bam", records)

    res = majec_core.process_bam_long_read(
        bam,
        exon_index,
        junc_unstr,
        strandedness=0,
        lr_junc_slop=5,
        lr_term_slop=50,
        lr_indel_merge=20,
        lr_use_ts_strand=True,
    )
    # r_term_fuzzy must resolve uniquely to tx0 (outer end allowed, tx1 internal splice rejected,
    # tx3 antisense rejected by ts:A:+)
    assert res["unique_eqc"].get((0,), 0) == 1
    # r_internal_overhang must resolve uniquely to tx2 (retained intron)
    assert res["unique_eqc"].get((2,), 0) == 1
    assert res["stats"]["lr_junc_snapped"] == 1
    assert res["stats"]["lr_ts_strand_used"] == 2
    # Snapped junction 1200-1500 must be tallied at exact annotated coordinate with weight 1.0
    assert res["junction_counts"]["chr1:1200-1500"] == pytest.approx(1.0)
    assert res["junction_counts"]["chr1:1700-2000"] == pytest.approx(1.0)

    # With lr_junc_slop=0 and lr_term_slop=0, fuzzy junction is NOT snapped and containment fails
    res_strict = majec_core.process_bam_long_read(
        bam,
        exon_index,
        junc_unstr,
        strandedness=0,
        lr_junc_slop=0,
        lr_term_slop=0,
        lr_indel_merge=20,
        lr_use_ts_strand=True,
    )
    assert res_strict["stats"]["lr_junc_snapped"] == 0
    assert "chr1:1200-1500" not in res_strict["junction_counts"]


def test_ts_strand_and_fallback(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # Read 1: reverse-complemented alignment (flag 16) with ts:A:+ -> transcript strand is '-' (tx3)
    # Read 2: reverse-complemented alignment (flag 16) with ts:A:- -> transcript strand is '+' (tx0, tx1)
    # Read 3: on chr2 (only '+' tx6 exists), reverse alignment with ts:A:+ -> '-' has NO overlap -> fallback to '+' (tx6)!
    records = [
        {
            "name": "r_minus",
            "pos": 1000,
            "flag": 16,
            "cigar": "201M299N201M",
            "tags": {"ts": "+"},
        },
        {
            "name": "r_plus",
            "pos": 1000,
            "flag": 16,
            "cigar": "201M299N201M",
            "tags": {"ts": "-"},
        },
        {
            "name": "r_fb",
            "chrom": "chr2",
            "pos": 1000,
            "flag": 16,
            "cigar": "201M299N201M",
            "tags": {"ts": "+"},
        },
    ]
    bam = _make_bam(tmp_path / "ts.bam", records)
    res = majec_core.process_bam_long_read(
        bam, exon_index, junc_unstr, strandedness=0, lr_use_ts_strand=True
    )
    assert res["unique_eqc"].get((3,), 0) == 1
    assert res["unique_eqc"].get((0, 1), 0) == 1
    assert res["unique_eqc"].get((6,), 0) == 1
    assert res["stats"]["lr_ts_strand_used"] == 3
    assert res["stats"]["lr_ts_strand_fallback"] == 1


def test_fsm_prefer(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # Read matches tx0's full 2-junction chain (1200-1500, 1700-2000), also compatible with 3-junction tx1
    records = [
        {
            "name": "r_fsm",
            "pos": 1000,
            "cigar": "201M299N201M299N201M",
            "tags": {"ts": "+"},
        },
    ]
    bam = _make_bam(tmp_path / "fsm.bam", records)
    res_off = majec_core.process_bam_long_read(
        bam, exon_index, junc_unstr, strandedness=1, lr_fsm_prefer=False
    )
    res_on = majec_core.process_bam_long_read(
        bam, exon_index, junc_unstr, strandedness=1, lr_fsm_prefer=True
    )
    assert res_off["unique_eqc"] == {(0, 1): 1}
    assert res_on["unique_eqc"] == {(0,): 1}
    assert res_on["stats"]["lr_fsm_refined"] == 1


def test_de_divergence_filter_1_over_nh_and_queryname_streaming_parity(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # Multi-mapping read across chr1 (tx0/1, de=0.002) and chr2 (tx6, de=0.060),
    # plus a supplementary record (0x800) that must be skipped and counted.
    # Coordinate-sorted order interleaves reads across chromosomes; queryname order groups them.
    coord_recs = [
        {
            "name": "m1",
            "chrom": "chr1",
            "pos": 1000,
            "flag": 0,
            "mapq": 5,
            "cigar": "201M299N201M",
            "tags": {"AS": 400, "de": 0.002, "ts": "+"},
        },
        {
            "name": "u1",
            "chrom": "chr1",
            "pos": 1000,
            "flag": 0,
            "mapq": 60,
            "cigar": "201M299N201M299N201M299N201M",
            "tags": {"AS": 800, "de": 0.001, "ts": "+"},
        },
        {
            "name": "u1",
            "chrom": "chr1",
            "pos": 5000,
            "flag": 2048,
            "mapq": 60,
            "cigar": "100M",
            "tags": {"AS": 100, "de": 0.01},
        },
        {
            "name": "m1",
            "chrom": "chr2",
            "pos": 1000,
            "flag": 256,
            "mapq": 0,
            "cigar": "201M299N201M",
            "tags": {"AS": 340, "de": 0.060, "ts": "+"},
        },
    ]
    qname_recs = [coord_recs[0], coord_recs[3], coord_recs[1], coord_recs[2]]
    bam_coord = _make_bam(tmp_path / "coord.bam", coord_recs, sort_order="coordinate")
    bam_qname = _make_bam(tmp_path / "qname.bam", qname_recs, sort_order="queryname")

    # 1. No divergence filter: m1 stays multimapper -> 1/2 junction weight at both chr1 & chr2
    r_coord = majec_core.process_bam_long_read(
        bam_coord, exon_index, junc_unstr, strandedness=1, lr_max_de_diff=None
    )
    r_qname = majec_core.process_bam_long_read(
        bam_qname, exon_index, junc_unstr, strandedness=1, lr_max_de_diff=None
    )
    assert r_coord["stats"]["lr_queryname_streaming"] is False
    assert r_qname["stats"]["lr_queryname_streaming"] is True
    assert r_coord["stats"]["supplementary_skipped"] == 1
    assert r_coord["unique_eqc"] == r_qname["unique_eqc"] == {(1,): 1}
    assert r_coord["multi_eqc"] == r_qname["multi_eqc"] == {(0, 1, 6): 1.0}
    # u1 contributes 1.0 to chr1:1200-1500, m1 contributes 0.5 to chr1:1200-1500 and 0.5 to chr2:1200-1500
    assert r_coord["junction_counts"]["chr1:1200-1500"] == pytest.approx(1.5)
    assert r_coord["junction_counts"]["chr2:1200-1500"] == pytest.approx(0.5)
    assert r_qname["junction_counts"] == r_coord["junction_counts"]

    # 2. With lr_max_de_diff=0.02: diverged chr2 secondary (0.060 > 0.002 + 0.02) is dropped -> m1 resolves unique!
    r_de = majec_core.process_bam_long_read(
        bam_coord, exon_index, junc_unstr, strandedness=1, lr_max_de_diff=0.02
    )
    assert r_de["multi_eqc"] == {}
    assert r_de["unique_eqc"] == {(0, 1): 1, (1,): 1}
    assert r_de["stats"]["lr_alignments_dropped"] == 1
    assert r_de["junction_counts"]["chr1:1200-1500"] == pytest.approx(2.0)
    assert "chr2:1200-1500" not in r_de["junction_counts"]


def test_pbmm2_missing_tags_safe(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # pbmm2 emits no AS, de, or ts tags
    records = [
        {"name": "pb1", "pos": 1000, "cigar": "201M299N201M", "tags": {"mg": 99.5}},
    ]
    bam = _make_bam(tmp_path / "pbmm2.bam", records)
    res = majec_core.process_bam_long_read(
        bam,
        exon_index,
        junc_unstr,
        strandedness=1,
        lr_score_ratio=0.95,
        lr_max_de_diff=0.02,
    )
    assert res["unique_eqc"] == {(0, 1): 1}
    assert res["stats"]["lr_missing_as_count"] == 1
    assert res["stats"]["lr_missing_de_count"] == 1


def test_te_min_frac_guard(tmp_path):
    exon_index, junc_unstr, te_mask = _build_toy_annotation()
    records = [
        # Passenger intronic read: 2000 bp read grazing 200 bp TE tx4 (10% in TE)
        {"name": "passenger", "pos": 4100, "cigar": "2000M"},
        # Autonomous short TE read: 220 bp read across 200 bp TE tx4 (91% in TE)
        {"name": "auto_short", "pos": 4990, "cigar": "220M"},
        # Autonomous long L1 read: 2000 bp read wholly inside 2500 bp TE tx5 (100% in TE)
        {"name": "auto_long", "pos": 10200, "cigar": "2000M"},
    ]
    bam = _make_bam(tmp_path / "te.bam", records)

    res_off = majec_core.process_bam_long_read(
        bam,
        exon_index,
        junc_unstr,
        strandedness=1,
        lr_te_min_frac=0.0,
        te_feature_mask=te_mask,
    )
    assert res_off["unique_eqc"] == {(4,): 2, (5,): 1}

    res_on = majec_core.process_bam_long_read(
        bam,
        exon_index,
        junc_unstr,
        strandedness=1,
        lr_te_min_frac=0.5,
        te_feature_mask=te_mask,
    )
    assert res_on["unique_eqc"] == {(4,): 1, (5,): 1}
    assert res_on["stats"]["lr_te_filtered"] == 1
    assert res_on["stats"]["no_feature"] == 1


def test_long_read_tpm_is_cpm_and_sr_cache_key_unchanged(tmp_path):
    from majec.pipeline import prepare_length_vector, calculate_tpm
    from majec.utils.cache import PipelineCache

    tinfo = {0: {"transcript_length": 500}, 1: {"transcript_length": 5000}}
    counts = pd.DataFrame({"s1": [10.0, 10.0]}, index=[0, 1])

    args_lr = SimpleNamespace(
        long_read=True, frag_stats_dir=None, mean_fragment_length=None
    )
    lv_lr = prepare_length_vector("s1", "dummy.bam", args_lr, tinfo, [0, 1])
    tpm_lr = calculate_tpm(counts, {"s1": lv_lr})
    assert tpm_lr.loc[0, "s1"] == pytest.approx(500_000.0)
    assert tpm_lr.loc[1, "s1"] == pytest.approx(500_000.0)

    args_sr = SimpleNamespace(
        long_read=False, frag_stats_dir=None, mean_fragment_length=None
    )
    lv_sr = prepare_length_vector("s1", "dummy.bam", args_sr, tinfo, [0, 1])
    tpm_sr = calculate_tpm(counts, {"s1": lv_sr})
    assert tpm_sr.loc[0, "s1"] == pytest.approx(10.0 * tpm_sr.loc[1, "s1"])

    # Short-read cache key must not change when long_read=False
    dummy_bam = tmp_path / "sr.bam"
    dummy_bam.write_bytes(b"bam")
    meta = {
        "gene_checksum": "g",
        "te_checksum": None,
        "creation_date": "2026-01-01",
        "n_transcripts": 10,
    }
    cache = PipelineCache(str(tmp_path / "cache"))
    old_args = SimpleNamespace(
        strandedness=2,
        paired_end=True,
        use_alignment_scoring=False,
        derive_multiplicity="auto",
        lr_score_ratio=0.0,
        lr_min_mapq=None,
    )
    new_sr_args = SimpleNamespace(
        strandedness=2,
        paired_end=True,
        use_alignment_scoring=False,
        derive_multiplicity="auto",
        lr_score_ratio=0.0,
        lr_min_mapq=None,
        long_read=False,
        lr_junc_slop=5,
        lr_term_slop=50,
        lr_max_edit_diff=3.0,
    )
    new_lr_args = SimpleNamespace(
        strandedness=0,
        paired_end=False,
        use_alignment_scoring=False,
        derive_multiplicity="auto",
        lr_score_ratio=0.0,
        lr_min_mapq=None,
        long_read=True,
        lr_junc_slop=5,
        lr_term_slop=50,
        lr_indel_merge=20,
        no_lr_ts_strand=False,
        lr_fsm_prefer=False,
        lr_max_de_diff=None,
        lr_te_min_frac=0.0,
    )
    k_old, _ = cache.get_cache_key(str(dummy_bam), meta, old_args)
    k_sr, _ = cache.get_cache_key(str(dummy_bam), meta, new_sr_args)
    k_lr, _ = cache.get_cache_key(str(dummy_bam), meta, new_lr_args)
    assert k_old == k_sr
    assert k_lr != k_sr


def test_long_read_cli_defaults():
    from majec.pipeline import build_argument_parser

    parser = build_argument_parser()
    args = parser.parse_args(
        ["--annotation", "ann.pkl.gz", "--bams", "sample.bam", "--long_read"]
    )
    assert args.long_read is True
    assert args.lr_junc_slop == 5
    assert args.lr_term_slop == 50
    assert args.lr_indel_merge == 20
    assert args.no_lr_ts_strand is False
    assert args.lr_fsm_prefer is False
    assert args.lr_max_de_diff is None
    assert args.lr_max_edit_diff == pytest.approx(3.0)
    assert args.lr_te_min_frac == pytest.approx(0.25)

    args_off = parser.parse_args(
        [
            "--annotation",
            "ann.pkl.gz",
            "--bams",
            "sample.bam",
            "--long_read",
            "--lr_max_edit_diff",
            "-1",
        ]
    )
    assert args_off.lr_max_edit_diff == pytest.approx(-1.0)

    args_sr = parser.parse_args(["--annotation", "ann.pkl.gz", "--bams", "sample.bam"])
    assert args_sr.long_read is False


def test_lr_max_edit_diff_resolves_long_te_and_avoids_pseudogene_trap(tmp_path):
    """Intron-free edit-count filter resolves 6 kb L1HS-like paralogs (tiny delta-de,
    large delta-edits), keeps spliced host genes over slightly longer poly(A)-extended
    unspliced pseudogenes, rejects heavily clipped partial hits, preserves qname/coord
    parity, and is a safe no-op when de:f is absent."""
    exon_records = [
        # 6 kb autonomous TE on chr1 (+) and paralog on chr2 (+)
        (0, "chr1", 1000, 7000, "+"),
        (1, "chr2", 1000, 7000, "+"),
        # Spliced 2-exon host gene on chr1 (+) (600 bp exons, 1000 bp intron)
        (2, "chr1", 20000, 20299, "+"),
        (2, "chr1", 21300, 21599, "+"),
        # Intronless processed pseudogene on chr2 (+) (620 bp, +20 bp polyA tail)
        (3, "chr2", 20000, 20619, "+"),
    ]
    exon_index = majec_core.ExonIntervalIndex.from_annotation(exon_records)
    junc_unstr = {"chr1:20299-21300": [2]}

    records = [
        # 1. 6000 bp L1HS read: true locus de=0.0078 (~46.8 edits), paralog de=0.0101 (~60.6 edits)
        #    delta_de = 0.0023 (passes lr_max_de_diff=0.005), delta_edits = 13.8 (caught by edit_diff=3)
        {
            "name": "l1hs_read",
            "chrom": "chr1",
            "pos": 1001,
            "cigar": "6000M",
            "mapq": 20,
            "tags": {"AS": 5716, "de": 0.0078},
        },
        {
            "name": "l1hs_read",
            "chrom": "chr2",
            "pos": 1001,
            "cigar": "6000M",
            "flag": 0x100,
            "mapq": 0,
            "tags": {"AS": 5646, "de": 0.0101},
        },
        # 2. Spliced host gene (600 bp, de=0.010 -> 6.2 edits, lower raw AS due to intron penalty)
        #    vs unspliced pseudogene (+20 bp polyA = 620 bp, de=0.025 -> 15.5 edits, higher raw AS!)
        {
            "name": "spliced_vs_pseudo",
            "chrom": "chr1",
            "pos": 20000,
            "cigar": "300M1000N300M",
            "mapq": 0,
            "tags": {"AS": 540, "de": 0.010},
        },
        {
            "name": "spliced_vs_pseudo",
            "chrom": "chr2",
            "pos": 20000,
            "cigar": "620M",
            "flag": 0x100,
            "mapq": 0,
            "tags": {"AS": 570, "de": 0.025},
        },
        # 3. Heavily clipped partial secondary hit (300 bp of 6000 bp with de=0.0 -> clip penalty =
        #    0.2 * (0.9*6000 - 300) = 1020 edits >> 46.8 edits at full-length primary)
        {
            "name": "clip_guard",
            "chrom": "chr1",
            "pos": 1001,
            "cigar": "6000M",
            "mapq": 60,
            "tags": {"AS": 5700, "de": 0.008},
        },
        {
            "name": "clip_guard",
            "chrom": "chr2",
            "pos": 1001,
            "cigar": "300M5700S",
            "flag": 0x100,
            "mapq": 0,
            "tags": {"AS": 300, "de": 0.0},
        },
        # 4. Near-identical 1-SNP tie (1000 bp: de=0.007 vs 0.008 -> delta_edits = 1.0 <= 3) stays multi
        {
            "name": "tie_1snp",
            "chrom": "chr1",
            "pos": 1001,
            "cigar": "1000M",
            "mapq": 10,
            "tags": {"AS": 910, "de": 0.007},
        },
        {
            "name": "tie_1snp",
            "chrom": "chr2",
            "pos": 1001,
            "cigar": "1000M",
            "flag": 0x100,
            "mapq": 0,
            "tags": {"AS": 905, "de": 0.008},
        },
        # 5. Missing de:f (pbmm2-like): kept safely as multimapper
        {
            "name": "no_de_read",
            "chrom": "chr1",
            "pos": 1001,
            "cigar": "1000M",
            "mapq": 0,
        },
        {
            "name": "no_de_read",
            "chrom": "chr2",
            "pos": 1001,
            "cigar": "1000M",
            "flag": 0x100,
            "mapq": 0,
        },
    ]

    bam_q = _make_bam(tmp_path / "edit_q.bam", records, sort_order="queryname")
    bam_c = _make_bam(tmp_path / "edit_c.bam", records, sort_order="coordinate")

    # Under de_diff=0.005 alone, l1hs_read stays multimapped (0.0023 <= 0.005)
    res_de = majec_core.process_bam_long_read(
        bam_q, exon_index, junc_unstr, strandedness=1, lr_max_de_diff=0.005
    )
    assert res_de["multi_eqc"].get((0, 1), 0.0) == pytest.approx(
        3.0
    )  # l1hs + tie_1snp + no_de

    # Under edit_diff=3.0: l1hs_read -> unique tx0, spliced_vs_pseudo -> unique tx2,
    # clip_guard -> unique tx0; tie_1snp & no_de_read stay multi (0, 1)
    res_q = majec_core.process_bam_long_read(
        bam_q, exon_index, junc_unstr, strandedness=1, lr_max_edit_diff=3.0
    )
    res_c = majec_core.process_bam_long_read(
        bam_c, exon_index, junc_unstr, strandedness=1, lr_max_edit_diff=3.0
    )
    assert res_q["unique_eqc"] == {(0,): 2, (2,): 1}
    assert res_q["multi_eqc"] == {(0, 1): 2.0}
    assert res_q["stats"]["lr_alignments_dropped"] == 3
    assert res_q["stats"]["lr_missing_de_count"] == 2
    assert res_q["unique_eqc"] == res_c["unique_eqc"]
    assert res_q["multi_eqc"] == res_c["multi_eqc"]

    # Negative value disables edit filter completely (same as None)
    res_neg = majec_core.process_bam_long_read(
        bam_q, exon_index, junc_unstr, strandedness=1, lr_max_edit_diff=-1.0
    )
    res_none = majec_core.process_bam_long_read(
        bam_q, exon_index, junc_unstr, strandedness=1, lr_max_edit_diff=None
    )
    assert res_neg["unique_eqc"] == res_none["unique_eqc"]
    assert res_neg["multi_eqc"] == res_none["multi_eqc"]

    # Cache key separates edit=3.0 (default) from disabled (-1/None) and edit=5.0,
    # while short-read cache key stays unchanged
    from majec.utils.cache import PipelineCache

    cache = PipelineCache(str(tmp_path / "cache"))
    meta = {
        "gene_checksum": "g",
        "te_checksum": None,
        "creation_date": "2026-01-01",
        "n_transcripts": 4,
    }
    base_lr = SimpleNamespace(
        strandedness=1,
        paired_end=False,
        use_alignment_scoring=False,
        derive_multiplicity="auto",
        lr_score_ratio=0.0,
        lr_min_mapq=None,
        long_read=True,
        lr_junc_slop=5,
        lr_term_slop=50,
        lr_indel_merge=20,
        no_lr_ts_strand=False,
        lr_fsm_prefer=False,
        lr_max_de_diff=None,
        lr_max_edit_diff=None,
        lr_te_min_frac=0.25,
    )
    neg_lr = SimpleNamespace(**{**base_lr.__dict__, "lr_max_edit_diff": -1.0})
    edit_lr = SimpleNamespace(**{**base_lr.__dict__, "lr_max_edit_diff": 3.0})
    edit5_lr = SimpleNamespace(**{**base_lr.__dict__, "lr_max_edit_diff": 5.0})
    k_none, _ = cache.get_cache_key(bam_q, meta, base_lr)
    k_neg, _ = cache.get_cache_key(bam_q, meta, neg_lr)
    k_ed3, _ = cache.get_cache_key(bam_q, meta, edit_lr)
    k_ed5, _ = cache.get_cache_key(bam_q, meta, edit5_lr)
    assert k_none == k_neg
    assert k_ed3 != k_none
    assert k_ed5 != k_ed3


# ---------------------------------------------------------------------------
# Secondary filtering sees every reported alignment, annotated or not
# ---------------------------------------------------------------------------


def _both_orders(tmp_path, tag, records):
    """The same reads as a coordinate-sorted and a queryname-grouped BAM."""
    coord = sorted(records, key=lambda r: (r.get("chrom", "chr1"), r["pos"]))
    qname = sorted(records, key=lambda r: r["name"])
    return (
        _make_bam(tmp_path / f"{tag}_c.bam", coord, sort_order="coordinate"),
        _make_bam(tmp_path / f"{tag}_q.bam", qname, sort_order="queryname"),
    )


def _run_both(paths, *args, **kw):
    out = [majec_core.process_bam_long_read(p, *args, **kw) for p in paths]
    for k in (
        "unique_eqc",
        "multi_eqc",
        "unique_counts",
        "multi_counts",
        "junction_counts",
    ):
        assert out[0][k] == out[1][k], k
    return out[0]


def _assert_one_bucket_per_read(res):
    s = res["stats"]
    assert (
        s["unique_mapped"] + s["multimapped"] + s["no_feature"] + s["low_mapq_unique"]
        == s["total_reads"]
    )


def test_unannotated_best_alignment_suppresses_worse_annotated_secondary(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # Primary in an unannotated region (de 0.010); secondary on tx5 ~40 edits worse.
    records = [
        {
            "name": "rU",
            "pos": 30001,
            "cigar": "1000M",
            "tags": {"AS": 960, "de": 0.010},
        },
        {
            "name": "rU",
            "pos": 10001,
            "flag": 256,
            "cigar": "1000M",
            "tags": {"AS": 880, "de": 0.050},
        },
    ]
    paths = _both_orders(tmp_path, "unann", records)
    res = _run_both(paths, exon_index, junc_unstr, strandedness=1, lr_max_edit_diff=3.0)
    assert res["unique_eqc"] == {} and res["multi_eqc"] == {}
    assert (
        res["stats"]["no_feature"] == 1 and res["stats"]["lr_alignments_dropped"] == 1
    )
    _assert_one_bucket_per_read(res)
    # Without the filter both loci survive. tx5 is the only annotated one, so the read
    # is unique to it, but its NH is 2 (the unannotated locus still counts).
    res = _run_both(paths, exon_index, junc_unstr, strandedness=1)
    assert res["unique_eqc"] == {(5,): 1} and res["multi_eqc"] == {}
    assert res["stats"]["lr_unique_unannotated_loci"] == 1
    _assert_one_bucket_per_read(res)


def test_equally_good_unannotated_alignment_keeps_read_unique_with_nh2(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # Annotated spliced primary on tx0/1 and an unannotated secondary within the margin
    # (e.g. an alt-haplotype copy, which drives MAPQ to 0): the read's mass stays a
    # unique tx0/1 EqC, resolved by the unique EM's priors, and its junctions are
    # weighted 1/NH with NH = 2.
    records = [
        {
            "name": "rA",
            "pos": 1000,
            "cigar": "201M299N201M",
            "mapq": 0,
            "tags": {"AS": 400, "de": 0.010, "ts": "+"},
        },
        {
            "name": "rA",
            "pos": 40001,
            "flag": 256,
            "mapq": 0,
            "cigar": "402M",
            "tags": {"AS": 398, "de": 0.011},
        },
    ]
    paths = _both_orders(tmp_path, "tie", records)
    res = _run_both(
        paths,
        exon_index,
        junc_unstr,
        strandedness=1,
        lr_max_edit_diff=3.0,
        lr_min_mapq=5,
    )
    assert res["unique_eqc"] == {(0, 1): 1} and res["multi_eqc"] == {}
    assert res["junction_counts"]["chr1:1200-1500"] == pytest.approx(0.5)
    assert res["stats"]["lr_unique_unannotated_loci"] == 1
    assert res["stats"]["low_mapq_unique"] == 0
    _assert_one_bucket_per_read(res)


def test_te_guard_dropped_primary_still_counts_in_the_filter(tmp_path):
    exon_index, junc_unstr, te_mask = _build_toy_annotation()
    # Primary 1200M from 4900 grazes the 200-bp TE tx4 (17% of the read, below the 0.25
    # guard) and nothing else; its secondary sits on the long TE tx5 ~48 edits worse.
    records = [
        {
            "name": "rT",
            "pos": 4900,
            "cigar": "1200M",
            "tags": {"AS": 1180, "de": 0.010},
        },
        {
            "name": "rT",
            "pos": 10001,
            "flag": 256,
            "cigar": "1200M",
            "tags": {"AS": 1000, "de": 0.050},
        },
    ]
    paths = _both_orders(tmp_path, "teg", records)
    res = _run_both(
        paths,
        exon_index,
        junc_unstr,
        strandedness=1,
        lr_max_edit_diff=3.0,
        lr_te_min_frac=0.25,
        te_feature_mask=te_mask,
    )
    assert res["unique_eqc"] == {} and res["multi_eqc"] == {}
    assert res["stats"]["no_feature"] == 1
    _assert_one_bucket_per_read(res)


# ---------------------------------------------------------------------------
# Streaming only when the file is really grouped by read name
# ---------------------------------------------------------------------------

# m1 multimaps (tx0/1 and tx6); u1 sits between its two alignments in coordinate order.
_GROUP_RECS = [
    {
        "name": "m1",
        "chrom": "chr1",
        "pos": 1000,
        "cigar": "201M299N201M",
        "tags": {"AS": 400, "de": 0.002},
    },
    {
        "name": "u1",
        "chrom": "chr1",
        "pos": 10001,
        "cigar": "500M",
        "tags": {"AS": 500, "de": 0.001},
    },
    {
        "name": "m1",
        "chrom": "chr2",
        "pos": 1000,
        "flag": 256,
        "cigar": "201M299N201M",
        "tags": {"AS": 400, "de": 0.002},
    },
]
_GROUP_EXPECT = {"unique_eqc": {(5,): 1}, "multi_eqc": {(0, 1, 6): 1.0}}


def test_go_query_ignored_under_coordinate_sort(tmp_path):
    # samtools 1.6 keeps GO:query after a coordinate sort; such a file must be buffered.
    exon_index, junc_unstr, _ = _build_toy_annotation()
    bam = _make_bam(tmp_path / "co_go.bam", _GROUP_RECS, "coordinate", {"GO": "query"})
    res = majec_core.process_bam_long_read(bam, exon_index, junc_unstr, strandedness=1)
    assert res["stats"]["lr_queryname_streaming"] is False
    assert {k: res[k] for k in _GROUP_EXPECT} == _GROUP_EXPECT
    assert (
        res["stats"]["unique_mapped"] + res["stats"]["multimapped"]
        == res["stats"]["total_reads"]
        == 2
    )


def test_raw_minimap2_go_query_streams(tmp_path):
    # minimap2's raw output: SO:unsorted GO:query, each read's records together.
    exon_index, junc_unstr, _ = _build_toy_annotation()
    grouped = [_GROUP_RECS[0], _GROUP_RECS[2], _GROUP_RECS[1]]
    bam = _make_bam(tmp_path / "raw.bam", grouped, "unsorted", {"GO": "query"})
    res = majec_core.process_bam_long_read(bam, exon_index, junc_unstr, strandedness=1)
    assert res["stats"]["lr_queryname_streaming"] is True
    assert {k: res[k] for k in _GROUP_EXPECT} == _GROUP_EXPECT


def test_falsely_grouped_header_raises(tmp_path):
    # Header says SO:queryname but m1's records are split by u1: stop, don't miscount.
    exon_index, junc_unstr, _ = _build_toy_annotation()
    bam = _make_bam(tmp_path / "liar.bam", _GROUP_RECS, "queryname")
    with pytest.raises(ValueError, match="grouped by read name"):
        majec_core.process_bam_long_read(bam, exon_index, junc_unstr, strandedness=1)


def test_unnamed_reads_are_counted_separately(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    recs = [
        {
            "name": "*",
            "pos": 1000,
            "cigar": "201M299N201M",
            "tags": {"AS": 400, "de": 0.002},
        },
        {"name": "*", "pos": 5001, "cigar": "150M", "tags": {"AS": 150, "de": 0.002}},
        {"name": "*", "pos": 10001, "cigar": "500M", "tags": {"AS": 500, "de": 0.001}},
    ]
    for order in ("coordinate", "queryname"):
        bam = _make_bam(tmp_path / f"unnamed_{order}.bam", recs, order)
        res = majec_core.process_bam_long_read(
            bam, exon_index, junc_unstr, strandedness=1
        )
        assert res["multi_eqc"] == {}
        assert res["unique_eqc"] == {(0, 1): 1, (4,): 1, (5,): 1}
        assert res["stats"]["lr_unnamed_reads"] == 3


def test_name_collision_is_reported(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    recs = [
        {"name": "dup", "pos": 5001, "cigar": "150M", "tags": {"AS": 150, "de": 0.002}},
        {
            "name": "dup",
            "pos": 10001,
            "cigar": "500M",
            "tags": {"AS": 500, "de": 0.001},
        },
    ]
    bam = _make_bam(tmp_path / "dup.bam", recs, "coordinate")
    res = majec_core.process_bam_long_read(bam, exon_index, junc_unstr, strandedness=1)
    assert res["stats"]["lr_name_collisions"] == 1


# ---------------------------------------------------------------------------
# Streaming and the coordinate buffer give bit-identical results
# ---------------------------------------------------------------------------


def test_streaming_and_buffer_bit_identical_with_fractional_weights(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    rng = np.random.default_rng(11)
    loci = [  # (chrom, pos, cigar): tx0/1 spliced, tx6 spliced, tx5 unspliced
        ("chr1", 1000, "201M299N201M"),
        ("chr2", 1000, "201M299N201M"),
        ("chr1", 10001, "402M"),
    ]
    recs = []
    for i in range(400):
        k = 2 + (i % 2)  # NH 2 or 3, interleaved: junction weights 1/2 and 1/3
        for j, li in enumerate(rng.permutation(3)[:k]):
            chrom, pos, cigar = loci[li]
            recs.append(
                {
                    "name": f"r{i:04d}",
                    "chrom": chrom,
                    "pos": pos,
                    "cigar": cigar,
                    "flag": 0 if j == 0 else 256,
                    "tags": {
                        "AS": int(rng.integers(300, 400)),
                        "de": float(rng.uniform(0.001, 0.01)),
                    },
                }
            )
    paths = _both_orders(tmp_path, "par", recs)
    for scoring in (False, True):
        res = _run_both(
            paths, exon_index, junc_unstr, strandedness=1, use_alignment_scoring=scoring
        )  # asserts exact equality
        assert res["stats"]["multimapped"] == 400
        assert sum(res["multi_eqc"].values()) == pytest.approx(400.0)


def test_filter_fallback_independent_of_alignment_order(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    # No AS tags. X (tx5): E = 10, de 0.010. Y (tx4): de 0.005 but E = 65 (clipped).
    # The de filter keeps only Y, the edit filter only X: every alignment is dropped
    # and one must be kept -- the same one whatever the record order (lowest E: X).
    X = {"name": "rf", "pos": 10001, "cigar": "1000M", "tags": {"de": 0.010}}
    Y = {"name": "rf", "pos": 5001, "cigar": "600M", "tags": {"de": 0.005}}
    out = []
    for tag, (a, b) in (("xy", (X, Y)), ("yx", (Y, X))):
        first, second = dict(a), dict(b, flag=256)
        bam = _make_bam(tmp_path / f"fb_{tag}.bam", [first, second], "queryname")
        out.append(
            majec_core.process_bam_long_read(
                bam,
                exon_index,
                junc_unstr,
                strandedness=1,
                lr_max_de_diff=0.001,
                lr_max_edit_diff=3.0,
            )
        )
    assert out[0]["unique_eqc"] == out[1]["unique_eqc"] == {(5,): 1}


# ---------------------------------------------------------------------------
# Small semantics fixes
# ---------------------------------------------------------------------------


def test_te_fraction_uses_merged_block_length(tmp_path):
    exon_index, junc_unstr, te_mask = _build_toy_annotation()
    # 100M20D100M from 5148: one merged block 5148-5367 (220 bp, 200 M bases) that
    # overlaps the TE tx4 (5000-5199) by 52 bp. 52/220 < 0.25 (52/200 would pass).
    recs = [
        {
            "name": "rd",
            "pos": 5148,
            "cigar": "100M20D100M",
            "tags": {"AS": 180, "de": 0.01},
        }
    ]
    bam = _make_bam(tmp_path / "tefrac.bam", recs)
    res = majec_core.process_bam_long_read(
        bam,
        exon_index,
        junc_unstr,
        strandedness=1,
        lr_te_min_frac=0.25,
        te_feature_mask=te_mask,
    )
    assert res["unique_eqc"] == {} and res["stats"]["no_feature"] == 1


def test_as_filter_keeps_alignments_without_as(tmp_path):
    exon_index, junc_unstr, _ = _build_toy_annotation()
    recs = [
        {"name": "ra", "pos": 10001, "cigar": "402M", "tags": {"AS": 500}},
        {"name": "ra", "pos": 1000, "flag": 256, "cigar": "201M299N201M", "tags": {}},
    ]
    bam = _make_bam(tmp_path / "noas.bam", recs, "queryname")
    res = majec_core.process_bam_long_read(
        bam, exon_index, junc_unstr, strandedness=1, lr_score_ratio=0.9
    )
    assert res["unique_eqc"] == {} and res["multi_eqc"] == {(0, 1, 5): 1.0}


def test_negative_lr_max_de_diff_rejected(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    data = Path(__file__).parent / "data"
    code = "import sys; from majec.pipeline import main; sys.argv=['majec_run_pipeline']+sys.argv[1:]; main()"
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "--annotation",
            str(data / "demo_singleend_annotation.pkl.gz"),
            "--bams",
            str(data / "demo_singleend.bam"),
            "--long_read",
            "--lr_max_de_diff",
            "-0.1",
            "--prefix",
            str(tmp_path / "x"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert r.returncode == 1 and "--lr_max_de_diff must be >= 0" in (
        r.stdout + r.stderr
    )
