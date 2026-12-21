"""Unit tests for sample_qc, size-factor, covariate, and TE-context integration in deseq2.py."""

import json
import os
import shutil
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from majec.analysis import deseq2 as D


def _make_qc_df(
    sample_ids,
    te_can,
    intronic,
    spliced,
    a2s=None,
    ea=0.02,
    ig=0.05,
    mode="short_read",
    strandedness=1,
    struct_rna=1.0,
):
    n = len(sample_ids)
    a2s_vals = [0.10] * n if a2s is None else list(a2s)
    return pd.DataFrame(
        {
            "sample_id_int": list(range(n)),
            "sample": list(sample_ids),
            "mode": [mode] * n if isinstance(mode, str) else list(mode),
            "strandedness": (
                [strandedness] * n
                if isinstance(strandedness, int)
                else list(strandedness)
            ),
            "n_primary_reads": [40_000_000] * n,
            "n_gene_assigned": [20_000_000] * n,
            "n_no_feature": [6_000_000] * n,
            "spliced_frac_non_te": [0.35] * n,
            "gene_spliced_frac": list(spliced),
            "intronic_non_te_sense_ratio": list(intronic),
            "intronic_antisense_ratio": [i * a for i, a in zip(intronic, a2s_vals)],
            "exonic_antisense_ratio": [ea] * n,
            "intronic_antisense_to_sense": a2s_vals,
            "intergenic_non_te_ratio": [ig] * n,
            "te_pct_all": [t + struct_rna for t in te_can],
            "te_pct_canonical": list(te_can),
            "te_pct_satellite": [0.05] * n,
            "rmsk_structural_rna_pct": [struct_rna] * n,
            "te_ctx_intronic_sense_pct": [65.0] * n,
            "te_ctx_intergenic_pct": [13.0] * n,
            "intergenic_to_intronic_te_ratio": [0.20] * n,
            "top_rmsk_subfamily": ["L1PA2:L1:LINE"] * n,
        }
    )


def test_evaluate_comparison_qc_control_coupling_and_arm_shift():
    # 5 control + 5 case; control arm has strong pre-mRNA/TE coupling, AND case arm
    # has a 2x higher intronic sense ratio than control (between-arm confound shift).
    samples = [f"Ctrl_{i}" for i in range(5)] + [f"Case_{i}" for i in range(5)]
    qc_df = _make_qc_df(
        samples,
        te_can=[7.5, 9.0, 10.5, 12.0, 18.0, 19.0, 21.0, 23.0, 25.0, 27.0],
        intronic=[0.14, 0.17, 0.20, 0.23, 0.36, 0.42, 0.46, 0.50, 0.54, 0.58],
        spliced=[0.42, 0.40, 0.38, 0.36, 0.33, 0.32, 0.31, 0.30, 0.29, 0.28],
    )
    comparisons = [("Drug_vs_Veh", "Drug_vs_Veh_case", "Drug_vs_Veh_control")]
    group_map = {
        "Drug_vs_Veh_control": [0, 1, 2, 3, 4],
        "Drug_vs_Veh_case": [5, 6, 7, 8, 9],
    }

    summary, notices = D.evaluate_comparison_qc(
        qc_df, comparisons, group_map, qc_covariate="intronic_ratio"
    )
    codes = {n["code"] for n in notices}
    assert "pre_mrna_te_coupling" in codes
    assert "control_arm_pre_mrna_coupling" in codes
    assert "arm_pre_mrna_shift" in codes
    # Intronic ratio is strongly collinear with case vs control here
    assert "covariate_collinear_with_group" in codes
    assert summary.loc[0, "control_r_intronic"] > 0.99
    assert summary.loc[0, "control_loo_min_r"] > 0.95
    assert summary.loc[0, "intronic_shift_ratio"] > 2.0
    assert summary.loc[0, "intronic_mwu_pval"] < 0.05


def test_evaluate_comparison_qc_gdna_arm_and_mixed_protocol():
    samples = [f"C{i}" for i in range(5)] + [f"T{i}" for i in range(5)]
    qc_df = _make_qc_df(
        samples,
        te_can=[5.0, 8.0, 11.0, 15.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0],
        intronic=[0.15] * 10,
        spliced=[0.40] * 10,
        a2s=[0.08, 0.14, 0.22, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65],
        ig=0.25,
    )
    comparisons = [("G_vs_C", "G_vs_C_case", "G_vs_C_control")]
    group_map = {"G_vs_C_control": [0, 1, 2, 3, 4], "G_vs_C_case": [5, 6, 7, 8, 9]}
    _, notices = D.evaluate_comparison_qc(qc_df, comparisons, group_map)
    codes = {n["code"] for n in notices}
    assert "control_arm_gdna_coupling" in codes
    assert "arm_gdna_shift" in codes
    assert "gdna_te_coupling" in codes

    # Mixing short_read and long_read inside one comparison raises mixed_library_protocol
    qc_mixed = qc_df.copy()
    qc_mixed.loc[5:, "mode"] = "long_read"
    _, notices_m = D.evaluate_comparison_qc(qc_mixed, comparisons, group_map)
    assert "mixed_library_protocol" in {n["code"] for n in notices_m}

    # Tiny antisense/sense wobble (< COUPLING_MIN_ANTISENSE_SPAN = 0.02) must NOT fire gDNA coupling
    qc_wobble = _make_qc_df(
        samples,
        te_can=[5.0, 8.0, 11.0, 15.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0],
        intronic=[0.15] * 10,
        spliced=[0.40] * 10,
        a2s=[0.200, 0.202, 0.204, 0.206, 0.208, 0.210, 0.212, 0.214, 0.216, 0.218],
        ig=0.05,
    )
    _, notices_w = D.evaluate_comparison_qc(qc_wobble, comparisons, group_map)
    assert "control_arm_gdna_coupling" not in {n["code"] for n in notices_w}


def test_annotate_te_host_and_nearest_genes_orientations_and_tiebreak():
    gene_spans = pd.DataFrame(
        [
            # Two overlapping '+' genes on chr1: HOST_HIGH has higher expression
            {
                "gene_id": "HOST_LOW",
                "chr": "chr1",
                "strand": "+",
                "start": 1000,
                "end": 9000,
                "mean_count": 5.0,
            },
            {
                "gene_id": "HOST_HIGH",
                "chr": "chr1",
                "strand": "+",
                "start": 1500,
                "end": 8500,
                "mean_count": 500.0,
            },
            # '-' gene downstream on chr1
            {
                "gene_id": "GENE_MINUS",
                "chr": "chr1",
                "strand": "-",
                "start": 30000,
                "end": 40000,
                "mean_count": 100.0,
            },
        ]
    )
    te_df = pd.DataFrame(
        [
            # Intronic sense inside HOST_LOW & HOST_HIGH -> must pick HOST_HIGH
            {
                "chr": "chr1",
                "start": 3000,
                "end": 3500,
                "strand": "+",
                "genomic_context": "intronic_sense",
            },
            # Intronic antisense opposite HOST_HIGH ('-' TE on '+' gene)
            {
                "chr": "chr1",
                "start": 3000,
                "end": 3500,
                "strand": "-",
                "genomic_context": "intronic_antisense",
            },
            # 1 kb right of '+' HOST_HIGH on '+' -> downstream_sense (readthrough)
            {
                "chr": "chr1",
                "start": 10000,
                "end": 10500,
                "strand": "+",
                "genomic_context": "near_gene_5kb",
            },
            # 1 kb right of '+' HOST_HIGH on '-' -> downstream_antisense
            {
                "chr": "chr1",
                "start": 10000,
                "end": 10500,
                "strand": "-",
                "genomic_context": "near_gene_5kb",
            },
            # 2 kb left of '-' GENE_MINUS (27500..28000) on '-' -> downstream_sense for '-' gene!
            {
                "chr": "chr1",
                "start": 27500,
                "end": 28000,
                "strand": "-",
                "genomic_context": "near_gene_5kb",
            },
            # 3 kb right of '-' GENE_MINUS (43000..43500) on '-' -> upstream_sense for '-' gene!
            {
                "chr": "chr1",
                "start": 43000,
                "end": 43500,
                "strand": "-",
                "genomic_context": "near_gene_5kb",
            },
            # Legacy DB (empty genomic_context) overlapping HOST_HIGH -> still resolves host
            {
                "chr": "chr1",
                "start": 4000,
                "end": 4200,
                "strand": "+",
                "genomic_context": "",
            },
        ],
        index=[
            "TE_is",
            "TE_ia",
            "TE_ds_p",
            "TE_da_p",
            "TE_ds_m",
            "TE_us_m",
            "TE_legacy",
        ],
    )

    out = D._annotate_te_host_and_nearest_genes(te_df, gene_spans)
    assert out.loc["TE_is", "host_gene_id"] == "HOST_HIGH"
    assert out.loc["TE_ia", "host_gene_id"] == "HOST_HIGH"
    assert (
        out.loc["TE_ds_p", "nearest_gene_id"] == "HOST_LOW"
    )  # end 9000 is closer than 8500 (1000 vs 1500 bp)
    assert out.loc["TE_ds_p", "nearest_gene_dist_bp"] == 1000
    assert out.loc["TE_ds_p", "nearest_gene_rel"] == "downstream_sense"
    assert out.loc["TE_da_p", "nearest_gene_rel"] == "downstream_antisense"
    assert out.loc["TE_ds_m", "nearest_gene_id"] == "GENE_MINUS"
    assert out.loc["TE_ds_m", "nearest_gene_dist_bp"] == 2000
    assert out.loc["TE_ds_m", "nearest_gene_rel"] == "downstream_sense"
    assert out.loc["TE_us_m", "nearest_gene_id"] == "GENE_MINUS"
    assert out.loc["TE_us_m", "nearest_gene_dist_bp"] == 3000
    assert out.loc["TE_us_m", "nearest_gene_rel"] == "upstream_sense"
    assert out.loc["TE_legacy", "host_gene_id"] == "HOST_HIGH"


def _build_mini_deseq_db(db_path, with_sample_qc=True):
    con = sqlite3.connect(db_path)
    samples = [f"Veh_{i}" for i in range(5)] + [f"Drug_{i}" for i in range(5)]
    pd.DataFrame(
        {
            "sample_id_int": list(range(10)),
            "sample_id": samples,
            "arm": ["Vehicle"] * 5 + ["Drug"] * 5,
            "batch": ["B1", "B2", "B1", "B2", "B1"] * 2,
        }
    ).to_sql("sample_metadata", con, index=False, if_exists="replace")

    if with_sample_qc:
        qc = _make_qc_df(
            samples,
            te_can=[8.0, 9.5, 11.0, 12.5, 22.0, 10.0, 11.5, 12.0, 13.5, 15.0],
            intronic=[0.15, 0.19, 0.22, 0.25, 0.55, 0.18, 0.21, 0.23, 0.26, 0.29],
            spliced=[0.40, 0.39, 0.38, 0.37, 0.34, 0.39, 0.38, 0.37, 0.36, 0.35],
        ).drop(columns=["sample"])
        qc.to_sql("sample_qc", con, index=False, if_exists="replace")

    # 30 genes spanning wide expression range + 17 TE loci (15 canonical + 1 Satellite + 1 7SLRNA)
    tx_rows = []
    tid_map = []
    tid = 0
    for g in range(30):
        gname = f"GENE_{g}"
        tname = f"TX_{g}"
        start = 10_000 + g * 50_000
        tx_rows.append(
            {
                "transcript_id_int": tid,
                "transcript_id_str": tname,
                "gene_id": gname,
                "chr": "chr1",
                "strand": "+",
                "start": start,
                "end": start + 10_000,
                "feature_type": "gene",
                "genomic_context": None,
            }
        )
        tid_map.append({"transcript_id_int": tid, "transcript_id_str": tname})
        tid += 1

    te_specs = [
        ("TE_host_up_1", "L1PA2:L1:LINE", 12_000, 12_500, "+", "intronic_sense"),
        ("TE_host_up_2", "L1PA2:L1:LINE", 13_000, 13_500, "+", "intronic_sense"),
        ("TE_intr_flat_1", "AluY:Alu:SINE", 62_000, 62_300, "+", "intronic_sense"),
        ("TE_intr_flat_2", "AluY:Alu:SINE", 112_000, 112_300, "+", "intronic_sense"),
        ("TE_readthru_1", "MIRb:MIR:SINE", 21_000, 21_300, "+", "near_gene_5kb"),
        (
            "TE_interg_up_1",
            "ERVK:ERVK:LTR",
            2_900_000,
            2_902_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_up_2",
            "ERVK:ERVK:LTR",
            2_920_000,
            2_922_000,
            "-",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_1",
            "HERVH:ERV1:LTR",
            2_950_000,
            2_952_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_2",
            "HERVH:ERV1:LTR",
            2_970_000,
            2_972_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_3",
            "L1HS:L1:LINE",
            2_990_000,
            2_995_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_4",
            "L1PA3:L1:LINE",
            3_010_000,
            3_012_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_5",
            "AluSx:Alu:SINE",
            3_020_000,
            3_020_300,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_6",
            "THE1B:ERVL-MaLR:LTR",
            3_030_000,
            3_030_500,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_7",
            "MER20:hAT-Charlie:DNA",
            3_040_000,
            3_040_400,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_interg_bg_8",
            "LTR12C:ERV1:LTR",
            3_050_000,
            3_051_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_sat_1",
            "HSATII:centr:Satellite",
            3_100_000,
            3_102_000,
            "+",
            "intergenic_gt5kb",
        ),
        (
            "TE_7sl_1",
            "7SLRNA:srpRNA:srpRNA",
            3_200_000,
            3_200_300,
            "+",
            "intergenic_gt5kb",
        ),
    ]
    # Mirror real MAJEC DB schema: transcript_annotations.gene_id stores the bare
    # RepeatMasker subfamily name (`L1PA2`), while aggregated_counts_tpm.group_id
    # stores `name:family:class` (`L1PA2:L1:LINE`).
    agg_id_by_tid = {}
    for locus, subfam, s, e, strand, ctx in te_specs:
        bare_name = subfam.split(":", 1)[0]
        tx_rows.append(
            {
                "transcript_id_int": tid,
                "transcript_id_str": locus,
                "gene_id": bare_name,
                "chr": "chr1",
                "strand": strand,
                "start": s,
                "end": e,
                "feature_type": "te",
                "genomic_context": ctx,
            }
        )
        agg_id_by_tid[tid] = subfam
        tid_map.append({"transcript_id_int": tid, "transcript_id_str": locus})
        tid += 1

    pd.DataFrame(tx_rows).to_sql(
        "transcript_annotations", con, index=False, if_exists="replace"
    )
    pd.DataFrame(tid_map).to_sql(
        "transcript_id_map", con, index=False, if_exists="replace"
    )
    con.execute("CREATE INDEX idx_ta_gid ON transcript_annotations(gene_id)")
    con.execute("CREATE INDEX idx_ta_tstr ON transcript_annotations(transcript_id_str)")

    rng = np.random.default_rng(42)
    gene_means = {f"GENE_{g}": float(50 * (1.14**g)) for g in range(30)}
    gene_means["GENE_0"] = 200.0
    gene_means["GENE_1"] = 250.0
    tx_counts = []
    agg_acc = {}
    for sid in range(10):
        is_drug = sid >= 5
        for row in tx_rows:
            t_int = row["transcript_id_int"]
            t_str = row["transcript_id_str"]
            gid = row["gene_id"]
            if row["feature_type"] == "gene":
                # GENE_0 is strongly upregulated (4x) in Drug -> drives TE_host_up_1/2
                base = 900.0 if (gid == "GENE_0" and is_drug) else gene_means[gid]
            elif t_str in ("TE_host_up_1", "TE_host_up_2"):
                base = 450.0 if is_drug else 100.0
            elif t_str in ("TE_interg_up_1", "TE_interg_up_2"):
                base = 700.0 if is_drug else 80.0
            elif t_str == "TE_7sl_1":
                base = 1200.0
            else:
                base = 80.0 + (t_int % 10) * 40.0
            # Gamma-Poisson (negative binomial) with modest biological overdispersion
            lam = rng.gamma(shape=25.0, scale=base / 25.0)
            cnt = float(max(10, rng.poisson(lam)))
            tx_counts.append(
                {
                    "sample_id_int": sid,
                    "transcript_id_int": t_int,
                    "count": cnt,
                    "tpm": cnt,
                }
            )
            agg_gid = agg_id_by_tid.get(t_int, gid)
            agg_acc[(sid, agg_gid)] = agg_acc.get((sid, agg_gid), 0.0) + cnt

    pd.DataFrame(tx_counts).to_sql(
        "final_counts_tpm", con, index=False, if_exists="replace"
    )
    pd.DataFrame(
        [
            {"sample_id_int": sid, "group_id": gid, "count": cnt, "tpm": cnt}
            for (sid, gid), cnt in agg_acc.items()
        ]
    ).to_sql("aggregated_counts_tpm", con, index=False, if_exists="replace")
    con.commit()
    con.close()


def test_prepare_deseq2_gene_and_transcript_packages(tmp_path, monkeypatch):
    db_path = tmp_path / "mini.db"
    _build_mini_deseq_db(db_path, with_sample_qc=True)
    cmp_path = tmp_path / "cmp.txt"
    cmp_path.write_text("Drug_vs_Veh; arm=Drug; arm=Vehicle\n")

    # 1. Gene-level package with --size_factor_mode both --qc_covariate intronic_ratio
    out_gene = tmp_path / "out_gene"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_gene),
            "--level",
            "gene",
            "--min_cpm",
            "0",
            "--min_samples",
            "1",
            "--size_factor_mode",
            "both",
            "--qc_covariate",
            "intronic_ratio",
        ],
    )
    D.main()

    coldata_g = pd.read_csv(out_gene / "gene_coldata.tsv", sep="\t", index_col=0)
    assert "qc_intronic_non_te_sense_ratio" in coldata_g.columns
    assert "qc_te_pct_canonical" in coldata_g.columns

    fmeta_g = pd.read_csv(out_gene / "gene_feature_metadata.tsv", sep="\t", index_col=0)
    assert fmeta_g.loc["GENE_0", "feature_type"] == "gene"
    assert fmeta_g.loc["L1PA2:L1:LINE", "feature_type"] == "te"
    assert fmeta_g.loc["L1PA2:L1:LINE", "is_canonical_te"] == 1
    assert fmeta_g.loc["7SLRNA:srpRNA:srpRNA", "is_canonical_te"] == 0
    assert fmeta_g.loc["HSATII:centr:Satellite", "is_canonical_te"] == 0

    qc_sum = pd.read_csv(out_gene / "gene_qc_summary.tsv", sep="\t")
    assert qc_sum.loc[0, "comparison"] == "Drug_vs_Veh"
    notices = json.loads((out_gene / "gene_qc_notices.json").read_text())
    assert "control_arm_pre_mrna_coupling" in {n["code"] for n in notices}

    r_code_g = (out_gene / "gene_run_deseq2.R").read_text()
    assert "qc_covariate_z" in r_code_g
    assert "TE_internal_DESeq2_results.csv" in r_code_g
    assert "majec_estimate_size_factors" in r_code_g

    # 2. Transcript-level package with host-gene check & --size_factor_mode both
    out_tx = tmp_path / "out_tx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_tx),
            "--level",
            "transcript",
            "--min_cpm",
            "0",
            "--min_samples",
            "1",
            "--size_factor_mode",
            "both",
        ],
    )
    D.main()

    fmeta_t = pd.read_csv(
        out_tx / "transcript_feature_metadata.tsv", sep="\t", index_col=0
    )
    assert fmeta_t.loc["TE_host_up_1", "host_gene_id"] == "GENE_0"
    assert fmeta_t.loc["TE_host_up_1", "genomic_context"] == "intronic_sense"
    assert fmeta_t.loc["TE_host_up_1", "rmsk_class"] == "LINE"
    assert fmeta_t.loc["TE_host_up_1", "is_canonical_te"] == 1
    assert fmeta_t.loc["TE_sat_1", "rmsk_class"] == "Satellite"
    assert fmeta_t.loc["TE_sat_1", "is_canonical_te"] == 0
    assert fmeta_t.loc["TE_7sl_1", "rmsk_class"] == "srpRNA"
    assert fmeta_t.loc["TE_7sl_1", "is_canonical_te"] == 0
    assert fmeta_t.loc["TE_readthru_1", "nearest_gene_id"] == "GENE_0"
    assert fmeta_t.loc["TE_readthru_1", "nearest_gene_rel"] == "downstream_sense"
    assert fmeta_t.loc["TE_interg_up_1", "genomic_context"] == "intergenic_gt5kb"
    assert (out_tx / "transcript_host_gene_counts.tsv").exists()

    host_cts = pd.read_csv(
        out_tx / "transcript_host_gene_counts.tsv", sep="\t", index_col=0
    )
    assert "GENE_0" in host_cts.index
    assert "L1PA2:L1:LINE" not in host_cts.index
    assert "7SLRNA:srpRNA:srpRNA" not in host_cts.index
    assert "HSATII:centr:Satellite" not in host_cts.index

    r_code_t = (out_tx / "transcript_run_deseq2.R").read_text()
    assert "majec_annotate_host_coupling" in r_code_t
    assert "host_gene_counts.tsv" in r_code_t


def test_prepare_deseq2_old_db_without_sample_qc(tmp_path, monkeypatch):
    db_path = tmp_path / "old.db"
    _build_mini_deseq_db(db_path, with_sample_qc=False)
    cmp_path = tmp_path / "cmp.txt"
    cmp_path.write_text("Drug_vs_Veh; arm=Drug; arm=Vehicle\n")

    # Without --qc_covariate: runs cleanly even when sample_qc table is absent
    out_ok = tmp_path / "out_ok"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_ok),
            "--level",
            "gene",
            "--min_cpm",
            "0",
            "--min_samples",
            "1",
        ],
    )
    D.main()
    r_code = (out_ok / "gene_run_deseq2.R").read_text()
    # Default --size_factor_mode all: size factors from every feature
    assert "sf_control_mask <- NULL" in r_code
    assert 'sf_label <- "all"' in r_code
    assert not (out_ok / "gene_qc_summary.tsv").exists()

    # With --qc_covariate intronic_ratio: exits cleanly with error
    out_err = tmp_path / "out_err"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_err),
            "--level",
            "gene",
            "--qc_covariate",
            "intronic_ratio",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        D.main()
    assert exc.value.code == 1


def _find_rscript_with_deseq2():
    candidates = []
    env_r = os.environ.get("MAJEC_TEST_RSCRIPT")
    if env_r:
        candidates.append(env_r)
    which_r = shutil.which("Rscript")
    if which_r and which_r not in candidates:
        candidates.append(which_r)
    for rscript in candidates:
        if not os.path.isfile(rscript):
            continue
        chk = subprocess.run(
            [
                rscript,
                "-e",
                'quit(status=ifelse(requireNamespace("DESeq2", quietly=TRUE), 0, 1))',
            ],
            capture_output=True,
            text=True,
        )
        if chk.returncode == 0:
            return rscript
    return None


def test_r_execution_gene_and_transcript_end_to_end(tmp_path, monkeypatch):
    rscript = _find_rscript_with_deseq2()
    if rscript is None:
        pytest.skip(
            "Rscript with DESeq2 not available (set MAJEC_TEST_RSCRIPT to enable)"
        )

    db_path = tmp_path / "mini_r.db"
    _build_mini_deseq_db(db_path, with_sample_qc=True)
    cmp_path = tmp_path / "cmp.txt"
    cmp_path.write_text("Drug_vs_Veh; arm=Drug; arm=Vehicle\n")

    # 1. Gene-level: --size_factor_mode both --qc_covariate intronic_ratio
    out_gene = tmp_path / "r_gene"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_gene),
            "--level",
            "gene",
            "--min_cpm",
            "0",
            "--min_samples",
            "1",
            "--size_factor_mode",
            "both",
            "--qc_covariate",
            "intronic_ratio",
        ],
    )
    D.main()
    res_g = subprocess.run(
        [rscript, "gene_run_deseq2.R"], cwd=out_gene, capture_output=True, text=True
    )
    assert (
        res_g.returncode == 0
    ), f"Gene R script failed:\n{res_g.stdout}\n{res_g.stderr}"
    df_g = pd.read_csv(out_gene / "gene_Drug_vs_Veh_DESeq2_results.csv").set_index(
        "feature_id"
    )
    df_g_te = pd.read_csv(
        out_gene / "gene_Drug_vs_Veh_TE_internal_DESeq2_results.csv"
    ).set_index("feature_id")
    assert df_g.loc["GENE_0", "log2FoldChange"] > 1.0
    assert pd.isna(df_g.loc["GENE_0", "TE_internal_log2FoldChange"])
    assert pd.notna(df_g.loc["ERVK:ERVK:LTR", "TE_internal_log2FoldChange"])
    assert "ERVK:ERVK:LTR" in df_g_te.index
    assert "GENE_0" not in df_g_te.index

    # 2. Transcript-level: --size_factor_mode both (with host-gene DESeq2 pass)
    out_tx = tmp_path / "r_tx"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_tx),
            "--level",
            "transcript",
            "--min_cpm",
            "0",
            "--min_samples",
            "1",
            "--size_factor_mode",
            "both",
        ],
    )
    D.main()
    res_t = subprocess.run(
        [rscript, "transcript_run_deseq2.R"], cwd=out_tx, capture_output=True, text=True
    )
    assert (
        res_t.returncode == 0
    ), f"Transcript R script failed:\n{res_t.stdout}\n{res_t.stderr}"
    df_t = pd.read_csv(out_tx / "transcript_Drug_vs_Veh_DESeq2_results.csv").set_index(
        "feature_id"
    )
    assert (out_tx / "transcript_Drug_vs_Veh_TE_internal_DESeq2_results.csv").exists()
    # Intronic sense TE inside strongly upregulated GENE_0 -> HOST_COUPLED
    assert df_t.loc["TE_host_up_1", "host_gene_id"] == "GENE_0"
    assert bool(df_t.loc["TE_host_up_1", "host_coupled"]) is True
    assert df_t.loc["TE_host_up_1", "te_context_flag"] == "HOST_COUPLED"
    assert df_t.loc["TE_host_up_1", "host_gene_log2FoldChange"] > 1.0
    # Intronic sense TE inside flat expressed GENE_1 -> INTRONIC_SENSE_EXPRESSED_HOST
    assert df_t.loc["TE_intr_flat_1", "host_gene_id"] == "GENE_1"
    assert bool(df_t.loc["TE_intr_flat_1", "host_coupled"]) is False
    assert (
        df_t.loc["TE_intr_flat_1", "te_context_flag"] == "INTRONIC_SENSE_EXPRESSED_HOST"
    )
    # Downstream sense near_gene_5kb TE behind expressed GENE_0 -> READTHROUGH_CANDIDATE
    assert df_t.loc["TE_readthru_1", "nearest_gene_id"] == "GENE_0"
    assert df_t.loc["TE_readthru_1", "te_context_flag"] == "READTHROUGH_CANDIDATE"
    assert df_t.loc["TE_readthru_1", "host_gene_log2FoldChange"] > 1.0
    # Intergenic >5kb upregulated TE -> INTERGENIC
    assert df_t.loc["TE_interg_up_1", "te_context_flag"] == "INTERGENIC"
    assert pd.isna(df_t.loc["TE_interg_up_1", "host_coupled"])
    assert pd.notna(df_t.loc["TE_interg_up_1", "TE_internal_log2FoldChange"])

    # 3. Transcript-level: --size_factor_mode te --no_host_gene_check
    out_te = tmp_path / "r_te_only"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "majec_prepare_deseq2",
            "--db",
            str(db_path),
            "--comparisons_file",
            str(cmp_path),
            "--output_dir",
            str(out_te),
            "--level",
            "transcript",
            "--min_cpm",
            "0",
            "--min_samples",
            "1",
            "--size_factor_mode",
            "te",
            "--no_host_gene_check",
        ],
    )
    D.main()
    assert not (out_te / "transcript_host_gene_counts.tsv").exists()
    res_te = subprocess.run(
        [rscript, "transcript_run_deseq2.R"], cwd=out_te, capture_output=True, text=True
    )
    assert (
        res_te.returncode == 0
    ), f"TE-only R script failed:\n{res_te.stdout}\n{res_te.stderr}"
    df_te = pd.read_csv(out_te / "transcript_Drug_vs_Veh_DESeq2_results.csv").set_index(
        "feature_id"
    )
    assert set(df_te["feature_type"].unique()) == {"te"}
    assert "TX_0" not in df_te.index
