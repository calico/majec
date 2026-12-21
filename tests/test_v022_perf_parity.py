"""Unit and integration parity tests for MAJEC 0.2.2 speed & memory optimizations."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from majec.pipeline import (
    _aggregate_by_map,
    calculate_tpm,
)
from majec.utils.confidence_utils import (
    build_locus_group_arrays,
    calculate_confidence_metrics,
    calculate_differential_confidence_vectorized,
    calculate_entropy_confidence_streaming,
    calculate_junction_read_discord,
    decode_dataframe_columns,
    decode_transcript_ids,
    track_assignment_entropy_vectorized,
)
from majec.utils.group_confidence import (
    build_group_csr_index,
    calculate_aggregated_confidence_metrics_parallel_optimized,
    process_sample_vectorized,
)
from majec.utils.pipeline_utils import (
    encode_eqc_groups_for_em,
    expectation_step_grouped,
)


class TestEMEncodedParity:
    def test_bit_identical_e_step(self):
        rng = np.random.default_rng(42)
        n_total = 100
        active = np.array([0, 2, 5, 7, 11, 19, 23, 41, 55, 88], dtype=np.int64)
        priors = pd.Series(rng.uniform(0.0, 50.0, size=len(active)), index=active)
        priors.iloc[2] = 0.0
        priors.iloc[3] = 0.0

        grouped = {
            (0,): 15,
            (2, 5): 30,
            (2, 7): 12,  # both zero -> uniform fallback if 7 is also 0
            (5, 11, 19, 23): 105,
            (41, 55, 88, 999): 17,  # 999 out of range
        }
        priors.loc[7] = 0.0

        feat_to_pos = np.full(n_total, -1, dtype=np.int64)
        feat_to_pos[active] = np.arange(len(active), dtype=np.int64)

        # Restrict dict features to valid IDs in priors for direct comparison,
        # and also test out-of-range behavior directly:
        enc = encode_eqc_groups_for_em(grouped, feat_to_pos)

        ref = expectation_step_grouped(grouped, priors)
        got = expectation_step_grouped(enc, priors)
        pd.testing.assert_series_equal(got, ref, check_exact=True)

        # Also test custom pseudo_count
        ref_p = expectation_step_grouped(grouped, priors, pseudo_count=1e-4)
        got_p = expectation_step_grouped(enc, priors, pseudo_count=1e-4)
        pd.testing.assert_series_equal(got_p, ref_p, check_exact=True)


class TestStreamingEntropyParity:
    def test_matches_legacy_dict_entropy(self):
        priors = pd.Series(
            [0.0, 25.0, 10.0, 5.0, 0.5, 40.0, 12.0],
            index=np.arange(7),
            name="sample_test",
        )
        unique_groups = {
            (1,): 20,  # singleton -> exact entropy 0 if alone
            (2, 3): 15,
            (2, 3, 4): 9,  # 4 is below min_expression=1.0 but contributes weight!
            (5,): 40,
            (2, 6): 0,  # zero-read edge case
        }
        multi_groups = {
            frozenset({6}): 4,
            frozenset({2, 3, 6}): 18,
            frozenset({0, 4}): 10,  # neither >= 1.0
        }

        legacy_assign = track_assignment_entropy_vectorized(
            unique_groups, multi_groups, priors, min_expression=1.0
        )
        legacy_conf = calculate_confidence_metrics(
            legacy_assign, priors, min_count_threshold=1.0
        )
        stream_conf = calculate_entropy_confidence_streaming(
            unique_groups,
            multi_groups,
            priors,
            min_expression=1.0,
            min_count_threshold=1.0,
        )

        assert set(stream_conf.keys()) == set(legacy_conf.keys())
        # Transcript 1 & 5 have single source -> must be exact 0.0 entropy & 1.0 confidence
        assert stream_conf[1]["entropy"] == 0.0
        assert stream_conf[1]["confidence_score"] == 1.0
        assert stream_conf[5]["entropy"] == 0.0
        assert stream_conf[5]["confidence_score"] == 1.0

        for tid in legacy_conf:
            for k, v_ref in legacy_conf[tid].items():
                v_got = stream_conf[tid][k]
                if isinstance(v_ref, int):
                    assert v_got == v_ref
                else:
                    assert v_got == pytest.approx(v_ref, abs=1e-14, rel=1e-14)


class TestDistinguishabilityParity:
    def test_small_and_large_eqc_branches_and_precomputed_arrays(self):
        rng = np.random.default_rng(123)
        n_total = 60
        priors = pd.Series(
            rng.uniform(0.2, 100.0, size=n_total), index=np.arange(n_total)
        )
        priors.iloc[0] = 0.0

        gene_map = pd.DataFrame(
            {
                "LocusID": list(range(1, 30)),
                "AggregateID": [f"Gene_{i // 4}" for i in range(1, 30)],
            }
        )
        te_map = pd.DataFrame(
            {
                "LocusID": list(range(30, 55)),
                "AggregateID": [f"TE_{i // 10}" for i in range(30, 55)],
            }
        )
        # Loci 55..59 left unmapped ("UNKNOWN")

        unique_groups = {
            (1, 2): 30,  # K == 2 intra-genic
            (1, 35): 12,  # K == 2 gene-to-TE
            tuple(range(3, 12)): 45,  # K == 9 (3 <= K <= 16 branch)
            tuple(range(10, 50)): 200,  # K == 40 (K > 16 O(K log K) branch!)
            (55, 56): 8,  # both unmapped
            (5, 57): 6,  # mapped + unmapped
        }
        multi_groups = {
            frozenset(range(20, 45)): 90,  # K == 25 mixed gene + TE
            frozenset({2, 6, 7}): 14,
        }
        expressed = [i for i in range(n_total) if priors.iloc[i] >= 1.0]

        precomp = build_locus_group_arrays(gene_map, te_map, n_total)
        res_pre = calculate_differential_confidence_vectorized(
            unique_groups,
            multi_groups,
            priors,
            expressed,
            gene_map=gene_map,
            te_map=te_map,
            precomputed_group_arrays=precomp,
        )
        res_nopre = calculate_differential_confidence_vectorized(
            unique_groups,
            multi_groups,
            priors,
            expressed,
            gene_map=gene_map,
            te_map=te_map,
            precomputed_group_arrays=None,
        )

        # Verify K > 16 prefix-sum math against K <= 16 exact pairwise math on a 20-element EqC
        big_eqc = {tuple(range(1, 21)): 50}
        res_big = calculate_differential_confidence_vectorized(
            big_eqc, {}, priors, [1, 5, 10, 20], gene_map=gene_map, te_map=te_map
        )
        w = priors.iloc[1:21].to_numpy()
        alloc = w / w.sum()
        for idx_in_eqc, tid in [(0, 1), (4, 5), (9, 10), (19, 20)]:
            others = np.delete(alloc, idx_in_eqc)
            diffs = np.abs(alloc[idx_in_eqc] - others)
            assert res_big[tid]["distinguishability_score"] == pytest.approx(
                float(np.mean(diffs)), abs=1e-14
            )
            assert res_big[tid]["min_distinguishability"] == pytest.approx(
                float(np.min(diffs)), abs=1e-14
            )

        assert set(res_pre.keys()) == set(res_nopre.keys())
        for tid in res_pre:
            for k, v1 in res_pre[tid].items():
                v2 = res_nopre[tid][k]
                if isinstance(v1, float) and np.isnan(v1):
                    assert np.isnan(v2)
                else:
                    assert v1 == v2


class TestGroupConfidenceUnifiedParity:
    def test_single_and_multi_sample_match_legacy(self, tmp_path):
        gene_map = pd.DataFrame(
            {
                "LocusID": [0, 1, 2, 3, 4],
                "AggregateID": ["GeneA", "GeneA", "GeneB", "GeneB", "GeneC"],
            }
        )
        te_map = pd.DataFrame(
            {
                "LocusID": [5, 6],
                "AggregateID": ["L1HS", "L1HS"],
            }
        )
        i2s = [f"tx_{i}" for i in range(7)]
        counts = pd.DataFrame(
            {
                "s1": [30.0, 10.0, 0.2, 0.1, 50.0, 5.0, 15.0],
                "s2": [0.0, 0.0, 12.0, 8.0, 5.0, 25.0, 0.5],
            },
            index=np.arange(7),
        )
        agg_counts = pd.DataFrame(
            {
                "s1": [40.0, 0.3, 50.0, 20.0],
                "s2": [0.0, 20.0, 5.0, 25.5],
            },
            index=["GeneA", "GeneB", "GeneC", "L1HS"],
        )
        conf = [
            {
                0: {
                    "confidence_score": 0.9,
                    "unique_fraction": 0.7,
                    "shared_read_fraction": 0.3,
                },
                1: {
                    "confidence_score": 0.6,
                    "unique_fraction": 0.2,
                    "shared_read_fraction": 0.8,
                },
                4: {
                    "confidence_score": 1.0,
                    "unique_fraction": 1.0,
                    "shared_read_fraction": 0.0,
                },
                5: {
                    "confidence_score": 0.4,
                    "unique_fraction": 0.0,
                    "shared_read_fraction": 1.0,
                },
                6: {
                    "confidence_score": 0.5,
                    "unique_fraction": 0.1,
                    "shared_read_fraction": 0.9,
                },
            },
            {
                2: {
                    "confidence_score": 0.85,
                    "unique_fraction": 0.5,
                    "shared_read_fraction": 0.5,
                },
                3: {
                    "confidence_score": 0.75,
                    "unique_fraction": 0.4,
                    "shared_read_fraction": 0.6,
                },
                4: {
                    "confidence_score": 1.0,
                    "unique_fraction": 1.0,
                    "shared_read_fraction": 0.0,
                },
                5: {
                    "confidence_score": 0.3,
                    "unique_fraction": 0.0,
                    "shared_read_fraction": 1.0,
                },
            },
        ]
        dist = [
            {
                0: {
                    "dominant_reads": 12.0,
                    "distinguishability_score": 0.8,
                    "intra_gene_competition_frac": 0.7,
                    "inter_gene_competition_frac": 0.3,
                    "ambiguous_fraction_abs_inter_dist": 0.9,
                    "strongest_external_competitor_gene": "GeneB",
                },
                1: {
                    "dominant_reads": 2.0,
                    "distinguishability_score": 0.5,
                    "intra_gene_competition_frac": 0.8,
                    "inter_gene_competition_frac": 0.2,
                    "ambiguous_fraction_abs_inter_dist": 0.85,
                    "strongest_external_competitor_gene": "GeneC",
                },
            },
            {
                2: {
                    "dominant_reads": 6.0,
                    "distinguishability_score": 0.7,
                    "intra_gene_competition_frac": 1.0,
                    "inter_gene_competition_frac": 0.0,
                    "ambiguous_fraction_abs_inter_dist": 1.0,
                    "strongest_external_competitor_gene": None,
                },
            },
        ]
        junc = [
            {0: {"has_unique_junction_support": True}},
            {2: {"has_unique_junction_support": False}},
        ]

        group_to_tx = {
            "GeneA": [0, 1],
            "GeneB": [2, 3],
            "GeneC": [4],
            "L1HS": [5, 6],
        }
        gene_groups = {"GeneA", "GeneB", "GeneC"}
        te_groups = {"L1HS"}

        got_multi = calculate_aggregated_confidence_metrics_parallel_optimized(
            aggregated_counts=agg_counts,
            transcript_counts=counts,
            confidence_results=conf,
            distinguishability_results=dist,
            junction_confidence_results=junc,
            group_to_transcripts=group_to_tx,
            gene_groups=gene_groups,
            te_groups=te_groups,
            output_prefix=str(tmp_path / "multi"),
            int_to_string=i2s,
            group_csr=build_group_csr_index(gene_map, te_map),
            return_dict=True,
        )

        # Check 1-sample run matches sample 0 of multi-sample AND legacy process_sample_vectorized
        got_single = calculate_aggregated_confidence_metrics_parallel_optimized(
            aggregated_counts=agg_counts[["s1"]],
            transcript_counts=counts[["s1"]],
            confidence_results=[conf[0]],
            distinguishability_results=[dist[0]],
            junction_confidence_results=[junc[0]],
            group_to_transcripts=group_to_tx,
            gene_groups=gene_groups,
            te_groups=te_groups,
            output_prefix=str(tmp_path / "single"),
            int_to_string=i2s,
            group_csr=build_group_csr_index(gene_map, te_map),
            return_dict=True,
        )

        _, legacy_s1 = process_sample_vectorized(
            (
                "s1",
                {
                    "transcript_data": counts["s1"].to_dict(),
                    "confidence_data": conf[0],
                    "distinguishability_data": dist[0],
                    "junction_data": junc[0],
                },
                group_to_tx,
                agg_counts,
                gene_groups,
                te_groups,
                {
                    "log_weight": False,
                    "dominance_threshold": 0.5,
                    "min_expression_threshold": 1.0,
                    "int_to_string": i2s,
                },
            )
        )

        for gid in group_to_tx:
            for k, v_leg in legacy_s1[gid].items():
                v_m = got_multi["s1"][gid][k]
                v_s = got_single["s1"][gid][k]
                if v_leg is None or (isinstance(v_leg, float) and np.isnan(v_leg)):
                    # a missing value; pandas 3 returns a missing string as NaN,
                    # pandas 2 as None (the TSV writes both as an empty field)
                    assert pd.isna(v_m) and pd.isna(v_s), (gid, k, v_m, v_s)
                elif isinstance(v_leg, (float, np.floating)):
                    assert v_m == pytest.approx(v_leg, abs=1e-14)
                    assert v_s == pytest.approx(v_leg, abs=1e-14)
                else:
                    assert v_m == v_leg and v_s == v_leg


class TestFastVectorizedHelpers:
    def test_aggregate_by_map_zero_ulp_and_unsorted(self):
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {"a": rng.uniform(0, 100, 20), "b": rng.uniform(0, 100, 20)},
            index=np.arange(20),
        )
        # Unsorted LocusID map AND non-alphabetical first-appearance AggregateID order
        id_map = pd.DataFrame(
            {
                "LocusID": [15, 2, 9, 0, 18, 4],
                "AggregateID": ["G2", "G3", "G2", "G3", "G1", "G3"],
            }
        )
        # Compare 0..N-1 fast path against non-identity fallback
        df_non_ident = df.copy()
        df_non_ident.index = pd.Index(df.index.tolist(), dtype="object")
        fast_res = _aggregate_by_map(df, id_map)

        mask = df.index.isin(id_map["LocusID"].values)
        subset = df[mask].copy()
        subset.index = subset.index.map(
            id_map.set_index("LocusID")["AggregateID"].to_dict()
        )
        ref_res = subset.groupby(level=0).sum()

        pd.testing.assert_frame_equal(fast_res, ref_res, check_exact=True)

    def test_calculate_tpm_sparse_lengths_zero_ulp(self):
        rng = np.random.default_rng(99)
        counts = pd.DataFrame(
            {"s1": np.zeros(50), "s2": np.zeros(50)},
            index=np.arange(50),
        )
        active = np.array([1, 5, 12, 33, 48])
        counts.loc[active, "s1"] = rng.uniform(1.0, 500.0, size=len(active))
        counts.loc[active, "s2"] = rng.uniform(1.0, 500.0, size=len(active))

        lvecs = {
            "s1": pd.Series([500.0, 1200.0, 800.0, 2500.0, 950.0], index=active),
            "s2": pd.Series([520.0, 1180.0, 810.0, 2480.0, 960.0], index=active),
        }
        got = calculate_tpm(counts, lvecs)

        # Reference original calculation
        ref = pd.DataFrame(index=counts.index, dtype=float)
        for col in counts.columns:
            lkb = lvecs[col] / 1000.0
            rpk = counts[col].div(lkb).fillna(0)
            sf = rpk.sum() / 1_000_000
            ref[col] = rpk / sf if sf > 0 else 0
        pd.testing.assert_frame_equal(got, ref, check_exact=True)

    def test_discord_and_decoders(self):
        pre = pd.Series([0.0, 100.0, 10.0, 50.0], index=[0, 2, 5, 8])
        post = pd.Series([0.0, 5.0, 20.0, 10.0, 0.0], index=[0, 2, 5, 8, 9])
        got = calculate_junction_read_discord(pre, post, transcripts=[2, 5, 8, 99])
        assert set(got.keys()) == {2, 5, 8}
        assert got[5] == 0.0
        assert got[2] > got[8] > 0.0

        i2s = ["tx0", "tx1", "tx2"]
        df = pd.DataFrame(
            {
                "hardest_competitor": pd.Series(
                    [0.0, np.nan, 2, 99, None], index=[0, 1, 2, 5, 1], dtype=object
                )
            }
        )
        dec = decode_transcript_ids(
            decode_dataframe_columns(df, i2s, ["hardest_competitor"]), i2s
        )
        assert list(dec.index) == ["tx0", "tx1", "tx2", "UNKNOWN", "tx1"]
        assert dec["hardest_competitor"].iloc[0] == "tx0"
        assert pd.isna(dec["hardest_competitor"].iloc[1])
        assert dec["hardest_competitor"].iloc[2] == "tx2"
        assert dec["hardest_competitor"].iloc[3] == "UNKNOWN_ID_99"
        assert pd.isna(dec["hardest_competitor"].iloc[4])  # None (pandas 2) or NaN (3)


class TestSinglePassAndUseBinsEndToEnd:
    DATA = Path(__file__).parent / "data"

    def test_single_pass_full_confidence_and_use_bins(self, tmp_path):
        bam = self.DATA / "demo_singleend.bam"
        ann = self.DATA / "demo_singleend_annotation.pkl.gz"
        if not bam.exists():
            pytest.skip("demo fixture missing")

        code = (
            "import sys; from majec.pipeline import main; "
            "sys.argv = ['majec_run_pipeline'] + sys.argv[1:]; main()"
        )
        p1 = tmp_path / "sp1"
        cmd1 = [
            sys.executable,
            "-c",
            code,
            "--annotation",
            str(ann),
            "--bams",
            str(bam),
            "--threads",
            "2",
            "--tempdir",
            str(tmp_path),
            "--use_junction_completeness",
            "--use_subset_penalty",
            "--output_tpm",
            "--output_confidence",
            "--verbose_output",
            "--prefix",
            str(p1),
        ]
        subprocess.run(cmd1, check=True, capture_output=True, cwd=tmp_path)

        # Now run again passing --use_bins from run 1's joint_binning_info.json
        p2 = tmp_path / "sp2"
        cmd2 = [
            sys.executable,
            "-c",
            code,
            "--annotation",
            str(ann),
            "--bams",
            str(bam),
            "--threads",
            "1",
            "--tempdir",
            str(tmp_path),
            "--use_junction_completeness",
            "--use_subset_penalty",
            "--output_tpm",
            "--output_confidence",
            "--use_bins",
            f"{p1}_joint_binning_info.json",
            "--prefix",
            str(p2),
        ]
        subprocess.run(cmd2, check=True, capture_output=True, cwd=tmp_path)

        c1 = pd.read_csv(f"{p1}_total_EM_counts.tsv", sep="\t", index_col=0)
        c2 = pd.read_csv(f"{p2}_total_EM_counts.tsv", sep="\t", index_col=0)
        pd.testing.assert_frame_equal(c1, c2, check_exact=True)

        t1 = pd.read_csv(f"{p1}_total_EM_TPM.tsv", sep="\t", index_col=0)
        t2 = pd.read_csv(f"{p2}_total_EM_TPM.tsv", sep="\t", index_col=0)
        pd.testing.assert_frame_equal(t1, t2, check_exact=True)

        gc1 = pd.read_csv(f"{p1}_group_confidence_comprehensive.tsv.gz", sep="\t")
        gc2 = pd.read_csv(f"{p2}_group_confidence_comprehensive.tsv.gz", sep="\t")
        pd.testing.assert_frame_equal(gc1, gc2, check_exact=True)


# --- staging location, space check and start method -------------------------


def _ns(**kw):
    from argparse import Namespace

    base = dict(
        tempdir=None,
        prefix="out/run",
        bams=["a.bam", "b.bam"],
        use_bins=None,
        use_cache=False,
        rebuild_cache=False,
    )
    base.update(kw)
    return Namespace(**base)


def test_staging_defaults_next_to_the_output_not_system_tmp(tmp_path):
    import os

    from majec.pipeline import _staging_parent

    assert _staging_parent(_ns(prefix=str(tmp_path / "res" / "run"))) == str(
        tmp_path / "res"
    )
    assert _staging_parent(_ns(tempdir="/scratch/me")) == "/scratch/me"
    assert _staging_parent(_ns(prefix="run")) == os.getcwd()


def test_space_check_warns_only_when_the_estimate_exceeds_free_space(
    tmp_path, monkeypatch, caplog
):
    import collections

    import majec.pipeline as P

    Usage = collections.namedtuple("Usage", "total used free")
    monkeypatch.setattr(P.shutil, "disk_usage", lambda p: Usage(0, 0, 10 * 2**30))
    with caplog.at_level("INFO"):
        P._check_staging_space(_ns(), str(tmp_path), n_features=1_000_000)  # ~0.4 GB
    assert "estimated up to" in caplog.text and "may need" not in caplog.text
    caplog.clear()
    with caplog.at_level("INFO"):
        P._check_staging_space(
            _ns(bams=["x"] * 100), str(tmp_path), n_features=5_000_000
        )  # ~37 GB
    assert "may need about" in caplog.text and "--use_cache" in caplog.text
    caplog.clear()
    with caplog.at_level("INFO"):
        P._check_staging_space(_ns(bams=["x"]), str(tmp_path), n_features=5_000_000)
        P._check_staging_space(
            _ns(use_bins="b.json"), str(tmp_path), n_features=5_000_000
        )
    assert caplog.text == ""  # single-pass runs stage nothing


def test_fork_is_requested_on_linux():
    import sys

    from majec.pipeline import _mp_context

    if sys.platform.startswith("linux"):
        assert _mp_context().get_start_method() == "fork"


def test_pure_python_builder_keeps_junction_sets(monkeypatch):
    """Without majec_core the junction lookup must stay sets: the pysam builder
    intersects them (0.2.2 first converted them to lists unconditionally)."""
    import majec.eqc_builder_rust as ebr

    lookup = {"chr1:10-20": {1, 2}}
    monkeypatch.setattr(ebr, "RUST_AVAILABLE", False)
    assert ebr.prepare_junction_unstranded_for_rust(lookup) is lookup


def test_pipeline_runs_without_majec_core(tmp_path):
    """Multi-sample run (stage-1 handoff) with the pure-Python builder."""
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    data = Path(__file__).parent / "data"
    bam = data / "demo_singleend.bam"
    if not bam.exists():
        pytest.skip("fixture missing")
    bams = []
    for name in ("s1", "s2"):
        shutil.copy(bam, tmp_path / f"{name}.bam")
        bams.append(str(tmp_path / f"{name}.bam"))
    code = (
        "import sys; sys.modules['majec_core'] = None; "
        "from majec.pipeline import main; sys.argv = ['majec_run_pipeline'] + sys.argv[1:]; main()"
    )
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            "--annotation",
            str(data / "demo_singleend_annotation.pkl.gz"),
            "--bams",
            *bams,
            "--threads",
            "2",
            "--use_junction_completeness",
            "--use_subset_penalty",
            "--output_tpm",
            "--prefix",
            str(tmp_path / "r"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    log = (tmp_path / "r_pipeline.log").read_text()
    assert "pure-Python pysam fallback" in log
    assert (tmp_path / "r_total_EM_counts.tsv").exists()
