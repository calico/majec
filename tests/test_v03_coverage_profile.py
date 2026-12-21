"""Comprehensive unit, parity, and integration tests for MAJEC v0.3 empirical
coverage-profile junction priors (CSR Python + Rust zero-copy kernels).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from majec.utils.junction_profile import (
    build_junction_csr,
    extract_junction_counts_array,
    fit_coverage_profile,
    calculate_completeness_profile,
    calculate_subset_penalties_profile,
    rust_junction_priors_available,
)


def _rust_kernels():
    """True if the Rust prior kernels are available. CI builds majec-core from the same
    commit and sets MAJEC_REQUIRE_RUST_PRIORS=1, so there a missing or stale core fails
    the parity tests instead of silently skipping them."""
    if rust_junction_priors_available():
        return True
    if os.environ.get("MAJEC_REQUIRE_RUST_PRIORS") == "1":
        pytest.fail(
            "MAJEC_REQUIRE_RUST_PRIORS=1 but majec_core lacks the v0.3 prior kernels"
        )
    return False


def _assert_same_bits(a, b):
    """Exact equality, NaN == NaN; the Rust kernels repeat the NumPy arithmetic."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert a.tobytes() == b.tobytes(), np.flatnonzero(
        a.view(np.uint8) != b.view(np.uint8)
    )[:10]


def _make_synthetic_annotation(
    n_cal_genes: int = 25,
    n_junc_per_cal: int = 12,
    exon_len: int = 120,
    intron_len: int = 500,
    vary_exon_lengths: bool = False,
    include_multi_iso_and_subset: bool = True,
):
    """Construct a well-formed synthetic annotation covering +, -, calibration,
    splice competitors, single-junction transcripts, and subset relationships."""
    tjo = {}
    tinfo = {}
    jmap = {}
    j_i2s = []
    scomp = {}
    sub_rels = {}

    next_tid = 0
    next_jid = 0

    for g in range(n_cal_genes):
        tid = next_tid
        next_tid += 1
        strand = "+" if (g % 2 == 0) else "-"
        base = 10_000 + g * 80_000
        # Optionally vary exon lengths across genes so fractional u and absolute d5/d3
        # are well-separated and all 10 u bins + 4 d5/d3 bins are populated.
        if vary_exon_lengths:
            el_gene = [70, 110, 180, 280, 420][g % 5]
        else:
            el_gene = exon_len
        exons = []
        cur = base
        for k in range(n_junc_per_cal + 1):
            # Make first/last exon slightly shorter when varying lengths so u bin 0 & 9 get hit
            el = (
                max(45, el_gene // 2)
                if (vary_exon_lengths and k in (0, n_junc_per_cal))
                else el_gene
            )
            exons.append((cur, cur + el - 1))
            cur += el + intron_len

        tx_start = exons[0][0]
        tx_end = exons[-1][1]
        # Genomic junctions in ascending coordinate order
        genomic_jids = []
        for k in range(n_junc_per_cal):
            donor = exons[k][1]
            acceptor = exons[k + 1][0]
            jid = next_jid
            next_jid += 1
            j_i2s.append(f"chr1:{donor}-{acceptor}")
            jmap[jid] = {"transcripts": [tid], "n_transcripts": 1}
            genomic_jids.append(jid)

        # transcript_junction_order is 5' -> 3'
        jlist = genomic_jids if strand == "+" else list(reversed(genomic_jids))
        tjo[tid] = jlist
        tinfo[tid] = {
            "gene_id": f"CAL_GENE_{g}",
            "strand": strand,
            "start": tx_start,
            "end": tx_end,
            "transcript_length": sum(e[1] - e[0] + 1 for e in exons),
        }

    meta = {"n_cal_tids": n_cal_genes}

    if include_multi_iso_and_subset:
        # Multi-isoform gene with:
        #   - full_tid: 6 junctions (j0..j5)
        #   - alt_tid:  shares j0, j1, j3, j4, j5 and has competing alt junction j_alt
        #   - sub_tid:  subset sharing [j1, j2, j3] of full_tid
        #   - single_tid: 1 junction (j_single) with a splice competitor j_single_comp
        #   - bad_geom_tid: missing/malformed coords (tx_has_geom == 0)
        full_tid = next_tid
        alt_tid = next_tid + 1
        sub_tid = next_tid + 2
        single_tid = next_tid + 3
        bad_geom_tid = next_tid + 4
        next_tid += 5

        base = 5_000_000
        exons = []
        cur = base
        for _ in range(7):
            exons.append((cur, cur + 200 - 1))
            cur += 200 + 600
        j_full = []
        for k in range(6):
            jid = next_jid
            next_jid += 1
            j_i2s.append(f"chr2:{exons[k][1]}-{exons[k + 1][0]}:+")
            jmap[jid] = {"transcripts": [full_tid], "n_transcripts": 1}
            j_full.append(jid)

        # Alt junction skipping exon 2 (donor of exon 1 -> acceptor of exon 3)
        j_alt = next_jid
        next_jid += 1
        j_i2s.append(f"chr2:{exons[1][1]}-{exons[3][0]}")
        jmap[j_alt] = {"transcripts": [alt_tid], "n_transcripts": 1}

        # Wire alt_tid junctions
        j_alt_list = [j_full[0], j_alt, j_full[3], j_full[4], j_full[5]]
        for j in (j_full[0], j_full[3], j_full[4], j_full[5]):
            jmap[j]["transcripts"].append(alt_tid)
            jmap[j]["n_transcripts"] = len(jmap[j]["transcripts"])

        # Wire sub_tid sharing [j_full[1], j_full[2], j_full[3]]
        j_sub_list = [j_full[1], j_full[2], j_full[3]]
        for j in j_sub_list:
            jmap[j]["transcripts"].append(sub_tid)
            jmap[j]["n_transcripts"] = len(jmap[j]["transcripts"])

        # Splice competitor between j_full[1], j_full[2] and j_alt
        scomp[j_full[1]] = [j_alt]
        scomp[j_alt] = [j_full[1], j_full[2]]

        tjo[full_tid] = j_full
        tinfo[full_tid] = {
            "gene_id": "MULTI_GENE",
            "strand": "+",
            "start": exons[0][0],
            "end": exons[-1][1],
            "transcript_length": 7 * 200,
        }
        tjo[alt_tid] = j_alt_list
        tinfo[alt_tid] = {
            "gene_id": "MULTI_GENE",
            "strand": "+",
            "start": exons[0][0],
            "end": exons[-1][1],
            "transcript_length": 6 * 200,
        }
        tjo[sub_tid] = j_sub_list
        tinfo[sub_tid] = {
            "gene_id": "MULTI_GENE",
            "strand": "+",
            "start": exons[1][0],
            "end": exons[4][1],
            "transcript_length": 4 * 200,
        }
        sub_rels[sub_tid] = {"shared_junctions": j_sub_list, "supersets": [full_tid]}

        # Single-junction transcript + competitor junction
        j_single = next_jid
        j_single_comp = next_jid + 1
        next_jid += 2
        j_i2s.append("chr3:1000-2000")
        j_i2s.append("chr3:1000-2500")
        jmap[j_single] = {"transcripts": [single_tid], "n_transcripts": 1}
        jmap[j_single_comp] = {"transcripts": [], "n_transcripts": 0}
        scomp[j_single] = [j_single_comp]
        tjo[single_tid] = [j_single]
        tinfo[single_tid] = {
            "gene_id": "SINGLE_J_GENE",
            "strand": "+",
            "start": 800,
            "end": 2200,
            "transcript_length": 400,
        }

        # Malformed geometry transcript (tx_end < tx_start) with 3 junctions (for RMS test)
        j_bad1 = next_jid
        j_bad2 = next_jid + 1
        j_bad3 = next_jid + 2
        next_jid += 3
        j_i2s.append("chr4:100-200")
        j_i2s.append("chr4:300-400")
        j_i2s.append("chr4:500-600")
        jmap[j_bad1] = {"transcripts": [bad_geom_tid], "n_transcripts": 1}
        jmap[j_bad2] = {"transcripts": [bad_geom_tid], "n_transcripts": 1}
        jmap[j_bad3] = {"transcripts": [bad_geom_tid], "n_transcripts": 1}
        tjo[bad_geom_tid] = [j_bad1, j_bad2, j_bad3]
        tinfo[bad_geom_tid] = {
            "gene_id": "BAD_GENE",
            "strand": "+",
            "start": 500,
            "end": 400,
            "transcript_length": 200,
        }

        meta.update(
            {
                "full_tid": full_tid,
                "alt_tid": alt_tid,
                "sub_tid": sub_tid,
                "single_tid": single_tid,
                "bad_geom_tid": bad_geom_tid,
                "j_full": j_full,
                "j_alt": j_alt,
                "j_single": j_single,
                "j_single_comp": j_single_comp,
            }
        )

    return {
        "n_total": next_tid,
        "tjo": tjo,
        "tinfo": tinfo,
        "jmap": {"junction_map": jmap},
        "j_i2s": j_i2s,
        "scomp": scomp,
        "sub_rels": sub_rels,
        "meta": meta,
    }


def _build_biased_counts(ann, jcsr, bias_mode: str, rng: np.random.Generator):
    """Generate realistic junction counts under uniform, 3'-biased (polyA), or
    5'-biased coverage, plus RMS outliers and competitor signal."""
    j_counts = np.zeros(jcsr["n_junc"], dtype=np.float64)
    tx_j_ptr = jcsr["tx_j_ptr"]
    tx_j_idx = jcsr["tx_j_idx"]
    tx_j_u = jcsr["tx_j_u"]
    tx_j_d5_bin = jcsr["tx_j_d5_bin"]
    tx_j_d3_bin = jcsr["tx_j_d3_bin"]

    for pos in range(jcsr["n_spliced"]):
        s0, s1 = int(tx_j_ptr[pos]), int(tx_j_ptr[pos + 1])
        tid = int(jcsr["tx_ids"][pos])
        if tid < ann["meta"]["n_cal_tids"]:
            base_depth = 80.0 + 10.0 * (tid % 7)
            for k in range(s0, s1):
                u = tx_j_u[k]
                if bias_mode == "polyA_3prime":
                    w = (0.15 + 1.3 * u) * (0.45 if tx_j_d5_bin[k] == 0 else 1.0)
                elif bias_mode == "deg5_5prime":
                    w = (1.4 - 1.2 * u) * (0.4 if tx_j_d3_bin[k] == 0 else 1.0)
                else:
                    w = 1.0
                noise = rng.uniform(0.92, 1.08)
                j_counts[tx_j_idx[k]] = max(0.0, round(base_depth * w * noise, 2))

    # Populate multi-isoform, competitor, subset, and RMS cases if present
    meta = ann["meta"]
    if "j_full" in meta:
        jf = meta["j_full"]
        j_counts[jf[0]] = 5.0
        j_counts[jf[1]] = 45.0
        j_counts[jf[2]] = 50.0
        j_counts[jf[3]] = 55.0
        j_counts[jf[4]] = 60.0
        j_counts[jf[5]] = 65.0
        j_counts[meta["j_alt"]] = 120.0
        j_counts[meta["j_single"]] = 2.0
        j_counts[meta["j_single_comp"]] = 100.0
        # RMS outlier on bad_geom_tid ([1, 1, 200] -> median=1, max=200 > 50*1)
        j_bad = ann["tjo"][meta["bad_geom_tid"]]
        j_counts[j_bad[0]] = 1.0
        j_counts[j_bad[1]] = 1.0
        j_counts[j_bad[2]] = 200.0

    return j_counts


class TestBuildJunctionCSR:
    def test_empty_inputs_return_none(self):
        assert build_junction_csr({}, {}, {}, []) is None
        assert build_junction_csr(None, {}, {}, ["chr1:10-20"]) is None

    def test_plus_and_minus_strand_geometry_and_calibration(self):
        ann = _make_synthetic_annotation(n_cal_genes=4, n_junc_per_cal=4, exon_len=100)
        jcsr = build_junction_csr(
            ann["tjo"],
            ann["tinfo"],
            ann["jmap"],
            ann["j_i2s"],
            splice_competitor_map=ann["scomp"],
            subset_relationships=ann["sub_rels"],
            n_total=ann["n_total"],
        )
        assert jcsr is not None
        assert jcsr["n_spliced"] == len(ann["tjo"])
        # 4 cal genes (5 exons x 100bp = 500bp mature length -> junctions at 100,200,300,400)
        expected_u = np.array([0.2, 0.4, 0.6, 0.8])
        for tid in range(4):
            pos = int(jcsr["tid_to_spliced"][tid])
            s0, s1 = int(jcsr["tx_j_ptr"][pos]), int(jcsr["tx_j_ptr"][pos + 1])
            assert jcsr["tx_has_geom"][pos] == 1
            np.testing.assert_allclose(jcsr["tx_j_u"][s0:s1], expected_u, atol=1e-12)
            # d5 = [100, 200, 300, 400] -> bins [0 (<150), 1 (<300), 2 (<500), 2 (<500)]
            np.testing.assert_array_equal(jcsr["tx_j_d5_bin"][s0:s1], [0, 1, 2, 2])
            # d3 = [400, 300, 200, 100] -> bins [2, 2, 1, 0]
            np.testing.assert_array_equal(jcsr["tx_j_d3_bin"][s0:s1], [2, 2, 1, 0])

        # Malformed transcript must have tx_has_geom == 0
        bad_pos = int(jcsr["tid_to_spliced"][ann["meta"]["bad_geom_tid"]])
        assert jcsr["tx_has_geom"][bad_pos] == 0

        # Calibration eligibility: all 4 single-isoform genes with >=3 junctions
        cal_tids = set(jcsr["tx_ids"][jcsr["cal_tx_pos"]].tolist())
        assert cal_tids == {0, 1, 2, 3}

    def test_extract_junction_counts_array(self):
        jm = {
            0: {"observed_junctions": {0: 5.0, 2: 12.5}},
            1: {"observed_junctions": {2: 12.5, 4: 3.0}},
        }
        arr = extract_junction_counts_array(jm, n_junc=6)
        np.testing.assert_allclose(arr, [5.0, 0.0, 12.5, 0.0, 3.0, 0.0])


class TestCoverageProfileFitAndKernels:
    @pytest.mark.parametrize("bias_mode", ["uniform", "polyA_3prime", "deg5_5prime"])
    def test_profile_direction_and_rust_python_parity(self, bias_mode):
        rng = np.random.default_rng(42)
        ann = _make_synthetic_annotation(
            n_cal_genes=40, n_junc_per_cal=12, vary_exon_lengths=True
        )
        jcsr = build_junction_csr(
            ann["tjo"],
            ann["tinfo"],
            ann["jmap"],
            ann["j_i2s"],
            splice_competitor_map=ann["scomp"],
            subset_relationships=ann["sub_rels"],
            n_total=ann["n_total"],
        )
        j_counts = _build_biased_counts(ann, jcsr, bias_mode, rng)

        prof_py = fit_coverage_profile(j_counts, jcsr, use_rust=False)
        assert prof_py["n_cal"] == 40
        assert prof_py["used_fallback"] is False

        if bias_mode == "polyA_3prime":
            assert prof_py["f_u"][9] > prof_py["f_u"][0] * 1.8
            assert prof_py["h5"][0] < 0.75
        elif bias_mode == "deg5_5prime":
            assert prof_py["f_u"][0] > prof_py["f_u"][9] * 1.8
            assert prof_py["h3"][0] < 0.75
        else:
            np.testing.assert_allclose(prof_py["f_u"], 1.0, atol=0.15)

        pen_py, z_py, stats_py, det_py = calculate_completeness_profile(
            j_counts, jcsr, prof_py, track_details=True, use_rust=False
        )
        assert det_py is not None
        assert stats_py["rms_used"] >= 1
        assert stats_py["splice_competition_used"] >= 1

        mod_counts = np.full(ann["n_total"], 50.0, dtype=np.float64)
        mod_counts[jcsr["tx_ids"]] *= pen_py
        spen_py, sz_py, seval_py = calculate_subset_penalties_profile(
            mod_counts,
            j_counts,
            jcsr,
            prof_py,
            expression_scale_factor=20.0,
            use_rust=False,
        )
        assert int(seval_py.sum()) == 1

        if _rust_kernels():
            prof_rs = fit_coverage_profile(j_counts, jcsr, use_rust=True)
            assert prof_rs["n_cal"] == prof_py["n_cal"]
            assert prof_rs["used_fallback"] == prof_py["used_fallback"]
            for key in ("f_u", "h5", "h3"):
                _assert_same_bits(prof_rs[key], prof_py[key])

            pen_rs, z_rs, stats_rs, det_rs = calculate_completeness_profile(
                j_counts, jcsr, prof_rs, track_details=False, use_rust=True
            )
            assert det_rs is None
            assert stats_rs == stats_py
            _assert_same_bits(pen_rs, pen_py)
            _assert_same_bits(z_rs, z_py)

            spen_rs, sz_rs, seval_rs = calculate_subset_penalties_profile(
                mod_counts,
                j_counts,
                jcsr,
                prof_rs,
                expression_scale_factor=20.0,
                use_rust=True,
            )
            _assert_same_bits(seval_rs, seval_py)
            _assert_same_bits(spen_rs, spen_py)
            _assert_same_bits(sz_rs, sz_py)

    def test_small_n_cal_fallback_boundary(self):
        # 19 calibration transcripts -> flat fallback; 20 -> fitted profile
        for n_cal, expect_fallback in [(19, True), (20, False)]:
            rng = np.random.default_rng(7)
            ann = _make_synthetic_annotation(
                n_cal_genes=n_cal,
                n_junc_per_cal=12,
                vary_exon_lengths=True,
                include_multi_iso_and_subset=False,
            )
            jcsr = build_junction_csr(
                ann["tjo"],
                ann["tinfo"],
                ann["jmap"],
                ann["j_i2s"],
                n_total=ann["n_total"],
            )
            j_counts = _build_biased_counts(ann, jcsr, "polyA_3prime", rng)
            for use_rust in ([False, True] if _rust_kernels() else [False]):
                prof = fit_coverage_profile(j_counts, jcsr, use_rust=use_rust)
                assert prof["n_cal"] == n_cal
                assert prof["used_fallback"] is expect_fallback
                if expect_fallback:
                    np.testing.assert_array_equal(prof["f_u"], np.ones(10))
                    np.testing.assert_array_equal(prof["h5"], np.ones(4))
                    np.testing.assert_array_equal(prof["h3"], np.ones(4))
                else:
                    assert prof["f_u"][9] > prof["f_u"][0]

    def test_zero_junctions_and_subset_edge_cases(self):
        ann = _make_synthetic_annotation(n_cal_genes=2, n_junc_per_cal=4)
        jcsr = build_junction_csr(
            ann["tjo"],
            ann["tinfo"],
            ann["jmap"],
            ann["j_i2s"],
            splice_competitor_map=ann["scomp"],
            subset_relationships=ann["sub_rels"],
            n_total=ann["n_total"],
        )
        # All-zero junction counts
        j_zero = np.zeros(jcsr["n_junc"], dtype=np.float64)
        prof = fit_coverage_profile(j_zero, jcsr, use_rust=False)
        assert prof["n_cal"] == 0 and prof["used_fallback"] is True

        for use_rust in ([False, True] if _rust_kernels() else [False]):
            pen, z, stats, _ = calculate_completeness_profile(
                j_zero, jcsr, prof, min_penalty=0.0001, use_rust=use_rust
            )
            np.testing.assert_allclose(pen, 0.0001)
            np.testing.assert_allclose(z, -10.0)
            assert stats["none"] == jcsr["n_spliced"]

            # Subset with tot_exp == 0 and act_tot == 0 -> z = -inf, penalty = min_penalty
            mod_counts = np.full(ann["n_total"], 10.0, dtype=np.float64)
            spen, sz, seval = calculate_subset_penalties_profile(
                mod_counts, j_zero, jcsr, prof, min_penalty=0.001, use_rust=use_rust
            )
            assert seval[0] == 1
            assert np.isneginf(sz[0])
            assert spen[0] == pytest.approx(0.001)

            # Subset with tot_exp == 0 and act_tot > 0 -> z = +inf, penalty = 1.0
            j_sh_only = j_zero.copy()
            j_sh_only[ann["meta"]["j_full"][1]] = 25.0
            spen2, sz2, seval2 = calculate_subset_penalties_profile(
                mod_counts, j_sh_only, jcsr, prof, min_penalty=0.001, use_rust=use_rust
            )
            assert seval2[0] == 1
            assert np.isposinf(sz2[0])
            assert spen2[0] == pytest.approx(1.0)


class TestV03PipelineIntegration:
    DATA = Path(__file__).parent / "data"

    def _run_cli(self, tmp_path, tag, extra_args, disable_rust_priors=False):
        bam = self.DATA / "demo_singleend.bam"
        ann = self.DATA / "demo_singleend_annotation.pkl.gz"
        if not bam.exists():
            pytest.skip("demo_singleend fixture missing")

        prefix = tmp_path / tag
        patch_snip = (
            "import majec.utils.junction_profile as jp; jp._majec_core = None; "
            if disable_rust_priors
            else ""
        )
        # Pandas deprecations (Pandas4Warning, pandas >= 3) are errors in these runs, so
        # a deprecated call on the pipeline path fails here. A -W option or PYTHONWARNINGS
        # cannot name a pandas category (resolved before pandas imports), so the filter
        # is set in-process; forked workers inherit it.
        warn_snip = (
            "import warnings\n"
            "try:\n"
            "    from pandas.errors import Pandas4Warning\n"
            "    warnings.simplefilter('error', Pandas4Warning)\n"
            "except ImportError:\n"
            "    pass\n"
        )
        code = (
            warn_snip + f"import sys; {patch_snip}"
            "from majec.pipeline import main; "
            "sys.argv = ['majec_run_pipeline'] + sys.argv[1:]; main()"
        )
        cmd = [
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
            "--prefix",
            str(prefix),
        ] + extra_args
        subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=tmp_path)
        counts = pd.read_csv(f"{prefix}_total_EM_counts.tsv", sep="\t", index_col=0)
        with open(f"{prefix}_run_manifest.json") as fh:
            manifest = json.load(fh)
        return counts, manifest, prefix

    def test_default_profile_rust_python_and_verbose_parity(self, tmp_path):
        c_rust, m_rust, _ = self._run_cli(tmp_path, "v03_light", ["--light"])
        c_py, m_py, _ = self._run_cli(
            tmp_path, "v03_py", ["--light"], disable_rust_priors=True
        )
        c_verb, m_verb, verb_prefix = self._run_cli(
            tmp_path, "v03_verb", ["--verbose_output", "--output_confidence"]
        )

        assert m_rust["coverage_profile"]["enabled"] is True
        assert m_py["coverage_profile"] == {"enabled": True, "backend": "python"}
        if _rust_kernels():
            assert m_rust["coverage_profile"]["backend"] == "rust"
            assert m_verb["coverage_profile"]["backend"] == "rust"
            # Prior-tracking reports: Rust details == NumPy details, end to end.
            c_vpy, _, vpy_prefix = self._run_cli(
                tmp_path,
                "pyverb",
                ["--verbose_output", "--output_confidence"],
                disable_rust_priors=True,
            )
            pd.testing.assert_frame_equal(c_verb, c_vpy, check_exact=True)
            rust_reports = sorted(tmp_path.glob("v03_verb_*_prior_adjustments.tsv.gz"))
            assert rust_reports
            for f in rust_reports:
                g = f.with_name(f.name.replace("v03_verb_", "pyverb_", 1))
                assert g.exists(), g
                pd.testing.assert_frame_equal(
                    pd.read_csv(f, sep="\t", index_col=0),
                    pd.read_csv(g, sep="\t", index_col=0),
                    check_exact=True,
                )

        pd.testing.assert_frame_equal(c_rust, c_py, check_exact=True)
        pd.testing.assert_frame_equal(c_rust, c_verb, check_exact=True)

        # Verify verbose completeness stats and prior adjustments were written
        stats_files = list(tmp_path.glob("v03_verb_*_junction_completeness_stats.json"))
        prior_files = list(tmp_path.glob("v03_verb_*_prior_adjustments.tsv.gz"))
        assert len(stats_files) == 1
        assert len(prior_files) == 1
        with open(stats_files[0]) as fh:
            stats = json.load(fh)
        assert "profile_n_cal" in stats and "profile_used_fallback" in stats

    def test_no_coverage_profile_legacy_modes(self, tmp_path):
        c_off, m_off, _ = self._run_cli(
            tmp_path, "leg_off", ["--no_coverage_profile", "--light"]
        )
        c_on, m_on, _ = self._run_cli(
            tmp_path,
            "leg_on",
            [
                "--no_coverage_profile",
                "--terminal_relax",
                "--library_type",
                "polyA",
                "--light",
            ],
        )
        assert m_off["coverage_profile"] == {"enabled": False, "backend": "legacy"}
        assert m_on["coverage_profile"] == {"enabled": False, "backend": "legacy"}
        assert not c_off.empty and not c_on.empty

    def test_terminal_relax_without_library_type_allowed_in_default_profile_mode(
        self, tmp_path
    ):
        c_def, m_def, _ = self._run_cli(tmp_path, "def_plain", ["--light"])
        c_tr, m_tr, _ = self._run_cli(
            tmp_path, "def_tr", ["--terminal_relax", "--light"]
        )
        assert m_tr["coverage_profile"]["enabled"] is True
        pd.testing.assert_frame_equal(c_def, c_tr, check_exact=True)


class TestRustPythonExactParity:
    """The Rust kernels repeat the NumPy reference's arithmetic, so the backends must
    agree bit for bit, including on discrete decisions (calibration p75 >= 10, g >= 0.25,
    splice competition, worst-junction order)."""

    @staticmethod
    def _random_counts(ann, jcsr, rng):
        # Fractional counts as 1/NH weighting produces them, with many values near the
        # calibration threshold (p75 >= 10) and some zeros.
        grid = np.arange(0, 241) / 12.0  # 0 .. 20 in steps of 1/12
        j_counts = rng.choice(grid, size=jcsr["n_junc"])
        j_counts[rng.random(jcsr["n_junc"]) < 0.08] = 0.0
        hi = rng.random(jcsr["n_junc"]) < 0.25
        j_counts[hi] *= rng.integers(2, 20, size=int(hi.sum()))
        return j_counts

    # 11 and 14 junctions put the calibration p75 between two values with weight 0.5
    # and 0.75, where NumPy's two-sided interpolation differs from a + t(b - a).
    @pytest.mark.parametrize("n_junc", [11, 12, 14])
    @pytest.mark.parametrize("seed", range(6))
    def test_random_counts_bit_identical(self, seed, n_junc):
        if not _rust_kernels():
            pytest.skip("majec_core without the v0.3 prior kernels")
        rng = np.random.default_rng(1000 + seed)
        ann = _make_synthetic_annotation(
            n_cal_genes=40, n_junc_per_cal=n_junc, vary_exon_lengths=True
        )
        jcsr = build_junction_csr(
            ann["tjo"],
            ann["tinfo"],
            ann["jmap"],
            ann["j_i2s"],
            splice_competitor_map=ann["scomp"],
            subset_relationships=ann["sub_rels"],
            n_total=ann["n_total"],
        )
        j_counts = self._random_counts(ann, jcsr, rng)
        prof_py = fit_coverage_profile(j_counts, jcsr, use_rust=False)
        prof_rs = fit_coverage_profile(j_counts, jcsr, use_rust=True)
        assert prof_rs["n_cal"] == prof_py["n_cal"]
        for key in ("f_u", "h5", "h3"):
            _assert_same_bits(prof_rs[key], prof_py[key])
        mod_counts = rng.uniform(0.0, 200.0, ann["n_total"])
        for cap_upper, cap_d in ((False, True), (True, False)):
            pen_py, z_py, st_py, _ = calculate_completeness_profile(
                j_counts,
                jcsr,
                prof_py,
                cap_upper=cap_upper,
                cap_d=cap_d,
                use_rust=False,
            )
            pen_rs, z_rs, st_rs, _ = calculate_completeness_profile(
                j_counts, jcsr, prof_py, cap_upper=cap_upper, cap_d=cap_d, use_rust=True
            )
            assert st_rs == st_py
            _assert_same_bits(pen_rs, pen_py)
            _assert_same_bits(z_rs, z_py)
            # Prior-tracking details: same dicts from both backends, all and filtered.
            some = jcsr["tx_ids"][rng.random(jcsr["n_spliced"]) < 0.5].tolist() + [
                10**7
            ]
            for tids in (None, some):
                det = [
                    calculate_completeness_profile(
                        j_counts,
                        jcsr,
                        prof_py,
                        cap_upper=cap_upper,
                        cap_d=cap_d,
                        track_details=True,
                        detail_tids=tids,
                        use_rust=ur,
                    )
                    for ur in (True, False)
                ]
                assert det[0][3] == det[1][3]
                assert len(det[0][3]) == (
                    jcsr["n_spliced"] if tids is None else len(some) - 1
                )
                _assert_same_bits(det[0][0], pen_py)
            out_py = calculate_subset_penalties_profile(
                mod_counts,
                j_counts,
                jcsr,
                prof_py,
                cap_upper=cap_upper,
                cap_d=cap_d,
                use_rust=False,
            )
            out_rs = calculate_subset_penalties_profile(
                mod_counts,
                j_counts,
                jcsr,
                prof_py,
                cap_upper=cap_upper,
                cap_d=cap_d,
                use_rust=True,
            )
            for a, b in zip(out_rs, out_py):
                _assert_same_bits(a, b)

    def test_calibration_p75_on_the_boundary(self):
        # One calibration transcript whose p75 is exactly 10.0 under np.percentile; the
        # one-sided a + t(b - a) gives 9.999999999999998 and would drop it, leaving 19
        # calibration transcripts and a flat fallback profile for the whole sample.
        a, b = 3.0957390128191937, 12.301420329060267
        boundary = np.array([1, 1, 1, 1, 1, 1, a, b, 20, 20], dtype=np.float64)
        assert float(np.percentile(boundary, 75)) == 10.0
        assert a + (b - a) * 0.75 < 10.0
        ann = _make_synthetic_annotation(
            n_cal_genes=20,
            n_junc_per_cal=10,
            vary_exon_lengths=True,
            include_multi_iso_and_subset=False,
        )
        jcsr = build_junction_csr(
            ann["tjo"], ann["tinfo"], ann["jmap"], ann["j_i2s"], n_total=ann["n_total"]
        )
        j_counts = np.full(jcsr["n_junc"], 50.0)
        pos0 = int(jcsr["cal_tx_pos"][0])
        j_counts[
            jcsr["tx_j_idx"][jcsr["tx_j_ptr"][pos0] : jcsr["tx_j_ptr"][pos0 + 1]]
        ] = boundary
        for use_rust in ([False, True] if _rust_kernels() else [False]):
            prof = fit_coverage_profile(j_counts, jcsr, use_rust=use_rust)
            assert prof["n_cal"] == 20 and prof["used_fallback"] is False, use_rust

    def test_interp_matches_numpy(self):
        from majec.utils.junction_profile import U_CENTERS, _interp_fu

        rng = np.random.default_rng(3)
        u = np.concatenate([rng.random(100_000), U_CENTERS, [0.0, 1.0]])
        f = rng.uniform(0.01, 5.0, 10)
        # Same formula, not necessarily the same bits: a compiled np.interp may fuse the
        # multiply-add (NumPy on macOS arm64 does; up to ~8 ulp after cancellation).
        np.testing.assert_allclose(
            _interp_fu(u, f), np.interp(u, U_CENTERS, f), rtol=0, atol=1e-13
        )

    def test_combine_z_does_not_depend_on_python_sum(self):
        # Python 3.12+ sums floats with compensation, so builtin sum() would give 1.0
        # for these weights where the Rust kernel's loop gives 0.9999999999999999.
        from majec.utils.junction_profile import _combine_z

        zs = [-3.25, -2.5, -0.75]
        wsum = 0.0
        dot = 0.0
        for w, z in zip((0.6, 0.3, 0.1), zs):
            wsum += w
            dot += w * z
        assert wsum == 0.9999999999999999
        assert _combine_z(zs) == min(zs[0], (dot / wsum) * 1.15)


class TestRustKernelInputValidation:
    """Malformed input must raise ValueError (an Exception, which multiprocessing
    propagates), never panic: PyO3's PanicException is a BaseException and would hang
    a worker pool."""

    @pytest.fixture
    def fit_args(self):
        if not _rust_kernels():
            pytest.skip("majec_core without the v0.3 prior kernels")
        ann = _make_synthetic_annotation(n_cal_genes=3, n_junc_per_cal=4)
        jcsr = build_junction_csr(
            ann["tjo"], ann["tinfo"], ann["jmap"], ann["j_i2s"], n_total=ann["n_total"]
        )
        j_counts = np.full(jcsr["n_junc"], 20.0)
        return [
            jcsr["tx_j_ptr"].copy(),
            jcsr["tx_j_idx"].copy(),
            jcsr["tx_j_u_bin"].copy(),
            jcsr["tx_j_d5_bin"].copy(),
            jcsr["tx_j_d3_bin"].copy(),
            jcsr["cal_tx_pos"].copy(),
            j_counts,
            15,
            20,
        ]

    def _fit(self, args):
        import majec_core

        return majec_core.fit_coverage_profile_rs(*args)

    def test_valid_input_runs(self, fit_args):
        self._fit(fit_args)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda a: a[1].__setitem__(0, 10**6),  # junction index out of range
            lambda a: a[1].__setitem__(0, -1),  # negative junction index
            lambda a: a.__setitem__(0, a[0][:-1]),  # offsets too short for nnz
            lambda a: a[0].__setitem__(1, a[0][2] + 1),  # offsets decrease
            lambda a: a[2].__setitem__(0, 10),  # u bin out of range
            lambda a: a[3].__setitem__(0, 4),  # d5 bin out of range
            lambda a: a.__setitem__(
                5, np.array([10**6], dtype=np.int32)
            ),  # cal position
            lambda a: a.__setitem__(4, a[4][:-1]),  # edge array length mismatch
            lambda a: a.__setitem__(6, a[6].astype(">f8")),  # big-endian counts
            lambda a: a.__setitem__(6, np.tile(a[6], (2, 1))),  # 2-D counts
        ],
    )
    def test_malformed_input_raises_value_error(self, fit_args, mutate):
        mutate(fit_args)
        with pytest.raises(ValueError):
            self._fit(fit_args)

    def test_wrapper_coerces_dtype_and_byte_order(self):
        if not _rust_kernels():
            pytest.skip("majec_core without the v0.3 prior kernels")
        ann = _make_synthetic_annotation(
            n_cal_genes=25, n_junc_per_cal=12, vary_exon_lengths=True
        )
        jcsr = build_junction_csr(
            ann["tjo"], ann["tinfo"], ann["jmap"], ann["j_i2s"], n_total=ann["n_total"]
        )
        j_counts = _build_biased_counts(
            ann, jcsr, "polyA_3prime", np.random.default_rng(5)
        )
        ref = fit_coverage_profile(j_counts, jcsr, use_rust=True)
        odd = dict(jcsr)
        odd["tx_j_ptr"] = jcsr["tx_j_ptr"].astype(np.int64)
        odd["tx_j_idx"] = jcsr["tx_j_idx"].astype(">i4")
        got = fit_coverage_profile(j_counts.astype(">f8"), odd, use_rust=True)
        for key in ("f_u", "h5", "h3"):
            _assert_same_bits(got[key], ref[key])


class TestReviewEdgeCases:
    """Inputs that would make the backends disagree are rejected by both; unstranded
    transcripts get no profile geometry."""

    @staticmethod
    def _setup():
        ann = _make_synthetic_annotation(
            n_cal_genes=40, n_junc_per_cal=12, vary_exon_lengths=True
        )
        jcsr = build_junction_csr(
            ann["tjo"],
            ann["tinfo"],
            ann["jmap"],
            ann["j_i2s"],
            splice_competitor_map=ann["scomp"],
            subset_relationships=ann["sub_rels"],
            n_total=ann["n_total"],
        )
        j_counts = _build_biased_counts(
            ann, jcsr, "polyA_3prime", np.random.default_rng(1)
        )
        return ann, jcsr, j_counts, fit_coverage_profile(j_counts, jcsr, use_rust=False)

    @pytest.mark.parametrize("use_rust", [False, True])
    def test_non_finite_counts_and_bad_params_raise(self, use_rust):
        if use_rust and not _rust_kernels():
            pytest.skip("majec_core without the v0.3 prior kernels")
        ann, jcsr, j_counts, prof = self._setup()
        bad = j_counts.copy()
        bad[3] = np.nan
        with pytest.raises(ValueError):
            fit_coverage_profile(bad, jcsr, use_rust=use_rust)
        with pytest.raises(ValueError):
            calculate_completeness_profile(bad, jcsr, prof, use_rust=use_rust)
        with pytest.raises(ValueError):
            calculate_completeness_profile(
                j_counts, jcsr, prof, overdispersion=-1.0, use_rust=use_rust
            )
        with pytest.raises(ValueError):
            calculate_completeness_profile(
                j_counts, jcsr, prof, g_min=0.0, use_rust=use_rust
            )
        mod = np.full(ann["n_total"], 10.0)
        with pytest.raises(ValueError):
            calculate_subset_penalties_profile(mod, bad, jcsr, prof, use_rust=use_rust)
        with pytest.raises(ValueError):
            calculate_subset_penalties_profile(
                mod, j_counts, jcsr, prof, confidence_threshold=0.0, use_rust=use_rust
            )
        with pytest.raises(ValueError):  # 2-D input is not silently flattened
            calculate_completeness_profile(
                np.tile(j_counts, (2, 1)), jcsr, prof, use_rust=use_rust
            )

    def test_rust_rejects_unaligned_buffer(self):
        if not _rust_kernels():
            pytest.skip("majec_core without the v0.3 prior kernels")
        import majec_core

        ann, jcsr, j_counts, _ = self._setup()
        raw = bytearray(j_counts.nbytes + 1)
        unaligned = memoryview(raw)[1:].cast("d")  # float64 view at an odd address
        unaligned[:] = memoryview(j_counts.tobytes()).cast("d")
        # PyO3 refuses it while extracting the buffer (BufferError); the kernel's own
        # alignment check (ValueError) is the backstop. Both are Exceptions.
        with pytest.raises((BufferError, ValueError)):
            majec_core.fit_coverage_profile_rs(
                jcsr["tx_j_ptr"],
                jcsr["tx_j_idx"],
                jcsr["tx_j_u_bin"],
                jcsr["tx_j_d5_bin"],
                jcsr["tx_j_d3_bin"],
                jcsr["cal_tx_pos"],
                unaligned,
                15,
                20,
            )

    def test_unstranded_transcripts_have_no_geometry(self):
        ann = _make_synthetic_annotation(
            n_cal_genes=25, n_junc_per_cal=12, vary_exon_lengths=True
        )
        dot_tid = 0
        ann["tinfo"][dot_tid] = dict(ann["tinfo"][dot_tid], strand=".")
        jcsr = build_junction_csr(
            ann["tjo"], ann["tinfo"], ann["jmap"], ann["j_i2s"], n_total=ann["n_total"]
        )
        pos = int(jcsr["tid_to_spliced"][dot_tid])
        assert jcsr["tx_has_geom"][pos] == 0
        assert pos not in set(jcsr["cal_tx_pos"].tolist())
