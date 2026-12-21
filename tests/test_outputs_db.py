"""0.2.1 output overhaul: the junction-count table, the manifest, and a database
built from a --light run without a cache (the case that used to fail)."""

import gzip
import json
import os
import pickle
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).parent / "data"
BAM = DATA / "demo_singleend.bam"
ANN = DATA / "demo_singleend_annotation.pkl.gz"
SAMPLE = "demo_singleend"

pytestmark = pytest.mark.skipif(not BAM.exists(), reason="demo fixture missing")


def _env():
    # majec_build_db shells out to the sqlite3 CLI; the env's own copy comes first
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    return env


def _call(module, argv, cwd, check=True):
    code = (
        f"import sys; from {module} import main; "
        "sys.argv = ['tool'] + sys.argv[1:]; main()"
    )
    return subprocess.run(
        [sys.executable, "-c", code] + [str(a) for a in argv],
        check=check,
        capture_output=True,
        text=True,
        cwd=cwd,
        env=_env(),
    )


def _pipeline(workdir, tag, extra):
    prefix = workdir / tag
    _call(
        "majec.pipeline",
        [
            "--annotation",
            ANN,
            "--bams",
            BAM,
            "--threads",
            1,
            "--tempdir",
            workdir,
            "--use_junction_completeness",
            "--use_subset_penalty",
            "--output_tpm",
            "--prefix",
            prefix,
        ]
        + extra,
        cwd=workdir,
    )
    return prefix


@pytest.fixture(scope="module")
def light_run(tmp_path_factory):
    """--light, no cache: the leanest run there is."""
    workdir = tmp_path_factory.mktemp("light")
    return _pipeline(workdir, "lt", ["--light"])


@pytest.fixture(scope="module")
def light_db(light_run):
    pytest.importorskip("polars", reason="majec_build_db needs the database extra")
    if not shutil.which("sqlite3", path=_env()["PATH"]):
        pytest.skip("sqlite3 command-line program not found")
    db = light_run.parent / "lt.db"
    _call(
        "majec.database",
        ["--run_manifests", f"{light_run}_run_manifest.json", "--output_db", db],
        cwd=light_run.parent,
    )
    return db


@pytest.fixture(scope="module")
def annotation():
    with gzip.open(ANN, "rb") as f:
        return pickle.load(f)


def test_every_run_writes_junction_counts(light_run, annotation):
    df = pd.read_csv(f"{light_run}_junction_counts.tsv", sep="\t", index_col=0)
    assert df.index.name == "junction_id"
    assert list(df.columns) == [SAMPLE]
    assert len(df) > 0 and (df.values > 0).any()
    # keyed by the annotation's own junction IDs
    assert set(df.index) <= set(annotation["junction_int_to_string"])


def test_manifest_lists_only_written_files(light_run):
    m = json.load(open(f"{light_run}_run_manifest.json"))
    assert m["samples"] == [SAMPLE]
    assert m["outputs"]["light"] is True and m["outputs"]["output_confidence"] is False
    assert m["junction_counts"] == "fragment_1/NH"
    assert m["arguments"]["light"] is True
    assert "junction_counts" in m["summary_files"]
    assert all(Path(p).exists() for p in m["summary_files"].values())
    assert "group_confidence" not in m["summary_files"]
    assert m["per_sample_files"] == {}
    assert m["cache_files"] == {}


def test_database_builds_from_a_light_run_without_cache(light_run, light_db):
    con = sqlite3.connect(light_db)
    tsv = pd.read_csv(f"{light_run}_junction_counts.tsv", sep="\t", index_col=0)
    n, total = con.execute(
        "SELECT COUNT(*), SUM(read_count) FROM junction_counts"
    ).fetchone()
    assert n == int((tsv[SAMPLE] > 0).sum())
    assert total == pytest.approx(tsv[SAMPLE].sum(), rel=1e-9)
    assert (
        con.execute("SELECT COUNT(*) FROM transcript_junction_summary").fetchone()[0]
        > 0
    )
    assert con.execute("SELECT COUNT(*) FROM final_counts_tpm").fetchone()[0] > 0


def test_database_records_its_runs(light_db):
    con = sqlite3.connect(light_db)
    rows = con.execute(
        "SELECT samples, light, output_confidence, junction_counts_rule, arguments_json "
        "FROM run_info"
    ).fetchall()
    assert len(rows) == 1
    samples, light, conf, rule, args_json = rows[0]
    assert (samples, light, conf, rule) == (SAMPLE, 1, 0, "fragment_1/NH")
    assert json.loads(args_json)["light"] is True


def test_database_describes_itself(light_db):
    con = sqlite3.connect(light_db)
    tables = dict(
        con.execute(
            "SELECT table_name, n_rows FROM table_descriptions WHERE column_name = ''"
        ).fetchall()
    )
    for t in ("final_counts_tpm", "junction_counts", "run_info", "priors"):
        assert t in tables
    assert tables["junction_counts"] > 0
    assert tables["priors"] == 0  # a --light run has no prior reports...
    (desc,) = con.execute(
        "SELECT description FROM table_descriptions "
        "WHERE table_name = 'priors' AND column_name = ''"
    ).fetchone()
    assert "NOT IN THIS DATABASE" in desc  # ...and the description says so
    # every column of every present table is described
    for (table,) in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name != 'table_descriptions'"
    ).fetchall():
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        described = {
            r[0]
            for r in con.execute(
                "SELECT column_name FROM table_descriptions WHERE table_name = ? "
                "AND column_name != '' AND description != ''",
                (table,),
            )
        }
        assert cols <= described, (table, cols - described)


def test_confidence_mode_needs_confidence_tables(light_db):
    out = light_db.parent
    (out / "cmp.txt").write_text(f"x; sample_id={SAMPLE}; sample_id={SAMPLE}\n")
    res = _call(
        "majec.analysis.deseq2",
        [
            "--db",
            light_db,
            "--comparisons_file",
            out / "cmp.txt",
            "--output_dir",
            out / "deseq",
            "--level",
            "gene",
            "--confidence_mode",
            "append",
        ],
        cwd=out,
        check=False,
    )
    assert res.returncode == 1
    assert "--output_confidence" in res.stderr


def test_output_confidence_writes_what_the_reports_need(tmp_path):
    prefix = _pipeline(tmp_path, "oc", ["--output_confidence"])
    m = json.load(open(f"{prefix}_run_manifest.json"))
    assert set(m["per_sample_files"][SAMPLE]) >= {"priors", "metrics_sparse"}
    assert "group_confidence" in m["summary_files"]
    assert "prior_adjustment_summary" in m["summary_files"]
    # completeness statistics are debugging detail now (--verbose_output only)
    assert not list(tmp_path.glob("*_junction_completeness_stats.json"))
    pri = pd.read_csv(m["per_sample_files"][SAMPLE]["priors"], sep="\t", index_col=0)
    sub = pri["subset_penalty"]
    assert ((sub > 0) & (sub <= 1)).all()


def test_db_summary_matches_the_builder_definition(light_run, annotation):
    """majec_build_db rebuilds per-transcript junction summaries from the table;
    they must equal what the builders compute from the same counts."""
    from majec.database import _junction_metrics_from_counts
    from majec.eqc_builder import build_junction_metrics_from_counts

    s2i = annotation["junction_string_to_int"]
    tsv = pd.read_csv(f"{light_run}_junction_counts.tsv", sep="\t", index_col=0)[SAMPLE]
    tsv = tsv[tsv > 0]
    ours = _junction_metrics_from_counts(
        {s2i[k]: v for k, v in tsv.items()}, annotation["junction_map"]
    )
    builders = build_junction_metrics_from_counts(
        {k.rsplit(":", 1)[0]: v for k, v in tsv.items()},
        annotation["junction_map"],
        annotation["junction_int_to_string"],
        s2i,
    )
    assert set(ours) == set(builders)
    for t, m in ours.items():
        b = builders[t]
        assert m["observed_junctions"] == pytest.approx(b["observed_junctions"])
        for f in (
            "junction_read_count",
            "unique_junction_reads",
            "shared_junction_reads",
            "n_unique_junctions",
            "n_shared_junctions",
        ):
            assert m[f] == pytest.approx(b[f]), (t, f)


def test_visualize_tolerates_missing_penalty_columns():
    pytest.importorskip("plotly")
    from majec.analysis.visualization import _prior_select_sql

    con = sqlite3.connect(":memory:")
    con.execute(
        "CREATE TABLE priors (sample_id_int INT, transcript_id_int INT, "
        "initial_count REAL, final_count REAL, completeness_penalty REAL, tsl_penalty REAL)"
    )
    sql = _prior_select_sql(con)
    assert "p.completeness_penalty" in sql
    assert "ELSE 1.0 END AS adjusted_subset_penalty" in sql
    assert "NULL AS n_observed_junctions" in sql


def test_merge_pdfs_joins_pages_in_order(tmp_path):
    """majec_visualize --save_pdf joins per-sample pages with pypdf (PyPDF2 was
    dropped: deprecated, with an unfixed infinite-loop advisory)."""
    pytest.importorskip("plotly")
    pypdf = pytest.importorskip("pypdf")
    import io

    from majec.analysis.visualization import merge_pdfs

    blobs = []
    for width in (100, 200, 300):  # page width marks the order
        w = pypdf.PdfWriter()
        w.add_blank_page(width=width, height=50)
        buf = io.BytesIO()
        w.write(buf)
        blobs.append(buf.getvalue())
    out = merge_pdfs(blobs, tmp_path / "joined.pdf")
    pages = pypdf.PdfReader(out).pages
    assert [round(float(p.mediabox.width)) for p in pages] == [100, 200, 300]


def test_verbose_outputs_name_transcripts_not_integer_codes(tmp_path, annotation):
    """hardest_competitor and the isoform-report transcript columns once held
    internal integer codes in the --verbose_output files."""
    prefix = _pipeline(tmp_path, "vb", ["--output_confidence", "--verbose_output"])
    ids = set(annotation["int_to_string"])
    checked = 0
    for pattern, cols in (
        ("*_counts_with_confidence.tsv.gz", ["hardest_competitor"]),
        ("*_distinguishability_detailed.tsv.gz", ["hardest_competitor"]),
        ("*_isoform_discrimination_detailed.tsv.gz", ["transcript1", "transcript2"]),
    ):
        for f in tmp_path.glob(pattern):
            df = pd.read_csv(f, sep="\t", low_memory=False)
            for c in cols:
                values = df[c].dropna()
                assert set(values.astype(str)) <= ids, (f.name, c, list(values.head(3)))
                checked += len(values)
    if not checked:
        pytest.skip("the demo fixture produced no competitor values to check")


def _numeric_columns_holding_text(con):
    bad = []
    for (table,) in con.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
    ).fetchall():
        for _, col, decl, *_ in con.execute(f"PRAGMA table_info({table})"):
            if decl.upper() in ("REAL", "INTEGER"):
                (n,) = con.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE typeof(\"{col}\") = 'text'"
                ).fetchone()
                if n:
                    bad.append((table, col, n))
    return bad


def test_database_import_writes_null_not_empty_text(tmp_path):
    """CSV has no NULL: through 0.2.0 a missing value reached REAL and INTEGER
    columns as the text '' (booleans as 'true'/'false', infinities as 'inf'),
    which AVG() counts as 0 and comparisons sort above every number."""
    pl = pytest.importorskip("polars")
    if not shutil.which("sqlite3", path=_env()["PATH"]):
        pytest.skip("sqlite3 command-line program not found")
    from majec.database import _import_csv_into_sqlite

    db = str(tmp_path / "t.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (n INTEGER, f REAL, b INTEGER, s TEXT)")
    con.commit()
    df = pl.DataFrame(
        {
            "n": [1, 2, 3, 4, 5],
            "f": [1.5, None, float("inf"), float("-inf"), float("nan")],
            "b": [True, False, None, True, False],
            "s": ["a", None, "inf", "x", "y"],
        }
    )
    old_path = os.environ["PATH"]
    os.environ["PATH"] = _env()["PATH"]
    try:
        _import_csv_into_sqlite(db, "t", df, ["n", "f", "b", "s"])
        _import_csv_into_sqlite(db, "t", df, ["n", "f", "b", "s"])  # a second batch
        # nothing to convert: the plain .import path
        _import_csv_into_sqlite(db, "t", df.head(1), ["n", "f", "b", "s"])
    finally:
        os.environ["PATH"] = old_path
    rows = con.execute("SELECT n, f, b, s FROM t ORDER BY rowid").fetchall()
    first = [(1, 1.5, 1, "a"), (2, None, 0, None), (3, float("inf"), None, "inf")]
    first += [(4, float("-inf"), 1, "x"), (5, None, 0, "y")]
    assert rows == first + first + first[:1]
    assert not _numeric_columns_holding_text(con)
    assert con.execute("SELECT COUNT(*) FROM t WHERE f < -2").fetchone()[0] == 2
    assert con.execute("SELECT AVG(f) FROM t WHERE ABS(f) < 1e308").fetchone()[0] == 1.5
    # no staging table left behind
    assert {r[0] for r in con.execute("SELECT name FROM sqlite_master")} == {"t"}


@pytest.fixture(scope="module")
def confidence_db(tmp_path_factory):
    pytest.importorskip("polars", reason="majec_build_db needs the database extra")
    if not shutil.which("sqlite3", path=_env()["PATH"]):
        pytest.skip("sqlite3 command-line program not found")
    workdir = tmp_path_factory.mktemp("conf")
    prefix = _pipeline(workdir, "cf", ["--output_confidence"])
    db = workdir / "cf.db"
    _call(
        "majec.database",
        ["--run_manifests", f"{prefix}_run_manifest.json", "--output_db", db],
        cwd=workdir,
    )
    return db


def test_database_numeric_columns_hold_no_text(confidence_db):
    con = sqlite3.connect(confidence_db)
    for table in ("counts_with_confidence", "group_confidence", "priors"):
        assert con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] > 0, table
    assert not _numeric_columns_holding_text(con)
    # entropy's placeholder for "no read sources" is NULL, not a number
    (n,) = con.execute(
        "SELECT COUNT(*) FROM counts_with_confidence "
        "WHERE n_sources = 0 AND entropy IS NOT NULL"
    ).fetchone()
    assert n == 0


def test_database_carries_sample_qc(light_run, light_db):
    con = sqlite3.connect(light_db)
    tsv = pd.read_csv(f"{light_run}_sample_qc.tsv", sep="\t")
    db = pd.read_sql(
        "SELECT m.sample_id, q.* FROM sample_qc q "
        "JOIN sample_metadata m USING (sample_id_int)",
        con,
    )
    assert list(db["sample_id"]) == [SAMPLE]
    assert set(tsv.columns) - {"sample"} == set(db.columns) - {
        "sample_id",
        "sample_id_int",
    }
    for col in tsv.columns.drop("sample"):
        a, b = tsv.loc[0, col], db.loc[0, col]
        if pd.isna(a):
            assert b is None or pd.isna(b), col
        elif isinstance(a, str):
            assert a == b, col
        else:
            assert float(b) == pytest.approx(float(a)), col
    # The notices table exists even when nothing fired
    cols = [r[1] for r in con.execute("PRAGMA table_info(sample_qc_notices)")]
    assert cols == [
        "scope",
        "run_prefix",
        "cohort",
        "code",
        "message",
        "samples",
        "details_json",
    ]
    # The demo annotation has no TE loci, so no context, but the column exists
    (n,) = con.execute(
        "SELECT COUNT(*) FROM transcript_annotations WHERE genomic_context IS NOT NULL"
    ).fetchone()
    assert n == 0


def _qc_frame(names, te, intronic, spliced, mode="short_read", strand=2):
    return pd.DataFrame(
        {
            "sample": names,
            "mode": mode,
            "strandedness": strand,
            "n_primary_reads": 1_000_000,
            "n_gene_assigned": 600_000,
            "n_no_feature": 300_000,
            "te_pct_all": te,
            "te_pct_canonical": te,
            "intronic_non_te_sense_ratio": intronic,
            "gene_spliced_frac": spliced,
            "intronic_antisense_to_sense": 0.05,
            "exonic_antisense_ratio": 0.02,
            "top_rmsk_subfamily": "L1PA2:L1:LINE",
        }
    )


def test_sample_qc_notices_re_evaluated_over_the_whole_database(tmp_path):
    """Two chunks of four samples: neither run has the six samples the coupling
    notice needs, the database does. Run notices are kept as the runs raised them."""
    pytest.importorskip("polars")
    from majec.database import ingest_sample_qc

    names = [f"S{i}" for i in range(8)]
    sr = _qc_frame(
        names,
        te=[2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 15.0],
        intronic=[0.10, 0.15, 0.20, 0.26, 0.33, 0.40, 0.48, 0.60],
        spliced=[0.60, 0.57, 0.53, 0.50, 0.46, 0.42, 0.38, 0.33],
    )
    sr.loc[7, "exonic_antisense_ratio"] = 1.1  # one sample run with the wrong strand
    lr = _qc_frame(
        ["L0", "L1", "GHOST"],
        te=[1.0, 1.1, 1.2],
        intronic=[0.01, 0.01, 0.01],
        spliced=[0.7, 0.7, 0.7],
        mode="long_read",
        strand=1,
    )
    lr.loc[1, "top_rmsk_subfamily"] = None
    paths = []
    for name, df in (("c1", sr.iloc[:4]), ("c2", sr.iloc[4:]), ("c3", lr)):
        p = tmp_path / f"{name}_sample_qc.tsv"
        df.to_csv(p, sep="\t", index=False, na_rep="NA")
        paths.append(str(p))
    sample_map = {n: i for i, n in enumerate(names + ["L0", "L1"])}  # no GHOST
    run_notice = {"code": "x", "message": "m", "samples": ["S1"], "n_flagged": 1}
    runs = [
        {"run_prefix": "c1", "sample_qc_warnings": [run_notice]},
        {"run_prefix": "c2"},  # a manifest with no sample_qc_warnings key (0.2.0 runs)
        {"run_prefix": "c3", "sample_qc_warnings": []},
    ]
    con = sqlite3.connect(tmp_path / "t.db")
    ingest_sample_qc(con, paths, sample_map, runs)

    qc = pd.read_sql("SELECT * FROM sample_qc ORDER BY sample_id_int", con)
    assert list(qc["sample_id_int"]) == list(range(10))  # GHOST left out
    assert "sample" not in qc.columns
    decl = {r[1]: r[2] for r in con.execute("PRAGMA table_info(sample_qc)")}
    assert decl["n_gene_assigned"] == "INTEGER" and decl["strandedness"] == "INTEGER"
    assert decl["mode"] == "TEXT" and decl["te_pct_canonical"] == "REAL"
    (n_null,) = con.execute(
        "SELECT COUNT(*) FROM sample_qc WHERE top_rmsk_subfamily IS NULL"
    ).fetchone()
    assert n_null == 1
    assert not _numeric_columns_holding_text(con)

    notes = pd.read_sql("SELECT * FROM sample_qc_notices", con)
    run_rows = notes[notes["scope"] == "run"]
    assert run_rows[["run_prefix", "code", "samples"]].values.tolist() == [
        ["c1", "x", "S1"]
    ]
    assert json.loads(run_rows["details_json"].iloc[0]) == {"n_flagged": 1}
    db_rows = notes[notes["scope"] == "database"]
    assert db_rows["run_prefix"].isna().all()
    by_code = db_rows.set_index("code")
    assert by_code.loc["pre_mrna_te_coupling", "cohort"] == "short_read, strandedness 2"
    details = json.loads(by_code.loc["pre_mrna_te_coupling", "details_json"])
    assert details["n_samples"] == 8 and details["splice_corroborated"] is True
    assert by_code.loc["possible_strandedness_mismatch", "samples"] == "S7"
    # the two long-read samples form their own cohort and raise nothing
    assert set(db_rows["cohort"]) == {"short_read, strandedness 2"}


def test_annotation_ingest_records_te_genomic_context():
    pytest.importorskip("polars")
    from majec.database import (
        create_schema,
        ingest_annotation_data,
        te_context_codes_for,
    )
    from majec.eqc_builder import ExonIntervalIndex

    def anno():
        tx = {
            0: {"chr": "chr1", "start": 1000, "end": 5000, "strand": "+"},
            1: {"chr": "chr1", "start": 2000, "end": 2300, "strand": "+"},
            2: {"chr": "chr1", "start": 1100, "end": 1150, "strand": "-"},
            3: {"chr": "chr1", "start": 50000, "end": 50300, "strand": "+"},
        }
        for tid, info in tx.items():
            info["feature_type"] = "gene" if tid == 0 else "te"
            info["gene_id"] = f"F{tid}"
        names = ["T1", "TE_intron", "TE_exon_as", "TE_far"]
        eidx = ExonIntervalIndex()
        eidx.add_exon("chr1", 1000, 1200, "+", 0)
        eidx.add_exon("chr1", 4800, 5000, "+", 0)
        for tid in (1, 2, 3):
            eidx.add_exon(
                "chr1", tx[tid]["start"], tx[tid]["end"], tx[tid]["strand"], tid
            )
        return {
            "int_to_string": names,
            "string_to_int": {n: i for i, n in enumerate(names)},
            "transcript_info": tx,
            "exon_index": eidx,
            "subset_relationships": {},
            "transcript_junction_order": {},
            "junction_map": {},
            "junction_int_to_string": [],
            "junction_string_to_int": {},
        }

    expected = {
        "T1": None,
        "TE_intron": "intronic_sense",
        "TE_exon_as": "exonic_antisense",
        "TE_far": "intergenic_gt5kb",
    }
    old = anno()  # annotation built before the codes were stored: classified here
    stored = anno()
    stored["te_context_codes"] = te_context_codes_for(old)
    stored["exon_index"] = None  # stored codes need no exon index
    for a in (old, stored):
        con = sqlite3.connect(":memory:")
        cur = con.cursor()
        create_schema(cur)
        ingest_annotation_data(con, cur, a, te_context_codes=te_context_codes_for(a))
        got = dict(
            con.execute(
                "SELECT transcript_id_str, genomic_context FROM transcript_annotations"
            )
        )
        assert got == expected
