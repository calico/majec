"""Helper tools without shell commands (0.2.1).

majec_calc_frag_len used a samtools | awk shell pipeline and majec_calc_thresholds
a featureCounts shell string; both broke on paths with quotes or $ and were
flagged by security scanners. The replacements must give the same answers.
"""

import glob
import os
import shlex
import shutil
import tempfile
from argparse import Namespace
from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"
PAIRED_BAM = DATA / "pseudogene_sim_sample01.bam"


# (num_pairs, min_len, max_len, burn_in) -> (mean, sd) printed by the old pipeline
# on this fixture (awk prints 6 significant digits)
OLD_PIPELINE = {
    (5000, 50, 1000, 0.1): (291.596, 137.785),
    (300, 100, 400, 0.2): (249.0, 25.4223),
}


@pytest.mark.skipif(not PAIRED_BAM.exists(), reason="fixture missing")
@pytest.mark.parametrize("params", list(OLD_PIPELINE), ids=["defaults", "small_window"])
def test_fragment_stats_match_the_old_shell_pipeline(tmp_path, params):
    from majec.tools.fragment_lengths import get_cDNA_fragment_stats

    n, lo, hi, burn = params
    path, ok, err = get_cDNA_fragment_stats(PAIRED_BAM, tmp_path, n, lo, hi, burn)
    assert ok and err is None
    import json

    stats = json.load(open(path))
    mean, sd = OLD_PIPELINE[params]
    assert float(f"{stats['mean']:.6g}") == mean
    assert float(f"{stats['std_dev']:.6g}") == sd


@pytest.mark.skipif(not PAIRED_BAM.exists(), reason="fixture missing")
def test_fragment_stats_report_an_empty_range(tmp_path):
    from majec.tools.fragment_lengths import get_cDNA_fragment_stats

    _, ok, err = get_cDNA_fragment_stats(PAIRED_BAM, tmp_path, 1000, 5000, 6000, 0.1)
    assert not ok and err == "No valid pairs found in range [5000, 6000]"


@pytest.mark.parametrize("paired", [True, False])
def test_featurecounts_arguments_unchanged(paired):
    from majec.tools.thresholds import featurecounts_command

    args = Namespace(strandedness=2, paired_end=paired)
    gtf, out, bam = "/d/my gtf/g.gtf", "/t/o u/fc.tsv", "/d/s 1.bam"
    flag = "-p --countReadPairs" if paired else ""
    old = (
        f'featureCounts -a "{gtf}" -o "{out}" -s 2 '
        f'-T 1 -t exon -g transcript_id {flag} -Q 30 -O --fraction "{bam}"'
    )
    # the argument list featureCounts received from the old shell string
    assert featurecounts_command(gtf, out, bam, args) == shlex.split(old)


def test_featurecounts_paths_are_passed_literally():
    """The shell expanded $ in paths; an argument list passes them unchanged."""
    from majec.tools.thresholds import featurecounts_command

    args = Namespace(strandedness=0, paired_end=False)
    cmd = featurecounts_command("/d/a$HOME.gtf", "/t/o.tsv", '/d/b"$(x)".bam', args)
    assert cmd[2] == "/d/a$HOME.gtf" and cmd[-1] == '/d/b"$(x)".bam'


def test_database_temp_csv_is_removed_even_on_failure(tmp_path):
    pl = pytest.importorskip("polars")
    if not shutil.which("sqlite3"):
        pytest.skip("sqlite3 command-line program not found")
    import subprocess

    from majec.database import _import_csv_into_sqlite

    pattern = os.path.join(tempfile.gettempdir(), "majec_no_such_table_*.csv")
    before = set(glob.glob(pattern))
    # a directory is not a database, so sqlite3 fails
    with pytest.raises(subprocess.CalledProcessError):
        _import_csv_into_sqlite(
            str(tmp_path), "no_such_table", pl.DataFrame({"a": [1]}), ["a"]
        )
    assert set(glob.glob(pattern)) == before


def test_frag_len_tool_warns_it_is_deprecated(tmp_path, monkeypatch, caplog):
    import sys

    from majec.tools import fragment_lengths as F

    empty = tmp_path / "bams.txt"
    empty.write_text("")
    monkeypatch.setattr(
        sys, "argv", ["majec_calc_frag_len", str(empty), "-o", str(tmp_path / "o")]
    )
    with caplog.at_level("WARNING"):
        try:
            F.main()
        except SystemExit:
            pass
    assert "deprecated and will be removed in 0.4.0" in caplog.text


def test_frag_stats_dir_is_marked_deprecated():
    from majec.pipeline import FRAG_STATS_DIR_DEPRECATED, build_argument_parser

    assert "removed in 0.4.0" in FRAG_STATS_DIR_DEPRECATED
    action = next(
        a
        for a in build_argument_parser()._actions
        if "--frag_stats_dir" in a.option_strings
    )
    assert action.help.startswith("Deprecated (removed in 0.4.0)")


def test_derive_multiplicity_is_marked_deprecated():
    from majec.pipeline import build_argument_parser

    action = next(
        a
        for a in build_argument_parser()._actions
        if "--derive_multiplicity" in a.option_strings
    )
    assert action.help.startswith("Deprecated (removed in 0.4.0)")


@pytest.mark.parametrize(
    "extra, warns",
    [
        (["--derive_multiplicity", "off"], True),
        (["--derive_multiplicity", "on", "--long_read"], True),
        # The mode runs, so the builder warns after the scan instead.
        (["--derive_multiplicity", "on"], False),
        ([], False),
    ],
)
def test_derive_multiplicity_flag_warns_when_the_mode_never_runs(
    caplog, tmp_path, extra, warns
):
    from majec.pipeline import (
        DERIVE_MULTIPLICITY_DEPRECATED,
        build_argument_parser,
        validate_args,
    )

    bam = str(Path(__file__).parent / "data" / "demo_singleend.bam")
    args = build_argument_parser().parse_args(
        ["--annotation", "x.pkl.gz", "--bams", bam, "--prefix", str(tmp_path / "out")]
        + extra
    )
    with caplog.at_level("WARNING"):
        validate_args(args)
    assert (DERIVE_MULTIPLICITY_DEPRECATED in caplog.text) is warns
