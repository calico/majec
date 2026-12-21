"""Entry points: every console script resolves, and the commands with optional
requirements say how to install a missing one instead of raising ImportError."""

import importlib
import tomllib
from pathlib import Path

import pytest

import majec.cli as cli

ROOT = Path(__file__).parent.parent


def _scripts():
    with open(ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)["project"]["scripts"]


@pytest.mark.parametrize("name", sorted(_scripts()))
def test_console_script_resolves(name):
    module, func = _scripts()[name].split(":")
    try:
        mod = importlib.import_module(module)
    except ImportError as e:  # an optional extra this env lacks
        pytest.skip(f"{module} needs {e.name}")
    assert callable(getattr(mod, func))


def test_missing_extra_names_the_install_command(monkeypatch, capsys):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(SystemExit) as exc:
        cli._require("majec_build_db", ["polars"], "database")
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "majec_build_db needs the Python package polars" in err
    assert "pip install 'majec[database]'" in err
    assert "mamba install -c conda-forge polars" in err


def test_missing_program_names_how_to_get_it(monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit):
        cli._require("majec_calc_thresholds", programs=[("featureCounts", "Subread")])
    assert "needs the featureCounts program (Subread)" in capsys.readouterr().err


def test_nothing_missing_means_no_exit(monkeypatch):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/" + name)
    cli._require("t", ["polars"], "database", [("sqlite3", "x")])


def test_pipeline_needs_majec_core_or_pysam(monkeypatch):
    """Either builder is enough; with neither, the pipeline stops at startup."""
    import majec.pipeline as P

    real_find_spec = P.importlib.util.find_spec
    no_pysam = lambda name: (
        None if name == "pysam" else real_find_spec(name)
    )  # noqa: E731

    monkeypatch.setattr(P, "RUST_AVAILABLE", True)
    monkeypatch.setattr(P.importlib.util, "find_spec", no_pysam)
    assert P._missing_eqc_builder() is None  # majec-core alone

    monkeypatch.setattr(P, "RUST_AVAILABLE", False)
    monkeypatch.setattr(P.importlib.util, "find_spec", real_find_spec)
    assert P._missing_eqc_builder() is None  # pysam alone

    monkeypatch.setattr(P.importlib.util, "find_spec", no_pysam)
    msg = P._missing_eqc_builder()  # neither
    assert "pip install 'majec[rust]'" in msg and "pysam" in msg
