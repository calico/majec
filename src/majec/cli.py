"""Console entry points for the commands that need an optional extra or an
external program.

Each checks its requirements before importing the module that uses them, so a
missing piece produces one line saying how to install it instead of an
ImportError traceback. The modules themselves stay importable (tests and library
use go straight to majec.database, majec.analysis.visualization, ...).
"""

import importlib.util
import shutil
import sys


def _require(tool, modules=(), extra=None, programs=()):
    """Exit with an install hint if Python modules or programs are missing.

    programs: (name, how_to_install) pairs, looked up on PATH.
    """
    problems = []
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        pkgs = " ".join(missing)
        problems.append(
            f"the Python package{'s' if len(missing) > 1 else ''} {pkgs} "
            f"(pip install 'majec[{extra}]', or mamba install -c conda-forge {pkgs})"
        )
    for name, how in programs:
        if shutil.which(name) is None:
            problems.append(f"the {name} program ({how})")
    if problems:
        print(f"{tool} needs {' and '.join(problems)}.", file=sys.stderr)
        sys.exit(1)


def build_db():
    _require(
        "majec_build_db",
        ["polars"],
        "database",
        [
            (
                "sqlite3",
                "SQLite's command-line tool: mamba install -c conda-forge sqlite",
            )
        ],
    )
    from majec.database import main

    main()


def visualize():
    # kaleido (SVG/PDF), pypdf (combined PDFs) and xlsxwriter (--export_excel)
    # are needed only for those options; the command checks them itself.
    _require("majec_visualize", ["plotly"], "viz")
    from majec.analysis.visualization import main

    main()


def calc_thresholds():
    _require(
        "majec_calc_thresholds",
        programs=[
            (
                "featureCounts",
                "Subread 2.0.2 or later: mamba install -c bioconda 'subread>=2.0.2'",
            )
        ],
    )
    from majec.tools.thresholds import main

    main()
