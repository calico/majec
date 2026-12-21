"""Keep the three declarations of the package version from drifting apart.

__init__.py froze at 0.1.2 while pyproject.toml went on to 0.1.3, 0.1.4 and
0.1.5. Nothing caught it because nothing reads __version__ yet -- it is a
decorative constant here, and only starts mislabeling anything once the version
is recorded in logs and run manifests.

Deriving __version__ from importlib.metadata is the usual fix and does not work
in this environment: the shared conda env carries a stale majec-0.1.0.dist-info,
so the metadata reports a version belonging to neither the source tree nor any
current release. Comparing the declarations to each other does not depend on
install state at all.
"""

import re
import tomllib
from pathlib import Path

import pytest

import majec

ROOT = Path(__file__).parent.parent


def test_version_matches_pyproject():
    with open(ROOT / "pyproject.toml", "rb") as fh:
        declared = tomllib.load(fh)["project"]["version"]
    assert majec.__version__ == declared, (
        f"majec.__version__ is {majec.__version__} but pyproject.toml declares "
        f"{declared} -- bump both or neither"
    )


def test_majec_core_declares_one_version():
    """maturin takes the version from rust/majec-core/pyproject.toml, cargo from
    Cargo.toml; a bump must change both."""
    core = ROOT / "rust" / "majec-core"
    with open(core / "pyproject.toml", "rb") as fh:
        py = tomllib.load(fh)["project"]["version"]
    with open(core / "Cargo.toml", "rb") as fh:
        cargo = tomllib.load(fh)["package"]["version"]
    assert py == cargo, f"majec-core pyproject.toml says {py}, Cargo.toml {cargo}"


def test_version_matches_conda_recipe():
    recipe = ROOT / "conda-recipe" / "meta.yaml"
    if not recipe.exists():
        pytest.skip("conda recipe not in this checkout")
    # The recipe fetches the sdist for whatever version it names, so a stale
    # value here builds a package from the wrong release rather than failing.
    match = re.search(r'{%\s*set\s+version\s*=\s*"([^"]+)"\s*%}', recipe.read_text())
    assert match, 'no `{% set version = "..." %}` line in conda-recipe/meta.yaml'
    assert match.group(1) == majec.__version__, (
        f"conda recipe builds {match.group(1)} but the package is "
        f"{majec.__version__}"
    )


def test_majec_core_version_matches_its_conda_recipe():
    recipe = ROOT / "conda-recipe" / "majec-core" / "meta.yaml"
    if not recipe.exists():
        pytest.skip("majec-core conda recipe not in this checkout")
    with open(ROOT / "rust" / "majec-core" / "pyproject.toml", "rb") as fh:
        core = tomllib.load(fh)["project"]["version"]
    match = re.search(r'{%\s*set\s+version\s*=\s*"([^"]+)"\s*%}', recipe.read_text())
    assert match, f'no `{{% set version = "..." %}}` line in {recipe}'
    assert match.group(1) == core, f"recipe builds {match.group(1)}, crate is {core}"
