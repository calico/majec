"""majec-core ships its license and the notices of the crates it bundles.

Apache-2.0 asks that redistributions carry a copy of the license, and the MIT
and Unicode-3.0 crates compiled into the wheels ask the same for their notices.
These checks keep the files and the manifests from drifting apart.
"""

import hashlib
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent
CORE = ROOT / "rust" / "majec-core"


def _toml(path):
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def test_core_license_file_is_the_repository_license():
    assert (CORE / "LICENSE").read_bytes() == (
        ROOT / "LICENSE"
    ).read_bytes(), "rust/majec-core/LICENSE must be a copy of the repository LICENSE"


def test_every_manifest_declares_the_same_license():
    majec = _toml(ROOT / "pyproject.toml")["project"]["license"]
    core_py = _toml(CORE / "pyproject.toml")["project"]["license"]
    core_cargo = _toml(CORE / "Cargo.toml")["package"]["license"]
    assert majec == core_py == core_cargo == "Apache-2.0"


def test_declared_license_files_exist():
    for name in _toml(CORE / "pyproject.toml")["project"]["license-files"]:
        assert (CORE / name).is_file(), name


def test_third_party_notices_match_cargo_lock():
    first = (CORE / "THIRD_PARTY_LICENSES.md").read_text().splitlines()[0]
    recorded = re.search(r"sha256 ([0-9a-f]{64})", first)
    assert recorded, "THIRD_PARTY_LICENSES.md lost its generator header"
    current = hashlib.sha256((CORE / "Cargo.lock").read_bytes()).hexdigest()
    assert recorded.group(1) == current, (
        "Cargo.lock changed since THIRD_PARTY_LICENSES.md was generated; rerun "
        "bash rust/majec-core/scripts/third_party_licenses.sh"
    )
