"""The fetch step for the connectome data: every listed graph is found, checked and copied."""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from fetch_connectomes import fetch, read_manifest  # noqa: E402

COHORT = REPO / "data" / "connectomes" / "scale83_cohort100"
HAVE_DATA = any(COHORT.glob("*.graphml"))


def test_manifest_lists_the_five_and_the_cohort():
    entries = read_manifest()
    five = {rel.split("/")[1] for _, rel in entries if rel.startswith("scale83/")}
    cohort = {rel.split("/")[1] for _, rel in entries if rel.startswith("scale83_cohort100/")}
    assert len(five) == 5 and len(cohort) == 100
    assert five <= cohort
    assert len(entries) == 105


@pytest.mark.skipif(not HAVE_DATA, reason="connectome data not fetched")
def test_fetch_from_a_folder(tmp_path):
    assert fetch(COHORT, dest=tmp_path) == 0
    assert len(list((tmp_path / "scale83_cohort100").glob("*.graphml"))) == 100
    assert len(list((tmp_path / "scale83").glob("*.graphml"))) == 5


@pytest.mark.skipif(not HAVE_DATA, reason="connectome data not fetched")
def test_fetch_refuses_a_changed_graph(tmp_path):
    src = tmp_path / "release"
    src.mkdir()
    for p in COHORT.glob("*.graphml"):
        (src / p.name).write_bytes(p.read_bytes())
    changed = sorted(src.glob("*.graphml"))[0]
    changed.write_bytes(changed.read_bytes().replace(b"number_of_fibers", b"number_of_fibres", 1))
    assert fetch(src, dest=tmp_path / "out") > 0
