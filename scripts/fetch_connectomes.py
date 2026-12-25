"""Put the connectomes of case study B in place from the braingraph.org release.

The graphs are derived from WU-Minn Human Connectome Project (HCP) data, which may be passed on
only under the HCP Open Access Data Use Terms. ``data/connectomes/SHA256SUMS`` lists each graph
with its SHA-256 hash. Download the release from
https://braingraph.org/cms/download-pit-group-connectomes/, accepting the HCP terms there: under
"HCP connectomes", the 10x repeated and averaged set of 1064 brains (18 MB), which arrives as
``repeated_10_scale_33.7z``. Then run

    python scripts/fetch_connectomes.py path/to/repeated_10_scale_33.7z

The script copies the 100 graphs of the cohort into ``data/connectomes/scale83_cohort100/`` and
the five of the main analysis into ``data/connectomes/scale83/``, and checks every file against
its hash. Reading the .7z needs py7zr (``pip install py7zr``). A folder that holds the extracted
release works without it.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "connectomes"
MANIFEST = DATA / "SHA256SUMS"


def read_manifest(path: Path = MANIFEST) -> list[tuple[str, str]]:
    """(SHA-256, path relative to data/connectomes) for every graph."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            digest, rel = line.split(maxsplit=1)
            out.append((digest, rel))
    return out


def canonical(raw: bytes) -> bytes:
    """The bytes the hashes refer to, with the release's LF line endings."""
    return raw.replace(b"\r\n", b"\n")


def _from_7z(archive: Path, names: set[str], tmp: Path) -> dict[str, Path]:
    try:
        import py7zr
    except ImportError:
        raise SystemExit("reading a .7z needs py7zr (pip install py7zr); alternatively, extract "
                         "the release with any 7-Zip tool and pass the folder")
    with py7zr.SevenZipFile(archive) as z:
        entries = {Path(n).name: n for n in z.getnames() if Path(n).name in names}
        if entries:
            z.extract(path=tmp, targets=sorted(entries.values()))
    return {name: tmp / rel for name, rel in entries.items()}


def _from_dir(folder: Path, names: set[str]) -> dict[str, Path]:
    return {p.name: p for p in folder.rglob("*.graphml") if p.name in names}


def fetch(source: Path, dest: Path = DATA, manifest: Path = MANIFEST) -> int:
    """Copy every listed graph from source to dest and check its hash.

    Returns the number of graphs that are missing from the source or fail their hash.
    """
    source = Path(source)
    if not source.exists():
        raise SystemExit(f"{source} does not exist")
    entries = read_manifest(manifest)
    names = {Path(rel).name for _, rel in entries}
    problems = 0
    with tempfile.TemporaryDirectory() as tmp:
        found = _from_dir(source, names) if source.is_dir() else _from_7z(source, names, Path(tmp))
        for digest, rel in entries:
            name = Path(rel).name
            if name not in found:
                print(f"missing from {source.name}: {name}")
                problems += 1
                continue
            data = canonical(found[name].read_bytes())
            if hashlib.sha256(data).hexdigest() != digest:
                print(f"hash mismatch: {name}")
                problems += 1
                continue
            target = Path(dest) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f"{len(entries) - problems} of {len(entries)} graphs in place under {dest}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="repeated_10_scale_33.7z, or a folder with the extracted release")
    ap.add_argument("--dest", default=str(DATA), help="default: data/connectomes")
    args = ap.parse_args()
    return 1 if fetch(Path(args.source), Path(args.dest)) else 0


if __name__ == "__main__":
    sys.exit(main())
