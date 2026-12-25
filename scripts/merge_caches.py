"""Merge per-cell score caches into the main one.

On a multi-GPU node every cell runs in its own process with its own cache file
(``--cache results/pruning_scores_<tag>.jsonl``), because concurrent appends to one file are not
safe. The cache is content-addressed, each record carrying its config fingerprint, execution tag
and structure key, so merging is a matter of appending every record the main file does not
already hold. Records are never rewritten. A duplicate is skipped. A conflict (same identity,
different score) is reported and skipped, because two runs of a deterministic function should
agree and a disagreement needs to be investigated; the exit status is then 1.

Usage
-----
    python scripts/merge_caches.py results/pruning_scores_*.jsonl          # into the default cache
    python scripts/merge_caches.py --into results/pruning_scores.jsonl a.jsonl b.jsonl
    python scripts/merge_caches.py --check a.jsonl                          # report only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT = REPO / "results" / "pruning_scores.jsonl"
METRICS = ("accuracy", "loss")


def identity(rec: dict) -> tuple:
    return rec.get("fingerprint"), rec.get("tag"), rec.get("key")


def load(path: Path) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                out[identity(rec)] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="per-cell cache files to merge in")
    ap.add_argument("--into", default=str(DEFAULT), help="the cache to append to")
    ap.add_argument("--check", action="store_true", help="report what would be appended, write nothing")
    args = ap.parse_args()

    into = Path(args.into)
    have = load(into)
    added = conflicts = 0
    new_lines: list[str] = []
    for src in args.sources:
        path = Path(src)
        if path.resolve() == into.resolve():
            continue
        n_new = n_dup = n_bad = 0
        for ident, rec in load(path).items():
            if ident in have:
                old = have[ident]
                if all(abs(float(old[m]) - float(rec[m])) < 1e-12 for m in METRICS if m in old and m in rec):
                    n_dup += 1
                else:
                    n_bad += 1
                    print(f"  CONFLICT {path.name}: {ident[2][:16]}... "
                          f"{[old.get(m) for m in METRICS]} vs {[rec.get(m) for m in METRICS]}")
                continue
            have[ident] = rec
            new_lines.append(json.dumps(rec))
            n_new += 1
        added += n_new
        conflicts += n_bad
        print(f"{path.name}: {n_new} new, {n_dup} already present, {n_bad} conflicts")

    if args.check:
        print(f"{added} record(s) would be appended to {into.name}")
        return 1 if conflicts else 0
    if new_lines:
        into.parent.mkdir(parents=True, exist_ok=True)
        with into.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(new_lines) + "\n")
    print(f"appended {added} record(s) to {into.name}; it now holds {len(have)}")
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
