"""Recompute the conservative bound fields of the stored variance splits from their per-support
statistics, without scoring anything.

The upper confidence limit on ``sigma_rewiring`` is the exact chi-square limit computed by
``nullsplit.variance.summarize_supports``. Every results file stores the per-support means and
SDs the split was computed from, so the fields derived from that limit can be rewritten in
place: ``sigma_rewiring_upper``, ``inflation_lower``, ``z_star_conservative`` per entry, and for
the connectome file the per-family means and SD of those. Apart from a ``variance_bound`` note in
the connectome file's provenance, nothing else in the files changes, and
``scripts/verify_results.py`` re-derives every one of these fields afterwards.

Usage
-----
    python scripts/recompute_variance_bounds.py            # rewrite both files, print old -> new
    python scripts/recompute_variance_bounds.py --check    # print only
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nullsplit.variance import summarize_supports  # noqa: E402

FILES = {
    "pruning": REPO / "results" / "pruning_case_a.json",
    "connectome": REPO / "results" / "connectome_variance.json",
}


def _finite(x: float) -> float | None:
    return float(x) if x is not None and math.isfinite(x) else None


def _rewrite_entry(v: dict, n_draws: int, label: str) -> list[str]:
    s = summarize_supports(v["topology_means"], v["topology_sds"], n_draws=n_draws,
                           family_name=v.get("family", ""))
    lines = []
    new = {
        "sigma_rewiring_upper": s.sigma_rewiring_upper,
        "inflation_lower": _finite(s.inflation_lower),
    }
    if v.get("z_wiring") is not None:
        new["z_star_conservative"] = _finite(s.corrected_z_conservative(v["z_wiring"]))
    for key, val in new.items():
        old = v.get(key)
        if old is None and val is None:
            continue
        if old is None or val is None or not math.isclose(old, val, rel_tol=1e-9, abs_tol=1e-12):
            o = "None" if old is None else f"{old:.4g}"
            n = "None" if val is None else f"{val:.4g}"
            lines.append(f"  {label:44s} {key:22s} {o:>10s} -> {n}")
        v[key] = val
    return lines


def _indent(path: Path) -> int | None:
    second = path.read_text(encoding="utf-8").splitlines()[1] if path.exists() else ""
    n = len(second) - len(second.lstrip(" "))
    return n or None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print the changes, write nothing")
    args = ap.parse_args()

    changed: list[str] = []

    pruning = FILES["pruning"]
    rep = json.loads(pruning.read_text(encoding="utf-8"))
    for v in rep.get("variance", []):
        label = f"{v['method']}@{v['sparsity']:.2f} {v['family']} {v['score']}"
        changed += _rewrite_entry(v, v["n_draws"], label)
    if not args.check:
        pruning.write_text(json.dumps(rep, indent=_indent(pruning)) + "\n", encoding="utf-8")

    conn = FILES["connectome"]
    rep = json.loads(conn.read_text(encoding="utf-8"))
    k = rep["provenance"]["args"]["variance_draws"]
    for g in rep.get("graphs", []):
        changed += _rewrite_entry(g, k, f"{g['graph'][:14]} {g['family']}")
    for fam in ("degree_preserving", "annealed"):
        rows = [g for g in rep["graphs"] if g["family"] == fam]
        if not rows or fam not in rep:
            continue
        cons = np.array([g["z_star_conservative"] for g in rows if g["z_star_conservative"] is not None])
        infl = np.array([g["inflation_lower"] for g in rows if g["inflation_lower"] is not None])
        agg = rep[fam]
        for key, val in (
            ("mean_z_star_conservative", float(cons.mean()) if cons.size else None),
            ("sd_z_star_conservative", float(cons.std(ddof=1)) if cons.size > 1 else None),
            ("mean_inflation_lower", float(infl.mean()) if infl.size else None),
        ):
            old = agg.get(key)
            if old is None or val is None or not math.isclose(old, val, rel_tol=1e-9, abs_tol=1e-12):
                o = "None" if old is None else f"{old:.4g}"
                n = "None" if val is None else f"{val:.4g}"
                changed.append(f"  {fam:44s} {key:22s} {o:>10s} -> {n}")
            agg[key] = val
    rep.setdefault("provenance", {})["variance_bound"] = (
        "exact chi-square upper limit; derived fields recomputed 2026-09-20 from the stored "
        "per-support statistics by scripts/recompute_variance_bounds.py"
    )
    if not args.check:
        conn.write_text(json.dumps(rep, indent=_indent(conn)) + "\n", encoding="utf-8")

    print("\n".join(changed) if changed else "nothing changed")
    print(f"{len(changed)} field(s) {'would change' if args.check else 'rewritten'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
