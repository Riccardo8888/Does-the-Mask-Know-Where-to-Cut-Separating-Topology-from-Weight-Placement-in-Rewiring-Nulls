"""Re-derive every stored decomposition from the raw scores stored alongside it.

Every ``z_naive``, ``z_wiring``, ``delta_omega``, ``z_mc_se`` and ``null_sd`` in a case study A
results file is recomputed from that row's own ``null_scores`` and ``matched_scores`` and must
agree with the stored value to a tolerance of 1e-9. Each row must also store as many scores as it
claims, satisfy ``z_wiring + delta_omega = z_naive`` and, where the sign split was run,
``delta_magnitude + delta_sign = delta_omega``. Stored variance splits (the ``variance`` entries
of a pruning file and the ``graphs`` entries of the connectome file) are re-derived from their
per-support means and SDs.

These are consistency checks between each reported number and the raw data stored with it; they
do not assess whether the decomposition is meaningful. The exit status is 1 if any check fails.

Usage
-----
    python scripts/verify_results.py results/pruning_case_a.json
    python scripts/verify_results.py results/*.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nullsplit.variance import summarize_supports  # noqa: E402

TOL = dict(rtol=1e-9, atol=1e-9)


def check_variance_entry(v: dict, n_draws: int | None = None) -> list[str]:
    """Re-derive a stored variance split from its per-support means and SDs.

    Every derived field, the three sigmas, the upper limit, the inflation factor, the
    conservative z_star and the floor flag, must agree with ``summarize_supports`` on the stored
    ``topology_means`` and ``topology_sds``. This also covers files whose derived fields were
    rewritten from these arrays by ``scripts/recompute_variance_bounds.py``.
    """
    if "topology_means" not in v or "topology_sds" not in v:
        return ["no per-support statistics stored, so the split cannot be re-derived"]
    k = v.get("n_draws", n_draws)
    if k is None:
        return ["n_draws is neither stored in the entry nor supplied"]
    s = summarize_supports(v["topology_means"], v["topology_sds"], n_draws=k)
    expected = {
        "sigma_total": s.sigma_total,
        "sigma_rewiring": s.sigma_rewiring,
        "sigma_placement": s.sigma_placement,
        "sigma_rewiring_upper": s.sigma_rewiring_upper,
        "placement_share_of_variance": s.placement_share,
    }
    if v.get("inflation_lower") is not None:
        expected["inflation_lower"] = s.inflation_lower
    if v.get("z_star_conservative") is not None and v.get("z_wiring") is not None:
        expected["z_star_conservative"] = s.corrected_z_conservative(v["z_wiring"])
    out = []
    for name, got in expected.items():
        if name not in v:
            continue
        if not np.isclose(got, v[name], **TOL):
            out.append(f"{name}: stored {v[name]!r}, recomputed {got!r}")
    if "hit_floor" in v and bool(v["hit_floor"]) != s.placement_variance_underestimated:
        out.append(f"hit_floor: stored {v['hit_floor']!r}, recomputed "
                   f"{s.placement_variance_underestimated!r}")
    if len(v["topology_means"]) != v.get("n_topologies", len(v["topology_means"])):
        out.append(f"entry claims T={v['n_topologies']} but stores {len(v['topology_means'])}")
    return out


def check_cell(c: dict) -> list[str]:
    """Return a list of human-readable failures for one row, empty if it is sound."""
    # A row without higher_is_better is an accuracy row, which is higher-is-better, so that is
    # the default.
    sign = 1.0 if c.get("higher_is_better", True) else -1.0
    nulls = sign * np.asarray(c["null_scores"], dtype=float)
    matched = sign * np.asarray(c["matched_scores"], dtype=float)
    real = sign * c["real_score"]

    if nulls.size < 2 or matched.size < 1:
        return [f"only {nulls.size} nulls and {matched.size} matched draws stored"]

    mu, sigma = nulls.mean(), nulls.std()
    if sigma <= 0:
        return ["stored null scores have zero spread, so no z is defined"]

    expected = {
        "z_naive": (real - mu) / sigma,
        "z_wiring": (matched.mean() - mu) / sigma,
        "delta_omega": (real - matched.mean()) / sigma,
        "null_sd": sigma,
    }
    if matched.size > 1:
        expected["z_mc_se"] = matched.std(ddof=1) / sigma / np.sqrt(matched.size)

    out = []
    for name, got in expected.items():
        if not np.isclose(got, c[name], **TOL):
            out.append(f"{name}: stored {c[name]!r}, recomputed {got!r}")

    # The identity closes by construction, so a failure here means the file was assembled from
    # inconsistent pieces rather than that the mathematics is wrong.
    if not np.isclose(c["z_wiring"] + c["delta_omega"], c["z_naive"], **TOL):
        out.append("z_wiring + delta_omega != z_naive")

    if nulls.size != c["n_nulls"] or matched.size != c["n_draws"]:
        out.append(
            f"row claims n={c['n_nulls']} K={c['n_draws']} but stores "
            f"{nulls.size} and {matched.size}"
        )

    if "delta_magnitude" in c and not np.isclose(
        c["delta_magnitude"] + c["delta_sign"], c["delta_omega"], **TOL
    ):
        out.append("delta_magnitude + delta_sign != delta_omega")

    return out


def main(paths: list[str]) -> int:
    failures = 0
    for raw in paths:
        path = Path(raw)
        report = json.loads(path.read_text(encoding="utf-8"))
        cells = report.get("cells") or []
        variance = list(report.get("variance") or [])
        # The connectome file stores its per-graph splits under "graphs", with K in the args.
        graphs = report.get("graphs") or []
        k_graphs = report.get("provenance", {}).get("args", {}).get("variance_draws")
        if not cells and not variance and not graphs:
            print(f"{path.name}: no decomposition rows, skipped")
            continue

        bad = 0
        for c in cells:
            for problem in check_cell(c):
                bad += 1
                print(f"  {path.name} [{c['method']} @ {c['sparsity']:.2f} "
                      f"{c.get('score', 'accuracy')}/{c['family']}] {problem}")
        for v in variance:
            for problem in check_variance_entry(v):
                bad += 1
                print(f"  {path.name} [variance {v['method']} @ {v['sparsity']:.2f} "
                      f"{v.get('score', 'accuracy')}/{v['family']}] {problem}")
        for g in graphs:
            for problem in check_variance_entry(g, n_draws=k_graphs):
                bad += 1
                print(f"  {path.name} [graph {g.get('graph')} {g.get('family')}] {problem}")
        n_split = sum("delta_magnitude" in c for c in cells)
        parts = []
        if cells:
            parts.append(f"{len(cells)} rows" + (f", {n_split} with a sign split" if n_split else ""))
        if variance:
            parts.append(f"{len(variance)} variance splits")
        if graphs:
            parts.append(f"{len(graphs)} graph splits")
        print(f"{path.name}: {', '.join(parts)}, {'OK' if bad == 0 else f'{bad} PROBLEMS'}")
        failures += bad

    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1:]))
