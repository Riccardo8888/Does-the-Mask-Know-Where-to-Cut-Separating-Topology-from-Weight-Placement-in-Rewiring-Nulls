"""How much of a pruned network's advantage survives when only the signs of its weights are kept.

For every IMP row that ran the sign--magnitude split, the results file stores the score of the
real structure, the mean over matched draws (weights permuted within each layer) and the mean
over sign-rule draws (weights permuted within each layer and sign class, so every position keeps
its sign while the magnitudes are re-dealt). The share of the advantage that the signs retain is

    (sign-rule mean - matched mean) / (real score - matched mean),

1 when the signs carry the whole placement effect and 0 when they carry none. Accuracy rows
only, reported in percentage points as well. No structure is trained or scored.

Usage
-----
    python scripts/sign_retention.py          # prints the table, writes results/sign_retention.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

LENET_FILES = ["pruning_case_a.json", "pruning_case_a_seed1.json", "pruning_case_a_seed2.json"]
#: CIFAR-10 cell files: ResNet-20, then VGG-16.
CIFAR_GLOBS = ("pruning_cifar_*.json", "pruning_vgg16_*.json")


def _setting(path: Path, rep: dict) -> str:
    if path.name.startswith("pruning_case_a"):
        return "LeNet-300-100, rewind to initialization"
    model = "VGG-16" if path.name.startswith("pruning_vgg16_") else "ResNet-20"
    cfg = rep.get("config", {})
    if cfg.get("rewind_mode") == "lr":
        return f"{model}, learning-rate rewinding"
    return f"{model}, rewind to iteration {cfg.get('rewind_steps', 0)}"


def main() -> int:
    paths = [REPO / "results" / f for f in LENET_FILES]
    for pattern in CIFAR_GLOBS:
        paths += sorted((REPO / "results").glob(pattern))
    rows = []
    for path in paths:
        rep = json.loads(path.read_text(encoding="utf-8"))
        seed = rep.get("config", {}).get("seed", rep.get("provenance", {}).get("args", {}).get("seed", 0))
        for c in rep["cells"]:
            if (c["method"] != "imp" or c.get("score") != "accuracy" or c.get("family") != "exact"
                    or c.get("sign_rule_mean") is None):
                continue
            real, matched, sign = c["real_score"], c["matched_mean"], c["sign_rule_mean"]
            gap = real - matched
            rows.append({
                "setting": _setting(path, rep), "sparsity": c["sparsity"], "seed": seed,
                "real": real, "sign_rule_mean": sign, "matched_mean": matched,
                "null_mean": c["null_mean"],
                "gap_points": 100 * gap, "retained_by_signs": (sign - matched) / gap if gap else None,
                "p_placement": c["p_placement"], "p_magnitude": c.get("p_magnitude"),
            })
    print(f"{'setting':42s} {'spars':>5s} {'seed':>4s} {'real':>6s} {'signs':>6s} "
          f"{'perm':>6s} {'null':>6s} {'gap pts':>7s} {'kept':>6s}")
    for r in sorted(rows, key=lambda r: (r["setting"], r["sparsity"], r["seed"])):
        kept = r["retained_by_signs"]
        print(f"{r['setting']:42s} {r['sparsity']:5.2f} {r['seed']:4d} {r['real']:6.3f} "
              f"{r['sign_rule_mean']:6.3f} {r['matched_mean']:6.3f} {r['null_mean']:6.3f} "
              f"{r['gap_points']:7.2f} {'n/a' if kept is None else f'{kept:6.0%}'}")
    summary = {}
    for setting in sorted({r["setting"] for r in rows}):
        for sp in sorted({r["sparsity"] for r in rows if r["setting"] == setting}):
            sel = [r for r in rows if r["setting"] == setting and r["sparsity"] == sp
                   and r["retained_by_signs"] is not None]
            if sel:
                kept = np.array([r["retained_by_signs"] for r in sel])
                summary[f"{setting}, {sp:.2f}"] = {
                    "rows": len(sel), "retained_min": float(kept.min()),
                    "retained_max": float(kept.max()),
                    "gap_points_min": float(min(r["gap_points"] for r in sel)),
                    "gap_points_max": float(max(r["gap_points"] for r in sel)),
                }
    print()
    for k, v in summary.items():
        print(f"{k:50s} n={v['rows']}  signs keep {v['retained_min']:.0%} to {v['retained_max']:.0%} "
              f"of a {v['gap_points_min']:.2f} to {v['gap_points_max']:.2f} point gap")
    out = REPO / "results" / "sign_retention.json"
    out.write_text(json.dumps({"rows": rows, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
