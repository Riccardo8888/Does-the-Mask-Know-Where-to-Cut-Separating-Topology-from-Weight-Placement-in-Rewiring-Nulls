"""How the reported quantities depend on the sampling budget, from scores already stored.

Every pruning results row stores its null scores (n) and matched scores (K), and every variance
split stores its per-support means and SDs (T supports). This script draws random subsets of
those scores without replacement and recomputes, for each smaller budget:

- the wiring term, the placement term and the exact placement test (smaller K, full n);
- the reported statistic and the wiring term with its full standard error (smaller n, full K);
- the bound on z_star and the placement share of the null variance (fewer supports T).

It compares each with the value at the full budget, and the spread of the wiring term with the
matched-draw standard error of Corollary 1 (with the finite-population factor for subsets drawn
from a fixed set of K scores). No structure is trained or scored.

Usage
-----
    python scripts/budget_robustness.py                    # writes results/budget_robustness.json
    python scripts/budget_robustness.py --subsamples 2000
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

from nullsplit.variance import chi_square_quantile  # noqa: E402

ALPHA = 0.05
LENET_FILES = ["pruning_case_a.json", "pruning_case_a_seed1.json", "pruning_case_a_seed2.json"]
#: CIFAR-10 cell files and the architecture that names their groups.
CIFAR_FILES = (("pruning_cifar_*.json", "ResNet-20"), ("pruning_vgg16_*.json", "VGG-16"))
#: Groups whose subsets are drawn after every other study (see ``main``).
LATE_GROUP_PREFIX = "VGG-16"


def _oriented(c: dict):
    sign = 1.0 if c.get("higher_is_better", True) else -1.0
    return (sign * float(c["real_score"]),
            sign * np.asarray(c["null_scores"], dtype=float),
            sign * np.asarray(c["matched_scores"], dtype=float))


def _subsets(rng, size: int, take: int, b: int) -> np.ndarray:
    """``b`` subsets of ``take`` indices from ``range(size)``, without replacement."""
    return np.argsort(rng.random((b, size)), axis=1)[:, :take]


def _quantities(real: float, N: np.ndarray, M: np.ndarray) -> dict:
    """Vectorized over rows: N is (b, n) null scores, M is (b, K) matched scores."""
    n, k = N.shape[1], M.shape[1]
    mu = N.mean(1)
    sigma = N.std(1)
    mm = M.mean(1)
    z_wiring = (mm - mu) / sigma
    z_naive = (real - mu) / sigma
    delta = (real - mm) / sigma
    pooled = (M.sum(1) + real) / (k + 1)
    count = (np.abs(M - pooled[:, None]) >= np.abs(real - pooled)[:, None]).sum(1)
    p_placement = (count + 1) / (k + 1)
    centered = N - mu[:, None]
    m2 = (centered ** 2).mean(1)
    kappa = (centered ** 4).mean(1) / m2 ** 2
    gamma = (centered ** 3).mean(1) / m2 ** 1.5
    se_k = M.var(1, ddof=1) / (sigma ** 2 * k)
    null_side = np.maximum((1.0 + z_wiring * gamma + z_wiring ** 2 * (kappa - 1.0) / 4.0) / n, 0.0)
    return {"z_naive": z_naive, "z_wiring": z_wiring, "delta_omega": delta,
            "p_placement": p_placement, "se_full": np.sqrt(se_k + null_side)}


def _rows():
    """(group, label, row) for every pruning row that stores raw scores."""
    out = []
    for name in LENET_FILES:
        rep = json.loads((REPO / "results" / name).read_text(encoding="utf-8"))
        seed = rep.get("config", {}).get("seed", 0)
        for c in rep["cells"]:
            if "null_scores" not in c:
                continue
            m, s = c["method"], c["sparsity"]
            if m == "imp" and s >= 0.95:
                g = "LeNet IMP 95-99%"
            elif m == "imp":
                g = "LeNet IMP 90%"
            elif m == "random":
                g = "LeNet random (control)"
            else:
                g = "LeNet initialization-time methods"
            out.append((g, f"lenet s{seed} {m}@{s:.2f} {c['family']} {c['score']}", c))
    for pattern, model in CIFAR_FILES:
        for path in sorted((REPO / "results").glob(pattern)):
            rep = json.loads(path.read_text(encoding="utf-8"))
            mode = rep.get("config", {}).get("rewind_mode", "")
            steps = rep.get("config", {}).get("rewind_steps", 0)
            rewind = "lr" if mode == "lr" else str(steps)
            for c in rep["cells"]:
                if "null_scores" not in c:
                    continue
                g = {"lr": f"{model} learning-rate rewinding", "0": f"{model} rewind 0"}.get(
                    rewind, f"{model} rewind 1000")
                out.append((g, f"{path.stem} {c['score']}", c))
    return out


def budget_study(rows, b: int, rng) -> dict:
    report = {}
    for group in sorted({g for g, _, _ in rows}):
        members = [(lab, c) for g, lab, c in rows if g == group]
        k_full = len(members[0][1]["matched_scores"])
        n_full = len(members[0][1]["null_scores"])
        ks = [k for k in (10, 20, 30, 40) if k < k_full]
        ns = [n for n in (10, 20, 25, 30, 50) if n < n_full]
        g = {"rows": len(members), "K_full": k_full, "n_full": n_full, "by_K": {}, "by_n": {}}
        full = []
        for lab, c in members:
            real, nulls, matched = _oriented(c)
            q = _quantities(real, nulls[None, :], matched[None, :])
            full.append({k: float(v[0]) for k, v in q.items()})
            # the recomputation must reproduce the stored row exactly
            assert math.isclose(full[-1]["z_wiring"], c["z_wiring"], rel_tol=1e-9, abs_tol=1e-12), lab
            assert math.isclose(full[-1]["p_placement"], c["p_placement"], rel_tol=1e-12), lab
        g["significant_at_full"] = int(sum(f["p_placement"] < ALPHA for f in full))
        for k in ks:
            agree, keep_sig, ratio, sign_dw = [], [], [], []
            for (lab, c), f in zip(members, full):
                real, nulls, matched = _oriented(c)
                idx = _subsets(rng, k_full, k, b)
                q = _quantities(real, np.broadcast_to(nulls, (b, nulls.size)), matched[idx])
                dec = q["p_placement"] < ALPHA
                agree.append(float(np.mean(dec == (f["p_placement"] < ALPHA))))
                if f["p_placement"] < ALPHA:
                    keep_sig.append(float(np.mean(dec)))
                sigma = nulls.std()
                fpc = math.sqrt((k_full - k) / (k_full - 1))
                predicted = matched.std(ddof=1) / (sigma * math.sqrt(k)) * fpc
                if predicted > 0:
                    ratio.append(float(q["z_wiring"].std() / predicted))
                sign_dw.append(float(np.mean(np.sign(q["delta_omega"]) == np.sign(f["delta_omega"]))))
            g["by_K"][k] = {
                "decision_agreement_mean": float(np.mean(agree)),
                "decision_agreement_min": float(np.min(agree)),
                "significant_rows_kept_mean": float(np.mean(keep_sig)) if keep_sig else None,
                "significant_rows_kept_min": float(np.min(keep_sig)) if keep_sig else None,
                "z_wiring_sd_over_corollary1_median": float(np.median(ratio)) if ratio else None,
                "delta_omega_sign_kept_mean": float(np.mean(sign_dw)),
            }
        for n in ns:
            dz_w, dz_n, within2 = [], [], []
            for (lab, c), f in zip(members, full):
                real, nulls, matched = _oriented(c)
                idx = _subsets(rng, n_full, n, b)
                q = _quantities(real, nulls[idx], np.broadcast_to(matched, (b, matched.size)))
                dz_w.append(float(np.median(np.abs(q["z_wiring"] - f["z_wiring"]))))
                dz_n.append(float(np.median(np.abs(q["z_naive"] - f["z_naive"]))))
                within2.append(float(np.mean(np.abs(q["z_wiring"]) < 2 * q["se_full"])))
            g["by_n"][n] = {
                "median_abs_change_z_wiring": float(np.median(dz_w)),
                "median_abs_change_z_naive": float(np.median(dz_n)),
                "share_with_wiring_within_2se_mean": float(np.mean(within2)),
            }
        g["share_with_wiring_within_2se_full"] = float(
            np.mean([abs(f["z_wiring"]) < 2 * f["se_full"] for f in full]))
        report[group] = g
    return report


def _bounds(means: np.ndarray, sds: np.ndarray, k: int, z_wiring: float) -> dict:
    """Vectorized summarize_supports over rows of supports: the bound on z_star and the share."""
    t = means.shape[1]
    var_pl = (sds ** 2).mean(1)
    raw = means.var(1, ddof=1)
    var_rw = np.maximum(raw - var_pl / k, 0.0)
    upper = np.maximum(raw * (t - 1) / chi_square_quantile(0.05, t - 1) - var_pl / k, 0.0)
    total = np.sqrt(var_rw + var_pl)
    with np.errstate(divide="ignore", invalid="ignore"):
        bound = np.where(upper > 0, z_wiring * total / np.sqrt(upper), np.nan)
        share_lower = var_pl / (var_pl + upper)
    return {"bound": bound, "share_lower": share_lower}


def support_study(b: int, rng) -> dict:
    entries = []
    rep = json.loads((REPO / "results" / "pruning_case_a.json").read_text(encoding="utf-8"))
    for v in rep.get("variance", []):
        if v.get("z_wiring") is None:
            continue
        entries.append((f"lenet {v['method']}@{v['sparsity']:.2f} {v['family']} {v['score']}",
                        v, int(v["n_draws"])))
    con = json.loads((REPO / "results" / "connectome_variance.json").read_text(encoding="utf-8"))
    kc = int(con["provenance"]["args"]["variance_draws"])
    for gr in con.get("graphs", []):
        entries.append((f"connectome {gr['graph'][:6]} {gr['family']}", gr, kc))
    out = {}
    for lab, v, k in entries:
        means = np.asarray(v["topology_means"], dtype=float)
        sds = np.asarray(v["topology_sds"], dtype=float)
        t_full = means.size
        full = _bounds(means[None, :], sds[None, :], k, v["z_wiring"])
        row = {"T_full": t_full, "bound_full": float(full["bound"][0]),
               "share_lower_full": float(full["share_lower"][0]), "by_T": {}}
        for t in (10, 15, 20, 25, 30):
            if t >= t_full:
                continue
            idx = _subsets(rng, t_full, t, b)
            q = _bounds(means[idx], sds[idx], k, v["z_wiring"])
            bd = q["bound"][np.isfinite(q["bound"])]
            row["by_T"][t] = {
                "bound_median": float(np.median(bd)) if bd.size else None,
                "bound_p05": float(np.percentile(bd, 5)) if bd.size else None,
                "bound_p95": float(np.percentile(bd, 95)) if bd.size else None,
                "finite_share": float(bd.size / b),
                "same_sign_share": float(np.mean(np.sign(bd) == np.sign(full["bound"][0]))) if bd.size else None,
                "beyond_wiring_share": float(np.mean(np.abs(bd) >= abs(v["z_wiring"]))) if bd.size else None,
                "share_lower_median": float(np.median(q["share_lower"])),
            }
        out[lab] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subsamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "results" / "budget_robustness.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    rows = _rows()
    # All studies share one generator. The VGG-16 groups draw their subsets last, so the subsets
    # of every other group and support do not depend on whether the VGG-16 files are present.
    late = [r for r in rows if r[0].startswith(LATE_GROUP_PREFIX)]
    budget = budget_study([r for r in rows if not r[0].startswith(LATE_GROUP_PREFIX)],
                          args.subsamples, rng)
    supports = support_study(args.subsamples, rng)
    budget.update(budget_study(late, args.subsamples, rng))

    for group, g in budget.items():
        print(f"\n{group}: {g['rows']} rows, full K={g['K_full']} n={g['n_full']}, "
              f"{g['significant_at_full']} significant at full budget, "
              f"wiring within 2 SE of zero in {g['share_with_wiring_within_2se_full']:.0%}")
        for k, r in g["by_K"].items():
            kept = r["significant_rows_kept_mean"]
            print(f"  K={k:3d}: decision agreement {r['decision_agreement_mean']:.3f} "
                  f"(worst row {r['decision_agreement_min']:.2f}); significant rows stay significant "
                  f"{'n/a' if kept is None else f'{kept:.3f}'}; "
                  f"z_wiring spread / Corollary 1 = {r['z_wiring_sd_over_corollary1_median']:.2f}; "
                  f"delta_omega sign kept {r['delta_omega_sign_kept_mean']:.3f}")
        for n, r in g["by_n"].items():
            print(f"  n={n:3d}: median |change| z_wiring {r['median_abs_change_z_wiring']:.3f}, "
                  f"z_naive {r['median_abs_change_z_naive']:.3f}; wiring within 2 SE of zero "
                  f"{r['share_with_wiring_within_2se_mean']:.0%}")
    print("\nvariance split, fewer supports:")
    for lab, r in supports.items():
        parts = [f"{lab:44s} T={r['T_full']} bound {r['bound_full']:+7.2f}"]
        for t, q in r["by_T"].items():
            med = q["bound_median"]
            parts.append(f"T={t}: {'n/a' if med is None else f'{med:+.2f}'} "
                         f"[{q['bound_p05'] if q['bound_p05'] is None else round(q['bound_p05'], 2)}]")
        print("  " + "  ".join(parts))

    out = {"subsamples": args.subsamples, "seed": args.seed, "alpha": ALPHA,
           "budget": {g: {**v, "by_K": {str(k): x for k, x in v["by_K"].items()},
                          "by_n": {str(n): x for n, x in v["by_n"].items()}}
                      for g, v in budget.items()},
           "supports": {lab: {**v, "by_T": {str(t): x for t, x in v["by_T"].items()}}
                        for lab, v in supports.items()}}
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
