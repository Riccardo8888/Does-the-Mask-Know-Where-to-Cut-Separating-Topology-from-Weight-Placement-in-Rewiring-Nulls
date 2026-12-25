"""Draw the paper's figures from results/*.json. Nothing in them is typed by hand.

Usage
-----
    python scripts/make_figures.py                 # writes paper/figures/*.pdf and *.png
    python scripts/make_figures.py --out somewhere

Figures
-------
fig_corrections     For each measured cell, z_naive (the reported statistic), then z_wiring (numerator
                    corrected), then the bound on z_star, a lower bound on its magnitude
                    (numerator and denominator corrected). Case A cells, and the
                    case B cohort as medians and interquartile ranges per task and null family.
fig_grid            Case A. delta_omega for every (method, sparsity), the moderate
                    sparsities included, one panel per seed, marked where all four rows (both
                    families, both readouts) are significant.
fig_sign_split      IMP. delta_omega = delta_magnitude + delta_sign, per sparsity and seed, both
                    readouts. The magnitude part is hatched where it is itself significant.
fig_variance_share  Weight placement's share of the null ensemble's variance: every graph of the
                    case B cohort per task and null family, and every pruning cell it was
                    measured on.

The seed files are read if present and may be partial while a run is checkpointing; a missing
cell is drawn grey rather than invented. Every figure is also written as PNG for a quick look;
the paper includes the PDF.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"

METHODS = ["random", "magnitude", "snip", "grasp", "synflow", "imp"]
METHOD_LABEL = {"random": "random", "magnitude": "magnitude", "snip": "SNIP", "grasp": "GraSP",
                "synflow": "SynFlow", "imp": "IMP"}
SPARSITIES = [0.90, 0.95, 0.98, 0.99]
FAMILY = "exact"          # the variance split is measured on the exactly paired family
ALPHA = 0.05

# Okabe-Ito, colour-blind safe.
C_NAIVE, C_WIRING, C_STAR = "#999999", "#0072B2", "#D55E00"
C_MAG, C_SIGN = "#E69F00", "#009E73"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "figure.dpi": 150,
})


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------

def load_grid() -> dict:
    return json.loads((RESULTS / "pruning_case_a.json").read_text(encoding="utf-8"))


def load_seeds() -> dict[int, list[dict]]:
    seeds = {0: load_grid()["cells"]}
    for s in (1, 2):
        p = RESULTS / f"pruning_case_a_seed{s}.json"
        if p.exists():
            seeds[s] = json.loads(p.read_text(encoding="utf-8"))["cells"]
    return seeds


def pick(cells: list[dict], method: str, sparsity: float, family: str | None = None,
         score: str | None = None) -> list[dict]:
    return [c for c in cells
            if c["method"] == method and abs(c["sparsity"] - sparsity) < 1e-9
            and (family is None or c["family"] == family)
            and (score is None or c["score"] == score)
            and "p_placement" in c]


def all_rows_significant(cells: list[dict], method: str, sparsity: float) -> bool | None:
    rows = pick(cells, method, sparsity)
    if len(rows) < 4:
        return None
    return all(c["p_placement"] < ALPHA for c in rows)


def pct(sparsity: float) -> str:
    return f"{round(sparsity * 100):d}%"


# ---------------------------------------------------------------------------------------------
# fig_corrections
# ---------------------------------------------------------------------------------------------

#: The 100-graph cohort of case study B: tasks and null families as the figures label them.
COHORT_TASKS = [("narma", "NARMA-10"), ("mc", "memory capacity")]
COHORT_FAMILIES = [("annealed", "annealed"), ("degree_preserving", "degree-preserving")]
FAMILY_WORDS = {"annealed": "annealed", "degree_preserving": "degree-preserving"}
C_DEGREE, C_ANNEALED = "#56B4E9", C_WIRING


def load_cohort() -> dict[str, list[dict]]:
    """Per task, every graph row of results/connectome_variance_cohort100_<task>.json that exists."""
    out = {}
    for task, _ in COHORT_TASKS:
        p = RESULTS / f"connectome_variance_cohort100_{task}.json"
        if p.exists():
            out[task] = json.loads(p.read_text(encoding="utf-8"))["graphs"]
    return out


def _corrections_case_a(ax, cells: list[dict], variance: list[dict], var_cells: list) -> None:
    """Case A: each measured cell, both readouts side by side."""
    labels, x = [], 0
    minor_pos, minor_labels = [], []
    for method, sp in var_cells:
        for score, dx in (("accuracy", -0.18), ("loss", 0.18)):
            row = [c for c in cells if c["method"] == method and abs(c["sparsity"] - sp) < 1e-9
                   and c["family"] == FAMILY and c["score"] == score]
            vrow = [v for v in variance if v["method"] == method and abs(v["sparsity"] - sp) < 1e-9
                    and v["family"] == FAMILY and v["score"] == score]
            if not row or not vrow:
                continue
            zn, zw, zs = row[0]["z_naive"], vrow[0]["z_wiring"], vrow[0]["z_star_conservative"]
            xs = x + dx
            ax.plot([xs, xs], [zn, zw], color="#bbbbbb", lw=1, zorder=1)
            ax.plot([xs, xs], [zw, zs], color=C_STAR, lw=1, zorder=1, alpha=0.6)
            ax.scatter([xs], [zn], s=22, facecolor="white", edgecolor=C_NAIVE, zorder=3)
            ax.scatter([xs], [zw], s=22, color=C_WIRING, zorder=3)
            ax.scatter([xs], [zs], s=26, color=C_STAR, marker="^" if zs >= 0 else "v", zorder=3)
            minor_pos.append(xs)
            minor_labels.append("acc." if score == "accuracy" else "loss")
        labels.append(f"{METHOD_LABEL[method]} @ {pct(sp)}")
        x += 1
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(minor_pos, minor=True)
    ax.set_xticklabels(minor_labels, minor=True)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", which="minor", length=0, labelsize=6, labelcolor="#666666")
    ax.tick_params(axis="x", which="major", length=0, pad=11)
    ax.set_ylabel("z")
    ax.set_title("Case A, LeNet-300-100 on MNIST", loc="left")


def _cohort_stats(cohort: dict) -> list[dict]:
    """Per task and family: the three statistics per graph, the z* bound only where it is finite."""
    out = []
    for task, tlab in COHORT_TASKS:
        for fam, flab in COHORT_FAMILIES:
            rows = [g for g in cohort.get(task, []) if g["family"] == fam]
            if not rows:
                continue
            zs = [g["z_star_conservative"] for g in rows if g["z_star_conservative"] is not None]
            out.append({"task": task, "task_label": tlab, "family": fam, "family_label": flab,
                        "n": len(rows), "n_star": len(zs),
                        "naive": np.array([g["z_naive"] for g in rows]),
                        "wiring": np.array([g["z_wiring"] for g in rows]),
                        "star": np.array(zs)})
    return out


def fig_corrections(out: Path) -> None:
    grid = load_grid()
    cells, variance = grid["cells"], grid.get("variance", [])
    var_cells = sorted({(v["method"], v["sparsity"]) for v in variance},
                       key=lambda t: (METHODS.index(t[0]), t[1]))
    stats = _cohort_stats(load_cohort())
    if not var_cells or not stats:
        print("fig_corrections: no variance rows or no cohort files, skipped")
        return

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.45), gridspec_kw={"width_ratios": [4, 2.6]})
    _corrections_case_a(axes[0], cells, variance, var_cells)

    # right: case B, the median over the cohort's graphs with the interquartile range, for each
    # task and null family
    ax = axes[1]
    xpos, minor_pos, minor_labels, major = [], [], [], {}
    x, prev_task = 0.0, None
    for s in stats:
        if prev_task is not None and s["task"] != prev_task:
            x += 0.4
        prev_task = s["task"]
        xpos.append(x)
        minor_pos.append(x)
        minor_labels.append(s["family_label"].replace("degree-", "degree-\n"))  # two lines: room for both families
        major.setdefault(s["task_label"], []).append(x)
        x += 1.2
    dx = 0.27      # the reported statistic, the wiring term and the z* bound side by side
    for x, s in zip(xpos, stats):
        cols = [(x - dx, s["naive"]), (x, s["wiring"]), (x + dx, s["star"])]
        med = [float(np.median(v)) for _, v in cols]
        for (cx, v), c in zip(cols, (C_NAIVE, C_WIRING, C_STAR)):
            lo, hi = np.percentile(v, [25, 75])
            ax.plot([cx, cx], [lo, hi], color=c, lw=1.6, alpha=0.55, zorder=2, solid_capstyle="butt")
        ax.plot([x - dx, x], med[:2], color="#bbbbbb", lw=1, zorder=1)
        ax.plot([x, x + dx], med[1:], color=C_STAR, lw=1, zorder=1, alpha=0.6)
        ax.scatter([x - dx], [med[0]], s=22, facecolor="white", edgecolor=C_NAIVE, zorder=3)
        ax.scatter([x], [med[1]], s=22, color=C_WIRING, zorder=3)
        ax.scatter([x + dx], [med[2]], s=26, color=C_STAR, zorder=3, marker="^" if med[2] >= 0 else "v")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(minor_pos, minor=True)
    ax.set_xticklabels(minor_labels, minor=True)
    ax.set_xticks([float(np.mean(v)) for v in major.values()])
    ax.set_xticklabels(list(major))
    ax.tick_params(axis="x", which="minor", length=0, labelsize=6, labelcolor="#666666")
    ax.tick_params(axis="x", which="major", length=0, pad=17)
    ax.set_xlim(xpos[0] - 0.6, xpos[-1] + 0.6)
    n = sorted({s["n"] for s in stats})
    ax.set_title(f"Case B, {'/'.join(map(str, n))} connectomes per task", loc="left")

    lines = ["In case B, large markers are medians over graphs and bars span the interquartile range."]
    undefined = [s for s in stats if s["n_star"] < s["n"]]
    if undefined:
        parts = [f"{s['n'] - s['n_star']} of {s['n']} {FAMILY_WORDS[s['family']]} {s['task_label']} graphs"
                 for s in undefined]
        lines.append(r"The $z^{\star}$ column leaves out " + " and ".join(parts) + ", whose bound is not finite.")
    handles = [
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=C_NAIVE,
                   label=r"$z_{\mathrm{naive}}$, reported statistic"),
        plt.Line2D([], [], marker="o", ls="", color=C_WIRING,
                   label=r"$z_{\mathrm{wiring}}$, wiring term"),
        plt.Line2D([], [], marker="^", ls="", color=C_STAR,
                   label=r"bound on $z^{\star}$, corrected statistic"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False)
    fig.tight_layout()
    # the notes at the size of the axis labels, wrapped to the figure's width
    size = plt.rcParams["axes.labelsize"]
    fig.text(0.01, -0.01, "\n".join(_wrap_to_width(fig, " ".join(lines), size, 0.97 * fig.get_figwidth())),
             ha="left", va="top", fontsize=size, color="#444444", linespacing=1.3)
    _save(fig, out / "fig_corrections")


def _wrap_to_width(fig, text: str, fontsize: float, width_in: float) -> list[str]:
    """Break ``text`` at spaces into lines no wider than ``width_in`` inches at ``fontsize``, measured with
    the figure's renderer (a mathtext span such as $z^{\\star}$ contains no space, so it is never split)."""
    renderer = fig.canvas.get_renderer()
    max_px = width_in * fig.dpi

    def width(s):
        t = fig.text(0, 0, s, fontsize=fontsize)
        w = t.get_window_extent(renderer).width
        t.remove()
        return w

    lines, cur = [], ""
    for word in text.split(" "):
        trial = f"{cur} {word}".strip()
        if cur and width(trial) > max_px:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    return lines


# ---------------------------------------------------------------------------------------------
# fig_grid
# ---------------------------------------------------------------------------------------------

#: Draw the moderate sparsities of results/pruning_case_a_moderate_seed<S>.json as extra columns.
GRID_MODERATE = True
MODERATE_SPARSITIES = [0.50, 0.70, 0.80]


def load_seeds_with_moderate() -> dict[int, list[dict]]:
    """Every case A cell per seed: the main grid plus the moderate-sparsity file, if present."""
    seeds = load_seeds()
    for s in list(seeds):
        p = RESULTS / f"pruning_case_a_moderate_seed{s}.json"
        if p.exists():
            seeds[s] = seeds[s] + json.loads(p.read_text(encoding="utf-8"))["cells"]
    return seeds


def fig_grid(out: Path) -> None:
    seeds = load_seeds_with_moderate() if GRID_MODERATE else load_seeds()
    sparsities = (MODERATE_SPARSITIES if GRID_MODERATE else []) + SPARSITIES
    n = len(seeds)
    # A constrained layout keeps every tick label and axis label inside the saved figure.
    fig, axes = plt.subplots(1, n, figsize=(7.5, 2.6), squeeze=False, layout="constrained")
    axes = axes[0]
    vmax = 5.0
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#e6e6e6")
    lo = hi = 0.0
    im = None
    for ax, (seed, cells) in zip(axes, sorted(seeds.items())):
        mat = np.full((len(METHODS), len(sparsities)), np.nan)
        for i, m in enumerate(METHODS):
            for j, sp in enumerate(sparsities):
                rows = pick(cells, m, sp, FAMILY, "accuracy")
                if rows:
                    mat[i, j] = rows[0]["delta_omega"]
        if np.isfinite(mat).any():
            lo, hi = min(lo, np.nanmin(mat)), max(hi, np.nanmax(mat))
        im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        for i, m in enumerate(METHODS):
            for j, sp in enumerate(sparsities):
                if np.isnan(mat[i, j]):
                    continue
                sig = all_rows_significant(cells, m, sp)
                color = "white" if abs(mat[i, j]) > 0.6 * vmax else "black"
                ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                        color=color, fontweight="bold" if sig else "normal")
                if sig:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                               edgecolor="black", lw=1.4))
        ax.set_xticks(range(len(sparsities)))
        ax.set_xticklabels([pct(s) for s in sparsities])
        ax.set_yticks(range(len(METHODS)))
        ax.set_yticklabels([METHOD_LABEL[m] for m in METHODS] if ax is axes[0] else [])
        ax.set_title(f"seed {seed}", loc="left")
        ax.set_xlabel("sparsity")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    # Values beyond the colour range are drawn at its end; the colour bar marks that with a point.
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max",
              (True, True): "both"}[(lo < -vmax, hi > vmax)]
    cbar = fig.colorbar(im, ax=list(axes), fraction=0.03, pad=0.02, extend=extend)
    cbar.set_label(r"$\Delta_\omega$ (accuracy, exactly paired family)")
    fig.suptitle("Boxed: significant under both readouts",
                 x=0.02, ha="left", fontsize=7, color="#444444")
    _save(fig, out / "fig_grid", tight=False)


# ---------------------------------------------------------------------------------------------
# fig_sign_split
# ---------------------------------------------------------------------------------------------

def fig_sign_split(out: Path) -> None:
    seeds = load_seeds()
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.2), sharey=True)
    width = 0.8 / max(1, len(seeds))
    for ax, score in zip(axes, ("accuracy", "loss")):
        for k, (seed, cells) in enumerate(sorted(seeds.items())):
            for j, sp in enumerate(SPARSITIES):
                rows = pick(cells, "imp", sp, FAMILY, score)
                if not rows or "delta_magnitude" not in rows[0]:
                    continue
                c = rows[0]
                xpos = j + (k - (len(seeds) - 1) / 2) * width
                dm, ds = c["delta_magnitude"], c["delta_sign"]
                hatch = "////" if c.get("p_magnitude", 1.0) < ALPHA else None
                # A diverging stack: positive components are stacked up from zero and negative ones
                # down from zero, so a component of either sign stays visible with its hatching;
                # the tick marks their sum, the placement term.
                up = down = 0.0
                for value, colour, hatching, label in ((dm, C_MAG, hatch, "magnitude"),
                                                       (ds, C_SIGN, None, "sign")):
                    base = up if value >= 0 else down
                    ax.bar(xpos, value, width * 0.9, bottom=base, color=colour, hatch=hatching,
                           edgecolor="black", lw=0.4,
                           label=label if (j == 0 and k == 0) else None)
                    if value >= 0:
                        up += value
                    else:
                        down += value
                ax.plot([xpos - width * 0.45, xpos + width * 0.45], [dm + ds, dm + ds], color="black",
                        lw=1.1, solid_capstyle="butt",
                        label=r"$\Delta_\omega$" if (j == 0 and k == 0) else None)
                ax.text(xpos, up + 0.15, f"{seed}", ha="center", va="bottom", fontsize=5.5,
                        color="#555555")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(len(SPARSITIES)))
        ax.set_xticklabels([pct(s) for s in SPARSITIES])
        ax.set_xlabel("IMP sparsity")
        ax.set_title(f"{score} readout", loc="left")
    axes[0].set_ylabel(r"$\Delta_\omega = \Delta_{\mathrm{magnitude}} + \Delta_{\mathrm{sign}}$")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] + 1.2)
    axes[0].legend(loc="upper left", frameon=False, ncol=3, columnspacing=1.0,
                   handlelength=1.2)
    fig.suptitle("Digits above bars are seeds. Hatched: magnitude component significant on its own.",
                 x=0.02, ha="left", fontsize=7, color="#444444")
    fig.tight_layout()
    _save(fig, out / "fig_sign_split")


# ---------------------------------------------------------------------------------------------
# fig_variance_share
# ---------------------------------------------------------------------------------------------

def fig_variance_share(out: Path) -> None:
    grid = load_grid()
    cohort = load_cohort()
    p_labels, p_shares, p_floors = [], [], []
    for v in sorted(grid.get("variance", []),
                    key=lambda v: (METHODS.index(v["method"]), v["sparsity"], v["score"])):
        if v["family"] != FAMILY:
            continue
        p_labels.append(f"{METHOD_LABEL[v['method']]} @ {pct(v['sparsity'])}, {v['score']}")
        p_shares.append(100 * v["placement_share_of_variance"])
        p_floors.append(bool(v["hit_floor"]))
    strips = [(task, tlab, fam) for task, tlab in COHORT_TASKS
              for fam in ("degree_preserving", "annealed") if task in cohort]
    if not p_labels or not strips:
        print("fig_variance_share: no variance rows or no cohort files, skipped")
        return

    n_rows = len(p_labels)
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 0.15 * n_rows + 0.67), sharex=True)

    # right: the pruning cells, one row each
    ax = axes[1]
    y = np.arange(n_rows)[::-1]
    ax.hlines(y, 0, p_shares, color="#dddddd", lw=1)
    ax.scatter(p_shares, y, s=18, color=C_STAR, zorder=3, marker="o")
    for yi, s, fl in zip(y, p_shares, p_floors):
        if fl:
            ax.text(s + 0.8, yi, "zero rewiring variance", va="center", fontsize=5.5, color="#666666")
    ax.set_yticks(y)
    ax.set_yticklabels(p_labels)
    ax.set_xlim(0, 104)
    ax.axvline(50, color="#bbbbbb", lw=0.6, ls="--")
    ax.set_title("pruning masks, exactly paired family", loc="left", fontsize=7)
    y_lo, y_hi = ax.get_ylim()

    # left: one strip per task and family over the same height, the graphs jittered vertically
    ax = axes[0]
    rng = np.random.default_rng(0)
    pitch = (y_hi - y_lo) / len(strips)
    ys = y_hi - pitch * (np.arange(len(strips)) + 0.5)
    half = 0.3 * pitch
    ylabels = []
    for y, (task, tlab, fam) in zip(ys, strips):
        rows = [g for g in cohort[task] if g["family"] == fam]
        share = np.array([100 * g["placement_share_of_variance"] for g in rows])
        floor = np.array([bool(g["hit_floor"]) for g in rows])
        col = C_ANNEALED if fam == "annealed" else C_DEGREE
        jit = y + rng.uniform(-half, half, len(rows))
        ax.scatter(share[~floor], jit[~floor], s=7, color=col, alpha=0.7, lw=0, zorder=3)
        ax.scatter(share[floor], jit[floor], s=7, facecolor="white", edgecolor=col, lw=0.6, zorder=3)
        med = float(np.median(share))
        ax.plot([med, med], [y - half * 1.25, y + half * 1.25], color="black", lw=1.1, zorder=4)
        note = f"median {med:.1f}%"
        if floor.any():
            note += f"\n{int(floor.sum())} with zero rewiring variance"
        ax.text(share.min() - 2.0, y, note, ha="right", va="center", fontsize=5.5, color="#666666")
        ylabels.append(f"{tlab}\n{'annealed' if fam == 'annealed' else 'degree-preserving'}")
    ax.set_yticks(ys)
    ax.set_yticklabels(ylabels)
    ax.set_ylim(y_lo, y_hi)
    ax.set_xlim(0, 104)
    ax.axvline(50, color="#bbbbbb", lw=0.6, ls="--")
    n_graphs = sorted({len({g["graph"] for g in v}) for v in cohort.values()})
    ax.set_title(f"{'/'.join(map(str, n_graphs))} connectomes per task", loc="left", fontsize=7)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color="#777777", markersize=3, label="one graph"),
        plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#777777",
                   markersize=3, label="one graph, zero\nrewiring variance"),
        plt.Line2D([], [], color="black", lw=1.1, label="median"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=5.5, handlelength=1.0,
              borderaxespad=0.2, labelspacing=0.3)
    for a in axes:
        a.set_xticks(range(0, 101, 20))
    fig.supxlabel("placement share of the null variance (%)", y=0.02)
    fig.tight_layout()
    _save(fig, out / "fig_variance_share")


# ---------------------------------------------------------------------------------------------

def _save(fig, stem: Path, tight: bool = True) -> None:
    kw = {"bbox_inches": "tight"} if tight else {}
    fig.savefig(stem.with_suffix(".pdf"), **kw)
    fig.savefig(stem.with_suffix(".png"), dpi=200, **kw)
    plt.close(fig)
    pdf = stem.with_suffix(".pdf").resolve()
    print(f"wrote {pdf.relative_to(REPO) if pdf.is_relative_to(REPO) else pdf}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "paper" / "figures"))
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of: corrections grid sign_split variance_share")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = {"corrections": fig_corrections, "grid": fig_grid, "sign_split": fig_sign_split,
            "variance_share": fig_variance_share}
    for name, fn in todo.items():
        if args.only is None or name in args.only:
            fn(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
