"""Turn the results files into LaTeX macros and tables, so that no number is typed into the paper.

This script reads ``results/*.json`` and writes ``paper/generated_numbers.tex`` (one
``\\newcommand`` per quantity) and ``paper/generated_tables.tex`` (the appendix tables). The paper
body quotes these macros and contains no numeric literals of its own. Case
study A alone has 96 rows with a dozen quantities each, so after any change to a results file,
rerunning this script brings every number in the paper up to date.

Macro names are letters only, because TeX control sequences cannot contain digits, so sparsities
are spelled out: ``\\CaseAImpNinetyFiveExaAccDelta``.

Usage
-----
    python scripts/emit_tex_numbers.py
    python scripts/emit_tex_numbers.py --check      # print a summary, write nothing
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

SPARSITY_WORD = {0.90: "Ninety", 0.95: "NinetyFive", 0.98: "NinetyEight", 0.99: "NinetyNine",
                 0.50: "Fifty", 0.70: "Seventy", 0.80: "Eighty"}
SCORE_WORD = {"accuracy": "Acc", "loss": "Loss"}
FAMILY_WORD = {"literal": "Lit", "exact": "Exa"}


def _num(x: float, places: int = 2, signed: bool = True) -> str:
    """A number formatted the way the paper should print it, or a TeX-safe dash if absent."""
    if x is None or not np.isfinite(x):
        return "--"
    return f"{x:+.{places}f}" if signed else f"{x:.{places}f}"


def _pct(x: float, places: int = 1, signed: bool = False) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    sign = "+" if signed and x >= 0 else ""
    # Escape the percent sign: a bare % starts a TeX comment and would eat the rest of the line.
    return f"{sign}{x * 100:.{places}f}\\%"


def _p(row: dict, key: str = "p_placement") -> str:
    """A p-value, or the fraction 1/(K+1) when it sits on the exact test's floor.

    The floor is the smallest value the test can return, reached when the real score lies outside
    every one of the K matched draws. It is printed as the fraction 1/(K+1), which marks it as the
    resolution of the design rather than a measured value.
    """
    value = row.get(key)
    if value is None:
        return "--"
    if row.get(f"{key}_at_floor", False):
        k = row.get("n_draws")
        if k is None:
            k = round(1.0 / row[f"{key}_floor"]) - 1
        return f"1/{k + 1}"
    return f"{value:.3f}"


Z95 = 1.6448536269514722  # one-sided 95%, the multiple nullsplit.variance uses


def _full_se(c: dict) -> float | None:
    """Standard error of the estimated wiring term with the null-side terms included.

    Corollary 1 gives the matched-draw component, ``SD_w / (sigma sqrt K)``, which is the part
    ``K`` controls and the only part left when ``mu`` and ``sigma`` are known. In practice both
    are estimated from the ``n`` null scores, and the delta method adds ``1/n`` for the null mean,
    ``z^2 (kappa - 1) / (4 n)`` for the null standard deviation (``kappa`` the kurtosis of the
    null scores, 3 under normality) and a cross term ``z gamma / n`` from their covariance
    (``gamma`` the skewness). For the CIFAR cells the matched-draw component alone understates
    the error by about half, because ``n`` is 40 there and the second term grows with ``z^2``.
    Computed from the raw scores stored in the row, with the row's own conventions (``sigma``
    with ddof 0, matched SD with ddof 1, as ``scripts/verify_results.py`` re-derives them); None
    when the row does not store its raw scores.
    """
    if "null_scores" not in c or "matched_scores" not in c:
        return None
    sign = 1.0 if c.get("higher_is_better", True) else -1.0
    nulls = sign * np.asarray(c["null_scores"], dtype=float)
    matched = sign * np.asarray(c["matched_scores"], dtype=float)
    n, k = nulls.size, matched.size
    if n < 4 or k < 2:
        return None
    sigma = nulls.std()
    if sigma <= 0:
        return None
    z = (matched.mean() - nulls.mean()) / sigma
    centered = nulls - nulls.mean()
    m2 = (centered**2).mean()
    kappa = (centered**4).mean() / m2**2
    gamma = (centered**3).mean() / m2**1.5
    se_k2 = matched.var(ddof=1) / (sigma**2 * k)
    null_side = (1.0 + z * gamma + z**2 * (kappa - 1.0) / 4.0) / n
    return float(math.sqrt(se_k2 + max(null_side, 0.0)))


def _cell_prefix(c: dict) -> str:
    return (
        f"CaseA{c['method'].capitalize()}"
        f"{SPARSITY_WORD[round(c['sparsity'], 2)]}"
        f"{FAMILY_WORD[c['family']]}"
        f"{SCORE_WORD[c.get('score', 'accuracy')]}"
    )


CIFAR_RESULTS = "pruning_cifar_imp95.json"
CIFAR_GLOB = "pruning_cifar_*.json"
#: VGG-16 on CIFAR-10, the second architecture. Its cell files have the same fields as the
#: ResNet-20 cells and take the same macros under their own prefix, ``CaseAVgg``.
VGG_GLOB = "pruning_vgg16_*.json"
#: ResNet-20 on CIFAR-100, under its own prefix ``CaseACifarHundred``. No CIFAR-100 results ship.
CIFAR100_GLOB = "pruning_cifar100_*.json"
#: Words for the seed and the rewind step inside a macro name, since control sequences cannot
#: carry digits. Seed 0 and rewind 1000 are the defaults and get no word, so the default cell
#: keeps the short names (``\CaseACifarImpNinetyFiveExaAccDelta``, ``\CaseACifarSeedOne...``,
#: ``\CaseACifarAllSeeds...``) and every other ``results/pruning_cifar_*.json`` adds its words.
CIFAR_SEED_WORD = {0: "", 1: "SeedOne", 2: "SeedTwo", 3: "SeedThree", 4: "SeedFour"}
#: Keyed by the rewind step, or by the string ``"lr"`` for learning-rate rewinding, where no step
#: applies: the survivors keep their trained values and only the schedule restarts.
CIFAR_REWIND_WORD = {1000: "", 0: "RewindZero", 500: "RewindFiveHundred",
                     2000: "RewindTwoThousand", "lr": "Lrr"}
CIFAR_METHOD_WORD = {"imp": "", "snip": "Snip", "grasp": "Grasp", "synflow": "Synflow",
                     "magnitude": "Magnitude", "random": "Random"}


def _cifar_rewind(cfg: dict):
    """The group's rewind key from a results file's config: a step, or ``"lr"``."""
    if cfg.get("rewind_mode", "weight") == "lr":
        return "lr"
    return int(cfg.get("rewind_steps", 0))


def _rewind_sort_key(rewind) -> tuple:
    return (1, 0) if rewind == "lr" else (0, int(rewind))


def _cifar_cell_macros(m: dict[str, str], p: str, c: dict) -> None:
    m[p + "Naive"] = _num(c["z_naive"])
    m[p + "Wiring"] = _num(c["z_wiring"])
    m[p + "Delta"] = _num(c["delta_omega"])
    m[p + "McSe"] = _num(c["z_mc_se"], 2, signed=False)
    m[p + "SeFull"] = _num(_full_se(c), 2, signed=False)
    m[p + "PPlacement"] = _p(c)
    if c.get("share_placement") is not None:
        m[p + "Share"] = _pct(c["share_placement"], 0, signed=True)
    if "delta_magnitude" in c:
        m[p + "Mag"] = _num(c["delta_magnitude"])
        m[p + "Sign"] = _num(c["delta_sign"])
        m[p + "PMag"] = _p(c, "p_magnitude")


def _cifar_seed(rep: dict, path: Path) -> int:
    cfg = rep.get("config", {})
    if "init_seed" in cfg:
        return int(cfg["init_seed"])
    found = re.search(r"seed(\d+)", path.stem)
    return int(found.group(1)) if found else 0


def _cifar_device(rep: dict) -> str:
    """The accelerator a cell was scored on, TeX-safe, without the driver's ``cuda:`` prefix."""
    dev = str(rep.get("provenance", {}).get("device", "")).split(":", 1)[-1].strip()
    dev = dev.replace("NVIDIA ", "").replace("GeForce ", "")
    return re.sub(r"[^A-Za-z0-9 .+-]", "", dev) or "--"


def _cifar_group_word(method: str, rewind) -> str:
    if rewind not in CIFAR_REWIND_WORD:
        raise ValueError(f"no macro word for rewind step {rewind}; add it to CIFAR_REWIND_WORD")
    if method not in CIFAR_METHOD_WORD:
        raise ValueError(f"no macro word for method {method!r}; add it to CIFAR_METHOD_WORD")
    return CIFAR_REWIND_WORD[rewind] + CIFAR_METHOD_WORD[method]


def load_cifar_cells(results: Path, pattern: str = CIFAR_GLOB) -> dict[tuple, dict[int, dict]]:
    """Every CIFAR cell on disk, as ``{(method, sparsity, rewind): {seed: {"cells": [...],
    "device": str, "config": dict}}}``.

    A cell is one file per (method, sparsity, rewind step, seed), written by
    ``scripts/cifar_cell.sh`` or ``scripts/cifar_cell.ps1``. The default cell (IMP, 95%, rewind
    1000) is ``pruning_cifar_imp95.json`` at seed 0 and may be ``pruning_cifar_imp95_seed<S>.json``
    at other seeds; the rest are ``pruning_cifar_<method><pct>_rewind<R>_seed<S>.json``. VGG-16
    cells are ``pruning_vgg16_<method><pct>_rewind<R>_seed<S>.json`` and are read with
    ``pattern=VGG_GLOB``. Grouping is by the config inside the file, not by the file name, so a
    renamed file cannot mislabel a cell.
    """
    groups: dict[tuple, dict[int, dict]] = {}
    for path in sorted(results.glob(pattern)):
        rep = json.loads(path.read_text(encoding="utf-8"))
        cells = [c for c in rep.get("cells", []) if "p_placement" in c]
        if not cells:
            continue
        cfg = rep.get("config", {})
        rewind = _cifar_rewind(cfg)
        seed = _cifar_seed(rep, path)
        for c in cells:
            key = (c["method"], round(c["sparsity"], 2), rewind)
            entry = groups.setdefault(key, {}).setdefault(
                seed, {"cells": [], "device": _cifar_device(rep), "config": cfg})
            entry["cells"].append(c)
    return groups


def cifar_macros(results: Path, pattern: str = CIFAR_GLOB,
                 prefix: str = "CaseACifar") -> dict[str, str]:
    """Macros for every CIFAR cell, prefixed ``CaseACifar``; nothing if no file exists. With
    ``pattern=VGG_GLOB, prefix="CaseAVgg"`` the same macros for the VGG-16 cells.

    Per cell: ``\\CaseACifar<Rewind><Seed><Method><Sparsity><Family><Readout><Quantity>``, where
    the rewind word is empty for 1000 and ``RewindZero`` for 0, and the seed word is empty for
    seed 0 and ``SeedOne`` upward. So the default cell gives
    ``\\CaseACifarImpNinetyFiveExaAccDelta`` and its seed-1 replicate ``\\CaseACifarSeedOneImp...``,
    a rewind-0 cell is ``\\CaseACifarRewindZeroImpNinetyFiveExaAccDelta`` and a SNIP cell at
    rewind 0 is ``\\CaseACifarRewindZeroSnipNinetyFiveExaAccDelta``. Each cell also states the
    device it was scored on (``...Device``), because one device type per cell is a rule of the
    design.

    Per (method, sparsity, rewind) group with at least two seeds, the ranges over every row of
    every seed, ``\\CaseACifar<Rewind><Method>AllSeeds...`` and ``...Seeds``, mirror
    ``\\CaseAAllSeeds...`` on the MNIST grid. Here the method word is empty for IMP, so the
    default group gives ``\\CaseACifarAllSeeds...``. A group at any sparsity other than 95% adds
    its sparsity word after the method word (``\\CaseACifarNinetyEightAllSeeds...``), so that
    replicates at 90% or 98% cannot overwrite the 95% names the paper quotes. The design numbers
    ``\\CaseACifarEpochs``, ``\\CaseACifarRewindSteps``, ``\\CaseACifarNNulls`` and
    ``\\CaseACifarNDraws`` come from the default cell when it exists, else from the first group.
    """
    groups = load_cifar_cells(results, pattern)
    if not groups:
        return {}
    m: dict[str, str] = {}

    def group_order(item):
        (method, sparsity, rewind), _ = item
        return (method, sparsity, _rewind_sort_key(rewind))

    default = ("imp", 0.95, 1000)
    design_from = groups.get(default) or sorted(groups.items(), key=group_order)[0][1]
    seed0 = design_from.get(0) or design_from[sorted(design_from)[0]]
    for key, macro in (("epochs", "Epochs"), ("rewind_steps", "RewindSteps")):
        if key in seed0["config"]:
            m[prefix + macro] = str(seed0["config"][key])
    m[prefix + "NNulls"] = str(seed0["cells"][0]["n_nulls"])
    m[prefix + "NDraws"] = str(seed0["cells"][0]["n_draws"])
    m[prefix + "Cells"] = str(sum(len(seeds) for seeds in groups.values()))
    m[prefix + "Groups"] = str(len(groups))

    for (method, sparsity, rewind), seeds in sorted(groups.items(), key=group_order):
        gword = _cifar_group_word(method, rewind)
        for seed, entry in sorted(seeds.items()):
            if seed not in CIFAR_SEED_WORD:
                raise ValueError(f"no macro word for seed {seed}; add it to CIFAR_SEED_WORD")
            sword = CIFAR_SEED_WORD[seed]
            for c in entry["cells"]:
                cell_word = _cell_prefix(c)[len("CaseA"):]
                _cifar_cell_macros(m, prefix + CIFAR_REWIND_WORD[rewind] + sword + cell_word, c)
            # Each cell runs on one device type, recorded in these macros:
            # \CaseACifarImpNinetyFiveDevice, \CaseACifarRewindZeroSeedOneImpNinetyFiveDevice.
            m[prefix + CIFAR_REWIND_WORD[rewind] + sword + method.capitalize()
              + SPARSITY_WORD[sparsity] + "Device"] = entry["device"]
        if len(seeds) > 1:
            rows = [c for entry in seeds.values() for c in entry["cells"]]
            g = prefix + gword + ("" if sparsity == 0.95 else SPARSITY_WORD[sparsity])
            m[g + "Seeds"] = str(len(seeds))
            m[g + "AllSeedsRows"] = str(len(rows))
            m[g + "AllSeedsSig"] = str(sum(c["p_placement"] < 0.05 for c in rows))
            m[g + "AllSeedsAtFloor"] = str(sum(bool(c.get("p_placement_at_floor")) for c in rows))
            for key, name in (("z_naive", "Naive"), ("z_wiring", "Wiring"), ("delta_omega", "Delta")):
                m[f"{g}AllSeeds{name}Low"] = _num(min(c[key] for c in rows))
                m[f"{g}AllSeeds{name}High"] = _num(max(c[key] for c in rows))
            m[g + "AllSeedsMcSeMax"] = _num(max(c["z_mc_se"] for c in rows), 2, signed=False)
            full = [_full_se(c) for c in rows]
            if all(f is not None for f in full):
                m[g + "AllSeedsSeFullMax"] = _num(max(full), 2, signed=False)
            shares = [c["share_placement"] for c in rows if c.get("share_placement") is not None]
            if shares:
                m[g + "AllSeedsShareLow"] = _pct(min(shares), 0, signed=True)
                m[g + "AllSeedsShareHigh"] = _pct(max(shares), 0, signed=True)
            split = [c for c in rows if "delta_magnitude" in c]
            if split:
                m[g + "AllSeedsSplitRows"] = str(len(split))
                m[g + "AllSeedsMagLow"] = _num(min(c["delta_magnitude"] for c in split))
                m[g + "AllSeedsMagHigh"] = _num(max(c["delta_magnitude"] for c in split))
                m[g + "AllSeedsSignLow"] = _num(min(c["delta_sign"] for c in split))
                m[g + "AllSeedsSignHigh"] = _num(max(c["delta_sign"] for c in split))
                m[g + "AllSeedsMagSig"] = str(sum(c["p_magnitude"] < 0.05 for c in split))
                m[g + "AllSeedsMagLedRows"] = str(
                    sum(abs(c["delta_magnitude"]) > abs(c["delta_sign"]) for c in split))
    return m


def _caption(text: str, mark: bool) -> str:
    """A table caption, wrapped in the highlighting macro ``\\rev{}`` when ``mark`` is set."""
    return r"\caption{" + (r"\rev{" + text + "}" if mark else text) + "}"


def render_cifar_table(results: Path, pattern: str = CIFAR_GLOB,
                       model: str = "ResNet-20/CIFAR-10",
                       label: str = "tab:app-cifar-cells", min_cells: int = 2, mark: bool = False) -> str:
    """The appendix table of every CIFAR cell, or an empty string when fewer than ``min_cells``
    cells exist. The same table for the VGG-16 cells with ``pattern=VGG_GLOB``."""
    groups = load_cifar_cells(results, pattern)
    n_cells = sum(len(seeds) for seeds in groups.values())
    if n_cells < min_cells:
        return ""
    # The accelerator of each cell stays in its results file and in the ...Device macros.
    device = "The results file of each cell records the accelerator it was scored on."
    out = [
        r"\begin{table}[p]",
        r"\centering",
        _caption(r"Every " + model + r" cell: method, target sparsity, rewinding point (the iteration "
                 + r"rewound to, or LR for learning-rate rewinding), seed, and under each "
                 + r"readout the reported statistic, the wiring term with its standard error, the placement "
                 + r"term, its share of the reported statistic, the exact placement test, and the ordered split. "
                 + r"Exactly paired "
                 + r"family throughout. Generated from the results files. "
                 + (device if mark else r"\rev{" + device + "}"), mark),
        r"\label{" + label + "}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrr l rrrrrrr}",
        r"\toprule",
        r"method & sparsity & rewinding point & seed & readout & $\znaive$ & $\zwiring$ (SE) & $\dw$ "
        + r"& share & $\pplacement$ & $\Delta_{\mathrm{mag}}$ & $\Delta_{\mathrm{sign}}$ \\",
        r"\midrule",
    ]
    def group_order(item):
        (method, sparsity, rewind), _ = item
        return (method, sparsity, _rewind_sort_key(rewind))

    for (method, sparsity, rewind), seeds in sorted(groups.items(), key=group_order):
        rewind_txt = "LR" if rewind == "lr" else str(rewind)
        for seed, entry in sorted(seeds.items()):
            cells = sorted(entry["cells"], key=lambda c: c.get("score", "accuracy"))
            for i, c in enumerate(cells):
                head = (f"{METHOD_LABEL.get(method, method)} & {round(sparsity * 100)}\\% & {rewind_txt} "
                        f"& {seed}" if i == 0 else " & & & ")
                se = _full_se(c)
                se_txt = f" ({_num(se, 2, signed=False)})" if se is not None else ""
                mag = _num(c["delta_magnitude"]) if "delta_magnitude" in c else "--"
                sgn = _num(c["delta_sign"]) if "delta_sign" in c else "--"
                share = _pct(c["share_placement"], 0, signed=True) if c.get("share_placement") is not None else "--"
                out.append(
                    f"{head} & {c.get('score', 'accuracy')} & {_num(c['z_naive'])} & "
                    f"{_num(c['z_wiring'])}{se_txt} & {_num(c['delta_omega'])} & {share} & "
                    f"{_p(c)} & {mag} & {sgn} \\\\"
                )
        out.append(r"\addlinespace")
    if out[-1] == r"\addlinespace":
        out.pop()
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def build_macros(results: Path | None = None) -> dict[str, str]:
    """Every macro the paper may quote, keyed by name without the leading backslash."""
    m: dict[str, str] = {}
    results = results or (REPO / "results")

    # ---- case study A: the grid -------------------------------------------------------------
    grid = json.loads((results / "pruning_case_a.json").read_text(encoding="utf-8"))
    cells = grid["cells"]

    # Training runs are counted from the design, not from the scorer's counter, which reports
    # only the runs its last invocation performed and so leaves out every cached score. Per
    # cell: one real structure, K matched draws, n nulls per family, and K sign-preserving draws
    # where the split was run.
    n_cells = len({(c["method"], c["sparsity"]) for c in cells})
    n_families = len({c["family"] for c in cells})
    n_nulls, n_draws = cells[0]["n_nulls"], cells[0]["n_draws"]
    runs_grid = n_cells * (1 + n_draws + n_nulls * n_families)
    runs_sign = n_cells * n_draws if any("delta_magnitude" in c for c in cells) else 0
    var_cells = {(v["method"], v["sparsity"]) for v in grid.get("variance", [])}
    runs_var = 0
    if var_cells:
        v0 = grid["variance"][0]
        runs_var = len(var_cells) * v0["n_topologies"] * v0["n_draws"]

    thousands = lambda k: f"{k:,}".replace(",", "{,}")
    m["CaseARunsGrid"] = thousands(runs_grid)
    m["CaseARunsSign"] = thousands(runs_sign)
    m["CaseARunsVariance"] = thousands(runs_var)
    m["CaseARunsTotal"] = thousands(runs_grid + runs_sign + runs_var)
    # A rate rather than a wall time, because wall time is per invocation and this is not.
    m["CaseASecondsPerRun"] = _num(grid.get("scorer", {}).get("seconds_per_run", 0), 2,
                                   signed=False)
    m["CaseANNulls"] = str(cells[0]["n_nulls"])
    m["CaseANDraws"] = str(cells[0]["n_draws"])
    m["CaseAEpochs"] = str(grid["config"]["epochs"])
    m["CaseAMethods"] = str(len({c["method"] for c in cells}))
    m["CaseASparsities"] = str(len({c["sparsity"] for c in cells}))
    m["CaseATotalCells"] = str(len({(c["method"], c["sparsity"]) for c in cells}))

    for c in cells:
        p = _cell_prefix(c)
        m[p + "Naive"] = _num(c["z_naive"])
        m[p + "Wiring"] = _num(c["z_wiring"])
        m[p + "Delta"] = _num(c["delta_omega"])
        m[p + "McSe"] = _num(c["z_mc_se"], 2, signed=False)
        m[p + "SeFull"] = _num(_full_se(c), 2, signed=False)
        m[p + "PPlacement"] = _p(c)
        if c["share_placement"] is not None:
            m[p + "Share"] = _pct(c["share_placement"], 0, signed=True)
        if "delta_magnitude" in c:
            m[p + "Mag"] = _num(c["delta_magnitude"])
            m[p + "Sign"] = _num(c["delta_sign"])
            m[p + "PMag"] = _p(c, "p_magnitude")

    # The calibration for delta_omega. A random mask has no placement structure by construction,
    # so the largest |delta_omega| it reaches is the scatter of a single structure with no
    # placement effect.
    control = [abs(c["delta_omega"]) for c in cells if c["method"] == "random"]
    m["CaseAControlMaxDelta"] = _num(max(control), 2, signed=False)
    m["CaseAControlRows"] = str(len(control))

    real = [c for c in cells if c["method"] != "random"]
    sig = [c for c in real if c["p_placement"] < 0.05]
    sig_cells = sorted({(c["method"], c["sparsity"]) for c in sig})
    m["CaseASigRows"] = str(len(sig))
    m["CaseARealRows"] = str(len(real))
    m["CaseASigCells"] = str(len(sig_cells))

    imp_sig = [c for c in sig if c["method"] == "imp"]
    if imp_sig:
        shares = [c["share_placement"] for c in imp_sig if c["share_placement"] is not None]
        m["CaseAImpShareLow"] = _pct(min(shares), 0)
        m["CaseAImpShareHigh"] = _pct(max(shares), 0)
        m["CaseAImpNaiveLow"] = _num(min(c["z_naive"] for c in imp_sig))
        m["CaseAImpNaiveHigh"] = _num(max(c["z_naive"] for c in imp_sig))
        m["CaseAImpRows"] = str(len(imp_sig))
        mags = [abs(c["delta_magnitude"]) for c in imp_sig if "delta_magnitude" in c]
        signs = [abs(c["delta_sign"]) for c in imp_sig if "delta_sign" in c]
        if mags:
            m["CaseAImpMagMax"] = _num(max(mags), 2, signed=False)
            m["CaseAImpSignLow"] = _num(min(signs), 2, signed=False)
            m["CaseAImpSignHigh"] = _num(max(signs), 2, signed=False)
            m["CaseAImpMagSigRows"] = str(sum(c["p_magnitude"] < 0.05 for c in imp_sig))

    # ---- case study A: the diagnostics grid, which costs no training ------------------------
    for d in grid["diagnostics"]:
        p = f"CaseADiag{d['method'].capitalize()}{SPARSITY_WORD[round(d['sparsity'], 2)]}"
        m[p + "PlacementZ"] = _num(d["placement_z"], 1)
        m[p + "Pooled"] = _num(d["magnitude_atypicality"], 2)

    # ---- case study A: the denominator ------------------------------------------------------
    variance_rows = grid.get("variance", [])
    if variance_rows:
        m["CaseAVarTopologies"] = str(variance_rows[0]["n_topologies"])
        m["CaseAVarDraws"] = str(variance_rows[0]["n_draws"])
        m["CaseAVarCells"] = str(len({(v["method"], v["sparsity"]) for v in variance_rows}))
    for v in variance_rows:
        p = (f"CaseAVar{v['method'].capitalize()}{SPARSITY_WORD[round(v['sparsity'], 2)]}"
             f"{FAMILY_WORD[v['family']]}{SCORE_WORD[v['score']]}")
        # the point estimate, as for the connectomes and in the variance-share figure
        m[p + "PlacementShare"] = _pct(v["placement_share_of_variance"], 1)
        m[p + "InflationLower"] = _num(v["inflation_lower"], 2, signed=False)
        m[p + "ZStarLower"] = _num(v["z_star_conservative"])

    # ---- case study A: the replicates -------------------------------------------------------
    for seed, name in ((1, "SeedOne"), (2, "SeedTwo")):
        path = results / f"pruning_case_a_seed{seed}.json"
        if not path.exists():
            continue
        rep = json.loads(path.read_text(encoding="utf-8"))["cells"]
        key = lambda c: (c["method"], c["sparsity"], c["score"], c["family"])
        base = {key(c): c for c in cells}
        shared = [c for c in rep if key(c) in base]
        m[f"CaseA{name}Rows"] = str(len(shared))
        m[f"CaseA{name}Agree"] = str(
            sum((base[key(c)]["p_placement"] < 0.05) == (c["p_placement"] < 0.05)
                for c in shared)
        )
        imp_high = [c for c in shared if c["method"] == "imp" and c["sparsity"] >= 0.95]
        if imp_high:
            m[f"CaseA{name}ImpHighRows"] = str(len(imp_high))
            m[f"CaseA{name}ImpHighSig"] = str(sum(c["p_placement"] < 0.05 for c in imp_high))
            m[f"CaseA{name}ImpHighDeltaLow"] = _num(min(c["delta_omega"] for c in imp_high))
            m[f"CaseA{name}ImpHighDeltaHigh"] = _num(max(c["delta_omega"] for c in imp_high))

    # ---- case study A: across every seed at once --------------------------------------------
    # The per-seed macros above compare seed k with seed 0. These give one range across every
    # replicate, so that a table cell can read "+2.51 to +4.83 over three initializations" from
    # two macros. Seed 0 is the main grid; the other seeds are included if their files exist.
    seeds = {0: cells}
    for seed in (1, 2):
        path = results / f"pruning_case_a_seed{seed}.json"
        if path.exists():
            seeds[seed] = json.loads(path.read_text(encoding="utf-8"))["cells"]
    if len(seeds) > 1:
        m["CaseASeeds"] = str(len(seeds))

        def rows_where(pred):
            return [c for s in seeds.values() for c in s if "p_placement" in c and pred(c)]

        imp_high = rows_where(lambda c: c["method"] == "imp" and c["sparsity"] >= 0.95)
        if imp_high:
            m["CaseAAllSeedsImpHighRows"] = str(len(imp_high))
            m["CaseAAllSeedsImpHighSig"] = str(sum(c["p_placement"] < 0.05 for c in imp_high))
            # The placement test uses only the observed score and the matched draws, which both null
            # families share, so a case is one sparsity, readout and initialization, whatever the family.
            cases = {}
            for s, cs in seeds.items():
                for c in cs:
                    if "p_placement" in c and c["method"] == "imp" and c["sparsity"] >= 0.95:
                        cases.setdefault((s, round(c["sparsity"], 2), c.get("score", "accuracy")), set()).add(
                            c["p_placement"] < 0.05)
            if all(len(v) == 1 for v in cases.values()):
                m["CaseAAllSeedsImpHighCases"] = str(len(cases))
                m["CaseAAllSeedsImpHighCasesSig"] = str(sum(next(iter(v)) for v in cases.values()))
            m["CaseAAllSeedsImpHighDeltaLow"] = _num(min(c["delta_omega"] for c in imp_high))
            m["CaseAAllSeedsImpHighDeltaHigh"] = _num(max(c["delta_omega"] for c in imp_high))
            m["CaseAAllSeedsImpHighNaiveLow"] = _num(min(c["z_naive"] for c in imp_high))
            m["CaseAAllSeedsImpHighNaiveHigh"] = _num(max(c["z_naive"] for c in imp_high))
            split = [c for c in imp_high if "delta_magnitude" in c]
            if split:
                m["CaseAAllSeedsImpHighMagAbsMax"] = _num(
                    max(abs(c["delta_magnitude"]) for c in split), signed=False)
                m["CaseAAllSeedsImpHighSignLow"] = _num(min(c["delta_sign"] for c in split))
                m["CaseAAllSeedsImpHighSignHigh"] = _num(max(c["delta_sign"] for c in split))
            # the same ranges under the exactly paired family alone, the family of Table 1
            exa = [c for c in imp_high if c.get("family") == "exact"]
            if exa:
                m["CaseAAllSeedsImpHighExaNaiveLow"] = _num(min(c["z_naive"] for c in exa))
                m["CaseAAllSeedsImpHighExaNaiveHigh"] = _num(max(c["z_naive"] for c in exa))
                m["CaseAAllSeedsImpHighExaDeltaLow"] = _num(min(c["delta_omega"] for c in exa))
                m["CaseAAllSeedsImpHighExaDeltaHigh"] = _num(max(c["delta_omega"] for c in exa))
                exa_split = [c for c in exa if "delta_magnitude" in c]
                if exa_split:
                    m["CaseAAllSeedsImpHighExaMagAbsMax"] = _num(
                        max(abs(c["delta_magnitude"]) for c in exa_split), signed=False)
                    m["CaseAAllSeedsImpHighExaMagSig"] = str(
                        sum(c["p_magnitude"] < 0.05 for c in exa_split))
                    m["CaseAAllSeedsImpHighExaSignLow"] = _num(min(c["delta_sign"] for c in exa_split))
                    m["CaseAAllSeedsImpHighExaSignHigh"] = _num(max(c["delta_sign"] for c in exa_split))

        # Per cell: in how many seeds it was run, and in how many of those all four of its rows
        # (two families, two readouts) were significant. A cell counts as significant in a seed
        # only when all four rows are.
        all_cells = sorted({(c["method"], round(c["sparsity"], 2))
                            for s in seeds.values() for c in s if "p_placement" in c})
        pai_all_sig, pai_cells_any = [], 0
        for method, sp in all_cells:
            per_seed, sig_rows, n_rows = [], 0, 0
            for s in seeds.values():
                rs = [c for c in s if c["method"] == method
                      and abs(c["sparsity"] - sp) < 1e-9 and "p_placement" in c]
                if rs:
                    per_seed.append(all(c["p_placement"] < 0.05 for c in rs))
                    sig_rows += sum(c["p_placement"] < 0.05 for c in rs)
                    n_rows += len(rs)
            if per_seed:
                p = f"CaseAAllSeeds{method.capitalize()}{SPARSITY_WORD[sp]}"
                m[p + "SeedsRun"] = str(len(per_seed))
                m[p + "SeedsAllSig"] = str(sum(per_seed))
                m[p + "SigRows"] = str(sig_rows)
                m[p + "Rows"] = str(n_rows)
                if method not in ("imp", "random"):
                    pai_all_sig.append(sum(per_seed))
                    pai_cells_any += sum(per_seed) >= 1
        # The random-mask control over every seed, as for seed 0 above.
        control_all = [abs(c["delta_omega"]) for s in seeds.values() for c in s
                       if c["method"] == "random" and "p_placement" in c]
        if control_all:
            m["CaseAAllSeedsControlMaxDelta"] = _num(max(control_all), 2, signed=False)
            m["CaseAAllSeedsControlRows"] = str(len(control_all))
        # Over the initialization-time methods: the number of cells, the largest number of seeds
        # in which any cell has all four rows significant, and the number of cells for which
        # that holds in at least one seed.
        if pai_all_sig:
            m["CaseAAllSeedsPaiCells"] = str(len(pai_all_sig))
            m["CaseAAllSeedsPaiMaxSeedsAllSig"] = str(max(pai_all_sig))
            m["CaseAAllSeedsPaiCellsAnySeedAllSig"] = str(pai_cells_any)

    # ---- case study A: per-cell ranges across seeds, for the main table ---------------------
    # One macro pair per (method, sparsity, family, score) and quantity, giving the lowest and
    # highest value over every seed that has the cell, plus how many seeds have it and in how many
    # of those it is significant. A table row can then read "+2.65 to +4.14, 3/3 seeds" with
    # nothing assembled by hand. Only emitted where at least two seeds have the cell.
    if len(seeds) > 1:
        quantities = (("Naive", "z_naive"), ("Wiring", "z_wiring"), ("Delta", "delta_omega"),
                      ("Mag", "delta_magnitude"), ("Sign", "delta_sign"))
        keys = sorted({(c["method"], round(c["sparsity"], 2), c["family"], c["score"])
                       for s in seeds.values() for c in s if "p_placement" in c})
        for method, sp, fam, score in keys:
            rows = [c for s in seeds.values() for c in s
                    if c["method"] == method and round(c["sparsity"], 2) == sp
                    and c["family"] == fam and c["score"] == score and "p_placement" in c]
            if len(rows) < 2:
                continue
            p = (f"CaseARange{method.capitalize()}{SPARSITY_WORD[sp]}"
                 f"{FAMILY_WORD[fam]}{SCORE_WORD[score]}")
            m[p + "SeedsRun"] = str(len(rows))
            m[p + "SeedsSig"] = str(sum(c["p_placement"] < 0.05 for c in rows))
            for word, field in quantities:
                vals = [c[field] for c in rows if field in c]
                if vals:
                    m[p + word + "Low"] = _num(min(vals))
                    m[p + word + "High"] = _num(max(vals))

    # ---- the connectome case study (macros prefixed CaseC) ---------------------------------
    cv = results / "connectome_variance.json"
    if cv.exists():
        con = json.loads(cv.read_text(encoding="utf-8"))
        args_used = con.get("provenance", {}).get("args", {})
        for key, macro in (("n_nulls", "CaseCNNulls"), ("n_draws", "CaseCNDraws"),
                           ("n_topologies", "CaseCTopologies"),
                           ("variance_draws", "CaseCVarianceDraws")):
            if key in args_used:
                m[macro] = str(args_used[key])
        for fam in ("degree_preserving", "annealed"):
            if fam not in con:
                continue
            f = con[fam]
            p = "CaseC" + ("Degree" if fam == "degree_preserving" else "Annealed")
            m[p + "Naive"] = _num(f["mean_z_naive"])
            m[p + "Wiring"] = _num(f["mean_z_wiring"])
            m[p + "ZStarLower"] = _num(f["mean_z_star_conservative"])
            m[p + "InflationLower"] = _num(f["mean_inflation_lower"], 2, signed=False)
            m[p + "PlacementShare"] = _pct(f["mean_placement_share_of_variance"], 1)
            m[p + "Floored"] = str(f["n_hit_floor"])
            m[p + "Resolved"] = str(f["n_resolved"])

    vd = results / "validate_full_degree.json"
    if vd.exists():
        val = json.loads(vd.read_text(encoding="utf-8"))
        for fam, word in (("degree_preserving", "Degree"), ("annealed", "Annealed")):
            if fam not in val.get("families", {}):
                continue
            f = val["families"][fam]
            p = "CaseCVal" + word
            m[p + "Naive"] = _num(f["mean_z_naive"])
            m[p + "Wiring"] = _num(f["mean_z_wiring"])
            m[p + "Share"] = _pct(f["share_placement"], 1)
            if "paper" in val:
                m[p + "PaperNaive"] = _num(val["paper"][fam]["naive"])
                m[p + "PaperWiring"] = _num(val["paper"][fam]["wiring"])
                m[p + "PaperShare"] = _pct(val["paper"][fam]["share"], 0)
            # The mean placement term over the graphs is the difference of the two means.
            m[p + "Delta"] = _num(f["mean_z_naive"] - f["mean_z_wiring"])
            m[p + "SigGraphs"] = str(f["n_graphs_placement_significant"])
            m[p + "NGraphs"] = str(len(f["per_graph"]))

    # ---- case study A: the CIFAR cells, when they exist ---------------------------------------
    m.update(cifar_macros(results))
    m.update(cifar_macros(results, VGG_GLOB, "CaseAVgg"))
    m.update(cifar_macros(results, CIFAR100_GLOB, "CaseACifarHundred"))

    # ---- moderate sparsity, draw budgets, signs, cohort and searches; each section is empty until
    # its results file exists
    m.update(moderate_macros(results))
    m.update(budget_macros(results))
    m.update(sign_macros(results))
    m.update(mechanism_macros(results))
    m.update(cohort_macros(results))
    m.update(search_macros(results))

    for name, value in ABSTRACT_PINNED.items():
        if m.get(name) != value:
            raise ValueError(
                f"\\{name} would change from {value!r} to {m.get(name)!r}, but the abstract quotes "
                "it; give the new quantity a new macro name")
    return m


#: The abstract quotes these macros, so their values are fixed. A new result takes a new macro
#: name.
ABSTRACT_PINNED = {
    "CaseAAllSeedsImpHighRows": "36",
    "CaseASeeds": "3",
    "CaseCDegreePlacementShare": "99.8\\%",
}


# ---- moderate sparsity, draw budgets, signs, cohort and searches -------------------------------

MODERATE_SPARSITIES = (0.50, 0.70, 0.80)
MODERATE_QUANTITIES = (("Naive", "z_naive"), ("Wiring", "z_wiring"), ("Delta", "delta_omega"),
                       ("Mag", "delta_magnitude"), ("Sign", "delta_sign"))


def load_moderate(results: Path) -> dict[int, list[dict]]:
    """LeNet-300-100 at 50, 70 and 80% sparsity, ``{seed: cells}``, from
    ``pruning_case_a_moderate_seed<S>.json``."""
    seeds = {}
    for path in sorted(results.glob("pruning_case_a_moderate_seed*.json")):
        seed = int(re.search(r"seed(\d+)", path.stem).group(1))
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        seeds[seed] = [c for c in cells if "p_placement" in c]
    return seeds


def moderate_macros(results: Path) -> dict[str, str]:
    """The LeNet grid at moderate sparsity, prefixed ``CaseAMod``.

    ``\\CaseAModRange<Method><Sparsity><Family><Readout><Quantity>Low/High`` and ``...SeedsRun``,
    ``...SeedsSig`` per row, as ``\\CaseARange...`` on the main grid. Per method and sparsity,
    ``\\CaseAModAllSeeds<Method><Sparsity>``: the seeds run, the seeds in which all four rows
    (two families, two readouts) reject, the rejecting rows, the rows that reject with a negative
    placement term, and the range of the placement term. Also, per method and sparsity, the rows
    in which every matched draw scores better than the method's own placement (``...AllMatchedBetter``)
    and, on the accuracy rows, the matched mean minus the real score in accuracy points
    (``...PermGainLow/High``, positive when permuting the kept weights within each layer helps).
    ``\\CaseAModGraspPerm...`` gathers the GraSP rows at 70 and 80% sparsity, where the placement
    term is negative at every initialization.
    """
    seeds = load_moderate(results)
    if not seeds:
        return {}
    m = {"CaseAModSeeds": str(len(seeds))}
    first = seeds[min(seeds)][0]
    m["CaseAModNNulls"] = str(first["n_nulls"])
    m["CaseAModNDraws"] = str(first["n_draws"])
    rows_all = [c for s in seeds.values() for c in s]

    keys = sorted({(c["method"], round(c["sparsity"], 2), c["family"], c["score"])
                   for c in rows_all})
    for method, sp, fam, score in keys:
        rows = [c for c in rows_all if c["method"] == method and round(c["sparsity"], 2) == sp
                and c["family"] == fam and c["score"] == score]
        p = (f"CaseAModRange{method.capitalize()}{SPARSITY_WORD[sp]}"
             f"{FAMILY_WORD[fam]}{SCORE_WORD[score]}")
        m[p + "SeedsRun"] = str(len(rows))
        m[p + "SeedsSig"] = str(sum(c["p_placement"] < 0.05 for c in rows))
        for word, field in MODERATE_QUANTITIES:
            vals = [c[field] for c in rows if field in c]
            if vals:
                m[p + word + "Low"] = _num(min(vals))
                m[p + word + "High"] = _num(max(vals))

    for method, sp in sorted({(c["method"], round(c["sparsity"], 2)) for c in rows_all}):
        per_seed, rows = [], []
        for s in seeds.values():
            rs = [c for c in s if c["method"] == method and round(c["sparsity"], 2) == sp]
            if rs:
                per_seed.append(all(c["p_placement"] < 0.05 for c in rs))
                rows += rs
        p = f"CaseAModAllSeeds{method.capitalize()}{SPARSITY_WORD[sp]}"
        m[p + "SeedsRun"] = str(len(per_seed))
        m[p + "SeedsAllSig"] = str(sum(per_seed))
        m[p + "Rows"] = str(len(rows))
        m[p + "SigRows"] = str(sum(c["p_placement"] < 0.05 for c in rows))
        m[p + "NegSigRows"] = str(sum(c["p_placement"] < 0.05 and c["delta_omega"] < 0
                                      for c in rows))
        m[p + "DeltaLow"] = _num(min(c["delta_omega"] for c in rows))
        m[p + "DeltaHigh"] = _num(max(c["delta_omega"] for c in rows))
        m[p + "AllMatchedBetter"] = str(sum(_all_matched_better(c) for c in rows))
        gains = _perm_gains(rows)
        if gains:  # round first and add 0.0 so a gain that rounds to zero prints as +0.00
            m[p + "PermGainLow"] = _num(round(min(gains), 2) + 0.0)
            m[p + "PermGainHigh"] = _num(round(max(gains), 2) + 0.0)

    grasp = [c for c in rows_all if c["method"] == "grasp" and round(c["sparsity"], 2) in (0.70, 0.80)]
    if grasp:
        gains = _perm_gains(grasp)
        m["CaseAModGraspPermRows"] = str(len(grasp))
        m["CaseAModGraspPermAllMatchedBetter"] = str(sum(_all_matched_better(c) for c in grasp))
        m["CaseAModGraspPermGainLow"] = _num(min(gains), signed=False)
        m["CaseAModGraspPermGainHigh"] = _num(max(gains), signed=False)
    return m


def _oriented_scores(c: dict):
    sign = 1.0 if c.get("higher_is_better", True) else -1.0
    return sign * c["real_score"], [sign * s for s in c["matched_scores"]]


def _all_matched_better(c: dict) -> bool:
    """Every matched draw scores strictly better than the structure's own placement."""
    real, matched = _oriented_scores(c)
    return all(s > real for s in matched)


def _perm_gains(rows: list[dict]) -> list[float]:
    """Matched mean minus real score, in accuracy points, on the accuracy rows."""
    return [100 * (c["matched_mean"] - c["real_score"]) for c in rows if c["score"] == "accuracy"]


#: Words for the groups and budgets of ``results/budget_robustness.json``.
BUDGET_GROUP_WORD = {
    "LeNet IMP 90%": "LenetImpNinety",
    "LeNet IMP 95-99%": "LenetImpHigh",
    "LeNet initialization-time methods": "LenetPai",
    "LeNet random (control)": "LenetRandom",
    "ResNet-20 learning-rate rewinding": "ResnetLrr",
    "ResNet-20 rewind 0": "ResnetRewindZero",
    "ResNet-20 rewind 1000": "ResnetRewindThousand",
    "VGG-16 learning-rate rewinding": "VggLrr",
    "VGG-16 rewind 0": "VggRewindZero",
    "VGG-16 rewind 1000": "VggRewindThousand",
}
COUNT_WORD = {10: "Ten", 15: "Fifteen", 20: "Twenty", 25: "TwentyFive", 30: "Thirty",
              40: "Forty", 50: "Fifty"}


def _word(table: dict, key, what: str) -> str:
    if key not in table:
        raise ValueError(f"no macro word for {what} {key!r}; add it to the emitter")
    return table[key]


def budget_macros(results: Path) -> dict[str, str]:
    """Robustness to the sampling budget (K, n, T), prefixed ``Budget``.

    Per group and number of matched draws K, ``\\Budget<Group>K<Count>...``: the share of
    significant rows still significant on a subsample (mean and worst row), the agreement of the
    decision, the ratio of the subsampled wiring term's spread to Corollary 1, and the share that
    keeps the sign of the placement term. Per number of null draws n, ``\\Budget<Group>N<Count>...``:
    the median change in the wiring term and the reported statistic, and the share of wiring
    terms within two standard errors of zero. Per kind of support (``Lenet``, ``Connectome``) and
    number of rewired supports T, ``\\BudgetSupports<Kind>T<Count>...``: the worst row's share of
    subsamples whose bound on z* is finite, keeps its sign, and lies beyond the wiring term.
    """
    path = results / "budget_robustness.json"
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    m = {"BudgetSubsamples": str(d["subsamples"])}
    for group, b in d["budget"].items():
        p = "Budget" + _word(BUDGET_GROUP_WORD, group, "budget group")
        m[p + "Rows"] = str(b["rows"])
        m[p + "KFull"] = str(b["K_full"])
        m[p + "NFull"] = str(b["n_full"])
        m[p + "SigFull"] = str(b["significant_at_full"])
        for k, v in b["by_K"].items():
            q = p + "K" + _word(COUNT_WORD, int(k), "budget")
            m[q + "SigKept"] = _pct(v["significant_rows_kept_mean"], 1)
            m[q + "SigKeptMin"] = _pct(v["significant_rows_kept_min"], 0)
            m[q + "Agree"] = _pct(v["decision_agreement_mean"], 1)
            m[q + "CorRatio"] = _num(v["z_wiring_sd_over_corollary1_median"], 2, signed=False)
            m[q + "DeltaSignKept"] = _pct(v["delta_omega_sign_kept_mean"], 1)
        for n, v in b["by_n"].items():
            q = p + "N" + _word(COUNT_WORD, int(n), "budget")
            m[q + "WiringChange"] = _num(v["median_abs_change_z_wiring"], 2, signed=False)
            m[q + "NaiveChange"] = _num(v["median_abs_change_z_naive"], 2, signed=False)
            m[q + "WithinTwoSe"] = _pct(v["share_with_wiring_within_2se_mean"], 0)
    for kind, word in (("lenet", "Lenet"), ("connectome", "Connectome")):
        rows = [v for k, v in d.get("supports", {}).items() if k.startswith(kind + " ")]
        if not rows:
            continue
        p = "BudgetSupports" + word
        m[p + "Rows"] = str(len(rows))
        m[p + "TFull"] = str(rows[0]["T_full"])
        for t in sorted({int(t) for r in rows for t in r["by_T"]}):
            vs = [r["by_T"][str(t)] for r in rows if str(t) in r["by_T"]]
            q = p + "T" + _word(COUNT_WORD, t, "number of supports")
            m[q + "FiniteMin"] = _pct(min(v["finite_share"] for v in vs), 0)
            m[q + "SameSignMin"] = _pct(min(v["same_sign_share"] for v in vs), 0)
            m[q + "BeyondWiringMin"] = _pct(min(v["beyond_wiring_share"] for v in vs), 0)
    return m


#: Words for the settings of ``results/sign_retention.json``.
SIGN_SETTING_WORD = {
    "LeNet-300-100, rewind to initialization": "Lenet",
    "ResNet-20, learning-rate rewinding": "ResnetLrr",
    "ResNet-20, rewind to iteration 0": "ResnetRewindZero",
    "ResNet-20, rewind to iteration 1000": "ResnetRewindThousand",
    "VGG-16, learning-rate rewinding": "VggLrr",
    "VGG-16, rewind to iteration 0": "VggRewindZero",
    "VGG-16, rewind to iteration 1000": "VggRewindThousand",
}


def _span(values, fmt) -> str:
    """``"a to b"`` over the values, or a single value when both ends print the same."""
    lo, hi = fmt(min(values)), fmt(max(values))
    return lo if lo == hi else f"{lo} to {hi}"


#: Layers at least this wide (fan-in) hold most of what VGG-16 keeps; ResNet-20 has none.
MECH_WIDE_FAN_IN = 2304


def _mechanism(results: Path) -> dict | None:
    path = results / "sign_mechanism.json"
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    if "weights" not in d or "transplant" not in d:
        return None
    return d


def mechanism_macros(results: Path) -> dict[str, str]:
    """Signs and magnitudes at iteration 1000 (``results/sign_mechanism.json``), prefixed ``Mech``: how far
    the kept weights have moved from their initial values on each network, and what ResNet-20's masks score
    with the iteration-1000 signs and the initial magnitudes."""
    d = _mechanism(results)
    if d is None:
        return {}
    m: dict[str, str] = {}
    two = lambda x: f"{x:.2f}"  # noqa: E731
    pct = lambda x: f"{100 * x:.0f}\\%"  # noqa: E731
    for net, word in (("ResNet-20", "Resnet"), ("VGG-16", "Vgg")):
        rows = [v for k, v in d["weights"].items() if k.startswith(net + " ")]
        p = "Mech" + word
        m[p + "Seeds"] = str(len(rows))
        m[p + "Change"] = _span([r["change"] for r in rows], two)
        m[p + "Signs"] = _span([r["signs_changed"] for r in rows], pct)
        m[p + "Corr"] = _span([r["magnitude_correlation"] for r in rows], two)
        m[p + "PoolInit"] = _span([r["magnitude_over_pool_0"] for r in rows], two)
        m[p + "Pool"] = _span([r["magnitude_over_pool_1000"] for r in rows], two)
        m[p + "MaxFanIn"] = str(max(layer["fan_in"] for r in rows for layer in r["layers"]))
        wide = [[layer for layer in r["layers"] if layer["fan_in"] >= MECH_WIDE_FAN_IN] for r in rows]
        if all(wide):
            m[p + "WideShare"] = _span([sum(x["kept"] for x in w) / r["kept"] for w, r in zip(wide, rows)], pct)
            m[p + "WideChange"] = _span([x["change"] for w in wide for x in w], two)
            fans = sorted({x["fan_in"] for w in wide for x in w})
            m[p + "WideFanIns"] = " or ".join(", ".join(str(f) for f in fans).rsplit(", ", 1))
        m[p + "FanInMatchChange"] = _span([x["change"] for r in rows for x in r["layers"]
                                           if x["fan_in"] == 576 and x["kept"]], two)
    m["MechMatchFanIn"] = "576"
    hyb = sorted((r for r in d["transplant"] if r["mode"] == "transplant"), key=lambda r: r["seed"])
    drops = [100 * (r["stored"]["real"] - r["accuracy"]) for r in hyb]
    gaps = [abs(100 * (r["accuracy"] - r["stored"]["sign_rule_mean"])) for r in hyb]
    m["MechTransplantSeeds"] = str(len(hyb))
    m["MechTransplantDropLow"] = f"{min(drops):.1f}"
    m["MechTransplantDropHigh"] = f"{max(drops):.1f}"
    m["MechTransplantGapSign"] = f"{max(gaps):.1f}"
    return m


def render_mechanism_table(results: Path) -> str:
    """The table of signs and magnitudes at iteration 1000, or an empty string without its results file."""
    d = _mechanism(results)
    if d is None:
        return ""
    two = lambda x: f"{x:.2f}"  # noqa: E731
    pct = lambda x: f"{100 * x:.0f}\\%"  # noqa: E731

    def title(text):
        return [r"\par\medskip", r"\parbox{\linewidth}{\centering " + text + r"}\par\smallskip"]

    out = [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{\rev{Signs and magnitudes at iteration 1000, IMP at 95\% sparsity. (a) The weights each mask "
        r"keeps, compared with their initial values, as ranges over seeds 0 to 2: their change relative to the "
        r"initial norm, the share whose sign changed, the correlation of their magnitudes with the initial "
        r"magnitudes, and their mean magnitude over the mean magnitude of the same layer and sign class, the "
        r"weights the sign rule re-deals them from (at initialization in parentheses). VGG-16's weights at "
        r"iteration 1000 are rebuilt from the training configuration, since its archives hold only the masks. "
        r"(b) Test accuracy (\%) of ResNet-20's masks trained with each kept weight's sign from iteration 1000 "
        r"and its magnitude from initialization, next to the real mask and the means of the sign-rule and "
        r"matched draws. Generated from the results files.}}",
        r"\label{tab:app-sign-mechanism}",
        r"\tablesize",
        *title("(a) Kept weights at iteration 1000"),
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"network & change & signs changed & magnitude correlation & magnitude over pool \\",
        r"\midrule",
    ]
    for net in ("ResNet-20", "VGG-16"):
        rows = [v for k, v in d["weights"].items() if k.startswith(net + " ")]
        out.append(f"{net} & {_span([r['change'] for r in rows], two)} & "
                   f"{_span([r['signs_changed'] for r in rows], pct)} & "
                   f"{_span([r['magnitude_correlation'] for r in rows], two)} & "
                   f"{_span([r['magnitude_over_pool_1000'] for r in rows], two)} "
                   f"({_span([r['magnitude_over_pool_0'] for r in rows], two)}) \\\\")
    out += [r"\bottomrule", r"\end{tabular}", *title("(b) ResNet-20, test accuracy (\\%)"),
            r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
            r"seed & real mask & signs at 1000, initial magnitudes & sign-rule mean & matched mean \\",
            r"\midrule"]
    for r in sorted((r for r in d["transplant"] if r["mode"] == "transplant"), key=lambda r: r["seed"]):
        s = r["stored"]
        out.append(f"{r['seed']} & {100 * s['real']:.2f} & {100 * r['accuracy']:.2f} & "
                   f"{100 * s['sign_rule_mean']:.2f} & {100 * s['matched_mean']:.2f} \\\\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def sign_macros(results: Path) -> dict[str, str]:
    """How much of the gap between the real ticket and its matched draws the signs keep,
    prefixed ``Sign``: per setting and sparsity (``\\Sign<Setting><Sparsity>...``) and per setting
    over every sparsity (``\\Sign<Setting>All...``), the range of the retained share and of the
    gap in accuracy points, and the number of rows."""
    path = results / "sign_retention.json"
    if not path.exists():
        return {}
    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    m: dict[str, str] = {}
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        word = _word(SIGN_SETTING_WORD, r["setting"], "sign-retention setting")
        groups.setdefault((word, SPARSITY_WORD[round(r["sparsity"], 2)]), []).append(r)
        groups.setdefault((word, "All"), []).append(r)
    for (word, sp), rs in sorted(groups.items()):
        p = f"Sign{word}{sp}"
        m[p + "Rows"] = str(len(rs))
        m[p + "RetainedLow"] = _pct(min(r["retained_by_signs"] for r in rs), 0)
        m[p + "RetainedHigh"] = _pct(max(r["retained_by_signs"] for r in rs), 0)
        m[p + "GapLow"] = _num(min(r["gap_points"] for r in rs), 2, signed=False)
        m[p + "GapHigh"] = _num(max(r["gap_points"] for r in rs), 2, signed=False)
    return m


COHORT_TASK_WORD = {"narma": "Narma", "mc": "Mc"}
COHORT_FAMILY_WORD = {"degree_preserving": "Degree", "annealed": "Annealed"}


def _cohort_rows(results: Path, task: str) -> tuple[dict, list[dict]]:
    path = results / f"connectome_variance_cohort100_{task}.json"
    if not path.exists():
        return {}, []
    con = json.loads(path.read_text(encoding="utf-8"))
    return con, con.get("graphs", [])


def cohort_macros(results: Path) -> dict[str, str]:
    """The 100-graph connectome cohort, per task and family, prefixed ``CaseCCohort``.

    Computed from the per-graph rows rather than the file's family summaries, so a partial file
    gives correct numbers for the graphs it holds (``...NGraphs`` says how many). These names are
    distinct from the five-graph macros (``\\CaseCDegree...``, ``\\CaseCVal...``).
    """
    m: dict[str, str] = {}
    for task, tword in COHORT_TASK_WORD.items():
        con, rows_all = _cohort_rows(results, task)
        if not rows_all:
            continue
        p0 = "CaseCCohort" + tword
        args_used = con.get("provenance", {}).get("args", {})
        for key, macro in (("n_nulls", "NNulls"), ("n_draws", "NDraws"),
                           ("n_topologies", "Topologies"), ("variance_draws", "VarianceDraws")):
            if key in args_used:
                m[p0 + macro] = str(args_used[key])
        for fam, fword in COHORT_FAMILY_WORD.items():
            rows = [r for r in rows_all if r["family"] == fam]
            if not rows:
                continue
            p = p0 + fword
            naive = np.array([r["z_naive"] for r in rows])
            wiring = np.array([r["z_wiring"] for r in rows])
            share = np.array([r["placement_share_of_variance"] for r in rows])
            m[p + "NGraphs"] = str(len(rows))
            m[p + "Naive"] = _num(naive.mean())
            m[p + "Wiring"] = _num(wiring.mean())
            m[p + "Delta"] = _num(naive.mean() - wiring.mean())
            m[p + "NaiveLow"], m[p + "NaiveHigh"] = _num(naive.min()), _num(naive.max())
            m[p + "WiringLow"], m[p + "WiringHigh"] = _num(wiring.min()), _num(wiring.max())
            for key, macro in (("p_placement", "SigGraphs"), ("p_wiring", "WiringSigGraphs")):
                if all(key in r for r in rows):
                    m[p + macro] = str(sum(r[key] < 0.05 for r in rows))
            m[p + "PlacementShare"] = _pct(share.mean(), 1)
            m[p + "PlacementShareLow"] = _pct(share.min(), 1)
            m[p + "PlacementShareHigh"] = _pct(share.max(), 1)
            bounded = [r["z_star_conservative"] for r in rows
                       if r["z_star_conservative"] is not None]
            if bounded:
                m[p + "ZStarLower"] = _num(float(np.mean(bounded)))
            m[p + "Floored"] = str(sum(bool(r["hit_floor"]) for r in rows))
            m[p + "BoundUndefined"] = str(len(rows) - len(bounded))
    return m


def _spearman(x, y) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def search_macros(results: Path) -> dict[str, str]:
    """The design searches on the 100-graph cohort, per task, prefixed ``CaseCSearch``.

    Per lever (``Placement``, ``Wiring``): the mean gain on the search's own seeds and on
    held-out seeds, the held-out gain relative to the observed score and, when the cohort file
    for the same task exists, in units of the degree-preserving null SD, and how many searches
    gained on held-out seeds. Paired by graph and search seed: how often the placement search
    gained more. When at least ten graphs have both, the rank correlation across graphs between
    the placement share of the null variance and the placement search's advantage
    (``...ShareRho``), which tests whether the variance split predicts the better lever.
    """
    m: dict[str, str] = {}
    for task, tword in COHORT_TASK_WORD.items():
        path = results / f"placement_search_cohort100_{task}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        if not rows:
            continue
        _, cohort = _cohort_rows(results, task)
        sigma = {r["graph"]: r["sigma_total"] for r in cohort
                 if r["family"] == "degree_preserving"}
        share = {r["graph"]: r["placement_share_of_variance"] for r in cohort
                 if r["family"] == "degree_preserving"}
        p0 = "CaseCSearch" + tword
        m[p0 + "Budget"] = str(rows[0]["budget"])
        m[p0 + "NGraphs"] = str(len({r["graph"] for r in rows}))
        m[p0 + "NSeeds"] = str(len({r["search_seed"] for r in rows}))
        in_sd = all(r["graph"] in sigma for r in rows)
        for lever, lword in (("placement", "Placement"), ("wiring", "Wiring")):
            rs = [r for r in rows if r["lever"] == lever]
            if not rs:
                continue
            q = p0 + lword
            m[q + "Searches"] = str(len(rs))
            m[q + "Gain"] = _num(float(np.mean([r["gain"] for r in rs])), 4)
            m[q + "HeldOutGain"] = _num(float(np.mean([r["held_out_gain"] for r in rs])), 4)
            m[q + "HeldOutRel"] = _pct(float(np.mean(
                [r["held_out_gain"] / abs(r["held_out_observed"]) for r in rs])), 1, signed=True)
            m[q + "HeldOutPositive"] = str(sum(r["held_out_gain"] > 0 for r in rs))
            m[q + "Changed"] = _pct(float(np.mean([r["changed_fraction"] for r in rs])), 0)
            if in_sd:
                m[q + "HeldOutGainSd"] = _num(float(np.mean(
                    [r["held_out_gain"] / sigma[r["graph"]] for r in rs])))
        pairs: dict[tuple, dict[str, dict]] = {}
        for r in rows:
            pairs.setdefault((r["graph"], r["search_seed"]), {})[r["lever"]] = r
        both = [(g, v) for (g, _), v in pairs.items() if len(v) == 2]
        if both:
            diffs = [v["placement"]["held_out_gain"] - v["wiring"]["held_out_gain"] for _, v in both]
            m[p0 + "Pairs"] = str(len(both))
            m[p0 + "PlacementLarger"] = str(sum(d > 0 for d in diffs))
            if in_sd:
                m[p0 + "DiffSd"] = _num(float(np.mean(
                    [d / sigma[g] for (g, _), d in zip(both, diffs)])))
            per_graph: dict[str, list[float]] = {}
            for (g, _), d in zip(both, diffs):
                per_graph.setdefault(g, []).append(d / sigma[g] if in_sd else d)
            graphs = sorted(g for g in per_graph if g in share)
            if len(graphs) >= 10:
                m[p0 + "ShareRho"] = _num(_spearman([share[g] for g in graphs],
                                                    [np.mean(per_graph[g]) for g in graphs]))
                m[p0 + "ShareLow"] = _pct(min(share[g] for g in graphs), 1)
                m[p0 + "ShareHigh"] = _pct(max(share[g] for g in graphs), 1)
    return m


HEADER = r"""% Generated by scripts/emit_tex_numbers.py. Do not edit.
%
% Every number the paper reports is defined here, computed from the results files, so that no
% number in the text is typed by hand.
%
% Regenerate:  python scripts/emit_tex_numbers.py
"""


def render(macros: dict[str, str]) -> str:
    lines = [HEADER]
    for name in sorted(macros):
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    return "\n".join(lines) + "\n"


TABLES_HEADER = r"""% Generated by scripts/emit_tex_numbers.py. Do not edit.
%
% Appendix tables built from the results files. Captions are set in the emitter, not here.
%
% Regenerate:  python scripts/emit_tex_numbers.py
"""

METHOD_ORDER = ["random", "magnitude", "snip", "grasp", "synflow", "imp"]
METHOD_LABEL = {"random": "random", "magnitude": "magnitude", "snip": "SNIP", "grasp": "GraSP",
                "synflow": "SynFlow", "imp": "IMP"}
SPARSITIES = (0.90, 0.95, 0.98, 0.99)


def _load_seeds(results: Path) -> dict[int, list[dict]]:
    seeds = {0: json.loads((results / "pruning_case_a.json").read_text(encoding="utf-8"))["cells"]}
    for seed in (1, 2):
        path = results / f"pruning_case_a_seed{seed}.json"
        if path.exists():
            seeds[seed] = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return seeds


def _cell(cells, method, sp, family, score):
    for c in cells:
        if (c["method"] == method and abs(c["sparsity"] - sp) < 1e-9 and c["family"] == family
                and c["score"] == score and "p_placement" in c):
            return c
    return None


def _grid_tables(seeds: dict[int, list[dict]], sparsities, title: str, label: str,
                 mark: bool = False) -> list[str]:
    """One table per readout: every cell of a LeNet grid, exactly paired family, one block of
    columns per initialization seed."""
    seed_ids = sorted(seeds)
    out: list[str] = []
    for score, word in (("accuracy", "accuracy"), ("loss", "test cross-entropy")):
        out += [
            r"\begin{table}[p]",
            r"\centering",
            _caption(title + ", every cell, exactly paired family, " + word
                     + r" readout, one block per seed. Columns within a block: $\znaive$, "
                     + r"$\zwiring$, $\dw$, $\pplacement$. Generated from the results files.", mark),
            r"\label{" + label + "-" + score + "}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabular}{l" + "rrrr" * len(seed_ids) + "}",
            r"\toprule",
            "cell & " + " & ".join(r"\multicolumn{4}{c}{seed " + str(sd) + "}" for sd in seed_ids)
            + r" \\",
            " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * i, 5 + 4 * i) for i in range(len(seed_ids))),
            " & " + " & ".join(r"$\znaive$ & $\zwiring$ & $\dw$ & $p$" for _ in seed_ids) + r" \\",
            r"\midrule",
        ]
        for m in METHOD_ORDER:
            for sp in sparsities:
                row = [f"{METHOD_LABEL[m]} @ {round(sp * 100)}\\%"]
                for sd in seed_ids:
                    c = _cell(seeds[sd], m, sp, "exact", score)
                    row += (["--"] * 4 if c is None else
                            [_num(c["z_naive"]), _num(c["z_wiring"]), _num(c["delta_omega"]), _p(c)])
                out.append(" & ".join(row) + r" \\")
            if m != METHOD_ORDER[-1]:
                out.append(r"\addlinespace")
        out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return out


#: Rows of the table of robustness to the number of draws, by group of
#: ``results/budget_robustness.json``, in the order the table lists them: the network heading the
#: row sits under, and the row's own label.
DRAWS_GROUP_LABEL = {
    "LeNet IMP 95-99%": ("LeNet-300-100, MNIST", r"IMP @ 95 to 99\%"),
    "LeNet IMP 90%": ("LeNet-300-100, MNIST", r"IMP @ 90\%"),
    "LeNet initialization-time methods": ("LeNet-300-100, MNIST", r"initialization-time methods @ 90 to 99\%"),
    "LeNet random (control)": ("LeNet-300-100, MNIST", r"random pruning @ 90 to 99\%"),
    "ResNet-20 rewind 0": ("ResNet-20, CIFAR-10", "rewound to initialization"),
    "ResNet-20 rewind 1000": ("ResNet-20, CIFAR-10", "rewound to iteration 1000"),
    "ResNet-20 learning-rate rewinding": ("ResNet-20, CIFAR-10", "learning-rate rewinding"),
    "VGG-16 rewind 1000": ("VGG-16, CIFAR-10", "rewound to iteration 1000"),
    "VGG-16 learning-rate rewinding": ("VGG-16, CIFAR-10", "learning-rate rewinding"),
}
#: Budgets shown in the table: every number of matched draws, null draws and rewired topologies that
#: ``scripts/budget_robustness.py`` recomputes. A group whose full budget is not larger gets a dash.
DRAWS_K = (10, 20, 30, 40)
DRAWS_N = (10, 20, 25, 30, 50)
DRAWS_T = (10, 15, 20, 25, 30)


def _cases(b, network):
    """Significant cases over cases of a group of the draws table. On LeNet-300-100 the budget rows hold
    both null families, which share the placement test, so every case appears twice with the same
    p-value; counted once here."""
    families = 2 if network.startswith("LeNet") else 1
    sig, rows = b["significant_at_full"], b["rows"]
    if sig % families or rows % families:
        raise ValueError(f"budget rows of {network} do not split into {families} families: {sig}/{rows}")
    return f"{sig // families}/{rows // families}"


def _draws_rows(d, cells):
    """Table rows, one per budget group in the order of ``DRAWS_GROUP_LABEL``, with a heading row for
    each network. ``cells(b, network)`` gives a group's cells after its label."""
    out, heading = [], None
    for group, (network, label) in DRAWS_GROUP_LABEL.items():
        b = d["budget"].get(group)
        if b is None:
            continue
        row = cells(b, network)
        if network != heading:
            if heading is not None:
                out.append(r"\addlinespace")
            out.append(r"\multicolumn{" + str(len(row) + 1) + r"}{@{}l}{\emph{" + network + r"}} \\")
            heading = network
        out.append(" & ".join([label, *row]) + r" \\")
    return out


def _support_groups(d):
    """The entries of the support study grouped by structure: the pruning cells of LeNet-300-100 (both
    families and readouts) and the connectomes (both families), each with its row label."""
    groups = {}
    for lab, row in d.get("supports", {}).items():
        kind = lab.split()[0]
        if kind not in ("lenet", "connectome"):
            raise KeyError(f"no table label for support entry {lab!r}")
        groups.setdefault(kind, []).append((lab, row))
    out = []
    if "lenet" in groups:
        cells = {lab.split()[1] for lab, _ in groups["lenet"]}
        out.append((f"LeNet-300-100, {len(cells)} pruning cells", groups["lenet"]))
    if "connectome" in groups:
        graphs = {lab.split()[1] for lab, _ in groups["connectome"]}
        out.append((f"connectomes, {len(graphs)} graphs", groups["connectome"]))
    return out


def render_draws_table(results: Path) -> str:
    """The appendix table of robustness to the number of draws, from
    ``results/budget_robustness.json``, or an empty string when the file is absent. Panel (a), fewer
    matched draws K: per group, the cases the placement test rejects with all draws, the mean share of
    those still rejected at each K, and the range over K of the spread of the wiring term over its
    standard error from Corollary 1. Panel (b), fewer null draws n: the median change in the wiring term
    and in the reported statistic, and the share of wiring terms within two standard errors of zero,
    at each n. Panel (c), fewer rewired topologies T: how often the bound on z* keeps its sign, lies
    beyond the wiring term, and is finite. Every budget the results file holds is shown."""
    path = results / "budget_robustness.json"
    if not path.exists():
        return ""
    d = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(d["budget"]) - set(DRAWS_GROUP_LABEL)
    if unknown:
        raise KeyError(f"no table label for budget groups {sorted(unknown)}")
    nets = {"LeNet": "LeNet-300-100", "ResNet-20": "CIFAR-10", "VGG-16": "CIFAR-10"}
    full = {}
    for group, b in d["budget"].items():
        full.setdefault(nets[group.split()[0]], set()).add((b["K_full"], b["n_full"]))
    if any(len(v) != 1 for v in full.values()):
        raise ValueError(f"groups of one dataset use different numbers of draws: {full}")
    full_text = ", ".join(f"$K={k}$ and $n={n}$ on {net}" for net, ((k, n),) in full.items())
    supports = _support_groups(d)
    t_parts = []
    for label, rows in supports:
        t_full = {row["T_full"] for _, row in rows}
        if len(t_full) != 1:
            raise ValueError(f"entries of {label} use different numbers of rewired topologies: {t_full}")
        where = "LeNet-300-100" if label.startswith("LeNet") else "the connectomes"
        t_parts.append(f"$T={t_full.pop()}$ on {where}")
    t_text = ("; rewired topologies: " + " and ".join(t_parts)) if supports else ""

    def kept(b, network):
        cells = [_pct(b["by_K"][str(k)]["significant_rows_kept_mean"], 1) if str(k) in b["by_K"] else "--"
                 for k in DRAWS_K]
        ratios = [b["by_K"][str(k)]["z_wiring_sd_over_corollary1_median"] for k in DRAWS_K
                  if str(k) in b["by_K"]]
        ratios = [r for r in ratios if r is not None]
        ratio = (f"{_num(min(ratios), 2, signed=False)}--{_num(max(ratios), 2, signed=False)}"
                 if ratios else "--")
        return [_cases(b, network), *cells, ratio]

    def change(b, network):
        return [f"{_num(b['by_n'][str(n)]['median_abs_change_z_wiring'], 2, signed=False)} / "
                f"{_num(b['by_n'][str(n)]['median_abs_change_z_naive'], 2, signed=False)}"
                if str(n) in b["by_n"] else "--" for n in DRAWS_N]

    def within(b, network):
        return [_pct(b["by_n"][str(n)]["share_with_wiring_within_2se_mean"], 0) if str(n) in b["by_n"] else "--"
                for n in DRAWS_N]

    nk, nn, nt = len(DRAWS_K), len(DRAWS_N), len(DRAWS_T)

    def title(text):
        # a panel title as its own line above the panel, so it cannot widen the panel's columns
        return [r"\par\medskip", r"\parbox{\linewidth}{\centering " + text + r"}\par\smallskip"]

    out = [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{\rev{Robustness to the number of draws, recomputed from the stored scores on "
        + f"{d['subsamples']} random subsets of the matched draws (a), the null draws (b), or the rewired "
        + r"topologies (c), drawn without replacement (all draws: " + f"{full_text}{t_text}). "
        + r"``sig.'' counts the cases in which the placement test rejects with all draws, each case once "
        + r"over the two null families. A dash marks a budget not smaller than the full one, or a group with "
        + r"no significant case. Generated from "
        + r"the results files.}}",
        r"\label{tab:app-draws}",
        r"\tablesize",
        r"\setlength{\tabcolsep}{4pt}",
        *title(r"(a) Fewer matched draws: the mean share of the significant cases that still reject (none "
               r"can at $K=10$, where the smallest p-value is $1/11$), and the range over $K$ of the median "
               r"ratio of the spread of $\zwiring$ to its standard error from "
               r"Corollary~\ref{cor:samplecomplexity}."),
        r"\begin{tabular}{@{}lr" + "r" * nk + "r@{}}",
        r"\toprule",
        "group & sig. & " + " & ".join(f"$K={k}$" for k in DRAWS_K) + r" & ratio \\",
        r"\midrule",
        *_draws_rows(d, kept),
        r"\bottomrule",
        r"\end{tabular}",
        *title(r"(b) Fewer null draws: the median absolute change in $\zwiring$ / in $\znaive$ (top), and "
               r"the mean share of wiring terms within two standard errors of zero (bottom)."),
        r"\begin{tabular}{@{}l" + "r" * nn + "@{}}",
        r"\toprule",
        "group & " + " & ".join(f"$n={n}$" for n in DRAWS_N) + r" \\",
        r"\midrule",
        *_draws_rows(d, change),
        r"\midrule",
        *_draws_rows(d, within),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    if supports:
        out += [
            *title(r"(c) Fewer rewired topologies: over the entries of each group (both null families, and "
                   r"both readouts on LeNet-300-100), the smallest share of subsets in which the bound on "
                   r"$\zstar$ keeps its sign and in which it lies beyond the wiring term, among the subsets "
                   r"where it is finite, and the mean share of subsets where it is finite."),
            r"\begin{tabular}{@{}ll" + "r" * nt + "@{}}",
            r"\toprule",
            "group & & " + " & ".join(f"$T={t}$" for t in DRAWS_T) + r" \\",
            r"\midrule",
        ]
        for label, rows in supports:
            def stat(key, agg):
                vals = []
                for t in DRAWS_T:
                    got = [row["by_T"][str(t)][key] for _, row in rows
                           if str(t) in row["by_T"] and row["by_T"][str(t)][key] is not None]
                    vals.append(_pct(agg(got), 0) if got else "--")
                return vals
            out.append(" & ".join([label, "keeps its sign", *stat("same_sign_share", min)]) + r" \\")
            out.append(" & ".join(["", "beyond the wiring term", *stat("beyond_wiring_share", min)]) + r" \\")
            out.append(" & ".join(["", "finite", *stat("finite_share", lambda v: sum(v) / len(v))]) + r" \\")
        out += [r"\bottomrule", r"\end{tabular}"]
    out += [r"\end{table}"]
    return "\n".join(out) + "\n"


def render_tables(results: Path | None = None) -> str:
    """The appendix tables as LaTeX: the full grid per readout and seed, and family agreement."""
    results = results or (REPO / "results")
    seeds = _load_seeds(results)
    seed_ids = sorted(seeds)
    out = [TABLES_HEADER]
    out += _grid_tables(seeds, SPARSITIES, r"Case A at 90 to 99\% sparsity", "tab:app-grid")

    out += [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{The two pruning families agree. For every cell at 90 to 99\% sparsity, the largest absolute difference "
        + r"between the exactly paired family and the literal family, over "
        + r"both readouts and every seed, in $\znaive$ and in $\dw$. Generated from the results files.}",
        r"\label{tab:app-families}",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"cell & $\max |\delta \znaive|$ & $\max |\delta \dw|$ \\",
        r"\midrule",
    ]
    for m in METHOD_ORDER:
        for sp in SPARSITIES:
            dn, dd = 0.0, 0.0
            for sd in seed_ids:
                for score in ("accuracy", "loss"):
                    a, b = _cell(seeds[sd], m, sp, "exact", score), _cell(seeds[sd], m, sp, "literal", score)
                    if a is None or b is None:
                        continue
                    dn = max(dn, abs(a["z_naive"] - b["z_naive"]))
                    dd = max(dd, abs(a["delta_omega"] - b["delta_omega"]))
            out.append(f"{METHOD_LABEL[m]} @ {round(sp * 100)}\\% & {dn:.2f} & {dd:.2f} \\\\")
        if m != METHOD_ORDER[-1]:
            out.append(r"\addlinespace")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    cifar = render_cifar_table(results)
    if cifar:
        out += ["", cifar.rstrip("\n")]
    draws = render_draws_table(results)
    if draws:
        out += ["", draws.rstrip("\n")]
    # The moderate-sparsity, VGG-16 and sign-mechanism tables follow, in the order the appendix
    # numbers them.
    moderate = load_moderate(results)
    if moderate:
        out += [""] + _grid_tables(moderate, MODERATE_SPARSITIES, r"Case A at 50, 70 and 80\% sparsity",
                                   "tab:app-moderate", mark=True)
    vgg = render_cifar_table(results, VGG_GLOB, "VGG-16/CIFAR-10", "tab:app-vgg-cells", min_cells=1, mark=True)
    if vgg:
        out += ["", vgg.rstrip("\n")]
    mechanism = render_mechanism_table(results)
    if mechanism:
        out += ["", mechanism.rstrip("\n")]
    text = "\n".join(out) + "\n"
    return text if MARK_REVISION else _strip_rev(text)


#: Whether the generated tables carry the ``\rev{}`` highlighting of revised text.
MARK_REVISION = False


def _strip_rev(text: str) -> str:
    """``text`` with every ``\\rev{...}`` wrapper replaced by its argument."""
    out, i = [], 0
    while True:
        j = text.find("\\rev{", i)
        if j < 0:
            return "".join(out) + text[i:]
        out.append(text[i:j])
        k = start = j + len("\\rev{")
        depth = 1
        while depth:
            c = text[k]
            if c == "\\":
                k += 2
                continue
            depth += (c == "{") - (c == "}")
            k += 1
        out.append(_strip_rev(text[start:k - 1]))
        i = k


CIFAR100_TABLES_HEADER = r"""% Generated by scripts/emit_tex_numbers.py. Do not edit.
%
% Tables of every ResNet-20/CIFAR-100 cell in the results files. The paper reports no
% CIFAR-100 cell and does not input this file.
%
% Regenerate:  python scripts/emit_tex_numbers.py
"""


def render_cifar100_tables(results: Path | None = None) -> str:
    """Tables of every ResNet-20/CIFAR-100 cell in the results files, which the paper does not show.
    The moderate-sparsity grid and the VGG-16 cells are in ``render_tables``."""
    results = results or (REPO / "results")
    out = [CIFAR100_TABLES_HEADER]
    table = render_cifar_table(results, CIFAR100_GLOB, "ResNet-20/CIFAR-100", "tab:app-cifar100-cells",
                               min_cells=1)
    if table:
        out += [table.rstrip("\n"), ""]
    return "\n".join(out).rstrip("\n") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="print a summary, write nothing")
    ap.add_argument("--out", default=str(REPO / "paper" / "generated_numbers.tex"))
    ap.add_argument("--tables-out", default=str(REPO / "paper" / "generated_tables.tex"))
    ap.add_argument("--cifar100-tables-out",
                    default=str(REPO / "paper" / "generated_tables_cifar100.tex"))
    args = ap.parse_args()

    macros = build_macros()
    print(f"{len(macros)} macros built from results/")
    for probe in ("CaseARunsGrid", "CaseARunsSign", "CaseARunsVariance", "CaseARunsTotal",
                  "CaseASecondsPerRun", "CaseAControlMaxDelta", "CaseASigCells",
                  "CaseAImpShareLow", "CaseAImpShareHigh", "CaseAImpMagMax",
                  "CaseCValDegreeNaive", "CaseCValDegreePaperNaive"):
        if probe in macros:
            print(f"  \\{probe:28s} {macros[probe]}")

    if args.check:
        return 0

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(macros), encoding="utf-8")
    print(f"wrote {out.relative_to(REPO)}")
    tables = Path(args.tables_out)
    tables.write_text(render_tables(), encoding="utf-8")
    print(f"wrote {tables.relative_to(REPO)}")
    cifar100 = Path(args.cifar100_tables_out)
    cifar100.write_text(render_cifar100_tables(), encoding="utf-8")
    print(f"wrote {cifar100.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
