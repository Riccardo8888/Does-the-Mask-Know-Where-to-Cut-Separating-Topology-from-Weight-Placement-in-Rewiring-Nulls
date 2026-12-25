# nullsplit: separating topology from weight placement in rewiring nulls

Code and data for the paper *Does the Mask Know Where to Cut? Separating Topology from Weight
Placement in Rewiring Nulls*, ICLR 2027.

A rewiring null model changes two things at once in a weighted network: which nodes are
connected, and which connection carries which weight. The package applies the null's own weight
rule to the observed topology (the matched draws) and uses the result to

- split the reported statistic exactly into a wiring term and a placement term,
- test the placement term with an exact finite-sample test,
- split the null variance into rewiring and placement components, with a bound on the statistic
  once placement is removed from both, and
- split the placement term further by sign and magnitude.

```
z_naive = [ s_bar(A) - mu ] / sigma  +  [ s(A) - s_bar(A) ] / sigma
          \______ z_wiring ______/      \____ delta_omega ____/
```

Here `s(A)` is the score of the observed structure, `mu` and `sigma` are the mean and standard
deviation of the null scores, and `s_bar(A)` is the mean score of the observed topology over the
null's weight rule.

## Contents

```
nullsplit/            the package
  core.py             decompose(): the numerator decomposition and the tests
  variance.py         decompose_variance(): the variance split and the bound on z_star
  stats.py            permutation p-values, required number of matched draws
  graphs.py           null families for weighted graphs (degree-preserving, annealed, ...)
  masks.py            null families for pruning masks (the rearranging ablation, exactly paired)
  pruning.py          training and scoring of pruned networks (LeNet-300-100, ResNet-20, VGG-16)
  provenance.py       path handling for the provenance stored in results files
reservoirs/           the echo-state reservoir and the two scores of case study B
  connectome.py       ConnectomeReservoir: a leaky echo-state reservoir on a weighted adjacency
  tasks.py            score_narma_adjacency (NARMA-10) and score_mc_adjacency (memory capacity)
scripts/
  run_pruning_case.py         driver for case study A (every network)
  cifar_cell.sh, .ps1         one CIFAR cell (ResNet-20 or VGG-16) with the settings of the paper
  validate_against_paper.py   case study B on the five graphs, numerator and placement test
  connectome_variance.py      case study B, numerator, placement test and variance split
  placement_search.py         case study B, search over weight placement against search over wiring
  budget_robustness.py        how the results depend on the numbers of draws (K, n, T)
  sign_retention.py           how much of each ticket's advantage the signs alone keep
  sign_mechanism.py           the weights each mask keeps at iteration 1000 against their initial
                              values, and ResNet-20's masks trained with initial magnitudes
  verify_results.py           recomputes every decomposition from the stored raw scores
  recompute_variance_bounds.py  recomputes the variance split and the bounds from stored summaries
  emit_tex_numbers.py         every number in the paper, from the results files
  make_figures.py             the figures of the paper
  merge_caches.py             merges score caches written by separate processes
  fetch_connectomes.py        puts the connectomes of case study B in place from the braingraph.org
                              release and checks each against its hash
tests/                unit and regression tests
results/              every results file behind the numbers in the paper, the score cache,
                      the IMP masks and rewind states of LeNet-300-100 and ResNet-20, and
                      the IMP masks of VGG-16
data/connectomes/     the names, hashes and terms of use of the adult connectomes of case study B
                      (five, and a cohort of 100); the graphs come from braingraph.org
```

## Installation

Python 3.11 or later. Each results file records the Python, numpy and torch versions it was
produced with, from Python 3.11 to 3.14. `requirements.txt` pins numpy and networkx, whose
versions matter for exact reproduction.

```bash
pip install -r requirements.txt     # install torch/torchvision for your CUDA version first if needed
pip install -e .
```

The pruning case study needs PyTorch and torchvision. MNIST and CIFAR-10 are downloaded by
torchvision on first use into `$NULLSPLIT_DATA` (default `~/.cache/nullsplit/data`). Set
`NULLSPLIT_DEVICE` to `cuda`, `mps` or `cpu` to choose the device (default `cuda`).

## Checking the shipped results without training

```bash
export PYTHONPATH=$PWD                                   # PowerShell: $env:PYTHONPATH = $PWD

pytest tests -q -m "not slow"                            # unit and regression tests, no GPU or dataset needed
python scripts/verify_results.py results/pruning_*.json  # recompute every decomposition from the stored raw scores
python scripts/recompute_variance_bounds.py --check      # recompute the variance split and the bounds on z_star
python scripts/emit_tex_numbers.py                      # every number in the paper, as LaTeX macros, in paper/
python scripts/make_figures.py                          # the figures of the paper, in paper/figures/
```

`verify_results.py` recomputes `z_naive`, `z_wiring`, `delta_omega`, the Monte Carlo error and
the null standard deviation of every row from the null and matched scores stored in the same row,
and requires agreement to machine precision. `emit_tex_numbers.py` computes every number quoted
in the paper from the results files; the macro names say which quantity each one is.

## Where each result comes from

| result in the paper | results file(s) |
|---|---|
| LeNet-300-100 grid: main table, the grid figure, the sign–magnitude figure, appendix tables | `results/pruning_case_a.json`, `results/pruning_case_a_seed1.json`, `results/pruning_case_a_seed2.json` |
| Closed-form placement diagnostic (magnitude pruning) | `results/pruning_diagnostics.json` |
| ResNet-20 rewinding table and the appendix table of CIFAR cells | `results/pruning_cifar_*.json` |
| Connectome table (numerator and placement test) | `results/validate_full_degree.json` for the five graphs, and the two cohort files below |
| Denominator table | `results/pruning_case_a.json` (the `variance` rows), `results/connectome_variance.json` |
| Figure 1 and the variance figure | `results/pruning_case_a.json` (the `variance` rows), and the two cohort files below |
| LeNet-300-100 at 50, 70 and 80% sparsity | `results/pruning_case_a_moderate_seed0.json` to `_seed2.json` |
| VGG-16 on CIFAR-10 | `results/pruning_vgg16_*.json` |
| The cohort of 100 connectomes, NARMA-10 and memory capacity | `results/connectome_variance_cohort100_narma.json`, `results/connectome_variance_cohort100_mc.json` |
| Search over weight placement against search over wiring | `results/placement_search_cohort100_narma.json`, `results/placement_search_cohort100_mc.json` |
| Dependence on the numbers of draws | `results/budget_robustness.json` |
| Share of each ticket's advantage kept by the signs | `results/sign_retention.json` |
| Signs and magnitudes at iteration 1000 (appendix table) | `results/sign_mechanism.json` |

`results/pruning_case_a_pilot.json` is a pilot run of the grid at smaller numbers of draws. The
VGG-16 cells under learning-rate rewinding ship their IMP archives whole: the masks, the trained
weights and the network state of each round. The VGG-16 cells rewound to iteration 1000 ship their
masks only; the weights at iteration 1000 (about 60 MB per cell) are not included, and
`build_imp_masks` rebuilds them from the configuration by training the dense network for 1000
steps when it finds an archive without weights. Rebuilt on a different kind of device, these
weights can differ in the last digits, so rescored structures then differ slightly from the
cached scores; the results files hold every score the paper uses.

## Rerunning the experiments

Every scored training run is stored in the content-addressed cache `results/pruning_scores.jsonl`,
keyed by the structure and the full training configuration (including the device and the
execution path). Rerunning a command below with the shipped cache therefore reuses the stored
scores and rewrites the same results file. To retrain from scratch, pass `--cache` with a new file.
Runs are resumable: an interrupted command loses at most the run in progress.

### Case study A, LeNet-300-100 on MNIST

```bash
# Seed 0: the grid (6,024 training runs), the sign-magnitude split (1,200) and the
# variance split on four cells (4,800).
python scripts/run_pruning_case.py \
  --methods random magnitude snip grasp synflow imp \
  --sparsities 0.90 0.95 0.98 0.99 --families literal exact \
  --scores accuracy loss --n-nulls 100 --n-draws 50 --sign-split \
  --variance-cells imp@0.95 imp@0.99 grasp@0.90 snip@0.99 \
  --variance-topologies 30 --variance-draws 40 \
  --out results/pruning_case_a.json

# Seeds 1 and 2: --seed redraws the initialization, and with it every mask.
python scripts/run_pruning_case.py --seed 1 \
  --methods random magnitude snip grasp synflow imp \
  --sparsities 0.90 0.95 0.98 0.99 --families literal exact \
  --scores accuracy loss --n-nulls 100 --n-draws 50 --sign-split \
  --out results/pruning_case_a_seed1.json
# the same with --seed 2 --out results/pruning_case_a_seed2.json

# Moderate sparsity, one file per seed (0, 1 and 2).
python scripts/run_pruning_case.py --seed 0 \
  --methods random magnitude snip grasp synflow imp \
  --sparsities 0.50 0.70 0.80 --families literal exact \
  --scores accuracy loss --n-nulls 100 --n-draws 50 --sign-split \
  --out results/pruning_case_a_moderate_seed0.json
```

Structures are trained in stacked groups of 64 on one GPU (`--group`); `--sequential` trains one
network at a time and is about twenty times slower. The two paths perform the same arithmetic in
a different summation order, so the execution path is part of the cache key.

### Case study A, ResNet-20 on CIFAR-10

One cell is one pruning method at one sparsity, rewinding point and seed, scored with 40 null
draws and 40 matched draws under the exactly paired family, followed by the sign-magnitude split
(40 more runs). Rewound to the initialization or to iteration 1000, the null draws and the
matched draws act on whole layers. Under learning-rate rewinding the weights outside the previous
pruning round's support are zero, so both act only within that support (`MaskedNet.domain` in
`nullsplit/masks.py`). `scripts/cifar_cell.sh` (or `scripts/cifar_cell.ps1` on Windows) runs a
cell with the settings of the paper:

```bash
scripts/cifar_cell.sh                          # IMP, 95%, rewind to iteration 1000, seed 0
scripts/cifar_cell.sh --sign-split             # the sign-magnitude split for the same cell
scripts/cifar_cell.sh --seed 1 --sign-split    # seeds 1 and 2
scripts/cifar_cell.sh --rewind 0 --sign-split  # rewind to initialization
scripts/cifar_cell.sh --rewind lr --sign-split # learning-rate rewinding
scripts/cifar_cell.sh --sparsity 0.98 --sign-split           # seeds 0, 1 and 2 at 90% and 98%
scripts/cifar_cell.sh --sparsity 0.90 --sign-split
scripts/cifar_cell.sh --model vgg16 --rewind lr --sign-split  # VGG-16, seeds 0, 1 and 2
scripts/cifar_cell.sh --model vgg16 --sign-split              # VGG-16, rewind to iteration 1000
```

A ResNet-20 training run takes about 850 s on an RTX 5070 laptop GPU, 550 s on an A100 and 590 s
on Apple silicon (MPS), so a cell (about 135 runs, including the IMP path) takes 20 to 32 hours.
A VGG-16 run takes about 600 s on an A100, so a VGG-16 cell takes about a day.
Each cell was scored on a single device type from start to finish; the device of every cell is
recorded in its results file.

### Case study B, connectome reservoirs

The connectomes are not part of this repository (see Data below). Download the braingraph.org
release, accepting the HCP data use terms on its download page, and put the graphs in place:

```bash
pip install py7zr
python scripts/fetch_connectomes.py path/to/repeated_10_scale_33.7z
```

The numerator and the variance split on the five graphs:

```bash
python scripts/validate_against_paper.py --supplement . \
  --n-nulls 200 --n-draws 50 --families degree_preserving annealed \
  --full --out results/validate_full_degree.json

python scripts/connectome_variance.py --supplement . \
  --families degree_preserving annealed --n-nulls 200 --n-draws 50 \
  --n-topologies 40 --variance-draws 50 --workers 6 \
  --out results/connectome_variance.json
```

The cohort of 100 connectomes, for each task (`narma` or `mc`):

```bash
python scripts/connectome_variance.py --supplement . --task narma \
  --graph-dir data/connectomes/scale83_cohort100 \
  --families degree_preserving annealed --n-nulls 200 --n-draws 50 \
  --n-topologies 40 --variance-draws 50 --workers 74 \
  --out results/connectome_variance_cohort100_narma.json

python scripts/placement_search.py --supplement . --task narma \
  --graph-dir data/connectomes/scale83_cohort100 --budget 1000 --search-seeds 0 1 \
  --workers 74 --out results/placement_search_cohort100_narma.json
# memory capacity: --task mc, the _mc file names, and --search-seeds 0
```

The dependence on the numbers of draws and the share kept by the signs come from the stored
scores, without training:

```bash
python scripts/budget_robustness.py
python scripts/sign_retention.py
```

The appendix table on signs and magnitudes at iteration 1000 comes from the stored masks and
rewind states. VGG-16's weights at iteration 1000 are rebuilt first, as described above. The
second command trains each ResNet-20 mask once more, with each kept weight's sign from
iteration 1000 and its magnitude from initialization:

```bash
python scripts/sign_mechanism.py weights
python scripts/sign_mechanism.py transplant --seeds 0 1 2
```

The scores in case study B are the NARMA-10 error and the memory capacity of an echo-state
reservoir built on the weighted connectome (`reservoirs/tasks.py`, `score_narma_adjacency` and
`score_mc_adjacency`), each averaged over five reservoir seeds and three input draws;
`--supplement .` points the scripts at the `reservoirs` package in this repository. A NARMA-10 score
takes about half a second on one CPU core and a memory-capacity score a little over a second, so
on the five graphs the numerator (first command) takes roughly 20 minutes and the variance split
(second command) roughly half an hour with six workers. On a 76-core machine the cohort takes
about 45 minutes (NARMA-10) and about 2 hours (memory capacity), and the searches about 40 minutes
and about 2 hours. Every connectome script resumes from its output file. The scorer runs on the
CPU and needs only numpy and networkx.

## Using the package on other structures

```python
from nullsplit import decompose, decompose_variance
from nullsplit.graphs import ANNEALED

r = decompose(A, score, ANNEALED, n_nulls=200, n_draws=50)
print(r.summary())            # z_naive, z_wiring with its Monte Carlo error, delta_omega, p_placement

v = decompose_variance(A, score, ANNEALED, n_topologies=40, n_draws=50)
print(v.corrected_z_conservative(r.z_wiring))    # the bound on z_star
```

`score` is any callable that takes a structure and returns a float; pass
`higher_is_better=False` for an error. A new domain needs a `NullFamily` that holds a rewiring
rule and a weight rule together (see `nullsplit/core.py`); the family checks at run time that the
matched draws keep the observed support and that every draw keeps the weight multiset.
`nullsplit.stats.required_draws` gives the number of matched draws needed for a target Monte
Carlo error, from the ratio of the matched-draw spread to the null spread measured in a pilot.

## Reproducibility notes

- Every rewiring and weight rule is seeded; the same arguments give the same output.
- Within a seed, the training seed and the data order are fixed, so a training run is a
  deterministic function of the mask and its weights. Results reproduce exactly on the same
  hardware and software, and within the stated Monte Carlo error elsewhere.
- Pin BLAS threads before importing numpy in any script that uses a process pool (the connectome
  drivers do this); otherwise the workers oversubscribe the cores.

## Data

Case study B uses connectomes from the braingraph.org database, derived from WU-Minn Human
Connectome Project data: five in `data/connectomes/scale83/` and a cohort of 100 in
`data/connectomes/scale83_cohort100/` (the five and 95 more drawn with a fixed seed). The HCP
Open Access Data Use Terms allow these graphs to be passed on only under the same terms, so this
repository holds only their names and SHA-256 hashes, in `data/connectomes/SHA256SUMS`.
`scripts/fetch_connectomes.py` puts the graphs in place from the braingraph.org release and
checks each against its hash (see `data/connectomes/README.md`). Read
`data/connectomes/DATA_TERMS.md` before using them. The MIT licence in `LICENSE` applies to the
code.
