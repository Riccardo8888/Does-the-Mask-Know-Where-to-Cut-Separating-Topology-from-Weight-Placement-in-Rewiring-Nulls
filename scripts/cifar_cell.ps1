# One CIFAR cell: a pruning method (default IMP) at one target sparsity (default 95%) on
# ResNet-20/CIFAR-10, exactly paired family, both readouts, 40 nulls and 40 matched draws, and by
# default late rewinding to iteration 1000 as in Frankle et al.
#
# Resumable at the level of one training run. Every scored run is written to the
# content-addressed cache as it finishes, the IMP path checkpoints after every pruning round, and
# theta_k is written once. The script can be stopped at any time (Ctrl-C in its window, or
# Stop-Process on the python process it launched) and rerun to continue; at most the run in
# progress is lost.
#
#   .\scripts\cifar_cell.ps1              # stage 1: theta_k, the IMP path, real + draws + nulls
#   .\scripts\cifar_cell.ps1 -SignSplit   # stage 2: the sign/magnitude split, 40 more runs
#   .\scripts\cifar_cell.ps1 -Seed 1 -SignSplit   # the replicate: both stages, seed 1, its own
#                                                 # results file and its own cache fingerprint
#   .\scripts\cifar_cell.ps1 -Rewind 0 -SignSplit  # rewinding to iteration zero instead of 1000
#   .\scripts\cifar_cell.ps1 -Rewind lr -SignSplit # learning-rate rewinding (Renda et al. 2020):
#                                                 # the survivors keep their trained values and
#                                                 # only the schedule restarts; results in
#                                                 # results/pruning_cifar_imp95_rewindlr_seed<S>.json
#   .\scripts\cifar_cell.ps1 -Dataset cifar100 -Rewind lr -SignSplit
#                                                 # CIFAR-100 with the same settings; results in
#                                                 # results/pruning_cifar100_imp95_rewindlr_seed<S>.json
#
# Cost: the IMP path (about 14 training runs at 95%), then 81 scored runs for stage 1 and 40 for
# stage 2. A ResNet-20 run takes roughly 10 to 15 minutes on a recent consumer GPU, so one cell
# with both stages takes about 30 hours.
#
# -Seed redraws theta_0, and therefore theta_k and the IMP mask, and changes the config
# fingerprint, so a replicate never shares a cache entry, a mask archive or a rewind state with
# seed 0. -Sparsity and -Method select the target sparsity and the pruning method, as in
# cifar_cell.sh.
param([switch]$SignSplit, [int]$Seed = 0, [string]$Rewind = "1000",
      [string]$Sparsity = "0.95", [string]$Method = "imp", [string]$Dataset = "cifar10")

Set-Location (Split-Path -Parent $PSScriptRoot)
$env:PYTHONPATH = (Get-Location).Path

# The results file is named from the cell (method, sparsity, rewind step and seed), never from
# the device, so the same cell must not be run on two machines. The default cell (IMP, 95%,
# rewind 1000) writes results/pruning_cifar_imp95.json at seed 0 and
# results/pruning_cifar_imp95_seedN.json at seed N, matching the MNIST replicate files; every
# other cell writes results/pruning_cifar_<method><pct>_rewind<R>_seed<S>.json.
$pct = [int][math]::Round([double]$Sparsity * 100)
if ($Dataset -ne "cifar10") {
  # Another dataset gets its own prefix, so its files never enter the CIFAR-10 macros.
  $out = "results/pruning_${Dataset}_${Method}${pct}_rewind${Rewind}_seed$Seed.json"
} elseif ($Rewind -eq "1000" -and $Method -eq "imp" -and $pct -eq 95) {
  $out = if ($Seed -eq 0) { "results/pruning_cifar_imp95.json" } else { "results/pruning_cifar_imp95_seed$Seed.json" }
} else {
  $out = "results/pruning_cifar_${Method}${pct}_rewind${Rewind}_seed$Seed.json"
}
$rewind_ = if ($Rewind -eq "lr") { @("--rewind-steps", "0", "--rewind-mode", "lr") } else { @("--rewind-steps", "$Rewind") }

$args_ = @(
  "scripts/run_pruning_case.py",
  "--dataset", $Dataset, "--model", "resnet20",
  "--epochs", "160", "--batch-size", "128",
  "--optimizer", "sgd", "--lr", "0.1", "--momentum", "0.9", "--weight-decay", "1e-4",
  "--milestones", "80", "120", "--gamma", "0.1"
) + $rewind_ + @(
  "--methods", $Method, "--sparsities", $Sparsity,
  "--families", "exact", "--scores", "accuracy", "loss",
  "--n-nulls", "40", "--n-draws", "40",
  "--sequential",
  "--seed", "$Seed",
  "--out", $out
)
if ($SignSplit) { $args_ += "--sign-split" }

Write-Output "device cuda, dataset $Dataset, method $Method, seed $Seed, rewind $Rewind, sparsity $Sparsity -> $out"
python @args_
