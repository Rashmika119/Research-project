# E0 recovery: validation-only pilots

The original T4 run has a confirmed dead-ReLU failure at epochs 5 and 100:
all first-layer outputs are negative, ReLU is entirely zero, and all final entity
vectors are identical. Preserve its artifacts. Do not resume it for recovery.

## Entry points

Open `notebooks/e0_recovery_pilots.ipynb` from `experiment/e0-structural-baseline`
in a fresh Colab GPU runtime. Run sections 1-6. The notebook fetches this branch
and root `baseline_pilots.yaml`; section 5 launches separate child processes.
`experiment_config.yaml` remains the historical six-experiment protocol and is
NOT silently promoted to an unverified configuration.

The five-epoch candidates are:

| Candidate | AdaGrad LR | Explicit embedding L2 |
|---|---:|---:|
| A_lower_lr | 0.01 | 0.01 |
| B_lower_lr_no_l2 | 0.01 | 0 |
| C_original_lr_no_l2 | 0.5 | 0 |

All use full FB15k-237, width32, seed0, batch/micro4831, accumulation1, 10 negatives,
mean logistic loss, zero weight decay, clip1, float32, no warmup, original ReLU,
and the same full-graph encoder per optimizer update. Five epochs = 285 updates.
Each candidate starts from scratch. Settings are experimental candidates.

## Evidence

Validation runs before training (diagnostic only) and every epoch. Pilots never
score the test split. The standard all-known-facts ranking filter still includes
all splits, as in the existing evaluation protocol. Checkpoint selection uses
scheduled validation MRR only. Reports include data loss, explicit L2 loss,
pre-ReLU extrema, zero fraction, entity variation and embedding norms, fixed
256-training-triple positive/negative score probes, MRR and ties. The probe uses
its own RNG, not the training sampler or shuffle RNG.

A fully dead ReLU or exactly identical final entity vectors stops that candidate
after last.pt/history are saved. A collapse.json records the failed epoch. Other
errors, including OOM, remain errors and do not trigger automatic hyperparameter
changes. Diagnostics do not alter optimization, and no new memory optimizations
are introduced. Best/last checkpoints retain model, optimizer and RNG state.

A screening pass requires noncollapsed selected embeddings, validation MRR and
Hits@10 above their pretraining values, and mean tied candidates below 1% of all
entities. This is a predeclared sanity screen, NOT a statistical test or a final
convergence claim. Inspect all epochs: a single good checkpoint is insufficient
if later training is unstable. Rank candidates by validation and health, not test.

Confirm a promising candidate for 20 epochs, then 100 epochs, each from scratch
with a new YAML run tag/output directory. GPU verification is required before
claiming a reliable Colab configuration. Only then explicitly amend the final
common study settings across all six branches. Keep the failed study separate.
One seed does not establish statistical robustness.

## CLI

```powershell
python run_baseline_pilots.py --candidate B_lower_lr_no_l2 --output-dir experiments/research/e0_recovery/B
```

CUDA is required by default. `--allow-cpu` explicitly labels a local CPU diagnosis;
it is not GPU validation. `--resume --skip-completed` only accepts the same source,
configuration, data and runtime identity. Changing epoch budgets requires a new
output directory; it is not a continuation experiment. Old checkpoints cannot
be resumed with changed source. Training is authorized specifically for this
recovery task; offline tests mock optimizer steps.

Outputs per candidate: pilot_summary.json, pilot_config.json and run/ containing
initial_health.json, history.json, steps.csv, best.pt, last.pt and results.json
for completed pilots (test=null). Collapsed pilots have collapse.json and no
completed result. The notebook plots separate data/L2 losses, MRR and ReLU zeros.
Local full-dataset CPU evidence, when available, is documented separately; the
notebook must not present it as GPU evidence.
