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

Run B_lower_lr_no_l2 from scratch: AdaGrad LR 0.01, no L2 or weight decay,
full FB15k-237, width 32, seed 0, batch 4831, 10 negatives, mean logistic loss,
clip 1, no warmup. 100 epochs x 57 updates = 5,700 updates.

## Evidence

Validation runs before training (diagnostic only) and every five epochs (health and last.pt follow this schedule). Pilots never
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

Review GPU evidence before changing the common study settings across all six branches. Keep the failed study separate.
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

## Running this stage

Use the same notebooks/e0_recovery_pilots.ipynb. In a fresh Colab GPU session,
rerun setup so it fetches the current E0 branch and baseline_pilots.yaml.
Verify epochs=100 and tag e0_recovery_b_100_v1. Resume only within this new directory. Use the updated notebook for plotting.

## What L2 means here

The objective is mean logistic loss + lambda*(sum(E_input**2)+sum(R_input**2)).
Only the trainable input entity and relation tables receive this explicit penalty;
RGAT weights/biases and final graph outputs are not included. The sum is not
normalized by table size, and optimizer weight decay is zero. A uses lambda=0.01;
B uses lambda=0. Neither the architecture nor dropout differs between A and B.
The penalty discourages large input embeddings; it can help generalization but
can also suppress useful learning. Five epochs favor B on MRR/Hits@10, while A
has higher Hits@1. At epoch 20 B led all four validation metrics (MRR 0.138448 vs 0.109125).
