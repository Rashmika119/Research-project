# E0 training and evaluation

The primary launcher is notebooks/experiment.ipynb on experiment/e0-structural-baseline.
It loads experiment_config.yaml and runs run_experiment.py.

Full FB15k-237 has 14,541 entities and 237 relations. Only the 272,115 training
triples and their inverses form the graph. Trainable entity embeddings pass
through two one-head RGAT layers with ReLU and dropout 0.2 between them.
ComplEx uses width 32 (16 complex dimensions) and trainable relation embeddings.
There is no text encoder, refinement pass or warmup.

Seed 0, float32, AdaGrad LR 0.01, no weight decay, gradient clipping 1.0.
The mean logistic objective has zero explicit L2. Each update encodes the full
graph for up to 4,831 positive triples and ten negatives per positive. The last
batch has 1,579 positives. 100 epochs give 57 updates each and 5,700 in total.

Initial validation is diagnostic only. Every five epochs the runner checks
embedding health, evaluates filtered validation ranks with average ties and
saves last.pt. A dead ReLU or identical entity vectors stop training with
collapse.json. The best scheduled validation MRR selects best.pt. Test queries
are not scored. Known facts from all splits are used for filtering.

Drive outputs: MyDrive/Research/controlled_ablation/<run tag>/runs/.
Check run/history.json, run/results.json, metrics.csv and summary.json.
Resume from run/last.pt only under the same SHA, environment, data and settings.
Use a new tag for changed settings. See [recovery evidence](E0_RECOVERY.md).
