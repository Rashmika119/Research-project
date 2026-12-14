# E0 recovery: validation-only pilots

The original T4 run has a confirmed dead-ReLU failure at epochs 5 and 100:
all first-layer outputs are negative, ReLU is entirely zero, and all final entity
vectors are identical. Preserve its artifacts. Do not resume it for recovery.

## Historical recovery protocol

The successful B run reached validation MRR 0.185257 and Hits@10 0.334873 at
epoch 100. Its settings are now the primary defaults in experiment_config.yaml.
Use notebooks/experiment.ipynb for new runs.
The [historical recovery implementation](https://github.com/Rashmika119/Research-project/tree/95265f4)
is available in Git history. Use the recorded source revision and runtime for
historical checkpoints. Keep the original e0_recovery_b_100_v1 outputs separate.

The promoted configuration uses AdaGrad LR 0.01, no L2 or weight decay, full
FB15k-237, width 32, seed 0, batch 4831, 10 negatives, mean logistic loss,
clip 1 and no warmup. The 100 epochs comprise 5,700 updates.

The historical pilots checked for dead ReLUs and identical entity vectors.
The current E0 pipeline no longer monitors these conditions or stops on collapse.

## What L2 means here

The objective is mean logistic loss + lambda*(sum(E_input**2)+sum(R_input**2)).
Only the trainable input entity and relation tables receive this explicit penalty;
RGAT weights/biases and final graph outputs are not included. The sum is not
normalized by table size, and optimizer weight decay is zero. A uses lambda=0.01;
B uses lambda=0. Neither the architecture nor dropout differs between A and B.
The penalty discourages large input embeddings; it can help generalization but
can also suppress useful learning. Five epochs favor B on MRR/Hits@10, while A
has higher Hits@1. At epoch 20 B led all four validation metrics (MRR 0.138448 vs 0.109125).
