# Six-experiment architecture audit

The results below are historical seed 0 validation scores, mapped to the new IDs.
Use the old commit to reproduce an old run. Fresh v3 tags keep new runs separate.
Old notebooks, historical guides and existing Drive checkpoints use the original IDs.

| Current branch | Previous ID and commit | Final entities | Warmup | Validation MRR | Hits@10 |
|---|---|---|---:|---:|---:|
| experiment/e0-structural-baseline | E0 1c93ac2 | H | 0 | 0.185257 | 0.334873 |
| experiment/e1-independent-text | E2 5166103 | V | 0 | 0.178815 | 0.337953 |
| experiment/e2-residual-refinement | E3 04bec2a | U + V | 0 | 0.199514 | 0.363273 |
| experiment/e3-structural-warmup | E4 4416284 | U + V | 10 | 0.185824 | 0.335729 |
| experiment/e4-gated-refinement | E5 1d67a7a | U + tanh(gF) V | 10 | 0.194350 | 0.346108 |
| experiment/e5-gated-no-warmup | E6 24f803e | U + tanh(gF) V | 0 | 0.194045 | 0.340861 |

## Source and computation

The earlier branches differed in model registration, gate dispatch, baseline
diagnostics, reports, notebook generation and tests. The active branches share
Python source, including E0 initial validation and loss logging. Each root YAML
selects a model and each generated notebook fetches its own branch.
The legacy prompt implementation remains outside the active registry.

H = G(X) uses two RGAT layers with one head and ReLU/dropout after layer one.
E0 scores H with the learned relations R. Warmup uses this same scoring path.
Each integrated text pass uses frozen RoBERTa masked means and one shared trainable
768 to 32 projection for entity and relation descriptions TE and TR.
E1 through E3 use U = H + TE and final relations R + TR.
E4 and E5 use U = H + tanh(gE) TE and final relations R + tanh(gR) TR.
V = G(U) reuses both layers. All scores use ComplEx.

## Controlled protocol

Full FB15k-237, seed 0, width 32, 100 epochs including warmup, AdaGrad 0.01,
zero L2 and weight decay, 4831 positives per update, 10 negatives per positive,
mean logistic loss, 57 updates per epoch. Validate every five epochs.
Only integrated validation can select text checkpoints, starting at epoch 15
with warmup or 5 without. E0 starts selection at epoch 5. No test scoring.

E2 leads E0 by 0.014257 MRR. E1 versus E2 isolates residual addition.
E2 versus E3 and E5 versus E4 compare warmup. E2 versus E5 and E3 versus E4
compare the three gates together. These single-seed results need replication.
