# Active branch experiment

Read experiment_config.yaml and docs/EXPERIMENTS.md first. The active entry points
are run_experiment.py and notebooks/experiment.ipynb. Root YAML is authoritative.
This branch is part of E0-E5: full FB15k-237,width32 (16 complex),seed0,100 epochs,
batch4831,micro4831,accumulation1. E4/E5 warmup10 included in100. Preserve main's
full-graph training, optimizer, loss, evaluation, deterministic policy and resume.
No neighbor sampling, activation checkpointing, mixed precision or new accumulation.
E1 uses one graph-conditioned prompt token and must propagate input gradients
through frozen RoBERTa; never cache its outputs. E2-E5 cache independent frozen
pooling only. All text models use the same entity/relation projection and additive
relation text; only E5 has gates. E1/E2 use matched additive entity fusion.
Legacy baseline/comparison notebooks are retained for regression compatibility;
use experiment.ipynb for this branch's research run. No real training during edits.
Keep main unchanged. Commit experiment work only to its corresponding branch.

## Authorized E0 recovery
The user explicitly authorized establishing a working baseline. Separate baseline_pilots.yaml and notebooks/e0_recovery_pilots.ipynb permit controlled full-dataset pilot training for this task, including explicit local CPU diagnosis. Do not claim CPU evidence verifies CUDA. Keep test scoring disabled in pilots and final experiment_config.yaml unchanged until evidence supports promotion. See docs/E0_RECOVERY.md.

Active recovery stage: A/B twenty-epoch confirmation, new tag e0_recovery_confirmation_20_v1. Five-epoch GPU evidence is recorded in docs/E0_RECOVERY_EVIDENCE.md. Do not resume five-epoch checkpoints into this stage or claim twenty-epoch results before execution.
