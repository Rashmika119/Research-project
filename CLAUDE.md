# Active branch experiment

Read experiment_config.yaml and docs/EXPERIMENTS.md first. The active entry points
are run_experiment.py and notebooks/experiment.ipynb. Root YAML is authoritative.
This branch is part of E0-E6: full FB15k-237,width32 (16 complex),seed0,100 epochs,
batch4831,micro4831,accumulation1. E4/E5 warmup10 included in100. Preserve main's
full-graph training, optimizer, loss, evaluation, deterministic policy and resume.
No neighbor sampling, activation checkpointing, mixed precision or new accumulation.
E1 uses one graph-conditioned prompt token and must propagate input gradients
through frozen RoBERTa; never cache its outputs. E2-E6 cache independent frozen
pooling only. All text models use the same entity/relation projection and additive
relation text; E5 and E6 use gates. E6 skips warmup. E1 feeds prompted text directly to refinement.
Legacy baseline/comparison notebooks are retained for regression compatibility;
use experiment.ipynb for this branch's research run. No real training during edits.
Keep main unchanged. Commit experiment work only to its corresponding branch.
