# E6 gated refinement without warmup

Open notebooks/experiment.ipynb from this branch in a fresh Colab GPU runtime.
Verify the branch SHA and experiment_config.yaml. Section 5 starts full training.
The new validation_v2_run1 tags keep old checkpoints separate.

E6 starts from scratch on FB15k-237 with seed 0, AdaGrad LR 0.01 and no L2.
All 5,700 updates use
cached descriptions and shared RGAT refinement with the same optimizer state.
Like E5, E6 learns separate entity text, relation
text and refinement gates. See [equations](docs/EXPERIMENTS.md).

Validation and last.pt occur every five epochs. Only integrated results from
epochs 5 through 100 can select best.pt. Test scoring is disabled. Resume
with the same revision, settings, data and environment. Sections 6 and 7
display and regenerate reports. Run python run_static_checks.py offline.
