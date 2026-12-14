# E0 structural baseline

Use notebooks/experiment.ipynb, experiment_config.yaml and run_experiment.py.
See docs/EXPERIMENTS.md. Keep the recovered settings, validation-only reporting,
health checks and five-epoch checkpoint schedule. Preserve the separate historical
pilot launcher and evidence described in docs/E0_RECOVERY.md. Run offline checks
with python run_static_checks.py. Do not claim CPU checks verify GPU training.
Keep main unchanged and commit E0 work only on its branch.
