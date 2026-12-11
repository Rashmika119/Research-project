# E0 recovery workflow

The original E0 configuration collapsed. Use **notebooks/e0_recovery_pilots.ipynb**
for two fresh **20-epoch A/B confirmation runs**, controlled by **baseline_pilots.yaml**. The new run tag preserves the completed five-epoch results.
See [recovery protocol](docs/E0_RECOVERY.md). No new final configuration is yet approved by measured GPU results.

# Controlled experiment branch

Use **notebooks/experiment.ipynb** and **experiment_config.yaml**.
The notebook fetches the experiment branch named in its setup cell and passes
its root YAML to run_experiment.py. Push changes, start a fresh Colab session,
run setup/verification then section5. Check the printed branch,commit,YAML,budget.
Use the same commit/config/packages/tag to resume; a new tag for changed settings.

See [experiment definitions](docs/EXPERIMENTS.md). No research training runs during
implementation checks. Run `python run_static_checks.py` for offline checks.
Main's two older launchers/notebooks are retained for regression compatibility;
they are not the active pipeline for this branch.
