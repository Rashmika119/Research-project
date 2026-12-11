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

E1 restores the original entity path: H conditions the prompt, but only projected
prompted text enters refinement (no H+TE fusion). The relation branch stays R+TR.
This v2 experiment uses a new run tag; do not resume a matched-fusion E1 checkpoint.
E1 versus E2 changes both prompting and fusion, not prompting alone.
