# E0 structural baseline

[Open the primary Colab notebook](https://colab.research.google.com/github/Rashmika119/Research-project/blob/experiment/e0-structural-baseline/notebooks/experiment.ipynb).
Use a fresh GPU runtime. Run setup, verify the printed SHA and root
experiment_config.yaml, then run section 5 for full training. Sections 6 and 7
display and regenerate validation reports. Offline checks: python run_static_checks.py.

The primary run uses the successful [recovery B settings](docs/E0_RECOVERY.md).
Its new Drive tag is controlled_fb15k237_e0_width32_seed0_validation_v2_run1.
The completed recovery evidence remains separate; no rerun is needed to retain it.
See [training and evaluation](docs/EXPERIMENTS.md) for checkpoint details.
