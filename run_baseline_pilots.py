"""Run one isolated validation-only E0 pilot from root pilot YAML."""
import argparse
import os
from pathlib import Path
import yaml

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='baseline_pilots.yaml')
    p.add_argument('--candidate', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--raw-dir', default='data/raw/fb15k237')
    p.add_argument('--allow-cpu', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--skip-completed', action='store_true')
    args = p.parse_args()
    protocol = yaml.safe_load(Path(args.config).read_text())
    os.environ['TORCH_DISABLE_NATIVE_JIT'] = '1'
    import torch
    torch.set_num_threads(4)
    from training.baseline_pilots import execute
    execute(args, protocol)
