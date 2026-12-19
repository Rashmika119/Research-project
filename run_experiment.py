"""Set backend policy before importing PyTorch; launch this branch experiment."""
import argparse
import os
from pathlib import Path
import yaml

if __name__ == '__main__':
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--config',default=str(Path(__file__).with_name('experiment_config.yaml')))
    args,_ = p.parse_known_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    os.environ['TORCH_DISABLE_NATIVE_JIT'] = '1' if config['runtime']['disable_native_jit'] else '0'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from training.comparison import main
    main()
