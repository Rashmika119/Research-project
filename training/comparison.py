"""Orchestrate independent E0 and E2 processes with persistent experiment identity."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import yaml

from training.experiment_io import environment, prepare_data, write_json
from training.process import run_logged
from training.research_pipeline import ExperimentConfig, run_experiment, completed_result

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'experiment_config.yaml'
MODELS = {'E0': 'baseline', 'E2': 'e2-residual-refinement'}
COUNTS = (14541, 237, 272115, 17535, 20466)


def load(path=CONFIG):
    p = yaml.safe_load(Path(path).read_text(encoding='utf8'))
    seeds = p['seeds']
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(set(seeds)) != len(seeds) or p['models'] != MODELS
            or type(p['test_evaluation']) is not bool or p['branch'] != 'main'
            or not re.fullmatch(r'[a-zA-Z0-9_-]+', p['run_tag'])):
        raise ValueError('Invalid ordered E0/E2 study configuration or run tag')
    return p


def make_config(model='E0', seed=0, protocol=None, data=None):
    p = protocol or load()
    cfg = ExperimentConfig(**p['config'], variant=MODELS[model], seed=seed, validation_only=True)
    if data is not None:
        cfg.raw_dir = str(data/'fb15k237')
        cfg.text_dir = str(data/'text_fb15k237')
    if model == 'E0':
        cfg.text_dir = cfg.lm_name = ''
    cfg.validate()
    if (cfg.train_batch_size < 1 or cfg.dataset != 'fb15k237' or cfg.max_entities or cfg.subset_seed or cfg.warmup
            or cfg.selection_policy != 'scheduled_only' or not cfg.record_step_losses
            or cfg.model['num_layers'] != 2 or cfg.model['dim'] % 2):
        raise ValueError('Expected full FB15k-237 with two layers, even width and no warmup')
    return cfg


def verify_manifest(m):
    keys = ('entities','relations','train_triples','valid_triples','test_triples')
    if (m['dataset'] != 'fb15k237' or m['selection_strategy'] != 'full_original_splits'
            or m['max_entities'] or m['subset_seed'] or tuple(m['statistics'][k] for k in keys) != COUNTS):
        raise ValueError('Expected complete FB15k-237 splits')


def folder(root, model, seed):
    return root/model/f'seed_{seed}'


def paired(root, p, data):
    runs = {}
    for seed in p['seeds']:
        for name in MODELS:
            path = folder(root,name,seed)
            saved = json.loads((path/'config.json').read_text())
            r = completed_result(path, saved['run_id'])
            cfg = make_config(name,seed,p,data)
            if (not r or r['settings'] != asdict(cfg) or r['test'] is not None
                    or r['final_epoch'] != cfg.epochs or len(r['history']) != cfg.epochs
                    or r['optimizer_steps'] != cfg.epochs * ((COUNTS[2]-1)//cfg.train_batch_size+1)):
                raise ValueError(f'Incomplete or incompatible {name}, seed {seed}')
            valid = [h for h in r['history'] if 'validation' in h]
            expected = [e for e in range(1,cfg.epochs+1) if e % cfg.eval_every == 0 or e == cfg.epochs]
            if ([h['epoch'] for h in valid] != expected or
                    max(valid,key=lambda h:h['validation']['MRR'])['epoch'] != r['best_epoch']):
                raise ValueError('Validation schedule or checkpoint selection mismatch')
            runs[name,seed] = r
        for field in ('initial_structural_sha256','dataset_sha256','manifest_sha256','numerical_policy'):
            if runs['E0',seed][field] != runs['E2',seed][field]:
                raise ValueError(f'Pairing mismatch for {field}, seed {seed}')
    return runs


def worker(args, p, root, data):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA GPU runtime for training')
    name, seed = args.worker, args.seed
    if seed not in p['seeds']:
        raise ValueError('Unexpected seed')
    cfg = make_config(name, seed, p, data)
    path = folder(root, name, seed)
    opts = dict(manifest_path=root/'dataset_manifest.json', cache_dir=data.parent/'pooled_text_cache')
    if args.test_only:
        if not p['test_evaluation']:
            raise ValueError('Held-out testing is disabled')
        runs = paired(root,p,data)
        test = run_experiment(cfg,path,test_only=True,**opts)
        write_json(path/'test.json',dict(run_id=runs[name,seed]['run_id'],metrics=test))
    else:
        print(name, asdict(cfg), flush=True)
        r = run_experiment(cfg,path,resume=True,skip_completed=True,**opts)
        from training.figures import individual
        individual(path,name,r)
        print(name, 'best epoch',r['best_epoch'],r['validation'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--stage', choices=['all','prepare','E0','E2','report'],default='all')
    parser.add_argument('--worker', choices=MODELS)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--test-only',action='store_true')
    args = parser.parse_args()
    p = load(args.config)
    root, data = args.output_dir.resolve(), args.data.resolve()
    if args.worker:
        return worker(args,p,root,data)
    root.mkdir(parents=True,exist_ok=True)
    snapshot = root/'experiment_config.yaml'
    if snapshot.exists():
        old = yaml.safe_load(snapshot.read_text())
        if dict(old,test_evaluation=p['test_evaluation']) != p:
            raise ValueError('Settings changed. Choose a fresh run_tag.')
    else:
        snapshot.write_bytes(args.config.read_bytes())
    env = environment()
    identity = root/'environment.json'
    if identity.exists():
        previous = json.loads(identity.read_text())
        if any(previous[k] != env[k] for k in ('source_sha256','python','packages','device','cuda')):
            raise ValueError('Training source or environment changed. Pin the original commit or use a new run_tag.')
    else:
        write_json(identity,env)
        (root/'commit_sha.txt').write_text(str(env['git_commit']))
    if args.stage in ('prepare','all'):
        for name in MODELS:
            make_config(name,p['seeds'][0],p,data)
        from training.figures import architectures
        cfg = make_config('E0',p['seeds'][0],p,data)
        manifest = prepare_data(cfg.raw_dir,0,0,root/'dataset_manifest.json')[3]
        verify_manifest(manifest)
        write_json(root/'dataset_statistics.json',manifest['statistics'])
        print(manifest['statistics'],flush=True)
        architectures(root/'comparison'/'figures')

    def launch(name, seed, test=False):
        cmd = [sys.executable,'-u',str(ROOT/'run_experiment.py'),'--config',str(args.config),
               '--output-dir',str(root),'--data',str(data),'--worker',name,'--seed',str(seed)]
        if test:
            cmd.append('--test-only')
        run_logged(cmd,root/'logs'/name/f'seed_{seed}'/('test.log' if test else 'training.log'))

    for name in MODELS:
        if args.stage in ('all',name):
            for seed in p['seeds']:
                launch(name,seed)
    if args.stage in ('all','report'):
        write_json(root/'comparison'/'report_protocol.json',p)
        runs = paired(root,p,data)
        if p['test_evaluation']:
            for name,seed in runs:
                launch(name,seed,True)
                saved = json.loads((folder(root,name,seed)/'test.json').read_text())
                if saved['run_id'] != runs[name,seed]['run_id']:
                    raise ValueError('Held-out result mismatch')
                runs[name,seed]['test'] = saved['metrics']
        from training.figures import comparison
        comparison(root/'comparison',runs,p['seeds'])
