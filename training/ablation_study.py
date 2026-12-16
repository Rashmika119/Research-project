"""Single branch experiment using main's unchanged training/evaluation machinery."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
import yaml
from training.research_pipeline import ExperimentConfig, run_experiment
from training.experiment_io import prepare_data, write_json

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'experiment_config.yaml'
COUNTS = (14541,237,272115,17535,20466)
VARIANTS = ('baseline','e1-soft-prompt','e2-independent-text','e3-residual-refinement','e4-structural-warmup','e5-gated-refinement')


def load_protocol(path=DEFAULT_CONFIG):
    p = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if p['experiment'] not in (*range(6), 7) or type(p['runtime']['disable_native_jit']) is not bool:
        raise ValueError('Invalid experiment or backend policy')
    tag = p['run']['tag']
    if not tag or tag in ('.','..') or any(c in tag for c in '/\\'):
        raise ValueError('Invalid run tag')
    return p


def make_config(path=DEFAULT_CONFIG, raw_dir=None, text_dir=None):
    p = load_protocol(path)
    cfg = ExperimentConfig(**p['config'])
    if raw_dir is not None: cfg.raw_dir = str(raw_dir)
    if text_dir is not None and cfg.variant != 'baseline': cfg.text_dir = str(text_dir)
    cfg.validate()
    if (cfg.dataset != 'fb15k237' or cfg.max_entities != 0 or cfg.seed != 0 or cfg.subset_seed != 0
            or cfg.variant != VARIANTS[5 if p['experiment'] == 7 else p['experiment']] or cfg.model['dim'] != 32
            or cfg.train_batch_size != 4831 or cfg.micro_batch_size != 4831 or cfg.accumulation_steps != 1
            or cfg.epochs != 100 or cfg.warmup != (10 if p['experiment'] >= 4 else 0)
            or cfg.optimizer != 'Adagrad' or cfg.lr != .01 or cfg.loss != 'regularized_logistic'
            or cfg.l2_coefficient != (0.01 if p['experiment'] == 7 else 0) or not cfg.validation_only
            or cfg.eval_every != 5 or cfg.num_negatives != 10 or cfg.weight_decay != 0):
        raise ValueError('Configuration violates the controlled ablation protocol')
    return cfg


def budget(cfg):
    steps = (COUNTS[2] + cfg.train_batch_size - 1)//cfg.train_batch_size
    return dict(steps_per_epoch=steps,optimizer_steps=steps*cfg.epochs,
                warmup_updates=steps*cfg.warmup,main_updates=steps*(cfg.epochs-cfg.warmup),
                last_batch_size=(COUNTS[2]-1)%cfg.train_batch_size+1,
                encoder_executions=steps*cfg.epochs if cfg.variant=='baseline' else steps*(2*cfg.epochs-cfg.warmup))


def verify_manifest(m):
    if (m.get('dataset') != 'fb15k237' or m['max_entities'] != 0 or m['subset_seed'] != 0
            or m['selection_strategy'] != 'full_original_splits'
            or tuple(m['statistics'][k] for k in ('entities','relations','train_triples','valid_triples','test_triples')) != COUNTS):
        raise ValueError('Expected complete original FB15k-237 splits')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(DEFAULT_CONFIG))
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--raw-dir')
    parser.add_argument('--text-dir')
    parser.add_argument('--cache-dir',default='data/cache/pooled_text')
    parser.add_argument('--pause-at-30',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--skip-completed',action='store_true')
    parser.add_argument('--report-only',action='store_true')
    args = parser.parse_args()
    from training.ablation_reports import report
    root = Path(args.output_dir)
    if args.report_only:
        report(root,json.loads((root/'run/results.json').read_text(encoding='utf-8')))
        return
    if not torch.cuda.is_available(): raise RuntimeError('Research training requires CUDA')
    cfg = make_config(args.config,args.raw_dir,args.text_dir)
    protocol = load_protocol(args.config)
    root.mkdir(parents=True,exist_ok=True)
    snapshot = root/'experiment_config.json'
    if snapshot.exists() and json.loads(snapshot.read_text()) != protocol:
        raise ValueError('Changed configuration: use a new run tag')
    write_json(snapshot,protocol)
    manifest_path = root/'dataset_manifest.json'
    _,_,_,manifest = prepare_data(cfg.raw_dir,0,0,manifest_path,dataset=cfg.dataset)
    verify_manifest(manifest)
    print('Experiment:',protocol['experiment'],'Settings:',asdict(cfg),'Budget:',budget(cfg),flush=True)
    result = run_experiment(cfg,root/'run',manifest_path=manifest_path,cache_dir=args.cache_dir,
                            resume=args.resume,skip_completed=args.skip_completed,
                            pause_at_30=args.pause_at_30)
    if result.get('status') == 'paused':
        print('Paused at epoch 30. Resume without --pause-at-30 to finish.')
        return
    report(root,result)
