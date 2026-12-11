"""Explicit diagnostic protocol separate from the frozen six-branch study."""
from dataclasses import asdict
from pathlib import Path
import json
import torch
from training.ablation_study import make_config, verify_manifest
from training.research_pipeline import run_experiment
from training.experiment_io import prepare_data, write_json, environment
from training.baseline_health import BaselineCollapsed, assess


def pilot_config(protocol, candidate, raw_dir):
    spec = protocol['candidates'][candidate]
    cfg = make_config(raw_dir=raw_dir)
    if cfg.variant != 'baseline':
        raise ValueError('Run pilots only on the E0 branch')
    cfg.lr = float(spec['lr'])
    cfg.l2_coefficient = float(spec['l2_coefficient'])
    cfg.epochs = int(protocol['epochs'])
    cfg.eval_every = int(protocol.get('eval_every', 1))
    cfg.baseline_pilot = True
    if not 1 <= cfg.epochs <= 100 or not 0 < cfg.lr <= .5:
        raise ValueError('Invalid pilot budget/learning rate')
    cfg.validate()
    return cfg


def execute(args, protocol):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('Use Colab CUDA or explicitly --allow-cpu for local diagnostic evidence')
    cfg = pilot_config(protocol, args.candidate, args.raw_dir)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    provenance = environment()
    identity = {'protocol': protocol, 'candidate': args.candidate, 'settings': asdict(cfg),
                'runtime': {k: provenance[k] for k in ('source_sha256','packages','device','python','cuda')}}
    snapshot = root/'pilot_config.json'
    if snapshot.exists() and json.loads(snapshot.read_text()) != identity:
        raise ValueError('Changed pilot configuration: use a new output directory')
    write_json(snapshot, identity)
    if args.skip_completed and (root/'run/collapse.json').exists():
        print('Skipping previously diagnosed collapsed pilot:', root, flush=True)
        return
    manifest = root/'dataset_manifest.json'
    _, _, _, m = prepare_data(cfg.raw_dir, 0, 0, manifest, dataset=cfg.dataset)
    verify_manifest(m)
    try:
        result = run_experiment(cfg, root/'run', manifest_path=manifest,
                                resume=args.resume, skip_completed=args.skip_completed)
    except BaselineCollapsed as error:
        write_json(root/'pilot_summary.json', {'screen_passed': False, 'reason': str(error),
                                             'test_evaluated': False})
        print('PILOT COLLAPSED:', error, flush=True)
        return
    except RuntimeError as error:
        write_json(root/'failure.json', {'error': str(error), 'candidate': args.candidate,
                                       'environment': provenance, 'settings': asdict(cfg),
                                       'test_evaluated': False})
        raise
    summary = assess(result)
    summary.update(candidate=args.candidate, settings=asdict(cfg), environment=result['environment'])
    write_json(root/'pilot_summary.json', summary)
    print('Pilot assessment:', summary, flush=True)
