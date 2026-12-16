"""Measured single-experiment reports; no training or synthetic research results."""
from pathlib import Path
import math
from training.research_pipeline import ExperimentConfig, validation_due
from training.ablation_study import budget, COUNTS
from training.experiment_io import write_json
from training.reports import write_csv, METRICS

PLOTS = ('training_loss','optimizer_step_loss','validation_metrics','gpu_memory')


def report(root,result):
    cfg = ExperimentConfig(**result['settings'])
    cfg.validate()
    experiment_name = 'E7 Shared C gated with L2' if cfg.variant == 'e5-gated-refinement' and cfg.l2_coefficient else cfg.variant
    b = budget(cfg)
    history = result['history']
    if (result['status'] != 'complete' or cfg.dataset != 'fb15k237'
            or result['candidate_entities'] != COUNTS[0] or result['ranking_policy'] != 'average_exact_ties'
            or result['final_epoch'] != cfg.epochs or result['optimizer_steps'] != b['optimizer_steps']
            or [h['epoch'] for h in history] != list(range(1,cfg.epochs+1))):
        raise ValueError('Expected a complete measured FB15k-237 experiment')
    if tuple(result['subset_statistics'][k] for k in ('entities','relations','train_triples','valid_triples','test_triples')) != COUNTS:
        raise ValueError('Incorrect dataset counts')
    sizes = [cfg.train_batch_size]*(b['steps_per_epoch']-1)+[b['last_batch_size']]
    for h in history:
        e = h['epoch']
        if (h['optimizer_steps'] != e*b['steps_per_epoch']
                or h['phase'] != ('structural_warmup' if e <= cfg.warmup else 'main')
                or [s['positive_count'] for s in h['step_losses']] != sizes
                or not math.isfinite(h['loss'])
                or ('validation' in h) != validation_due(cfg,e,cfg.warmup)):
            raise ValueError('Invalid history/budget')
    eligible = [h for h in history if h['epoch'] > cfg.warmup and 'validation' in h]
    best = max(eligible,key=lambda h:h['validation']['MRR'])
    if result['best_epoch'] != best['epoch'] or result['validation'] != best['validation']:
        raise ValueError('Wrong validation-selected checkpoint')
    if cfg.validation_only and result['test'] is not None:
        raise ValueError('Unexpected test metrics in validation-only run')
    splits = ('validation',) if cfg.validation_only else ('validation','test')
    for split in splits:
        metrics = result[split]
        if any(not math.isfinite(metrics[m]) for m in METRICS):raise ValueError('Invalid metrics')
    root = Path(root);root.mkdir(parents=True,exist_ok=True)
    summary = {k:result[k] for k in ('settings','best_epoch','validation','test','duration_seconds',
                'architecture_diagnostics','dataset_sha256','manifest_sha256','environment','numerical_policy')}
    summary['budget'] = b
    summary['limitation'] = 'Single seed; no significance or across-seed robustness claim.'
    write_json(root/'summary.json',summary)
    write_csv(root/'metrics.csv',[{'split':split,**result[split]} for split in splits])
    write_csv(root/'epochs.csv',[{k:v for k,v in h.items() if k not in ('step_losses','validation','learned_gates')} for h in history])
    write_csv(root/'steps.csv',[{'epoch':h['epoch'],**s} for h in history for s in h['step_losses']])
    test_note = 'Test not scored' if cfg.validation_only else f"Test MRR: {result['test']['MRR']:.6f}"
    (root/'research_analysis.md').write_text(
        f"# {experiment_name} on FB15k-237\n\nBest epoch: {result['best_epoch']}. "
        f"Validation MRR: {result['validation']['MRR']:.6f}; {test_note}.\n\n"
        f"{cfg.epochs} epochs; {cfg.warmup} warmup; {b['optimizer_steps']} updates. "
        f"{cfg.optimizer}, lr{cfg.lr}; {cfg.loss}, L2={cfg.l2_coefficient}. "
        +summary['limitation'],encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    val = [h for h in history if 'validation' in h]
    specs = {
        'training_loss':([h['epoch'] for h in history],{'objective':[h['loss'] for h in history]}),
        'optimizer_step_loss':([s['optimizer_step'] for h in history for s in h['step_losses']],
                               {'objective':[s['loss'] for h in history for s in h['step_losses']]}),
        'validation_metrics':([h['epoch'] for h in val],{m:[h['validation'][m] for h in val] for m in ('MRR','Hits@1','Hits@3','Hits@10')}),
        'gpu_memory':([h['epoch'] for h in history],{'allocated GiB':[(h.get('peak_gpu_memory_bytes') or 0)/2**30 for h in history]})}
    for name,(x,series) in specs.items():
        fig,ax=plt.subplots(figsize=(10,5))
        for label,y in series.items():ax.plot(x,y,label=label)
        ax.set_title(f'{experiment_name}: FB15k-237, seed {cfg.seed}')
        ax.legend();ax.grid(alpha=.2);fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(root/f'{name}.{ext}',dpi=200)
        plt.close(fig)
    return summary
