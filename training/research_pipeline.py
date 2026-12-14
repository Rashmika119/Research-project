"""Independent baseline and scratch graph/text experiments with persistent state.

Warmup is structural BCE training at the SAME learning rate, included in the
total epoch budget. All modules are initialized before warmup. Only integrated
validation scores select a variant checkpoint; warmup scores are diagnostic.
"""
from dataclasses import asdict, dataclass, field
import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from models.pretrained import prepare_pretrained, load_pretrained_tokenizer

from evaluation.enriched_scorer import EnrichedScorer
from evaluation.metrics import build_filter_index, evaluate_filtered
from models.scorer import ComplExScorer
from preprocessing.entity_text import download_entity_text_files, align_entity_texts
from preprocessing.relation_text import (download_relation_text_file,
                                        read_relation_text_mapping, align_relation_texts)
from training.experiment_io import (digest, environment, file_digest, prepare_data,
                                    save_checkpoint, write_json)
from training.accumulation import backward_effective_batch
from training.negative_sampling import sample_negatives
from training.text_cache import lm_identity, pooled_text
from training.variants import (MODEL_CONFIG, ALL_ARCHITECTURES, independent_text,
                               build_scratch_model, warmup_epochs, configuration_id)
from training.reproducibility import (seed_everything, capture_rng, numerical_policy,
                                      restore_training_state)


@dataclass
class ExperimentConfig:
    dataset: str = 'fb15k237'
    variant: str = 'shared-c-gated'
    max_entities: int = 0  # zero means the complete original dataset
    epochs: int = 100  # INCLUDES warmup
    warmup: int = 10
    seed: int = 0
    subset_seed: int = 0
    lr: float = 0.001
    optimizer: str = 'Adam'
    loss: str = 'bce'
    l2_coefficient: float = 0.0
    weight_decay: float = 0.00001
    num_negatives: int = 4
    grad_clip: float = 1.0
    train_batch_size: int = 32768  # zero = one optimizer step per epoch
    micro_batch_size: int = 0  # zero means the whole effective batch
    accumulation_steps: int = 1
    text_batch_size: int = 256
    max_text_length: int = 64
    eval_every: int = 5
    eval_batch_size: int = 512
    lm_name: str = 'roberta-base'
    raw_dir: str = 'data/raw/fb15k237'
    text_dir: str = 'data/text/fb15k237'
    model: dict = field(default_factory=lambda: dict(MODEL_CONFIG))
    deterministic: bool = True
    selection_policy: str = 'scheduled_only'
    record_step_losses: bool = True
    validation_only: bool = False
    baseline_pilot: bool = False  # Compatibility with archived recovery settings.

    @property
    def baseline_health(self):
        return self.variant == 'baseline' and (self.validation_only or self.baseline_pilot)

    def validate(self):
        if self.baseline_pilot and (self.variant != "baseline" or self.warmup != 0):
            raise ValueError("Diagnostic pilots require a baseline without warmup")
        if self.optimizer not in ('Adam', 'Adagrad') or self.loss not in ('bce', 'regularized_logistic'):
            raise ValueError('Unsupported optimizer or loss')
        if self.l2_coefficient < 0:
            raise ValueError('L2 coefficient must be nonnegative')
        if self.loss == 'regularized_logistic':
            if self.weight_decay != 0:
                raise ValueError('Explicit embedding L2 requires zero optimizer weight decay')
        elif self.l2_coefficient != 0:
            raise ValueError('Explicit L2 requires regularized_logistic loss')
        if self.micro_batch_size < 0 or self.accumulation_steps < 1:
            raise ValueError('Invalid micro-batch/accumulation settings')
        if self.micro_batch_size:
            if self.train_batch_size != self.micro_batch_size * self.accumulation_steps:
                raise ValueError('Effective batch must equal micro-batch times accumulation steps')
        elif self.accumulation_steps != 1:
            raise ValueError('Accumulation requires an explicit micro-batch size')
        if self.dataset not in ('fb15k237', 'fb15k'):
            raise ValueError('Unknown dataset')
        if self.selection_policy not in ('initial_and_scheduled', 'scheduled_only'):
            raise ValueError('Unknown checkpoint-selection policy')
        if self.variant not in (*ALL_ARCHITECTURES, 'baseline'):
            raise ValueError('Unknown architecture')
        if (self.max_entities < 0 or self.max_entities == 1 or self.lr <= 0
                or self.weight_decay < 0 or self.num_negatives < 1
                or self.grad_clip <= 0 or self.train_batch_size < 0
                or self.text_batch_size < 1 or self.max_text_length < 2
                or self.eval_every < 1 or self.eval_batch_size < 1):
            raise ValueError('Invalid experiment settings')
        if self.model.get('encoder_type') != 'rgat' or self.model.get('scorer_type') != 'complex':
            raise ValueError('This protocol requires RGAT + ComplEx')
        warmup_epochs(self.variant, self.epochs, self.warmup)


def trainable_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not k.startswith('bridge.lm.lm.')}


def load_model_state(model, state):
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or any(not k.startswith('bridge.lm.lm.')
                                          for k in incompatible.missing_keys):
        raise ValueError(f'Checkpoint does not match architecture: {incompatible}')


def text_inputs(data, cfg, revision=None):
    long_path, short_path = download_entity_text_files(cfg.text_dir)
    entity_alignment = align_entity_texts(data.entity2id, long_path, short_path)
    entities = entity_alignment.texts_by_id
    relation_alignment = align_relation_texts(data.relation2id, read_relation_text_mapping(
        download_relation_text_file(cfg.text_dir)))
    relations = relation_alignment.texts_by_id
    coverage = {"dataset": cfg.dataset, "entities_matched": entity_alignment.matched,
                "entities_missing": entity_alignment.missing, "relations_matched": relation_alignment.matched,
                "relations_using_id_text": relation_alignment.missing}
    print("Text coverage (existing keyed resources; missing entities use marker, missing relations use ID words):", coverage, flush=True)
    write_json(Path(cfg.text_dir)/"coverage.json", coverage)
    tokenizer = load_pretrained_tokenizer(cfg.lm_name, revision=revision)
    def tokenize(texts):
        encoded = tokenizer([s if s.strip() else '[Missing description]' for s in texts],
                            padding=True, truncation=True, max_length=cfg.max_text_length,
                            return_tensors='pt')
        return {k: encoded[k].cpu() for k in ('input_ids', 'attention_mask')}
    return tokenize(entities), tokenize(relations)


def token_identity(tokens):
    return digest([{k: v.tolist() for k, v in group.items()} for group in tokens])


def validation_due(cfg, epoch, warm):
    return epoch % cfg.eval_every == 0 or epoch in (warm, cfg.epochs)


def can_select_initial(cfg):
    return cfg.selection_policy == 'initial_and_scheduled'


def completed_result(output, run_id):
    output = Path(output)
    path = output / 'results.json'
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding='utf-8'))
    if result.get('run_id') != run_id or result.get('status') != 'complete':
        raise ValueError('Existing results use different settings/data/code/environment; use a new directory')
    for name, checksum in result['checkpoint_sha256'].items():
        if not (output / name).is_file() or file_digest(output / name) != checksum:
            raise ValueError('Completed-run checkpoint is missing or changed: ' + name)
    return result


def run_experiment(cfg, output_dir, *, manifest_path=None, cache_dir=None,
                   skip_completed=False, resume=False, full_dataset=None, tokens=None):
    """Shared training entrypoint, with setup/training/evaluation OOM diagnostics."""
    progress = {'configuration': configuration_id(cfg.variant, cfg.warmup),
                'architecture': cfg.variant, 'seed': cfg.seed, 'epoch': 0,
                'phase': 'setup', 'operation': 'initialization', 'optimizer_steps': 0}
    try:
        return _run_experiment(cfg, output_dir, manifest_path=manifest_path, cache_dir=cache_dir,
                               skip_completed=skip_completed, resume=resume,
                               full_dataset=full_dataset, tokens=tokens, progress=progress)
    except torch.cuda.OutOfMemoryError as error:
        write_json(Path(output_dir) / 'failure.json', {
            'reason': 'CUDA out of memory', 'error': str(error), **progress,
            'settings': asdict(cfg),
            'advice': 'No settings were changed. Preserve checkpoints and logs. '
                      'Use a GPU with sufficient memory; any different numerical or '
                      'activation-checkpointing policy requires a new declared study.'})
        raise


def model_diagnostics(model):
    """Read-only parameter inventory; no forward pass or RNG consumption."""
    from torch_geometric.nn import RGATConv
    structural = getattr(model, 'structural', model)
    arrangement = getattr(structural, 'arrangement', None)
    structural_calls = len(structural.encoder.layers)
    refinement_calls = 2 if arrangement == 'c' else 0
    return {'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'unique_rgat_layers': sum(isinstance(m, RGATConv) for m in model.modules()),
            'warmup_layer_executions': structural_calls,
            'integrated_layer_executions': structural_calls + refinement_calls}


def _run_experiment(cfg, output_dir, *, manifest_path=None, cache_dir=None,
                    skip_completed=False, resume=False, full_dataset=None, tokens=None, progress):
    """Run without accepting any baseline or pilot initialization checkpoint.

    Resume loads ONLY last.pt from this run after verifying its complete identity.
    full_dataset/tokens injection supports lightweight offline tests.
    """
    cfg.validate()
    data, graph, known_train, manifest = prepare_data(
        cfg.raw_dir, cfg.max_entities, cfg.subset_seed, manifest_path, full_dataset,
        dataset=cfg.dataset)
    provenance = environment()
    seed_everything(cfg.seed, cfg.deterministic)
    identity = {'protocol': 'scratch_v2_complete_rng', 'config': asdict(cfg),
                'numerical_policy': numerical_policy(),
                'manifest_sha256': manifest['sha256'],
                'source_sha256': provenance['source_sha256'],
                'packages': provenance['packages'], 'device': provenance['device'],
                'python': provenance['python'], 'cuda': provenance['cuda']}
    # Text provenance is part of completed-run validation, even when no training
    # is needed. Reading cached tokenizer/text resources avoids another LM load.
    lm_revision = None
    if cfg.variant != 'baseline':
        if tokens is None:
            lm_revision = prepare_pretrained(cfg.lm_name).revision
            identity['lm_revision'] = lm_revision
            if lm_revision is None:
                local_lm = Path(cfg.lm_name)
                if not local_lm.is_dir():
                    raise ValueError('Frozen LM must resolve to a Hub revision or a local model directory')
                identity['local_lm_files'] = {str(p.relative_to(local_lm)): file_digest(p)
                                             for p in sorted(local_lm.rglob('*')) if p.is_file()}
            tokens = text_inputs(data, cfg, lm_revision)
        identity['tokens_sha256'] = token_identity(tokens)
    run_id = digest(identity)
    progress['run_id'] = run_id
    output = Path(output_dir)
    if (output / 'results.json').exists():
        result = completed_result(output, run_id)
        if skip_completed:
            print('Verified completed run; skipping:', output, flush=True)
            return result
        raise FileExistsError('Completed run exists; use --skip-completed or a new output directory')
    if output.exists() and any(output.iterdir()):
        if not resume:
            raise FileExistsError('Partial run exists; use --resume or a new output directory')
        if not (output / 'config.json').is_file():
            raise FileExistsError('Cannot resume an unrecognized nonempty directory')
    output.mkdir(parents=True, exist_ok=True)
    if resume and (output / 'config.json').exists():
        saved_config = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        if saved_config['run_id'] != run_id:
            raise ValueError('Resume settings/data/source/environment differ from this run')
    write_json(output / 'config.json', {'run_id': run_id, **identity, 'environment': provenance})
    write_json(output / 'manifest.json', manifest)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_everything(cfg.seed, cfg.deterministic)
    started = time.perf_counter()
    gpu_memory_start = None
    if device.type == 'cuda':
        free, total = torch.cuda.mem_get_info(device)
        gpu_memory_start = {'free_bytes': free, 'total_bytes': total}
        torch.cuda.reset_peak_memory_stats(device)
    identifier = configuration_id(cfg.variant, cfg.warmup)
    print(f'Device: {device}; configuration={identifier}; architecture={cfg.variant}; '
          f'warmup={cfg.warmup}; seed={cfg.seed}; initialization=scratch', flush=True)
    print(f'Data: {data.num_entities} entities, {len(data.train)}/{len(data.valid)}/{len(data.test)} train/valid/test', flush=True)
    # Factory has no checkpoint input. This is the ONLY initial model creation.
    model = build_scratch_model(cfg.variant, data.num_entities, data.num_relations,
                                cfg.model, cfg.lm_name, lm_revision)
    # Keep independent frozen text on CPU on cache hits. Moving the rest of
    # the model preserves every registered parameter/buffer and its identity.
    if independent_text(cfg.variant):
        frozen_lm = model.bridge.lm
        model.bridge.lm = None
        try:
            model.to(device)
        finally:
            model.bridge.lm = frozen_lm
    else:
        model.to(device)
    structural = model if cfg.variant == 'baseline' else model.structural
    initial_structural_sha = state_fingerprint(structural)
    initial_trainable_sha = state_dict_fingerprint(trainable_state(model))
    initial_projection_sha = (state_fingerprint(model.bridge.lm_to_kg)
                              if cfg.variant != 'baseline' else None)
    architecture_diagnostics = model_diagnostics(model)
    print('Model inventory:', architecture_diagnostics, '| GPU start:', gpu_memory_start, flush=True)
    lm_info = None if cfg.variant == 'baseline' else lm_identity(model.bridge.lm)
    entity_pooled = relation_pooled = None
    cache_keys = None
    if independent_text(cfg.variant):
        entity_pooled, ek = pooled_text(model.bridge.lm, tokens[0], cfg.text_batch_size, device, cache_dir)
        relation_pooled, rk = pooled_text(model.bridge.lm, tokens[1], cfg.text_batch_size, device, cache_dir)
        cache_keys = {'entities': ek, 'relations': rk}
        # No later forward needs the LM in this variant. Release its GPU space
        # and keep the much smaller pooled matrices resident for training.
        model.bridge.lm.to('cpu')
        entity_pooled, relation_pooled = entity_pooled.to(device), relation_pooled.to(device)
    elif cfg.variant != 'baseline':
        tokens = tuple({k: v.to(device) for k, v in group.items()} for group in tokens)
    # Keep construction/download randomness outside the training RNG stream.
    seed_everything(cfg.seed + 20000, cfg.deterministic)
    negative_rng = random.Random(cfg.seed)
    shuffle_rng = torch.Generator().manual_seed(cfg.seed)
    edges = torch.tensor(graph.edge_index, dtype=torch.long, device=device).t().contiguous()
    types = torch.tensor(graph.edge_type, dtype=torch.long, device=device)
    entity_ids = torch.arange(data.num_entities, device=device)
    relation_ids = torch.arange(data.num_relations, device=device)
    positives_cpu = torch.tensor(data.train, dtype=torch.long)
    known = set(known_train)
    filters = build_filter_index(known_train + data.valid + data.test)
    optimizer = getattr(torch.optim, cfg.optimizer)((p for p in model.parameters() if p.requires_grad),
                                 lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = warmup_epochs(cfg.variant, cfg.epochs, cfg.warmup)
    batch_size = cfg.train_batch_size or len(data.train)
    steps_per_epoch = math.ceil(len(data.train) / batch_size)
    print(f'Budget: {warm} structural + {cfg.epochs - warm} main epochs; '
          f'{cfg.epochs * steps_per_epoch} optimizer steps; fixed lr={cfg.lr}', flush=True)
    print(f'Batching: effective={batch_size}; micro={cfg.micro_batch_size or batch_size}; '
          f'accumulation={cfg.accumulation_steps}; clip/{cfg.optimizer} once per effective batch', flush=True)
    history, best_mrr, best_epoch, start_epoch, optimizer_steps = [], -1., -1, 1, 0
    best_state = None
    initial_validation, elapsed_before, previous_peak = None, 0., 0
    previous_reserved = 0

    def encode(structural_only=False):
        if structural_only or cfg.variant == 'baseline':
            return structural.encode(edges, types), structural.scorer.relation_emb.weight
        return model(edges, types, entity_ids, relation_ids, tokens[0], tokens[1], edges,
                     text_batch_size=cfg.text_batch_size,
                     entity_pooled=entity_pooled, relation_pooled=relation_pooled)

    last_diagnostics = {}

    def evaluate(split, structural_only=False):
        progress['operation'] = 'evaluation'
        model.eval()
        with torch.no_grad():
            activation = {}
            hook = None
            if cfg.baseline_health:
                from training.baseline_health import activation_stats, representation_stats
                hook = structural.encoder.layers[0].register_forward_hook(
                    lambda module, inputs, out: activation.update(activation_stats(out)))
            try:
                e, r = encode(structural_only)
            finally:
                if hook is not None:
                    hook.remove()
            if cfg.baseline_health:
                # Private RNG: diagnostics must not alter training negatives/shuffle/dropout.
                probe = positives_cpu[:256]
                probe_neg = sample_negatives(probe, data.num_entities, known, cfg.num_negatives, random.Random(0))
                last_diagnostics.clear()
                last_diagnostics.update(activation)
                last_diagnostics.update(representation_stats(e, r, structural.entity_emb.weight, probe, probe_neg))
            scorer = EnrichedScorer(r)
            h, rel, t = split[0]
            direct = ComplExScorer.score_vectors(e[h:h+1], r[rel:rel+1], e[t:t+1])[0]
            ids = torch.tensor([rel], device=device)
            torch.testing.assert_close(scorer.score_all_tails(e, e[h:h+1], ids)[0, t], direct,
                                       rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(scorer.score_all_heads(e, ids, e[t:t+1])[0, h], direct,
                                       rtol=1e-4, atol=1e-5)
            return evaluate_filtered(SimpleNamespace(scorer=scorer), e, split, *filters,
                                     batch_size=cfg.eval_batch_size)

    def peak_memory():
        return max(previous_peak, torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0)

    def peak_reserved():
        return max(previous_reserved, torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else 0)

    def save(name, epoch, selected_state=None):
        nonlocal best_state
        current_state = selected_state if selected_state is not None else trainable_state(model)
        if name == 'best.pt':
            best_state = current_state
        # Baseline fields remain readable by existing baseline inspection tools.
        legacy_cfg = {'model': cfg.model, 'seed': cfg.seed,
                      'dataset': {'raw_dir': cfg.raw_dir, 'download_if_missing': True,
                                  'use_synthetic_fallback': False},
                      'use_toy_subset': cfg.max_entities != 0,
                      'toy_subset': {'max_entities': cfg.max_entities, 'seed': cfg.subset_seed}}
        save_checkpoint(output / name, {
            'run_id': run_id, 'model_state': current_state,
            'best_model_state': best_state if name == 'last.pt' else None,
            'optimizer_state': optimizer.state_dict(), 'config': legacy_cfg,
            'experiment_config': asdict(cfg), 'num_entities': data.num_entities,
            'num_relations': data.num_relations, 'entity2id': data.entity2id,
            'relation2id': data.relation2id, 'epoch': epoch, 'history': history,
            'best_epoch': best_epoch, 'best_val_mrr': best_mrr,
            'optimizer_steps': optimizer_steps, 'initial_validation': initial_validation,
            'initial_structural_sha256': initial_structural_sha, 'lm_identity': lm_info,
            'initial_trainable_sha256': initial_trainable_sha,
            'initial_projection_sha256': initial_projection_sha,
            'architecture_diagnostics': architecture_diagnostics,
            'gpu_memory_start': gpu_memory_start,
            'elapsed_seconds': elapsed_before + time.perf_counter() - started,
            'peak_gpu_memory_bytes': peak_memory(),
            'peak_gpu_reserved_bytes': peak_reserved(),
            'checkpoint_boundary': 'epoch_end' if name == 'last.pt' else 'selection_only',
            'module_modes': {n: m.training for n, m in model.named_modules()},
            'scheduler_state': None, 'grad_scaler_state': None,
            'numerical_policy': numerical_policy(),
            'rng': capture_rng(negative_rng, shuffle_rng),
        })

    if resume and (output / 'last.pt').exists():
        saved = torch.load(output / 'last.pt', map_location='cpu', weights_only=True)
        if saved['run_id'] != run_id or saved['lm_identity'] != lm_info:
            raise ValueError('Resume checkpoint identity or frozen LM revision changed')
        audit = restore_training_state(model, optimizer, saved, negative_rng, shuffle_rng)
        write_json(output / 'resume_audit.json', audit)
        history, best_mrr, best_epoch = saved['history'], saved['best_val_mrr'], saved['best_epoch']
        start_epoch, optimizer_steps = saved['epoch'] + 1, saved['optimizer_steps']
        initial_validation = saved['initial_validation']
        initial_structural_sha = saved['initial_structural_sha256']
        initial_trainable_sha = saved.get('initial_trainable_sha256', initial_trainable_sha)
        initial_projection_sha = saved.get('initial_projection_sha256', initial_projection_sha)
        gpu_memory_start = saved.get('gpu_memory_start', gpu_memory_start)
        previous_reserved = saved.get('peak_gpu_reserved_bytes', 0)
        best_state = saved['best_model_state']
        elapsed_before, previous_peak = saved['elapsed_seconds'], saved['peak_gpu_memory_bytes']
        # last.pt is the epoch commit. It carries the selected weights so a
        # disconnect between the two atomic checkpoint writes is recoverable.
        if best_state is not None:
            save('best.pt', best_epoch, selected_state=best_state)
        progress.update(epoch=saved['epoch'], optimizer_steps=optimizer_steps)
        print('Resuming this run at epoch', start_epoch, flush=True)

    if cfg.baseline_health and initial_validation is None:
        initial_validation = evaluate(data.valid)
        write_json(output / 'initial_health.json', {'validation': initial_validation, **last_diagnostics})
        print('Initial baseline health:', last_diagnostics, '| validation:', initial_validation, flush=True)

    for epoch in range(start_epoch, cfg.epochs + 1):
        structural_only = epoch <= warm
        progress.update(epoch=epoch, phase='structural_warmup' if structural_only else 'main',
                        optimizer_steps=optimizer_steps, operation='training')
        if cfg.variant != 'baseline' and not structural_only and initial_validation is None:
            initial_validation = evaluate(data.valid)
            if can_select_initial(cfg):
                best_mrr, best_epoch = initial_validation['MRR'], epoch - 1
                save('best.pt', best_epoch)
            print('Initial integrated validation (selection policy: '
                  + cfg.selection_policy + '):', initial_validation, flush=True)
        epoch_started = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(positives_cpu), generator=shuffle_rng)
        total_loss, steps = 0., 0
        step_losses = []
        weighted_loss = 0.
        data_total, l2_total = 0., 0.
        for offset in range(0, len(permutation), batch_size):
            progress['operation'] = 'training'
            positive_cpu = positives_cpu[permutation[offset:offset + batch_size]]
            negative = sample_negatives(positive_cpu, data.num_entities, known,
                                        cfg.num_negatives, negative_rng)
            optimizer.zero_grad(set_to_none=True)
            loss_value = backward_effective_batch(lambda: encode(structural_only), positive_cpu,
                negative, cfg.micro_batch_size or len(positive_cpu), device,
                loss_name=cfg.loss)
            data_value, penalty_value = loss_value, 0.
            if cfg.loss == 'regularized_logistic':
                from training.losses import embedding_l2
                penalty = embedding_l2(structural.entity_emb.weight, structural.scorer.relation_emb.weight, cfg.l2_coefficient)
                penalty.backward()
                penalty_value = penalty.detach().item()
                loss_value += penalty_value
            data_total += data_value
            l2_total += penalty_value
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            if cfg.variant != 'baseline' and any(p.grad is not None for p in model.bridge.lm.parameters()):
                raise AssertionError('Frozen LM received parameter gradients')
            optimizer.step()
            total_loss += loss_value
            weighted_loss += loss_value * len(positive_cpu)
            optimizer_steps += 1
            progress['optimizer_steps'] = optimizer_steps
            steps += 1
            if cfg.record_step_losses:
                step_losses.append({'optimizer_step': optimizer_steps,
                                    'positive_count': len(positive_cpu), 'loss': loss_value,
                                    'data_loss': data_value, 'l2_loss': penalty_value,
                                    'micro_batches': math.ceil(len(positive_cpu) /
                                        (cfg.micro_batch_size or len(positive_cpu)))})
            if cfg.baseline_health and (steps == 1 or steps % 10 == 0 or steps == steps_per_epoch):
                print(f'Baseline epoch {epoch} update {steps}/{steps_per_epoch}: data={data_value:.6f}, L2={penalty_value:.6f}', flush=True)
            del negative
        row = {'epoch': epoch, 'phase': 'structural_warmup' if structural_only else 'main',
               'loss': total_loss / steps, 'optimizer_steps': optimizer_steps,
               'train_seconds': time.perf_counter() - epoch_started}
        if cfg.baseline_health:
            row.update(data_loss=data_total / steps, l2_loss=l2_total / steps)
        if cfg.record_step_losses:
            row.update(step_losses=step_losses,
                       example_weighted_loss=weighted_loss / len(positives_cpu))
        if validation_due(cfg, epoch, warm):
            val = evaluate(data.valid, structural_only)
            row['validation'] = val
            if cfg.baseline_health:
                row['health'] = dict(last_diagnostics)
                print('Baseline health:', row['health'], '| data loss:', row['data_loss'], '| L2:', row['l2_loss'], flush=True)
            row['validation_model'] = ('baseline' if cfg.variant == 'baseline' else
                                       'structural' if structural_only else 'integrated')
        row['epoch_seconds'] = time.perf_counter() - epoch_started
        row['elapsed_seconds'] = elapsed_before + time.perf_counter() - started
        row['gpu_memory_bytes'] = torch.cuda.memory_allocated(device) if device.type == 'cuda' else None
        row['peak_gpu_memory_bytes'] = peak_memory() if device.type == 'cuda' else None
        row['peak_gpu_reserved_bytes'] = peak_reserved() if device.type == 'cuda' else None
        row['learned_gates'] = {n: float(p.detach().tanh().cpu()) for n, p in model.named_parameters()
                                if n.endswith('_gate')}
        history.append(row)
        print(f"Epoch {epoch:03d}/{cfg.epochs} | {row['phase']} | loss={row['loss']:.6f}"
              + (f" | val_MRR={row['validation']['MRR']:.6f}"
                 f" | val_Hits@10={row['validation']['Hits@10']:.6f}" if 'validation' in row else '')
              + f" | GPU_peak={row['peak_gpu_memory_bytes']} bytes | elapsed={row['elapsed_seconds']:.1f}s", flush=True)
        print(f"Configuration={identifier} | seed={cfg.seed} | updates={optimizer_steps}"
              f" | GPU_reserved_peak={row['peak_gpu_reserved_bytes']} bytes", flush=True)
        if not structural_only and 'validation' in row and row['validation']['MRR'] > best_mrr:
            best_mrr, best_epoch = row['validation']['MRR'], epoch
            save('best.pt', epoch)
            print(f'Best validation checkpoint: epoch={best_epoch}, MRR={best_mrr:.6f}', flush=True)
        if not (cfg.validation_only or cfg.baseline_pilot) or 'validation' in row:
            save('last.pt', epoch)
        write_json(output / 'history.json', history)
        from training.reports import write_csv
        write_csv(output / 'history.csv', [
            {**{k: v for k, v in h.items() if k not in ('validation', 'step_losses')},
             **{'val_'+k: v for k, v in h.get('validation', {}).items()}} for h in history])
        if cfg.record_step_losses:
            write_csv(output / 'steps.csv', [dict(epoch=h['epoch'], phase=h['phase'], **s)
                      for h in history for s in h.get('step_losses', [])])
        if cfg.baseline_health and 'health' in row:
            from training.baseline_health import is_collapsed, BaselineCollapsed
            if is_collapsed(row['health']):
                write_json(output / 'collapse.json', row)
                raise BaselineCollapsed('Dead activations or identical entity embeddings; last.pt preserved')
    chosen = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
    if chosen['run_id'] != run_id:
        raise ValueError('Best checkpoint belongs to a different run')
    load_model_state(model, chosen['model_state'])
    progress.update(phase='selected_checkpoint_evaluation', operation='evaluation')
    validation = evaluate(data.valid)
    test = None if cfg.validation_only or cfg.baseline_pilot else evaluate(data.test)
    result = {'status': 'complete', 'run_id': run_id, 'settings': asdict(cfg),
              'configuration': identifier, 'architecture': cfg.variant,
              'initialization': 'scratch', 'baseline_checkpoint_used': False,
              'dataset_scope': 'full' if cfg.max_entities == 0 else 'subset',
              'manifest_sha256': manifest['sha256'], 'dataset_sha256': manifest['dataset_sha256'],
              'candidate_entities': data.num_entities, 'ranking_policy': 'average_exact_ties',
              'warmup_epochs': warm, 'main_epochs': cfg.epochs - warm,
              'optimizer_steps': optimizer_steps, 'steps_per_epoch': steps_per_epoch,
              'structural_optimizer_steps': warm * steps_per_epoch,
              'integrated_optimizer_steps': (cfg.epochs - warm) * steps_per_epoch if cfg.variant != 'baseline' else 0,
              'baseline_optimizer_steps': optimizer_steps if cfg.variant == 'baseline' else 0,
              'best_epoch': best_epoch, 'best_main_epoch': best_epoch - warm,
              'validation': validation, 'test': test, 'initial_validation': initial_validation,
              'selected_health': dict(last_diagnostics) if cfg.baseline_health else None,
              'initial_validation_epoch': warm if cfg.variant != 'baseline' else None,
              'final_epoch_validation': history[-1].get('validation'),
              'final_training_loss': history[-1]['loss'],
              'subset_statistics': manifest['statistics'],
              'history': history, 'duration_seconds': elapsed_before + time.perf_counter() - started,
              'peak_gpu_memory_bytes': peak_memory() if device.type == 'cuda' else None,
              'peak_gpu_reserved_bytes': peak_reserved() if device.type == 'cuda' else None,
              'gpu_memory_start': gpu_memory_start,
              'architecture_diagnostics': architecture_diagnostics,
              'initial_projection_sha256': initial_projection_sha,
              'final_epoch': cfg.epochs,
              'initial_structural_sha256': initial_structural_sha, 'lm_identity': lm_info,
              'initial_trainable_sha256': initial_trainable_sha,
              'text_cache_keys': cache_keys, 'environment': provenance,
              'learned_gates': {n: float(p.detach().tanh().cpu()) for n, p in model.named_parameters()
                                if n.endswith('_gate')},
              'checkpoint_sha256': {name: file_digest(output / name) for name in ('best.pt', 'last.pt')},
              'numerical_policy': numerical_policy(),
              'reproducibility_note': 'Strict deterministic algorithms by default; unsupported kernels fail loudly. '
                                      'Reproducibility is limited to matching devices, libraries and numerical policy.'}
    from training.reports import export_run
    write_json(output / 'history.json', history)
    export_run(output, result)
    # Completion marker is last, after all per-run tabular artifacts exist.
    write_json(output / 'results.json', result)
    print('Best epoch:', best_epoch, '| validation:', validation, '| test:', test, flush=True)
    print('Saved:', output, flush=True)
    return result


def state_fingerprint(model):
    return state_dict_fingerprint(model.state_dict())


def state_dict_fingerprint(state):
    import hashlib
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
